"""Comprehensive WP-06 tests for independent final test evaluation, GAP-C3 strict gate, and promote_model CLI."""
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import io
import json
import shutil
import subprocess
import sys
import tempfile

from tests.support import FixtureCase
from core import evaluation, models, provenance, runtime
from core.quality_gate import evaluate_quality_gate
from core.runtime import CLEAN_DATASETS_DIR, CODE_DIR, NAMES, TEST_DIR, WORKSPACE_ROOT, sha256
from scripts import evaluate as eval_script
from scripts import promote_model


def _locked_eval_cfg(split='test'):
    return {
        'imgsz': 416,
        'conf': 0.001,
        'iou': 0.7,
        'device': 'cpu',
        'batch': 4,
        'workers': 0,
        'split': split,
        'rect': True,
        'half': False,
        'augment': False,
        'max_det': 300,
        'plots': False,
        'save_json': False,
        'save_txt': False,
        'cache': False,
        'seed': 42,
        'deterministic': True,
        'verbose': False,
    }


def _eval_block(checkpoint, ckpt_sha, data_yaml, *, mp, mr, m50, m95, class_ap50s, split='test'):
    return {
        'checkpoint': str(checkpoint),
        'sha256': ckpt_sha,
        'data_yaml': str(data_yaml),
        'precision': mp,
        'recall': mr,
        'mAP50': m50,
        'mAP50_95': m95,
        'per_class': [
            {
                'id': cid,
                'name': name,
                'precision': mp,
                'recall': mr,
                'mAP50': class_ap50s[cid],
                'mAP50_95': class_ap50s[cid] * 0.25,
            }
            for cid, name in enumerate(NAMES)
        ],
        'config': _locked_eval_cfg(split=split),
    }


class IndependentFinalTestEvaluationTests(FixtureCase):
    def _build_clean_test_dataset(
        self,
        *,
        include_test=True,
        test_classes=(0, 1, 2, 3, 4),
        include_val=False,
        include_train=False,
        overlap_with_val=False,
        write_manifest=True,
        manifest_rows=None,
    ):
        import numpy as np
        import yaml
        from PIL import Image

        tmp = tempfile.TemporaryDirectory(prefix='unittest_indep_', dir=CLEAN_DATASETS_DIR)
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name).resolve()

        yaml_cfg = {'path': str(base), 'nc': 5, 'names': list(NAMES)}
        seed = 900
        first_val_img = None
        test_images = []

        if include_train:
            (base / 'train/images').mkdir(parents=True, exist_ok=True)
            (base / 'train/labels').mkdir(parents=True, exist_ok=True)
            seed += 19
            p = base / 'train/images/tr_0.png'
            Image.fromarray(np.random.default_rng(seed).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(p)
            (base / 'train/labels/tr_0.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
            yaml_cfg['train'] = 'train/images'

        if include_val:
            (base / 'val/images').mkdir(parents=True, exist_ok=True)
            (base / 'val/labels').mkdir(parents=True, exist_ok=True)
            for idx in range(5):
                seed += 23
                p = base / f'val/images/val_{idx}.png'
                Image.fromarray(np.random.default_rng(seed).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(p)
                (base / f'val/labels/val_{idx}.txt').write_text(f'{idx} 0.5 0.5 0.2 0.2\n', encoding='utf-8')
                if first_val_img is None:
                    first_val_img = p
            yaml_cfg['val'] = 'val/images'

        if include_test:
            (base / 'test/images').mkdir(parents=True, exist_ok=True)
            (base / 'test/labels').mkdir(parents=True, exist_ok=True)
            for idx, cid in enumerate(test_classes):
                seed += 29
                p = base / f'test/images/test_{idx}.png'
                if overlap_with_val and idx == 0 and first_val_img is not None:
                    shutil.copyfile(first_val_img, p)
                else:
                    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (64, 64, 3), dtype=np.uint8)).save(p)
                (base / f'test/labels/test_{idx}.txt').write_text(f'{cid} 0.5 0.5 0.2 0.2\n', encoding='utf-8')
                test_images.append(p)
            yaml_cfg['test'] = 'test/images'

        data_yaml = base / 'data.yaml'
        data_yaml.write_text(yaml.safe_dump(yaml_cfg), encoding='utf-8')
        manifest_path = base / 'manifest.json'
        if write_manifest:
            rows = manifest_rows if manifest_rows is not None else [
                {'image': str(p), 'image_sha256': sha256(p), 'split': 'test'} for p in test_images
            ]
            manifest_path.write_text(json.dumps(rows, indent=2), encoding='utf-8')
        return base, data_yaml, test_images, manifest_path

    def _mock_model(self):
        box = SimpleNamespace(
            ap_class_index=list(range(5)),
            mp=0.35,
            mr=0.45,
            map50=0.24,
            map=0.08,
            class_result=lambda i: (0.35, 0.45, 0.24, 0.08),
        )
        return SimpleNamespace(val=Mock(return_value=SimpleNamespace(box=box)))

    def test_independent_test_passes_on_clean_five_class_test_split(self):
        base, data_yaml, _, manifest_path = self._build_clean_test_dataset(include_val=True, include_train=True)
        model = self._mock_model()
        ckpt = runtime.on_e(runtime.load_config('project')['selected_model'])
        eval_run = self.root / 'eval_indep_ok'
        with patch.object(evaluation, 'load_model', return_value=(model, ckpt)), \
             patch.object(evaluation, 'new_run', return_value=eval_run):
            run, result = evaluation.evaluate(data_yaml, independent_test=True)

        self.assertEqual(run, eval_run)
        kwargs = model.val.call_args.kwargs
        self.assertEqual(kwargs['split'], 'test')
        self.assertEqual(kwargs['imgsz'], 416)
        self.assertEqual(kwargs['conf'], 0.001)
        self.assertEqual(kwargs['iou'], 0.7)
        self.assertEqual(kwargs['device'], 'cpu')
        self.assertEqual(kwargs['batch'], 4)
        self.assertEqual(kwargs['workers'], 0)
        self.assertTrue(result['independent_test'])
        self.assertEqual(result['scope'], 'independent final test')
        self.assertEqual(result['config']['split'], 'test')
        self.assertEqual(result['independent_test_manifest_sha256'], sha256(manifest_path))
        self.assertTrue(result['isolated_eval_copy_cleaned'])
        self.assertFalse((eval_run / '_eval_dataset_copy').exists())
        self.assertEqual(list(base.rglob('*.cache')), [])

    def test_independent_test_without_manifest_records_none(self):
        _, data_yaml, _, _ = self._build_clean_test_dataset(write_manifest=False)
        model = self._mock_model()
        ckpt = runtime.on_e(runtime.load_config('project')['selected_model'])
        with patch.object(evaluation, 'load_model', return_value=(model, ckpt)), \
             patch.object(evaluation, 'new_run', return_value=self.root / 'eval_no_manifest'):
            _, result = evaluation.evaluate(data_yaml, independent_test=True)
        self.assertTrue(result['independent_test'])
        self.assertIsNone(result['independent_test_manifest_sha256'])

    def test_independent_test_fails_closed_on_missing_split_or_missing_class(self):
        _, no_test_yaml, _, _ = self._build_clean_test_dataset(include_test=False, include_val=True)
        with patch.object(evaluation, 'load_model') as loader, \
             self.assertRaisesRegex(ValueError, 'non-empty test split'):
            evaluation.evaluate(no_test_yaml, independent_test=True)
        loader.assert_not_called()

        _, missing_cls_yaml, _, _ = self._build_clean_test_dataset(test_classes=(0, 1, 2, 4))
        with patch.object(evaluation, 'load_model') as loader, \
             self.assertRaisesRegex(ValueError, 'all five classes'):
            evaluation.evaluate(missing_cls_yaml, independent_test=True)
        loader.assert_not_called()

    def test_independent_test_fails_closed_on_train_val_overlap_and_history_catalog_leak(self):
        # 1. Exact overlap between test and val (caught by validate() or explicit SHA-256 overlap check)
        _, overlap_yaml, _, _ = self._build_clean_test_dataset(include_val=True, overlap_with_val=True)
        with patch.object(evaluation, 'load_model') as loader, \
             self.assertRaises(ValueError):
            evaluation.evaluate(overlap_yaml, independent_test=True)
        loader.assert_not_called()

        # 2. Direct SHA-256 leak with protected_hashes() / history_catalog_v1
        _, clean_yaml, test_images, _ = self._build_clean_test_dataset()
        leaked_hash = sha256(test_images[0])
        with patch.object(provenance, 'protected_hashes', return_value={leaked_hash}), \
             patch.object(evaluation, 'load_model') as loader, \
             self.assertRaisesRegex(ValueError, 'history_catalog_v1'):
            evaluation.evaluate(clean_yaml, independent_test=True)
        loader.assert_not_called()

        # 3. Manifest lineage match against history_catalog_v1 even when image bytes differ
        real_catalog = provenance.load_catalog()
        protected_sample_hash = real_catalog['protected_sha256'][0]
        _, lineage_yaml, _, _ = self._build_clean_test_dataset(
            write_manifest=True,
            manifest_rows=[{
                'image': 'synthetic_test.png',
                'split': 'test',
                'sha256_source_image': protected_sample_hash,
            }],
        )
        with patch.object(evaluation, 'load_model') as loader, \
             self.assertRaisesRegex(ValueError, 'history_catalog_v1'):
            evaluation.evaluate(lineage_yaml, independent_test=True)
        loader.assert_not_called()

    def test_evaluate_cli_and_test_entrypoint_support_independent_test_flag(self):
        fake_res = {'mAP50': 0.25, 'mAP50_95': 0.08}
        with patch.object(eval_script, 'evaluate', return_value=(self.root, fake_res)) as eval_mock:
            eval_script.main(['--data', str(self.root / 'data.yaml'), '--independent-test'])
        eval_mock.assert_called_once_with(str(self.root / 'data.yaml'), None, independent_test=True)

        with patch.object(eval_script, 'evaluate', return_value=(self.root, fake_res)) as eval_mock:
            eval_script.main(['--data', str(self.root / 'data.yaml')])
        eval_mock.assert_called_once_with(str(self.root / 'data.yaml'), None)

        r = subprocess.run(
            [sys.executable, '-B', str(TEST_DIR / 'main.py'), 'evaluate', '--help'],
            cwd=WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('--independent-test', r.stdout)
        self.assertNotIn('Traceback', r.stderr)


class ControlledPromotionCliTests(FixtureCase):
    def _prepare_isolated_workspace(self, *, register_candidate=True, compatible=True, loadable=True):
        cfg_path = self.root / '01_code/config/project.json'
        report_path = self.root / '02_test/reports/SELECTED_MODEL.json'
        inventory_path = self.root / '02_test/reports/CHECKPOINT_INVENTORY.json'
        registry_path = self.root / '01_code/config/trained_models.json'
        models_dir = self.root / '01_code/models'
        outputs_dir = self.root / '01_code/outputs'
        for d in (cfg_path.parent, report_path.parent, models_dir, outputs_dir):
            d.mkdir(parents=True, exist_ok=True)

        current_ckpt = models_dir / 'selected_current.pt'
        current_ckpt.write_bytes(b'synthetic-current-selected-checkpoint-v1')
        current_sha = sha256(current_ckpt)

        cand_ckpt = models_dir / 'candidate_promoted.pt'
        cand_ckpt.write_bytes(b'synthetic-candidate-checkpoint-v2')
        cand_sha = sha256(cand_ckpt)

        project_cfg = {
            'project_root': str(self.root / '01_code'),
            'device': 'cpu',
            'threads': 2,
            'training_enabled': False,
            'dataset_materialization_enabled': False,
            'external_pretrained_allowed': False,
            'selected_model': str(current_ckpt),
            'selected_sha256': current_sha,
            'workers': 0,
            'amp': False,
        }
        selected_report = {
            'status': 'validation_selected_not_production_certified',
            'model': str(current_ckpt),
            'sha256': current_sha,
            'names': list(NAMES),
            'test_independent': False,
            'fine_tuning_started': False,
        }
        cfg_bytes = (json.dumps(project_cfg, indent=2) + '\n').encode('utf-8')
        report_bytes = (json.dumps(selected_report, indent=2) + '\n').encode('utf-8')
        cfg_path.write_bytes(cfg_bytes)
        report_path.write_bytes(report_bytes)
        inventory_path.write_text(json.dumps([{'sha256': current_sha, 'loadable': True, 'compatible': True}]), encoding='utf-8')

        reg_entries = []
        if register_candidate:
            reg_entries.append({
                'id': 'cand_run_01',
                'path': str(cand_ckpt),
                'sha256': cand_sha,
                'loadable': loadable,
                'compatible': compatible,
                'task': 'detect',
                'nc': 5,
                'names': list(NAMES),
            })
        registry_path.write_text(json.dumps(reg_entries, indent=2), encoding='utf-8')

        data_yaml = str(self.root / '04_datasets/clean/indep_test/data.yaml')
        return {
            'cfg_path': cfg_path,
            'report_path': report_path,
            'cfg_bytes': cfg_bytes,
            'report_bytes': report_bytes,
            'current_ckpt': current_ckpt,
            'current_sha': current_sha,
            'cand_ckpt': cand_ckpt,
            'cand_sha': cand_sha,
            'data_yaml': data_yaml,
            'outputs_dir': outputs_dir,
        }

    def _write_decision(self, env, name='QUALITY_DECISION.json', split='test', **overrides):
        base = _eval_block(
            env['current_ckpt'], env['current_sha'], env['data_yaml'],
            mp=0.12, mr=0.30, m50=0.09, m95=0.022,
            class_ap50s=[0.04, 0.08, 0.15, 0.01, 0.17],
            split=split,
        )
        cand = _eval_block(
            env['cand_ckpt'], env['cand_sha'], env['data_yaml'],
            mp=0.38, mr=0.48, m50=0.22, m95=0.075,
            class_ap50s=[0.12, 0.14, 0.20, 0.09, 0.21],
            split=split,
        )
        kwargs = {
            'execution_completed': True,
            'checkpoint_compatible': True,
            'selected_model': str(env['current_ckpt']),
            'selected_sha256': env['current_sha'],
            'evaluation_scope': 'independent final test',
            'independent_test': True,
            'explicit_human_promotion_approved': True,
            'dataset_manifest_sha256': '5' * 64,
            'evaluation_evidence_sha256': '1' * 64,
            'baseline_evaluation_result_sha256': '3' * 64,
            'candidate_evaluation_result_sha256': '4' * 64,
            'independent_test_manifest_sha256': '2' * 64,
            'approval_evidence': {
                'approved_by': 'technical_manager',
                'approved_utc': '2026-12-05T02:30:00+00:00',
                'decision_reference': 'PROMO-WP06-001',
                'candidate_sha256': env['cand_sha'],
            },
        }
        if 'cand_override' in overrides:
            cand = overrides.pop('cand_override')
        kwargs.update(overrides)
        decision = evaluate_quality_gate(base, cand, **kwargs)
        p = self.root / name
        p.write_text(json.dumps(decision, indent=2), encoding='utf-8')
        return p, decision

    def _fake_cpu_loader(self, cand_ckpt):
        fake_param = SimpleNamespace(device=SimpleNamespace(type='cpu'))
        fake_model = SimpleNamespace(
            names={i: n for i, n in enumerate(NAMES)},
            task='detect',
            model=SimpleNamespace(yaml={'nc': 5}, parameters=lambda: [fake_param]),
        )
        return Mock(return_value=(fake_model, cand_ckpt))

    def test_blocked_decisions_fail_closed_in_dry_run_with_nonzero_exit_and_zero_writes(self):
        env = self._prepare_isolated_workspace()
        loader = self._fake_cpu_loader(env['cand_ckpt'])

        # 1. QA_FAILED (worse metrics)
        bad_cand = _eval_block(
            env['cand_ckpt'], env['cand_sha'], env['data_yaml'],
            mp=0.02, mr=0.03, m50=0.015, m95=0.004,
            class_ap50s=[0.005, 0.05, 0.007, 0.002, 0.005],
            split='test',
        )
        p_fail, d_fail = self._write_decision(env, 'd_qa_failed.json', cand_override=bad_cand)
        self.assertEqual(d_fail['quality_state'], 'QA_FAILED')

        # 2. QA_PASSED_VALIDATION_ONLY (independent_test=False, split='val')
        p_val_only, d_val = self._write_decision(
            env, 'd_val_only.json', split='val',
            independent_test=False, explicit_human_promotion_approved=False,
        )
        self.assertEqual(d_val['quality_state'], 'QA_PASSED_VALIDATION_ONLY')

        # 3. Missing explicit human approval
        p_no_approval, _ = self._write_decision(env, 'd_no_approval.json', explicit_human_promotion_approved=False, approval_evidence=None)

        # 4. Missing GAP-C3 baseline/candidate eval SHA
        p_missing_c3, _ = self._write_decision(
            env, 'd_missing_c3.json',
            baseline_evaluation_result_sha256=None,
            candidate_evaluation_result_sha256=None,
        )

        for label, dpath in (
            ('QA_FAILED', p_fail),
            ('QA_PASSED_VALIDATION_ONLY', p_val_only),
            ('missing_approval', p_no_approval),
            ('missing_gap_c3', p_missing_c3),
        ):
            with self.subTest(case=label):
                buf = io.StringIO()
                with patch.object(promote_model, 'DEFAULT_ROOT', self.root), \
                     patch.object(promote_model, 'load_model', loader), \
                     redirect_stdout(buf):
                    rc = promote_model.main(['--decision', str(dpath), '--dry-run'])
                self.assertEqual(rc, 2)
                payload = json.loads(buf.getvalue())
                self.assertFalse(payload['eligible'])
                self.assertFalse(payload['promoted'])
                self.assertEqual(env['cfg_path'].read_bytes(), env['cfg_bytes'])
                self.assertEqual(env['report_path'].read_bytes(), env['report_bytes'])
                self.assertEqual(list(env['outputs_dir'].iterdir()), [])
        loader.assert_not_called()

    def test_unregistered_candidate_or_mismatched_live_config_blocked(self):
        env_unreg = self._prepare_isolated_workspace(register_candidate=False)
        p_ok, _ = self._write_decision(env_unreg, 'd_unreg.json')
        with self.assertRaisesRegex(PermissionError, 'not registered'):
            promote_model.verify_promotion(p_ok, root=self.root, loader=self._fake_cpu_loader(env_unreg['cand_ckpt']))

        env_drift = self._prepare_isolated_workspace(register_candidate=True)
        p_ok2, _ = self._write_decision(env_drift, 'd_drift.json')
        drifted_report = json.loads(env_drift['report_path'].read_text(encoding='utf-8-sig'))
        drifted_report['sha256'] = 'f' * 64
        env_drift['report_path'].write_text(json.dumps(drifted_report), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'disagree'):
            promote_model.verify_promotion(p_ok2, root=self.root, loader=self._fake_cpu_loader(env_drift['cand_ckpt']))

    def test_dry_run_passes_with_zero_writes_and_execute_promotes_atomically_with_backups_and_receipt(self):
        env = self._prepare_isolated_workspace()
        dpath, _ = self._write_decision(env, 'd_eligible.json')
        loader = self._fake_cpu_loader(env['cand_ckpt'])

        # 1. --dry-run (and default without --execute) exits 0 with zero mutations
        buf = io.StringIO()
        with patch.object(promote_model, 'DEFAULT_ROOT', self.root), \
             patch.object(promote_model, 'load_model', loader), \
             redirect_stdout(buf):
            rc = promote_model.main(['--decision', str(dpath)])
        self.assertEqual(rc, 0)
        dry_summary = json.loads(buf.getvalue())
        self.assertEqual(dry_summary['mode'], 'dry_run')
        self.assertTrue(dry_summary['eligible'])
        self.assertTrue(all(dry_summary['checks'].values()))
        self.assertEqual(env['cfg_path'].read_bytes(), env['cfg_bytes'])
        self.assertEqual(env['report_path'].read_bytes(), env['report_bytes'])
        self.assertEqual(list(env['outputs_dir'].iterdir()), [])

        # 2. --execute creates backups, atomically updates project.json & SELECTED_MODEL.json, writes receipt
        buf_exec = io.StringIO()
        with patch.object(promote_model, 'DEFAULT_ROOT', self.root), \
             patch.object(promote_model, 'load_model', loader), \
             redirect_stdout(buf_exec):
            rc_exec = promote_model.main(['--decision', str(dpath), '--execute'])
        self.assertEqual(rc_exec, 0)
        receipt = json.loads(buf_exec.getvalue())
        self.assertTrue(receipt['promoted'])
        self.assertEqual(receipt['previous_selected_sha256'], env['current_sha'])
        self.assertEqual(receipt['new_selected_sha256'], env['cand_sha'])

        receipt_file = Path(receipt['receipt_path'])
        self.assertTrue(receipt_file.is_file())
        self.assertTrue(receipt_file.parent.name.startswith('promote_'))
        backup_proj = Path(receipt['backups']['project_json']['path'])
        backup_rep = Path(receipt['backups']['selected_model_json']['path'])
        self.assertEqual(backup_proj.read_bytes(), env['cfg_bytes'])
        self.assertEqual(backup_rep.read_bytes(), env['report_bytes'])

        updated_cfg = json.loads(env['cfg_path'].read_text(encoding='utf-8-sig'))
        updated_rep = json.loads(env['report_path'].read_text(encoding='utf-8-sig'))
        self.assertEqual(Path(updated_cfg['selected_model']).resolve(), env['cand_ckpt'].resolve())
        self.assertEqual(updated_cfg['selected_sha256'], env['cand_sha'])
        self.assertFalse(updated_cfg['training_enabled'])
        self.assertEqual(Path(updated_rep['model']).resolve(), env['cand_ckpt'].resolve())
        self.assertEqual(updated_rep['sha256'], env['cand_sha'])
        self.assertEqual(updated_rep['previous_sha256'], env['current_sha'])
        self.assertTrue(updated_rep['test_independent'])

        # 3. Rollback integrity: restoring backups byte-for-byte recovers original hashes
        env['cfg_path'].write_bytes(backup_proj.read_bytes())
        env['report_path'].write_bytes(backup_rep.read_bytes())
        self.assertEqual(env['cfg_path'].read_bytes(), env['cfg_bytes'])
        self.assertEqual(env['report_path'].read_bytes(), env['report_bytes'])

    def test_execute_rolls_back_project_json_if_selected_model_write_fails(self):
        env = self._prepare_isolated_workspace()
        dpath, _ = self._write_decision(env, 'd_atomic_rollback.json')
        loader = self._fake_cpu_loader(env['cand_ckpt'])
        real_atomic = promote_model._atomic_write_bytes
        calls = [0]

        def fail_second_write(path, payload):
            calls[0] += 1
            if calls[0] == 2:
                raise OSError('simulated SELECTED_MODEL.json write error')
            return real_atomic(path, payload)

        with patch.object(promote_model, '_atomic_write_bytes', side_effect=fail_second_write):
            with self.assertRaisesRegex(OSError, 'simulated SELECTED_MODEL.json write error'):
                promote_model.promote_model(dpath, execute=True, root=self.root, loader=loader)

        self.assertEqual(env['cfg_path'].read_bytes(), env['cfg_bytes'])
        self.assertEqual(env['report_path'].read_bytes(), env['report_bytes'])

    def test_promote_cli_help_wired_in_code_main(self):
        for cmd in (
            [sys.executable, '-B', str(CODE_DIR / 'main.py'), 'promote', '--help'],
            [sys.executable, '-B', '-m', 'scripts.promote_model', '--help'],
        ):
            with self.subTest(cmd=cmd):
                r = subprocess.run(
                    cmd,
                    cwd=CODE_DIR if '-m' in cmd else WORKSPACE_ROOT,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn('--decision', r.stdout)
                self.assertIn('--dry-run', r.stdout)
                self.assertIn('--execute', r.stdout)
                self.assertNotIn('Traceback', r.stderr)
