"""Comprehensive regression tests for WP-05 fine-tune hyperparameters, staging cleanup, and unified runner."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import json
import os
import shutil
import subprocess
import sys
import tempfile

from tests.support import FixtureCase
from core import models, runtime
from core.dataset import label_path
from core.review import create_session, export_manifest, save_decision
from core.runtime import CLEAN_DATASETS_DIR, CODE_DIR, NAMES, WORKSPACE_ROOT, load_config, read_json, sha256
from core.train_monitor import TRAINING_LOCK_FILENAME, training_lifecycle_lock
from scripts import run_finetune_experiment as exp_runner
from scripts import train


def _locked_eval_cfg():
    return {
        'imgsz': 416,
        'conf': 0.001,
        'iou': 0.7,
        'device': 'cpu',
        'batch': 4,
        'workers': 0,
        'split': 'val',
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


def _make_eval_result(checkpoint, ckpt_sha, data_yaml, mp, mr, m50, m95, class_ap50s):
    return {
        'checkpoint': str(checkpoint),
        'sha256': ckpt_sha,
        'data_yaml': str(data_yaml),
        'scope': 'model-selection validation; NOT independent test',
        'independent_test': False,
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
        'config': _locked_eval_cfg(),
    }


class FineTuneHyperparameterValidationTests(FixtureCase):
    def _dummy_plan(self, overrides=None):
        plan = train.build_training_plan(epochs=10, patience=3, overrides=overrides)
        plan['data'] = str(self.root / 'synthetic.yaml')
        plan['data_gate'] = {'passed': True, 'frozen_inputs': {}}
        return plan

    def test_freeze_and_optional_ultralytics_params_forwarded_when_valid(self):
        overrides = {
            'batch': 4,
            'nbs': 16,
            'lr0': 0.0005,
            'warmup_bias_lr': 0.0001,
            'warmup_epochs': 2.0,
            'freeze': 11,
            'scale': 0.5,
            'translate': 0.1,
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'lrf': 0.05,
        }
        plan = self._dummy_plan(overrides=overrides)
        kwargs = train.training_kwargs(plan, self.root / 'fit_run')

        self.assertEqual(kwargs['batch'], 4)
        self.assertEqual(kwargs['nbs'], 16)
        self.assertAlmostEqual(kwargs['lr0'], 0.0005)
        self.assertAlmostEqual(kwargs['warmup_bias_lr'], 0.0001)
        self.assertAlmostEqual(kwargs['warmup_epochs'], 2.0)
        self.assertEqual(kwargs['freeze'], 11)
        self.assertAlmostEqual(kwargs['scale'], 0.5)
        self.assertAlmostEqual(kwargs['translate'], 0.1)
        self.assertAlmostEqual(kwargs['hsv_h'], 0.015)
        self.assertAlmostEqual(kwargs['hsv_s'], 0.7)
        self.assertAlmostEqual(kwargs['hsv_v'], 0.4)
        self.assertAlmostEqual(kwargs['lrf'], 0.05)
        # Locked invariants remain strictly preserved
        self.assertEqual(kwargs['device'], 'cpu')
        self.assertEqual(kwargs['workers'], 0)
        self.assertIs(kwargs['amp'], False)
        self.assertIs(kwargs['cache'], False)
        self.assertEqual(kwargs['fliplr'], 0.0)
        self.assertEqual(kwargs['flipud'], 0.0)
        self.assertEqual(kwargs['mosaic'], 0.0)
        self.assertEqual(kwargs['mixup'], 0.0)
        self.assertIs(kwargs['resume'], False)
        self.assertEqual(kwargs['seed'], 42)
        self.assertIs(kwargs['deterministic'], True)
        self.assertEqual(kwargs['optimizer'], 'AdamW')

    def test_freeze_zero_and_none_accepted_while_invalid_freeze_rejected(self):
        plan_zero = self._dummy_plan(overrides={'freeze': 0})
        self.assertEqual(train.training_kwargs(plan_zero, self.root / 'f0')['freeze'], 0)

        plan_none = self._dummy_plan(overrides={'freeze': None})
        self.assertNotIn('freeze', train.training_kwargs(plan_none, self.root / 'fn'))

        for bad_freeze in (12, -1, True, False, 10.0, '10'):
            with self.subTest(bad_freeze=bad_freeze), self.assertRaises(ValueError):
                train.build_training_plan(epochs=10, patience=3, overrides={'freeze': bad_freeze})

    def test_invalid_hyperparameter_overrides_and_locked_keys_rejected(self):
        bad_override_cases = [
            {'batch': 0},
            {'batch': 9},
            {'batch': True},
            {'batch': 2.0},
            {'batch': None},
            {'nbs': 0},
            {'nbs': 65},
            {'nbs': True},
            {'nbs': None},
            {'scale': -0.01},
            {'scale': 0.91},
            {'scale': True},
            {'scale': float('nan')},
            {'scale': None},
            {'translate': -0.1},
            {'translate': 0.51},
            {'translate': False},
            {'hsv_h': -0.01},
            {'hsv_h': 1.01},
            {'hsv_s': float('inf')},
            {'hsv_v': True},
            {'lrf': 0.0},
            {'lrf': -0.1},
            {'lrf': 1.01},
            {'lrf': True},
            {'lr0': 0.0},
            {'lr0': 0.02},
            {'warmup_bias_lr': 0.001, 'lr0': 0.0003},
            {'warmup_epochs': 5.5},
            # Locked or unknown overrides must fail closed
            {'fliplr': 0.5},
            {'flipud': 0.5},
            {'mosaic': 1.0},
            {'mixup': 0.2},
            {'device': 'cuda:0'},
            {'workers': 4},
            {'amp': True},
            {'resume': True},
            {'seed': 7},
            {'optimizer': 'SGD'},
            {'unknown_param': 123},
        ]
        for ov in bad_override_cases:
            with self.subTest(overrides=ov), self.assertRaises(ValueError):
                train.build_training_plan(epochs=10, patience=3, overrides=ov)

    def test_no_overrides_keeps_exact_backward_compatible_defaults(self):
        plan = self._dummy_plan(overrides=None)
        self.assertNotIn('overrides', plan)
        kwargs = train.training_kwargs(plan, self.root / 'compat')
        self.assertEqual(kwargs['batch'], 2)
        self.assertEqual(kwargs['nbs'], 4)
        self.assertEqual(kwargs['lr0'], 0.0003)
        for opt_key in ('freeze', 'scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'lrf'):
            self.assertNotIn(opt_key, kwargs)

    def test_opt_in_allow_mosaic_and_erasing_forwarding_preserves_fliplr_lock(self):
        opt_ov = {'mosaic': 0.30, 'close_mosaic': 8, 'erasing': 0.15, 'cos_lr': True, 'weight_decay': 0.001}
        # Without allow_mosaic=True every opt-in key fails closed
        for k, v in opt_ov.items():
            with self.subTest(locked_key=k), self.assertRaises(ValueError):
                train.build_training_plan(epochs=10, patience=3, overrides={k: v})

        # With allow_mosaic=True calibrated keys forward cleanly while fliplr/flipud/mixup stay locked at 0.0
        plan = train.build_training_plan(epochs=20, patience=7, overrides=opt_ov, allow_mosaic=True)
        plan['data'] = str(self.root / 'synthetic.yaml')
        plan['data_gate'] = {'passed': True, 'frozen_inputs': {}}
        self.assertIs(plan.get('allow_mosaic'), True)
        kwargs = train.training_kwargs(plan, self.root / 'opt_mosaic')
        self.assertAlmostEqual(kwargs['mosaic'], 0.30)
        self.assertEqual(kwargs['close_mosaic'], 8)
        self.assertAlmostEqual(kwargs['erasing'], 0.15)
        self.assertIs(kwargs['cos_lr'], True)
        self.assertAlmostEqual(kwargs['weight_decay'], 0.001)
        self.assertEqual(kwargs['fliplr'], 0.0)
        self.assertEqual(kwargs['flipud'], 0.0)
        self.assertEqual(kwargs['mixup'], 0.0)
        hparams = exp_runner.collect_effective_hyperparameters(plan, threads=2)
        self.assertIs(hparams['allow_mosaic'], True)
        self.assertAlmostEqual(hparams['mosaic'], 0.30)
        self.assertEqual(hparams['close_mosaic'], 8)
        self.assertAlmostEqual(hparams['erasing'], 0.15)

        # Even with allow_mosaic=True, fliplr/flipud/mixup and out-of-range/non-bool values are rejected
        for bad_ov in (
            {'mosaic': 0.3, 'fliplr': 0.5},
            {'mosaic': 0.3, 'flipud': 0.1},
            {'mosaic': 0.3, 'mixup': 0.1},
            {'mosaic': 0.6},
            {'erasing': 0.6},
            {'close_mosaic': -1},
            {'cos_lr': 1},
            {'weight_decay': 0.2},
        ):
            with self.subTest(bad_ov=bad_ov), self.assertRaises(ValueError):
                train.build_training_plan(epochs=10, patience=3, overrides=bad_ov, allow_mosaic=True)
        with self.assertRaises(ValueError):
            train.build_training_plan(epochs=10, patience=3, overrides={'mosaic': 0.2}, allow_mosaic=1)

        # CLI parser leaves --cos-lr as None when omitted and extracts all 5 keys when supplied
        default_args = exp_runner.build_parser().parse_args(['--data', 'E:/Mo_Hinh_Train/04_datasets/clean/val_5classes/data.yaml', '--check'])
        self.assertIsNone(default_args.cos_lr)
        self.assertIsNone(exp_runner._extract_overrides(default_args))
        full_args = exp_runner.build_parser().parse_args([
            '--data', 'E:/Mo_Hinh_Train/04_datasets/clean/val_5classes/data.yaml',
            '--allow-mosaic', '--mosaic', '0.30', '--close-mosaic', '8', '--erasing', '0.15', '--cos-lr', '--weight-decay', '0.001', '--check',
        ])
        self.assertEqual(exp_runner._extract_overrides(full_args), opt_ov)


class StagingCleanupTests(FixtureCase):
    def _build_staging_plan(self):
        img_tr, lbl_tr = self.pair(split='train', name='tr0')
        img_va, lbl_va = self.pair(split='val', name='va0', color=(140, 50, 40))
        data = self.yaml(train='train/images', val='val/images')
        frozen = {str(p): sha256(p) for p in (data, img_tr, lbl_tr, img_va, lbl_va)}
        gate = {'passed': True, 'frozen_inputs': frozen}
        return data, gate

    def _run_execute(self, *, train_side_effect, keep_staged_inputs=False, overrides=None):
        data, gate = self._build_staging_plan()
        ckpt = self.root / 'pilot.pt'
        ckpt.write_bytes(b'synthetic-pilot-ckpt-bytes')
        isolated_clean = self.root / 'isolated_clean'
        run_dir = self.root / 'train_20261205_000000_000001_UTC'
        original_load = train.load_config

        def enabled_load(name):
            cfg = original_load(name)
            return dict(cfg, training_enabled=True) if name == 'project' else cfg

        observed_staged_during_train = {}

        def fake_train(**kwargs):
            staged_yaml = Path(kwargs['data'])
            observed_staged_during_train['exists'] = staged_yaml.is_file()
            observed_staged_during_train['staged_root'] = staged_yaml.parent
            observed_staged_during_train['kwargs'] = dict(kwargs)
            return train_side_effect(**kwargs)

        fake_model = SimpleNamespace(train=Mock(side_effect=fake_train))
        with patch.object(runtime, 'CLEAN_DATASETS_DIR', isolated_clean), \
             patch.object(train, 'load_config', side_effect=enabled_load), \
             patch.object(train, 'checkpoint_path', return_value=ckpt), \
             patch.object(train, 'training_data_gate', return_value=gate), \
             patch.object(train, 'load_model', return_value=(fake_model, ckpt)), \
             patch.object(train, 'new_run', return_value=run_dir):
            plan = train.build_training_plan(data, 5, 2, overrides=overrides)
            try:
                out = train.execute_training(
                    plan,
                    authorized=True,
                    isolate_inputs=True,
                    keep_staged_inputs=keep_staged_inputs,
                )
                return out, observed_staged_during_train, isolated_clean / '_training_runtime' / run_dir.name
            except Exception as exc:
                return exc, observed_staged_during_train, isolated_clean / '_training_runtime' / run_dir.name

    def test_isolate_inputs_auto_cleans_staging_dir_on_success(self):
        out, observed, staged_root = self._run_execute(
            train_side_effect=lambda **kw: 'OK',
            keep_staged_inputs=False,
            overrides={'batch': 4, 'freeze': 11, 'scale': 0.4},
        )
        run_dir, result = out
        self.assertEqual(result, 'OK')
        self.assertTrue(observed['exists'])
        self.assertEqual(observed['staged_root'].resolve(), staged_root.resolve())
        self.assertEqual(observed['kwargs']['batch'], 4)
        self.assertEqual(observed['kwargs']['freeze'], 11)
        self.assertAlmostEqual(observed['kwargs']['scale'], 0.4)
        self.assertFalse(staged_root.exists(), 'Staged _training_runtime/<run> must be removed on success')
        saved_kwargs = json.loads((run_dir / 'ACTUAL_TRAINING_KWARGS.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(saved_kwargs['freeze'], 11)
        self.assertEqual(saved_kwargs['batch'], 4)

    def test_isolate_inputs_auto_cleans_staging_dir_on_exception(self):
        def boom(**kw):
            raise RuntimeError('simulated training crash')

        exc, observed, staged_root = self._run_execute(train_side_effect=boom, keep_staged_inputs=False)
        self.assertIsInstance(exc, RuntimeError)
        self.assertIn('simulated training crash', str(exc))
        self.assertTrue(observed['exists'])
        self.assertFalse(staged_root.exists(), 'Staged _training_runtime/<run> must be removed on exception')

    def test_keep_staged_inputs_true_retains_staging_dir(self):
        out, observed, staged_root = self._run_execute(
            train_side_effect=lambda **kw: 'OK',
            keep_staged_inputs=True,
        )
        self.assertEqual(out[1], 'OK')
        self.assertTrue(observed['exists'])
        self.assertTrue(staged_root.is_dir(), 'keep_staged_inputs=True should retain staged copy')


class UnifiedExperimentRunnerTests(FixtureCase):
    def _build_reviewed_clean_dataset(self, *, val_count_per_class=1):
        """Create a real reviewed 5-class dataset inside 04_datasets/clean with non-122 val count."""
        import numpy as np
        import yaml
        from PIL import Image

        temp_clean = tempfile.TemporaryDirectory(prefix='unittest_wp05_', dir=CLEAN_DATASETS_DIR)
        self.addCleanup(temp_clean.cleanup)
        base = Path(temp_clean.name).resolve()

        intake_rows = []
        target_classes = {}
        seed = 500
        specs = [
            ('train', (0, 1, 2, 3, 4), 'train_candidate'),
            ('val', tuple(cid for cid in range(5) for _ in range(val_count_per_class)), 'validation'),
        ]
        for split, classes, orig_role in specs:
            img_dir = base / split / 'images'
            lbl_dir = base / split / 'labels'
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for idx, cid in enumerate(classes):
                seed += 41
                img_path = img_dir / f'{split}_c{cid}_{idx}.png'
                arr = np.random.default_rng(seed).integers(0, 256, (64, 64, 3), dtype=np.uint8)
                Image.fromarray(arr).save(img_path)
                target_classes[str(img_path.resolve())] = cid
                intake_rows.append({
                    'image': str(img_path),
                    'dataset_id': 'synthetic_wp05_v1',
                    'source_id': 'synthetic_wp05_source',
                    'session_id': f'sess_{split}_wp05',
                    'group_id': f'grp_{split}_wp05',
                    'scene_id': f'scene_{split}_wp05',
                    'person_ids': [f'p_{split}_{idx}'],
                    'split': split,
                    'original_role': orig_role,
                    'approved': False,
                    'training_accepted': False,
                })

        intake_path = base / 'intake_manifest.json'
        intake_path.write_text(json.dumps(intake_rows, indent=2), encoding='utf-8')
        session = create_session(intake_path)
        self.addCleanup(shutil.rmtree, session, ignore_errors=True)
        session_data = read_json(session / 'session.json')
        for rec in session_data['records']:
            cid = target_classes[str(Path(rec['image']).resolve())]
            kept = [{'object_id': 'b0001', 'class_id': cid, 'xyxy_px': [16.0, 16.0, 48.0, 48.0], 'action': 'keep'}]
            save_decision(
                session,
                rec['item_id'],
                kept,
                status='approved',
                reviewer='wp05_unit_reviewer',
                all_people_checked=True,
                people_count=1,
                notes='wp05 synthetic review',
            )
        exported = export_manifest(session)
        manifest_path = base / 'manifest.json'
        shutil.copyfile(exported, manifest_path)
        for row in read_json(manifest_path):
            shutil.copyfile(row['label'], label_path(row['image']))
        data_yaml = base / 'data.yaml'
        data_yaml.write_text(
            yaml.safe_dump({
                'path': str(base),
                'train': 'train/images',
                'val': 'val/images',
                'nc': 5,
                'names': list(NAMES),
            }),
            encoding='utf-8',
        )
        return base, data_yaml, manifest_path

    def _prepare_isolated_root(self, *, inference_override=None, config_override=None):
        cfg_path = self.root / '01_code/config/project.json'
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        selected_ckpt = self.root / '01_code/models/selected_mock.pt'
        selected_ckpt.parent.mkdir(parents=True, exist_ok=True)
        selected_ckpt.write_bytes(b'synthetic-selected-pilot-model-wp05')
        selected_sha = sha256(selected_ckpt)

        live_cfg = json.loads((CODE_DIR / 'config/project.json').read_text(encoding='utf-8-sig'))
        live_cfg['selected_model'] = str(selected_ckpt)
        live_cfg['selected_sha256'] = selected_sha
        live_cfg['training_enabled'] = False
        live_cfg['dataset_materialization_enabled'] = False
        if inference_override:
            live_cfg['inference'] = dict(live_cfg['inference'], **inference_override)
        if config_override:
            live_cfg.update(config_override)
        raw = (json.dumps(live_cfg, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
        cfg_path.write_bytes(raw)
        (self.root / '01_code/outputs').mkdir(parents=True, exist_ok=True)
        registry = self.root / '01_code/config/trained_models.json'
        return {
            'config_path': cfg_path,
            'original_bytes': raw,
            'cfg': live_cfg,
            'selected_ckpt': selected_ckpt,
            'selected_sha': selected_sha,
            'lock_dir': self.root / '01_code/outputs',
            'registry': registry,
        }

    def test_validate_live_project_config_allows_inference_tuning_and_blocks_tampered_security(self):
        env = self._prepare_isolated_root(inference_override={'conf': 0.35, 'iou': 0.5})
        raw, cfg = exp_runner.validate_live_project_config(env['config_path'])
        self.assertEqual(raw, env['original_bytes'])
        self.assertAlmostEqual(cfg['inference']['conf'], 0.35)
        self.assertAlmostEqual(cfg['inference']['iou'], 0.5)

        for label, bad in [
            ('training_enabled', {'training_enabled': True}),
            ('materialization_enabled', {'dataset_materialization_enabled': True}),
            ('gpu_device', {'device': 'cuda:0'}),
            ('workers_nonzero', {'workers': 2}),
            ('amp_true', {'amp': True}),
            ('external_pretrained', {'external_pretrained_allowed': True}),
            ('bad_threads', {'threads': 8}),
            ('sha_mismatch', {'selected_sha256': '0' * 64}),
        ]:
            with self.subTest(case=label):
                bad_env = self._prepare_isolated_root(config_override=bad)
                with self.assertRaises(ValueError):
                    exp_runner.validate_live_project_config(bad_env['config_path'])

    def test_dynamic_approval_method_and_limitations_for_human_batch_and_mixed(self):
        for case, rows, expected_method in [
            (
                'human_reviewed',
                [
                    {'review_decision': 'd1.json', 'rebox_required': False},
                    {'review_decision': 'd2.json', 'rebox_required': False},
                ],
                'human_reviewed',
            ),
            (
                'explicit_user_batch_confirmation',
                [
                    {'review_batch_file': 'b1.json', 'rebox_required': True, 'orientation_flag': 'orientation_ambiguous', 'review_blockers': ['flag_a']},
                ],
                'explicit_user_batch_confirmation',
            ),
            (
                'mixed',
                [
                    {'review_decision': 'd1.json'},
                    {'review_batch_file': 'b1.json', 'rebox_required': True, 'review_blockers': ['flag_b']},
                ],
                'mixed',
            ),
        ]:
            with self.subTest(case=case):
                ds_dir = self.root / f'ds_{case}'
                ds_dir.mkdir(parents=True, exist_ok=True)
                data_yaml = ds_dir / 'data.yaml'
                data_yaml.write_text('nc: 5\n', encoding='utf-8')
                (ds_dir / 'manifest.json').write_text(json.dumps(rows), encoding='utf-8')
                plan = {
                    'data_gate': {
                        'passed': True,
                        'checks': {'scene_group_independence_verified': case == 'human_reviewed'},
                        'scope': 'synthetic scope',
                    }
                }
                summary = exp_runner.derive_dataset_provenance_summary(data_yaml, plan)
                self.assertEqual(summary['approval_method'], expected_method)
                self.assertEqual(
                    summary['limitations']['scene_group_independence_verified'],
                    case == 'human_reviewed',
                )
                self.assertEqual(
                    summary['limitations']['source_rebox_flags_carried_forward'],
                    sum(1 for r in rows if r.get('rebox_required') is True),
                )

    def test_preflight_check_accepts_non_122_val_split_and_enforces_optional_expect_val(self):
        _, data_yaml, _ = self._build_reviewed_clean_dataset(val_count_per_class=1)  # 5 train, 5 val (not 122!)
        env = self._prepare_isolated_root(inference_override={'conf': 0.35, 'iou': 0.45})
        plan_out = self.root / 'train_plan_check'
        plan_out.mkdir()

        with patch.object(exp_runner, 'DEFAULT_ROOT', self.root), \
             patch.object(exp_runner, 'new_run', return_value=plan_out), \
             patch.object(train, 'checkpoint_path', return_value=env['selected_ckpt']), \
             patch.object(train, 'execute_training') as exec_mock:
            rc = exp_runner.main([
                '--data', str(data_yaml),
                '--epochs', '12',
                '--patience', '4',
                '--expect-train-images', '5',
                '--expect-val-images', '5',
                '--batch', '4',
                '--nbs', '16',
                '--freeze', '11',
                '--scale', '0.5',
                '--translate', '0.1',
                '--hsv-h', '0.015',
                '--hsv-s', '0.7',
                '--hsv-v', '0.4',
                '--lrf', '0.05',
                '--check',
            ])
        self.assertEqual(rc, 0)
        exec_mock.assert_not_called()
        # Live project.json untouched byte-for-byte
        self.assertEqual(env['config_path'].read_bytes(), env['original_bytes'])

        saved = json.loads((plan_out / 'plan.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(saved['train_images'], 5)
        self.assertEqual(saved['validation_images'], 5)
        self.assertEqual(saved['approval_method'], 'human_reviewed')
        self.assertTrue(saved['limitations']['scene_group_independence_verified'])
        self.assertEqual(saved['hyperparameters']['batch'], 4)
        self.assertEqual(saved['hyperparameters']['nbs'], 16)
        self.assertEqual(saved['hyperparameters']['freeze'], 11)
        self.assertAlmostEqual(saved['hyperparameters']['scale'], 0.5)
        self.assertAlmostEqual(saved['hyperparameters']['lrf'], 0.05)

        # Without --expect-val-images, non-122 val split still passes cleanly
        plan_out_2 = self.root / 'train_plan_check_2'
        plan_out_2.mkdir()
        with patch.object(exp_runner, 'DEFAULT_ROOT', self.root), \
             patch.object(exp_runner, 'new_run', return_value=plan_out_2), \
             patch.object(train, 'checkpoint_path', return_value=env['selected_ckpt']):
            self.assertEqual(exp_runner.main(['--data', str(data_yaml), '--check']), 0)

        # Explicit mismatched --expect-val-images fails clearly
        with patch.object(exp_runner, 'DEFAULT_ROOT', self.root), \
             patch.object(train, 'checkpoint_path', return_value=env['selected_ckpt']), \
             self.assertRaisesRegex(ValueError, 'Expected 122 validation images; got 5'):
            exp_runner.preflight_experiment(data=data_yaml, expect_val_images=122, root=self.root)

    def test_mocked_full_execute_run_restores_config_cleans_locks_and_emits_quality_decision(self):
        _, data_yaml, manifest_path = self._build_reviewed_clean_dataset(val_count_per_class=1)  # 5 train, 5 val
        env = self._prepare_isolated_root(inference_override={'conf': 0.35, 'iou': 0.5})
        attempt_dir = self.root / '01_code/outputs/finetune_experiment_20261205_000001_000000_UTC'
        attempt_dir.mkdir(parents=True)
        train_run_dir = self.root / '01_code/outputs/train_20261205_000002_000000_UTC'
        train_run_dir.mkdir(parents=True)
        isolated_clean = self.root / 'isolated_clean_exec'
        original_load_cfg = train.load_config
        captured_train_kwargs = {}

        def fake_train_load_config(name):
            if name == 'project':
                return json.loads(env['config_path'].read_text(encoding='utf-8-sig'))
            return original_load_cfg(name)

        def fake_model_train(**kwargs):
            captured_train_kwargs.update(kwargs)
            self.assertTrue(Path(kwargs['data']).is_file())
            self.assertTrue((env['lock_dir'] / TRAINING_LOCK_FILENAME).is_file())
            cur_cfg = json.loads(env['config_path'].read_text(encoding='utf-8-sig'))
            self.assertTrue(cur_cfg['training_enabled'])
            fit = Path(kwargs['project']) / kwargs['name']
            (fit / 'weights').mkdir(parents=True, exist_ok=True)
            (fit / 'weights/best.pt').write_bytes(b'synthetic-finetuned-best-wp05')
            (fit / 'results.csv').write_text('epoch,time,train/box_loss\n1,10,1.2\n2,20,1.0\n', encoding='utf-8')
            return 'FAKE_OK'

        fake_model = SimpleNamespace(
            train=Mock(side_effect=fake_model_train),
            to=Mock(),
            names={i: name for i, name in enumerate(NAMES)},
            model=SimpleNamespace(yaml={'nc': 5}),
        )

        eval_calls = [0]

        def fake_evaluate(eval_data_yaml, weights=None):
            eval_calls[0] += 1
            edir = self.root / f'eval_{eval_calls[0]}'
            edir.mkdir(parents=True, exist_ok=True)
            if weights is None:
                res = _make_eval_result(
                    env['selected_ckpt'],
                    env['selected_sha'],
                    eval_data_yaml,
                    0.12, 0.30, 0.09, 0.022,
                    [0.04, 0.08, 0.15, 0.01, 0.17],
                )
            else:
                res = _make_eval_result(
                    weights,
                    sha256(weights),
                    eval_data_yaml,
                    0.25, 0.40, 0.18, 0.055,
                    [0.12, 0.14, 0.20, 0.10, 0.22],
                )
            (edir / 'result.json').write_text(json.dumps(res), encoding='utf-8')
            return edir, res

        with patch.object(runtime, 'CLEAN_DATASETS_DIR', isolated_clean), \
             patch.object(exp_runner, 'DEFAULT_ROOT', self.root), \
             patch.object(exp_runner, 'new_run', return_value=attempt_dir), \
             patch.object(models, 'INTERNAL_REGISTRY', env['registry']), \
             patch.object(exp_runner.models, 'backend', return_value=lambda path, task='detect': fake_model), \
             patch.object(exp_runner.evaluation, 'evaluate', side_effect=fake_evaluate), \
             patch.object(train, 'load_config', side_effect=fake_train_load_config), \
             patch.object(train, 'checkpoint_path', return_value=env['selected_ckpt']), \
             patch.object(train, 'load_model', return_value=(fake_model, env['selected_ckpt'])), \
             patch.object(train, 'new_run', return_value=train_run_dir):
            rc = exp_runner.main([
                '--data', str(data_yaml),
                '--epochs', '10',
                '--patience', '3',
                '--batch', '4',
                '--nbs', '16',
                '--lr0', '0.0004',
                '--warmup-bias-lr', '0.0001',
                '--warmup-epochs', '1.5',
                '--freeze', '11',
                '--scale', '0.5',
                '--translate', '0.1',
                '--hsv-h', '0.015',
                '--hsv-s', '0.7',
                '--hsv-v', '0.4',
                '--lrf', '0.05',
                '--execute',
            ])

        self.assertEqual(rc, 0)
        # 1. project.json restored byte-for-byte & selected_model unchanged
        self.assertEqual(env['config_path'].read_bytes(), env['original_bytes'])
        # 2. 0 leftover locks & 0 leftover staged runtime dirs
        self.assertFalse((env['lock_dir'] / TRAINING_LOCK_FILENAME).exists())
        self.assertFalse((isolated_clean / '_training_runtime' / train_run_dir.name).exists())
        # 3. Hyperparameters forwarded to model.train
        self.assertEqual(captured_train_kwargs['batch'], 4)
        self.assertEqual(captured_train_kwargs['nbs'], 16)
        self.assertEqual(captured_train_kwargs['freeze'], 11)
        self.assertAlmostEqual(captured_train_kwargs['scale'], 0.5)
        self.assertAlmostEqual(captured_train_kwargs['translate'], 0.1)
        self.assertAlmostEqual(captured_train_kwargs['hsv_h'], 0.015)
        self.assertAlmostEqual(captured_train_kwargs['hsv_s'], 0.7)
        self.assertAlmostEqual(captured_train_kwargs['hsv_v'], 0.4)
        self.assertAlmostEqual(captured_train_kwargs['lrf'], 0.05)

        # 4. status.json and ACTUAL_TRAINING_KWARGS.json log all effective hyperparameters
        status = json.loads((attempt_dir / 'status.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(status['phase'], 'completed')
        self.assertTrue(status['execution_completed'])
        self.assertTrue(status['config_restored'])
        self.assertFalse(status['release_approved'])
        self.assertTrue(status['selected_model_unchanged'])
        self.assertEqual(status['approval_method'], 'human_reviewed')
        for key in ('batch', 'nbs', 'lr0', 'freeze', 'scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'lrf', 'imgsz', 'threads'):
            self.assertIn(key, status)
        actual_kwargs = json.loads((attempt_dir / 'ACTUAL_TRAINING_KWARGS.json').read_text(encoding='utf-8-sig'))
        for key in ('batch', 'nbs', 'lr0', 'freeze', 'scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'lrf', 'imgsz', 'threads'):
            self.assertIn(key, actual_kwargs)
        self.assertEqual(actual_kwargs['freeze'], 11)
        self.assertEqual(actual_kwargs['batch'], 4)
        self.assertEqual(actual_kwargs['threads'], env['cfg']['threads'])

        # 5. MODEL_COMPARISON.json dynamic provenance & non-122 scope
        comparison = json.loads((attempt_dir / 'MODEL_COMPARISON.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(comparison['approval_method'], 'human_reviewed')
        self.assertEqual(comparison['validation_images'], 5)
        self.assertIn('5-image', comparison['evaluation_scope'])
        self.assertTrue(comparison['known_label_quality_flags_carried_forward']['scene_group_independence_verified'])

        # 6. QUALITY_DECISION.json emitted & candidate registered without promoting selected_model
        decision = json.loads((attempt_dir / 'QUALITY_DECISION.json').read_text(encoding='utf-8-sig'))
        self.assertTrue(decision['execution_completed'])
        self.assertTrue(decision['checkpoint_compatible'])
        self.assertTrue(decision['quality_passed'])
        self.assertEqual(decision['quality_state'], 'QA_PASSED_VALIDATION_ONLY')
        self.assertFalse(decision['release_approved'])
        self.assertTrue(decision['selected_model_unchanged'])
        self.assertEqual(decision['dataset_manifest_sha256'], sha256(manifest_path))

        reg = json.loads(env['registry'].read_text(encoding='utf-8-sig'))
        self.assertEqual(len(reg), 1)
        self.assertTrue(reg[0]['quality_passed'])
        self.assertFalse(reg[0]['release_approved'])

    def test_execute_blocks_second_caller_and_restores_on_failure(self):
        _, data_yaml, _ = self._build_reviewed_clean_dataset(val_count_per_class=1)
        env = self._prepare_isolated_root()
        attempt_dir = self.root / '01_code/outputs/finetune_experiment_blocked'
        attempt_dir.mkdir(parents=True)

        with training_lifecycle_lock(env['lock_dir'], entrypoint='holder', phase='training'):
            with patch.object(exp_runner, 'DEFAULT_ROOT', self.root), \
                 patch.object(exp_runner, 'new_run', return_value=attempt_dir):
                with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                    exp_runner.execute_experiment(data=data_yaml, epochs=5, patience=2, root=self.root)
        self.assertEqual(env['config_path'].read_bytes(), env['original_bytes'])
        self.assertFalse((env['lock_dir'] / TRAINING_LOCK_FILENAME).exists())

        # Mid-run failure during training restores project.json byte-for-byte, cleans staging and lock
        attempt_fail = self.root / '01_code/outputs/finetune_experiment_midfail'
        attempt_fail.mkdir(parents=True)
        train_run_fail = self.root / '01_code/outputs/train_20261205_000009_000000_UTC'
        train_run_fail.mkdir(parents=True)
        isolated_clean_fail = self.root / 'isolated_clean_midfail'
        original_load_cfg = train.load_config

        def fake_load_cfg(name):
            if name == 'project':
                return json.loads(env['config_path'].read_text(encoding='utf-8-sig'))
            return original_load_cfg(name)

        def fake_baseline_eval(eval_data_yaml, weights=None):
            edir = self.root / 'eval_midfail'
            edir.mkdir(parents=True, exist_ok=True)
            res = _make_eval_result(
                env['selected_ckpt'], env['selected_sha'], eval_data_yaml,
                0.12, 0.30, 0.09, 0.022, [0.04, 0.08, 0.15, 0.01, 0.17],
            )
            (edir / 'result.json').write_text(json.dumps(res), encoding='utf-8')
            return edir, res

        failing_model = SimpleNamespace(train=Mock(side_effect=RuntimeError('mid-train interruption')))
        with patch.object(runtime, 'CLEAN_DATASETS_DIR', isolated_clean_fail), \
             patch.object(exp_runner, 'DEFAULT_ROOT', self.root), \
             patch.object(exp_runner, 'new_run', return_value=attempt_fail), \
             patch.object(exp_runner.evaluation, 'evaluate', side_effect=fake_baseline_eval), \
             patch.object(train, 'load_config', side_effect=fake_load_cfg), \
             patch.object(train, 'checkpoint_path', return_value=env['selected_ckpt']), \
             patch.object(train, 'load_model', return_value=(failing_model, env['selected_ckpt'])), \
             patch.object(train, 'new_run', return_value=train_run_fail):
            with self.assertRaisesRegex(RuntimeError, 'mid-train interruption'):
                exp_runner.execute_experiment(data=data_yaml, epochs=5, patience=2, root=self.root)

        self.assertEqual(env['config_path'].read_bytes(), env['original_bytes'])
        self.assertFalse((env['lock_dir'] / TRAINING_LOCK_FILENAME).exists())
        self.assertFalse((isolated_clean_fail / '_training_runtime' / train_run_fail.name).exists())
        fail_status = json.loads((attempt_fail / 'status.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(fail_status['phase'], 'failed')
        self.assertTrue(fail_status['config_restored'])
        self.assertFalse(fail_status['execution_completed'])
        self.assertFalse(fail_status['release_approved'])

    def test_cli_entrypoint_help_and_import_safety(self):
        for cmd in (
            [sys.executable, '-B', str(CODE_DIR / 'main.py'), 'finetune-run', '--help'],
            [sys.executable, '-B', '-m', 'scripts.run_finetune_experiment', '--help'],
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
                self.assertIn('--data', r.stdout)
                self.assertIn('--freeze', r.stdout)
                self.assertIn('--expect-val-images', r.stdout)
                self.assertNotIn('Traceback', r.stderr)
