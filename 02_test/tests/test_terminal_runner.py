"""Regression checks for the Terminal launcher, full-lifecycle lock (CODE-09), and quality gate (QUALITY-GATE-01)."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import json
import sys
from unittest.mock import Mock, patch
from tests.support import FixtureCase
from core.runtime import HOME, CODE_RUNS_DIR, NAMES, sha256, on_e, load_config
from core import models
from core.train_monitor import TRAINING_LOCK_FILENAME, TrainingLease, training_lifecycle_lock


def _resolve_runner_path():
    local = HOME / 'outputs/finetune_stable_20261126_073734_UTC/run_authorized_training.py'
    if local.is_file():
        return local
    selected = on_e(load_config('project')['selected_model'])
    fallback = selected.parents[1] / 'outputs/finetune_stable_20261126_073734_UTC/run_authorized_training.py'
    if fallback.is_file():
        return fallback
    return local


RUNNER = _resolve_runner_path()


def load_runner():
    runner = _resolve_runner_path()
    spec = importlib.util.spec_from_file_location('_terminal_runner_regression', runner)
    module = importlib.util.module_from_spec(spec)
    saved_sys_path = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_sys_path
    return module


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


class TerminalRunnerTests(FixtureCase):
    def test_import_does_not_setup_write_or_train(self):
        with patch('core.runtime.setup') as setup, patch('scripts.train.execute_training') as train:
            module = load_runner()
        setup.assert_not_called()
        train.assert_not_called()
        self.assertIsNone(module.RUN)
        self.assertIsNone(module.STATE)

    def test_each_attempt_preserves_earlier_plan_and_status(self):
        module = load_runner()
        historical = RUNNER.parent / 'status.json'
        historical_hash = sha256(historical)
        first = module.initialize_attempt()
        self.assertTrue(first.resolve().is_relative_to(CODE_RUNS_DIR.resolve()))
        (first / 'EXECUTION_PLAN.json').write_text('{"earlier": true}', encoding='utf-8')
        before = sha256(first / 'status.json'), sha256(first / 'EXECUTION_PLAN.json')
        second = module.initialize_attempt()
        self.assertTrue(second.resolve().is_relative_to(CODE_RUNS_DIR.resolve()))
        self.assertNotEqual(first, second)
        self.assertEqual(before, (sha256(first / 'status.json'), sha256(first / 'EXECUTION_PLAN.json')))
        self.assertEqual(sha256(historical), historical_hash)
        self.assertEqual(module.STATE, second / 'status.json')
        self.assertFalse(json.loads(module.STATE.read_text())['resume'])

    def test_json_formatting_is_allowed_but_real_config_change_is_rejected(self):
        module = load_runner()
        cfg = json.loads((HOME / 'config/project.json').read_text())
        expected = json.dumps(cfg).encode()
        module.verify_config_snapshot(json.dumps(cfg, sort_keys=True, indent=4).encode(), expected)
        for change in ({'device': 'cuda:0'}, {'training_enabled': True}, {'selected_sha256': 'bad'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                module.verify_config_snapshot(json.dumps(dict(cfg, **change)).encode(), expected)

    def test_reduced_cpu_budget_is_allowed_without_weakening_other_guards(self):
        module = load_runner()
        cfg = json.loads((HOME / 'config/project.json').read_text())
        expected = json.dumps(dict(cfg, threads=4)).encode()
        for threads in (1, 2, 3, 4):
            module.verify_config_snapshot(json.dumps(dict(cfg, threads=threads)).encode(), expected)
        for threads in (0, 5, True, 2.5):
            with self.subTest(threads=threads), self.assertRaises(ValueError):
                module.verify_config_snapshot(json.dumps(dict(cfg, threads=threads)).encode(), expected)
        with self.assertRaises(ValueError):
            module.verify_config_snapshot(json.dumps(dict(cfg, threads=2, training_enabled=True)).encode(), expected)

    def test_non_training_inference_updates_allowed_while_security_fields_remain_locked(self):
        module = load_runner()
        cfg = json.loads((HOME / 'config/project.json').read_text(encoding='utf-8-sig'))
        expected = json.dumps(cfg).encode('utf-8')
        updated = dict(cfg, inference=dict(cfg['inference'], conf=0.35, iou=0.5))
        module.verify_config_snapshot(json.dumps(updated).encode('utf-8'), expected)

        for bad in (
            {'workers': 4},
            {'amp': True},
            {'external_pretrained_allowed': True},
            {'dataset_materialization_enabled': True},
            {'selected_model': str(HOME / 'models/other.pt')},
            {'inference': dict(cfg['inference'], conf=1.5)},
            {'inference': dict(cfg['inference'], iou=0.0)},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                module.verify_config_snapshot(json.dumps(dict(cfg, **bad)).encode('utf-8'), expected)

    def test_custom_data_cli_supports_non_122_val_and_optional_expect_val_images(self):
        module = load_runner()
        with patch.object(module, 'setup'), patch.object(module.train, 'build_training_plan', return_value={}), \
             patch('core.dataset.images_in_split', side_effect=[['img'] * 50, ['val'] * 30]), \
             patch.object(module, 'new_run', return_value=self.root), patch.object(module, 'write_json'), \
             patch.object(module, 'run') as actual_training:
            self.assertEqual(
                0,
                module.cli(['--data', str(self.root / 'data.yaml'), '--expect-val-images', '30', '--check']),
            )
            actual_training.assert_not_called()
            self.assertEqual(module.VALIDATION_IMAGE_COUNT, 30)

        with patch.object(module, 'setup'), patch.object(module.train, 'build_training_plan', return_value={}), \
             patch('core.dataset.images_in_split', side_effect=[['img'] * 50, ['val'] * 30]), \
             patch.object(module, 'run') as actual_training:
            with self.assertRaises(SystemExit) as failure:
                module.cli(['--data', str(self.root / 'data.yaml'), '--expect-val-images', '122', '--check'])
            self.assertEqual(failure.exception.code, 2)
            actual_training.assert_not_called()

    def test_custom_data_run_derives_dynamic_approval_without_previous_acceptance_file(self):
        module = load_runner()
        env = self._prepare_isolated_runner_env()
        # Remove PREVIOUS files completely to prove CUSTOM_DATA does not rely on PREVIOUS snapshots
        (env['previous'] / 'status.json').unlink()
        (env['previous'] / 'DATASET_ACCEPTANCE.json').unlink()
        manifest_path = env['data_yaml'].parent / 'manifest.json'
        manifest_path.write_text(
            json.dumps([{'image': 'x.png', 'review_decision': 'dec_001.json', 'rebox_required': False}]),
            encoding='utf-8',
        )
        fake_train_run = self.root / '01_code/outputs/train_custom_dyn_wp05'
        (fake_train_run / 'fit/weights').mkdir(parents=True, exist_ok=True)
        (fake_train_run / 'fit/weights/best.pt').write_bytes(b'synthetic-custom-best')
        (fake_train_run / 'fit/results.csv').write_text('epoch,time,train/box_loss\n1,10,1.0\n', encoding='utf-8')
        fake_model = SimpleNamespace(
            to=Mock(),
            names={i: name for i, name in enumerate(NAMES)},
            model=SimpleNamespace(yaml={'nc': 5}),
        )

        def fake_train_load_config(name):
            if name == 'project':
                return json.loads(env['config'].read_text(encoding='utf-8-sig'))
            return load_config(name)

        eval_n = [0]

        def fake_evaluate(data_yaml, weights=None):
            eval_n[0] += 1
            edir = self.root / f'eval_custom_{eval_n[0]}'
            edir.mkdir(parents=True, exist_ok=True)
            ckpt = env['cfg_obj']['selected_model'] if weights is None else weights
            ckpt_sha = env['cfg_obj']['selected_sha256'] if weights is None else sha256(weights)
            res = _make_eval_result(ckpt, ckpt_sha, data_yaml, 0.12, 0.30, 0.09, 0.022, [0.05, 0.08, 0.15, 0.01, 0.16])
            (edir / 'result.json').write_text(json.dumps(res), encoding='utf-8')
            return edir, res

        with patch.object(module, 'ROOT', self.root), \
             patch.object(module, 'BASE', env['base']), \
             patch.object(module, 'PREVIOUS', env['previous']), \
             patch.object(module, 'DATA', env['data_yaml']), \
             patch.object(module, 'CUSTOM_DATA', True), \
             patch.object(module, 'VALIDATION_IMAGE_COUNT', 40), \
             patch.object(models, 'INTERNAL_REGISTRY', env['registry']), \
             patch.object(module.train, 'load_config', side_effect=fake_train_load_config), \
             patch.object(
                 module.train,
                 'build_training_plan',
                 return_value={'data_gate': {'frozen_inputs': {}, 'checks': {'scene_group_independence_verified': True}}},
             ), \
             patch.object(module.train, 'execute_training', return_value=(fake_train_run, 'OK')), \
             patch.object(module.models, 'backend', return_value=lambda path, task='detect': fake_model), \
             patch.object(module.evaluation, 'evaluate', side_effect=fake_evaluate):
            module.run()

        comp = json.loads((module.RUN / 'MODEL_COMPARISON.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(comp['approval_method'], 'human_reviewed')
        self.assertIn('40-image', comp['evaluation_scope'])
        self.assertTrue(comp['known_label_quality_flags_carried_forward']['scene_group_independence_verified'])
        self.assertEqual(env['config'].read_bytes(), env['original'])

    def _prepare_isolated_runner_env(self):
        config = self.root / '01_code/config/project.json'
        config.parent.mkdir(parents=True, exist_ok=True)
        original = (HOME / 'config/project.json').read_bytes()
        config.write_bytes(original)
        cfg_obj = json.loads(original.decode('utf-8-sig'))
        base = self.root / 'preparation'
        (base / 'code_backup').mkdir(parents=True, exist_ok=True)
        (base / 'code_backup/01_code__config__project.json').write_bytes(original)
        previous = self.root / 'previous_attempt'
        previous.mkdir(parents=True, exist_ok=True)
        baseline_eval_dir = self.root / 'baseline_eval'
        baseline_eval_dir.mkdir(parents=True, exist_ok=True)
        data_yaml = self.root / 'synthetic_data.yaml'
        data_yaml.write_text('path: synthetic\n', encoding='utf-8')
        baseline_result = _make_eval_result(
            cfg_obj['selected_model'],
            cfg_obj['selected_sha256'],
            data_yaml,
            0.126619,
            0.305867,
            0.09061275435108797,
            0.02283471597962932,
            [0.047270, 0.077858, 0.151764, 0.007903, 0.168268],
        )
        baseline_json = baseline_eval_dir / 'result.json'
        baseline_json.write_text(json.dumps(baseline_result), encoding='utf-8')
        (previous / 'status.json').write_text(json.dumps({'baseline_result': str(baseline_json)}), encoding='utf-8')
        (previous / 'DATASET_ACCEPTANCE.json').write_text(
            json.dumps({'limitations': {'validation_scope': 'model-selection validation; not independent final test'}}),
            encoding='utf-8',
        )
        lock_dir = self.root / '01_code/outputs'
        lock_dir.mkdir(parents=True, exist_ok=True)
        registry = self.root / '01_code/config/trained_models.json'
        return {
            'config': config,
            'original': original,
            'cfg_obj': cfg_obj,
            'base': base,
            'previous': previous,
            'data_yaml': data_yaml,
            'lock_dir': lock_dir,
            'registry': registry,
        }

    def _failure_probe(self, exception_type, external_change=False, replace_lock_with_foreign=False):
        module = load_runner()
        env = self._prepare_isolated_runner_env()
        config = env['config']
        original = env['original']
        lock_path = env['lock_dir'] / TRAINING_LOCK_FILENAME

        def fake_execute(*args, **kwargs):
            current = json.loads(config.read_text(encoding='utf-8-sig'))
            self.assertTrue(current['training_enabled'])
            self.assertTrue(current['dataset_materialization_enabled'])
            self.assertTrue(kwargs['authorized'])
            self.assertIsInstance(kwargs.get('lock_lease'), TrainingLease)
            self.assertTrue(lock_path.is_file())
            if external_change:
                current['external_note'] = 'keep this concurrent change'
                config.write_text(json.dumps(current), encoding='utf-8')
            if replace_lock_with_foreign:
                lock_path.write_text(json.dumps({'token': 'foreign-owner-token', 'pid': 999999}), encoding='utf-8')
            raise exception_type('synthetic interruption; no real train')

        with patch.object(module, 'ROOT', self.root), \
             patch.object(module, 'BASE', env['base']), \
             patch.object(module, 'PREVIOUS', env['previous']), \
             patch.object(module, 'DATA', env['data_yaml']), \
             patch.object(module.train, 'build_training_plan', return_value={'data_gate': {'frozen_inputs': {}}}), \
             patch.object(module.train, 'execute_training', side_effect=fake_execute) as train_mock:
            with self.assertRaises(exception_type):
                module.run()
        train_mock.assert_called_once()
        status = json.loads(module.STATE.read_text(encoding='utf-8-sig'))
        self.assertEqual(status['phase'], 'failed')
        if external_change:
            self.assertEqual(json.loads(config.read_text(encoding='utf-8-sig'))['external_note'], 'keep this concurrent change')
            self.assertFalse(status['config_restored'])
        else:
            self.assertEqual(config.read_bytes(), original)
            self.assertTrue(status['config_restored'])
        if replace_lock_with_foreign:
            self.assertTrue(lock_path.is_file())
            self.assertEqual(json.loads(lock_path.read_text(encoding='utf-8-sig'))['token'], 'foreign-owner-token')
        else:
            self.assertFalse(lock_path.exists())

    def test_training_exception_restores_config_and_records_failed_attempt(self):
        self._failure_probe(RuntimeError)

    def test_keyboard_interrupt_restores_config_and_records_failed_attempt(self):
        self._failure_probe(KeyboardInterrupt)

    def test_external_config_edit_is_preserved(self):
        self._failure_probe(RuntimeError, external_change=True)

    def test_owner_only_release_preserves_foreign_lock_on_exception_and_ctrl_c(self):
        for exc_type in (RuntimeError, KeyboardInterrupt):
            with self.subTest(exc_type=exc_type.__name__):
                self._failure_probe(exc_type, replace_lock_with_foreign=True)
                (self.root / '01_code/outputs' / TRAINING_LOCK_FILENAME).unlink(missing_ok=True)

    def test_second_caller_blocked_before_mutating_project_config(self):
        module = load_runner()
        env = self._prepare_isolated_runner_env()
        before_cfg = env['config'].read_bytes()
        with training_lifecycle_lock(env['lock_dir'], entrypoint='holder', phase='training') as holder_lease:
            with patch.object(module, 'ROOT', self.root), \
                 patch.object(module, 'BASE', env['base']), \
                 patch.object(module, 'PREVIOUS', env['previous']), \
                 patch.object(module, 'DATA', env['data_yaml']):
                with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                    module.run()
            self.assertEqual(env['config'].read_bytes(), before_cfg)
            self.assertTrue(holder_lease.lock_path.is_file())
            self.assertEqual(holder_lease.verify_ownership()['token'], holder_lease.token)
        self.assertFalse((env['lock_dir'] / TRAINING_LOCK_FILENAME).exists())

    def test_full_lifecycle_lock_blocks_second_caller_every_phase_and_writes_quality_decision(self):
        module = load_runner()
        env = self._prepare_isolated_runner_env()
        lock_dir = env['lock_dir']
        lock_path = lock_dir / TRAINING_LOCK_FILENAME
        observed_phases = []

        def assert_second_caller_blocked(expected_phase):
            self.assertTrue(lock_path.is_file(), f'Lock missing in phase {expected_phase}')
            disk = json.loads(lock_path.read_text(encoding='utf-8-sig'))
            self.assertEqual(disk['phase'], expected_phase)
            observed_phases.append(expected_phase)
            with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                with training_lifecycle_lock(lock_dir, entrypoint='second_caller', phase='preflight'):
                    self.fail(f'Second caller entered during {expected_phase}')

        fake_train_run = self.root / '01_code/outputs/train_20261128_090000_000000_UTC'
        (fake_train_run / 'fit/weights').mkdir(parents=True, exist_ok=True)
        (fake_train_run / 'fit/weights/best.pt').write_bytes(b'synthetic-candidate-weights-9ep')
        (fake_train_run / 'fit/results.csv').write_text(
            'epoch,time,train/box_loss\n1,10,1.0\n2,20,0.9\n',
            encoding='utf-8',
        )
        frozen_file = self.root / 'frozen_input.txt'
        frozen_file.write_text('frozen', encoding='utf-8')
        input_ckpt = self.root / 'input_selected.pt'
        input_ckpt.write_bytes(b'synthetic-selected-pilot-bytes')
        input_ckpt_sha = sha256(input_ckpt)

        build_plan_calls = [0]

        def fake_build_plan(data, epochs, patience):
            build_plan_calls[0] += 1
            expected = 'training_preflight' if build_plan_calls[0] == 1 else 'training'
            assert_second_caller_blocked(expected)
            return {
                'mode': 'plan_only',
                'training_started': False,
                'checkpoint': str(input_ckpt),
                'checkpoint_sha256': input_ckpt_sha,
                'data': str(data),
                'epochs_max': epochs,
                'patience': patience,
                'settings': {'imgsz': 416, 'batch': 2},
                'data_gate': {'passed': True, 'frozen_inputs': {str(frozen_file): sha256(frozen_file)}},
            }

        def fake_model_train(**kwargs):
            assert_second_caller_blocked('training')
            return 'FAKE_TRAIN_RESULT'

        fake_model = SimpleNamespace(
            train=Mock(side_effect=fake_model_train),
            to=Mock(),
            names={i: name for i, name in enumerate(NAMES)},
            model=SimpleNamespace(yaml={'nc': 5}),
        )

        def fake_backend():
            def _ctor(path, task='detect'):
                assert_second_caller_blocked('post_train_register')
                return fake_model
            return _ctor

        def fake_evaluate(data_yaml, weights=None):
            assert_second_caller_blocked('post_train_evaluate')
            eval_dir = self.root / 'eval_run'
            eval_dir.mkdir(parents=True, exist_ok=True)
            res = _make_eval_result(
                weights,
                sha256(weights),
                data_yaml,
                0.024523734924614567,
                0.031818181818181815,
                0.014705581950551033,
                0.004380770797343505,
                [0.0050586287, 0.0535149738, 0.0070832607, 0.0023848205, 0.0054862259],
            )
            (eval_dir / 'result.json').write_text(json.dumps(res), encoding='utf-8')
            return eval_dir, res

        real_eval_gate = module.evaluate_quality_gate

        def wrapped_quality_gate(*args, **kwargs):
            assert_second_caller_blocked('quality_decision')
            return real_eval_gate(*args, **kwargs)

        real_update_phase = TrainingLease.update_phase

        def wrapped_update_phase(lease_self, phase, **kwargs):
            out = real_update_phase(lease_self, phase, **kwargs)
            if phase == 'config_restore':
                assert_second_caller_blocked('config_restore')
            return out

        def fake_train_load_config(name):
            if name == 'project':
                return json.loads(env['config'].read_text(encoding='utf-8-sig'))
            return load_config(name)

        with patch.object(module, 'ROOT', self.root), \
             patch.object(module, 'BASE', env['base']), \
             patch.object(module, 'PREVIOUS', env['previous']), \
             patch.object(module, 'DATA', env['data_yaml']), \
             patch.object(models, 'INTERNAL_REGISTRY', env['registry']), \
             patch.object(module.train, 'load_config', side_effect=fake_train_load_config), \
             patch.object(module.train, 'build_training_plan', side_effect=fake_build_plan), \
             patch.object(module.train, 'checkpoint_path', return_value=input_ckpt), \
             patch.object(module.train, 'new_run', return_value=fake_train_run), \
             patch.object(module.train, 'load_model', return_value=(fake_model, input_ckpt)), \
             patch.object(module.models, 'backend', side_effect=fake_backend), \
             patch.object(module.evaluation, 'evaluate', side_effect=fake_evaluate), \
             patch.object(module, 'evaluate_quality_gate', side_effect=wrapped_quality_gate), \
             patch.object(TrainingLease, 'update_phase', wrapped_update_phase):
            module.run()

        self.assertEqual(
            observed_phases,
            ['training_preflight', 'training', 'training', 'post_train_register', 'post_train_evaluate', 'quality_decision', 'config_restore'],
        )
        # Lock released only after restore; second caller can now acquire cleanly
        self.assertFalse(lock_path.exists())
        with training_lifecycle_lock(lock_dir, entrypoint='after_cleanup', phase='preflight') as next_lease:
            self.assertTrue(next_lease.lock_path.is_file())
        self.assertFalse(lock_path.exists())

        # Original project.json and input checkpoint remain intact
        self.assertEqual(env['config'].read_bytes(), env['original'])
        self.assertEqual(sha256(input_ckpt), input_ckpt_sha)

        # QUALITY_DECISION.json separates execution vs compatibility vs quality vs release
        decision = json.loads((module.RUN / 'QUALITY_DECISION.json').read_text(encoding='utf-8-sig'))
        self.assertTrue(decision['execution_completed'])
        self.assertTrue(decision['checkpoint_compatible'])
        self.assertFalse(decision['quality_passed'])
        self.assertEqual(decision['quality_state'], 'QA_FAILED')
        self.assertFalse(decision['release_approved'])
        self.assertTrue(decision['selected_model_unchanged'])
        self.assertEqual(decision['selected_sha256'], env['cfg_obj']['selected_sha256'])

        # Status reflects both completion and QA_FAILED without ambiguity
        status = json.loads(module.STATE.read_text(encoding='utf-8-sig'))
        self.assertEqual(status['phase'], 'completed')
        self.assertTrue(status['execution_completed'])
        self.assertTrue(status['checkpoint_compatible'])
        self.assertFalse(status['quality_passed'])
        self.assertEqual(status['quality_state'], 'QA_FAILED')
        self.assertFalse(status['release_approved'])
        self.assertTrue(status['config_restored'])

        # Candidate registered as technically loadable/compatible with QA_FAILED metadata; selected model unchanged
        reg_entries = json.loads(env['registry'].read_text(encoding='utf-8-sig'))
        self.assertEqual(len(reg_entries), 1)
        self.assertTrue(reg_entries[0]['loadable'])
        self.assertTrue(reg_entries[0]['compatible'])
        self.assertEqual(reg_entries[0]['quality_status'], 'QA_FAILED')
        self.assertFalse(reg_entries[0]['quality_passed'])
        self.assertFalse(reg_entries[0]['release_approved'])
        restored_cfg = json.loads(env['config'].read_text(encoding='utf-8-sig'))
        self.assertEqual(restored_cfg['selected_model'], env['cfg_obj']['selected_model'])
        self.assertEqual(restored_cfg['selected_sha256'], env['cfg_obj']['selected_sha256'])

    def test_verify_code_02_post_train_failures_keep_execution_completed_false_and_restore_cleanly(self):
        for fail_stage in ('evaluation_evaluate', 'model_comparison_write', 'evaluate_quality_gate'):
            with self.subTest(fail_stage=fail_stage):
                module = load_runner()
                env = self._prepare_isolated_runner_env()
                lock_dir = env['lock_dir']
                lock_path = lock_dir / TRAINING_LOCK_FILENAME
                observed_pre_eval_status = {}

                fake_train_run = self.root / f'01_code/outputs/train_vc02_{fail_stage}'
                (fake_train_run / 'fit/weights').mkdir(parents=True, exist_ok=True)
                (fake_train_run / 'fit/weights/best.pt').write_bytes(f'synthetic-{fail_stage}'.encode('utf-8'))
                (fake_train_run / 'fit/results.csv').write_text(
                    'epoch,time,train/box_loss\n1,10,1.0\n2,20,0.9\n',
                    encoding='utf-8',
                )
                fake_model = SimpleNamespace(
                    to=Mock(),
                    names={i: name for i, name in enumerate(NAMES)},
                    model=SimpleNamespace(yaml={'nc': 5}),
                )

                def fake_train_load_config(name):
                    if name == 'project':
                        return json.loads(env['config'].read_text(encoding='utf-8-sig'))
                    return load_config(name)

                def fake_evaluate(data_yaml, weights=None):
                    # Verify pre-evaluation status already distinguishes training_completed from execution_completed
                    st_now = json.loads(module.STATE.read_text(encoding='utf-8-sig'))
                    observed_pre_eval_status.update(st_now)
                    if fail_stage == 'evaluation_evaluate':
                        raise RuntimeError('synthetic evaluation.evaluate failure')
                    eval_dir = self.root / f'eval_vc02_{fail_stage}'
                    eval_dir.mkdir(parents=True, exist_ok=True)
                    res = _make_eval_result(
                        weights,
                        sha256(weights),
                        data_yaml,
                        0.024523734924614567,
                        0.031818181818181815,
                        0.014705581950551033,
                        0.004380770797343505,
                        [0.0050586287, 0.0535149738, 0.0070832607, 0.0023848205, 0.0054862259],
                    )
                    (eval_dir / 'result.json').write_text(json.dumps(res), encoding='utf-8')
                    return eval_dir, res

                real_write_json = module.write_json

                def wrapped_write_json(path, obj):
                    if fail_stage == 'model_comparison_write' and Path(path).name == 'MODEL_COMPARISON.json':
                        raise OSError('synthetic MODEL_COMPARISON.json write failure')
                    return real_write_json(path, obj)

                real_eval_gate = module.evaluate_quality_gate

                def wrapped_eval_gate(*args, **kwargs):
                    if fail_stage == 'evaluate_quality_gate':
                        raise RuntimeError('synthetic evaluate_quality_gate failure')
                    return real_eval_gate(*args, **kwargs)

                expected_exc = OSError if fail_stage == 'model_comparison_write' else RuntimeError
                with patch.object(module, 'ROOT', self.root), \
                     patch.object(module, 'BASE', env['base']), \
                     patch.object(module, 'PREVIOUS', env['previous']), \
                     patch.object(module, 'DATA', env['data_yaml']), \
                     patch.object(models, 'INTERNAL_REGISTRY', env['registry']), \
                     patch.object(module.train, 'load_config', side_effect=fake_train_load_config), \
                     patch.object(module.train, 'build_training_plan', return_value={'data_gate': {'frozen_inputs': {}}}), \
                     patch.object(module.train, 'execute_training', return_value=(fake_train_run, 'OK')), \
                     patch.object(module.models, 'backend', return_value=lambda path, task='detect': fake_model), \
                     patch.object(module.evaluation, 'evaluate', side_effect=fake_evaluate), \
                     patch.object(module, 'write_json', side_effect=wrapped_write_json), \
                     patch.object(module, 'evaluate_quality_gate', side_effect=wrapped_eval_gate):
                    with self.assertRaises(expected_exc):
                        module.run()

                # Pre-evaluation snapshot must have training_completed=True and execution_completed=False
                self.assertEqual(observed_pre_eval_status.get('phase'), 'trained_model_validation')
                self.assertIs(observed_pre_eval_status.get('training_completed'), True)
                self.assertIs(observed_pre_eval_status.get('execution_completed'), False)

                # Final failed status must never report execution_completed=True or release_approved=True
                status = json.loads(module.STATE.read_text(encoding='utf-8-sig'))
                self.assertEqual(status['phase'], 'failed')
                self.assertIs(status['training_completed'], True)
                self.assertIs(status['execution_completed'], False)
                self.assertIs(status['release_approved'], False)
                self.assertIs(status['config_restored'], True)
                self.assertEqual(env['config'].read_bytes(), env['original'])
                self.assertFalse(lock_path.exists())

    def test_gap_c1_c2_and_dynamic_fine_tune_plan_status_metadata(self):
        module = load_runner()
        env = self._prepare_isolated_runner_env()
        manifest_path = env['data_yaml'].parent / 'manifest.json'
        manifest_path.write_text(json.dumps([{'image': 'synthetic.png'}]), encoding='utf-8')
        manifest_sha = sha256(manifest_path)
        baseline_json_path = Path(json.loads((env['previous'] / 'status.json').read_text(encoding='utf-8-sig'))['baseline_result'])
        baseline_json_sha = sha256(baseline_json_path)

        fake_train_run = self.root / '01_code/outputs/train_gap_c1_c2_dyn'
        (fake_train_run / 'fit/weights').mkdir(parents=True, exist_ok=True)
        (fake_train_run / 'fit/weights/best.pt').write_bytes(b'synthetic-dynamic-lr0-ckpt')
        (fake_train_run / 'fit/results.csv').write_text('epoch,time,train/box_loss\n1,10,1.0\n', encoding='utf-8')
        fake_model = SimpleNamespace(
            to=Mock(),
            names={i: name for i, name in enumerate(NAMES)},
            model=SimpleNamespace(yaml={'nc': 5}),
        )

        custom_plan = dict(load_config('fine_tune_plan'), lr0=0.00005, warmup_bias_lr=0.00001, warmup_epochs=0.5, batch=2, imgsz=416)
        eval_result_holder = {}

        def fake_train_load_config(name):
            if name == 'project':
                return json.loads(env['config'].read_text(encoding='utf-8-sig'))
            if name == 'fine_tune_plan':
                return custom_plan
            return load_config(name)

        def fake_evaluate(data_yaml, weights=None):
            eval_dir = self.root / 'eval_gap_c1_c2'
            eval_dir.mkdir(parents=True, exist_ok=True)
            res = _make_eval_result(
                weights,
                sha256(weights),
                data_yaml,
                0.024523734924614567,
                0.031818181818181815,
                0.014705581950551033,
                0.004380770797343505,
                [0.0050586287, 0.0535149738, 0.0070832607, 0.0023848205, 0.0054862259],
            )
            res_path = eval_dir / 'result.json'
            res_path.write_text(json.dumps(res), encoding='utf-8')
            eval_result_holder['path'] = res_path
            return eval_dir, res

        with patch.object(module, 'ROOT', self.root), \
             patch.object(module, 'BASE', env['base']), \
             patch.object(module, 'PREVIOUS', env['previous']), \
             patch.object(module, 'DATA', env['data_yaml']), \
             patch.object(models, 'INTERNAL_REGISTRY', env['registry']), \
             patch.object(module.train, 'load_config', side_effect=fake_train_load_config), \
             patch.object(module.train, 'build_training_plan', return_value={'data_gate': {'frozen_inputs': {}}}), \
             patch.object(module.train, 'execute_training', return_value=(fake_train_run, 'OK')), \
             patch.object(module.models, 'backend', return_value=lambda path, task='detect': fake_model), \
             patch.object(module.evaluation, 'evaluate', side_effect=fake_evaluate):
            module.run()

        # 1. Dynamic fine_tune_plan metadata recorded in status.json (no hardcoded 0.0003)
        status = json.loads(module.STATE.read_text(encoding='utf-8-sig'))
        self.assertEqual(status['phase'], 'completed')
        self.assertAlmostEqual(status['lr0'], 0.00005, places=9)
        self.assertAlmostEqual(status['warmup_bias_lr'], 0.00001, places=9)
        self.assertAlmostEqual(status['warmup_epochs'], 0.5, places=9)
        self.assertEqual(status['batch'], 2)
        self.assertEqual(status['imgsz'], 416)

        # 2. MODEL_COMPARISON.json includes data_yaml on both baseline & finetuned
        comp_path = module.RUN / 'MODEL_COMPARISON.json'
        comp = json.loads(comp_path.read_text(encoding='utf-8-sig'))
        self.assertEqual(comp['baseline']['data_yaml'], str(env['data_yaml']))
        self.assertEqual(comp['finetuned']['data_yaml'], str(env['data_yaml']))

        # 3. QUALITY_DECISION.json records GAP-C1 & GAP-C2 bindings
        decision = json.loads((module.RUN / 'QUALITY_DECISION.json').read_text(encoding='utf-8-sig'))
        self.assertEqual(decision['evaluation_data_yaml'], str(env['data_yaml']))
        self.assertEqual(decision['dataset_manifest_sha256'], manifest_sha)
        contract = decision['promotion_contract']
        self.assertEqual(contract['evaluation_data_yaml'], str(env['data_yaml']))
        self.assertEqual(contract['dataset_manifest_sha256'], manifest_sha)
        self.assertEqual(contract['evaluation_evidence_sha256'], sha256(comp_path))
        self.assertEqual(contract['baseline_evaluation_result_sha256'], baseline_json_sha)
        self.assertEqual(contract['candidate_evaluation_result_sha256'], sha256(eval_result_holder['path']))
