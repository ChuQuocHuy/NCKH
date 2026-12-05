import ast
import importlib
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tests.support import FixtureCase
from core import runtime
from core.models import checkpoint_path, load_model
from scripts import predict

class RuntimeTests(FixtureCase):
    def test_fixed_class_mapping(self):
        self.assertEqual(runtime.NAMES, ('backwardMove','correctPosture','leftSideMove','passingNotes','rightSideMove'))
        runtime.check_names({str(i): name for i, name in enumerate(runtime.NAMES)})
        for names in [list(reversed(runtime.NAMES)), ['looking-back','looking-left','looking-right']]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                runtime.check_names(names)

    def test_all_operational_configs_parse_and_are_cpu_only(self):
        for name in ['project','labels','evaluation','fine_tune_plan','realtime']:
            with self.subTest(config=name):
                value = runtime.load_config(name)
                if isinstance(value, dict):
                    self.assertEqual(value.get('device','cpu'), 'cpu')
                    self.assertEqual(value.get('workers',0), 0)
                    self.assertIs(value.get('amp',False), False)

    def test_evaluation_protocol_is_fixed(self):
        cfg = runtime.load_config('evaluation')
        self.assertEqual({k: cfg[k] for k in ['imgsz','conf','iou','device','batch','workers','split']},
                         dict(imgsz=416, conf=.001, iou=.7, device='cpu', batch=4, workers=0, split='val'))

    def test_realtime_config_iou_and_rest_validation(self):
        cfg = runtime.load_config('realtime')
        self.assertAlmostEqual(cfg['iou'], 0.45)
        self.assertAlmostEqual(cfg['ai_rest_seconds'], 0.25)
        self.assertEqual(cfg['target_fps'], 15)

        original = runtime.read_json
        for valid_iou in (0.45, 1, 1.0):
            with self.subTest(valid_iou=valid_iou):
                def _with_valid(path, v=valid_iou):
                    obj = original(path)
                    return dict(obj, iou=v) if str(path).endswith('realtime.json') else obj
                with patch.object(runtime, 'read_json', side_effect=_with_valid):
                    loaded = runtime.load_config('realtime')
                    self.assertEqual(loaded['iou'], valid_iou)

        def _without_iou(path):
            obj = original(path)
            if str(path).endswith('realtime.json'):
                obj = dict(obj)
                obj.pop('iou', None)
            return obj
        with patch.object(runtime, 'read_json', side_effect=_without_iou):
            self.assertNotIn('iou', runtime.load_config('realtime'))

        for bad_iou in (0, -0.1, 1.5, True, False, float('nan'), float('inf'), '0.45', None):
            with self.subTest(bad_iou=bad_iou):
                def _with_bad(path, v=bad_iou):
                    obj = original(path)
                    return dict(obj, iou=v) if str(path).endswith('realtime.json') else obj
                with patch.object(runtime, 'read_json', side_effect=_with_bad), self.assertRaises(ValueError):
                    runtime.load_config('realtime')

        for bad_fps in (0, -5, 61, True, False, float('nan'), '15', None):
            with self.subTest(bad_fps=bad_fps):
                def _with_bad_fps(path, v=bad_fps):
                    obj = original(path)
                    return dict(obj, target_fps=v) if str(path).endswith('realtime.json') else obj
                with patch.object(runtime, 'read_json', side_effect=_with_bad_fps), self.assertRaises(ValueError):
                    runtime.load_config('realtime')

        runtime.setup()
        for env_key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OPENCV_FOR_THREADS_NUM'):
            self.assertIn(os.environ.get(env_key), {'1', '2'})

    def test_realtime_config_temporal_filter_validation(self):
        cfg = runtime.load_config('realtime')
        self.assertEqual(cfg['min_hits'], 1)
        self.assertEqual(cfg['filter_window'], 4)

        original = runtime.read_json
        for mh, fw in ((1, 1), (2, 4), (4, 4)):
            with self.subTest(min_hits=mh, filter_window=fw):
                def _with_valid(path, m=mh, w=fw):
                    obj = original(path)
                    return dict(obj, min_hits=m, filter_window=w) if str(path).endswith('realtime.json') else obj
                with patch.object(runtime, 'read_json', side_effect=_with_valid):
                    loaded = runtime.load_config('realtime')
                    self.assertEqual(loaded['min_hits'], mh)
                    self.assertEqual(loaded['filter_window'], fw)

        def _without_filter(path):
            obj = original(path)
            if str(path).endswith('realtime.json'):
                obj = dict(obj)
                obj.pop('min_hits', None)
                obj.pop('filter_window', None)
            return obj
        with patch.object(runtime, 'read_json', side_effect=_without_filter):
            loaded = runtime.load_config('realtime')
            self.assertNotIn('min_hits', loaded)
            self.assertNotIn('filter_window', loaded)

        bad_cases = [
            {'min_hits': 0, 'filter_window': 4},
            {'min_hits': -1, 'filter_window': 4},
            {'min_hits': True, 'filter_window': 4},
            {'min_hits': 1.5, 'filter_window': 4},
            {'min_hits': '2', 'filter_window': 4},
            {'min_hits': None, 'filter_window': 4},
            {'min_hits': 1, 'filter_window': 0},
            {'min_hits': 1, 'filter_window': -2},
            {'min_hits': 1, 'filter_window': False},
            {'min_hits': 1, 'filter_window': 4.0},
            {'min_hits': 1, 'filter_window': None},
            {'min_hits': 3, 'filter_window': 2},
        ]
        for overrides in bad_cases:
            with self.subTest(overrides=overrides):
                def _with_bad(path, ov=overrides):
                    obj = original(path)
                    return dict(obj, **ov) if str(path).endswith('realtime.json') else obj
                with patch.object(runtime, 'read_json', side_effect=_with_bad), self.assertRaises(ValueError):
                    runtime.load_config('realtime')

    def test_inference_options_iou_and_conf_validation(self):
        default_opts = runtime.inference_options()
        self.assertIsInstance(default_opts['iou'], float)
        self.assertAlmostEqual(default_opts['iou'], 0.7)

        custom_opts = runtime.inference_options(conf=0.3, iou=0.35)
        self.assertAlmostEqual(custom_opts['conf'], 0.3)
        self.assertAlmostEqual(custom_opts['iou'], 0.35)
        self.assertIsInstance(custom_opts['iou'], float)

        one_iou = runtime.inference_options(iou=1)
        self.assertIsInstance(one_iou['iou'], float)
        self.assertEqual(one_iou['iou'], 1.0)

        for bad_iou in (0, -0.2, 1.5, True, False, float('nan'), float('inf'), '0.35'):
            with self.subTest(bad_iou=bad_iou), self.assertRaises(ValueError):
                runtime.inference_options(iou=bad_iou)

        for bad_conf in (0, 1, -0.1, 1.2, True, False, float('nan'), float('inf'), '0.45'):
            with self.subTest(bad_conf=bad_conf), self.assertRaises(ValueError):
                runtime.inference_options(conf=bad_conf)

    def test_evaluation_json_remains_locked_at_iou_0_7_independent_of_realtime(self):
        eval_cfg = runtime.load_config('evaluation')
        rt_cfg = runtime.load_config('realtime')
        self.assertEqual(eval_cfg['iou'], 0.7)
        self.assertEqual(rt_cfg['iou'], 0.45)

        original = runtime.read_json
        def _tamper_eval(path):
            obj = original(path)
            return dict(obj, iou=0.45) if str(path).endswith('evaluation.json') else obj
        with patch.object(runtime, 'read_json', side_effect=_tamper_eval), self.assertRaises(ValueError):
            runtime.load_config('evaluation')

    def test_predict_source_and_cli_forward_iou_and_reject_invalid_iou(self):
        image, _ = self.pair()
        selected_model = runtime.on_e(runtime.load_config('project')['selected_model'])
        model = SimpleNamespace(predict=Mock(return_value=iter([SimpleNamespace(boxes=[])])))
        out_dir = self.root / 'predict_iou_out'
        out_dir.mkdir()
        with patch.object(predict, 'load_model', return_value=(model, selected_model)), \
             patch.object(predict, 'new_run', return_value=out_dir):
            predict.predict_source(image, conf=0.4, iou=0.35)
        self.assertAlmostEqual(model.predict.call_args.kwargs['conf'], 0.4)
        self.assertAlmostEqual(model.predict.call_args.kwargs['iou'], 0.35)

        with patch.object(predict, 'predict_source', return_value=out_dir) as run_fn:
            predict.main(['--source', str(image), '--conf', '0.4', '--iou', '0.35'])
        run_fn.assert_called_once_with(str(image), None, 0.4, 0.35)

        for bad_iou in (0, 1.5, True, float('nan')):
            with self.subTest(bad_iou=bad_iou), patch.object(predict, 'load_model') as loader, \
                 self.assertRaises(ValueError):
                predict.predict_source(image, iou=bad_iou)
            loader.assert_not_called()

    def test_gpu_config_is_rejected(self):
        original = runtime.read_json
        def changed(path):
            obj = original(path)
            return dict(obj, device='cuda:0') if str(path).endswith('project.json') else obj
        with patch.object(runtime, 'read_json', side_effect=changed), self.assertRaises(ValueError):
            runtime.load_config('project')

    def test_fine_tune_plan_config_validates_batch_and_optional_ultralytics_params(self):
        original = runtime.read_json
        valid_extra = {
            'batch': 4, 'nbs': 16, 'freeze': 11, 'scale': 0.5, 'translate': 0.1,
            'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4, 'lrf': 0.05,
        }
        def _with_overrides(ov):
            def _loader(path):
                obj = original(path)
                return dict(obj, **ov) if str(path).endswith('fine_tune_plan.json') else obj
            return _loader

        with patch.object(runtime, 'read_json', side_effect=_with_overrides(valid_extra)):
            loaded = runtime.load_config('fine_tune_plan')
            self.assertEqual(loaded['batch'], 4)
            self.assertEqual(loaded['freeze'], 11)
            self.assertEqual(loaded['nbs'], 16)

        with patch.object(runtime, 'read_json', side_effect=_with_overrides({'freeze': None})):
            self.assertIsNone(runtime.load_config('fine_tune_plan')['freeze'])

        for bad in (
            {'batch': 0}, {'batch': 9}, {'batch': True},
            {'nbs': 0}, {'nbs': 65}, {'nbs': False},
            {'freeze': -1}, {'freeze': 12}, {'freeze': True},
            {'scale': -0.1}, {'scale': 0.95}, {'scale': float('nan')},
            {'translate': 0.6}, {'hsv_h': 1.1}, {'hsv_s': -0.1}, {'hsv_v': float('inf')},
            {'lrf': 0.0}, {'lrf': 1.1}, {'mosaic': 0.5}, {'mixup': 0.1},
        ):
            with self.subTest(bad=bad), patch.object(runtime, 'read_json', side_effect=_with_overrides(bad)), \
                 self.assertRaises(ValueError):
                runtime.load_config('fine_tune_plan')

    def test_setup_is_idempotent_and_does_not_change_cwd(self):
        old = os.getcwd()
        runtime.setup()
        runtime.setup()
        self.assertEqual(os.getcwd(), old)
        for key in runtime.CACHE_PATHS:
            self.assertEqual(runtime.on_e(os.environ[key]).drive.upper(), 'E:')
            self.assertTrue(runtime.on_e(os.environ[key]).is_relative_to(runtime.HOME))

    def test_source_and_C_outputs_rejected(self):
        for path in ['C:/forbidden/output.json', runtime.HOME.parent/'data.yaml', runtime.DATASET_DIR/'raw/smart_invigilator_v4/data.yaml']:
            with self.subTest(path=path), self.assertRaises(ValueError):
                runtime.inside_home(path)

    def test_relative_paths_are_project_relative(self):
        self.assertEqual(runtime.on_e('config/labels.json'), runtime.HOME/'config/labels.json')

    def test_json_never_overwrites_or_creates_partial_nan_file(self):
        p = self.root/'keep.json'
        runtime.write_json(p, {'value': 1})
        with self.assertRaises(FileExistsError):
            runtime.write_json(p, {'value': 2})
        self.assertEqual(json.loads(p.read_text()), {'value': 1})
        invalid = self.root/'invalid.json'
        with self.assertRaises(ValueError):
            runtime.write_json(invalid, {'bad': float('nan')})
        self.assertFalse(invalid.exists())

    def test_new_runs_are_unique_and_not_reused(self):
        a, b = runtime.new_run('unittest'), runtime.new_run('unittest')
        self.assertNotEqual(a,b)
        self.assertTrue(a.is_dir() and b.is_dir())
        with self.assertRaises(ValueError):
            runtime.new_run('../bad')

    def test_offline_context_blocks_network_and_restores_functions(self):
        original = socket.create_connection
        with runtime.offline():
            with self.assertRaises(OSError):
                socket.create_connection(('example.invalid', 443))
            with self.assertRaises(OSError):
                socket.getaddrinfo('example.invalid', 443)
        self.assertIs(socket.create_connection, original)

    def test_offline_context_nested_blocks_until_outer_exit_and_restores_all(self):
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_create_connection = socket.create_connection
        orig_getaddrinfo = socket.getaddrinfo
        connect_was_local = 'connect' in socket.socket.__dict__
        connect_ex_was_local = 'connect_ex' in socket.socket.__dict__

        def assert_all_blocked():
            with self.assertRaisesRegex(OSError, 'Network access/downloads disabled'):
                socket.create_connection(('example.invalid', 443))
            with self.assertRaisesRegex(OSError, 'Network access/downloads disabled'):
                socket.getaddrinfo('example.invalid', 443)
            with socket.socket() as sock:
                with self.assertRaisesRegex(OSError, 'Network access/downloads disabled'):
                    sock.connect(('127.0.0.1', 80))
                with self.assertRaisesRegex(OSError, 'Network access/downloads disabled'):
                    sock.connect_ex(('127.0.0.1', 80))

        with runtime.offline():
            self.assertEqual(runtime._OFFLINE_DEPTH, 1)
            assert_all_blocked()
            with runtime.offline():
                self.assertEqual(runtime._OFFLINE_DEPTH, 2)
                assert_all_blocked()
            self.assertEqual(runtime._OFFLINE_DEPTH, 1)
            assert_all_blocked()
            with self.assertRaises(RuntimeError):
                with runtime.offline():
                    self.assertEqual(runtime._OFFLINE_DEPTH, 2)
                    raise RuntimeError('inner failure')
            self.assertEqual(runtime._OFFLINE_DEPTH, 1)
            assert_all_blocked()

        self.assertEqual(runtime._OFFLINE_DEPTH, 0)
        self.assertIsNone(runtime._OFFLINE_ORIGINALS)
        self.assertIs(socket.socket.connect, orig_connect)
        self.assertIs(socket.socket.connect_ex, orig_connect_ex)
        self.assertIs(socket.create_connection, orig_create_connection)
        self.assertIs(socket.getaddrinfo, orig_getaddrinfo)
        self.assertEqual('connect' in socket.socket.__dict__, connect_was_local)
        self.assertEqual('connect_ex' in socket.socket.__dict__, connect_ex_was_local)

    def test_offline_context_multithreaded_stress_restores_all_four_callables(self):
        orig_connect = socket.socket.connect
        orig_connect_ex = socket.socket.connect_ex
        orig_create_connection = socket.create_connection
        orig_getaddrinfo = socket.getaddrinfo

        num_threads = 8
        iterations = 40
        barrier = threading.Barrier(num_threads)
        errors = []
        errors_lock = threading.Lock()
        completed = [0]

        def worker(tid):
            try:
                barrier.wait(timeout=10)
                for i in range(iterations):
                    with runtime.offline():
                        with self.assertRaises(OSError):
                            socket.create_connection(('example.invalid', 443))
                        with self.assertRaises(OSError):
                            socket.getaddrinfo('example.invalid', 443)
                        with socket.socket() as sock:
                            with self.assertRaises(OSError):
                                sock.connect(('127.0.0.1', 80))
                            with self.assertRaises(OSError):
                                sock.connect_ex(('127.0.0.1', 80))
                        if i % 5 == 0:
                            with runtime.offline():
                                with self.assertRaises(OSError):
                                    socket.getaddrinfo('example.invalid', 443)
                        time.sleep(0)
                        with self.assertRaises(OSError):
                            socket.create_connection(('example.invalid', 443))
                    with errors_lock:
                        completed[0] += 1
            except BaseException as exc:
                with errors_lock:
                    errors.append((tid, repr(exc)))

        threads = [threading.Thread(target=worker, args=(tid,)) for tid in range(num_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)

        self.assertFalse(any(t.is_alive() for t in threads), 'Worker thread timed out')
        self.assertEqual(errors, [])
        self.assertEqual(completed[0], num_threads * iterations)
        self.assertEqual(runtime._OFFLINE_DEPTH, 0)
        self.assertIsNone(runtime._OFFLINE_ORIGINALS)
        self.assertIs(socket.socket.connect, orig_connect)
        self.assertIs(socket.socket.connect_ex, orig_connect_ex)
        self.assertIs(socket.create_connection, orig_create_connection)
        self.assertIs(socket.getaddrinfo, orig_getaddrinfo)

    def test_shared_cli_reports_expected_errors_without_traceback(self):
        err = io.StringIO()
        def fail():
            raise ValueError('invalid synthetic input')
        with redirect_stderr(err):
            self.assertEqual(runtime.run_cli(fail), 2)
        self.assertIn('ERROR:', err.getvalue())
        self.assertNotIn('Traceback', err.getvalue())

    def test_head_and_missing_weights_rejected_before_backend(self):
        selected_model = runtime.on_e(runtime.load_config('project')['selected_model'])
        head_candidate = runtime.HOME/'models/Head_V1.pt'
        if not head_candidate.is_file():
            head_candidate = selected_model.parent/'Head_V1.pt'
        with self.assertRaises(ValueError):
            checkpoint_path(head_candidate)
        with self.assertRaises(FileNotFoundError):
            checkpoint_path(self.root/'missing.pt')
        with self.assertRaises(ValueError):
            checkpoint_path('https://example.invalid/model.pt')

class SyntaxImportCliTests(unittest.TestCase):
    def test_syntax_all_application_and_test_python(self):
        files = (
            list((runtime.CODE_DIR / 'core').glob('*.py'))
            + list((runtime.CODE_DIR / 'scripts').glob('*.py'))
            + list((runtime.USER_DIR / 'camera').glob('*.py'))
            + list((runtime.TEST_DIR / 'tests').glob('*.py'))
            + [runtime.CODE_DIR / 'main.py', runtime.TEST_DIR / 'main.py', runtime.USER_DIR / 'main.py']
        )
        self.assertGreaterEqual(len(files), 15)
        for p in files:
            with self.subTest(file=str(p)):
                compile(p.read_text(encoding='utf-8'), str(p), 'exec')

    def test_imports_do_not_start_training_camera_threads_or_write_files(self):
        modules = (
            [str(p.relative_to(runtime.CODE_DIR).with_suffix('')).replace('\\', '.')
             for folder in ['core', 'scripts'] for p in (runtime.CODE_DIR / folder).glob('*.py')]
            + [str(p.relative_to(runtime.USER_DIR).with_suffix('')).replace('\\', '.')
               for p in (runtime.USER_DIR / 'camera').glob('*.py')]
        )
        entrypoints = [str(runtime.CODE_DIR / 'main.py'), str(runtime.TEST_DIR / 'main.py'), str(runtime.USER_DIR / 'main.py')]
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(runtime.CODE_DIR), str(runtime.TEST_DIR), str(runtime.USER_DIR)])
        code = (
            "import sys,os,socket,threading,importlib,importlib.util; from unittest.mock import patch; "
            "deny=lambda *a,**k: (_ for _ in ()).throw(AssertionError('Import side effect')); "
            f"modules={modules!r}; entrypoints={entrypoints!r}\n"
            "with patch.object(os,'mkdir',deny), patch.object(threading.Thread,'start',deny), patch.object(socket.socket,'connect',deny):\n"
            " for name in modules: importlib.import_module(name)\n"
            " for i,path in enumerate(entrypoints):\n"
            "  spec=importlib.util.spec_from_file_location(f'_entry_{i}',path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)\n"
            "assert not any(x in sys.modules for x in ['torch','cv2','ultralytics']); print('IMPORT_SAFE')"
        )
        r = subprocess.run([sys.executable, '-B', '-c', code], cwd=runtime.CODE_DIR, env=env, capture_output=True, text=True, encoding='utf-8', timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('IMPORT_SAFE', r.stdout)

    def test_all_cli_help(self):
        targets = [
            (runtime.CODE_DIR, ['-m', 'scripts.audit_project', '--help']),
            (runtime.CODE_DIR, ['-m', 'scripts.validate_dataset', '--help']),
            (runtime.CODE_DIR, ['-m', 'scripts.prepare_dataset', '--help']),
            (runtime.CODE_DIR, ['-m', 'scripts.train', '--help']),
            (runtime.CODE_DIR, ['-m', 'scripts.evaluate', '--help']),
            (runtime.CODE_DIR, ['-m', 'scripts.predict', '--help']),
            (runtime.USER_DIR, ['-m', 'camera.realtime', '--help']),
            (runtime.WORKSPACE_ROOT, [str(runtime.CODE_DIR / 'main.py'), '--help']),
            (runtime.WORKSPACE_ROOT, [str(runtime.TEST_DIR / 'main.py'), '--help']),
            (runtime.WORKSPACE_ROOT, [str(runtime.USER_DIR / 'main.py'), '--help']),
        ]
        for cwd, args in targets:
            with self.subTest(cli=args):
                r = subprocess.run([sys.executable, '-B', *args], cwd=cwd,
                                   capture_output=True, text=True, encoding='utf-8', timeout=30)
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn('usage:', r.stdout)

    def test_realtime_check_does_not_open_camera(self):
        r = subprocess.run([sys.executable, '-B', '-m', 'camera.realtime', '--check'], cwd=runtime.USER_DIR,
                           capture_output=True, text=True, encoding='utf-8', timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('Camera not opened', r.stdout)

    def test_training_execute_cli_is_locked(self):
        r = subprocess.run([sys.executable,'-B','-m','scripts.train','--execute'],cwd=runtime.HOME,
                           capture_output=True,text=True,encoding='utf-8',timeout=30)
        self.assertEqual(r.returncode,2)
        self.assertIn('locked',r.stderr)
        self.assertNotIn('Traceback',r.stderr)

    def test_missing_media_cli_has_clear_error(self):
        r = subprocess.run([sys.executable,'-B','-m','scripts.predict','--source','missing.jpg'],cwd=runtime.HOME,
                           capture_output=True,text=True,encoding='utf-8',timeout=30)
        self.assertEqual(r.returncode,2)
        self.assertIn('ERROR:',r.stderr)
        self.assertNotIn('Traceback',r.stderr)

    def test_wave2_opt_in_mosaic_validation_and_paper_monitor_import_safety(self):
        base = runtime.load_config('fine_tune_plan')
        # Default (allow_mosaic=False) keeps mosaic=0.0 and rejects opt-in keys
        for bad in ({'mosaic': 0.3}, {'close_mosaic': 8}, {'erasing': 0.15}, {'cos_lr': True}, {'weight_decay': 0.001}):
            with self.subTest(default_bad=bad), self.assertRaises(ValueError):
                runtime.validate_fine_tune_settings({**base, **bad})

        # Opt-in allow_mosaic=True accepts calibrated bounds while keeping fliplr/flipud/mixup hard-locked
        ok = runtime.validate_fine_tune_settings(
            {**base, 'mosaic': 0.30, 'close_mosaic': 8, 'erasing': 0.15, 'cos_lr': True, 'weight_decay': 0.001},
            allow_mosaic=True,
        )
        self.assertAlmostEqual(ok['mosaic'], 0.30)
        self.assertEqual(ok['fliplr'], 0.0)
        for bad_opt in (
            {'fliplr': 0.5}, {'flipud': 0.1}, {'mixup': 0.1},
            {'mosaic': 0.51}, {'mosaic': True}, {'mosaic': float('nan')},
            {'close_mosaic': -1}, {'close_mosaic': True}, {'close_mosaic': 4.0},
            {'erasing': 0.51}, {'erasing': -0.1}, {'erasing': True}, {'erasing': float('inf')},
            {'cos_lr': 1}, {'weight_decay': 0.2}, {'weight_decay': True},
        ):
            with self.subTest(opt_bad=bad_opt), self.assertRaises(ValueError):
                runtime.validate_fine_tune_settings({**base, **bad_opt}, allow_mosaic=True)

        # Fresh-subprocess IMPORT_SAFE covers camera.paper_monitor & Wave 2 modules with heavy=[]
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(runtime.USER_DIR), str(runtime.CODE_DIR)])
        code = (
            "import importlib, sys; "
            "mods=['camera.paper_monitor','camera.alerts','camera.hud','camera.realtime','core.runtime','core.models','scripts.train','scripts.run_finetune_experiment']; "
            "[importlib.import_module(m) for m in mods]; "
            "heavy=[x for x in ('torch','ultralytics','cv2','numpy') if x in sys.modules]; "
            "assert not heavy, heavy; print('W2_IMPORT_SAFE')"
        )
        r = subprocess.run([sys.executable, '-B', '-c', code], cwd=runtime.WORKSPACE_ROOT, env=env,
                           capture_output=True, text=True, encoding='utf-8', timeout=30)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('W2_IMPORT_SAFE', r.stdout)

class CheckpointCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime.setup()
        cls.model,cls.path = load_model()

    def test_selected_checkpoint_exact_hash(self):
        selected = runtime.read_json(runtime.REPORTS_DIR/'SELECTED_MODEL.json')
        expected_path = runtime.on_e(runtime.load_config('project')['selected_model'])
        self.assertEqual(runtime.sha256(self.path),selected['sha256'])
        self.assertEqual(self.path,expected_path)

    def test_loaded_cpu_five_classes(self):
        self.assertEqual(next(self.model.model.parameters()).device.type,'cpu')
        self.assertEqual([self.model.names[i] for i in range(5)],list(runtime.NAMES))
        self.assertEqual(self.model.model.yaml['nc'],5)
        self.assertEqual(self.model.task,'detect')

    def test_actual_cpu_inference_on_synthetic_frame(self):
        import numpy as np
        with runtime.offline():
            result = self.model.predict(source=np.zeros((64,64,3),dtype=np.uint8),**runtime.inference_options())[0]
        self.assertEqual(result.orig_shape,(64,64))
        self.assertTrue(all(int(c) in range(5) for c in result.boxes.cls.tolist()))
