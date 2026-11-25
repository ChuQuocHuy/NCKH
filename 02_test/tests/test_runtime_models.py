import ast
import importlib
import io
import json
import os
import socket
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch
from tests.support import FixtureCase
from core import runtime
from core.models import checkpoint_path, load_model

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

    def test_gpu_config_is_rejected(self):
        original = runtime.read_json
        def changed(path):
            obj = original(path)
            return dict(obj, device='cuda:0') if str(path).endswith('project.json') else obj
        with patch.object(runtime, 'read_json', side_effect=changed), self.assertRaises(ValueError):
            runtime.load_config('project')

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

    def test_shared_cli_reports_expected_errors_without_traceback(self):
        err = io.StringIO()
        def fail():
            raise ValueError('invalid synthetic input')
        with redirect_stderr(err):
            self.assertEqual(runtime.run_cli(fail), 2)
        self.assertIn('ERROR:', err.getvalue())
        self.assertNotIn('Traceback', err.getvalue())

    def test_head_and_missing_weights_rejected_before_backend(self):
        with self.assertRaises(ValueError):
            checkpoint_path(runtime.HOME/'models/Head_V1.pt')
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

class CheckpointCpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        runtime.setup()
        cls.model,cls.path = load_model()

    def test_selected_checkpoint_exact_hash(self):
        selected = runtime.read_json(runtime.REPORTS_DIR/'SELECTED_MODEL.json')
        self.assertEqual(runtime.sha256(self.path),selected['sha256'])
        self.assertEqual(self.path,runtime.HOME/'models/selected_5behaviors_20261022.pt')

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
