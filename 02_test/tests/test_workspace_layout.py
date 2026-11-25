"""Verify unified 4-folder layout, isolated outputs, and symmetric main.py entrypoints."""
import subprocess
import sys
import unittest
from tests.support import FixtureCase
from core import runtime
from core.dataset import validate


class WorkspaceLayoutTests(FixtureCase):
    def test_four_main_folders_exist_and_are_separate(self):
        folders = [runtime.CODE_DIR, runtime.TEST_DIR, runtime.USER_DIR, runtime.DATASET_DIR]
        self.assertEqual(len(set(folders)), 4)
        for folder in folders:
            self.assertTrue(folder.is_dir(), f'Missing main folder: {folder}')
        self.assertEqual(runtime.CODE_DIR.name, '01_code')
        self.assertEqual(runtime.TEST_DIR.name, '02_test')
        self.assertEqual(runtime.USER_DIR.name, '03_user')
        self.assertEqual(runtime.DATASET_DIR.name, '04_datasets')

    def test_runs_are_routed_to_separate_role_directories(self):
        code_run = runtime.new_run('train_plan')
        test_run = runtime.new_run('unittest')
        user_run = runtime.new_run('predict')
        self.assertTrue(code_run.is_relative_to(runtime.CODE_RUNS_DIR))
        self.assertTrue(test_run.is_relative_to(runtime.TEST_RUNS_DIR))
        self.assertTrue(user_run.is_relative_to(runtime.USER_RUNS_DIR))
        self.assertFalse(code_run.is_relative_to(runtime.TEST_DIR))
        self.assertFalse(test_run.is_relative_to(runtime.USER_DIR))
        self.assertFalse(user_run.is_relative_to(runtime.CODE_DIR))

    def test_dataset_folder_is_protected_from_writes(self):
        for target in [
            runtime.DATASET_DIR / 'clean' / 'train_pilot_203' / 'overwrite.json',
            runtime.CLEAN_DATASETS_DIR / 'val_5classes' / 'overwrite.json',
            runtime.TEST_DIR / 'tests' / 'overwrite.json',
            runtime.USER_DIR / 'camera' / 'overwrite.json',
        ]:
            with self.subTest(target=target), self.assertRaises(ValueError):
                runtime.inside_home(target)

    def test_role_entrypoints_work_from_workspace_root(self):
        checks = [
            ([str(runtime.USER_DIR / 'main.py'), 'check'], 0, 'Camera not opened'),
            ([str(runtime.TEST_DIR / 'main.py'), 'env', '--profile', 'data'], 0, 'Metadata passed: True'),
            ([str(runtime.CODE_DIR / 'main.py'), 'train'], 0, 'No training performed'),
            ([str(runtime.CODE_DIR / 'main.py'), 'train', '--execute'], 2, 'locked'),
        ]
        for args, expected_code, expected_text in checks:
            with self.subTest(args=args):
                r = subprocess.run(
                    [sys.executable, '-B', *args],
                    cwd=runtime.WORKSPACE_ROOT,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=60,
                )
                self.assertEqual(r.returncode, expected_code, r.stdout + r.stderr)
                self.assertIn(expected_text, r.stdout + r.stderr)

    def test_frozen_validation_dataset_yaml_validates_in_new_location(self):
        data_yaml = runtime.CLEAN_DATASETS_DIR / 'val_5classes' / 'data.yaml'
        result = validate(data_yaml)
        self.assertTrue(result['technical_passed'], result['errors'])
        self.assertEqual(result['splits']['val']['requested_images'], 122)
        self.assertTrue(all(result['splits']['val']['boxes_by_class'][n] > 0 for n in runtime.NAMES))


if __name__ == '__main__':
    unittest.main()
