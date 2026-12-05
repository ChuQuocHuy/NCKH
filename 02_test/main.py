"""Cong vao vai tro TESTER: chay unittest, validate dataset, danh gia model va kiem tra moi truong."""
from pathlib import Path
import argparse
import importlib
import sys
import unittest

TEST_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = TEST_DIR.parent
CODE_DIR = WORKSPACE_ROOT / '01_code'
USER_DIR = WORKSPACE_ROOT / '03_user'
for _p in (str(CODE_DIR), str(USER_DIR), str(TEST_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.runtime import run_cli

SCRIPT_COMMANDS = {
    'validate': 'scripts.validate_dataset',
    'evaluate': 'scripts.evaluate',
    'env': 'scripts.check_environment',
    'audit': 'scripts.audit_project',
}


def _run_unit(extra_args):
    parser = argparse.ArgumentParser(prog='02_test/main.py unit', description='Chay bo unittest trong 02_test/tests')
    parser.add_argument('-k', dest='pattern', default=None, help='Loc ten test theo tu khoa')
    parser.add_argument('-q', '--quiet', action='store_true', help='Giam muc chi tiet log')
    opts = parser.parse_args(extra_args)
    loader = unittest.TestLoader()
    if opts.pattern:
        loader.testNamePatterns = [f'*{opts.pattern}*']
    suite = loader.discover(start_dir=str(TEST_DIR / 'tests'), top_level_dir=str(TEST_DIR))
    runner = unittest.TextTestRunner(verbosity=1 if opts.quiet else 2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='02_test/main.py',
        description='Cong vao rieng cho TESTER (output -> 02_test/outputs).',
    )
    parser.add_argument(
        'task',
        choices=['unit', 'validate', 'evaluate', 'env', 'audit'],
        help='Tac vu kiem thu can chay (evaluate ho tro --independent-test)',
    )
    parser.add_argument('args', nargs=argparse.REMAINDER, help='Tham so truyen tiep cho lenh con (vi du --help)')
    parsed = parser.parse_args(argv)
    if parsed.task == 'unit':
        return _run_unit(parsed.args)
    mod = importlib.import_module(SCRIPT_COMMANDS[parsed.task])
    return mod.main(parsed.args)


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
