"""Cong vao vai tro CODE / QUAN LY: kiem duyet du lieu, lap ke hoach dataset, train plan va audit."""
from pathlib import Path
import argparse
import importlib
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.runtime import run_cli

COMMANDS = {
    'review': 'scripts.review_dataset',
    'prepare': 'scripts.prepare_dataset',
    'train': 'scripts.train',
    'audit': 'scripts.audit_project',
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='01_code/main.py',
        description='Cong vao rieng cho CODE / QUAN LY (output -> 01_code/outputs).',
    )
    parser.add_argument('task', choices=list(COMMANDS), help='Tac vu quan ly/phat trien can chay')
    parser.add_argument('args', nargs=argparse.REMAINDER, help='Tham so truyen tiep cho lenh con (vi du --help)')
    parsed = parser.parse_args(argv)
    mod = importlib.import_module(COMMANDS[parsed.task])
    return mod.main(parsed.args)


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
