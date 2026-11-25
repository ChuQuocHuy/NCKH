"""Cong vao vai tro NGUOI DUNG: kiem tra camera, chay camera AI truc tiep va du doan anh/video."""
from pathlib import Path
import argparse
import sys

USER_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = USER_DIR.parent
CODE_DIR = WORKSPACE_ROOT / '01_code'
for _p in (str(CODE_DIR), str(USER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.runtime import run_cli


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='03_user/main.py',
        description='Cong vao rieng cho NGUOI DUNG (output -> 03_user/outputs).',
    )
    sub = parser.add_subparsers(dest='task', required=True)
    sub.add_parser('check', help='Kiem tra nhanh model 5 hanh vi va cau hinh CPU (khong mo webcam)')
    cam = sub.add_parser('camera', help='Mo webcam chay nhan dien truc tiep (nhan Q hoac Esc de thoat)')
    cam.add_argument('--camera', type=int, default=0, help='Chi so webcam (mac dinh: 0)')
    pred = sub.add_parser('predict', help='Du doan tren 1 file anh hoac video local tren o E:')
    pred.add_argument('--source', required=True, help='Duong dan file anh/video local tren o E:')
    pred.add_argument('--conf', type=float, default=None, help='Nguong confidence (mac dinh theo config/project.json)')
    pred.add_argument('--weights', default=None, help='Checkpoint noi bo da dang ky (tuy chon)')

    parsed = parser.parse_args(argv)
    if parsed.task == 'check':
        from camera import realtime
        old_argv = sys.argv
        try:
            sys.argv = ['realtime.py', '--check']
            return realtime.main()
        finally:
            sys.argv = old_argv
    if parsed.task == 'camera':
        from camera import realtime
        old_argv = sys.argv
        try:
            sys.argv = ['realtime.py', '--camera', str(parsed.camera)]
            return realtime.main()
        finally:
            sys.argv = old_argv
    from scripts import predict
    cli_args = ['--source', parsed.source]
    if parsed.conf is not None:
        cli_args += ['--conf', str(parsed.conf)]
    if parsed.weights is not None:
        cli_args += ['--weights', parsed.weights]
    return predict.main(cli_args)


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
