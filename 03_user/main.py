"""Cong vao vai tro NGUOI DUNG: kiem tra, chay webcam truc tiep, phat video demo du phong va du doan."""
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


def _append_alert_and_object_args(subparser):
    subparser.add_argument('--alert-confirm-frames', type=int, default=None, help='So luot AI de xac nhan canh bao (>= 1, mac dinh: 3)')
    subparser.add_argument('--alert-confirm-seconds', type=float, default=None, help='Thoi gian duy tri de xac nhan canh bao (>= 0, mac dinh: 1.0)')
    subparser.add_argument('--alert-max-gap-frames', type=int, default=None, help='So luot miss cho phep trong SUSPECT (>= 0, mac dinh: 1)')
    subparser.add_argument('--alert-release-frames', type=int, default=None, help='So luot sach de ha canh bao (>= 1, mac dinh: 3)')
    subparser.add_argument('--alert-cooldown', type=float, default=None, help='Thoi gian nghi giua 2 lan canh bao cung lop (>= 0, mac dinh: 5.0)')
    subparser.add_argument('--alert-min-conf', type=float, default=None, help='Nguong confidence toi thieu de kich hoat canh bao trong (0, 1)')
    subparser.add_argument('--save-alert-evidence', action='store_true', help='Tu dong luu anh goc + HUD vao alert_evidence/ khi xac nhan canh bao')
    subparser.add_argument('--object-detector', choices=('auto', 'on', 'off'), default=None, help='Che do nhan dien vat tra cuu thong tin & nguoi (mac dinh: auto)')
    subparser.add_argument('--device-profile', choices=('exam_items', 'handheld', 'phone', 'exam_clean'), default=None, help='Goi vat tra cuu phong thi: exam_items (dien thoai+cam tay+sach/tai lieu), exam_clean (dien thoai+sach, bo remote), handheld (dien thoai+cam tay), phone (mac dinh: exam_items)')
    subparser.add_argument('--object-classes', default=None, help='Danh sach class ID tuy chinh cach nhau bang dau phay (vd: 0,65,67,73)')
    subparser.add_argument('--object-weights', default=None, help='Checkpoint .pt cuc bo tren o E: cho bo nhan dien thiet bi dien tu')
    subparser.add_argument('--object-conf', type=float, default=None, help='Nguong confidence cho bo nhan dien thiet bi dien tu trong (0, 1)')
    subparser.add_argument('--object-imgsz', type=int, default=None, help='Kich thuoc anh rieng cho bo nhan dien vat tra cuu (boi so 32, vd: 640)')
    subparser.add_argument('--object-every-n', type=int, default=None, help='Chay bo nhan dien thiet bi dien tu moi N luot AI (>= 1, mac dinh: 2)')
    subparser.add_argument('--object-roi-crop', choices=('on', 'off'), default=None, help='Cat vung nguoi+ban (ROI crop, imgsz=416) cho bo nhan dien vat tra cuu (mac dinh: off)')
    subparser.add_argument('--paper-detector', choices=('on', 'off'), default=None, help='Nhan dien giay thi va giay nho nghi van (to phao) tren ban (mac dinh: off)')
    subparser.add_argument('--paper-max-ratio', type=float, default=None, help='Ty le dien tich toi da cua to giay nho so voi to giay thi trong (0, 1) (mac dinh: 0.55)')
    subparser.add_argument('--desk-roi', default=None, help='Vung ban chuan hoa x1,y1,x2,y2 trong [0,1] cho bo nhan dien giay thi (vd: 0.05,0.40,0.95,1.0)')


def _append_common_realtime_args(subparser):
    subparser.add_argument(
        '--max-frame-lag',
        type=int,
        default=None,
        help='Do lech khung hinh toi da duoc ve box (0 = khop chinh xac tung khung)',
    )
    subparser.add_argument('--conf', type=float, default=None, help='Nguong confidence trong (0, 1)')
    subparser.add_argument('--class-conf', default=None, help='Nguong confidence rieng tung lop (vd: passingNotes=0.25,rightSideMove=0.40)')
    subparser.add_argument(
        '--iou',
        type=float,
        default=None,
        help='Nguong NMS IoU trong (0, 1] (mac dinh theo config/realtime.json)',
    )
    subparser.add_argument(
        '--min-hits',
        type=int,
        default=None,
        help='So luot AI toi thieu trong cua so loc nhieu (>= 1, mac dinh theo config/realtime.json)',
    )
    subparser.add_argument(
        '--filter-window',
        type=int,
        default=None,
        help='So luot AI gan nhat cua bo loc nhieu (>= --min-hits, mac dinh theo config/realtime.json)',
    )
    subparser.add_argument(
        '--capture-clean-frames',
        action='store_true',
        help='Tu dong luu anh goc chua ve HUD/box vao captured_raw/ kem capture_manifest.json',
    )
    subparser.add_argument(
        '--capture-interval',
        type=float,
        default=None,
        help='Chu ky luu anh goc tinh bang giay (> 0, mac dinh: 2.0)',
    )
    subparser.add_argument(
        '--ai-rest',
        type=float,
        default=None,
        help='Thoi gian nghi giua 2 luot suy luan AI tinh bang giay (>= 0, mac dinh theo config/realtime.json)',
    )
    subparser.add_argument('--weights', default=None, help='Checkpoint noi bo da dang ky (tuy chon)')
    subparser.add_argument(
        '--once',
        action='store_true',
        help='Chi phat 1 luot khi dung --video thay vi lap lai',
    )
    _append_alert_and_object_args(subparser)


def build_parser():
    parser = argparse.ArgumentParser(
        prog='03_user/main.py',
        description='Cong vao rieng cho NGUOI DUNG (output -> 03_user/outputs). AI chi dua dau hieu ho tro giam thi.',
    )
    sub = parser.add_subparsers(dest='task', required=True)

    sub.add_parser('check', help='Kiem tra nhanh model 5 hanh vi va cau hinh CPU (khong mo webcam)')

    cam = sub.add_parser(
        'camera',
        help='Mo webcam truc tiep hoac chay video demo du phong (--video) (Q/Esc: thoat, Space: tam dung, S: chup HUD, C: luu anh goc)',
    )
    cam.add_argument('--camera', type=int, default=0, help='Chi so webcam (mac dinh: 0)')
    cam.add_argument(
        '--video',
        default=None,
        help='Duong dan video demo du phong tren o E: (luon gan nhan NGUON: VIDEO DEMO DU PHONG)',
    )
    _append_common_realtime_args(cam)

    demo = sub.add_parser(
        'demo',
        help='Chay che do video demo du phong (khong mo webcam that; luon gan nhan NGUON: VIDEO DEMO DU PHONG)',
    )
    demo.add_argument('--video', required=True, help='Duong dan file video demo local tren o E:')
    _append_common_realtime_args(demo)

    pred = sub.add_parser('predict', help='Du doan tren 1 file anh hoac video local tren o E:')
    pred.add_argument('--source', required=True, help='Duong dan file anh/video local tren o E:')
    pred.add_argument('--conf', type=float, default=None, help='Nguong confidence (mac dinh theo config/project.json)')
    pred.add_argument('--iou', type=float, default=None, help='Nguong NMS IoU trong (0, 1] (mac dinh theo config/project.json)')
    pred.add_argument('--weights', default=None, help='Checkpoint noi bo da dang ky (tuy chon)')
    return parser


def _extend_alert_and_object_cli_args(args, parsed):
    optional_pairs = (
        ('alert_confirm_frames', '--alert-confirm-frames'),
        ('alert_confirm_seconds', '--alert-confirm-seconds'),
        ('alert_max_gap_frames', '--alert-max-gap-frames'),
        ('alert_release_frames', '--alert-release-frames'),
        ('alert_cooldown', '--alert-cooldown'),
        ('alert_min_conf', '--alert-min-conf'),
        ('object_detector', '--object-detector'),
        ('device_profile', '--device-profile'),
        ('object_classes', '--object-classes'),
        ('object_weights', '--object-weights'),
        ('object_conf', '--object-conf'),
        ('object_imgsz', '--object-imgsz'),
        ('object_every_n', '--object-every-n'),
        ('object_roi_crop', '--object-roi-crop'),
        ('paper_detector', '--paper-detector'),
        ('paper_max_ratio', '--paper-max-ratio'),
        ('desk_roi', '--desk-roi'),
        ('class_conf', '--class-conf'),
    )
    for attr, flag in optional_pairs:
        val = getattr(parsed, attr, None)
        if val is not None:
            args += [flag, str(val)]
    if getattr(parsed, 'save_alert_evidence', False):
        args.append('--save-alert-evidence')


def _realtime_cli_args(parsed, *, force_video=False):
    args = []
    if force_video or getattr(parsed, 'video', None):
        args += ['--video', parsed.video]
    else:
        args += ['--camera', str(parsed.camera)]
    if parsed.max_frame_lag is not None:
        args += ['--max-frame-lag', str(parsed.max_frame_lag)]
    if parsed.conf is not None:
        args += ['--conf', str(parsed.conf)]
    if parsed.iou is not None:
        args += ['--iou', str(parsed.iou)]
    if parsed.min_hits is not None:
        args += ['--min-hits', str(parsed.min_hits)]
    if parsed.filter_window is not None:
        args += ['--filter-window', str(parsed.filter_window)]
    if parsed.capture_clean_frames:
        args.append('--capture-clean-frames')
    if parsed.capture_interval is not None:
        args += ['--capture-interval', str(parsed.capture_interval)]
    if parsed.ai_rest is not None:
        args += ['--ai-rest', str(parsed.ai_rest)]
    if parsed.weights is not None:
        args += ['--weights', parsed.weights]
    if parsed.once:
        args.append('--once')
    _extend_alert_and_object_cli_args(args, parsed)
    return args


def main(argv=None):
    parser = build_parser()
    parsed = parser.parse_args(argv)
    if parsed.task == 'check':
        from camera import realtime
        return realtime.main(['--check'])
    if parsed.task == 'camera':
        from camera import realtime
        return realtime.main(_realtime_cli_args(parsed, force_video=False))
    if parsed.task == 'demo':
        from camera import realtime
        return realtime.main(_realtime_cli_args(parsed, force_video=True))
    from scripts import predict
    cli_args = ['--source', parsed.source]
    if parsed.conf is not None:
        cli_args += ['--conf', str(parsed.conf)]
    if parsed.iou is not None:
        cli_args += ['--iou', str(parsed.iou)]
    if parsed.weights is not None:
        cli_args += ['--weights', parsed.weights]
    return predict.main(cli_args)


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
