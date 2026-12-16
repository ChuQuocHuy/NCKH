"""Wave 4B unit tests for WP-SYS-1 (CMD launcher), WP-SYS-2 (preset + Pilot warn),
WP-SYS-3 (predict 11-label opt-in), and WP-SYS-4 (SimpleIoUTracker + per-person alerts & HUD).
"""
import ast
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.support import FixtureCase
from core import runtime
from camera import alerts, hud, realtime, tracker
from scripts import predict

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_LAUNCHER_PATH = _WORKSPACE_ROOT / 'MO_DEMO_CAMERA_AI.cmd'
_USER_MAIN_PATH = _WORKSPACE_ROOT / '03_user' / 'main.py'


def _load_user_main_module(name='_user_main_w4b_test'):
    spec = importlib.util.spec_from_file_location(name, _USER_MAIN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeBox:
    def __init__(self, xyxy, cls_id, conf):
        self._xyxy = list(xyxy)
        self._cls = cls_id
        self._conf = conf

    @property
    def xyxy(self):
        return [SimpleNamespace(tolist=self._tolist)]

    def _tolist(self):
        return list(self._xyxy)

    @property
    def cls(self):
        return SimpleNamespace(item=self._cls_item)

    def _cls_item(self):
        return self._cls

    @property
    def conf(self):
        return SimpleNamespace(item=self._conf_item)

    def _conf_item(self):
        return self._conf


class _FakeResult:
    def __init__(self, boxes, orig_img=None):
        self.boxes = [_FakeBox(*b) for b in boxes]
        self.orig_img = orig_img


class TestWave4BLauncher(FixtureCase):
    """WP-SYS-1: Unlimited trailing argument forwarding in MO_DEMO_CAMERA_AI.cmd."""

    def _run_real_cmd_with_argv_capture(self, arguments, *, extra_env=None, exit_code=0):
        folder = self.root / 'cmd_argv_harness'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / '03_user').mkdir(exist_ok=True)
        (folder / '03_user' / 'main.py').write_text(
            'import json, sys\n'
            'print("CAPTURED_ARGV=" + json.dumps(sys.argv[1:]))\n'
            f'raise SystemExit({int(exit_code)})\n',
            encoding='ascii',
        )
        cmd_text = _LAUNCHER_PATH.read_text(encoding='ascii')
        cmd_text = cmd_text.replace(
            'set "PY=%ROOT%.venv\\Scripts\\python.exe"',
            f'set "PY={sys.executable}"',
        )
        copy_cmd = folder / 'MO_DEMO_CAMERA_AI.cmd'
        copy_cmd.write_text(cmd_text, encoding='ascii')
        env = os.environ.copy()
        for key in ('CAM_IDX', 'RC', 'VID_ARG', 'EXTRA_ARGS'):
            env.pop(key, None)
        if extra_env:
            env.update(extra_env)
        quoted_parts = [f'"{copy_cmd}"']
        for arg in arguments:
            if any(ch in arg for ch in (' ', ',', '=', '(', ')', '!')):
                quoted_parts.append(f'"{arg}"')
            else:
                quoted_parts.append(arg)
        cmd_line = f'"{os.environ["ComSpec"]}" /d /c "{" ".join(quoted_parts)}"'
        return subprocess.run(
            cmd_line,
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=20,
        )

    def _parse_captured_argv(self, result):
        for line in result.stdout.splitlines():
            if line.startswith('CAPTURED_ARGV='):
                return json.loads(line.split('=', 1)[1])
        self.fail(f'No CAPTURED_ARGV line found. stdout={result.stdout!r} stderr={result.stderr!r}')

    def test_cmd_launcher_pure_ascii_and_unlimited_shift_loop_present(self):
        raw_bytes = _LAUNCHER_PATH.read_bytes()
        self.assertTrue(all(b < 128 for b in raw_bytes))
        text = raw_bytes.decode('ascii')
        self.assertIn(':collect_extra', text)
        self.assertIn('shift', text)
        self.assertIn('--preset', text)
        self.assertIn('--track-persons', text)
        self.assertNotIn('EnableDelayedExpansion', text)

    def test_cmd_launcher_forwards_14_plus_args_without_truncation_camera(self):
        trailing = [
            '--preset', 'recommended',
            '--device-profile', 'exam_clean',
            '--object-detector', 'on',
            '--object-imgsz', '640',
            '--object-conf', '0.25',
            '--object-every-n', '3',
            '--desk-roi', '0.05,0.40,0.95,1.0',
            '--class-conf', 'passingNotes=0.25,remote=0.45,cell_phone=0.22',
            '--save-alert-evidence',
        ]
        res = self._run_real_cmd_with_argv_capture(['--camera', '0', *trailing])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        argv = self._parse_captured_argv(res)
        self.assertEqual(argv, ['camera', '--camera', '0', *trailing])

    def test_cmd_launcher_forwards_12_plus_args_without_truncation_video(self):
        video_path = 'E:/a demo (1)!.avi'
        trailing = [
            '--once',
            '--preset', 'recommended',
            '--conf', '0.35',
            '--iou', '0.45',
            '--desk-roi', '0.05,0.40,0.95,1.0',
            '--class-conf', 'passingNotes=0.25,cell_phone=0.22',
            '--track-persons', 'on',
        ]
        res = self._run_real_cmd_with_argv_capture(['--video', video_path, *trailing])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        argv = self._parse_captured_argv(res)
        self.assertEqual(argv, ['demo', '--video', video_path, *trailing])

    def test_cmd_launcher_zero_extra_args_and_env_isolation(self):
        res = self._run_real_cmd_with_argv_capture(
            ['--camera', '2'], extra_env={'EXTRA_ARGS': '--injected-flag 999'},
        )
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        argv = self._parse_captured_argv(res)
        self.assertEqual(argv, ['camera', '--camera', '2'])

    def test_cmd_launcher_preserves_all_error_guards_and_exit_codes(self):
        for bad_args in (['--camera'], ['--camera', '--preset'], ['--video'], ['--video', '--once'], ['--unknown']):
            with self.subTest(bad_args=bad_args):
                res = self._run_real_cmd_with_argv_capture(bad_args)
                self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        cam_fail = self._run_real_cmd_with_argv_capture(['--camera', '0', '--preset', 'recommended'], exit_code=5)
        self.assertEqual(cam_fail.returncode, 5)
        vid_fail = self._run_real_cmd_with_argv_capture(['--video', 'E:/x.avi', '--once'], exit_code=4)
        self.assertEqual(vid_fail.returncode, 4)


class TestWave4BPresetAndPilotWarning(FixtureCase):
    """WP-SYS-2: --preset recommended + Pilot 3235b05a warning."""

    def test_preset_default_and_omitted_preserve_exact_legacy_defaults(self):
        base_cfg = runtime.load_config('realtime')
        eff_none, name_none = realtime.apply_realtime_preset(base_cfg, None)
        eff_def, name_def = realtime.apply_realtime_preset(base_cfg, 'default')
        self.assertEqual((name_none, name_def), ('default', 'default'))
        self.assertEqual(eff_none, base_cfg)
        self.assertEqual(eff_def, base_cfg)
        args = realtime.build_parser().parse_args(['--camera', '0'])
        aux = realtime._validate_cli_alert_and_object_args(args, eff_none)
        self.assertEqual(aux['device_profile'], 'exam_items')
        self.assertEqual(aux['obj_mode'], 'auto')
        self.assertAlmostEqual(aux['obj_conf'], 0.35)
        self.assertEqual(aux['obj_every_n'], 2)
        self.assertIsNone(aux['obj_imgsz'])
        self.assertFalse(aux['obj_roi_crop'])
        self.assertFalse(aux['paper_on'])
        self.assertFalse(aux['alert_cfg']['save_alert_evidence'])
        self.assertFalse(aux['track_persons'])

    def test_preset_recommended_applies_all_wave3_optimal_settings(self):
        base_cfg = runtime.load_config('realtime')
        eff, name = realtime.apply_realtime_preset(base_cfg, 'recommended')
        self.assertEqual(name, 'recommended')
        args = realtime.build_parser().parse_args(['--camera', '0', '--preset', 'recommended'])
        aux = realtime._validate_cli_alert_and_object_args(args, eff)
        self.assertEqual(aux['device_profile'], 'exam_clean')
        self.assertEqual(aux['obj_mode'], 'on')
        self.assertEqual(aux['obj_imgsz'], 640)
        self.assertAlmostEqual(aux['obj_conf'], 0.25)
        self.assertEqual(aux['obj_every_n'], 3)
        self.assertFalse(aux['obj_roi_crop'])
        self.assertTrue(aux['paper_on'])
        self.assertTrue(aux['alert_cfg']['save_alert_evidence'])
        self.assertTrue(aux['track_persons'])

    def test_preset_recommended_allows_every_explicit_cli_flag_to_override(self):
        base_cfg = runtime.load_config('realtime')
        eff, _ = realtime.apply_realtime_preset(base_cfg, 'recommended')
        args = realtime.build_parser().parse_args([
            '--camera', '0', '--preset', 'recommended',
            '--device-profile', 'handheld', '--object-detector', 'off',
            '--object-imgsz', '416', '--object-conf', '0.40',
            '--object-every-n', '5', '--object-roi-crop', 'on',
            '--paper-detector', 'off', '--no-save-alert-evidence', '--track-persons', 'off',
        ])
        aux = realtime._validate_cli_alert_and_object_args(args, eff)
        self.assertEqual(aux['device_profile'], 'handheld')
        self.assertEqual(aux['obj_mode'], 'off')
        self.assertEqual(aux['obj_imgsz'], 416)
        self.assertAlmostEqual(aux['obj_conf'], 0.40)
        self.assertEqual(aux['obj_every_n'], 5)
        self.assertTrue(aux['obj_roi_crop'])
        self.assertFalse(aux['paper_on'])
        self.assertFalse(aux['alert_cfg']['save_alert_evidence'])
        self.assertFalse(aux['track_persons'])

    def test_preset_invalid_rejected_fail_closed_and_user_main_forwards_preset(self):
        with self.assertRaises(ValueError):
            realtime.apply_realtime_preset({}, 'ultra_fast')
        user_main = _load_user_main_module('_user_main_preset_test')
        for sub_argv, force_vid in (
            (['camera', '--camera', '0', '--preset', 'recommended', '--track-persons', 'off', '--no-save-alert-evidence'], False),
            (['demo', '--video', 'E:/v.avi', '--preset', 'recommended', '--track-persons', 'on'], True),
        ):
            fwd = user_main._realtime_cli_args(user_main.build_parser().parse_args(sub_argv), force_video=force_vid)
            self.assertIn('--preset', fwd)
            self.assertIn('recommended', fwd)
            self.assertIn('--track-persons', fwd)
        # Omitted flags are not emitted
        plain = user_main._realtime_cli_args(user_main.build_parser().parse_args(['camera', '--camera', '0']))
        self.assertNotIn('--preset', plain)
        self.assertNotIn('--track-persons', plain)
        self.assertNotIn('--no-save-alert-evidence', plain)

    def test_pilot_checkpoint_warning_triggers_only_for_3235b05a_sha(self):
        pilot_path = runtime.HOME / 'models' / 'selected_5behaviors_20261022.pt'
        info = realtime.detect_pilot_checkpoint_warning(pilot_path)
        self.assertTrue(info['is_pilot'])
        self.assertIn('3235b05a', info['console_warning'])
        self.assertEqual(info['hud_note'], realtime.PILOT_CHECKPOINT_HUD_NOTE)

        other_pt = self.root / 'other_model.pt'
        other_pt.write_bytes(b'non-pilot-checkpoint')
        self.assertFalse(realtime.detect_pilot_checkpoint_warning(other_pt)['is_pilot'])
        self.assertFalse(realtime.detect_pilot_checkpoint_warning(self.root / 'missing.pt')['is_pilot'])

        fake_models = SimpleNamespace(
            load_model=lambda value: (object(), pilot_path),
            DEFAULT_PRETRAINED_YOLO11N=self.root / 'missing_yolo.pt',
        )
        stderr_buf = io.StringIO()
        with patch.object(realtime, 'import_module', return_value=fake_models), \
             patch.object(sys, 'stderr', stderr_buf):
            rc = realtime.main(['--check', '--object-detector', 'off'])
        self.assertEqual(rc, 0)
        self.assertIn('3235b05a', stderr_buf.getvalue())

    def test_hud_renders_compact_pilot_warning_without_breaking_geometry(self):
        import numpy as np

        frame = np.full((480, 640, 3), 30, dtype=np.uint8)
        match = {'matched': True, 'exact_match': True, 'reason': 'exact_match', 'age_seconds': 0.01, 'frame_lag': 0, 'boxes': [], 'elapsed_ms': 12.0}
        plain_panel = hud.format_status_panel(match, source_mode='live_webcam')
        self.assertIsNone(plain_panel['model_warning'])
        warn_panel = hud.format_status_panel(match, source_mode='live_webcam', model_warning=realtime.PILOT_CHECKPOINT_HUD_NOTE)
        self.assertEqual(warn_panel['model_warning'], realtime.PILOT_CHECKPOINT_HUD_NOTE)
        self.assertIn(realtime.PILOT_CHECKPOINT_HUD_NOTE, warn_panel['lines'])

        out_plain = hud.draw_frame_overlay(frame, match, source_mode='live_webcam')
        out_warn = hud.draw_frame_overlay(frame, match, source_mode='live_webcam', model_warning=realtime.PILOT_CHECKPOINT_HUD_NOTE)
        self.assertFalse(np.array_equal(out_plain, out_warn))
        self.assertTrue(np.array_equal(frame, np.full((480, 640, 3), 30, dtype=np.uint8)))
        # Narrow frame 280x200 remains safe
        narrow = np.full((200, 280, 3), 25, dtype=np.uint8)
        out_narrow = hud.draw_frame_overlay(narrow, match, source_mode='backup_video', model_warning=realtime.PILOT_CHECKPOINT_HUD_NOTE)
        self.assertEqual(out_narrow.shape, (200, 280, 3))


class TestWave4BPredict11Labels(FixtureCase):
    """WP-SYS-3: Opt-in 11-label inference in scripts/predict.py & 03_user/main.py."""

    def test_predict_default_mode_unchanged_and_no_aux_loaded(self):
        image, _ = self.pair()
        model = SimpleNamespace(predict=Mock(return_value=iter([SimpleNamespace(boxes=[])])))
        out_dir = self.root / 'predict_legacy_run'
        out_dir.mkdir()
        with patch.object(predict, 'load_model', return_value=(model, self.root / 'm.pt')), \
             patch.object(predict, 'load_object_detector') as obj_loader, \
             patch.object(predict, 'new_run', return_value=out_dir):
            run = predict.predict_source(image)
        obj_loader.assert_not_called()
        meta = json.loads((run / 'prediction.json').read_text(encoding='utf-8'))
        self.assertFalse(meta['approved'])
        self.assertFalse(meta['training_accepted'])
        self.assertNotIn('full_11_labels', meta)

    def test_predict_full_11_labels_image_merges_behavior_object_paper_and_renders_media(self):
        import cv2
        import numpy as np

        img_path = self.root / 'desk_scene.png'
        img = np.full((480, 640, 3), 50, dtype=np.uint8)
        cv2.rectangle(img, (180, 250), (420, 420), (242, 242, 242), -1)  # exam_paper
        cv2.rectangle(img, (465, 315), (535, 380), (240, 240, 240), -1)  # small_paper_suspect
        cv2.imwrite(str(img_path), img)
        before_sha = runtime.sha256(img_path)

        beh_model = SimpleNamespace(predict=Mock(return_value=iter([
            _FakeResult([([50, 30, 170, 230], 2, 0.88)], orig_img=img),
        ])))
        obj_model = SimpleNamespace(predict=Mock(return_value=[
            _FakeResult([
                ([40, 20, 180, 240], 0, 0.91),
                ([100, 190, 140, 225], 67, 0.77),
                ([200, 200, 260, 250], 73, 0.68),
            ]),
        ]))
        out_dir = self.root / 'predict_11_img'
        out_dir.mkdir()
        with patch.object(predict, 'load_model', return_value=(beh_model, self.root / 'm.pt')), \
             patch.object(predict, 'load_object_detector', return_value=(obj_model, self.root / 'yolo11n.pt', {0: 'person', 65: 'remote', 67: 'cell phone', 73: 'book'})), \
             patch.object(predict, 'new_run', return_value=out_dir):
            run = predict.predict_source(img_path, full_11_labels=True)

        self.assertEqual(runtime.sha256(img_path), before_sha)
        meta = json.loads((run / 'prediction.json').read_text(encoding='utf-8'))
        rows = [json.loads(line) for line in (run / 'proposals.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertTrue(meta['full_11_labels'])
        self.assertFalse(meta['approved'])
        self.assertFalse(meta['training_accepted'])
        self.assertFalse(rows[0]['approved'])
        self.assertFalse(rows[0]['training_accepted'])
        found_names = {det['class_name'] for det in rows[0]['detections']}
        self.assertTrue({'leftSideMove', 'person', 'cell phone', 'book', 'exam_paper', 'small_paper_suspect'}.issubset(found_names))
        rendered_path = Path(meta['rendered_media'])
        self.assertTrue(rendered_path.is_file())
        self.assertNotEqual(runtime.sha256(rendered_path), before_sha)

    def test_predict_full_11_labels_video_processes_frames_and_writes_rendered_video(self):
        import cv2
        import numpy as np

        vid_path = self.root / 'toy11.avi'
        writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (160, 120))
        frames = [np.full((120, 160, 3), 40 + i * 20, dtype=np.uint8) for i in range(3)]
        for frm in frames:
            writer.write(frm)
        writer.release()
        before_sha = runtime.sha256(vid_path)

        beh_model = SimpleNamespace(predict=Mock(return_value=iter([
            _FakeResult([([10, 10, 60, 80], 0, 0.85)], orig_img=frm) for frm in frames
        ])))
        obj_model = SimpleNamespace(predict=Mock(return_value=[
            _FakeResult([([70, 20, 110, 90], 67, 0.72)]),
        ]))
        out_dir = self.root / 'predict_11_vid'
        out_dir.mkdir()
        with patch.object(predict, 'load_model', return_value=(beh_model, self.root / 'm.pt')), \
             patch.object(predict, 'load_object_detector', return_value=(obj_model, self.root / 'yolo11n.pt', {0: 'person', 67: 'cell phone', 73: 'book'})), \
             patch.object(predict, 'new_run', return_value=out_dir):
            run = predict.predict_source(vid_path, full_11_labels=True, device_profile='exam_clean', paper_detector='off')

        self.assertEqual(runtime.sha256(vid_path), before_sha)
        meta = json.loads((run / 'prediction.json').read_text(encoding='utf-8'))
        self.assertEqual(meta['frames'], 3)
        self.assertFalse(meta['paper_detector']['enabled'])
        self.assertEqual(meta['object_detector']['device_profile'], 'exam_clean')
        out_vid = Path(meta['rendered_media'])
        self.assertTrue(out_vid.is_file())
        cap = cv2.VideoCapture(str(out_vid))
        read_count = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            read_count += 1
        cap.release()
        self.assertEqual(read_count, 3)

    def test_predict_full_11_labels_flag_overrides_and_fail_closed_validation(self):
        image, _ = self.pair()
        bad_cases = (
            {'device_profile': 'invalid_profile'},
            {'object_imgsz': 400},
            {'object_conf': 1.5},
            {'paper_detector': 'maybe'},
            {'desk_roi': '0.9,0.2,0.1,0.8'},
            {'full_11_labels': 'yes'},
        )
        for kwargs in bad_cases:
            with self.subTest(kwargs=kwargs), patch.object(predict, 'load_model') as loader, self.assertRaises(ValueError):
                predict.predict_source(image, **kwargs)
            loader.assert_not_called()

    def test_user_main_predict_forwards_full_11_labels_flags(self):
        user_main = _load_user_main_module('_user_main_predict_test')
        parsed = user_main.build_parser().parse_args([
            'predict', '--source', 'E:/img.jpg', '--full-11-labels',
            '--device-profile', 'exam_clean', '--object-imgsz', '640',
            '--object-conf', '0.25', '--paper-detector', 'on', '--desk-roi', '0.05,0.40,0.95,1.0',
        ])
        fwd = user_main._predict_cli_args(parsed)
        for tok in ('--source', 'E:/img.jpg', '--full-11-labels', '--device-profile', 'exam_clean',
                    '--object-imgsz', '640', '--object-conf', '0.25', '--paper-detector', 'on',
                    '--desk-roi', '0.05,0.40,0.95,1.0'):
            self.assertIn(tok, fwd)
        plain = user_main._predict_cli_args(user_main.build_parser().parse_args(['predict', '--source', 'E:/img.jpg']))
        self.assertEqual(plain, ['--source', 'E:/img.jpg'])


class TestWave4BTrackerAndPerPersonAlerts(FixtureCase):
    """WP-SYS-4: SimpleIoUTracker + per-person alerts.py + HUD #P1/#P2 + realtime wiring."""

    def test_tracker_assigns_stable_ids_across_motion_and_brief_occlusion(self):
        trk = tracker.SimpleIoUTracker(iou_threshold=0.25, max_missing=2)
        a1 = trk.update_tracks([[20, 40, 140, 240], [380, 40, 500, 240]])
        self.assertEqual([x['track_id'] for x in a1], ['P1', 'P2'])
        # Slight motion -> stable IDs
        a2 = trk.update_tracks([[26, 44, 146, 244], [375, 42, 495, 242]])
        self.assertEqual([x['track_id'] for x in a2], ['P1', 'P2'])
        # P2 occluded for 2 calls (<= max_missing=2) then reappears -> still P2
        trk.update_tracks([[28, 45, 148, 245]])
        trk.update_tracks([[28, 45, 148, 245]])
        a5 = trk.update_tracks([[28, 45, 148, 245], [376, 42, 496, 242]])
        self.assertEqual([x['track_id'] for x in a5], ['P1', 'P2'])
        # P2 disappears for 3 calls (> max_missing=2) -> retired; reappearing gets P3
        for _ in range(3):
            trk.update_tracks([[28, 45, 148, 245]])
        a9 = trk.update_tracks([[28, 45, 148, 245], [376, 42, 496, 242]])
        self.assertEqual([x['track_id'] for x in a9], ['P1', 'P3'])

    def test_tracker_greedy_iou_matching_no_swap_and_invalid_params_rejected(self):
        for bad in (
            {'iou_threshold': 0.0}, {'iou_threshold': 1.1}, {'iou_threshold': True},
            {'iou_threshold': float('nan')}, {'max_missing': -1}, {'max_missing': False},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tracker.SimpleIoUTracker(**bad)
        trk = tracker.SimpleIoUTracker(iou_threshold=0.25, max_missing=3)
        trk.update_tracks([[100, 50, 200, 200], [210, 50, 310, 200]])
        # Reverse order in detection array -> greedy IoU still maps each to its true ID without swap
        res = trk.update_tracks([[212, 52, 312, 202], [102, 52, 202, 202]])
        self.assertEqual([r['track_id'] for r in res], ['P2', 'P1'])

    def test_tracker_associates_behavior_and_desk_objects_to_owning_person(self):
        trk = tracker.SimpleIoUTracker()
        beh_boxes = [([30, 50, 140, 220], 2, 0.85), ([390, 50, 500, 220], 1, 0.90)]
        obj_boxes = [
            {'xyxy': [20, 40, 150, 240], 'class_id': 0, 'class_name': 'person', 'confidence': 0.94},
            {'xyxy': [380, 40, 510, 240], 'class_id': 0, 'class_name': 'person', 'confidence': 0.93},
            {'xyxy': [65, 250, 105, 290], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.78},
            {'xyxy': [570, 420, 620, 460], 'class_id': 901, 'class_name': 'small_paper_suspect', 'confidence': 0.81},
        ]
        beh_tids, tracked_objs = trk.assign_detections(beh_boxes, obj_boxes)
        self.assertEqual(beh_tids, ['P1', 'P2'])
        by_cls = {(o['class_name'], o['xyxy'][0]): o['track_id'] for o in tracked_objs}
        self.assertEqual(by_cls[('person', 20)], 'P1')
        self.assertEqual(by_cls[('person', 380)], 'P2')
        self.assertEqual(by_cls[('cell phone', 65)], 'P1')
        self.assertIsNone(by_cls[('small_paper_suspect', 570)])

    def test_alerts_per_person_no_cross_accumulation_between_two_students(self):
        cfg = {'alert_confirm_frames': 3, 'alert_confirm_seconds': 0.5, 'alert_max_gap_frames': 1}
        tracked_engine = alerts.AlertConfirmationEngine(alert_config=cfg, per_person_tracking=True)
        legacy_engine = alerts.AlertConfirmationEngine(alert_config=cfg, per_person_tracking=False)
        sequence = [
            (0.0, [([20, 40, 140, 220], 2, 0.86)], ['P1']),
            (0.4, [([380, 40, 500, 220], 2, 0.86)], ['P2']),
            (0.8, [([20, 40, 140, 220], 2, 0.86)], ['P1']),
            (1.2, [([380, 40, 500, 220], 2, 0.86)], ['P2']),
        ]
        tracked_confirmed, legacy_confirmed = [], []
        for ts, boxes, tids in sequence:
            n_trk, _ = tracked_engine.evaluate_frame(boxes, now=ts, behavior_track_ids=tids)
            n_leg, _ = legacy_engine.evaluate_frame(boxes, now=ts)
            tracked_confirmed.extend(n_trk)
            legacy_confirmed.extend(n_leg)
        # Per-person tracking prevents cross-accumulation (each student only hit 2/3 times)
        self.assertEqual(tracked_confirmed, [])
        # Legacy per-class mode would have combined them into 1 confirmed alert
        self.assertEqual(len(legacy_confirmed), 1)

    def test_alerts_per_person_independent_confirm_cooldown_and_slot_pruning(self):
        engine = alerts.AlertConfirmationEngine(
            alert_config={
                'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.4,
                'alert_max_gap_frames': 0, 'alert_release_frames': 2, 'alert_cooldown_seconds': 5.0,
            },
            per_person_tracking=True,
        )
        # P1 confirms on frame 2; P2 independently confirms on frame 3 without being blocked by P1's cooldown
        engine.evaluate_frame([([10, 10, 80, 100], 2, 0.85)], now=0.0, behavior_track_ids=['P1'])
        n1, s1 = engine.evaluate_frame(
            [([10, 10, 80, 100], 2, 0.88), ([300, 10, 380, 100], 2, 0.84)],
            now=0.5, behavior_track_ids=['P1', 'P2'],
        )
        self.assertEqual(len(n1), 1)
        self.assertEqual(n1[0]['track_id'], 'P1')
        self.assertEqual(s1['primary_track_id'], 'P1')
        self.assertIn(('P1', 'leftSideMove'), s1['confirmed_tracks'])
        self.assertIn(('P2', 'leftSideMove'), s1['suspect_tracks'])

        n2, _ = engine.evaluate_frame([([300, 10, 380, 100], 2, 0.90)], now=1.0, behavior_track_ids=['P2'])
        self.assertEqual(len(n2), 1)
        self.assertEqual(n2[0]['track_id'], 'P2')
        # Release + pass cooldown -> dynamic slots are pruned cleanly (no memory leak)
        engine.evaluate_frame([], now=1.5)
        engine.evaluate_frame([], now=2.0)
        engine.evaluate_frame([], now=10.0)
        self.assertEqual(engine._slots, {})

    def test_hud_displays_track_id_badges_and_per_person_alert_highlight(self):
        import cv2
        import numpy as np

        match = {
            'matched': True, 'exact_match': True, 'reason': 'exact_match',
            'age_seconds': 0.01, 'frame_lag': 0,
            'boxes': [([20, 80, 150, 260], 2, 0.87), ([360, 80, 490, 260], 2, 0.83)],
            'behavior_track_ids': ['P1', 'P2'],
            'elapsed_ms': 18.0,
        }
        objects = [
            {'xyxy': [15, 75, 160, 270], 'class_id': 0, 'class_name': 'person', 'confidence': 0.92, 'track_id': 'P1'},
            {'xyxy': [355, 75, 500, 270], 'class_id': 0, 'class_name': 'person', 'confidence': 0.91, 'track_id': 'P2'},
        ]
        alert_state = {
            'level': 'CONFIRMED_ALERT',
            'primary_label_vi': 'Quay trai',
            'primary_track_id': 'P1',
            'confirmed_classes': ('leftSideMove',),
            'suspect_classes': (),
            'confirmed_tracks': (('P1', 'leftSideMove'),),
            'suspect_tracks': (),
            'confirmed_events_total': 1,
            'primary_hits': 3,
            'confirm_frames_target': 3,
        }
        panel = hud.format_status_panel(match, source_mode='live_webcam', alert_state=alert_state, object_boxes=objects)
        self.assertIn('CANH BAO XAC NHAN: #P1 Quay trai (#1)', panel['alert_badge'])
        self.assertIn('#P1 Quay trai (87%)', panel['behaviors_vi'])
        self.assertIn('#P2 Quay trai (83%)', panel['behaviors_vi'])
        self.assertIn('#P1 Nguoi (92%)', panel['object_detections_vi'])

        placements = hud._compute_box_label_layout(
            cv2, match['boxes'], 640, 480, top_bar_h=62, bottom_top=440,
            alert_state=alert_state, object_boxes=objects, behavior_track_ids=['P1', 'P2'],
        )
        p1_beh = [p for p in placements if p.get('track_id') == 'P1' and not p.get('is_object')][0]
        p2_beh = [p for p in placements if p.get('track_id') == 'P2' and not p.get('is_object')][0]
        self.assertTrue(p1_beh['label_text'].startswith('#P1 '))
        self.assertTrue(p2_beh['label_text'].startswith('#P2 '))
        # Only P1 is highlighted in confirmed red; P2 keeps standard class color
        self.assertEqual(p1_beh['bg_color'], (20, 25, 215))
        self.assertNotEqual(p2_beh['bg_color'], (20, 25, 215))
        rendered = hud.draw_frame_overlay(
            np.full((480, 640, 3), 30, dtype=np.uint8), match,
            source_mode='live_webcam', alert_state=alert_state, object_boxes=objects,
        )
        self.assertEqual(rendered.shape, (480, 640, 3))

    def test_offline_realtime_with_track_persons_on_and_disconnect_reset(self):
        import numpy as np

        frames = [(i + 1, float(i) * 0.4, np.full((240, 320, 3), 40, dtype=np.uint8)) for i in range(4)]

        def alternating_predictor(frame, fid, stamp):
            if fid in (1, 3):
                return [([20, 40, 110, 180], 2, 0.86)]
            return [([190, 40, 280, 180], 2, 0.86)]

        out_dir = self.root / 'offline_tracked'
        res = realtime.run_offline_frames(
            frames, alternating_predictor, run_dir=out_dir, write_session=True, render=True,
            track_persons=True,
            alert_config={'alert_confirm_frames': 3, 'alert_confirm_seconds': 0.5, 'alert_max_gap_frames': 1},
        )
        saved = json.loads(res['session_path'].read_text(encoding='utf-8'))
        self.assertTrue(saved['person_tracking']['enabled'])
        self.assertEqual(saved['person_tracking']['tracks_assigned_total'], 2)
        self.assertEqual(saved['confirmed_alerts'], [])
        self.assertEqual(res['frames'][0]['behavior_track_ids'], ['P1'])
        self.assertEqual(res['frames'][1]['behavior_track_ids'], ['P2'])

        # Disconnect resets tracker cleanly
        trk = tracker.SimpleIoUTracker()
        trk.update_tracks([[10, 10, 80, 100]])
        trk.reset_tracks()
        self.assertEqual(trk.update_tracks([[10, 10, 80, 100]])[0]['track_id'], 'P1')

    def test_wave4b_import_safety_and_ponytail_gates(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(_WORKSPACE_ROOT / '01_code'), str(_WORKSPACE_ROOT / '03_user')])
        for mod in ('camera.tracker', 'camera.alerts', 'camera.hud', 'camera.realtime', 'scripts.predict'):
            with self.subTest(mod=mod):
                r = subprocess.run(
                    [
                        sys.executable, '-B', '-c',
                        f'import json, sys; __import__({mod!r}); '
                        'print(json.dumps([m for m in ("torch", "ultralytics", "cv2", "numpy") if m in sys.modules]))',
                    ],
                    cwd=_WORKSPACE_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(json.loads(r.stdout.strip().splitlines()[-1]), [])

        tracker_src = (_WORKSPACE_ROOT / '03_user' / 'camera' / 'tracker.py').read_text(encoding='utf-8')
        tree = ast.parse(tracker_src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.assertLessEqual(node.end_lineno - node.lineno + 1, 65, f'{node.name} exceeds 65L')
        self.assertNotIn(';', tracker_src)


if __name__ == '__main__':
    unittest.main()
