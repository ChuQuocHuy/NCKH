"""Offline tests for realtime frame-to-box matching, overlay safety, HUD, backup video demo,
cleanup, and WC-01..WC-05 launcher/session regressions.

No hardware webcam is opened or tested here; every offline/video simulation records
production_certified=False and real_webcam_tested=False.
"""
import inspect
import json
import os
import re
import subprocess
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tests.support import FixtureCase
from core import runtime
from core.runtime import NAMES, sha256
from camera import realtime

_TEST_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_LAUNCHER_PATH = _TEST_WORKSPACE_ROOT / 'MO_DEMO_CAMERA_AI.cmd'
_USER_DIR_LOCAL = _TEST_WORKSPACE_ROOT / '03_user'
_USER_MAIN_PATH = _USER_DIR_LOCAL / 'main.py'


class _FakeBox:
    def __init__(self, xyxy, cls_id, conf):
        self._xyxy = xyxy
        self._cls = cls_id
        self._conf = conf

    @property
    def xyxy(self):
        return [SimpleNamespace(tolist=lambda: list(self._xyxy))]

    @property
    def cls(self):
        return SimpleNamespace(item=lambda: self._cls)

    @property
    def conf(self):
        return SimpleNamespace(item=lambda: self._conf)


class _FakeModel:
    def __init__(self, boxes=None):
        self.names = {i: name for i, name in enumerate(NAMES)}
        self._boxes = boxes if boxes is not None else [([12, 16, 72, 96], 3, 0.86)]
        self.calls = 0
        self.predict_kwargs = []

    def predict(self, source, **kwargs):
        self.calls += 1
        self.predict_kwargs.append(dict(kwargs))
        return [SimpleNamespace(boxes=[_FakeBox(coords, cid, conf) for coords, cid, conf in self._boxes])]


class _FakeCapture:
    def __init__(self, frames, *, fps=20.0, stall_after=None, fail_on_release=False):
        self._frames = list(frames)
        self._fps = fps
        self._stall_after = stall_after
        self._fail_on_release = fail_on_release
        self._idx = 0
        self.released = False
        self.set_calls = []

    def isOpened(self):
        return not self.released

    def get(self, prop_id):
        return self._fps

    def set(self, prop_id, value):
        self.set_calls.append((prop_id, value))
        if prop_id == 1 and value == 0:
            self._idx = 0
        return True

    def read(self):
        if self.released:
            return False, None
        if self._stall_after is not None and self._idx >= self._stall_after:
            return False, None
        if self._idx < len(self._frames):
            frame = self._frames[self._idx]
            self._idx += 1
            return True, frame
        return False, None

    def release(self):
        self.released = True
        if self._fail_on_release:
            raise RuntimeError('synthetic release failure')


class _FakeCv2:
    CAP_PROP_FPS = 5
    CAP_PROP_POS_FRAMES = 1
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4
    CAP_DSHOW = 700

    def __init__(self, key_sequence):
        self._keys = list(key_sequence)
        self.shown = []
        self.destroyed = False
        self.saved_images = []

    def imshow(self, title, frame):
        self.shown.append((title, frame.copy()))

    def waitKey(self, delay_ms):
        if self._keys:
            return self._keys.pop(0)
        return ord('q')

    def destroyAllWindows(self):
        self.destroyed = True

    def imwrite(self, path, frame):
        import cv2
        self.saved_images.append(Path(path))
        return cv2.imwrite(path, frame)


class _PureFrame:
    """Lightweight stdlib frame stand-in for pure-Python regression tests (no numpy/cv2)."""

    shape = (32, 48, 3)

    def __init__(self, fid):
        self.fid = fid


class RealtimeImportSafetyTests(unittest.TestCase):
    def test_import_realtime_has_no_camera_threads_or_heavy_imports(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(runtime.CODE_DIR), str(runtime.TEST_DIR), str(_USER_DIR_LOCAL)])
        code = (
            "import sys, os, socket, threading, importlib\n"
            "from unittest.mock import patch\n"
            "deny = lambda *a, **k: (_ for _ in ()).throw(AssertionError('Import side effect'))\n"
            "with patch.object(os, 'mkdir', deny), patch.object(threading.Thread, 'start', deny), "
            "patch.object(socket.socket, 'connect', deny):\n"
            "    mod = importlib.import_module('camera.realtime')\n"
            "assert hasattr(mod, 'match_prediction_to_frame')\n"
            "assert hasattr(mod, 'draw_frame_overlay')\n"
            "assert hasattr(mod, 'render_disconnect_banner')\n"
            "assert hasattr(mod, 'format_status_panel')\n"
            "assert hasattr(mod, 'run_offline_frames')\n"
            "assert not any(x in sys.modules for x in ('cv2', 'torch', 'ultralytics'))\n"
            "print('REALTIME_IMPORT_CLEAN')\n"
        )
        r = subprocess.run(
            [sys.executable, '-B', '-c', code],
            cwd=_USER_DIR_LOCAL,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('REALTIME_IMPORT_CLEAN', r.stdout)


class RealtimeMatchingPureTests(FixtureCase):
    def test_exact_frame_match_and_clamping_within_bounds(self):
        pred = (
            7,
            10.0,
            (64, 80),
            [
                ([-10, -5, 95, 70], 1, 0.88),
                ([10, 12, 40, 50], 3, 0.72),
                ([200, 200, 250, 250], 0, 0.60),  # completely outside -> dropped
                ([10, 10, 10, 30], 2, 0.50),      # zero width -> dropped
            ],
            18.5,
        )
        match = realtime.match_prediction_to_frame(
            current_frame_id=7,
            current_stamp=10.05,
            current_frame_shape=(64, 80, 3),
            prediction=pred,
            max_detection_age_seconds=1.0,
            max_frame_lag=0,
        )
        self.assertTrue(match['matched'])
        self.assertTrue(match['exact_match'])
        self.assertEqual(match['reason'], 'exact_match')
        self.assertEqual(match['frame_lag'], 0)
        self.assertEqual(match['clamped_boxes'], 1)
        self.assertEqual(match['dropped_boxes'], 2)
        self.assertEqual(len(match['boxes']), 2)
        self.assertEqual(match['boxes'][0][0], [0, 0, 79, 63])
        self.assertEqual(match['boxes'][1][0], [10, 12, 40, 50])
        hud = realtime.format_hud_text(match, fps=25.0, max_frame_lag=0)
        self.assertIn('EXACT (lag=0)', hud)
        self.assertIn('exact-only', hud)
        self.assertIn('DANG CHAY', hud)
        self.assertIn('18.5ms', hud)

    def test_stale_prediction_rejected(self):
        pred = (3, 1.0, (64, 64), [([4, 4, 30, 30], 0, 0.9)], 12.0)
        match = realtime.match_prediction_to_frame(
            current_frame_id=4,
            current_stamp=2.5,
            current_frame_shape=(64, 64),
            prediction=pred,
            max_detection_age_seconds=1.0,
        )
        self.assertFalse(match['matched'])
        self.assertFalse(match['exact_match'])
        self.assertEqual(match['reason'], 'stale_prediction')
        self.assertEqual(match['frame_lag'], 1)
        self.assertEqual(match['boxes'], [])
        hud = realtime.format_hud_text(match, fps=20.0)
        self.assertIn('DU DOAN QUA HAN', hud)

    def test_shape_mismatch_rejected(self):
        pred = (5, 1.0, (120, 160), [([10, 10, 50, 50], 4, 0.85)], 14.0)
        match = realtime.match_prediction_to_frame(
            current_frame_id=5,
            current_stamp=1.01,
            current_frame_shape=(64, 80),
            prediction=pred,
            max_detection_age_seconds=1.0,
        )
        self.assertFalse(match['matched'])
        self.assertFalse(match['exact_match'])
        self.assertEqual(match['reason'], 'shape_mismatch')
        self.assertEqual(match['pred_frame_shape'], (120, 160))
        self.assertEqual(match['frame_shape'], (64, 80))
        self.assertEqual(match['boxes'], [])

    def test_max_frame_lag_enforces_exact_or_bounded_matching(self):
        pred = (2, 1.0, (64, 64), [([5, 5, 30, 30], 2, 0.77)], 15.0)
        rejected = realtime.match_prediction_to_frame(
            current_frame_id=3,
            current_stamp=1.04,
            current_frame_shape=(64, 64),
            prediction=pred,
            max_detection_age_seconds=1.0,
            max_frame_lag=0,
        )
        self.assertFalse(rejected['matched'])
        self.assertEqual(rejected['reason'], 'frame_lag_exceeded')
        self.assertEqual(rejected['frame_lag'], 1)

        accepted = realtime.match_prediction_to_frame(
            current_frame_id=3,
            current_stamp=1.04,
            current_frame_shape=(64, 64),
            prediction=pred,
            max_detection_age_seconds=1.0,
            max_frame_lag=2,
        )
        self.assertTrue(accepted['matched'])
        self.assertFalse(accepted['exact_match'])
        self.assertEqual(accepted['reason'], 'lagged_match')
        self.assertEqual(accepted['frame_lag'], 1)

    def test_no_prediction_returns_waiting_hud_without_boxes(self):
        match = realtime.match_prediction_to_frame(
            current_frame_id=1,
            current_stamp=0.0,
            current_frame_shape=(64, 80),
            prediction=None,
            max_detection_age_seconds=1.0,
        )
        self.assertFalse(match['matched'])
        self.assertFalse(match['exact_match'])
        self.assertEqual(match['reason'], 'no_prediction')
        self.assertIsNone(match['frame_lag'])
        self.assertEqual(match['boxes'], [])
        self.assertIn('waiting AI', realtime.format_hud_text(match, fps=15.0))

    def test_invalid_future_frame_order_rejected(self):
        pred = (10, 5.0, (64, 64), [([5, 5, 20, 20], 1, 0.9)], 10.0)
        match = realtime.match_prediction_to_frame(
            current_frame_id=9,
            current_stamp=5.0,
            current_frame_shape=(64, 64),
            prediction=pred,
            max_detection_age_seconds=1.0,
        )
        self.assertFalse(match['matched'])
        self.assertEqual(match['reason'], 'invalid_order')
        self.assertEqual(match['boxes'], [])

    def test_draw_frame_overlay_does_not_mutate_source_frame(self):
        import numpy as np

        frame = np.zeros((64, 96, 3), dtype=np.uint8)
        before = frame.copy()
        pred = (1, 0.0, (64, 96), [([8, 8, 40, 48], 3, 0.91)], 9.0)
        match = realtime.match_prediction_to_frame(1, 0.0, frame.shape, pred, 1.0, max_frame_lag=0)
        canvas = realtime.draw_frame_overlay(frame, match, names=NAMES, fps=20.0, max_frame_lag=0)
        self.assertTrue((frame == before).all())
        self.assertEqual(canvas.shape, frame.shape)
        self.assertFalse((canvas == before).all())

    def test_draw_frame_overlay_preserves_class_color_and_thinner_border_on_lagged_match(self):
        import numpy as np

        for cid in range(len(NAMES)):
            with self.subTest(class_id=cid):
                frame = np.zeros((300, 400, 3), dtype=np.uint8)
                pred = (5, 1.0, (300, 400), [([80, 110, 180, 210], cid, 0.85)], 20.0)
                exact = realtime.match_prediction_to_frame(5, 1.0, frame.shape, pred, 1.0)
                lagged = realtime.match_prediction_to_frame(7, 1.08, frame.shape, pred, 1.0)
                self.assertTrue(exact['matched'] and exact['exact_match'])
                self.assertTrue(lagged['matched'] and not lagged['exact_match'])
                self.assertEqual(lagged['reason'], 'lagged_match')
                self.assertEqual(lagged['frame_lag'], 2)

                exact_canvas = realtime.draw_frame_overlay(frame, exact, names=NAMES, fps=20.0, source_mode='live_webcam')
                lagged_canvas = realtime.draw_frame_overlay(frame, lagged, names=NAMES, fps=20.0, source_mode='live_webcam')

                expected_bgr = realtime._CLASS_COLORS_BGR[cid]
                self.assertNotEqual(expected_bgr, (0, 180, 255))
                self.assertEqual(tuple(int(v) for v in lagged_canvas[160, 80]), expected_bgr)
                self.assertEqual(tuple(int(v) for v in exact_canvas[160, 80]), expected_bgr)

                # Vertical left-edge strip (outside HUD bars and text label): thickness=2 > thickness=1
                color_arr = np.array(expected_bgr, dtype=np.uint8)
                exact_edge_px = int(np.all(exact_canvas[130:190, 76:85] == color_arr, axis=2).sum())
                lagged_edge_px = int(np.all(lagged_canvas[130:190, 76:85] == color_arr, axis=2).sum())
                self.assertEqual(lagged_edge_px, 60)
                self.assertGreaterEqual(exact_edge_px, 120)
                self.assertGreater(exact_edge_px, lagged_edge_px)

                hud_lagged = realtime.format_hud_text(lagged, fps=20.0)
                self.assertIn('LAG 2f', hud_lagged)

    def test_status_panel_disclaimer_controls_and_non_accusatory_language(self):
        pred = (
            1,
            1.0,
            (480, 640),
            [
                ([20, 30, 180, 240], 0, 0.64),
                ([200, 40, 360, 260], 3, 0.875),
            ],
            42.0,
        )
        match = realtime.match_prediction_to_frame(1, 1.02, (480, 640, 3), pred, 1.0, max_frame_lag=1)
        panel = realtime.format_status_panel(
            match,
            names=NAMES,
            fps=18.5,
            max_frame_lag=1,
            ai_fps=5.2,
            ai_ms=42.0,
            source_mode='backup_video',
        )
        self.assertEqual(panel['status'], 'DANG CHAY')
        self.assertEqual(panel['source_badge'], 'NGUON: VIDEO DEMO DU PHONG')
        self.assertEqual(
            panel['disclaimer_line'],
            'AI chi dua dau hieu ho tro giam thi - khong ket luan gian lan',
        )
        self.assertEqual(
            panel['controls_line'],
            'Q/Esc: Thoat | Space: Tam dung | S: Chup HUD | C: Luu anh goc',
        )
        self.assertIn('backwardMove (64.0%)', panel['behaviors'])
        self.assertIn('passingNotes (87.5%)', panel['behaviors'])
        self.assertIn('Quay sau (64%)', panel['behaviors_vi'])
        self.assertIn('Trao giay (88%)', panel['behaviors_vi'])
        self.assertIn('Quay sau', panel['behavior_summary'])
        self.assertIn('Trao giay', panel['behavior_summary'])
        joined_lower = ' '.join(panel['lines']).lower()
        self.assertIn('khong ket luan gian lan', joined_lower)
        self.assertNotIn('phat hien gian lan', joined_lower)
        self.assertNotIn('vi pham quy che', joined_lower)
        self.assertNotIn('xac nhan gian lan', joined_lower)

        paused_panel = realtime.format_status_panel(match, paused=True, source_mode='live_webcam')
        self.assertEqual(paused_panel['status'], 'TAM DUNG')
        self.assertEqual(paused_panel['source_badge'], 'NGUON: WEBCAM TRUC TIEP')

        disc_panel = realtime.format_status_panel(match, disconnected=True, source_mode='live_webcam')
        self.assertEqual(disc_panel['status'], 'MAT KET NOI CAMERA')

    def test_render_disconnect_banner_renders_warning_without_mutating_input(self):
        import numpy as np

        frame = np.full((240, 360, 3), 120, dtype=np.uint8)
        before = frame.copy()
        banner = realtime.render_disconnect_banner(
            frame,
            disconnect_events=2,
            timeout_seconds=5.0,
            source_mode='live_webcam',
            last_error='Camera read timeout',
        )
        self.assertTrue((frame == before).all())
        self.assertEqual(banner.shape, frame.shape)
        self.assertFalse((banner == before).all())

        shape_banner = realtime.render_disconnect_banner((480, 640), disconnect_events=1)
        self.assertEqual(shape_banner.shape, (480, 640, 3))

    def test_sanitize_boxes_does_not_count_valid_frame_edges_as_clamped(self):
        edge_boxes = [
            ([0.0, 0.0, 640.0, 480.0], 0, 0.90),
            ([100.0, 50.0, 640.0, 479.8], 1, 0.82),
            ([0.0, 12.0, 320.0, 480.0], 3, 0.77),
        ]
        safe, clamped, dropped = realtime._sanitize_boxes(edge_boxes, (480, 640))
        self.assertEqual(clamped, 0)
        self.assertEqual(dropped, 0)
        self.assertEqual(len(safe), 3)
        for (x1, y1, x2, y2), _, _ in safe:
            self.assertGreaterEqual(x1, 0)
            self.assertGreaterEqual(y1, 0)
            self.assertLessEqual(x2, 639)
            self.assertLessEqual(y2, 479)

        oob_boxes = [
            ([-0.5, 10.0, 200.0, 200.0], 0, 0.8),
            ([10.0, 10.0, 640.5, 200.0], 1, 0.8),
            ([10.0, 10.0, 200.0, 481.0], 2, 0.8),
            ([10.0, -2.0, 200.0, 200.0], 4, 0.8),
        ]
        safe_oob, clamped_oob, dropped_oob = realtime._sanitize_boxes(oob_boxes, (480, 640))
        self.assertEqual(len(safe_oob), 4)
        self.assertEqual(clamped_oob, 4)
        self.assertEqual(dropped_oob, 0)

    def test_hud_uses_vietnamese_labels_fits_640px_and_nudges_pills_below_top_bar(self):
        import cv2
        import numpy as np

        all_five_boxes = [
            ([20, 5, 180, 200], 0, 0.88),
            ([22, 10, 185, 205], 1, 0.91),
            ([25, 15, 190, 210], 2, 0.76),
            ([575, 18, 638, 220], 3, 0.84),
            ([300, 180, 440, 360], 4, 0.79),
        ]
        pred = (10, 2.0, (480, 640), all_five_boxes, 31.4)
        match = realtime.match_prediction_to_frame(12, 2.08, (480, 640, 3), pred, 1.0)
        panel = realtime.format_status_panel(
            match,
            names=NAMES,
            fps=25.0,
            ai_fps=9.5,
            ai_ms=31.4,
            source_mode='backup_video',
        )
        for cid, vi_label in realtime.BEHAVIOR_VI_LABELS.items():
            self.assertTrue(
                any(item.startswith(vi_label) for item in panel['behaviors_vi']),
                f'Missing Vietnamese label for class {cid}: {vi_label}',
            )
        self.assertTrue(any(vi in panel['behavior_summary'] for vi in realtime.BEHAVIOR_VI_LABELS.values()))

        # All rendered HUD text must fit strictly inside 640px width (max_line_w = 624px)
        font = cv2.FONT_HERSHEY_SIMPLEX
        max_line_w = 640 - 16
        for text, scale in (
            (panel['source_badge'], 0.42),
            (panel['hud_compact'], 0.40),
            (panel['controls_line'], 0.40),
            (panel['disclaimer_line'], 0.40),
        ):
            fitted = realtime._fit_text_to_width(cv2, text, font, scale, 1, max_line_w)
            self.assertEqual(fitted, text, f'Unexpected truncation on 640px for: {text}')
            self.assertLessEqual(cv2.getTextSize(fitted, font, scale, 1)[0][0], max_line_w)

        long_beh = 'Hanh vi: ' + ', '.join(f'{v} (99%)' for v in realtime.BEHAVIOR_VI_LABELS.values()) * 2
        capped_beh = realtime._fit_text_to_width(cv2, long_beh, font, 0.40, 1, max_line_w)
        self.assertLessEqual(cv2.getTextSize(capped_beh, font, 0.40, 1)[0][0], max_line_w)
        self.assertTrue(capped_beh.endswith('...'))

        # Backup video bottom bar is tighter than live webcam
        geom_vid = realtime._resolve_hud_bar_geometry(480, 640, has_source_badge=True, source_mode='backup_video')
        geom_cam = realtime._resolve_hud_bar_geometry(480, 640, has_source_badge=True, source_mode='live_webcam')
        self.assertLess(geom_vid['bottom_bar_h'], geom_cam['bottom_bar_h'])
        top_bar_h = geom_vid['top_bar_h']

        # Stacked top-edge boxes: pills stay below top_bar_h, inside right edge, and never overlap
        placements = realtime._compute_box_label_layout(
            cv2,
            match['boxes'],
            640,
            480,
            top_bar_h=top_bar_h,
            bottom_top=geom_vid['bottom_top'],
            label_names=NAMES,
            use_vi_labels=True,
        )
        self.assertEqual(len(placements), 5)
        for idx, item in enumerate(placements):
            px1, py1, px2, py2 = item['pill_rect']
            _, text_y = item['text_origin']
            self.assertGreaterEqual(text_y, top_bar_h + 14)
            self.assertGreaterEqual(py1, top_bar_h + 2)
            self.assertGreaterEqual(px1, 2)
            self.assertLessEqual(px2, 639)
            self.assertLessEqual(py2, geom_vid['bottom_top'] - 2)
            for other in placements[idx + 1:]:
                ox1, oy1, ox2, oy2 = other['pill_rect']
                overlaps = not (px2 < ox1 or px1 > ox2 or py2 < oy1 or py1 > oy2)
                self.assertFalse(overlaps, f'Colliding label pills: {item["pill_rect"]} vs {other["pill_rect"]}')

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        before = frame.copy()
        rendered = realtime.draw_frame_overlay(
            frame,
            match,
            names=NAMES,
            fps=25.0,
            ai_fps=9.5,
            ai_ms=31.4,
            source_mode='backup_video',
        )
        self.assertTrue((frame == before).all())
        # Pill background corner pixel matches class color below top_bar_h
        px1, py1, _, _ = placements[0]['pill_rect']
        self.assertEqual(tuple(int(v) for v in rendered[py1 + 1, px1 + 1]), realtime._CLASS_COLORS_BGR[0])

    def test_temporal_behavior_filter_jitter_persistence_reset_and_validation(self):
        for bad_mh, bad_w in (
            (0, 4),
            (-1, 4),
            (True, 4),
            (1.5, 4),
            (1, 0),
            (1, True),
            (3, 2),
        ):
            with self.subTest(min_hits=bad_mh, window=bad_w), self.assertRaises(ValueError):
                realtime.TemporalBehaviorFilter(min_hits=bad_mh, window=bad_w)

        # min_hits=1 passthrough is 100% backward compatible
        passthrough = realtime.TemporalBehaviorFilter(min_hits=1, window=4)
        sample = [([10, 10, 40, 40], 3, 0.85)]
        self.assertEqual(passthrough.apply(sample), sample)
        self.assertEqual(passthrough.filtered_boxes_total, 0)
        self.assertEqual(passthrough.summary(), {'min_hits': 1, 'window': 4, 'filtered_boxes_total': 0})

        # min_hits=2, window=4 drops 1-frame jitter, keeps 2-of-4 persistence, and resets on disconnect
        filt = realtime.TemporalBehaviorFilter(min_hits=2, window=4)
        b_pass = ([10, 10, 50, 50], 3, 0.82)
        b_back_1 = ([15, 15, 60, 60], 0, 0.75)
        b_back_2 = ([70, 15, 110, 60], 0, 0.72)

        # Call 1: 1-frame jitter dropped
        self.assertEqual(filt.apply([b_pass]), [])
        self.assertEqual(filt.filtered_boxes_total, 1)
        # Call 2: empty
        self.assertEqual(filt.apply([]), [])
        # Call 3: 2nd hit within window=4 -> kept
        self.assertEqual(filt.apply([b_pass]), [b_pass])
        self.assertEqual(filt.filtered_boxes_total, 1)
        # Call 4: two boxes of same new class on 1 call still count as 1 AI-call hit -> both dropped
        self.assertEqual(filt.apply([b_back_1, b_back_2]), [])
        self.assertEqual(filt.filtered_boxes_total, 3)
        # Calls 5 & 6: empty -> class 3 ages out of window=4
        self.assertEqual(filt.apply([]), [])
        self.assertEqual(filt.apply([]), [])
        # Call 7: class 3 alone -> dropped again
        self.assertEqual(filt.apply([b_pass]), [])
        self.assertEqual(filt.filtered_boxes_total, 4)
        # Disconnect reset clears history -> next hit is dropped rather than pairing with call 7
        filt.reset()
        self.assertEqual(filt.apply([b_pass]), [])
        self.assertEqual(filt.filtered_boxes_total, 5)
        self.assertEqual(filt.apply([b_pass]), [b_pass])
        self.assertEqual(filt.summary(), {'min_hits': 2, 'window': 4, 'filtered_boxes_total': 5})


class RealtimeOfflineSimulationTests(FixtureCase):
    def test_offline_frame_sequence_tracks_exact_lag_stale_and_shape_mismatch(self):
        import numpy as np

        frames = [
            (0.00, np.full((64, 80, 3), 20, dtype=np.uint8)),   # frame 1: exact match
            (0.05, np.full((64, 80, 3), 40, dtype=np.uint8)),   # frame 2: lagged match (lag=1)
            (1.50, np.full((64, 80, 3), 60, dtype=np.uint8)),   # frame 3: stale prediction
            (1.55, np.full((64, 80, 3), 80, dtype=np.uint8)),   # frame 4: shape mismatch from predictor
        ]

        def synthetic_predictor(frame, frame_id, stamp):
            if frame_id == 1:
                return [([-4, 6, 90, 50], 1, 0.93)]
            if frame_id in (2, 3):
                return None  # AI resting, reuse previous slot
            if frame_id == 4:
                return (4, stamp, (32, 32), [([2, 2, 20, 20], 0, 0.8)], 5.0)
            return None

        out = realtime.run_offline_frames(
            frames,
            synthetic_predictor,
            max_frame_lag=2,
            render=True,
            write_session=True,
            return_rendered=True,
        )
        self.assertTrue(out['session_path'].is_file())
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertFalse(session['production_certified'])
        self.assertFalse(session['real_webcam_tested'])
        self.assertEqual(session['mode'], 'offline_simulation')
        self.assertEqual(session['source_type'], 'frame_sequence')
        self.assertEqual(session['source_mode'], 'offline_frames')
        self.assertEqual(session['frames_captured'], 4)
        self.assertEqual(session['frames_rendered'], 4)
        self.assertEqual(session['ai_calls'], 2)
        self.assertEqual(session['matched_frames'], 2)
        self.assertEqual(session['exact_match_frames'], 1)
        self.assertEqual(session['lagged_match_frames'], 1)
        self.assertEqual(session['unmatched_frames'], 2)
        self.assertEqual(session['stale_drops'], 1)
        self.assertEqual(session['disconnect_events'], 0)
        self.assertGreaterEqual(session['avg_ai_ms'], 0.0)
        self.assertGreaterEqual(session['max_ai_ms'], session['avg_ai_ms'])
        self.assertGreaterEqual(session['ai_fps'], 0.0)
        self.assertEqual(session['max_frame_lag_observed'], 1)
        self.assertEqual(session['clamped_boxes_total'], 2)
        self.assertEqual(session['rejected_by_reason'], {'stale_prediction': 1, 'shape_mismatch': 1})
        self.assertEqual(len(out['rendered_frames']), 4)

        reasons = [row['reason'] for row in out['frames']]
        self.assertEqual(reasons, ['exact_match', 'lagged_match', 'stale_prediction', 'shape_mismatch'])

    def test_offline_avi_video_simulation_and_session_flags(self):
        import cv2
        import numpy as np

        video = self.root / 'synthetic_cam.avi'
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 10.0, (96, 64))
        self.assertTrue(writer.isOpened(), 'MJPG writer unavailable locally')
        for idx in range(4):
            frame = np.full((64, 96, 3), 30 + idx * 40, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        frozen_video_sha = sha256(video)

        def predictor(frame, frame_id, stamp):
            if frame_id in (1, 3):
                return [([10, 10, 50, 50], frame_id % 5, 0.85)]
            return None

        out = realtime.run_offline_frames(
            video,
            predictor,
            max_frame_lag=0,  # exact-frame-only mode: frames 2 and 4 must not reuse lagged boxes
            render=True,
            write_session=True,
        )
        self.assertEqual(sha256(video), frozen_video_sha)
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertFalse(session['production_certified'])
        self.assertFalse(session['real_webcam_tested'])
        self.assertFalse(session['video_recorded'])
        self.assertFalse(session['mirror_preview'])
        self.assertEqual(session['source_type'], 'video_file')
        self.assertEqual(session['source_mode'], 'backup_video')
        self.assertEqual(session['frames_captured'], 4)
        self.assertEqual(session['exact_match_frames'], 2)
        self.assertEqual(session['lagged_match_frames'], 0)
        self.assertEqual(session['unmatched_frames'], 2)
        self.assertEqual(session['stale_drops'], 2)
        self.assertEqual(session['rejected_by_reason'], {'frame_lag_exceeded': 2})
        self.assertEqual(session['max_frame_lag_limit'], 0)
        self.assertEqual([r['exact_match'] for r in out['frames']], [True, False, True, False])
        self.assertIn('NGUON: VIDEO DEMO DU PHONG', out['frames'][0]['hud'])

    def test_offline_simulation_refuses_hardware_webcam_index(self):
        with self.assertRaisesRegex(ValueError, 'hardware webcam'):
            realtime.run_offline_frames(0, lambda frame, fid, stamp: [], write_session=False)

    def test_ai_detections_counted_once_per_ai_call_not_per_rendered_frame(self):
        import numpy as np

        frames = [
            (idx * 0.04, np.full((64, 80, 3), 20 + idx * 10, dtype=np.uint8))
            for idx in range(6)
        ]

        def predictor(frame, frame_id, stamp):
            if frame_id == 1:
                return [([4, 4, 30, 30], 0, 0.85), ([35, 10, 70, 50], 3, 0.90)]
            if frame_id == 4:
                return [([8, 8, 40, 40], 1, 0.88)]
            return None

        out = realtime.run_offline_frames(
            frames,
            predictor,
            render=False,
            write_session=False,
        )
        s = out['stats']
        self.assertEqual(s['ai_calls'], 2)
        self.assertEqual(s['matched_frames'], 6)
        self.assertEqual(s['exact_match_frames'], 2)
        self.assertEqual(s['lagged_match_frames'], 4)
        expected_ai = {
            'backwardMove': 1,
            'correctPosture': 1,
            'leftSideMove': 0,
            'passingNotes': 1,
            'rightSideMove': 0,
        }
        expected_rendered = {
            'backwardMove': 3,
            'correctPosture': 3,
            'leftSideMove': 0,
            'passingNotes': 3,
            'rightSideMove': 0,
        }
        self.assertEqual(s['ai_detections_per_class'], expected_ai)
        self.assertEqual(s['detections_per_class'], expected_ai)
        self.assertEqual(s['rendered_detections_per_class'], expected_rendered)

    def test_offline_frames_applies_temporal_filter_and_records_summary(self):
        import numpy as np

        frames = [
            (idx * 0.04, np.full((64, 80, 3), 20 + idx * 10, dtype=np.uint8))
            for idx in range(4)
        ]

        def predictor(frame, frame_id, stamp):
            if frame_id == 1:
                return [([4, 4, 30, 30], 3, 0.80)]  # jitter 1 of class 3 -> dropped
            if frame_id == 2:
                return [([4, 4, 30, 30], 0, 0.78)]  # jitter 1 of class 0 -> dropped
            if frame_id == 3:
                return [([6, 6, 32, 32], 3, 0.86)]  # 2nd hit of class 3 in window 4 -> kept
            return None

        out = realtime.run_offline_frames(
            frames,
            predictor,
            min_hits=2,
            filter_window=4,
            render=False,
            write_session=False,
        )
        s = out['stats']
        self.assertEqual(s['temporal_filter'], {'min_hits': 2, 'window': 4, 'filtered_boxes_total': 2})
        self.assertEqual(len(out['frames'][0]['boxes']), 0)
        self.assertEqual(len(out['frames'][1]['boxes']), 0)
        self.assertEqual(len(out['frames'][2]['boxes']), 1)
        self.assertEqual(s['ai_detections_per_class']['passingNotes'], 1)
        self.assertEqual(s['ai_detections_per_class']['backwardMove'], 0)


class RealtimeSessionWorkflowTests(FixtureCase):
    def _base_cfg(self, disconnect_timeout=5.0):
        return {
            'width': 320,
            'height': 240,
            'ai_rest_seconds': 0.01,
            'max_frame_age_seconds': 2.0,
            'max_detection_age_seconds': 2.0,
            'disconnect_timeout_seconds': disconnect_timeout,
            'mirror_preview': False,
        }

    def _make_sample_video(self, name='backup_demo.avi', count=6):
        import cv2
        import numpy as np

        video = self.root / name
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 20.0, (320, 240))
        self.assertTrue(writer.isOpened(), 'MJPG writer unavailable locally')
        for idx in range(count):
            frame = np.full((240, 320, 3), 25 + idx * 25, dtype=np.uint8)
            writer.write(frame)
        writer.release()
        return video

    def test_backup_video_session_pause_snapshot_and_clean_release(self):
        video = self._make_sample_video('demo_controls.avi', count=8)
        fake_model = _FakeModel()
        # Keys: wait -> pause (Space) -> snapshot (S) -> resume (Space) -> quit (Q)
        fake_cv2 = _FakeCv2([255, ord(' '), ord('s'), ord(' '), ord('q')])
        captured_caps = []

        def cap_factory(camera_index, video_path, cfg):
            import cv2
            cap = cv2.VideoCapture(str(video_path))
            orig_release = cap.release
            state = {'released': False}

            class _TrackedCap:
                def read(self):
                    return cap.read()

                def get(self, prop):
                    return cap.get(prop)

                def set(self, prop, val):
                    return cap.set(prop, val)

                def release(self):
                    state['released'] = True
                    return orig_release()

            wrapped = _TrackedCap()
            captured_caps.append(state)
            return wrapped

        out = realtime.run_realtime_session(
            model=fake_model,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=self._base_cfg(),
            options=runtime.inference_options(),
            video_path=video,
            loop_video=True,
            cv2_module=fake_cv2,
            capture_factory=cap_factory,
        )
        self.assertTrue(out['session_path'].is_file())
        self.assertTrue(out['session_path'].resolve().is_relative_to(runtime.USER_RUNS_DIR.resolve()))
        self.assertTrue(captured_caps[0]['released'])
        self.assertTrue(fake_cv2.destroyed)
        self.assertTrue(len(fake_cv2.shown) >= 1)
        self.assertIn('VIDEO DEMO DU PHONG', fake_cv2.shown[0][0])

        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(session['source_mode'], 'backup_video')
        self.assertEqual(session['mode'], 'backup_video_demo')
        self.assertFalse(session['real_webcam_tested'])
        self.assertFalse(session['production_certified'])
        self.assertEqual(session['worker_alive'], [])
        self.assertEqual(session['disconnect_events'], 0)
        self.assertEqual(session['pause_events'], 1)
        self.assertEqual(session['snapshots_saved'], 1)
        self.assertEqual(len(session['snapshots']), 1)
        snap_file = Path(session['snapshots'][0])
        self.assertTrue(snap_file.is_file())
        self.assertTrue(snap_file.resolve().is_relative_to(runtime.USER_RUNS_DIR.resolve()))
        for key in ('ai_fps', 'avg_ai_ms', 'max_ai_ms', 'stale_drops', 'disconnect_events', 'source_mode', 'real_webcam_tested'):
            self.assertIn(key, session)

    def test_camera_disconnect_timeout_shows_banner_counts_event_and_releases_cleanly(self):
        import numpy as np

        fake_cap = _FakeCapture(
            [np.full((240, 320, 3), 40, dtype=np.uint8)],
            stall_after=1,
        )
        fake_model = _FakeModel()

        class _SlowWaitCv2(_FakeCv2):
            def waitKey(self, delay_ms):
                time.sleep(0.05)
                return super().waitKey(delay_ms)

        # Wait long enough for 0.08s disconnect timeout to fire, then press Esc (27)
        fake_cv2 = _SlowWaitCv2([255, 255, 255, 255, 27])
        out = realtime.run_realtime_session(
            model=fake_model,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=self._base_cfg(disconnect_timeout=0.08),
            options=runtime.inference_options(),
            camera_index=0,
            video_path=None,
            cv2_module=fake_cv2,
            capture_factory=lambda **kw: fake_cap,
        )
        self.assertTrue(fake_cap.released)
        self.assertTrue(fake_cv2.destroyed)
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(session['source_mode'], 'live_webcam')
        self.assertFalse(session['real_webcam_tested'])
        self.assertGreaterEqual(session['disconnect_events'], 1)
        self.assertEqual(session['worker_alive'], [])
        self.assertEqual(session['error'], 'Camera read timeout')
        self.assertEqual(session['last_disconnect_reason'], 'Camera read timeout')
        self.assertIn('Camera read timeout', session['disconnect_warnings'])
        self.assertGreaterEqual(len(fake_cv2.shown), 2)

    def test_live_session_ai_detections_not_inflated_by_ui_render_fps(self):
        import numpy as np

        class _PacedMultiFrameCap:
            def __init__(self):
                self._idx = 0
                self.released = False
                self._img = np.full((120, 160, 3), 45, dtype=np.uint8)

            def isOpened(self):
                return not self.released

            def read(self):
                if self.released or self._idx >= 80:
                    return False, None
                self._idx += 1
                time.sleep(0.015)
                return True, self._img

            def release(self):
                self.released = True

        fake_cap = _PacedMultiFrameCap()
        fake_model = _FakeModel(boxes=[([10, 10, 60, 60], 0, 0.84), ([70, 20, 120, 90], 3, 0.91)])
        deadline = time.monotonic() + 5.0
        post_ai_renders = {'count': 0}

        class _MultiRenderCv2(_FakeCv2):
            def imshow(self, title, frame):
                super().imshow(title, frame)
                if fake_model.calls >= 1:
                    post_ai_renders['count'] += 1

            def waitKey(self, delay_ms):
                if fake_model.calls >= 1 and post_ai_renders['count'] >= 5:
                    return ord('q')
                if time.monotonic() >= deadline:
                    return ord('q')
                time.sleep(0.01)
                return 255

        cfg = self._base_cfg()
        cfg['ai_rest_seconds'] = 5.0  # ensure exactly 1 AI call while UI renders >= 5 frames
        out = realtime.run_realtime_session(
            model=fake_model,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=cfg,
            options=runtime.inference_options(iou=0.45),
            camera_index=0,
            video_path=None,
            cv2_module=_MultiRenderCv2([]),
            capture_factory=lambda **kw: fake_cap,
            run_dir=self.root / 'no_inflate_session',
        )
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(session['ai_calls'], 1)
        self.assertGreaterEqual(session['matched_frames'], 4)
        self.assertEqual(session['ai_detections_per_class']['backwardMove'], 1)
        self.assertEqual(session['ai_detections_per_class']['passingNotes'], 1)
        self.assertEqual(session['detections_per_class'], session['ai_detections_per_class'])
        self.assertEqual(session['rendered_detections_per_class']['backwardMove'], session['matched_frames'])
        self.assertEqual(session['rendered_detections_per_class']['passingNotes'], session['matched_frames'])
        self.assertGreater(
            session['rendered_detections_per_class']['passingNotes'],
            session['ai_detections_per_class']['passingNotes'],
        )

    def test_transient_camera_disconnect_recovery_exits_zero_with_warning_only(self):
        import numpy as np

        frame_img = np.full((240, 320, 3), 65, dtype=np.uint8)
        recover_event = threading.Event()
        recovered_reads = {'count': 0}

        class _RecoveringCapture:
            def __init__(self):
                self._sent_initial = False
                self.released = False

            def isOpened(self):
                return not self.released

            def read(self):
                if self.released:
                    return False, None
                if not self._sent_initial:
                    self._sent_initial = True
                    return True, frame_img
                if not recover_event.is_set():
                    return False, None
                recovered_reads['count'] += 1
                time.sleep(0.01)
                return True, frame_img

            def release(self):
                self.released = True

        fake_cap = _RecoveringCapture()
        fake_model = _FakeModel()
        started = time.monotonic()

        class _RecoveryCv2(_FakeCv2):
            def __init__(self):
                super().__init__([])
                self._post_recovery_renders = 0

            def imshow(self, title, frame):
                super().imshow(title, frame)
                if recover_event.is_set() and recovered_reads['count'] >= 1:
                    self._post_recovery_renders += 1

            def waitKey(self, delay_ms):
                time.sleep(0.03)
                elapsed = time.monotonic() - started
                if not recover_event.is_set() and elapsed >= 0.16:
                    recover_event.set()
                if self._post_recovery_renders >= 2:
                    return ord('q')
                if elapsed >= 5.0:
                    return ord('q')
                return 255

        fake_cv2 = _RecoveryCv2()
        real_session = realtime.run_realtime_session
        run_dir = self.root / 'recover_session'
        fake_models_mod = types.SimpleNamespace(
            load_model=lambda value: (fake_model, runtime.HOME / 'models/selected_5behaviors_20261022.pt')
        )

        def _patched_session(**kwargs):
            cfg_copy = dict(kwargs['cfg'])
            cfg_copy['disconnect_timeout_seconds'] = 0.06
            cfg_copy['ai_rest_seconds'] = 0.05
            kwargs['cfg'] = cfg_copy
            kwargs['cv2_module'] = fake_cv2
            kwargs['capture_factory'] = lambda **ckw: fake_cap
            kwargs['run_dir'] = run_dir
            return real_session(**kwargs)

        with patch.object(realtime, 'import_module', return_value=fake_models_mod), \
             patch.object(realtime, 'run_realtime_session', side_effect=_patched_session):
            rc = realtime.main(['--camera', '0'])

        self.assertEqual(rc, 0)
        self.assertTrue(fake_cap.released)
        self.assertTrue(fake_cv2.destroyed)
        session = json.loads((run_dir / 'session.json').read_text(encoding='utf-8'))
        self.assertGreaterEqual(session['disconnect_events'], 1)
        self.assertIn('Camera read timeout', session['disconnect_warnings'])
        self.assertEqual(session['last_disconnect_reason'], 'Camera read timeout')
        self.assertIsNone(session['error'])
        self.assertEqual(session['worker_alive'], [])

    def test_clean_raw_capture_hotkey_c_saves_unannotated_frame_and_manifest(self):
        import cv2
        import numpy as np

        raw_bgr = (120, 140, 160)
        raw_frame = np.full((480, 640, 3), raw_bgr, dtype=np.uint8)
        fake_cap = _FakeCapture([raw_frame.copy() for _ in range(30)])
        fake_model = _FakeModel(boxes=[([80, 120, 260, 320], 3, 0.91)])
        deadline = time.monotonic() + 5.0
        stage = {'step': 0}

        class _CaptureKeyCv2(_FakeCv2):
            def waitKey(self, delay_ms):
                if time.monotonic() >= deadline:
                    return ord('q')
                if fake_model.calls < 1:
                    time.sleep(0.01)
                    return 255
                stage['step'] += 1
                if stage['step'] == 1:
                    return 255  # ensure one overlaid frame rendered with boxes
                if stage['step'] == 2:
                    return ord('s')  # HUD snapshot
                if stage['step'] == 3:
                    return ord('c')  # clean raw frame capture
                return ord('q')

        run_dir = self.root / 'clean_hotkey_session'
        out = realtime.run_realtime_session(
            model=fake_model,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=self._base_cfg(),
            options=runtime.inference_options(iou=0.45),
            camera_index=0,
            video_path=None,
            cv2_module=_CaptureKeyCv2([]),
            capture_factory=lambda **kw: fake_cap,
            run_dir=run_dir,
        )
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(session['snapshots_saved'], 1)
        self.assertEqual(session['raw_captures_saved'], 1)
        self.assertIsNotNone(session['capture_manifest'])
        manifest_path = Path(session['capture_manifest'])
        self.assertEqual(manifest_path, run_dir / 'captured_raw' / 'capture_manifest.json')
        self.assertTrue(manifest_path.is_file())

        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['count'], 1)
        self.assertFalse(manifest['approved'])
        self.assertFalse(manifest['training_accepted'])
        self.assertFalse(manifest['mirror_preview'])
        self.assertEqual(manifest['annotation_origin'], 'unlabeled_camera_capture')
        rec = manifest['records'][0]
        self.assertEqual(rec['filename'], 'raw_0001.jpg')
        raw_file = Path(rec['path'])
        self.assertTrue(raw_file.is_file())
        self.assertEqual(rec['sha256'], sha256(raw_file))
        self.assertEqual((rec['width'], rec['height']), (640, 480))
        self.assertGreaterEqual(rec['frame_id'], 1)
        self.assertEqual(rec['source_mode'], 'live_webcam')
        self.assertEqual(rec['source'], 'camera:0')
        self.assertFalse(rec['mirror_preview'])
        self.assertFalse(rec['approved'])
        self.assertFalse(rec['training_accepted'])
        self.assertEqual(rec['annotation_origin'], 'unlabeled_camera_capture')
        self.assertTrue(rec['captured_utc'].endswith('Z'))

        # Verify saved raw image has ZERO HUD and ZERO boxes vs HUD snapshot
        saved_raw = cv2.imread(str(raw_file))
        saved_hud = cv2.imread(session['snapshots'][0])
        self.assertEqual(saved_raw.shape, (480, 640, 3))
        self.assertLessEqual(int(np.abs(saved_raw.astype(int) - raw_frame.astype(int)).max()), 3)
        self.assertGreater(float(np.abs(saved_hud.astype(int) - raw_frame.astype(int)).mean()), 15.0)
        self.assertGreater(float(np.abs(saved_hud[:62].astype(int) - saved_raw[:62].astype(int)).mean()), 60.0)

    def test_clean_raw_auto_capture_respects_interval_and_pauses(self):
        import cv2
        import numpy as np

        frames = [np.full((240, 320, 3), (80 + (i % 6) * 20, 120, 150), dtype=np.uint8) for i in range(60)]

        class _PacedCapture(_FakeCapture):
            def read(self):
                time.sleep(0.015)
                return super().read()

        fake_cap = _PacedCapture(frames, fps=30.0)
        fake_model = _FakeModel(boxes=[([20, 70, 120, 180], 0, 0.88)])
        deadline = time.monotonic() + 5.0
        state = {'paused_sent': False, 'pause_ticks': 0, 'count_at_pause': None}
        run_dir = self.root / 'auto_capture_session'

        class _AutoCapCv2(_FakeCv2):
            def waitKey(self, delay_ms):
                time.sleep(0.02)
                if time.monotonic() >= deadline:
                    return ord('q')
                raw_dir = run_dir / 'captured_raw'
                saved_now = len(list(raw_dir.glob('raw_*.jpg'))) if raw_dir.is_dir() else 0
                if not state['paused_sent'] and saved_now >= 2:
                    state['paused_sent'] = True
                    state['count_at_pause'] = saved_now
                    return ord(' ')
                if state['paused_sent']:
                    state['pause_ticks'] += 1
                    if state['pause_ticks'] >= 5:
                        return ord('q')
                return 255

        out = realtime.run_realtime_session(
            model=fake_model,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=self._base_cfg(),
            options=runtime.inference_options(iou=0.45),
            camera_index=0,
            video_path=None,
            capture_clean_frames=True,
            capture_interval=0.05,
            cv2_module=_AutoCapCv2([]),
            capture_factory=lambda **kw: fake_cap,
            run_dir=run_dir,
        )
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertGreaterEqual(session['raw_captures_saved'], 2)
        self.assertEqual(session['raw_captures_saved'], state['count_at_pause'])
        manifest = json.loads(Path(session['capture_manifest']).read_text(encoding='utf-8'))
        self.assertEqual(manifest['count'], session['raw_captures_saved'])
        for rec in manifest['records']:
            p = Path(rec['path'])
            self.assertEqual(rec['sha256'], sha256(p))
            self.assertFalse(rec['approved'])
            self.assertFalse(rec['training_accepted'])
            self.assertFalse(rec['mirror_preview'])
            img = cv2.imread(str(p))
            # Top HUD area would be dark (< 50); clean raw frame stays uniform (~120 in G, ~150 in R)
            self.assertGreater(float(img[:40, :, 1].mean()), 100.0)
            self.assertGreater(float(img[:40, :, 2].mean()), 130.0)

    def test_disconnect_resets_temporal_filter_history_in_live_session(self):
        import numpy as np

        frame_img = np.full((240, 320, 3), 65, dtype=np.uint8)
        recover_event = threading.Event()
        post_recovery_frames = {'count': 0}

        class _DisconnectOnceCapture:
            def __init__(self):
                self._sent_initial = False
                self.released = False

            def isOpened(self):
                return not self.released

            def read(self):
                if self.released:
                    return False, None
                if not self._sent_initial:
                    self._sent_initial = True
                    return True, frame_img
                if not recover_event.is_set():
                    return False, None
                post_recovery_frames['count'] += 1
                time.sleep(0.015)
                return True, frame_img

            def release(self):
                self.released = True

        fake_cap = _DisconnectOnceCapture()
        fake_model = _FakeModel(boxes=[([20, 70, 120, 180], 3, 0.89)])
        started = time.monotonic()

        class _ResetCheckCv2(_FakeCv2):
            def waitKey(self, delay_ms):
                time.sleep(0.03)
                elapsed = time.monotonic() - started
                if not recover_event.is_set() and fake_model.calls >= 1 and elapsed >= 0.16:
                    recover_event.set()
                if recover_event.is_set() and fake_model.calls >= 3:
                    return ord('q')
                if elapsed >= 5.0:
                    return ord('q')
                return 255

        cfg = self._base_cfg(disconnect_timeout=0.06)
        cfg['ai_rest_seconds'] = 0.01
        out = realtime.run_realtime_session(
            model=fake_model,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=cfg,
            options=runtime.inference_options(iou=0.45),
            camera_index=0,
            video_path=None,
            min_hits=2,
            filter_window=4,
            cv2_module=_ResetCheckCv2([]),
            capture_factory=lambda **kw: fake_cap,
            run_dir=self.root / 'disconnect_filter_reset',
        )
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertGreaterEqual(session['disconnect_events'], 1)
        self.assertEqual(session['temporal_filter']['min_hits'], 2)
        self.assertEqual(session['temporal_filter']['window'], 4)
        # Call 1 (pre-disconnect) dropped, disconnect reset history, Call 2 (first post-recovery) ALSO dropped!
        self.assertGreaterEqual(session['temporal_filter']['filtered_boxes_total'], 2)
        self.assertLessEqual(session['ai_detections_per_class']['passingNotes'], session['ai_calls'] - 2)

    def test_finally_cleanup_runs_even_when_display_raises(self):
        import numpy as np

        fake_cap = _FakeCapture([np.full((240, 320, 3), 50, dtype=np.uint8)] * 4)
        fake_model = _FakeModel()

        class _BoomCv2(_FakeCv2):
            def imshow(self, title, frame):
                super().imshow(title, frame)
                raise RuntimeError('synthetic display failure')

        fake_cv2 = _BoomCv2([255, ord('q')])
        run_dir = self.root / 'boom_session'
        with self.assertRaisesRegex(RuntimeError, 'synthetic display failure'):
            realtime.run_realtime_session(
                model=fake_model,
                weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
                cfg=self._base_cfg(),
                options=runtime.inference_options(),
                camera_index=0,
                video_path=None,
                cv2_module=fake_cv2,
                capture_factory=lambda **kw: fake_cap,
                run_dir=run_dir,
            )
        self.assertTrue(fake_cap.released)
        self.assertTrue(fake_cv2.destroyed)
        self.assertTrue((run_dir / 'session.json').is_file())
        session = json.loads((run_dir / 'session.json').read_text(encoding='utf-8'))
        self.assertEqual(session['worker_alive'], [])

    def test_cli_help_and_invalid_video_errors_never_open_webcam(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(runtime.CODE_DIR), str(_USER_DIR_LOCAL)])
        cli_cases = [
            (_USER_DIR_LOCAL, [sys.executable, '-B', '-m', 'camera.realtime', '--help'], 0, '--video'),
            (_TEST_WORKSPACE_ROOT, [sys.executable, '-B', str(_USER_MAIN_PATH), '--help'], 0, 'demo'),
            (_TEST_WORKSPACE_ROOT, [sys.executable, '-B', str(_USER_MAIN_PATH), 'demo', '--help'], 0, '--video'),
            (_TEST_WORKSPACE_ROOT, [sys.executable, '-B', str(_USER_MAIN_PATH), 'camera', '--help'], 0, '--video'),
            (
                _TEST_WORKSPACE_ROOT,
                [sys.executable, '-B', str(_USER_MAIN_PATH), 'demo', '--video', 'https://example.invalid/v.avi'],
                2,
                'ERROR:',
            ),
            (
                _TEST_WORKSPACE_ROOT,
                [sys.executable, '-B', str(_USER_MAIN_PATH), 'demo', '--video', str(self.root / 'missing.avi')],
                2,
                'ERROR:',
            ),
        ]
        for cwd, cmd, expected_code, expected_text in cli_cases:
            with self.subTest(cmd=cmd):
                r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, encoding='utf-8', timeout=60)
                combined = r.stdout + r.stderr
                self.assertEqual(r.returncode, expected_code, combined)
                self.assertIn(expected_text, combined)
                self.assertNotIn('Traceback', combined)

        self.assertTrue(_LAUNCHER_PATH.is_file(), f'Missing demo launcher: {_LAUNCHER_PATH}')
        r = subprocess.run(
            [os.environ['ComSpec'], '/d', '/c', str(_LAUNCHER_PATH), '--help'],
            cwd=_TEST_WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=30,
        )
        combined = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, combined)
        self.assertIn('NGUON: VIDEO DEMO DU PHONG', combined)
        self.assertIn('--conf', combined)
        self.assertIn('--iou', combined)
        self.assertIn('--min-hits', combined)
        self.assertTrue(all(ord(ch) < 128 for ch in _LAUNCHER_PATH.read_text(encoding='utf-8')))

    def test_realtime_main_defaults_to_realtime_json_iou_and_forwards_override_to_model_predict(self):
        import importlib.util
        import numpy as np

        real_session = realtime.run_realtime_session
        cases = [
            (['--camera', '0'], 0.45),
            (['--camera', '0', '--iou', '0.35'], 0.35),
        ]
        for idx, (argv, expected_iou) in enumerate(cases):
            with self.subTest(argv=argv, expected_iou=expected_iou):
                fake_model = _FakeModel()
                fake_cap = _FakeCapture([np.full((120, 160, 3), 50, dtype=np.uint8)] * 16)
                deadline = time.monotonic() + 5.0

                class _WaitForPredictCv2(_FakeCv2):
                    def waitKey(self, delay_ms):
                        if fake_model.calls >= 1 or time.monotonic() >= deadline:
                            return ord('q')
                        time.sleep(0.01)
                        return 255

                fake_cv2 = _WaitForPredictCv2([])
                fake_models_mod = types.SimpleNamespace(
                    load_model=lambda value: (fake_model, runtime.HOME / 'models/selected_5behaviors_20261022.pt')
                )
                run_dir = self.root / f'iou_session_{idx}'

                def _patched_session(**kwargs):
                    kwargs['cv2_module'] = fake_cv2
                    kwargs['capture_factory'] = lambda **ckw: fake_cap
                    kwargs['run_dir'] = run_dir
                    return real_session(**kwargs)

                with patch.object(realtime, 'import_module', return_value=fake_models_mod), \
                     patch.object(realtime, 'run_realtime_session', side_effect=_patched_session):
                    rc = realtime.main(argv)
                self.assertEqual(rc, 0)
                self.assertGreaterEqual(fake_model.calls, 1)
                self.assertAlmostEqual(fake_model.predict_kwargs[0]['iou'], expected_iou)

        # Invalid --iou must fail before model loading
        with patch.object(realtime, 'import_module') as imp_mod, self.assertRaises(ValueError):
            realtime.main(['--check', '--iou', '1.5'])
        imp_mod.assert_not_called()

        # Verify 03_user/main.py forwards --iou for camera, demo, and predict subcommands
        spec = importlib.util.spec_from_file_location('_user_main_wp01', _USER_MAIN_PATH)
        user_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user_main)
        cam_args = user_main._realtime_cli_args(
            user_main.build_parser().parse_args(['camera', '--camera', '0', '--iou', '0.35']),
            force_video=False,
        )
        self.assertIn('--iou', cam_args)
        self.assertEqual(cam_args[cam_args.index('--iou') + 1], '0.35')
        demo_args = user_main._realtime_cli_args(
            user_main.build_parser().parse_args(['demo', '--video', 'E:/x.avi', '--iou', '0.4']),
            force_video=True,
        )
        self.assertIn('--iou', demo_args)
        self.assertEqual(demo_args[demo_args.index('--iou') + 1], '0.4')
        with patch('scripts.predict.main', return_value=0) as pred_main:
            rc = user_main.main(['predict', '--source', 'E:/x.jpg', '--conf', '0.4', '--iou', '0.35'])
        self.assertEqual(rc, 0)
        pred_main.assert_called_once_with(['--source', 'E:/x.jpg', '--conf', '0.4', '--iou', '0.35'])

    def test_wp03_cli_flags_validation_and_forwarding(self):
        import importlib.util

        fake_models_mod = types.SimpleNamespace(
            load_model=lambda value: (_FakeModel(), runtime.HOME / 'models/selected_5behaviors_20261022.pt')
        )
        captured_kwargs = {}

        def _capture_session(**kwargs):
            captured_kwargs.update(kwargs)
            return {'stats': {'error': None, 'worker_alive': [], 'frames_captured': 1}}

        with patch.object(realtime, 'import_module', return_value=fake_models_mod), \
             patch.object(realtime, 'run_realtime_session', side_effect=_capture_session):
            rc = realtime.main([
                '--camera', '0',
                '--min-hits', '2',
                '--filter-window', '5',
                '--capture-clean-frames',
                '--capture-interval', '0.5',
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured_kwargs['min_hits'], 2)
        self.assertEqual(captured_kwargs['filter_window'], 5)
        self.assertTrue(captured_kwargs['capture_clean_frames'])
        self.assertAlmostEqual(captured_kwargs['capture_interval'], 0.5)

        for bad_argv in (
            ['--check', '--min-hits', '0'],
            ['--check', '--min-hits', '5', '--filter-window', '2'],
            ['--check', '--capture-interval', '0'],
            ['--check', '--capture-interval', '-1.5'],
        ):
            with self.subTest(bad_argv=bad_argv), patch.object(realtime, 'import_module') as imp_mod, \
                 self.assertRaises(ValueError):
                realtime.main(bad_argv)
            imp_mod.assert_not_called()

        spec = importlib.util.spec_from_file_location('_user_main_wp03', _USER_MAIN_PATH)
        user_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user_main)
        for sub_argv, force_vid in (
            (
                ['camera', '--camera', '0', '--min-hits', '2', '--filter-window', '5',
                 '--capture-clean-frames', '--capture-interval', '1.5'],
                False,
            ),
            (
                ['demo', '--video', 'E:/x.avi', '--min-hits', '3', '--filter-window', '6',
                 '--capture-clean-frames', '--capture-interval', '0.75'],
                True,
            ),
        ):
            with self.subTest(sub_argv=sub_argv):
                forwarded = user_main._realtime_cli_args(
                    user_main.build_parser().parse_args(sub_argv),
                    force_video=force_vid,
                )
                self.assertIn('--min-hits', forwarded)
                self.assertIn('--filter-window', forwarded)
                self.assertIn('--capture-clean-frames', forwarded)
                self.assertIn('--capture-interval', forwarded)


class RealtimeCliModelCheckTests(FixtureCase):
    """CLI --check verification (loads registered CPU model via core.models; never opens webcam)."""

    def test_cli_check_and_cmd_launcher_check_never_open_webcam(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(runtime.CODE_DIR), str(_USER_DIR_LOCAL)])
        r = subprocess.run(
            [sys.executable, '-B', str(_USER_MAIN_PATH), 'check'],
            cwd=_TEST_WORKSPACE_ROOT,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=60,
        )
        combined = r.stdout + r.stderr
        self.assertEqual(r.returncode, 0, combined)
        self.assertIn('Camera not opened', combined)
        self.assertNotIn('Traceback', combined)

        self.assertTrue(_LAUNCHER_PATH.is_file(), f'Missing demo launcher: {_LAUNCHER_PATH}')
        r2 = subprocess.run(
            [os.environ['ComSpec'], '/d', '/c', str(_LAUNCHER_PATH), '--check'],
            cwd=_TEST_WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=60,
        )
        combined2 = r2.stdout + r2.stderr
        self.assertEqual(r2.returncode, 0, combined2)
        self.assertIn('Camera not opened', combined2)


class RealtimeManagerRegressionTests(FixtureCase):
    """Pure stdlib/mock + CMD harness regressions covering WC-01..WC-05 and CLI edge cases."""

    _PURE_CFG = dict(
        width=48,
        height=32,
        ai_rest_seconds=0,
        max_frame_age_seconds=1,
        max_detection_age_seconds=1,
        disconnect_timeout_seconds=5,
        mirror_preview=False,
    )

    def _session_probe(self, *, with_frames=True, run_dir=None):
        capture_vars = {}
        predict_vars = {}
        rendered = []

        class _Thread:
            def __init__(self, target, daemon, name):
                self.target = target
                self.name = name

            def start(self):
                variables = inspect.getclosurevars(self.target).nonlocals
                if self.name == 'capture':
                    capture_vars.update(variables)
                    if with_frames:
                        stamp = time.monotonic()
                        variables['frames'].put((13, stamp, (32, 48), _PureFrame(13)))
                        variables['stats']['frames_captured'] = 1
                        variables['last_capture'].put(stamp)
                else:
                    predict_vars.update(variables)
                    if with_frames:
                        variables['predictions'].put((13, time.monotonic(), (32, 48), [([1, 1, 8, 8], 0, 0.8)], 1))

            def join(self, timeout):
                pass

            def is_alive(self):
                return False

        calls = 0

        def _key(_):
            nonlocal calls
            calls += 1
            if calls == 1 and with_frames:
                # Simulate capture/inference completion racing with the Space key.
                stamp = time.monotonic()
                capture_vars['frames'].put((14, stamp, (32, 48), _PureFrame(14)))
                predict_vars['predictions'].put((14, stamp, (32, 48), [([2, 2, 10, 10], 0, 0.9)], 1))
                return ord(' ')
            return ord('q')

        cv = types.SimpleNamespace(waitKey=_key, imshow=Mock(), destroyAllWindows=Mock())
        cam = types.SimpleNamespace(release=Mock())

        def _overlay(frame, match, **kw):
            rendered.append((frame.fid, dict(match)))
            return frame

        target_run_dir = run_dir if run_dir is not None else (self.root / 'probe_session')
        with patch.object(realtime.threading, 'Thread', _Thread), patch.object(realtime, 'draw_frame_overlay', _overlay):
            result = realtime.run_realtime_session(
                model=object(),
                weights_path='unused_local.pt',
                cfg=dict(self._PURE_CFG),
                options={},
                cv2_module=cv,
                capture_factory=lambda **kw: cam,
                run_dir=target_run_dir,
                max_ui_iterations=3,
            )
        self.assertEqual(cam.release.call_count, 1)
        self.assertEqual(cv.destroyAllWindows.call_count, 1)
        return result, rendered

    def _run_launcher_harness(self, arguments):
        self.assertTrue(_LAUNCHER_PATH.is_file(), f'Missing demo launcher: {_LAUNCHER_PATH}')
        text = _LAUNCHER_PATH.read_text(encoding='utf-8-sig')
        folder = self.root / 'launcher_harness'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / '03_user').mkdir(exist_ok=True)
        (folder / '03_user' / 'main.py').write_text('# Placeholder; never executed\n', encoding='ascii')
        text = text.replace('set "PY=%ROOT%.venv\\Scripts\\python.exe"', 'set "PY=%ComSpec%"')

        def fake_invoke(match):
            invocation = match.group(0)
            mode = 'camera' if ' camera ' in invocation else ('demo' if ' demo ' in invocation else 'check')
            return (
                match[1] + 'echo PY_CALL_MODE=' + mode + '\n'
                + match[1] + 'echo PY_CALL_CAMERA=%CAM_IDX%\n'
                + match[1] + 'echo PY_CALL_VIDEO=%~2\n'
                + match[1] + 'echo PY_CALL_EXTRA=%3 %4 %5 %6 %7 %8 %9\n'
                + match[1] + '"%ComSpec%" /d /c exit 7'
            )

        text = re.sub(r'(?m)^(\s*)"%PY%"[^\r\n]*', fake_invoke, text)
        path = folder / 'launcher_harness.cmd'
        path.write_text(text, encoding='utf-8')
        env = os.environ.copy()
        for k in ('CAM_IDX', 'RC', 'VID_ARG'):
            env.pop(k, None)
        return subprocess.run(
            [os.environ['ComSpec'], '/d', '/c', str(path), *arguments],
            cwd=folder,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=10,
        )

    def test_pause_keeps_identity_of_displayed_frozen_frame(self):
        result, frames = self._session_probe()
        self.assertEqual(len(frames), 2)
        for displayed_fid, match in frames:
            self.assertEqual(displayed_fid, match['current_frame_id'])
        self.assertFalse(frames[1][1]['matched'])
        self.assertTrue(result['session_path'].is_file())

    def test_injected_capture_is_not_hardware_evidence(self):
        result, _ = self._session_probe()
        self.assertFalse(result['stats']['real_webcam_tested'])

    def test_zero_captured_frames_is_not_hardware_evidence(self):
        result, _ = self._session_probe(with_frames=False)
        self.assertFalse(result['stats']['real_webcam_tested'])

    def test_live_run_dir_is_validated_before_output_creation(self):
        with patch.object(realtime, 'inside_home', side_effect=ValueError('outside managed E path')), patch.object(
            realtime.Path, 'mkdir'
        ) as mkdir:
            with self.assertRaises(ValueError):
                self._session_probe(run_dir=Path('C:/forbidden_worker_test'))
            mkdir.assert_not_called()

    def test_offline_run_dir_is_validated_before_output_creation(self):
        with patch.object(realtime, 'inside_home', side_effect=ValueError('outside managed E path')), patch.object(
            realtime.Path, 'mkdir'
        ) as mkdir:
            with self.assertRaises(ValueError):
                realtime.run_offline_frames(
                    [],
                    lambda *a: [],
                    cfg=dict(self._PURE_CFG),
                    render=False,
                    run_dir=Path('C:/forbidden_worker_test'),
                )
            mkdir.assert_not_called()

    def test_cli_reports_worker_error_in_exit_code(self):
        fake_models = types.SimpleNamespace(load_model=lambda value: (object(), Path('unused_local.pt')))
        with patch.object(realtime, 'import_module', return_value=fake_models), patch.object(
            realtime,
            'run_realtime_session',
            return_value={'stats': {'error': 'inference failed', 'worker_alive': [], 'frames_captured': 1}},
        ):
            self.assertEqual(realtime.main(['--camera', '0']), 2)

    def test_cli_reports_worker_left_alive_in_exit_code(self):
        fake_models = types.SimpleNamespace(load_model=lambda value: (object(), Path('unused_local.pt')))
        with patch.object(realtime, 'import_module', return_value=fake_models), patch.object(
            realtime,
            'run_realtime_session',
            return_value={'stats': {'error': None, 'worker_alive': ['capture'], 'frames_captured': 1}},
        ):
            self.assertEqual(realtime.main(['--camera', '0']), 2)

    def test_cli_reports_normal_session_as_success(self):
        fake_models = types.SimpleNamespace(load_model=lambda value: (object(), Path('unused_local.pt')))
        with patch.object(realtime, 'import_module', return_value=fake_models), patch.object(
            realtime,
            'run_realtime_session',
            return_value={'stats': {'error': None, 'worker_alive': [], 'frames_captured': 1}},
        ):
            self.assertEqual(realtime.main(['--camera', '0']), 0)

    def test_launcher_preserves_python_failure_code(self):
        result = self._run_launcher_harness(['--check'])
        self.assertEqual(result.returncode, 7, result.stdout + result.stderr)

    def test_launcher_preserves_requested_camera_index(self):
        result = self._run_launcher_harness(['--camera', '1'])
        self.assertIn('PY_CALL_MODE=camera', result.stdout)
        self.assertIn('PY_CALL_CAMERA=1', result.stdout)
        self.assertEqual(result.returncode, 7)

    def test_launcher_selects_backup_video_branch(self):
        result = self._run_launcher_harness(['--video', 'E:/a demo!.avi', '--once'])
        self.assertIn('PY_CALL_MODE=demo', result.stdout)
        self.assertIn('PY_CALL_VIDEO=E:/a demo!.avi', result.stdout)
        self.assertEqual(result.returncode, 7)

    def test_launcher_rejects_unknown_argument(self):
        result = self._run_launcher_harness(['--not-a-valid-option'])
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)

    def test_launcher_rejects_camera_without_index(self):
        result = self._run_launcher_harness(['--camera'])
        combined = result.stdout + result.stderr
        self.assertEqual(result.returncode, 2, combined)
        self.assertNotIn('PY_CALL_MODE=', combined)
        self.assertIn('[LOI]', combined)

    def test_launcher_rejects_camera_with_flag_instead_of_index(self):
        result = self._run_launcher_harness(['--camera', '--conf', '0.3'])
        combined = result.stdout + result.stderr
        self.assertEqual(result.returncode, 2, combined)
        self.assertNotIn('PY_CALL_MODE=', combined)
        self.assertIn('[LOI]', combined)

    def test_launcher_rejects_video_with_flag_or_missing_path(self):
        for args in (['--video'], ['--video', '--once']):
            with self.subTest(args=args):
                result = self._run_launcher_harness(args)
                combined = result.stdout + result.stderr
                self.assertEqual(result.returncode, 2, combined)
                self.assertNotIn('PY_CALL_MODE=', combined)
                self.assertIn('[LOI]', combined)

    def test_launcher_forwards_iou_and_conf_flags(self):
        cam = self._run_launcher_harness(['--camera', '0', '--conf', '0.45', '--iou', '0.35'])
        self.assertEqual(cam.returncode, 7, cam.stdout + cam.stderr)
        self.assertIn('PY_CALL_MODE=camera', cam.stdout)
        self.assertIn('--conf 0.45 --iou 0.35', cam.stdout)

        vid = self._run_launcher_harness(['--video', 'E:/a demo!.avi', '--iou', '0.35', '--once'])
        self.assertEqual(vid.returncode, 7, vid.stdout + vid.stderr)
        self.assertIn('PY_CALL_MODE=demo', vid.stdout)
        self.assertIn('--iou 0.35 --once', vid.stdout)

        filt = self._run_launcher_harness(['--camera', '0', '--min-hits', '2', '--filter-window', '4', '--capture-clean-frames'])
        self.assertEqual(filt.returncode, 7, filt.stdout + filt.stderr)
        self.assertIn('PY_CALL_MODE=camera', filt.stdout)
        self.assertIn('--min-hits 2 --filter-window 4 --capture-clean-frames', filt.stdout)

        rest = self._run_launcher_harness(['--camera', '0', '--ai-rest', '0.35'])
        self.assertEqual(rest.returncode, 7, rest.stdout + rest.stderr)
        self.assertIn('--ai-rest 0.35', rest.stdout)


class RealtimeCpuOptimizationTests(FixtureCase):
    def test_caps_cv2_threads_and_skips_redundant_redraws_on_unchanged_frame(self):
        import numpy as np

        thread_caps = []
        img = np.full((240, 320, 3), 80, dtype=np.uint8)

        class _SingleFrameCap:
            def __init__(self):
                self._sent = False
                self.released = False

            def isOpened(self):
                return not self.released

            def read(self):
                if not self._sent:
                    self._sent = True
                    return True, img.copy()
                time.sleep(0.05)
                return False, None

            def release(self):
                self.released = True

        class _TrackingCv2(_FakeCv2):
            def setNumThreads(self, n):
                thread_caps.append(n)

        fake_cv2 = _TrackingCv2([255, 255, 255, 255, 255, ord('q')])
        fake_model = _FakeModel(boxes=[([20, 40, 120, 160], 1, 0.8)])
        cfg = {
            'width': 320,
            'height': 240,
            'ai_rest_seconds': 5.0,
            'target_fps': 15,
            'max_frame_age_seconds': 2.0,
            'max_detection_age_seconds': 2.0,
            'disconnect_timeout_seconds': 5.0,
            'mirror_preview': False,
        }
        out = realtime.run_realtime_session(
            model=fake_model,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=cfg,
            options=runtime.inference_options(iou=0.45),
            camera_index=0,
            cv2_module=fake_cv2,
            capture_factory=lambda **kw: _SingleFrameCap(),
            run_dir=self.root / 'cpu_opt_skip',
        )
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(thread_caps, [1])
        self.assertGreaterEqual(session['skipped_redundant_renders'], 2)
        self.assertLessEqual(session['frames_rendered'], 3)

    def test_ai_rest_cli_override_and_validation(self):
        import main as user_main
        parsed = user_main.build_parser().parse_args(['camera', '--camera', '0', '--ai-rest', '0.4'])
        cli_args = user_main._realtime_cli_args(parsed, force_video=False)
        self.assertIn('--ai-rest', cli_args)
        self.assertIn('0.4', cli_args)

        captured_cfg = {}
        def _fake_session(**kwargs):
            captured_cfg.update(kwargs['cfg'])
            return {'stats': {'error': None, 'worker_alive': []}}

        with patch.object(realtime, 'run_realtime_session', side_effect=_fake_session), \
             patch('core.models.load_model', return_value=(object(), runtime.HOME / 'models/selected_5behaviors_20261022.pt')):
            rc = realtime.main(['--camera', '0', '--ai-rest', '0.4'])
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(captured_cfg['ai_rest_seconds'], 0.4)

        for bad in ('-0.1', 'nan', 'inf'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                realtime.main(['--camera', '0', '--ai-rest', bad])


class AlertConfirmationAndObjectModeTests(FixtureCase):
    """GATE-1 tests for AlertConfirmationEngine, paired evidence, HUD, Option A-1 objects, and opt-in pretrained safety."""

    def test_alert_fsm_flicker_suspect_confirm_gap_release_and_cooldown(self):
        from camera import alerts

        engine = alerts.AlertConfirmationEngine(
            alert_config={
                'alert_confirm_frames': 3,
                'alert_confirm_seconds': 1.0,
                'alert_max_gap_frames': 1,
                'alert_release_frames': 3,
                'alert_cooldown_seconds': 5.0,
                'save_alert_evidence': False,
            },
            alertable_classes=alerts.DEFAULT_ALERTABLE_CLASSES + alerts.AUX_ALERTABLE_CLASSES,
        )

        # 1. correctPosture & person NEVER escalate out of NORMAL
        for i in range(6):
            newly, snap = engine.evaluate_frame(
                [([10, 10, 80, 90], 1, 0.92)],
                now=float(i) * 0.5,
                object_boxes=[{'xyxy': [5, 5, 100, 120], 'class_id': 0, 'class_name': 'person', 'confidence': 0.95}],
            )
            self.assertEqual(newly, [])
            self.assertEqual(snap['level'], alerts.ALERT_LEVEL_NORMAL)

        # 2. Single-frame flicker -> SUSPECT then reset after > max_gap_frames (2 misses)
        newly, snap = engine.evaluate_frame([([12, 14, 90, 100], 0, 0.78)], now=10.0)
        self.assertEqual(newly, [])
        self.assertEqual(snap['level'], alerts.ALERT_LEVEL_SUSPECT)
        self.assertEqual(snap['primary_class'], 'backwardMove')
        engine.evaluate_frame([], now=10.4)  # gap=1 (still SUSPECT)
        _, snap_gap = engine.evaluate_frame([], now=10.8)  # gap=2 > 1 -> NORMAL
        self.assertEqual(snap_gap['level'], alerts.ALERT_LEVEL_NORMAL)

        # 3. Requires BOTH frames>=3 AND seconds>=1.0; tolerates 1 gap frame inside SUSPECT
        engine.evaluate_frame([([15, 20, 95, 110], 0, 0.72)], now=20.0)
        engine.evaluate_frame([([15, 20, 95, 110], 0, 0.80)], now=20.2)
        newly_early, snap_early = engine.evaluate_frame([([15, 20, 95, 110], 0, 0.85)], now=20.4)
        self.assertEqual(newly_early, [])  # 3 hits but only 0.4s < 1.0s
        self.assertEqual(snap_early['level'], alerts.ALERT_LEVEL_SUSPECT)
        engine.evaluate_frame([], now=20.8)  # 1 miss tolerated (max_gap_frames=1)
        newly_ok, snap_ok = engine.evaluate_frame([([16, 22, 98, 112], 0, 0.91)], now=21.2)
        self.assertEqual(len(newly_ok), 1)
        self.assertEqual(snap_ok['level'], alerts.ALERT_LEVEL_CONFIRMED)
        rec = newly_ok[0]
        for key in (
            'alert_id', 'class_name', 'label_vi', 'started_at_utc', 'confirmed_at_utc',
            'duration_seconds', 'hit_frames', 'peak_confidence', 'bbox_xyxy',
            'evidence_hud_path', 'evidence_raw_path',
        ):
            self.assertIn(key, rec)
        self.assertEqual(rec['alert_id'], 'alert_0001')
        self.assertEqual(rec['class_name'], 'backwardMove')
        self.assertEqual(rec['label_vi'], 'Quay sau')
        self.assertAlmostEqual(rec['duration_seconds'], 1.2, places=3)
        self.assertEqual(rec['hit_frames'], 4)
        self.assertAlmostEqual(rec['peak_confidence'], 0.91, places=4)

        # 4. Hysteresis release requires alert_release_frames=3 consecutive misses
        for idx, t in enumerate((21.5, 21.8), start=1):
            _, s = engine.evaluate_frame([], now=t)
            self.assertEqual(s['level'], alerts.ALERT_LEVEL_CONFIRMED, f'released early on miss {idx}')
        _, s_rel = engine.evaluate_frame([], now=22.1)
        self.assertEqual(s_rel['level'], alerts.ALERT_LEVEL_NORMAL)

        # 5. Cooldown suppresses duplicate alert within 5.0s, allows new alert after 5.0s
        engine.evaluate_frame([([10, 10, 80, 80], 0, 0.8)], now=23.0)
        engine.evaluate_frame([([10, 10, 80, 80], 0, 0.8)], now=23.6)
        newly_cd, snap_cd = engine.evaluate_frame([([10, 10, 80, 80], 0, 0.8)], now=24.2)
        self.assertEqual(newly_cd, [])  # 24.2 - 21.2 = 3.0s < 5.0s cooldown
        self.assertEqual(snap_cd['cooldown_suppressed_total'], 1)
        for t in (24.5, 24.8, 25.1):
            engine.evaluate_frame([], now=t)  # release

        engine.evaluate_frame([([10, 10, 80, 80], 0, 0.82)], now=27.0)
        engine.evaluate_frame([([10, 10, 80, 80], 0, 0.84)], now=27.6)
        newly_after, _ = engine.evaluate_frame([([10, 10, 80, 80], 0, 0.88)], now=28.2)
        self.assertEqual(len(newly_after), 1)
        self.assertEqual(newly_after[0]['alert_id'], 'alert_0002')

        # 6. Defensive NaN/Inf/bool guards (BUG-3 regression)
        for bad_now in (float('nan'), float('inf'), True):
            with self.subTest(bad_now=bad_now), self.assertRaises(ValueError):
                engine.evaluate_frame([], now=bad_now)
        for bad_pause in (-0.1, float('nan'), float('inf'), False):
            with self.subTest(bad_pause=bad_pause), self.assertRaises(ValueError):
                engine.shift_pause_offset(bad_pause)
        for bad_cfg in (
            {'alert_confirm_frames': 0},
            {'alert_confirm_frames': True},
            {'alert_confirm_seconds': -1.0},
            {'alert_max_gap_frames': -1},
            {'alert_release_frames': 0},
            {'alert_cooldown_seconds': float('nan')},
            {'save_alert_evidence': 'yes'},
            {'alert_min_conf': 1.0},
        ):
            with self.subTest(bad_cfg=bad_cfg), self.assertRaises(ValueError):
                alerts.validate_alert_config(bad_cfg)

    def test_alert_fsm_pause_shift_and_disconnect_clear_state(self):
        from camera import alerts

        engine = alerts.AlertConfirmationEngine(
            alert_config={
                'alert_confirm_frames': 2,
                'alert_confirm_seconds': 1.0,
                'alert_cooldown_seconds': 5.0,
            }
        )
        engine.evaluate_frame([([10, 10, 60, 60], 3, 0.85)], now=10.0)
        # User pauses for 10.0s -> shifting offset prevents paused time faking 1.0s duration
        engine.shift_pause_offset(10.0)
        newly, snap = engine.evaluate_frame([([10, 10, 60, 60], 3, 0.88)], now=20.4)
        self.assertEqual(newly, [])
        self.assertEqual(snap['level'], alerts.ALERT_LEVEL_SUSPECT)
        self.assertAlmostEqual(snap['primary_duration_seconds'], 0.4, places=3)

        # Sustaining >= 1.0s active time after resume confirms alert
        newly2, snap2 = engine.evaluate_frame([([10, 10, 60, 60], 3, 0.90)], now=21.1)
        self.assertEqual(len(newly2), 1)
        self.assertEqual(snap2['level'], alerts.ALERT_LEVEL_CONFIRMED)

        # Disconnect clears active state while retaining confirmed history
        engine.clear_state()
        snap_after = engine.get_alert_snapshot(21.5)
        self.assertEqual(snap_after['level'], alerts.ALERT_LEVEL_NORMAL)
        summary, logged = engine.build_alert_summary()
        self.assertEqual(summary['confirmed_alerts_total'], 1)
        self.assertEqual(len(logged), 1)

    def test_alert_evidence_paired_raw_and_hud_saved_with_manifest_on_confirm(self):
        import numpy as np

        frames = [
            (1, 0.0, np.full((240, 320, 3), 40, dtype=np.uint8)),
            (2, 0.5, np.full((240, 320, 3), 45, dtype=np.uint8)),
            (3, 1.1, np.full((240, 320, 3), 50, dtype=np.uint8)),
            (4, 1.6, np.full((240, 320, 3), 55, dtype=np.uint8)),
        ]
        predictor = lambda frame, fid, stamp: [([20, 40, 140, 180], 0, 0.86)]

        # Default save_alert_evidence=False writes zero alert_evidence directory
        no_ev_dir = self.root / 'offline_no_evidence'
        res_no_ev = realtime.run_offline_frames(
            frames, predictor, run_dir=no_ev_dir, write_session=True,
            alert_config={'alert_confirm_frames': 3, 'alert_confirm_seconds': 1.0, 'save_alert_evidence': False},
        )
        self.assertFalse((no_ev_dir / 'alert_evidence').exists())
        self.assertEqual(len(res_no_ev['stats']['confirmed_alerts']), 1)
        self.assertIsNone(res_no_ev['stats']['confirmed_alerts'][0]['evidence_raw_path'])

        # save_alert_evidence=True writes paired raw + HUD + manifest with SHA-256 & approved=False
        ev_dir = self.root / 'offline_with_evidence'
        res_ev = realtime.run_offline_frames(
            frames, predictor, run_dir=ev_dir, write_session=True,
            alert_config={'alert_confirm_frames': 3, 'alert_confirm_seconds': 1.0, 'save_alert_evidence': True},
        )
        session = json.loads(res_ev['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(len(session['confirmed_alerts']), 1)
        alert_rec = session['confirmed_alerts'][0]
        raw_path = Path(alert_rec['evidence_raw_path'])
        hud_path = Path(alert_rec['evidence_hud_path'])
        self.assertTrue(raw_path.is_file())
        self.assertTrue(hud_path.is_file())
        self.assertNotEqual(sha256(raw_path), sha256(hud_path))

        manifest_path = Path(session['alert_confirmation']['evidence_manifest'])
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertFalse(manifest['approved'])
        self.assertFalse(manifest['training_accepted'])
        self.assertEqual(manifest['count'], 1)
        self.assertEqual(manifest['records'][0]['raw_sha256'], sha256(raw_path))
        self.assertEqual(manifest['records'][0]['hud_sha256'], sha256(hud_path))

    def test_hud_alert_badge_row1_safety_and_non_accusatory_wording(self):
        import cv2
        import numpy as np
        from camera import hud

        frame_640 = np.full((480, 640, 3), 30, dtype=np.uint8)
        match = {
            'matched': True, 'exact_match': True, 'reason': 'exact_match',
            'age_seconds': 0.02, 'frame_lag': 0,
            'boxes': [([30, 50, 220, 300], 0, 0.87)],
            'elapsed_ms': 28.0,
        }
        objects = [
            {'xyxy': [10, 20, 280, 440], 'class_id': 0, 'class_name': 'person', 'confidence': 0.91},
            {'xyxy': [230, 180, 290, 260], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.77},
        ]
        confirmed_state = {
            'level': 'CONFIRMED_ALERT',
            'primary_label_vi': 'Dien thoai',
            'confirmed_classes': ('cell phone',),
            'suspect_classes': (),
            'confirmed_events_total': 1,
            'primary_hits': 3,
            'confirm_frames_target': 3,
        }
        panel = hud.format_status_panel(
            match, source_mode='backup_video', alert_state=confirmed_state, object_boxes=objects,
        )
        self.assertEqual(panel['alert_level'], 'CONFIRMED_ALERT')
        self.assertIn('CANH BAO XAC NHAN: Dien thoai (#1)', panel['alert_badge'])
        self.assertIn('Nguoi (91%)', panel['object_detections_vi'])
        self.assertIn('Dien thoai (77%)', panel['object_detections_vi'])
        # Non-accusatory check: badge/summary never says "GIAN LAN" or "CHEATING"
        self.assertNotIn('GIAN LAN', panel['alert_badge'].upper())
        self.assertNotIn('CHEATING', panel['alert_badge'].upper())

        # Side-by-side 640px check & BUG-2 regression (source_mode=None reserves top_bar_h=62)
        out_backup = hud.draw_frame_overlay(
            frame_640, match, source_mode='backup_video', alert_state=confirmed_state, object_boxes=objects,
        )
        out_no_src = hud.draw_frame_overlay(
            frame_640, match, source_mode=None, alert_state=confirmed_state, object_boxes=objects,
        )
        self.assertEqual(out_backup.shape, (480, 640, 3))
        self.assertEqual(out_no_src.shape, (480, 640, 3))
        self.assertTrue(np.array_equal(frame_640, np.full((480, 640, 3), 30, dtype=np.uint8)))
        geom_with_alert = hud._resolve_hud_bar_geometry(480, 640, has_source_badge=True, source_mode=None)
        self.assertEqual(geom_with_alert['top_bar_h'], 62)

        # Narrow frame 280x200 must never crash or invert badge rect
        narrow = np.full((200, 280, 3), 25, dtype=np.uint8)
        out_narrow = hud.draw_frame_overlay(
            narrow, match, source_mode='backup_video', alert_state=confirmed_state,
        )
        self.assertEqual(out_narrow.shape, (200, 280, 3))
        # Confirm ROI-only blending helper exists and leaves outside-ROI pixels untouched
        roi_canvas = np.full((120, 200, 3), 100, dtype=np.uint8)
        hud._blend_hud_roi(cv2, roi_canvas, 0, 20, 0.8)
        self.assertTrue(np.all(roi_canvas[25:] == 100))

    def test_staggered_auxiliary_object_detector_prevents_flicker_confirm_and_resets_on_disconnect(self):
        import numpy as np

        class _FlickerObjModel:
            def __init__(self, phone_on_calls):
                self.calls = 0
                self._phone_on_calls = set(phone_on_calls)

            def predict(self, source, **kwargs):
                self.calls += 1
                boxes = [_FakeBox([10, 10, 180, 220], 0, 0.90)]  # person context always present
                if self.calls in self._phone_on_calls:
                    boxes.append(_FakeBox([60, 80, 120, 150], 67, 0.84))  # cell phone
                return [SimpleNamespace(boxes=boxes)]

        cfg = {
            'width': 320, 'height': 240, 'ai_rest_seconds': 0.0,
            'max_frame_age_seconds': 1.0, 'max_detection_age_seconds': 1.0,
            'disconnect_timeout_seconds': 5.0, 'mirror_preview': False,
        }

        # BUG-1 regression: 1-frame phone flicker with every_n=3, confirm_frames=3 MUST NOT confirm!
        ctx = realtime._build_session_alert_and_object_ctx(
            cfg,
            {'alert_confirm_frames': 3, 'alert_confirm_seconds': 0.0, 'alert_max_gap_frames': 0},
            object_model=_FlickerObjModel(phone_on_calls={1}),
            object_weights_path=None,
            object_class_map={0: 'person', 67: 'cell phone'},
            object_conf=0.35,
            object_every_n_calls=3,
            object_detector_mode='on',
        )
        ctx['cfg'] = cfg
        ctx['options'] = {'imgsz': 416, 'iou': 0.45}
        ctx['stats'] = realtime._new_match_stats(None, 1.0)
        ctx['stats_lock'] = threading.Lock()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)

        false_confirms = []
        for fid in range(1, 5):
            disp_objs, is_fresh = realtime._run_aux_object_step(ctx, frame, fid, float(fid) * 0.2, (240, 320))
            newly, snap = ctx['alert_engine'].evaluate_frame(
                [], now=float(fid) * 0.2,
                object_boxes=(disp_objs if is_fresh else None),
                object_evaluated=is_fresh,
            )
            false_confirms.extend(newly)
        self.assertEqual(len(false_confirms), 0)
        self.assertEqual(snap['level'], realtime.ALERT_LEVEL_NORMAL)
        self.assertGreaterEqual(ctx['stats']['object_detections_per_class'].get('person', 0), 2)

        # Disconnect reset clears cached object boxes & predictions cleanly
        realtime._clear_aux_object_state(ctx)
        self.assertEqual(ctx['last_object_boxes'], [])
        self.assertIsNone(ctx['object_predictions'].get())
        self.assertEqual(ctx['object_call_counter'], 0)

        # Sustained 3 real fresh object runs across every_n=2 DOES confirm cell phone
        ctx2 = realtime._build_session_alert_and_object_ctx(
            cfg,
            {'alert_confirm_frames': 3, 'alert_confirm_seconds': 0.0, 'alert_max_gap_frames': 0},
            object_model=_FlickerObjModel(phone_on_calls={1, 2, 3}),
            object_weights_path=None,
            object_class_map={0: 'person', 67: 'cell phone'},
            object_conf=0.35,
            object_every_n_calls=2,
            object_detector_mode='on',
        )
        ctx2['cfg'] = cfg
        ctx2['options'] = {'imgsz': 416, 'iou': 0.45}
        ctx2['stats'] = realtime._new_match_stats(None, 1.0)
        ctx2['stats_lock'] = threading.Lock()

        confirmed = []
        for fid in range(1, 6):
            disp_objs, is_fresh = realtime._run_aux_object_step(ctx2, frame, fid, float(fid) * 0.2, (240, 320))
            newly, snap2 = ctx2['alert_engine'].evaluate_frame(
                [], now=float(fid) * 0.2,
                object_boxes=(disp_objs if is_fresh else None),
                object_evaluated=is_fresh,
            )
            confirmed.extend(newly)
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0]['class_name'], 'cell phone')
        self.assertEqual(snap2['level'], realtime.ALERT_LEVEL_CONFIRMED)

    def test_cli_alert_and_object_flags_forwarding_and_auto_fallback(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location('_user_main_gate1', _USER_MAIN_PATH)
        user_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user_main)

        parsed = user_main.build_parser().parse_args([
            'camera', '--camera', '0',
            '--alert-confirm-frames', '4',
            '--alert-confirm-seconds', '1.5',
            '--alert-cooldown', '8.0',
            '--save-alert-evidence',
            '--object-detector', 'auto',
            '--object-conf', '0.4',
            '--object-every-n', '3',
        ])
        forwarded = user_main._realtime_cli_args(parsed, force_video=False)
        for token in (
            '--alert-confirm-frames', '4', '--alert-confirm-seconds', '1.5',
            '--alert-cooldown', '8.0', '--save-alert-evidence',
            '--object-detector', 'auto', '--object-conf', '0.4', '--object-every-n', '3',
        ):
            self.assertIn(token, forwarded)

        missing_pt = self.root / 'missing_yolo11n.pt'
        fake_models_mod = SimpleNamespace(
            load_model=lambda value: (_FakeModel(), runtime.HOME / 'models/selected_5behaviors_20261022.pt'),
            load_object_detector=Mock(side_effect=FileNotFoundError(missing_pt)),
            DEFAULT_PRETRAINED_YOLO11N=missing_pt,
        )
        captured = {}

        def _capture_session(**kwargs):
            captured.update(kwargs)
            return {'stats': {'error': None, 'worker_alive': []}}

        # --object-detector auto gracefully skips missing yolo11n.pt
        with patch.object(realtime, 'import_module', return_value=fake_models_mod), \
             patch.object(realtime, 'run_realtime_session', side_effect=_capture_session):
            rc = realtime.main([
                '--camera', '0', '--alert-confirm-frames', '4',
                '--alert-confirm-seconds', '1.5', '--save-alert-evidence',
                '--object-detector', 'auto',
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(captured['object_detector_mode'], 'auto_missing_weights')
        self.assertIsNone(captured['object_model'])
        self.assertTrue(captured['alert_config']['save_alert_evidence'])
        self.assertEqual(captured['alert_config']['alert_confirm_frames'], 4)

        # --object-detector on fails closed when weights are absent
        with patch.object(realtime, 'import_module', return_value=fake_models_mod), \
             self.assertRaises(FileNotFoundError):
            realtime.main(['--camera', '0', '--object-detector', 'on'])

    def test_opt_in_external_pretrained_weights_fail_closed_and_metadata(self):
        from core import models as core_models
        from scripts import run_finetune_experiment, train

        fake_pt = self.root / 'fake_yolo11n.pt'
        fake_pt.write_bytes(b'fake-yolo11n-weights-for-unit-test')
        fake_sha = sha256(fake_pt)

        # 1. Fail-closed without explicit --allow-external-pretrained
        with self.assertRaises(PermissionError):
            train.build_training_plan(init_weights=fake_pt, allow_external_pretrained=False)
        # 2. Fail-closed if --allow-external-pretrained set without --init-weights
        with self.assertRaises(ValueError):
            train.build_training_plan(init_weights=None, allow_external_pretrained=True)
        # 3. Fail-closed on non-bool allow_external_pretrained (BUG-3 regression)
        for non_bool in (1, 'true', 'yes'):
            with self.subTest(non_bool=non_bool), self.assertRaises(ValueError):
                train.build_training_plan(init_weights=fake_pt, allow_external_pretrained=non_bool)
        # 4. Reject URL and off-E: path
        for bad_path in ('https://example.com/yolo11n.pt', r'C:\Windows\Temp\yolo11n.pt'):
            with self.subTest(bad_path=bad_path), self.assertRaises(ValueError):
                train.build_training_plan(init_weights=bad_path, allow_external_pretrained=True)

        # 5. Opt-in valid local E: .pt records metadata while keeping project.json locked & fliplr=0.0
        plan = train.build_training_plan(
            epochs=5, patience=3, init_weights=fake_pt, allow_external_pretrained=True,
        )
        self.assertTrue(plan['external_pretrained_used'])
        self.assertEqual(plan['init_weights_sha256'], fake_sha)
        self.assertEqual(plan['settings']['fliplr'], 0.0)
        self.assertFalse(runtime.load_config('project')['external_pretrained_allowed'])

        hparams = run_finetune_experiment.collect_effective_hyperparameters(plan, threads=2)
        self.assertTrue(hparams['external_pretrained_used'])
        self.assertEqual(hparams['init_weights_sha256'], fake_sha)

        plan_with_gate = {**plan, 'data': str(self.root / 'dummy.yaml'), 'data_gate': {'passed': True}}
        kwargs = train.training_kwargs(plan_with_gate, self.root / 'run_dummy')
        self.assertEqual(kwargs['pretrained'], str(fake_pt.resolve()))
        self.assertEqual(kwargs['fliplr'], 0.0)

        # 6. core.models.load_object_detector fails closed on missing file or SHA mismatch before backend()
        with patch.object(core_models, 'backend') as mock_backend:
            with self.assertRaises(FileNotFoundError):
                core_models.load_object_detector(self.root / 'nope.pt')
            with self.assertRaises(ValueError):
                core_models.load_object_detector(fake_pt, expected_sha256='0' * 64)
            mock_backend.assert_not_called()

    def test_new_alerts_and_hud_modules_are_import_safe(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(runtime.CODE_DIR), str(_USER_DIR_LOCAL)])
        for mod in ('camera.alerts', 'camera.hud'):
            with self.subTest(mod=mod):
                r = subprocess.run(
                    [
                        sys.executable, '-B', '-c',
                        f'import json, sys; __import__({mod!r}); '
                        'print(json.dumps([m for m in ("torch", "ultralytics", "cv2", "numpy") if m in sys.modules]))',
                    ],
                    cwd=_TEST_WORKSPACE_ROOT,
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertEqual(json.loads(r.stdout.strip().splitlines()[-1]), [])

    def test_live_session_with_aux_object_detector_and_alert_engine_preserves_cpu_opt(self):
        import numpy as np

        thread_caps = []
        img = np.full((240, 320, 3), 64, dtype=np.uint8)

        class _MultiFrameCap:
            def __init__(self):
                self.n = 0
                self.released = False

            def isOpened(self):
                return not self.released

            def read(self):
                if self.n < 6:
                    self.n += 1
                    return True, img.copy()
                time.sleep(0.05)
                return False, None

            def release(self):
                self.released = True

        class _TrackingCv2(_FakeCv2):
            def setNumThreads(self, n):
                thread_caps.append(n)

        class _AuxObjModel:
            def __init__(self):
                self.calls = 0

            def predict(self, source, **kwargs):
                self.calls += 1
                return [SimpleNamespace(boxes=[
                    _FakeBox([10, 10, 180, 220], 0, 0.93),
                    _FakeBox([70, 90, 130, 160], 67, 0.88),
                ])]

        fake_cv2 = _TrackingCv2([255] * 14 + [ord('q')])
        fake_beh = _FakeModel(boxes=[([20, 40, 140, 200], 1, 0.85)])
        fake_obj = _AuxObjModel()
        cfg = {
            'width': 320, 'height': 240, 'ai_rest_seconds': 0.0, 'target_fps': 15,
            'max_frame_age_seconds': 2.0, 'max_detection_age_seconds': 2.0,
            'disconnect_timeout_seconds': 5.0, 'mirror_preview': False,
        }
        out = realtime.run_realtime_session(
            model=fake_beh,
            weights_path=runtime.HOME / 'models/selected_5behaviors_20261022.pt',
            cfg=cfg,
            options=runtime.inference_options(iou=0.45),
            camera_index=0,
            cv2_module=fake_cv2,
            capture_factory=lambda **kw: _MultiFrameCap(),
            run_dir=self.root / 'live_aux_obj_session',
            alert_config={'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.0, 'save_alert_evidence': False},
            object_model=fake_obj,
            object_weights_path=runtime.HOME / 'models/pretrained/yolo11n.pt',
            object_class_map={0: 'person', 67: 'cell phone'},
            object_conf=0.35,
            object_every_n_calls=2,
            object_detector_mode='on',
        )
        session = json.loads(out['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(thread_caps, [1])
        self.assertIsNone(session['error'])
        self.assertEqual(session['worker_alive'], [])
        self.assertTrue(session['object_detector']['active'])
        self.assertEqual(session['object_detector']['mode'], 'on')
        self.assertGreaterEqual(session['object_detector']['ai_calls'], 1)
        self.assertIn('person', session['object_detections_per_class'])
        self.assertIn('alert_confirmation', session)
        self.assertIn('confirmed_alerts', session)
        self.assertGreaterEqual(session['skipped_redundant_renders'], 1)

    def test_electronic_device_profiles_alert_escalation_and_cli_forwarding(self):
        import importlib.util
        import numpy as np
        from camera import alerts, hud
        from core import models as core_models

        self.assertEqual(core_models.resolve_object_class_ids('phone'), (0, 67))
        self.assertEqual(core_models.resolve_object_class_ids('handheld'), (0, 65, 67))
        self.assertEqual(core_models.resolve_object_class_ids('exam_items'), (0, 65, 67, 73))
        self.assertEqual(core_models.resolve_object_class_ids(object_classes='0, 65, 67, 73, 67'), (0, 65, 67, 73))
        for bad_kw in (
            {'device_profile': 'unknown_profile'},
            {'device_profile': 'strict_electronics'},
            {'object_classes': ''},
            {'object_classes': '-1,67'},
            {'object_classes': 'abc'},
        ):
            with self.subTest(bad_kw=bad_kw), self.assertRaises(ValueError):
                core_models.resolve_object_class_ids(**bad_kw)

        # Book / remote / custom exam lookup item escalate while person stays non-alertable
        cfg = {
            'width': 320, 'height': 240, 'ai_rest_seconds': 0.0,
            'max_frame_age_seconds': 1.0, 'max_detection_age_seconds': 1.0,
            'disconnect_timeout_seconds': 5.0, 'mirror_preview': False,
        }

        class _BookFlickerModel:
            def __init__(self, active_calls):
                self.calls = 0
                self._active = set(active_calls)

            def predict(self, source, **kwargs):
                self.calls += 1
                boxes = [_FakeBox([10, 10, 160, 220], 0, 0.92)]
                if self.calls in self._active:
                    boxes.append(_FakeBox([40, 120, 200, 230], 73, 0.86))
                return [SimpleNamespace(boxes=boxes)]

        exam_map = {0: 'person', 65: 'remote', 67: 'cell phone', 73: 'book', 99: 'smartwatch'}
        ctx = realtime._build_session_alert_and_object_ctx(
            cfg,
            {'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.0, 'alert_max_gap_frames': 0},
            object_model=_BookFlickerModel(active_calls={1}),
            object_weights_path=None,
            object_class_map=exam_map,
            object_conf=0.25,
            object_every_n_calls=3,
            object_detector_mode='on',
            object_device_profile='exam_items',
        )
        ctx['cfg'] = cfg
        ctx['options'] = {'imgsz': 416, 'iou': 0.45}
        ctx['stats'] = realtime._new_match_stats(None, 1.0)
        ctx['stats_lock'] = threading.Lock()
        self.assertNotIn('person', ctx['alert_engine'].alertable_classes)
        for cls_name in ('remote', 'cell phone', 'book', 'smartwatch'):
            self.assertIn(cls_name, ctx['alert_engine'].alertable_classes)
        for removed in ('laptop', 'tv', 'keyboard', 'mouse'):
            self.assertNotIn(removed, alerts.AUX_ALERTABLE_CLASSES)

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        flicker_confirms = []
        for fid in range(1, 4):
            disp, fresh = realtime._run_aux_object_step(ctx, frame, fid, float(fid) * 0.2, (240, 320))
            newly, _ = ctx['alert_engine'].evaluate_frame(
                [], now=float(fid) * 0.2, object_boxes=(disp if fresh else None), object_evaluated=fresh,
            )
            flicker_confirms.extend(newly)
        self.assertEqual(flicker_confirms, [])  # 1-frame staggered book flicker never confirms

        # Sustained book detections confirm with Vietnamese label 'Sach/Tai lieu'
        eng = alerts.AlertConfirmationEngine(
            alert_config={'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.5},
            alertable_classes=('cell phone', 'remote', 'book'),
        )
        book_box = [{'xyxy': [30, 80, 220, 210], 'class_id': 73, 'class_name': 'book', 'confidence': 0.89}]
        eng.evaluate_frame([], now=1.0, object_boxes=book_box)
        confirmed, snap = eng.evaluate_frame([], now=1.6, object_boxes=book_box)
        self.assertEqual(len(confirmed), 1)
        self.assertEqual(confirmed[0]['class_name'], 'book')
        self.assertEqual(confirmed[0]['label_vi'], 'Sach/Tai lieu')
        self.assertEqual(snap['level'], alerts.ALERT_LEVEL_CONFIRMED)

        # HUD formats Vietnamese labels for exam lookup items
        match = {'matched': True, 'exact_match': True, 'reason': 'exact_match', 'age_seconds': 0.01, 'frame_lag': 0, 'boxes': []}
        panel = hud.format_status_panel(
            match, source_mode='live_webcam', alert_state=snap,
            object_boxes=[
                {'xyxy': [10, 20, 120, 150], 'class_id': 73, 'class_name': 'book', 'confidence': 0.89},
                {'xyxy': [130, 40, 180, 110], 'class_id': 65, 'class_name': 'remote', 'confidence': 0.74},
                {'xyxy': [190, 40, 250, 120], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.81},
            ],
        )
        self.assertIn('Sach/Tai lieu (89%)', panel['object_detections_vi'])
        self.assertIn('Thiet bi cam tay (74%)', panel['object_detections_vi'])
        self.assertIn('Dien thoai (81%)', panel['object_detections_vi'])
        self.assertIn('CANH BAO XAC NHAN: Sach/Tai lieu (#1)', panel['alert_badge'])

        # CLI forwarding of --device-profile & --object-classes through 03_user/main.py
        spec = importlib.util.spec_from_file_location('_user_main_devices', _USER_MAIN_PATH)
        user_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user_main)
        parsed = user_main.build_parser().parse_args([
            'camera', '--camera', '0', '--device-profile', 'handheld', '--object-classes', '0,65,67,73',
        ])
        forwarded = user_main._realtime_cli_args(parsed, force_video=False)
        for tok in ('--device-profile', 'handheld', '--object-classes', '0,65,67,73'):
            self.assertIn(tok, forwarded)

    def test_exam_paper_and_small_paper_suspect_detection_and_alert_confirmation(self):
        import importlib.util
        import numpy as np
        from camera import alerts, hud, paper_monitor

        # 1. Pure classifier: single exam sheet -> non-alertable exam_paper only
        only_exam = paper_monitor.classify_paper_candidates(
            [{'xyxy': [100, 180, 340, 380], 'confidence': 0.9}],
            (480, 640),
        )
        self.assertEqual([x['class_name'] for x in only_exam], ['exam_paper'])

        # 2. Exam sheet + smaller extra sheet (15% of exam area) -> flags small_paper_suspect
        with_small = paper_monitor.classify_paper_candidates(
            [
                {'xyxy': [100, 180, 340, 380], 'confidence': 0.9},   # 240x200 = 48000 px
                {'xyxy': [390, 260, 480, 340], 'confidence': 0.85},  # 90x80 = 7200 px (15% of exam)
                {'xyxy': [520, 400, 525, 405], 'confidence': 0.8},   # tiny dust speck ignored
            ],
            (480, 640),
        )
        self.assertEqual([x['class_name'] for x in with_small], ['exam_paper', 'small_paper_suspect'])
        self.assertAlmostEqual(with_small[1]['relative_to_exam_ratio'], 0.15, places=2)

        # 3. Real OpenCV synthetic desk: bright top wall ignored; exam sheet alone -> 0 suspect;
        #    adding a smaller white slip -> detects exam_paper + small_paper_suspect
        desk = np.full((480, 640, 3), (40, 55, 75), dtype=np.uint8)
        desk[0:190, 0:640] = (245, 245, 245)    # bright white wall touching top edge (must be ignored!)
        desk[230:430, 80:300] = (245, 245, 245)  # A4 exam sheet on desk (220x200 = 44000 px)
        det_one = paper_monitor.detect_paper_sheets(desk)
        self.assertEqual([x['class_name'] for x in det_one], ['exam_paper'])

        desk_with_slip = desk.copy()
        desk_with_slip[290:360, 360:450] = (245, 245, 245)  # extra smaller paper slip (90x70 = 6300 px)
        det_two = paper_monitor.detect_paper_sheets(desk_with_slip)
        self.assertEqual([x['class_name'] for x in det_two], ['exam_paper', 'small_paper_suspect'])

        # 4. AlertConfirmationEngine: exam_paper never alerts; sustained small_paper_suspect confirms
        eng = alerts.AlertConfirmationEngine(
            alert_config={'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.5},
            alertable_classes=('exam_paper', 'small_paper_suspect'),
        )
        self.assertNotIn('exam_paper', eng.alertable_classes)
        self.assertIn('small_paper_suspect', eng.alertable_classes)
        n0, s0 = eng.evaluate_frame([], now=1.0, object_boxes=det_one)
        self.assertEqual(n0, [])
        self.assertEqual(s0['level'], alerts.ALERT_LEVEL_NORMAL)

        eng.evaluate_frame([], now=2.0, object_boxes=det_two)
        n2, s2 = eng.evaluate_frame([], now=2.6, object_boxes=det_two)
        self.assertEqual(len(n2), 1)
        self.assertEqual(n2[0]['class_name'], 'small_paper_suspect')
        self.assertEqual(n2[0]['label_vi'], 'Giay nho nghi van')
        self.assertEqual(s2['level'], alerts.ALERT_LEVEL_CONFIRMED)

        # 5. HUD labels & CLI forwarding
        match = {'matched': True, 'exact_match': True, 'reason': 'exact_match', 'age_seconds': 0.01, 'frame_lag': 0, 'boxes': []}
        panel = hud.format_status_panel(match, source_mode='live_webcam', alert_state=s2, object_boxes=det_two)
        self.assertTrue(any(tok.startswith('Giay thi') for tok in panel['object_detections_vi']))
        self.assertTrue(any(tok.startswith('Giay nho nghi van') for tok in panel['object_detections_vi']))
        self.assertIn('CANH BAO XAC NHAN: Giay nho nghi van (#1)', panel['alert_badge'])

        spec = importlib.util.spec_from_file_location('_user_main_paper', _USER_MAIN_PATH)
        user_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user_main)
        parsed = user_main.build_parser().parse_args([
            'camera', '--camera', '0', '--paper-detector', 'on', '--paper-max-ratio', '0.5',
        ])
        fwd = user_main._realtime_cli_args(parsed, force_video=False)
        for tok in ('--paper-detector', 'on', '--paper-max-ratio', '0.5'):
            self.assertIn(tok, fwd)


class Wave2PaperClassConfAndObservabilityTests(FixtureCase):
    """Wave 2 QA regression tests for paper_monitor v2, custom object weights, --class-conf, --object-imgsz & observability."""

    def test_paper_monitor_v2_person_mask_glare_light_desk_and_bug2_bug3_regressions(self):
        import cv2
        import numpy as np
        from camera import paper_monitor

        # 1. Dark desk + white shirt crossing upper 68% boundary + exam sheet + crib note -> exact 2 detections
        frame = np.full((480, 640, 3), (45, 50, 60), dtype=np.uint8)
        cv2.rectangle(frame, (220, 60), (420, 240), (242, 242, 242), -1)  # white shirt crossing y=210 cut
        cv2.rectangle(frame, (150, 300), (370, 445), (245, 245, 245), -1)  # exam paper
        cv2.rectangle(frame, (430, 340), (500, 395), (245, 245, 245), -1)  # crib note
        person_boxes = [{'xyxy': [160, 20, 480, 300], 'class_name': 'person', 'confidence': 0.9}]
        out = paper_monitor.detect_paper_sheets(frame, person_boxes=person_boxes)
        self.assertEqual([o['class_name'] for o in out], ['exam_paper', 'small_paper_suspect'])

        # 2. White shirt + exam sheet ONLY -> 0 small_paper_suspect false alarms
        frame_no_crib = np.full((480, 640, 3), (45, 50, 60), dtype=np.uint8)
        cv2.rectangle(frame_no_crib, (220, 60), (420, 240), (242, 242, 242), -1)
        cv2.rectangle(frame_no_crib, (150, 300), (370, 445), (245, 245, 245), -1)
        out_no_crib = paper_monitor.detect_paper_sheets(frame_no_crib, person_boxes=person_boxes)
        self.assertEqual([o['class_name'] for o in out_no_crib], ['exam_paper'])

        # 3. Light desk + low-contrast bright patch -> 0 detections
        light_desk = np.full((480, 640, 3), (205, 210, 215), dtype=np.uint8)
        cv2.rectangle(light_desk, (150, 260), (370, 420), (218, 222, 226), -1)
        cv2.rectangle(light_desk, (430, 320), (500, 380), (218, 222, 226), -1)
        self.assertEqual(paper_monitor.detect_paper_sheets(light_desk), [])

        # 4. Soft Gaussian glare on dark desk -> rejected (0 small_paper_suspect)
        glare_desk = np.full((480, 640, 3), (50, 50, 50), dtype=np.uint8)
        cv2.rectangle(glare_desk, (120, 270), (340, 430), (245, 245, 245), -1)
        glare = np.zeros((480, 640), dtype=np.float32)
        cv2.circle(glare, (470, 350), 35, 220.0, -1)
        glare = cv2.GaussianBlur(glare, (51, 51), 18.0)
        for ch in range(3):
            glare_desk[:, :, ch] = np.clip(glare_desk[:, :, ch].astype(np.float32) + glare, 0, 255).astype(np.uint8)
        out_glare = paper_monitor.detect_paper_sheets(glare_desk)
        self.assertFalse(any(o['class_name'] == 'small_paper_suspect' for o in out_glare))

        # 5. BUG-2 regression: NaN, Inf, bool coords & bool conf cleanly rejected
        bad_raw = [
            {'xyxy': [100.0, 200.0, float('nan'), 400.0], 'confidence': 0.9},
            {'xyxy': [100.0, 200.0, float('inf'), 400.0], 'confidence': 0.9},
            {'xyxy': [100.0, 200.0, 350.0, 400.0], 'confidence': True},
            {'xyxy': [True, 200.0, 350.0, 400.0], 'confidence': 0.9},
        ]
        self.assertEqual(paper_monitor.classify_paper_candidates(bad_raw, (480, 640)), [])
        self.assertEqual(
            paper_monitor.extract_yolo_paper_boxes(
                [{'xyxy': [10, 20, float('nan'), 100], 'class_name': 'cheat_sheet', 'confidence': 0.9}],
                (480, 640),
            ),
            [],
        )

        # 6. BUG-3 regression: paper_person_upper_exclude_ratio=0.0 genuinely disables person suppression
        seated = np.full((480, 640, 3), (45, 50, 60), dtype=np.uint8)
        cv2.rectangle(seated, (170, 340), (360, 455), (245, 245, 245), -1)
        cv2.rectangle(seated, (395, 370), (465, 425), (245, 245, 245), -1)
        wide_person = [{'xyxy': [100, 20, 540, 470], 'class_name': 'person', 'confidence': 0.9}]
        out_default = paper_monitor.detect_paper_sheets(seated, person_boxes=wide_person)
        out_disabled = paper_monitor.detect_paper_sheets(
            seated, person_boxes=wide_person, config={'paper_person_upper_exclude_ratio': 0.0},
        )
        self.assertEqual([o['class_name'] for o in out_default], ['exam_paper'])
        self.assertEqual([o['class_name'] for o in out_disabled], ['exam_paper', 'small_paper_suspect'])

    def test_paper_monitor_v2_yolo_fusion_and_custom_object_weights_bug1_regression(self):
        import cv2
        import numpy as np
        from camera import paper_monitor
        from core import models as core_models

        # YOLO exam_paper & cheat_sheet normalize cleanly and deduplicate overlapping heuristic contours
        desk = np.full((480, 640, 3), (45, 50, 60), dtype=np.uint8)
        cv2.rectangle(desk, (120, 250), (340, 430), (245, 245, 245), -1)
        yolo_objs = [
            {'xyxy': [122, 252, 338, 428], 'class_id': 0, 'class_name': 'exam_paper', 'confidence': 0.92},
            {'xyxy': [410, 310, 490, 375], 'class_id': 1, 'class_name': 'cheat_sheet', 'confidence': 0.87},
        ]
        fused = paper_monitor.detect_paper_sheets(desk, object_boxes=yolo_objs)
        self.assertEqual([o['class_name'] for o in fused], ['exam_paper', 'small_paper_suspect'])
        self.assertEqual(sum(1 for o in fused if o['class_name'] == 'exam_paper'), 1)

        # BUG-1 regression: custom exam fallback accepts cell_phone/cell-phone/cheat_sheet, strips unrelated classes, fails closed
        cmap_mixed = core_models._resolve_allowed_class_map(
            {0: 'person', 1: 'cell_phone', 2: 'cheat-sheet', 3: 'car', 4: 'dog'},
            core_models.COCO_EXAM_LOOKUP_IDS,
            allow_custom_exam_fallback=True,
        )
        self.assertEqual(cmap_mixed, {0: 'person', 1: 'cell_phone', 2: 'cheat-sheet'})
        self.assertNotIn(3, cmap_mixed)
        self.assertNotIn(4, cmap_mixed)

        cmap_hyphen = core_models._resolve_allowed_class_map(
            {0: 'cell-phone', 1: 'exam paper'},
            core_models.COCO_EXAM_LOOKUP_IDS,
            allow_custom_exam_fallback=True,
        )
        self.assertEqual(cmap_hyphen, {0: 'cell-phone', 1: 'exam paper'})

        for bad_names in (
            {0: 'person', 1: 'car', 2: 'dog'},
            {0: 'cat', 1: 'dog'},
            {0: 'backwardMove', 1: 'correctPosture'},
        ):
            with self.subTest(bad_names=bad_names), self.assertRaises(ValueError):
                core_models._resolve_allowed_class_map(
                    bad_names, core_models.COCO_EXAM_LOOKUP_IDS, allow_custom_exam_fallback=True,
                )

    def test_class_conf_validation_predict_floor_and_offline_filtering(self):
        import numpy as np

        self.assertEqual(runtime.parse_class_conf(None), {})
        self.assertEqual(
            runtime.parse_class_conf('passingNotes=0.25, rightSideMove=0.55'),
            {'passingNotes': 0.25, 'rightSideMove': 0.55},
        )
        for bad in (
            '', '   ', 'passingNotes', 'unknownClass=0.3', 'passingNotes=0', 'passingNotes=1',
            'passingNotes=-0.1', 'passingNotes=1.1', 'passingNotes=nan', 'passingNotes=inf',
            'passingNotes=True', 'passingNotes=0.25,passingNotes=0.3', 'passingNotes=0.25,',
            {'passingNotes': True}, {'passingNotes': float('nan')}, {'passingNotes': 0.0},
            {'passingNotes': 1.0}, {'badClass': 0.3}, [0.3],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                runtime.parse_class_conf(bad)

        # inference_options() remains untouched
        base_opts = runtime.inference_options(conf=0.45)
        self.assertEqual(set(base_opts), {'imgsz', 'conf', 'iou', 'max_det', 'device', 'verbose'})
        eff_opts = realtime.resolve_effective_predict_options(base_opts, {'passingNotes': 0.25, 'rightSideMove': 0.55})
        self.assertAlmostEqual(eff_opts['conf'], 0.25)
        self.assertAlmostEqual(base_opts['conf'], 0.45)

        # CLI fails closed before model loading on invalid --class-conf or --object-imgsz
        for bad_argv in (
            ['--check', '--class-conf', 'invalidClass=0.3'],
            ['--check', '--class-conf', 'passingNotes=nan'],
            ['--check', '--object-imgsz', '400'],
            ['--check', '--object-imgsz', '0'],
        ):
            with self.subTest(bad_argv=bad_argv), patch.object(realtime, 'import_module') as imp_mod, \
                 self.assertRaises(ValueError):
                realtime.main(bad_argv)
            imp_mod.assert_not_called()

        # Offline simulation applies per-class filtering and persists class_conf in session.json
        frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(2)]
        raw_boxes = [
            ([10, 10, 60, 60], 3, 0.28),  # passingNotes >= 0.25 -> kept
            ([20, 20, 70, 70], 0, 0.32),  # backwardMove < base 0.45 -> dropped
            ([30, 30, 80, 80], 4, 0.48),  # rightSideMove < 0.55 -> dropped
            ([40, 40, 90, 90], 4, 0.60),  # rightSideMove >= 0.55 -> kept
        ]
        res = realtime.run_offline_frames(
            frames,
            predictor=lambda frame, fid, stamp: list(raw_boxes),
            cfg={'max_detection_age_seconds': 2.0, 'conf': 0.45, 'mirror_preview': False},
            class_conf='passingNotes=0.25,rightSideMove=0.55',
            render=False,
            write_session=True,
            run_dir=self.root / 'offline_class_conf',
        )
        saved = json.loads(res['session_path'].read_text(encoding='utf-8-sig'))
        self.assertEqual(saved['class_conf'], {'passingNotes': 0.25, 'rightSideMove': 0.55})
        self.assertEqual(saved['ai_detections_per_class']['passingNotes'], 2)
        self.assertEqual(saved['ai_detections_per_class']['backwardMove'], 0)
        self.assertEqual(saved['ai_detections_per_class']['rightSideMove'], 2)

    def test_object_imgsz_wiring_staggered_non_replay_and_session_observability(self):
        import importlib.util
        import numpy as np

        self.assertEqual(runtime.require_imgsz(640), 640)
        for bad_sz in (0, -32, 31, 400, 416.0, True, False, float('nan'), '640', None):
            with self.subTest(bad_sz=bad_sz), self.assertRaises(ValueError):
                runtime.require_imgsz(bad_sz)

        # Live staggered aux step passes object_imgsz=640 ONLY to object_model, never replays flicker, clears on disconnect
        cfg = {
            'width': 320, 'height': 240, 'ai_rest_seconds': 0.0,
            'max_frame_age_seconds': 1.0, 'max_detection_age_seconds': 1.0,
            'disconnect_timeout_seconds': 5.0, 'mirror_preview': False,
        }

        class _ImgSzCaptureObjModel:
            def __init__(self):
                self.seen_imgsz = []
                self.calls = 0

            def predict(self, source, **kwargs):
                self.calls += 1
                self.seen_imgsz.append(kwargs.get('imgsz'))
                boxes = [_FakeBox([20, 40, 120, 180], 67, 0.85)] if self.calls == 1 else []
                return [SimpleNamespace(boxes=boxes)]

        obj_model = _ImgSzCaptureObjModel()
        beh_opts = {'imgsz': 416, 'conf': 0.35, 'iou': 0.45}
        ctx = realtime._build_session_alert_and_object_ctx(
            cfg,
            {'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.0, 'alert_max_gap_frames': 0},
            object_model=obj_model,
            object_weights_path=None,
            object_class_map={0: 'person', 67: 'cell phone'},
            object_conf=0.25,
            object_every_n_calls=3,
            object_detector_mode='on',
            object_imgsz=640,
            options=beh_opts,
        )
        ctx['cfg'] = cfg
        ctx['options'] = beh_opts
        ctx['stats'] = realtime._new_match_stats(None, 1.0)
        ctx['stats_lock'] = threading.Lock()

        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        flicker_confirmed = []
        for fid in range(1, 4):
            disp, fresh = realtime._run_aux_object_step(ctx, frame, fid, float(fid) * 0.2, (240, 320))
            newly, _ = ctx['alert_engine'].evaluate_frame(
                [], now=float(fid) * 0.2, object_boxes=(disp if fresh else None), object_evaluated=fresh,
            )
            flicker_confirmed.extend(newly)
        self.assertEqual(obj_model.seen_imgsz, [640])
        self.assertEqual(beh_opts['imgsz'], 416)
        self.assertEqual(flicker_confirmed, [])
        realtime._clear_aux_object_state(ctx)
        self.assertEqual(ctx['last_object_boxes'], [])
        self.assertIsNone(ctx['object_predictions'].get())

        # Offline session.json records object_imgsz, paper_detections_per_class, and confirmed_alerts_by_category invariant
        seen_offline_imgsz = []

        def _obj_pred(frm, fid, stamp, *, imgsz=None):
            seen_offline_imgsz.append(imgsz)
            return [
                {'xyxy': [20, 80, 120, 180], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.85},
                {'xyxy': [130, 120, 260, 220], 'class_id': 900, 'class_name': 'exam_paper', 'confidence': 0.90},
                {'xyxy': [270, 150, 310, 200], 'class_id': 901, 'class_name': 'cheat_sheet', 'confidence': 0.82},
            ]

        frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(3)]
        out = realtime.run_offline_frames(
            frames,
            predictor=lambda frm, fid, stamp: [([10, 10, 90, 90], 0, 0.88)],
            object_predictor=_obj_pred,
            cfg={'max_detection_age_seconds': 2.0, 'mirror_preview': False},
            frame_interval_seconds=0.6,
            alert_config={'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.5},
            object_imgsz=640,
            render=False,
            write_session=True,
            run_dir=self.root / 'offline_observability',
        )
        self.assertEqual(seen_offline_imgsz, [640, 640, 640])
        saved = json.loads(out['session_path'].read_text(encoding='utf-8-sig'))
        self.assertEqual(saved['object_imgsz'], 640)
        self.assertEqual(saved['paper_detections_per_class'], {'exam_paper': 3, 'small_paper_suspect': 3})
        by_cat = saved['confirmed_alerts_by_category']
        self.assertEqual(by_cat, {'behavior': 1, 'lookup_item': 1, 'paper_suspect': 1})
        self.assertEqual(sum(by_cat.values()), saved['alert_confirmation']['confirmed_alerts_total'])
        self.assertEqual(sum(by_cat.values()), len(saved['confirmed_alerts']))
        self.assertEqual({a['category'] for a in saved['confirmed_alerts']}, {'behavior', 'lookup_item', 'paper_suspect'})

        # 03_user/main.py forwards --class-conf and --object-imgsz; MO_DEMO_CAMERA_AI.cmd pure ASCII & intact
        spec = importlib.util.spec_from_file_location('_user_main_w2', _USER_MAIN_PATH)
        user_main = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user_main)
        for sub_argv, force_vid in (
            (['camera', '--camera', '0', '--class-conf', 'passingNotes=0.25', '--object-imgsz', '640'], False),
            (['demo', '--video', 'E:/x.avi', '--class-conf', 'passingNotes=0.25', '--object-imgsz', '640'], True),
        ):
            fwd = user_main._realtime_cli_args(user_main.build_parser().parse_args(sub_argv), force_video=force_vid)
            for tok in ('--class-conf', 'passingNotes=0.25', '--object-imgsz', '640'):
                self.assertIn(tok, fwd)
        cmd_bytes = _LAUNCHER_PATH.read_bytes()
        self.assertTrue(all(b < 128 for b in cmd_bytes))
        cmd_text = cmd_bytes.decode('ascii')
        self.assertIn(':collect_extra', cmd_text)
        self.assertIn('shift', cmd_text)
        self.assertIn('--class-conf', cmd_text)
        self.assertIn('--object-imgsz', cmd_text)


if __name__ == '__main__':
    unittest.main()
