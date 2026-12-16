"""Wave 6 integration tests for WP-W6-1..5:
seat-anchor + nested-containment SimpleIoUTracker, Channel-2 MM-RED-3of4 parallel
wiring + evaluated_classes/extra_evaluated_pairs isolation + evidence saving,
proactive G2_torso90@320 (classes=[67] locked, never book=73), HSV/Sobel Paper-Veto,
ClosedLoopCpuGovernor, HUD E-PROC strip (0 pixel change when disabled),
exam_research preset + CLI/launcher forwarding, and live/offline session.json blocks.
"""
import ast
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import threading
import tokenize
from types import SimpleNamespace
import unittest

import numpy as np

from tests.support import FixtureCase
from core import runtime
from camera import hud, mm_red, proactive_desk, realtime, tracker

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_LAUNCHER_PATH = _WORKSPACE_ROOT / 'MO_DEMO_CAMERA_AI.cmd'
_USER_MAIN_PATH = _WORKSPACE_ROOT / '03_user' / 'main.py'


def _load_w6_user_main(name='_user_main_w6_test'):
    spec = importlib.util.spec_from_file_location(name, _USER_MAIN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_blank_frame(h=480, w=640, val=100):
    return np.full((h, w, 3), val, dtype=np.uint8)


def _make_paper_and_phone_frame():
    frame = np.full((480, 640, 3), 90, dtype=np.uint8)
    # Bright, uniform, low-saturation white sheet region at [60, 260, 140, 320]
    frame[260:320, 60:140] = (235, 235, 235)
    # Dark high-contrast textured smartphone region at [420, 260, 500, 320]
    patch = np.full((60, 80, 3), 25, dtype=np.uint8)
    patch[8:52, 8:72:4] = (200, 180, 150)
    patch[12:48:6, 10:70] = (40, 210, 240)
    frame[260:320, 420:500] = patch
    return frame


class _W6FakeBox:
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


class _W6FakeResult:
    def __init__(self, boxes):
        self.boxes = [_W6FakeBox(*b) for b in boxes]


class _W6ScriptedModel:
    """Scripted YOLO model logging call kwargs and returning scripted boxes."""

    def __init__(self, scripted_calls, *, names=None):
        self._script = list(scripted_calls)
        self.calls = []
        if names is not None:
            self.names = names

    def predict(self, source, **kwargs):
        is_batch = isinstance(source, list)
        idx = len(self.calls)
        self.calls.append({
            'is_batch': is_batch,
            'count': len(source) if is_batch else 1,
            'kwargs': dict(kwargs),
        })
        boxes = self._script[idx] if idx < len(self._script) else []
        if is_batch:
            return [_W6FakeResult(boxes) for _ in source]
        return [_W6FakeResult(boxes)]


def _make_w6_live_ctx(obj_model, *, beh_model=None, cfg=None, alert_config=None, every_n=3, track_persons=True, wave6_config=None):
    base_cfg = {
        'width': 640, 'height': 480, 'ai_rest_seconds': 0.04,
        'max_frame_age_seconds': 2.0, 'max_detection_age_seconds': 2.0,
        'disconnect_timeout_seconds': 5.0, 'mirror_preview': False,
    }
    if cfg:
        base_cfg.update(cfg)
    beh_opts = {'imgsz': 416, 'conf': 0.35, 'iou': 0.45}
    aux_ctx = realtime._build_session_alert_and_object_ctx(
        base_cfg, alert_config,
        object_model=obj_model,
        object_weights_path='E:/Mo_Hinh_Train/01_code/models/pretrained/yolo11n.pt',
        object_class_map={0: 'person', 67: 'cell phone', 73: 'book'},
        object_conf=0.25,
        object_every_n_calls=every_n,
        object_detector_mode='on' if obj_model is not None else 'off',
        object_device_profile='exam_clean',
        paper_detector_enabled=False,
        object_imgsz=640,
        options=beh_opts,
        track_persons=track_persons,
        wave6_config=wave6_config,
    )
    return {
        'cfg': base_cfg,
        'model': beh_model if beh_model is not None else _W6ScriptedModel([], names=list(runtime.NAMES)),
        'options': beh_opts,
        'stats': realtime._new_match_stats(None, 2.0),
        'stats_lock': threading.Lock(),
        'latencies_ms': [],
        'temporal_filter': realtime.TemporalBehaviorFilter(min_hits=1, window=4),
        'cv2': None,
        'run': None,
        'source_label': 'live_test',
        'source_mode': 'backup_video',
        'is_backup_video': True,
        'default_shape': (480, 640, 3),
        'errors': realtime.Latest(),
        'paused_event': threading.Event(),
        'last_capture': realtime.Latest(),
        'title': 'test',
        **aux_ctx,
    }


class TestWave6TrackerSeatAnchor(FixtureCase):
    """WP-W6-1: Opt-in containment dedupe & seat-anchor tracking with 100% legacy default."""

    def test_tracker_default_init_preserves_100pct_legacy_behavior(self):
        trk = tracker.SimpleIoUTracker()
        self.assertIsNone(trk.containment_dedupe_threshold)
        self.assertFalse(trk.seat_anchor_mode)
        self.assertEqual(trk.max_missing, 5)
        a1 = trk.update_tracks([[20, 40, 140, 240], [380, 40, 500, 240]])
        self.assertEqual([x['track_id'] for x in a1], ['P1', 'P2'])
        active = trk.get_active_tracks()
        self.assertEqual([t['track_id'] for t in active], ['P1', 'P2'])
        summ = trk.summary()
        self.assertEqual(summ['nested_deduped_total'], 0)
        self.assertFalse(summ['seat_anchor_mode'])

    def test_tracker_containment_dedupe_kills_nested_person_box_keeps_higher_conf(self):
        trk = tracker.SimpleIoUTracker(containment_dedupe_threshold=0.80)
        outer = [100, 50, 260, 310]
        inner = [125, 90, 225, 250]
        # Outer has higher conf -> inner nested box killed
        objs = [
            {'xyxy': inner, 'class_id': 0, 'class_name': 'person', 'confidence': 0.55},
            {'xyxy': outer, 'class_id': 0, 'class_name': 'person', 'confidence': 0.91},
        ]
        _, tracked_objs = trk.assign_detections([], objs)
        active = trk.get_active_tracks()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]['track_id'], 'P1')
        self.assertEqual(active[0]['xyxy'], [100.0, 50.0, 260.0, 310.0])
        self.assertEqual(trk.summary()['nested_deduped_total'], 1)
        self.assertTrue(all(o['track_id'] == 'P1' for o in tracked_objs))
        # Direct update_tracks with inner higher conf -> inner kept, outer killed
        trk2 = tracker.SimpleIoUTracker(containment_dedupe_threshold=0.80)
        assigned = trk2.update_tracks([
            {'xyxy': outer, 'confidence': 0.42},
            {'xyxy': inner, 'confidence': 0.89},
        ])
        self.assertEqual(len(assigned), 1)
        self.assertEqual(assigned[0]['xyxy'], [125.0, 90.0, 225.0, 250.0])
        self.assertEqual(trk2.summary()['nested_deduped_total'], 1)

    def test_tracker_seat_anchor_min_confirm_hits_rejects_one_frame_ghost(self):
        trk = tracker.SimpleIoUTracker(seat_anchor_mode=True, min_confirm_hits=2)
        # Frame 1: real seat + 1-frame ghost -> both tentative, 0 confirmed
        a1 = trk.update_tracks([[40, 60, 180, 260], [420, 60, 540, 260]])
        self.assertEqual(a1, [])
        self.assertEqual(trk.summary()['tracks_assigned_total'], 0)
        # Frame 2: real seat repeats -> promoted to P1; ghost absent -> never gets ID
        a2 = trk.update_tracks([[44, 62, 184, 262]])
        self.assertEqual([x['track_id'] for x in a2], ['P1'])
        self.assertEqual(trk.summary()['tracks_assigned_total'], 1)
        # Frame 3: ghost absent again -> tentative dropped cleanly
        trk.update_tracks([[45, 62, 185, 262]])
        self.assertEqual(trk.summary()['tentative_tracks'], 0)
        self.assertEqual(trk.summary()['tracks_assigned_total'], 1)

    def test_tracker_seat_anchor_ema_reacquires_after_long_missing_and_shift(self):
        trk = tracker.SimpleIoUTracker(
            iou_threshold=0.25,
            seat_anchor_mode=True,
            min_confirm_hits=2,
            seat_reacquire_ratio=0.45,
            seat_max_missing=30,
        )
        base = [100, 80, 220, 260]
        trk.update_tracks([base])
        a2 = trk.update_tracks([base])
        self.assertEqual([x['track_id'] for x in a2], ['P1'])
        # Student occluded for 20 frames (<= 30)
        for _ in range(20):
            trk.update_tracks([])
        # Student reappears shifted so IoU < 0.25 but center shift / diag <= 0.45
        shifted = [180, 100, 300, 280]
        self.assertLess(tracker.box_iou(base, shifted), 0.25)
        a_back = trk.update_tracks([shifted])
        self.assertEqual([x['track_id'] for x in a_back], ['P1'])
        self.assertEqual(trk.summary()['tracks_assigned_total'], 1)
        self.assertGreaterEqual(trk.summary()['seat_reacquired_total'], 1)

    def test_tracker_wave6_invalid_params_rejected(self):
        bad_cases = (
            {'containment_dedupe_threshold': 0.0},
            {'containment_dedupe_threshold': 1.2},
            {'containment_dedupe_threshold': True},
            {'seat_anchor_mode': 'yes'},
            {'min_confirm_hits': 0},
            {'seat_reacquire_ratio': 0.0},
            {'seat_max_missing': -1},
            {'seat_ema_alpha': 0.0},
        )
        for bad in bad_cases:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tracker.SimpleIoUTracker(**bad)


class TestWave6HudAndZeroPixelChange(FixtureCase):
    """WP-W6-3: Zero pixel change when disabled; Channel-2 E-PROC + CPU-GOV when enabled."""

    def test_hud_zero_pixel_change_when_wave6_disabled(self):
        frame = _make_blank_frame()
        match = {
            'matched': True, 'exact_match': True, 'reason': 'exact_match',
            'age_seconds': 0.01, 'frame_lag': 0, 'elapsed_ms': 42.0,
            'boxes': [([80, 90, 220, 290], 4, 0.88)],
        }
        base = hud.draw_frame_overlay(frame, match, fps=20.0, source_mode='live_webcam')
        explicit_off = hud.draw_frame_overlay(
            frame, match, fps=20.0, source_mode='live_webcam',
            mm_red_status=None, cpu_gov_state=None, proactive_active=False,
        )
        self.assertTrue(np.array_equal(base, explicit_off))
        panel = hud.format_status_panel(match, fps=20.0, source_mode='live_webcam')
        self.assertIsNone(panel['mm_red_line'])
        self.assertIsNone(panel['cpu_gov_badge'])
        self.assertFalse(any('MM-RED' in line or 'CPU-GOV' in line for line in panel['lines']))

    def test_hud_renders_mm_red_progress_green_yellow_and_alert_badge(self):
        frame = _make_blank_frame()
        match = {
            'matched': True, 'exact_match': True, 'reason': 'exact_match',
            'age_seconds': 0.01, 'frame_lag': 0, 'elapsed_ms': 45.0, 'boxes': [],
        }
        base = hud.draw_frame_overlay(frame, match, fps=20.0, source_mode='live_webcam')
        cases = (
            ({'enabled': True, 'active_alert': False, 'top_track_id': 'P1', 'top_label_vi': 'Quay phai', 'top_progress_pct': 32},
             {'mode': 'normal', 'ema_ai_ms': 55.0, 'allow_proactive_crop': True}, 'E-PROC (MM-RED): #P1 Quay phai [32%]', 'CPU-GOV:OK'),
            ({'enabled': True, 'active_alert': False, 'top_track_id': 'P2', 'top_label_vi': 'Quay trai', 'top_progress_pct': 68},
             {'mode': 'shed_proactive', 'ema_ai_ms': 75.0, 'allow_proactive_crop': False}, 'E-PROC (MM-RED): #P2 Quay trai [68%]', 'PROACTIVE:SHED'),
            ({'enabled': True, 'active_alert': True, 'alert_badge_text': mm_red.MM_RED_HUD_BADGE, 'top_track_id': 'P1', 'top_label_vi': 'Quay phai', 'top_progress_pct': 100},
             {'mode': 'throttled', 'ema_ai_ms': 92.0, 'allow_proactive_crop': False}, 'CHU KY LIEC (MM-RED): #P1 Quay phai', 'CPU-GOV:THROT'),
        )
        for mm_st, gov_st, expected_mm, expected_gov in cases:
            panel = hud.format_status_panel(
                match, source_mode='live_webcam',
                mm_red_status=mm_st, cpu_gov_state=gov_st, proactive_active=True,
            )
            self.assertIn(expected_mm, panel['mm_red_line'])
            self.assertIn(expected_gov, panel['cpu_gov_badge'])
            rendered = hud.draw_frame_overlay(
                frame, match, fps=20.0, source_mode='live_webcam',
                mm_red_status=mm_st, cpu_gov_state=gov_st, proactive_active=True,
            )
            self.assertFalse(np.array_equal(base, rendered))
        # Compact small frame must not crash
        tiny = _make_blank_frame(100, 200)
        out_tiny = hud.draw_frame_overlay(
            tiny, match, source_mode='live_webcam',
            mm_red_status=cases[2][0], cpu_gov_state=cases[2][1], proactive_active=True,
        )
        self.assertEqual(out_tiny.shape, tiny.shape)


class TestWave6PresetAndCliForwarding(FixtureCase):
    """WP-W6-4: exam_research preset, CLI validation, 03_user/main.py & CMD launcher."""

    def test_exam_research_preset_settings_and_class_conf_override(self):
        base_cfg = runtime.load_config('realtime')
        eff, name = realtime.apply_realtime_preset(base_cfg, 'exam_research')
        self.assertEqual(name, 'exam_research')
        self.assertEqual(eff['object_every_n_calls'], 3)
        self.assertTrue(eff['evasive_detector_enabled'])
        self.assertAlmostEqual(eff['evasive_p0'], 0.03)
        self.assertAlmostEqual(eff['evasive_threshold_a'], 47424.0)
        self.assertEqual(eff['evasive_g_ref'], 6)
        self.assertTrue(eff['proactive_desk_crop_enabled'])
        self.assertTrue(eff['paper_veto_enabled'])
        self.assertTrue(eff['seat_anchor_enabled'])
        self.assertAlmostEqual(eff['cpu_budget_ms'], 70.0)
        self.assertEqual(eff['class_conf'], {'leftSideMove': 0.35, 'rightSideMove': 0.60})
        self.assertTrue(eff['fast_burst_enabled'])
        self.assertTrue(eff['paper_every_frame'])
        # Default CLI keeps preset class_conf; explicit --class-conf overrides it
        a_default = realtime.build_parser().parse_args(['--camera', '0', '--preset', 'exam_research'])
        aux_def = realtime._validate_cli_alert_and_object_args(a_default, eff)
        self.assertEqual(aux_def['class_conf'], {'leftSideMove': 0.35, 'rightSideMove': 0.60})
        a_over = realtime.build_parser().parse_args([
            '--camera', '0', '--preset', 'exam_research', '--class-conf', 'rightSideMove=0.50,leftSideMove=0.30',
        ])
        aux_over = realtime._validate_cli_alert_and_object_args(a_over, eff)
        self.assertEqual(aux_over['class_conf'], {'rightSideMove': 0.50, 'leftSideMove': 0.30})

    def test_legacy_presets_default_recommended_exam_fast_unchanged(self):
        base_cfg = runtime.load_config('realtime')
        for pname in ('default', 'recommended', 'exam_fast'):
            eff, resolved = realtime.apply_realtime_preset(base_cfg, pname)
            self.assertEqual(resolved, pname)
            args = realtime.build_parser().parse_args(['--camera', '0', '--preset', pname])
            aux = realtime._validate_cli_alert_and_object_args(args, eff)
            w6 = aux['wave6_cfg']
            self.assertFalse(w6['evasive_detector_enabled'])
            self.assertFalse(w6['proactive_desk_crop_enabled'])
            self.assertFalse(w6['paper_veto_enabled'])
            self.assertFalse(w6['seat_anchor_enabled'])
            self.assertIsNone(w6['cpu_budget_ms'])

    def test_cli_wave6_validation_and_user_main_forwarding(self):
        user_main = _load_w6_user_main()
        parsed = user_main.build_parser().parse_args([
            'demo', '--video', 'E:/demo.avi', '--preset', 'exam_research',
            '--evasive-detector', 'on', '--evasive-p0', '0.04', '--evasive-threshold-a', '5000',
            '--evasive-g-ref', '5', '--proactive-desk-crop', 'on', '--paper-veto', 'on',
            '--seat-anchor', 'on', '--cpu-budget-ms', '65',
        ])
        forwarded = user_main._realtime_cli_args(parsed, force_video=True)
        for expected in (
            '--preset', 'exam_research', '--evasive-detector', '--evasive-p0',
            '--evasive-threshold-a', '--evasive-g-ref', '--proactive-desk-crop',
            '--paper-veto', '--seat-anchor', '--cpu-budget-ms',
        ):
            self.assertIn(expected, forwarded)
        rt_parsed = realtime.build_parser().parse_args(forwarded)
        cfg, _ = realtime.apply_realtime_preset(runtime.load_config('realtime'), rt_parsed.preset)
        aux = realtime._validate_cli_alert_and_object_args(rt_parsed, cfg)
        self.assertAlmostEqual(aux['wave6_cfg']['evasive_p0'], 0.04)
        self.assertAlmostEqual(aux['wave6_cfg']['evasive_threshold_a'], 5000.0)
        self.assertEqual(aux['wave6_cfg']['evasive_g_ref'], 5)
        self.assertAlmostEqual(aux['wave6_cfg']['cpu_budget_ms'], 65.0)
        # Invalid Wave 6 CLI values rejected
        for bad_cli in (
            ['--camera', '0', '--evasive-detector', 'on', '--evasive-p0', '0.5'],
            ['--camera', '0', '--evasive-detector', 'on', '--evasive-threshold-a', '1.0'],
            ['--camera', '0', '--evasive-detector', 'on', '--evasive-g-ref', '0'],
            ['--camera', '0', '--cpu-budget-ms', '0'],
        ):
            bad_args = realtime.build_parser().parse_args(bad_cli)
            with self.subTest(bad_cli=bad_cli), self.assertRaises(ValueError):
                realtime._validate_cli_alert_and_object_args(bad_args, runtime.load_config('realtime'))
        # CMD launcher help includes exam_research and stays pure ASCII
        raw_cmd = _LAUNCHER_PATH.read_bytes()
        self.assertTrue(all(b < 128 for b in raw_cmd))
        cmd_text = raw_cmd.decode('ascii')
        self.assertIn('exam_research', cmd_text)
        self.assertNotIn('EnableDelayedExpansion', cmd_text)


class TestWave6OfflineAndLiveIntegration(FixtureCase):
    """WP-W6-2: End-to-end Channel-2 MM-RED, proactive desk crop, Paper-Veto & CPU governor."""

    def test_offline_evasive_periodic_bursts_trigger_channel2_without_channel1(self):
        # 3-frame rightSideMove peeks every 12 frames: Channel-1 needs 4 frames (stays 0), Channel-2 triggers!
        frames = [_make_blank_frame() for _ in range(120)]
        peek_set = set()
        for start in range(2, 115, 12):
            peek_set.update((start, start + 1, start + 2))

        def pred(frame, fid, stamp):
            if fid in peek_set:
                return [([80, 60, 220, 280], 4, 0.85)]
            return [([80, 60, 220, 280], 1, 0.90)]

        res = realtime.run_offline_frames(
            frames, pred, render=False, write_session=False,
            track_persons=True,
            alert_config={'alert_confirm_frames': 4, 'alert_confirm_seconds': 0.0, 'alert_max_gap_frames': 0},
            wave6_config={'evasive_detector_enabled': True, 'evasive_threshold_a': 50.0, 'evasive_g_ref': 6},
        )
        self.assertEqual(res['stats']['alert_confirmation']['confirmed_alerts_total'], 0)
        mm_sum = res['stats']['mm_red']
        self.assertTrue(mm_sum['enabled'])
        self.assertGreaterEqual(mm_sum['alerts_total'], 1)
        self.assertEqual(mm_sum['events'][0]['event_type'], mm_red.MM_RED_EVENT_TYPE)
        self.assertEqual(mm_sum['events'][0]['class_name'], 'rightSideMove')

    def test_offline_evaluated_classes_freezes_cell_phone_on_non_aux_turns(self):
        # object_every_n_calls=3 -> aux runs on 0-based indices 0,3,6,9,12,15,18,21,24...
        # Feed 3 consecutive aux-turn phone hits (indices 0,3,6), then 6 aux-turn clean, then 3 aux-turn hits...
        # If non-aux turns fed fake z_t=0, the 3-of-4 trial would NEVER complete!
        frames = [_make_blank_frame() for _ in range(36)]
        aux_hits = {0, 1, 2, 9, 10, 11}
        aux_call_idx = {'n': 0}

        def pred(frame, fid, stamp):
            return [([80, 60, 220, 280], 1, 0.90)]

        def obj_pred(frame, fid, stamp):
            idx = aux_call_idx['n']
            aux_call_idx['n'] += 1
            out = [{'xyxy': [70, 50, 230, 300], 'class_id': 0, 'class_name': 'person', 'confidence': 0.95}]
            if idx in aux_hits:
                out.append({'xyxy': [120, 220, 165, 260], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.80})
            return out

        res = realtime.run_offline_frames(
            frames, pred, object_predictor=obj_pred, render=False, write_session=False,
            track_persons=True, object_every_n_calls=3,
            wave6_config={'evasive_detector_enabled': True, 'evasive_threshold_a': 50.0, 'evasive_g_ref': 6},
        )
        self.assertEqual(aux_call_idx['n'], 12)
        mm_sum = res['stats']['mm_red']
        self.assertGreaterEqual(mm_sum['renewal_hits_total'], 2)

    def test_offline_channel2_evasive_alert_saves_evidence_pair_and_manifest(self):
        frames = [_make_blank_frame() for _ in range(60)]
        peek_set = set()
        for start in range(2, 55, 11):
            peek_set.update((start, start + 1, start + 2))

        def pred(frame, fid, stamp):
            return [([80, 60, 220, 280], 4, 0.88)] if fid in peek_set else [([80, 60, 220, 280], 1, 0.90)]

        run_dir = self.root / 'w6_evasive_evidence'
        res = realtime.run_offline_frames(
            frames, pred, render=False, write_session=True, run_dir=run_dir,
            track_persons=True,
            alert_config={
                'alert_confirm_frames': 5, 'alert_confirm_seconds': 0.0,
                'alert_max_gap_frames': 0, 'save_alert_evidence': True,
            },
            wave6_config={'evasive_detector_enabled': True, 'evasive_threshold_a': 20.0, 'evasive_g_ref': 6},
        )
        mm_sum = res['stats']['mm_red']
        self.assertGreaterEqual(mm_sum['alerts_total'], 1)
        self.assertGreaterEqual(mm_sum['evidence_pairs_saved'], 1)
        ev0 = mm_sum['events'][0]
        self.assertTrue(Path(ev0['evidence_raw_path']).is_file())
        self.assertTrue(Path(ev0['evidence_hud_path']).is_file())
        manifest_path = Path(res['stats']['alert_confirmation']['evidence_manifest'])
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertTrue(any(r['alert_id'].startswith('EVASIVE-') for r in manifest['records']))

    def test_offline_proactive_desk_crop_hard_locks_class_67_no_book_73(self):
        frames = [_make_blank_frame() for _ in range(6)]
        calls = []

        def pred(frame, fid, stamp):
            return [([80, 60, 220, 280], 1, 0.90)]

        def obj_pred(frame, fid, stamp, imgsz=None, classes=None):
            calls.append({'fid': fid, 'imgsz': imgsz, 'classes': classes})
            if classes is not None:
                # Return both a cell phone (67) and a stray book (73) to verify hard strip of book=73!
                return [
                    {'xyxy': [40, 40, 80, 80], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.82},
                    {'xyxy': [10, 10, 50, 50], 'class_id': 73, 'class_name': 'book', 'confidence': 0.90},
                ]
            return [{'xyxy': [70, 50, 230, 300], 'class_id': 0, 'class_name': 'person', 'confidence': 0.95}]

        res = realtime.run_offline_frames(
            frames, pred, object_predictor=obj_pred, render=False, write_session=False,
            track_persons=True, object_every_n_calls=3,
            wave6_config={'proactive_desk_crop_enabled': True, 'paper_veto_enabled': False},
        )
        pro_calls = [c for c in calls if c['classes'] is not None]
        self.assertGreaterEqual(len(pro_calls), 1)
        for c in pro_calls:
            self.assertEqual(c['classes'], [proactive_desk.PROACTIVE_CELL_PHONE_CLASS_ID])
            self.assertNotIn(73, c['classes'])
            self.assertEqual(c['imgsz'], proactive_desk.DEFAULT_TORSO90_IMGSZ)
        pro_sum = res['stats']['proactive_desk']
        self.assertTrue(pro_sum['enabled'])
        self.assertEqual(pro_sum['proactive_class_ids'], [67])
        self.assertGreaterEqual(pro_sum['crops_scheduled_total'], 1)
        self.assertGreaterEqual(pro_sum['phones_detected_total'], 1)
        self.assertEqual(res['stats']['object_detections_per_class'].get('book', 0), 0)

    def test_offline_proactive_extra_evaluated_pairs_freezes_unscanned_seats(self):
        # 2 seats P1 and P2; on proactive turn scanning only 1 seat, unscanned seat must not receive z_t=0
        det = mm_red.MMRed3of4Detector({'threshold_a': 50.0, 'g_ref': 6})
        # Full aux turn: both P1 and P2 start a 3-of-4 trial for cell phone (hit 1)
        det.update(
            {('P1', 'cell phone'): {'confidence': 0.8}, ('P2', 'cell phone'): {'confidence': 0.8}},
            now=0.0, frame_id=1, evaluated_classes=['rightSideMove', 'cell phone'],
        )
        # Proactive turn scans ONLY P1 (miss for P1); P2 is NOT scanned -> P2 stays at hits=1, elapsed=1
        det.update(
            {}, now=0.1, frame_id=2,
            evaluated_classes=['rightSideMove'],
            extra_evaluated_pairs=[('P1', 'cell phone')],
        )
        # Next two full aux turns: P2 gets hits 2 and 3 -> completes 111 renewal!
        det.update({('P2', 'cell phone'): {'confidence': 0.8}}, now=0.2, frame_id=3, evaluated_classes=['cell phone'])
        det.update({('P2', 'cell phone'): {'confidence': 0.8}}, now=0.3, frame_id=4, evaluated_classes=['cell phone'])
        self.assertEqual(det.summary()['renewal_hits_total'], 1)

    def test_offline_paper_veto_suppresses_white_paper_keeps_dark_phone(self):
        frame = _make_paper_and_phone_frame()
        frames = [frame, frame]

        def pred(fr, fid, stamp):
            return []

        def obj_pred(fr, fid, stamp):
            return [
                {'xyxy': [60, 260, 140, 320], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.35},
                {'xyxy': [420, 260, 500, 320], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.35},
            ]

        res = realtime.run_offline_frames(
            frames, pred, object_predictor=obj_pred, render=False, write_session=False,
            wave6_config={'paper_veto_enabled': True},
        )
        self.assertEqual(res['stats']['proactive_desk']['paper_vetoed_all_paths'], 2)
        self.assertEqual(res['stats']['object_detections_per_class'].get('cell phone', 0), 2)
        self.assertEqual(len(res['frames'][0]['object_boxes']), 1)
        self.assertEqual(res['frames'][0]['object_boxes'][0]['xyxy'][0], 420)

    def test_offline_cpu_governor_sheds_proactive_and_throttles_cadence(self):
        frames = [_make_blank_frame() for _ in range(12)]
        obj_calls = []

        def pred(frame, fid, stamp):
            return (fid, stamp, (480, 640), [([80, 60, 220, 280], 1, 0.90)], 95.0)

        def obj_pred(frame, fid, stamp, imgsz=None, classes=None):
            obj_calls.append({'fid': fid, 'classes': classes})
            return [{'xyxy': [70, 50, 230, 300], 'class_id': 0, 'class_name': 'person', 'confidence': 0.95}]

        res = realtime.run_offline_frames(
            frames, pred, object_predictor=obj_pred, render=False, write_session=False,
            track_persons=True, object_every_n_calls=3,
            wave6_config={'proactive_desk_crop_enabled': True, 'cpu_budget_ms': 70.0},
        )
        gov = res['stats']['cpu_governor']
        self.assertTrue(gov['enabled'])
        self.assertEqual(gov['final_mode'], 'throttled')
        self.assertEqual(gov['effective_every_n'], 4)
        self.assertFalse(gov['allow_proactive_crop'])
        # Because EMA immediately hits 95ms > 70*1.15 on frame 1, zero proactive crops should run after frame 1
        pro_calls = [c for c in obj_calls if c['classes'] is not None]
        self.assertEqual(len(pro_calls), 0)

    def test_offline_session_json_contains_mm_red_proactive_desk_cpu_governor_blocks(self):
        frames = [_make_blank_frame() for _ in range(4)]

        def pred(fr, fid, stamp):
            return [([80, 60, 220, 280], 1, 0.90)]

        # Disabled mode
        res_off = realtime.run_offline_frames(
            frames, pred, render=False, write_session=True, run_dir=self.root / 'w6_off_json',
        )
        data_off = json.loads(res_off['session_path'].read_text(encoding='utf-8'))
        self.assertFalse(data_off['mm_red']['enabled'])
        self.assertFalse(data_off['proactive_desk']['enabled'])
        self.assertFalse(data_off['cpu_governor']['enabled'])
        # Enabled exam_research mode
        cfg_res, _ = realtime.apply_realtime_preset(runtime.load_config('realtime'), 'exam_research')
        res_on = realtime.run_offline_frames(
            frames, pred, cfg=cfg_res, render=False, write_session=True, run_dir=self.root / 'w6_on_json',
        )
        data_on = json.loads(res_on['session_path'].read_text(encoding='utf-8'))
        self.assertTrue(data_on['mm_red']['enabled'])
        self.assertEqual(data_on['mm_red']['algorithm'], 'MM-RED-3of4')
        self.assertTrue(data_on['proactive_desk']['enabled'])
        self.assertEqual(data_on['proactive_desk']['proactive_class_ids'], [67])
        self.assertTrue(data_on['cpu_governor']['enabled'])
        self.assertTrue(data_on['person_tracking']['seat_anchor_mode'])

    def test_live_predict_proactive_desk_crops_hard_locks_class_67_and_imgsz_320(self):
        # Call 0 (scheduled full@640): returns 1 person; Call 1 (non-scheduled): proactive torso90@320 classes=[67]
        obj_model = _W6ScriptedModel([
            [([100, 60, 260, 320], 0, 0.95)],
            [([40, 40, 90, 90], 67, 0.84), ([10, 10, 60, 60], 73, 0.92)],
        ])
        ctx = _make_w6_live_ctx(
            obj_model, every_n=3, track_persons=True,
            wave6_config={'proactive_desk_crop_enabled': True, 'paper_veto_enabled': False},
        )
        frame = _make_blank_frame()
        objs0, lf0, _, _ = realtime._run_aux_object_step_detailed(ctx, frame, 1, 0.0, (480, 640), ai_now=0.0)
        self.assertTrue(lf0)
        self.assertEqual(len(objs0), 1)
        ctx['tracker'].assign_detections([], objs0)
        objs1, lf1, _, meta1 = realtime._run_aux_object_step_detailed(ctx, frame, 2, 0.1, (480, 640), ai_now=0.1)
        self.assertTrue(lf1)
        self.assertTrue(meta1.get('proactive_used'))
        self.assertEqual(len(obj_model.calls), 2)
        pro_kw = obj_model.calls[1]['kwargs']
        self.assertEqual(pro_kw['classes'], [67])
        self.assertEqual(pro_kw['imgsz'], 320)
        self.assertFalse(any(o['class_name'] == 'book' for o in objs1))
        self.assertTrue(any(o['class_name'] == 'cell phone' for o in objs1))

    def test_live_disconnect_and_pause_lifecycle_hooks_wave6(self):
        obj_model = _W6ScriptedModel([])
        ctx = _make_w6_live_ctx(
            obj_model, track_persons=True,
            wave6_config={'evasive_detector_enabled': True, 'proactive_desk_crop_enabled': True},
        )
        ctx['cv2'] = SimpleNamespace(imshow=lambda *a, **k: None)
        ctx['mm_red'].update({('P1', 'rightSideMove'): {'confidence': 0.8}}, now=10.0, frame_id=1)
        ctx['proactive_scheduler'].select_seats(
            [{'track_id': 'P1', 'xyxy': [80, 60, 220, 280]}], now=10.0, frame_shape=(480, 640),
        )
        # Pause & resume shifts MM-RED timestamps without error
        ui = {
            'disconnected': False, 'frozen_frame': _make_blank_frame(), 'frozen_frame_id': 1,
            'last_rendered': None, 'last_render_key': None, 'paused_at': None,
            'snapshot_notice': None, 'snapshot_notice_until': 0.0,
        }
        realtime._handle_ui_key(ctx, ui, ord(' '))
        self.assertTrue(ctx['paused_event'].is_set())
        ui['paused_at'] -= 2.5
        realtime._handle_ui_key(ctx, ui, ord(' '))
        self.assertFalse(ctx['paused_event'].is_set())
        # Disconnect clears active MM-RED slots and resets scheduler timestamps
        realtime._render_disconnected_step(ctx, ui)
        self.assertEqual(ctx['mm_red'].summary()['tracked_pairs_total'], 0)
        self.assertEqual(ctx['proactive_scheduler']._last_scan_ts, {})

    def test_live_run_inference_frame_step_wires_channel2_and_cpu_governor(self):
        beh_model = _W6ScriptedModel(
            [[([90, 60, 230, 290], 4, 0.85)] for _ in range(4)],
            names=list(runtime.NAMES),
        )
        obj_model = _W6ScriptedModel([[([80, 50, 240, 300], 0, 0.95)]])
        ctx = _make_w6_live_ctx(
            obj_model, beh_model=beh_model, every_n=3, track_persons=True,
            wave6_config={
                'evasive_detector_enabled': True,
                'proactive_desk_crop_enabled': True,
                'seat_anchor_enabled': True,
                'cpu_budget_ms': 70.0,
            },
        )
        preds = realtime.Latest()
        frame = _make_blank_frame()
        for idx in range(4):
            realtime._run_inference_frame_step(ctx, preds, ctx['stats'], idx + 1, idx * 0.1, (480, 640), frame)
        self.assertEqual(ctx['mm_red'].summary()['frames_updated_total'], 4)
        self.assertEqual(ctx['cpu_governor'].summary()['updates_total'], 4)
        self.assertGreaterEqual(ctx['proactive_scheduler'].summary()['turns_total'], 1)

    def test_wave6_import_safe_and_ponytail_code_quality_gate(self):
        code = (
            "import sys\n"
            "for p in (r'E:\\Mo_Hinh_Train\\03_user', r'E:\\Mo_Hinh_Train\\01_code'):\n"
            "    if p not in sys.path: sys.path.insert(0, p)\n"
            "import camera.mm_red, camera.proactive_desk, camera.tracker, camera.hud, camera.realtime\n"
            "heavy = [m for m in ('torch', 'ultralytics', 'cv2', 'numpy') if m in sys.modules]\n"
            "print('HEAVY=' + ','.join(heavy))\n"
        )
        proc = subprocess.run(
            [sys.executable, '-B', '-c', code],
            capture_output=True, text=True, timeout=20, check=True,
        )
        self.assertIn('HEAVY=\n', proc.stdout.replace('\r\n', '\n'))
        wave6_files = (
            _WORKSPACE_ROOT / '03_user' / 'camera' / 'tracker.py',
            _WORKSPACE_ROOT / '03_user' / 'camera' / 'hud.py',
            _WORKSPACE_ROOT / '03_user' / 'camera' / 'realtime.py',
            _WORKSPACE_ROOT / '03_user' / 'main.py',
            Path(__file__).resolve(),
        )
        for path in wave6_files:
            src = path.read_text(encoding='utf-8')
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    length = node.end_lineno - node.lineno + 1
                    self.assertLessEqual(length, 65, f'{path.name}:{node.name} is {length}L > 65L')
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
                    self.fail(f'E731 lambda assignment in {path.name}:{node.lineno}')
            semis = sum(
                1 for tok in tokenize.generate_tokens(io.StringIO(src).readline)
                if tok.type == tokenize.OP and tok.string == ';'
            )
            self.assertEqual(semis, 0, f'Semicolon found in {path.name}')


if __name__ == '__main__':
    unittest.main()
