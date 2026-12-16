"""Wave 5 integration tests for WP-FAST-1..5:
asymmetric object/paper confirm thresholds, lookup vs paper FSM separation,
decoupled --paper-every-frame, DeskMotionTrigger + BurstVerifyController (320 crop +
0.18 spatial hysteresis + 1-miss full@640 fallback + 0.01s burst rest),
PeakEvidenceBuffer (peak_precapture vs confirm_frame), TransientSuspectLogger,
'exam_fast' preset, CLI/launcher forwarding, and real run_offline_frames short-window tests.
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import tokenize
from types import SimpleNamespace
import unittest

from tests.support import FixtureCase
from core import runtime
from camera import alerts, fast_burst, hud, paper_monitor, realtime

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_LAUNCHER_PATH = _WORKSPACE_ROOT / 'MO_DEMO_CAMERA_AI.cmd'
_USER_MAIN_PATH = _WORKSPACE_ROOT / '03_user' / 'main.py'


def _load_w5_user_main(name='_user_main_w5_test'):
    spec = importlib.util.spec_from_file_location(name, _USER_MAIN_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _W5FakeBox:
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


class _W5FakeResult:
    def __init__(self, boxes):
        self.boxes = [_W5FakeBox(*b) for b in boxes]


class _W5ScriptedObjModel:
    """Scripted YOLO object model returning per-call full or crop boxes and logging kwargs."""

    def __init__(self, scripted_calls):
        self._script = list(scripted_calls)
        self.calls = []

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
            return [_W5FakeResult(boxes) for _ in source]
        return [_W5FakeResult(boxes)]


def _make_w5_live_ctx(obj_model, *, cfg=None, alert_config=None, every_n=3, paper_on=False, fast_config=None, track_persons=False):
    base_cfg = {
        'width': 640, 'height': 480, 'ai_rest_seconds': 0.25,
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
        paper_detector_enabled=paper_on,
        object_imgsz=640,
        options=beh_opts,
        track_persons=track_persons,
        fast_config=fast_config,
    )
    return {
        'cfg': base_cfg,
        'options': beh_opts,
        'stats': realtime._new_match_stats(None, 2.0),
        'stats_lock': threading.Lock(),
        'cv2': None,
        'is_backup_video': True,
        'source_mode': 'backup_video',
        'source_label': 'E:/demo.avi',
        'weights_path': 'E:/model.pt',
        'capture_factory': None,
        'temporal_filter': realtime.TemporalBehaviorFilter(1, 4),
        **aux_ctx,
    }


def _make_desk_with_crib_frame(np_mod, cv2_mod, *, with_crib=True, with_shirt=False):
    frame = np_mod.full((480, 640, 3), (45, 52, 62), dtype=np_mod.uint8)
    if with_shirt:
        cv2_mod.rectangle(frame, (220, 60), (420, 240), (242, 242, 242), -1)
    cv2_mod.rectangle(frame, (150, 300), (370, 445), (245, 245, 245), -1)
    if with_crib:
        cv2_mod.rectangle(frame, (430, 340), (505, 400), (245, 245, 245), -1)
    return frame


class TestWave5Integration(FixtureCase):

    def test_wp_fast1_object_confirm_applies_only_to_objects_and_paper_not_behavior(self):
        engine = alerts.AlertConfirmationEngine(
            alert_config={
                'alert_confirm_frames': 3,
                'alert_confirm_seconds': 1.0,
                'object_confirm_frames': 2,
                'object_confirm_seconds': 0.25,
                'alert_max_gap_frames': 1,
            },
            alertable_classes=alerts.DEFAULT_ALERTABLE_CLASSES + alerts.AUX_ALERTABLE_CLASSES,
        )
        phone = [{'xyxy': [100, 220, 160, 290], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.78}]
        crib = [{'xyxy': [420, 330, 490, 390], 'class_id': 901, 'class_name': 'small_paper_suspect', 'confidence': 0.85}]
        beh = [([50, 40, 200, 260], 0, 0.88)]

        n1, s1 = engine.evaluate_frame(beh, now=1.0, object_boxes=phone, frame_id=1)
        self.assertEqual(n1, [])
        self.assertEqual(s1['level'], alerts.ALERT_LEVEL_SUSPECT)
        # Primary is backwardMove (conf 0.88 > 0.78) -> behavior target stays 3
        self.assertEqual(s1['primary_class'], 'backwardMove')
        self.assertEqual(s1['confirm_frames_target'], 3)

        # Frame 2 at +0.30s: cell phone confirms at 2 frames / >= 0.25s, while backwardMove remains SUSPECT!
        n2, s2 = engine.evaluate_frame(beh, now=1.3, object_boxes=phone + crib, frame_id=2)
        self.assertEqual([r['class_name'] for r in n2], ['cell phone'])
        self.assertIn('backwardMove', s2['suspect_classes'])
        self.assertIn('small_paper_suspect', s2['suspect_classes'])

        # Frame 3 at +0.60s: small_paper_suspect confirms at 2f / 0.30s, backwardMove STILL SUSPECT (0.60s < 1.0s)!
        n3, s3 = engine.evaluate_frame(beh, now=1.6, object_boxes=crib, frame_id=3)
        self.assertEqual([r['class_name'] for r in n3], ['small_paper_suspect'])
        self.assertIn('backwardMove', s3['suspect_classes'])

        # Frame 4 at +1.05s: backwardMove finally confirms at >=3f / >=1.0s
        n4, _ = engine.evaluate_frame(beh, now=2.05, object_boxes=[], frame_id=4)
        self.assertEqual([r['class_name'] for r in n4], ['backwardMove'])

        # Verify HUD badge shows (1/2) when primary SUSPECT is an object class
        obj_only_eng = alerts.AlertConfirmationEngine(
            alert_config={'alert_confirm_frames': 3, 'object_confirm_frames': 2, 'object_confirm_seconds': 0.25},
            alertable_classes=alerts.DEFAULT_ALERTABLE_CLASSES + alerts.AUX_ALERTABLE_CLASSES,
        )
        _, obj_snap = obj_only_eng.evaluate_frame([], now=1.0, object_boxes=phone, frame_id=1)
        self.assertEqual(obj_snap['confirm_frames_target'], 2)
        _, badge = hud._format_alert_badge_text(obj_snap)
        self.assertIn('(1/2)', badge)

    def test_wp_fast1_lookup_vs_paper_evaluated_fsm_separation_per_class_and_per_person(self):
        for per_person in (False, True):
            with self.subTest(per_person=per_person):
                engine = alerts.AlertConfirmationEngine(
                    alert_config={
                        'alert_confirm_frames': 3,
                        'alert_confirm_seconds': 1.0,
                        'object_confirm_frames': 2,
                        'object_confirm_seconds': 0.25,
                        'alert_max_gap_frames': 0,  # strict: ANY false miss would immediately drop SUSPECT!
                    },
                    alertable_classes=alerts.DEFAULT_ALERTABLE_CLASSES + alerts.AUX_ALERTABLE_CLASSES,
                    per_person_tracking=per_person,
                )
                phone = [{'xyxy': [80, 220, 140, 290], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.76, 'track_id': 'P1'}]
                crib = [{'xyxy': [410, 320, 490, 390], 'class_id': 901, 'class_name': 'small_paper_suspect', 'confidence': 0.84, 'track_id': 'P1'}]

                # Frame 1: YOLO + paper evaluated -> cell phone enters SUSPECT (hits=1)
                n1, s1 = engine.evaluate_frame([], now=1.0, object_boxes=phone, object_evaluated=True, paper_evaluated=True, frame_id=1)
                self.assertEqual(n1, [])
                self.assertIn('cell phone', s1['suspect_classes'])

                # Frames 2 & 3: decoupled paper-only runs (object_evaluated=False, paper_evaluated=True)
                # MUST NOT count as misses for cell phone, while small_paper_suspect advances and confirms!
                n2, s2 = engine.evaluate_frame([], now=1.15, object_boxes=crib, object_evaluated=False, paper_evaluated=True, frame_id=2)
                self.assertEqual(n2, [])
                self.assertIn('cell phone', s2['suspect_classes'])
                self.assertIn('small_paper_suspect', s2['suspect_classes'])

                n3, s3 = engine.evaluate_frame([], now=1.45, object_boxes=crib, object_evaluated=False, paper_evaluated=True, frame_id=3)
                self.assertEqual([r['class_name'] for r in n3], ['small_paper_suspect'])
                self.assertIn('cell phone', s3['suspect_classes'])

                # Frame 4: YOLO returns -> cell phone hits 2nd time and confirms!
                n4, _ = engine.evaluate_frame([], now=1.60, object_boxes=phone, object_evaluated=True, paper_evaluated=False, frame_id=4)
                self.assertEqual([r['class_name'] for r in n4], ['cell phone'])

    def test_wp_fast1_dropped_suspect_callback_and_consume_only_on_suspect_reset(self):
        callback_events = []
        engine = alerts.AlertConfirmationEngine(
            alert_config={
                'alert_confirm_frames': 2,
                'alert_confirm_seconds': 0.2,
                'alert_max_gap_frames': 0,
                'alert_release_frames': 1,
            },
            alertable_classes=alerts.DEFAULT_ALERTABLE_CLASSES + alerts.AUX_ALERTABLE_CLASSES,
            on_suspect_dropped=callback_events.append,
        )
        phone = [{'xyxy': [100, 200, 160, 270], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.81}]
        engine.evaluate_frame([], now=1.0, object_boxes=phone, frame_id=11)
        engine.evaluate_frame([], now=1.2, object_boxes=[], frame_id=12)

        self.assertEqual(len(callback_events), 1)
        self.assertEqual(callback_events[0]['class_name'], 'cell phone')
        self.assertEqual(callback_events[0]['peak_frame_id'], 11)
        self.assertAlmostEqual(callback_events[0]['peak_confidence'], 0.81, places=4)
        consumed = engine.consume_dropped_suspects()
        self.assertEqual(len(consumed), 1)
        self.assertEqual(engine.consume_dropped_suspects(), [])

        # Confirm then release -> CONFIRMED_ALERT -> NORMAL MUST NOT emit a dropped suspect!
        engine.evaluate_frame([], now=2.0, object_boxes=phone, frame_id=20)
        n_conf, _ = engine.evaluate_frame([], now=2.3, object_boxes=phone, frame_id=21)
        self.assertEqual(len(n_conf), 1)
        engine.evaluate_frame([], now=2.6, object_boxes=[], frame_id=22)
        self.assertEqual(len(callback_events), 1)
        self.assertEqual(engine.consume_dropped_suspects(), [])

    def test_wp_fast1_validation_rejects_invalid_object_confirm_and_paper_evaluated(self):
        for bad_cfg in (
            {'object_confirm_frames': 0},
            {'object_confirm_frames': True},
            {'object_confirm_frames': 1.5},
            {'object_confirm_seconds': -0.1},
            {'object_confirm_seconds': False},
            {'object_confirm_seconds': float('nan')},
            {'object_confirm_seconds': float('inf')},
        ):
            with self.subTest(bad_cfg=bad_cfg), self.assertRaises(ValueError):
                alerts.validate_alert_config(bad_cfg)

        with self.assertRaises(ValueError):
            alerts.AlertConfirmationEngine(on_suspect_dropped='not-callable')

        eng = alerts.AlertConfirmationEngine()
        for bad_pe in (1, 'true', 0):
            with self.subTest(bad_pe=bad_pe), self.assertRaises(ValueError):
                eng.evaluate_frame([], now=1.0, paper_evaluated=bad_pe)
        with self.assertRaises(ValueError):
            eng.evaluate_frame([], now=1.0, frame_id=True)
        with self.assertRaises(ValueError):
            alerts.save_alert_evidence_pair(
                None, self.root, None, None, {'alert_id': 'a1', 'class_name': 'cell phone', 'label_vi': 'Dien thoai'},
                frame_id=1, source='s', source_mode='offline_frames', evidence_frame_source='invalid_src',
            )

    def test_wp_fast2_paper_every_frame_runs_on_non_yolo_turns_with_cached_persons_and_beh(self):
        import cv2
        import numpy as np

        obj_model = _W5ScriptedObjModel([
            [([160, 20, 480, 300], 0, 0.92), ([80, 280, 130, 340], 67, 0.77)],
        ])
        ctx = _make_w5_live_ctx(
            obj_model, every_n=3, paper_on=True,
            fast_config={'paper_every_frame': True, 'fast_burst_enabled': False, 'desk_motion_trigger_enabled': False},
        )
        frame = _make_desk_with_crib_frame(np, cv2, with_crib=True, with_shirt=True)
        beh_boxes = [([170, 30, 470, 290], 1, 0.90)]

        # Call 1 (scheduled YOLO + paper): both lookup & paper fresh
        o1, lf1, pf1, _ = realtime._run_aux_object_step_detailed(ctx, frame, 1, 1.0, (480, 640), seed_boxes=beh_boxes)
        self.assertTrue(lf1)
        self.assertTrue(pf1)
        self.assertIn('small_paper_suspect', {d['class_name'] for d in o1})

        # Calls 2 & 3 (non-YOLO): YOLO skipped, paper runs every turn, white shirt masked, cached phone NOT double-counted
        for fid, ts in ((2, 1.2), (3, 1.4)):
            objs, lf, pf, _ = realtime._run_aux_object_step_detailed(ctx, frame, fid, ts, (480, 640), seed_boxes=beh_boxes)
            self.assertFalse(lf)
            self.assertTrue(pf)
            names = [d['class_name'] for d in objs]
            self.assertIn('exam_paper', names)
            self.assertIn('small_paper_suspect', names)
            self.assertIn('cell phone', names)  # cached display preserved

        self.assertEqual(len(obj_model.calls), 1)
        self.assertEqual(ctx['object_ai_calls'], 1)
        self.assertEqual(ctx['paper_ai_calls'], 3)
        self.assertEqual(ctx['stats']['object_detections_per_class'].get('cell phone'), 1)
        self.assertEqual(ctx['stats']['paper_detections_per_class'][paper_monitor.SMALL_PAPER_CLASS], 3)

    def test_wp_fast2_run_aux_object_step_keeps_2tuple_backward_compat(self):
        import numpy as np

        obj_model = _W5ScriptedObjModel([[([20, 40, 120, 180], 67, 0.82)]])
        ctx = _make_w5_live_ctx(obj_model, every_n=3, paper_on=False)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = realtime._run_aux_object_step(ctx, frame, 1, 1.0, (480, 640))
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 2)
        objs, fresh = out
        self.assertTrue(fresh)
        self.assertEqual(len(objs), 1)

    def test_wp_fast3_burst_verify_320_crop_and_spatial_hysteresis_018_confirms_phone(self):
        import numpy as np

        # Call 1 (full@640): strong phone at [240, 260, 300, 340], conf=0.72 -> enters SUSPECT & arms burst
        # Call 2 (burst 320 crop centered around phone): local box near crop center with blurred conf=0.20 (< 0.25, >= 0.18!)
        obj_model = _W5ScriptedObjModel([
            [([140, 20, 420, 340], 0, 0.91), ([240, 260, 300, 340], 67, 0.72)],
            [([82, 72, 142, 152], 67, 0.20)],  # inside 224x224 crop -> maps right onto [240, 260, 300, 340]
        ])
        ctx = _make_w5_live_ctx(
            obj_model,
            alert_config={'alert_confirm_frames': 3, 'alert_confirm_seconds': 1.0, 'object_confirm_frames': 2, 'object_confirm_seconds': 0.25},
            every_n=3, paper_on=False,
            fast_config={'paper_every_frame': False, 'fast_burst_enabled': True, 'desk_motion_trigger_enabled': False},
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Turn 1 (t=1.0): full@640 -> SUSPECT -> arms burst
        objs1, lf1, pf1, meta1 = realtime._run_aux_object_step_detailed(ctx, frame, 1, 1.0, (480, 640), ai_now=1.0)
        n1, s1 = ctx['alert_engine'].evaluate_frame([], now=1.0, object_boxes=objs1, object_evaluated=lf1, paper_evaluated=pf1, frame_id=1)
        realtime._update_burst_post_eval(ctx['burst_ctrl'], s1, objs1, lookup_is_fresh=lf1, burst_was_active=meta1['burst_used'], now=1.0)
        self.assertEqual(n1, [])
        self.assertTrue(ctx['burst_ctrl'].is_active(1.05))
        self.assertEqual(obj_model.calls[0]['kwargs']['imgsz'], 640)

        # Turn 2 (t=1.30, non-scheduled call_idx=1!): burst runs 320 crop + spatial hysteresis keeps conf=0.20 -> CONFIRMED!
        objs2, lf2, pf2, meta2 = realtime._run_aux_object_step_detailed(ctx, frame, 2, 1.30, (480, 640), ai_now=1.30)
        n2, s2 = ctx['alert_engine'].evaluate_frame([], now=1.30, object_boxes=objs2, object_evaluated=lf2, paper_evaluated=pf2, frame_id=2)
        realtime._update_burst_post_eval(ctx['burst_ctrl'], s2, objs2, lookup_is_fresh=lf2, burst_was_active=meta2['burst_used'], now=1.30)
        self.assertTrue(meta2['burst_used'])
        self.assertEqual(obj_model.calls[1]['kwargs']['imgsz'], fast_burst.DEFAULT_BURST_IMGSZ)
        self.assertTrue(obj_model.calls[1]['is_batch'])
        self.assertAlmostEqual(obj_model.calls[1]['kwargs']['conf'], fast_burst.DEFAULT_HYSTERESIS_KEEP_CONF, places=4)
        self.assertEqual([r['class_name'] for r in n2], ['cell phone'])
        self.assertFalse(ctx['burst_ctrl'].is_active(1.35))
        self.assertEqual(ctx['burst_crop_calls'], 1)
        self.assertEqual(ctx['burst_full_fallback_calls'], 0)

    def test_wp_fast3_burst_one_miss_falls_back_to_full_640_and_confirms(self):
        import numpy as np

        # Call 1: full@640 phone hit -> arm burst
        # Call 2: burst 320 crop returns [] (miss -> gap=1 tolerated, latches fallback_full_frame=True)
        # Call 3: automatic fallback full@640 finds moved phone -> CONFIRMED!
        obj_model = _W5ScriptedObjModel([
            [([240, 260, 300, 340], 67, 0.78)],
            [],
            [([420, 270, 480, 350], 67, 0.65)],
        ])
        ctx = _make_w5_live_ctx(
            obj_model,
            alert_config={'object_confirm_frames': 2, 'object_confirm_seconds': 0.25, 'alert_max_gap_frames': 1},
            every_n=5, paper_on=False,
            fast_config={'fast_burst_enabled': True, 'paper_every_frame': False, 'desk_motion_trigger_enabled': False},
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        confirmed = []
        for fid, ts in ((1, 1.0), (2, 1.15), (3, 1.35)):
            objs, lf, pf, meta = realtime._run_aux_object_step_detailed(ctx, frame, fid, ts, (480, 640), ai_now=ts)
            newly, snap = ctx['alert_engine'].evaluate_frame([], now=ts, object_boxes=objs, object_evaluated=lf, paper_evaluated=pf, frame_id=fid)
            realtime._update_burst_post_eval(ctx['burst_ctrl'], snap, objs, lookup_is_fresh=lf, burst_was_active=meta['burst_used'], now=ts)
            confirmed.extend(newly)

        self.assertEqual([c['class_name'] for c in confirmed], ['cell phone'])
        self.assertEqual([c['kwargs']['imgsz'] for c in obj_model.calls], [640, 320, 640])
        self.assertEqual(ctx['burst_crop_calls'], 1)
        self.assertEqual(ctx['burst_full_fallback_calls'], 1)
        self.assertEqual(ctx['burst_ctrl'].burst_summary()['fallbacks_to_full_total'], 1)

    def test_wp_fast3_person_boxes_never_poison_burst_seeds_or_mask_crop_miss(self):
        import numpy as np

        # Multi-person exam scene: 3 high-conf persons (0.95) + 1 lower-conf cell phone (0.40).
        # Turn 1 (full@640): detects 3 persons + phone -> arms burst ONLY with phone seed.
        # Turn 2 (burst 320 crop): phone still in SUSPECT (elapsed 0.10s < 0.25s), cached persons re-attached ->
        #         seeds MUST still contain ONLY cell phone (never person!).
        # Turn 3 (burst 320 crop): crop misses phone while cached persons remain attached ->
        #         MUST latch fallback_full_frame=True (person boxes MUST NOT mask the miss!).
        # Turn 4 (fallback full@640): detects moved phone -> CONFIRMED!
        persons = [
            ([20, 20, 180, 340], 0, 0.95),
            ([200, 20, 380, 340], 0, 0.94),
            ([400, 20, 600, 340], 0, 0.93),
        ]
        obj_model = _W5ScriptedObjModel([
            persons + [([260, 270, 310, 330], 67, 0.40)],
            [([87, 82, 137, 142], 67, 0.35)],  # burst hit #1 (elapsed 0.10s < 0.25s -> stays SUSPECT)
            [],                                 # burst crop miss while 3 cached persons are re-attached!
            persons + [([470, 280, 520, 340], 67, 0.55)],  # fallback full@640 confirms moved phone
        ])
        ctx = _make_w5_live_ctx(
            obj_model,
            alert_config={'object_confirm_frames': 2, 'object_confirm_seconds': 0.25, 'alert_max_gap_frames': 1},
            every_n=5, paper_on=False,
            fast_config={'fast_burst_enabled': True, 'paper_every_frame': False, 'desk_motion_trigger_enabled': False},
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Turn 1 (t=1.00): arm burst
        o1, lf1, pf1, m1 = realtime._run_aux_object_step_detailed(ctx, frame, 1, 1.00, (480, 640), ai_now=1.00)
        n1, s1 = ctx['alert_engine'].evaluate_frame([], now=1.00, object_boxes=o1, object_evaluated=lf1, paper_evaluated=pf1, frame_id=1)
        realtime._update_burst_post_eval(ctx['burst_ctrl'], s1, o1, lookup_is_fresh=lf1, burst_was_active=m1['burst_used'], now=1.00)
        self.assertEqual(n1, [])
        self.assertEqual([sd.get('class_name') for sd in ctx['burst_ctrl'].get_seeds(1.01)], ['cell phone'])

        # Turn 2 (t=1.10): burst hit keeps SUSPECT open (< 0.25s); seeds MUST NOT contain person!
        o2, lf2, pf2, m2 = realtime._run_aux_object_step_detailed(ctx, frame, 2, 1.10, (480, 640), ai_now=1.10)
        self.assertTrue(any(d['class_name'] == 'person' for d in o2))
        n2, s2 = ctx['alert_engine'].evaluate_frame([], now=1.10, object_boxes=o2, object_evaluated=lf2, paper_evaluated=pf2, frame_id=2)
        realtime._update_burst_post_eval(ctx['burst_ctrl'], s2, o2, lookup_is_fresh=lf2, burst_was_active=m2['burst_used'], now=1.10)
        self.assertEqual(n2, [])
        self.assertEqual([sd.get('class_name') for sd in ctx['burst_ctrl'].get_seeds(1.11)], ['cell phone'])

        # Turn 3 (t=1.20): burst crop misses phone while cached persons are still in o3 -> MUST latch fallback_full_frame!
        o3, lf3, pf3, m3 = realtime._run_aux_object_step_detailed(ctx, frame, 3, 1.20, (480, 640), ai_now=1.20)
        self.assertTrue(any(d['class_name'] == 'person' for d in o3))
        n3, s3 = ctx['alert_engine'].evaluate_frame([], now=1.20, object_boxes=o3, object_evaluated=lf3, paper_evaluated=pf3, frame_id=3)
        realtime._update_burst_post_eval(ctx['burst_ctrl'], s3, o3, lookup_is_fresh=lf3, burst_was_active=m3['burst_used'], now=1.20)
        self.assertEqual(n3, [])
        self.assertTrue(ctx['burst_ctrl'].is_active(1.25))
        self.assertFalse(ctx['burst_ctrl'].should_use_burst_crop(1.25))
        self.assertTrue(ctx['burst_ctrl'].burst_summary()['fallback_full_frame'])

        # Turn 4 (t=1.35): automatic full@640 fallback recovers moved phone -> CONFIRMED!
        o4, lf4, pf4, m4 = realtime._run_aux_object_step_detailed(ctx, frame, 4, 1.35, (480, 640), ai_now=1.35)
        n4, s4 = ctx['alert_engine'].evaluate_frame([], now=1.35, object_boxes=o4, object_evaluated=lf4, paper_evaluated=pf4, frame_id=4)
        realtime._update_burst_post_eval(ctx['burst_ctrl'], s4, o4, lookup_is_fresh=lf4, burst_was_active=m4['burst_used'], now=1.35)
        self.assertEqual([r['class_name'] for r in n4], ['cell phone'])
        self.assertEqual([c['kwargs']['imgsz'] for c in obj_model.calls], [640, 320, 320, 640])
        self.assertEqual(ctx['burst_full_fallback_calls'], 1)

    def test_wp_fast3_burst_dynamic_ai_rest_shrinks_to_001_and_restores_on_disarm(self):
        ctx = _make_w5_live_ctx(
            None, cfg={'ai_rest_seconds': 0.25},
            fast_config={'fast_burst_enabled': True, 'paper_every_frame': False, 'desk_motion_trigger_enabled': False},
        )
        self.assertAlmostEqual(realtime._compute_ai_rest_seconds(ctx, 1.0), 0.25)
        ctx['burst_ctrl'].arm(1.0, [{'xyxy': [100, 100, 160, 180], 'class_name': 'cell phone', 'confidence': 0.7}])
        self.assertAlmostEqual(realtime._compute_ai_rest_seconds(ctx, 1.2), 0.01)
        ctx['burst_ctrl'].disarm()
        self.assertAlmostEqual(realtime._compute_ai_rest_seconds(ctx, 1.3), 0.25)

    def test_wp_fast3_desk_motion_trigger_wakes_full640_on_non_scheduled_turn(self):
        import numpy as np

        obj_model = _W5ScriptedObjModel([[], [([180, 260, 250, 340], 67, 0.74)]])
        ctx = _make_w5_live_ctx(
            obj_model, every_n=5, paper_on=False,
            fast_config={'desk_motion_trigger_enabled': True, 'fast_burst_enabled': False, 'paper_every_frame': False},
        )
        static_frame = np.full((480, 640, 3), 50, dtype=np.uint8)
        moved_frame = static_frame.copy()
        moved_frame[260:420, 180:460] = 230  # strong desk-zone change

        # Call 1 (scheduled call_idx=0): runs YOLO full@640 and initializes motion baseline
        _, lf1, _, _ = realtime._run_aux_object_step_detailed(ctx, static_frame, 1, 1.0, (480, 640), ai_now=1.0)
        self.assertTrue(lf1)
        # Call 2 (static desk, non-scheduled): skips YOLO
        _, lf2, _, _ = realtime._run_aux_object_step_detailed(ctx, static_frame, 2, 1.1, (480, 640), ai_now=1.1)
        self.assertFalse(lf2)
        # Call 3 (desk motion spike, non-scheduled): immediately wakes full@640 YOLO!
        objs3, lf3, _, meta3 = realtime._run_aux_object_step_detailed(ctx, moved_frame, 3, 1.2, (480, 640), ai_now=1.2)
        self.assertTrue(lf3)
        self.assertTrue(meta3['motion_wake'])
        self.assertEqual(ctx['motion_triggered_object_calls'], 1)
        self.assertEqual([c['kwargs']['imgsz'] for c in obj_model.calls], [640, 640])
        self.assertEqual([d['class_name'] for d in objs3], ['cell phone'])

    def test_wp_fast3_disconnect_resets_burst_motion_and_peak_buffer_preserving_transient_log(self):
        import numpy as np

        ctx = _make_w5_live_ctx(
            None,
            alert_config={'save_alert_evidence': True},
            fast_config={'fast_burst_enabled': True, 'desk_motion_trigger_enabled': True, 'paper_every_frame': True},
        )
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        ctx['desk_motion'].check(frame, 1.0)
        ctx['burst_ctrl'].arm(1.0, [{'xyxy': [50, 60, 120, 140], 'class_name': 'cell phone', 'confidence': 0.8}])
        ctx['peak_buffer'].record_peak(
            'cell phone', conf=0.8, raw_frame=frame, frame_id=1,
            safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=10.0, now=1.0,
        )
        ctx['transient_logger'].record(
            class_name='cell phone', peak_conf=0.77, frame_id=1, bbox_xyxy=[50, 60, 120, 140],
            started_at_utc='2026-12-06T16:00:00Z', duration_seconds=0.1,
        )

        realtime._clear_aux_object_state(ctx)
        self.assertFalse(ctx['burst_ctrl'].is_active(1.1))
        self.assertEqual(ctx['peak_buffer'].buffer_summary()['current_entries'], 0)
        self.assertEqual(ctx['last_lookup_boxes'], [])
        self.assertEqual(ctx['transient_logger'].transient_summary()['total_recorded'], 1)

    def test_wp_fast4_peak_evidence_buffer_saves_sharpest_precapture_frame_and_manifest_tag(self):
        import cv2
        import numpy as np

        # Frame 1 (bright blue 200) has sharp conf=0.88; Frame 2 (dark red 30) confirms with blurred conf=0.22
        f1 = np.full((240, 320, 3), (200, 40, 30), dtype=np.uint8)
        f2 = np.full((240, 320, 3), (30, 40, 200), dtype=np.uint8)
        frames = [(1, 0.0, f1), (2, 0.35, f2)]

        def obj_pred(frm, fid, stamp, imgsz=None, conf=None):
            if fid == 1:
                return [{'xyxy': [80, 100, 150, 180], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.88}]
            return [{'xyxy': [82, 102, 152, 182], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.22}]

        ev_dir = self.root / 'w5_peak_ev'
        res = realtime.run_offline_frames(
            frames,
            predictor=lambda frm, fid, stamp: [],
            object_predictor=obj_pred,
            run_dir=ev_dir,
            write_session=True,
            render=False,
            object_every_n_calls=1,
            fast_burst_enabled=True,
            alert_config={'object_confirm_frames': 2, 'object_confirm_seconds': 0.25, 'save_alert_evidence': True},
        )
        saved = json.loads(res['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(len(saved['confirmed_alerts']), 1)
        alert_rec = saved['confirmed_alerts'][0]
        self.assertEqual(alert_rec['evidence_frame_source'], 'peak_precapture')
        manifest = json.loads(Path(saved['alert_confirmation']['evidence_manifest']).read_text(encoding='utf-8'))
        self.assertEqual(manifest['records'][0]['frame_id'], 1)
        self.assertEqual(manifest['records'][0]['evidence_frame_source'], 'peak_precapture')
        # Saved raw JPEG must match Frame 1 (high blue channel > red channel), NOT Frame 2!
        raw_img = cv2.imread(alert_rec['evidence_raw_path'])
        self.assertGreater(float(raw_img[:, :, 0].mean()), float(raw_img[:, :, 2].mean()) + 80.0)

        # Confirm-frame sharpest case -> evidence_frame_source == 'confirm_frame'
        def obj_pred_rising(frm, fid, stamp, imgsz=None, conf=None):
            c = 0.55 if fid == 1 else 0.91
            return [{'xyxy': [80, 100, 150, 180], 'class_id': 67, 'class_name': 'cell phone', 'confidence': c}]

        ev_dir2 = self.root / 'w5_confirm_ev'
        res2 = realtime.run_offline_frames(
            frames,
            predictor=lambda frm, fid, stamp: [],
            object_predictor=obj_pred_rising,
            run_dir=ev_dir2,
            write_session=True,
            render=False,
            object_every_n_calls=1,
            fast_burst_enabled=True,
            alert_config={'object_confirm_frames': 2, 'object_confirm_seconds': 0.25, 'save_alert_evidence': True},
        )
        saved2 = json.loads(res2['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(saved2['confirmed_alerts'][0]['evidence_frame_source'], 'confirm_frame')

    def test_wp_fast4_transient_suspect_logger_records_1hit_high_conf_drop_in_session_json(self):
        import numpy as np

        frames = [(i + 1, float(i) * 0.2, np.full((240, 320, 3), 50, dtype=np.uint8)) for i in range(6)]

        def beh_pred(frm, fid, stamp):
            # 1-hit behavior drop should NOT be logged into object TransientSuspectLogger
            return [([10, 10, 80, 120], 0, 0.90)] if fid == 1 else []

        def obj_pred(frm, fid, stamp, imgsz=None, conf=None):
            if fid == 1:
                return [{'xyxy': [120, 120, 170, 180], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.79}]
            if fid == 4:
                return [{'xyxy': [120, 120, 170, 180], 'class_id': 73, 'class_name': 'book', 'confidence': 0.40}]
            return []

        res = realtime.run_offline_frames(
            frames, beh_pred, object_predictor=obj_pred,
            run_dir=self.root / 'w5_transient_log', write_session=True, render=False,
            object_every_n_calls=1, fast_burst_enabled=True,
            alert_config={'object_confirm_frames': 2, 'object_confirm_seconds': 0.25, 'alert_max_gap_frames': 0, 'save_alert_evidence': False},
        )
        saved = json.loads(res['session_path'].read_text(encoding='utf-8'))
        self.assertEqual(saved['confirmed_alerts'], [])
        ts_blk = saved['fast_object_detection']['transient_suspects']
        self.assertEqual(ts_blk['total_recorded'], 1)
        self.assertEqual(ts_blk['below_min_conf_total'], 1)
        self.assertEqual(len(ts_blk['records']), 1)
        self.assertEqual(ts_blk['records'][0]['class_name'], 'cell phone')
        self.assertEqual(ts_blk['records'][0]['frame_id'], 1)

    def test_wp_fast5_exam_fast_preset_and_recommended_default_100pct_untouched(self):
        self.assertEqual(realtime.PRESET_CHOICES[:3], ('default', 'recommended', 'exam_fast'))
        self.assertEqual(realtime.RECOMMENDED_PRESET_SETTINGS, {
            'object_device_profile': 'exam_clean',
            'object_detector_mode': 'on',
            'object_imgsz': 640,
            'object_conf': 0.25,
            'object_every_n_calls': 3,
            'object_roi_crop': False,
            'paper_detector_enabled': True,
            'save_alert_evidence': True,
            'track_persons': True,
        })
        base_cfg = runtime.load_config('realtime')
        eff_def, name_def = realtime.apply_realtime_preset(base_cfg, 'default')
        eff_rec, name_rec = realtime.apply_realtime_preset(base_cfg, 'recommended')
        eff_fast, name_fast = realtime.apply_realtime_preset(base_cfg, 'exam_fast')
        self.assertEqual((name_def, name_rec, name_fast), ('default', 'recommended', 'exam_fast'))
        self.assertEqual(eff_def, base_cfg)
        self.assertNotIn('fast_burst_enabled', eff_rec)
        self.assertNotIn('paper_every_frame', eff_rec)
        self.assertAlmostEqual(eff_fast['ai_rest_seconds'], 0.04)
        self.assertEqual(eff_fast['object_every_n_calls'], 2)
        self.assertEqual(eff_fast['object_confirm_frames'], 2)
        self.assertAlmostEqual(eff_fast['object_confirm_seconds'], 0.15)
        self.assertTrue(eff_fast['paper_every_frame'])
        self.assertTrue(eff_fast['fast_burst_enabled'])
        self.assertTrue(eff_fast['desk_motion_trigger_enabled'])
        self.assertEqual(eff_fast['object_imgsz'], 640)
        with self.assertRaises(ValueError):
            realtime.apply_realtime_preset(base_cfg, 'turbo_invalid')

    def test_wp_fast5_cli_overrides_precedence_user_main_forwarding_and_cmd_ascii(self):
        base_cfg = runtime.load_config('realtime')
        eff_fast, _ = realtime.apply_realtime_preset(base_cfg, 'exam_fast')

        # Default exam_fast via CLI
        a_fast = realtime.build_parser().parse_args(['--camera', '0', '--preset', 'exam_fast'])
        aux_fast = realtime._validate_cli_alert_and_object_args(a_fast, eff_fast)
        self.assertEqual(aux_fast['alert_cfg']['alert_confirm_frames'], 3)
        self.assertAlmostEqual(aux_fast['alert_cfg']['alert_confirm_seconds'], 1.0)
        self.assertEqual(aux_fast['alert_cfg']['object_confirm_frames'], 2)
        self.assertAlmostEqual(aux_fast['alert_cfg']['object_confirm_seconds'], 0.15)
        self.assertEqual(aux_fast['obj_every_n'], 2)
        self.assertAlmostEqual(eff_fast['ai_rest_seconds'], 0.04)
        self.assertTrue(aux_fast['fast_cfg']['paper_every_frame'])
        self.assertTrue(aux_fast['fast_cfg']['fast_burst_enabled'])
        self.assertTrue(aux_fast['fast_cfg']['desk_motion_trigger_enabled'])

        # Explicit CLI flags override every exam_fast setting (incl. --ai-rest and --object-every-n)
        a_over = realtime.build_parser().parse_args([
            '--camera', '0', '--preset', 'exam_fast',
            '--ai-rest', '0.10', '--object-every-n', '3',
            '--object-confirm-frames', '4', '--object-confirm-seconds', '0.8',
            '--paper-every-frame', 'off', '--fast-burst', 'off',
            '--desk-motion-trigger', 'off', '--no-save-alert-evidence',
        ])
        aux_over = realtime._validate_cli_alert_and_object_args(a_over, eff_fast)
        self.assertAlmostEqual(a_over.ai_rest, 0.10)
        self.assertEqual(aux_over['obj_every_n'], 3)
        self.assertEqual(aux_over['alert_cfg']['object_confirm_frames'], 4)
        self.assertAlmostEqual(aux_over['alert_cfg']['object_confirm_seconds'], 0.8)
        self.assertFalse(aux_over['alert_cfg']['save_alert_evidence'])
        self.assertFalse(aux_over['fast_cfg']['paper_every_frame'])
        self.assertFalse(aux_over['fast_cfg']['fast_burst_enabled'])
        self.assertFalse(aux_over['fast_cfg']['desk_motion_trigger_enabled'])

        # 03_user/main.py forwards new flags only when supplied
        user_main = _load_w5_user_main('_user_main_w5_fwd')
        parsed = user_main.build_parser().parse_args([
            'camera', '--camera', '0', '--preset', 'exam_fast',
            '--object-confirm-frames', '2', '--object-confirm-seconds', '0.25',
            '--paper-every-frame', 'on', '--fast-burst', 'on', '--desk-motion-trigger', 'on',
        ])
        fwd = user_main._realtime_cli_args(parsed)
        for tok in (
            '--preset', 'exam_fast', '--object-confirm-frames', '2', '--object-confirm-seconds', '0.25',
            '--paper-every-frame', 'on', '--fast-burst', 'on', '--desk-motion-trigger', 'on',
        ):
            self.assertIn(tok, fwd)
        plain = user_main._realtime_cli_args(user_main.build_parser().parse_args(['camera', '--camera', '0']))
        for absent in ('--object-confirm-frames', '--paper-every-frame', '--fast-burst', '--desk-motion-trigger'):
            self.assertNotIn(absent, plain)

        # MO_DEMO_CAMERA_AI.cmd pure ASCII, documents exam_fast & Wave 5 flags, keeps :collect_extra
        raw_bytes = _LAUNCHER_PATH.read_bytes()
        self.assertTrue(all(b < 128 for b in raw_bytes))
        cmd_text = raw_bytes.decode('ascii')
        self.assertIn(':collect_extra', cmd_text)
        self.assertIn('exam_fast', cmd_text)
        self.assertIn('--paper-every-frame', cmd_text)
        self.assertIn('--fast-burst', cmd_text)
        self.assertIn('--desk-motion-trigger', cmd_text)
        self.assertNotIn('EnableDelayedExpansion', cmd_text)

    def test_real_offline_short_window_phone_05s_exam_fast_vs_recommended(self):
        import numpy as np

        # 6 frames at 0.20s spacing (1.0s total). Phone appears briefly for 0.50s (frames 2..4: t=0.20..0.60).
        # Desk pixels change on frame 2 (phone enters desk!).
        base = np.full((480, 640, 3), 50, dtype=np.uint8)
        phone_f = base.copy()
        phone_f[260:370, 220:340] = 220
        frames = [
            (1, 0.00, base),
            (2, 0.20, phone_f),
            (3, 0.45, phone_f),
            (4, 0.60, phone_f),
            (5, 0.80, base),
            (6, 1.00, base),
        ]

        def obj_pred(frm, fid, stamp, imgsz=None, conf=None):
            if fid in (2, 3, 4):
                # On burst crop (224x224) return crop-local box; on full frame return full-frame box
                if frm.shape[0] < 480:
                    return [{'xyxy': [72, 72, 152, 152], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.21}]
                return [
                    {'xyxy': [140, 20, 440, 340], 'class_id': 0, 'class_name': 'person', 'confidence': 0.92},
                    {'xyxy': [240, 270, 320, 350], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.84},
                ]
            return [{'xyxy': [140, 20, 440, 340], 'class_id': 0, 'class_name': 'person', 'confidence': 0.92}]

        base_cfg = runtime.load_config('realtime')
        rec_cfg, _ = realtime.apply_realtime_preset(base_cfg, 'recommended')
        fast_cfg, _ = realtime.apply_realtime_preset(base_cfg, 'exam_fast')

        res_rec = realtime.run_offline_frames(
            frames, predictor=lambda f, fid, st: [], object_predictor=obj_pred,
            cfg=rec_cfg, run_dir=self.root / 'ab_rec_phone', write_session=True, render=False,
        )
        res_fast = realtime.run_offline_frames(
            frames, predictor=lambda f, fid, st: [], object_predictor=obj_pred,
            cfg=fast_cfg, run_dir=self.root / 'ab_fast_phone', write_session=True, render=False,
        )

        # Recommended (every_n=3, 3f/1.0s) misses brief 0.5s phone flash; exam_fast catches & confirms it!
        self.assertEqual(len(res_rec['stats']['confirmed_alerts']), 0)
        fast_saved = json.loads(res_fast['session_path'].read_text(encoding='utf-8'))
        self.assertEqual([a['class_name'] for a in fast_saved['confirmed_alerts']], ['cell phone'])
        self.assertEqual(fast_saved['confirmed_alerts'][0]['evidence_frame_source'], 'peak_precapture')
        fod = fast_saved['fast_object_detection']
        self.assertTrue(fod['enabled'])
        self.assertGreaterEqual(fod['motion_triggered_object_calls'], 1)
        self.assertGreaterEqual(fod['burst_crop_calls'], 1)

    def test_real_offline_short_window_crib_note_04s_paper_every_frame(self):
        import cv2
        import numpy as np

        # Real paper_monitor.detect_paper_sheets on synthetic desk: crib note visible for 0.40s (frames 2 & 3)
        clean_desk = _make_desk_with_crib_frame(np, cv2, with_crib=False, with_shirt=True)
        crib_desk = _make_desk_with_crib_frame(np, cv2, with_crib=True, with_shirt=True)
        frames = [
            (1, 0.00, clean_desk),
            (2, 0.20, crib_desk),
            (3, 0.50, crib_desk),
            (4, 0.70, clean_desk),
        ]
        def beh_pred(f, fid, st):
            return [([170, 30, 470, 290], 1, 0.90)]

        def obj_pred(f, fid, st, imgsz=None, conf=None):
            return [{'xyxy': [160, 20, 480, 300], 'class_id': 0, 'class_name': 'person', 'confidence': 0.91}]
        fast_cfg, _ = realtime.apply_realtime_preset(runtime.load_config('realtime'), 'exam_fast')
        fast_cfg['desk_motion_trigger_enabled'] = False  # isolate decoupled --paper-every-frame on!
        res = realtime.run_offline_frames(
            frames, predictor=beh_pred, object_predictor=obj_pred,
            cfg=fast_cfg, run_dir=self.root / 'w5_crib_short', write_session=True, render=False,
        )
        saved = json.loads(res['session_path'].read_text(encoding='utf-8'))
        self.assertEqual([a['class_name'] for a in saved['confirmed_alerts']], ['small_paper_suspect'])
        self.assertEqual(saved['fast_object_detection']['paper_ai_calls'], 4)

    def test_wave5_import_safety_and_ponytail_gates_on_touched_files(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(_WORKSPACE_ROOT / '01_code'), str(_WORKSPACE_ROOT / '03_user')])
        for mod in ('camera.fast_burst', 'camera.alerts', 'camera.realtime', 'main'):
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

        for rel in ('03_user/camera/fast_burst.py', '03_user/camera/alerts.py', '03_user/camera/realtime.py', '03_user/main.py'):
            src = (_WORKSPACE_ROOT / rel).read_text(encoding='utf-8')
            with (_WORKSPACE_ROOT / rel).open('rb') as handle:
                semi_ops = [
                    tok.start[0]
                    for tok in tokenize.tokenize(handle.readline)
                    if tok.type == tokenize.OP and tok.string == ';'
                ]
            self.assertEqual(semi_ops, [], f'Semicolon operator found in {rel} at lines {semi_ops}')
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self.assertLessEqual(node.end_lineno - node.lineno + 1, 65, f'{rel}:{node.name} exceeds 65L')
                if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
                    self.fail(f'E731 lambda assignment in {rel}:{node.lineno}')


if __name__ == '__main__':
    unittest.main()
