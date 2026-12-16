"""Wave 5 unit tests for pure-geometry fast_burst module (DeskMotionTrigger,
localized burst crop/map, spatial hysteresis, BurstVerifyController,
PeakEvidenceBuffer, and TransientSuspectLogger).
"""
import ast
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

from camera import fast_burst

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_FAST_BURST_PATH = _WORKSPACE_ROOT / '03_user' / 'camera' / 'fast_burst.py'


class TestFastBurstImportSafetyAndStyle(unittest.TestCase):
    """Verify IMPORT_SAFE heavy=[] and strict Ponytail / lint invariants."""

    def test_import_safe_no_heavy_modules_loaded(self):
        code = (
            'import json, sys; '
            f'sys.path.insert(0, {str(_WORKSPACE_ROOT / "03_user")!r}); '
            'import camera.fast_burst; '
            'heavy = [m for m in ("cv2", "numpy", "torch", "ultralytics") if m in sys.modules]; '
            'print(json.dumps(heavy))'
        )
        proc = subprocess.run(
            [sys.executable, '-B', '-c', code],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), '[]', proc.stderr)

    def test_ponytail_limits_zero_semicolons_zero_e731(self):
        source = _FAST_BURST_PATH.read_text(encoding='utf-8')
        self.assertNotIn(';', source)
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                length = (node.end_lineno or node.lineno) - node.lineno + 1
                self.assertLessEqual(length, 60, f'{node.name} is {length} lines (> 60)')
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
                self.fail(f'E731 lambda assignment at line {node.lineno}')


class TestDeskMotionTrigger(unittest.TestCase):
    """Verify DeskMotionTrigger ROI gating, absdiff threshold, hold latch, and reset."""

    def test_static_frames_never_trigger(self):
        trig = fast_burst.DeskMotionTrigger()
        frame = np.full((240, 320, 3), 80, dtype=np.uint8)
        r0 = trig.check(frame, now=1.0)
        r1 = trig.check(frame.copy(), now=1.1)
        self.assertEqual(r0, {'triggered': False, 'motion_ratio': 0.0, 'held': False})
        self.assertEqual(r1, {'triggered': False, 'motion_ratio': 0.0, 'held': False})
        self.assertEqual(trig.motion_summary()['checks_total'], 2)
        self.assertEqual(trig.motion_summary()['triggers_total'], 0)

    def test_desk_region_motion_triggers_and_holds_then_expires(self):
        trig = fast_burst.DeskMotionTrigger(hold_seconds=0.25)
        f0 = np.full((240, 320, 3), 50, dtype=np.uint8)
        f1 = f0.copy()
        f1[140:220, 100:220] = 200
        self.assertFalse(trig.check(f0, now=10.0)['triggered'])

        spike = trig.check(f1, now=10.1)
        self.assertTrue(spike['triggered'])
        self.assertFalse(spike['held'])
        self.assertGreater(spike['motion_ratio'], 0.015)

        held = trig.check(f1.copy(), now=10.30)
        self.assertTrue(held['triggered'])
        self.assertTrue(held['held'])
        self.assertEqual(held['motion_ratio'], 0.0)

        expired = trig.check(f1.copy(), now=10.40)
        self.assertFalse(expired['triggered'])
        self.assertFalse(expired['held'])

        summary = trig.motion_summary()
        self.assertEqual(summary['raw_triggers_total'], 1)
        self.assertEqual(summary['held_triggers_total'], 1)
        self.assertEqual(summary['triggers_total'], 2)

    def test_motion_above_desk_roi_ignored(self):
        trig = fast_burst.DeskMotionTrigger()
        f0 = np.full((300, 400, 3), 60, dtype=np.uint8)
        f1 = f0.copy()
        f1[0:80, :] = 240
        trig.check(f0, now=1.0)
        res = trig.check(f1, now=1.1)
        self.assertFalse(res['triggered'])
        self.assertEqual(res['motion_ratio'], 0.0)

    def test_custom_desk_roi_override_and_roi_change_no_false_trigger(self):
        trig = fast_burst.DeskMotionTrigger(desk_roi=[0.0, 0.5, 1.0, 1.0])
        f0 = np.full((200, 200, 3), 40, dtype=np.uint8)
        f1 = np.full((200, 200, 3), 220, dtype=np.uint8)
        trig.check(f0, now=1.0)
        res = trig.check(f1, now=1.1, desk_roi=[0.1, 0.4, 0.9, 1.0])
        self.assertFalse(res['triggered'])
        self.assertEqual(res['motion_ratio'], 0.0)

    def test_invalid_or_none_frame_and_missing_cv2_attrs_fail_safe(self):
        trig = fast_burst.DeskMotionTrigger(hold_seconds=0.3)
        f0 = np.full((120, 160), 30, dtype=np.uint8)
        f1 = np.full((120, 160), 180, dtype=np.uint8)
        trig.check(f0, now=1.0)
        self.assertTrue(trig.check(f1, now=1.1)['triggered'])

        r_none = trig.check(None, now=1.2)
        self.assertTrue(r_none['triggered'])
        self.assertTrue(r_none['held'])

        r_stub = trig.check(f1, now=2.0, cv2_module=object())
        self.assertFalse(r_stub['triggered'])
        self.assertEqual(r_stub['motion_ratio'], 0.0)

    def test_reset_clears_baseline_and_hold_while_preserving_summary(self):
        trig = fast_burst.DeskMotionTrigger(hold_seconds=1.0)
        f0 = np.zeros((160, 200, 3), dtype=np.uint8)
        f1 = np.full((160, 200, 3), 200, dtype=np.uint8)
        trig.check(f0, now=1.0)
        self.assertTrue(trig.check(f1, now=1.1)['triggered'])
        trig.reset_motion()
        after = trig.check(f0, now=1.2)
        self.assertEqual(after, {'triggered': False, 'motion_ratio': 0.0, 'held': False})
        self.assertEqual(trig.motion_summary()['triggers_total'], 1)
        self.assertEqual(trig.motion_summary()['checks_total'], 3)

    def test_invalid_constructor_and_check_args_rejected(self):
        with self.assertRaises(ValueError):
            fast_burst.DeskMotionTrigger(desk_roi=[0.8, 0.2, 0.4, 0.9])
        with self.assertRaises(ValueError):
            fast_burst.DeskMotionTrigger(pixel_diff_thresh=0)
        with self.assertRaises(ValueError):
            fast_burst.DeskMotionTrigger(motion_area_thresh=0.0)
        with self.assertRaises(ValueError):
            fast_burst.DeskMotionTrigger(hold_seconds=-0.1)
        with self.assertRaises(ValueError):
            fast_burst.DeskMotionTrigger(resize_wh=(4, 80))
        trig = fast_burst.DeskMotionTrigger()
        with self.assertRaises(ValueError):
            trig.check(None, now=True)


class TestLocalizedBurstCropAndMapping(unittest.TestCase):
    """Verify build_localized_burst_crop and map_burst_crop_boxes geometry."""

    def test_small_seed_enforces_min_side_224_and_large_seed_caps_416(self):
        small_crops = fast_burst.build_localized_burst_crop(
            (480, 640, 3), [{'xyxy': [300, 220, 340, 260], 'confidence': 0.7}],
        )
        self.assertEqual(len(small_crops), 1)
        x1, y1, x2, y2 = small_crops[0]
        self.assertEqual((x2 - x1, y2 - y1), (224, 224))

        large_crops = fast_burst.build_localized_burst_crop(
            (720, 1280, 3), [{'xyxy': [400, 200, 620, 420], 'confidence': 0.8}],
        )
        self.assertEqual(len(large_crops), 1)
        lx1, ly1, lx2, ly2 = large_crops[0]
        self.assertEqual((lx2 - lx1, ly2 - ly1), (416, 416))

    def test_border_and_corner_seeds_clamp_strictly_inside_frame(self):
        tl = fast_burst.build_localized_burst_crop((480, 640), [[0, 0, 18, 18]])
        self.assertEqual(tl, [[0, 0, 224, 224]])
        br = fast_burst.build_localized_burst_crop((480, 640), [[620, 460, 640, 480]])
        self.assertEqual(br, [[416, 256, 640, 480]])

    def test_overlapping_nearby_seeds_merge_within_max_side_distant_stay_separate(self):
        nearby = [
            {'xyxy': [280, 200, 310, 230], 'confidence': 0.7},
            {'xyxy': [320, 210, 350, 240], 'confidence': 0.6},
        ]
        merged = fast_burst.build_localized_burst_crop((480, 640), nearby)
        self.assertEqual(len(merged), 1)
        mx1, my1, mx2, my2 = merged[0]
        self.assertLessEqual(mx2 - mx1, 416)
        self.assertLessEqual(my2 - my1, 416)

        distant = [
            {'xyxy': [20, 200, 60, 240], 'confidence': 0.8},
            {'xyxy': [560, 200, 600, 240], 'confidence': 0.6},
        ]
        separate = fast_burst.build_localized_burst_crop((480, 640), distant)
        self.assertEqual(len(separate), 2)

    def test_max_crops_cap_ranks_by_confidence_and_accepts_all_seed_formats(self):
        seeds = [
            {'xyxy': [10, 10, 40, 40], 'confidence': 0.4},
            ([500, 10, 540, 50], 0, 0.9),
            {'xyxy': [900, 400, 940, 440], 'confidence': 0.8},
            {'xyxy': [100, 100, 50, 50]},
            'malformed',
        ]
        crops = fast_burst.build_localized_burst_crop((720, 1280), seeds, max_crops=2)
        self.assertEqual(len(crops), 2)
        centers_x = [0.5 * (r[0] + r[2]) for r in crops]
        self.assertGreater(min(centers_x), 400.0)

    def test_small_frame_and_empty_or_invalid_inputs(self):
        crops = fast_burst.build_localized_burst_crop((180, 200), [[80, 70, 110, 100]])
        self.assertEqual(crops, [[0, 0, 200, 180]])
        self.assertEqual(fast_burst.build_localized_burst_crop((480, 640), []), [])
        self.assertEqual(fast_burst.build_localized_burst_crop((0, 640), [[10, 10, 30, 30]]), [])

    def test_map_burst_crop_boxes_offsets_clamps_preserves_meta_without_mutation(self):
        original = {
            'xyxy': [10.0, 20.0, 260.0, 250.0],
            'class_id': 67,
            'class_name': 'cell phone',
            'confidence': 0.42,
            'track_id': 'P1',
        }
        mapped = fast_burst.map_burst_crop_boxes([original], [400, 250, 640, 480], (480, 640))
        self.assertEqual(len(mapped), 1)
        self.assertEqual(mapped[0]['xyxy'], [410.0, 270.0, 640.0, 480.0])
        self.assertEqual(mapped[0]['class_name'], 'cell phone')
        self.assertEqual(mapped[0]['track_id'], 'P1')
        self.assertEqual(original['xyxy'], [10.0, 20.0, 260.0, 250.0])

    def test_map_burst_crop_boxes_drops_invalid_inputs(self):
        self.assertEqual(fast_burst.map_burst_crop_boxes([], [0, 0, 100, 100], (480, 640)), [])
        self.assertEqual(fast_burst.map_burst_crop_boxes([{'xyxy': [1, 1, 20, 20]}], [10, 10, 5, 5], (480, 640)), [])
        bad_items = [
            'not-a-dict',
            {'xyxy': [5, 5, 5, 20]},
            {'xyxy': [700, 500, 720, 520]},
        ]
        self.assertEqual(fast_burst.map_burst_crop_boxes(bad_items, [0, 0, 224, 224], (480, 640)), [])


class TestSpatialHysteresis(unittest.TestCase):
    """Verify apply_spatial_hysteresis dual-threshold spatial gating."""

    def test_enter_conf_kept_anywhere_and_below_keep_conf_dropped(self):
        dets = [
            {'xyxy': [500, 400, 560, 460], 'class_name': 'cell phone', 'confidence': 0.28},
            {'xyxy': [100, 100, 160, 160], 'class_name': 'cell phone', 'confidence': 0.17},
        ]
        seeds = [{'xyxy': [100, 100, 160, 160], 'class_name': 'cell phone'}]
        kept = fast_burst.apply_spatial_hysteresis(dets, seeds)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]['confidence'], 0.28)

    def test_mid_conf_retained_via_iou_or_center_expand_and_far_fp_blocked(self):
        seeds = [{'xyxy': [100, 100, 160, 160], 'class_name': 'cell phone'}]
        dets = [
            {'xyxy': [115, 115, 175, 175], 'class_name': 'cell phone', 'confidence': 0.19},
            {'xyxy': [162, 120, 182, 140], 'class_name': 'cell phone', 'confidence': 0.20},
            {'xyxy': [400, 350, 460, 410], 'class_name': 'cell phone', 'confidence': 0.22},
        ]
        kept = fast_burst.apply_spatial_hysteresis(dets, seeds, enter_conf=0.25, keep_conf=0.18)
        self.assertEqual([d['confidence'] for d in kept], [0.19, 0.20])

    def test_class_mismatch_blocks_mid_conf_while_bare_seed_matches_any_class(self):
        det = {'xyxy': [100, 100, 160, 160], 'class_name': 'book', 'confidence': 0.20}
        typed_seed = [{'xyxy': [100, 100, 160, 160], 'class_name': 'cell phone'}]
        bare_seed = [[100, 100, 160, 160]]
        self.assertEqual(fast_burst.apply_spatial_hysteresis([det], typed_seed), [])
        self.assertEqual(len(fast_burst.apply_spatial_hysteresis([det], bare_seed)), 1)

    def test_invalid_hysteresis_thresholds_rejected(self):
        with self.assertRaises(ValueError):
            fast_burst.apply_spatial_hysteresis([], [], enter_conf=0.20, keep_conf=0.25)
        with self.assertRaises(ValueError):
            fast_burst.apply_spatial_hysteresis([], [], center_expand=0.5)
        with self.assertRaises(ValueError):
            fast_burst.apply_spatial_hysteresis([], [], min_iou=1.5)


class TestBurstVerifyController(unittest.TestCase):
    """Verify BurstVerifyController window, 1-miss full@640 fallback, and disarm/reset."""

    def test_arm_active_window_expiry_and_defensive_seed_copy(self):
        ctrl = fast_burst.BurstVerifyController(window_seconds=1.2)
        self.assertFalse(ctrl.arm(1.0, []))
        self.assertFalse(ctrl.is_active(1.0))

        seed = {'xyxy': [100, 120, 180, 200], 'class_name': 'cell phone', 'confidence': 0.72}
        self.assertTrue(ctrl.arm(1.0, [seed]))
        self.assertTrue(ctrl.is_active(1.5))
        self.assertTrue(ctrl.should_use_burst_crop(1.5))

        got = ctrl.get_seeds(1.5)
        got[0]['xyxy'][0] = 999
        self.assertEqual(ctrl.get_seeds(1.5)[0]['xyxy'][0], 100.0)

        self.assertFalse(ctrl.is_active(2.21))
        self.assertEqual(ctrl.get_seeds(2.21), [])
        self.assertEqual(ctrl.burst_summary()['expirations_total'], 1)

    def test_hit_updates_seeds_and_resolved_disarms_cleanly(self):
        ctrl = fast_burst.BurstVerifyController()
        ctrl.arm(5.0, [{'xyxy': [10, 10, 50, 50], 'class_name': 'cell phone'}])
        r_hit = ctrl.record_burst_result(
            5.2, [{'xyxy': [15, 12, 55, 52], 'class_name': 'cell phone'}], had_suspects=True,
        )
        self.assertEqual(r_hit, {'active': True, 'use_full_frame': False, 'consecutive_misses': 0, 'reason': 'hit'})
        self.assertEqual(ctrl.get_seeds(5.2)[0]['xyxy'], [15.0, 12.0, 55.0, 52.0])

        r_res = ctrl.record_burst_result(
            5.4, [{'xyxy': [16, 12, 56, 52], 'class_name': 'cell phone'}], had_suspects=False,
        )
        self.assertEqual(r_res['reason'], 'resolved')
        self.assertFalse(r_res['active'])
        self.assertFalse(ctrl.is_active(5.4))

    def test_one_crop_miss_latches_full640_fallback_and_hit_recovers(self):
        ctrl = fast_burst.BurstVerifyController(window_seconds=1.2, max_crop_misses=1)
        ctrl.arm(10.0, [{'xyxy': [100, 100, 150, 150], 'class_name': 'cell phone'}])
        r_miss = ctrl.record_burst_result(10.2, [], had_suspects=True)
        self.assertEqual(
            r_miss,
            {'active': True, 'use_full_frame': True, 'consecutive_misses': 1, 'reason': 'fallback_full_frame'},
        )
        self.assertTrue(ctrl.is_active(10.3))
        self.assertFalse(ctrl.should_use_burst_crop(10.3))
        self.assertEqual(ctrl.burst_summary()['fallbacks_to_full_total'], 1)

        r_recover = ctrl.record_burst_result(
            10.4, [{'xyxy': [200, 200, 260, 260], 'class_name': 'cell phone'}], had_suspects=True,
        )
        self.assertEqual(r_recover['reason'], 'hit')
        self.assertFalse(r_recover['use_full_frame'])
        self.assertTrue(ctrl.should_use_burst_crop(10.4))

    def test_miss_with_no_suspects_disarms_without_fallback(self):
        ctrl = fast_burst.BurstVerifyController()
        ctrl.arm(2.0, [{'xyxy': [20, 20, 60, 60]}])
        res = ctrl.record_burst_result(2.2, [], had_suspects=False)
        self.assertEqual(res['reason'], 'no_suspects')
        self.assertFalse(res['active'])
        self.assertEqual(ctrl.burst_summary()['fallbacks_to_full_total'], 0)

    def test_disarm_reset_and_validation_guards(self):
        ctrl = fast_burst.BurstVerifyController()
        ctrl.arm(1.0, [[10, 10, 40, 40]])
        ctrl.disarm()
        self.assertFalse(ctrl.is_active(1.1))
        ctrl.arm(2.0, [[10, 10, 40, 40]])
        ctrl.reset_burst()
        self.assertFalse(ctrl.is_active(2.1))
        self.assertEqual(ctrl.burst_summary()['arms_total'], 2)

        with self.assertRaises(ValueError):
            fast_burst.BurstVerifyController(window_seconds=0.0)
        with self.assertRaises(ValueError):
            fast_burst.BurstVerifyController(burst_imgsz=300)
        with self.assertRaises(ValueError):
            ctrl.record_burst_result(3.0, [], had_suspects='yes')


class TestPeakEvidenceBuffer(unittest.TestCase):
    """Verify PeakEvidenceBuffer peak retention, copy isolation, TTL, and capacity eviction."""

    def test_keeps_higher_conf_and_ignores_lower_conf(self):
        buf = fast_burst.PeakEvidenceBuffer(max_entries=6, ttl_seconds=3.0)
        f1 = np.full((32, 32, 3), 10, dtype=np.uint8)
        f2 = np.full((32, 32, 3), 20, dtype=np.uint8)
        self.assertTrue(buf.record_peak(
            'cell phone', conf=0.84, raw_frame=f1, frame_id=1,
            safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=42.0, now=1.0,
        ))
        self.assertFalse(buf.record_peak(
            'cell phone', conf=0.22, raw_frame=f2, frame_id=2,
            safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=35.0, now=1.3,
        ))
        peak = buf.pop_peak('cell phone', now=1.5)
        self.assertIsNotNone(peak)
        self.assertEqual(peak['frame_id'], 1)
        self.assertEqual(peak['conf'], 0.84)
        self.assertEqual(int(peak['raw_frame'][0, 0, 0]), 10)
        self.assertEqual(buf.buffer_summary()['ignored_lower_conf_total'], 1)
        self.assertEqual(buf.buffer_summary()['pop_hits_total'], 1)

    def test_copy_isolation_prevents_external_frame_and_list_mutation(self):
        buf = fast_burst.PeakEvidenceBuffer()
        frame = np.full((16, 16, 3), 123, dtype=np.uint8)
        objs = [{'xyxy': [1, 2, 10, 12], 'class_name': 'cell phone', 'confidence': 0.8}]
        boxes = [([2, 2, 12, 12], 0, 0.7)]
        tids = ['P1']
        buf.record_peak(
            ('P1', 'cell phone'), conf=0.8, raw_frame=frame, frame_id=7,
            safe_boxes=boxes, safe_objects=objs, behavior_track_ids=tids, elapsed_ms=30.0, now=2.0,
        )
        frame[:] = 0
        objs[0]['xyxy'][0] = 999
        boxes[0][0][0] = 888
        tids[0] = 'P9'

        peak = buf.pop_peak(('P1', 'cell phone'), now=2.5)
        self.assertEqual(int(peak['raw_frame'][0, 0, 0]), 123)
        self.assertEqual(peak['safe_objects'][0]['xyxy'][0], 1)
        self.assertEqual(peak['safe_boxes'][0][0][0], 2)
        self.assertEqual(peak['behavior_track_ids'], ['P1'])

    def test_ttl_expiration_and_max_entries_oldest_eviction(self):
        buf = fast_burst.PeakEvidenceBuffer(max_entries=2, ttl_seconds=1.0)
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        buf.record_peak('k1', conf=0.6, raw_frame=img, frame_id=1, safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=10.0, now=1.0)
        buf.record_peak('k2', conf=0.7, raw_frame=img, frame_id=2, safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=10.0, now=1.2)
        buf.record_peak('k3', conf=0.8, raw_frame=img, frame_id=3, safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=10.0, now=1.4)
        self.assertIsNone(buf.pop_peak('k1', now=1.5))
        self.assertEqual(buf.buffer_summary()['evicted_capacity_total'], 1)
        self.assertIsNone(buf.pop_peak('k2', now=2.5))
        self.assertGreaterEqual(buf.buffer_summary()['evicted_expired_total'], 1)

    def test_clear_and_invalid_key_or_params(self):
        buf = fast_burst.PeakEvidenceBuffer()
        img = np.zeros((8, 8, 3), dtype=np.uint8)
        buf.record_peak('book', conf=0.7, raw_frame=img, frame_id=1, safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=5.0, now=1.0)
        buf.clear()
        self.assertEqual(buf.buffer_summary()['current_entries'], 0)
        self.assertIsNone(buf.pop_peak('book'))

        with self.assertRaises(ValueError):
            buf.record_peak('', conf=0.5, raw_frame=img, frame_id=1, safe_boxes=[], safe_objects=[], behavior_track_ids=None, elapsed_ms=1.0, now=1.0)
        with self.assertRaises(ValueError):
            fast_burst.PeakEvidenceBuffer(max_entries=0)
        with self.assertRaises(ValueError):
            fast_burst.PeakEvidenceBuffer(ttl_seconds=0.0)


class TestTransientSuspectLogger(unittest.TestCase):
    """Verify TransientSuspectLogger confidence gate, bounded FIFO cap, and summary."""

    def test_min_conf_gate_and_monotonic_record_schema(self):
        logger = fast_burst.TransientSuspectLogger(min_conf=0.55, max_records=50)
        dropped = logger.record(
            class_name='cell phone', peak_conf=0.54, frame_id=10,
            bbox_xyxy=[10, 20, 60, 80], started_at_utc='2026-12-06T16:00:00Z', duration_seconds=0.15,
        )
        self.assertIsNone(dropped)

        kept = logger.record(
            class_name='cell phone', peak_conf=0.78, frame_id=12,
            bbox_xyxy=[10.4, 20.6, 60.2, 80.8], started_at_utc='2026-12-06T16:00:01Z',
            duration_seconds=0.22, track_id='P2',
        )
        self.assertIsNotNone(kept)
        self.assertEqual(kept['event_id'], 'transient_0001')
        self.assertEqual(kept['bbox_xyxy'], [10, 21, 60, 81])
        self.assertEqual(kept['track_id'], 'P2')
        summary = logger.transient_summary()
        self.assertEqual(summary['below_min_conf_total'], 1)
        self.assertEqual(summary['total_recorded'], 1)
        self.assertEqual(summary['per_class'], {'cell phone': 1})

    def test_bounded_fifo_cap_and_defensive_copy(self):
        logger = fast_burst.TransientSuspectLogger(min_conf=0.55, max_records=3)
        for idx in range(5):
            logger.record(
                class_name='book', peak_conf=0.65, frame_id=idx,
                bbox_xyxy=[1, 2, 30, 40], started_at_utc='2026-12-06T16:00:00Z', duration_seconds=0.1,
            )
        recs = logger.get_records()
        self.assertEqual([r['event_id'] for r in recs], ['transient_0003', 'transient_0004', 'transient_0005'])
        recs[0]['bbox_xyxy'][0] = 999
        self.assertEqual(logger.get_records()[0]['bbox_xyxy'][0], 1)
        self.assertEqual(logger.transient_summary()['dropped_capacity_total'], 2)
        self.assertEqual(logger.transient_summary()['total_recorded'], 5)

    def test_invalid_record_and_constructor_params_rejected(self):
        with self.assertRaises(ValueError):
            fast_burst.TransientSuspectLogger(min_conf=1.0)
        with self.assertRaises(ValueError):
            fast_burst.TransientSuspectLogger(max_records=0)
        logger = fast_burst.TransientSuspectLogger()
        with self.assertRaises(ValueError):
            logger.record(
                class_name='', peak_conf=0.8, frame_id=1,
                bbox_xyxy=None, started_at_utc=None, duration_seconds=0.1,
            )
        with self.assertRaises(ValueError):
            logger.record(
                class_name='cell phone', peak_conf=1.2, frame_id=1,
                bbox_xyxy=None, started_at_utc=None, duration_seconds=0.1,
            )
        with self.assertRaises(ValueError):
            logger.record(
                class_name='cell phone', peak_conf=0.8, frame_id=True,
                bbox_xyxy=None, started_at_utc=None, duration_seconds=0.1,
            )


if __name__ == '__main__':
    unittest.main()
