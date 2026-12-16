"""Wave 3 unit tests for WP-1 (aux class_conf, exam_clean, ROI crop), WP-2 (paper v3 + desk_roi), and WP-5."""
import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from tests.support import FixtureCase
from core import models, runtime
from camera import object_roi, paper_monitor, realtime

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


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


class _FakeRes:
    def __init__(self, boxes):
        self.boxes = [_FakeBox(*b) for b in boxes]


class _FakeObjModel:
    def __init__(self, full_boxes, crop_boxes):
        self.full_boxes = full_boxes
        self.crop_boxes = crop_boxes
        self.calls = []

    def predict(self, source, **kwargs):
        is_batch = isinstance(source, list)
        self.calls.append({'is_batch': is_batch, 'count': len(source) if is_batch else 1, 'kwargs': dict(kwargs)})
        if is_batch:
            return [_FakeRes(self.crop_boxes) for _ in source]
        return [_FakeRes(self.full_boxes)]


def _make_desk_frame(np_mod, h=480, w=640, bg=55):
    return np_mod.full((h, w, 3), bg, dtype=np_mod.uint8)


class TestWave3AuxAndPaper(FixtureCase):

    def test_parse_desk_roi_valid_and_adversarial_rejection(self):
        self.assertIsNone(runtime.parse_desk_roi(None))
        self.assertEqual(runtime.parse_desk_roi('0.05, 0.40, 0.95, 1.0'), [0.05, 0.4, 0.95, 1.0])
        self.assertEqual(runtime.parse_desk_roi([0, 0, 1, 1]), [0.0, 0.0, 1.0, 1.0])
        bad_inputs = (
            '', '0.1,0.2,0.9', '0.1,0.2,0.8,0.9,1.0', '0.1,abc,0.8,0.9',
            '0.5,0.2,0.5,0.9', '0.6,0.2,0.5,0.9', '0.1,0.5,0.9,0.5',
            '-0.01,0.2,0.9,0.9', '0.1,0.2,1.01,0.9', '0.1,0.2,nan,0.9', '0.1,0.2,inf,0.9',
            [False, 0.2, 0.9, 0.9], [0.1, 0.2, True, 0.9], [0.1, 0.2, float('nan'), 0.9], {'x1': 0.0},
        )
        for bad in bad_inputs:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    runtime.parse_desk_roi(bad)

    def test_parse_and_split_class_conf_with_aux_aliases_and_duplicate_rejection(self):
        parsed = runtime.parse_class_conf('passingNotes=0.25,remote=0.45,cell_phone=0.22,book=0.30')
        self.assertEqual(parsed, {'passingNotes': 0.25, 'remote': 0.45, 'cell phone': 0.22, 'book': 0.30})
        beh, aux = runtime.split_class_conf(parsed)
        self.assertEqual(beh, {'passingNotes': 0.25})
        self.assertEqual(aux, {'remote': 0.45, 'cell phone': 0.22, 'book': 0.30})
        for bad in (
            'cell_phone=0.22,cell phone=0.30',
            {'cell_phone': 0.22, 'cell-phone': 0.30},
            'person=0.30', 'unknownClass=0.30',
            {'remote': True}, {'remote': float('nan')}, 'remote=inf', 'remote=0.0', 'remote=1.0', '   ',
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    runtime.parse_class_conf(bad)

    def test_aux_class_conf_never_lowers_behavior_predict_floor(self):
        aux_only = runtime.parse_class_conf('cell_phone=0.12,remote=0.45')
        eff = realtime.resolve_effective_predict_options({'conf': 0.35, 'imgsz': 416}, aux_only)
        self.assertEqual(eff['conf'], 0.35)
        mixed = runtime.parse_class_conf('passingNotes=0.25,cell_phone=0.12')
        eff_mixed = realtime.resolve_effective_predict_options({'conf': 0.35, 'imgsz': 416}, mixed)
        self.assertEqual(eff_mixed['conf'], 0.25)
        self.assertEqual(realtime.resolve_object_predict_conf(0.25, {'remote': 0.45}), 0.25)
        self.assertEqual(realtime.resolve_object_predict_conf(0.35, {'cell phone': 0.22}), 0.22)

    def test_filter_aux_objects_by_class_conf_suppresses_remote_fp_and_keeps_others(self):
        raw = [
            {'xyxy': [10, 10, 80, 120], 'class_id': 0, 'class_name': 'person', 'confidence': 0.80},
            {'xyxy': [20, 60, 50, 90], 'class_id': 65, 'class_name': 'remote', 'confidence': 0.37},
            {'xyxy': [25, 65, 55, 95], 'class_id': 65, 'class_name': 'remote', 'confidence': 0.48},
            {'xyxy': [100, 100, 140, 130], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.23},
            {'xyxy': [200, 200, 260, 260], 'class_id': 73, 'class_name': 'book', 'confidence': 0.24},
        ]
        # Identity no-op when empty
        self.assertEqual(realtime.filter_aux_objects_by_class_conf(raw, {}), raw)
        filtered = realtime.filter_aux_objects_by_class_conf(
            raw, {'remote': 0.45, 'cell phone': 0.22}, fallback_conf=0.25,
        )
        kept_pairs = [(d['class_name'], d['confidence']) for d in filtered]
        self.assertEqual(kept_pairs, [('person', 0.80), ('remote', 0.48), ('cell phone', 0.23)])

    def test_exam_clean_profile_and_backward_compatible_profiles(self):
        self.assertEqual(models.resolve_object_class_ids('exam_clean'), (0, 67, 73))
        self.assertNotIn(65, models.resolve_object_class_ids('exam_clean'))
        self.assertEqual(models.resolve_object_class_ids('exam_items'), (0, 65, 67, 73))
        self.assertEqual(models.resolve_object_class_ids('handheld'), (0, 65, 67))
        self.assertEqual(models.resolve_object_class_ids('phone'), (0, 67))
        self.assertIn('exam_clean', runtime.OBJECT_DEVICE_PROFILES)

    def test_object_roi_geometry_cap_fallback_offset_and_class_aware_nms(self):
        seeds = object_roi.collect_roi_seeds(
            [([float('nan'), 0, 10, 10], 0, 0.9), ([-5, 20, 95, 160], 2, 0.85)],
            [{'class_name': 'book', 'xyxy': [100, 100, 150, 150]}, {'class_name': 'person', 'xyxy': [450, 40, 560, 240]}],
            (480, 640),
        )
        self.assertEqual(len(seeds), 2)
        self.assertEqual((seeds[0]['priority'], seeds[1]['priority']), (1, 0))
        # Cap at <= 3 when 5 well-separated seeds exist
        sep_seeds = [{'rect': [x, 80, x + 30, 180], 'extend': 0.15, 'priority': i % 2} for i, x in enumerate((5, 140, 275, 410, 545))]
        capped = object_roi.build_object_roi_rects(sep_seeds, (480, 640))
        self.assertEqual(len(capped), 3)
        # Full-frame fallback when single merged ROI covers >= 65% of frame
        self.assertEqual(
            object_roi.build_object_roi_rects([{'rect': [0, 0, 620, 460], 'extend': 0.15, 'priority': 0}], (480, 640)),
            [],
        )
        mapped = object_roi.offset_roi_object_boxes(
            [{'xyxy': [10, 20, 40, 50], 'class_name': 'cell phone', 'confidence': 0.7}],
            [100, 200, 300, 400],
        )
        self.assertEqual(mapped[0]['xyxy'], [110.0, 220.0, 140.0, 250.0])
        nms_out = object_roi.nms_roi_object_boxes([
            {'xyxy': [100, 100, 140, 140], 'class_name': 'cell phone', 'confidence': 0.8},
            {'xyxy': [102, 102, 142, 142], 'class_name': 'cell phone', 'confidence': 0.6},
            {'xyxy': [102, 102, 142, 142], 'class_name': 'book', 'confidence': 0.55},
        ])
        self.assertEqual(len(nms_out), 2)
        self.assertEqual({d['class_name'] for d in nms_out}, {'cell phone', 'book'})

    def test_predict_aux_objects_roi_crop_f6_person_drop_and_4th_call_refresh(self):
        import numpy as np
        frame = _make_desk_frame(np, 480, 640)
        obj_model = _FakeObjModel(
            full_boxes=[([60, 40, 180, 260], 0, 0.90), ([80, 200, 110, 230], 67, 0.60)],
            crop_boxes=[([5, 5, 90, 90], 0, 0.95), ([15, 25, 45, 55], 67, 0.72)],
        )
        cfg = dict(runtime.load_config('realtime'))
        aux_ctx = realtime._build_session_alert_and_object_ctx(
            cfg, None, object_model=obj_model, object_weights_path='E:/Mo_Hinh_Train/01_code/models/pretrained/yolo11n.pt',
            object_class_map={0: 'person', 67: 'cell phone', 73: 'book'},
            object_conf=0.25, object_every_n_calls=1, object_detector_mode='on',
            object_device_profile='exam_clean', object_roi_crop=True, options={'imgsz': 416, 'iou': 0.45, 'conf': 0.35},
        )
        ctx = {'options': {'imgsz': 416, 'iou': 0.45, 'conf': 0.35}, 'cfg': cfg, 'stats': realtime._new_match_stats(None, 2.0), 'stats_lock': aux_ctx['object_state_lock'], **aux_ctx}
        # Calls 0..4: call 0 = full, calls 1..3 = ROI crop, call 4 = full refresh
        for idx in range(5):
            objs, fresh = realtime._run_aux_object_step(ctx, frame, idx + 1, float(idx) * 0.5, (480, 640), seed_boxes=[])
            self.assertTrue(fresh)
            if idx in (1, 2, 3):
                persons = [o for o in objs if o['class_name'] == 'person']
                # F6: crop-derived person [5,5,90,90] dropped; cached full-frame person [60,40,180,260] preserved
                self.assertEqual(len(persons), 1)
                self.assertEqual(persons[0]['xyxy'], [60, 40, 180, 260])
                self.assertTrue(obj_model.calls[-1]['is_batch'])
                self.assertEqual(obj_model.calls[-1]['kwargs']['imgsz'], object_roi.ROI_IMGSZ)
            else:
                self.assertFalse(obj_model.calls[-1]['is_batch'])
        self.assertEqual((ctx['full_frame_calls'], ctx['roi_calls']), (2, 3))

    def test_paper_v3_r1_border_touch_and_r3_far_above_anchor(self):
        exam = {'xyxy': [180.0, 260.0, 420.0, 430.0], 'confidence': 0.90}
        border_fp = {'xyxy': [0.0, 300.0, 70.0, 360.0], 'confidence': 0.85}
        far_above_fp = {'xyxy': [240.0, 120.0, 320.0, 170.0], 'confidence': 0.85}
        true_crib = {'xyxy': [450.0, 310.0, 520.0, 370.0], 'confidence': 0.85}
        out = paper_monitor.classify_paper_candidates([exam, border_fp, far_above_fp, true_crib], (480, 640))
        smalls = [d for d in out if d['class_name'] == paper_monitor.SMALL_PAPER_CLASS]
        self.assertEqual(len(smalls), 1)
        self.assertEqual(smalls[0]['xyxy'], true_crib['xyxy'])

    def test_paper_v3_r2_gated_under_desk_roi_suppresses_white_desk_but_keeps_single_edge_sheet(self):
        roi = [0.05, 0.40, 0.95, 1.0]
        # White laminate desk filling >=2 edges of ROI (area_ratio ~0.40 <= 0.48) -> small suppressed by R2
        desk_surface = {'xyxy': [33.0, 260.0, 607.0, 476.0], 'confidence': 0.92}
        noise_patch = {'xyxy': [260.0, 300.0, 340.0, 360.0], 'confidence': 0.85}
        out_desk = paper_monitor.classify_paper_candidates([desk_surface, noise_patch], (480, 640), desk_roi=roi)
        self.assertEqual([d['class_name'] for d in out_desk], [paper_monitor.EXAM_PAPER_CLASS])
        # Close webcam exam sheet touching ONLY bottom edge + true separate crib -> crib preserved!
        single_edge_sheet = {'xyxy': [160.0, 290.0, 380.0, 478.0], 'confidence': 0.92}
        crib = {'xyxy': [420.0, 340.0, 490.0, 405.0], 'confidence': 0.88}
        out_sheet = paper_monitor.classify_paper_candidates([single_edge_sheet, crib], (480, 640), desk_roi=roi)
        self.assertEqual([d['class_name'] for d in out_sheet], [paper_monitor.EXAM_PAPER_CLASS, paper_monitor.SMALL_PAPER_CLASS])

    def test_paper_v3_occluded_exam_sheet_split_rejected_while_separate_crib_alerts(self):
        import cv2
        import numpy as np
        # 1. Horizontal dark arm splitting one exam sheet into two aligned bright pieces -> 0 small_paper_suspect
        frame = _make_desk_frame(np, 480, 640, bg=50)
        cv2.rectangle(frame, (170, 220), (430, 420), (242, 242, 242), -1)
        cv2.rectangle(frame, (150, 275), (450, 315), (45, 55, 70), -1)  # dark arm/sleeve
        out_split = paper_monitor.detect_paper_sheets(frame)
        self.assertEqual([d['class_name'] for d in out_split], [paper_monitor.EXAM_PAPER_CLASS])
        # 2. Add a separate true crib note next to the occluded exam sheet -> 1 small_paper_suspect
        cv2.rectangle(frame, (475, 320), (545, 385), (240, 240, 240), -1)
        out_with_crib = paper_monitor.detect_paper_sheets(frame)
        smalls = [d for d in out_with_crib if d['class_name'] == paper_monitor.SMALL_PAPER_CLASS]
        self.assertEqual(len(smalls), 1)

    def test_paper_v3_desk_roi_filters_outside_strip_on_heuristic_and_yolo(self):
        import cv2
        import numpy as np
        frame = _make_desk_frame(np, 480, 640, bg=50)
        cv2.rectangle(frame, (180, 250), (410, 420), (242, 242, 242), -1)  # exam sheet inside ROI
        cv2.rectangle(frame, (460, 220), (530, 275), (242, 242, 242), -1)  # bright strip outside desk_roi y>=0.52
        roi = '0.05,0.52,0.95,1.0'
        out = paper_monitor.detect_paper_sheets(frame, desk_roi=roi)
        self.assertEqual([d['class_name'] for d in out], [paper_monitor.EXAM_PAPER_CLASS])
        yolo_out = paper_monitor.detect_paper_sheets(
            frame,
            object_boxes=[
                {'xyxy': [460, 100, 530, 160], 'class_id': 901, 'class_name': 'cheat_sheet', 'confidence': 0.9},
                {'xyxy': [460, 320, 530, 380], 'class_id': 901, 'class_name': 'cheat_sheet', 'confidence': 0.9},
            ],
            desk_roi=roi,
        )
        smalls = [d for d in yolo_out if d['class_name'] == paper_monitor.SMALL_PAPER_CLASS]
        self.assertEqual(len(smalls), 1)
        self.assertEqual(smalls[0]['xyxy'], [460.0, 320.0, 530.0, 380.0])

    def test_offline_frames_applies_aux_class_conf_desk_roi_and_records_session_fields(self):
        import numpy as np
        frames = [_make_desk_frame(np, 480, 640) for _ in range(3)]
        res = realtime.run_offline_frames(
            frames,
            predictor=lambda f, fid, st: [],
            object_predictor=lambda f, fid, st: [
                {'xyxy': [20, 20, 60, 60], 'class_id': 65, 'class_name': 'remote', 'confidence': 0.35},
                {'xyxy': [20, 20, 60, 60], 'class_id': 67, 'class_name': 'cell phone', 'confidence': 0.24},
                {'xyxy': [20, 20, 80, 80], 'class_id': 901, 'class_name': 'small_paper_suspect', 'confidence': 0.90},
            ],
            class_conf='remote=0.45,cell_phone=0.22',
            desk_roi='0.05,0.45,0.95,1.0',
            object_roi_crop=True,
            render=False,
            write_session=True,
            alert_config={'alert_confirm_frames': 2, 'alert_confirm_seconds': 0.0, 'save_alert_evidence': False},
        )
        stats = res['stats']
        self.assertEqual(stats['desk_roi'], [0.05, 0.45, 0.95, 1.0])
        self.assertTrue(stats['object_roi_crop'])
        self.assertNotIn('remote', stats['object_detections_per_class'])
        self.assertEqual(stats['object_detections_per_class'].get('cell phone'), 3)
        self.assertEqual(stats['paper_detections_per_class'][paper_monitor.SMALL_PAPER_CLASS], 0)
        saved = json.loads(Path(res['session_path']).read_text(encoding='utf-8'))
        self.assertEqual(saved['desk_roi'], [0.05, 0.45, 0.95, 1.0])
        self.assertTrue(saved['object_roi_crop'])

    def test_user_main_forwards_wave3_cli_flags(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location('user_main_w3_test', _WORKSPACE_ROOT / '03_user' / 'main.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        parsed = mod.build_parser().parse_args([
            'camera', '--camera', '0', '--device-profile', 'exam_clean',
            '--object-roi-crop', 'on', '--desk-roi', '0.05,0.40,0.95,1.0',
            '--class-conf', 'passingNotes=0.25,remote=0.45',
        ])
        forwarded = mod._realtime_cli_args(parsed)
        for pair in (
            ('--device-profile', 'exam_clean'),
            ('--object-roi-crop', 'on'),
            ('--desk-roi', '0.05,0.40,0.95,1.0'),
            ('--class-conf', 'passingNotes=0.25,remote=0.45'),
        ):
            idx = forwarded.index(pair[0])
            self.assertEqual(forwarded[idx + 1], pair[1])

    def test_wp5_launcher_ascii_and_run_authorized_training_hook_preserved(self):
        cmd_bytes = (_WORKSPACE_ROOT / 'MO_DEMO_CAMERA_AI.cmd').read_bytes()
        self.assertTrue(all(b <= 127 for b in cmd_bytes))
        cmd_text = cmd_bytes.decode('ascii')
        self.assertIn(':collect_extra', cmd_text)
        self.assertIn('shift', cmd_text)
        self.assertIn('exam_clean', cmd_text)
        self.assertIn('--desk-roi', cmd_text)
        self.assertIn('--object-roi-crop', cmd_text)
        rat_path = _WORKSPACE_ROOT / '01_code/outputs/finetune_stable_20261126_073734_UTC/run_authorized_training.py'
        line26 = rat_path.read_text(encoding='utf-8').splitlines()[25]
        self.assertIn('from core import models', line26)
        self.assertIn('# noqa: F401', line26)

    def test_paper_v3_diagonal_sleeve_split_and_default_config_keys(self):
        import cv2
        import numpy as np
        frame = _make_desk_frame(np, 480, 640, bg=50)
        cv2.rectangle(frame, (170, 210), (430, 420), (242, 242, 242), -1)
        # Diagonal dark sleeve splitting the exam sheet into two bright halves
        cv2.line(frame, (150, 240), (450, 390), (40, 45, 55), 34)
        out_diag = paper_monitor.detect_paper_sheets(frame)
        self.assertEqual([d['class_name'] for d in out_diag], [paper_monitor.EXAM_PAPER_CLASS])
        # Separate crib note next to diagonally occluded sheet still alerts
        cv2.rectangle(frame, (480, 310), (545, 375), (240, 240, 240), -1)
        out_diag_crib = paper_monitor.detect_paper_sheets(frame)
        self.assertEqual(
            [d['class_name'] for d in out_diag_crib],
            [paper_monitor.EXAM_PAPER_CLASS, paper_monitor.SMALL_PAPER_CLASS],
        )
        self.assertEqual(len(paper_monitor.DEFAULT_PAPER_CONFIG), 9)

    def test_live_session_payload_records_wave3_roi_and_desk_roi_observability(self):
        cfg = dict(runtime.load_config('realtime'))
        aux_ctx = realtime._build_session_alert_and_object_ctx(
            cfg, None, object_model=_FakeObjModel([], []),
            object_weights_path='E:/Mo_Hinh_Train/01_code/models/pretrained/yolo11n.pt',
            object_class_map={0: 'person', 67: 'cell phone', 73: 'book'},
            object_conf=0.25, object_every_n_calls=3, object_detector_mode='on',
            object_device_profile='exam_clean', paper_detector_enabled=True,
            object_roi_crop=True, desk_roi='0.05,0.40,0.95,1.0',
            options={'imgsz': 416, 'iou': 0.45, 'conf': 0.35},
        )
        aux_ctx['roi_calls'] = 3
        aux_ctx['full_frame_calls'] = 2
        ctx = {
            'cfg': cfg, 'options': {'imgsz': 416, 'iou': 0.45, 'conf': 0.35},
            'is_backup_video': True, 'source_mode': 'backup_video', 'source_label': 'E:/demo.avi',
            'weights_path': 'E:/model.pt', 'capture_factory': None,
            'temporal_filter': realtime.TemporalBehaviorFilter(1, 4),
            **aux_ctx,
        }
        stats = realtime._new_match_stats(None, 2.0)
        alert_summary, confirmed = aux_ctx['alert_engine'].build_alert_summary()
        payload = realtime._build_final_session_payload(ctx, [], stats, 1.0, None, None, alert_summary, confirmed)
        self.assertEqual(payload['desk_roi'], [0.05, 0.4, 0.95, 1.0])
        self.assertTrue(payload['object_roi_crop'])
        self.assertEqual(payload['object_detector']['device_profile'], 'exam_clean')
        self.assertTrue(payload['object_detector']['roi_crop'])
        self.assertEqual(payload['object_detector']['roi_calls'], 3)
        self.assertEqual(payload['object_detector']['full_frame_calls'], 2)
        self.assertEqual(payload['paper_detector']['desk_roi'], [0.05, 0.4, 0.95, 1.0])


if __name__ == '__main__':
    unittest.main()
