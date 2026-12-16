"""Wave 6 unit tests for MM-RED-3of4 sequential detector and proactive desk module."""
import ast
from pathlib import Path
import random
import subprocess
import sys
import tokenize
import unittest

import numpy as np

_WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
_USER_DIR = str(_WORKSPACE_ROOT / '03_user')
if _USER_DIR not in sys.path:
    sys.path.insert(0, _USER_DIR)

from camera import mm_red
from camera import proactive_desk

_MM_RED_PATH = _WORKSPACE_ROOT / '03_user' / 'camera' / 'mm_red.py'
_PROACTIVE_PATH = _WORKSPACE_ROOT / '03_user' / 'camera' / 'proactive_desk.py'


def _assert_ponytail_clean(test_case, file_path, max_fn_lines=65):
    source = file_path.read_text(encoding='utf-8')
    tree = ast.parse(source, filename=str(file_path))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            span = (node.end_lineno or node.lineno) - node.lineno + 1
            test_case.assertLessEqual(
                span, max_fn_lines,
                f'{file_path.name}:{node.name} is {span}L (limit {max_fn_lines}L)',
            )
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Lambda):
            test_case.fail(f'E731 lambda assignment in {file_path.name}:{node.lineno}')
    with file_path.open('rb') as fh:
        for tok in tokenize.tokenize(fh.readline):
            if tok.type == tokenize.OP and tok.string == ';':
                test_case.fail(f'Semicolon statement in {file_path.name}:{tok.start[0]}')


class TestWave6ImportSafetyAndStyle(unittest.TestCase):
    """Verify IMPORT_SAFE heavy=[] and Ponytail compliance for both Wave 6 modules."""

    def _assert_import_safe(self, module_name):
        lines = [
            'import json',
            'import sys',
            f'sys.path.insert(0, {str(_WORKSPACE_ROOT / "03_user")!r})',
            f'import {module_name}',
            'heavy = [m for m in ("cv2", "numpy", "torch", "ultralytics") if m in sys.modules]',
            'print(json.dumps(heavy))',
        ]
        proc = subprocess.run(
            [sys.executable, '-B', '-c', '\n'.join(lines)],
            capture_output=True,
            text=True,
            timeout=20,
            check=True,
        )
        self.assertEqual(proc.stdout.strip(), '[]', proc.stderr)

    def test_mm_red_import_safe_zero_heavy(self):
        self._assert_import_safe('camera.mm_red')

    def test_proactive_desk_import_safe_zero_heavy(self):
        self._assert_import_safe('camera.proactive_desk')

    def test_ponytail_clean_on_both_modules(self):
        _assert_ponytail_clean(self, _MM_RED_PATH, max_fn_lines=65)
        _assert_ponytail_clean(self, _PROACTIVE_PATH, max_fn_lines=65)


class TestMmRedMathBounds(unittest.TestCase):
    """Verify Theorem 1 (m-consec) and Theorem 1' (3-of-4) minimax bounds & guards."""

    def test_compute_q_sup_m_p0_003_matches_closed_form(self):
        q_sup, rho_star = mm_red.compute_q_sup_m(0.03, m=3)
        self.assertAlmostEqual(q_sup, 0.0045819015, places=6)
        self.assertAlmostEqual(rho_star, 0.65635739, places=5)
        self.assertAlmostEqual(mm_red.phi_m_markov(0.03, rho_star, m=3), q_sup, places=10)

    def test_compute_q_sup_m_dominates_all_rho(self):
        q_sup, _ = mm_red.compute_q_sup_m(0.05, m=3)
        for idx in range(1000):
            rho = idx / 1000.0
            self.assertLessEqual(mm_red.phi_m_markov(0.05, rho, m=3), q_sup + 1e-12)

    def test_compute_q_sup_m_enforces_domain_guard(self):
        with self.assertRaises(ValueError):
            mm_red.compute_q_sup_m(0.0, m=3)
        with self.assertRaises(ValueError):
            mm_red.compute_q_sup_m(2.0 / 3.0, m=3)
        with self.assertRaises(ValueError):
            mm_red.compute_q_sup_m(0.5, m=2)
        with self.assertRaises(ValueError):
            mm_red.compute_q_sup_m(0.1, m=1)

    def test_compute_q_sup_3of4_p0_003_and_overhead(self):
        q3, _ = mm_red.compute_q_sup_m(0.03, m=3)
        q34, rho34 = mm_red.compute_q_sup_3of4(0.03, grid_steps=2000)
        self.assertAlmostEqual(q34, 0.004630, places=5)
        self.assertAlmostEqual(rho34, 0.6503, places=3)
        rel_overhead_pct = 100.0 * (q34 / q3 - 1.0)
        self.assertGreater(rel_overhead_pct, 0.9)
        self.assertLess(rel_overhead_pct, 1.2)

    def test_compute_q_sup_3of4_dominates_grid_and_enforces_domain(self):
        q34, _ = mm_red.compute_q_sup_3of4(0.05, grid_steps=2000)
        self.assertAlmostEqual(q34, 0.007939, places=5)
        for idx in range(1000):
            rho = idx / 1000.0
            self.assertLessEqual(mm_red.phi_3of4_markov(0.05, rho), q34 + 1e-9)
        with self.assertRaises(ValueError):
            mm_red.compute_q_sup_3of4(0.0)
        with self.assertRaises(ValueError):
            mm_red.compute_q_sup_3of4(0.5)
        with self.assertRaises(ValueError):
            mm_red.compute_q_sup_3of4(0.03, grid_steps=50)

    def test_validate_mm_red_config_defaults_and_rejects_invalid(self):
        cfg = mm_red.validate_mm_red_config()
        self.assertEqual(cfg['p0_bound'], 0.03)
        self.assertEqual(cfg['g_ref'], 6)
        self.assertEqual(cfg['threshold_a'], 47424.0)
        self.assertEqual(cfg['q1_grid'], (0.009, 0.018, 0.035, 0.070))
        self.assertEqual(cfg['cooldown_seconds'], 10.0)
        self.assertEqual(cfg['max_trace_points'], 3600)
        self.assertEqual(
            cfg['monitored_classes'],
            ('backwardMove', 'leftSideMove', 'passingNotes', 'rightSideMove', 'cell phone'),
        )
        with self.assertRaises(ValueError):
            mm_red.validate_mm_red_config({'unknown_key': 1})
        with self.assertRaises(ValueError):
            mm_red.validate_mm_red_config({'q1_grid': (0.001, 0.02)})
        with self.assertRaises(ValueError):
            mm_red.validate_mm_red_config({'g_ref': 0})


class TestMmRed3of4Detector(unittest.TestCase):
    """Verify 3-of-4 state machine, refractory gate, class freezing, and alerts."""

    def _run_binary_stream(self, detector, tid, cls_name, bits, start_ts=0.0, dt=0.125):
        events = []
        for idx, bit in enumerate(bits):
            active = {(tid, cls_name): {'bbox_xyxy': [10, 20, 110, 220], 'confidence': 0.8}} if bit else {}
            ev = detector.update(
                active,
                now=start_ts + idx * dt,
                frame_id=idx,
                evaluated_classes=(cls_name,),
            )
            events.extend(ev)
        return events

    def test_three_of_four_winning_paths_and_early_fail(self):
        for pattern in ([1, 1, 1], [1, 1, 0, 1], [1, 0, 1, 1]):
            det = mm_red.MMRed3of4Detector({'threshold_a': 1e9})
            self._run_binary_stream(det, 'P1', 'rightSideMove', pattern)
            self.assertEqual(det.summary()['renewal_hits_total'], 1, f'pattern={pattern}')
        for fail_pattern in ([1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 0]):
            det = mm_red.MMRed3of4Detector({'threshold_a': 1e9})
            self._run_binary_stream(det, 'P1', 'rightSideMove', fail_pattern)
            self.assertEqual(det.summary()['renewal_hits_total'], 0, f'fail_pattern={fail_pattern}')
            self.assertEqual(det.summary()['renewal_trials_total'], 1, f'fail_pattern={fail_pattern}')

    def test_refractory_gate_blocks_short_flicker(self):
        det = mm_red.MMRed3of4Detector({'g_ref': 6, 'threshold_a': 47424.0})
        stream = []
        for _ in range(40):
            stream.extend([1, 1, 1, 0, 0, 0])
        events = self._run_binary_stream(det, 'P1', 'rightSideMove', stream)
        self.assertEqual(events, [])
        self.assertEqual(det.summary()['renewal_hits_total'], 1)

    def test_evasive_periodic_micro_peeks_trigger_alert(self):
        det = mm_red.MMRed3of4Detector()
        stream = []
        for _ in range(18):
            stream.extend([0] * 60)
            stream.extend([1, 1, 0, 1])
        events = self._run_binary_stream(det, 'P1', 'rightSideMove', stream)
        self.assertGreaterEqual(len(events), 1)
        ev = events[0]
        self.assertEqual(ev['event_type'], 'EVASIVE_PERIODIC_ALERT')
        self.assertEqual(ev['channel'], 'channel_2_mm_red_3of4')
        self.assertEqual(ev['alert_id'], 'EVASIVE-0001')
        self.assertEqual(ev['track_id'], 'P1')
        self.assertEqual(ev['class_name'], 'rightSideMove')
        self.assertEqual(ev['label_vi'], 'Quay phai')
        self.assertGreaterEqual(ev['m_mix'], 47424.0)
        self.assertIsNone(ev['evidence_hud_path'])
        self.assertIsNone(ev['evidence_raw_path'])

    def test_evaluated_classes_freezes_cell_phone_when_aux_skipped(self):
        det = mm_red.MMRed3of4Detector({'threshold_a': 1e9})
        det.update({('P1', 'cell phone')}, now=1.0, frame_id=1, evaluated_classes=('cell phone',))
        det.update({('P1', 'cell phone')}, now=1.5, frame_id=2, evaluated_classes=('cell phone',))
        for idx in range(3, 53):
            det.update(
                set(),
                now=1.5 + idx * 0.125,
                frame_id=idx,
                evaluated_classes=('backwardMove', 'leftSideMove', 'passingNotes', 'rightSideMove'),
            )
        self.assertEqual(det.summary()['renewal_hits_total'], 0)
        det.update({('P1', 'cell phone')}, now=10.0, frame_id=53, evaluated_classes=('cell phone',))
        self.assertEqual(det.summary()['renewal_hits_total'], 1)

    def test_extra_evaluated_pairs_steps_only_scanned_seat(self):
        det = mm_red.MMRed3of4Detector({'threshold_a': 1e9})
        det.update(
            {('P1', 'cell phone'), ('P2', 'cell phone')},
            now=1.0, frame_id=1, evaluated_classes=('cell phone',),
        )
        det.update(
            {('P1', 'cell phone'), ('P2', 'cell phone')},
            now=1.5, frame_id=2, evaluated_classes=('cell phone',),
        )
        det.update(
            set(),
            now=2.0, frame_id=3,
            evaluated_classes=('rightSideMove',),
            extra_evaluated_pairs=(('P2', 'cell phone'),),
        )
        det.update(
            set(),
            now=2.5, frame_id=4,
            evaluated_classes=('rightSideMove',),
            extra_evaluated_pairs=(('P2', 'cell phone'),),
        )
        det.update(
            {('P1', 'cell phone')},
            now=3.0, frame_id=5,
            evaluated_classes=('rightSideMove',),
            extra_evaluated_pairs=(('P1', 'cell phone'),),
        )
        self.assertEqual(det.summary()['renewal_hits_total'], 1)
        self.assertEqual(det.summary()['renewal_trials_total'], 2)

    def test_cooldown_suppression_pause_shift_and_evidence_attach(self):
        det = mm_red.MMRed3of4Detector({'threshold_a': 50.0, 'cooldown_seconds': 20.0})
        stream = [1, 1, 1] + [0] * 6 + [1, 1, 1] + [0] * 6 + [1, 1, 1] + [0] * 6 + [1, 1, 1]
        events = self._run_binary_stream(det, 'P1', 'leftSideMove', stream, start_ts=0.0, dt=0.1)
        self.assertEqual(len(events), 1)
        self.assertGreaterEqual(det.summary()['cooldown_suppressed_total'], 1)
        det.attach_evidence_record(
            events[0]['alert_id'],
            {'alert_id': events[0]['alert_id'], 'raw_path': 'r.jpg', 'hud_path': 'h.jpg'},
        )
        self.assertEqual(len(det.get_evidence_records()), 1)
        summ = det.summary()
        self.assertTrue(summ['enabled'])
        self.assertEqual(summ['evidence_pairs_saved'], 1)
        self.assertEqual(summ['events'][0]['evidence_hud_path'], 'h.jpg')
        det.shift_pause_offset(5.0)
        det.clear_state()
        self.assertEqual(det.summary()['tracked_pairs_total'], 0)
        self.assertEqual(det.summary()['alerts_total'], 1)

    def test_hud_status_and_bounded_frame_trace(self):
        det = mm_red.MMRed3of4Detector({'threshold_a': 100.0, 'max_trace_points': 15})
        events = self._run_binary_stream(
            det, 'P2', 'rightSideMove',
            [1, 1, 1] + [0] * 6 + [1, 1, 1] + [0] * 6 + [1, 1, 1],
            start_ts=10.0, dt=0.1,
        )
        self.assertEqual(len(det.get_frame_trace()), 15)
        self.assertEqual(det.summary(include_trace=True)['trace_points_recorded'], 15)
        self.assertIn('frame_trace', det.summary(include_trace=True))
        self.assertNotIn('frame_trace', det.summary(include_trace=False))
        self.assertTrue(len(events) >= 1)
        alert_ts = events[0]['timestamp_monotonic']
        hud_hot = det.get_hud_status(now=alert_ts + 1.0, alert_flash_seconds=4.0)
        self.assertTrue(hud_hot['active_alert'])
        self.assertEqual(hud_hot['alert_badge_text'], 'CHU KY LIEC (MM-RED)')
        self.assertEqual(hud_hot['top_progress_pct'], 100)
        hud_after = det.get_hud_status(now=alert_ts + 6.0, alert_flash_seconds=4.0)
        self.assertFalse(hud_after['active_alert'])
        self.assertIsNone(hud_after['alert_badge_text'])
        self.assertIsInstance(hud_after['track_max_progress'], dict)

    def test_markov1_worst_case_null_stays_controlled(self):
        rng = random.Random(20261209)
        p0 = 0.03
        _, rho_star = mm_red.compute_q_sup_3of4(p0)
        q01 = p0 * (1.0 - rho_star)
        q11 = p0 + rho_star * (1.0 - p0)
        det = mm_red.MMRed3of4Detector()
        state = 0
        alerts = 0
        for idx in range(1200):
            state = 1 if rng.random() < (q11 if state else q01) else 0
            active = {('P1', 'rightSideMove')} if state else set()
            alerts += len(det.update(active, now=idx * 0.125, frame_id=idx, evaluated_classes=('rightSideMove',)))
        self.assertEqual(alerts, 0)


class TestProactiveDeskCropAndPaperVeto(unittest.TestCase):
    """Verify locked class 67, G2_torso90 cropper, and Paper-Veto filter."""

    def test_proactive_class_id_locked_67_never_73(self):
        self.assertEqual(proactive_desk.PROACTIVE_CELL_PHONE_CLASS_ID, 67)
        self.assertEqual(proactive_desk.PROACTIVE_ALLOWED_CLASS_IDS, (67,))
        self.assertNotIn(73, proactive_desk.PROACTIVE_ALLOWED_CLASS_IDS)

    def test_build_torso90_desk_crop_clamping_and_edge_cases(self):
        crop = proactive_desk.build_torso90_desk_crop((720, 1280, 3), [500, 100, 700, 500])
        self.assertIsNotNone(crop)
        x1, y1, x2, y2 = crop
        self.assertGreaterEqual(x1, 0)
        self.assertGreaterEqual(y1, 0)
        self.assertLessEqual(x2, 1280)
        self.assertLessEqual(y2, 720)
        self.assertEqual(x2 - x1, y2 - y1)
        self.assertGreaterEqual(x2 - x1, 224)
        self.assertLessEqual(x2 - x1, 416)

        corner = proactive_desk.build_torso90_desk_crop((480, 640), [0, 0, 80, 160])
        self.assertEqual(corner[0], 0)
        self.assertEqual(corner[2] - corner[0], 224)

        small_frame = proactive_desk.build_torso90_desk_crop((180, 200), [20, 20, 120, 150])
        self.assertEqual(small_frame, [0, 0, 200, 180])

        self.assertIsNone(proactive_desk.build_torso90_desk_crop((0, 640), [10, 10, 50, 50]))
        self.assertIsNone(proactive_desk.build_torso90_desk_crop((480, 640), [50, 50, 10, 10]))

    def test_paper_veto_blocks_low_conf_white_paper(self):
        frame = np.full((240, 320, 3), 235, dtype=np.uint8)
        vetoed, stats = proactive_desk.is_paper_veto_detection(frame, [40, 40, 160, 160], conf=0.35)
        self.assertTrue(vetoed)
        self.assertEqual(stats['veto_reason'], 'bright_low_sat_paper')
        self.assertGreaterEqual(stats['bright_low_sat_ratio'], 0.99)
        self.assertLessEqual(stats['mean_grad'], 1.0)

    def test_paper_veto_preserves_dark_phone_and_high_conf_and_textured(self):
        dark_phone = np.full((240, 320, 3), 30, dtype=np.uint8)
        vetoed_dark, _ = proactive_desk.is_paper_veto_detection(dark_phone, [40, 40, 140, 180], conf=0.30)
        self.assertFalse(vetoed_dark)

        white_frame = np.full((240, 320, 3), 240, dtype=np.uint8)
        vetoed_hi, stats_hi = proactive_desk.is_paper_veto_detection(white_frame, [40, 40, 140, 180], conf=0.60)
        self.assertFalse(vetoed_hi)
        self.assertTrue(stats_hi.get('skipped_high_conf'))

        textured = np.full((240, 320, 3), 240, dtype=np.uint8)
        for row in range(40, 160, 8):
            textured[row:row + 4, 40:160] = 40
        vetoed_tex, stats_tex = proactive_desk.is_paper_veto_detection(textured, [40, 40, 160, 160], conf=0.35)
        self.assertFalse(vetoed_tex)
        self.assertGreaterEqual(stats_tex['bright_low_sat_ratio'], 0.45)
        self.assertGreater(stats_tex['mean_grad'], 30.0)

    def test_paper_veto_handles_invalid_roi_safely(self):
        stats = proactive_desk.compute_paper_veto_stats(None, [10, 10, 50, 50])
        self.assertFalse(stats['valid'])
        tiny = np.zeros((100, 100, 3), dtype=np.uint8)
        vetoed, _ = proactive_desk.is_paper_veto_detection(tiny, [10, 10, 10.5, 10.5], conf=0.3)
        self.assertFalse(vetoed)


class TestProactiveSeatSchedulerAndCpuGovernor(unittest.TestCase):
    """Verify fair K=1 seat rotation and closed-loop EMA CPU budget governor."""

    def test_seat_scheduler_rotates_fairly_across_all_seats(self):
        sched = proactive_desk.ProactiveSeatScheduler(max_crops_per_turn=1)
        tracks = [
            {'track_id': 'P1', 'xyxy': [50, 50, 200, 300]},
            {'track_id': 'P2', 'xyxy': [250, 50, 400, 300]},
            {'track_id': 'P3', 'xyxy': [450, 50, 600, 300]},
        ]
        picked = []
        for turn in range(6):
            chosen = sched.select_seats(tracks, now=float(turn), frame_shape=(480, 640))
            self.assertEqual(len(chosen), 1)
            self.assertIsNotNone(chosen[0]['crop_rect'])
            picked.append(chosen[0]['track_id'])
        self.assertEqual(set(picked[:3]), {'P1', 'P2', 'P3'})
        self.assertEqual(set(picked[3:6]), {'P1', 'P2', 'P3'})
        sched.record_outcome(phones_detected=1, paper_vetoed=2)
        summ = sched.summary()
        self.assertTrue(summ['enabled'])
        self.assertEqual(summ['proactive_class_ids'], [67])
        self.assertEqual(summ['phones_detected_total'], 1)
        self.assertEqual(summ['paper_vetoed_total'], 2)
        self.assertEqual(summ['unique_seats_scanned'], 3)

    def test_seat_scheduler_prioritizes_mm_red_progress_and_respects_revisit(self):
        sched = proactive_desk.ProactiveSeatScheduler(max_crops_per_turn=1, min_revisit_seconds=2.0)
        tracks = [
            {'track_id': 'P1', 'xyxy': [50, 50, 200, 300]},
            {'track_id': 'P2', 'xyxy': [250, 50, 400, 300]},
        ]
        first = sched.select_seats(tracks, now=1.0, mm_red_progress={'P1': 0.0, 'P2': 0.85})
        self.assertEqual(first[0]['track_id'], 'P2')
        second = sched.select_seats(tracks, now=1.5, mm_red_progress={'P1': 0.0, 'P2': 0.95})
        self.assertEqual(second[0]['track_id'], 'P1')
        blocked = sched.select_seats(tracks, now=2.0, mm_red_progress={'P1': 0.0, 'P2': 0.95})
        self.assertEqual(blocked, [])
        sched.reset()
        after_reset = sched.select_seats(tracks, now=2.1, mm_red_progress={'P1': 0.0, 'P2': 0.95})
        self.assertEqual(after_reset[0]['track_id'], 'P2')

    def test_cpu_governor_normal_shed_throttle_and_hysteresis_recovery(self):
        gov = proactive_desk.ClosedLoopCpuGovernor(
            budget_ms=70.0, alpha=0.50, base_every_n=3, throttled_every_n=4,
        )
        self.assertEqual(gov.get_state()['mode'], 'normal')
        allow, every_n, st = gov.update(55.0)
        self.assertTrue(allow)
        self.assertEqual(every_n, 3)
        self.assertEqual(st['mode'], 'normal')

        allow, every_n, st = gov.update(95.0)
        self.assertFalse(allow)
        self.assertEqual(every_n, 3)
        self.assertEqual(st['mode'], 'shed_proactive')

        allow, every_n, st = gov.update(100.0)
        self.assertFalse(allow)
        self.assertEqual(every_n, 4)
        self.assertEqual(st['mode'], 'throttled')

        allow, every_n, st = gov.update(45.0)
        self.assertFalse(allow)
        self.assertEqual(every_n, 3)
        self.assertEqual(st['mode'], 'shed_proactive')

        allow, every_n, st = gov.update(40.0)
        self.assertTrue(allow)
        self.assertEqual(every_n, 3)
        self.assertEqual(st['mode'], 'normal')

        summ = gov.summary()
        self.assertTrue(summ['enabled'])
        self.assertEqual(summ['final_mode'], 'normal')
        self.assertEqual(summ['updates_total'], 5)
        self.assertGreaterEqual(summ['throttled_total'], 1)
        self.assertGreaterEqual(summ['shed_proactive_total'], 1)


if __name__ == '__main__':
    unittest.main()
