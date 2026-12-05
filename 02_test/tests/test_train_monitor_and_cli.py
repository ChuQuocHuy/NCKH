"""Regression tests for core.train_monitor, train-status CLI, CODE-01..09 lock/guard, and CLI validation."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import types

from tests.support import FixtureCase
from core import runtime
from core import train_monitor
from core.runtime import CODE_DIR, TEST_DIR, USER_DIR, WORKSPACE_ROOT, CODE_RUNS_DIR, sha256
from scripts import train, train_status


SAMPLE_ARGS_OK = """task: detect
mode: train
model: E:\\Mo_Hinh_Train\\01_code\\models\\selected_5behaviors_20261022.pt
data: E:\\Mo_Hinh_Train\\04_datasets\\clean\\user_confirmed_1820_20261126_070836_UTC\\data.yaml
epochs: 30
patience: 5
batch: 2
imgsz: 416
cache: false
device: cpu
workers: 0
resume: false
amp: false
fliplr: 0.0
flipud: 0.0
mosaic: 0.0
mixup: 0.0
optimizer: AdamW
lr0: 0.0003
warmup_bias_lr: 0.0
warmup_epochs: 1.0
seed: 42
deterministic: true
"""

CSV_HEADER = (
    'epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,'
    'metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),'
    'val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0,lr/pg1,lr/pg2\n'
)

COMPACT_CSV_HEADER = (
    'epoch,time,train/box_loss,train/cls_loss,train/dfl_loss,'
    'metrics/precision(B),metrics/recall(B),metrics/mAP50(B),metrics/mAP50-95(B),'
    'val/box_loss,val/cls_loss,val/dfl_loss,lr/pg0\n'
)


def _write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [CSV_HEADER]
    for r in rows:
        lines.append(','.join(str(x) for x in r) + '\n')
    path.write_text(''.join(lines), encoding='utf-8')


class TrainMonitorCoreTests(FixtureCase):
    def _make_train_dir(self, parent, name, rows, *, args_text=SAMPLE_ARGS_OK, create_weights=True, mtime=None):
        tdir = parent / name
        fit = tdir / 'fit'
        (fit / 'weights').mkdir(parents=True, exist_ok=True)
        csv_path = fit / 'results.csv'
        _write_csv(csv_path, rows)
        args_path = fit / 'args.yaml'
        args_path.write_text(args_text, encoding='utf-8')
        if create_weights:
            (fit / 'weights' / 'best.pt').write_bytes(b'synthetic-best')
            (fit / 'weights' / 'last.pt').write_bytes(b'synthetic-last')
        if mtime is not None:
            ts = mtime.timestamp()
            for p in [csv_path, args_path, fit / 'weights' / 'best.pt', fit / 'weights' / 'last.pt']:
                if p.exists():
                    os.utime(p, (ts, ts))
        return tdir

    def _make_attempt_dir(self, parent, name, status_dict, *, mtime=None):
        adir = parent / name
        adir.mkdir(parents=True, exist_ok=True)
        st = adir / 'status.json'
        st.write_text(json.dumps(status_dict, indent=2), encoding='utf-8')
        if mtime is not None:
            ts = mtime.timestamp()
            os.utime(st, (ts, ts))
        return adir

    def test_import_train_monitor_and_train_status_has_no_side_effects(self):
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(CODE_DIR), str(TEST_DIR), str(USER_DIR)])
        code = (
            "import sys, os, socket, threading, importlib\n"
            "from unittest.mock import patch\n"
            "deny = lambda *a, **k: (_ for _ in ()).throw(AssertionError('Import side effect'))\n"
            "with patch.object(os, 'mkdir', deny), patch.object(threading.Thread, 'start', deny), "
            "patch.object(socket.socket, 'connect', deny):\n"
            "    importlib.import_module('core.train_monitor')\n"
            "    importlib.import_module('scripts.train_status')\n"
            "    importlib.import_module('core.quality_gate')\n"
            "assert not any(m in sys.modules for m in ['torch', 'cv2', 'ultralytics', 'yaml'])\n"
            "print('CLEAN_IMPORT')\n"
        )
        r = subprocess.run(
            [sys.executable, '-B', '-c', code],
            cwd=CODE_DIR,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn('CLEAN_IMPORT', r.stdout)

    def test_parse_results_csv_metrics_and_timing(self):
        csv_path = self.root / 'fit' / 'results.csv'
        _write_csv(csv_path, [
            (1, 250.0, 3.1, 3.7, 3.1, 0.02, 0.05, 0.01, 0.002, 2.9, 4.5, 3.7, 0.0003, 0.0003, 0.0003),
            (2, 520.0, 2.2, 2.1, 2.2, 0.04, 0.08, 0.03, 0.012, 2.7, 4.1, 3.4, 0.00029, 0.00029, 0.00029),
            (3, 810.0, 1.9, 1.8, 2.0, 0.05, 0.07, 0.025, 0.010, 2.8, 4.2, 3.5, 0.00028, 0.00028, 0.00028),
        ])
        parsed = train_monitor.parse_results_csv(csv_path)
        self.assertEqual(parsed['epochs_completed'], 3)
        self.assertEqual(parsed['latest_epoch'], 3)
        self.assertEqual(parsed['best_epoch_by_map50'], 2)
        self.assertEqual(parsed['best_epoch_by_map50_95'], 2)
        self.assertEqual(parsed['best_epoch_by_fitness'], 2)
        self.assertEqual(parsed['epochs_since_best_fitness'], 1)
        self.assertAlmostEqual(parsed['total_elapsed_seconds'], 810.0)
        self.assertAlmostEqual(parsed['avg_epoch_seconds'], 270.0)
        self.assertAlmostEqual(parsed['last_epoch_seconds'], 290.0)
        self.assertFalse(parsed['has_nonfinite_loss'])
        self.assertFalse(parsed['has_nonfinite_metric'])
        self.assertEqual(parsed['nonfinite_events'], [])

    def test_detects_nan_and_inf_losses(self):
        csv_path = self.root / 'nan_fit' / 'results.csv'
        _write_csv(csv_path, [
            (1, 200.0, 2.5, 2.1, 2.3, 0.05, 0.06, 0.02, 0.008, 2.4, 3.9, 3.2, 0.0003, 0.0003, 0.0003),
            (2, 410.0, 'nan', 'inf', 2.0, 0.0, 0.0, 0.0, 0.0, '-inf', 4.0, 3.1, 0.00029, 0.00029, 0.00029),
        ])
        parsed = train_monitor.parse_results_csv(csv_path)
        self.assertTrue(parsed['has_nonfinite_loss'])
        self.assertEqual(len(parsed['nonfinite_events']), 3)
        cols = {ev['column'] for ev in parsed['nonfinite_events']}
        self.assertEqual(cols, {'train/box_loss', 'train/cls_loss', 'val/box_loss'})

        tdir = self._make_train_dir(
            self.root / 'out_nan',
            'train_20261127_180000_000000_UTC',
            [
                (1, 200.0, 2.5, 2.1, 2.3, 0.05, 0.06, 0.02, 0.008, 2.4, 3.9, 3.2, 0.0003, 0.0003, 0.0003),
                (2, 410.0, 'NaN', 2.1, 2.0, 0.0, 0.0, 0.0, 0.0, 2.4, 4.0, 3.1, 0.00029, 0.00029, 0.00029),
            ],
        )
        report = train_monitor.inspect_training_run(tdir)
        self.assertTrue(report['has_nonfinite_loss'])
        self.assertEqual(report['health'], 'critical')
        self.assertIn('nonfinite_loss_detected', report['anomalies'])

    def test_args_yaml_policy_checks_detect_violations(self):
        ok_path = self.root / 'args_ok.yaml'
        ok_path.write_text(SAMPLE_ARGS_OK, encoding='utf-8')
        ok = train_monitor.parse_args_yaml(ok_path)
        self.assertTrue(ok['policy_passed'])
        self.assertEqual(ok['policy_violations'], [])

        bad_path = self.root / 'args_bad.yaml'
        bad_path.write_text(
            SAMPLE_ARGS_OK.replace('device: cpu', 'device: cuda:0')
            .replace('workers: 0', 'workers: 4')
            .replace('amp: false', 'amp: true')
            .replace('fliplr: 0.0', 'fliplr: 0.5'),
            encoding='utf-8',
        )
        bad = train_monitor.parse_args_yaml(bad_path)
        self.assertFalse(bad['policy_passed'])
        self.assertEqual(set(bad['policy_violations']), {'cpu_only', 'workers_zero', 'amp_false', 'no_fliplr'})

    def test_distinguishes_running_completed_early_stopped_interrupted_and_failed(self):
        now = datetime(2026, 11, 27, 20, 0, 0, tzinfo=timezone.utc)
        fresh = now - timedelta(minutes=2)
        old = now - timedelta(hours=2)

        # 1. Running
        out_running = self.root / 'case_running'
        self._make_attempt_dir(
            out_running,
            'finetune_attempt_20261127_185152_000000_UTC',
            {'phase': 'training', 'started_utc': '2026-11-27T18:51:52+00:00',
             'training_started_utc': '2026-11-27T18:52:21+00:00', 'epochs_max': 30, 'patience': 5, 'training_completed': False},
            mtime=fresh,
        )
        self._make_train_dir(
            out_running,
            'train_20261127_185247_000000_UTC',
            [(1, 250.0, 3.0, 3.0, 3.0, 0.02, 0.04, 0.01, 0.002, 2.9, 4.0, 3.5, 0.0003, 0.0003, 0.0003),
             (2, 510.0, 2.2, 2.0, 2.2, 0.04, 0.05, 0.02, 0.006, 2.8, 3.9, 3.4, 0.00029, 0.00029, 0.00029)],
            mtime=fresh,
        )
        s_run = train_monitor.inspect_outputs_dir(out_running, now_utc=now, include_process_scan=False)
        self.assertEqual(s_run['overall_state'], 'running')
        self.assertEqual(s_run['overall_health'], 'healthy')
        self.assertEqual(s_run['latest_run']['epochs_completed'], 2)
        self.assertEqual(s_run['latest_run']['epochs_max'], 30)
        self.assertIsNotNone(s_run['latest_run']['train_dir'])
        self.assertIsNotNone(s_run['latest_run']['eta_seconds'])

        # 2. Completed
        out_comp = self.root / 'case_completed'
        t_comp = self._make_train_dir(
            out_comp,
            'train_20261127_100000_000000_UTC',
            [(1, 100.0, 2.0, 2.0, 2.0, 0.1, 0.2, 0.10, 0.04, 2.0, 2.0, 2.0, 0.0003, 0.0003, 0.0003),
             (2, 200.0, 1.5, 1.5, 1.5, 0.2, 0.3, 0.15, 0.06, 1.8, 1.8, 1.8, 0.0002, 0.0002, 0.0002)],
            args_text=SAMPLE_ARGS_OK.replace('epochs: 30', 'epochs: 2'),
            mtime=old,
        )
        self._make_attempt_dir(
            out_comp,
            'finetune_attempt_20261127_095950_000000_UTC',
            {'phase': 'completed', 'epochs_max': 2, 'patience': 5, 'training_completed': True, 'training_run': str(t_comp)},
            mtime=old,
        )
        s_comp = train_monitor.inspect_outputs_dir(out_comp, now_utc=now, include_process_scan=False)
        self.assertEqual(s_comp['overall_state'], 'completed')
        self.assertEqual(s_comp['overall_health'], 'healthy')
        self.assertEqual(s_comp['latest_run']['progress_pct'], 100.0)

        # 3. Early stopped (explicit completion proof)
        out_es = self.root / 'case_early_stopped'
        es_rows = [
            (1, 100.0, 2.5, 2.5, 2.5, 0.1, 0.1, 0.05, 0.02, 2.5, 2.5, 2.5, 0.0003, 0.0003, 0.0003),
            (2, 200.0, 2.0, 2.0, 2.0, 0.2, 0.2, 0.12, 0.05, 2.0, 2.0, 2.0, 0.00029, 0.00029, 0.00029),
            (3, 300.0, 1.9, 1.9, 1.9, 0.1, 0.1, 0.08, 0.03, 2.1, 2.1, 2.1, 0.00028, 0.00028, 0.00028),
            (4, 400.0, 1.8, 1.8, 1.8, 0.1, 0.1, 0.07, 0.03, 2.2, 2.2, 2.2, 0.00027, 0.00027, 0.00027),
            (5, 500.0, 1.7, 1.7, 1.7, 0.1, 0.1, 0.06, 0.02, 2.3, 2.3, 2.3, 0.00026, 0.00026, 0.00026),
            (6, 600.0, 1.6, 1.6, 1.6, 0.1, 0.1, 0.05, 0.02, 2.4, 2.4, 2.4, 0.00025, 0.00025, 0.00025),
            (7, 700.0, 1.5, 1.5, 1.5, 0.1, 0.1, 0.05, 0.02, 2.5, 2.5, 2.5, 0.00024, 0.00024, 0.00024),
        ]
        t_es = self._make_train_dir(out_es, 'train_20261127_080000_000000_UTC', es_rows, mtime=old)
        self._make_attempt_dir(
            out_es,
            'finetune_attempt_20261127_075950_000000_UTC',
            {'phase': 'completed', 'epochs_max': 30, 'patience': 5, 'training_completed': True, 'training_run': str(t_es)},
            mtime=old,
        )
        s_es = train_monitor.inspect_outputs_dir(out_es, now_utc=now, include_process_scan=False)
        self.assertEqual(s_es['overall_state'], 'early_stopped')
        self.assertEqual(s_es['latest_run']['best_epoch_by_fitness'], 2)
        self.assertEqual(s_es['latest_run']['epochs_since_best'], 5)

        # 4. Interrupted
        out_int = self.root / 'case_interrupted'
        int_rows = [
            (1, 100.0, 2.5, 2.5, 2.5, 0.1, 0.1, 0.01, 0.002, 2.5, 2.5, 2.5, 0.0003, 0.0003, 0.0003),
            (2, 200.0, 2.2, 2.2, 2.2, 0.1, 0.1, 0.02, 0.005, 2.4, 2.4, 2.4, 0.00029, 0.00029, 0.00029),
            (3, 300.0, 2.0, 2.0, 2.0, 0.2, 0.2, 0.05, 0.015, 2.2, 2.2, 2.2, 0.00028, 0.00028, 0.00028),
            (4, 400.0, 1.9, 1.9, 1.9, 0.1, 0.1, 0.03, 0.010, 2.3, 2.3, 2.3, 0.00027, 0.00027, 0.00027),
            (5, 500.0, 1.8, 1.8, 1.8, 0.1, 0.1, 0.03, 0.009, 2.4, 2.4, 2.4, 0.00026, 0.00026, 0.00026),
            (6, 600.0, 1.7, 1.7, 1.7, 0.1, 0.1, 0.02, 0.008, 2.5, 2.5, 2.5, 0.00025, 0.00025, 0.00025),
            (7, 700.0, 1.6, 1.6, 1.6, 0.1, 0.1, 0.02, 0.007, 2.6, 2.6, 2.6, 0.00024, 0.00024, 0.00024),
        ]
        self._make_train_dir(out_int, 'train_20261126_163952_000000_UTC', int_rows, mtime=old)
        self._make_attempt_dir(
            out_int,
            'finetune_attempt_20261126_163930_000000_UTC',
            {'phase': 'training', 'started_utc': '2026-11-26T16:39:30+00:00',
             'training_started_utc': '2026-11-26T16:39:40+00:00', 'epochs_max': 30, 'patience': 5, 'training_completed': False},
            mtime=old,
        )
        s_int = train_monitor.inspect_outputs_dir(out_int, now_utc=now, include_process_scan=False)
        self.assertEqual(s_int['overall_state'], 'interrupted')
        self.assertEqual(s_int['overall_health'], 'warning')
        self.assertIn('run_interrupted_or_stale', s_int['latest_run']['anomalies'])

        # 5. Failed
        out_fail = self.root / 'case_failed'
        self._make_attempt_dir(
            out_fail,
            'finetune_attempt_20261127_173544_000000_UTC',
            {'phase': 'failed', 'error': "ValueError('Project config changed')", 'epochs_max': 30, 'patience': 5},
            mtime=old,
        )
        s_fail = train_monitor.inspect_outputs_dir(out_fail, now_utc=now, include_process_scan=False)
        self.assertEqual(s_fail['overall_state'], 'failed')
        self.assertEqual(s_fail['overall_health'], 'critical')

    def test_concurrent_lock_blocks_second_training_and_cleans_up_safely(self):
        lock_root = self.root / 'lock_box'
        with train_monitor.training_lock(lock_root, run_dir=lock_root / 'train_1') as lock_path:
            self.assertTrue(lock_path.is_file())
            locks = train_monitor.inspect_training_locks(lock_root, pid_checker=lambda pid: True)
            self.assertEqual(len(locks), 1)
            self.assertEqual(locks[0]['status'], 'active')
            self.assertTrue(locks[0]['blocks_new_training'])
            with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                with train_monitor.training_lock(lock_root, run_dir=lock_root / 'train_2'):
                    pass
        self.assertFalse((lock_root / train_monitor.TRAINING_LOCK_FILENAME).exists())

    def test_execute_training_rejects_when_lock_already_held(self):
        data = self.yaml(train='train/images', val='val/images')
        gate = {'passed': True, 'frozen_inputs': {str(data): sha256(data)}}
        original = train.load_config

        def enabled(name):
            cfg = original(name)
            return dict(cfg, training_enabled=True) if name == 'project' else cfg

        with patch.object(train, 'training_data_gate', return_value=gate), \
             patch.object(train, 'load_config', side_effect=enabled):
            plan = train.build_training_plan(data, 5, 2)
            with train_monitor.training_lock(self.root, run_dir=self.root / 'other_live_train'):
                with patch.object(train, 'load_model') as loader, \
                     patch.object(train, 'new_run', return_value=self.root / 'second_fit'):
                    with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                        train.execute_training(plan, authorized=True)
                    loader.assert_not_called()

    def test_detects_concurrent_active_runs_conflict(self):
        now = datetime(2026, 11, 27, 20, 0, 0, tzinfo=timezone.utc)
        fresh = now - timedelta(seconds=30)
        out = self.root / 'concurrent_runs'
        row = [(1, 100.0, 2.0, 2.0, 2.0, 0.1, 0.1, 0.05, 0.02, 2.0, 2.0, 2.0, 0.0003, 0.0003, 0.0003)]
        self._make_train_dir(out, 'train_20261127_195500_000000_UTC', row, mtime=fresh)
        self._make_train_dir(out, 'train_20261127_195700_000000_UTC', row, mtime=fresh)
        summary = train_monitor.inspect_outputs_dir(out, now_utc=now, include_process_scan=False)
        self.assertTrue(summary['concurrent_training_detected'])
        self.assertEqual(summary['overall_state'], 'concurrent_conflict')
        self.assertEqual(summary['overall_health'], 'critical')
        self.assertEqual(summary['active_run_count'], 2)

    def test_inspect_outputs_dir_is_strictly_read_only(self):
        out = self.root / 'ro_check'
        self._make_train_dir(
            out,
            'train_20261127_180000_000000_UTC',
            [(1, 120.0, 2.0, 2.0, 2.0, 0.1, 0.1, 0.05, 0.02, 2.0, 2.0, 2.0, 0.0003, 0.0003, 0.0003)],
        )
        before = {str(p): sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}
        summary = train_monitor.inspect_outputs_dir(out, include_process_scan=False)
        after = {str(p): sha256(p) for p in sorted(out.rglob('*')) if p.is_file()}
        self.assertTrue(summary['read_only'])
        self.assertEqual(before, after)

    def test_setup_respects_lower_omp_num_threads(self):
        with patch.dict(os.environ, {'OMP_NUM_THREADS': '1'}):
            runtime.setup()
            self.assertEqual(os.environ['OMP_NUM_THREADS'], '1')
            self.assertEqual(os.environ['MKL_NUM_THREADS'], '1')


class MonitorReviewRegressions(FixtureCase):
    """Merged CODE-02..07 regressions from manager_review worker_code/tests/test_review.py."""

    def _run_fixture(self, status, rows=None, old=False):
        now = datetime.now(timezone.utc)
        run = self.root / 'train_20261128_030000_000000_UTC'
        fit = run / 'fit'
        fit.mkdir(parents=True)
        attempt = self.root / 'finetune_attempt_20261128_025950_000000_UTC'
        attempt.mkdir()
        payload = dict(epochs_max=30, patience=5, training_completed=False, training_run=str(run), **status)
        (attempt / 'status.json').write_text(json.dumps(payload), encoding='utf-8')
        rows = rows or [(1, 0.8, 0.10), (2, 0.1, 0.11)]
        lines = [COMPACT_CSV_HEADER] + [f'{ep},{ep * 100},1,1,1,.1,.2,{ap50},{ap95},1,1,1,.0003\n' for ep, ap50, ap95 in rows]
        (fit / 'results.csv').write_text(''.join(lines), encoding='utf-8')
        if old:
            ts = (now - timedelta(hours=2)).timestamp()
            os.utime(attempt / 'status.json', (ts, ts))
            os.utime(fit / 'results.csv', (ts, ts))
        return run, attempt, now

    def test_fitness_matches_installed_map95_not_obsolete_weighting(self):
        run, _, _ = self._run_fixture({'phase': 'training'})
        metrics = train_monitor.parse_results_csv(run / 'fit/results.csv')
        self.assertEqual(metrics['best_epoch_by_fitness'], 2)

    def test_explicit_discarded_after_crash_is_not_running(self):
        run, attempt, now = self._run_fixture({'phase': 'discarded_after_system_crash'})
        report = train_monitor.inspect_training_run(run, attempt_dir=attempt, now_utc=now)
        self.assertEqual(report['state'], 'interrupted')

    def test_explicit_dead_pid_is_not_overruled_by_fresh_csv(self):
        run, attempt, now = self._run_fixture({'phase': 'training', 'pid': 987654})
        report = train_monitor.inspect_training_run(run, attempt_dir=attempt, now_utc=now, pid_checker=lambda pid: False)
        self.assertEqual(report['state'], 'interrupted')

    def test_csv_plateau_without_completion_proof_is_not_early_stopped(self):
        rows = [(i, 0.8 if i == 2 else 0.1, 0.2 if i == 2 else 0.01) for i in range(1, 8)]
        run, attempt, now = self._run_fixture({'phase': 'training'}, rows, old=True)
        weights = run / 'fit/weights'
        weights.mkdir()
        (weights / 'best.pt').write_bytes(b'fixture-not-a-model')
        ts = (now - timedelta(hours=2)).timestamp()
        os.utime(weights / 'best.pt', (ts, ts))
        report = train_monitor.inspect_training_run(run, attempt_dir=attempt, now_utc=now)
        self.assertEqual(report['state'], 'interrupted')

    def test_explicit_completion_can_report_early_stop(self):
        run, attempt, now = self._run_fixture(
            {'phase': 'completed'},
            [(i, 0.2, 0.2 if i == 2 else 0.01) for i in range(1, 8)],
            old=True,
        )
        report = train_monitor.inspect_training_run(run, attempt_dir=attempt, now_utc=now)
        self.assertEqual(report['state'], 'early_stopped')

    def test_orphan_visible_training_process_blocks_new_run(self):
        process = {'available': True, 'visible_training_processes': [{'pid': 987, 'cmdline': 'python run_authorized_training.py'}]}
        with patch.object(train_monitor, '_scan_training_processes', return_value=process):
            summary = train_monitor.inspect_outputs_dir(self.root)
        self.assertTrue(summary['blocking_lock_or_run'])

    def test_extra_csv_columns_raise_value_error_not_attribute_error(self):
        csv_path = self.root / 'bad.csv'
        csv_path.write_text(COMPACT_CSV_HEADER + '1,1,1,1,1,.1,.2,.3,.1,1,1,1,.0003,EXTRA\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            train_monitor.parse_results_csv(csv_path)

    def test_monitor_is_read_only_with_discarded_run(self):
        _, _, now = self._run_fixture({'phase': 'discarded_after_system_crash'})
        before = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        train_monitor.inspect_outputs_dir(self.root, now_utc=now, include_process_scan=False)
        after = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        self.assertEqual(before, after)

    def test_process_scan_excludes_its_own_launcher_ancestors(self):
        fake_psutil = types.ModuleType('psutil')
        ancestor = types.SimpleNamespace(pid=1234567)
        fake_psutil.Process = lambda pid: types.SimpleNamespace(parents=lambda: [ancestor])
        fake_psutil.process_iter = lambda attrs: [types.SimpleNamespace(info={
            'pid': ancestor.pid,
            'ppid': 0,
            'name': 'cmd.exe',
            'cmdline': ['cmd.exe', '/c', 'TRAIN_LAI_TU_DAU.cmd'],
            'status': 'running',
            'memory_info': None,
        })]
        with patch.dict(sys.modules, {'psutil': fake_psutil}):
            result = train_monitor._scan_training_processes()
        self.assertEqual(result['visible_training_processes'], [])

    def test_atomic_lock_blocks_second_participating_writer(self):
        with train_monitor.training_lock(self.root, run_dir=self.root / 'first', pid_checker=lambda pid: True):
            with self.assertRaises(RuntimeError):
                with train_monitor.training_lock(self.root, run_dir=self.root / 'second', pid_checker=lambda pid: True):
                    self.fail('Second participating writer entered')
        self.assertFalse((self.root / 'training.lock').exists())

    def test_stale_lock_remains_fail_closed_without_auto_deletion(self):
        lock = self.root / 'training.lock'
        lock.write_text(json.dumps({'pid': 987654, 'token': 'original'}), encoding='utf-8')
        before = lock.read_bytes()
        with self.assertRaises(RuntimeError):
            with train_monitor.training_lock(self.root, pid_checker=lambda pid: False):
                self.fail('Stale lock was bypassed')
        self.assertEqual(lock.read_bytes(), before)


class LauncherGuardRegressions(FixtureCase):
    """Merged CODE-01 regressions from manager_review worker_code/tests/test_review.py."""

    def setUp(self):
        super().setUp()
        source = (WORKSPACE_ROOT / 'TRAIN_LAI_TU_DAU.cmd').read_text(encoding='utf-8-sig')
        target = self.root / 'target.cmd'
        target.write_text('@echo off\nif /I "%~1"=="--check" exit /b 4\necho BAD>"%~dp0TRAIN_STARTED.txt"\nexit /b 0\n', encoding='utf-8')
        source = source.replace('set "PYTHON=E:\\Mo_Hinh_Train\\.venv\\Scripts\\python.exe"', f'set "PYTHON={Path(sys.executable)}"')
        source = re.sub(r'^set "TARGET_CMD=.*$', lambda _: f'set "TARGET_CMD={target}"', source, flags=re.M)
        self.cmd = self.root / 'TRAIN_LAI_TU_DAU.cmd'
        self.cmd.write_text(source, encoding='utf-8')
        (self.root / '01_code').mkdir()
        (self.root / '01_code/main.py').write_text(
            'import os, sys\nprint("MONITOR_STUB")\nsys.exit(int(os.environ.get("MONITOR_EXIT", "3")))\n',
            encoding='utf-8',
        )

    def _invoke(self, code, *args):
        env = dict(os.environ, MONITOR_EXIT=str(code))
        env.pop('ERRORLEVEL', None)
        return subprocess.run(
            ['cmd.exe', '/d', '/c', str(self.cmd), *args],
            cwd=self.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_lock_exit3_blocks_target_execution(self):
        r = self._invoke(3)
        self.assertEqual(r.returncode, 3, r.stdout + r.stderr)
        self.assertFalse((self.root / 'TRAIN_STARTED.txt').exists())

    def test_monitor_failure_is_fail_closed(self):
        r = self._invoke(2)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertFalse((self.root / 'TRAIN_STARTED.txt').exists())

    def test_status_preserves_child_exit_code(self):
        r = self._invoke(2, '--status')
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)

    def test_check_preserves_target_exit_code(self):
        r = self._invoke(0, '--check')
        self.assertEqual(r.returncode, 4, r.stdout + r.stderr)

    def test_normal_guard_success_uses_only_fixture_target(self):
        r = self._invoke(0)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((self.root / 'TRAIN_STARTED.txt').exists())


class SingleRunGuardRegressions(FixtureCase):
    """Merged CODE-08 regressions from manager_review worker_code/tests/test_review.py."""

    def setUp(self):
        super().setUp()
        self.outputs = self.root / 'outputs'
        self.outputs.mkdir()
        self.selected = self.outputs / 'finetune_attempt_20261128_010000_000000_UTC'
        self.selected.mkdir()
        (self.selected / 'status.json').write_text(
            json.dumps({'phase': 'completed', 'training_completed': True, 'epochs_completed': 1, 'epochs_max': 1}),
            encoding='utf-8',
        )

    def _invoke(self, *extra, visible=None):
        stdout = io.StringIO()
        scan = {'available': True, 'visible_training_processes': visible or []}
        before = {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch.object(train_status, 'CODE_RUNS_DIR', self.outputs), \
             patch.object(train_monitor, '_process_identity', return_value={'alive': True, 'create_time': None, 'name': None}), \
             patch.object(train_monitor, '_scan_training_processes', return_value=scan), \
             contextlib.redirect_stdout(stdout):
            code = train_status.main(['--run-dir', str(self.selected), '--check-lock', '--json', *extra])
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
        return code, json.loads(stdout.getvalue())

    def test_selected_completed_run_still_checks_root_lock(self):
        lock = self.outputs / 'training.lock'
        lock.write_text(json.dumps({'pid': 987654, 'run_dir': str(self.outputs / 'other_train')}), encoding='utf-8')
        code, report = self._invoke()
        self.assertEqual(code, 3)
        self.assertTrue(report['blocking_lock_or_run'])
        self.assertEqual(report['latest_run']['state'], 'completed')
        self.assertEqual(report['locks'][0]['path'], str(lock))

    def test_selected_completed_run_still_checks_other_active_run(self):
        other = self.outputs / 'finetune_attempt_20261128_020000_000000_UTC'
        other.mkdir()
        (other / 'status.json').write_text(
            json.dumps({'phase': 'training', 'pid': 987654, 'training_completed': False, 'epochs_max': 30}),
            encoding='utf-8',
        )
        code, report = self._invoke()
        self.assertEqual(code, 3)
        self.assertTrue(report['blocking_lock_or_run'])

    def test_selected_run_checks_visible_unattributed_trainer(self):
        code, report = self._invoke(visible=[{'pid': 987654, 'cmdline': 'python run_authorized_training.py'}])
        self.assertEqual(code, 3)
        self.assertTrue(report['blocking_lock_or_run'])

    def test_explicit_outputs_dir_does_not_get_ignored_by_run_filter(self):
        other = self.root / 'other_outputs'
        other.mkdir()
        lock = other / 'training.lock'
        lock.write_text(json.dumps({'pid': 987654}), encoding='utf-8')
        code, report = self._invoke('--outputs-dir', str(other))
        self.assertEqual(code, 3)
        self.assertTrue(report['blocking_lock_or_run'])
        self.assertIn(str(lock), [row['path'] for row in report['locks']])

    def test_selected_completed_without_global_busy_evidence_returns_zero(self):
        code, report = self._invoke()
        self.assertEqual(code, 0)
        self.assertFalse(report['blocking_lock_or_run'])


class LifecycleLockRegressions(FixtureCase):
    """CODE-09 full-lifecycle lock regressions: capability handoff, owner-only release, PID reuse, CLI execute."""

    def test_explicit_lease_handoff_allows_valid_nested_lock_without_early_release(self):
        lock_root = self.root / 'lifecycle_box'
        with train_monitor.training_lifecycle_lock(lock_root, entrypoint='runner', phase='preflight') as outer:
            self.assertFalse(outer.is_nested)
            self.assertTrue(outer.lock_path.is_file())
            disk = json.loads(outer.lock_path.read_text(encoding='utf-8-sig'))
            self.assertEqual(disk['schema_version'], 2)
            self.assertEqual(disk['phase'], 'preflight')
            self.assertIn('pid_create_time', disk)
            self.assertIn('owner_id', disk)

            with train_monitor.training_lifecycle_lock(
                lock_root,
                entrypoint='execute_training',
                phase='training',
                run_dir=lock_root / 'train_1',
                parent_lease=outer,
            ) as inner:
                self.assertTrue(inner.is_nested)
                disk_in = json.loads(outer.lock_path.read_text(encoding='utf-8-sig'))
                self.assertEqual(disk_in['phase'], 'training')
                self.assertEqual(disk_in['token'], outer.token)
                # Unauthenticated second caller still blocked even in same process/thread
                with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                    with train_monitor.training_lifecycle_lock(lock_root, entrypoint='intruder'):
                        self.fail('Unauthenticated second caller entered')

            # Exiting inner nested scope MUST NOT unlink lock and restores outer phase
            self.assertTrue(outer.lock_path.is_file())
            disk_after_inner = json.loads(outer.lock_path.read_text(encoding='utf-8-sig'))
            self.assertEqual(disk_after_inner['phase'], 'preflight')
            self.assertEqual(disk_after_inner['token'], outer.token)
            outer.update_phase('post_train_evaluate')
            self.assertEqual(json.loads(outer.lock_path.read_text(encoding='utf-8-sig'))['phase'], 'post_train_evaluate')

        self.assertFalse((lock_root / train_monitor.TRAINING_LOCK_FILENAME).exists())

    def test_fake_released_wrong_dir_or_tampered_lease_is_rejected(self):
        dir_a = self.root / 'dir_a'
        dir_b = self.root / 'dir_b'

        with self.assertRaisesRegex(RuntimeError, 'Invalid training lock lease'):
            with train_monitor.training_lifecycle_lock(dir_a, parent_lease={'token': 'fake'}):
                pass

        with train_monitor.training_lifecycle_lock(dir_a, entrypoint='owner') as lease_a:
            with self.assertRaisesRegex(RuntimeError, 'mismatch'):
                with train_monitor.training_lifecycle_lock(dir_b, parent_lease=lease_a):
                    pass

            # Replace token on disk -> ownership lost, updates rejected, outer exit does NOT delete foreign lock
            lease_a.lock_path.write_text(json.dumps({'token': 'other-owner', 'pid': 99999}), encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError, 'ownership lost|tampered'):
                lease_a.verify_ownership()
            with self.assertRaisesRegex(RuntimeError, 'ownership lost|tampered'):
                lease_a.update_phase('post_train_register')
            with self.assertRaisesRegex(RuntimeError, 'ownership lost|tampered'):
                with train_monitor.training_lifecycle_lock(dir_a, parent_lease=lease_a):
                    pass

        # Owner-only release preserved foreign lock
        self.assertTrue((dir_a / 'training.lock').is_file())
        self.assertEqual(json.loads((dir_a / 'training.lock').read_text(encoding='utf-8-sig'))['token'], 'other-owner')

        # Released lease cannot be reused
        with self.assertRaisesRegex(RuntimeError, 'released|expired'):
            with train_monitor.training_lifecycle_lock(dir_a, parent_lease=lease_a):
                pass

    def test_pid_reuse_detected_by_create_time_or_process_name_and_stays_fail_closed(self):
        lock = self.root / 'training.lock'
        payload = {
            'schema_version': 2,
            'token': 'dead-run-token',
            'pid': 55555,
            'pid_create_time': 1000.0,
            'process_name': 'python.exe',
            'phase': 'training',
        }
        lock.write_text(json.dumps(payload), encoding='utf-8')
        before = lock.read_bytes()

        # Case 1: PID alive with different create_time -> Windows PID reuse detected -> stale
        reused_ct = train_monitor.read_lockfile(
            lock,
            process_identity_checker=lambda pid: {'alive': True, 'create_time': 9500.0, 'name': 'python.exe'},
        )
        self.assertEqual(reused_ct['status'], 'stale')
        self.assertTrue(reused_ct['pid_reused'])
        self.assertFalse(reused_ct['pid_alive'])
        self.assertTrue(reused_ct['blocks_new_training'])

        # Case 2: PID alive with different process_name -> PID reuse detected -> stale
        reused_name = train_monitor.read_lockfile(
            lock,
            process_identity_checker=lambda pid: {'alive': True, 'create_time': 1000.5, 'name': 'notepad.exe'},
        )
        self.assertEqual(reused_name['status'], 'stale')
        self.assertTrue(reused_name['pid_reused'])
        self.assertFalse(reused_name['pid_alive'])

        # Case 3: Matching identity -> active
        matched = train_monitor.read_lockfile(
            lock,
            process_identity_checker=lambda pid: {'alive': True, 'create_time': 1000.5, 'name': 'python.exe'},
        )
        self.assertEqual(matched['status'], 'active')
        self.assertFalse(matched['pid_reused'])
        self.assertTrue(matched['pid_alive'])

        # Still fail-closed even when PID reused (no auto-delete)
        with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked.*pid_reused=True'):
            with train_monitor.training_lifecycle_lock(
                self.root,
                process_identity_checker=lambda pid: {'alive': True, 'create_time': 9500.0, 'name': 'python.exe'},
            ):
                self.fail('PID-reused stale lock was auto-bypassed')
        self.assertEqual(lock.read_bytes(), before)

    def test_foreign_host_lock_is_fail_closed(self):
        lock = self.root / 'training.lock'
        lock.write_text(json.dumps({'pid': os.getpid(), 'hostname': 'DIFFERENT-MACHINE-XYZ', 'token': 't1'}), encoding='utf-8')
        info = train_monitor.read_lockfile(lock)
        self.assertEqual(info['status'], 'foreign_host')
        self.assertTrue(info['foreign_host'])
        self.assertTrue(info['blocks_new_training'])
        summary = train_monitor.inspect_outputs_dir(self.root, include_process_scan=False)
        self.assertEqual(summary['overall_state'], 'locked')
        self.assertTrue(summary['blocking_lock_or_run'])

    def test_train_cli_execute_holds_lifecycle_lock_from_preflight_through_training(self):
        data = self.yaml(train='train/images', val='val/images')
        ckpt = self.root / 'pilot.pt'
        ckpt.write_bytes(b'synthetic-pilot-ckpt')
        gate = {'passed': True, 'frozen_inputs': {str(data): sha256(data)}}
        original_load_cfg = train.load_config
        phases_seen = []

        def enabled(name):
            cfg = original_load_cfg(name)
            return dict(cfg, training_enabled=True) if name == 'project' else cfg

        def check_gate(data_path):
            lock_p = self.root / 'training.lock'
            self.assertTrue(lock_p.is_file())
            phases_seen.append(json.loads(lock_p.read_text(encoding='utf-8-sig'))['phase'])
            with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                with train_monitor.training_lifecycle_lock(self.root):
                    self.fail('Second caller entered during CLI preflight')
            return gate

        def fake_train_call(**kwargs):
            lock_p = self.root / 'training.lock'
            self.assertTrue(lock_p.is_file())
            phases_seen.append(json.loads(lock_p.read_text(encoding='utf-8-sig'))['phase'])
            with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                with train_monitor.training_lifecycle_lock(self.root):
                    self.fail('Second caller entered during CLI training')
            return 'OK'

        fake_model = SimpleNamespace(train=Mock(side_effect=fake_train_call))
        with patch.object(train, 'CODE_RUNS_DIR', self.root), \
             patch.object(train, 'load_config', side_effect=enabled), \
             patch.object(train, 'checkpoint_path', return_value=ckpt), \
             patch.object(train, 'training_data_gate', side_effect=check_gate), \
             patch.object(train, 'load_model', return_value=(fake_model, ckpt)), \
             patch.object(train, 'new_run', return_value=self.root / 'cli_fit'):
            train.main(['--data', str(data), '--epochs', '2', '--patience', '1', '--execute'])

        self.assertEqual(phases_seen, ['training_preflight', 'training_preflight', 'training'])
        self.assertFalse((self.root / 'training.lock').exists())

        # If lock already exists, CLI --execute blocks before build_training_plan
        with train_monitor.training_lifecycle_lock(self.root, entrypoint='other'):
            with patch.object(train, 'CODE_RUNS_DIR', self.root), \
                 patch.object(train, 'load_config', side_effect=enabled), \
                 patch.object(train, 'build_training_plan') as planner:
                with self.assertRaisesRegex(RuntimeError, 'Concurrent training blocked'):
                    train.main(['--data', str(data), '--epochs', '2', '--patience', '1', '--execute'])
                planner.assert_not_called()

    def test_bug_a1_active_lifecycle_phases_and_post_train_validation_with_active_lock_report_running(self):
        required_active = {
            'preflight',
            'post_train_register',
            'post_train_evaluate',
            'trained_model_validation',
            'quality_decision',
            'config_restore',
        }
        self.assertTrue(required_active.issubset(train_monitor.ACTIVE_PHASES))

        now = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
        fresh = now - timedelta(seconds=30)

        # 1. preflight without lock/pid but fresh mtime -> running (not unknown)
        pre_dir = self.root / 'case_preflight' / 'finetune_attempt_20261128_115900_000000_UTC'
        pre_dir.mkdir(parents=True)
        pre_st = pre_dir / 'status.json'
        pre_st.write_text(json.dumps({'phase': 'preflight', 'training_completed': False}), encoding='utf-8')
        os.utime(pre_st, (fresh.timestamp(), fresh.timestamp()))
        pre_report = train_monitor.inspect_training_run(attempt_dir=pre_dir, now_utc=now)
        self.assertEqual(pre_report['state'], 'running')
        self.assertEqual(pre_report['liveness_signal'], 'recent_artifact_activity')

        # 2. trained_model_validation (and other post-train active phases) with training_completed=True
        #    and active_lock MUST report state='running', NOT 'completed' or 'early_stopped'
        for active_phase in (
            'trained_model_validation',
            'post_train_register',
            'post_train_evaluate',
            'quality_decision',
            'config_restore',
        ):
            with self.subTest(phase=active_phase):
                out = self.root / f'case_{active_phase}'
                att = out / 'finetune_attempt_20261128_115000_000000_UTC'
                att.mkdir(parents=True)
                tdir = out / 'train_20261128_115100_000000_UTC'
                fit = tdir / 'fit'
                fit.mkdir(parents=True)
                _write_csv(fit / 'results.csv', [
                    (1, 100.0, 2.0, 2.0, 2.0, 0.1, 0.1, 0.05, 0.02, 2.0, 2.0, 2.0, 0.0003, 0.0003, 0.0003),
                ])
                (att / 'status.json').write_text(json.dumps({
                    'phase': active_phase,
                    'training_completed': True,
                    'epochs_max': 30,
                    'patience': 5,
                    'training_run': str(tdir),
                    'pid': 77777,
                    'pid_create_time': 2000.0,
                }), encoding='utf-8')
                (out / 'training.lock').write_text(json.dumps({
                    'schema_version': 2,
                    'token': 'tok-active',
                    'pid': 77777,
                    'pid_create_time': 2000.0,
                    'process_name': 'python.exe',
                    'phase': active_phase,
                    'attempt_dir': str(att),
                    'run_dir': str(tdir),
                }), encoding='utf-8')
                live_id = lambda pid: {'alive': True, 'create_time': 2000.0, 'name': 'python.exe'}
                summary = train_monitor.inspect_outputs_dir(
                    out,
                    now_utc=now,
                    process_identity_checker=live_id,
                    include_process_scan=False,
                )
                self.assertEqual(summary['overall_state'], 'running')
                self.assertEqual(summary['latest_run']['state'], 'running')
                self.assertEqual(summary['latest_run']['liveness_signal'], 'active_lock')
                self.assertTrue(summary['blocking_lock_or_run'])

        # 3. Active post-train phase with training_completed=True, NO active lock, and dead PID -> interrupted
        dead_att = self.root / 'case_dead_post' / 'finetune_attempt_20261128_115000_000000_UTC'
        dead_att.mkdir(parents=True)
        (dead_att / 'status.json').write_text(json.dumps({
            'phase': 'trained_model_validation',
            'training_completed': True,
            'pid': 77778,
            'pid_create_time': 2000.0,
        }), encoding='utf-8')
        dead_report = train_monitor.inspect_training_run(
            attempt_dir=dead_att,
            now_utc=now,
            process_identity_checker=lambda pid: {'alive': False, 'create_time': None, 'name': None},
        )
        self.assertEqual(dead_report['state'], 'interrupted')

        # 4. Explicit phase='completed' (or non-active phase with training_completed=True and no active lock) -> completed
        done_att = self.root / 'case_done_legacy' / 'finetune_attempt_20261128_115000_000000_UTC'
        done_att.mkdir(parents=True)
        (done_att / 'status.json').write_text(json.dumps({
            'phase': None,
            'training_completed': True,
        }), encoding='utf-8')
        done_report = train_monitor.inspect_training_run(attempt_dir=done_att, now_utc=now)
        self.assertEqual(done_report['state'], 'completed')

    def test_bug_a2_inspect_training_run_detects_pid_reuse_and_rejects_bool_or_nonpositive_pid(self):
        now = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)
        fresh = now - timedelta(seconds=20)
        old = now - timedelta(hours=2)

        # 1. Windows PID reuse in status.json (create_time drift > tolerance) -> pid_alive=False, state='interrupted'
        out_reused = self.root / 'case_pid_reused'
        att = out_reused / 'finetune_attempt_20261128_115500_000000_UTC'
        att.mkdir(parents=True)
        st = att / 'status.json'
        st.write_text(json.dumps({
            'phase': 'training',
            'training_completed': False,
            'pid': 55555,
            'pid_create_time': 1000.0,
        }), encoding='utf-8')
        os.utime(st, (fresh.timestamp(), fresh.timestamp()))

        reused_report = train_monitor.inspect_training_run(
            attempt_dir=att,
            now_utc=now,
            process_identity_checker=lambda pid: {'alive': True, 'create_time': 9500.0, 'name': 'python.exe'},
        )
        self.assertEqual(reused_report['pid'], 55555)
        self.assertFalse(reused_report['pid_alive'])
        self.assertTrue(reused_report['pid_reused'])
        self.assertEqual(reused_report['state'], 'interrupted')
        self.assertEqual(reused_report['liveness_signal'], 'none')

        # 2. Matching pid_create_time within tolerance -> pid_alive=True, state='running'
        alive_report = train_monitor.inspect_training_run(
            attempt_dir=att,
            now_utc=now,
            process_identity_checker=lambda pid: {'alive': True, 'create_time': 1001.5, 'name': 'python.exe'},
        )
        self.assertTrue(alive_report['pid_alive'])
        self.assertFalse(alive_report['pid_reused'])
        self.assertEqual(alive_report['state'], 'running')
        self.assertEqual(alive_report['liveness_signal'], 'pid_alive')

        # 3. End-to-end inspect_outputs_dir with both lockfile and status.json seeing reused PID
        (out_reused / 'training.lock').write_text(json.dumps({
            'schema_version': 2,
            'token': 'dead-tok',
            'pid': 55555,
            'pid_create_time': 1000.0,
            'process_name': 'python.exe',
            'attempt_dir': str(att),
        }), encoding='utf-8')
        summary = train_monitor.inspect_outputs_dir(
            out_reused,
            now_utc=now,
            process_identity_checker=lambda pid: {'alive': True, 'create_time': 9500.0, 'name': 'python.exe'},
            include_process_scan=False,
        )
        self.assertEqual(summary['locks'][0]['status'], 'stale')
        self.assertTrue(summary['locks'][0]['pid_reused'])
        self.assertEqual(summary['latest_run']['state'], 'interrupted')
        self.assertFalse(summary['latest_run']['pid_alive'])
        self.assertTrue(summary['latest_run']['pid_reused'])
        self.assertEqual(summary['overall_state'], 'interrupted')
        self.assertTrue(summary['blocking_lock_or_run'])

        # 4. Bool / zero / negative PID values must be rejected (never coerced to int PID 1/0)
        for bad_pid in (True, False, 0, -42):
            with self.subTest(bad_pid=bad_pid):
                bad_att = self.root / f'case_bad_pid_{type(bad_pid).__name__}_{bad_pid}' / 'finetune_attempt_20261128_090000_000000_UTC'
                bad_att.mkdir(parents=True)
                bad_st = bad_att / 'status.json'
                bad_st.write_text(json.dumps({
                    'phase': 'training',
                    'training_completed': False,
                    'pid': bad_pid,
                }), encoding='utf-8')
                os.utime(bad_st, (old.timestamp(), old.timestamp()))
                checker = Mock(return_value={'alive': True, 'create_time': 1000.0, 'name': 'python.exe'})
                rep = train_monitor.inspect_training_run(
                    attempt_dir=bad_att,
                    now_utc=now,
                    process_identity_checker=checker,
                )
                checker.assert_not_called()
                self.assertIsNone(rep['pid'])
                self.assertIsNone(rep['pid_alive'])
                self.assertFalse(rep['pid_reused'])
                self.assertEqual(rep['state'], 'interrupted')


class TrainStatusAndCliHardeningTests(FixtureCase):
    def _run_py(self, args, cwd=WORKSPACE_ROOT):
        env = os.environ.copy()
        env['OMP_NUM_THREADS'] = '1'
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        return subprocess.run(
            [sys.executable, '-B', *args],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )

    def test_all_cli_entrypoints_and_subcommands_help(self):
        targets = [
            (WORKSPACE_ROOT, [str(CODE_DIR / 'main.py'), '--help']),
            (WORKSPACE_ROOT, [str(CODE_DIR / 'main.py'), 'review', '--help']),
            (WORKSPACE_ROOT, [str(CODE_DIR / 'main.py'), 'prepare', '--help']),
            (WORKSPACE_ROOT, [str(CODE_DIR / 'main.py'), 'train', '--help']),
            (WORKSPACE_ROOT, [str(CODE_DIR / 'main.py'), 'finetune-run', '--help']),
            (WORKSPACE_ROOT, [str(CODE_DIR / 'main.py'), 'train-status', '--help']),
            (WORKSPACE_ROOT, [str(CODE_DIR / 'main.py'), 'audit', '--help']),
            (WORKSPACE_ROOT, [str(TEST_DIR / 'main.py'), '--help']),
            (WORKSPACE_ROOT, [str(TEST_DIR / 'main.py'), 'unit', '--help']),
            (WORKSPACE_ROOT, [str(TEST_DIR / 'main.py'), 'validate', '--help']),
            (WORKSPACE_ROOT, [str(TEST_DIR / 'main.py'), 'evaluate', '--help']),
            (WORKSPACE_ROOT, [str(TEST_DIR / 'main.py'), 'env', '--help']),
            (WORKSPACE_ROOT, [str(TEST_DIR / 'main.py'), 'audit', '--help']),
            (WORKSPACE_ROOT, [str(USER_DIR / 'main.py'), '--help']),
            (CODE_DIR, ['-m', 'scripts.train_status', '--help']),
            (CODE_DIR, ['-m', 'scripts.run_finetune_experiment', '--help']),
            (CODE_DIR, ['-m', 'scripts.review_dataset', '--help']),
            (CODE_DIR, ['-m', 'scripts.check_environment', '--help']),
        ]
        for cwd, args in targets:
            with self.subTest(args=args):
                r = self._run_py(args, cwd=cwd)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn('usage:', r.stdout.lower())
                self.assertNotIn('Traceback', r.stderr)

    def test_train_status_cli_json_check_lock_strict_and_write_report(self):
        empty_out = self.root / 'empty_outputs'
        empty_out.mkdir()
        r_idle = self._run_py([str(CODE_DIR / 'main.py'), 'train-status', '--outputs-dir', str(empty_out), '--json', '--check-lock'])
        self.assertEqual(r_idle.returncode, 0, r_idle.stderr)
        data_idle = json.loads(r_idle.stdout)
        self.assertEqual(data_idle['overall_state'], 'idle')
        self.assertFalse(data_idle['blocking_lock_or_run'])

        # Lock present -> --check-lock exits 3
        (empty_out / 'training.lock').write_text(json.dumps({'pid': os.getpid(), 'started_utc': '2026-11-27T19:00:00+00:00'}), encoding='utf-8')
        r_locked = self._run_py([str(CODE_DIR / 'main.py'), 'train-status', '--outputs-dir', str(empty_out), '--check-lock'])
        self.assertEqual(r_locked.returncode, 3, r_locked.stdout + r_locked.stderr)

        # NaN loss -> --strict exits 2
        nan_out = self.root / 'nan_outputs'
        fit = nan_out / 'train_20261127_190000_000000_UTC' / 'fit'
        _write_csv(fit / 'results.csv', [
            (1, 100.0, 'nan', 2.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.0003, 0.0003, 0.0003),
        ])
        r_strict = self._run_py([str(CODE_DIR / 'main.py'), 'train-status', '--outputs-dir', str(nan_out), '--strict'])
        self.assertEqual(r_strict.returncode, 2, r_strict.stdout + r_strict.stderr)

        # --write-report writes inside CODE_RUNS_DIR and is cleaned up
        r_save = self._run_py([str(CODE_DIR / 'main.py'), 'train-status', '--outputs-dir', str(empty_out), '--json', '--write-report'])
        self.assertEqual(r_save.returncode, 0, r_save.stderr)
        saved = json.loads(r_save.stdout)
        report_path = Path(saved['report_path']).resolve()
        self.assertTrue(report_path.is_file())
        self.assertTrue(report_path.is_relative_to(CODE_RUNS_DIR.resolve()))
        self.track_run_path(report_path.parent)

    def test_invalid_cli_inputs_give_clear_error_without_traceback(self):
        cases = [
            [str(CODE_DIR / 'main.py'), 'train-status', '--outputs-dir', 'C:/forbidden_outputs'],
            [str(CODE_DIR / 'main.py'), 'train-status', '--outputs-dir', str(self.root / 'nonexistent_dir')],
            [str(CODE_DIR / 'main.py'), 'train-status', '--stale-seconds', '0'],
            [str(CODE_DIR / 'main.py'), 'prepare', '--manifest', 'C:/forbidden_manifest.json'],
            [str(CODE_DIR / 'main.py'), 'prepare', '--manifest', str(self.root)],
            [str(CODE_DIR / 'main.py'), 'audit', '--root', 'C:/forbidden_root'],
            [str(TEST_DIR / 'main.py'), 'validate', '--data', 'C:/forbidden_data.yaml'],
            [str(TEST_DIR / 'main.py'), 'validate', '--data', str(self.root)],
            [str(TEST_DIR / 'main.py'), 'evaluate', '--data', str(self.root / 'missing.yaml')],
            [str(TEST_DIR / 'main.py'), 'env', '--profile', 'data', '--wheelhouse', 'C:/bad_wheels'],
            [str(USER_DIR / 'main.py'), 'predict', '--source', 'C:/bad.jpg'],
        ]
        for args in cases:
            with self.subTest(args=args):
                r = self._run_py(args)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertIn('ERROR:', r.stderr)
                self.assertNotIn('Traceback', r.stderr)

    def test_train_launcher_cmd_help_and_rejects_unknown_flag_without_training(self):
        cmd_file = WORKSPACE_ROOT / 'TRAIN_LAI_TU_DAU.cmd'
        r_help = subprocess.run(
            ['cmd.exe', '/c', str(cmd_file), '--help'],
            cwd=WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )
        self.assertEqual(r_help.returncode, 0, r_help.stdout + r_help.stderr)
        self.assertIn('--check', r_help.stdout)
        self.assertIn('--status', r_help.stdout)

        r_bad = subprocess.run(
            ['cmd.exe', '/c', str(cmd_file), '--invalid-flag'],
            cwd=WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )
        self.assertEqual(r_bad.returncode, 2, r_bad.stdout + r_bad.stderr)
        self.assertIn('[LOI]', r_bad.stdout + r_bad.stderr)
