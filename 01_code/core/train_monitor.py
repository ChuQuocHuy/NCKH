"""Read-only training health monitor, NaN/Inf detector, and concurrent-run lock guard.

Importing this module performs no filesystem writes, process launches, or heavy ML imports.
"""
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
import csv
import json
import math
import os
import socket
import sys
import uuid

from core.runtime import (
    CODE_RUNS_DIR,
    atomic_write_json,
    inside_home,
    is_finite_number,
    is_nonempty_str,
    on_e,
    require_number,
)

TRAINING_LOCK_FILENAME = 'training.lock'
LOCK_SCHEMA_VERSION = 2
PID_CREATE_TIME_TOLERANCE_SECONDS = 2.0
DEFAULT_STALE_SECONDS = 1800
ACTIVE_PHASES = {
    'starting', 'preflight', 'baseline_reference_check', 'training_preflight',
    'training', 'post_train_register', 'post_train_evaluate',
    'trained_model_validation', 'quality_decision', 'config_restore',
}
LOSS_COLUMNS = (
    'train/box_loss', 'train/cls_loss', 'train/dfl_loss',
    'val/box_loss', 'val/cls_loss', 'val/dfl_loss',
)
METRIC_COLUMNS = (
    'metrics/precision(B)', 'metrics/recall(B)',
    'metrics/mAP50(B)', 'metrics/mAP50-95(B)',
)
LR_COLUMNS = ('lr/pg0', 'lr/pg1', 'lr/pg2')
_NONFINITE_TOKENS = frozenset({'nan', '+nan', '-nan', 'inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity'})
_CRITICAL_ANOMALIES = frozenset({'nonfinite_loss_detected', 'training_policy_violation', 'run_failed', 'missing_best_checkpoint'})


def _optional_finite_float(value):
    return float(value) if is_finite_number(value) else None


def _optional_nonempty_str(value):
    return value.strip() if is_nonempty_str(value) else None


def _utc_now(now_utc=None):
    if now_utc is None:
        return datetime.now(timezone.utc)
    if isinstance(now_utc, datetime):
        return now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=timezone.utc)
    if is_finite_number(now_utc):
        return datetime.fromtimestamp(float(now_utc), tz=timezone.utc)
    raise ValueError('now_utc must be None, datetime, or UNIX timestamp')


def _parse_iso_utc(value):
    text = _optional_nonempty_str(value)
    if text is None:
        return None
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _mtime_utc(path):
    p = Path(path)
    return datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc) if p.exists() else None


def _format_duration(seconds):
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return None
    hours, rem = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f'{hours}h {minutes:02d}m {secs:02d}s'
    return f'{minutes}m {secs:02d}s' if minutes > 0 else f'{secs}s'


def _parse_numeric_cell(raw):
    if raw is None:
        return None, False
    text = str(raw).strip()
    if not text:
        return None, False
    if text.lower() in _NONFINITE_TOKENS:
        return None, True
    try:
        val = float(text)
    except ValueError:
        return None, True
    return (val, False) if math.isfinite(val) else (None, True)


def _process_identity(pid):
    """Best-effort read-only process identity probe for liveness and Windows PID reuse checks."""
    dead = {'alive': False, 'create_time': None, 'name': None}
    if not (type(pid) is int and pid > 0):
        return dead
    try:
        import psutil
        if not psutil.pid_exists(pid):
            return dead
        proc = psutil.Process(pid)
        try:
            alive = proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        except psutil.AccessDenied:
            alive = True
        except psutil.NoSuchProcess:
            return dead
        if not alive:
            return dead
        create_time = proc_name = None
        with suppress(Exception):
            create_time = _optional_finite_float(proc.create_time())
        with suppress(Exception):
            proc_name = _optional_nonempty_str(proc.name())
        return {'alive': True, 'create_time': create_time, 'name': proc_name}
    except ImportError:
        pass
    except Exception:
        return dead
    try:
        os.kill(pid, 0)
        return {'alive': True, 'create_time': None, 'name': None}
    except PermissionError:
        return {'alive': True, 'create_time': None, 'name': None}
    except OSError:
        return dead


def _scan_training_processes():
    """Best-effort read-only scan for local training processes using psutil if available."""
    try:
        import psutil
    except ImportError:
        return {'available': False, 'visible_training_processes': [], 'note': 'psutil not installed; process scan skipped'}
    current_pid = os.getpid()
    excluded_pids = {current_pid}
    with suppress(Exception):
        excluded_pids.update(p.pid for p in psutil.Process(current_pid).parents())
    matches = []
    keywords = ('run_authorized_training.py', 'scripts.train', 'train_lai_tu_dau.cmd', 'chay_train.cmd')
    for proc in psutil.process_iter(['pid', 'ppid', 'name', 'cmdline', 'status', 'memory_info']):
        with suppress(Exception):
            info = proc.info
            pid = info.get('pid')
            if pid in excluded_pids:
                continue
            joined = ' '.join(info.get('cmdline') or [])
            lowered = joined.lower()
            if 'train_status' in lowered or 'train-status' in lowered or 'train_monitor' in lowered:
                continue
            if any(k in lowered for k in keywords):
                mem = info.get('memory_info')
                matches.append({
                    'pid': pid, 'ppid': info.get('ppid'), 'name': info.get('name'),
                    'status': info.get('status'),
                    'rss_mb': round(mem.rss / 1048576.0, 1) if mem is not None else None,
                    'cmdline': joined[:300],
                })
    return {
        'available': True,
        'visible_training_processes': matches,
        'note': 'Process list reflects only processes visible to the current OS/sandbox session.',
    }


def _safe_read_json_file(path):
    p = on_e(path)
    if not p.is_file():
        return None, f'File not found: {p}'
    try:
        return json.loads(p.read_text(encoding='utf-8-sig')), None
    except (OSError, ValueError) as exc:
        return None, str(exc)


def _normalize_identity_result(raw):
    if isinstance(raw, dict):
        return {
            'alive': bool(raw.get('alive')),
            'create_time': _optional_finite_float(raw.get('create_time')),
            'name': _optional_nonempty_str(raw.get('name')),
        }
    if isinstance(raw, tuple) and raw:
        return {
            'alive': bool(raw[0]),
            'create_time': _optional_finite_float(raw[1]) if len(raw) >= 2 else None,
            'name': _optional_nonempty_str(raw[2]) if len(raw) >= 3 else None,
        }
    return {'alive': bool(raw), 'create_time': None, 'name': None}


def _check_pid_liveness(pid, recorded_ct, recorded_name, *, pid_checker=None, process_identity_checker=None):
    observed_ct = observed_name = None
    pid_reused = False
    if process_identity_checker is not None:
        ident = _normalize_identity_result(process_identity_checker(pid))
        pid_alive, observed_ct, observed_name = ident['alive'], ident['create_time'], ident['name']
    elif pid_checker is not None:
        pid_alive = bool(pid_checker(pid))
    else:
        ident = _process_identity(pid)
        pid_alive, observed_ct, observed_name = ident['alive'], ident['create_time'], ident['name']

    if pid_alive is True:
        if recorded_ct is not None and observed_ct is not None and abs(observed_ct - recorded_ct) > PID_CREATE_TIME_TOLERANCE_SECONDS:
            pid_reused, pid_alive = True, False
        if not pid_reused and recorded_name is not None and observed_name is not None and observed_name.casefold() != recorded_name.casefold():
            pid_reused, pid_alive = True, False
    return pid_alive, observed_ct, observed_name, pid_reused


def _parse_lock_payload(raw_text):
    if not raw_text:
        return {}, None
    try:
        decoded = json.loads(raw_text)
        return (decoded if isinstance(decoded, dict) else {'raw': decoded}), None
    except ValueError:
        if raw_text.isdigit():
            return {'pid': int(raw_text)}, None
        return {'raw': raw_text[:200]}, 'Non-JSON lockfile content'


def read_lockfile(lock_path, *, now_utc=None, stale_seconds=DEFAULT_STALE_SECONDS, pid_checker=None, process_identity_checker=None):
    """Read a training lock file without modifying or deleting it."""
    p = on_e(lock_path)
    if not p.is_file():
        return None
    now = _utc_now(now_utc)
    payload, parse_error = _parse_lock_payload(p.read_text(encoding='utf-8-sig').strip())
    pid = payload.get('pid')
    if isinstance(pid, str) and pid.isdigit():
        pid = int(pid)
    pid = pid if (type(pid) is int and pid > 0) else None

    recorded_host = _optional_nonempty_str(payload.get('hostname'))
    foreign_host = bool(recorded_host and recorded_host.casefold() != socket.gethostname().casefold())
    recorded_ct = _optional_finite_float(payload.get('pid_create_time'))
    recorded_name = _optional_nonempty_str(payload.get('process_name'))

    pid_alive = observed_ct = observed_name = None
    pid_reused = False
    if pid is not None and not foreign_host:
        pid_alive, observed_ct, observed_name, pid_reused = _check_pid_liveness(
            pid, recorded_ct, recorded_name,
            pid_checker=pid_checker, process_identity_checker=process_identity_checker,
        )

    mtime = _mtime_utc(p)
    age_seconds = max(0.0, (now - mtime).total_seconds()) if mtime is not None else None
    if foreign_host:
        status = 'foreign_host'
    elif pid_alive is True:
        status = 'active'
    elif pid_alive is False:
        status = 'stale'
    else:
        status = 'active' if (age_seconds is not None and age_seconds < stale_seconds) else 'stale'

    return {
        'path': str(p), 'name': p.name, 'schema_version': payload.get('schema_version'),
        'status': status, 'blocks_new_training': True, 'pid': pid, 'pid_alive': pid_alive,
        'pid_create_time': recorded_ct, 'observed_pid_create_time': observed_ct,
        'process_name': recorded_name, 'observed_process_name': observed_name,
        'pid_reused': pid_reused, 'foreign_host': foreign_host,
        'owner_id': payload.get('owner_id'), 'entrypoint': payload.get('entrypoint'),
        'phase': payload.get('phase'), 'started_utc': payload.get('started_utc'),
        'updated_utc': payload.get('updated_utc'), 'hostname': recorded_host,
        'run_dir': payload.get('run_dir'), 'attempt_dir': payload.get('attempt_dir'),
        'data_yaml': payload.get('data_yaml'),
        'file_mtime_utc': mtime.isoformat() if mtime else None,
        'age_seconds': round(age_seconds, 1) if age_seconds is not None else None,
        'parse_error': parse_error,
    }


def inspect_training_locks(outputs_dir, *, now_utc=None, stale_seconds=DEFAULT_STALE_SECONDS, pid_checker=None, process_identity_checker=None):
    """Discover lock files in outputs_dir without mutating any file."""
    root = on_e(outputs_dir)
    if not root.is_dir():
        return []
    locks = []
    for candidate in sorted(root.glob('*.lock')):
        if candidate.is_file():
            info = read_lockfile(
                candidate, now_utc=now_utc, stale_seconds=stale_seconds,
                pid_checker=pid_checker, process_identity_checker=process_identity_checker,
            )
            if info is not None:
                locks.append(info)
    return locks


class TrainingLease:
    """Explicit capability lease for full-lifecycle training exclusion and owner-only updates/release."""

    def __init__(
        self, *, lock_path, outputs_dir, token, owner_id, pid, pid_create_time,
        process_name, hostname, entrypoint=None, phase='preflight', is_nested=False, parent=None,
    ):
        self.lock_path = Path(lock_path).resolve()
        self.outputs_dir = Path(outputs_dir).resolve()
        self.token = token
        self.owner_id = owner_id
        self.pid = pid
        self.pid_create_time = pid_create_time
        self.process_name = process_name
        self.hostname = hostname
        self.entrypoint = entrypoint
        self.phase = phase
        self.is_nested = bool(is_nested)
        self._parent = parent
        self.released = False

    def _is_active_handle(self):
        return not self.released and (self._parent is None or self._parent._is_active_handle())

    def verify_ownership(self):
        """Confirm this handle is active and matches the actual lock file on disk."""
        if not self._is_active_handle():
            raise RuntimeError('Training lock lease is released or expired')
        if os.getpid() != self.pid:
            raise RuntimeError('Training lock lease cannot be reused across processes')
        if not self.lock_path.is_file():
            raise RuntimeError(f'Training lock file disappeared while lease active: {self.lock_path}')
        try:
            current = json.loads(self.lock_path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Training lock file unreadable or corrupt: {self.lock_path}') from exc
        if not isinstance(current, dict) or current.get('token') != self.token or current.get('pid') != self.pid:
            raise RuntimeError(f'Training lock ownership lost or tampered: {self.lock_path}')
        disk_ct = _optional_finite_float(current.get('pid_create_time'))
        if self.pid_create_time is not None and disk_ct is not None and abs(disk_ct - self.pid_create_time) > PID_CREATE_TIME_TOLERANCE_SECONDS:
            raise RuntimeError(f'Training lock PID creation timestamp mismatch: {self.lock_path}')
        return current

    def update_phase(self, phase, *, run_dir=None, attempt_dir=None, data_yaml=None, entrypoint=None):
        """Atomically update lifecycle metadata in training.lock only when ownership is verified."""
        updated = dict(self.verify_ownership())
        for key, val in (('phase', phase), ('run_dir', run_dir), ('attempt_dir', attempt_dir), ('data_yaml', data_yaml), ('entrypoint', entrypoint)):
            if val is not None:
                updated[key] = str(val)
        updated['updated_utc'] = datetime.now(timezone.utc).isoformat()
        atomic_write_json(
            self.lock_path, updated,
            tmp_suffix=f'.{self.token[:8]}.tmp',
            before_replace=self.verify_ownership,
        )
        if phase is not None:
            self.phase = str(phase)
            if self._parent is not None:
                self._parent.phase = str(phase)
        return updated

    def _release_if_owner(self):
        """Owner-only unlink; never deletes a lock file replaced by another token or PID."""
        self.released = True
        if self.is_nested or not self.lock_path.is_file():
            return False
        with suppress(OSError, ValueError):
            current = json.loads(self.lock_path.read_text(encoding='utf-8-sig'))
            if isinstance(current, dict) and current.get('token') == self.token and current.get('pid') == os.getpid():
                self.lock_path.unlink(missing_ok=True)
                return True
        return False


def _create_lock_lease(lock_path, target_dir, *, entrypoint, phase, run_dir, attempt_dir, data_yaml, pid_checker, process_identity_checker):
    target_dir.mkdir(parents=True, exist_ok=True)
    token, pid, hostname = uuid.uuid4().hex, os.getpid(), socket.gethostname()
    identity = _process_identity(pid)
    pid_create_time, process_name = identity.get('create_time'), identity.get('name')
    now_iso = datetime.now(timezone.utc).isoformat()
    ct_tag = f'{pid_create_time:.3f}' if pid_create_time is not None else 'na'
    owner_id = f'{hostname}:{pid}:{ct_tag}:{token[:12]}'
    payload = {
        'schema_version': LOCK_SCHEMA_VERSION, 'token': token, 'owner_id': owner_id,
        'pid': pid, 'pid_create_time': pid_create_time, 'process_name': process_name,
        'hostname': hostname, 'entrypoint': entrypoint, 'phase': phase,
        'started_utc': now_iso, 'updated_utc': now_iso,
        'run_dir': str(run_dir) if run_dir is not None else None,
        'attempt_dir': str(attempt_dir) if attempt_dir is not None else None,
        'data_yaml': str(data_yaml) if data_yaml is not None else None,
        'command': ' '.join(sys.argv)[:300],
    }
    try:
        with lock_path.open('x', encoding='utf-8') as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        existing = read_lockfile(lock_path, pid_checker=pid_checker, process_identity_checker=process_identity_checker) or {}
        raise RuntimeError(
            f"Concurrent training blocked: lock file already exists at {lock_path} "
            f"(status={existing.get('status', 'unknown')}, pid={existing.get('pid')}, "
            f"phase={existing.get('phase')}, pid_reused={existing.get('pid_reused', False)}). "
            'Wait for the active run to finish or inspect/clear a confirmed stale lock manually.'
        ) from exc
    return TrainingLease(
        lock_path=lock_path, outputs_dir=target_dir, token=token, owner_id=owner_id,
        pid=pid, pid_create_time=pid_create_time, process_name=process_name,
        hostname=hostname, entrypoint=entrypoint, phase=phase, is_nested=False,
    )


@contextmanager
def training_lifecycle_lock(
    outputs_dir, *, entrypoint=None, phase='preflight', run_dir=None, attempt_dir=None,
    data_yaml=None, parent_lease=None, pid_checker=None, process_identity_checker=None,
):
    """Fail-closed atomic full-lifecycle lock with explicit capability-based nested lease handoff."""
    target_dir = inside_home(outputs_dir)
    lock_path = inside_home(target_dir / TRAINING_LOCK_FILENAME)
    if parent_lease is not None:
        if not isinstance(parent_lease, TrainingLease):
            raise RuntimeError('Invalid training lock lease object')
        if parent_lease.lock_path.resolve() != lock_path.resolve():
            raise RuntimeError(f'Training lock lease directory mismatch: lease={parent_lease.lock_path}, requested={lock_path}')
        previous_phase = parent_lease.verify_ownership().get('phase')
        child = TrainingLease(
            lock_path=lock_path, outputs_dir=target_dir, token=parent_lease.token,
            owner_id=parent_lease.owner_id, pid=parent_lease.pid,
            pid_create_time=parent_lease.pid_create_time, process_name=parent_lease.process_name,
            hostname=parent_lease.hostname, entrypoint=entrypoint or parent_lease.entrypoint,
            phase=phase or previous_phase, is_nested=True, parent=parent_lease,
        )
        if any(v is not None for v in (phase, run_dir, attempt_dir, data_yaml)):
            child.update_phase(phase, run_dir=run_dir, attempt_dir=attempt_dir, data_yaml=data_yaml)
        try:
            yield child
        finally:
            if previous_phase is not None and child._is_active_handle():
                with suppress(RuntimeError):
                    parent_lease.update_phase(previous_phase)
            child.released = True
        return

    lease = _create_lock_lease(
        lock_path, target_dir, entrypoint=entrypoint, phase=phase, run_dir=run_dir,
        attempt_dir=attempt_dir, data_yaml=data_yaml,
        pid_checker=pid_checker, process_identity_checker=process_identity_checker,
    )
    try:
        yield lease
    finally:
        lease._release_if_owner()


@contextmanager
def training_lock(
    outputs_dir, *, run_dir=None, attempt_dir=None, data_yaml=None, pid_checker=None,
    lease=None, entrypoint=None, phase='training', process_identity_checker=None,
):
    """Backward-compatible wrapper over training_lifecycle_lock yielding the lock Path."""
    with training_lifecycle_lock(
        outputs_dir, entrypoint=entrypoint, phase=phase, run_dir=run_dir,
        attempt_dir=attempt_dir, data_yaml=data_yaml, parent_lease=lease,
        pid_checker=pid_checker, process_identity_checker=process_identity_checker,
    ) as active_lease:
        yield active_lease.lock_path


def _read_results_csv_rows(p):
    rows, nonfinite_events = [], []
    flags = {'loss': False, 'metric': False, 'lr': False}
    with p.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f'Empty or headerless results.csv: {p}')
        clean_fields = [f.strip() for f in reader.fieldnames if f is not None]
        for idx, raw_row in enumerate(reader, 1):
            if None in raw_row:
                raise ValueError(f'Malformed results.csv row {idx}: extra columns')
            cleaned = {(k.strip() if k is not None else ''): (v.strip() if v is not None else '') for k, v in raw_row.items()}
            if not any(cleaned.values()):
                continue
            epoch_val, epoch_bad = _parse_numeric_cell(cleaned.get('epoch'))
            epoch_num = int(round(epoch_val)) if (epoch_val is not None and not epoch_bad) else idx
            time_val, _ = _parse_numeric_cell(cleaned.get('time'))
            parsed_row = {'epoch': epoch_num, 'time_sec': time_val}
            for col in clean_fields:
                if col in {'epoch', 'time'}:
                    continue
                val, is_nonfinite = _parse_numeric_cell(cleaned.get(col))
                parsed_row[col] = val
                if is_nonfinite:
                    if col in LOSS_COLUMNS or 'loss' in col.lower():
                        category = 'loss'
                    elif col in LR_COLUMNS or col.lower().startswith('lr/'):
                        category = 'lr'
                    else:
                        category = 'metric'
                    flags[category] = True
                    nonfinite_events.append({'epoch': epoch_num, 'column': col, 'raw': cleaned.get(col, ''), 'category': category})
            rows.append(parsed_row)
    return rows, nonfinite_events, flags


def _summarize_csv_metrics_and_timing(rows):
    best_map50 = best_ep50 = best_map95 = best_ep95 = best_fit = best_ep_fit = None
    for row in rows:
        ep, m50, m95 = row['epoch'], row.get('metrics/mAP50(B)'), row.get('metrics/mAP50-95(B)')
        if m50 is not None and (best_map50 is None or m50 > best_map50):
            best_map50, best_ep50 = m50, ep
        if m95 is not None and (best_map95 is None or m95 > best_map95):
            best_map95, best_ep95 = m95, ep
        if m50 is not None and m95 is not None and (best_fit is None or m95 > best_fit):
            best_fit, best_ep_fit = m95, ep  # Installed detection Metric.fitness uses weights [0, 0, 0, 1].

    times = [r['time_sec'] for r in rows if r.get('time_sec') is not None and r['time_sec'] >= 0]
    total_elapsed = times[-1] if times else None
    avg_epoch_sec = (total_elapsed / len(times)) if total_elapsed is not None else None
    last_epoch_sec = (times[-1] - times[-2]) if (len(times) >= 2 and times[-1] >= times[-2]) else (times[0] if len(times) == 1 else None)

    latest = rows[-1] if rows else None
    latest_epoch = latest['epoch'] if latest else 0
    loss_summary = {col: {'first': rows[0].get(col), 'latest': latest.get(col)} for col in LOSS_COLUMNS if rows and (col in latest or col in rows[0])}
    latest_metrics = None if latest is None else {
        'epoch': latest_epoch, 'time_sec': latest.get('time_sec'),
        'precision': latest.get('metrics/precision(B)'), 'recall': latest.get('metrics/recall(B)'),
        'mAP50': latest.get('metrics/mAP50(B)'), 'mAP50_95': latest.get('metrics/mAP50-95(B)'),
        'train_box_loss': latest.get('train/box_loss'), 'train_cls_loss': latest.get('train/cls_loss'),
        'train_dfl_loss': latest.get('train/dfl_loss'), 'val_box_loss': latest.get('val/box_loss'),
        'val_cls_loss': latest.get('val/cls_loss'), 'val_dfl_loss': latest.get('val/dfl_loss'),
        'lr_pg0': latest.get('lr/pg0'),
    }
    return {
        'epochs_completed': len(rows), 'latest_epoch': latest_epoch, 'latest_metrics': latest_metrics,
        'best_epoch_by_map50': best_ep50, 'best_map50': best_map50,
        'best_epoch_by_map50_95': best_ep95, 'best_map50_95': best_map95,
        'best_epoch_by_fitness': best_ep_fit, 'best_fitness': round(best_fit, 6) if best_fit is not None else None,
        'epochs_since_best_fitness': (latest_epoch - best_ep_fit) if best_ep_fit is not None else None,
        'epochs_since_best_map50_95': (latest_epoch - best_ep95) if best_ep95 is not None else None,
        'total_elapsed_seconds': round(total_elapsed, 2) if total_elapsed is not None else None,
        'avg_epoch_seconds': round(avg_epoch_sec, 2) if avg_epoch_sec is not None else None,
        'last_epoch_seconds': round(last_epoch_sec, 2) if last_epoch_sec is not None else None,
        'loss_summary': loss_summary,
    }


def parse_results_csv(csv_path, *, now_utc=None):
    """Parse Ultralytics results.csv read-only, detecting NaN/Inf losses and tracking epoch progress."""
    p = on_e(csv_path)
    if not p.is_file():
        raise FileNotFoundError(f'results.csv not found: {p}')
    now, mtime = _utc_now(now_utc), _mtime_utc(p)
    age_seconds = max(0.0, (now - mtime).total_seconds()) if mtime is not None else None
    rows, nonfinite_events, flags = _read_results_csv_rows(p)
    return {
        'path': str(p),
        **_summarize_csv_metrics_and_timing(rows),
        'has_nonfinite_loss': flags['loss'],
        'has_nonfinite_metric': flags['metric'],
        'has_nonfinite_lr': flags['lr'],
        'nonfinite_events': nonfinite_events,
        'file_mtime_utc': mtime.isoformat() if mtime else None,
        'file_age_seconds': round(age_seconds, 1) if age_seconds is not None else None,
    }


def parse_args_yaml(yaml_path):
    """Parse Ultralytics args.yaml read-only and verify CPU/safety policy compliance."""
    import yaml

    p = on_e(yaml_path)
    if not p.is_file():
        raise FileNotFoundError(f'args.yaml not found: {p}')
    try:
        data = yaml.safe_load(p.read_text(encoding='utf-8-sig'))
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid args.yaml {p}: {exc}') from exc
    if not isinstance(data, dict):
        raise ValueError(f'args.yaml must be a mapping: {p}')

    keys = (
        'task', 'mode', 'model', 'data', 'epochs', 'patience', 'batch', 'imgsz',
        'device', 'workers', 'amp', 'cache', 'pretrained', 'resume', 'fliplr',
        'flipud', 'mosaic', 'mixup', 'optimizer', 'lr0', 'warmup_bias_lr',
        'warmup_epochs', 'nbs', 'seed', 'deterministic', 'project', 'name',
    )
    lr0, warmup_bias_lr = data.get('lr0'), data.get('warmup_bias_lr')
    policy_checks = {
        'cpu_only': str(data.get('device', '')).lower() == 'cpu',
        'workers_zero': data.get('workers') == 0,
        'amp_false': data.get('amp') is False,
        'no_fliplr': data.get('fliplr') in (0, 0.0),
        'no_flipud': data.get('flipud') in (0, 0.0),
        'no_cache': data.get('cache') is False,
        'no_resume': data.get('resume') is False,
        'bounded_lr': (
            is_finite_number(lr0) and 0 < lr0 <= 0.01
            and (warmup_bias_lr is None or (is_finite_number(warmup_bias_lr) and 0 <= warmup_bias_lr <= lr0))
        ),
    }
    violations = [name for name, ok in policy_checks.items() if not ok]
    return {
        'path': str(p),
        'settings': {k: data.get(k) for k in keys if k in data},
        'policy_checks': policy_checks,
        'policy_violations': violations,
        'policy_passed': not violations,
    }


def _resolve_train_artifacts(train_dir):
    if train_dir is None:
        return {}
    root = on_e(train_dir)
    if not root.is_dir():
        return {}
    fit_dir = root / 'fit' if (root / 'fit').is_dir() else root
    weights_dir = fit_dir / 'weights'
    return {
        'train_dir': root, 'fit_dir': fit_dir,
        'results_csv': fit_dir / 'results.csv' if (fit_dir / 'results.csv').is_file() else None,
        'args_yaml': fit_dir / 'args.yaml' if (fit_dir / 'args.yaml').is_file() else None,
        'plan_json': root / 'plan.json' if (root / 'plan.json').is_file() else None,
        'best_pt': weights_dir / 'best.pt' if (weights_dir / 'best.pt').is_file() else None,
        'last_pt': weights_dir / 'last.pt' if (weights_dir / 'last.pt').is_file() else None,
    }


def _weight_info(path):
    if path is None or not Path(path).is_file():
        return None
    st = Path(path).stat()
    return {'path': str(path), 'bytes': st.st_size, 'mtime_utc': datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()}


def _load_run_artifacts(run_dir, attempt_dir, now):
    resolved_run = on_e(run_dir) if run_dir is not None else None
    resolved_attempt = on_e(attempt_dir) if attempt_dir is not None else None
    if resolved_run is not None and not resolved_run.is_dir():
        raise FileNotFoundError(f'Training run directory not found: {resolved_run}')
    if resolved_attempt is not None and not resolved_attempt.is_dir():
        raise FileNotFoundError(f'Training attempt directory not found: {resolved_attempt}')
    if (
        resolved_run is not None and resolved_attempt is None
        and (resolved_run / 'status.json').is_file()
        and not (resolved_run / 'fit').is_dir() and not (resolved_run / 'results.csv').is_file()
    ):
        resolved_attempt, resolved_run = resolved_run, None

    status_data = status_error = status_path = None
    if resolved_attempt is not None and (resolved_attempt / 'status.json').is_file():
        status_path = resolved_attempt / 'status.json'
        status_data, status_error = _safe_read_json_file(status_path)
        if resolved_run is None and isinstance(status_data, dict) and status_data.get('training_run'):
            with suppress(ValueError):
                linked = on_e(status_data['training_run'])
                if linked.is_dir():
                    resolved_run = linked

    artifacts = _resolve_train_artifacts(resolved_run)
    results_info = results_error = args_info = args_error = None
    if artifacts.get('results_csv') is not None:
        try:
            results_info = parse_results_csv(artifacts['results_csv'], now_utc=now)
        except (OSError, ValueError) as exc:
            results_error = str(exc)
    if artifacts.get('args_yaml') is not None:
        try:
            args_info = parse_args_yaml(artifacts['args_yaml'])
        except (OSError, ValueError) as exc:
            args_error = str(exc)

    mtimes = [
        mt for p in (status_path, artifacts.get('results_csv'), artifacts.get('best_pt'), artifacts.get('last_pt'), artifacts.get('args_yaml'))
        if p is not None and Path(p).is_file() and (mt := _mtime_utc(p)) is not None
    ]
    latest_mtime = max(mtimes) if mtimes else None
    return {
        'resolved_run': resolved_run, 'resolved_attempt': resolved_attempt,
        'status_data': status_data, 'status_error': status_error,
        'results_info': results_info, 'results_error': results_error,
        'args_info': args_info, 'args_error': args_error,
        'best_info': _weight_info(artifacts.get('best_pt')),
        'last_info': _weight_info(artifacts.get('last_pt')),
        'latest_mtime': latest_mtime,
        'latest_age_seconds': max(0.0, (now - latest_mtime).total_seconds()) if latest_mtime is not None else None,
    }


def _classify_run_state(
    phase, training_completed, error_text, *, active_lock, pid_alive, early_stop_met,
    latest_age_seconds, stale_seconds, results_info, epochs_completed, epochs_max,
):
    if phase == 'failed' or error_text:
        return 'failed', 'none'
    if isinstance(phase, str) and phase.startswith(('stopped', 'discarded')):
        return 'interrupted', 'none'
    if phase == 'early_stopped':
        return 'early_stopped', 'none'
    if phase == 'completed' or (training_completed is True and phase not in ACTIVE_PHASES and not active_lock):
        return ('early_stopped' if early_stop_met else 'completed'), 'none'
    if phase in ACTIVE_PHASES and active_lock:
        return 'running', 'active_lock'
    if pid_alive is False:
        return 'interrupted', 'none'
    if active_lock or pid_alive is True:
        return 'running', ('active_lock' if active_lock else 'pid_alive')
    if phase in ACTIVE_PHASES:
        if latest_age_seconds is not None and latest_age_seconds < stale_seconds:
            return 'running', 'recent_artifact_activity'
        return 'interrupted', 'none'
    if results_info is not None:
        if latest_age_seconds is not None and latest_age_seconds < stale_seconds and (epochs_max is None or epochs_completed < epochs_max):
            return 'running', 'recent_artifact_activity'
        return ('interrupted' if epochs_completed > 0 else 'unknown'), 'none'
    return 'unknown', 'none'


def _collect_run_anomalies_and_health(state, loaded, has_nonfinite_loss, has_nonfinite_metric):
    status_data = loaded['status_data']
    checks = (
        (has_nonfinite_loss, 'nonfinite_loss_detected'),
        (has_nonfinite_metric, 'nonfinite_metric_detected'),
        (bool(loaded['status_error']), 'status_json_parse_error'),
        (bool(loaded['results_error']), 'results_csv_parse_error'),
        (bool(loaded['args_error']), 'args_yaml_parse_error'),
        (loaded['args_info'] is not None and not loaded['args_info']['policy_passed'], 'training_policy_violation'),
        (state == 'failed', 'run_failed'),
        (state == 'interrupted', 'run_interrupted_or_stale'),
        (state in {'completed', 'early_stopped'} and loaded['resolved_run'] is not None and loaded['best_info'] is None, 'missing_best_checkpoint'),
        (isinstance(status_data, dict) and status_data.get('config_restored') is False, 'config_not_restored'),
    )
    anomalies = [code for cond, code in checks if cond]
    if any(code in _CRITICAL_ANOMALIES for code in anomalies):
        return anomalies, 'critical'
    return anomalies, ('warning' if anomalies else 'healthy')


def _build_training_run_report(
    loaded, status_dict, *, state, health, liveness_signal, status_pid, pid_alive, pid_reused,
    epochs_completed, epochs_max, patience, epochs_since_best, has_nonfinite_loss,
    has_nonfinite_metric, anomalies,
):
    results_info, args_info = loaded['results_info'], loaded['args_info']
    progress_pct = remaining_epochs = eta_seconds = None
    if epochs_max and epochs_max > 0:
        progress_pct = round(min(100.0, (epochs_completed / epochs_max) * 100.0), 1)
        remaining_epochs = max(0, int(epochs_max) - int(epochs_completed))
        if state == 'running' and results_info and results_info.get('avg_epoch_seconds') is not None:
            eta_seconds = round(remaining_epochs * results_info['avg_epoch_seconds'], 1)
    resolved_attempt, resolved_run, latest_mtime = loaded['resolved_attempt'], loaded['resolved_run'], loaded['latest_mtime']
    started_utc = status_dict.get('started_utc') or status_dict.get('training_started_utc') or (latest_mtime.isoformat() if latest_mtime else None)
    return {
        'run_id': resolved_attempt.name if resolved_attempt is not None else resolved_run.name,
        'state': state, 'health': health, 'liveness_signal': liveness_signal,
        'pid': status_pid, 'pid_alive': pid_alive, 'pid_reused': pid_reused,
        'attempt_dir': str(resolved_attempt) if resolved_attempt is not None else None,
        'train_dir': str(resolved_run) if resolved_run is not None else None,
        'phase': status_dict.get('phase'), 'started_utc': started_utc,
        'latest_activity_utc': latest_mtime.isoformat() if latest_mtime is not None else None,
        'latest_activity_age_seconds': round(loaded['latest_age_seconds'], 1) if loaded['latest_age_seconds'] is not None else None,
        'epochs_completed': epochs_completed, 'epochs_max': epochs_max, 'patience': patience,
        'progress_pct': progress_pct, 'remaining_epochs': remaining_epochs,
        'eta_seconds': eta_seconds, 'eta_human': _format_duration(eta_seconds),
        'has_nonfinite_loss': has_nonfinite_loss, 'has_nonfinite_metric': has_nonfinite_metric,
        'nonfinite_events': results_info['nonfinite_events'] if results_info else [],
        'latest_metrics': results_info['latest_metrics'] if results_info else None,
        'best_epoch_by_fitness': results_info['best_epoch_by_fitness'] if results_info else None,
        'best_epoch_by_map50': results_info['best_epoch_by_map50'] if results_info else None,
        'best_map50': results_info['best_map50'] if results_info else None,
        'best_epoch_by_map50_95': results_info['best_epoch_by_map50_95'] if results_info else None,
        'best_map50_95': results_info['best_map50_95'] if results_info else None,
        'epochs_since_best': epochs_since_best,
        'avg_epoch_seconds': results_info['avg_epoch_seconds'] if results_info else None,
        'last_epoch_seconds': results_info['last_epoch_seconds'] if results_info else None,
        'weights': {'best_pt': loaded['best_info'], 'last_pt': loaded['last_info']},
        'policy_checks': args_info['policy_checks'] if args_info else None,
        'policy_violations': args_info['policy_violations'] if args_info else [],
        'error': status_dict.get('error') or loaded['status_error'] or loaded['results_error'] or loaded['args_error'],
        'stop_reason': status_dict.get('reason'), 'anomalies': anomalies,
    }


def inspect_training_run(
    run_dir=None, *, attempt_dir=None, lock_info=None, stale_seconds=DEFAULT_STALE_SECONDS,
    now_utc=None, pid_checker=None, process_identity_checker=None,
):
    """Inspect one training run (train_* and/or finetune_attempt_* directory) read-only."""
    if run_dir is None and attempt_dir is None:
        raise ValueError('Either run_dir or attempt_dir is required')
    require_number(stale_seconds, 'stale_seconds', min_val=0, min_inclusive=False, message='stale_seconds must be a positive number')
    loaded = _load_run_artifacts(run_dir, attempt_dir, _utc_now(now_utc))
    results_info, args_info = loaded['results_info'], loaded['args_info']
    status_dict = loaded['status_data'] if isinstance(loaded['status_data'], dict) else {}

    epochs_max = args_info['settings'].get('epochs') if args_info else None
    patience = args_info['settings'].get('patience') if args_info else None
    epochs_max = status_dict.get('epochs_max') if epochs_max is None else epochs_max
    patience = status_dict.get('patience') if patience is None else patience
    epochs_completed = results_info['epochs_completed'] if results_info else status_dict.get('epochs_completed', 0)
    epochs_since_best = None
    if results_info is not None:
        epochs_since_best = results_info.get('epochs_since_best_fitness')
        if epochs_since_best is None:
            epochs_since_best = results_info.get('epochs_since_best_map50_95')

    raw_pid = status_dict.get('pid')
    status_pid = raw_pid if (type(raw_pid) is int and raw_pid > 0) else None
    pid_alive, pid_reused = None, False
    if status_pid is not None:
        pid_alive, _, _, pid_reused = _check_pid_liveness(
            status_pid, _optional_finite_float(status_dict.get('pid_create_time')),
            _optional_nonempty_str(status_dict.get('process_name')),
            pid_checker=pid_checker, process_identity_checker=process_identity_checker,
        )

    early_stop_met = (
        epochs_max is not None and patience is not None and 0 < epochs_completed < epochs_max
        and epochs_since_best is not None and epochs_since_best >= patience
    )
    state, liveness_signal = _classify_run_state(
        status_dict.get('phase'), status_dict.get('training_completed'), status_dict.get('error'),
        active_lock=bool(lock_info and lock_info.get('status') == 'active'),
        pid_alive=pid_alive, early_stop_met=early_stop_met,
        latest_age_seconds=loaded['latest_age_seconds'], stale_seconds=stale_seconds,
        results_info=results_info, epochs_completed=epochs_completed, epochs_max=epochs_max,
    )
    has_nonfinite_loss = bool(results_info and results_info.get('has_nonfinite_loss'))
    has_nonfinite_metric = bool(results_info and results_info.get('has_nonfinite_metric'))
    anomalies, health = _collect_run_anomalies_and_health(state, loaded, has_nonfinite_loss, has_nonfinite_metric)
    return _build_training_run_report(
        loaded, status_dict, state=state, health=health, liveness_signal=liveness_signal,
        status_pid=status_pid, pid_alive=pid_alive, pid_reused=pid_reused,
        epochs_completed=epochs_completed, epochs_max=epochs_max, patience=patience,
        epochs_since_best=epochs_since_best, has_nonfinite_loss=has_nonfinite_loss,
        has_nonfinite_metric=has_nonfinite_metric, anomalies=anomalies,
    )


def _timestamp_from_name(name):
    parts = name.split('_')
    for i in range(len(parts) - 2):
        if len(parts[i]) == 8 and parts[i].isdigit() and len(parts[i + 1]) == 6 and parts[i + 1].isdigit():
            with suppress(ValueError):
                return datetime.strptime(f'{parts[i]}_{parts[i + 1]}', '%Y%m%d_%H%M%S').replace(tzinfo=timezone.utc)
    return None


def _discover_and_pair_runs(root):
    attempt_dirs, train_dirs = [], []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.name.startswith(('train_plan_', 'train_status_')):
            continue
        if entry.name.startswith('train_') and any(((entry / 'fit').is_dir(), (entry / 'results.csv').is_file(), (entry / 'plan.json').is_file())):
            train_dirs.append(entry)
        elif entry.name.startswith('finetune_') and (entry / 'status.json').is_file():
            attempt_dirs.append(entry)

    matched_trains, paired_entries = set(), []
    for att in attempt_dirs:
        st, _ = _safe_read_json_file(att / 'status.json')
        linked_train = None
        if isinstance(st, dict) and st.get('training_run'):
            with suppress(ValueError):
                cand = on_e(st['training_run'])
                if cand in train_dirs:
                    linked_train = cand
        if linked_train is None and isinstance(st, dict):
            anchor = _parse_iso_utc(st.get('training_started_utc')) or _parse_iso_utc(st.get('started_utc')) or _timestamp_from_name(att.name)
            if anchor is not None:
                best_delta = None
                for td in train_dirs:
                    if td in matched_trains:
                        continue
                    td_ts = _timestamp_from_name(td.name) or _mtime_utc(td / 'plan.json') or _mtime_utc(td)
                    if td_ts is None:
                        continue
                    delta = (td_ts - anchor).total_seconds()
                    if -60.0 <= delta <= 900.0 and (best_delta is None or abs(delta) < best_delta):
                        best_delta, linked_train = abs(delta), td
        if linked_train is not None:
            matched_trains.add(linked_train)
        paired_entries.append((att, linked_train))
    paired_entries.extend((None, td) for td in train_dirs if td not in matched_trains)
    return paired_entries


def _classify_outputs_overall(run_reports, locks, visible_processes):
    active_runs = [r for r in run_reports if r['state'] == 'running']
    active_locks = [lk for lk in locks if lk['status'] in {'active', 'foreign_host'}]
    stale_locks = [lk for lk in locks if lk['status'] == 'stale']
    concurrent_detected = len(active_runs) > 1 or len(active_locks) > 1 or (
        bool(active_runs and locks) and any(
            lk.get('run_dir') and all(r.get('train_dir') != lk.get('run_dir') for r in active_runs)
            for lk in active_locks
        )
    )
    blocking = bool(active_runs or locks)
    latest_run = run_reports[0] if run_reports else None
    if concurrent_detected:
        overall_state, overall_health = 'concurrent_conflict', 'critical'
    elif active_runs:
        overall_state = 'running'
        overall_health = (
            'critical' if any(r['health'] == 'critical' for r in active_runs)
            else ('warning' if any(r['health'] == 'warning' for r in active_runs) else 'healthy')
        )
    elif active_locks:
        overall_state, overall_health = 'locked', 'warning'
    elif latest_run is not None:
        overall_state, overall_health = latest_run['state'], latest_run['health']
    else:
        overall_state, overall_health = 'idle', ('warning' if stale_locks else 'healthy')
    if visible_processes and not blocking:
        overall_state, overall_health = 'running_unattributed', 'warning'
    return {
        'overall_state': overall_state, 'overall_health': overall_health,
        'active_run_count': len(active_runs), 'stale_lock_count': len(stale_locks),
        'concurrent_training_detected': concurrent_detected,
        'blocking_lock_or_run': bool(blocking or visible_processes),
        'latest_run': latest_run,
    }


def inspect_outputs_dir(
    outputs_dir=None, *, stale_seconds=DEFAULT_STALE_SECONDS, now_utc=None,
    pid_checker=None, process_identity_checker=None, include_process_scan=True,
):
    """Inspect all training attempts, train runs, and lock files inside an outputs directory (read-only)."""
    root = on_e(CODE_RUNS_DIR if outputs_dir is None else outputs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f'Outputs directory not found: {root}')
    require_number(stale_seconds, 'stale_seconds', min_val=0, min_inclusive=False, message='stale_seconds must be a positive number')

    now = _utc_now(now_utc)
    locks = inspect_training_locks(
        root, now_utc=now, stale_seconds=stale_seconds,
        pid_checker=pid_checker, process_identity_checker=process_identity_checker,
    )
    run_reports = []
    for att, td in _discover_and_pair_runs(root):
        matched_lock = next((
            lk for lk in locks
            if (td is not None and lk.get('run_dir') and str(td).casefold() == str(lk['run_dir']).casefold())
            or (att is not None and lk.get('attempt_dir') and str(att).casefold() == str(lk['attempt_dir']).casefold())
        ), None)
        run_reports.append(inspect_training_run(
            run_dir=td, attempt_dir=att, lock_info=matched_lock, stale_seconds=stale_seconds,
            now_utc=now, pid_checker=pid_checker, process_identity_checker=process_identity_checker,
        ))
    run_reports.sort(key=lambda r: (r.get('latest_activity_utc') or r.get('started_utc') or '', r.get('run_id') or ''), reverse=True)

    project_training_enabled = None
    project_cfg_path = root.parent / 'config' / 'project.json'
    if project_cfg_path.is_file():
        cfg_data, _ = _safe_read_json_file(project_cfg_path)
        if isinstance(cfg_data, dict):
            project_training_enabled = cfg_data.get('training_enabled')

    process_health = _scan_training_processes() if include_process_scan else {
        'available': False, 'visible_training_processes': [], 'note': 'Process scan disabled by caller',
    }
    overall = _classify_outputs_overall(run_reports, locks, process_health.get('visible_training_processes') or [])
    return {
        'schema_version': 1, 'checked_utc': now.isoformat(), 'outputs_dir': str(root), 'read_only': True,
        **overall,
        'total_runs_found': len(run_reports),
        'has_any_nonfinite_loss': any(r['has_nonfinite_loss'] for r in run_reports),
        'project_training_enabled': project_training_enabled,
        'locks': locks, 'process_health': process_health, 'runs': run_reports,
    }


def format_status_report(summary):
    """Format a concise human-readable status summary for terminal output."""
    lines = [
        f"Training Monitor | outputs={summary['outputs_dir']}",
        f"Overall: state={summary['overall_state']} | health={summary['overall_health']} | "
        f"active_runs={summary['active_run_count']} | total_runs={summary['total_runs_found']} | "
        f"locks={len(summary['locks'])} | concurrent_conflict={summary['concurrent_training_detected']}",
    ]
    if summary.get('project_training_enabled') is not None:
        lines.append(f"Project config training_enabled={summary['project_training_enabled']}")
    latest = summary.get('latest_run')
    if latest is None:
        lines.append('No training or finetune attempt directories found.')
    else:
        ep_str = f"{latest['epochs_completed']}/{latest['epochs_max']}" if latest.get('epochs_max') else str(latest['epochs_completed'])
        pct_str = f" ({latest['progress_pct']}%)" if latest.get('progress_pct') is not None else ''
        eta_str = f" | ETA {latest['eta_human']}" if latest.get('eta_human') else ''
        lines.append(f"Latest: {latest['run_id']} | state={latest['state']} | health={latest['health']} | epoch={ep_str}{pct_str}{eta_str}")
        metrics = latest.get('latest_metrics')
        if metrics:
            lines.append(
                f"  Metrics (ep {metrics['epoch']}): mAP50={metrics['mAP50']} | mAP50-95={metrics['mAP50_95']} | "
                f"P={metrics['precision']} | R={metrics['recall']} | "
                f"train_box={metrics['train_box_loss']} | val_box={metrics['val_box_loss']}"
            )
        if latest.get('has_nonfinite_loss'):
            lines.append(f"  ALERT: NaN/Inf loss detected ({len(latest['nonfinite_events'])} event(s))!")
        if latest.get('anomalies'):
            lines.append(f"  Anomalies: {', '.join(latest['anomalies'])}")
        if latest.get('train_dir'):
            lines.append(f"  Train dir: {latest['train_dir']}")
        if latest.get('attempt_dir'):
            lines.append(f"  Attempt dir: {latest['attempt_dir']}")
    for lk in summary.get('locks') or ():
        extra = ([f"phase={lk['phase']}"] if lk.get('phase') else []) + (['pid_reused=True'] if lk.get('pid_reused') else [])
        suffix = (' | ' + ' | '.join(extra)) if extra else ''
        lines.append(f"Lock: {lk['path']} | status={lk['status']} | pid={lk['pid']} | pid_alive={lk['pid_alive']}{suffix}")
    return '\n'.join(lines)
