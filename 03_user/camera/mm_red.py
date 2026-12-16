"""Minimax Autocorrelation-Invariant Gapped-Renewal E-Detector (MM-RED-3of4).

Pure Python (`math` + `core.runtime`) Channel-2 sequential detector for evasive
periodic sub-threshold cheating bursts (e.g. 0.4-0.6s micro-peeks repeated every
8-18s). Importing this module performs no filesystem writes and zero heavy ML,
OpenCV, or NumPy imports.
"""
from collections import deque
from datetime import datetime, timezone
import math
from pathlib import Path
import sys
import threading

_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.runtime import is_finite_number, require_number

MM_RED_EVENT_TYPE = 'EVASIVE_PERIODIC_ALERT'
MM_RED_CHANNEL = 'channel_2_mm_red_3of4'
MM_RED_HUD_BADGE = 'CHU KY LIEC (MM-RED)'

DEFAULT_MM_RED_Q1_GRID = (0.009, 0.018, 0.035, 0.070)
DEFAULT_MM_RED_MONITORED_CLASSES = (
    'backwardMove',
    'leftSideMove',
    'passingNotes',
    'rightSideMove',
    'cell phone',
)
DEFAULT_MM_RED_CONFIG = {
    'p0_bound': 0.03,
    'g_ref': 6,
    'threshold_a': 47424.0,
    'q1_grid': DEFAULT_MM_RED_Q1_GRID,
    'cooldown_seconds': 10.0,
    'max_trace_points': 3600,
    'monitored_classes': DEFAULT_MM_RED_MONITORED_CLASSES,
    'grid_steps': 2000,
}

_MM_RED_VI_LABELS = {
    'backwardMove': 'Quay sau',
    'leftSideMove': 'Quay trai',
    'passingNotes': 'Trao giay',
    'rightSideMove': 'Quay phai',
    'cell phone': 'Dien thoai',
    'remote': 'Thiet bi cam tay',
    'book': 'Sach/Tai lieu',
    'small_paper_suspect': 'Giay nho nghi van',
}
_GOLDEN_INV = (math.sqrt(5.0) - 1.0) * 0.5


def _utc_now_iso():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _label_vi(class_name):
    return _MM_RED_VI_LABELS.get(str(class_name), str(class_name))


def phi_m_markov(p, rho, m=3):
    """Exact Markov-1 m-consecutive renewal trigger probability after a clean frame."""
    p_val = float(require_number(
        p, 'p', min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
        message='p must be a finite number in (0, 1)',
    ))
    rho_val = float(require_number(
        rho, 'rho', min_val=0.0, max_val=1.0, min_inclusive=True, max_inclusive=False,
        message='rho must be a finite number in [0, 1)',
    ))
    m_val = require_number(m, 'm', min_val=2, integer=True, message='m must be an integer >= 2')
    q01 = p_val * (1.0 - rho_val)
    q11 = p_val + rho_val * (1.0 - p_val)
    return q01 * (q11 ** (m_val - 1))


def compute_q_sup_m(p0_bound, m=3):
    """Closed-form minimax bound (q_sup, rho_star) for m-consecutive runs (0 < p0 < 1 - 1/m)."""
    m_val = require_number(m, 'm', min_val=2, integer=True, message='m must be an integer >= 2')
    upper_p0 = float(m_val - 1) / float(m_val)
    p0 = float(require_number(
        p0_bound, 'p0_bound', min_val=0.0, max_val=upper_p0,
        min_inclusive=False, max_inclusive=False,
        message=f'p0_bound must satisfy 0 < p0_bound < 1 - 1/{m_val} ({upper_p0:.6f})',
    ))
    rho_star = 1.0 - 1.0 / (float(m_val) * (1.0 - p0))
    if rho_star <= 0.0:
        raise ValueError(f'p0_bound must satisfy 0 < p0_bound < 1 - 1/{m_val} ({upper_p0:.6f})')
    q_sup = (p0 / (1.0 - p0)) * (((m_val - 1) ** (m_val - 1)) / float(m_val ** m_val))
    return float(q_sup), float(rho_star)


def phi_3of4_markov(p, rho):
    """Exact Markov-1 probability of 3-of-4 gapped renewal {111, 1101, 1011} after z=0."""
    p_val = float(require_number(
        p, 'p', min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
        message='p must be a finite number in (0, 1)',
    ))
    rho_val = float(require_number(
        rho, 'rho', min_val=0.0, max_val=1.0, min_inclusive=True, max_inclusive=False,
        message='rho must be a finite number in [0, 1)',
    ))
    q01 = p_val * (1.0 - rho_val)
    q11 = p_val + rho_val * (1.0 - p_val)
    return q01 * (q11 ** 2) + 2.0 * (q01 ** 2) * q11 * (1.0 - q11)


def _golden_maximize_3of4(p0, lo, hi, iterations=30):
    a, b = float(lo), float(hi)
    c = b - _GOLDEN_INV * (b - a)
    d = a + _GOLDEN_INV * (b - a)
    fc = phi_3of4_markov(p0, c)
    fd = phi_3of4_markov(p0, d)
    for _ in range(iterations):
        if fc < fd:
            a = c
            c = d
            fc = fd
            d = a + _GOLDEN_INV * (b - a)
            fd = phi_3of4_markov(p0, d)
        else:
            b = d
            d = c
            fd = fc
            c = b - _GOLDEN_INV * (b - a)
            fc = phi_3of4_markov(p0, c)
    best_rho = 0.5 * (a + b)
    return phi_3of4_markov(p0, best_rho), best_rho


def compute_q_sup_3of4(p0_bound, grid_steps=2000):
    """Minimax upper bound (q_sup_3of4, rho_star_3of4) over rho in [0, 1) for 0 < p0 < 0.5."""
    p0 = float(require_number(
        p0_bound, 'p0_bound', min_val=0.0, max_val=0.5,
        min_inclusive=False, max_inclusive=False,
        message='p0_bound must satisfy 0 < p0_bound < 0.5',
    ))
    steps = require_number(
        grid_steps, 'grid_steps', min_val=100, integer=True,
        message='grid_steps must be an integer >= 100',
    )
    step = 1.0 / float(steps)
    best_val = -1.0
    best_rho = 0.0
    for idx in range(steps):
        rho = idx * step
        val = phi_3of4_markov(p0, rho)
        if val > best_val:
            best_val = val
            best_rho = rho
    lo = max(0.0, best_rho - step)
    hi = min(1.0 - 1e-9, best_rho + step)
    ref_val, ref_rho = _golden_maximize_3of4(p0, lo, hi)
    if ref_val > best_val:
        return float(ref_val), float(ref_rho)
    return float(best_val), float(best_rho)


def _validate_q1_grid(raw_grid, q_sup_3of4):
    if not isinstance(raw_grid, (list, tuple)) or not raw_grid:
        raise ValueError('q1_grid must be a non-empty sequence of finite floats in (q_sup_3of4, 1)')
    parsed = []
    for idx, val in enumerate(raw_grid):
        q1 = float(require_number(
            val, f'q1_grid[{idx}]', min_val=q_sup_3of4, max_val=1.0,
            min_inclusive=False, max_inclusive=False,
            message=f'q1_grid[{idx}] must be strictly in (q_sup_3of4={q_sup_3of4:.6f}, 1.0)',
        ))
        parsed.append(q1)
    return tuple(parsed)


def _validate_monitored_classes(raw_classes):
    if not isinstance(raw_classes, (list, tuple)) or not raw_classes:
        raise ValueError('monitored_classes must be a non-empty sequence of non-empty strings')
    cleaned = []
    for idx, item in enumerate(raw_classes):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f'monitored_classes[{idx}] must be a non-empty string')
        name = item.strip()
        if name not in cleaned:
            cleaned.append(name)
    return tuple(cleaned)


def validate_mm_red_config(config=None):
    """Validate and normalize MM-RED-3of4 configuration dict."""
    if config is not None and not isinstance(config, dict):
        raise ValueError('config must be None or a dict')
    raw = dict(DEFAULT_MM_RED_CONFIG)
    if config is not None:
        unknown = sorted(set(config) - set(DEFAULT_MM_RED_CONFIG))
        if unknown:
            raise ValueError(f'Unknown MM-RED config keys: {", ".join(unknown)}')
        raw.update(config)
    p0_bound = float(require_number(
        raw['p0_bound'], 'p0_bound', min_val=0.0, max_val=0.5,
        min_inclusive=False, max_inclusive=False,
        message='p0_bound must satisfy 0 < p0_bound < 0.5',
    ))
    grid_steps = require_number(
        raw['grid_steps'], 'grid_steps', min_val=100, integer=True,
        message='grid_steps must be an integer >= 100',
    )
    q_sup_3of4, _ = compute_q_sup_3of4(p0_bound, grid_steps=grid_steps)
    return {
        'p0_bound': p0_bound,
        'g_ref': require_number(
            raw['g_ref'], 'g_ref', min_val=1, integer=True,
            message='g_ref must be an integer >= 1',
        ),
        'threshold_a': float(require_number(
            raw['threshold_a'], 'threshold_a', min_val=1.0, min_inclusive=False,
            message='threshold_a must be a finite number > 1.0',
        )),
        'q1_grid': _validate_q1_grid(raw['q1_grid'], q_sup_3of4),
        'cooldown_seconds': float(require_number(
            raw['cooldown_seconds'], 'cooldown_seconds', min_val=0.0,
            message='cooldown_seconds must be a finite number >= 0.0',
        )),
        'max_trace_points': require_number(
            raw['max_trace_points'], 'max_trace_points', min_val=10, integer=True,
            message='max_trace_points must be an integer >= 10',
        ),
        'monitored_classes': _validate_monitored_classes(raw['monitored_classes']),
        'grid_steps': grid_steps,
    }


def _normalize_track_id(raw_tid):
    if raw_tid is None:
        return None
    text = str(raw_tid).strip()
    return text if text else None


def _normalize_optional_bbox(raw_bbox):
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    if not all(is_finite_number(v) for v in raw_bbox):
        return None
    return [int(round(float(v))) for v in raw_bbox]


def _extract_pair_meta(raw_meta):
    if not isinstance(raw_meta, dict):
        return {'bbox_xyxy': None, 'confidence': None}
    bbox = _normalize_optional_bbox(raw_meta.get('bbox_xyxy'))
    raw_conf = raw_meta.get('confidence')
    conf = round(float(raw_conf), 4) if is_finite_number(raw_conf) else None
    return {'bbox_xyxy': bbox, 'confidence': conf}


def _parse_active_pairs(active_pairs):
    parsed = {}
    if not active_pairs:
        return parsed
    if isinstance(active_pairs, dict):
        for key, raw_meta in active_pairs.items():
            if not isinstance(key, (tuple, list)) or len(key) != 2:
                continue
            cls_name = str(key[1]).strip() if key[1] is not None else ''
            if cls_name:
                parsed[(_normalize_track_id(key[0]), cls_name)] = _extract_pair_meta(raw_meta)
        return parsed
    for item in active_pairs:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        cls_name = str(item[1]).strip() if item[1] is not None else ''
        if cls_name:
            parsed[(_normalize_track_id(item[0]), cls_name)] = {'bbox_xyxy': None, 'confidence': None}
    return parsed


def _parse_extra_evaluated_pairs(extra_evaluated_pairs, monitored_set):
    parsed = set()
    for item in extra_evaluated_pairs or ():
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        cls_name = str(item[1]).strip() if item[1] is not None else ''
        if cls_name in monitored_set:
            parsed.add((_normalize_track_id(item[0]), cls_name))
    return parsed


def _new_slot(g_ref, n_grid):
    return {
        'in_trial': False,
        'hits': 0,
        'elapsed': 0,
        'clean': int(g_ref),
        'm_vec': [0.0] * int(n_grid),
        'm_mix': 0.0,
        'peak_m_mix': 0.0,
        'progress_ratio': 0.0,
        'renewal_trials': 0,
        'renewal_hits': 0,
        'steps_total': 0,
        'last_alert_ts': None,
        'alerts_total': 0,
        'last_seen_ts': None,
        'last_bbox': None,
        'last_conf': None,
    }


def _advance_renewal_trial(slot, z_t, g_ref):
    """Step the 3-of-4 gapped-renewal state machine; return None, 0, or 1."""
    if slot['in_trial']:
        slot['hits'] += z_t
        slot['elapsed'] += 1
        if slot['hits'] == 3:
            slot['in_trial'] = False
            slot['clean'] = 0
            return 1
        if slot['hits'] + (4 - slot['elapsed']) < 3:
            slot['in_trial'] = False
            slot['clean'] = 1 if z_t == 0 else 0
            return 0
        return None
    if slot['clean'] >= g_ref:
        if z_t == 0:
            slot['clean'] += 1
            return 0
        slot['in_trial'] = True
        slot['hits'] = 1
        slot['elapsed'] = 1
        return None
    slot['clean'] = (slot['clean'] + 1) if z_t == 0 else 0
    return None


def _build_evasive_event(alert_id, tid, cls_name, slot, threshold_a, frame_id, ts):
    return {
        'alert_id': alert_id,
        'event_type': MM_RED_EVENT_TYPE,
        'channel': MM_RED_CHANNEL,
        'track_id': tid,
        'class_name': cls_name,
        'label_vi': _label_vi(cls_name),
        'm_mix': round(slot['m_mix'], 4),
        'threshold_a': float(threshold_a),
        'progress_ratio': 1.0,
        'renewal_hits': int(slot['renewal_hits']),
        'renewal_trials': int(slot['renewal_trials']),
        'frame_id': int(frame_id) if frame_id is not None else None,
        'timestamp_monotonic': round(ts, 4),
        'triggered_utc': _utc_now_iso(),
        'bbox_xyxy': list(slot['last_bbox']) if slot['last_bbox'] is not None else None,
        'confidence': slot['last_conf'],
        'evidence_hud_path': None,
        'evidence_raw_path': None,
    }


class MMRed3of4Detector:
    """Thread-safe Channel-2 MM-RED-3of4 mixture Shiryaev-Roberts detector."""

    def __init__(self, config=None):
        self.config = validate_mm_red_config(config)
        self.p0_bound = self.config['p0_bound']
        self.g_ref = self.config['g_ref']
        self.threshold_a = self.config['threshold_a']
        self.q1_grid = self.config['q1_grid']
        self.cooldown_seconds = self.config['cooldown_seconds']
        self.max_trace_points = self.config['max_trace_points']
        self.monitored_classes = self.config['monitored_classes']
        self._monitored_set = frozenset(self.monitored_classes)
        self.q_sup_3of4, self.rho_star_3of4 = compute_q_sup_3of4(
            self.p0_bound, grid_steps=self.config['grid_steps'],
        )
        self.q_sup_3consec, self.rho_star_3consec = compute_q_sup_m(self.p0_bound, m=3)
        self._e1 = tuple(q1 / self.q_sup_3of4 for q1 in self.q1_grid)
        self._e0 = tuple((1.0 - q1) / (1.0 - self.q_sup_3of4) for q1 in self.q1_grid)
        self._n_grid = len(self.q1_grid)
        self._log10_a = math.log10(max(10.0, self.threshold_a))
        self._slots = {}
        self._events = []
        self._evidence_records = []
        self._frame_trace = deque(maxlen=self.max_trace_points)
        self._alert_seq = 0
        self._frames_updated_total = 0
        self._renewal_trials_total = 0
        self._renewal_hits_total = 0
        self._cooldown_suppressed_total = 0
        self._alerts_per_class = {}
        self._peak_m_mix = 0.0
        self._peak_progress_ratio = 0.0
        self._lock = threading.Lock()

    def _compute_progress(self, m_mix):
        return min(1.0, math.log10(max(1.0, m_mix)) / self._log10_a)

    def _step_slot_unlocked(self, tid, cls_name, slot, z_t, ts, frame_id, meta=None):
        slot['steps_total'] += 1
        slot['last_seen_ts'] = ts
        if meta is not None:
            if meta['bbox_xyxy'] is not None:
                slot['last_bbox'] = list(meta['bbox_xyxy'])
            if meta['confidence'] is not None:
                slot['last_conf'] = meta['confidence']
        emit = _advance_renewal_trial(slot, z_t, self.g_ref)
        if emit is None:
            return None
        slot['renewal_trials'] += 1
        self._renewal_trials_total += 1
        if emit == 1:
            slot['renewal_hits'] += 1
            self._renewal_hits_total += 1
        factors = self._e1 if emit == 1 else self._e0
        slot['m_vec'] = [(m_val + 1.0) * f_val for m_val, f_val in zip(slot['m_vec'], factors)]
        m_mix = sum(slot['m_vec']) / float(self._n_grid)
        progress = self._compute_progress(m_mix)
        slot['m_mix'] = m_mix
        slot['progress_ratio'] = progress
        if m_mix > slot['peak_m_mix']:
            slot['peak_m_mix'] = m_mix
        if m_mix > self._peak_m_mix:
            self._peak_m_mix = m_mix
        if progress > self._peak_progress_ratio:
            self._peak_progress_ratio = progress
        if m_mix < self.threshold_a:
            return None
        in_cooldown = (
            slot['last_alert_ts'] is not None
            and (ts - slot['last_alert_ts']) < self.cooldown_seconds
        )
        event = None
        if in_cooldown:
            self._cooldown_suppressed_total += 1
        else:
            self._alert_seq += 1
            alert_id = f'EVASIVE-{self._alert_seq:04d}'
            event = _build_evasive_event(alert_id, tid, cls_name, slot, self.threshold_a, frame_id, ts)
            slot['last_alert_ts'] = ts
            slot['alerts_total'] += 1
            self._events.append(event)
            self._alerts_per_class[cls_name] = self._alerts_per_class.get(cls_name, 0) + 1
        slot['m_vec'] = [0.0] * self._n_grid
        slot['m_mix'] = 0.0
        slot['progress_ratio'] = 0.0
        return event

    def update(
        self,
        active_pairs,
        *,
        now,
        frame_id=None,
        evaluated_classes=None,
        extra_evaluated_pairs=None,
    ):
        """Step evaluated (track_id, class_name) pairs; never feed z=0 to unevaluated classes."""
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        if frame_id is not None:
            require_number(frame_id, 'frame_id', integer=True, message='frame_id must be an integer or None')
        if evaluated_classes is None:
            eval_set = self._monitored_set
        else:
            eval_set = frozenset(str(c).strip() for c in evaluated_classes) & self._monitored_set
        extra_eval = _parse_extra_evaluated_pairs(extra_evaluated_pairs, self._monitored_set)
        parsed_active = _parse_active_pairs(active_pairs)
        emitted = []
        with self._lock:
            self._frames_updated_total += 1
            active_eval_keys = {
                key for key in parsed_active
                if key[1] in eval_set or key in extra_eval
            }
            existing_eval_keys = {
                key for key in self._slots
                if key[1] in eval_set or key in extra_eval
            }
            all_keys = sorted(
                active_eval_keys | existing_eval_keys,
                key=lambda item: ('' if item[0] is None else item[0], item[1]),
            )
            for key in all_keys:
                tid, cls_name = key
                slot = self._slots.setdefault(key, _new_slot(self.g_ref, self._n_grid))
                is_hit = key in active_eval_keys
                meta = parsed_active[key] if is_hit else None
                event = self._step_slot_unlocked(tid, cls_name, slot, 1 if is_hit else 0, ts, frame_id, meta)
                if event is not None:
                    emitted.append(dict(event))
            max_m_now = max((s['m_mix'] for s in self._slots.values()), default=0.0)
            max_prog_now = max((s['progress_ratio'] for s in self._slots.values()), default=0.0)
            self._frame_trace.append({
                'frame_id': int(frame_id) if frame_id is not None else None,
                'ts': round(ts, 4),
                'evaluated_classes': sorted(eval_set),
                'extra_evaluated_count': len(extra_eval),
                'max_m_mix': round(max_m_now, 4),
                'max_progress_ratio': round(max_prog_now, 4),
                'alerts_emitted': len(emitted),
            })
        return emitted

    def attach_evidence_record(self, alert_id, evidence_record):
        """Attach saved raw/HUD evidence paths to a logged Channel-2 event."""
        if not isinstance(evidence_record, dict):
            raise ValueError('evidence_record must be a dict')
        with self._lock:
            self._evidence_records.append(dict(evidence_record))
            for item in self._events:
                if item['alert_id'] == alert_id:
                    item['evidence_hud_path'] = evidence_record.get('hud_path')
                    item['evidence_raw_path'] = evidence_record.get('raw_path')
                    if 'evidence_frame_source' in evidence_record:
                        item['evidence_frame_source'] = evidence_record['evidence_frame_source']
                    break

    def get_evidence_records(self):
        with self._lock:
            return [dict(rec) for rec in self._evidence_records]

    def get_frame_trace(self):
        with self._lock:
            return [dict(pt) for pt in self._frame_trace]

    def _build_top_entries_unlocked(self):
        ranked = sorted(
            self._slots.items(),
            key=lambda item: (item[1]['progress_ratio'], item[1]['m_mix'], item[1]['renewal_hits']),
            reverse=True,
        )
        top_entries = []
        track_max_progress = {}
        for (tid, cls_name), slot in ranked:
            prog = float(slot['progress_ratio'])
            if tid is not None:
                prev = track_max_progress.get(tid, 0.0)
                if prog > prev:
                    track_max_progress[tid] = round(prog, 4)
            if len(top_entries) < 3:
                top_entries.append({
                    'track_id': tid,
                    'class_name': cls_name,
                    'label_vi': _label_vi(cls_name),
                    'm_mix': round(slot['m_mix'], 4),
                    'progress_ratio': round(prog, 4),
                    'progress_pct': int(round(prog * 100.0)),
                    'renewal_hits': int(slot['renewal_hits']),
                    'alerts_total': int(slot['alerts_total']),
                    'in_trial': bool(slot['in_trial']),
                })
        return top_entries, track_max_progress

    def get_hud_status(self, now=None, *, alert_flash_seconds=4.0):
        """Return compact HUD-ready Channel-2 progress and alert badge snapshot."""
        ts = None if now is None else float(require_number(now, 'now', message='now must be a finite number'))
        flash_s = float(require_number(
            alert_flash_seconds, 'alert_flash_seconds', min_val=0.0,
            message='alert_flash_seconds must be a finite number >= 0.0',
        ))
        with self._lock:
            top_entries, track_max_progress = self._build_top_entries_unlocked()
            last_alert = dict(self._events[-1]) if self._events else None
            active_alert = False
            if last_alert is not None:
                if ts is None:
                    active_alert = True
                else:
                    delta = ts - float(last_alert['timestamp_monotonic'])
                    active_alert = 0.0 <= delta <= flash_s
            top = top_entries[0] if top_entries else None
            if active_alert and last_alert is not None:
                top_tid = last_alert['track_id']
                top_cls = last_alert['class_name']
                top_vi = last_alert['label_vi']
                top_m = float(last_alert['m_mix'])
                top_prog = 1.0
                top_hits = int(last_alert['renewal_hits'])
            elif top is not None:
                top_tid = top['track_id']
                top_cls = top['class_name']
                top_vi = top['label_vi']
                top_m = float(top['m_mix'])
                top_prog = float(top['progress_ratio'])
                top_hits = int(top['renewal_hits'])
            else:
                top_tid, top_cls, top_vi = None, None, None
                top_m, top_prog, top_hits = 0.0, 0.0, 0
            return {
                'enabled': True,
                'active_alert': active_alert,
                'alert_badge_text': MM_RED_HUD_BADGE if active_alert else None,
                'top_track_id': top_tid,
                'top_class_name': top_cls,
                'top_label_vi': top_vi,
                'top_m_mix': round(top_m, 4),
                'top_progress_ratio': round(top_prog, 4),
                'top_progress_pct': int(round(top_prog * 100.0)),
                'top_renewal_hits': top_hits,
                'alerts_total': len(self._events),
                'tracked_pairs_count': len(self._slots),
                'top_entries': top_entries,
                'track_max_progress': track_max_progress,
                'last_alert': last_alert,
            }

    def shift_pause_offset(self, paused_seconds):
        """Shift monotonic timestamps forward so paused time does not affect cooldown."""
        delta = float(require_number(
            paused_seconds, 'paused_seconds', min_val=0.0,
            message='paused_seconds must be a finite number >= 0.0',
        ))
        if delta == 0.0:
            return
        with self._lock:
            for slot in self._slots.values():
                if slot['last_alert_ts'] is not None:
                    slot['last_alert_ts'] += delta
                if slot['last_seen_ts'] is not None:
                    slot['last_seen_ts'] += delta

    def clear_state(self):
        """Reset active per-track slots on reconnect while preserving logged events."""
        with self._lock:
            self._slots.clear()

    def summary(self, *, include_trace=False):
        """Build JSON-serializable session.json['mm_red'] summary block."""
        with self._lock:
            out = {
                'schema_version': '1.0',
                'enabled': True,
                'algorithm': 'MM-RED-3of4',
                'config': {
                    'p0_bound': self.p0_bound,
                    'g_ref': self.g_ref,
                    'threshold_a': self.threshold_a,
                    'q1_grid': list(self.q1_grid),
                    'cooldown_seconds': self.cooldown_seconds,
                    'max_trace_points': self.max_trace_points,
                    'monitored_classes': list(self.monitored_classes),
                    'grid_steps': self.config['grid_steps'],
                },
                'theory': {
                    'q_sup_3of4': round(self.q_sup_3of4, 8),
                    'rho_star_3of4': round(self.rho_star_3of4, 6),
                    'q_sup_3consec': round(self.q_sup_3consec, 8),
                    'rho_star_3consec': round(self.rho_star_3consec, 6),
                },
                'frames_updated_total': self._frames_updated_total,
                'tracked_pairs_total': len(self._slots),
                'renewal_trials_total': self._renewal_trials_total,
                'renewal_hits_total': self._renewal_hits_total,
                'alerts_total': len(self._events),
                'cooldown_suppressed_total': self._cooldown_suppressed_total,
                'alerts_per_class': dict(self._alerts_per_class),
                'peak_m_mix': round(self._peak_m_mix, 4),
                'peak_progress_ratio': round(self._peak_progress_ratio, 4),
                'events': [dict(ev) for ev in self._events],
                'evidence_pairs_saved': len(self._evidence_records),
                'trace_points_recorded': len(self._frame_trace),
            }
            if include_trace:
                out['frame_trace'] = [dict(pt) for pt in self._frame_trace]
            return out
