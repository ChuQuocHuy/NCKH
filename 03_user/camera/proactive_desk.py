"""Proactive torso90 desk cropper, Paper-Veto filter, fair seat scheduler,
and closed-loop CPU budget governor for Wave 6 realtime exam monitoring.

Importing this module performs no filesystem writes and zero top-level heavy
ML/OpenCV/NumPy imports (cv2/numpy are lazily imported only inside Paper-Veto).
"""
import math
from pathlib import Path
import sys
import threading

_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.runtime import is_finite_number, require_number

PROACTIVE_CELL_PHONE_CLASS_ID = 67
PROACTIVE_ALLOWED_CLASS_IDS = (PROACTIVE_CELL_PHONE_CLASS_ID,)

DEFAULT_TORSO90_TOP_FRAC = 0.10
DEFAULT_TORSO90_BOT_PAD = 0.20
DEFAULT_TORSO90_SIDE_PAD = 0.15
DEFAULT_TORSO90_MIN_SIDE = 224
DEFAULT_TORSO90_MAX_SIDE = 416
DEFAULT_TORSO90_IMGSZ = 320

DEFAULT_PAPER_VETO_V_THRESH = 175
DEFAULT_PAPER_VETO_S_THRESH = 45
DEFAULT_PAPER_VETO_BLS_THRESH = 0.45
DEFAULT_PAPER_VETO_MAX_CONF = 0.55
DEFAULT_PAPER_VETO_MAX_GRAD = 30.0

DEFAULT_PROACTIVE_MAX_CROPS = 1
DEFAULT_CPU_BUDGET_MS = 70.0
DEFAULT_CPU_EMA_ALPHA = 0.20
DEFAULT_CPU_BASE_EVERY_N = 3
DEFAULT_CPU_THROTTLED_EVERY_N = 4
DEFAULT_CPU_RESUME_RATIO = 0.85
DEFAULT_CPU_HARD_THROTTLE_RATIO = 1.15


def _valid_frame_hw(frame_shape):
    if not isinstance(frame_shape, (list, tuple)) or len(frame_shape) < 2:
        return None
    raw_h, raw_w = frame_shape[0], frame_shape[1]
    if not is_finite_number(raw_h) or not is_finite_number(raw_w):
        return None
    h, w = int(raw_h), int(raw_w)
    return (h, w) if (h > 0 and w > 0) else None


def _valid_xyxy(coords):
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    if not all(is_finite_number(v) for v in coords):
        return None
    x1, y1, x2, y2 = (float(v) for v in coords)
    return [x1, y1, x2, y2] if (x2 > x1 and y2 > y1) else None


def _clamp_box(xyxy, frame_w, frame_h):
    x1 = max(0.0, min(float(frame_w), xyxy[0]))
    y1 = max(0.0, min(float(frame_h), xyxy[1]))
    x2 = max(0.0, min(float(frame_w), xyxy[2]))
    y2 = max(0.0, min(float(frame_h), xyxy[3]))
    return [x1, y1, x2, y2] if (x2 > x1 and y2 > y1) else None


def build_torso90_desk_crop(
    frame_shape,
    person_xyxy,
    *,
    top_frac=DEFAULT_TORSO90_TOP_FRAC,
    bot_pad=DEFAULT_TORSO90_BOT_PAD,
    side_pad=DEFAULT_TORSO90_SIDE_PAD,
    min_side=DEFAULT_TORSO90_MIN_SIDE,
    max_side=DEFAULT_TORSO90_MAX_SIDE,
):
    """Build G2_torso90 square-ish clamped crop [x1, y1, x2, y2] around torso + desk."""
    top_f = float(require_number(
        top_frac, 'top_frac', min_val=0.0, max_val=0.9, max_inclusive=False,
        message='top_frac must be a finite number in [0.0, 0.9)',
    ))
    bot_p = float(require_number(
        bot_pad, 'bot_pad', min_val=0.0, message='bot_pad must be a finite number >= 0.0',
    ))
    side_p = float(require_number(
        side_pad, 'side_pad', min_val=0.0, message='side_pad must be a finite number >= 0.0',
    ))
    min_s = require_number(
        min_side, 'min_side', min_val=32, integer=True, message='min_side must be an int >= 32',
    )
    max_s = require_number(
        max_side, 'max_side', min_val=min_s, integer=True, message='max_side must be >= min_side',
    )
    hw = _valid_frame_hw(frame_shape)
    box = _valid_xyxy(person_xyxy)
    if hw is None or box is None:
        return None
    frame_h, frame_w = hw
    clamped = _clamp_box(box, frame_w, frame_h)
    if clamped is None:
        return None
    px1, py1, px2, py2 = clamped
    pw, ph = px2 - px1, py2 - py1
    rx1 = px1 - side_p * pw
    rx2 = px2 + side_p * pw
    ry1 = py1 + top_f * ph
    ry2 = py2 + bot_p * ph
    cx = 0.5 * (rx1 + rx2)
    cy = 0.5 * (ry1 + ry2)
    raw_side = max(rx2 - rx1, ry2 - ry1)
    side = int(round(max(float(min_s), min(float(max_s), raw_side))))
    crop_w = min(frame_w, side)
    crop_h = min(frame_h, side)
    cx1 = max(0, min(frame_w - crop_w, int(round(cx - 0.5 * crop_w))))
    cy1 = max(0, min(frame_h - crop_h, int(round(cy - 0.5 * crop_h))))
    return [cx1, cy1, cx1 + crop_w, cy1 + crop_h]


def _empty_paper_stats():
    return {
        'valid': False,
        'bright_low_sat_ratio': 0.0,
        'mean_v': 0.0,
        'mean_s': 0.0,
        'mean_grad': 0.0,
        'roi_area': 0,
    }


def _extract_bgr_roi(frame_bgr, xyxy):
    if frame_bgr is None or not hasattr(frame_bgr, 'shape') or len(frame_bgr.shape) != 3:
        return None
    frame_h, frame_w, channels = int(frame_bgr.shape[0]), int(frame_bgr.shape[1]), int(frame_bgr.shape[2])
    if frame_h < 2 or frame_w < 2 or channels < 3:
        return None
    box = _valid_xyxy(xyxy)
    if box is None:
        return None
    x1 = max(0, min(frame_w - 1, int(math.floor(box[0]))))
    y1 = max(0, min(frame_h - 1, int(math.floor(box[1]))))
    x2 = max(x1, min(frame_w, int(math.ceil(box[2]))))
    y2 = max(y1, min(frame_h, int(math.ceil(box[3]))))
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None
    return frame_bgr[y1:y2, x1:x2, :3]


def compute_paper_veto_stats(
    frame_bgr,
    xyxy,
    *,
    v_thresh=DEFAULT_PAPER_VETO_V_THRESH,
    s_thresh=DEFAULT_PAPER_VETO_S_THRESH,
    cv2_module=None,
):
    """Compute bright-low-saturation ratio and Sobel edge gradient inside a BGR ROI."""
    vt = float(require_number(
        v_thresh, 'v_thresh', min_val=0, max_val=255, message='v_thresh must be in [0, 255]',
    ))
    st = float(require_number(
        s_thresh, 's_thresh', min_val=0, max_val=255, message='s_thresh must be in [0, 255]',
    ))
    roi = _extract_bgr_roi(frame_bgr, xyxy)
    if roi is None:
        return _empty_paper_stats()
    cv2_mod = cv2_module
    if cv2_mod is None:
        import cv2 as cv2_mod
    import numpy as np

    hsv = cv2_mod.cvtColor(roi, cv2_mod.COLOR_BGR2HSV)
    s_chan = hsv[:, :, 1]
    v_chan = hsv[:, :, 2]
    bls_ratio = float(np.mean((v_chan >= vt) & (s_chan <= st)))
    gray = cv2_mod.cvtColor(roi, cv2_mod.COLOR_BGR2GRAY)
    gx = cv2_mod.Sobel(gray, cv2_mod.CV_32F, 1, 0, ksize=3)
    gy = cv2_mod.Sobel(gray, cv2_mod.CV_32F, 0, 1, ksize=3)
    mean_grad = float(np.mean(np.hypot(gx, gy)))
    return {
        'valid': True,
        'bright_low_sat_ratio': round(bls_ratio, 6),
        'mean_v': round(float(np.mean(v_chan)), 3),
        'mean_s': round(float(np.mean(s_chan)), 3),
        'mean_grad': round(mean_grad, 3),
        'roi_area': int(roi.shape[0] * roi.shape[1]),
    }


def is_paper_veto_detection(
    frame_bgr,
    xyxy,
    conf,
    *,
    bls_thresh=DEFAULT_PAPER_VETO_BLS_THRESH,
    max_conf=DEFAULT_PAPER_VETO_MAX_CONF,
    max_grad=DEFAULT_PAPER_VETO_MAX_GRAD,
    v_thresh=DEFAULT_PAPER_VETO_V_THRESH,
    s_thresh=DEFAULT_PAPER_VETO_S_THRESH,
    cv2_module=None,
):
    """Veto low-confidence white-paper false positives while preserving true phones."""
    conf_val = float(require_number(
        conf, 'conf', min_val=0.0, max_val=1.0, message='conf must be a finite number in [0, 1]',
    ))
    bls_t = float(require_number(
        bls_thresh, 'bls_thresh', min_val=0.0, max_val=1.0, min_inclusive=False,
        message='bls_thresh must be a finite number in (0, 1]',
    ))
    max_c = float(require_number(
        max_conf, 'max_conf', min_val=0.0, max_val=1.0, min_inclusive=False,
        message='max_conf must be a finite number in (0, 1]',
    ))
    max_g = float(require_number(
        max_grad, 'max_grad', min_val=0.0, message='max_grad must be a finite number >= 0.0',
    ))
    if conf_val >= max_c:
        return False, {
            'valid': False,
            'skipped_high_conf': True,
            'conf': round(conf_val, 4),
            'veto_reason': None,
        }
    stats = compute_paper_veto_stats(
        frame_bgr, xyxy, v_thresh=v_thresh, s_thresh=s_thresh, cv2_module=cv2_module,
    )
    vetoed = bool(
        stats['valid']
        and conf_val < max_c
        and stats['bright_low_sat_ratio'] >= bls_t
        and stats['mean_grad'] <= max_g
    )
    stats['conf'] = round(conf_val, 4)
    stats['veto_reason'] = 'bright_low_sat_paper' if vetoed else None
    return vetoed, stats


def _normalize_person_tracks(person_tracks):
    valid = []
    seen = set()
    for item in person_tracks or ():
        if not isinstance(item, dict):
            continue
        raw_tid = item.get('track_id')
        tid = str(raw_tid).strip() if raw_tid is not None else ''
        xyxy = _valid_xyxy(item.get('xyxy'))
        if not tid or xyxy is None or tid in seen:
            continue
        seen.add(tid)
        area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
        valid.append({'track_id': tid, 'xyxy': xyxy, 'area': area})
    return valid


class ProactiveSeatScheduler:
    """Fair K=1 seat crop scheduler weighted by staleness, MM-RED progress, and area."""

    def __init__(
        self,
        max_crops_per_turn=DEFAULT_PROACTIVE_MAX_CROPS,
        *,
        min_revisit_seconds=0.0,
        staleness_weight=1.0,
        mm_red_weight=2.0,
        area_weight=0.25,
        crop_params=None,
    ):
        self.max_crops_per_turn = require_number(
            max_crops_per_turn, 'max_crops_per_turn', min_val=1, integer=True,
            message='max_crops_per_turn must be an integer >= 1',
        )
        self.min_revisit_seconds = float(require_number(
            min_revisit_seconds, 'min_revisit_seconds', min_val=0.0,
            message='min_revisit_seconds must be a finite number >= 0.0',
        ))
        self.staleness_weight = float(require_number(
            staleness_weight, 'staleness_weight', min_val=0.0,
            message='staleness_weight must be a finite number >= 0.0',
        ))
        self.mm_red_weight = float(require_number(
            mm_red_weight, 'mm_red_weight', min_val=0.0,
            message='mm_red_weight must be a finite number >= 0.0',
        ))
        self.area_weight = float(require_number(
            area_weight, 'area_weight', min_val=0.0,
            message='area_weight must be a finite number >= 0.0',
        ))
        if crop_params is not None and not isinstance(crop_params, dict):
            raise ValueError('crop_params must be None or a dict')
        self.crop_params = dict(crop_params) if crop_params else {}
        self._last_scan_ts = {}
        self._last_scan_turn = {}
        self._per_track_scans = {}
        self._turn_index = 0
        self._turns_total = 0
        self._crops_scheduled_total = 0
        self._phones_detected_total = 0
        self._paper_vetoed_total = 0
        self._lock = threading.Lock()

    def _score_candidates_unlocked(self, tracks, ts, frame_shape, mm_red_progress):
        hw = _valid_frame_hw(frame_shape) if frame_shape is not None else None
        frame_area = float(hw[0] * hw[1]) if hw is not None else 0.0
        max_box_area = max((t['area'] for t in tracks), default=1.0)
        prog_map = mm_red_progress if isinstance(mm_red_progress, dict) else {}
        never_bonus = max(100, len(tracks) + 1)
        candidates = []
        for idx, tr in enumerate(tracks):
            tid = tr['track_id']
            last_ts = self._last_scan_ts.get(tid)
            if last_ts is not None and self.min_revisit_seconds > 0.0:
                if 0.0 <= (ts - last_ts) < self.min_revisit_seconds:
                    continue
            crop_rect = None
            if frame_shape is not None:
                crop_rect = build_torso90_desk_crop(frame_shape, tr['xyxy'], **self.crop_params)
                if crop_rect is None:
                    continue
            last_turn = self._last_scan_turn.get(tid)
            turns_since = never_bonus if last_turn is None else max(0, self._turn_index - last_turn)
            raw_prog = prog_map.get(tid, 0.0)
            mm_prog = max(0.0, min(1.0, float(raw_prog))) if is_finite_number(raw_prog) else 0.0
            area_ratio = min(1.0, tr['area'] / frame_area) if frame_area > 0.0 else (tr['area'] / max(1.0, max_box_area))
            priority = (
                self.staleness_weight * float(turns_since)
                + self.mm_red_weight * mm_prog
                + self.area_weight * area_ratio
            )
            candidates.append({
                'track_id': tid,
                'xyxy': list(tr['xyxy']),
                'crop_rect': crop_rect,
                'priority': round(priority, 4),
                'turns_since_scan': int(turns_since),
                'mm_red_progress': round(mm_prog, 4),
                '_order': idx,
            })
        candidates.sort(key=lambda item: (-item['priority'], item['_order']))
        return candidates

    def select_seats(self, person_tracks, *, now, frame_shape=None, mm_red_progress=None):
        """Select up to max_crops_per_turn active seats with fair round-robin + priority."""
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        tracks = _normalize_person_tracks(person_tracks)
        with self._lock:
            self._turns_total += 1
            if not tracks:
                return []
            candidates = self._score_candidates_unlocked(tracks, ts, frame_shape, mm_red_progress)
            chosen = candidates[:self.max_crops_per_turn]
            result = []
            for item in chosen:
                tid = item['track_id']
                self._last_scan_ts[tid] = ts
                self._last_scan_turn[tid] = self._turn_index
                self._per_track_scans[tid] = self._per_track_scans.get(tid, 0) + 1
                self._crops_scheduled_total += 1
                out = dict(item)
                del out['_order']
                result.append(out)
            if chosen:
                self._turn_index += 1
            return result

    def record_outcome(self, *, phones_detected=0, paper_vetoed=0):
        """Record proactive crop phone detections and paper-veto suppressions."""
        phones = require_number(
            phones_detected, 'phones_detected', min_val=0, integer=True,
            message='phones_detected must be an integer >= 0',
        )
        vetoed = require_number(
            paper_vetoed, 'paper_vetoed', min_val=0, integer=True,
            message='paper_vetoed must be an integer >= 0',
        )
        with self._lock:
            self._phones_detected_total += phones
            self._paper_vetoed_total += vetoed

    def reset(self):
        """Clear transient per-seat scan timestamps while preserving session totals."""
        with self._lock:
            self._last_scan_ts.clear()
            self._last_scan_turn.clear()

    def summary(self):
        with self._lock:
            return {
                'schema_version': '1.0',
                'enabled': True,
                'proactive_class_ids': list(PROACTIVE_ALLOWED_CLASS_IDS),
                'max_crops_per_turn': self.max_crops_per_turn,
                'min_revisit_seconds': self.min_revisit_seconds,
                'turns_total': self._turns_total,
                'crops_scheduled_total': self._crops_scheduled_total,
                'unique_seats_scanned': len(self._per_track_scans),
                'phones_detected_total': self._phones_detected_total,
                'paper_vetoed_total': self._paper_vetoed_total,
                'per_track_scans': dict(self._per_track_scans),
            }


class ClosedLoopCpuGovernor:
    """EMA closed-loop CPU budget governor controlling proactive crops and aux cadence."""

    def __init__(
        self,
        budget_ms=DEFAULT_CPU_BUDGET_MS,
        *,
        alpha=DEFAULT_CPU_EMA_ALPHA,
        base_every_n=DEFAULT_CPU_BASE_EVERY_N,
        throttled_every_n=DEFAULT_CPU_THROTTLED_EVERY_N,
        resume_ratio=DEFAULT_CPU_RESUME_RATIO,
        hard_throttle_ratio=DEFAULT_CPU_HARD_THROTTLE_RATIO,
    ):
        self.budget_ms = float(require_number(
            budget_ms, 'budget_ms', min_val=0.0, min_inclusive=False,
            message='budget_ms must be a positive finite number',
        ))
        self.alpha = float(require_number(
            alpha, 'alpha', min_val=0.0, max_val=1.0, min_inclusive=False,
            message='alpha must be a finite number in (0, 1]',
        ))
        self.base_every_n = require_number(
            base_every_n, 'base_every_n', min_val=1, integer=True,
            message='base_every_n must be an integer >= 1',
        )
        self.throttled_every_n = require_number(
            throttled_every_n, 'throttled_every_n', min_val=self.base_every_n, integer=True,
            message='throttled_every_n must be an integer >= base_every_n',
        )
        self.resume_ratio = float(require_number(
            resume_ratio, 'resume_ratio', min_val=0.0, max_val=1.0, min_inclusive=False,
            message='resume_ratio must be a finite number in (0, 1]',
        ))
        self.hard_throttle_ratio = float(require_number(
            hard_throttle_ratio, 'hard_throttle_ratio', min_val=1.0,
            message='hard_throttle_ratio must be a finite number >= 1.0',
        ))
        self._ema_ai_ms = None
        self._last_ai_ms = 0.0
        self._peak_ema_ai_ms = 0.0
        self._mode = 'normal'
        self._allow_proactive = True
        self._effective_every_n = self.base_every_n
        self._updates_total = 0
        self._normal_total = 0
        self._shed_proactive_total = 0
        self._throttled_total = 0
        self._lock = threading.Lock()

    def _next_mode_unlocked(self, ema_ms):
        hard_limit = self.budget_ms * self.hard_throttle_ratio
        resume_limit = self.budget_ms * self.resume_ratio
        if ema_ms > hard_limit:
            return 'throttled'
        if self._mode == 'throttled' and ema_ms > self.budget_ms:
            return 'throttled'
        if ema_ms > self.budget_ms:
            return 'shed_proactive'
        if self._mode != 'normal' and ema_ms > resume_limit:
            return 'shed_proactive'
        return 'normal'

    def _state_dict_unlocked(self):
        ema_val = 0.0 if self._ema_ai_ms is None else self._ema_ai_ms
        return {
            'mode': self._mode,
            'ema_ai_ms': round(ema_val, 3),
            'last_ai_ms': round(self._last_ai_ms, 3),
            'budget_ms': self.budget_ms,
            'allow_proactive_crop': self._allow_proactive,
            'effective_every_n': self._effective_every_n,
            'updates_total': self._updates_total,
            'shed_proactive_total': self._shed_proactive_total,
            'throttled_total': self._throttled_total,
        }

    def update(self, ai_ms):
        """Update EMA AI latency and return (allow_proactive_crop, effective_every_n, state)."""
        sample_ms = float(require_number(
            ai_ms, 'ai_ms', min_val=0.0, message='ai_ms must be a finite number >= 0.0',
        ))
        with self._lock:
            if self._ema_ai_ms is None:
                self._ema_ai_ms = sample_ms
            else:
                self._ema_ai_ms = self.alpha * sample_ms + (1.0 - self.alpha) * self._ema_ai_ms
            self._last_ai_ms = sample_ms
            if self._ema_ai_ms > self._peak_ema_ai_ms:
                self._peak_ema_ai_ms = self._ema_ai_ms
            self._mode = self._next_mode_unlocked(self._ema_ai_ms)
            self._updates_total += 1
            if self._mode == 'throttled':
                self._allow_proactive = False
                self._effective_every_n = self.throttled_every_n
                self._throttled_total += 1
            elif self._mode == 'shed_proactive':
                self._allow_proactive = False
                self._effective_every_n = self.base_every_n
                self._shed_proactive_total += 1
            else:
                self._allow_proactive = True
                self._effective_every_n = self.base_every_n
                self._normal_total += 1
            state = self._state_dict_unlocked()
            return self._allow_proactive, self._effective_every_n, state

    def get_state(self):
        with self._lock:
            return self._state_dict_unlocked()

    def summary(self):
        with self._lock:
            ema_val = 0.0 if self._ema_ai_ms is None else self._ema_ai_ms
            return {
                'schema_version': '1.0',
                'enabled': True,
                'budget_ms': self.budget_ms,
                'alpha': self.alpha,
                'base_every_n': self.base_every_n,
                'throttled_every_n': self.throttled_every_n,
                'resume_ratio': self.resume_ratio,
                'hard_throttle_ratio': self.hard_throttle_ratio,
                'final_mode': self._mode,
                'ema_ai_ms': round(ema_val, 3),
                'peak_ema_ai_ms': round(self._peak_ema_ai_ms, 3),
                'effective_every_n': self._effective_every_n,
                'allow_proactive_crop': self._allow_proactive,
                'updates_total': self._updates_total,
                'normal_total': self._normal_total,
                'shed_proactive_total': self._shed_proactive_total,
                'throttled_total': self._throttled_total,
            }
