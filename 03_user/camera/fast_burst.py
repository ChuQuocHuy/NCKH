"""Pure-geometry fast-burst verification, desk motion trigger, peak evidence buffer,
and transient suspect logger for Wave 5 CPU realtime object detection.

Importing this module performs no filesystem writes or heavy ML/OpenCV/NumPy imports.
"""
from collections import deque
import math
from pathlib import Path
import sys
import threading

_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.runtime import is_finite_number, parse_desk_roi, require_imgsz, require_number

DEFAULT_DESK_MOTION_ROI = (0.0, 0.33, 1.0, 1.0)
DEFAULT_MOTION_RESIZE_WH = (160, 80)
DEFAULT_PIXEL_DIFF_THRESH = 18
DEFAULT_MOTION_AREA_THRESH = 0.015
DEFAULT_MOTION_HOLD_SECONDS = 0.25

DEFAULT_BURST_CROP_SCALE = 3.0
DEFAULT_BURST_MIN_SIDE = 224
DEFAULT_BURST_MAX_SIDE = 416
DEFAULT_BURST_MAX_CROPS = 2
DEFAULT_BURST_IMGSZ = 320
DEFAULT_BURST_WINDOW_SECONDS = 1.2
DEFAULT_BURST_MAX_CROP_MISSES = 1

DEFAULT_HYSTERESIS_ENTER_CONF = 0.25
DEFAULT_HYSTERESIS_KEEP_CONF = 0.18
DEFAULT_HYSTERESIS_MIN_IOU = 0.15
DEFAULT_HYSTERESIS_CENTER_EXPAND = 1.5

DEFAULT_PEAK_BUFFER_MAX_ENTRIES = 6
DEFAULT_PEAK_BUFFER_TTL_SECONDS = 3.0

DEFAULT_TRANSIENT_MIN_CONF = 0.55
DEFAULT_TRANSIENT_MAX_RECORDS = 50

_CROP_MERGE_IOU = 0.30
_CROP_MERGE_GAP = 16
_CROP_DEDUPE_IOU = 0.65


def _valid_frame_hw(frame_shape):
    if not isinstance(frame_shape, (list, tuple)) or len(frame_shape) < 2:
        return None
    raw_h, raw_w = frame_shape[0], frame_shape[1]
    if not is_finite_number(raw_h) or not is_finite_number(raw_w):
        return None
    h, w = int(raw_h), int(raw_w)
    return (h, w) if (h > 0 and w > 0) else None


def _burst_valid_xyxy(coords):
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    if not all(is_finite_number(v) for v in coords):
        return None
    x1, y1, x2, y2 = (float(v) for v in coords)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _clamp_xyxy(xyxy, frame_w, frame_h):
    cx1 = max(0.0, min(float(frame_w), xyxy[0]))
    cy1 = max(0.0, min(float(frame_h), xyxy[1]))
    cx2 = max(0.0, min(float(frame_w), xyxy[2]))
    cy2 = max(0.0, min(float(frame_h), xyxy[3]))
    return [cx1, cy1, cx2, cy2] if (cx2 > cx1 and cy2 > cy1) else None


def _burst_box_iou(box_a, box_b):
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def _rect_area(rect):
    return max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])


def _rects_close(rect_a, rect_b, gap):
    return not (
        rect_a[2] + gap < rect_b[0]
        or rect_b[2] + gap < rect_a[0]
        or rect_a[3] + gap < rect_b[1]
        or rect_b[3] + gap < rect_a[1]
    )


def _union_rect(rect_a, rect_b):
    return [
        min(rect_a[0], rect_b[0]),
        min(rect_a[1], rect_b[1]),
        max(rect_a[2], rect_b[2]),
        max(rect_a[3], rect_b[3]),
    ]


def _extract_seed_entry(item):
    if isinstance(item, dict):
        xyxy = _burst_valid_xyxy(item.get('xyxy'))
        if xyxy is None:
            return None
        entry = {'xyxy': xyxy}
        raw_cls = item.get('class_name')
        if isinstance(raw_cls, str) and raw_cls.strip():
            entry['class_name'] = raw_cls.strip()
        raw_conf = item.get('confidence')
        if is_finite_number(raw_conf):
            entry['confidence'] = float(raw_conf)
        if item.get('track_id'):
            entry['track_id'] = str(item['track_id'])
        return entry
    if isinstance(item, (list, tuple)) and len(item) == 3:
        xyxy = _burst_valid_xyxy(item[0])
        if xyxy is None:
            return None
        conf = float(item[2]) if is_finite_number(item[2]) else 0.0
        return {'xyxy': xyxy, 'confidence': conf}
    xyxy = _burst_valid_xyxy(item)
    return {'xyxy': xyxy} if xyxy is not None else None


def _normalize_seed_list(seed_boxes):
    seeds = []
    for item in seed_boxes or ():
        entry = _extract_seed_entry(item)
        if entry is not None:
            seeds.append(entry)
    return seeds


def _center_in_expanded_box(box, seed, factor):
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    scx = 0.5 * (seed[0] + seed[2])
    scy = 0.5 * (seed[1] + seed[3])
    half_w = 0.5 * (seed[2] - seed[0]) * factor
    half_h = 0.5 * (seed[3] - seed[1]) * factor
    return (scx - half_w) <= cx <= (scx + half_w) and (scy - half_h) <= cy <= (scy + half_h)


def _crop_rect_for_seed(xyxy, frame_w, frame_h, *, scale, min_side, max_side):
    cx = 0.5 * (xyxy[0] + xyxy[2])
    cy = 0.5 * (xyxy[1] + xyxy[3])
    base_side = max(xyxy[2] - xyxy[0], xyxy[3] - xyxy[1])
    side = int(round(max(float(min_side), min(float(max_side), base_side * scale))))
    crop_w = min(frame_w, side)
    crop_h = min(frame_h, side)
    rx1 = max(0, min(frame_w - crop_w, int(round(cx - 0.5 * crop_w))))
    ry1 = max(0, min(frame_h - crop_h, int(round(cy - 0.5 * crop_h))))
    return [rx1, ry1, rx1 + crop_w, ry1 + crop_h]


def _merge_burst_candidates(candidates, max_side):
    merged = [dict(c, rect=list(c['rect'])) for c in candidates]
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_list = []
        used = [False] * len(merged)
        for idx, cur in enumerate(merged):
            if used[idx]:
                continue
            used[idx] = True
            rect, conf = list(cur['rect']), cur['conf']
            for jdx in range(idx + 1, len(merged)):
                if used[jdx]:
                    continue
                other = merged[jdx]
                iou = _burst_box_iou(rect, other['rect'])
                if iou < _CROP_MERGE_IOU and not _rects_close(rect, other['rect'], _CROP_MERGE_GAP):
                    continue
                union = _union_rect(rect, other['rect'])
                if (union[2] - union[0]) <= max_side and (union[3] - union[1]) <= max_side:
                    rect = union
                    conf = max(conf, other['conf'])
                    used[jdx] = True
                    changed = True
            next_list.append({'rect': rect, 'conf': conf})
        merged = next_list
    return merged


def _dedupe_burst_candidates(candidates):
    ordered = sorted(candidates, key=lambda c: (c['conf'], _rect_area(c['rect'])), reverse=True)
    kept = []
    for cand in ordered:
        if any(_burst_box_iou(cand['rect'], prev['rect']) >= _CROP_DEDUPE_IOU for prev in kept):
            continue
        kept.append(cand)
    return kept


def build_localized_burst_crop(
    frame_shape,
    seed_boxes,
    *,
    scale=DEFAULT_BURST_CROP_SCALE,
    min_side=DEFAULT_BURST_MIN_SIDE,
    max_side=DEFAULT_BURST_MAX_SIDE,
    max_crops=DEFAULT_BURST_MAX_CROPS,
):
    """Build up to max_crops tight crop rects [x1, y1, x2, y2] around suspect seed boxes."""
    scale_val = float(require_number(scale, 'scale', min_val=1.0, message='scale must be >= 1.0'))
    min_s = require_number(min_side, 'min_side', min_val=32, integer=True, message='min_side must be an int >= 32')
    max_s = require_number(max_side, 'max_side', min_val=min_s, integer=True, message='max_side must be >= min_side')
    max_c = require_number(max_crops, 'max_crops', min_val=1, integer=True, message='max_crops must be an int >= 1')
    hw = _valid_frame_hw(frame_shape)
    if hw is None:
        return []
    frame_h, frame_w = hw
    candidates = []
    for entry in _normalize_seed_list(seed_boxes):
        clamped = _clamp_xyxy(entry['xyxy'], frame_w, frame_h)
        if clamped is None:
            continue
        rect = _crop_rect_for_seed(clamped, frame_w, frame_h, scale=scale_val, min_side=min_s, max_side=max_s)
        candidates.append({'rect': rect, 'conf': float(entry.get('confidence', 0.0))})
    if not candidates:
        return []
    merged = _merge_burst_candidates(candidates, max_s)
    deduped = _dedupe_burst_candidates(merged)
    return [entry['rect'] for entry in deduped[:max_c]]


def map_burst_crop_boxes(raw_boxes, crop_rect, frame_shape):
    """Map crop-local detection dicts back to clamped full-frame coordinates without mutating inputs."""
    hw = _valid_frame_hw(frame_shape)
    valid_crop = _burst_valid_xyxy(crop_rect)
    if hw is None or valid_crop is None:
        return []
    frame_h, frame_w = hw
    ox, oy = valid_crop[0], valid_crop[1]
    mapped = []
    for item in raw_boxes or ():
        if not isinstance(item, dict):
            continue
        local_xyxy = _burst_valid_xyxy(item.get('xyxy'))
        if local_xyxy is None:
            continue
        shifted = [local_xyxy[0] + ox, local_xyxy[1] + oy, local_xyxy[2] + ox, local_xyxy[3] + oy]
        clamped = _clamp_xyxy(shifted, frame_w, frame_h)
        if clamped is None:
            continue
        mapped.append({**item, 'xyxy': clamped})
    return mapped


def _seed_matches_detection(det_xyxy, det_cls, parsed_seeds, *, min_iou, center_expand):
    for seed_xyxy, seed_cls in parsed_seeds:
        if seed_cls is not None and det_cls != seed_cls:
            continue
        if _burst_box_iou(det_xyxy, seed_xyxy) >= min_iou:
            return True
        if _center_in_expanded_box(det_xyxy, seed_xyxy, center_expand):
            return True
    return False


def apply_spatial_hysteresis(
    detections,
    seed_boxes,
    *,
    enter_conf=DEFAULT_HYSTERESIS_ENTER_CONF,
    keep_conf=DEFAULT_HYSTERESIS_KEEP_CONF,
    min_iou=DEFAULT_HYSTERESIS_MIN_IOU,
    center_expand=DEFAULT_HYSTERESIS_CENTER_EXPAND,
):
    """Retain detections >= enter_conf anywhere, and [keep_conf, enter_conf) only near matching seeds."""
    enter_val = float(require_number(
        enter_conf, 'enter_conf', min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
        message='enter_conf must be a finite number in (0, 1)',
    ))
    keep_val = float(require_number(
        keep_conf, 'keep_conf', min_val=0.0, max_val=enter_val, min_inclusive=False, max_inclusive=True,
        message='keep_conf must be a finite number in (0, enter_conf]',
    ))
    iou_val = float(require_number(
        min_iou, 'min_iou', min_val=0.0, max_val=1.0,
        message='min_iou must be a finite number in [0, 1]',
    ))
    expand_val = float(require_number(
        center_expand, 'center_expand', min_val=1.0,
        message='center_expand must be a finite number >= 1.0',
    ))
    parsed_seeds = [
        (entry['xyxy'], entry['class_name'].lower() if 'class_name' in entry else None)
        for entry in _normalize_seed_list(seed_boxes)
    ]
    kept = []
    for det in detections or ():
        if not isinstance(det, dict):
            continue
        xyxy = _burst_valid_xyxy(det.get('xyxy'))
        raw_conf = det.get('confidence')
        if xyxy is None or not is_finite_number(raw_conf):
            continue
        conf = float(raw_conf)
        if conf >= enter_val:
            kept.append({**det, 'xyxy': list(xyxy)})
        elif conf >= keep_val:
            det_cls = str(det.get('class_name', '')).strip().lower()
            if _seed_matches_detection(xyxy, det_cls, parsed_seeds, min_iou=iou_val, center_expand=expand_val):
                kept.append({**det, 'xyxy': list(xyxy)})
    return kept


def _extract_gray_crop(frame, roi, resize_wh, cv2_module=None):
    """Lazily import cv2/numpy to crop desk ROI, convert to grayscale, and downscale."""
    if frame is None or not hasattr(frame, 'shape') or len(frame.shape) < 2:
        return None, None, None
    h, w = int(frame.shape[0]), int(frame.shape[1])
    if h <= 0 or w <= 0:
        return None, None, None
    cv2_mod = cv2_module
    if cv2_mod is None:
        import cv2 as cv2_mod
    if not hasattr(cv2_mod, 'resize') or not hasattr(cv2_mod, 'absdiff'):
        return None, None, None
    import numpy as np

    x1 = max(0, min(w - 1, int(math.floor(roi[0] * w))))
    y1 = max(0, min(h - 1, int(math.floor(roi[1] * h))))
    x2 = max(x1 + 1, min(w, int(math.ceil(roi[2] * w))))
    y2 = max(y1 + 1, min(h, int(math.ceil(roi[3] * h))))
    crop = frame[y1:y2, x1:x2]
    if crop.ndim == 2:
        gray = crop
    elif crop.ndim == 3 and crop.shape[2] == 1:
        gray = crop[:, :, 0]
    elif crop.ndim == 3 and crop.shape[2] >= 3:
        if crop.shape[2] == 4 and hasattr(cv2_mod, 'cvtColor') and hasattr(cv2_mod, 'COLOR_BGRA2GRAY'):
            gray = cv2_mod.cvtColor(crop, cv2_mod.COLOR_BGRA2GRAY)
        elif hasattr(cv2_mod, 'cvtColor') and hasattr(cv2_mod, 'COLOR_BGR2GRAY'):
            gray = cv2_mod.cvtColor(crop[:, :, :3], cv2_mod.COLOR_BGR2GRAY)
        else:
            return None, None, None
    else:
        return None, None, None
    interp = getattr(cv2_mod, 'INTER_AREA', 3)
    small = cv2_mod.resize(gray, (resize_wh[0], resize_wh[1]), interpolation=interp)
    return small, cv2_mod, np


def _validate_resize_wh(resize_wh):
    if not isinstance(resize_wh, (list, tuple)) or len(resize_wh) != 2:
        raise ValueError('resize_wh must be a 2-tuple of integers >= 8')
    rw = require_number(resize_wh[0], 'resize_wh[0]', min_val=8, integer=True, message='resize_wh must be ints >= 8')
    rh = require_number(resize_wh[1], 'resize_wh[1]', min_val=8, integer=True, message='resize_wh must be ints >= 8')
    return (rw, rh)


class DeskMotionTrigger:
    """Thread-safe downscaled desk-ROI absdiff motion trigger with short hold latch."""

    def __init__(
        self,
        desk_roi=None,
        *,
        resize_wh=DEFAULT_MOTION_RESIZE_WH,
        pixel_diff_thresh=DEFAULT_PIXEL_DIFF_THRESH,
        motion_area_thresh=DEFAULT_MOTION_AREA_THRESH,
        hold_seconds=DEFAULT_MOTION_HOLD_SECONDS,
    ):
        self.desk_roi = list(DEFAULT_DESK_MOTION_ROI) if desk_roi is None else parse_desk_roi(desk_roi)
        self.resize_wh = _validate_resize_wh(resize_wh)
        self.pixel_diff_thresh = float(require_number(
            pixel_diff_thresh, 'pixel_diff_thresh', min_val=1, max_val=255,
            message='pixel_diff_thresh must be a finite number in [1, 255]',
        ))
        self.motion_area_thresh = float(require_number(
            motion_area_thresh, 'motion_area_thresh', min_val=0.0, max_val=1.0,
            min_inclusive=False, max_inclusive=True,
            message='motion_area_thresh must be a finite number in (0, 1]',
        ))
        self.hold_seconds = float(require_number(
            hold_seconds, 'hold_seconds', min_val=0.0,
            message='hold_seconds must be a finite number >= 0',
        ))
        self._prev_gray = None
        self._prev_roi_key = None
        self._last_trigger_ts = None
        self._hold_until = None
        self._checks_total = 0
        self._triggers_total = 0
        self._raw_triggers_total = 0
        self._held_triggers_total = 0
        self._last_motion_ratio = 0.0
        self._max_motion_ratio = 0.0
        self._lock = threading.Lock()

    def _is_held_unlocked(self, ts):
        return (
            self.hold_seconds > 0.0
            and self._hold_until is not None
            and self._last_trigger_ts is not None
            and self._last_trigger_ts <= ts <= self._hold_until
        )

    def _record_result_unlocked(self, ts, motion_ratio, raw_trigger):
        self._checks_total += 1
        self._last_motion_ratio = motion_ratio
        if motion_ratio > self._max_motion_ratio:
            self._max_motion_ratio = motion_ratio
        if raw_trigger:
            self._last_trigger_ts = ts
            self._hold_until = ts + self.hold_seconds
            self._triggers_total += 1
            self._raw_triggers_total += 1
            return {'triggered': True, 'motion_ratio': round(motion_ratio, 6), 'held': False}
        if self._is_held_unlocked(ts):
            self._triggers_total += 1
            self._held_triggers_total += 1
            return {'triggered': True, 'motion_ratio': round(motion_ratio, 6), 'held': True}
        return {'triggered': False, 'motion_ratio': round(motion_ratio, 6), 'held': False}

    def check(self, frame, now, desk_roi=None, cv2_module=None):
        """Measure desk-ROI motion ratio on frame at timestamp now and apply hold latch."""
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        roi = self.desk_roi if desk_roi is None else parse_desk_roi(desk_roi)
        small, cv2_mod, np_mod = _extract_gray_crop(frame, roi, self.resize_wh, cv2_module=cv2_module)
        with self._lock:
            if small is None:
                return self._record_result_unlocked(ts, 0.0, False)
            roi_key = (tuple(roi), (int(frame.shape[0]), int(frame.shape[1])))
            if self._prev_gray is None or self._prev_roi_key != roi_key:
                self._prev_gray = small
                self._prev_roi_key = roi_key
                return self._record_result_unlocked(ts, 0.0, False)
            diff = cv2_mod.absdiff(small, self._prev_gray)
            self._prev_gray = small
            changed = int(np_mod.count_nonzero(diff >= self.pixel_diff_thresh))
            ratio = float(changed) / float(max(1, int(diff.size)))
            return self._record_result_unlocked(ts, ratio, ratio >= self.motion_area_thresh)

    def reset_motion(self):
        """Reset transient baseline frame and hold timer while preserving session counters."""
        with self._lock:
            self._prev_gray = None
            self._prev_roi_key = None
            self._last_trigger_ts = None
            self._hold_until = None
            self._last_motion_ratio = 0.0

    def motion_summary(self):
        with self._lock:
            return {
                'desk_roi': list(self.desk_roi),
                'resize_wh': [self.resize_wh[0], self.resize_wh[1]],
                'pixel_diff_thresh': self.pixel_diff_thresh,
                'motion_area_thresh': self.motion_area_thresh,
                'hold_seconds': self.hold_seconds,
                'checks_total': self._checks_total,
                'triggers_total': self._triggers_total,
                'raw_triggers_total': self._raw_triggers_total,
                'held_triggers_total': self._held_triggers_total,
                'last_motion_ratio': round(self._last_motion_ratio, 6),
                'max_motion_ratio': round(self._max_motion_ratio, 6),
            }


class BurstVerifyController:
    """Thread-safe 1.2s burst verification state machine with 1-miss fallback to full@640."""

    def __init__(
        self,
        window_seconds=DEFAULT_BURST_WINDOW_SECONDS,
        max_crop_misses=DEFAULT_BURST_MAX_CROP_MISSES,
        burst_imgsz=DEFAULT_BURST_IMGSZ,
    ):
        self.window_seconds = float(require_number(
            window_seconds, 'window_seconds', min_val=0.0, min_inclusive=False,
            message='window_seconds must be a positive finite number',
        ))
        self.max_crop_misses = require_number(
            max_crop_misses, 'max_crop_misses', min_val=0, integer=True,
            message='max_crop_misses must be an integer >= 0',
        )
        self.burst_imgsz = require_imgsz(
            burst_imgsz, 'burst_imgsz', message='burst_imgsz must be a positive multiple of 32',
        )
        self._active = False
        self._armed_at = None
        self._expires_at = None
        self._seeds = []
        self._consecutive_misses = 0
        self._fallback_full_frame = False
        self._arms_total = 0
        self._burst_calls_total = 0
        self._burst_crop_hits_total = 0
        self._burst_crop_misses_total = 0
        self._fallbacks_to_full_total = 0
        self._expirations_total = 0
        self._lock = threading.Lock()

    def _clear_active_unlocked(self):
        self._active = False
        self._armed_at = None
        self._expires_at = None
        self._seeds = []
        self._consecutive_misses = 0
        self._fallback_full_frame = False

    def _check_expiry_unlocked(self, ts):
        if self._active and (ts > self._expires_at or ts < self._armed_at):
            self._clear_active_unlocked()
            self._expirations_total += 1
        return self._active

    def arm(self, now, seed_boxes):
        """Arm burst verification window around valid suspect seed boxes."""
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        seeds = _normalize_seed_list(seed_boxes)
        if not seeds:
            return False
        with self._lock:
            self._active = True
            self._armed_at = ts
            self._expires_at = ts + self.window_seconds
            self._seeds = seeds
            self._consecutive_misses = 0
            self._fallback_full_frame = (self.max_crop_misses == 0)
            self._arms_total += 1
            return True

    def is_active(self, now):
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        with self._lock:
            return self._check_expiry_unlocked(ts)

    def get_seeds(self, now):
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        with self._lock:
            if not self._check_expiry_unlocked(ts):
                return []
            return [{**s, 'xyxy': list(s['xyxy'])} for s in self._seeds]

    def should_use_burst_crop(self, now):
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        with self._lock:
            return self._check_expiry_unlocked(ts) and (not self._fallback_full_frame) and bool(self._seeds)

    def record_burst_result(self, now, matched_boxes, *, had_suspects):
        """Advance burst state after one burst inference call and latch full@640 fallback on crop miss."""
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        if type(had_suspects) is not bool:
            raise ValueError('had_suspects must be a boolean')
        matched = _normalize_seed_list(matched_boxes)
        with self._lock:
            if not self._check_expiry_unlocked(ts):
                return {'active': False, 'use_full_frame': False, 'consecutive_misses': 0, 'reason': 'inactive'}
            self._burst_calls_total += 1
            if matched:
                self._consecutive_misses = 0
                self._fallback_full_frame = (self.max_crop_misses == 0)
                self._seeds = matched
                self._burst_crop_hits_total += 1
                if not had_suspects:
                    self._clear_active_unlocked()
                    return {'active': False, 'use_full_frame': False, 'consecutive_misses': 0, 'reason': 'resolved'}
                return {
                    'active': True,
                    'use_full_frame': self._fallback_full_frame,
                    'consecutive_misses': 0,
                    'reason': 'hit',
                }
            self._consecutive_misses += 1
            self._burst_crop_misses_total += 1
            if not had_suspects:
                self._clear_active_unlocked()
                return {'active': False, 'use_full_frame': False, 'consecutive_misses': 0, 'reason': 'no_suspects'}
            if self._consecutive_misses >= self.max_crop_misses:
                if not self._fallback_full_frame:
                    self._fallback_full_frame = True
                    self._fallbacks_to_full_total += 1
                return {
                    'active': True,
                    'use_full_frame': True,
                    'consecutive_misses': self._consecutive_misses,
                    'reason': 'fallback_full_frame',
                }
            return {
                'active': True,
                'use_full_frame': False,
                'consecutive_misses': self._consecutive_misses,
                'reason': 'crop_miss',
            }

    def disarm(self):
        with self._lock:
            self._clear_active_unlocked()

    def reset_burst(self):
        with self._lock:
            self._clear_active_unlocked()

    def burst_summary(self):
        with self._lock:
            return {
                'window_seconds': self.window_seconds,
                'max_crop_misses': self.max_crop_misses,
                'burst_imgsz': self.burst_imgsz,
                'active': self._active,
                'fallback_full_frame': self._fallback_full_frame,
                'arms_total': self._arms_total,
                'burst_calls_total': self._burst_calls_total,
                'burst_crop_hits_total': self._burst_crop_hits_total,
                'burst_crop_misses_total': self._burst_crop_misses_total,
                'fallbacks_to_full_total': self._fallbacks_to_full_total,
                'expirations_total': self._expirations_total,
            }


def _normalize_peak_key(key):
    if isinstance(key, str) and key.strip():
        return key.strip()
    if isinstance(key, (tuple, list)) and len(key) == 2:
        tid, cls_name = key
        if isinstance(cls_name, str) and cls_name.strip():
            norm_tid = str(tid) if tid is not None else None
            return (norm_tid, cls_name.strip())
    raise ValueError('PeakEvidenceBuffer key must be a non-empty class_name str or (track_id, class_name) tuple')


def _clone_safe_boxes(safe_boxes):
    cloned = []
    for item in safe_boxes or ():
        if isinstance(item, (list, tuple)) and len(item) == 3 and isinstance(item[0], (list, tuple)):
            cloned.append((list(item[0]), item[1], float(item[2])))
        else:
            cloned.append(item)
    return cloned


def _clone_safe_objects(safe_objects):
    cloned = []
    for item in safe_objects or ():
        if isinstance(item, dict):
            entry = dict(item)
            if isinstance(entry.get('xyxy'), (list, tuple)):
                entry['xyxy'] = list(entry['xyxy'])
            cloned.append(entry)
        else:
            cloned.append(item)
    return cloned


class PeakEvidenceBuffer:
    """Bounded TTL cache retaining the highest-confidence isolated frame snapshot per alert key."""

    def __init__(
        self,
        max_entries=DEFAULT_PEAK_BUFFER_MAX_ENTRIES,
        ttl_seconds=DEFAULT_PEAK_BUFFER_TTL_SECONDS,
    ):
        self.max_entries = require_number(
            max_entries, 'max_entries', min_val=1, integer=True,
            message='max_entries must be an integer >= 1',
        )
        self.ttl_seconds = float(require_number(
            ttl_seconds, 'ttl_seconds', min_val=0.0, min_inclusive=False,
            message='ttl_seconds must be a positive finite number',
        ))
        self._entries = {}
        self._updates_stored_total = 0
        self._ignored_lower_conf_total = 0
        self._pop_hits_total = 0
        self._pop_misses_total = 0
        self._evicted_expired_total = 0
        self._evicted_capacity_total = 0
        self._lock = threading.Lock()

    def _prune_expired_unlocked(self, ts):
        expired = [
            key for key, entry in self._entries.items()
            if (ts - entry['now']) > self.ttl_seconds or ts < entry['now']
        ]
        for key in expired:
            del self._entries[key]
            self._evicted_expired_total += 1

    def _evict_oldest_unlocked(self):
        oldest_key, oldest_ts = None, None
        for key, entry in self._entries.items():
            if oldest_ts is None or entry['now'] < oldest_ts:
                oldest_key, oldest_ts = key, entry['now']
        if oldest_key is not None:
            del self._entries[oldest_key]
            self._evicted_capacity_total += 1

    def record_peak(
        self,
        key,
        *,
        conf,
        raw_frame,
        frame_id,
        safe_boxes,
        safe_objects,
        behavior_track_ids,
        elapsed_ms,
        now,
    ):
        """Store an isolated frame snapshot if key is absent/expired or conf >= existing peak."""
        norm_key = _normalize_peak_key(key)
        conf_val = float(require_number(conf, 'conf', min_val=0.0, max_val=1.0, message='conf must be in [0, 1]'))
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        elapsed_val = float(require_number(elapsed_ms, 'elapsed_ms', min_val=0.0, message='elapsed_ms must be >= 0'))
        if frame_id is not None:
            require_number(frame_id, 'frame_id', integer=True, message='frame_id must be an integer or None')
        with self._lock:
            self._prune_expired_unlocked(ts)
            existing = self._entries.get(norm_key)
            if existing is not None and conf_val < existing['conf']:
                self._ignored_lower_conf_total += 1
                return False
            if existing is None and len(self._entries) >= self.max_entries:
                self._evict_oldest_unlocked()
            frame_copy = raw_frame.copy() if hasattr(raw_frame, 'copy') else raw_frame
            self._entries[norm_key] = {
                'key': norm_key,
                'conf': conf_val,
                'raw_frame': frame_copy,
                'frame_id': frame_id,
                'safe_boxes': _clone_safe_boxes(safe_boxes),
                'safe_objects': _clone_safe_objects(safe_objects),
                'behavior_track_ids': (list(behavior_track_ids) if behavior_track_ids is not None else None),
                'elapsed_ms': elapsed_val,
                'now': ts,
            }
            self._updates_stored_total += 1
            return True

    def pop_peak(self, key, now=None):
        """Pop and return the peak snapshot for key (pruning expired entries if now is provided)."""
        norm_key = _normalize_peak_key(key)
        ts = None if now is None else float(require_number(now, 'now', message='now must be a finite number'))
        with self._lock:
            if ts is not None:
                self._prune_expired_unlocked(ts)
            entry = self._entries.pop(norm_key, None)
            if entry is None:
                self._pop_misses_total += 1
                return None
            self._pop_hits_total += 1
            return entry

    def clear(self):
        """Release all buffered frame snapshots immediately while preserving counters."""
        with self._lock:
            self._entries.clear()

    def buffer_summary(self):
        with self._lock:
            return {
                'max_entries': self.max_entries,
                'ttl_seconds': self.ttl_seconds,
                'current_entries': len(self._entries),
                'updates_stored_total': self._updates_stored_total,
                'ignored_lower_conf_total': self._ignored_lower_conf_total,
                'pop_hits_total': self._pop_hits_total,
                'pop_misses_total': self._pop_misses_total,
                'evicted_expired_total': self._evicted_expired_total,
                'evicted_capacity_total': self._evicted_capacity_total,
            }


def _validate_optional_bbox(bbox_xyxy):
    if bbox_xyxy is None:
        return None
    if not isinstance(bbox_xyxy, (list, tuple)) or len(bbox_xyxy) != 4:
        raise ValueError('bbox_xyxy must be None or a 4-number sequence')
    if not all(is_finite_number(v) for v in bbox_xyxy):
        raise ValueError('bbox_xyxy coordinates must be finite numbers')
    return [int(round(float(v))) for v in bbox_xyxy]


class TransientSuspectLogger:
    """Bounded session-scoped logger for high-confidence 1-hit suspect flashes."""

    def __init__(
        self,
        min_conf=DEFAULT_TRANSIENT_MIN_CONF,
        max_records=DEFAULT_TRANSIENT_MAX_RECORDS,
    ):
        self.min_conf = float(require_number(
            min_conf, 'min_conf', min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
            message='min_conf must be a finite number in (0, 1)',
        ))
        self.max_records = require_number(
            max_records, 'max_records', min_val=1, integer=True,
            message='max_records must be an integer >= 1',
        )
        self._records = deque()
        self._total_recorded = 0
        self._below_min_conf_total = 0
        self._dropped_capacity_total = 0
        self._per_class = {}
        self._lock = threading.Lock()

    def record(
        self,
        *,
        class_name,
        peak_conf,
        frame_id,
        bbox_xyxy,
        started_at_utc,
        duration_seconds,
        track_id=None,
    ):
        """Log one dropped high-confidence suspect event, returning None if peak_conf < min_conf."""
        if not isinstance(class_name, str) or not class_name.strip():
            raise ValueError('class_name must be a non-empty string')
        cls_name = class_name.strip()
        conf_val = float(require_number(
            peak_conf, 'peak_conf', min_val=0.0, max_val=1.0, message='peak_conf must be in [0, 1]',
        ))
        dur_val = float(require_number(
            duration_seconds, 'duration_seconds', min_val=0.0, message='duration_seconds must be >= 0',
        ))
        if frame_id is not None:
            require_number(frame_id, 'frame_id', integer=True, message='frame_id must be an integer or None')
        bbox = _validate_optional_bbox(bbox_xyxy)
        tid = str(track_id) if track_id else None
        with self._lock:
            if conf_val < self.min_conf:
                self._below_min_conf_total += 1
                return None
            self._total_recorded += 1
            rec = {
                'event_id': f'transient_{self._total_recorded:04d}',
                'class_name': cls_name,
                'peak_confidence': round(conf_val, 4),
                'frame_id': frame_id,
                'bbox_xyxy': bbox,
                'started_at_utc': (str(started_at_utc) if started_at_utc is not None else None),
                'duration_seconds': round(dur_val, 3),
                'track_id': tid,
            }
            if len(self._records) >= self.max_records:
                self._records.popleft()
                self._dropped_capacity_total += 1
            self._records.append(rec)
            self._per_class[cls_name] = self._per_class.get(cls_name, 0) + 1
            return {**rec, 'bbox_xyxy': (list(bbox) if bbox is not None else None)}

    def get_records(self):
        with self._lock:
            return [
                {**r, 'bbox_xyxy': (list(r['bbox_xyxy']) if r['bbox_xyxy'] is not None else None)}
                for r in self._records
            ]

    def transient_summary(self):
        with self._lock:
            return {
                'min_conf': self.min_conf,
                'max_records': self.max_records,
                'total_recorded': self._total_recorded,
                'retained_records': len(self._records),
                'below_min_conf_total': self._below_min_conf_total,
                'dropped_capacity_total': self._dropped_capacity_total,
                'per_class': dict(self._per_class),
            }
