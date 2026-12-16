"""Lightweight pure-Python geometric IoU person tracker (P1, P2, ...) for CPU realtime sessions.

Importing this module performs no filesystem writes or heavy ML/OpenCV/NumPy imports.
"""
import math
from pathlib import Path
import sys
import threading

_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.runtime import is_finite_number, require_number

DEFAULT_IOU_THRESHOLD = 0.25
DEFAULT_MAX_MISSING_CALLS = 5
DEFAULT_ASSOCIATION_IOU = 0.10
DEFAULT_CONTAINMENT_DEDUPE_THRESHOLD = 0.80
DEFAULT_SEAT_MIN_CONFIRM_HITS = 2
DEFAULT_SEAT_REACQUIRE_RATIO = 0.45
DEFAULT_SEAT_MAX_MISSING = 30
DEFAULT_SEAT_EMA_ALPHA = 0.15
_ANCHOR_DEDUPE_IOU = 0.65


def _valid_xyxy(coords):
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    if not all(is_finite_number(v) for v in coords):
        return None
    x1, y1, x2, y2 = (float(v) for v in coords)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def box_iou(box_a, box_b):
    """Compute intersection-over-union for two [x1, y1, x2, y2] boxes."""
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def box_containment_ratio(inner, outer):
    """Fraction of inner box area lying inside outer box."""
    inner_area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    if inner_area <= 0.0:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / inner_area


def _expanded_desk_zone(person_xyxy):
    x1, y1, x2, y2 = person_xyxy
    pw, ph = x2 - x1, y2 - y1
    return [x1 - 0.25 * pw, y1, x2 + 0.25 * pw, y2 + 0.50 * ph]


def _center_in_box(box, container):
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    return container[0] <= cx <= container[2] and container[1] <= cy <= container[3]


def _box_area(xyxy):
    return max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1])


def _box_center_diag(xyxy):
    cx = 0.5 * (xyxy[0] + xyxy[2])
    cy = 0.5 * (xyxy[1] + xyxy[3])
    diag = math.hypot(max(0.0, xyxy[2] - xyxy[0]), max(0.0, xyxy[3] - xyxy[1]))
    return cx, cy, max(diag, 1.0)


def _dedupe_anchors(anchors, *, iou_threshold=_ANCHOR_DEDUPE_IOU):
    kept = []
    for xyxy in anchors:
        if any(box_iou(xyxy, prev) >= iou_threshold for prev in kept):
            continue
        kept.append(xyxy)
    return kept


def _dedupe_ranked_entries(entries, *, iou_threshold=_ANCHOR_DEDUPE_IOU, containment_threshold=None):
    """Deduplicate (orig_idx, xyxy, conf) entries, killing nested duplicates when containment_threshold is set."""
    if containment_threshold is None:
        return list(entries), 0
    ordered = sorted(entries, key=lambda e: (-e[2], -_box_area(e[1]), e[0]))
    kept, nested_removed = [], 0
    for orig_idx, xyxy, conf in ordered:
        is_iou_dup = False
        is_nested = False
        for _, prev_xyxy, _ in kept:
            if box_iou(xyxy, prev_xyxy) >= iou_threshold:
                is_iou_dup = True
                break
            if (
                box_containment_ratio(xyxy, prev_xyxy) >= containment_threshold
                or box_containment_ratio(prev_xyxy, xyxy) >= containment_threshold
            ):
                is_nested = True
                break
        if is_iou_dup:
            continue
        if is_nested:
            nested_removed += 1
            continue
        kept.append((orig_idx, xyxy, conf))
    kept.sort(key=lambda e: e[0])
    return kept, nested_removed


def _extract_anchor_xyxy(item):
    if isinstance(item, dict):
        return _valid_xyxy(item.get('xyxy'))
    if isinstance(item, (list, tuple)) and len(item) == 3:
        return _valid_xyxy(item[0])
    return _valid_xyxy(item)


def _extract_anchor_entry(item):
    if isinstance(item, dict):
        xyxy = _valid_xyxy(item.get('xyxy'))
        raw_conf = item.get('confidence', 0.0)
        conf = float(raw_conf) if is_finite_number(raw_conf) else 0.0
        return xyxy, conf
    if isinstance(item, (list, tuple)) and len(item) == 3:
        xyxy = _valid_xyxy(item[0])
        conf = float(item[2]) if is_finite_number(item[2]) else 0.0
        return xyxy, conf
    return _valid_xyxy(item), 0.0


def _build_anchor_boxes_with_stats(behavior_boxes, object_boxes, *, containment_dedupe_threshold=None):
    person_entries = []
    for idx, item in enumerate(object_boxes or ()):
        if isinstance(item, dict) and str(item.get('class_name', '')).strip().lower() == 'person':
            xyxy = _valid_xyxy(item.get('xyxy'))
            if xyxy is not None:
                raw_conf = item.get('confidence', 0.0)
                conf = float(raw_conf) if is_finite_number(raw_conf) else 0.0
                person_entries.append((idx, xyxy, conf))
    if containment_dedupe_threshold is not None:
        kept_entries, nested_removed = _dedupe_ranked_entries(
            person_entries, containment_threshold=containment_dedupe_threshold,
        )
        anchors = [xyxy for _, xyxy, _ in kept_entries]
    else:
        anchors = _dedupe_anchors([xyxy for _, xyxy, _ in person_entries])
        nested_removed = 0
    beh_ranked = []
    for item in behavior_boxes or ():
        if isinstance(item, (list, tuple)) and len(item) == 3:
            xyxy = _valid_xyxy(item[0])
            conf = float(item[2]) if is_finite_number(item[2]) else 0.0
            if xyxy is not None:
                beh_ranked.append((conf, xyxy))
    beh_ranked.sort(key=lambda pair: pair[0], reverse=True)
    for _, xyxy in beh_ranked:
        covered = any(
            box_iou(xyxy, p) >= 0.15 or box_containment_ratio(xyxy, p) >= 0.35
            for p in anchors
        )
        if not covered:
            anchors.append(xyxy)
    return anchors, nested_removed


def _build_anchor_boxes(behavior_boxes, object_boxes):
    anchors, _ = _build_anchor_boxes_with_stats(behavior_boxes, object_boxes)
    return anchors


def _best_track_for_box(xyxy, tracks, *, use_desk_zone=False, min_score=DEFAULT_ASSOCIATION_IOU):
    best_tid, best_score = None, 0.0
    for tid, track_xyxy in tracks:
        target = _expanded_desk_zone(track_xyxy) if use_desk_zone else track_xyxy
        iou = box_iou(xyxy, track_xyxy)
        contain = box_containment_ratio(xyxy, target)
        score = max(iou, 0.5 * contain)
        if score < min_score and _center_in_box(xyxy, target):
            cx, cy = 0.5 * (xyxy[0] + xyxy[2]), 0.5 * (xyxy[1] + xyxy[3])
            tx, ty = 0.5 * (track_xyxy[0] + track_xyxy[2]), 0.5 * (track_xyxy[1] + track_xyxy[3])
            dist = math.hypot(cx - tx, cy - ty)
            score = max(score, 0.15 / (1.0 + dist * 0.005))
        if score >= min_score and (score > best_score or (score == best_score and (best_tid is None or tid < best_tid))):
            best_tid, best_score = tid, score
    return best_tid


def _validate_tracker_wave6_opts(
    containment_dedupe_threshold, seat_anchor_mode, min_confirm_hits,
    seat_reacquire_ratio, seat_max_missing, seat_ema_alpha,
):
    if type(seat_anchor_mode) is not bool:
        raise ValueError('seat_anchor_mode must be a boolean')
    contain_thr = None
    if containment_dedupe_threshold is not None:
        contain_thr = float(require_number(
            containment_dedupe_threshold, 'containment_dedupe_threshold',
            min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=True,
            message='containment_dedupe_threshold must be None or a finite number in (0, 1]',
        ))
    confirm_hits = require_number(
        min_confirm_hits, 'min_confirm_hits', min_val=1, integer=True,
        message='min_confirm_hits must be an integer >= 1',
    )
    reacquire_ratio = float(require_number(
        seat_reacquire_ratio, 'seat_reacquire_ratio',
        min_val=0.0, max_val=2.0, min_inclusive=False, max_inclusive=True,
        message='seat_reacquire_ratio must be a finite number in (0, 2]',
    ))
    seat_missing = require_number(
        seat_max_missing, 'seat_max_missing', min_val=0, integer=True,
        message='seat_max_missing must be an integer >= 0',
    )
    ema_alpha = float(require_number(
        seat_ema_alpha, 'seat_ema_alpha',
        min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=True,
        message='seat_ema_alpha must be a finite number in (0, 1]',
    ))
    return contain_thr, seat_anchor_mode, confirm_hits, reacquire_ratio, seat_missing, ema_alpha


class SimpleIoUTracker:
    """Thread-safe greedy-IoU tracker assigning stable P1, P2, ... IDs across AI calls."""

    def __init__(
        self,
        *,
        iou_threshold=DEFAULT_IOU_THRESHOLD,
        max_missing=DEFAULT_MAX_MISSING_CALLS,
        containment_dedupe_threshold=None,
        seat_anchor_mode=False,
        min_confirm_hits=DEFAULT_SEAT_MIN_CONFIRM_HITS,
        seat_reacquire_ratio=DEFAULT_SEAT_REACQUIRE_RATIO,
        seat_max_missing=DEFAULT_SEAT_MAX_MISSING,
        seat_ema_alpha=DEFAULT_SEAT_EMA_ALPHA,
    ):
        self.iou_threshold = float(require_number(
            iou_threshold, 'iou_threshold', min_val=0.0, max_val=1.0,
            min_inclusive=False, max_inclusive=True,
            message='iou_threshold must be a finite number in (0, 1]',
        ))
        self.max_missing = require_number(
            max_missing, 'max_missing', min_val=0, integer=True,
            message='max_missing must be an integer >= 0',
        )
        (
            self.containment_dedupe_threshold,
            self.seat_anchor_mode,
            self.min_confirm_hits,
            self.seat_reacquire_ratio,
            self.seat_max_missing,
            self.seat_ema_alpha,
        ) = _validate_tracker_wave6_opts(
            containment_dedupe_threshold, seat_anchor_mode, min_confirm_hits,
            seat_reacquire_ratio, seat_max_missing, seat_ema_alpha,
        )
        self._next_id = 1
        self._next_tentative_id = 1
        self._tracks = {}
        self._tentative = {}
        self._tracks_assigned_total = 0
        self._nested_deduped_total = 0
        self._seat_reacquired_total = 0
        self._lock = threading.Lock()

    def _effective_max_missing(self):
        return self.seat_max_missing if self.seat_anchor_mode else self.max_missing

    def reset_tracks(self):
        """Clear all active tracks (e.g. on camera disconnect)."""
        with self._lock:
            self._tracks.clear()
            self._tentative.clear()
            self._next_id = 1
            self._next_tentative_id = 1

    def _spawn_track_unlocked(self, xyxy, *, hits=1):
        tid = f'P{self._next_id}'
        self._next_id += 1
        self._tracks_assigned_total += 1
        cx, cy, diag = _box_center_diag(xyxy)
        self._tracks[tid] = {
            'track_id': tid, 'xyxy': list(xyxy), 'missing': 0, 'hits': int(hits),
            'anchor_cx': cx, 'anchor_cy': cy, 'anchor_diag': diag,
        }
        return tid

    def _update_slot_unlocked(self, slot, xyxy):
        slot['xyxy'] = list(xyxy)
        slot['missing'] = 0
        slot['hits'] += 1
        cx, cy, diag = _box_center_diag(xyxy)
        a = self.seat_ema_alpha
        slot['anchor_cx'] = (1.0 - a) * slot['anchor_cx'] + a * cx
        slot['anchor_cy'] = (1.0 - a) * slot['anchor_cy'] + a * cy
        slot['anchor_diag'] = (1.0 - a) * slot['anchor_diag'] + a * diag

    def _match_pairs_unlocked(self, valid_dets):
        candidates = []
        for tid, track in self._tracks.items():
            for det_idx, xyxy in valid_dets:
                iou = box_iou(track['xyxy'], xyxy)
                if iou >= self.iou_threshold:
                    candidates.append((iou, tid, det_idx))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        matched_tracks, matched_dets = set(), {}
        for _, tid, det_idx in candidates:
            if tid in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets[det_idx] = tid
        return matched_tracks, matched_dets

    def _match_seat_reacquire_unlocked(self, valid_dets, matched_tracks, matched_dets):
        if not self.seat_anchor_mode:
            return
        candidates = []
        for tid, track in self._tracks.items():
            if tid in matched_tracks:
                continue
            acx, acy, adiag = track['anchor_cx'], track['anchor_cy'], track['anchor_diag']
            for det_idx, xyxy in valid_dets:
                if det_idx in matched_dets:
                    continue
                dcx, dcy, ddiag = _box_center_diag(xyxy)
                ratio = math.hypot(dcx - acx, dcy - acy) / max(adiag, ddiag, 1.0)
                if ratio <= self.seat_reacquire_ratio:
                    candidates.append((ratio, tid, det_idx))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, tid, det_idx in candidates:
            if tid in matched_tracks or det_idx in matched_dets:
                continue
            matched_tracks.add(tid)
            matched_dets[det_idx] = tid
            self._seat_reacquired_total += 1

    def _step_tentative_unlocked(self, unmatched_dets):
        candidates = []
        for tent_id, tent in self._tentative.items():
            tcx, tcy, tdiag = _box_center_diag(tent['xyxy'])
            for det_idx, xyxy in unmatched_dets:
                iou = box_iou(tent['xyxy'], xyxy)
                dcx, dcy, ddiag = _box_center_diag(xyxy)
                ratio = math.hypot(dcx - tcx, dcy - tcy) / max(tdiag, ddiag, 1.0)
                if iou >= self.iou_threshold or ratio <= self.seat_reacquire_ratio:
                    candidates.append((-iou, ratio, tent_id, det_idx))
        candidates.sort()
        matched_tent, matched_det, promoted = set(), {}, []
        for _, _, tent_id, det_idx in candidates:
            if tent_id in matched_tent or det_idx in matched_det:
                continue
            matched_tent.add(tent_id)
            matched_det[det_idx] = tent_id
        for det_idx, xyxy in unmatched_dets:
            tent_id = matched_det.get(det_idx)
            if tent_id is not None:
                tent = self._tentative[tent_id]
                tent['xyxy'] = list(xyxy)
                tent['missing'] = 0
                tent['hits'] += 1
                if tent['hits'] >= self.min_confirm_hits:
                    hits_now = tent['hits']
                    del self._tentative[tent_id]
                    tid = self._spawn_track_unlocked(xyxy, hits=hits_now)
                    promoted.append({'track_id': tid, 'xyxy': list(xyxy), 'det_index': det_idx})
            else:
                new_tid = self._next_tentative_id
                self._next_tentative_id += 1
                self._tentative[new_tid] = {'xyxy': list(xyxy), 'missing': 0, 'hits': 1}
        for tent_id in list(self._tentative):
            if tent_id not in matched_tent:
                self._tentative[tent_id]['missing'] += 1
                if self._tentative[tent_id]['missing'] > 1:
                    del self._tentative[tent_id]
        return promoted

    def _update_tracks_internal(self, anchor_boxes, *, apply_containment=True):
        raw_entries = []
        for idx, item in enumerate(anchor_boxes or ()):
            xyxy, conf = _extract_anchor_entry(item)
            if xyxy is not None:
                raw_entries.append((idx, xyxy, conf))
        nested_removed = 0
        if apply_containment and self.containment_dedupe_threshold is not None:
            raw_entries, nested_removed = _dedupe_ranked_entries(
                raw_entries, containment_threshold=self.containment_dedupe_threshold,
            )
        valid_dets = [(idx, xyxy) for idx, xyxy, _ in raw_entries]
        with self._lock:
            self._nested_deduped_total += nested_removed
            matched_tracks, matched_dets = self._match_pairs_unlocked(valid_dets)
            self._match_seat_reacquire_unlocked(valid_dets, matched_tracks, matched_dets)
            assigned, unmatched_dets = [], []
            for det_idx, xyxy in valid_dets:
                tid = matched_dets.get(det_idx)
                if tid is not None:
                    self._update_slot_unlocked(self._tracks[tid], xyxy)
                    assigned.append({'track_id': tid, 'xyxy': list(xyxy), 'det_index': det_idx})
                elif self.seat_anchor_mode and self.min_confirm_hits > 1:
                    unmatched_dets.append((det_idx, xyxy))
                else:
                    tid = self._spawn_track_unlocked(xyxy)
                    assigned.append({'track_id': tid, 'xyxy': list(xyxy), 'det_index': det_idx})
            if self.seat_anchor_mode and self.min_confirm_hits > 1:
                assigned.extend(self._step_tentative_unlocked(unmatched_dets))
                assigned.sort(key=lambda item: item['det_index'])
            max_miss = self._effective_max_missing()
            assigned_ids = {a['track_id'] for a in assigned}
            for tid in list(self._tracks):
                if tid not in matched_tracks and tid not in assigned_ids:
                    self._tracks[tid]['missing'] += 1
                    if self._tracks[tid]['missing'] > max_miss:
                        del self._tracks[tid]
            return assigned

    def update_tracks(self, anchor_boxes):
        """Update tracker state with current frame person/behavior anchor boxes."""
        return self._update_tracks_internal(anchor_boxes, apply_containment=True)

    def assign_detections(self, behavior_boxes, object_boxes=None):
        """Update tracks and associate behavior boxes + aux object dicts to owning track IDs."""
        anchors, nested_removed = _build_anchor_boxes_with_stats(
            behavior_boxes, object_boxes,
            containment_dedupe_threshold=self.containment_dedupe_threshold,
        )
        if nested_removed:
            with self._lock:
                self._nested_deduped_total += nested_removed
        self._update_tracks_internal(anchors, apply_containment=False)
        with self._lock:
            active_tracks = [(tid, list(tr['xyxy'])) for tid, tr in self._tracks.items() if tr['missing'] == 0]
        beh_tids = []
        for item in behavior_boxes or ():
            xyxy = _valid_xyxy(item[0]) if isinstance(item, (list, tuple)) and len(item) == 3 else None
            beh_tids.append(_best_track_for_box(xyxy, active_tracks) if xyxy is not None else None)
        annotated_objs = []
        for item in object_boxes or ():
            if not isinstance(item, dict):
                annotated_objs.append(item)
                continue
            xyxy = _valid_xyxy(item.get('xyxy'))
            is_person = str(item.get('class_name', '')).strip().lower() == 'person'
            tid = _best_track_for_box(xyxy, active_tracks, use_desk_zone=(not is_person)) if xyxy is not None else None
            annotated_objs.append({**item, 'track_id': tid})
        return beh_tids, annotated_objs

    def get_active_tracks(self, *, include_missing=False):
        """Return confirmed active track dicts [{'track_id', 'xyxy', 'missing', 'hits'}]."""
        with self._lock:
            out = [
                {
                    'track_id': tid,
                    'xyxy': list(tr['xyxy']),
                    'missing': int(tr['missing']),
                    'hits': int(tr['hits']),
                }
                for tid, tr in self._tracks.items()
                if include_missing or tr['missing'] == 0
            ]
        out.sort(key=lambda item: item['track_id'])
        return out

    def tracker_summary(self):
        with self._lock:
            return {
                'enabled': True,
                'active_tracks': len(self._tracks),
                'tentative_tracks': len(self._tentative),
                'tracks_assigned_total': self._tracks_assigned_total,
                'iou_threshold': self.iou_threshold,
                'max_missing': self._effective_max_missing(),
                'containment_dedupe_threshold': self.containment_dedupe_threshold,
                'seat_anchor_mode': self.seat_anchor_mode,
                'min_confirm_hits': self.min_confirm_hits if self.seat_anchor_mode else 1,
                'seat_reacquire_ratio': self.seat_reacquire_ratio if self.seat_anchor_mode else None,
                'nested_deduped_total': self._nested_deduped_total,
                'seat_reacquired_total': self._seat_reacquired_total,
            }

    def summary(self):
        """Alias for tracker_summary()."""
        return self.tracker_summary()
