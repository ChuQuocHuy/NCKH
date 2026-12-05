"""One webcam or backup demo video: bounded latest-frame slots, separate capture/inference workers.
Adapted from RealTime_System/test_yolo_v3.py. No camera starts on import.
"""
from collections import Counter, deque
from contextlib import suppress
from datetime import datetime, timezone
from importlib import import_module
import inspect
from pathlib import Path
import math
import sys
import threading
import time

_USER_DIR = str(Path(__file__).resolve().parents[1])
_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
for _p in (_USER_DIR, _CODE_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_runtime = import_module('core.runtime')
NAMES = _runtime.NAMES
OBJECT_DEVICE_PROFILES = _runtime.OBJECT_DEVICE_PROFILES
run_cli = _runtime.run_cli
load_config = _runtime.load_config
inference_options = _runtime.inference_options
offline = _runtime.offline
new_run = _runtime.new_run
write_json = _runtime.write_json
on_e = _runtime.on_e
inside_home = _runtime.inside_home
sha256 = _runtime.sha256
is_finite_number = _runtime.is_finite_number
require_number = _runtime.require_number
require_imgsz = _runtime.require_imgsz
parse_class_conf = _runtime.parse_class_conf
normalize_aux_class_name = _runtime.normalize_aux_class_name
split_class_conf = _runtime.split_class_conf
parse_desk_roi = _runtime.parse_desk_roi

# Public and test-verified HUD re-exports from camera.hud
from camera.hud import (
    BACKUP_VIDEO_BADGE,
    BEHAVIOR_VI_LABELS,
    CONTROLS_TEXT,
    DISCLAIMER_TEXT,
    LIVE_WEBCAM_BADGE,
    OFFLINE_FRAMES_BADGE,
    STATUS_DISCONNECTED,
    STATUS_PAUSED,
    STATUS_RUNNING,
    STATUS_STALE,
    _CLASS_COLORS_BGR,
    _compute_box_label_layout,
    _fit_text_to_width,
    _normalize_shape,
    _resolve_hud_bar_geometry,
    draw_frame_overlay,
    format_hud_text,
    format_status_panel,
    render_disconnect_banner,
)
# Public alert confirmation re-exports from camera.alerts
from camera.alerts import (
    ALERT_BADGE_CONFIRMED,
    ALERT_BADGE_NORMAL,
    ALERT_BADGE_SUSPECT,
    ALERT_CATEGORIES,
    ALERT_LEVEL_CONFIRMED,
    ALERT_LEVEL_NORMAL,
    ALERT_LEVEL_SUSPECT,
    AUX_ALERTABLE_CLASSES,
    AlertConfirmationEngine,
    DEFAULT_ALERTABLE_CLASSES,
    NON_ALERTABLE_CLASSES,
    alert_category_for_class,
    save_alert_evidence_pair,
    validate_alert_config,
    write_evidence_manifest,
)
# Public exam-paper / small-paper detector re-exports from camera.paper_monitor
from camera.paper_monitor import (
    EXAM_PAPER_CLASS,
    SMALL_PAPER_CLASS,
    classify_paper_candidates,
    detect_paper_sheets,
    extract_yolo_paper_boxes,
    filter_paper_boxes_by_desk_roi,
    normalize_paper_class_name,
    validate_paper_config,
)
from camera.object_roi import (
    ROI_FULL_REFRESH_EVERY,
    ROI_IMGSZ,
    ROI_PERSON_CACHE_MAX_AGE,
    build_object_roi_rects,
    collect_roi_seeds,
    nms_roi_object_boxes,
    offset_roi_object_boxes,
)


class Latest:

    def __init__(self):
        self.lock = threading.Lock()
        self.value = None

    def put(self, value):
        with self.lock:
            self.value = value

    def get(self):
        with self.lock:
            return self.value


class TemporalBehaviorFilter:
    """Pure, deterministic per-AI-call temporal persistence filter for class jitter suppression."""

    def __init__(self, min_hits=1, window=4):
        self.min_hits = require_number(min_hits, 'min_hits', min_val=1, integer=True,
                                       message='min_hits must be an integer >= 1')
        self.window = require_number(window, 'window', min_val=self.min_hits, integer=True,
                                     message='window must be an integer >= min_hits')
        self._history = deque(maxlen=self.window)
        self._filtered_boxes_total = 0
        self._lock = threading.Lock()

    @property
    def filtered_boxes_total(self):
        with self._lock:
            return self._filtered_boxes_total

    def reset(self):
        with self._lock:
            self._history.clear()

    def apply(self, boxes):
        """Filter one AI call's boxes across the sliding window of recent AI calls."""
        items = list(boxes) if boxes is not None else []
        with self._lock:
            present = set()
            for item in items:
                try:
                    _, cid, _ = item
                except (TypeError, ValueError):
                    continue
                if type(cid) is int and cid in range(len(NAMES)):
                    present.add(cid)
            self._history.append(present)
            if self.min_hits == 1:
                return items
            counts = Counter(cid for cls_set in self._history for cid in cls_set)
            kept, dropped = [], 0
            for item in items:
                try:
                    _, cid, _ = item
                except (TypeError, ValueError):
                    kept.append(item)
                    continue
                if type(cid) is int and counts.get(cid, 0) >= self.min_hits:
                    kept.append(item)
                else:
                    dropped += 1
            self._filtered_boxes_total += dropped
            return kept

    def summary(self):
        with self._lock:
            return {'min_hits': self.min_hits, 'window': self.window, 'filtered_boxes_total': self._filtered_boxes_total}


def _validate_capture_interval(interval):
    return float(require_number(
        interval, 'capture_interval', min_val=0.0, min_inclusive=False,
        message='--capture-interval must be a positive finite number',
    ))


def _validate_max_frame_lag(max_frame_lag):
    if max_frame_lag is not None:
        require_number(max_frame_lag, 'max_frame_lag', min_val=0, integer=True,
                       message='max_frame_lag must be None or a non-negative integer')
    return max_frame_lag


def resolve_effective_predict_options(options, class_conf):
    """Lower behavior model.predict conf floor only for behavior per-class overrides below global conf."""
    beh_conf, _ = split_class_conf(class_conf)
    opts = dict(options or {})
    if not beh_conf or 'conf' not in opts:
        return opts
    opts['conf'] = min(float(opts['conf']), min(beh_conf.values()))
    return opts


def filter_boxes_by_class_conf(raw_boxes, base_conf, class_conf):
    """Apply post-predict per-class confidence thresholds for behavior boxes without mutating inference_options()."""
    items = list(raw_boxes) if raw_boxes is not None else []
    beh_conf, _ = split_class_conf(class_conf)
    if not beh_conf:
        return items
    fallback = 0.0 if base_conf is None else float(base_conf)
    kept = []
    for item in items:
        try:
            _, cid, conf = item
            conf_val = float(conf)
        except (TypeError, ValueError):
            kept.append(item)
            continue
        if type(cid) is int and 0 <= cid < len(NAMES):
            threshold = beh_conf.get(NAMES[cid], fallback)
            if conf_val < threshold:
                continue
        kept.append(item)
    return kept


def resolve_object_predict_conf(object_conf, aux_class_conf):
    """Lower aux object predict conf floor only when aux per-class overrides sit below object_conf."""
    base = float(object_conf)
    if not aux_class_conf:
        return base
    return min(base, min(aux_class_conf.values()))


def filter_aux_objects_by_class_conf(raw_objects, aux_class_conf, *, fallback_conf=0.0):
    """Apply per-class confidence overrides to auxiliary lookup detections; identity no-op when empty."""
    items = list(raw_objects) if raw_objects is not None else []
    if not aux_class_conf:
        return items
    fallback = float(fallback_conf)
    kept = []
    for item in items:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        key = normalize_aux_class_name(item.get('class_name'))
        threshold = aux_class_conf.get(key, fallback) if key is not None else fallback
        conf_val = item.get('confidence', 0.0)
        if is_finite_number(conf_val) and float(conf_val) >= threshold:
            kept.append(item)
    return kept


def _sanitize_boxes(raw_boxes, frame_shape):
    h, w = _normalize_shape(frame_shape)
    safe_boxes, clamped_count, dropped_count = [], 0, 0
    if raw_boxes is None:
        return safe_boxes, clamped_count, dropped_count
    for item in raw_boxes:
        try:
            coords, cid, confidence = item
            x1, y1, x2, y2 = map(float, coords)
            conf = float(confidence)
        except (TypeError, ValueError):
            dropped_count += 1
            continue
        valid_meta = (
            type(cid) is int and cid in range(len(NAMES))
            and is_finite_number(confidence)
            and all(math.isfinite(v) for v in (x1, y1, x2, y2, conf))
            and 0.0 <= conf <= 1.0
        )
        if not valid_meta or x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h:
            dropped_count += 1
            continue
        cx1 = max(0, min(w - 1, int(round(x1))))
        cy1 = max(0, min(h - 1, int(round(y1))))
        cx2 = max(0, min(w - 1, int(round(x2))))
        cy2 = max(0, min(h - 1, int(round(y2))))
        if cx2 <= cx1 or cy2 <= cy1:
            dropped_count += 1
            continue
        if x1 < 0.0 or y1 < 0.0 or x2 > float(w) or y2 > float(h):
            clamped_count += 1
        safe_boxes.append(([cx1, cy1, cx2, cy2], cid, conf))
    return safe_boxes, clamped_count, dropped_count


def match_prediction_to_frame(
    current_frame_id, current_stamp, current_frame_shape, prediction,
    max_detection_age_seconds, max_frame_lag=None,
):
    """Pure matcher verifying freshness, shape compatibility, lag bounds, and box safety."""
    require_number(max_detection_age_seconds, 'max_detection_age_seconds', min_val=0, min_inclusive=False,
                   message='max_detection_age_seconds must be a positive finite number')
    _validate_max_frame_lag(max_frame_lag)

    cur_id, cur_shape = int(current_frame_id), _normalize_shape(current_frame_shape)
    base = {
        'matched': False, 'exact_match': False, 'reason': 'no_prediction',
        'age_seconds': None, 'frame_lag': None, 'pred_frame_id': None,
        'current_frame_id': cur_id, 'frame_shape': cur_shape, 'pred_frame_shape': None,
        'boxes': [], 'dropped_boxes': 0, 'clamped_boxes': 0, 'elapsed_ms': None,
    }
    if prediction is None:
        return base
    if not isinstance(prediction, (tuple, list)) or len(prediction) != 5:
        raise ValueError('Prediction must be (frame_id, stamp, frame_shape, boxes, elapsed_ms)')

    pred_frame_id, pred_stamp, pred_frame_shape, raw_boxes, elapsed_ms = prediction
    pred_id, pred_shape = int(pred_frame_id), _normalize_shape(pred_frame_shape)
    age, frame_lag = float(current_stamp) - float(pred_stamp), cur_id - pred_id
    base.update(
        age_seconds=age, frame_lag=frame_lag, pred_frame_id=pred_id,
        pred_frame_shape=pred_shape, elapsed_ms=float(elapsed_ms),
    )

    if cur_shape[0] <= 0 or cur_shape[1] <= 0 or cur_shape != pred_shape:
        base['reason'] = 'shape_mismatch'
        return base
    if frame_lag < 0 or age < -1e-6:
        base['reason'] = 'invalid_order'
        return base
    if age > float(max_detection_age_seconds):
        base['reason'] = 'stale_prediction'
        return base
    if max_frame_lag is not None and frame_lag > max_frame_lag:
        base['reason'] = 'frame_lag_exceeded'
        return base

    safe_boxes, clamped_count, dropped_count = _sanitize_boxes(raw_boxes, cur_shape)
    exact = frame_lag == 0
    base.update(
        matched=True, exact_match=exact, reason='exact_match' if exact else 'lagged_match',
        age_seconds=max(0.0, age), boxes=safe_boxes,
        clamped_boxes=clamped_count, dropped_boxes=dropped_count,
    )
    return base


def _sanitize_object_boxes(raw_objects, frame_shape):
    h, w = _normalize_shape(frame_shape)
    safe = []
    for item in raw_objects or ():
        if not isinstance(item, dict):
            continue
        try:
            x1, y1, x2, y2 = map(float, item['xyxy'])
            conf = float(item['confidence'])
            cid = item.get('class_id')
            cls_name = str(item['class_name'])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            not is_finite_number(item['confidence'])
            or not all(math.isfinite(v) for v in (x1, y1, x2, y2, conf))
            or not (0.0 <= conf <= 1.0)
            or x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= w or y1 >= h
        ):
            continue
        cx1, cy1 = max(0, min(w - 1, int(round(x1)))), max(0, min(h - 1, int(round(y1))))
        cx2, cy2 = max(0, min(w - 1, int(round(x2)))), max(0, min(h - 1, int(round(y2))))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        safe.append({'xyxy': [cx1, cy1, cx2, cy2], 'class_id': cid, 'class_name': cls_name, 'confidence': conf})
    return safe


def match_object_prediction(
    current_frame_id, current_stamp, current_frame_shape, obj_prediction,
    max_detection_age_seconds, max_frame_lag=None,
):
    """Verify freshness, shape compatibility, and lag bounds for auxiliary object predictions."""
    if obj_prediction is None:
        return []
    pred_id, pred_stamp, pred_shape, raw_objects, _ = obj_prediction
    cur_shape = _normalize_shape(current_frame_shape)
    if cur_shape != _normalize_shape(pred_shape):
        return []
    age = float(current_stamp) - float(pred_stamp)
    lag = int(current_frame_id) - int(pred_id)
    if lag < 0 or age < -1e-6 or age > float(max_detection_age_seconds):
        return []
    if max_frame_lag is not None and lag > max_frame_lag:
        return []
    return _sanitize_object_boxes(raw_objects, cur_shape)


def _new_match_stats(max_frame_lag, max_detection_age_seconds, source_mode='offline_frames', *, min_hits=1, filter_window=4):
    return {
        'frames_captured': 0, 'frames_rendered': 0, 'skipped_redundant_renders': 0,
        'ai_calls': 0, 'ai_fps': 0.0, 'avg_ai_ms': 0.0, 'max_ai_ms': 0.0,
        'p95_ai_ms': 0.0, 'max_inference_ms': 0.0, 'matched_frames': 0,
        'exact_match_frames': 0, 'lagged_match_frames': 0, 'unmatched_frames': 0,
        'stale_drops': 0, 'stale_frames_skipped': 0, 'disconnect_events': 0,
        'disconnect_warnings': [], 'last_disconnect_reason': None, 'pause_events': 0,
        'snapshots_saved': 0, 'snapshots': [], 'raw_captures_saved': 0, 'capture_manifest': None,
        'temporal_filter': {'min_hits': int(min_hits), 'window': int(filter_window), 'filtered_boxes_total': 0},
        'rejected_by_reason': {},
        'detections_per_class': {name: 0 for name in NAMES},
        'ai_detections_per_class': {name: 0 for name in NAMES},
        'rendered_detections_per_class': {name: 0 for name in NAMES},
        'object_detections_per_class': {},
        'paper_detections_per_class': {EXAM_PAPER_CLASS: 0, SMALL_PAPER_CLASS: 0},
        'confirmed_alerts_by_category': {category: 0 for category in ALERT_CATEGORIES},
        'max_frame_lag_observed': None, 'max_frame_lag_limit': max_frame_lag,
        'max_detection_age_seconds': float(max_detection_age_seconds),
        'clamped_boxes_total': 0, 'dropped_boxes_total': 0,
        'source_mode': source_mode, 'disclaimer': DISCLAIMER_TEXT,
    }


def _record_ai_detections(stats, raw_boxes, frame_shape):
    safe_boxes, _, _ = _sanitize_boxes(raw_boxes, frame_shape)
    for _, cid, _ in safe_boxes:
        cls_name = NAMES[cid]
        stats['ai_detections_per_class'][cls_name] = stats['ai_detections_per_class'].get(cls_name, 0) + 1
        stats['detections_per_class'][cls_name] = stats['ai_detections_per_class'][cls_name]


def _record_object_detections(stats, safe_objs):
    obj_counts = stats['object_detections_per_class']
    paper_counts = stats['paper_detections_per_class']
    for item in safe_objs or ():
        cname = item['class_name']
        obj_counts[cname] = obj_counts.get(cname, 0) + 1
        if cname in (EXAM_PAPER_CLASS, SMALL_PAPER_CLASS):
            paper_counts[cname] = paper_counts.get(cname, 0) + 1


def _record_match_stats(stats, match):
    if match['matched']:
        stats['matched_frames'] += 1
        stats['exact_match_frames' if match['exact_match'] else 'lagged_match_frames'] += 1
        stats['clamped_boxes_total'] += match['clamped_boxes']
        stats['dropped_boxes_total'] += match['dropped_boxes']
        for _, cid, _ in match['boxes']:
            cls_name = NAMES[cid]
            stats['rendered_detections_per_class'][cls_name] = stats['rendered_detections_per_class'].get(cls_name, 0) + 1
        lag = match['frame_lag']
        if lag is not None:
            prev = stats['max_frame_lag_observed']
            stats['max_frame_lag_observed'] = lag if prev is None else max(prev, lag)
    else:
        stats['unmatched_frames'] += 1
        reason = match['reason']
        stats['rejected_by_reason'][reason] = stats['rejected_by_reason'].get(reason, 0) + 1
        if reason in ('stale_prediction', 'frame_lag_exceeded'):
            stats['stale_drops'] += 1


def _finalize_timing_stats(stats, latencies_ms, elapsed_seconds):
    finite = sorted(float(x) for x in latencies_ms if is_finite_number(x) and float(x) >= 0.0)
    if finite:
        avg_ms, max_ms = sum(finite) / len(finite), finite[-1]
        p95_ms = finite[min(len(finite) - 1, max(0, math.ceil(0.95 * len(finite)) - 1))]
    else:
        avg_ms, max_ms, p95_ms = 0.0, float(stats.get('max_inference_ms', 0.0)), 0.0
    seconds = max(0.0, float(elapsed_seconds))
    ai_fps = (stats['ai_calls'] / seconds) if (seconds > 0 and stats['ai_calls'] > 0) else 0.0
    stats.update(
        avg_ai_ms=round(avg_ms, 3), max_ai_ms=round(max_ms, 3),
        max_inference_ms=max(float(stats.get('max_inference_ms', 0.0)), max_ms),
        p95_ai_ms=round(p95_ms, 3), ai_fps=round(ai_fps, 3),
    )


def _iter_offline_frames(frames_source, frame_interval_seconds):
    if isinstance(frames_source, int):
        raise ValueError('run_offline_frames does not open hardware webcams; pass a frame list or local video path')
    if isinstance(frames_source, (str, Path)):
        video_path = on_e(frames_source)
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f'Unable to open offline video: {video_path}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        step = (1.0 / fps) if fps and math.isfinite(fps) and fps > 0 else float(frame_interval_seconds)
        try:
            fid = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                fid += 1
                yield fid, (fid - 1) * step, frame
        finally:
            cap.release()
        return

    auto_id = 0
    for item in frames_source:
        if isinstance(item, tuple) and len(item) == 3:
            fid, stamp, frame = item
            yield int(fid), float(stamp), frame
        elif isinstance(item, tuple) and len(item) == 2:
            auto_id += 1
            yield auto_id, float(item[0]), item[1]
        else:
            auto_id += 1
            yield auto_id, (auto_id - 1) * float(frame_interval_seconds), item


def _persist_confirmed_alert_evidence(
    newly_confirmed, alert_engine, alert_snap, *,
    cv2_mod, run_dir, raw_frame, frame_id, safe_boxes, safe_objects,
    elapsed_ms, names, source, source_mode, mirror_preview=False,
):
    if (
        not newly_confirmed
        or not alert_engine.config['save_alert_evidence']
        or run_dir is None
        or cv2_mod is None
        or not hasattr(cv2_mod, 'imwrite')
        or not hasattr(raw_frame, 'copy')
    ):
        return
    ev_match = {
        'matched': True, 'exact_match': True, 'reason': 'exact_match',
        'age_seconds': 0.0, 'frame_lag': 0, 'boxes': safe_boxes,
        'elapsed_ms': float(elapsed_ms), 'object_boxes': safe_objects,
    }
    hud_frame = draw_frame_overlay(
        raw_frame, ev_match, names=names, ai_ms=elapsed_ms,
        source_mode=source_mode, alert_state=alert_snap, object_boxes=safe_objects,
    )
    for rec in newly_confirmed:
        ev_rec = save_alert_evidence_pair(
            cv2_mod, run_dir, raw_frame, hud_frame, rec,
            frame_id=frame_id, source=source, source_mode=source_mode,
            mirror_preview=mirror_preview,
        )
        alert_engine.attach_evidence_record(rec['alert_id'], ev_rec)


def _normalize_offline_object_boxes(object_boxes, frame_shape):
    if not object_boxes:
        return []
    normalized = []
    for item in object_boxes:
        if isinstance(item, dict):
            canonical = normalize_paper_class_name(item.get('class_name'))
            if canonical is not None and canonical != item.get('class_name'):
                item = {**item, 'class_name': canonical}
        normalized.append(item)
    return _sanitize_object_boxes(normalized, frame_shape)


def _apply_offline_prediction(
    pred_out, frame, frame_id, stamp, frame_shape, elapsed_ms,
    temporal_filter, alert_engine, stats, latencies_ms, predictions, *,
    object_boxes=None, run_dir=None, names=None, source_label='offline_frames',
    source_mode='offline_frames', mirror_preview=False, class_conf=None, base_conf=None,
):
    if pred_out is None and object_boxes is None:
        return alert_engine.get_alert_snapshot(stamp)
    filtered_boxes, elapsed_val, pred_shape = [], elapsed_ms, frame_shape
    if pred_out is not None:
        if isinstance(pred_out, tuple) and len(pred_out) == 5:
            pfid, pstamp, pred_shape, pred_raw_boxes, elapsed_raw = pred_out
            elapsed_val = float(elapsed_raw)
            gated = filter_boxes_by_class_conf(pred_raw_boxes, base_conf, class_conf)
            filtered_boxes = temporal_filter.apply(gated)
            pred_tuple = (pfid, pstamp, pred_shape, filtered_boxes, elapsed_val)
        else:
            gated = filter_boxes_by_class_conf(list(pred_out), base_conf, class_conf)
            filtered_boxes = temporal_filter.apply(gated)
            pred_tuple = (frame_id, stamp, frame_shape, filtered_boxes, elapsed_ms)
        stats['ai_calls'] += 1
        stats['max_inference_ms'] = max(stats['max_inference_ms'], elapsed_val)
        latencies_ms.append(elapsed_val)
        _record_ai_detections(stats, filtered_boxes, pred_shape)
        stats['temporal_filter'] = temporal_filter.summary()
        predictions.put(pred_tuple)
    safe_beh, _, _ = _sanitize_boxes(filtered_boxes, pred_shape)
    safe_obj = _normalize_offline_object_boxes(object_boxes, frame_shape)
    _record_object_detections(stats, safe_obj)
    newly, snap = alert_engine.evaluate_frame(safe_beh, now=stamp, object_boxes=safe_obj)
    if newly and alert_engine.config['save_alert_evidence'] and run_dir is not None:
        cv2_mod = import_module('cv2')
        _persist_confirmed_alert_evidence(
            newly, alert_engine, snap, cv2_mod=cv2_mod, run_dir=run_dir, raw_frame=frame,
            frame_id=frame_id, safe_boxes=safe_beh, safe_objects=safe_obj, elapsed_ms=elapsed_val,
            names=names, source=source_label, source_mode=source_mode, mirror_preview=mirror_preview,
        )
    return snap


def _object_predictor_accepts_imgsz(predictor):
    if predictor is None:
        return False
    try:
        sig = inspect.signature(predictor)
    except (TypeError, ValueError):
        return False
    params = sig.parameters
    return 'imgsz' in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _build_offline_alert_engine(alert_config, object_predictor):
    alertable = DEFAULT_ALERTABLE_CLASSES + (AUX_ALERTABLE_CLASSES if object_predictor is not None else ())
    return AlertConfirmationEngine(alert_config=alert_config, alertable_classes=alertable)


def _init_offline_state(
    frames_source, cfg, max_frame_lag, min_hits, filter_window, source_mode,
    alert_config, object_predictor, run_dir, write_session, *,
    class_conf=None, object_imgsz=None, desk_roi=None, object_roi_crop=None,
):
    runtime_cfg = dict(load_config('realtime')) if cfg is None else dict(cfg)
    lag_limit = _validate_max_frame_lag(runtime_cfg.get('max_frame_lag') if max_frame_lag is None else max_frame_lag)
    resolved_min_hits = runtime_cfg.get('min_hits', 1) if min_hits is None else min_hits
    resolved_window = runtime_cfg.get('filter_window', 4) if filter_window is None else filter_window
    temporal_filter = TemporalBehaviorFilter(min_hits=resolved_min_hits, window=resolved_window)
    alert_engine = _build_offline_alert_engine(alert_config, object_predictor)
    resolved_class_conf = parse_class_conf(runtime_cfg.get('class_conf') if class_conf is None else class_conf)
    _, aux_class_conf = split_class_conf(resolved_class_conf)
    base_conf = float(runtime_cfg['conf']) if 'conf' in runtime_cfg else float(inference_options()['conf'])
    raw_obj_imgsz = runtime_cfg.get('object_imgsz') if object_imgsz is None else object_imgsz
    resolved_obj_imgsz = (
        None if raw_obj_imgsz is None
        else require_imgsz(raw_obj_imgsz, 'object_imgsz', message='object_imgsz must be a positive multiple of 32')
    )
    resolved_desk_roi = parse_desk_roi(runtime_cfg.get('desk_roi') if desk_roi is None else desk_roi)
    raw_roi_crop = runtime_cfg.get('object_roi_crop', False) if object_roi_crop is None else object_roi_crop
    if type(raw_roi_crop) is not bool:
        raise ValueError('object_roi_crop must be a boolean')
    is_video = isinstance(frames_source, (str, Path))
    resolved_source_mode = source_mode or ('backup_video' if is_video else 'offline_frames')
    source_path = on_e(frames_source) if is_video else None
    source_label = str(source_path) if source_path is not None else 'offline_frames'
    ev_run_dir = inside_home(run_dir) if run_dir is not None else None
    if alert_engine.config['save_alert_evidence'] and ev_run_dir is None and write_session:
        ev_run_dir = new_run('realtime')
    stats = _new_match_stats(
        lag_limit, runtime_cfg['max_detection_age_seconds'],
        source_mode=resolved_source_mode, min_hits=resolved_min_hits, filter_window=resolved_window,
    )
    return {
        'runtime_cfg': runtime_cfg, 'lag_limit': lag_limit, 'temporal_filter': temporal_filter,
        'alert_engine': alert_engine, 'is_video': is_video, 'source_mode': resolved_source_mode,
        'source_path': source_path, 'source_label': source_label, 'ev_run_dir': ev_run_dir, 'stats': stats,
        'class_conf': resolved_class_conf, 'aux_class_conf': aux_class_conf, 'base_conf': base_conf,
        'object_imgsz': resolved_obj_imgsz, 'obj_accepts_imgsz': _object_predictor_accepts_imgsz(object_predictor),
        'desk_roi': resolved_desk_roi, 'object_roi_crop': raw_roi_crop,
    }


def _invoke_offline_object_predictor(object_predictor, st, frame, frame_id, stamp, frame_shape):
    if object_predictor is None:
        return None
    if st['object_imgsz'] is not None and st['obj_accepts_imgsz']:
        obj_out = object_predictor(frame, frame_id, stamp, imgsz=st['object_imgsz'])
    else:
        obj_out = object_predictor(frame, frame_id, stamp)
    if obj_out is None:
        return None
    gated = filter_aux_objects_by_class_conf(obj_out, st['aux_class_conf'], fallback_conf=0.0)
    return filter_paper_boxes_by_desk_roi(gated, st['desk_roi'], frame_shape)


def run_offline_frames(
    frames_source, predictor, *, cfg=None, names=None, max_frame_lag=None,
    min_hits=None, filter_window=None, frame_interval_seconds=0.04,
    render=True, write_session=True, run_dir=None, weights=None,
    return_rendered=False, source_mode=None, alert_config=None, object_predictor=None,
    class_conf=None, object_imgsz=None, desk_roi=None, object_roi_crop=None,
):
    """Run deterministic offline frame/video simulation without opening any hardware webcam."""
    st = _init_offline_state(
        frames_source, cfg, max_frame_lag, min_hits, filter_window,
        source_mode, alert_config, object_predictor, run_dir, write_session,
        class_conf=class_conf, object_imgsz=object_imgsz, desk_roi=desk_roi, object_roi_crop=object_roi_crop,
    )
    predictions, latencies_ms, frame_records, rendered_frames = Latest(), [], [], []
    sim_fps = (1.0 / frame_interval_seconds) if frame_interval_seconds > 0 else 0.0
    started = time.monotonic()

    for frame_id, stamp, frame in _iter_offline_frames(frames_source, frame_interval_seconds):
        frame_shape = (int(frame.shape[0]), int(frame.shape[1]))
        st['stats']['frames_captured'] += 1
        infer_start = time.monotonic()
        pred_out = predictor(frame, frame_id, stamp)
        obj_out = _invoke_offline_object_predictor(object_predictor, st, frame, frame_id, stamp, frame_shape)
        alert_snap = _apply_offline_prediction(
            pred_out, frame, frame_id, stamp, frame_shape, (time.monotonic() - infer_start) * 1000.0,
            st['temporal_filter'], st['alert_engine'], st['stats'], latencies_ms, predictions,
            object_boxes=obj_out, run_dir=st['ev_run_dir'], names=names,
            source_label=st['source_label'], source_mode=st['source_mode'],
            mirror_preview=bool(st['runtime_cfg'].get('mirror_preview', False)),
            class_conf=st['class_conf'], base_conf=st['base_conf'],
        )
        match = match_prediction_to_frame(
            frame_id, stamp, frame_shape, predictions.get(),
            st['runtime_cfg']['max_detection_age_seconds'], max_frame_lag=st['lag_limit'],
        )
        safe_obj = _normalize_offline_object_boxes(obj_out, frame_shape) if obj_out is not None else []
        if object_predictor is not None:
            match['object_boxes'] = safe_obj
        _record_match_stats(st['stats'], match)
        hud = format_hud_text(match, fps=sim_fps, max_frame_lag=st['lag_limit'], source_mode=st['source_mode'])
        if render:
            canvas = draw_frame_overlay(
                frame, match, names=names, fps=sim_fps, max_frame_lag=st['lag_limit'],
                source_mode=st['source_mode'], alert_state=alert_snap,
                object_boxes=(safe_obj if object_predictor is not None else None),
            )
            st['stats']['frames_rendered'] += 1
            if return_rendered:
                rendered_frames.append(canvas)
        frame_records.append({**match, 'hud': hud, 'alert_state': alert_snap})

    return _finalize_offline_result(
        st['stats'], latencies_ms, time.monotonic() - started, st['alert_engine'],
        is_video=st['is_video'], resolved_source_mode=st['source_mode'], source_path=st['source_path'],
        source_label=st['source_label'], runtime_cfg=st['runtime_cfg'], weights=weights,
        write_session=write_session, validated_run_dir=st['ev_run_dir'],
        frame_records=frame_records, rendered_frames=rendered_frames,
        class_conf=st['class_conf'], object_imgsz=st['object_imgsz'],
        desk_roi=st['desk_roi'], object_roi_crop=st['object_roi_crop'],
    )


def _finalize_offline_result(
    stats, latencies_ms, total_seconds, alert_engine, *,
    is_video, resolved_source_mode, source_path, source_label, runtime_cfg,
    weights, write_session, validated_run_dir, frame_records, rendered_frames,
    class_conf=None, object_imgsz=None, desk_roi=None, object_roi_crop=False,
):
    _finalize_timing_stats(stats, latencies_ms, total_seconds)
    run = session_path = ev_manifest = None
    if write_session:
        run = validated_run_dir if validated_run_dir is not None else new_run('realtime')
        run.mkdir(parents=True, exist_ok=True)
    elif validated_run_dir is not None and alert_engine.get_evidence_records():
        run = validated_run_dir
    if run is not None:
        ev_manifest = write_evidence_manifest(
            run, alert_engine.get_evidence_records(),
            source=source_label, source_mode=resolved_source_mode,
            mirror_preview=bool(runtime_cfg.get('mirror_preview', False)),
        )
    alert_summary, confirmed_alerts = alert_engine.build_alert_summary(evidence_manifest_path=ev_manifest)
    stats.update(
        mode='offline_simulation', source_type='video_file' if is_video else 'frame_sequence',
        source_mode=resolved_source_mode, source=str(source_path) if source_path is not None else None,
        seconds=total_seconds, error=None, worker_alive=[],
        weights=str(weights) if weights is not None else None, video_recorded=False,
        mirror_preview=bool(runtime_cfg.get('mirror_preview', False)),
        production_certified=False, real_webcam_tested=False,
        alert_confirmation=alert_summary, confirmed_alerts=confirmed_alerts,
        confirmed_alerts_by_category=dict(alert_summary['confirmed_alerts_by_category']),
        class_conf=dict(class_conf or {}),
        object_imgsz=object_imgsz,
        desk_roi=desk_roi,
        object_roi_crop=bool(object_roi_crop),
    )
    if write_session:
        session_path = run / 'session.json'
        write_json(session_path, stats)
    return {'run': run, 'session_path': session_path, 'stats': stats, 'frames': frame_records, 'rendered_frames': rendered_frames}


def _open_capture_source(cv2_mod, *, camera_index=0, video_path=None, cfg=None):
    if video_path is not None:
        resolved = on_e(video_path)
        if not resolved.is_file():
            raise FileNotFoundError(f'Backup demo video not found: {resolved}')
        cap = cv2_mod.VideoCapture(str(resolved))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f'Unable to open backup demo video: {resolved}')
        return cap, str(resolved)

    cap = cv2_mod.VideoCapture(camera_index, getattr(cv2_mod, 'CAP_DSHOW', 0))
    if not cap.isOpened():
        cap.release()
        cap = cv2_mod.VideoCapture(camera_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            'Camera unavailable: check Windows camera permissions, camera index, '
            'or run backup demo mode with --video <local_video_on_E>'
        )
    if cfg is not None:
        cap.set(cv2_mod.CAP_PROP_FRAME_WIDTH, cfg['width'])
        cap.set(cv2_mod.CAP_PROP_FRAME_HEIGHT, cfg['height'])
        if (buf_prop := getattr(cv2_mod, 'CAP_PROP_BUFFERSIZE', None)) is not None:
            cap.set(buf_prop, 1)
        if (fps_prop := getattr(cv2_mod, 'CAP_PROP_FPS', None)) is not None and cfg.get('target_fps', 15):
            cap.set(fps_prop, float(cfg.get('target_fps', 15)))
    return cap, f'camera:{camera_index}'


def _extract_yolo_boxes(result):
    return [(list(map(float, b.xyxy[0].tolist())), int(b.cls.item()), float(b.conf.item())) for b in result.boxes]


def _save_snapshot(cv2_mod, run_dir, frame, index):
    snap_dir = inside_home(Path(run_dir) / 'snapshots')
    snap_dir.mkdir(parents=True, exist_ok=True)
    snap_path = inside_home(snap_dir / f'snapshot_{index:04d}.jpg')
    if not cv2_mod.imwrite(str(snap_path), frame):
        raise OSError(f'Failed to save snapshot: {snap_path}')
    return snap_path


def _save_clean_raw_frame(cv2_mod, run_dir, raw_frame, index, *, frame_id, source, source_mode, mirror_preview=False):
    raw_dir = inside_home(Path(run_dir) / 'captured_raw')
    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = f'raw_{index:04d}.jpg'
    raw_path = inside_home(raw_dir / filename)
    if not cv2_mod.imwrite(str(raw_path), raw_frame):
        raise OSError(f'Failed to save clean raw frame: {raw_path}')
    h, w = int(raw_frame.shape[0]), int(raw_frame.shape[1])
    return {
        'filename': filename, 'path': str(raw_path), 'sha256': sha256(raw_path),
        'width': w, 'height': h, 'frame_id': int(frame_id) if frame_id is not None else None,
        'captured_utc': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'source': str(source), 'source_mode': str(source_mode), 'mirror_preview': bool(mirror_preview),
        'approved': False, 'training_accepted': False, 'annotation_origin': 'unlabeled_camera_capture',
    }


def _extract_aux_object_boxes(result, class_map):
    items = []
    for box in getattr(result, 'boxes', None) or ():
        cid = int(box.cls.item())
        if cid in class_map:
            items.append({
                'xyxy': list(map(float, box.xyxy[0].tolist())),
                'class_id': cid,
                'class_name': class_map[cid],
                'confidence': float(box.conf.item()),
            })
    return items


def _resolve_aux_alertable_classes(object_model, resolved_map, paper_detector_enabled):
    aux_alertable = ()
    if object_model is not None:
        if resolved_map:
            normalized = (normalize_paper_class_name(name) or name for name in resolved_map.values())
            aux_alertable = tuple(dict.fromkeys(n for n in normalized if n not in NON_ALERTABLE_CLASSES))
        else:
            aux_alertable = AUX_ALERTABLE_CLASSES
    if paper_detector_enabled:
        aux_alertable = tuple(dict.fromkeys(aux_alertable + (SMALL_PAPER_CLASS,)))
    return DEFAULT_ALERTABLE_CLASSES + aux_alertable


def _resolve_object_runtime_opts(
    cfg, *, object_conf, object_every_n_calls, object_imgsz, class_conf, options, object_roi_crop, desk_roi,
):
    resolved_obj_conf = float(require_number(
        cfg.get('object_conf', 0.35) if object_conf is None else object_conf, 'object_conf',
        min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
    ))
    resolved_every_n = require_number(
        cfg.get('object_every_n_calls', 2) if object_every_n_calls is None else object_every_n_calls,
        'object_every_n_calls', min_val=1, integer=True,
    )
    raw_obj_imgsz = cfg.get('object_imgsz') if object_imgsz is None else object_imgsz
    resolved_obj_imgsz = (
        None if raw_obj_imgsz is None
        else require_imgsz(raw_obj_imgsz, 'object_imgsz', message='object_imgsz must be a positive multiple of 32')
    )
    resolved_class_conf = parse_class_conf(cfg.get('class_conf') if class_conf is None else class_conf)
    _, aux_class_conf = split_class_conf(resolved_class_conf)
    raw_roi_crop = cfg.get('object_roi_crop', False) if object_roi_crop is None else object_roi_crop
    if type(raw_roi_crop) is not bool:
        raise ValueError('object_roi_crop must be a boolean')
    resolved_desk_roi = parse_desk_roi(cfg.get('desk_roi') if desk_roi is None else desk_roi)
    base_conf = float(options['conf']) if isinstance(options, dict) and 'conf' in options else None
    return {
        'object_conf': resolved_obj_conf,
        'object_predict_conf': resolve_object_predict_conf(resolved_obj_conf, aux_class_conf),
        'object_every_n_calls': resolved_every_n,
        'object_imgsz': resolved_obj_imgsz,
        'object_roi_crop': raw_roi_crop,
        'desk_roi': resolved_desk_roi,
        'class_conf': resolved_class_conf,
        'aux_class_conf': aux_class_conf,
        'base_conf': base_conf,
        'predict_options': resolve_effective_predict_options(options, resolved_class_conf),
    }


def _build_session_alert_and_object_ctx(
    cfg, alert_config, *, object_model, object_weights_path, object_class_map,
    object_conf, object_every_n_calls, object_detector_mode, object_device_profile='exam_items',
    paper_detector_enabled=False, paper_config=None, object_imgsz=None, class_conf=None, options=None,
    object_roi_crop=None, desk_roi=None,
):
    merged_alert = {}
    for key in (
        'alert_confirm_frames', 'alert_confirm_seconds', 'alert_max_gap_frames',
        'alert_release_frames', 'alert_cooldown_seconds', 'save_alert_evidence', 'alert_min_conf',
    ):
        if key in cfg:
            merged_alert[key] = cfg[key]
    if alert_config is not None:
        merged_alert.update({k: v for k, v in alert_config.items() if v is not None or k == 'alert_min_conf'})
    resolved_map = dict(object_class_map) if object_class_map else {}
    alertable = _resolve_aux_alertable_classes(object_model, resolved_map, paper_detector_enabled)
    obj_runtime = _resolve_object_runtime_opts(
        cfg, object_conf=object_conf, object_every_n_calls=object_every_n_calls,
        object_imgsz=object_imgsz, class_conf=class_conf, options=options,
        object_roi_crop=object_roi_crop, desk_roi=desk_roi,
    )
    return {
        'alert_engine': AlertConfirmationEngine(alert_config=merged_alert, alertable_classes=alertable),
        'object_model': object_model,
        'object_weights_path': object_weights_path,
        'object_class_map': resolved_map,
        'object_detector_mode': str(object_detector_mode),
        'object_device_profile': str(object_device_profile),
        'paper_detector_enabled': bool(paper_detector_enabled),
        'paper_config': validate_paper_config(paper_config),
        'object_predictions': Latest(),
        'object_state_lock': threading.Lock(),
        'object_call_counter': 0,
        'object_ai_calls': 0,
        'roi_calls': 0,
        'full_frame_calls': 0,
        'roi_last_persons': [],
        'roi_last_persons_stamp': None,
        'last_object_boxes': [],
        'last_object_shape': None,
        'last_object_stamp': None,
        **obj_runtime,
    }


def _open_session_source(cv2, cfg, *, camera_index, video_path, capture_factory):
    is_backup_video = video_path is not None
    resolved_video = on_e(video_path) if is_backup_video else None
    if resolved_video is not None and not resolved_video.is_file():
        raise FileNotFoundError(f'Backup demo video not found: {resolved_video}')
    if capture_factory is not None:
        camera = capture_factory(camera_index=camera_index, video_path=resolved_video, cfg=cfg)
        source_label = str(resolved_video) if resolved_video is not None else f'camera:{camera_index}'
    else:
        camera, source_label = _open_capture_source(cv2, camera_index=camera_index, video_path=resolved_video, cfg=cfg)
    video_step, live_capture_step = _resolve_capture_timing(
        camera, cv2, cfg, is_backup_video=is_backup_video, capture_factory=capture_factory,
    )
    return camera, source_label, video_step, live_capture_step


def _resolve_capture_timing(camera, cv2, cfg, *, is_backup_video, capture_factory):
    video_step = 0.1
    if is_backup_video and hasattr(camera, 'get'):
        raw_fps = camera.get(getattr(cv2, 'CAP_PROP_FPS', 5))
        if is_finite_number(raw_fps) and raw_fps > 0:
            video_step = max(0.01, min(1.0, 1.0 / float(raw_fps)))
    target_fps = float(cfg.get('target_fps', 15)) if cfg.get('target_fps') else 0.0
    live_step = (1.0 / target_fps) if (not is_backup_video and capture_factory is None and target_fps > 0) else 0.0
    return video_step, live_step


def _init_session_context(
    *, model, weights_path, cfg, options, camera_index, video_path, max_frame_lag,
    min_hits, filter_window, capture_clean_frames, capture_interval, loop_video,
    cv2_module, capture_factory, run_dir, window_title,
    alert_config=None, object_model=None, object_weights_path=None, object_class_map=None,
    object_conf=None, object_every_n_calls=None, object_detector_mode='off',
    object_device_profile='exam_items', paper_detector_enabled=False, paper_config=None,
    object_imgsz=None, class_conf=None, object_roi_crop=None, desk_roi=None,
):
    cv2 = import_module('cv2') if cv2_module is None else cv2_module
    if hasattr(cv2, 'setNumThreads'):
        with suppress(Exception):
            cv2.setNumThreads(1)
    is_backup_video = video_path is not None
    source_mode = 'backup_video' if is_backup_video else 'live_webcam'
    lag_limit = _validate_max_frame_lag(cfg.get('max_frame_lag') if max_frame_lag is None else max_frame_lag)
    resolved_min_hits = cfg.get('min_hits', 1) if min_hits is None else min_hits
    resolved_window = cfg.get('filter_window', 4) if filter_window is None else filter_window
    temporal_filter = TemporalBehaviorFilter(min_hits=resolved_min_hits, window=resolved_window)
    resolved_capture_interval = _validate_capture_interval(capture_interval)
    aux_ctx = _build_session_alert_and_object_ctx(
        cfg, alert_config, object_model=object_model, object_weights_path=object_weights_path,
        object_class_map=object_class_map, object_conf=object_conf,
        object_every_n_calls=object_every_n_calls, object_detector_mode=object_detector_mode,
        object_device_profile=object_device_profile, paper_detector_enabled=paper_detector_enabled,
        paper_config=paper_config, object_imgsz=object_imgsz, class_conf=class_conf, options=options,
        object_roi_crop=object_roi_crop, desk_roi=desk_roi,
    )
    resolved_run_dir = inside_home(run_dir) if run_dir is not None else None
    camera, source_label, video_step, live_capture_step = _open_session_source(
        cv2, cfg, camera_index=camera_index, video_path=video_path, capture_factory=capture_factory,
    )
    run = resolved_run_dir if resolved_run_dir is not None else new_run('realtime')
    run.mkdir(parents=True, exist_ok=True)
    last_capture = Latest()
    last_capture.put(time.monotonic())
    return {
        'cv2': cv2, 'model': model, 'weights_path': weights_path, 'cfg': cfg, 'options': options,
        'camera': camera, 'source_label': source_label, 'source_mode': source_mode,
        'is_backup_video': is_backup_video, 'capture_factory': capture_factory,
        'lag_limit': lag_limit, 'temporal_filter': temporal_filter,
        'capture_clean_frames': capture_clean_frames, 'capture_interval': resolved_capture_interval,
        'loop_video': loop_video, 'video_step': video_step, 'live_capture_step': live_capture_step,
        'title': window_title or (
            'Camera AI - VIDEO DEMO DU PHONG (5 hanh vi)' if is_backup_video
            else 'Camera AI - 5 hanh vi (ho tro giam thi)'
        ),
        'frames': Latest(), 'predictions': Latest(), 'errors': Latest(),
        'stop': threading.Event(), 'paused_event': threading.Event(), 'new_frame_event': threading.Event(),
        'last_capture': last_capture, 'stats_lock': threading.Lock(),
        'latencies_ms': [], 'raw_capture_records': [], 'run': run, 'started': time.monotonic(),
        'default_shape': (int(cfg['height']), int(cfg['width']), 3),
        'stats': _new_match_stats(
            lag_limit, cfg['max_detection_age_seconds'],
            source_mode=source_mode, min_hits=resolved_min_hits, filter_window=resolved_window,
        ),
        **aux_ctx,
    }


def _capture_worker_loop(frames, last_capture, stats, ctx):
    stop, paused_event, new_frame_event = ctx['stop'], ctx['paused_event'], ctx['new_frame_event']
    camera, cv2, stats_lock = ctx['camera'], ctx['cv2'], ctx['stats_lock']
    is_backup_video, video_step, live_capture_step = ctx['is_backup_video'], ctx['video_step'], ctx['live_capture_step']
    frame_id = 0
    try:
        while not stop.is_set():
            if paused_event.is_set():
                stop.wait(0.05)
                continue
            ok, frame = camera.read()
            if ok and frame is not None:
                frame_id += 1
                now = time.monotonic()
                frames.put((frame_id, now, (int(frame.shape[0]), int(frame.shape[1])), frame))
                last_capture.put(now)
                new_frame_event.set()
                with stats_lock:
                    stats['frames_captured'] += 1
                if is_backup_video and stop.wait(video_step):
                    break
                if live_capture_step > 0:
                    remaining = live_capture_step - (time.monotonic() - now)
                    if remaining > 0.002 and stop.wait(remaining):
                        break
            elif is_backup_video:
                if ctx['loop_video'] and frame_id > 0 and hasattr(camera, 'set'):
                    camera.set(getattr(cv2, 'CAP_PROP_POS_FRAMES', 1), 0)
                    if stop.wait(0.02):
                        break
                else:
                    stop.set()
                    break
            elif stop.wait(0.05):
                break
    except Exception as exc:
        ctx['errors'].put(repr(exc))
        stop.set()


def _clear_aux_object_state(ctx):
    with ctx['object_state_lock']:
        ctx['last_object_boxes'] = []
        ctx['last_object_shape'] = None
        ctx['last_object_stamp'] = None
        ctx['object_call_counter'] = 0
        ctx['roi_last_persons'] = []
        ctx['roi_last_persons_stamp'] = None
    ctx['object_predictions'].put(None)


def _predict_aux_rois(ctx, frame, rois, obj_opts, *, cached_persons, cached_stamp, stamp):
    crops = [frame[ry1:ry2, rx1:rx2] for rx1, ry1, rx2, ry2 in rois]
    crop_opts = {**obj_opts, 'imgsz': ROI_IMGSZ}
    with offline():
        results = ctx['object_model'].predict(source=crops, **crop_opts)
    mapped = []
    for res, roi in zip(results, rois):
        raw_crop = _extract_aux_object_boxes(res, ctx['object_class_map'])
        non_person = [item for item in raw_crop if str(item.get('class_name', '')).strip().lower() != 'person']
        mapped.extend(offset_roi_object_boxes(non_person, roi))
    deduped = nms_roi_object_boxes(mapped)
    if cached_stamp is not None and (stamp - cached_stamp) <= ROI_PERSON_CACHE_MAX_AGE:
        deduped = list(cached_persons) + deduped
    return deduped


def _predict_aux_objects(ctx, frame, frame_shape, *, seed_boxes=None, stamp=0.0):
    obj_imgsz = ctx['object_imgsz'] if ctx.get('object_imgsz') is not None else ctx['options'].get('imgsz', 416)
    obj_opts = {
        'imgsz': obj_imgsz,
        'conf': ctx.get('object_predict_conf', ctx['object_conf']),
        'iou': ctx['options'].get('iou', 0.45),
        'classes': sorted(ctx['object_class_map']),
        'device': 'cpu',
        'verbose': False,
    }
    with ctx['object_state_lock']:
        aux_idx = ctx.get('object_ai_calls', 0)
        cached_persons = list(ctx.get('roi_last_persons') or ())
        cached_stamp = ctx.get('roi_last_persons_stamp')
    if bool(ctx.get('object_roi_crop', False)) and (aux_idx % ROI_FULL_REFRESH_EVERY != 0):
        seeds = collect_roi_seeds(seed_boxes, cached_persons, frame_shape)
        rois = build_object_roi_rects(seeds, frame_shape)
        if rois:
            raw_objs = _predict_aux_rois(
                ctx, frame, rois, obj_opts,
                cached_persons=cached_persons, cached_stamp=cached_stamp, stamp=stamp,
            )
            with ctx['object_state_lock']:
                ctx['roi_calls'] = ctx.get('roi_calls', 0) + 1
            return filter_aux_objects_by_class_conf(
                raw_objs, ctx.get('aux_class_conf'), fallback_conf=ctx['object_conf'],
            )
    with offline():
        obj_result = ctx['object_model'].predict(source=frame, **obj_opts)[0]
    raw_objs = _extract_aux_object_boxes(obj_result, ctx['object_class_map'])
    full_persons = [item for item in raw_objs if str(item.get('class_name', '')).strip().lower() == 'person']
    with ctx['object_state_lock']:
        ctx['full_frame_calls'] = ctx.get('full_frame_calls', 0) + 1
        ctx['roi_last_persons'] = full_persons
        ctx['roi_last_persons_stamp'] = stamp
    return filter_aux_objects_by_class_conf(
        raw_objs, ctx.get('aux_class_conf'), fallback_conf=ctx['object_conf'],
    )


def _execute_aux_and_paper_detectors(ctx, frame, frame_shape, *, seed_boxes=None, stamp=0.0):
    paper_on = bool(ctx.get('paper_detector_enabled', False))
    desk_roi = ctx.get('desk_roi')
    yolo_objs = (
        _predict_aux_objects(ctx, frame, frame_shape, seed_boxes=seed_boxes, stamp=stamp)
        if ctx['object_model'] is not None else []
    )
    non_paper_objs, yolo_paper_raw = [], []
    for item in yolo_objs:
        if normalize_paper_class_name(item.get('class_name')) is not None:
            yolo_paper_raw.append(item)
        else:
            non_paper_objs.append(item)
    person_boxes = [item for item in non_paper_objs if item.get('class_name') == 'person']
    if paper_on:
        paper_objs = detect_paper_sheets(
            frame, person_boxes=person_boxes, object_boxes=yolo_objs,
            config=ctx.get('paper_config'), desk_roi=desk_roi, cv2_module=ctx.get('cv2'),
        )
    else:
        paper_objs = filter_paper_boxes_by_desk_roi(
            extract_yolo_paper_boxes(yolo_paper_raw, frame_shape), desk_roi, frame_shape,
        )
    return _sanitize_object_boxes(non_paper_objs + paper_objs, frame_shape)


def _run_aux_object_step(ctx, frame, frame_id, stamp, frame_shape, *, seed_boxes=None):
    obj_model = ctx['object_model']
    paper_on = bool(ctx.get('paper_detector_enabled', False))
    if obj_model is None and not paper_on:
        return [], False
    with ctx['object_state_lock']:
        call_idx = ctx['object_call_counter']
        ctx['object_call_counter'] = call_idx + 1
    if call_idx % ctx['object_every_n_calls'] == 0:
        t0 = time.monotonic()
        safe_objs = _execute_aux_and_paper_detectors(ctx, frame, frame_shape, seed_boxes=seed_boxes, stamp=stamp)
        obj_ms = (time.monotonic() - t0) * 1000.0
        with ctx['object_state_lock']:
            ctx['last_object_boxes'] = safe_objs
            ctx['last_object_shape'] = frame_shape
            ctx['last_object_stamp'] = stamp
            ctx['object_ai_calls'] += 1
        with ctx['stats_lock']:
            _record_object_detections(ctx['stats'], safe_objs)
        ctx['object_predictions'].put((frame_id, stamp, frame_shape, safe_objs, obj_ms))
        return safe_objs, True
    with ctx['object_state_lock']:
        cached_boxes = list(ctx['last_object_boxes'])
        cached_shape = ctx['last_object_shape']
        cached_stamp = ctx['last_object_stamp']
    max_age = float(ctx['cfg']['max_detection_age_seconds'])
    if cached_stamp is not None and cached_shape == frame_shape and (stamp - cached_stamp) <= max_age:
        safe_cached = _sanitize_object_boxes(cached_boxes, frame_shape)
        ctx['object_predictions'].put((frame_id, cached_stamp, frame_shape, safe_cached, 0.0))
        return safe_cached, False
    ctx['object_predictions'].put(None)
    return [], False


def _inference_worker_loop(frames, predictions, stats, ctx):
    stop, paused_event, new_frame_event = ctx['stop'], ctx['paused_event'], ctx['new_frame_event']
    cfg, model, stats_lock = ctx['cfg'], ctx['model'], ctx['stats_lock']
    predict_opts = ctx.get('predict_options', ctx['options'])
    temporal_filter, latencies_ms = ctx['temporal_filter'], ctx['latencies_ms']
    last_used_id = 0
    try:
        while not stop.is_set():
            if paused_event.is_set():
                stop.wait(0.05)
                continue
            slot = frames.get()
            if slot is None or slot[0] == last_used_id:
                new_frame_event.wait(0.05)
                new_frame_event.clear()
                continue
            frame_id, stamp, frame_shape, frame = slot
            last_used_id = frame_id
            start = time.monotonic()
            if start - stamp > cfg['max_frame_age_seconds']:
                with stats_lock:
                    stats['stale_frames_skipped'] += 1
                    stats['stale_drops'] += 1
                continue
            with offline():
                result = model.predict(source=frame, **predict_opts)[0]
            gated_boxes = filter_boxes_by_class_conf(
                _extract_yolo_boxes(result), ctx.get('base_conf'), ctx.get('class_conf'),
            )
            boxes = temporal_filter.apply(gated_boxes)
            display_objs, obj_is_fresh = _run_aux_object_step(ctx, frame, frame_id, stamp, frame_shape, seed_boxes=boxes)
            elapsed = (time.monotonic() - start) * 1000.0
            safe_beh, _, _ = _sanitize_boxes(boxes, frame_shape)
            newly, snap = ctx['alert_engine'].evaluate_frame(
                safe_beh, now=time.monotonic(),
                object_boxes=(display_objs if obj_is_fresh else None),
                object_evaluated=obj_is_fresh,
            )
            _persist_confirmed_alert_evidence(
                newly, ctx['alert_engine'], snap, cv2_mod=ctx['cv2'], run_dir=ctx['run'],
                raw_frame=frame, frame_id=frame_id, safe_boxes=safe_beh, safe_objects=display_objs,
                elapsed_ms=elapsed, names=getattr(model, 'names', NAMES),
                source=ctx['source_label'], source_mode=ctx['source_mode'],
                mirror_preview=bool(cfg.get('mirror_preview', False)),
            )
            with stats_lock:
                stats['ai_calls'] += 1
                stats['max_inference_ms'] = max(stats['max_inference_ms'], elapsed)
                latencies_ms.append(elapsed)
                _record_ai_detections(stats, boxes, frame_shape)
                stats['temporal_filter'] = temporal_filter.summary()
            predictions.put((frame_id, stamp, frame_shape, boxes, elapsed))
            stop.wait(cfg['ai_rest_seconds'])
    except Exception as exc:
        ctx['errors'].put(repr(exc))
        stop.set()


def _spawn_session_workers(ctx):
    frames, predictions = ctx['frames'], ctx['predictions']
    last_capture, stats = ctx['last_capture'], ctx['stats']

    def capture():
        _capture_worker_loop(frames, last_capture, stats, ctx)

    def inference():
        _inference_worker_loop(frames, predictions, stats, ctx)

    workers = [
        threading.Thread(target=capture, daemon=True, name='capture'),
        threading.Thread(target=inference, daemon=True, name='inference'),
    ]
    for w in workers:
        w.start()
    return workers


def _capture_and_record_raw(ctx, raw_img, fid):
    stats, stats_lock = ctx['stats'], ctx['stats_lock']
    with stats_lock:
        raw_idx = stats['raw_captures_saved'] + 1
    rec = _save_clean_raw_frame(
        ctx['cv2'], ctx['run'], raw_img, raw_idx, frame_id=fid,
        source=ctx['source_label'], source_mode=ctx['source_mode'],
        mirror_preview=bool(ctx['cfg'].get('mirror_preview', False)),
    )
    with stats_lock:
        stats['raw_captures_saved'] = raw_idx
        ctx['raw_capture_records'].append(rec)
    return rec


def _render_disconnected_step(ctx, ui):
    stats, stats_lock = ctx['stats'], ctx['stats_lock']
    if not ui['disconnected']:
        ui['disconnected'] = True
        ctx['temporal_filter'].reset()
        ctx['alert_engine'].clear_state()
        _clear_aux_object_state(ctx)
        with stats_lock:
            stats['disconnect_events'] += 1
            stats['last_disconnect_reason'] = 'Camera read timeout'
            stats['disconnect_warnings'].append('Camera read timeout')
    banner_shape = ui['frozen_frame'].shape if ui['frozen_frame'] is not None else ctx['default_shape']
    with stats_lock:
        disc_count, disc_reason = stats['disconnect_events'], stats['last_disconnect_reason']
    rendered = render_disconnect_banner(
        banner_shape, disconnect_events=disc_count, timeout_seconds=ctx['cfg']['disconnect_timeout_seconds'],
        source_mode=ctx['source_mode'], last_error=ctx['errors'].get() or disc_reason,
    )
    ui['last_rendered'], ui['last_render_key'] = rendered, None
    with stats_lock:
        stats['frames_rendered'] += 1
    ctx['cv2'].imshow(ctx['title'], rendered)


def _maybe_auto_capture_raw(ctx, ui, now, is_paused, active_frame):
    auto_due = (
        ui['last_auto_capture_at'] is None
        or (now - ui['last_auto_capture_at']) >= ctx['capture_interval']
    )
    if (
        ctx['capture_clean_frames'] and not is_paused and not ui['disconnected']
        and active_frame is not None and ui['frozen_frame_id'] != ui['last_auto_captured_fid'] and auto_due
    ):
        _capture_and_record_raw(ctx, active_frame, ui['frozen_frame_id'])
        ui['last_auto_capture_at'], ui['last_auto_captured_fid'] = now, ui['frozen_frame_id']


def _render_active_step(ctx, ui, now, is_paused, since_capture):
    cfg, stats, stats_lock, cv2 = ctx['cfg'], ctx['stats'], ctx['stats_lock'], ctx['cv2']
    if ui['disconnected'] and since_capture <= cfg['disconnect_timeout_seconds']:
        ui['disconnected'] = False
    slot = ctx['frames'].get()
    if slot is None:
        if ctx['stop'].wait(0.01):
            return 'break'
        return 'break' if (cv2.waitKey(15) & 255) in (ord('q'), ord('Q'), 27) else 'continue'

    frame_id, _, _, raw = slot
    if not is_paused or ui['frozen_frame'] is None:
        ui['frozen_frame'], ui['frozen_frame_id'] = raw, frame_id
    active_frame = ui['frozen_frame']
    active_shape = (int(active_frame.shape[0]), int(active_frame.shape[1]))
    pred_slot = ctx['predictions'].get()
    obj_slot = ctx['object_predictions'].get()
    match = match_prediction_to_frame(
        ui['frozen_frame_id'], now, active_shape, pred_slot,
        cfg['max_detection_age_seconds'], max_frame_lag=ctx['lag_limit'],
    )
    obj_boxes = match_object_prediction(
        ui['frozen_frame_id'], now, active_shape, obj_slot,
        cfg['max_detection_age_seconds'], max_frame_lag=ctx['lag_limit'],
    ) if (ctx['object_model'] is not None or ctx.get('paper_detector_enabled')) else None
    alert_snap = ctx['alert_engine'].get_alert_snapshot(now)
    render_key = (
        ui['frozen_frame_id'], pred_slot[0] if pred_slot is not None else None,
        obj_slot[0] if obj_slot is not None else None,
        len(obj_boxes) if obj_boxes is not None else None, match['reason'],
        is_paused, ui['snapshot_notice'],
        alert_snap['level'], alert_snap['primary_class'],
        alert_snap['primary_hits'], alert_snap['confirmed_events_total'],
    )
    if ui['last_rendered'] is not None and render_key == ui['last_render_key']:
        with stats_lock:
            stats['skipped_redundant_renders'] += 1
    else:
        with stats_lock:
            _record_match_stats(stats, match)
            cur_ai_fps = stats['ai_calls'] / max(0.001, now - ctx['started']) if stats['ai_calls'] > 0 else 0.0
            cur_ai_ms = ctx['latencies_ms'][-1] if ctx['latencies_ms'] else match.get('elapsed_ms')
        ui['preview_frames'] += 1
        if now - ui['fps_start'] >= 1.0:
            ui['fps'] = ui['preview_frames'] / (now - ui['fps_start'])
            ui['preview_frames'], ui['fps_start'] = 0, now
        rendered = draw_frame_overlay(
            active_frame, match, names=getattr(ctx['model'], 'names', NAMES),
            fps=ui['fps'], max_frame_lag=ctx['lag_limit'], ai_fps=cur_ai_fps, ai_ms=cur_ai_ms,
            paused=is_paused, disconnected=False, source_mode=ctx['source_mode'],
            snapshot_notice=ui['snapshot_notice'], alert_state=alert_snap, object_boxes=obj_boxes,
        )
        ui['last_rendered'], ui['last_render_key'] = rendered, render_key
        with stats_lock:
            stats['frames_rendered'] += 1
        cv2.imshow(ctx['title'], rendered)
    _maybe_auto_capture_raw(ctx, ui, now, is_paused, active_frame)
    return None


def _handle_ui_key(ctx, ui, key):
    if key in (ord('q'), ord('Q'), 27):
        return True
    stats, stats_lock = ctx['stats'], ctx['stats_lock']
    if key == ord(' '):
        if ctx['paused_event'].is_set():
            ctx['paused_event'].clear()
            resumed_at = time.monotonic()
            if ui.get('paused_at') is not None:
                ctx['alert_engine'].shift_pause_offset(resumed_at - ui['paused_at'])
                ui['paused_at'] = None
            ctx['last_capture'].put(resumed_at)
        else:
            ctx['paused_event'].set()
            ui['paused_at'] = time.monotonic()
            with stats_lock:
                stats['pause_events'] += 1
    elif key in (ord('s'), ord('S')) and ui['last_rendered'] is not None:
        with stats_lock:
            snap_idx = stats['snapshots_saved'] + 1
        snap_path = _save_snapshot(ctx['cv2'], ctx['run'], ui['last_rendered'], snap_idx)
        with stats_lock:
            stats['snapshots_saved'] = snap_idx
            stats['snapshots'].append(str(snap_path))
        ui['snapshot_notice'] = f'Da chup anh: {snap_path.name}'
        ui['snapshot_notice_until'] = time.monotonic() + 2.5
    elif key in (ord('c'), ord('C')) and not ui['disconnected'] and ui['frozen_frame'] is not None:
        rec = _capture_and_record_raw(ctx, ui['frozen_frame'], ui['frozen_frame_id'])
        ui['snapshot_notice'] = f"Da luu anh goc: {rec['filename']}"
        ui['snapshot_notice_until'] = time.monotonic() + 2.5
    return False


def _write_session_manifests(ctx, run, cfg):
    manifest_path = None
    if ctx['raw_capture_records']:
        manifest_path = inside_home(run / 'captured_raw' / 'capture_manifest.json')
        write_json(manifest_path, {
            'schema_version': '1.0', 'run_dir': str(run), 'source': ctx['source_label'],
            'source_mode': ctx['source_mode'], 'mirror_preview': bool(cfg.get('mirror_preview', False)),
            'approved': False, 'training_accepted': False, 'annotation_origin': 'unlabeled_camera_capture',
            'count': len(ctx['raw_capture_records']), 'records': list(ctx['raw_capture_records']),
        })
    ev_manifest = write_evidence_manifest(
        run, ctx['alert_engine'].get_evidence_records(),
        source=ctx['source_label'], source_mode=ctx['source_mode'],
        mirror_preview=bool(cfg.get('mirror_preview', False)),
    )
    return manifest_path, ev_manifest


def _build_final_session_payload(ctx, workers, stats, total_seconds, final_error, manifest_path, alert_summary, confirmed_alerts):
    cfg = ctx['cfg']
    resolved_obj_imgsz = (
        ctx['object_imgsz'] if ctx.get('object_imgsz') is not None else ctx['options'].get('imgsz', 416)
    )
    return {
        'mode': 'backup_video_demo' if ctx['is_backup_video'] else 'live_webcam',
        'source_type': 'video_file' if ctx['is_backup_video'] else 'hardware_webcam',
        'source_mode': ctx['source_mode'], 'source': ctx['source_label'], 'seconds': total_seconds,
        'error': final_error, 'worker_alive': [w.name for w in workers if w.is_alive()],
        'weights': str(ctx['weights_path']), 'video_recorded': False,
        'mirror_preview': bool(cfg.get('mirror_preview', False)), 'production_certified': False,
        'real_webcam_tested': (not ctx['is_backup_video'] and ctx['capture_factory'] is None and stats['frames_captured'] > 0),
        'temporal_filter': ctx['temporal_filter'].summary(),
        'capture_manifest': (str(manifest_path) if manifest_path is not None else None),
        'alert_confirmation': alert_summary,
        'confirmed_alerts': confirmed_alerts,
        'confirmed_alerts_by_category': dict(alert_summary['confirmed_alerts_by_category']),
        'class_conf': dict(ctx.get('class_conf') or {}),
        'object_imgsz': ctx.get('object_imgsz'),
        'desk_roi': ctx.get('desk_roi'),
        'object_roi_crop': bool(ctx.get('object_roi_crop', False)),
        'object_detector': {
            'mode': ctx['object_detector_mode'],
            'device_profile': ctx['object_device_profile'],
            'active': ctx['object_model'] is not None,
            'weights': str(ctx['object_weights_path']) if ctx['object_weights_path'] else None,
            'classes': dict(ctx['object_class_map']),
            'conf': ctx['object_conf'],
            'imgsz': resolved_obj_imgsz,
            'object_imgsz': ctx.get('object_imgsz'),
            'every_n_calls': ctx['object_every_n_calls'],
            'ai_calls': ctx['object_ai_calls'],
            'roi_crop': bool(ctx.get('object_roi_crop', False)),
            'roi_calls': ctx.get('roi_calls', 0),
            'full_frame_calls': ctx.get('full_frame_calls', 0),
        },
        'paper_detector': {
            'enabled': ctx['paper_detector_enabled'],
            'config': dict(ctx['paper_config']),
            'desk_roi': ctx.get('desk_roi'),
            'detections_per_class': dict(stats['paper_detections_per_class']),
        },
    }


def _finalize_realtime_session(ctx, workers, disconnected):
    ctx['stop'].set()
    ctx['new_frame_event'].set()
    ctx['paused_event'].clear()
    try:
        ctx['camera'].release()
    except Exception as exc:
        if ctx['errors'].get() is None:
            ctx['errors'].put(f'release_error: {exc!r}')
    for w in workers:
        w.join(timeout=5)
    with suppress(Exception):
        ctx['cv2'].destroyAllWindows()

    cfg, run = ctx['cfg'], ctx['run']
    total_seconds = time.monotonic() - ctx['started']
    still_disconnected = disconnected and ((time.monotonic() - ctx['last_capture'].get()) > cfg['disconnect_timeout_seconds'])
    manifest_path, ev_manifest = _write_session_manifests(ctx, run, cfg)
    alert_summary, confirmed_alerts = ctx['alert_engine'].build_alert_summary(evidence_manifest_path=ev_manifest)
    with ctx['stats_lock']:
        stats = ctx['stats']
        _finalize_timing_stats(stats, ctx['latencies_ms'], total_seconds)
        final_error = ctx['errors'].get()
        if final_error is None and still_disconnected:
            final_error = stats.get('last_disconnect_reason') or 'Camera read timeout'
        stats.update(_build_final_session_payload(
            ctx, workers, stats, total_seconds, final_error, manifest_path, alert_summary, confirmed_alerts,
        ))
        snapshot_stats = dict(stats)
    session_path = run / 'session.json'
    write_json(session_path, snapshot_stats)
    print(session_path)
    return {'run': run, 'session_path': session_path, 'stats': snapshot_stats}


def run_realtime_session(
    *, model, weights_path, cfg, options, camera_index=0, video_path=None,
    max_frame_lag=None, min_hits=None, filter_window=None, capture_clean_frames=False,
    capture_interval=2.0, loop_video=True, cv2_module=None, capture_factory=None,
    run_dir=None, window_title=None, max_ui_iterations=None,
    alert_config=None, object_model=None, object_weights_path=None, object_class_map=None,
    object_conf=None, object_every_n_calls=None, object_detector_mode='off',
    object_device_profile='exam_items', paper_detector_enabled=False, paper_config=None,
    object_imgsz=None, class_conf=None, object_roi_crop=None, desk_roi=None,
):
    """Run live webcam or backup demo video session with pause, snapshot, disconnect banner, and safe cleanup."""
    ctx = _init_session_context(
        model=model, weights_path=weights_path, cfg=cfg, options=options,
        camera_index=camera_index, video_path=video_path, max_frame_lag=max_frame_lag,
        min_hits=min_hits, filter_window=filter_window, capture_clean_frames=capture_clean_frames,
        capture_interval=capture_interval, loop_video=loop_video, cv2_module=cv2_module,
        capture_factory=capture_factory, run_dir=run_dir, window_title=window_title,
        alert_config=alert_config, object_model=object_model, object_weights_path=object_weights_path,
        object_class_map=object_class_map, object_conf=object_conf,
        object_every_n_calls=object_every_n_calls, object_detector_mode=object_detector_mode,
        object_device_profile=object_device_profile, paper_detector_enabled=paper_detector_enabled,
        paper_config=paper_config, object_imgsz=object_imgsz, class_conf=class_conf,
        object_roi_crop=object_roi_crop, desk_roi=desk_roi,
    )
    workers = _spawn_session_workers(ctx)
    ui = {
        'preview_frames': 0, 'fps_start': time.monotonic(), 'fps': 0.0, 'disconnected': False,
        'frozen_frame': None, 'frozen_frame_id': None, 'last_rendered': None, 'last_render_key': None,
        'snapshot_notice': None, 'snapshot_notice_until': 0.0,
        'last_auto_capture_at': None, 'last_auto_captured_fid': None, 'paused_at': None,
    }
    ui_iterations = 0
    try:
        while not ctx['stop'].is_set():
            if max_ui_iterations is not None and ui_iterations >= max_ui_iterations:
                break
            ui_iterations += 1
            now = time.monotonic()
            if ui['snapshot_notice'] and now > ui['snapshot_notice_until']:
                ui['snapshot_notice'] = None
            is_paused = ctx['paused_event'].is_set()
            since_capture = now - ctx['last_capture'].get()
            if not is_paused and not ctx['is_backup_video'] and since_capture > ctx['cfg']['disconnect_timeout_seconds']:
                _render_disconnected_step(ctx, ui)
            else:
                action = _render_active_step(ctx, ui, now, is_paused, since_capture)
                if action == 'break':
                    break
                if action == 'continue':
                    continue
            if _handle_ui_key(ctx, ui, ctx['cv2'].waitKey(25) & 255):
                break
    finally:
        result = _finalize_realtime_session(ctx, workers, ui['disconnected'])
    return result


def build_parser():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='Check model/config without opening camera')
    p.add_argument('--camera', type=int, default=0, help='Hardware webcam index (default: 0)')
    p.add_argument('--video', default=None, help='Local backup demo video on E: (plays with NGUON: VIDEO DEMO DU PHONG badge; never opens webcam)')
    p.add_argument('--max-frame-lag', type=int, default=None, help='Maximum frame lag allowed for drawing boxes (0 = exact frame match only)')
    p.add_argument('--once', action='store_true', help='When using --video, play through once and exit instead of looping')
    p.add_argument('--conf', type=float, default=None, help='Optional confidence threshold override in (0, 1)')
    p.add_argument('--class-conf', default=None, help='Optional per-class confidence override (e.g. passingNotes=0.25,rightSideMove=0.40)')
    p.add_argument('--iou', type=float, default=None, help='Optional NMS IoU threshold override in (0, 1] (default from config/realtime.json)')
    p.add_argument('--min-hits', type=int, default=None, help='Minimum AI hits in filter window to keep a class (>= 1, default from config/realtime.json)')
    p.add_argument('--filter-window', type=int, default=None, help='Sliding window size of recent AI calls for temporal persistence filter (>= min-hits)')
    p.add_argument('--capture-clean-frames', action='store_true', help='Auto-save unannotated raw frames to captured_raw/ with capture_manifest.json (approved=False)')
    p.add_argument('--capture-interval', type=float, default=2.0, help='Seconds between automatic clean raw frame captures (> 0, default: 2.0)')
    p.add_argument('--ai-rest', type=float, default=None, help='Seconds to rest between AI inference calls (>= 0, default from config/realtime.json)')
    p.add_argument('--weights', default=None, help='Optional registered local .pt checkpoint on E:')
    p.add_argument('--alert-confirm-frames', type=int, default=None, help='AI hits required to confirm alert (>= 1, default: 3)')
    p.add_argument('--alert-confirm-seconds', type=float, default=None, help='Seconds sustained to confirm alert (>= 0, default: 1.0)')
    p.add_argument('--alert-max-gap-frames', type=int, default=None, help='Max missed AI calls tolerated during SUSPECT (>= 0, default: 1)')
    p.add_argument('--alert-release-frames', type=int, default=None, help='Clean AI calls required to release CONFIRMED_ALERT (>= 1, default: 3)')
    p.add_argument('--alert-cooldown', type=float, default=None, help='Per-class cooldown seconds between confirmed alerts (>= 0, default: 5.0)')
    p.add_argument('--alert-min-conf', type=float, default=None, help='Optional confidence floor for alert escalation in (0, 1)')
    p.add_argument('--save-alert-evidence', action='store_true', help='Save paired raw + HUD JPEGs into alert_evidence/ on confirmed alerts')
    p.add_argument('--object-detector', choices=('auto', 'on', 'off'), default=None, help='Auxiliary COCO exam lookup-item/person detector mode (default: auto)')
    p.add_argument('--device-profile', choices=OBJECT_DEVICE_PROFILES, default=None, help='Exam lookup-item profile: exam_items (phone+remote+book), exam_clean (phone+book, no remote), handheld (phone+remote), phone (default: exam_items)')
    p.add_argument('--object-classes', default=None, help='Optional comma-separated class IDs for auxiliary lookup-item detector (e.g. 0,65,67,73)')
    p.add_argument('--object-weights', default=None, help='Optional local .pt weights on E: for auxiliary object/device detector')
    p.add_argument('--object-conf', type=float, default=None, help='Confidence threshold for auxiliary object detector in (0, 1) (default: 0.35)')
    p.add_argument('--object-imgsz', type=int, default=None, help='Optional imgsz override (multiple of 32, e.g. 640) for staggered auxiliary object detector only')
    p.add_argument('--object-every-n', type=int, default=None, help='Run auxiliary object detector every N AI calls (>= 1, default: 2)')
    p.add_argument('--object-roi-crop', choices=('on', 'off'), default=None, help='Opt-in person/desk ROI crop inference at imgsz=416 for auxiliary object detector (default: off)')
    p.add_argument('--paper-detector', choices=('on', 'off'), default=None, help='Detect exam paper + smaller extra paper slip (small_paper_suspect) on desk (default: off)')
    p.add_argument('--paper-max-ratio', type=float, default=None, help='Max area ratio of extra smaller sheet relative to exam paper in (0, 1) (default: 0.55)')
    p.add_argument('--desk-roi', default=None, help='Optional normalized desk ROI x1,y1,x2,y2 in [0,1] for paper detection (e.g. 0.05,0.40,0.95,1.0)')
    return p


def _validate_cli_alert_and_object_args(a, cfg):
    raw_alert = {
        'alert_confirm_frames': a.alert_confirm_frames if a.alert_confirm_frames is not None else cfg.get('alert_confirm_frames', 3),
        'alert_confirm_seconds': a.alert_confirm_seconds if a.alert_confirm_seconds is not None else cfg.get('alert_confirm_seconds', 1.0),
        'alert_max_gap_frames': a.alert_max_gap_frames if a.alert_max_gap_frames is not None else cfg.get('alert_max_gap_frames', 1),
        'alert_release_frames': a.alert_release_frames if a.alert_release_frames is not None else cfg.get('alert_release_frames', 3),
        'alert_cooldown_seconds': a.alert_cooldown if a.alert_cooldown is not None else cfg.get('alert_cooldown_seconds', 5.0),
        'save_alert_evidence': True if a.save_alert_evidence else bool(cfg.get('save_alert_evidence', False)),
        'alert_min_conf': a.alert_min_conf if a.alert_min_conf is not None else cfg.get('alert_min_conf'),
    }
    alert_cfg = validate_alert_config(raw_alert)
    obj_mode = a.object_detector if a.object_detector is not None else cfg.get('object_detector_mode', 'auto')
    if obj_mode not in ('auto', 'on', 'off'):
        raise ValueError('--object-detector must be auto, on, or off')
    device_profile = a.device_profile if a.device_profile is not None else cfg.get('object_device_profile', 'exam_items')
    if device_profile not in OBJECT_DEVICE_PROFILES:
        raise ValueError(f'--device-profile must be one of: {", ".join(OBJECT_DEVICE_PROFILES)}')
    obj_conf = float(require_number(
        a.object_conf if a.object_conf is not None else cfg.get('object_conf', 0.35),
        'object_conf', min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
        message='--object-conf must be a finite number in (0, 1)',
    ))
    obj_every_n = require_number(
        a.object_every_n if a.object_every_n is not None else cfg.get('object_every_n_calls', 2),
        'object_every_n', min_val=1, integer=True, message='--object-every-n must be an integer >= 1',
    )
    raw_obj_imgsz = a.object_imgsz if a.object_imgsz is not None else cfg.get('object_imgsz')
    obj_imgsz = (
        None if raw_obj_imgsz is None
        else require_imgsz(raw_obj_imgsz, 'object_imgsz', message='--object-imgsz must be a positive multiple of 32')
    )
    obj_roi_crop = (a.object_roi_crop == 'on') if a.object_roi_crop is not None else bool(cfg.get('object_roi_crop', False))
    class_conf = parse_class_conf(a.class_conf if a.class_conf is not None else cfg.get('class_conf'))
    desk_roi = parse_desk_roi(a.desk_roi if a.desk_roi is not None else cfg.get('desk_roi'))
    obj_weights = on_e(a.object_weights) if a.object_weights is not None else None
    if obj_weights is not None and (obj_weights.suffix.lower() != '.pt' or not obj_weights.is_file()):
        raise FileNotFoundError(f'Auxiliary object weights not found: {obj_weights}')
    paper_on = (a.paper_detector == 'on') if a.paper_detector is not None else bool(cfg.get('paper_detector_enabled', False))
    paper_ratio = a.paper_max_ratio if a.paper_max_ratio is not None else cfg.get('paper_max_small_ratio')
    paper_cfg = validate_paper_config({'paper_max_small_ratio': paper_ratio} if paper_ratio is not None else None)
    return {
        'alert_cfg': alert_cfg, 'obj_mode': obj_mode, 'obj_weights': obj_weights,
        'obj_conf': obj_conf, 'obj_imgsz': obj_imgsz, 'obj_every_n': obj_every_n,
        'obj_roi_crop': obj_roi_crop, 'device_profile': device_profile, 'obj_classes': a.object_classes,
        'paper_on': paper_on, 'paper_cfg': paper_cfg, 'class_conf': class_conf, 'desk_roi': desk_roi,
    }


def _resolve_cli_object_detector(models_mod, *, mode, weights_path, device_profile='exam_items', object_classes=None):
    if mode == 'off':
        return None, None, {}, 'off'
    loader = getattr(models_mod, 'load_object_detector', None)
    resolver = getattr(models_mod, 'resolve_object_class_ids', None)
    allowed_ids = resolver(device_profile=device_profile, object_classes=object_classes) if resolver is not None else None
    load_kw = {'allowed_classes': allowed_ids} if allowed_ids is not None else {}
    if weights_path is not None and object_classes is None:
        load_kw['allow_custom_exam_fallback'] = True
    if mode == 'auto':
        if loader is None:
            return None, None, {}, 'auto_unavailable'
        default_pt = getattr(models_mod, 'DEFAULT_PRETRAINED_YOLO11N', None)
        target = weights_path if weights_path is not None else default_pt
        if target is None or not Path(target).is_file():
            return None, None, {}, 'auto_missing_weights'
        obj_model, obj_path, class_map = loader(target, **load_kw)
        return obj_model, obj_path, class_map, 'auto_active'
    if loader is None:
        raise RuntimeError('Auxiliary object detector loader unavailable in core.models')
    obj_model, obj_path, class_map = loader(weights_path, **load_kw)
    return obj_model, obj_path, class_map, 'on'


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.max_frame_lag is not None and a.max_frame_lag < 0:
        raise ValueError('--max-frame-lag must be >= 0')
    if a.camera < 0:
        raise ValueError('--camera must be >= 0')
    resolved_video = None
    if a.video is not None:
        resolved_video = on_e(a.video)
        if not resolved_video.is_file():
            raise FileNotFoundError(f'Backup demo video not found: {resolved_video}')

    cfg = load_config('realtime')
    if a.ai_rest is not None:
        ai_rest = require_number(a.ai_rest, 'ai_rest', min_val=0, message='--ai-rest must be a non-negative finite number')
        cfg = dict(cfg, ai_rest_seconds=float(ai_rest))
    resolved_min_hits = cfg.get('min_hits', 1) if a.min_hits is None else a.min_hits
    resolved_filter_window = cfg.get('filter_window', 4) if a.filter_window is None else a.filter_window
    TemporalBehaviorFilter(min_hits=resolved_min_hits, window=resolved_filter_window)
    resolved_capture_interval = _validate_capture_interval(a.capture_interval)
    aux = _validate_cli_alert_and_object_args(a, cfg)
    options = inference_options(conf=a.conf, iou=(a.iou if a.iou is not None else cfg.get('iou')))

    models_mod = import_module('core.models')
    model, path = models_mod.load_model(a.weights)
    obj_model, obj_path, obj_map, resolved_obj_mode = _resolve_cli_object_detector(
        models_mod, mode=aux['obj_mode'], weights_path=aux['obj_weights'],
        device_profile=aux['device_profile'], object_classes=aux['obj_classes'],
    )
    if a.check:
        print(f'Five-class CPU checkpoint/config OK: {path}. Camera not opened.')
        if obj_path is not None:
            print(f"Auxiliary object detector OK ({resolved_obj_mode}, profile={aux['device_profile']}): {obj_path} classes={obj_map}")
        return 0

    session = run_realtime_session(
        model=model, weights_path=path, cfg=cfg, options=options,
        camera_index=a.camera, video_path=resolved_video, max_frame_lag=a.max_frame_lag,
        min_hits=resolved_min_hits, filter_window=resolved_filter_window,
        capture_clean_frames=a.capture_clean_frames, capture_interval=resolved_capture_interval,
        loop_video=(not a.once), alert_config=aux['alert_cfg'], object_model=obj_model,
        object_weights_path=obj_path, object_class_map=obj_map, object_conf=aux['obj_conf'],
        object_imgsz=aux['obj_imgsz'], object_every_n_calls=aux['obj_every_n'],
        object_detector_mode=resolved_obj_mode, object_device_profile=aux['device_profile'],
        paper_detector_enabled=aux['paper_on'], paper_config=aux['paper_cfg'],
        class_conf=aux['class_conf'], object_roi_crop=aux['obj_roi_crop'], desk_roi=aux['desk_roi'],
    )
    stats = session['stats']
    if stats.get('error') or stats.get('worker_alive'):
        print('Camera session ended with errors; inspect session.json.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
