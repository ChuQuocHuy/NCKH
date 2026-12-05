"""Pure-geometry ROI crop builder, coordinate mapper, and NMS for CPU auxiliary object detection.

Importing this module performs no filesystem writes or heavy ML/OpenCV/NumPy imports.
"""
import math

ROI_Y_START = 0.25
ROI_PAD_X = 0.20
ROI_DESK_EXTEND_PERSON = 0.15
ROI_DESK_EXTEND_BEHAVIOR = 0.50
ROI_MIN_SIDE = 96
ROI_MERGE_GAP = 24
ROI_MAX = 3
ROI_FULL_FRAME_AREA = 0.65
ROI_IMGSZ = 416
ROI_FULL_REFRESH_EVERY = 4
ROI_NMS_IOU = 0.5
ROI_PERSON_CACHE_MAX_AGE = 5.0


def _roi_is_finite(value):
    return type(value) is not bool and isinstance(value, (int, float)) and math.isfinite(value)


def _roi_valid_rect(coords, frame_w, frame_h):
    if not isinstance(coords, (list, tuple)) or len(coords) != 4:
        return None
    if not all(_roi_is_finite(v) for v in coords):
        return None
    x1, y1, x2, y2 = [float(v) for v in coords]
    if x2 <= x1 or y2 <= y1:
        return None
    cx1 = max(0.0, min(float(frame_w), x1))
    cy1 = max(0.0, min(float(frame_h), y1))
    cx2 = max(0.0, min(float(frame_w), x2))
    cy2 = max(0.0, min(float(frame_h), y2))
    return [cx1, cy1, cx2, cy2] if (cx2 > cx1 and cy2 > cy1) else None


def _roi_extract_coords(item):
    if isinstance(item, dict):
        return item.get('xyxy')
    if isinstance(item, (list, tuple)) and len(item) == 3:
        return item[0]
    if isinstance(item, (list, tuple)) and len(item) == 4:
        return item
    return None


def collect_roi_seeds(behavior_boxes, person_boxes, frame_shape):
    """Build prioritized ROI seed dicts from behavior detections and cached person detections."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if h <= 0 or w <= 0:
        return []
    seeds = []
    for item in behavior_boxes or ():
        rect = _roi_valid_rect(_roi_extract_coords(item), w, h)
        if rect is not None:
            seeds.append({'rect': rect, 'extend': ROI_DESK_EXTEND_BEHAVIOR, 'priority': 1})
    for item in person_boxes or ():
        if isinstance(item, dict) and str(item.get('class_name', 'person')).strip().lower() != 'person':
            continue
        rect = _roi_valid_rect(_roi_extract_coords(item), w, h)
        if rect is not None:
            seeds.append({'rect': rect, 'extend': ROI_DESK_EXTEND_PERSON, 'priority': 0})
    return seeds


def _roi_enforce_min_side(lo, hi, limit, min_side):
    if limit <= min_side:
        return 0, limit
    if (hi - lo) >= min_side:
        return lo, hi
    mid = 0.5 * (lo + hi)
    new_lo = max(0, min(limit - min_side, int(round(mid - 0.5 * min_side))))
    return new_lo, new_lo + min_side


def _roi_expand_seed(seed, frame_w, frame_h):
    x1, y1, x2, y2 = seed['rect']
    bw, bh = x2 - x1, y2 - y1
    pad_x = ROI_PAD_X * bw
    rx1 = max(0, int(math.floor(x1 - pad_x)))
    rx2 = min(frame_w, int(math.ceil(x2 + pad_x)))
    ry1 = max(0, int(math.floor(y1 + ROI_Y_START * bh)))
    ry2 = min(frame_h, int(math.ceil(y2 + float(seed['extend']) * bh)))
    rx1, rx2 = _roi_enforce_min_side(rx1, rx2, frame_w, ROI_MIN_SIDE)
    ry1, ry2 = _roi_enforce_min_side(ry1, ry2, frame_h, ROI_MIN_SIDE)
    return {'rect': [rx1, ry1, rx2, ry2], 'priority': int(seed['priority'])}


def _roi_rects_close(rect_a, rect_b, gap):
    return not (
        rect_a[2] + gap < rect_b[0]
        or rect_b[2] + gap < rect_a[0]
        or rect_a[3] + gap < rect_b[1]
        or rect_b[3] + gap < rect_a[1]
    )


def _roi_union_rect(rect_a, rect_b):
    return [
        min(rect_a[0], rect_b[0]),
        min(rect_a[1], rect_b[1]),
        max(rect_a[2], rect_b[2]),
        max(rect_a[3], rect_b[3]),
    ]


def _roi_merge_close_entries(entries, gap):
    merged = [dict(e, rect=list(e['rect'])) for e in entries]
    changed = True
    while changed and len(merged) > 1:
        changed = False
        next_list = []
        used = [False] * len(merged)
        for idx, cur in enumerate(merged):
            if used[idx]:
                continue
            used[idx] = True
            rect, prio = list(cur['rect']), cur['priority']
            for jdx in range(idx + 1, len(merged)):
                if not used[jdx] and _roi_rects_close(rect, merged[jdx]['rect'], gap):
                    rect = _roi_union_rect(rect, merged[jdx]['rect'])
                    prio = max(prio, merged[jdx]['priority'])
                    used[jdx] = True
                    changed = True
            next_list.append({'rect': rect, 'priority': prio})
        merged = next_list
    return merged


def _roi_rect_area(rect):
    return max(0, rect[2] - rect[0]) * max(0, rect[3] - rect[1])


def build_object_roi_rects(seeds, frame_shape, *, max_rois=ROI_MAX):
    """Expand, merge, and cap ROI crop rects; returns [] when full-frame inference is preferable."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    if not seeds or h <= 0 or w <= 0 or max_rois < 1:
        return []
    expanded = [_roi_expand_seed(seed, w, h) for seed in seeds]
    merged = _roi_merge_close_entries(expanded, ROI_MERGE_GAP)
    if not merged:
        return []
    if len(merged) > max_rois:
        merged.sort(key=lambda e: (e['priority'], _roi_rect_area(e['rect'])), reverse=True)
        merged = merged[:max_rois]
    frame_area = float(max(1, h * w))
    if len(merged) == 1 and (_roi_rect_area(merged[0]['rect']) / frame_area) >= ROI_FULL_FRAME_AREA:
        return []
    return [entry['rect'] for entry in merged]


def _roi_box_iou(box_a, box_b):
    ix1, iy1 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    ix2, iy2 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def offset_roi_object_boxes(items, roi_rect):
    """Map crop-local object detection dicts back into full-frame coordinates."""
    ox, oy = float(roi_rect[0]), float(roi_rect[1])
    mapped = []
    for item in items or ():
        if not isinstance(item, dict) or 'xyxy' not in item:
            continue
        x1, y1, x2, y2 = [float(v) for v in item['xyxy']]
        mapped.append({**item, 'xyxy': [x1 + ox, y1 + oy, x2 + ox, y2 + oy]})
    return mapped


def nms_roi_object_boxes(items, *, iou_threshold=ROI_NMS_IOU):
    """Deduplicate overlapping cross-crop detections per class using greedy IoU NMS."""
    ordered = sorted(items or (), key=lambda d: float(d.get('confidence', 0.0)), reverse=True)
    kept = []
    for cand in ordered:
        cname = str(cand.get('class_name', '')).strip().lower()
        if any(
            str(prev.get('class_name', '')).strip().lower() == cname
            and _roi_box_iou(cand['xyxy'], prev['xyxy']) > iou_threshold
            for prev in kept
        ):
            continue
        kept.append(cand)
    return kept
