"""Lightweight CPU exam-paper and smaller extra-paper (suspect crib note) detector (v3).

Importing this module performs no filesystem writes or heavy ML/OpenCV imports.
"""
import math
from pathlib import Path
import sys

_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.runtime import is_finite_number, parse_desk_roi, require_number

EXAM_PAPER_CLASS = 'exam_paper'
SMALL_PAPER_CLASS = 'small_paper_suspect'
EXAM_PAPER_CLASS_ID = 900
SMALL_PAPER_CLASS_ID = 901

YOLO_EXAM_PAPER_ALIASES = frozenset({'exam_paper', 'exam paper', 'test_paper', 'answer_sheet'})
YOLO_SMALL_PAPER_ALIASES = frozenset({
    'small_paper', 'small_paper_suspect', 'cheat_sheet', 'crib_note', 'small paper', 'cheat sheet',
})

DEFAULT_PAPER_CONFIG = {
    'paper_min_exam_area_ratio': 0.025,
    'paper_max_exam_area_ratio': 0.48,
    'paper_min_small_ratio': 0.04,
    'paper_max_small_ratio': 0.55,
    'paper_min_small_area_ratio': 0.0025,
    'paper_person_upper_exclude_ratio': 0.68,
    'paper_min_border_contrast': 18.0,
    'paper_min_edge_ratio': 0.25,
    'paper_min_center_y_ratio': 0.32,
}

_PERSON_OVERLAP_REJECT_RATIO = 0.45
_PERSON_SMALL_EMBEDDED_RATIO = 0.75
_MIN_EDGE_GRADIENT = 20.0
_BORDER_TOUCH_PX = 2.0
_ABOVE_ANCHOR_GAP_FACTOR = 0.35
_DESK_ROI_MIN_OVERLAP = 0.5
_ROI_ANCHOR_SPAN_RATIO = 0.65
_ROI_ANCHOR_AREA_RATIO = 0.55
_OCC_EDGE_ALIGN_TOL = 0.22
_OCC_MIN_SPAN_RATIO = 0.72
_OCC_MAX_GAP_RATIO = 0.42
_OCC_MAX_GAP_PX_MIN = 8.0
_OCC_UNION_MAX_ASPECT = 2.3
_OCC_BRIDGE_MAX_WHITE = 0.35
_OCC_BRIDGE_MIN_DARK = 18.0
_OCC_DIAG_MIN_OVERLAP = 0.20


def normalize_paper_class_name(raw_name):
    """Map YOLO or heuristic paper class names to canonical exam_paper / small_paper_suspect."""
    norm = str(raw_name or '').strip().lower().replace('-', '_')
    if norm in YOLO_EXAM_PAPER_ALIASES:
        return EXAM_PAPER_CLASS
    if norm in YOLO_SMALL_PAPER_ALIASES:
        return SMALL_PAPER_CLASS
    return None


def validate_paper_config(config=None):
    """Validate relative-area, person-mask, and contrast/edge thresholds for paper detection."""
    raw = dict(DEFAULT_PAPER_CONFIG)
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError('Paper detector config must be a dict')
        for key, value in config.items():
            if key in raw and value is not None:
                raw[key] = value
    min_exam = float(require_number(
        raw['paper_min_exam_area_ratio'], 'paper_min_exam_area_ratio',
        min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
    ))
    max_exam = float(require_number(
        raw['paper_max_exam_area_ratio'], 'paper_max_exam_area_ratio',
        min_val=min_exam, max_val=1.0, min_inclusive=False, max_inclusive=True,
    ))
    min_small_rel = float(require_number(
        raw['paper_min_small_ratio'], 'paper_min_small_ratio',
        min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
    ))
    max_small_rel = float(require_number(
        raw['paper_max_small_ratio'], 'paper_max_small_ratio',
        min_val=min_small_rel, max_val=1.0, min_inclusive=False, max_inclusive=False,
    ))
    min_small_abs = float(require_number(
        raw['paper_min_small_area_ratio'], 'paper_min_small_area_ratio',
        min_val=0.0, max_val=min_exam, min_inclusive=False, max_inclusive=True,
    ))
    upper_exclude = float(require_number(
        raw['paper_person_upper_exclude_ratio'], 'paper_person_upper_exclude_ratio',
        min_val=0.0, max_val=1.0, min_inclusive=True, max_inclusive=True,
    ))
    min_contrast = float(require_number(
        raw['paper_min_border_contrast'], 'paper_min_border_contrast',
        min_val=0.0, max_val=255.0, min_inclusive=True, max_inclusive=True,
    ))
    min_edge_ratio = float(require_number(
        raw['paper_min_edge_ratio'], 'paper_min_edge_ratio',
        min_val=0.0, max_val=1.0, min_inclusive=True, max_inclusive=True,
    ))
    min_center_y = float(require_number(
        raw['paper_min_center_y_ratio'], 'paper_min_center_y_ratio',
        min_val=0.0, max_val=1.0, min_inclusive=True, max_inclusive=True,
    ))
    return {
        'paper_min_exam_area_ratio': min_exam,
        'paper_max_exam_area_ratio': max_exam,
        'paper_min_small_ratio': min_small_rel,
        'paper_max_small_ratio': max_small_rel,
        'paper_min_small_area_ratio': min_small_abs,
        'paper_person_upper_exclude_ratio': upper_exclude,
        'paper_min_border_contrast': min_contrast,
        'paper_min_edge_ratio': min_edge_ratio,
        'paper_min_center_y_ratio': min_center_y,
    }


def _box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return (inter / union) if union > 0.0 else 0.0


def _box_overlap_ratio(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    if area_a <= 0.0:
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / area_a


def _normalize_person_boxes(person_boxes, frame_shape):
    h, w = int(frame_shape[0]), int(frame_shape[1])
    rects = []
    for item in person_boxes or ():
        if isinstance(item, dict):
            if 'class_name' in item and str(item.get('class_name', '')).strip().lower() != 'person':
                continue
            coords = item.get('xyxy')
        else:
            coords = item
        if coords is None or not isinstance(coords, (list, tuple)) or len(coords) != 4:
            continue
        if not all(is_finite_number(v) for v in coords):
            continue
        x1, y1, x2, y2 = [float(v) for v in coords]
        if x2 <= x1 or y2 <= y1:
            continue
        cx1 = max(0.0, min(float(w), x1))
        cy1 = max(0.0, min(float(h), y1))
        cx2 = max(0.0, min(float(w), x2))
        cy2 = max(0.0, min(float(h), y2))
        if cx2 > cx1 and cy2 > cy1:
            rects.append([cx1, cy1, cx2, cy2])
    return rects


def _person_upper_zones(person_rects, upper_ratio):
    if upper_ratio <= 0.0 or not person_rects:
        return []
    zones = []
    for px1, py1, px2, py2 in person_rects:
        ey2 = py1 + upper_ratio * (py2 - py1)
        if ey2 > py1 and px2 > px1:
            zones.append([px1, py1, px2, ey2])
    return zones


def _deduplicate_candidates(candidates, *, iou_threshold=0.65):
    kept = []
    for item in sorted(candidates, key=lambda c: (c['area'], c['confidence']), reverse=True):
        if any(_box_iou(item['xyxy'], prev['xyxy']) > iou_threshold for prev in kept):
            continue
        kept.append(item)
    return kept


def extract_yolo_paper_boxes(object_boxes, frame_shape):
    """Extract and normalize YOLO exam_paper / small_paper / cheat_sheet boxes from object_boxes."""
    h, w = int(frame_shape[0]), int(frame_shape[1])
    frame_area = float(max(1, h * w))
    parsed = []
    for item in object_boxes or ():
        if not isinstance(item, dict):
            continue
        canonical = normalize_paper_class_name(item.get('class_name'))
        if canonical is None:
            continue
        coords = item.get('xyxy')
        raw_conf = item.get('confidence', 0.0)
        if (
            not isinstance(coords, (list, tuple)) or len(coords) != 4
            or not is_finite_number(raw_conf)
            or not all(is_finite_number(v) for v in coords)
        ):
            continue
        x1, y1, x2, y2 = [float(v) for v in coords]
        conf = float(raw_conf)
        if x2 <= x1 or y2 <= y1 or not (0.0 <= conf <= 1.0):
            continue
        cx1 = max(0.0, min(float(w - 1), x1))
        cy1 = max(0.0, min(float(h - 1), y1))
        cx2 = max(0.0, min(float(w - 1), x2))
        cy2 = max(0.0, min(float(h - 1), y2))
        area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        if area <= 0.0:
            continue
        default_cid = EXAM_PAPER_CLASS_ID if canonical == EXAM_PAPER_CLASS else SMALL_PAPER_CLASS_ID
        parsed.append({
            'xyxy': [cx1, cy1, cx2, cy2],
            'class_id': item.get('class_id', default_cid),
            'class_name': canonical,
            'confidence': round(conf, 4),
            'area_ratio': round(area / frame_area, 4),
            'source': 'yolo',
        })
    kept = []
    for entry in sorted(parsed, key=lambda r: r['confidence'], reverse=True):
        if any(_box_iou(entry['xyxy'], prev['xyxy']) > 0.65 for prev in kept):
            continue
        kept.append(entry)
    return kept


def _parse_raw_paper_boxes(raw_boxes, frame_shape, exclusion_zones):
    h, w = int(frame_shape[0]), int(frame_shape[1])
    parsed = []
    for item in raw_boxes or ():
        try:
            if isinstance(item, dict):
                coords = item['xyxy']
                raw_conf = item.get('confidence', 0.8)
            else:
                coords, raw_conf = item[0], item[1]
        except (KeyError, IndexError, TypeError):
            continue
        if (
            not isinstance(coords, (list, tuple)) or len(coords) != 4
            or not is_finite_number(raw_conf)
            or not all(is_finite_number(v) for v in coords)
        ):
            continue
        x1, y1, x2, y2 = [float(v) for v in coords]
        conf = float(raw_conf)
        if x2 <= x1 or y2 <= y1 or not (0.0 <= conf <= 1.0):
            continue
        cx1 = max(0.0, min(float(w - 1), x1))
        cy1 = max(0.0, min(float(h - 1), y1))
        cx2 = max(0.0, min(float(w - 1), x2))
        cy2 = max(0.0, min(float(h - 1), y2))
        area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        if area <= 0.0:
            continue
        box = [cx1, cy1, cx2, cy2]
        if any(_box_overlap_ratio(box, zone) >= _PERSON_OVERLAP_REJECT_RATIO for zone in exclusion_zones):
            continue
        parsed.append({'xyxy': box, 'area': area, 'confidence': conf})
    return _deduplicate_candidates(parsed)


def _desk_roi_to_pixels(desk_roi, frame_shape):
    coords = parse_desk_roi(desk_roi)
    if coords is None:
        return None
    h, w = float(int(frame_shape[0])), float(int(frame_shape[1]))
    return [coords[0] * w, coords[1] * h, coords[2] * w, coords[3] * h]


def filter_paper_boxes_by_desk_roi(items, desk_roi, frame_shape, *, min_overlap=_DESK_ROI_MIN_OVERLAP):
    """Keep paper-class boxes overlapping desk_roi >= min_overlap; non-paper items pass through."""
    roi_px = _desk_roi_to_pixels(desk_roi, frame_shape)
    if roi_px is None:
        return list(items or ())
    kept = []
    for item in items or ():
        if not isinstance(item, dict):
            kept.append(item)
            continue
        if 'class_name' in item and normalize_paper_class_name(item.get('class_name')) is None:
            kept.append(item)
            continue
        coords = item.get('xyxy')
        if not isinstance(coords, (list, tuple)) or len(coords) != 4:
            continue
        if _box_overlap_ratio([float(v) for v in coords], roi_px) >= min_overlap:
            kept.append(item)
    return kept


def _touches_frame_border(xyxy, frame_shape, *, margin=_BORDER_TOUCH_PX):
    h, w = float(int(frame_shape[0])), float(int(frame_shape[1]))
    x1, y1, x2, y2 = xyxy
    return x1 <= margin or y1 <= margin or x2 >= (w - 1.0 - margin) or y2 >= (h - 1.0 - margin)


def _is_far_above_anchor(cand_xyxy, exam_xyxy, exam_area):
    if cand_xyxy[3] >= exam_xyxy[1]:
        return False
    return (exam_xyxy[1] - cand_xyxy[3]) > (_ABOVE_ANCHOR_GAP_FACTOR * math.sqrt(max(1.0, exam_area)))


def _is_roi_border_surface_anchor(exam_xyxy, frame_shape, roi_px):
    if roi_px is None:
        return False
    rx1, ry1, rx2, ry2 = roi_px
    rw, rh = max(1.0, rx2 - rx1), max(1.0, ry2 - ry1)
    ex1, ey1, ex2, ey2 = exam_xyxy
    h, w = float(int(frame_shape[0])), float(int(frame_shape[1]))
    margin = 3.0
    touches = sum((
        ex1 <= max(margin, rx1 + margin),
        ey1 <= max(margin, ry1 + margin),
        ex2 >= min(w - 1.0 - margin, rx2 - margin),
        ey2 >= min(h - 1.0 - margin, ry2 - margin),
    ))
    if touches < 2:
        return False
    span_w = (ex2 - ex1) / rw
    area_frac = ((ex2 - ex1) * (ey2 - ey1)) / (rw * rh)
    return span_w >= _ROI_ANCHOR_SPAN_RATIO or area_frac >= _ROI_ANCHOR_AREA_RATIO


def _axis_split_gap_rect(cand_xyxy, exam_xyxy, axis):
    if axis == 0:
        a1, a2, p1, p2 = cand_xyxy[0], cand_xyxy[2], cand_xyxy[1], cand_xyxy[3]
        b1, b2, q1, q2 = exam_xyxy[0], exam_xyxy[2], exam_xyxy[1], exam_xyxy[3]
    else:
        a1, a2, p1, p2 = cand_xyxy[1], cand_xyxy[3], cand_xyxy[0], cand_xyxy[2]
        b1, b2, q1, q2 = exam_xyxy[1], exam_xyxy[3], exam_xyxy[0], exam_xyxy[2]
    ea, ca = max(1.0, b2 - b1), max(1.0, a2 - a1)
    ep, cp = max(1.0, q2 - q1), max(1.0, p2 - p1)
    if (cp / ep) < _OCC_MIN_SPAN_RATIO:
        return None
    if abs(p1 - q1) > (_OCC_EDGE_ALIGN_TOL * ep) or abs(p2 - q2) > (_OCC_EDGE_ALIGN_TOL * ep):
        return None
    gap = max(a1 - b2, b1 - a2)
    max_gap = max(_OCC_MAX_GAP_PX_MIN, _OCC_MAX_GAP_RATIO * ea)
    if gap < (-0.25 * min(ea, ca)) or gap > max_gap:
        return None
    ua = max(a2, b2) - min(a1, b1)
    up = max(p2, q2) - min(p1, q1)
    if max(ua / max(1.0, up), up / max(1.0, ua)) > _OCC_UNION_MAX_ASPECT:
        return None
    g1, g2 = min(a2, b2), max(a1, b1)
    if g2 - g1 < 2.0:
        mid = 0.5 * (g1 + g2)
        g1, g2 = mid - 3.0, mid + 3.0
    sp1, sp2 = max(p1, q1), min(p2, q2)
    if sp2 <= sp1:
        return None
    return [g1, sp1, g2, sp2] if axis == 0 else [sp1, g1, sp2, g2]


def _diag_split_gap_rect(cand_xyxy, exam_xyxy):
    ix1, iy1 = max(cand_xyxy[0], exam_xyxy[0]), max(cand_xyxy[1], exam_xyxy[1])
    ix2, iy2 = min(cand_xyxy[2], exam_xyxy[2]), min(cand_xyxy[3], exam_xyxy[3])
    ow, oh = ix2 - ix1, iy2 - iy1
    if ow <= 4.0 or oh <= 4.0:
        return None
    min_w = min(cand_xyxy[2] - cand_xyxy[0], exam_xyxy[2] - exam_xyxy[0])
    min_h = min(cand_xyxy[3] - cand_xyxy[1], exam_xyxy[3] - exam_xyxy[1])
    if ow < (_OCC_DIAG_MIN_OVERLAP * max(1.0, min_w)) or oh < (_OCC_DIAG_MIN_OVERLAP * max(1.0, min_h)):
        return None
    uw = max(cand_xyxy[2], exam_xyxy[2]) - min(cand_xyxy[0], exam_xyxy[0])
    uh = max(cand_xyxy[3], exam_xyxy[3]) - min(cand_xyxy[1], exam_xyxy[1])
    if max(uw / max(1.0, uh), uh / max(1.0, uw)) > _OCC_UNION_MAX_ASPECT:
        return None
    return [ix1, iy1, ix2, iy2]


def _is_occluded_exam_paper_fragment(cand_xyxy, exam_xyxy, bridge_probe):
    """Reject a bright fragment collinearly or diagonally split from exam_paper by a dark occluder."""
    if bridge_probe is None:
        return False
    for axis in (0, 1):
        gap_rect = _axis_split_gap_rect(cand_xyxy, exam_xyxy, axis)
        if gap_rect is not None and bridge_probe(gap_rect, exam_xyxy, cand_xyxy, diagonal=False):
            return True
    diag_rect = _diag_split_gap_rect(cand_xyxy, exam_xyxy)
    if diag_rect is not None and bridge_probe(diag_rect, exam_xyxy, cand_xyxy, diagonal=True):
        return True
    return False


def _make_bridge_probe(np_mod, frame, raw_white):
    h, w = int(frame.shape[0]), int(frame.shape[1])

    def _region_luma(rect, *, fg_only):
        x1, y1 = max(0, min(w, int(math.floor(rect[0])))), max(0, min(h, int(math.floor(rect[1]))))
        x2, y2 = max(0, min(w, int(math.ceil(rect[2])))), max(0, min(h, int(math.ceil(rect[3]))))
        if x2 <= x1 or y2 <= y1:
            return None
        patch = frame[y1:y2, x1:x2].astype(np_mod.float32)
        luma = (0.114 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.299 * patch[:, :, 2]) if patch.ndim == 3 else patch
        sel = (raw_white[y1:y2, x1:x2] > 0) if fg_only else (raw_white[y1:y2, x1:x2] == 0)
        return float(luma[sel].mean()) if int(sel.sum()) >= 4 else None

    def _probe(gap_rect, exam_xyxy, cand_xyxy, *, diagonal=False):
        gx1, gy1 = max(0, min(w, int(math.floor(gap_rect[0])))), max(0, min(h, int(math.floor(gap_rect[1]))))
        gx2, gy2 = max(0, min(w, int(math.ceil(gap_rect[2])))), max(0, min(h, int(math.ceil(gap_rect[3]))))
        if gx2 <= gx1 or gy2 <= gy1:
            return False
        white_frac = float((raw_white[gy1:gy2, gx1:gx2] > 0).mean())
        if white_frac > (0.75 if diagonal else _OCC_BRIDGE_MAX_WHITE):
            return False
        exam_luma = _region_luma(exam_xyxy, fg_only=True)
        cand_luma = _region_luma(cand_xyxy, fg_only=True)
        gap_luma = _region_luma(gap_rect, fg_only=False)
        if exam_luma is None or cand_luma is None or gap_luma is None:
            return False
        return gap_luma <= (min(exam_luma, cand_luma) - _OCC_BRIDGE_MIN_DARK)

    return _probe


def classify_paper_candidates(
    raw_boxes, frame_shape, *, config=None, person_boxes=None, bridge_probe=None, desk_roi=None,
):
    """Classify largest valid sheet as exam_paper and extra smaller sheets as small_paper_suspect."""
    cfg = validate_paper_config(config)
    h, w = int(frame_shape[0]), int(frame_shape[1])
    frame_area = float(max(1, h * w))
    roi_px = _desk_roi_to_pixels(desk_roi, (h, w))
    person_rects = _normalize_person_boxes(person_boxes, (h, w))
    exclusion_zones = _person_upper_zones(person_rects, cfg['paper_person_upper_exclude_ratio'])
    unique = _parse_raw_paper_boxes(raw_boxes, (h, w), exclusion_zones)

    exam_candidates = [
        c for c in unique
        if cfg['paper_min_exam_area_ratio'] <= (c['area'] / frame_area) <= cfg['paper_max_exam_area_ratio']
    ]
    if not exam_candidates:
        return []
    exam = exam_candidates[0]
    results = [{
        'xyxy': list(exam['xyxy']),
        'class_id': EXAM_PAPER_CLASS_ID,
        'class_name': EXAM_PAPER_CLASS,
        'confidence': round(exam['confidence'], 4),
        'area_ratio': round(exam['area'] / frame_area, 4),
    }]
    if _is_roi_border_surface_anchor(exam['xyxy'], (h, w), roi_px):
        return results
    for cand in unique:
        if cand is exam or _box_iou(cand['xyxy'], exam['xyxy']) >= 0.5:
            continue
        if _touches_frame_border(cand['xyxy'], (h, w)) or _is_far_above_anchor(cand['xyxy'], exam['xyxy'], exam['area']):
            continue
        if _is_occluded_exam_paper_fragment(cand['xyxy'], exam['xyxy'], bridge_probe):
            continue
        if exclusion_zones and any(
            _box_overlap_ratio(cand['xyxy'], pbox) >= _PERSON_SMALL_EMBEDDED_RATIO for pbox in person_rects
        ):
            continue
        area_ratio = cand['area'] / frame_area
        rel_ratio = cand['area'] / exam['area']
        if (
            area_ratio >= cfg['paper_min_small_area_ratio']
            and cfg['paper_min_small_ratio'] <= rel_ratio <= cfg['paper_max_small_ratio']
        ):
            results.append({
                'xyxy': list(cand['xyxy']),
                'class_id': SMALL_PAPER_CLASS_ID,
                'class_name': SMALL_PAPER_CLASS,
                'confidence': round(cand['confidence'], 4),
                'area_ratio': round(area_ratio, 4),
                'relative_to_exam_ratio': round(rel_ratio, 4),
            })
    return results


def _build_paper_mask(cv2_mod, np_mod, frame, *, exclusion_zones=(), return_raw=False):
    hsv = cv2_mod.cvtColor(frame, cv2_mod.COLOR_BGR2HSV)
    lower = np_mod.array([0, 0, 160], dtype=np_mod.uint8)
    upper = np_mod.array([179, 70, 255], dtype=np_mod.uint8)
    raw_white = cv2_mod.inRange(hsv, lower, upper)
    white_mask = raw_white.copy() if (return_raw and exclusion_zones) else raw_white
    h, w = int(frame.shape[0]), int(frame.shape[1])
    for zx1, zy1, zx2, zy2 in exclusion_zones:
        ix1 = max(0, min(w, int(math.floor(zx1))))
        iy1 = max(0, min(h, int(math.floor(zy1))))
        ix2 = max(0, min(w, int(math.ceil(zx2))))
        iy2 = max(0, min(h, int(math.ceil(zy2))))
        if ix2 > ix1 and iy2 > iy1:
            white_mask[iy1:iy2, ix1:ix2] = 0
    kernel = np_mod.ones((5, 5), dtype=np_mod.uint8)
    cleaned = cv2_mod.morphologyEx(white_mask, cv2_mod.MORPH_OPEN, kernel)
    closed = cv2_mod.morphologyEx(cleaned, cv2_mod.MORPH_CLOSE, kernel)
    return (closed, raw_white) if return_raw else closed


def _is_cut_shirt_fragment(raw_white_mask, xyxy, exclusion_zones):
    if raw_white_mask is None or not exclusion_zones:
        return False
    h, w = int(raw_white_mask.shape[0]), int(raw_white_mask.shape[1])
    x1, y1, x2, _ = xyxy
    bw = x2 - x1
    if bw <= 0.0:
        return False
    for zx1, _, zx2, zy2 in exclusion_zones:
        if abs(y1 - zy2) <= 8.0 and (min(x2, zx2) - max(x1, zx1)) > 0.35 * bw:
            sy1, sy2 = max(0, int(zy2) - 8), min(h, max(1, int(zy2)))
            sx1, sx2 = max(0, int(max(x1, zx1))), min(w, int(min(x2, zx2)))
            if sy2 > sy1 and sx2 > sx1 and float((raw_white_mask[sy1:sy2, sx1:sx2] > 0).mean()) >= 0.35:
                return True
    return False


def _compute_luma_gradient(np_mod, luma):
    grad = np_mod.zeros_like(luma)
    if luma.shape[0] > 1:
        dv = np_mod.abs(luma[1:, :] - luma[:-1, :])
        grad[1:, :] = np_mod.maximum(grad[1:, :], dv)
        grad[:-1, :] = np_mod.maximum(grad[:-1, :], dv)
    if luma.shape[1] > 1:
        dh = np_mod.abs(luma[:, 1:] - luma[:, :-1])
        grad[:, 1:] = np_mod.maximum(grad[:, 1:], dh)
        grad[:, :-1] = np_mod.maximum(grad[:, :-1], dh)
    if luma.shape[0] > 2:
        dv2 = 0.65 * np_mod.abs(luma[2:, :] - luma[:-2, :])
        grad[1:-1, :] = np_mod.maximum(grad[1:-1, :], dv2)
    if luma.shape[1] > 2:
        dh2 = 0.65 * np_mod.abs(luma[:, 2:] - luma[:, :-2])
        grad[:, 1:-1] = np_mod.maximum(grad[:, 1:-1], dh2)
    return grad


def _compute_roi_contrast_and_edge(np_mod, frame, mask, xyxy, *, min_grad=_MIN_EDGE_GRADIENT):
    """Compute local border luminance contrast and contour-boundary gradient support on a padded ROI."""
    h, w = int(frame.shape[0]), int(frame.shape[1])
    x1 = max(0, int(math.floor(xyxy[0])))
    y1 = max(0, int(math.floor(xyxy[1])))
    x2 = min(w, int(math.ceil(xyxy[2])))
    y2 = min(h, int(math.ceil(xyxy[3])))
    bw, bh = x2 - x1, y2 - y1
    if bw <= 2 or bh <= 2:
        return 0.0, 0.0
    pad = max(4, min(14, int(round(0.12 * min(bw, bh)))))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(w, x2 + pad), min(h, y2 + pad)
    roi = frame[ry1:ry2, rx1:rx2].astype(np_mod.float32)
    luma = (0.114 * roi[:, :, 0] + 0.587 * roi[:, :, 1] + 0.299 * roi[:, :, 2]) if roi.ndim == 3 else roi
    roi_mask = mask[ry1:ry2, rx1:rx2] > 0

    inner_box = np_mod.zeros(roi_mask.shape, dtype=bool)
    inner_box[(y1 - ry1):(y2 - ry1), (x1 - rx1):(x2 - rx1)] = True
    inner_fg = roi_mask & inner_box
    outer_ring = (~roi_mask) & (~inner_box)
    if int(outer_ring.sum()) < 8:
        outer_ring = ~roi_mask
    if int(inner_fg.sum()) < 4 or int(outer_ring.sum()) < 4:
        return 0.0, 0.0
    border_contrast = float(luma[inner_fg].mean() - luma[outer_ring].mean())

    up = np_mod.zeros_like(inner_fg)
    dn = np_mod.zeros_like(inner_fg)
    lt = np_mod.zeros_like(inner_fg)
    rt = np_mod.zeros_like(inner_fg)
    up[1:, :] = inner_fg[:-1, :]
    dn[:-1, :] = inner_fg[1:, :]
    lt[:, 1:] = inner_fg[:, :-1]
    rt[:, :-1] = inner_fg[:, 1:]
    boundary = inner_fg & (~(up & dn & lt & rt))
    if ry1 == 0:
        boundary[0, :] = False
    if ry2 == h:
        boundary[-1, :] = False
    if rx1 == 0:
        boundary[:, 0] = False
    if rx2 == w:
        boundary[:, -1] = False
    edge_total = int(boundary.sum())
    if edge_total == 0:
        return border_contrast, 0.0
    grad = _compute_luma_gradient(np_mod, luma)
    edge_ratio = float((grad[boundary] >= float(min_grad)).sum()) / float(edge_total)
    return border_contrast, edge_ratio


def _extract_contour_paper_boxes(
    cv2_mod, np_mod, contours, frame, mask, cfg, *, raw_white_mask=None, exclusion_zones=(),
):
    h, w = int(frame.shape[0]), int(frame.shape[1])
    frame_area = float(max(1, h * w))
    min_area = cfg['paper_min_small_area_ratio'] * frame_area * 0.6
    exam_min_area = cfg['paper_min_exam_area_ratio'] * frame_area
    min_contrast = cfg['paper_min_border_contrast']
    min_edge_ratio = cfg['paper_min_edge_ratio']
    min_center_y = cfg['paper_min_center_y_ratio']
    candidates = []
    for cnt in contours:
        cnt_area = float(cv2_mod.contourArea(cnt))
        if cnt_area < min_area:
            continue
        x, y, bw, bh = cv2_mod.boundingRect(cnt)
        if bw <= 4 or bh <= 4:
            continue
        if (y + 0.5 * bh) / float(max(1, h)) < min_center_y:
            continue
        if y <= 2 and (bh > 0.35 * h or bw > 0.65 * w):
            continue
        aspect = max(bw / float(bh), bh / float(bw))
        if aspect > 4.5:
            continue
        (_, _), (rw, rh), _ = cv2_mod.minAreaRect(cnt)
        rect_area = float(rw * rh)
        if rect_area <= 0.0:
            continue
        rectangularity = cnt_area / rect_area
        min_rect = 0.55 if cnt_area >= exam_min_area else 0.65
        if rectangularity < min_rect:
            continue
        xyxy = [float(x), float(y), float(x + bw), float(y + bh)]
        if _is_cut_shirt_fragment(raw_white_mask, xyxy, exclusion_zones):
            continue
        if min_contrast > 0.0 or min_edge_ratio > 0.0:
            border_contrast, edge_ratio = _compute_roi_contrast_and_edge(np_mod, frame, mask, xyxy)
            if border_contrast < min_contrast or edge_ratio < min_edge_ratio:
                continue
        conf = min(0.95, 0.55 + 0.40 * min(1.0, rectangularity))
        candidates.append({'xyxy': xyxy, 'confidence': conf})
    return candidates


def _merge_yolo_and_heuristic_papers(yolo_papers, heuristic_papers):
    if not yolo_papers:
        return list(heuristic_papers)
    merged = list(yolo_papers)
    for item in heuristic_papers:
        if any(_box_iou(item['xyxy'], existing['xyxy']) >= 0.45 for existing in merged):
            continue
        merged.append(item)
    return merged


def detect_paper_sheets(frame, *, person_boxes=None, object_boxes=None, config=None, desk_roi=None, cv2_module=None):
    """Detect rectangular bright paper sheets on CPU with person/contrast/edge/occlusion hardening & YOLO merge."""
    if frame is None or not hasattr(frame, 'shape') or len(frame.shape) < 2:
        return []
    cfg = validate_paper_config(config)
    resolved_roi = parse_desk_roi(desk_roi)
    h, w = int(frame.shape[0]), int(frame.shape[1])
    yolo_papers = filter_paper_boxes_by_desk_roi(
        extract_yolo_paper_boxes(object_boxes, (h, w)), resolved_roi, (h, w),
    )

    cv2_mod = cv2_module
    if cv2_mod is None:
        import cv2 as cv2_mod
    required = ('cvtColor', 'inRange', 'morphologyEx', 'findContours', 'contourArea', 'boundingRect', 'minAreaRect')
    if not all(hasattr(cv2_mod, attr) for attr in required):
        return yolo_papers
    import numpy as np

    resolved_persons = (
        _normalize_person_boxes(person_boxes, (h, w))
        if person_boxes is not None
        else _normalize_person_boxes(object_boxes, (h, w))
    )
    exclusion_zones = _person_upper_zones(resolved_persons, cfg['paper_person_upper_exclude_ratio'])
    mask, raw_white = _build_paper_mask(cv2_mod, np, frame, exclusion_zones=exclusion_zones, return_raw=True)
    found = cv2_mod.findContours(mask, cv2_mod.RETR_EXTERNAL, cv2_mod.CHAIN_APPROX_SIMPLE)
    contours = found[0] if len(found) == 2 else found[1]
    raw_boxes = _extract_contour_paper_boxes(
        cv2_mod, np, contours, frame, mask, cfg,
        raw_white_mask=raw_white, exclusion_zones=exclusion_zones,
    )
    raw_boxes = filter_paper_boxes_by_desk_roi(raw_boxes, resolved_roi, (h, w))
    bridge_probe = _make_bridge_probe(np, frame, raw_white)
    heuristic_papers = classify_paper_candidates(
        raw_boxes, (h, w), config=cfg, person_boxes=resolved_persons,
        bridge_probe=bridge_probe, desk_roi=resolved_roi,
    )
    return _merge_yolo_and_heuristic_papers(yolo_papers, heuristic_papers)
