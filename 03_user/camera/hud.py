"""Pure HUD/box/pill/banner formatting and OpenCV overlay rendering for realtime camera view.

Importing this module performs no filesystem writes or heavy ML/OpenCV imports.
"""
from pathlib import Path
import sys

_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.runtime import NAMES, is_finite_number

DISCLAIMER_TEXT = 'AI chi dua dau hieu ho tro giam thi - khong ket luan gian lan'
CONTROLS_TEXT = 'Q/Esc: Thoat | Space: Tam dung | S: Chup HUD | C: Luu anh goc'
BACKUP_VIDEO_BADGE = 'NGUON: VIDEO DEMO DU PHONG'
LIVE_WEBCAM_BADGE = 'NGUON: WEBCAM TRUC TIEP'
OFFLINE_FRAMES_BADGE = 'NGUON: GIA LAP OFFLINE'

STATUS_RUNNING = 'DANG CHAY'
STATUS_PAUSED = 'TAM DUNG'
STATUS_STALE = 'DU DOAN QUA HAN'
STATUS_DISCONNECTED = 'MAT KET NOI CAMERA'

BEHAVIOR_VI_LABELS = {
    0: 'Quay sau',
    1: 'Tu the binh thuong',
    2: 'Quay trai',
    3: 'Trao giay',
    4: 'Quay phai',
}

_SOURCE_BADGES = {
    'backup_video': BACKUP_VIDEO_BADGE,
    'live_webcam': LIVE_WEBCAM_BADGE,
    'offline_frames': OFFLINE_FRAMES_BADGE,
}

# Distinct BGR colors per class for clear on-frame distinction (non-accusatory palette)
_CLASS_COLORS_BGR = {
    0: (0, 140, 255),   # backwardMove: orange
    1: (0, 200, 0),     # correctPosture: green
    2: (255, 200, 0),   # leftSideMove: cyan-blue
    3: (0, 80, 255),    # passingNotes: vivid red-orange
    4: (255, 160, 80),  # rightSideMove: sky blue
}

_ALERT_BADGE_COLORS_BGR = {
    'NORMAL': (32, 110, 42),
    'SUSPECT': (0, 175, 245),
    'CONFIRMED_ALERT': (20, 25, 215),
}

_OBJECT_COLORS_BGR = {
    'person': (235, 195, 50),
    'cell phone': (180, 40, 235),
    'remote': (140, 60, 240),
    'book': (60, 140, 245),
    'exam_paper': (210, 220, 80),
    'small_paper_suspect': (30, 120, 255),
}

_OBJECT_VI_LABELS = {
    'person': 'Nguoi',
    'cell phone': 'Dien thoai',
    'remote': 'Thiet bi cam tay',
    'book': 'Sach/Tai lieu',
    'exam_paper': 'Giay thi',
    'small_paper_suspect': 'Giay nho nghi van',
}


def _resolve_box_style(cls_name, cid, *, exact_match=True, alert_state=None, is_object=False, track_id=None):
    base_thick = 2 if exact_match else 1
    if alert_state is not None:
        if 'confirmed_tracks' in alert_state and track_id is not None:
            if (track_id, cls_name) in alert_state.get('confirmed_tracks', ()):
                return (20, 25, 215), (3 if exact_match else 2)
            if (track_id, cls_name) in alert_state.get('suspect_tracks', ()):
                return (0, 175, 245), base_thick
        else:
            if cls_name in alert_state.get('confirmed_classes', ()):
                return (20, 25, 215), (3 if exact_match else 2)
            if cls_name in alert_state.get('suspect_classes', ()):
                return (0, 175, 245), base_thick
    if is_object:
        return _OBJECT_COLORS_BGR.get(cls_name, (235, 195, 50)), base_thick
    return _CLASS_COLORS_BGR.get(cid, (0, 200, 0)), base_thick


def _format_alert_badge_text(alert_state):
    if not isinstance(alert_state, dict):
        return None, None
    level = str(alert_state.get('level', 'NORMAL'))
    tid = alert_state.get('primary_track_id')
    if level == 'CONFIRMED_ALERT':
        vi = alert_state.get('primary_label_vi') or 'Hanh vi'
        subject = f'#{tid} {vi}' if tid else vi
        total = int(alert_state.get('confirmed_events_total', 1))
        return level, f'CANH BAO XAC NHAN: {subject} (#{total})'
    if level == 'SUSPECT':
        vi = alert_state.get('primary_label_vi') or 'Hanh vi'
        subject = f'#{tid} {vi}' if tid else vi
        hits = int(alert_state.get('primary_hits', 1))
        target = int(alert_state.get('confirm_frames_target', 3))
        return level, f'THEO DOI: {subject} ({hits}/{target})'
    return 'NORMAL', 'BINH THUONG'


def _normalize_shape(shape):
    if not isinstance(shape, (tuple, list)) or len(shape) < 2:
        raise ValueError(f'Expected frame shape (h, w[, c]), got: {shape!r}')
    return (int(shape[0]), int(shape[1]))


def _class_label(names, cid):
    if isinstance(names, dict):
        return str(names.get(cid, names.get(str(cid), NAMES[cid])))
    if isinstance(names, (list, tuple)) and 0 <= cid < len(names):
        return str(names[cid])
    return NAMES[cid]


def _uses_default_names(names):
    if names is None:
        return True
    if isinstance(names, (list, tuple)):
        return tuple(names) == NAMES
    if isinstance(names, dict):
        return all(names.get(i, names.get(str(i))) == NAMES[i] for i in range(len(NAMES)))
    return False


def _class_vi_label(cid, names=None):
    if cid in BEHAVIOR_VI_LABELS:
        return BEHAVIOR_VI_LABELS[cid]
    return _class_label(NAMES if names is None else names, cid)


def _format_box_label(cid, confidence, label_names=None, *, use_vi_labels=True, track_id=None):
    if use_vi_labels and _uses_default_names(label_names):
        label = _class_vi_label(cid, label_names)
    else:
        label = _class_label(NAMES if label_names is None else label_names, cid)
    prefix = f'#{track_id} ' if track_id else ''
    return f'{prefix}{label} {confidence * 100.0:.0f}%'


def _pill_text_color_bgr(bg_bgr):
    b, g, r = int(bg_bgr[0]), int(bg_bgr[1]), int(bg_bgr[2])
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    return (15, 15, 20) if (g >= 130 or lum >= 140.0) else (255, 255, 255)


def _fit_text_to_width(cv2_mod, text, font, font_scale, thickness, max_width):
    text, limit = str(text), int(max_width)
    if limit <= 0 or not text:
        return ''
    if cv2_mod.getTextSize(text, font, font_scale, thickness)[0][0] <= limit:
        return text
    ellipsis = '...'
    use_ellipsis = cv2_mod.getTextSize(ellipsis, font, font_scale, thickness)[0][0] <= limit
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = (text[:mid].rstrip() + ellipsis) if use_ellipsis else text[:mid]
        if cv2_mod.getTextSize(candidate, font, font_scale, thickness)[0][0] <= limit:
            lo = mid
        else:
            hi = mid - 1
    if not use_ellipsis:
        return text[:lo]
    return (text[:lo].rstrip() + ellipsis) if lo > 0 else ellipsis


def _resolve_hud_bar_geometry(frame_h, frame_w, *, has_source_badge, source_mode=None):
    h, w = int(frame_h), int(frame_w)
    if h >= 140 and w >= 280:
        top_bar_h = 62 if has_source_badge else 44
        bottom_bar_h = 32 if source_mode == 'backup_video' else 38
        return {
            'compact_mode': False,
            'top_bar_h': top_bar_h,
            'bottom_bar_h': bottom_bar_h,
            'bottom_top': max(top_bar_h + 2, h - bottom_bar_h),
        }
    return {'compact_mode': True, 'top_bar_h': 0, 'bottom_bar_h': 0, 'bottom_top': h}


def _rects_overlap(rx1, ry1, rx2, ry2, placed_rects):
    return any(not (rx2 < ox1 or rx1 > ox2 or ry2 < oy1 or ry1 > oy2) for ox1, oy1, ox2, oy2 in placed_rects)


def _resolve_pill_y(px1, px2, text_y, th, baseline, pad_y, floor_y, ceil_y, min_pill_top, placed_rects):
    py1, py2 = text_y - th - pad_y, text_y + baseline + pad_y
    if not _rects_overlap(px1, py1, px2, py2, placed_rects):
        return text_y, py1, py2
    step = th + baseline + 2 * pad_y + 2
    cand_y = text_y + step
    while cand_y <= ceil_y:
        cpy1, cpy2 = cand_y - th - pad_y, cand_y + baseline + pad_y
        if not _rects_overlap(px1, cpy1, px2, cpy2, placed_rects):
            return cand_y, cpy1, cpy2
        cand_y += step
    cand_y = text_y - step
    while cand_y >= floor_y:
        cpy1, cpy2 = cand_y - th - pad_y, cand_y + baseline + pad_y
        if cpy1 >= min_pill_top and not _rects_overlap(px1, cpy1, px2, cpy2, placed_rects):
            return cand_y, cpy1, cpy2
        cand_y -= step
    return text_y, py1, py2


def _place_single_pill(
    cv2_mod, coords, raw_label, color, thickness, *,
    frame_w, frame_h, font, font_scale, limits, placed_rects, meta,
):
    x1, y1, x2, y2 = coords
    cx1, cy1 = max(0, min(frame_w - 1, int(x1))), max(0, min(frame_h - 1, int(y1)))
    cx2, cy2 = max(0, min(frame_w - 1, int(x2))), max(0, min(frame_h - 1, int(y2)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    pad_x, pad_y = 4, 3
    label_text = _fit_text_to_width(cv2_mod, raw_label, font, font_scale, 1, limits['max_label_w'])
    (tw, th), baseline = cv2_mod.getTextSize(label_text, font, font_scale, 1)
    pill_w = tw + 2 * pad_x
    px1 = max(2, min(cx1, max(2, frame_w - pill_w - 2)))
    px2 = min(frame_w - 1, px1 + pill_w)
    floor_y = max(limits['min_text_y'], limits['min_pill_top'] + th + pad_y)
    ceil_y = max(floor_y, limits['max_pill_y'] - baseline - pad_y)
    ideal_y = max(floor_y, min(ceil_y, cy1 - baseline - pad_y - 1))
    text_y, py1, py2 = _resolve_pill_y(
        px1, px2, ideal_y, th, baseline, pad_y, floor_y, ceil_y, limits['min_pill_top'], placed_rects,
    )
    placed_rects.append((px1, py1, px2, py2))
    return {
        'box': (cx1, cy1, cx2, cy2), 'thickness': thickness,
        'label_text': label_text, 'pill_rect': (px1, py1, px2, py2),
        'text_origin': (px1 + pad_x, text_y), 'font_scale': font_scale,
        'bg_color': color, 'text_color': _pill_text_color_bgr(color),
        **meta,
    }


def _compute_box_label_layout(
    cv2_mod, boxes, frame_w, frame_h, *,
    top_bar_h=0, bottom_top=None, label_names=None, use_vi_labels=True,
    alert_state=None, object_boxes=None, exact_match=True, behavior_track_ids=None,
):
    """Compute non-overlapping, top-HUD-safe, width-clamped label pill placements."""
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    font_scale = 0.44 if frame_w >= 320 else 0.36
    effective_bottom = frame_h if bottom_top is None else min(frame_h, int(bottom_top))
    min_pill_top = (int(top_bar_h) + 2) if int(top_bar_h) > 0 else 1
    min_text_y = (int(top_bar_h) + 14) if int(top_bar_h) > 0 else 14
    limits = {
        'min_pill_top': min_pill_top, 'min_text_y': min_text_y,
        'max_pill_y': max(min_text_y + 4, effective_bottom - 2),
        'max_label_w': max(24, int(frame_w) - 12),
    }
    tids = behavior_track_ids if isinstance(behavior_track_ids, (list, tuple)) else ()
    placed_rects, placements = [], []
    for idx, (coords, cid, confidence) in enumerate(boxes or ()):
        tid = tids[idx] if idx < len(tids) else None
        cls_name = _class_label(NAMES if label_names is None else label_names, cid)
        raw_label = _format_box_label(cid, confidence, label_names, use_vi_labels=use_vi_labels, track_id=tid)
        color, thick = _resolve_box_style(cls_name, cid, exact_match=exact_match, alert_state=alert_state, track_id=tid)
        item = _place_single_pill(
            cv2_mod, coords, raw_label, color, thick,
            frame_w=frame_w, frame_h=frame_h, font=font, font_scale=font_scale,
            limits=limits, placed_rects=placed_rects, meta={'cid': cid, 'confidence': confidence, 'track_id': tid},
        )
        if item is not None:
            placements.append(item)
    for obj in object_boxes or ():
        cls_name = str(obj.get('class_name', 'object'))
        conf = float(obj.get('confidence', 0.0))
        tid = obj.get('track_id')
        vi_name = _OBJECT_VI_LABELS.get(cls_name, cls_name)
        prefix = f'#{tid} ' if tid else ''
        color, thick = _resolve_box_style(
            cls_name, -1, exact_match=exact_match, alert_state=alert_state, is_object=True, track_id=tid,
        )
        item = _place_single_pill(
            cv2_mod, obj['xyxy'], f'{prefix}{vi_name} {conf * 100.0:.0f}%', color, thick,
            frame_w=frame_w, frame_h=frame_h, font=font, font_scale=font_scale,
            limits=limits, placed_rects=placed_rects,
            meta={'cid': obj.get('class_id'), 'confidence': conf, 'is_object': True, 'track_id': tid},
        )
        if item is not None:
            placements.append(item)
    return placements


def _source_badge_for_mode(source_mode):
    return _SOURCE_BADGES.get(source_mode)


def _resolve_status_label(match_result, *, paused=False, disconnected=False):
    if disconnected:
        return STATUS_DISCONNECTED
    if paused:
        return STATUS_PAUSED
    if match_result.get('matched') or match_result.get('reason') == 'no_prediction':
        return STATUS_RUNNING
    return STATUS_STALE


def _resolve_ai_timing(match_result, ai_fps=None, ai_ms=None):
    latency_ms = ai_ms if ai_ms is not None else match_result.get('elapsed_ms')
    if latency_ms is not None:
        latency_ms = float(latency_ms) if is_finite_number(latency_ms) and float(latency_ms) >= 0 else None
    if ai_fps is not None and is_finite_number(ai_fps) and float(ai_fps) >= 0:
        resolved_fps = float(ai_fps)
    elif latency_ms is not None and latency_ms > 0:
        resolved_fps = 1000.0 / latency_ms
    else:
        resolved_fps = 0.0
    return resolved_fps, latency_ms


def _build_hud_line(
    match_result, fps=0.0, max_frame_lag=None, *,
    ai_fps=None, ai_ms=None, paused=False, disconnected=False, source_mode=None, compact=False,
):
    mode_tag = (
        'exact-only' if max_frame_lag == 0
        else (f'lag<={max_frame_lag}' if max_frame_lag is not None else 'age-bounded')
    )
    status_label = _resolve_status_label(match_result, paused=paused, disconnected=disconnected)
    resolved_ai_fps, latency_ms = _resolve_ai_timing(match_result, ai_fps=ai_fps, ai_ms=ai_ms)
    latency_text = f'{latency_ms:.1f}ms' if latency_ms is not None else 'n/a'
    cam_seg = f'Cam {float(fps):.1f}' if compact else f'preview {float(fps):.1f} FPS'
    prefix = f'{status_label} | CPU | {mode_tag} | {cam_seg} | AI {resolved_ai_fps:.1f} FPS ({latency_text})'
    if not compact:
        badge = _source_badge_for_mode(source_mode)
        if badge is not None:
            prefix = f'{badge} | {prefix}'
    hidden_word = 'hidden' if compact else 'boxes hidden'
    if disconnected:
        return f'{prefix} | {hidden_word} (camera_disconnected)'
    if match_result['matched']:
        sync_tag = 'EXACT (lag=0)' if match_result['exact_match'] else f"LAG {match_result['frame_lag']}f"
        age_seg = f"{match_result['age_seconds']:.2f}s" if compact else f"AI age {match_result['age_seconds']:.2f}s"
        return f'{prefix} | {age_seg} | {sync_tag}'
    if match_result['reason'] == 'no_prediction':
        return f'{prefix} | waiting AI'
    lag = match_result.get('frame_lag')
    lag_text = f'lag={lag}f' if lag is not None else 'lag=n/a'
    return f"{prefix} | {hidden_word} ({match_result['reason']}, {lag_text})"


def format_hud_text(
    match_result, fps=0.0, max_frame_lag=None, *,
    ai_fps=None, ai_ms=None, paused=False, disconnected=False, source_mode=None,
):
    return _build_hud_line(
        match_result, fps=fps, max_frame_lag=max_frame_lag, ai_fps=ai_fps, ai_ms=ai_ms,
        paused=paused, disconnected=disconnected, source_mode=source_mode, compact=False,
    )


def _format_compact_hud_text(
    match_result, fps=0.0, max_frame_lag=None, *, ai_fps=None, ai_ms=None, paused=False, disconnected=False,
):
    return _build_hud_line(
        match_result, fps=fps, max_frame_lag=max_frame_lag, ai_fps=ai_fps, ai_ms=ai_ms,
        paused=paused, disconnected=disconnected, compact=True,
    )


def _summarize_behaviors(match_result, label_names, disconnected, behavior_track_ids=None):
    behavior_counts = {name: 0 for name in NAMES}
    behaviors, behaviors_vi = [], []
    tids = behavior_track_ids if isinstance(behavior_track_ids, (list, tuple)) else ()
    if match_result.get('matched') and not disconnected:
        for idx, (_, cid, confidence) in enumerate(match_result.get('boxes', [])):
            cls_name = _class_label(label_names, cid)
            vi_name = _class_vi_label(cid, label_names)
            tid = tids[idx] if idx < len(tids) else None
            prefix = f'#{tid} ' if tid else ''
            if cls_name in behavior_counts:
                behavior_counts[cls_name] += 1
            behaviors.append(f'{prefix}{cls_name} ({confidence * 100.0:.1f}%)')
            behaviors_vi.append(f'{prefix}{vi_name} ({confidence * 100.0:.0f}%)')
    if disconnected:
        summary = 'Hanh vi: Mat tin hieu camera - tam an khung nhan dien'
    elif behaviors_vi:
        summary = 'Hanh vi: ' + ', '.join(behaviors_vi[:4])
        if len(behaviors_vi) > 4:
            summary += f' (+{len(behaviors_vi) - 4})'
    elif match_result.get('reason') == 'no_prediction':
        summary = 'Hanh vi: Dang cho du doan AI dau tien'
    elif not match_result.get('matched'):
        summary = f"Hanh vi: An khung ({match_result.get('reason')})"
    else:
        summary = 'Hanh vi: Khong co khung vuot nguong tin cay'
    return behavior_counts, behaviors, behaviors_vi, summary


def _format_mm_red_text(mm_red_status):
    if not isinstance(mm_red_status, dict) or not mm_red_status.get('enabled'):
        return None
    tid = mm_red_status.get('top_track_id')
    vi = mm_red_status.get('top_label_vi')
    subject = f'#{tid} {vi}' if (tid and vi) else (vi or (f'#{tid}' if tid else ''))
    if mm_red_status.get('active_alert'):
        badge = mm_red_status.get('alert_badge_text') or 'CHU KY LIEC (MM-RED)'
        return f'{badge}: {subject}' if subject else str(badge)
    pct = int(mm_red_status.get('top_progress_pct', 0))
    if subject and pct > 0:
        return f'E-PROC (MM-RED): {subject} [{pct}%]'
    return f'E-PROC (MM-RED): Theo doi [{pct}%]'


def _format_cpu_gov_text(cpu_gov_state, *, proactive_active=False):
    parts = []
    if isinstance(cpu_gov_state, dict):
        mode = str(cpu_gov_state.get('mode', 'normal'))
        tag = {'normal': 'OK', 'shed_proactive': 'SHED', 'throttled': 'THROT'}.get(mode, mode.upper())
        ema = float(cpu_gov_state.get('ema_ai_ms', 0.0))
        parts.append(f'CPU-GOV:{tag} {ema:.0f}ms')
        if proactive_active:
            p_tag = 'ON' if cpu_gov_state.get('allow_proactive_crop', True) else 'SHED'
            parts.append(f'PROACTIVE:{p_tag}')
    elif proactive_active:
        parts.append('PROACTIVE:ON')
    return ' | '.join(parts) if parts else None


def format_status_panel(
    match_result, *, names=None, fps=0.0, max_frame_lag=None,
    ai_fps=None, ai_ms=None, paused=False, disconnected=False, source_mode=None, snapshot_notice=None,
    alert_state=None, object_boxes=None, behavior_track_ids=None, model_warning=None,
    mm_red_status=None, cpu_gov_state=None, proactive_active=False,
):
    """Build structured, non-accusatory HUD lines for display and deterministic testing."""
    label_names = NAMES if names is None else names
    status_label = _resolve_status_label(match_result, paused=paused, disconnected=disconnected)
    source_badge = _source_badge_for_mode(source_mode)
    resolved_ai_fps, latency_ms = _resolve_ai_timing(match_result, ai_fps=ai_fps, ai_ms=ai_ms)
    common = dict(
        fps=fps, max_frame_lag=max_frame_lag, ai_fps=resolved_ai_fps,
        ai_ms=latency_ms, paused=paused, disconnected=disconnected,
    )
    hud_line = format_hud_text(match_result, source_mode=source_mode, **common)
    hud_compact = _format_compact_hud_text(match_result, **common)
    resolved_tids = match_result.get('behavior_track_ids') if behavior_track_ids is None else behavior_track_ids
    behavior_counts, behaviors, behaviors_vi, behavior_summary = _summarize_behaviors(
        match_result, label_names, disconnected, behavior_track_ids=resolved_tids,
    )
    alert_level, alert_badge = _format_alert_badge_text(alert_state)
    obj_vi = [
        f"{'#' + str(o['track_id']) + ' ' if o.get('track_id') else ''}"
        f"{_OBJECT_VI_LABELS.get(str(o.get('class_name', '')), o.get('class_name', ''))} "
        f"({float(o.get('confidence', 0.0)) * 100.0:.0f}%)"
        for o in (object_boxes or ())
    ] if not disconnected else []
    if obj_vi:
        behavior_summary = f"{behavior_summary} | Vat the: {', '.join(obj_vi[:3])}"
    warn_text = str(model_warning).strip() if model_warning else None
    mm_red_line = _format_mm_red_text(mm_red_status)
    cpu_gov_badge = _format_cpu_gov_text(cpu_gov_state, proactive_active=proactive_active)
    lines = [line for line in (source_badge, warn_text, alert_badge, hud_compact, behavior_summary, mm_red_line, cpu_gov_badge) if line]
    if snapshot_notice:
        lines.append(str(snapshot_notice))
    lines.extend((CONTROLS_TEXT, DISCLAIMER_TEXT))
    return {
        'status': status_label, 'source_mode': source_mode, 'source_badge': source_badge,
        'alert_level': alert_level, 'alert_badge': alert_badge, 'model_warning': warn_text,
        'mm_red_line': mm_red_line, 'cpu_gov_badge': cpu_gov_badge,
        'hud_line': hud_line, 'hud_compact': hud_compact, 'behaviors': behaviors,
        'behaviors_vi': behaviors_vi, 'behavior_counts': behavior_counts,
        'object_detections_vi': obj_vi,
        'behavior_summary': behavior_summary, 'controls_line': CONTROLS_TEXT,
        'disclaimer_line': DISCLAIMER_TEXT, 'snapshot_notice': snapshot_notice,
        'preview_fps': float(fps), 'ai_fps': resolved_ai_fps, 'ai_ms': latency_ms, 'lines': lines,
    }


def render_disconnect_banner(
    frame_or_shape, *, disconnect_events=1, timeout_seconds=5.0,
    source_mode='live_webcam', last_error=None, backup_video_hint=None,
):
    """Render a non-freezing camera disconnect warning screen without mutating input."""
    import cv2
    import numpy as np

    h, w = (
        (int(frame_or_shape.shape[0]), int(frame_or_shape.shape[1]))
        if hasattr(frame_or_shape, 'shape')
        else _normalize_shape(frame_or_shape)
    )
    canvas = np.full((max(h, 1), max(w, 1), 3), (24, 24, 34), dtype=np.uint8)
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    banner_h = min(max(24, h // 5), 68)
    cv2.rectangle(canvas, (0, 0), (w - 1, banner_h), (0, 0, 170), -1)
    cv2.rectangle(canvas, (2, 2), (max(2, w - 3), max(2, h - 3)), (0, 140, 255), 2)

    scale, small_scale = (0.7, 0.5) if w >= 480 else (0.42, 0.35)
    badge = _source_badge_for_mode(source_mode) or LIVE_WEBCAM_BADGE
    cv2.putText(
        canvas, STATUS_DISCONNECTED, (12, min(max(18, banner_h - 16), max(18, h - 8))),
        cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2 if w >= 480 else 1,
    )
    if h >= 90:
        details = [
            f'{badge} | Su kien mat ket noi: {int(disconnect_events)}',
            f'Khong co khung hinh moi sau {float(timeout_seconds):.1f}s.',
            'Kiem tra cap USB / quyen Camera Windows hoac dung video du phong (--video).',
        ]
        if last_error:
            details.append(f'Chi tiet: {str(last_error)[:72]}')
        if backup_video_hint:
            details.append(f'Video du phong: {str(backup_video_hint)[:72]}')
        y = banner_h + 28
        for line in details:
            if y > h - 42:
                break
            cv2.putText(canvas, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, small_scale, (220, 230, 255), 1)
            y += 24 if h >= 240 else 16
    if h >= 50:
        footer_top = max(banner_h + 2, h - 44)
        cv2.rectangle(canvas, (0, footer_top), (w - 1, h - 1), (18, 18, 26), -1)
        cv2.putText(canvas, CONTROLS_TEXT, (10, max(12, h - 24)), cv2.FONT_HERSHEY_SIMPLEX, small_scale, (255, 255, 255), 1)
        cv2.putText(canvas, DISCLAIMER_TEXT, (10, max(22, h - 7)), cv2.FONT_HERSHEY_SIMPLEX, small_scale, (0, 230, 255), 1)
    return canvas


def _blend_hud_roi(cv2_mod, canvas, y1, y2, alpha):
    if y2 <= y1:
        return
    roi = canvas[y1:y2]
    overlay = roi.copy()
    cv2_mod.rectangle(overlay, (0, 0), (canvas.shape[1] - 1, roi.shape[0] - 1), (16, 16, 22), -1)
    cv2_mod.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _draw_alert_badge_pill(cv2_mod, canvas, panel, geom, *, w, left_pill_right):
    alert_badge = panel.get('alert_badge')
    if not alert_badge:
        return
    x2 = w - 6
    avail_w = x2 - (left_pill_right + 8)
    if avail_w < 20:
        return
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    text = _fit_text_to_width(cv2_mod, alert_badge, font, 0.42, 1, max(8, avail_w - 12))
    if not text:
        return
    text_w = cv2_mod.getTextSize(text, font, 0.42, 1)[0][0]
    pill_w = min(avail_w, text_w + 12)
    x1 = max(left_pill_right + 8, x2 - pill_w)
    if x1 >= x2 - 8:
        return
    bg = _ALERT_BADGE_COLORS_BGR.get(panel.get('alert_level'), (32, 110, 42))
    fg = _pill_text_color_bgr(bg)
    cv2_mod.rectangle(canvas, (x1, 4), (x2, 22), bg, -1)
    cv2_mod.putText(canvas, text, (x1 + 6, 17), font, 0.42, fg, 1)
    if panel.get('alert_level') == 'CONFIRMED_ALERT' and geom['bottom_top'] > geom['top_bar_h'] + 4:
        cv2_mod.rectangle(canvas, (1, geom['top_bar_h'] + 1), (w - 2, geom['bottom_top'] - 1), (20, 25, 215), 2)


def _draw_model_warning_pill(cv2_mod, canvas, warning_text, *, w, left_pill_right, has_alert_badge):
    if not warning_text:
        return left_pill_right
    x1 = left_pill_right + 6
    reserve_right = 186 if has_alert_badge else 6
    avail_w = (w - reserve_right) - x1
    if avail_w < 54:
        return left_pill_right
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    text = _fit_text_to_width(cv2_mod, warning_text, font, 0.38, 1, max(8, avail_w - 10))
    if not text:
        return left_pill_right
    text_w = cv2_mod.getTextSize(text, font, 0.38, 1)[0][0]
    x2 = min(w - reserve_right, x1 + text_w + 10)
    if x2 <= x1 + 8:
        return left_pill_right
    bg = (0, 145, 225)
    cv2_mod.rectangle(canvas, (x1, 4), (x2, 22), bg, -1)
    cv2_mod.putText(canvas, text, (x1 + 5, 17), font, 0.38, _pill_text_color_bgr(bg), 1)
    return x2


def _draw_full_hud(cv2_mod, canvas, panel, geom, *, source_mode, snapshot_notice):
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    top_bar_h, bottom_top = geom['top_bar_h'], geom['bottom_top']
    max_line_w = max(40, w - 16)

    _blend_hud_roi(cv2_mod, canvas, 0, min(top_bar_h + 1, h), 0.90 if source_mode == 'backup_video' else 0.82)
    _blend_hud_roi(cv2_mod, canvas, bottom_top, h, 0.92 if source_mode == 'backup_video' else 0.78)

    has_top_badge = bool(panel['source_badge'] or panel.get('alert_badge') or panel.get('model_warning'))
    y = 37 if has_top_badge else 17
    left_pill_right = 6
    if panel['source_badge']:
        badge_text = _fit_text_to_width(cv2_mod, panel['source_badge'], font, 0.42, 1, max(40, w - 24))
        badge_w = cv2_mod.getTextSize(badge_text, font, 0.42, 1)[0][0]
        badge_bg = (0, 95, 210) if source_mode == 'backup_video' else (30, 110, 40)
        left_pill_right = min(w - 6, 18 + badge_w)
        cv2_mod.rectangle(canvas, (6, 4), (left_pill_right, 22), badge_bg, -1)
        cv2_mod.putText(canvas, badge_text, (12, 17), font, 0.42, (255, 255, 255), 1)
    left_pill_right = _draw_model_warning_pill(
        cv2_mod, canvas, panel.get('model_warning'), w=w,
        left_pill_right=left_pill_right, has_alert_badge=bool(panel.get('alert_badge')),
    )
    _draw_alert_badge_pill(cv2_mod, canvas, panel, geom, w=w, left_pill_right=left_pill_right)

    status_colors = {STATUS_PAUSED: (0, 215, 255), STATUS_STALE: (80, 160, 255)}
    status_color = status_colors.get(panel['status'], (0, 255, 255))
    cv2_mod.putText(canvas, _fit_text_to_width(cv2_mod, panel['hud_compact'], font, 0.40, 1, max_line_w), (8, y), font, 0.40, status_color, 1)
    cv2_mod.putText(canvas, _fit_text_to_width(cv2_mod, panel['behavior_summary'], font, 0.40, 1, max_line_w), (8, y + 18), font, 0.40, (235, 235, 235), 1)

    if snapshot_notice:
        notice_text = _fit_text_to_width(cv2_mod, str(snapshot_notice), font, 0.42, 1, max_line_w)
        (nw, nh), nbase = cv2_mod.getTextSize(notice_text, font, 0.42, 1)
        ny = max(top_bar_h + nh + 6, bottom_top - 6)
        cv2_mod.rectangle(canvas, (6, max(top_bar_h + 1, ny - nh - 3)), (min(w - 6, 12 + nw), min(bottom_top - 1, ny + nbase + 2)), (18, 42, 24), -1)
        cv2_mod.putText(canvas, notice_text, (8, ny), font, 0.42, (100, 255, 140), 1)

    foot_scale, ctrl_y, disc_y = (0.40, h - 19, h - 5) if source_mode == 'backup_video' else (0.42, h - 22, h - 7)
    cv2_mod.putText(canvas, _fit_text_to_width(cv2_mod, panel['controls_line'], font, foot_scale, 1, max_line_w), (8, ctrl_y), font, foot_scale, (245, 245, 245), 1)
    cv2_mod.putText(canvas, _fit_text_to_width(cv2_mod, panel['disclaimer_line'], font, foot_scale, 1, max_line_w), (8, disc_y), font, foot_scale, (0, 235, 255), 1)


def _draw_compact_hud(cv2_mod, canvas, panel):
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    font, small_w = cv2_mod.FONT_HERSHEY_SIMPLEX, max(20, w - 8)
    cv2_mod.putText(canvas, _fit_text_to_width(cv2_mod, panel['hud_compact'], font, 0.38, 1, small_w), (4, min(18, max(12, h - 20))), font, 0.38, (0, 255, 255), 1)
    if h >= 36:
        cv2_mod.putText(canvas, _fit_text_to_width(cv2_mod, panel['disclaimer_line'], font, 0.34, 1, small_w), (4, min(36, max(22, h - 4))), font, 0.34, (255, 255, 255), 1)


def _draw_wave6_hud_strip(cv2_mod, canvas, panel, geom, *, mm_red_status, cpu_gov_state):
    mm_line = panel.get('mm_red_line')
    gov_line = panel.get('cpu_gov_badge')
    if not mm_line and not gov_line:
        return
    w = int(canvas.shape[1])
    y2 = geom['bottom_top'] - 2
    y1 = y2 - 20
    if y1 <= geom['top_bar_h'] + 4:
        return
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    left_right = 6
    if mm_line:
        active_alert = bool(isinstance(mm_red_status, dict) and mm_red_status.get('active_alert'))
        pct = int(mm_red_status.get('top_progress_pct', 0)) if isinstance(mm_red_status, dict) else 0
        ratio = max(0.0, min(1.0, float(pct) / 100.0))
        max_pill_w = max(80, int(w * 0.62) if gov_line else (w - 12))
        text = _fit_text_to_width(cv2_mod, mm_line, font, 0.38, 1, max(24, max_pill_w - 14))
        text_w = cv2_mod.getTextSize(text, font, 0.38, 1)[0][0]
        pill_w = min(max_pill_w, max(120, text_w + 14))
        px1, px2 = 6, min(w - 6, 6 + pill_w)
        bg = (20, 35, 200) if active_alert else (26, 30, 38)
        fill_bgr = (20, 45, 225) if active_alert else ((0, 185, 245) if pct >= 50 else (45, 165, 65))
        cv2_mod.rectangle(canvas, (px1, y1), (px2, y2), bg, -1)
        if not active_alert and ratio > 0.0:
            bar_w = max(2, int(round((px2 - px1) * ratio)))
            cv2_mod.rectangle(canvas, (px1, y2 - 3), (min(px2, px1 + bar_w), y2), fill_bgr, -1)
        cv2_mod.rectangle(canvas, (px1, y1), (px2, y2), fill_bgr, 1)
        fg = (255, 255, 255) if active_alert else ((0, 225, 255) if pct >= 50 else (235, 245, 235))
        cv2_mod.putText(canvas, text, (px1 + 6, y2 - 6), font, 0.38, fg, 1)
        left_right = px2 + 6
    if gov_line:
        avail_w = (w - 6) - left_right
        if avail_w < 48:
            return
        text = _fit_text_to_width(cv2_mod, gov_line, font, 0.36, 1, max(16, avail_w - 10))
        if not text:
            return
        text_w = cv2_mod.getTextSize(text, font, 0.36, 1)[0][0]
        gx2 = w - 6
        gx1 = max(left_right, gx2 - (text_w + 10))
        mode = str(cpu_gov_state.get('mode', 'normal')) if isinstance(cpu_gov_state, dict) else 'normal'
        gov_bg = (30, 95, 45) if mode == 'normal' else ((0, 130, 210) if mode == 'shed_proactive' else (25, 45, 185))
        cv2_mod.rectangle(canvas, (gx1, y1), (gx2, y2), gov_bg, -1)
        cv2_mod.putText(canvas, text, (gx1 + 5, y2 - 6), font, 0.36, _pill_text_color_bgr(gov_bg), 1)


def draw_frame_overlay(
    frame, match_result, names=None, fps=0.0, max_frame_lag=None, *,
    ai_fps=None, ai_ms=None, paused=False, disconnected=False, source_mode=None, snapshot_notice=None,
    alert_state=None, object_boxes=None, behavior_track_ids=None, model_warning=None,
    mm_red_status=None, cpu_gov_state=None, proactive_active=False,
):
    """Draw matched boxes, source badge, status HUD, controls and disclaimer without mutating input."""
    import cv2

    if disconnected:
        return render_disconnect_banner(frame, disconnect_events=1, source_mode=source_mode or 'live_webcam')

    canvas = frame.copy()
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    label_names = NAMES if names is None else names
    resolved_objects = match_result.get('object_boxes') if object_boxes is None else object_boxes
    resolved_tids = match_result.get('behavior_track_ids') if behavior_track_ids is None else behavior_track_ids
    panel = format_status_panel(
        match_result, names=label_names, fps=fps, max_frame_lag=max_frame_lag,
        ai_fps=ai_fps, ai_ms=ai_ms, paused=paused, disconnected=disconnected,
        source_mode=source_mode, snapshot_notice=snapshot_notice,
        alert_state=alert_state, object_boxes=resolved_objects,
        behavior_track_ids=resolved_tids, model_warning=model_warning,
        mm_red_status=mm_red_status, cpu_gov_state=cpu_gov_state, proactive_active=proactive_active,
    )
    geom = _resolve_hud_bar_geometry(
        h, w,
        has_source_badge=bool(panel['source_badge'] or panel.get('alert_badge') or panel.get('model_warning')),
        source_mode=source_mode,
    )
    has_wave6_strip = (not geom['compact_mode']) and bool(panel.get('mm_red_line') or panel.get('cpu_gov_badge'))
    layout_bottom = (geom['bottom_top'] - 24) if has_wave6_strip else geom['bottom_top']

    placements = []
    beh_boxes = match_result['boxes'] if match_result['matched'] else []
    if beh_boxes or resolved_objects:
        placements = _compute_box_label_layout(
            cv2, beh_boxes, w, h,
            top_bar_h=geom['top_bar_h'], bottom_top=layout_bottom,
            label_names=label_names, use_vi_labels=True,
            alert_state=alert_state, object_boxes=resolved_objects,
            exact_match=bool(match_result.get('exact_match', True)),
            behavior_track_ids=resolved_tids,
        )
        for item in placements:
            cx1, cy1, cx2, cy2 = item['box']
            cv2.rectangle(canvas, (cx1, cy1), (cx2, cy2), item['bg_color'], item['thickness'])

    if geom['compact_mode']:
        _draw_compact_hud(cv2, canvas, panel)
    else:
        _draw_full_hud(cv2, canvas, panel, geom, source_mode=source_mode, snapshot_notice=snapshot_notice)
        if has_wave6_strip:
            _draw_wave6_hud_strip(
                cv2, canvas, panel, geom, mm_red_status=mm_red_status, cpu_gov_state=cpu_gov_state,
            )

    font = cv2.FONT_HERSHEY_SIMPLEX
    for item in placements:
        px1, py1, px2, py2 = item['pill_rect']
        cv2.rectangle(canvas, (px1, py1), (px2, py2), item['bg_color'], -1)
        cv2.putText(canvas, item['label_text'], item['text_origin'], font, item['font_scale'], item['text_color'], 1)
    return canvas
