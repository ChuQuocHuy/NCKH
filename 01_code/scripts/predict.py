"""Propose labels for one local image/video. No export into training datasets."""
import argparse
from importlib import import_module
import json
import sys

from core.runtime import (
    NAMES,
    OBJECT_DEVICE_PROFILES,
    USER_DIR,
    inference_options,
    new_run,
    offline,
    on_e,
    parse_desk_roi,
    require_imgsz,
    require_number,
    run_cli,
    sha256,
    write_json,
)
from core.dataset import EXTS
from core.models import load_model, load_object_detector, resolve_object_class_ids

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}


def _resolve_aux_predict_config(
    *, full_11_labels=False, device_profile=None, object_imgsz=None,
    object_conf=None, paper_detector=None, desk_roi=None,
):
    if type(full_11_labels) is not bool:
        raise ValueError('full_11_labels must be a boolean')
    if device_profile is not None and device_profile not in OBJECT_DEVICE_PROFILES:
        valid = ', '.join(OBJECT_DEVICE_PROFILES)
        raise ValueError(f'device_profile must be one of: {valid}')
    resolved_imgsz = None if object_imgsz is None else require_imgsz(object_imgsz, 'object_imgsz')
    resolved_conf = (
        None if object_conf is None else float(require_number(
            object_conf, 'object_conf', min_val=0.0, max_val=1.0,
            min_inclusive=False, max_inclusive=False,
            message='object_conf must be a finite number in (0, 1)',
        ))
    )
    if paper_detector not in (None, 'on', 'off'):
        raise ValueError('paper_detector must be on or off')
    resolved_roi = parse_desk_roi(desk_roi)
    use_objects = full_11_labels or any(x is not None for x in (device_profile, object_imgsz, object_conf))
    use_paper = (paper_detector == 'on') or (full_11_labels and paper_detector != 'off')
    return {
        'enabled': use_objects or use_paper,
        'full_11_labels': full_11_labels,
        'use_objects': use_objects,
        'use_paper': use_paper,
        'device_profile': device_profile or 'exam_items',
        'object_imgsz': resolved_imgsz if resolved_imgsz is not None else 640,
        'object_conf': resolved_conf if resolved_conf is not None else 0.25,
        'desk_roi': resolved_roi,
    }


def _import_user_camera_helpers():
    user_path = str(USER_DIR)
    if user_path not in sys.path:
        sys.path.insert(0, user_path)
    return import_module('camera.paper_monitor'), import_module('camera.hud')


def _extract_behavior_detections(result, *, with_detector_tag=False):
    detections, render_boxes = [], []
    for box in result.boxes if result.boxes is not None else []:
        cid = int(box.cls.item())
        if cid not in range(len(NAMES)):
            raise ValueError('Prediction class outside registered mapping')
        xyxy = list(map(float, box.xyxy[0].tolist()))
        conf = float(box.conf.item())
        item = {'class_id': cid, 'class_name': NAMES[cid], 'confidence': conf, 'xyxy': xyxy}
        if with_detector_tag:
            item['detector'] = 'behavior'
        detections.append(item)
        render_boxes.append((xyxy, cid, conf))
    return detections, render_boxes


def _extract_frame_aux_detections(frame, obj_model, obj_class_map, aux_cfg, iou, paper_mod):
    aux_rows, render_objs = [], []
    yolo_objs = []
    if obj_model is not None and frame is not None:
        obj_res = obj_model.predict(
            source=frame, imgsz=aux_cfg['object_imgsz'], conf=aux_cfg['object_conf'],
            iou=iou, classes=sorted(obj_class_map), device='cpu', verbose=False,
        )[0]
        for box in getattr(obj_res, 'boxes', None) or ():
            cid = int(box.cls.item())
            if cid in obj_class_map:
                entry = {
                    'class_id': cid, 'class_name': obj_class_map[cid],
                    'confidence': float(box.conf.item()),
                    'xyxy': list(map(float, box.xyxy[0].tolist())),
                }
                yolo_objs.append(entry)
                aux_rows.append({**entry, 'detector': 'object'})
                render_objs.append(entry)
    if aux_cfg['use_paper'] and frame is not None:
        persons = [item for item in yolo_objs if item['class_name'] == 'person']
        papers = paper_mod.detect_paper_sheets(
            frame, person_boxes=persons, object_boxes=yolo_objs, desk_roi=aux_cfg['desk_roi'],
        )
        for item in papers:
            entry = {
                'class_id': item['class_id'], 'class_name': item['class_name'],
                'confidence': float(item['confidence']), 'xyxy': list(map(float, item['xyxy'])),
            }
            aux_rows.append({**entry, 'detector': 'paper'})
            render_objs.append(entry)
    return aux_rows, render_objs


def _render_11_label_frame(cv2_mod, hud_mod, frame, beh_boxes, aux_boxes):
    canvas = frame.copy()
    h, w = int(canvas.shape[0]), int(canvas.shape[1])
    placements = hud_mod._compute_box_label_layout(
        cv2_mod, beh_boxes, w, h,
        top_bar_h=0, bottom_top=h, use_vi_labels=True, object_boxes=aux_boxes,
    )
    font = cv2_mod.FONT_HERSHEY_SIMPLEX
    for item in placements:
        cx1, cy1, cx2, cy2 = item['box']
        cv2_mod.rectangle(canvas, (cx1, cy1), (cx2, cy2), item['bg_color'], item['thickness'])
    for item in placements:
        px1, py1, px2, py2 = item['pill_rect']
        cv2_mod.rectangle(canvas, (px1, py1), (px2, py2), item['bg_color'], -1)
        cv2_mod.putText(canvas, item['label_text'], item['text_origin'], font, item['font_scale'], item['text_color'], 1)
    return canvas


def _open_rendered_video_writer(cv2_mod, source, media_dir, frame_shape):
    fps = 15.0
    cap = cv2_mod.VideoCapture(str(source))
    try:
        raw_fps = cap.get(cv2_mod.CAP_PROP_FPS) if cap.isOpened() else 0.0
        if raw_fps and raw_fps > 0:
            fps = float(raw_fps)
    finally:
        cap.release()
    out_path = media_dir / f'{source.stem}.avi'
    writer = cv2_mod.VideoWriter(str(out_path), cv2_mod.VideoWriter_fourcc(*'MJPG'), fps, (frame_shape[1], frame_shape[0]))
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f'Unable to open rendered video writer: {out_path}')
    return writer, out_path


def _run_aux_predict_stream(source, model, options, run, proposals, aux_cfg):
    paper_mod, hud_mod = _import_user_camera_helpers()
    cv2_mod = import_module('cv2')
    obj_model, obj_path, obj_map = None, None, {}
    if aux_cfg['use_objects']:
        allowed_ids = resolve_object_class_ids(device_profile=aux_cfg['device_profile'])
        obj_model, obj_path, obj_map = load_object_detector(allowed_classes=allowed_ids)
    media_dir = run / 'media'
    media_dir.mkdir(parents=True, exist_ok=True)
    is_video = source.suffix.lower() in VIDEO_EXTS
    writer, rendered_path, count = None, None, 0
    class_counts = {}
    with offline():
        stream = model.predict(source=str(source), stream=True, save=False, save_txt=False, **options)
        try:
            with proposals.open('x', encoding='utf-8') as output:
                for index, result in enumerate(stream):
                    beh_rows, beh_render = _extract_behavior_detections(result, with_detector_tag=True)
                    frame = getattr(result, 'orig_img', None)
                    aux_rows, aux_render = _extract_frame_aux_detections(
                        frame, obj_model, obj_map, aux_cfg, options['iou'], paper_mod,
                    )
                    all_rows = beh_rows + aux_rows
                    for det in all_rows:
                        cname = det['class_name']
                        class_counts[cname] = class_counts.get(cname, 0) + 1
                    row = {
                        'source': str(source), 'frame_index': index, 'detections': all_rows,
                        'approved': False, 'training_accepted': False,
                    }
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    if frame is not None:
                        rendered = _render_11_label_frame(cv2_mod, hud_mod, frame, beh_render, aux_render)
                        if is_video:
                            if writer is None:
                                writer, rendered_path = _open_rendered_video_writer(cv2_mod, source, media_dir, rendered.shape)
                            writer.write(rendered)
                        else:
                            rendered_path = media_dir / source.name
                            if not cv2_mod.imwrite(str(rendered_path), rendered):
                                raise OSError(f'Failed to write rendered image: {rendered_path}')
                    count += 1
        finally:
            if writer is not None:
                writer.release()
            if hasattr(stream, 'close'):
                stream.close()
    extra = {
        'full_11_labels': aux_cfg['full_11_labels'],
        'rendered_media': str(rendered_path) if rendered_path is not None else None,
        'detections_per_class': class_counts,
        'object_detector': {
            'enabled': aux_cfg['use_objects'],
            'device_profile': aux_cfg['device_profile'],
            'weights': str(obj_path) if obj_path is not None else None,
            'classes': dict(obj_map),
            'imgsz': aux_cfg['object_imgsz'],
            'conf': aux_cfg['object_conf'],
        },
        'paper_detector': {'enabled': aux_cfg['use_paper'], 'desk_roi': aux_cfg['desk_roi']},
    }
    return count, extra


def _run_legacy_predict_stream(source, model, options, run, proposals):
    count = 0
    with offline():
        stream = model.predict(
            source=str(source), stream=True, save=True, save_txt=False,
            project=str(run), name='media', exist_ok=False, **options,
        )
        try:
            with proposals.open('x', encoding='utf-8') as output:
                for index, result in enumerate(stream):
                    detections, _ = _extract_behavior_detections(result)
                    row = {
                        'source': str(source), 'frame_index': index, 'detections': detections,
                        'approved': False, 'training_accepted': False,
                    }
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    count += 1
        finally:
            if hasattr(stream, 'close'):
                stream.close()
    return count


def predict_source(
    source, weights=None, conf=None, iou=None, *,
    full_11_labels=False, device_profile=None, object_imgsz=None,
    object_conf=None, paper_detector=None, desk_roi=None,
):
    source = on_e(source)
    if not source.is_file() or source.suffix.lower() not in EXTS | VIDEO_EXTS:
        raise ValueError('Use one existing local image/video; no URLs, cameras or dataset directories')
    options = inference_options(conf=conf, iou=iou)
    aux_cfg = _resolve_aux_predict_config(
        full_11_labels=full_11_labels, device_profile=device_profile,
        object_imgsz=object_imgsz, object_conf=object_conf,
        paper_detector=paper_detector, desk_roi=desk_roi,
    )
    original_hash = sha256(source)
    model, path = load_model(weights)
    run = new_run('predict')
    proposals = run / 'proposals.jsonl'
    extra = {}
    if aux_cfg['enabled']:
        count, extra = _run_aux_predict_stream(source, model, options, run, proposals, aux_cfg)
    else:
        count = _run_legacy_predict_stream(source, model, options, run, proposals)
    if sha256(source) != original_hash:
        raise RuntimeError('Inference must not alter its input media')
    if count == 0:
        raise ValueError('No image/video frame was decoded')
    payload = {
        'source': str(source), 'source_sha256': original_hash,
        'weights': str(path), 'frames': count, 'proposal_file': str(proposals),
        'training_accepted': False, 'approved': False,
        'meaning': 'Proposals for human review; not a conclusion of cheating',
        **extra,
    }
    write_json(run / 'prediction.json', payload)
    return run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--weights')
    parser.add_argument('--conf', type=float, default=None, help='Override config/project.json inference confidence')
    parser.add_argument('--iou', type=float, default=None, help='Override config/project.json inference NMS IoU')
    parser.add_argument('--full-11-labels', action='store_true', help='Opt-in 11-label mode (5 behaviors + COCO lookup objects + paper monitor)')
    parser.add_argument('--device-profile', choices=OBJECT_DEVICE_PROFILES, default=None, help='COCO lookup-item profile for opt-in aux object detection')
    parser.add_argument('--object-imgsz', type=int, default=None, help='Image size (multiple of 32) for aux object detector (default: 640 in 11-label mode)')
    parser.add_argument('--object-conf', type=float, default=None, help='Confidence threshold in (0, 1) for aux object detector (default: 0.25 in 11-label mode)')
    parser.add_argument('--paper-detector', choices=('on', 'off'), default=None, help='Enable/disable exam_paper + small_paper_suspect detector')
    parser.add_argument('--desk-roi', default=None, help='Optional normalized desk ROI x1,y1,x2,y2 in [0,1] for paper detection')
    args = parser.parse_args(argv)
    aux_kwargs = {}
    if args.full_11_labels:
        aux_kwargs['full_11_labels'] = True
    for key in ('device_profile', 'object_imgsz', 'object_conf', 'paper_detector', 'desk_roi'):
        value = getattr(args, key)
        if value is not None:
            aux_kwargs[key] = value
    print(predict_source(args.source, args.weights, args.conf, args.iou, **aux_kwargs))


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
