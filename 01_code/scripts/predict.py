"""Propose labels for one local image/video. No export into training datasets."""
import argparse
import json
from core.runtime import NAMES, run_cli, new_run, write_json, on_e, inference_options, offline, sha256
from core.dataset import EXTS
from core.models import load_model
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

def predict_source(source, weights=None, conf=None, iou=None):
    source = on_e(source)
    if not source.is_file() or source.suffix.lower() not in EXTS | VIDEO_EXTS:
        raise ValueError('Use one existing local image/video; no URLs, cameras or dataset directories')
    options = inference_options(conf=conf, iou=iou)
    original_hash = sha256(source)
    model, path = load_model(weights)
    run = new_run('predict')
    proposals = run / 'proposals.jsonl'
    count = 0
    with offline():
        stream = model.predict(source=str(source), stream=True, save=True, save_txt=False,
                               project=str(run), name='media', exist_ok=False, **options)
        try:
            with proposals.open('x', encoding='utf-8') as output:
                for index, result in enumerate(stream):
                    detections = []
                    for box in result.boxes if result.boxes is not None else []:
                        cid = int(box.cls.item())
                        if cid not in range(len(NAMES)):
                            raise ValueError('Prediction class outside registered mapping')
                        detections.append({'class_id': cid, 'class_name': NAMES[cid],
                                           'confidence': float(box.conf.item()),
                                           'xyxy': list(map(float, box.xyxy[0].tolist()))})
                    row = {'source': str(source), 'frame_index': index, 'detections': detections,
                           'approved': False, 'training_accepted': False}
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    count += 1
        finally:
            if hasattr(stream, 'close'):
                stream.close()
    if sha256(source) != original_hash:
        raise RuntimeError('Inference must not alter its input media')
    if count == 0:
        raise ValueError('No image/video frame was decoded')
    write_json(run / 'prediction.json', {'source': str(source), 'source_sha256': original_hash,
               'weights': str(path), 'frames': count, 'proposal_file': str(proposals),
               'training_accepted': False, 'approved': False,
               'meaning': 'Proposals for human review; not a conclusion of cheating'})
    return run

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--weights')
    parser.add_argument('--conf', type=float, default=None, help='Override config/project.json inference confidence')
    parser.add_argument('--iou', type=float, default=None, help='Override config/project.json inference NMS IoU')
    args = parser.parse_args(argv)
    print(predict_source(args.source, args.weights, args.conf, args.iou))

if __name__ == '__main__':
    raise SystemExit(run_cli(main))
