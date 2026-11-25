"""One webcam: bounded latest-frame slots, separate capture/inference workers.
Adapted from RealTime_System/test_yolo_v3.py. No camera starts on import.
"""
from pathlib import Path
import sys
_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)
from importlib import import_module

_runtime = import_module('core.runtime')
run_cli = _runtime.run_cli
load_config = _runtime.load_config
inference_options = _runtime.inference_options
offline = _runtime.offline
new_run = _runtime.new_run
write_json = _runtime.write_json
import threading, time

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

def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='Check model/config without opening camera')
    p.add_argument('--camera', type=int, default=0)
    a = p.parse_args()
    from importlib import import_module
    load_model = import_module('core.models').load_model
    model, path = load_model()
    cfg = load_config('realtime')
    options = inference_options()
    if a.check:
        print(f'Five-class CPU checkpoint/config OK: {path}. Camera not opened.')
        return
    import cv2
    camera = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(a.camera)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError('Camera unavailable: check Windows permissions and camera index')
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, cfg['width'])
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg['height'])
    frames = Latest()
    predictions = Latest()
    errors = Latest()
    stop = threading.Event()
    last_capture = Latest()
    last_capture.put(time.monotonic())
    stats = {'frames_captured': 0, 'ai_calls': 0, 'max_inference_ms': 0.0}
    run = new_run('realtime')
    started = time.monotonic()

    def capture():
        try:
            while not stop.is_set():
                ok, frame = camera.read()
                if ok:
                    now = time.monotonic()
                    frames.put((now, frame))
                    last_capture.put(now)
                    stats['frames_captured'] += 1
                elif stop.wait(0.05):
                    break
        except Exception as exc:
            errors.put(repr(exc))
            stop.set()

    def inference():
        last_used = -1.0
        try:
            while not stop.is_set():
                slot = frames.get()
                if slot is None or slot[0] == last_used:
                    stop.wait(0.01)
                    continue
                stamp, frame = slot
                last_used = stamp
                start = time.monotonic()
                if start - stamp > cfg['max_frame_age_seconds']:
                    continue
                with offline():
                    result = model.predict(source=frame, **options)[0]
                boxes = [(list(map(int, b.xyxy[0].tolist())), int(b.cls.item()), float(b.conf.item())) for b in result.boxes]
                elapsed = (time.monotonic() - start) * 1000
                stats['ai_calls'] += 1
                stats['max_inference_ms'] = max(stats['max_inference_ms'], elapsed)
                predictions.put((stamp, boxes, elapsed))
                stop.wait(cfg['ai_rest_seconds'])
        except Exception as exc:
            errors.put(repr(exc))
            stop.set()
    workers = [threading.Thread(target=capture, daemon=True, name='capture'), threading.Thread(target=inference, daemon=True, name='inference')]
    for w in workers:
        w.start()
    preview_frames = 0
    fps_start = time.monotonic()
    fps = 0.0
    try:
        while not stop.is_set():
            now = time.monotonic()
            if now - last_capture.get() > cfg['disconnect_timeout_seconds']:
                errors.put('Camera read timeout')
                break
            slot = frames.get()
            if slot is None:
                stop.wait(0.01)
                continue
            stamp, raw = slot
            frame = raw.copy()
            pred = predictions.get()
            age = None if pred is None else now - pred[0]
            if pred is not None and age <= cfg['max_detection_age_seconds']:
                for (x1, y1, x2, y2), cid, confidence in pred[1]:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
                    cv2.putText(frame, f'{model.names[cid]} {confidence:.2f}', (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
            preview_frames += 1
            if now - fps_start >= 1:
                fps = preview_frames / (now - fps_start)
                preview_frames = 0
                fps_start = now
            info = f'CPU | preview {fps:.1f} FPS | AI age {age:.1f}s' if age is not None else f'CPU | preview {fps:.1f} FPS | waiting AI'
            cv2.putText(frame, info, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(frame, 'Signs for human review | Q / Esc: exit', (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow('Camera AI - five behaviors', frame)
            if cv2.waitKey(15) & 255 in (ord('q'), 27):
                break
    finally:
        stop.set()
        camera.release()
        for w in workers:
            w.join(timeout=5)
        cv2.destroyAllWindows()
        stats.update(seconds=time.monotonic() - started, error=errors.get(), worker_alive=[w.name for w in workers if w.is_alive()], weights=str(path), video_recorded=False, production_certified=False)
        write_json(run / 'session.json', stats)
        print(run / 'session.json')
if __name__ == '__main__':
    raise SystemExit(run_cli(main))
