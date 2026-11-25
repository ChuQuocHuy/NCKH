"""Shared CPU/configuration/output policy; importing this module performs no writes."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import socket
import sys
import tempfile
from unittest.mock import patch

HOME = Path(__file__).resolve().parents[1]
CODE_DIR = HOME
WORKSPACE_ROOT = CODE_DIR.parent
TEST_DIR = WORKSPACE_ROOT / '02_test'
USER_DIR = WORKSPACE_ROOT / '03_user'
DATASET_DIR = WORKSPACE_ROOT / '04_datasets'
CLEAN_DATASETS_DIR = DATASET_DIR / 'clean'
REPORTS_DIR = TEST_DIR / 'reports'
CODE_RUNS_DIR = CODE_DIR / 'outputs'
TEST_RUNS_DIR = TEST_DIR / 'outputs'
USER_RUNS_DIR = USER_DIR / 'outputs'
MANAGED_WRITE_ROOTS = (CODE_DIR, TEST_RUNS_DIR, USER_RUNS_DIR)
RUN_ROOTS = {
    'review': CODE_RUNS_DIR,
    'prepare_plan': CODE_RUNS_DIR,
    'train_plan': CODE_RUNS_DIR,
    'train': CODE_RUNS_DIR,
    'audit': CODE_RUNS_DIR,
    'unittest': TEST_RUNS_DIR,
    'evaluate': TEST_RUNS_DIR,
    'validate': TEST_RUNS_DIR,
    'environment_metadata': TEST_RUNS_DIR,
    'environment_check': TEST_RUNS_DIR,
    'predict': USER_RUNS_DIR,
    'realtime': USER_RUNS_DIR,
}
NAMES = ('backwardMove', 'correctPosture', 'leftSideMove', 'passingNotes', 'rightSideMove')
CACHE_PATHS = {'TEMP': '.runtime/temp', 'TMP': '.runtime/temp', 'TMPDIR': '.runtime/temp',
               'TORCH_HOME': '.runtime/cache/torch', 'XDG_CACHE_HOME': '.runtime/cache',
               'YOLO_CONFIG_DIR': '.runtime/cache/ultralytics',
               'MPLCONFIGDIR': '.runtime/cache/matplotlib', 'PIP_CACHE_DIR': '.runtime/cache/pip',
               'HF_HOME': '.runtime/cache/huggingface', 'NUMBA_CACHE_DIR': '.runtime/cache/numba'}

def on_e(path):
    if path is None or '://' in str(path):
        raise ValueError('An existing local E: path is required, not a URL')
    p = Path(path)
    p = (p if p.is_absolute() else HOME / p).resolve()
    if p.drive.upper() != 'E:':
        raise ValueError(f'Path must be on E: {p}')
    return p

def inside_home(path):
    p = on_e(path)
    if not any(p.is_relative_to(root) for root in MANAGED_WRITE_ROOTS):
        raise ValueError(f'Output must stay in managed folders (01_code, 02_test/outputs, 03_user/outputs): {p}')
    return p

def read_json(path):
    return json.loads(on_e(path).read_text(encoding='utf-8-sig'))

def check_names(names):
    if isinstance(names, dict):
        if len(names) != len(NAMES) or any(type(k) not in (int, str) for k in names):
            raise ValueError('Class IDs must be exactly 0..4')
        expected = set(range(5)) if all(type(k) is int for k in names) else set(map(str, range(5)))
        if set(names) != expected:
            raise ValueError('Class IDs must be exactly 0..4, with no mixed/extra keys')
        names = [names[k] for k in sorted(expected, key=int)]
    if not isinstance(names, (tuple, list)) or tuple(names) != NAMES:
        raise ValueError('Expected ordered classes 0 backwardMove, 1 correctPosture, 2 leftSideMove, 3 passingNotes, 4 rightSideMove')
    return NAMES

def load_config(name):
    if name not in {'project', 'labels', 'evaluation', 'fine_tune_plan', 'realtime'}:
        raise ValueError(f'Unknown operational configuration: {name}')
    value = read_json(HOME / 'config' / (name + '.json'))
    if name == 'labels':
        check_names(value)
        return value
    if not isinstance(value, dict):
        raise ValueError(f'{name}.json must contain an object')
    if value.get('device', 'cpu') != 'cpu':
        raise ValueError('CPU-only project: device must be cpu')
    if value.get('workers', 0) != 0 or value.get('amp', False) is not False:
        raise ValueError('workers=0 and amp=False are mandatory')
    if name == 'project':
        if type(value.get('threads')) is not int or not 1 <= value['threads'] <= 4:
            raise ValueError('CPU threads must be an integer between 1 and 4')
        if value.get('external_pretrained_allowed') is not False:
            raise ValueError('External pretrained assets are prohibited')
    if name == 'evaluation':
        fixed = {'imgsz': 416, 'conf': .001, 'iou': .7, 'batch': 4, 'split': 'val',
                 'half': False, 'augment': False, 'cache': False}
        if any(value.get(k) != v for k, v in fixed.items()):
            raise ValueError('Evaluation must keep the frozen model-selection validation protocol')
    if name == 'fine_tune_plan':
        if any(value.get(k) != v for k, v in {'fliplr': 0.0, 'flipud': 0.0, 'resume': False,
                                              'cache': False, 'pretrained_external': False}.items()):
            raise ValueError('No flips, resume, cache or external pretrained in fine-tuning')
    if name == 'realtime':
        if value.get('mirror_preview') is not False:
            raise ValueError('Mirrored preview disabled to preserve left/right interpretation')
        for key in ('width', 'height', 'max_frame_age_seconds', 'max_detection_age_seconds', 'disconnect_timeout_seconds'):
            if not isinstance(value.get(key), (int, float)) or value[key] <= 0:
                raise ValueError(f'Invalid realtime setting: {key}')
        if value.get('ai_rest_seconds', -1) < 0:
            raise ValueError('AI rest cannot be negative')
    return value

def setup():
    if HOME.drive.upper() != 'E:':
        raise RuntimeError('Project must remain on E:')
    cfg = load_config('project')
    load_config('labels')
    sys.dont_write_bytecode = True
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    for key, relative in CACHE_PATHS.items():
        p = inside_home(HOME / relative)
        p.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(p)
    os.environ.update(ULTRALYTICS_OFFLINE='true', YOLO_AUTOINSTALL='false', WANDB_MODE='disabled',
                      COMET_MODE='DISABLED', OMP_NUM_THREADS=str(cfg['threads']),
                      MKL_NUM_THREADS=str(cfg['threads']), PYTHONDONTWRITEBYTECODE='1')
    tempfile.tempdir = str(HOME / '.runtime/temp')
    return cfg

@contextmanager
def offline():
    def deny(*args, **kwargs):
        raise OSError('Network access/downloads disabled for Camera AI')
    with patch.object(socket.socket, 'connect', deny), patch.object(socket.socket, 'connect_ex', deny), \
         patch.object(socket, 'create_connection', deny), patch.object(socket, 'getaddrinfo', deny):
        yield

def inference_options(conf=None, imgsz=None):
    cfg = load_config('project')['inference']
    confidence = cfg['conf'] if conf is None else conf
    size = cfg['imgsz'] if imgsz is None else imgsz
    if not isinstance(confidence, (float, int)) or not 0 < confidence < 1:
        raise ValueError('Confidence must be finite and between 0 and 1')
    if type(size) is not int or size < 32 or size % 32:
        raise ValueError('imgsz must be a positive multiple of 32')
    if not 0 < cfg['iou'] <= 1 or type(cfg['max_det']) is not int or cfg['max_det'] < 1:
        raise ValueError('Invalid inference IoU/max_det')
    return {'imgsz': size, 'conf': confidence, 'iou': cfg['iou'], 'max_det': cfg['max_det'],
            'device': 'cpu', 'verbose': False}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    p = inside_home(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        f.write(text)

def new_run(kind):
    if not kind.replace('_', '').isalnum():
        raise ValueError('Invalid run kind')
    base = RUN_ROOTS.get(kind, CODE_RUNS_DIR)
    p = inside_home(base / (kind + '_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')))
    p.mkdir(parents=True, exist_ok=False)
    return p

def run_cli(main):
    try:
        setup()
        return main() or 0
    except KeyboardInterrupt:
        print('Stopped by user.', file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2
