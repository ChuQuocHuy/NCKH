"""Shared CPU/configuration/output policy; importing this module performs no writes."""
from collections.abc import Callable
from contextlib import contextmanager, suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import hashlib
import json
import math
import os
import re
import socket
import sys
import tempfile
import threading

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
    'train_status': CODE_RUNS_DIR,
    'finetune_experiment': CODE_RUNS_DIR,
    'finetune_attempt': CODE_RUNS_DIR,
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
AUX_CLASS_CONF_NAMES = ('cell phone', 'remote', 'book')
OBJECT_DEVICE_PROFILES = ('exam_items', 'handheld', 'phone', 'exam_clean')
_AUX_NAME_RE = re.compile(r'[\s_\-]+')
CACHE_PATHS = {'TEMP': '.runtime/temp', 'TMP': '.runtime/temp', 'TMPDIR': '.runtime/temp',
               'TORCH_HOME': '.runtime/cache/torch', 'XDG_CACHE_HOME': '.runtime/cache',
               'YOLO_CONFIG_DIR': '.runtime/cache/ultralytics',
               'MPLCONFIGDIR': '.runtime/cache/matplotlib', 'PIP_CACHE_DIR': '.runtime/cache/pip',
               'HF_HOME': '.runtime/cache/huggingface', 'NUMBA_CACHE_DIR': '.runtime/cache/numba'}
_SHA256_HEX_RE = re.compile(r'[0-9a-fA-F]{64}')
_SHA256_LOWER_RE = re.compile(r'[0-9a-f]{64}')
FIXED_EVALUATION_PROTOCOL = {
    'imgsz': 416, 'conf': 0.001, 'iou': 0.7, 'device': 'cpu', 'batch': 4, 'workers': 0,
    'split': 'val', 'rect': True, 'half': False, 'augment': False, 'max_det': 300,
    'cache': False, 'seed': 42, 'deterministic': True,
}
_FINE_TUNE_OPTIONAL_BOUNDS = (
    ('nbs', 1, 64, True, True),
    ('scale', 0.0, 0.9, True, False),
    ('translate', 0.0, 0.5, True, False),
    ('hsv_h', 0.0, 1.0, True, False),
    ('hsv_s', 0.0, 1.0, True, False),
    ('hsv_v', 0.0, 1.0, True, False),
    ('lrf', 0.0, 1.0, False, False),
)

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
    p = on_e(path)
    if not p.is_file():
        raise FileNotFoundError(f'JSON file not found: {p}')
    try:
        return json.loads(p.read_text(encoding='utf-8-sig'))
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid JSON file {p}: {exc}') from exc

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

def is_nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def is_valid_sha256(value: Any, *, lowercase_only: bool = False) -> bool:
    pattern = _SHA256_LOWER_RE if lowercase_only else _SHA256_HEX_RE
    return isinstance(value, str) and bool(pattern.fullmatch(value))


def is_finite_number(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


_is_finite_number = is_finite_number


def require_number(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    min_inclusive: bool = True,
    max_inclusive: bool = True,
    integer: bool = False,
    message: str | None = None,
) -> int | float:
    ok = (type(value) is int) if integer else is_finite_number(value)
    if ok and min_val is not None:
        ok = value >= min_val if min_inclusive else value > min_val
    if ok and max_val is not None:
        ok = value <= max_val if max_inclusive else value < max_val
    if ok:
        return value
    if message is not None:
        raise ValueError(message)
    prefix = 'an integer' if integer else 'finite and'
    lo, hi = ('[' if min_inclusive else '('), (']' if max_inclusive else ')')
    if min_val is not None and max_val is not None:
        detail = f'{prefix} in {lo}{min_val}, {max_val}{hi}'
    elif min_val is not None:
        detail = f'{prefix} {">=" if min_inclusive else ">"} {min_val}'
    elif max_val is not None:
        detail = f'{prefix} {"<=" if max_inclusive else "<"} {max_val}'
    else:
        detail = 'an integer' if integer else 'a finite number'
    raise ValueError(f'{name} must be {detail}')


def _check_cpu_invariants(value):
    if value.get('device', 'cpu') != 'cpu':
        raise ValueError('CPU-only project: device must be cpu')
    require_number(value.get('workers', 0), 'workers', min_val=0, max_val=0, integer=True,
                   message='workers=0 and amp=False are mandatory')
    if value.get('amp', False) is not False:
        raise ValueError('workers=0 and amp=False are mandatory')


def require_imgsz(value: Any, name: str = 'imgsz', *, message: str | None = None) -> int:
    msg = message or f'{name} must be a positive multiple of 32'
    size = require_number(value, name, min_val=32, integer=True, message=msg)
    if size % 32 != 0:
        raise ValueError(msg)
    return size


def _require_imgsz(value, message):
    return require_imgsz(value, 'imgsz', message=message)


def normalize_aux_class_name(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    norm = _AUX_NAME_RE.sub(' ', value.strip().lower()).strip()
    return norm if norm in AUX_CLASS_CONF_NAMES else None


def _resolve_class_conf_key(raw_name: Any) -> str:
    if isinstance(raw_name, str):
        if raw_name in NAMES:
            return raw_name
        aux = normalize_aux_class_name(raw_name)
        if aux is not None:
            return aux
    expected = ', '.join(NAMES + AUX_CLASS_CONF_NAMES)
    raise ValueError(f'Unknown class in class_conf: {raw_name!r}; expected one of: {expected}')


def _coerce_class_conf_value(cls_name: str, value: Any) -> float:
    return float(require_number(
        value, f'class_conf[{cls_name}]', min_val=0.0, max_val=1.0,
        min_inclusive=False, max_inclusive=False,
    ))


def _parse_class_conf_pairs(raw_value: Any) -> list[tuple[Any, Any]]:
    if isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            raise ValueError('class_conf string must not be empty')
        pairs: list[tuple[Any, Any]] = []
        for token in text.split(','):
            part = token.strip()
            if not part or '=' not in part:
                raise ValueError(f'Invalid class_conf entry {token!r}; expected className=0.35')
            cls_name, val_text = [seg.strip() for seg in part.split('=', 1)]
            try:
                num = float(val_text)
            except ValueError as exc:
                raise ValueError(f'Invalid confidence for {cls_name}: {val_text!r}') from exc
            pairs.append((cls_name, num))
        return pairs
    if isinstance(raw_value, dict):
        return list(raw_value.items())
    raise ValueError('class_conf must be a mapping or comma-separated class=conf string')


def parse_class_conf(raw_value: Any) -> dict[str, float]:
    """Parse and strictly validate opt-in per-class confidence overrides in (0, 1)."""
    if raw_value is None:
        return {}
    parsed: dict[str, float] = {}
    for raw_name, raw_val in _parse_class_conf_pairs(raw_value):
        key = _resolve_class_conf_key(raw_name)
        if key in parsed:
            raise ValueError(f'Duplicate class in class_conf: {key}')
        parsed[key] = _coerce_class_conf_value(key, raw_val)
    return parsed


def split_class_conf(class_conf: dict[str, float] | None) -> tuple[dict[str, float], dict[str, float]]:
    """Split canonical class_conf mapping into (behavior_subset, aux_lookup_subset)."""
    if not class_conf:
        return {}, {}
    behavior = {k: v for k, v in class_conf.items() if k in NAMES}
    aux = {k: v for k, v in class_conf.items() if k in AUX_CLASS_CONF_NAMES}
    return behavior, aux


def parse_desk_roi(raw_value: Any) -> list[float] | None:
    """Parse and strictly validate normalized desk ROI [x1, y1, x2, y2] in [0, 1]."""
    if raw_value is None:
        return None
    err = 'desk_roi must be x1,y1,x2,y2 in [0, 1] with x1 < x2 and y1 < y2'
    if isinstance(raw_value, str):
        parts = [seg.strip() for seg in raw_value.strip().split(',')]
        if len(parts) != 4 or any(not p for p in parts):
            raise ValueError(err)
        try:
            vals: list[Any] = [float(p) for p in parts]
        except ValueError as exc:
            raise ValueError(err) from exc
    elif isinstance(raw_value, (list, tuple)) and len(raw_value) == 4:
        vals = list(raw_value)
    else:
        raise ValueError(err)
    coords = [
        float(require_number(v, 'desk_roi', min_val=0.0, max_val=1.0, message=err))
        for v in vals
    ]
    if coords[0] >= coords[2] or coords[1] >= coords[3]:
        raise ValueError(err)
    return coords


def _validate_opt_in_mosaic_settings(value, allow_mosaic):
    if type(allow_mosaic) is not bool:
        raise ValueError('allow_mosaic must be a boolean')
    if 'mixup' in value:
        require_number(value['mixup'], 'mixup', min_val=0.0, max_val=0.0,
                       message='Locked fine-tuning invariant violated: mixup must be 0.0')
    if not allow_mosaic:
        if 'mosaic' in value:
            require_number(value['mosaic'], 'mosaic', min_val=0.0, max_val=0.0,
                           message='Locked fine-tuning invariant violated: mosaic must be 0.0')
        for opt_key in ('close_mosaic', 'erasing', 'cos_lr', 'weight_decay'):
            if opt_key in value and value[opt_key] is not None:
                raise ValueError(f'Opt-in fine-tuning setting {opt_key} requires allow_mosaic=True')
        return
    if 'mosaic' in value:
        require_number(value['mosaic'], 'Fine-tuning mosaic', min_val=0.0, max_val=0.5)
    if 'close_mosaic' in value and value['close_mosaic'] is not None:
        require_number(value['close_mosaic'], 'Fine-tuning close_mosaic', min_val=0, integer=True)
    if 'erasing' in value and value['erasing'] is not None:
        require_number(value['erasing'], 'Fine-tuning erasing', min_val=0.0, max_val=0.5)
    if 'cos_lr' in value and value['cos_lr'] is not None and type(value['cos_lr']) is not bool:
        raise ValueError('Fine-tuning cos_lr must be a boolean')
    if 'weight_decay' in value and value['weight_decay'] is not None:
        require_number(value['weight_decay'], 'Fine-tuning weight_decay', min_val=0.0, max_val=0.1)


def validate_fine_tune_settings(value, *, allow_mosaic=False):
    """Validate fine-tuning config/override settings while preserving locked CPU/safety invariants."""
    if not isinstance(value, dict):
        raise ValueError('fine_tune_plan settings must be an object')
    _check_cpu_invariants(value)
    no_flip_msg = 'No flips, resume, cache or external pretrained in fine-tuning'
    if any(value.get(k) is not False for k in ('resume', 'cache', 'pretrained_external')):
        raise ValueError(no_flip_msg)
    for zero_key in ('fliplr', 'flipud'):
        require_number(value.get(zero_key), zero_key, min_val=0.0, max_val=0.0, message=no_flip_msg)
    _validate_opt_in_mosaic_settings(value, allow_mosaic)
    if 'seed' in value:
        require_number(value['seed'], 'seed', min_val=42, max_val=42, integer=True,
                       message='Locked fine-tuning invariant violated: seed must be 42')
    if 'deterministic' in value and value['deterministic'] is not True:
        raise ValueError('Locked fine-tuning invariant violated: deterministic must be True')
    if 'optimizer' in value and value['optimizer'] != 'AdamW':
        raise ValueError('Locked fine-tuning invariant violated: optimizer must be AdamW')

    require_number(value.get('batch'), 'Fine-tuning batch', min_val=1, max_val=8, integer=True)
    if 'imgsz' in value:
        _require_imgsz(value['imgsz'], 'Fine-tuning imgsz must be a positive multiple of 32')

    lr0 = require_number(
        value.get('lr0', .0003), 'Fine-tuning learning rate', min_val=0, max_val=.01, min_inclusive=False,
        message='Fine-tuning learning rate must be finite and in (0, .01]',
    )
    require_number(
        value.get('warmup_bias_lr', 0.0), 'warmup_bias_lr', min_val=0, max_val=float(lr0),
        message='Warmup bias learning rate must stay within the fine-tuning learning rate',
    )
    require_number(value.get('warmup_epochs', 1.0), 'Warmup epochs', min_val=0, max_val=5)

    if 'freeze' in value and value['freeze'] is not None:
        require_number(value['freeze'], 'freeze', min_val=0, max_val=11, integer=True,
                       message='Fine-tuning freeze must be None or an integer in [0, 11]')
    for key, lo, hi, min_inc, is_int in _FINE_TUNE_OPTIONAL_BOUNDS:
        if key in value:
            require_number(value[key], f'Fine-tuning {key}', min_val=lo, max_val=hi,
                           min_inclusive=min_inc, integer=is_int)
    return value


def _validate_evaluation_config(value):
    msg = 'Evaluation must keep the frozen model-selection validation protocol'
    for key, expected in FIXED_EVALUATION_PROTOCOL.items():
        if key not in value:
            raise ValueError(msg)
        actual = value[key]
        if type(expected) is bool:
            ok = type(actual) is bool and actual is expected
        elif type(expected) is int:
            ok = type(actual) is int and actual == expected
        elif type(expected) is float:
            ok = is_finite_number(actual) and abs(float(actual) - expected) <= 1e-12
        else:
            ok = type(actual) is type(expected) and actual == expected
        if not ok:
            raise ValueError(msg)


def _validate_realtime_alert_and_object_config(value):
    for key in ('alert_confirm_frames', 'alert_release_frames', 'object_every_n_calls'):
        if key in value:
            require_number(value[key], key, min_val=1, integer=True, message=f'Invalid realtime setting: {key}')
    if 'alert_max_gap_frames' in value:
        require_number(value['alert_max_gap_frames'], 'alert_max_gap_frames', min_val=0, integer=True,
                       message='Invalid realtime setting: alert_max_gap_frames')
    for key in ('alert_confirm_seconds', 'alert_cooldown_seconds'):
        if key in value:
            require_number(value[key], key, min_val=0.0, message=f'Invalid realtime setting: {key}')
    if 'save_alert_evidence' in value and type(value['save_alert_evidence']) is not bool:
        raise ValueError('Invalid realtime setting: save_alert_evidence')
    for key in ('alert_min_conf', 'object_conf'):
        if key in value and value[key] is not None:
            require_number(value[key], key, min_val=0.0, max_val=1.0, min_inclusive=False, max_inclusive=False,
                           message=f'Invalid realtime setting: {key}')
    if 'object_detector_mode' in value:
        if value['object_detector_mode'] not in ('auto', 'on', 'off'):
            raise ValueError('Invalid realtime setting: object_detector_mode')
    if 'object_device_profile' in value:
        if value['object_device_profile'] not in OBJECT_DEVICE_PROFILES:
            raise ValueError('Invalid realtime setting: object_device_profile')
    if 'object_roi_crop' in value and type(value['object_roi_crop']) is not bool:
        raise ValueError('Invalid realtime setting: object_roi_crop')
    if 'track_persons' in value and type(value['track_persons']) is not bool:
        raise ValueError('Invalid realtime setting: track_persons')
    if 'desk_roi' in value and value['desk_roi'] is not None:
        parse_desk_roi(value['desk_roi'])
    if 'paper_detector_enabled' in value and type(value['paper_detector_enabled']) is not bool:
        raise ValueError('Invalid realtime setting: paper_detector_enabled')
    if 'paper_max_small_ratio' in value and value['paper_max_small_ratio'] is not None:
        require_number(value['paper_max_small_ratio'], 'paper_max_small_ratio', min_val=0.0, max_val=1.0,
                       min_inclusive=False, max_inclusive=False,
                       message='Invalid realtime setting: paper_max_small_ratio')
    if 'object_imgsz' in value and value['object_imgsz'] is not None:
        _require_imgsz(value['object_imgsz'], 'Invalid realtime setting: object_imgsz')
    if 'class_conf' in value and value['class_conf'] is not None:
        parse_class_conf(value['class_conf'])


def _validate_realtime_config(value):
    if value.get('mirror_preview') is not False:
        raise ValueError('Mirrored preview disabled to preserve left/right interpretation')
    for key in ('width', 'height', 'max_frame_age_seconds', 'max_detection_age_seconds', 'disconnect_timeout_seconds'):
        require_number(value.get(key), key, min_val=0, min_inclusive=False,
                       message=f'Invalid realtime setting: {key}')
    require_number(value.get('ai_rest_seconds', -1), 'ai_rest_seconds', min_val=0,
                   message='AI rest cannot be negative')
    if 'target_fps' in value:
        require_number(value['target_fps'], 'target_fps', min_val=1, max_val=60,
                       message='Invalid realtime setting: target_fps')
    if 'iou' in value:
        require_number(value['iou'], 'iou', min_val=0, max_val=1, min_inclusive=False,
                       message='Invalid realtime setting: iou')
    for key in ('min_hits', 'filter_window'):
        if key in value:
            require_number(value[key], key, min_val=1, integer=True,
                           message=f'Invalid realtime setting: {key}')
    if 'min_hits' in value and 'filter_window' in value and value['filter_window'] < value['min_hits']:
        raise ValueError('Invalid realtime setting: filter_window must be >= min_hits')
    _validate_realtime_alert_and_object_config(value)


def load_config(name):
    if name not in {'project', 'labels', 'evaluation', 'fine_tune_plan', 'realtime'}:
        raise ValueError(f'Unknown operational configuration: {name}')
    value = read_json(HOME / 'config' / (name + '.json'))
    if name == 'labels':
        check_names(value)
        return value
    if not isinstance(value, dict):
        raise ValueError(f'{name}.json must contain an object')
    _check_cpu_invariants(value)
    if name == 'project':
        require_number(value.get('threads'), 'threads', min_val=1, max_val=4, integer=True,
                       message='CPU threads must be an integer between 1 and 4')
        if value.get('external_pretrained_allowed') is not False:
            raise ValueError('External pretrained assets are prohibited')
    elif name == 'evaluation':
        _validate_evaluation_config(value)
    elif name == 'fine_tune_plan':
        validate_fine_tune_settings(value)
    elif name == 'realtime':
        _validate_realtime_config(value)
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
    threads = cfg['threads']
    requested_omp = os.environ.get('OMP_NUM_THREADS', '').strip()
    if requested_omp.isdigit() and 1 <= int(requested_omp) <= threads:
        threads = int(requested_omp)
    # Keep idle native workers asleep; this policy is local to project processes.
    os.environ.update(ULTRALYTICS_OFFLINE='true', YOLO_AUTOINSTALL='false', WANDB_MODE='disabled',
                      COMET_MODE='DISABLED', OMP_WAIT_POLICY='PASSIVE', KMP_BLOCKTIME='0',
                      OMP_NUM_THREADS=str(threads),
                      MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads),
                      NUMEXPR_NUM_THREADS=str(threads), VECLIB_MAXIMUM_THREADS=str(threads),
                      OPENCV_FOR_THREADS_NUM=str(threads), PYTHONDONTWRITEBYTECODE='1')
    tempfile.tempdir = str(HOME / '.runtime/temp')
    return cfg

_OFFLINE_LOCK = threading.RLock()
_OFFLINE_DEPTH = 0
_OFFLINE_ORIGINALS = None
_OFFLINE_TARGETS = (
    (socket.socket, 'connect'),
    (socket.socket, 'connect_ex'),
    (socket, 'create_connection'),
    (socket, 'getaddrinfo'),
)


def _deny_network(*args, **kwargs):
    raise OSError('Network access/downloads disabled for Camera AI')


def _restore_offline_originals(saved):
    for target, name, original, was_local in saved:
        if was_local:
            setattr(target, name, original)
        elif name in target.__dict__:
            delattr(target, name)


@contextmanager
def offline():
    global _OFFLINE_DEPTH, _OFFLINE_ORIGINALS
    with _OFFLINE_LOCK:
        if _OFFLINE_DEPTH == 0:
            saved = tuple(
                (target, name, getattr(target, name), name in target.__dict__)
                for target, name in _OFFLINE_TARGETS
            )
            try:
                for target, name, _, _ in saved:
                    setattr(target, name, _deny_network)
            except Exception:
                _restore_offline_originals(saved)
                raise
            _OFFLINE_ORIGINALS = saved
        _OFFLINE_DEPTH += 1
    try:
        yield
    finally:
        with _OFFLINE_LOCK:
            _OFFLINE_DEPTH -= 1
            if _OFFLINE_DEPTH == 0 and _OFFLINE_ORIGINALS is not None:
                _restore_offline_originals(_OFFLINE_ORIGINALS)
                _OFFLINE_ORIGINALS = None

def inference_options(conf=None, imgsz=None, iou=None):
    cfg = load_config('project')['inference']
    confidence = require_number(
        cfg['conf'] if conf is None else conf, 'conf',
        min_val=0, max_val=1, min_inclusive=False, max_inclusive=False,
        message='Confidence must be finite and between 0 and 1',
    )
    size = _require_imgsz(cfg['imgsz'] if imgsz is None else imgsz, 'imgsz must be a positive multiple of 32')
    resolved_iou = require_number(
        cfg['iou'] if iou is None else iou, 'iou',
        min_val=0, max_val=1, min_inclusive=False,
        message='Invalid inference IoU/max_det',
    )
    max_det = require_number(cfg['max_det'], 'max_det', min_val=1, integer=True,
                             message='Invalid inference IoU/max_det')
    return {'imgsz': size, 'conf': float(confidence), 'iou': float(resolved_iou), 'max_det': max_det,
            'device': 'cpu', 'verbose': False}

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def _dumps_json(value: Any, *, indent: int = 2, ensure_ascii: bool = False, sort_keys: bool = False) -> str:
    return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, sort_keys=sort_keys, allow_nan=False) + '\n'


def write_json(path, value):
    text = _dumps_json(value)
    p = inside_home(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        f.write(text)


def atomic_write_bytes(
    path: Path | str,
    data: bytes,
    *,
    tmp_suffix: str = '.tmp',
    before_replace: Callable[[], Any] | None = None,
) -> Path:
    target = on_e(path)
    if not is_nonempty_str(tmp_suffix) or '/' in tmp_suffix or '\\' in tmp_suffix:
        raise ValueError('tmp_suffix must be a non-empty filename suffix')
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix and tmp_suffix.startswith(target.suffix) and tmp_suffix != target.suffix:
        tmp_path = target.with_suffix(tmp_suffix)
    else:
        tmp_path = target.with_name(f'{target.name}{tmp_suffix}')
    try:
        with tmp_path.open('wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if before_replace is not None:
            before_replace()
        os.replace(tmp_path, target)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def atomic_write_json(
    path: Path | str,
    value: Any,
    *,
    tmp_suffix: str = '.json.tmp',
    indent: int = 2,
    ensure_ascii: bool = False,
    sort_keys: bool = False,
    before_replace: Callable[[], Any] | None = None,
) -> Path:
    data = _dumps_json(value, indent=indent, ensure_ascii=ensure_ascii, sort_keys=sort_keys).encode('utf-8')
    return atomic_write_bytes(path, data, tmp_suffix=tmp_suffix, before_replace=before_replace)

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
