"""Registered local checkpoints; exact class order, CPU, hash and offline policy."""
from pathlib import Path
import os
from core.runtime import (
    HOME, CLEAN_DATASETS_DIR, REPORTS_DIR, CODE_RUNS_DIR, NAMES,
    on_e, read_json, sha256, setup, offline, check_names, is_valid_sha256, require_number,
)
_backend_ready = False
INTERNAL_REGISTRY = HOME / 'config/trained_models.json'
DEFAULT_PRETRAINED_YOLO11N = HOME / 'models/pretrained/yolo11n.pt'
COCO_OBJECT_CLASS_IDS = (0, 67)
COCO_HANDHELD_DEVICE_IDS = (0, 65, 67)
COCO_EXAM_LOOKUP_IDS = (0, 65, 67, 73)
COCO_EXAM_CLEAN_IDS = (0, 67, 73)
COCO_DEVICE_PROFILES = {
    'phone': COCO_OBJECT_CLASS_IDS,
    'handheld': COCO_HANDHELD_DEVICE_IDS,
    'exam_items': COCO_EXAM_LOOKUP_IDS,
    'exam_clean': COCO_EXAM_CLEAN_IDS,
}
CUSTOM_EXAM_OBJECT_NAMES = frozenset({
    'person', 'cell_phone', 'remote', 'book',
    'exam_paper', 'test_paper', 'answer_sheet',
    'small_paper', 'small_paper_suspect', 'cheat_sheet', 'crib_note',
})


_EXAM_NAME_TRANS = str.maketrans({'-': '_', ' ': '_'})


def _normalize_exam_object_name(name):
    return str(name).strip().lower().translate(_EXAM_NAME_TRANS)

def backend():
    global _backend_ready
    cfg = setup()
    with offline():
        import torch
        from ultralytics import YOLO, settings
        if not _backend_ready:
            effective_threads = cfg['threads']
            requested_omp = os.environ.get('OMP_NUM_THREADS', '').strip()
            if requested_omp.isdigit() and 1 <= int(requested_omp) <= effective_threads:
                effective_threads = int(requested_omp)
            torch.set_num_threads(effective_threads)
            try:
                if torch.get_num_interop_threads() != 1:
                    torch.set_num_interop_threads(1)
            except RuntimeError:
                pass
            settings.update({**{k: False for k in ['sync', 'hub', 'wandb', 'mlflow', 'clearml', 'comet', 'neptune', 'tensorboard'] if k in settings},
                             'datasets_dir': str(CLEAN_DATASETS_DIR), 'weights_dir': str(HOME / 'models'), 'runs_dir': str(CODE_RUNS_DIR)})
            import ultralytics.utils.checks as checks
            import ultralytics.data.utils as data_utils
            import ultralytics.utils.plotting as plotting
            def local_font(*args, **kwargs):
                font = Path('C:/Windows/Fonts/arial.ttf')
                if not font.is_file():
                    raise FileNotFoundError('Arial must already be installed locally; no download is allowed')
                return font
            checks.check_font = data_utils.check_font = plotting.check_font = local_font
            _backend_ready = True
    return YOLO

def checkpoint_path(value=None):
    selected = read_json(REPORTS_DIR / 'SELECTED_MODEL.json')
    cfg = read_json(HOME / 'config/project.json')
    check_names(selected.get('names'))
    expected_path = on_e(cfg['selected_model'])
    if expected_path != on_e(selected['model']) or cfg['selected_sha256'] != selected['sha256']:
        raise ValueError('Selected checkpoint differs between project config and selection report')
    p = on_e(expected_path if value is None else value)
    if p.suffix.lower() != '.pt' or not p.is_file():
        raise FileNotFoundError(f'Existing local .pt required: {p}')
    actual = sha256(p)
    registry = read_json(REPORTS_DIR / 'CHECKPOINT_INVENTORY.json')
    if INTERNAL_REGISTRY.is_file():
        internal = read_json(INTERNAL_REGISTRY)
        if not isinstance(internal, list):
            raise ValueError('Internal trained-model registry must be a list')
        registry = registry + internal
    allowed = {e['sha256'] for e in registry if e.get('loadable') and e.get('compatible')}
    if actual not in allowed or (value is None and actual != selected['sha256']):
        raise ValueError('Checkpoint SHA256 not registered or does not match selected model')
    return p

def load_model(value=None):
    path = checkpoint_path(value)
    with offline():
        model = backend()(str(path), task='detect')
        check_names(model.names)
        if model.task != 'detect' or model.model.yaml.get('nc') != len(NAMES):
            raise ValueError('Five-class detection task mismatch; Head V1 is separate')
        model.to('cpu')
        if next(model.model.parameters()).device.type != 'cpu':
            raise RuntimeError('Checkpoint must load onto CPU')
    return model, path


def _resolve_local_pt_file(weights_path, *, expected_sha256=None):
    path = on_e(weights_path)
    if path.suffix.lower() != '.pt' or not path.is_file():
        raise FileNotFoundError(f'Existing local .pt required: {path}')
    if expected_sha256 is not None:
        if not is_valid_sha256(expected_sha256):
            raise ValueError('expected_sha256 must be a valid 64-character hex string')
        actual = sha256(path)
        if actual.lower() != expected_sha256.lower():
            raise ValueError(f'Pretrained checkpoint SHA256 mismatch: {path}')
    return path


def _normalize_all_model_names(model_names):
    if isinstance(model_names, dict):
        resolved = {}
        for raw_k, name in model_names.items():
            parsed = int(raw_k) if isinstance(raw_k, str) and raw_k.lstrip('-').isdigit() else raw_k
            cid = require_number(parsed, 'model_class_id', min_val=0, integer=True)
            resolved[cid] = str(name)
        return resolved
    if isinstance(model_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(model_names)}
    return {}


def _resolve_allowed_class_map(model_names, allowed_classes, *, allow_custom_exam_fallback=False):
    if allowed_classes is None:
        all_names = _normalize_all_model_names(model_names)
        if not all_names:
            raise ValueError('Object detector checkpoint exposes no valid classes')
        return all_names
    if not allowed_classes:
        raise ValueError('allowed_classes must contain at least one class ID')
    resolved = {}
    missing = []
    for raw_cid in allowed_classes:
        cid = require_number(raw_cid, 'allowed_class_id', min_val=0, integer=True)
        if isinstance(model_names, dict):
            name = model_names.get(cid, model_names.get(str(cid)))
        elif isinstance(model_names, (list, tuple)) and cid < len(model_names):
            name = model_names[cid]
        else:
            name = None
        if name is None:
            missing.append(cid)
        else:
            resolved[cid] = str(name)
    if not missing:
        return resolved
    if allow_custom_exam_fallback:
        all_names = _normalize_all_model_names(model_names)
        matched = {
            cid: name for cid, name in all_names.items()
            if _normalize_exam_object_name(name) in CUSTOM_EXAM_OBJECT_NAMES
        }
        has_non_person = any(_normalize_exam_object_name(name) != 'person' for name in matched.values())
        if matched and has_non_person:
            return matched
    raise ValueError(f'Object detector checkpoint missing required class ID {missing[0]}')


def resolve_object_class_ids(device_profile='exam_items', object_classes=None):
    """Resolve auxiliary object/electronic-device class IDs from a profile or explicit list."""
    if object_classes is not None:
        raw_items = (
            [part.strip() for part in object_classes.split(',') if part.strip()]
            if isinstance(object_classes, str) else list(object_classes)
        )
        if not raw_items:
            raise ValueError('object_classes must specify at least one integer class ID')
        resolved = []
        for item in raw_items:
            parsed = int(item) if isinstance(item, str) and item.lstrip('-').isdigit() else item
            cid = require_number(parsed, 'object_class_id', min_val=0, integer=True,
                                 message='object_classes must contain non-negative integer class IDs')
            if cid not in resolved:
                resolved.append(cid)
        return tuple(resolved)
    if device_profile not in COCO_DEVICE_PROFILES:
        valid = ', '.join(sorted(COCO_DEVICE_PROFILES))
        raise ValueError(f'Unknown device_profile {device_profile!r}; expected one of: {valid}')
    return COCO_DEVICE_PROFILES[device_profile]


def load_object_detector(
    weights_path=None, *, allowed_classes=COCO_OBJECT_CLASS_IDS,
    expected_sha256=None, allow_custom_exam_fallback=False,
):
    """Opt-in CPU loader for auxiliary local object detector (e.g. COCO person/cell phone or custom exam weights)."""
    target = DEFAULT_PRETRAINED_YOLO11N if weights_path is None else weights_path
    path = _resolve_local_pt_file(target, expected_sha256=expected_sha256)
    with offline():
        model = backend()(str(path), task='detect')
        if model.task != 'detect':
            raise ValueError('Auxiliary object detector must be a detection model')
        class_map = _resolve_allowed_class_map(
            model.names, allowed_classes, allow_custom_exam_fallback=allow_custom_exam_fallback,
        )
        model.to('cpu')
        if next(model.model.parameters()).device.type != 'cpu':
            raise RuntimeError('Object detector checkpoint must load onto CPU')
    return model, path, class_map


def load_pretrained_backbone(weights_path, *, expected_sha256=None):
    """Opt-in CPU loader for verified local pretrained transfer-learning initialization weights."""
    path = _resolve_local_pt_file(weights_path, expected_sha256=expected_sha256)
    with offline():
        model = backend()(str(path), task='detect')
        if model.task != 'detect':
            raise ValueError('Pretrained backbone checkpoint must be a detection model')
        model.to('cpu')
        if next(model.model.parameters()).device.type != 'cpu':
            raise RuntimeError('Pretrained backbone checkpoint must load onto CPU')
    return model, path
