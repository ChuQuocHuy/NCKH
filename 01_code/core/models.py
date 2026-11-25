"""Registered local checkpoints; exact class order, CPU, hash and offline policy."""
from pathlib import Path
from core.runtime import HOME, CLEAN_DATASETS_DIR, REPORTS_DIR, CODE_RUNS_DIR, NAMES, on_e, read_json, sha256, setup, offline, check_names
_backend_ready = False

def backend():
    global _backend_ready
    cfg = setup()
    with offline():
        import torch
        from ultralytics import YOLO, settings
        if not _backend_ready:
            torch.set_num_threads(cfg['threads'])
            if torch.get_num_interop_threads() != 2:
                torch.set_num_interop_threads(2)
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
