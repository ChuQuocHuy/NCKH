"""Plan internal-checkpoint fine-tuning. CLI execution stays locked in this phase."""
import argparse
from core.runtime import HOME, run_cli, load_config, on_e, new_run, write_json, sha256, offline
from core.models import checkpoint_path, load_model
from core.dataset import training_data_gate

def build_training_plan(data=None, epochs=None, patience=None):
    cfg = load_config('fine_tune_plan')
    if epochs is not None and (type(epochs) is not int or epochs < 1):
        raise ValueError('epochs must be a positive integer')
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError('patience must be a positive integer')
    path = checkpoint_path()
    plan = {'mode': 'plan_only', 'training_started': False, 'checkpoint': str(path),
            'checkpoint_sha256': sha256(path), 'data': str(on_e(data)) if data else None,
            'epochs_max': epochs, 'patience': patience, 'settings': cfg,
            'data_gate': training_data_gate(on_e(data)) if data else None}
    return plan

def training_kwargs(plan, run):
    if not (plan.get('data_gate') or {}).get('passed'):
        raise ValueError('Reviewed five-class training dataset required')
    if not plan.get('epochs_max') or not plan.get('patience'):
        raise ValueError('Explicit positive epochs and patience are required')
    cfg = load_config('fine_tune_plan')
    return {'data': plan['data'], 'epochs': plan['epochs_max'], 'patience': plan['patience'],
            'imgsz': cfg['imgsz'], 'batch': cfg['batch'], 'device': 'cpu', 'workers': 0,
            'amp': False, 'cache': False, 'pretrained': False, 'fliplr': 0.0, 'flipud': 0.0,
            'mosaic': 0.0, 'mixup': 0.0, 'resume': False, 'seed': 42, 'deterministic': True,
            'project': str(run), 'name': 'fit', 'exist_ok': False, 'save': True,
            'optimizer': 'AdamW', 'lr0': .001, 'nbs': 4}

def execute_training(plan, *, authorized=False):
    """Future explicit gate; tests replace load_model with a fake. Never called by this CLI."""
    if authorized is not True or load_config('project').get('training_enabled') is not True:
        raise PermissionError('Training disabled by project phase')
    if plan.get('data') is None:
        raise ValueError('Training dataset required')
    fresh = build_training_plan(plan['data'], plan['epochs_max'], plan['patience'])
    if fresh != plan:
        raise ValueError('Dataset/checkpoint/plan changed since review')
    if sha256(checkpoint_path()) != plan['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    run = new_run('train')
    kwargs = training_kwargs(plan, run)
    write_json(run / 'plan.json', plan)
    with offline():
        model, path = load_model(plan['checkpoint'])
        try:
            result = model.train(**kwargs)
        finally:
            if sha256(path) != plan['checkpoint_sha256']:
                raise RuntimeError('Input checkpoint changed during fine-tuning')
    return run, result

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', help='Reviewed dataset YAML inside CLEAN/datasets; optional for an outline plan')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--patience', type=int)
    parser.add_argument('--execute', action='store_true', help='Disabled in this phase')
    args = parser.parse_args(argv)
    if args.execute:
        parser.error('Actual training is locked in this phase; --execute cannot start training')
    plan = build_training_plan(args.data, args.epochs, args.patience)
    run = new_run('train_plan')
    write_json(run / 'plan.json', plan)
    print(f'No training performed. Plan: {run / "plan.json"}')

if __name__ == '__main__':
    raise SystemExit(run_cli(main))
