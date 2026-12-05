"""Plan or explicitly execute CPU fine-tuning from a registered internal checkpoint."""
import argparse
from contextvars import ContextVar
from pathlib import Path
import shutil
from core.dataset import training_data_gate
from core.models import checkpoint_path, load_model, load_pretrained_backbone
from core.runtime import (
    CODE_RUNS_DIR, load_config, new_run, offline, on_e,
    require_number, run_cli, sha256, validate_fine_tune_settings, write_json,
)
from core.train_monitor import training_lifecycle_lock

_CLI_ACTIVE_LEASE = ContextVar('_train_cli_active_lease', default=None)

ALLOWED_TRAINING_OVERRIDES = frozenset({
    'batch', 'nbs', 'lr0', 'warmup_bias_lr', 'warmup_epochs', 'freeze',
    'scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'lrf',
})
OPT_IN_MOSAIC_OVERRIDES = frozenset({'mosaic', 'close_mosaic', 'erasing', 'cos_lr', 'weight_decay'})
OPTIONAL_FLOAT_KWARGS = ('scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'lrf')


def _validate_overrides(overrides, *, allow_mosaic=False):
    if type(allow_mosaic) is not bool:
        raise ValueError('allow_mosaic must be a boolean')
    if overrides is None:
        return None
    if not isinstance(overrides, dict):
        raise ValueError('Training overrides must be a mapping')
    allowed = ALLOWED_TRAINING_OVERRIDES | (OPT_IN_MOSAIC_OVERRIDES if allow_mosaic else frozenset())
    unknown = sorted(set(overrides) - allowed)
    if unknown:
        raise ValueError(f'Unsupported or locked training overrides: {", ".join(unknown)}')
    return dict(overrides)


def _merge_fine_tune_settings(base_cfg, overrides=None, plan_settings=None, *, allow_mosaic=False):
    merged = dict(base_cfg)
    allowed = ALLOWED_TRAINING_OVERRIDES | (OPT_IN_MOSAIC_OVERRIDES if allow_mosaic else frozenset())
    if overrides is not None:
        merged.update(_validate_overrides(overrides, allow_mosaic=allow_mosaic))
    elif isinstance(plan_settings, dict):
        for key in allowed:
            if key in plan_settings:
                merged[key] = plan_settings[key]
    return validate_fine_tune_settings(merged, allow_mosaic=allow_mosaic)


def _resolve_opt_in_init_weights(init_weights, allow_external_pretrained):
    if type(allow_external_pretrained) is not bool:
        raise ValueError('allow_external_pretrained must be a boolean')
    if init_weights is None and not allow_external_pretrained:
        return None, None, False
    if init_weights is not None and allow_external_pretrained is not True:
        raise PermissionError('External pretrained initialization requires explicit --allow-external-pretrained')
    if allow_external_pretrained is True and init_weights is None:
        raise ValueError('--allow-external-pretrained requires an explicit local --init-weights .pt path on E:')
    resolved = on_e(init_weights)
    if resolved.suffix.lower() != '.pt' or not resolved.is_file():
        raise FileNotFoundError(f'Existing local .pt init weights required: {resolved}')
    return resolved, sha256(resolved), True


def build_training_plan(
    data=None, epochs=None, patience=None, overrides=None, *,
    init_weights=None, allow_external_pretrained=False, allow_mosaic=False,
):
    if type(allow_mosaic) is not bool:
        raise ValueError('allow_mosaic must be a boolean')
    base_cfg = load_config('fine_tune_plan')
    clean_overrides = _validate_overrides(overrides, allow_mosaic=allow_mosaic)
    cfg = _merge_fine_tune_settings(base_cfg, overrides=clean_overrides, allow_mosaic=allow_mosaic)
    if epochs is not None:
        require_number(epochs, 'epochs', min_val=1, integer=True, message='epochs must be a positive integer')
    if patience is not None:
        require_number(patience, 'patience', min_val=1, integer=True, message='patience must be a positive integer')
    init_path, init_sha, ext_used = _resolve_opt_in_init_weights(init_weights, allow_external_pretrained)
    path = checkpoint_path()
    plan = {
        'mode': 'plan_only', 'training_started': False, 'checkpoint': str(path),
        'checkpoint_sha256': sha256(path), 'data': str(on_e(data)) if data else None,
        'epochs_max': epochs, 'patience': patience, 'settings': cfg,
        'data_gate': training_data_gate(on_e(data)) if data else None,
    }
    if clean_overrides:
        plan['overrides'] = clean_overrides
    if allow_mosaic:
        plan['allow_mosaic'] = True
    if ext_used:
        plan['init_weights'] = str(init_path)
        plan['init_weights_sha256'] = init_sha
        plan['external_pretrained_used'] = True
    return plan


def training_kwargs(plan, run):
    if not (plan.get('data_gate') or {}).get('passed'):
        raise ValueError('Reviewed five-class training dataset required')
    if not plan.get('epochs_max') or not plan.get('patience'):
        raise ValueError('Explicit positive epochs and patience are required')
    allow_mosaic = plan.get('allow_mosaic', False)
    if type(allow_mosaic) is not bool:
        raise ValueError('allow_mosaic must be a boolean')
    cfg = _merge_fine_tune_settings(
        load_config('fine_tune_plan'), overrides=plan.get('overrides'),
        plan_settings=plan.get('settings'), allow_mosaic=allow_mosaic,
    )
    pretrained_src = plan['init_weights'] if plan.get('external_pretrained_used') else plan['checkpoint']
    kwargs = {
        'data': plan['data'], 'epochs': plan['epochs_max'], 'patience': plan['patience'],
        'imgsz': cfg['imgsz'], 'batch': cfg['batch'], 'device': 'cpu', 'workers': 0,
        'amp': False, 'cache': False, 'pretrained': pretrained_src, 'fliplr': 0.0,
        'flipud': 0.0, 'mosaic': float(cfg.get('mosaic', 0.0)) if allow_mosaic else 0.0,
        'mixup': 0.0, 'resume': False, 'seed': 42,
        'deterministic': True, 'project': str(run), 'name': 'fit', 'exist_ok': False,
        'save': True, 'optimizer': 'AdamW', 'lr0': float(cfg.get('lr0', .0003)),
        'warmup_bias_lr': float(cfg.get('warmup_bias_lr', 0.0)),
        'warmup_epochs': float(cfg.get('warmup_epochs', 1.0)),
        'nbs': cfg.get('nbs', 4), 'plots': False,
    }
    if cfg.get('freeze') is not None:
        kwargs['freeze'] = cfg['freeze']
    for opt_key in OPTIONAL_FLOAT_KWARGS:
        if opt_key in cfg:
            kwargs[opt_key] = float(cfg[opt_key])
    if allow_mosaic:
        if cfg.get('close_mosaic') is not None:
            kwargs['close_mosaic'] = int(cfg['close_mosaic'])
        if cfg.get('erasing') is not None:
            kwargs['erasing'] = float(cfg['erasing'])
        if cfg.get('cos_lr') is not None:
            kwargs['cos_lr'] = bool(cfg['cos_lr'])
        if cfg.get('weight_decay') is not None:
            kwargs['weight_decay'] = float(cfg['weight_decay'])
    return kwargs


def _stage_training_inputs(plan, run):
    """Private hash-checked copies prevent Ultralytics label caches touching frozen inputs."""
    import yaml
    from core.dataset import images_in_split, label_path
    from core.runtime import CLEAN_DATASETS_DIR, NAMES
    root = CLEAN_DATASETS_DIR / '_training_runtime' / run.name
    root.mkdir(parents=True, exist_ok=False)
    mapping = []
    for split in ('train', 'val'):
        image_dir, labels_dir = root / split / 'images', root / split / 'labels'
        image_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)
        for image in images_in_split(plan['data'], split):
            label = label_path(image)
            for src, dst in ((image, image_dir / image.name), (label, labels_dir / label.name)):
                if dst.exists():
                    raise ValueError('Staging filename collision')
                expected = plan['data_gate']['frozen_inputs'].get(str(src))
                if expected is None or sha256(src) != expected:
                    raise ValueError('Staging source is not a frozen approved input')
                shutil.copy2(src, dst)
                if sha256(dst) != expected:
                    raise RuntimeError('Training staging copy hash mismatch')
                mapping.append({'source': str(src), 'copy': str(dst), 'sha256': expected})
    target = root / 'data.yaml'
    target.write_text(yaml.safe_dump({
        'path': str(root), 'train': 'train/images', 'val': 'val/images',
        'nc': 5, 'names': dict(enumerate(NAMES)),
    }, sort_keys=False), encoding='utf-8')
    write_json(run / 'STAGED_INPUTS.json', {
        'data_yaml': str(target), 'files': mapping,
        'scope': 'Hash-identical runtime copies, not new annotations or approvals',
    })
    return target


def _cleanup_staged_training_dir(staged_root, candidate_staged_root, existed_before):
    from core.runtime import CLEAN_DATASETS_DIR
    staging_base = (CLEAN_DATASETS_DIR / '_training_runtime').resolve()
    cleanup_dir = staged_root if staged_root is not None else (candidate_staged_root if not existed_before else None)
    if (
        cleanup_dir is not None
        and cleanup_dir.exists()
        and cleanup_dir != staging_base
        and cleanup_dir.is_relative_to(staging_base)
    ):
        shutil.rmtree(cleanup_dir)


def _rebuild_fresh_plan(plan):
    kw = {}
    if plan.get('overrides'):
        kw['overrides'] = plan['overrides']
    if plan.get('external_pretrained_used'):
        kw['init_weights'] = plan.get('init_weights')
        kw['allow_external_pretrained'] = True
    if plan.get('allow_mosaic'):
        kw['allow_mosaic'] = True
    return build_training_plan(plan['data'], plan['epochs_max'], plan['patience'], **kw)


def _run_offline_model_train(plan, kwargs):
    with offline():
        if plan.get('external_pretrained_used'):
            expected_sha = plan['init_weights_sha256']
            model, path = load_pretrained_backbone(plan['init_weights'], expected_sha256=expected_sha)
        else:
            expected_sha = plan['checkpoint_sha256']
            model, path = load_model(plan['checkpoint'])
        try:
            return model.train(**kwargs)
        finally:
            if sha256(path) != expected_sha:
                raise RuntimeError('Input checkpoint changed during fine-tuning')


def execute_training(plan, *, authorized=False, lock_lease=None, isolate_inputs=False, keep_staged_inputs=False):
    """Execute only with explicit authorization, enabled config, fresh data audit, and shared lock."""
    if authorized is not True or load_config('project').get('training_enabled') is not True:
        raise PermissionError('Training disabled by project phase')
    if plan.get('data') is None:
        raise ValueError('Training dataset required')
    if _rebuild_fresh_plan(plan) != plan:
        raise ValueError('Dataset/checkpoint/plan changed since review')
    if sha256(checkpoint_path()) != plan['checkpoint_sha256']:
        raise ValueError('Selected checkpoint changed')
    effective_lease = lock_lease if lock_lease is not None else _CLI_ACTIVE_LEASE.get()
    if effective_lease is not None:
        if not hasattr(effective_lease, 'verify_ownership'):
            raise RuntimeError('Invalid training lock lease object')
        effective_lease.verify_ownership()
    run = Path(new_run('train'))
    kwargs = training_kwargs(plan, run)
    lock_dir = effective_lease.outputs_dir if effective_lease is not None else run.parent
    try:
        with training_lifecycle_lock(
            lock_dir, entrypoint='scripts.train.execute_training', phase='training',
            run_dir=run, data_yaml=plan['data'], parent_lease=effective_lease,
        ):
            write_json(run / 'plan.json', plan)
            staged_root = candidate_staged_root = None
            existed_before = False
            if isolate_inputs:
                from core.runtime import CLEAN_DATASETS_DIR
                candidate_staged_root = (CLEAN_DATASETS_DIR / '_training_runtime' / run.name).resolve()
                existed_before = candidate_staged_root.exists()
            try:
                if isolate_inputs:
                    staged_yaml = _stage_training_inputs(plan, run)
                    staged_root = staged_yaml.parent.resolve()
                    kwargs['data'] = str(staged_yaml)
                write_json(run / 'ACTUAL_TRAINING_KWARGS.json', kwargs)
                result = _run_offline_model_train(plan, kwargs)
            finally:
                if isolate_inputs and not keep_staged_inputs:
                    _cleanup_staged_training_dir(staged_root, candidate_staged_root, existed_before)
    except RuntimeError:
        if run.is_dir() and not any(run.iterdir()):
            try:
                run.rmdir()
            except OSError:
                pass
        raise
    return run, result


def _plan_from_cli_args(args):
    overrides = {
        k: getattr(args, k, None)
        for k in ('mosaic', 'close_mosaic', 'erasing', 'cos_lr', 'weight_decay')
        if getattr(args, k, None) is not None
    }
    kw = {}
    if overrides:
        kw['overrides'] = overrides
    if args.init_weights is not None or args.allow_external_pretrained:
        kw['init_weights'] = args.init_weights
        kw['allow_external_pretrained'] = args.allow_external_pretrained
    if getattr(args, 'allow_mosaic', False):
        kw['allow_mosaic'] = True
    return build_training_plan(args.data, args.epochs, args.patience, **kw)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', help='Reviewed dataset YAML inside 04_datasets/clean; optional for an outline plan')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--patience', type=int)
    parser.add_argument('--init-weights', default=None, help='Optional local pretrained .pt on E: (requires --allow-external-pretrained)')
    parser.add_argument('--allow-external-pretrained', action='store_true', help='Explicit opt-in to initialize from verified local pretrained weights')
    parser.add_argument('--allow-mosaic', action='store_true', help='Explicit opt-in to allow bounded mosaic/erasing/cos_lr/weight_decay (fliplr=0.0 stays locked)')
    parser.add_argument('--mosaic', type=float, default=None, help='Bounded mosaic probability [0.0, 0.5] (requires --allow-mosaic)')
    parser.add_argument('--close-mosaic', type=int, default=None, help='Disable mosaic for final N epochs (>= 0, requires --allow-mosaic)')
    parser.add_argument('--erasing', type=float, default=None, help='Random erasing probability [0.0, 0.5] (requires --allow-mosaic)')
    parser.add_argument('--cos-lr', action='store_true', default=None, help='Enable cosine LR schedule (requires --allow-mosaic)')
    parser.add_argument('--weight-decay', type=float, default=None, help='Optimizer weight decay [0.0, 0.1] (requires --allow-mosaic)')
    parser.add_argument('--execute', action='store_true', help='Execute only when project config enables training and the dataset passes audit')
    args = parser.parse_args(argv)
    if args.execute:
        if load_config('project').get('training_enabled') is not True:
            parser.error('Actual training is locked by project config')
        if not args.data or not args.epochs or not args.patience:
            parser.error('--execute requires --data, --epochs and --patience')
        with training_lifecycle_lock(
            CODE_RUNS_DIR, entrypoint='scripts.train.cli', phase='training_preflight', data_yaml=args.data,
        ) as lease:
            plan = _plan_from_cli_args(args)
            token = _CLI_ACTIVE_LEASE.set(lease)
            try:
                run, _ = execute_training(plan, authorized=True)
            finally:
                _CLI_ACTIVE_LEASE.reset(token)
        print(f'Training completed: {run}')
        return
    plan = _plan_from_cli_args(args)
    run = new_run('train_plan')
    write_json(run / 'plan.json', plan)
    print(f'No training performed. Plan: {run / "plan.json"}')


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
