"""Unified, dataset-agnostic authorized CPU fine-tune experiment runner.

Importing this module performs no filesystem writes, config mutations, or heavy ML imports.
"""
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
import argparse
import csv
import json
import shutil
import traceback

from core.runtime import (
    CODE_RUNS_DIR,
    NAMES,
    WORKSPACE_ROOT,
    atomic_write_bytes,
    atomic_write_json,
    check_names,
    is_nonempty_str,
    is_valid_sha256,
    new_run,
    offline,
    on_e,
    read_json,
    require_number,
    run_cli,
    setup,
    sha256,
    write_json,
)
from core import evaluation
from core import models
from core.dataset import images_in_split
from core.quality_gate import evaluate_quality_gate
from core.train_monitor import training_lifecycle_lock
from scripts import train

DEFAULT_ROOT = WORKSPACE_ROOT
_COMPARISON_METRIC_KEYS = (
    'checkpoint', 'sha256', 'data_yaml', 'precision', 'recall',
    'mAP50', 'mAP50_95', 'per_class', 'config',
)
_OPTIONAL_FLOAT_HPARAMS = ('scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'lrf')
_OVERRIDE_KEYS = (
    'batch', 'nbs', 'lr0', 'warmup_bias_lr', 'warmup_epochs', 'freeze',
    'scale', 'translate', 'hsv_h', 'hsv_s', 'hsv_v', 'lrf',
)
_OPT_IN_MOSAIC_KEYS = ('mosaic', 'close_mosaic', 'erasing', 'cos_lr', 'weight_decay')
_HPARAM_LOG_KEYS = _OVERRIDE_KEYS + ('imgsz', 'threads')


def validate_inference_section(inference):
    """Validate optional non-training inference settings in project.json."""
    if not isinstance(inference, dict):
        raise ValueError('Project config inference section must be a JSON object')
    if 'imgsz' in inference:
        imgsz = require_number(inference['imgsz'], 'imgsz', min_val=32, integer=True,
                               message='Invalid project config inference.imgsz')
        if imgsz % 32 != 0:
            raise ValueError('Invalid project config inference.imgsz')
    if 'conf' in inference:
        require_number(inference['conf'], 'conf', min_val=0, max_val=1,
                       min_inclusive=False, max_inclusive=False,
                       message='Invalid project config inference.conf')
    if 'iou' in inference:
        require_number(inference['iou'], 'iou', min_val=0, max_val=1, min_inclusive=False,
                       message='Invalid project config inference.iou')
    if 'max_det' in inference:
        require_number(inference['max_det'], 'max_det', min_val=1, integer=True,
                       message='Invalid project config inference.max_det')


def validate_project_safety_invariants(cfg):
    """Validate locked CPU/safety flags common to live and snapshot project.json checks."""
    if cfg.get('device') != 'cpu':
        raise ValueError('CPU-only project: device must be cpu')
    threads = require_number(cfg.get('threads'), 'threads', min_val=1, max_val=4, integer=True,
                             message='CPU thread budget must be an integer between 1 and 4')
    require_number(cfg.get('workers', 0), 'workers', min_val=0, max_val=0, integer=True,
                   message='workers=0 and amp=False are mandatory')
    if cfg.get('amp') is not False:
        raise ValueError('workers=0 and amp=False are mandatory')
    if cfg.get('external_pretrained_allowed') is not False:
        raise ValueError('External pretrained assets are prohibited')
    if cfg.get('training_enabled') is not False:
        raise ValueError('training_enabled must be false before starting; inspect interrupted-session flags')
    if cfg.get('dataset_materialization_enabled', False) is not False:
        raise ValueError('dataset_materialization_enabled must be false before starting; inspect interrupted-session flags')
    return threads


def validate_live_project_config(config_path):
    """Validate live project.json safety invariants instead of a frozen historical snapshot."""
    cfg_file = on_e(config_path)
    if not cfg_file.is_file():
        raise FileNotFoundError(f'Project config not found: {cfg_file}')
    raw_bytes = cfg_file.read_bytes()
    try:
        cfg = json.loads(raw_bytes.decode('utf-8-sig'))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'Invalid project.json {cfg_file}: {exc}') from exc
    if not isinstance(cfg, dict):
        raise ValueError('project.json must contain a JSON object')

    validate_project_safety_invariants(cfg)
    selected_model = cfg.get('selected_model')
    if not is_nonempty_str(selected_model):
        raise ValueError('selected_model is missing or invalid in project.json')
    selected_path = on_e(selected_model)
    if not selected_path.is_file():
        raise FileNotFoundError(f'Selected checkpoint not found: {selected_path}')

    selected_sha = cfg.get('selected_sha256')
    if not is_valid_sha256(selected_sha):
        raise ValueError('selected_sha256 is missing or invalid in project.json')
    if sha256(selected_path) != selected_sha:
        raise ValueError('selected_sha256 in project.json does not match selected_model bytes on disk')

    if 'inference' in cfg:
        validate_inference_section(cfg['inference'])
    return raw_bytes, cfg


def derive_dataset_provenance_summary(data_yaml, plan=None):
    """Derive approval_method and dataset-local limitations from manifest.json and plan['data_gate']."""
    manifest_path = Path(data_yaml).parent / 'manifest.json'
    rows, manifest_sha = [], None
    if manifest_path.is_file():
        manifest_sha = sha256(manifest_path)
        loaded = read_json(manifest_path)
        if isinstance(loaded, list):
            rows = loaded

    human_records = batch_records = rebox_flags = orientation_flags = 0
    blocker_counts = Counter()
    for row in rows:
        if not isinstance(row, dict):
            continue
        if row.get('review_decision'):
            human_records += 1
        elif row.get('review_batch_file'):
            batch_records += 1
        if row.get('rebox_required') is True:
            rebox_flags += 1
        ori = row.get('orientation_flag')
        if is_nonempty_str(ori) and not ori.startswith(('ok_', 'not_applicable')):
            orientation_flags += 1
        if isinstance(row.get('review_blockers'), list):
            for item in row['review_blockers']:
                if is_nonempty_str(item):
                    blocker_counts[item.strip()] += 1

    if human_records and batch_records:
        approval_method = 'mixed'
    elif human_records:
        approval_method = 'human_reviewed'
    elif batch_records:
        approval_method = 'explicit_user_batch_confirmation'
    else:
        approval_method = 'unverified'

    gate = (plan or {}).get('data_gate') or {}
    checks = dict(gate.get('checks') or {})
    scene_verified = checks.get('scene_group_independence_verified')
    limitations = {
        'dataset_manifest': str(manifest_path) if manifest_path.is_file() else None,
        'dataset_manifest_sha256': manifest_sha,
        'approval_method': approval_method,
        'human_reviewed_records': human_records,
        'batch_confirmed_records': batch_records,
        'scene_group_independence_verified': scene_verified,
        'recording_session_independence_verified': scene_verified,
        'data_gate_checks': checks,
        'data_gate_scope': gate.get('scope'),
        'source_rebox_flags_carried_forward': rebox_flags,
        'source_orientation_flags_carried_forward': orientation_flags,
        'review_blocker_counts': dict(sorted(blocker_counts.items())),
        'validation_scope': 'model-selection validation; not independent final test',
    }
    return {
        'approval_method': approval_method,
        'dataset_manifest_sha256': manifest_sha,
        'limitations': limitations,
    }


def collect_effective_hyperparameters(plan, *, threads):
    """Build complete effective hyperparameter summary for status.json and ACTUAL_TRAINING_KWARGS.json."""
    settings = dict((plan or {}).get('settings') or {})
    summary = {
        'batch': settings.get('batch'),
        'nbs': settings.get('nbs', 4),
        'lr0': float(settings.get('lr0', 0.0003)),
        'warmup_bias_lr': float(settings.get('warmup_bias_lr', 0.0)),
        'warmup_epochs': float(settings.get('warmup_epochs', 1.0)),
        'freeze': settings.get('freeze', None),
        'imgsz': settings.get('imgsz'),
        'threads': threads,
        'epochs_max': (plan or {}).get('epochs_max'),
        'patience': (plan or {}).get('patience'),
        'overrides': dict((plan or {}).get('overrides') or {}),
        'external_pretrained_used': bool((plan or {}).get('external_pretrained_used', False)),
        'init_weights': (plan or {}).get('init_weights'),
        'init_weights_sha256': (plan or {}).get('init_weights_sha256'),
        'allow_mosaic': bool((plan or {}).get('allow_mosaic', False)),
        'mosaic': float(settings.get('mosaic', 0.0)),
        'close_mosaic': settings.get('close_mosaic'),
        'erasing': float(settings['erasing']) if settings.get('erasing') is not None else None,
        'cos_lr': settings.get('cos_lr'),
        'weight_decay': float(settings['weight_decay']) if settings.get('weight_decay') is not None else None,
    }
    for key in _OPTIONAL_FLOAT_HPARAMS:
        val = settings.get(key)
        summary[key] = float(val) if val is not None else None
    return summary


def lock_outputs_dir(root=None):
    resolved_root = Path(DEFAULT_ROOT if root is None else root).resolve()
    return CODE_RUNS_DIR if resolved_root == WORKSPACE_ROOT.resolve() else resolved_root / '01_code/outputs'


def registry_path(root=None):
    resolved_root = Path(DEFAULT_ROOT if root is None else root).resolve()
    default_registry = (WORKSPACE_ROOT / '01_code/config/trained_models.json').resolve()
    configured = Path(models.INTERNAL_REGISTRY).resolve()
    if configured != default_registry or resolved_root == WORKSPACE_ROOT.resolve():
        return configured
    return resolved_root / '01_code/config/trained_models.json'


def write_status_update(state_path, state, **changes):
    state.update(changes)
    state['updated_utc'] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(state_path, state)
    print(json.dumps(changes, ensure_ascii=True), flush=True)


def register_candidate(
    path, *, attempt_dir, data_yaml, parent_sha256, root=None,
    external_pretrained_used=False, init_weights_path=None, init_weights_sha256=None,
):
    """Validate candidate checkpoint loadability/5-class schema on CPU and register without promoting."""
    with offline():
        model = models.backend()(str(path), task='detect')
        model.to('cpu')
        check_names(model.names)
        if model.model.yaml.get('nc') != 5:
            raise ValueError('Trained checkpoint class count mismatch')
    entry = {
        'id': Path(attempt_dir).name, 'path': str(path), 'sha256': sha256(path),
        'bytes': Path(path).stat().st_size, 'loadable': True, 'compatible': True,
        'task': 'detect', 'nc': 5, 'names': list(NAMES),
        'origin': 'external_pretrained_transfer_learning' if external_pretrained_used else 'internal_checkpoint_fine_tuning',
        'parent_sha256': parent_sha256,
        'dataset': str(data_yaml),
        'validation_scope': 'model-selection validation; not independent final test',
        'quality_status': 'PENDING_EVALUATION', 'quality_passed': None, 'release_approved': False,
    }
    if external_pretrained_used:
        entry['external_pretrained_used'] = True
        entry['init_weights_path'] = str(init_weights_path) if init_weights_path else None
        entry['init_weights_sha256'] = init_weights_sha256
    target = registry_path(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        shutil.copy2(target, Path(attempt_dir) / 'trained_models_registry_before.json')
        entries = read_json(target)
    else:
        entries = []
    if not isinstance(entries, list):
        raise ValueError('Internal trained-model registry must be a list')
    if not any(isinstance(e, dict) and e.get('sha256') == entry['sha256'] for e in entries):
        entries.append(entry)
    atomic_write_json(target, entries)
    return entry


def update_candidate_quality_metadata(candidate_sha256, *, quality_decision, quality_decision_path, root=None):
    """Record quality-gate fields on the registered candidate without touching selected_model."""
    target = registry_path(root)
    if not target.is_file():
        return None
    entries = read_json(target)
    if not isinstance(entries, list):
        raise ValueError('Internal trained-model registry must be a list')
    updated_entry = None
    for entry in entries:
        if isinstance(entry, dict) and entry.get('sha256') == candidate_sha256:
            entry['quality_status'] = quality_decision['quality_state']
            entry['quality_passed'] = quality_decision['quality_passed']
            entry['release_approved'] = quality_decision['release_approved']
            entry['requires_manager_review'] = quality_decision['requires_manager_review']
            entry['quality_decision_path'] = str(quality_decision_path)
            updated_entry = entry
            break
    if updated_entry is not None:
        atomic_write_json(target, entries)
    return updated_entry


@contextmanager
def temporary_training_config(config_path, original_bytes, lease, status_cb):
    """Atomically enable training flags in project.json and restore original bytes unless externally edited."""
    enabled_hash = None
    try:
        enabled_cfg = json.loads(original_bytes.decode('utf-8-sig'))
        enabled_cfg['training_enabled'] = True
        enabled_cfg['dataset_materialization_enabled'] = True
        atomic_write_json(config_path, enabled_cfg, tmp_suffix='.json.training.tmp')
        enabled_hash = sha256(config_path)
        lease.update_phase('training_preflight')
        status_cb(phase='training_preflight', enabled_config_sha256=enabled_hash)
        yield enabled_hash
    finally:
        try:
            lease.update_phase('config_restore')
        except RuntimeError as lock_exc:
            status_cb(lock_ownership_intact=False, lock_restore_warning=str(lock_exc))
        if enabled_hash and sha256(config_path) == enabled_hash:
            atomic_write_bytes(config_path, original_bytes, tmp_suffix='.json.restore.tmp')
            status_cb(config_restored=True)
        elif enabled_hash:
            status_cb(config_restored=False, config_restore_reason='Config changed externally, preserving that change')


def collect_and_register_candidate(
    training_run, plan, *, attempt_dir, data_yaml, train_count, parent_sha256, lease, status_cb, root=None,
):
    """Verify training output, copy/register candidate checkpoint, and record pre-eval validation status."""
    resolved_root = Path(DEFAULT_ROOT if root is None else root)
    training_run = Path(training_run)
    best = training_run / 'fit/weights/best.pt'
    if not best.is_file():
        raise FileNotFoundError('Training completed without best.pt')
    for file_path, expected in plan['data_gate']['frozen_inputs'].items():
        if sha256(file_path) != expected:
            raise RuntimeError('Training input changed: ' + file_path)

    lease.update_phase('post_train_register', run_dir=training_run)
    candidate = resolved_root / '01_code/models' / f'finetuned_{train_count}_{training_run.name}.pt'
    if candidate.exists():
        raise FileExistsError('Refusing to overwrite candidate checkpoint')
    candidate.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, candidate)
    entry = register_candidate(
        candidate, attempt_dir=attempt_dir, data_yaml=data_yaml,
        parent_sha256=parent_sha256, root=resolved_root,
        external_pretrained_used=bool(plan.get('external_pretrained_used', False)),
        init_weights_path=plan.get('init_weights'),
        init_weights_sha256=plan.get('init_weights_sha256'),
    )
    with (training_run / 'fit/results.csv').open(encoding='utf-8-sig') as f:
        epochs_completed = len(list(csv.DictReader(f)))

    lease.update_phase('post_train_evaluate', run_dir=training_run)
    status_cb(
        phase='trained_model_validation', training_completed=True, execution_completed=False,
        checkpoint_compatible=bool(entry.get('loadable') and entry.get('compatible')),
        training_run=str(training_run), best_checkpoint=str(best),
        candidate_checkpoint=str(candidate), candidate_sha256=entry['sha256'],
        epochs_completed=epochs_completed,
    )
    return candidate, entry, epochs_completed


def evaluate_and_record_quality(
    candidate, entry, *, baseline, baseline_path, data_yaml, attempt_dir, training_run,
    meta, provenance, initial_cfg, lease, status_cb, root=None,
    extra_comparison=None, extra_status=None,
    write_json_fn=None, evaluate_quality_gate_fn=None,
):
    """Evaluate candidate on the same dataset, emit comparison/quality artifacts, and finalize status."""
    write_json_fn = write_json if write_json_fn is None else write_json_fn
    evaluate_quality_gate_fn = evaluate_quality_gate if evaluate_quality_gate_fn is None else evaluate_quality_gate_fn
    result_run, result = evaluation.evaluate(data_yaml, weights=candidate)
    result_run = Path(result_run)
    comparison = {
        'baseline': {k: baseline[k] for k in _COMPARISON_METRIC_KEYS},
        'finetuned': {k: result[k] for k in _COMPARISON_METRIC_KEYS},
        'evaluation_scope': provenance['evaluation_scope'],
        'train_images': meta['train_images'],
        'validation_images': meta['validation_images'],
        'epochs_max': meta['epochs_max'],
        'epochs_completed': meta['epochs_completed'],
        'mAP50_change': result['mAP50'] - baseline['mAP50'],
        'mAP50_95_change': result['mAP50_95'] - baseline['mAP50_95'],
        'approval_method': provenance['approval_method'],
        'known_label_quality_flags_carried_forward': provenance['limitations'],
        **(extra_comparison or {}),
    }
    comparison_path = Path(attempt_dir) / 'MODEL_COMPARISON.json'
    write_json_fn(comparison_path, comparison)

    lease.update_phase('quality_decision', run_dir=training_run)
    quality_decision = evaluate_quality_gate_fn(
        baseline=comparison['baseline'], candidate=comparison['finetuned'],
        execution_completed=True,
        checkpoint_compatible=bool(entry.get('loadable') and entry.get('compatible')),
        selected_model=initial_cfg['selected_model'], selected_sha256=initial_cfg['selected_sha256'],
        evaluation_scope=provenance['evaluation_scope'],
        independent_test=False, explicit_human_promotion_approved=False,
        evaluation_evidence_sha256=sha256(comparison_path),
        baseline_evaluation_result_sha256=sha256(baseline_path),
        candidate_evaluation_result_sha256=sha256(result_run / 'result.json'),
        dataset_manifest_sha256=provenance['dataset_manifest_sha256'],
    )
    quality_decision_path = Path(attempt_dir) / 'QUALITY_DECISION.json'
    write_json_fn(quality_decision_path, quality_decision)
    update_candidate_quality_metadata(
        entry['sha256'], quality_decision=quality_decision,
        quality_decision_path=quality_decision_path, root=root,
    )
    status_cb(
        phase='completed',
        execution_completed=quality_decision['execution_completed'],
        checkpoint_compatible=quality_decision['checkpoint_compatible'],
        quality_passed=quality_decision['quality_passed'],
        quality_state=quality_decision['quality_state'],
        requires_manager_review=quality_decision['requires_manager_review'],
        release_approved=quality_decision['release_approved'],
        promotion_blocked=quality_decision['promotion_blocked'],
        selected_model_unchanged=quality_decision['selected_model_unchanged'],
        quality_decision_file=str(quality_decision_path),
        new_validation_result=str(result_run / 'result.json'),
        finetuned_mAP50=result['mAP50'], finetuned_mAP50_95=result['mAP50_95'],
        **(extra_status or {}),
    )
    return comparison_path, quality_decision_path, quality_decision


def _validate_expected_counts(expect_train_images, expect_val_images):
    for val, name in ((expect_train_images, 'expect_train_images'), (expect_val_images, 'expect_val_images')):
        if val is not None:
            require_number(val, name, min_val=1, integer=True, message=f'{name} must be a positive integer')


def _count_and_verify_splits(data_yaml, expect_train_images, expect_val_images):
    train_count = len(images_in_split(data_yaml, 'train'))
    val_count = len(images_in_split(data_yaml, 'val'))
    if expect_train_images is not None and train_count != expect_train_images:
        raise ValueError(f'Expected {expect_train_images} train images; got {train_count}')
    if expect_val_images is not None and val_count != expect_val_images:
        raise ValueError(f'Expected {expect_val_images} validation images; got {val_count}')
    return train_count, val_count


def _build_plan(
    data_yaml, epochs, patience, overrides, *,
    init_weights=None, allow_external_pretrained=False, allow_mosaic=False,
):
    kw = {}
    if overrides:
        kw['overrides'] = overrides
    if init_weights is not None or allow_external_pretrained:
        kw['init_weights'] = init_weights
        kw['allow_external_pretrained'] = allow_external_pretrained
    if allow_mosaic is not False:
        kw['allow_mosaic'] = allow_mosaic
    return train.build_training_plan(data_yaml, epochs=epochs, patience=patience, **kw)


def preflight_experiment(
    *, data, epochs=30, patience=5, expect_train_images=None, expect_val_images=None, overrides=None, root=None,
    init_weights=None, allow_external_pretrained=False, allow_mosaic=False,
):
    """Validate live project config, dataset gate, split counts, and hyperparameters without training."""
    resolved_root = Path(DEFAULT_ROOT if root is None else root)
    data_yaml = on_e(data)
    _validate_expected_counts(expect_train_images, expect_val_images)
    _, live_cfg = validate_live_project_config(resolved_root / '01_code/config/project.json')
    clean_overrides = dict(overrides) if overrides else None
    plan = _build_plan(
        data_yaml, epochs, patience, clean_overrides,
        init_weights=init_weights, allow_external_pretrained=allow_external_pretrained,
        allow_mosaic=allow_mosaic,
    )
    train_count, val_count = _count_and_verify_splits(data_yaml, expect_train_images, expect_val_images)
    return {
        'data_yaml': data_yaml, 'plan': plan, 'live_cfg': live_cfg,
        'train_images': train_count, 'validation_images': val_count,
        'provenance': derive_dataset_provenance_summary(data_yaml, plan),
        'hyperparameters': collect_effective_hyperparameters(plan, threads=live_cfg['threads']),
    }


def _preflight_and_baseline(
    lease, status_cb, config_path, data_yaml, epochs, patience, expect_train, expect_val, overrides,
    *, init_weights=None, allow_external_pretrained=False, allow_mosaic=False,
):
    status_cb(
        phase='preflight', pid=lease.pid, pid_create_time=lease.pid_create_time,
        lock_path=str(lease.lock_path), lock_owner_id=lease.owner_id,
    )
    original_bytes, initial_cfg = validate_live_project_config(config_path)
    preflight_plan = _build_plan(
        data_yaml, epochs, patience, overrides,
        init_weights=init_weights, allow_external_pretrained=allow_external_pretrained,
        allow_mosaic=allow_mosaic,
    )
    train_count, val_count = _count_and_verify_splits(data_yaml, expect_train, expect_val)
    hparams = collect_effective_hyperparameters(preflight_plan, threads=initial_cfg['threads'])

    lease.update_phase('baseline_reference_check')
    status_cb(
        phase='baseline_reference_check', train_images=train_count, validation_images=val_count,
        hyperparameters=hparams,
        external_pretrained_used=hparams['external_pretrained_used'],
        init_weights_sha256=hparams['init_weights_sha256'],
        allow_mosaic=hparams['allow_mosaic'],
        **{k: hparams[k] for k in _HPARAM_LOG_KEYS},
    )
    baseline_run, baseline = evaluation.evaluate(data_yaml)
    baseline_path = Path(baseline_run) / 'result.json'
    if baseline['data_yaml'] != str(data_yaml) or baseline['sha256'] != initial_cfg['selected_sha256']:
        raise ValueError('Baseline evaluation differs from current dataset or selected checkpoint')
    status_cb(baseline_result=str(baseline_path), baseline_mAP50=baseline['mAP50'], baseline_mAP50_95=baseline['mAP50_95'])
    return original_bytes, initial_cfg, train_count, val_count, baseline_path, baseline


def _train_and_finalize(
    lease, attempt_dir, status_cb, *, data_yaml, epochs, patience, overrides,
    keep_staged_inputs, train_count, val_count, initial_cfg, baseline_path, baseline, root,
    init_weights=None, allow_external_pretrained=False, allow_mosaic=False,
):
    plan = _build_plan(
        data_yaml, epochs, patience, overrides,
        init_weights=init_weights, allow_external_pretrained=allow_external_pretrained,
        allow_mosaic=allow_mosaic,
    )
    write_json(attempt_dir / 'EXECUTION_PLAN.json', plan)
    effective_hparams = collect_effective_hyperparameters(plan, threads=initial_cfg['threads'])
    kwargs_record = {
        **train.training_kwargs(plan, attempt_dir),
        **{k: effective_hparams[k] for k in _HPARAM_LOG_KEYS},
        'external_pretrained_used': effective_hparams['external_pretrained_used'],
        'init_weights_sha256': effective_hparams['init_weights_sha256'],
        'allow_mosaic': effective_hparams['allow_mosaic'],
    }
    write_json(attempt_dir / 'ACTUAL_TRAINING_KWARGS.json', kwargs_record)

    lease.update_phase('training')
    status_cb(
        phase='training', training_started_utc=datetime.now(timezone.utc).isoformat(),
        actual_training_kwargs_file=str(attempt_dir / 'ACTUAL_TRAINING_KWARGS.json'),
        external_pretrained_used=effective_hparams['external_pretrained_used'],
        init_weights_sha256=effective_hparams['init_weights_sha256'],
        allow_mosaic=effective_hparams['allow_mosaic'],
    )
    training_run, _ = train.execute_training(
        plan, authorized=True, lock_lease=lease, isolate_inputs=True, keep_staged_inputs=keep_staged_inputs,
    )
    candidate, entry, epochs_completed = collect_and_register_candidate(
        training_run, plan, attempt_dir=attempt_dir, data_yaml=data_yaml,
        train_count=train_count, parent_sha256=initial_cfg['selected_sha256'],
        lease=lease, status_cb=status_cb, root=root,
    )
    provenance = derive_dataset_provenance_summary(data_yaml, plan)
    provenance['evaluation_scope'] = f'same frozen {val_count}-image model-selection validation; not independent final test'
    meta = {
        'train_images': train_count, 'validation_images': val_count,
        'epochs_max': epochs, 'epochs_completed': epochs_completed,
    }
    evaluate_and_record_quality(
        candidate, entry, baseline=baseline, baseline_path=baseline_path, data_yaml=data_yaml,
        attempt_dir=attempt_dir, training_run=Path(training_run), meta=meta, provenance=provenance,
        initial_cfg=initial_cfg, lease=lease, status_cb=status_cb, root=root,
        extra_comparison={
            'hyperparameters': effective_hparams,
            'external_pretrained_used': effective_hparams['external_pretrained_used'],
            'init_weights_sha256': effective_hparams['init_weights_sha256'],
            'allow_mosaic': effective_hparams['allow_mosaic'],
        },
        extra_status={
            'approval_method': provenance['approval_method'],
            'model_comparison_file': str(attempt_dir / 'MODEL_COMPARISON.json'),
        },
    )


def execute_experiment(
    *, data, epochs=30, patience=5, expect_train_images=None, expect_val_images=None,
    overrides=None, keep_staged_inputs=False, root=None,
    init_weights=None, allow_external_pretrained=False, allow_mosaic=False,
):
    """Run the full authorized fine-tuning, same-dataset baseline/candidate eval, and quality-gate lifecycle."""
    resolved_root = Path(DEFAULT_ROOT if root is None else root)
    data_yaml = on_e(data)
    _validate_expected_counts(expect_train_images, expect_val_images)
    clean_overrides = dict(overrides) if overrides else None

    attempt_dir = Path(new_run('finetune_experiment'))
    state_path = attempt_dir / 'status.json'
    state = {
        'phase': 'starting', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'data_yaml': str(data_yaml), 'train_images': None, 'validation_images': None,
        'epochs_max': epochs, 'patience': patience, 'training_completed': False,
        'execution_completed': False, 'quality_passed': None, 'release_approved': False,
        'resume': False, 'runner': 'scripts.run_finetune_experiment',
        'external_pretrained_used': bool(allow_external_pretrained and init_weights is not None),
        'init_weights_sha256': None,
        'allow_mosaic': bool(allow_mosaic),
    }
    status_cb = partial(write_status_update, state_path, state)
    print('Experiment output: ' + str(attempt_dir), flush=True)
    status_cb(phase='starting')

    config_path = resolved_root / '01_code/config/project.json'
    lock_dir = lock_outputs_dir(resolved_root)
    lock_dir.mkdir(parents=True, exist_ok=True)
    try:
        with training_lifecycle_lock(
            lock_dir, entrypoint='scripts.run_finetune_experiment',
            phase='preflight', attempt_dir=attempt_dir, data_yaml=data_yaml,
        ) as lease:
            original_bytes, initial_cfg, train_count, val_count, baseline_path, baseline = _preflight_and_baseline(
                lease, status_cb, config_path, data_yaml, epochs, patience,
                expect_train_images, expect_val_images, clean_overrides,
                init_weights=init_weights, allow_external_pretrained=allow_external_pretrained,
                allow_mosaic=allow_mosaic,
            )
            with temporary_training_config(config_path, original_bytes, lease, status_cb):
                _train_and_finalize(
                    lease, attempt_dir, status_cb, data_yaml=data_yaml, epochs=epochs, patience=patience,
                    overrides=clean_overrides, keep_staged_inputs=keep_staged_inputs,
                    train_count=train_count, val_count=val_count, initial_cfg=initial_cfg,
                    baseline_path=baseline_path, baseline=baseline, root=resolved_root,
                    init_weights=init_weights, allow_external_pretrained=allow_external_pretrained,
                    allow_mosaic=allow_mosaic,
                )
    except BaseException as exc:
        status_cb(
            phase='failed', execution_completed=False, release_approved=False,
            error=repr(exc), traceback=traceback.format_exc(),
        )
        raise
    return attempt_dir


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, help='Reviewed dataset YAML inside 04_datasets/clean')
    parser.add_argument('--epochs', type=int, default=30, help='Maximum training epochs (default: 30)')
    parser.add_argument('--patience', type=int, default=5, help='Early stopping patience (default: 5)')
    parser.add_argument('--expect-train-images', type=int, default=None, help='Optional expected train image count')
    parser.add_argument('--expect-val-images', type=int, default=None, help='Optional expected val image count')
    parser.add_argument('--batch', type=int, default=None, help='Override fine-tune batch size (1..8)')
    parser.add_argument('--nbs', type=int, default=None, help='Override nominal batch size (1..64)')
    parser.add_argument('--lr0', type=float, default=None, help='Override initial learning rate (0, 0.01]')
    parser.add_argument('--warmup-bias-lr', type=float, default=None, help='Override warmup bias lr [0, lr0]')
    parser.add_argument('--warmup-epochs', type=float, default=None, help='Override warmup epochs [0, 5]')
    parser.add_argument('--freeze', type=int, default=None, help='Override frozen backbone layers (0..11)')
    parser.add_argument('--scale', type=float, default=None, help='Override image scale augmentation [0.0, 0.9]')
    parser.add_argument('--translate', type=float, default=None, help='Override translate augmentation [0.0, 0.5]')
    parser.add_argument('--hsv-h', type=float, default=None, help='Override HSV hue augmentation [0.0, 1.0]')
    parser.add_argument('--hsv-s', type=float, default=None, help='Override HSV saturation augmentation [0.0, 1.0]')
    parser.add_argument('--hsv-v', type=float, default=None, help='Override HSV value augmentation [0.0, 1.0]')
    parser.add_argument('--lrf', type=float, default=None, help='Override final LR factor (0.0, 1.0]')
    parser.add_argument('--init-weights', default=None, help='Optional local pretrained .pt on E: (requires --allow-external-pretrained)')
    parser.add_argument('--allow-external-pretrained', action='store_true', help='Explicit opt-in to initialize from verified local pretrained weights')
    parser.add_argument('--allow-mosaic', action='store_true', help='Explicit opt-in to allow bounded mosaic/erasing/cos_lr/weight_decay (fliplr=0.0 stays locked)')
    parser.add_argument('--mosaic', type=float, default=None, help='Override mosaic probability [0.0, 0.5] (requires --allow-mosaic)')
    parser.add_argument('--close-mosaic', type=int, default=None, help='Disable mosaic for final N epochs (>= 0, requires --allow-mosaic)')
    parser.add_argument('--erasing', type=float, default=None, help='Override random erasing probability [0.0, 0.5] (requires --allow-mosaic)')
    parser.add_argument('--cos-lr', action='store_true', default=None, help='Enable cosine LR schedule (requires --allow-mosaic)')
    parser.add_argument('--weight-decay', type=float, default=None, help='Override optimizer weight decay [0.0, 0.1] (requires --allow-mosaic)')
    parser.add_argument('--keep-staged-inputs', action='store_true', help='Retain _training_runtime staged copy after run')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Preflight check only; no training and no config mutation')
    mode.add_argument('--execute', action='store_true', help='Run full authorized fine-tuning, evaluation, and quality gate')
    return parser


def _extract_overrides(args):
    keys = _OVERRIDE_KEYS + _OPT_IN_MOSAIC_KEYS
    overrides = {k: getattr(args, k, None) for k in keys if getattr(args, k, None) is not None}
    return overrides or None


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup()
    common = dict(
        data=args.data, epochs=args.epochs, patience=args.patience,
        expect_train_images=args.expect_train_images, expect_val_images=args.expect_val_images,
        overrides=_extract_overrides(args), root=DEFAULT_ROOT,
        init_weights=args.init_weights, allow_external_pretrained=args.allow_external_pretrained,
        allow_mosaic=args.allow_mosaic,
    )
    if args.execute:
        attempt_dir = execute_experiment(**common, keep_staged_inputs=args.keep_staged_inputs)
        print(f'Experiment completed: {attempt_dir}', flush=True)
        return 0

    preflight = preflight_experiment(**common)
    out_dir = Path(new_run('train_plan'))
    write_json(out_dir / 'plan.json', {
        'plan': preflight['plan'], 'train_images': preflight['train_images'],
        'validation_images': preflight['validation_images'],
        'approval_method': preflight['provenance']['approval_method'],
        'limitations': preflight['provenance']['limitations'],
        'hyperparameters': preflight['hyperparameters'],
    })
    print(
        f"Train={preflight['train_images']}; val={preflight['validation_images']}; "
        f"max epochs={args.epochs}; patience={args.patience}; "
        f"approval_method={preflight['provenance']['approval_method']}",
        flush=True,
    )
    print(f'CHECK PASSED; no training started. {out_dir / "plan.json"}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
