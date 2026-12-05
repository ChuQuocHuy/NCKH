"""Run the authorized internal-checkpoint fine-tune, fixed-protocol comparison, and quality gate."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import sys
import traceback

DEFAULT_ROOT = Path('E:/Mo_Hinh_Train')
ROOT = DEFAULT_ROOT
BASE = Path(__file__).resolve().parent
RUN = None
DATA = ROOT / '04_datasets/clean/user_confirmed_1820_20261126_070836_UTC/data.yaml'
PREVIOUS = ROOT / '01_code/outputs/finetune_user_confirmed_20261126_070836_UTC'
TRAIN_IMAGE_COUNT = 1820
VALIDATION_IMAGE_COUNT = 122
EPOCHS_MAX = 30
PATIENCE = 5
CUSTOM_DATA = False
ISOLATE_INPUTS = False
if not any(p and (Path(p) / 'core' / 'runtime.py').is_file() for p in sys.path):
    sys.path.insert(0, str(ROOT / '01_code'))

from core.runtime import new_run, read_json, setup, sha256, write_json
from core import evaluation
from core import models  # noqa: F401 - monkeypatch hook for tests (test_terminal_runner patches module.models.backend)
from core.quality_gate import evaluate_quality_gate
from core.train_monitor import training_lifecycle_lock
from scripts import train
from scripts.run_finetune_experiment import (
    collect_and_register_candidate,
    derive_dataset_provenance_summary,
    evaluate_and_record_quality,
    lock_outputs_dir,
    temporary_training_config,
    validate_inference_section,
    validate_project_safety_invariants,
    write_status_update,
)

STATE = None
state = {
    'phase': 'starting', 'started_utc': datetime.now(timezone.utc).isoformat(),
    'data_yaml': str(DATA), 'train_images': 1820, 'validation_images': 122,
    'epochs_max': 30, 'patience': 5, 'training_completed': False,
}


def initialize_attempt():
    """Each invocation keeps its own plan/status; importing does not start work."""
    global RUN, STATE
    RUN = new_run('finetune_attempt')
    STATE = RUN / 'status.json'
    state.clear()
    state.update(
        phase='starting', started_utc=datetime.now(timezone.utc).isoformat(),
        data_yaml=str(DATA), train_images=TRAIN_IMAGE_COUNT, validation_images=VALIDATION_IMAGE_COUNT,
        epochs_max=EPOCHS_MAX, patience=PATIENCE, training_completed=False,
        execution_completed=False, quality_passed=None, release_approved=False,
        preparation_directory=str(BASE), resume=False,
    )
    print('Attempt output: ' + str(RUN), flush=True)
    update(phase='starting')
    return RUN


def verify_config_snapshot(original, backup):
    """Compare JSON meaning, allowing valid non-training inference/threads while retaining all security safeguards."""
    actual = json.loads(original.decode('utf-8-sig'))
    expected = json.loads(backup.decode('utf-8-sig'))
    if not isinstance(actual, dict) or not isinstance(expected, dict):
        raise ValueError('Project config must be a JSON object')
    threads = validate_project_safety_invariants(actual)
    if (
        actual.get('selected_sha256') != expected.get('selected_sha256')
        or actual.get('selected_model') != expected.get('selected_model')
    ):
        raise ValueError('Selected checkpoint identity changed since training preparation')
    expected['threads'] = threads
    if 'inference' in actual and 'inference' in expected:
        validate_inference_section(actual['inference'])
        expected['inference'] = actual['inference']
    if actual != expected:
        raise ValueError('Project config changed since training preparation; inspect interrupted-session flags before restarting')


def update(**changes):
    write_status_update(STATE, state, **changes)


def _resolve_baseline(lease, initial_cfg):
    if CUSTOM_DATA:
        lease.update_phase('baseline_validation')
        baseline_run, baseline = evaluation.evaluate(DATA)
        baseline_path = Path(baseline_run) / 'result.json'
    else:
        baseline_path = Path(read_json(PREVIOUS / 'status.json')['baseline_result'])
        baseline = read_json(baseline_path)
    if baseline['data_yaml'] != str(DATA) or baseline['sha256'] != initial_cfg['selected_sha256']:
        raise ValueError('Baseline reference differs from current data/checkpoint')
    update(
        baseline_result=str(baseline_path.parent / 'result.json'),
        baseline_mAP50=baseline['mAP50'], baseline_mAP50_95=baseline['mAP50_95'],
    )
    return baseline_path, baseline


def _resolve_provenance(plan):
    manifest_path = Path(DATA).parent / 'manifest.json'
    dataset_manifest_sha = sha256(manifest_path) if manifest_path.is_file() else None
    if CUSTOM_DATA:
        provenance = derive_dataset_provenance_summary(DATA, plan)
        return {
            'approval_method': provenance['approval_method'],
            'limitations': provenance['limitations'],
            'evaluation_scope': f'same frozen {VALIDATION_IMAGE_COUNT}-image model-selection validation; not independent final test',
            'dataset_manifest_sha256': dataset_manifest_sha,
        }
    return {
        'approval_method': 'explicit_user_batch_confirmation',
        'limitations': read_json(PREVIOUS / 'DATASET_ACCEPTANCE.json')['limitations'],
        'evaluation_scope': 'same frozen 122-image model-selection validation; not independent final test',
        'dataset_manifest_sha256': dataset_manifest_sha,
    }


def main():
    with training_lifecycle_lock(
        lock_outputs_dir(ROOT), entrypoint='run_authorized_training',
        phase='preflight', attempt_dir=RUN, data_yaml=DATA,
    ) as lease:
        update(
            phase='preflight', pid=lease.pid, pid_create_time=lease.pid_create_time,
            lock_path=str(lease.lock_path), lock_owner_id=lease.owner_id,
        )
        config_path = ROOT / '01_code/config/project.json'
        original = config_path.read_bytes()
        verify_config_snapshot(original, (BASE / 'code_backup/01_code__config__project.json').read_bytes())

        lease.update_phase('baseline_reference_check')
        plan_cfg = train.load_config('fine_tune_plan')
        initial_cfg = read_json(config_path)
        update(
            phase='baseline_reference_check',
            lr0=plan_cfg.get('lr0', 0.0003), warmup_bias_lr=plan_cfg.get('warmup_bias_lr', 0.0),
            warmup_epochs=plan_cfg.get('warmup_epochs', 1.0), threads=initial_cfg['threads'],
            batch=plan_cfg['batch'], nbs=plan_cfg.get('nbs', 4), imgsz=plan_cfg['imgsz'],
        )
        baseline_path, baseline = _resolve_baseline(lease, initial_cfg)

        with temporary_training_config(config_path, original, lease, update):
            plan = train.build_training_plan(DATA, epochs=EPOCHS_MAX, patience=PATIENCE)
            write_json(RUN / 'EXECUTION_PLAN.json', plan)
            lease.update_phase('training')
            update(phase='training', training_started_utc=datetime.now(timezone.utc).isoformat())
            execute_options = {'authorized': True, 'lock_lease': lease}
            if ISOLATE_INPUTS:
                execute_options['isolate_inputs'] = True
            training_run, _ = train.execute_training(plan, **execute_options)

            candidate, entry, epochs_completed = collect_and_register_candidate(
                training_run, plan, attempt_dir=RUN, data_yaml=DATA,
                train_count=TRAIN_IMAGE_COUNT, parent_sha256=initial_cfg['selected_sha256'],
                lease=lease, status_cb=update, root=ROOT,
            )
            meta = {
                'train_images': TRAIN_IMAGE_COUNT, 'validation_images': VALIDATION_IMAGE_COUNT,
                'epochs_max': EPOCHS_MAX, 'epochs_completed': epochs_completed,
            }
            evaluate_and_record_quality(
                candidate, entry, baseline=baseline, baseline_path=baseline_path, data_yaml=DATA,
                attempt_dir=RUN, training_run=Path(training_run), meta=meta,
                provenance=_resolve_provenance(plan), initial_cfg=initial_cfg,
                lease=lease, status_cb=update, root=ROOT,
                write_json_fn=write_json, evaluate_quality_gate_fn=evaluate_quality_gate,
            )


def run():
    setup()
    initialize_attempt()
    try:
        main()
    except BaseException as exc:
        update(
            phase='failed', execution_completed=False, release_approved=False,
            error=repr(exc), traceback=traceback.format_exc(),
        )
        raise


def cli(argv=None):
    """Explicit custom-data run; --check performs preflight without starting training."""
    global DATA, TRAIN_IMAGE_COUNT, VALIDATION_IMAGE_COUNT, EPOCHS_MAX, PATIENCE, CUSTOM_DATA, ISOLATE_INPUTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, help='Versioned clean YAML; existing approvals and gate are still required')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--expect-train-images', type=int)
    parser.add_argument('--expect-val-images', type=int)
    parser.add_argument('--check', action='store_true', help='Check paths, approvals, splits and plan; no training')
    args = parser.parse_args(argv)
    setup()
    if args.data:
        DATA = args.data.resolve()
        CUSTOM_DATA = True
        ISOLATE_INPUTS = True
    else:
        CUSTOM_DATA = False
        ISOLATE_INPUTS = False
    EPOCHS_MAX, PATIENCE = args.epochs, args.patience
    plan = train.build_training_plan(DATA, EPOCHS_MAX, PATIENCE)
    from core.dataset import images_in_split
    TRAIN_IMAGE_COUNT = len(images_in_split(DATA, 'train'))
    VALIDATION_IMAGE_COUNT = len(images_in_split(DATA, 'val'))
    if args.expect_train_images is not None and TRAIN_IMAGE_COUNT != args.expect_train_images:
        parser.error(f'Expected {args.expect_train_images} train images; got {TRAIN_IMAGE_COUNT}')
    if args.expect_val_images is not None:
        if VALIDATION_IMAGE_COUNT != args.expect_val_images:
            parser.error(f'Expected {args.expect_val_images} validation images; got {VALIDATION_IMAGE_COUNT}')
    elif not CUSTOM_DATA and VALIDATION_IMAGE_COUNT != 122:
        parser.error('This runner requires the frozen 122-image validation')
    print(f'Train={TRAIN_IMAGE_COUNT}; val={VALIDATION_IMAGE_COUNT}; max epochs={EPOCHS_MAX}; patience={PATIENCE}', flush=True)
    print('Existing labels retained; this is a diagnostic trial, not newly reboxed or independently tested data.', flush=True)
    if args.check:
        output = new_run('train_plan')
        write_json(output / 'plan.json', plan)
        print(f'CHECK PASSED; no training started. {output}', flush=True)
        return 0
    run()
    return 0


if __name__ == '__main__':
    raise SystemExit(cli())
