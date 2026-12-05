"""Controlled, fail-closed model promotion CLI after GAP-C3 strict quality gate verification.

Importing this module performs no filesystem writes, config mutations, or heavy ML imports.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from core import models
from core.models import load_model
from core.quality_gate import assert_strict_promotion_eligible
from core.runtime import (
    CODE_RUNS_DIR, HOME, NAMES, REPORTS_DIR, WORKSPACE_ROOT, atomic_write_bytes,
    check_names, is_nonempty_str, is_valid_sha256, new_run, on_e, read_json,
    require_number, run_cli, setup, sha256, write_json,
)

DEFAULT_ROOT = WORKSPACE_ROOT


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8')


def _resolve_workspace_paths(root):
    resolved_root = Path(root).resolve()
    if resolved_root == WORKSPACE_ROOT.resolve():
        project_path = HOME / 'config/project.json'
        selected_report_path = REPORTS_DIR / 'SELECTED_MODEL.json'
        inventory_path = REPORTS_DIR / 'CHECKPOINT_INVENTORY.json'
        registry_path = Path(models.INTERNAL_REGISTRY).resolve()
        runs_root = CODE_RUNS_DIR
    else:
        project_path = resolved_root / '01_code/config/project.json'
        selected_report_path = resolved_root / '02_test/reports/SELECTED_MODEL.json'
        inventory_path = resolved_root / '02_test/reports/CHECKPOINT_INVENTORY.json'
        default_registry = (WORKSPACE_ROOT / '01_code/config/trained_models.json').resolve()
        configured = Path(models.INTERNAL_REGISTRY).resolve()
        registry_path = configured if configured != default_registry else (resolved_root / '01_code/config/trained_models.json')
        runs_root = resolved_root / '01_code/outputs'
    return {
        'root': resolved_root, 'project_path': project_path, 'selected_report_path': selected_report_path,
        'inventory_path': inventory_path, 'registry_path': registry_path, 'runs_root': runs_root,
    }


def _atomic_write_bytes(path, payload):
    atomic_write_bytes(path, payload, tmp_suffix='.promote.tmp')


def _new_promote_dir(paths):
    if paths['root'] == WORKSPACE_ROOT.resolve():
        return Path(new_run('promote'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')
    promote_dir = on_e(paths['runs_root'] / f'promote_{stamp}')
    promote_dir.mkdir(parents=True, exist_ok=False)
    return promote_dir


def _find_registered_candidate(paths, candidate_sha256):
    entries = []
    for key, label in (('inventory_path', 'CHECKPOINT_INVENTORY.json'), ('registry_path', 'Internal trained-model registry')):
        if paths[key].is_file():
            data = read_json(paths[key])
            if not isinstance(data, list):
                raise ValueError(f'{label} must be a JSON list')
            entries.extend(data)
    for entry in entries:
        if (
            isinstance(entry, dict)
            and isinstance(entry.get('sha256'), str)
            and entry['sha256'].lower() == candidate_sha256.lower()
            and entry.get('loadable') is True
            and entry.get('compatible') is True
        ):
            return entry
    return None


def _verify_loaded_model_schema(model_obj, loaded_path, expected_cand_path):
    if loaded_path is not None and on_e(loaded_path) != expected_cand_path:
        raise ValueError('Loaded checkpoint path does not match candidate checkpoint path')
    if model_obj is None:
        return
    if hasattr(model_obj, 'names'):
        check_names(model_obj.names)
    if hasattr(model_obj, 'task') and model_obj.task != 'detect':
        raise ValueError('Candidate model task must be detect')
    inner = getattr(model_obj, 'model', None)
    if inner is not None:
        yaml_cfg = getattr(inner, 'yaml', None)
        if isinstance(yaml_cfg, dict) and yaml_cfg.get('nc') != len(NAMES):
            raise ValueError('Candidate model class count must equal 5')
        if hasattr(inner, 'parameters'):
            params = list(inner.parameters())
            if params and getattr(getattr(params[0], 'device', None), 'type', 'cpu') != 'cpu':
                raise RuntimeError('Candidate model must load onto CPU')


def _load_and_verify_live_state(paths):
    if not paths['project_path'].is_file():
        raise FileNotFoundError(f'Project config not found: {paths["project_path"]}')
    if not paths['selected_report_path'].is_file():
        raise FileNotFoundError(f'SELECTED_MODEL.json not found: {paths["selected_report_path"]}')
    project_bytes = paths['project_path'].read_bytes()
    selected_report_bytes = paths['selected_report_path'].read_bytes()
    project_cfg = json.loads(project_bytes.decode('utf-8-sig'))
    selected_report = json.loads(selected_report_bytes.decode('utf-8-sig'))
    if not isinstance(project_cfg, dict) or not isinstance(selected_report, dict):
        raise ValueError('project.json and SELECTED_MODEL.json must contain JSON objects')
    check_names(selected_report.get('names'))
    cpu_msg = 'Live project.json violates CPU-only / workers=0 / amp=false safety invariants'
    require_number(project_cfg.get('workers', 0), 'workers', min_val=0, max_val=0, integer=True, message=cpu_msg)
    if project_cfg.get('device') != 'cpu' or project_cfg.get('amp', False) is not False:
        raise ValueError(cpu_msg)
    if project_cfg.get('external_pretrained_allowed') is not False:
        raise ValueError('Live project.json must keep external_pretrained_allowed=false')
    if project_cfg.get('training_enabled') is not False:
        raise ValueError('Live project.json must have training_enabled=false before promotion')
    live_project_model = on_e(project_cfg.get('selected_model'))
    live_report_model = on_e(selected_report.get('model'))
    live_project_sha, live_report_sha = project_cfg.get('selected_sha256'), selected_report.get('sha256')
    if (
        live_project_model != live_report_model
        or not is_valid_sha256(live_project_sha)
        or not is_valid_sha256(live_report_sha)
        or live_project_sha.lower() != live_report_sha.lower()
    ):
        raise ValueError('Live project.json and SELECTED_MODEL.json disagree on current selected model or SHA-256')
    if not live_project_model.is_file() or sha256(live_project_model).lower() != live_project_sha.lower():
        raise ValueError('Current selected model file missing or SHA-256 mismatch on disk')
    return project_bytes, project_cfg, selected_report_bytes, selected_report, live_project_model, live_project_sha


def _verify_candidate_checkpoint(decision, live_project_sha, paths):
    cand_raw, cand_declared_sha = decision.get('candidate_checkpoint'), decision.get('candidate_sha256')
    if not is_nonempty_str(cand_raw):
        raise PermissionError('Promotion denied: candidate_checkpoint missing or invalid in QUALITY_DECISION.json')
    cand_path = on_e(cand_raw)
    if cand_path.suffix.lower() != '.pt' or not cand_path.is_file():
        raise FileNotFoundError(f'Candidate checkpoint missing or not a .pt file on E:: {cand_path}')
    actual_cand_sha = sha256(cand_path)
    if not is_valid_sha256(cand_declared_sha) or actual_cand_sha.lower() != cand_declared_sha.lower():
        raise PermissionError('Promotion denied: candidate checkpoint SHA-256 mismatch on disk')
    if actual_cand_sha.lower() == live_project_sha.lower():
        raise PermissionError('Promotion denied: candidate checkpoint is identical to current selected model')
    registry_entry = _find_registered_candidate(paths, actual_cand_sha)
    if registry_entry is None:
        raise PermissionError(
            'Promotion denied: candidate checkpoint is not registered as loadable=true and compatible=true'
        )
    return cand_path, actual_cand_sha, registry_entry


def verify_promotion(decision_path, *, root=None, loader=None):
    """Fail-closed verification of live config/report, candidate registry/CPU load, and GAP-C3 strict gate."""
    paths = _resolve_workspace_paths(DEFAULT_ROOT if root is None else root)
    checks = {
        'decision_readable': False, 'live_config_and_report_match': False,
        'candidate_exists_and_sha256_match': False, 'candidate_registered_loadable_compatible': False,
        'strict_promotion_gate_passed': False, 'candidate_cpu_five_class_load_verified': False,
    }
    decision_file = on_e(decision_path)
    if not decision_file.is_file():
        raise FileNotFoundError(f'QUALITY_DECISION.json not found: {decision_file}')
    decision = read_json(decision_file)
    if not isinstance(decision, dict):
        raise ValueError('QUALITY_DECISION.json must contain a JSON object')
    decision_sha = sha256(decision_file)
    checks['decision_readable'] = True
    project_bytes, project_cfg, selected_report_bytes, selected_report, live_model, live_sha = _load_and_verify_live_state(paths)
    checks['live_config_and_report_match'] = True
    cand_path, cand_sha, registry_entry = _verify_candidate_checkpoint(decision, live_sha, paths)
    checks['candidate_exists_and_sha256_match'] = True
    checks['candidate_registered_loadable_compatible'] = True
    contract = decision.get('promotion_contract') if isinstance(decision.get('promotion_contract'), dict) else {}
    assert_strict_promotion_eligible(
        decision,
        expected_candidate_sha256=cand_sha,
        expected_selected_sha256=live_sha,
        expected_dataset_manifest_sha256=decision.get('dataset_manifest_sha256') or contract.get('dataset_manifest_sha256'),
        expected_evaluation_evidence_sha256=contract.get('evaluation_evidence_sha256'),
    )
    checks['strict_promotion_gate_passed'] = True
    loaded_model, loaded_path = (loader if loader is not None else load_model)(cand_path)
    _verify_loaded_model_schema(loaded_model, loaded_path, cand_path)
    checks['candidate_cpu_five_class_load_verified'] = True
    return {
        'eligible': True, 'paths': paths, 'decision': decision, 'decision_file': decision_file,
        'decision_sha256': decision_sha, 'project_bytes': project_bytes, 'project_cfg': project_cfg,
        'selected_report_bytes': selected_report_bytes, 'selected_report': selected_report,
        'current_selected_model': live_model, 'current_selected_sha256': live_sha,
        'candidate_checkpoint': cand_path, 'candidate_sha256': cand_sha, 'registry_entry': registry_entry,
        'summary': {
            'decision_path': str(decision_file), 'decision_sha256': decision_sha,
            'current_selected_model': str(live_model), 'current_selected_sha256': live_sha,
            'candidate_checkpoint': str(cand_path), 'candidate_sha256': cand_sha,
            'quality_state': decision.get('quality_state'), 'checks': checks, 'eligible': True, 'error': None,
        },
    }


def _write_promotion_backups(promote_dir, project_before, report_before, project_sha, report_sha):
    backups_dir = promote_dir / 'backups'
    backups_dir.mkdir(parents=True, exist_ok=False)
    backup_project, backup_report = backups_dir / 'project.json', backups_dir / 'SELECTED_MODEL.json'
    backup_project.write_bytes(project_before)
    backup_report.write_bytes(report_before)
    if sha256(backup_project) != project_sha or sha256(backup_report) != report_sha:
        raise RuntimeError('Promotion backup verification failed; aborting before live writes')
    return backup_project, backup_report


def _build_promoted_report(verified, timestamp):
    decision = verified['decision']
    return {
        'status': 'promoted_after_independent_test_and_approval',
        'model': str(verified['candidate_checkpoint']),
        'source': str(verified['decision_file']),
        'sha256': verified['candidate_sha256'],
        'previous_model': str(verified['current_selected_model']),
        'previous_sha256': verified['current_selected_sha256'],
        'selected_by': 'Controlled promotion via scripts.promote_model after GAP-C3 strict gate',
        'promoted_utc': timestamp, 'metrics': dict(decision['measured_metrics']),
        'names': list(NAMES), 'test_independent': True, 'fine_tuning_started': False,
        'quality_decision_path': str(verified['decision_file']),
        'quality_decision_sha256': verified['decision_sha256'],
        'approval_evidence': dict(decision['promotion_contract']['approval_evidence']),
    }


def promote_model(decision_path, *, execute=False, root=None, loader=None):
    """Verify promotion eligibility and optionally execute atomic promotion with backups and receipt."""
    verified = verify_promotion(decision_path, root=root, loader=loader)
    if not execute:
        return {'mode': 'dry_run', **verified['summary']}
    paths, decision = verified['paths'], verified['decision']
    cand_path, cand_sha = verified['candidate_checkpoint'], verified['candidate_sha256']
    prev_model, prev_sha = verified['current_selected_model'], verified['current_selected_sha256']
    project_before = paths['project_path'].read_bytes()
    report_before = paths['selected_report_path'].read_bytes()
    if project_before != verified['project_bytes'] or report_before != verified['selected_report_bytes']:
        raise RuntimeError('Live project.json or SELECTED_MODEL.json changed during promotion preflight')
    project_before_sha = sha256(paths['project_path'])
    report_before_sha = sha256(paths['selected_report_path'])
    timestamp = datetime.now(timezone.utc).isoformat()
    promote_dir = _new_promote_dir(paths)
    backup_project, backup_report = _write_promotion_backups(
        promote_dir, project_before, report_before, project_before_sha, report_before_sha,
    )
    new_project_cfg = {**verified['project_cfg'], 'selected_model': str(cand_path), 'selected_sha256': cand_sha}
    _atomic_write_bytes(paths['project_path'], _json_bytes(new_project_cfg))
    try:
        _atomic_write_bytes(paths['selected_report_path'], _json_bytes(_build_promoted_report(verified, timestamp)))
    except BaseException:
        _atomic_write_bytes(paths['project_path'], project_before)
        raise
    post_project_sha, post_report_sha = sha256(paths['project_path']), sha256(paths['selected_report_path'])
    post_project, post_report = read_json(paths['project_path']), read_json(paths['selected_report_path'])
    if (
        on_e(post_project.get('selected_model')) != cand_path or post_project.get('selected_sha256') != cand_sha
        or on_e(post_report.get('model')) != cand_path or post_report.get('sha256') != cand_sha
    ):
        _atomic_write_bytes(paths['project_path'], project_before)
        _atomic_write_bytes(paths['selected_report_path'], report_before)
        raise RuntimeError('Post-promotion verification failed; rolled back project.json and SELECTED_MODEL.json')
    receipt = {
        'schema_version': 1, 'mode': 'execute', 'promoted': True, 'promoted_utc': timestamp,
        'promote_dir': str(promote_dir), 'decision_path': str(verified['decision_file']),
        'decision_sha256': verified['decision_sha256'], 'previous_selected_model': str(prev_model),
        'previous_selected_sha256': prev_sha, 'new_selected_model': str(cand_path), 'new_selected_sha256': cand_sha,
        'backups': {
            'project_json': {'path': str(backup_project), 'sha256': project_before_sha},
            'selected_model_json': {'path': str(backup_report), 'sha256': report_before_sha},
        },
        'updated_files': {
            'project_json': {'path': str(paths['project_path']), 'sha256': post_project_sha},
            'selected_model_json': {'path': str(paths['selected_report_path']), 'sha256': post_report_sha},
        },
        'promotion_contract': dict(decision['promotion_contract']),
        'measured_metrics': dict(decision['measured_metrics']),
    }
    receipt_path = promote_dir / 'PROMOTION_RECEIPT.json'
    write_json(receipt_path, receipt)
    receipt['receipt_path'] = str(receipt_path)
    return receipt


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decision', required=True, help='Path to QUALITY_DECISION.json on E: to verify before controlled promotion')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Verify all strict promotion gates without modifying any files (default)')
    mode.add_argument('--execute', action='store_true', help='Backup and atomically promote selected_model in project.json and SELECTED_MODEL.json')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    setup()
    execute = bool(args.execute)
    try:
        output = promote_model(args.decision, execute=execute, root=DEFAULT_ROOT)
    except (PermissionError, OSError, ValueError, RuntimeError) as exc:
        summary = {
            'mode': 'execute' if execute else 'dry_run', 'eligible': False, 'promoted': False,
            'decision_path': str(args.decision), 'error': str(exc),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return 2
    print(json.dumps(output, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
