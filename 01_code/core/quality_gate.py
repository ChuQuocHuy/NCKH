"""Machine-readable model quality gate separating execution, compatibility, quality, and release.

Pure Python (no torch/ultralytics/cv2 imports; importing performs no writes).
"""
from datetime import datetime, timezone
import os

from core.runtime import (
    FIXED_EVALUATION_PROTOCOL,
    NAMES,
    is_finite_number,
    is_nonempty_str,
    is_valid_sha256,
)

LOCKED_QUALITY_THRESHOLDS = {
    'policy_version': 1,
    'mAP50_min': 0.15,
    'mAP50_95_min': 0.04,
    'require_above_baseline_mAP50': True,
    'require_above_baseline_mAP50_95': True,
    'required_improved_classes': ('backwardMove', 'passingNotes'),
    'monitored_other_classes': ('correctPosture', 'leftSideMove', 'rightSideMove'),
    'other_class_regression_policy': 'record_and_require_manager_review_no_posthoc_tolerance',
    'independent_test_required_for_release': True,
}

ALLOWED_INDEPENDENT_TEST_SPLITS = ('val', 'test')
PROMOTION_CONTRACT_VERSION = 2
REQUIRED_PROMOTION_CHECKS = (
    'execution_completed',
    'checkpoint_compatible',
    'checkpoint_identity_verified',
    'metrics_valid_and_finite',
    'mAP50_target_met',
    'mAP50_95_target_met',
    'beats_baseline_mAP50',
    'beats_baseline_mAP50_95',
    'priority_classes_improved',
    'other_classes_no_regression',
    'independent_final_test_verified',
    'explicit_human_promotion_approved',
)
_METRIC_FIELDS = ('precision', 'recall', 'mAP50', 'mAP50_95')


def _sha_equal(a, b):
    return is_valid_sha256(a) and is_valid_sha256(b) and a.lower() == b.lower()


def _is_exact_int(value):
    return type(value) is int


def _normalize_dataset_path(value):
    if not is_nonempty_str(value):
        return None
    return os.path.normpath(value.strip()).replace('\\', '/').lower()


def _valid_unit_metric(value):
    if not is_finite_number(value):
        return None
    fval = float(value)
    return fval if 0.0 <= fval <= 1.0 else None


def _parse_unit_metrics(mapping, error_prefix):
    parsed, errors = {}, []
    for field in _METRIC_FIELDS:
        val = _valid_unit_metric(mapping.get(field))
        if val is None:
            errors.append(f'{error_prefix}{field}')
        else:
            parsed[field] = val
    return parsed, errors


def _strict_protocol_values_equal(a, b, expected):
    if type(expected) is bool:
        return type(a) is bool and type(b) is bool and a is b
    if type(expected) is int:
        return type(a) is int and type(b) is int and a == b
    if type(expected) is float:
        return is_finite_number(a) and is_finite_number(b) and abs(float(a) - float(b)) <= 1e-12
    if type(expected) is str:
        return type(a) is str and type(b) is str and a == b
    return type(a) is type(b) and a == b


def _validate_protocol(cfg, label, *, independent_test=False):
    if not isinstance(cfg, dict):
        return [f'invalid_or_missing_protocol:{label}']
    errors = []
    for key, expected in FIXED_EVALUATION_PROTOCOL.items():
        if key not in cfg:
            errors.append(f'protocol_missing:{label}.{key}')
            continue
        actual = cfg[key]
        if key == 'split' and independent_test:
            if type(actual) is not str or actual not in ALLOWED_INDEPENDENT_TEST_SPLITS:
                errors.append(
                    f'protocol_mismatch:{label}.{key}:expected_in={ALLOWED_INDEPENDENT_TEST_SPLITS!r},actual={actual!r}'
                )
            continue
        if not _strict_protocol_values_equal(actual, expected, expected):
            errors.append(f'protocol_mismatch:{label}.{key}:expected={expected!r},actual={actual!r}')
    return errors


def _validate_approval_evidence(evidence, *, candidate_sha256=None):
    if not isinstance(evidence, dict):
        return False, 'invalid_or_missing_approval_evidence'
    for field in ('approved_by', 'approved_utc', 'decision_reference'):
        if not is_nonempty_str(evidence.get(field)):
            return False, f'missing_approval_evidence_field:{field}'
    ev_sha = evidence.get('candidate_sha256')
    if ev_sha is not None:
        if not is_valid_sha256(ev_sha):
            return False, 'invalid_approval_evidence_candidate_sha256'
        if is_valid_sha256(candidate_sha256) and ev_sha.lower() != candidate_sha256.lower():
            return False, 'approval_evidence_candidate_sha256_mismatch'
    return True, None


def _extract_metrics_block(block, label, *, independent_test=False):
    if not isinstance(block, dict):
        return None, None, [f'invalid_metrics_block:{label}']
    overall, errors = _parse_unit_metrics(block, f'invalid_or_missing_metric:{label}.')
    raw_per_class, per_class = block.get('per_class'), {}
    if not isinstance(raw_per_class, list) or len(raw_per_class) != len(NAMES):
        errors.append(f'invalid_per_class_count:{label}')
    else:
        seen_ids = set()
        for expected_id, entry in enumerate(raw_per_class):
            if not isinstance(entry, dict):
                errors.append(f'invalid_per_class_entry:{label}[{expected_id}]')
                continue
            cid, name = entry.get('id'), entry.get('name')
            if not _is_exact_int(cid) or cid != expected_id or cid in seen_ids:
                errors.append(f'invalid_per_class_order:{label}[{expected_id}]')
                continue
            if name != NAMES[cid]:
                errors.append(f'invalid_per_class_name:{label}[{expected_id}]:expected={NAMES[cid]},actual={name!r}')
                continue
            seen_ids.add(cid)
            parsed_cls, cls_errors = _parse_unit_metrics(entry, f'invalid_or_missing_class_metric:{label}.{name}.')
            errors.extend(cls_errors)
            per_class[name] = {'id': cid, 'name': name, **parsed_cls}
    errors.extend(_validate_protocol(block.get('config'), label, independent_test=independent_test))
    return overall, per_class, errors


def _validate_identity_and_evidence(
    baseline, candidate, *, selected_model, selected_sha256,
    evaluation_evidence_sha256, baseline_evaluation_result_sha256,
    candidate_evaluation_result_sha256, independent_test_manifest_sha256, approval_evidence,
):
    sel_model = selected_model if selected_model is not None else (baseline.get('checkpoint') if isinstance(baseline, dict) else None)
    sel_sha = selected_sha256 if selected_sha256 is not None else (baseline.get('sha256') if isinstance(baseline, dict) else None)
    cand_ckpt = candidate.get('checkpoint') if isinstance(candidate, dict) else None
    cand_sha = candidate.get('sha256') if isinstance(candidate, dict) else None

    identity_errors = []
    if not is_nonempty_str(sel_model):
        identity_errors.append('missing_or_invalid_selected_model')
    if not is_valid_sha256(sel_sha):
        identity_errors.append('missing_or_invalid_selected_sha256')
    if not is_nonempty_str(cand_ckpt):
        identity_errors.append('missing_or_invalid_candidate_checkpoint')
    if not is_valid_sha256(cand_sha):
        identity_errors.append('missing_or_invalid_candidate_sha256')
    identity_verified = not identity_errors

    sha_evidence = {
        'evaluation_evidence_sha256': evaluation_evidence_sha256,
        'baseline_evaluation_result_sha256': baseline_evaluation_result_sha256,
        'candidate_evaluation_result_sha256': candidate_evaluation_result_sha256,
        'independent_test_manifest_sha256': independent_test_manifest_sha256,
    }
    valid_sha = {k: is_valid_sha256(v) for k, v in sha_evidence.items()}
    evidence_errors = [f'invalid_{k}' for k, v in sha_evidence.items() if v is not None and not valid_sha[k]]
    approval_ok, approval_err = _validate_approval_evidence(approval_evidence, candidate_sha256=cand_sha)
    if approval_evidence is not None and not approval_ok:
        evidence_errors.append(approval_err)

    return {
        'selected_model': sel_model,
        'selected_sha256': sel_sha,
        'candidate_checkpoint': cand_ckpt,
        'candidate_sha256': cand_sha,
        'identity_verified': identity_verified,
        'identity_errors': identity_errors,
        'evidence_errors': evidence_errors,
        'evidence_bound': bool(identity_verified and valid_sha['evaluation_evidence_sha256'] and valid_sha['independent_test_manifest_sha256'] and approval_ok),
        'validated_hashes': {k: (v if valid_sha[k] else None) for k, v in sha_evidence.items()},
        'approval_evidence': dict(approval_evidence) if approval_ok else None,
    }


def _validate_dataset_and_protocol_binding(baseline, candidate, dataset_manifest_sha256):
    errors, resolved_yaml, resolved_dm = [], None, None
    if not (isinstance(baseline, dict) and isinstance(candidate, dict)):
        if dataset_manifest_sha256 is not None:
            if is_valid_sha256(dataset_manifest_sha256):
                resolved_dm = dataset_manifest_sha256
            else:
                errors.append('invalid_dataset_manifest_sha256')
        return resolved_yaml, resolved_dm, errors

    base_has_data = baseline.get('data_yaml') is not None
    cand_has_data = candidate.get('data_yaml') is not None
    if base_has_data or cand_has_data:
        b_norm = _normalize_dataset_path(baseline.get('data_yaml')) if base_has_data else None
        c_norm = _normalize_dataset_path(candidate.get('data_yaml')) if cand_has_data else None
        if b_norm is None or c_norm is None or b_norm != c_norm:
            errors.append('baseline_candidate_dataset_mismatch')
        else:
            resolved_yaml = candidate['data_yaml'].strip()

    base_dm, cand_dm = baseline.get('dataset_manifest_sha256'), candidate.get('dataset_manifest_sha256')
    base_dm_present, cand_dm_present = base_dm is not None, cand_dm is not None
    dm_errors = []
    if base_dm_present and not is_valid_sha256(base_dm):
        dm_errors.append('invalid_baseline_dataset_manifest_sha256')
    if cand_dm_present and not is_valid_sha256(cand_dm):
        dm_errors.append('invalid_candidate_dataset_manifest_sha256')
    if dataset_manifest_sha256 is not None and not is_valid_sha256(dataset_manifest_sha256):
        dm_errors.append('invalid_dataset_manifest_sha256')
    if base_dm_present != cand_dm_present:
        dm_errors.append('baseline_candidate_dataset_manifest_mismatch')
    elif base_dm_present and cand_dm_present and is_valid_sha256(base_dm) and is_valid_sha256(cand_dm) and not _sha_equal(base_dm, cand_dm):
        dm_errors.append('baseline_candidate_dataset_manifest_mismatch')
    if is_valid_sha256(dataset_manifest_sha256):
        if base_dm_present and is_valid_sha256(base_dm) and not _sha_equal(base_dm, dataset_manifest_sha256):
            dm_errors.append('dataset_manifest_sha256_mismatch')
        if cand_dm_present and is_valid_sha256(cand_dm) and not _sha_equal(cand_dm, dataset_manifest_sha256):
            dm_errors.append('dataset_manifest_sha256_mismatch')
    if dm_errors:
        errors.extend(dm_errors)
    elif is_valid_sha256(dataset_manifest_sha256):
        resolved_dm = dataset_manifest_sha256
    elif cand_dm_present and is_valid_sha256(cand_dm):
        resolved_dm = cand_dm

    base_cfg, cand_cfg = baseline.get('config'), candidate.get('config')
    if isinstance(base_cfg, dict) and isinstance(cand_cfg, dict):
        for key, expected in FIXED_EVALUATION_PROTOCOL.items():
            in_base, in_cand = key in base_cfg, key in cand_cfg
            if not in_base or not in_cand:
                if in_base != in_cand:
                    errors.append(f'baseline_candidate_protocol_drift:{key}')
            elif not _strict_protocol_values_equal(base_cfg[key], cand_cfg[key], expected):
                errors.append(f'baseline_candidate_protocol_drift:{key}')
    return resolved_yaml, resolved_dm, errors


def _evaluate_metric_checks(base_overall, cand_overall, base_classes, cand_classes):
    m50_base, m95_base = base_overall['mAP50'], base_overall['mAP50_95']
    m50_cand, m95_cand = cand_overall['mAP50'], cand_overall['mAP50_95']
    deltas = {
        'precision': cand_overall['precision'] - base_overall['precision'],
        'recall': cand_overall['recall'] - base_overall['recall'],
        'mAP50': m50_cand - m50_base, 'mAP50_95': m95_cand - m95_base,
        'mAP50_percentage_points': (m50_cand - m50_base) * 100.0,
        'mAP50_95_percentage_points': (m95_cand - m95_base) * 100.0,
    }
    pass_reasons, fail_reasons = [], []
    overall_specs = (
        ('mAP50_target_met', m50_cand >= LOCKED_QUALITY_THRESHOLDS['mAP50_min'],
         f"mAP50_target_met: {m50_cand:.6f} >= {LOCKED_QUALITY_THRESHOLDS['mAP50_min']:.6f}",
         f"below_target_mAP50: {m50_cand:.6f} < {LOCKED_QUALITY_THRESHOLDS['mAP50_min']:.6f}"),
        ('mAP50_95_target_met', m95_cand >= LOCKED_QUALITY_THRESHOLDS['mAP50_95_min'],
         f"mAP50_95_target_met: {m95_cand:.6f} >= {LOCKED_QUALITY_THRESHOLDS['mAP50_95_min']:.6f}",
         f"below_target_mAP50_95: {m95_cand:.6f} < {LOCKED_QUALITY_THRESHOLDS['mAP50_95_min']:.6f}"),
        ('beats_baseline_mAP50', m50_cand > m50_base,
         f'beats_baseline_mAP50: {m50_cand:.6f} > {m50_base:.6f}',
         f'not_above_baseline_mAP50: {m50_cand:.6f} <= {m50_base:.6f}'),
        ('beats_baseline_mAP50_95', m95_cand > m95_base,
         f'beats_baseline_mAP50_95: {m95_cand:.6f} > {m95_base:.6f}',
         f'not_above_baseline_mAP50_95: {m95_cand:.6f} <= {m95_base:.6f}'),
    )
    metric_checks = {}
    for key, ok, pass_msg, fail_msg in overall_specs:
        metric_checks[key] = ok
        (pass_reasons if ok else fail_reasons).append(pass_msg if ok else fail_msg)

    priority_ok, requires_manager_review = True, False
    per_class_report, other_regressions = [], []
    for cid, name in enumerate(NAMES):
        b_ap50, c_ap50 = base_classes[name]['mAP50'], cand_classes[name]['mAP50']
        b_ap95, c_ap95 = base_classes[name]['mAP50_95'], cand_classes[name]['mAP50_95']
        d_ap50, d_ap95 = c_ap50 - b_ap50, c_ap95 - b_ap95
        is_priority = name in LOCKED_QUALITY_THRESHOLDS['required_improved_classes']
        improved, regressed = c_ap50 > b_ap50, c_ap50 < b_ap50
        per_class_report.append({
            'id': cid, 'name': name, 'priority_class': is_priority,
            'baseline_ap50': b_ap50, 'candidate_ap50': c_ap50, 'delta_ap50': d_ap50,
            'change_ap50_percentage_points': d_ap50 * 100.0,
            'baseline_ap50_95': b_ap95, 'candidate_ap50_95': c_ap95, 'delta_ap50_95': d_ap95,
            'improved': improved, 'regressed': regressed,
        })
        if is_priority:
            if improved:
                pass_reasons.append(f'priority_class_improved:{name}')
            else:
                priority_ok = False
                fail_reasons.append(f'priority_class_not_improved:{name}')
        elif regressed:
            requires_manager_review = True
            other_regressions.append({
                'id': cid, 'name': name, 'baseline_ap50': b_ap50, 'candidate_ap50': c_ap50,
                'delta_ap50': d_ap50, 'change_ap50_percentage_points': d_ap50 * 100.0,
            })

    metric_checks['priority_classes_improved'] = priority_ok
    metric_checks['other_classes_no_regression'] = not other_regressions
    if other_regressions:
        fail_reasons.append('other_class_regression_requires_manager_review:' + ','.join(r['name'] for r in other_regressions))
    else:
        pass_reasons.append('other_classes_no_regression')
    return deltas, metric_checks, pass_reasons, fail_reasons, per_class_report, other_regressions, requires_manager_review


def _classify_quality_and_release(
    *, exec_ok, compat_ok, metrics_valid, checks, requires_manager_review,
    indep_ok, promo_ok, identity_verified, evidence_errors,
):
    core_ok = (
        exec_ok and compat_ok and metrics_valid
        and checks['mAP50_target_met'] and checks['mAP50_95_target_met']
        and checks['beats_baseline_mAP50'] and checks['beats_baseline_mAP50_95']
        and checks['priority_classes_improved']
    )
    quality_passed = bool(core_ok and checks['other_classes_no_regression'])
    if not metrics_valid:
        quality_state = 'QA_INVALID_METRICS'
    elif not exec_ok or not compat_ok:
        quality_state = 'QA_BLOCKED_TECHNICAL'
    elif quality_passed:
        quality_state = 'QA_PASSED' if indep_ok else 'QA_PASSED_VALIDATION_ONLY'
    elif core_ok and requires_manager_review:
        quality_state = 'QA_REVIEW_REQUIRED'
    else:
        quality_state = 'QA_FAILED'

    release_blocked = []
    if not exec_ok:
        release_blocked.append('execution_not_completed')
    if not compat_ok:
        release_blocked.append('checkpoint_not_compatible')
    if not identity_verified:
        release_blocked.append('missing_or_invalid_checkpoint_identity')
    if evidence_errors:
        release_blocked.append('invalid_promotion_evidence')
    if not quality_passed:
        release_blocked.append(f'quality_gate_not_passed:{quality_state}')
    if requires_manager_review:
        release_blocked.append('other_class_regression_requires_manager_review')
    if not indep_ok:
        release_blocked.append('validation_only_not_independent_final_test')
    if not promo_ok:
        release_blocked.append('explicit_human_promotion_required')

    release_approved = bool(
        exec_ok and compat_ok and identity_verified and not evidence_errors
        and quality_passed and not requires_manager_review and indep_ok and promo_ok
    )
    return quality_passed, quality_state, release_blocked, release_approved


def _build_quality_decision(
    *, decided_utc, exec_ok, compat_ok, indep_ok, quality_passed, quality_state,
    requires_review, release_approved, ident, resolved_yaml, resolved_dm,
    metrics_valid, base_overall, cand_overall, deltas, per_class_report,
    other_regressions, checks, pass_reasons, fail_reasons, release_blocked, evaluation_scope,
):
    return {
        'schema_version': 1, 'decided_utc': decided_utc or datetime.now(timezone.utc).isoformat(),
        'execution_completed': exec_ok, 'checkpoint_compatible': compat_ok,
        'quality_passed': quality_passed, 'quality_state': quality_state,
        'requires_manager_review': requires_review, 'release_approved': release_approved,
        'promotion_blocked': not release_approved, 'selected_model_unchanged': True,
        'promotion_action': 'ELIGIBLE_FOR_CONTROLLED_PROMOTION' if release_approved else 'KEEP_SELECTED_MODEL_RETAIN_CANDIDATE_FOR_ANALYSIS',
        'selected_model': ident['selected_model'], 'selected_sha256': ident['selected_sha256'],
        'candidate_checkpoint': ident['candidate_checkpoint'], 'candidate_sha256': ident['candidate_sha256'],
        'evaluation_data_yaml': resolved_yaml, 'dataset_manifest_sha256': resolved_dm,
        'promotion_contract': {
            'contract_version': PROMOTION_CONTRACT_VERSION,
            'identity_verified': ident['identity_verified'], 'identity_errors': ident['identity_errors'],
            'evidence_bound': ident['evidence_bound'],
            'evaluation_data_yaml': resolved_yaml, 'dataset_manifest_sha256': resolved_dm,
            **ident['validated_hashes'],
            'approval_evidence': ident['approval_evidence'], 'evidence_errors': ident['evidence_errors'],
        },
        'thresholds': {
            **LOCKED_QUALITY_THRESHOLDS,
            'required_improved_classes': list(LOCKED_QUALITY_THRESHOLDS['required_improved_classes']),
            'monitored_other_classes': list(LOCKED_QUALITY_THRESHOLDS['monitored_other_classes']),
            'evaluation_protocol': dict(FIXED_EVALUATION_PROTOCOL),
        },
        'baseline_metrics': base_overall if metrics_valid else None,
        'measured_metrics': cand_overall if metrics_valid else None,
        'deltas': deltas, 'per_class': per_class_report, 'other_class_regressions': other_regressions,
        'checks': checks, 'pass_reasons': pass_reasons, 'fail_reasons': fail_reasons,
        'release_blocked_reasons': release_blocked, 'evaluation_scope': evaluation_scope, 'independent_test': indep_ok,
    }


def evaluate_quality_gate(
    baseline, candidate, *, execution_completed, checkpoint_compatible,
    selected_model=None, selected_sha256=None,
    evaluation_scope='same frozen 122-image model-selection validation; not independent final test',
    independent_test=False, explicit_human_promotion_approved=False,
    evaluation_evidence_sha256=None, baseline_evaluation_result_sha256=None,
    candidate_evaluation_result_sha256=None, dataset_manifest_sha256=None,
    independent_test_manifest_sha256=None, approval_evidence=None, decided_utc=None,
):
    """Evaluate locked model-quality gates and return a machine-readable QUALITY_DECISION dict."""
    exec_ok, compat_ok = execution_completed is True, checkpoint_compatible is True
    indep_ok, promo_ok = independent_test is True, explicit_human_promotion_approved is True
    ident = _validate_identity_and_evidence(
        baseline, candidate, selected_model=selected_model, selected_sha256=selected_sha256,
        evaluation_evidence_sha256=evaluation_evidence_sha256,
        baseline_evaluation_result_sha256=baseline_evaluation_result_sha256,
        candidate_evaluation_result_sha256=candidate_evaluation_result_sha256,
        independent_test_manifest_sha256=independent_test_manifest_sha256,
        approval_evidence=approval_evidence,
    )
    base_overall, base_classes, base_errors = _extract_metrics_block(baseline, 'baseline', independent_test=indep_ok)
    cand_overall, cand_classes, cand_errors = _extract_metrics_block(candidate, 'candidate', independent_test=indep_ok)
    resolved_yaml, resolved_dm, bind_errors = _validate_dataset_and_protocol_binding(baseline, candidate, dataset_manifest_sha256)
    validation_errors = base_errors + cand_errors + bind_errors
    metrics_valid = not validation_errors

    checks = {
        'execution_completed': exec_ok, 'checkpoint_compatible': compat_ok,
        'checkpoint_identity_verified': ident['identity_verified'], 'metrics_valid_and_finite': metrics_valid,
        'mAP50_target_met': False, 'mAP50_95_target_met': False,
        'beats_baseline_mAP50': False, 'beats_baseline_mAP50_95': False,
        'priority_classes_improved': False, 'other_classes_no_regression': False,
        'independent_final_test_verified': indep_ok, 'explicit_human_promotion_approved': promo_ok,
    }
    fail_reasons = (['execution_not_completed'] if not exec_ok else []) + (['checkpoint_not_compatible'] if not compat_ok else [])
    if metrics_valid:
        deltas, m_checks, pass_reasons, m_fails, per_class_report, other_regressions, requires_review = (
            _evaluate_metric_checks(base_overall, cand_overall, base_classes, cand_classes)
        )
        checks.update(m_checks)
        fail_reasons.extend(m_fails)
    else:
        deltas, pass_reasons, per_class_report, other_regressions, requires_review = None, [], [], [], False
        fail_reasons.extend(validation_errors)

    quality_passed, quality_state, release_blocked, release_approved = _classify_quality_and_release(
        exec_ok=exec_ok, compat_ok=compat_ok, metrics_valid=metrics_valid, checks=checks,
        requires_manager_review=requires_review, indep_ok=indep_ok, promo_ok=promo_ok,
        identity_verified=ident['identity_verified'], evidence_errors=ident['evidence_errors'],
    )
    return _build_quality_decision(
        decided_utc=decided_utc, exec_ok=exec_ok, compat_ok=compat_ok, indep_ok=indep_ok,
        quality_passed=quality_passed, quality_state=quality_state, requires_review=requires_review,
        release_approved=release_approved, ident=ident, resolved_yaml=resolved_yaml, resolved_dm=resolved_dm,
        metrics_valid=metrics_valid, base_overall=base_overall, cand_overall=cand_overall, deltas=deltas,
        per_class_report=per_class_report, other_regressions=other_regressions, checks=checks,
        pass_reasons=pass_reasons, fail_reasons=fail_reasons, release_blocked=release_blocked,
        evaluation_scope=evaluation_scope,
    )


def _reverify_metrics_and_per_class(decision):
    errors = []
    base, cand = decision.get('baseline_metrics'), decision.get('measured_metrics')
    if not isinstance(base, dict) or not isinstance(cand, dict):
        errors.append('missing_baseline_or_measured_metrics')
    else:
        parsed_base, b_errs = _parse_unit_metrics(base, 'invalid_baseline_metric:')
        parsed_cand, c_errs = _parse_unit_metrics(cand, 'invalid_measured_metric:')
        errors.extend(b_errs + c_errs)
        if len(parsed_base) == 4 and len(parsed_cand) == 4:
            if parsed_cand['mAP50'] < LOCKED_QUALITY_THRESHOLDS['mAP50_min']:
                errors.append('reverify_below_target_mAP50')
            if parsed_cand['mAP50_95'] < LOCKED_QUALITY_THRESHOLDS['mAP50_95_min']:
                errors.append('reverify_below_target_mAP50_95')
            if parsed_cand['mAP50'] <= parsed_base['mAP50']:
                errors.append('reverify_not_above_baseline_mAP50')
            if parsed_cand['mAP50_95'] <= parsed_base['mAP50_95']:
                errors.append('reverify_not_above_baseline_mAP50_95')

    per_class = decision.get('per_class')
    if not isinstance(per_class, list) or len(per_class) != len(NAMES):
        errors.append('invalid_or_missing_per_class')
    else:
        for expected_id, row in enumerate(per_class):
            if not isinstance(row, dict):
                errors.append(f'invalid_per_class_row:{expected_id}')
                continue
            cid, name = row.get('id'), row.get('name')
            if not _is_exact_int(cid) or cid != expected_id or name != NAMES[expected_id]:
                errors.append(f'invalid_per_class_identity:{expected_id}')
                continue
            vals = tuple(_valid_unit_metric(row.get(k)) for k in ('baseline_ap50', 'candidate_ap50', 'baseline_ap50_95', 'candidate_ap50_95'))
            if None in vals:
                errors.append(f'invalid_per_class_metrics:{name}')
                continue
            b_ap50, c_ap50 = vals[0], vals[1]
            if name in LOCKED_QUALITY_THRESHOLDS['required_improved_classes']:
                if not (c_ap50 > b_ap50) or row.get('improved') is not True or row.get('regressed') is not False:
                    errors.append(f'reverify_priority_class_not_improved:{name}')
            elif c_ap50 < b_ap50 or row.get('regressed') is not False:
                errors.append(f'reverify_other_class_regressed:{name}')
    return errors


def _check_decision_envelope(decision):
    unmet = []
    schema_ver = decision.get('schema_version')
    if not _is_exact_int(schema_ver) or schema_ver < 1:
        unmet.append('invalid_schema_version')
    if not is_nonempty_str(decision.get('decided_utc')):
        unmet.append('missing_decided_utc')
    for flag in ('execution_completed', 'checkpoint_compatible', 'quality_passed', 'release_approved', 'independent_test', 'selected_model_unchanged'):
        if decision.get(flag) is not True:
            unmet.append(flag)
    if decision.get('requires_manager_review') is not False:
        unmet.append('requires_manager_review')
    if decision.get('promotion_blocked') is not False:
        unmet.append('promotion_blocked')
    if decision.get('quality_state') != 'QA_PASSED':
        unmet.append('quality_state_not_QA_PASSED')
    if decision.get('promotion_action') != 'ELIGIBLE_FOR_CONTROLLED_PROMOTION':
        unmet.append('promotion_action_not_eligible')
    for field in ('fail_reasons', 'release_blocked_reasons', 'other_class_regressions'):
        if not isinstance(decision.get(field), list) or decision[field]:
            unmet.append(f'{field}_non_empty_or_invalid')
    if not is_nonempty_str(decision.get('selected_model')):
        unmet.append('missing_or_invalid_selected_model')
    if not is_valid_sha256(decision.get('selected_sha256')):
        unmet.append('missing_or_invalid_selected_sha256')
    if not is_nonempty_str(decision.get('candidate_checkpoint')):
        unmet.append('missing_or_invalid_candidate_checkpoint')
    if not is_valid_sha256(decision.get('candidate_sha256')):
        unmet.append('missing_or_invalid_candidate_sha256')

    checks = decision.get('checks')
    if not isinstance(checks, dict):
        unmet.append('missing_checks_dict')
    else:
        unmet.extend(f'check_failed:{k}' for k in REQUIRED_PROMOTION_CHECKS if checks.get(k) is not True)

    contract = decision.get('promotion_contract')
    if not isinstance(contract, dict):
        unmet.append('missing_promotion_contract')
    else:
        cver = contract.get('contract_version')
        if not _is_exact_int(cver) or cver < PROMOTION_CONTRACT_VERSION:
            unmet.append('invalid_promotion_contract_version')
        if contract.get('identity_verified') is not True:
            unmet.append('contract_identity_not_verified')
        if contract.get('identity_errors') != []:
            unmet.append('contract_identity_errors_present')
        if contract.get('evidence_errors') not in (None, []):
            unmet.append('contract_evidence_errors_present')
    return unmet


def _check_expected_and_evidence_bindings(
    decision, *, expected_candidate_sha256, expected_selected_sha256,
    expected_dataset_manifest_sha256, expected_evaluation_evidence_sha256, require_evidence_binding,
):
    unmet = []
    contract = decision.get('promotion_contract')
    cand_sha, sel_sha = decision.get('candidate_sha256'), decision.get('selected_sha256')
    if expected_candidate_sha256 is not None and not _sha_equal(cand_sha, expected_candidate_sha256):
        unmet.append('expected_candidate_sha256_mismatch')
    if expected_selected_sha256 is not None and not _sha_equal(sel_sha, expected_selected_sha256):
        unmet.append('expected_selected_sha256_mismatch')
    if expected_dataset_manifest_sha256 is not None:
        dm_sha = decision.get('dataset_manifest_sha256')
        contract_dm_sha = contract.get('dataset_manifest_sha256') if isinstance(contract, dict) else None
        if not _sha_equal(dm_sha, expected_dataset_manifest_sha256) or (isinstance(contract, dict) and contract_dm_sha != dm_sha):
            unmet.append('expected_dataset_manifest_sha256_mismatch')
    if expected_evaluation_evidence_sha256 is not None:
        eval_ev_sha = contract.get('evaluation_evidence_sha256') if isinstance(contract, dict) else None
        if not _sha_equal(eval_ev_sha, expected_evaluation_evidence_sha256):
            unmet.append('expected_evaluation_evidence_sha256_mismatch')

    if require_evidence_binding:
        if not isinstance(contract, dict) or contract.get('evidence_bound') is not True:
            unmet.append('evidence_binding_not_verified')
        else:
            if not is_valid_sha256(contract.get('evaluation_evidence_sha256')):
                unmet.append('missing_or_invalid_evaluation_evidence_sha256')
            if not is_valid_sha256(contract.get('independent_test_manifest_sha256')):
                unmet.append('missing_or_invalid_independent_test_manifest_sha256')
            dm_top, dm_contract = decision.get('dataset_manifest_sha256'), contract.get('dataset_manifest_sha256')
            if (dm_top is not None or dm_contract is not None) and not _sha_equal(dm_top, dm_contract):
                unmet.append('invalid_or_inconsistent_dataset_manifest_sha256')
            for opt_key in ('baseline_evaluation_result_sha256', 'candidate_evaluation_result_sha256'):
                if contract.get(opt_key) is not None and not is_valid_sha256(contract.get(opt_key)):
                    unmet.append(f'invalid_{opt_key}')
            ev_ok, ev_err = _validate_approval_evidence(contract.get('approval_evidence'), candidate_sha256=cand_sha)
            if not ev_ok:
                unmet.append(ev_err or 'invalid_approval_evidence')
    return unmet


def assert_promotion_eligible(
    decision, *, expected_candidate_sha256=None, expected_selected_sha256=None,
    expected_dataset_manifest_sha256=None, expected_evaluation_evidence_sha256=None,
    require_evidence_binding=False,
):
    """Fail-closed guard blocking selected-model promotion unless full decision contract and quantitative invariants pass."""
    if not isinstance(decision, dict):
        raise PermissionError('Promotion denied: valid QUALITY_DECISION object required')
    unmet = _check_decision_envelope(decision)
    unmet.extend(_reverify_metrics_and_per_class(decision))
    unmet.extend(_check_expected_and_evidence_bindings(
        decision,
        expected_candidate_sha256=expected_candidate_sha256,
        expected_selected_sha256=expected_selected_sha256,
        expected_dataset_manifest_sha256=expected_dataset_manifest_sha256,
        expected_evaluation_evidence_sha256=expected_evaluation_evidence_sha256,
        require_evidence_binding=require_evidence_binding,
    ))
    if unmet:
        reasons = decision.get('release_blocked_reasons') or decision.get('fail_reasons') or unmet
        raise PermissionError(
            f"Promotion denied (quality_state={decision.get('quality_state')}): "
            f"unmet gates={unmet}; reasons={reasons}"
        )
    return True


def assert_strict_promotion_eligible(
    decision, *, expected_candidate_sha256=None, expected_selected_sha256=None,
    expected_dataset_manifest_sha256=None, expected_evaluation_evidence_sha256=None,
):
    """GAP-C3 strict fail-closed promotion guard requiring full cryptographic evidence binding."""
    assert_promotion_eligible(
        decision,
        expected_candidate_sha256=expected_candidate_sha256,
        expected_selected_sha256=expected_selected_sha256,
        expected_dataset_manifest_sha256=expected_dataset_manifest_sha256,
        expected_evaluation_evidence_sha256=expected_evaluation_evidence_sha256,
        require_evidence_binding=True,
    )
    contract = decision.get('promotion_contract')
    unmet = []
    if not isinstance(contract, dict):
        unmet.append('missing_promotion_contract')
    else:
        dm_contract, dm_top = contract.get('dataset_manifest_sha256'), decision.get('dataset_manifest_sha256')
        for key in ('baseline_evaluation_result_sha256', 'candidate_evaluation_result_sha256', 'dataset_manifest_sha256'):
            if not is_valid_sha256(contract.get(key)):
                unmet.append(f'missing_or_invalid_{key}')
        if not is_valid_sha256(dm_top) or (is_valid_sha256(dm_contract) and dm_top.lower() != dm_contract.lower()):
            unmet.append('missing_or_inconsistent_dataset_manifest_sha256')
    if unmet:
        reasons = decision.get('release_blocked_reasons') or decision.get('fail_reasons') or unmet
        raise PermissionError(
            f"Strict promotion denied (quality_state={decision.get('quality_state')}): "
            f"unmet strict gates={unmet}; reasons={reasons}"
        )
    return True
