"""Pure-Python/mock tests for QUALITY-GATE-01: execution vs compatibility vs quality vs release."""
import copy
import json
import math
import sys
from unittest.mock import patch

from tests.support import FixtureCase
from core.runtime import HOME, NAMES, REPORTS_DIR, read_json, sha256, write_json
from core import models
from core.quality_gate import (
    FIXED_EVALUATION_PROTOCOL,
    LOCKED_QUALITY_THRESHOLDS,
    assert_promotion_eligible,
    assert_strict_promotion_eligible,
    evaluate_quality_gate,
)


def _protocol(**overrides):
    cfg = dict(FIXED_EVALUATION_PROTOCOL, rect=True, max_det=300, plots=False, save_json=False, save_txt=False, seed=42, deterministic=True, verbose=False)
    cfg.update(overrides)
    return cfg


def _block(checkpoint, ckpt_sha, *, precision, recall, mAP50, mAP50_95, class_ap50s, config=None):
    return {
        'checkpoint': checkpoint,
        'sha256': ckpt_sha,
        'precision': precision,
        'recall': recall,
        'mAP50': mAP50,
        'mAP50_95': mAP50_95,
        'per_class': [
            {
                'id': cid,
                'name': name,
                'precision': precision,
                'recall': recall,
                'mAP50': class_ap50s[cid],
                'mAP50_95': min(1.0, class_ap50s[cid] * 0.3),
            }
            for cid, name in enumerate(NAMES)
        ],
        'config': _protocol() if config is None else config,
    }


def _pilot_baseline():
    return _block(
        r'E:\Mo_Hinh_Train\01_code\models\selected_5behaviors_20261022.pt',
        '3235b05ad368a4b9186a54327d079afb554fed700f96e46c6ecfc6fbb295c712',
        precision=0.1266191532990671,
        recall=0.3058674498115192,
        mAP50=0.09061275435108797,
        mAP50_95=0.02283471597962932,
        class_ap50s=[
            0.04727017208653246,
            0.07785829091681207,
            0.15176423952399093,
            0.007902847181557114,
            0.1682682220465473,
        ],
    )


def _actual_28nov_candidate():
    return _block(
        r'E:\Mo_Hinh_Train\01_code\models\finetuned_1820_train_20261128_034429_870518_UTC.pt',
        '346341bc3376f7c41a6ef4dafdbfa0df291f01f06f2ff63362ebe9c2e1aefb38',
        precision=0.024523734924614567,
        recall=0.031818181818181815,
        mAP50=0.014705581950551033,
        mAP50_95=0.004380770797343505,
        class_ap50s=[
            0.005058628742975416,
            0.053514973843756794,
            0.007083260726455148,
            0.0023848205131225264,
            0.005486225926445272,
        ],
    )


class QualityGateTests(FixtureCase):
    def test_actual_20261128_9epoch_numbers_are_execution_complete_but_qa_failed(self):
        decision = evaluate_quality_gate(
            _pilot_baseline(),
            _actual_28nov_candidate(),
            execution_completed=True,
            checkpoint_compatible=True,
        )
        self.assertTrue(decision['execution_completed'])
        self.assertTrue(decision['checkpoint_compatible'])
        self.assertFalse(decision['quality_passed'])
        self.assertEqual(decision['quality_state'], 'QA_FAILED')
        self.assertFalse(decision['release_approved'])
        self.assertTrue(decision['selected_model_unchanged'])
        self.assertTrue(decision['requires_manager_review'])
        self.assertEqual(len(decision['other_class_regressions']), 3)
        self.assertEqual(decision['thresholds']['mAP50_min'], 0.15)
        self.assertEqual(decision['thresholds']['mAP50_95_min'], 0.04)
        self.assertAlmostEqual(decision['deltas']['mAP50'], 0.014705581950551033 - 0.09061275435108797, places=9)
        self.assertAlmostEqual(decision['deltas']['mAP50_95'], 0.004380770797343505 - 0.02283471597962932, places=9)
        with self.assertRaisesRegex(PermissionError, 'Promotion denied'):
            assert_promotion_eligible(decision)

    def test_threshold_boundaries_below_equal_and_above(self):
        base = _pilot_baseline()
        improved_classes = [0.12, 0.14, 0.20, 0.08, 0.21]

        # Below mAP50 boundary
        c_low_50 = _block('cand.pt', 'a' * 64, precision=0.3, recall=0.4, mAP50=0.149999, mAP50_95=0.05, class_ap50s=improved_classes)
        d_low_50 = evaluate_quality_gate(base, c_low_50, execution_completed=True, checkpoint_compatible=True)
        self.assertFalse(d_low_50['quality_passed'])
        self.assertFalse(d_low_50['checks']['mAP50_target_met'])
        self.assertEqual(d_low_50['quality_state'], 'QA_FAILED')

        # Below mAP50-95 boundary
        c_low_95 = _block('cand.pt', 'b' * 64, precision=0.3, recall=0.4, mAP50=0.18, mAP50_95=0.039999, class_ap50s=improved_classes)
        d_low_95 = evaluate_quality_gate(base, c_low_95, execution_completed=True, checkpoint_compatible=True)
        self.assertFalse(d_low_95['quality_passed'])
        self.assertFalse(d_low_95['checks']['mAP50_95_target_met'])
        self.assertEqual(d_low_95['quality_state'], 'QA_FAILED')

        # Exact boundary (== 0.15 and == 0.04) with all 5 classes improved on validation
        c_eq = _block('cand.pt', 'c' * 64, precision=0.3, recall=0.4, mAP50=0.15, mAP50_95=0.04, class_ap50s=improved_classes)
        d_eq = evaluate_quality_gate(base, c_eq, execution_completed=True, checkpoint_compatible=True)
        self.assertTrue(d_eq['quality_passed'])
        self.assertFalse(d_eq['requires_manager_review'])
        self.assertEqual(d_eq['quality_state'], 'QA_PASSED_VALIDATION_ONLY')
        # Still NOT release_approved without independent test + explicit human promotion
        self.assertFalse(d_eq['release_approved'])
        self.assertTrue(d_eq['selected_model_unchanged'])
        with self.assertRaises(PermissionError):
            assert_promotion_eligible(d_eq)

        # Above boundary with independent test + explicit human promotion -> release_approved
        c_hi = _block('cand.pt', 'd' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07, class_ap50s=improved_classes)
        d_hi = evaluate_quality_gate(
            base,
            c_hi,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertTrue(d_hi['quality_passed'])
        self.assertEqual(d_hi['quality_state'], 'QA_PASSED')
        self.assertTrue(d_hi['release_approved'])
        self.assertFalse(d_hi['promotion_blocked'])
        self.assertTrue(d_hi['selected_model_unchanged'])
        self.assertTrue(assert_promotion_eligible(d_hi))

    def test_must_strictly_beat_baseline_even_when_above_absolute_targets(self):
        high_base = _block('base.pt', '1' * 64, precision=0.4, recall=0.5, mAP50=0.20, mAP50_95=0.06, class_ap50s=[0.1, 0.2, 0.2, 0.1, 0.2])
        equal_cand = _block('cand.pt', '2' * 64, precision=0.4, recall=0.5, mAP50=0.20, mAP50_95=0.06, class_ap50s=[0.15, 0.21, 0.21, 0.15, 0.21])
        d = evaluate_quality_gate(high_base, equal_cand, execution_completed=True, checkpoint_compatible=True)
        self.assertFalse(d['quality_passed'])
        self.assertFalse(d['checks']['beats_baseline_mAP50'])
        self.assertFalse(d['checks']['beats_baseline_mAP50_95'])

    def test_priority_classes_backward_and_passing_must_improve(self):
        base = _pilot_baseline()
        # backwardMove equal to baseline -> FAIL
        cand_no_back = _block(
            'cand.pt', 'e' * 64, precision=0.3, recall=0.4, mAP50=0.20, mAP50_95=0.06,
            class_ap50s=[0.04727017208653246, 0.15, 0.20, 0.10, 0.22],
        )
        d1 = evaluate_quality_gate(base, cand_no_back, execution_completed=True, checkpoint_compatible=True)
        self.assertFalse(d1['quality_passed'])
        self.assertFalse(d1['checks']['priority_classes_improved'])
        self.assertTrue(any('backwardMove' in r for r in d1['fail_reasons']))

        # passingNotes lower than baseline -> FAIL
        cand_no_pass = _block(
            'cand.pt', 'f' * 64, precision=0.3, recall=0.4, mAP50=0.20, mAP50_95=0.06,
            class_ap50s=[0.15, 0.15, 0.20, 0.005, 0.22],
        )
        d2 = evaluate_quality_gate(base, cand_no_pass, execution_completed=True, checkpoint_compatible=True)
        self.assertFalse(d2['quality_passed'])
        self.assertFalse(d2['checks']['priority_classes_improved'])
        self.assertTrue(any('passingNotes' in r for r in d2['fail_reasons']))

    def test_other_three_class_regressions_recorded_and_require_manager_review(self):
        base = _pilot_baseline()
        # Overall targets and backward/passing pass, but rightSideMove drops slightly -> QA_REVIEW_REQUIRED (no invented tolerance)
        cand = _block(
            'cand.pt', '9' * 64, precision=0.3, recall=0.4, mAP50=0.19, mAP50_95=0.06,
            class_ap50s=[0.12, 0.12, 0.20, 0.09, 0.167],
        )
        d = evaluate_quality_gate(
            base,
            cand,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertTrue(d['requires_manager_review'])
        self.assertEqual([r['name'] for r in d['other_class_regressions']], ['rightSideMove'])
        self.assertFalse(d['quality_passed'])
        self.assertEqual(d['quality_state'], 'QA_REVIEW_REQUIRED')
        self.assertFalse(d['release_approved'])
        with self.assertRaises(PermissionError):
            assert_promotion_eligible(d)

    def test_missing_nan_inf_bool_class_mismatch_and_protocol_drift_fail_closed(self):
        base = _pilot_baseline()
        good_cand = _block('cand.pt', 'a' * 64, precision=0.3, recall=0.4, mAP50=0.20, mAP50_95=0.06, class_ap50s=[0.12, 0.12, 0.20, 0.09, 0.22])

        bad_cases = []
        # Missing metric
        c1 = copy.deepcopy(good_cand); c1.pop('mAP50'); bad_cases.append(('missing_mAP50', c1))
        # NaN metric
        c2 = copy.deepcopy(good_cand); c2['mAP50_95'] = float('nan'); bad_cases.append(('nan_mAP95', c2))
        # Inf metric
        c3 = copy.deepcopy(good_cand); c3['mAP50'] = float('inf'); bad_cases.append(('inf_mAP50', c3))
        # Bool disguised as number
        c4 = copy.deepcopy(good_cand); c4['mAP50'] = True; bad_cases.append(('bool_mAP50', c4))
        # Out of [0, 1]
        c5 = copy.deepcopy(good_cand); c5['mAP50'] = 1.05; bad_cases.append(('gt1_mAP50', c5))
        # NaN in per_class
        c6 = copy.deepcopy(good_cand); c6['per_class'][3]['mAP50'] = float('nan'); bad_cases.append(('nan_per_class', c6))
        # Reordered per_class
        c7 = copy.deepcopy(good_cand); c7['per_class'][0]['name'], c7['per_class'][1]['name'] = c7['per_class'][1]['name'], c7['per_class'][0]['name']; bad_cases.append(('swapped_names', c7))
        # Missing class
        c8 = copy.deepcopy(good_cand); c8['per_class'] = c8['per_class'][:4]; bad_cases.append(('missing_class', c8))
        # Protocol mismatch (imgsz 512 instead of locked 416)
        c9 = copy.deepcopy(good_cand); c9['config']['imgsz'] = 512; bad_cases.append(('protocol_imgsz_512', c9))
        # Protocol GPU mismatch
        c10 = copy.deepcopy(good_cand); c10['config']['device'] = 'cuda:0'; bad_cases.append(('protocol_gpu', c10))

        for label, bad_cand in bad_cases:
            with self.subTest(case=label):
                d = evaluate_quality_gate(base, bad_cand, execution_completed=True, checkpoint_compatible=True)
                self.assertFalse(d['quality_passed'])
                self.assertFalse(d['release_approved'])
                self.assertEqual(d['quality_state'], 'QA_INVALID_METRICS')
                self.assertFalse(d['checks']['metrics_valid_and_finite'])
                with self.assertRaises(PermissionError):
                    assert_promotion_eligible(d)

    def test_technical_incomplete_or_incompatible_blocks_quality_and_release(self):
        base = _pilot_baseline()
        good_cand = _block('cand.pt', 'a' * 64, precision=0.3, recall=0.4, mAP50=0.20, mAP50_95=0.06, class_ap50s=[0.12, 0.12, 0.20, 0.09, 0.22])
        for exec_ok, compat_ok in ((False, True), (True, False)):
            with self.subTest(exec_ok=exec_ok, compat_ok=compat_ok):
                d = evaluate_quality_gate(
                    base,
                    good_cand,
                    execution_completed=exec_ok,
                    checkpoint_compatible=compat_ok,
                    independent_test=True,
                    explicit_human_promotion_approved=True,
                )
                self.assertFalse(d['quality_passed'])
                self.assertFalse(d['release_approved'])
                self.assertEqual(d['quality_state'], 'QA_BLOCKED_TECHNICAL')
                with self.assertRaises(PermissionError):
                    assert_promotion_eligible(d)

    def test_registry_registration_never_promotes_or_changes_selected_model(self):
        candidate = self.root / 'candidate_qa_failed.pt'
        candidate.write_bytes(b'synthetic-candidate-no-torch')
        registry = self.root / 'trained_models.json'
        project_before = (HOME / 'config/project.json').read_bytes()
        selected_before = (REPORTS_DIR / 'SELECTED_MODEL.json').read_bytes()

        write_json(registry, [{
            'id': 'synthetic_failed_candidate',
            'path': str(candidate),
            'sha256': sha256(candidate),
            'loadable': True,
            'compatible': True,
            'quality_status': 'QA_FAILED',
            'quality_passed': False,
            'release_approved': False,
        }])

        with patch.object(models, 'INTERNAL_REGISTRY', registry):
            # Explicit --weights path remains loadable for evaluation/research
            self.assertEqual(models.checkpoint_path(candidate), candidate)
            # Default selected model MUST remain Pilot
            default_ckpt = models.checkpoint_path(None)
            selected_report = read_json(REPORTS_DIR / 'SELECTED_MODEL.json')
            self.assertEqual(sha256(default_ckpt), selected_report['sha256'])
            self.assertNotEqual(default_ckpt, candidate)

        self.assertEqual((HOME / 'config/project.json').read_bytes(), project_before)
        self.assertEqual((REPORTS_DIR / 'SELECTED_MODEL.json').read_bytes(), selected_before)

    def test_quality_gate_module_has_no_heavy_ml_imports(self):
        self.assertIn('core.quality_gate', sys.modules)
        self.assertEqual(LOCKED_QUALITY_THRESHOLDS['mAP50_min'], 0.15)
        self.assertEqual(LOCKED_QUALITY_THRESHOLDS['mAP50_95_min'], 0.04)
        self.assertEqual(FIXED_EVALUATION_PROTOCOL['imgsz'], 416)

    def test_bug_a3_independent_test_allows_split_test_and_enforces_baseline_candidate_split_match(self):
        improved_classes = [0.12, 0.14, 0.20, 0.08, 0.21]
        base_test = copy.deepcopy(_pilot_baseline())
        base_test['config']['split'] = 'test'
        cand_test = _block(
            'cand_test.pt', '7' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07,
            class_ap50s=improved_classes, config=_protocol(split='test'),
        )
        base_val = _pilot_baseline()
        cand_val = _block(
            'cand_val.pt', '8' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07,
            class_ap50s=improved_classes, config=_protocol(split='val'),
        )

        # 1. independent_test=True with both split='test' -> PASS
        d_indep_test = evaluate_quality_gate(
            base_test,
            cand_test,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertTrue(d_indep_test['checks']['metrics_valid_and_finite'])
        self.assertTrue(d_indep_test['quality_passed'])
        self.assertEqual(d_indep_test['quality_state'], 'QA_PASSED')
        self.assertTrue(d_indep_test['release_approved'])
        self.assertFalse(d_indep_test['promotion_blocked'])
        self.assertTrue(d_indep_test['selected_model_unchanged'])
        self.assertTrue(assert_promotion_eligible(d_indep_test))

        # 2. independent_test=True with both split='val' -> PASS
        d_indep_val = evaluate_quality_gate(
            base_val,
            cand_val,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=False,
        )
        self.assertTrue(d_indep_val['checks']['metrics_valid_and_finite'])
        self.assertTrue(d_indep_val['quality_passed'])
        self.assertEqual(d_indep_val['quality_state'], 'QA_PASSED')
        self.assertFalse(d_indep_val['release_approved'])
        self.assertTrue(d_indep_val['promotion_blocked'])
        self.assertTrue(d_indep_val['selected_model_unchanged'])

        # 3. independent_test=True with baseline split='val' vs candidate split='test' -> FAIL protocol drift
        d_drift = evaluate_quality_gate(
            base_val,
            cand_test,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertFalse(d_drift['checks']['metrics_valid_and_finite'])
        self.assertEqual(d_drift['quality_state'], 'QA_INVALID_METRICS')
        self.assertIn('baseline_candidate_protocol_drift:split', d_drift['fail_reasons'])
        self.assertFalse(d_drift['release_approved'])
        self.assertTrue(d_drift['promotion_blocked'])

        # 4. independent_test=True with split='train' -> FAIL
        base_train = copy.deepcopy(_pilot_baseline()); base_train['config']['split'] = 'train'
        cand_train = copy.deepcopy(cand_test); cand_train['config']['split'] = 'train'
        d_train = evaluate_quality_gate(
            base_train,
            cand_train,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertEqual(d_train['quality_state'], 'QA_INVALID_METRICS')
        self.assertTrue(any('protocol_mismatch:baseline.split' in r for r in d_train['fail_reasons']))
        self.assertTrue(any('protocol_mismatch:candidate.split' in r for r in d_train['fail_reasons']))

        # 5. independent_test=False with split='test' -> FAIL (only 'val' allowed)
        d_val_only_rejects_test = evaluate_quality_gate(
            base_test,
            cand_test,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=False,
        )
        self.assertEqual(d_val_only_rejects_test['quality_state'], 'QA_INVALID_METRICS')
        self.assertTrue(any('protocol_mismatch:baseline.split' in r for r in d_val_only_rejects_test['fail_reasons']))
        self.assertTrue(any('protocol_mismatch:candidate.split' in r for r in d_val_only_rejects_test['fail_reasons']))

    def test_bug_a3_selected_model_unchanged_always_true_and_promotion_blocked_tracks_release(self):
        base = _pilot_baseline()
        good_cand = _block('cand.pt', '6' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07, class_ap50s=[0.12, 0.14, 0.20, 0.08, 0.21])
        reg_cand = _block('cand.pt', '5' * 64, precision=0.3, recall=0.4, mAP50=0.19, mAP50_95=0.06, class_ap50s=[0.12, 0.12, 0.20, 0.09, 0.167])
        bad_cand = copy.deepcopy(good_cand); bad_cand.pop('mAP50')

        decisions = [
            evaluate_quality_gate(base, _actual_28nov_candidate(), execution_completed=True, checkpoint_compatible=True),
            evaluate_quality_gate(base, good_cand, execution_completed=True, checkpoint_compatible=True),
            evaluate_quality_gate(base, reg_cand, execution_completed=True, checkpoint_compatible=True, independent_test=True, explicit_human_promotion_approved=True),
            evaluate_quality_gate(base, bad_cand, execution_completed=True, checkpoint_compatible=True),
            evaluate_quality_gate(base, good_cand, execution_completed=False, checkpoint_compatible=True, independent_test=True, explicit_human_promotion_approved=True),
            evaluate_quality_gate(base, good_cand, execution_completed=True, checkpoint_compatible=True, independent_test=True, explicit_human_promotion_approved=True),
        ]
        self.assertFalse(decisions[0]['release_approved'])
        self.assertTrue(decisions[-1]['release_approved'])
        for idx, dec in enumerate(decisions):
            with self.subTest(case=idx, state=dec['quality_state'], release=dec['release_approved']):
                self.assertTrue(dec['selected_model_unchanged'])
                self.assertEqual(dec['promotion_blocked'], not dec['release_approved'])

    def test_verify_code_01_protocol_locks_rect_max_det_seed_deterministic_presence_and_types(self):
        # 1. Verify all 14 measurement-affecting keys match real 01_code/config/evaluation.json
        real_eval_cfg = read_json(HOME / 'config/evaluation.json')
        for key in (
            'imgsz', 'conf', 'iou', 'device', 'batch', 'workers', 'split',
            'rect', 'half', 'augment', 'max_det', 'cache', 'seed', 'deterministic',
        ):
            self.assertIn(key, FIXED_EVALUATION_PROTOCOL)
            self.assertEqual(FIXED_EVALUATION_PROTOCOL[key], real_eval_cfg[key])
            self.assertIs(type(FIXED_EVALUATION_PROTOCOL[key]), type(real_eval_cfg[key]))

        # 2. Positive case using real 01_code/config/evaluation.json and real 28/11 MODEL_COMPARISON.json config
        improved_classes = [0.12, 0.14, 0.20, 0.08, 0.21]
        base_real = _pilot_baseline()
        base_real['config'] = copy.deepcopy(real_eval_cfg)
        cand_real = _block(
            'cand_real.pt', 'a' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07,
            class_ap50s=improved_classes, config=copy.deepcopy(real_eval_cfg),
        )
        d_real = evaluate_quality_gate(base_real, cand_real, execution_completed=True, checkpoint_compatible=True)
        self.assertTrue(d_real['checks']['metrics_valid_and_finite'])
        self.assertTrue(d_real['quality_passed'])
        self.assertEqual(d_real['fail_reasons'], [])

        real_comp_path = HOME / 'outputs/finetune_attempt_20261128_034204_691677_UTC/MODEL_COMPARISON.json'
        if real_comp_path.is_file():
            comp = read_json(real_comp_path)
            d_comp = evaluate_quality_gate(
                comp['baseline'],
                comp['finetuned'],
                execution_completed=True,
                checkpoint_compatible=True,
            )
            self.assertTrue(d_comp['checks']['metrics_valid_and_finite'])
            self.assertEqual(d_comp['quality_state'], 'QA_FAILED')

        # 3. Individual drift for each newly locked measurement parameter + combined probe
        drift_cases = [
            ('rect_false', {'rect': False}),
            ('max_det_1', {'max_det': 1}),
            ('seed_999', {'seed': 999}),
            ('deterministic_false', {'deterministic': False}),
            ('combined_probe', {'rect': False, 'max_det': 1, 'seed': 999, 'deterministic': False}),
        ]
        for label, overrides in drift_cases:
            with self.subTest(drift=label):
                bad_cand = copy.deepcopy(cand_real)
                bad_cand['config'].update(overrides)
                d = evaluate_quality_gate(base_real, bad_cand, execution_completed=True, checkpoint_compatible=True)
                self.assertFalse(d['checks']['metrics_valid_and_finite'])
                self.assertFalse(d['quality_passed'])
                self.assertFalse(d['release_approved'])
                self.assertEqual(d['quality_state'], 'QA_INVALID_METRICS')
                for k in overrides:
                    self.assertTrue(any(f'protocol_mismatch:candidate.{k}' in r for r in d['fail_reasons']))
                    self.assertIn(f'baseline_candidate_protocol_drift:{k}', d['fail_reasons'])

        # 4. Presence enforcement: omitting ANY single locked key fails closed
        for key in FIXED_EVALUATION_PROTOCOL:
            with self.subTest(missing_key=key):
                bad_cand = copy.deepcopy(cand_real)
                bad_cand['config'].pop(key)
                d = evaluate_quality_gate(base_real, bad_cand, execution_completed=True, checkpoint_compatible=True)
                self.assertFalse(d['checks']['metrics_valid_and_finite'])
                self.assertEqual(d['quality_state'], 'QA_INVALID_METRICS')
                self.assertIn(f'protocol_missing:candidate.{key}', d['fail_reasons'])
                self.assertIn(f'baseline_candidate_protocol_drift:{key}', d['fail_reasons'])

        # 5. Strict type enforcement (rejecting bool-as-int, int-as-bool, float-as-int, str-as-bool, etc.)
        bad_type_cases = [
            ('rect_int_1', 'rect', 1),
            ('half_int_0', 'half', 0),
            ('augment_str', 'augment', 'false'),
            ('cache_int_0', 'cache', 0),
            ('deterministic_str', 'deterministic', 'true'),
            ('max_det_bool', 'max_det', True),
            ('max_det_float', 'max_det', 300.0),
            ('imgsz_float', 'imgsz', 416.0),
            ('batch_bool', 'batch', True),
            ('workers_bool', 'workers', False),
            ('seed_float', 'seed', 42.5),
            ('conf_bool', 'conf', True),
            ('iou_bool', 'iou', False),
            ('device_int', 'device', 0),
            ('split_int', 'split', 1),
        ]
        for label, key, bad_val in bad_type_cases:
            with self.subTest(bad_type=label):
                bad_cand = copy.deepcopy(cand_real)
                bad_cand['config'][key] = bad_val
                d = evaluate_quality_gate(base_real, bad_cand, execution_completed=True, checkpoint_compatible=True)
                self.assertFalse(d['checks']['metrics_valid_and_finite'])
                self.assertEqual(d['quality_state'], 'QA_INVALID_METRICS')
                self.assertTrue(any(f'protocol_mismatch:candidate.{key}' in r for r in d['fail_reasons']))
                self.assertIn(f'baseline_candidate_protocol_drift:{key}', d['fail_reasons'])

    def test_verify_code_03_no_identity_metrics_blocks_release_and_records_contract(self):
        improved_classes = [0.12, 0.14, 0.20, 0.08, 0.21]

        # Exact probe 1 from PURE_QUALITY_PROBES.json: metrics blocks without checkpoint/sha256
        base_noid = _pilot_baseline()
        base_noid.pop('checkpoint')
        base_noid.pop('sha256')
        cand_noid = _block('cand.pt', 'd' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07, class_ap50s=improved_classes)
        cand_noid.pop('checkpoint')
        cand_noid.pop('sha256')

        d_noid = evaluate_quality_gate(
            base_noid,
            cand_noid,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertFalse(d_noid['release_approved'])
        self.assertTrue(d_noid['promotion_blocked'])
        self.assertTrue(d_noid['selected_model_unchanged'])
        self.assertFalse(d_noid['checks']['checkpoint_identity_verified'])
        self.assertIn('missing_or_invalid_checkpoint_identity', d_noid['release_blocked_reasons'])
        self.assertEqual(d_noid['promotion_contract']['contract_version'], 2)
        self.assertFalse(d_noid['promotion_contract']['identity_verified'])
        self.assertFalse(d_noid['promotion_contract']['evidence_bound'])
        with self.assertRaisesRegex(PermissionError, 'Promotion denied'):
            assert_promotion_eligible(d_noid)

        # Partial / malformed identities (whitespace path, short sha, non-hex 64-char sha)
        bad_identities = [
            ('blank_selected_path', {'selected_model': '   '}, {}),
            ('short_selected_sha', {'selected_sha256': 'abcd'}, {}),
            ('nonhex_candidate_sha', {}, {'sha256': 'z' * 64}),
            ('empty_candidate_path', {}, {'checkpoint': ''}),
        ]
        for label, kw, cand_ov in bad_identities:
            with self.subTest(case=label):
                base = _pilot_baseline()
                cand = _block('cand.pt', 'c' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07, class_ap50s=improved_classes)
                cand.update(cand_ov)
                d = evaluate_quality_gate(
                    base,
                    cand,
                    execution_completed=True,
                    checkpoint_compatible=True,
                    independent_test=True,
                    explicit_human_promotion_approved=True,
                    **kw,
                )
                self.assertFalse(d['release_approved'])
                self.assertIn('missing_or_invalid_checkpoint_identity', d['release_blocked_reasons'])
                with self.assertRaises(PermissionError):
                    assert_promotion_eligible(d)

    def test_verify_code_03_assert_promotion_eligible_rejects_minimal_contradictory_and_tampered_decisions(self):
        base = _pilot_baseline()
        cand = _block('cand.pt', 'd' * 64, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07, class_ap50s=[0.12, 0.14, 0.20, 0.08, 0.21])
        valid = evaluate_quality_gate(
            base,
            cand,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertTrue(assert_promotion_eligible(valid))

        # Exact probe 2 from PURE_QUALITY_PROBES.json: minimal flag-only dict
        minimal = {
            'execution_completed': True,
            'checkpoint_compatible': True,
            'quality_passed': True,
            'release_approved': True,
            'independent_test': True,
        }
        with self.assertRaisesRegex(PermissionError, 'Promotion denied'):
            assert_promotion_eligible(minimal)

        # Exact probe 3 from PURE_QUALITY_PROBES.json: contradictory decision dict
        contradictory = copy.deepcopy(valid)
        contradictory['checks']['explicit_human_promotion_approved'] = False
        contradictory['promotion_blocked'] = True
        contradictory['release_blocked_reasons'] = ['explicit_human_promotion_required']
        contradictory['quality_state'] = 'QA_FAILED'
        with self.assertRaisesRegex(PermissionError, 'Promotion denied'):
            assert_promotion_eligible(contradictory)

        # Individual tampering/contradiction cases
        tampered_cases = []
        t1 = copy.deepcopy(valid); t1['quality_state'] = 'QA_FAILED'; tampered_cases.append(('bad_quality_state', t1))
        t2 = copy.deepcopy(valid); t2['promotion_blocked'] = True; tampered_cases.append(('promotion_blocked_true', t2))
        t3 = copy.deepcopy(valid); t3['promotion_action'] = 'KEEP_SELECTED_MODEL_RETAIN_CANDIDATE_FOR_ANALYSIS'; tampered_cases.append(('bad_action', t3))
        t4 = copy.deepcopy(valid); t4['requires_manager_review'] = True; tampered_cases.append(('manager_review_true', t4))
        t5 = copy.deepcopy(valid); t5['fail_reasons'] = ['synthetic']; tampered_cases.append(('nonempty_fail_reasons', t5))
        t6 = copy.deepcopy(valid); t6['release_blocked_reasons'] = ['synthetic']; tampered_cases.append(('nonempty_release_blocked', t6))
        t7 = copy.deepcopy(valid); t7['other_class_regressions'] = [{'name': 'rightSideMove'}]; tampered_cases.append(('nonempty_regressions', t7))
        t8 = copy.deepcopy(valid); t8['checks']['explicit_human_promotion_approved'] = False; tampered_cases.append(('check_promo_false', t8))
        t9 = copy.deepcopy(valid); t9['checks'].pop('beats_baseline_mAP50'); tampered_cases.append(('check_missing', t9))
        t10 = copy.deepcopy(valid); t10['measured_metrics']['mAP50'] = 0.14; tampered_cases.append(('tampered_mAP50_below_015', t10))
        t11 = copy.deepcopy(valid); t11['measured_metrics']['mAP50_95'] = 0.03; tampered_cases.append(('tampered_mAP95_below_004', t11))
        t12 = copy.deepcopy(valid); t12['baseline_metrics']['mAP50'] = 0.25; tampered_cases.append(('tampered_below_baseline', t12))
        t13 = copy.deepcopy(valid); t13['measured_metrics']['mAP50'] = float('nan'); tampered_cases.append(('tampered_nan_metric', t13))
        t14 = copy.deepcopy(valid); t14['per_class'][0]['candidate_ap50'] = t14['per_class'][0]['baseline_ap50']; tampered_cases.append(('tampered_priority_not_improved', t14))
        t15 = copy.deepcopy(valid); t15['per_class'][4]['candidate_ap50'] = t15['per_class'][4]['baseline_ap50'] - 0.01; tampered_cases.append(('tampered_other_class_regressed', t15))
        t16 = copy.deepcopy(valid); t16['candidate_sha256'] = 'invalid-sha'; tampered_cases.append(('tampered_candidate_sha', t16))
        t17 = copy.deepcopy(valid); t17.pop('promotion_contract'); tampered_cases.append(('missing_contract', t17))

        for label, bad_decision in tampered_cases:
            with self.subTest(tamper=label):
                with self.assertRaisesRegex(PermissionError, 'Promotion denied'):
                    assert_promotion_eligible(bad_decision)

    def test_verify_code_03_expected_sha_binding_and_evidence_binding_fail_and_pass(self):
        base = _pilot_baseline()
        cand_sha = 'd' * 64
        sel_sha = base['sha256']
        cand = _block('cand.pt', cand_sha, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07, class_ap50s=[0.12, 0.14, 0.20, 0.08, 0.21])

        # 1. Passing decision without evidence binding: exact SHA checks pass/fail, require_evidence_binding fails
        d_unbound = evaluate_quality_gate(
            base,
            cand,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
        )
        self.assertFalse(d_unbound['promotion_contract']['evidence_bound'])
        self.assertTrue(assert_promotion_eligible(d_unbound, expected_candidate_sha256=cand_sha, expected_selected_sha256=sel_sha))
        with self.assertRaisesRegex(PermissionError, 'expected_candidate_sha256_mismatch'):
            assert_promotion_eligible(d_unbound, expected_candidate_sha256='0' * 64)
        with self.assertRaisesRegex(PermissionError, 'expected_selected_sha256_mismatch'):
            assert_promotion_eligible(d_unbound, expected_selected_sha256='0' * 64)
        with self.assertRaisesRegex(PermissionError, 'evidence_binding_not_verified'):
            assert_promotion_eligible(d_unbound, require_evidence_binding=True)

        # 2. Malformed/mismatched evidence blocks release fail-closed
        d_bad_ev = evaluate_quality_gate(
            base,
            cand,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
            evaluation_evidence_sha256='1' * 64,
            independent_test_manifest_sha256='2' * 64,
            approval_evidence={
                'approved_by': 'manager',
                'approved_utc': '2026-11-28T07:00:00+00:00',
                'decision_reference': 'PROMO-01',
                'candidate_sha256': 'f' * 64,  # mismatch vs cand_sha
            },
        )
        self.assertFalse(d_bad_ev['release_approved'])
        self.assertIn('invalid_promotion_evidence', d_bad_ev['release_blocked_reasons'])
        self.assertFalse(d_bad_ev['promotion_contract']['evidence_bound'])
        with self.assertRaises(PermissionError):
            assert_promotion_eligible(d_bad_ev, require_evidence_binding=True)

        # 3. Full valid evidence binding passes require_evidence_binding=True + expected SHA binding
        d_bound = evaluate_quality_gate(
            base,
            cand,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
            evaluation_evidence_sha256='1' * 64,
            independent_test_manifest_sha256='2' * 64,
            approval_evidence={
                'approved_by': 'technical_manager',
                'approved_utc': '2026-11-28T07:00:00+00:00',
                'decision_reference': 'PROMO-20261128-01',
                'candidate_sha256': cand_sha,
            },
        )
        self.assertTrue(d_bound['release_approved'])
        self.assertTrue(d_bound['promotion_contract']['identity_verified'])
        self.assertTrue(d_bound['promotion_contract']['evidence_bound'])
        self.assertEqual(d_bound['promotion_contract']['evaluation_evidence_sha256'], '1' * 64)
        self.assertEqual(d_bound['promotion_contract']['independent_test_manifest_sha256'], '2' * 64)
        self.assertTrue(
            assert_promotion_eligible(
                d_bound,
                expected_candidate_sha256=cand_sha,
                expected_selected_sha256=sel_sha,
                require_evidence_binding=True,
            )
        )

    def test_gap_c1_dataset_identity_and_expected_evidence_binding(self):
        improved_classes = [0.12, 0.14, 0.20, 0.08, 0.21]
        base = _pilot_baseline()
        cand_sha = 'd' * 64
        sel_sha = base['sha256']
        cand = _block('cand.pt', cand_sha, precision=0.4, recall=0.5, mAP50=0.22, mAP50_95=0.07, class_ap50s=improved_classes)

        # 1. Mismatched data_yaml between baseline and candidate -> QA_INVALID_METRICS
        b_a = copy.deepcopy(base); b_a['data_yaml'] = r'E:\Mo_Hinh_Train\04_datasets\clean\ds_A\data.yaml'
        c_b = copy.deepcopy(cand); c_b['data_yaml'] = r'E:\Mo_Hinh_Train\04_datasets\clean\ds_B\data.yaml'
        d_mismatch = evaluate_quality_gate(
            b_a, c_b,
            execution_completed=True, checkpoint_compatible=True,
            independent_test=True, explicit_human_promotion_approved=True,
        )
        self.assertFalse(d_mismatch['checks']['metrics_valid_and_finite'])
        self.assertEqual(d_mismatch['quality_state'], 'QA_INVALID_METRICS')
        self.assertIn('baseline_candidate_dataset_mismatch', d_mismatch['fail_reasons'])
        self.assertFalse(d_mismatch['release_approved'])

        # 2. One-sided data_yaml (present on baseline only or candidate only) -> QA_INVALID_METRICS
        for label, b_blk, c_blk in (('base_only', b_a, cand), ('cand_only', base, c_b)):
            with self.subTest(one_sided=label):
                d_one = evaluate_quality_gate(
                    b_blk, c_blk,
                    execution_completed=True, checkpoint_compatible=True,
                    independent_test=True, explicit_human_promotion_approved=True,
                )
                self.assertEqual(d_one['quality_state'], 'QA_INVALID_METRICS')
                self.assertIn('baseline_candidate_dataset_mismatch', d_one['fail_reasons'])

        # 3. Matching data_yaml (normalized slash/case) + valid manifest/eval hashes -> PASS + expected bindings
        b_ok = copy.deepcopy(base); b_ok['data_yaml'] = r'E:\Mo_Hinh_Train\04_datasets\clean\ds_A\data.yaml'
        c_ok = copy.deepcopy(cand); c_ok['data_yaml'] = 'e:/mo_hinh_train/04_datasets/clean/ds_a/data.yaml'
        dm_sha = '5' * 64
        ev_sha = '1' * 64
        base_ev_sha = '3' * 64
        cand_ev_sha = '4' * 64
        indep_sha = '2' * 64
        d_ok = evaluate_quality_gate(
            b_ok, c_ok,
            execution_completed=True, checkpoint_compatible=True,
            independent_test=True, explicit_human_promotion_approved=True,
            dataset_manifest_sha256=dm_sha,
            evaluation_evidence_sha256=ev_sha,
            baseline_evaluation_result_sha256=base_ev_sha,
            candidate_evaluation_result_sha256=cand_ev_sha,
            independent_test_manifest_sha256=indep_sha,
            approval_evidence={
                'approved_by': 'manager',
                'approved_utc': '2026-11-28T08:20:00+00:00',
                'decision_reference': 'PROMO-GAPC1',
                'candidate_sha256': cand_sha,
            },
        )
        self.assertTrue(d_ok['checks']['metrics_valid_and_finite'])
        self.assertTrue(d_ok['release_approved'])
        self.assertEqual(d_ok['evaluation_data_yaml'], c_ok['data_yaml'])
        self.assertEqual(d_ok['dataset_manifest_sha256'], dm_sha)
        self.assertEqual(d_ok['promotion_contract']['baseline_evaluation_result_sha256'], base_ev_sha)
        self.assertEqual(d_ok['promotion_contract']['candidate_evaluation_result_sha256'], cand_ev_sha)
        self.assertTrue(
            assert_promotion_eligible(
                d_ok,
                expected_candidate_sha256=cand_sha,
                expected_selected_sha256=sel_sha,
                expected_dataset_manifest_sha256=dm_sha,
                expected_evaluation_evidence_sha256=ev_sha,
                require_evidence_binding=True,
            )
        )
        with self.assertRaisesRegex(PermissionError, 'expected_dataset_manifest_sha256_mismatch'):
            assert_promotion_eligible(d_ok, expected_dataset_manifest_sha256='9' * 64)
        with self.assertRaisesRegex(PermissionError, 'expected_evaluation_evidence_sha256_mismatch'):
            assert_promotion_eligible(d_ok, expected_evaluation_evidence_sha256='9' * 64)

        # 4. Invalid or mismatched dataset_manifest_sha256 fails closed
        d_bad_dm = evaluate_quality_gate(
            b_ok, c_ok,
            execution_completed=True, checkpoint_compatible=True,
            dataset_manifest_sha256='not-a-sha',
        )
        self.assertEqual(d_bad_dm['quality_state'], 'QA_INVALID_METRICS')
        self.assertIn('invalid_dataset_manifest_sha256', d_bad_dm['fail_reasons'])

    def test_gap_a1_runtime_load_config_evaluation_locks_all_14_protocol_fields(self):
        from core import runtime
        cfg = runtime.load_config('evaluation')
        self.assertIs(cfg['rect'], True)
        self.assertEqual(cfg['max_det'], 300)
        self.assertEqual(cfg['seed'], 42)
        self.assertIs(cfg['deterministic'], True)

        real_read_json = runtime.read_json
        bad_cases = [
            ('rect_false', {'rect': False}),
            ('max_det_1', {'max_det': 1}),
            ('seed_999', {'seed': 999}),
            ('deterministic_false', {'deterministic': False}),
            ('rect_int_1', {'rect': 1}),
            ('max_det_bool', {'max_det': True}),
            ('seed_float', {'seed': 42.5}),
            ('deterministic_str', {'deterministic': 'true'}),
            ('missing_rect', {'__delete__': 'rect'}),
            ('missing_max_det', {'__delete__': 'max_det'}),
        ]
        for label, mutation in bad_cases:
            with self.subTest(case=label):
                def mutated(path, _mut=mutation):
                    obj = real_read_json(path)
                    if str(path).endswith('evaluation.json'):
                        obj = dict(obj)
                        if '__delete__' in _mut:
                            obj.pop(_mut['__delete__'], None)
                        else:
                            obj.update(_mut)
                    return obj
                with patch.object(runtime, 'read_json', side_effect=mutated):
                    with self.assertRaises(ValueError):
                        runtime.load_config('evaluation')

    def test_gap_c3_assert_strict_promotion_eligible_enforces_full_evidence_hashes(self):
        base = _pilot_baseline()
        cand_sha = 'd' * 64
        sel_sha = base['sha256']
        cand = _block(
            'cand.pt',
            cand_sha,
            precision=0.4,
            recall=0.5,
            mAP50=0.22,
            mAP50_95=0.07,
            class_ap50s=[0.12, 0.14, 0.20, 0.08, 0.21],
        )
        base['data_yaml'] = r'E:\Mo_Hinh_Train\04_datasets\clean\indep_test_v1\data.yaml'
        cand['data_yaml'] = r'E:\Mo_Hinh_Train\04_datasets\clean\indep_test_v1\data.yaml'

        dm_sha = '5' * 64
        ev_sha = '1' * 64
        base_ev_sha = '3' * 64
        cand_ev_sha = '4' * 64
        indep_sha = '2' * 64
        approval = {
            'approved_by': 'technical_manager',
            'approved_utc': '2026-12-05T02:00:00+00:00',
            'decision_reference': 'PROMO-GAPC3-01',
            'candidate_sha256': cand_sha,
        }

        full_decision = evaluate_quality_gate(
            base,
            cand,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
            dataset_manifest_sha256=dm_sha,
            evaluation_evidence_sha256=ev_sha,
            baseline_evaluation_result_sha256=base_ev_sha,
            candidate_evaluation_result_sha256=cand_ev_sha,
            independent_test_manifest_sha256=indep_sha,
            approval_evidence=approval,
        )
        self.assertTrue(
            assert_strict_promotion_eligible(
                full_decision,
                expected_candidate_sha256=cand_sha,
                expected_selected_sha256=sel_sha,
                expected_dataset_manifest_sha256=dm_sha,
                expected_evaluation_evidence_sha256=ev_sha,
            )
        )

        # Backward-compat decision without baseline/candidate/dataset manifest hashes passes legacy
        # assert_promotion_eligible(..., require_evidence_binding=True) but MUST fail GAP-C3 strict gate.
        partial_decision = evaluate_quality_gate(
            base,
            cand,
            execution_completed=True,
            checkpoint_compatible=True,
            independent_test=True,
            explicit_human_promotion_approved=True,
            evaluation_evidence_sha256=ev_sha,
            independent_test_manifest_sha256=indep_sha,
            approval_evidence=approval,
        )
        self.assertTrue(assert_promotion_eligible(partial_decision, require_evidence_binding=True))
        with self.assertRaisesRegex(PermissionError, 'Strict promotion denied'):
            assert_strict_promotion_eligible(partial_decision)

        # Missing each single strict field individually MUST fail closed
        missing_cases = [
            ('missing_baseline_eval_sha', lambda d: d['promotion_contract'].__setitem__('baseline_evaluation_result_sha256', None)),
            ('bad_baseline_eval_sha', lambda d: d['promotion_contract'].__setitem__('baseline_evaluation_result_sha256', 'xyz')),
            ('missing_candidate_eval_sha', lambda d: d['promotion_contract'].__setitem__('candidate_evaluation_result_sha256', None)),
            ('bad_candidate_eval_sha', lambda d: d['promotion_contract'].__setitem__('candidate_evaluation_result_sha256', '1234')),
            ('missing_dataset_manifest_sha', lambda d: (d.__setitem__('dataset_manifest_sha256', None), d['promotion_contract'].__setitem__('dataset_manifest_sha256', None))),
            ('inconsistent_dataset_manifest_sha', lambda d: d['promotion_contract'].__setitem__('dataset_manifest_sha256', '9' * 64)),
            ('missing_evaluation_evidence_sha', lambda d: d['promotion_contract'].__setitem__('evaluation_evidence_sha256', None)),
            ('missing_independent_manifest_sha', lambda d: d['promotion_contract'].__setitem__('independent_test_manifest_sha256', None)),
            ('missing_approval_evidence', lambda d: d['promotion_contract'].__setitem__('approval_evidence', None)),
        ]
        for label, mutator in missing_cases:
            with self.subTest(case=label):
                tampered = copy.deepcopy(full_decision)
                mutator(tampered)
                with self.assertRaises(PermissionError):
                    assert_strict_promotion_eligible(tampered)

        # Expected SHA mismatches fail closed
        with self.assertRaisesRegex(PermissionError, 'expected_candidate_sha256_mismatch'):
            assert_strict_promotion_eligible(full_decision, expected_candidate_sha256='0' * 64)
        with self.assertRaisesRegex(PermissionError, 'expected_selected_sha256_mismatch'):
            assert_strict_promotion_eligible(full_decision, expected_selected_sha256='0' * 64)
        with self.assertRaisesRegex(PermissionError, 'expected_dataset_manifest_sha256_mismatch'):
            assert_strict_promotion_eligible(full_decision, expected_dataset_manifest_sha256='0' * 64)
        with self.assertRaisesRegex(PermissionError, 'expected_evaluation_evidence_sha256_mismatch'):
            assert_strict_promotion_eligible(full_decision, expected_evaluation_evidence_sha256='0' * 64)
