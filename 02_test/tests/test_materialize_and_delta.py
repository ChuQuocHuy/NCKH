"""Comprehensive WP-09 tests for controlled dataset materialization v2 and DELTA-01..06 remediation dry-run."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from unittest.mock import patch

from tests.support import FixtureCase
from core import dataset as core_dataset
from core.dataset import training_data_gate
from core.review import create_session, export_manifest, save_decision, verify_review_record
from core.runtime import (
    CLEAN_DATASETS_DIR,
    CODE_DIR,
    CODE_RUNS_DIR,
    NAMES,
    WORKSPACE_ROOT,
    load_config,
    read_json,
    sha256,
)
from scripts import delta_remediation
from scripts import materialize_dataset


class ControlledMaterializationTests(FixtureCase):
    def _distinct_pair(self, split, stem, cid, seed):
        from PIL import Image

        img = self.root / 'raw_src' / split / 'images' / f'{stem}.png'
        lbl = self.root / 'raw_src' / split / 'labels' / f'{stem}.txt'
        img.parent.mkdir(parents=True, exist_ok=True)
        lbl.parent.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        pixels = bytes(rng.randrange(256) for _ in range(64 * 64 * 3))
        Image.frombytes('RGB', (64, 64), pixels).save(img)
        lbl.write_text(f'{cid} 0.5 0.5 0.25 0.25\n', encoding='utf-8')
        return img, lbl

    def _build_reviewed_five_class_export(self, *, include_val=True, train_classes=(0, 1, 2, 3, 4)):
        intake_rows = []
        for idx, cid in enumerate(train_classes):
            img, lbl = self._distinct_pair('train', f'tr_{idx}_{cid}', cid, seed=1000 + idx * 37)
            intake_rows.append(self.row(
                img,
                lbl,
                split='train',
                source_id='room-train',
                session_id='sess-train-01',
                scene_id='cam-train-01',
                group_id='grp-train-01',
                dataset_id='wp09_synth_v1',
                original_role='train_candidate',
                approved=False,
            ))
        if include_val:
            for idx in range(5):
                img, lbl = self._distinct_pair('val', f'vl_{idx}', idx, seed=5000 + idx * 41)
                intake_rows.append(self.row(
                    img,
                    lbl,
                    split='val',
                    source_id='room-val',
                    session_id='sess-val-01',
                    scene_id='cam-val-01',
                    group_id='grp-val-01',
                    dataset_id='wp09_synth_v1',
                    original_role='validation',
                    approved=False,
                ))
        session = create_session(self.manifest(intake_rows))
        session_data = read_json(session / 'session.json')
        for rec in session_data['records']:
            objs = copy.deepcopy(rec['objects'])
            for obj in objs:
                obj['action'] = 'keep'
            save_decision(
                session,
                rec['item_id'],
                objs,
                status='approved',
                reviewer='wp09-reviewer',
                all_people_checked=True,
                people_count=len(objs),
            )
        return session, export_manifest(session)

    def test_end_to_end_review_to_materialize_dry_run_lock_execute_gate_and_tamper_checks(self):
        _, exported_manifest = self._build_reviewed_five_class_export()
        isolated_clean = self.root / 'isolated_clean_datasets'
        isolated_clean.mkdir()

        cfg_locked = dict(load_config('project'), dataset_materialization_enabled=False)
        cfg_unlocked = dict(load_config('project'), dataset_materialization_enabled=True)

        with patch.object(core_dataset, 'CLEAN_DATASETS_DIR', isolated_clean), \
             patch.object(materialize_dataset, 'CLEAN_DATASETS_DIR', isolated_clean):
            # 1. --dry-run (and default without --execute) succeeds with 0 writes
            buf_dry = io.StringIO()
            with patch.object(materialize_dataset, 'load_config', return_value=cfg_locked), \
                 redirect_stdout(buf_dry):
                rc_dry = materialize_dataset.main([
                    '--manifest', str(exported_manifest),
                    '--dataset-name', 'wp09_e2e_v2',
                ])
            self.assertEqual(rc_dry, 0)
            dry_res = json.loads(buf_dry.getvalue())
            self.assertEqual(dry_res['mode'], 'dry_run')
            self.assertTrue(dry_res['eligible'])
            self.assertFalse(dry_res['materialized'])
            self.assertTrue(dry_res['review_ledger_verified'])
            self.assertEqual(list(isolated_clean.iterdir()), [])

            # 2. --execute blocked with PermissionError when dataset_materialization_enabled=False
            with patch.object(materialize_dataset, 'load_config', return_value=cfg_locked):
                with self.assertRaisesRegex(PermissionError, 'locked'):
                    materialize_dataset.materialize_dataset(
                        exported_manifest,
                        dataset_name='wp09_e2e_v2',
                        execute=True,
                    )
                buf_blocked = io.StringIO()
                with redirect_stdout(buf_blocked):
                    rc_blocked = materialize_dataset.main([
                        '--manifest', str(exported_manifest),
                        '--dataset-name', 'wp09_e2e_v2',
                        '--execute',
                    ])
                self.assertEqual(rc_blocked, 2)
                self.assertFalse(json.loads(buf_blocked.getvalue())['materialized'])
                self.assertEqual(list(isolated_clean.iterdir()), [])

            # 3. --execute succeeds when dataset_materialization_enabled=True and passes training_data_gate 100%
            buf_exec = io.StringIO()
            with patch.object(materialize_dataset, 'load_config', return_value=cfg_unlocked), \
                 redirect_stdout(buf_exec):
                rc_exec = materialize_dataset.main([
                    '--manifest', str(exported_manifest),
                    '--dataset-name', 'wp09_e2e_v2',
                    '--execute',
                ])
            self.assertEqual(rc_exec, 0, buf_exec.getvalue())
            exec_res = json.loads(buf_exec.getvalue())
            self.assertTrue(exec_res['materialized'])
            self.assertTrue(exec_res['training_data_gate_passed'])

            target_root = Path(exec_res['target_root'])
            self.assertTrue(target_root.is_relative_to(isolated_clean))
            self.assertTrue(target_root.name.startswith('wp09_e2e_v2_'))
            for rel in ('data.yaml', 'train.txt', 'val.txt', 'manifest.json'):
                self.assertTrue((target_root / rel).is_file(), f'Missing {rel}')

            gate = training_data_gate(target_root / 'data.yaml')
            self.assertTrue(gate['passed'])
            self.assertTrue(gate['checks']['review_ledger_verified'])
            self.assertTrue(gate['checks']['disk_yolo_labels_match_reviewed_sha256'])
            self.assertTrue(gate['checks']['five_class_coverage_train_and_val'])

            # 4. Tampering a materialized image or label fails closed in both verify_review_record & training_data_gate
            mat_rows = read_json(target_root / 'manifest.json')
            first_row = mat_rows[0]
            mat_img = Path(first_row['image'])
            mat_lbl = Path(first_row['label'])
            orig_img_bytes = mat_img.read_bytes()
            orig_lbl_bytes = mat_lbl.read_bytes()

            # 4a. Tamper image
            mat_img.write_bytes(orig_img_bytes + b'X')
            with self.assertRaises(ValueError):
                verify_review_record(first_row)
            with self.assertRaises(ValueError):
                training_data_gate(target_root / 'data.yaml')
            mat_img.write_bytes(orig_img_bytes)

            # 4b. Tamper label
            mat_lbl.write_text('4 0.5 0.5 0.2 0.2\n', encoding='utf-8')
            with self.assertRaises(ValueError):
                verify_review_record(first_row)
            with self.assertRaises(ValueError):
                training_data_gate(target_root / 'data.yaml')
            mat_lbl.write_bytes(orig_lbl_bytes)

            # 4c. Copy outside CLEAN_DATASETS_DIR must be rejected even with matching SHA-256
            outside_dir = self.root / 'outside_clean'
            (outside_dir / 'images').mkdir(parents=True)
            (outside_dir / 'labels').mkdir(parents=True)
            out_img = outside_dir / 'images' / mat_img.name
            out_lbl = outside_dir / 'labels' / mat_lbl.name
            shutil.copy2(mat_img, out_img)
            shutil.copy2(mat_lbl, out_lbl)
            spoofed = dict(first_row, image=str(out_img), label=str(out_lbl))
            with self.assertRaises(ValueError):
                verify_review_record(spoofed)

            # Restored dataset still passes gate cleanly
            self.assertTrue(training_data_gate(target_root / 'data.yaml')['passed'])

    def test_materialize_fails_closed_on_unreviewed_unapproved_or_incomplete_manifests(self):
        # 1. Unapproved manifest rejected
        img, lbl = self._distinct_pair('train', 'unapp', 0, seed=77)
        unapp_manifest = self.manifest([self.row(img, lbl, approved=False)])
        with self.assertRaisesRegex(ValueError, 'approved=true'):
            materialize_dataset.materialize_dataset(unapp_manifest, execute=False)

        # 2. Declared approved=True WITHOUT human review ledger (review_ledger_verified=False) rejected
        unreviewed_manifest = self.manifest([self.row(img, lbl, approved=True)])
        with self.assertRaisesRegex(ValueError, 'Human review ledger'):
            materialize_dataset.materialize_dataset(unreviewed_manifest, execute=False)

        # 3. Missing val split rejected
        _, no_val_manifest = self._build_reviewed_five_class_export(include_val=False)
        with self.assertRaisesRegex(ValueError, 'val split'):
            materialize_dataset.materialize_dataset(no_val_manifest, execute=False)

        # 4. Missing class in train rejected
        _, missing_cls_manifest = self._build_reviewed_five_class_export(train_classes=(0, 1, 2, 4))
        with self.assertRaisesRegex(ValueError, 'all five classes'):
            materialize_dataset.materialize_dataset(missing_cls_manifest, execute=False)

        # 5. Unsafe dataset slug rejected
        _, valid_manifest = self._build_reviewed_five_class_export()
        with self.assertRaisesRegex(ValueError, '--dataset-name'):
            materialize_dataset.materialize_dataset(valid_manifest, dataset_name='../escape', execute=False)


class DeltaRemediationDryRunTests(FixtureCase):
    def setUp(self):
        super().setUp()
        self.live_manifest = CLEAN_DATASETS_DIR / 'user_confirmed_1820_20261126_070836_UTC' / 'manifest.json'
        self.assertTrue(self.live_manifest.is_file(), f'Expected read-only manifest: {self.live_manifest}')
        self.manifest_before_sha = sha256(self.live_manifest)

    def tearDown(self):
        self.assertEqual(sha256(self.live_manifest), self.manifest_before_sha)
        super().tearDown()

    def test_delta03_box_level_filtering_preserves_exact_413_boxes_on_211_multilabel_images(self):
        # Default: drop now-empty images (142) while preserving all 211 multi-label images & 413 other-class boxes
        report_path, report = delta_remediation.plan_delta_remediation(
            self.live_manifest,
            drop_unverified_malprac_pn=True,
        )
        self.assertTrue(report_path.is_file())
        self.assertTrue(report_path.is_relative_to(CODE_RUNS_DIR))
        self.assertIs(report['read_only'], True)
        self.assertIs(report['datasets_modified'], False)
        self.assertIs(report['approved_fabricated'], False)
        self.assertIs(report['rebox_coordinates_guessed'], False)

        d3 = report['deltas']['DELTA-03_drop_unverified_malprac_pn']
        self.assertTrue(d3['box_level_only'])
        self.assertEqual(d3['affected_images'], 353)
        self.assertEqual(d3['removed_passing_notes_boxes'], 486)
        self.assertEqual(d3['multi_label_images_preserved'], 211)
        self.assertEqual(d3['preserved_other_class_boxes'], 413)
        self.assertEqual(report['preserved_multi_label_image_count'], 211)
        self.assertEqual(report['preserved_multi_label_box_count'], 413)
        self.assertEqual(d3['empty_after_drop_images'], 142)
        self.assertEqual(d3['dropped_empty_images'], 142)
        self.assertEqual(d3['kept_empty_images'], 0)
        self.assertEqual(report['before']['train_images'], 1820)
        self.assertEqual(report['after']['train_images'], 1678)
        self.assertEqual(
            report['after']['train_boxes_by_class']['passingNotes'],
            report['before']['train_boxes_by_class']['passingNotes'] - 486,
        )
        # Non-passingNotes box counts are 100% preserved!
        for cls_name in NAMES:
            if cls_name != 'passingNotes':
                self.assertEqual(
                    report['after']['train_boxes_by_class'][cls_name],
                    report['before']['train_boxes_by_class'][cls_name],
                )

        # With --keep-empty-after-drop: retains the 142 empty images and emits explicit warning
        out_keep = self.root / 'delta03_keep_empty.json'
        _, report_keep = delta_remediation.plan_delta_remediation(
            self.live_manifest,
            drop_unverified_malprac_pn=True,
            keep_empty_after_drop=True,
            output_path=out_keep,
        )
        d3_keep = report_keep['deltas']['DELTA-03_drop_unverified_malprac_pn']
        self.assertEqual(report_keep['after']['train_images'], 1820)
        self.assertEqual(d3_keep['kept_empty_images'], 142)
        self.assertEqual(d3_keep['preserved_other_class_boxes'], 413)
        self.assertTrue(any('background confirmation' in w for w in report_keep['warnings']))

    def test_cap_malprac_per_video_30_produces_deterministic_739_train_images(self):
        out_a = self.root / 'cap30_a.json'
        out_b = self.root / 'cap30_b.json'
        _, rep_a = delta_remediation.plan_delta_remediation(
            self.live_manifest,
            cap_malprac_per_video=30,
            output_path=out_a,
        )
        _, rep_b = delta_remediation.plan_delta_remediation(
            self.live_manifest,
            cap_malprac_per_video=30,
            output_path=out_b,
        )
        self.assertEqual(rep_a['before']['train_images'], 1820)
        self.assertEqual(rep_a['after']['train_images'], 739)
        self.assertEqual(rep_b['after']['train_images'], 739)
        self.assertEqual(rep_a['after']['train_boxes_by_class'], rep_b['after']['train_boxes_by_class'])
        cap_info = rep_a['deltas']['cap_malprac_per_video']
        self.assertEqual(len(cap_info['after_by_video']), 7)
        self.assertTrue(all(v == 30 for v in cap_info['after_by_video'].values()))
        self.assertEqual(len(rep_a['rebox_queue']), rep_a['deltas']['DELTA-04_rebox_queue_summary']['remaining_rebox_required_images'])
        self.assertGreater(len(rep_a['rebox_queue']), 0)

    def test_delta01_and_delta05_emits_56_1_percent_correct_posture_warning_plus_delta02_and_delta06(self):
        out_warn = self.root / 'delta01_05.json'
        _, rep_warn = delta_remediation.plan_delta_remediation(
            self.live_manifest,
            drop_kushal=True,
            drop_cctv=True,
            output_path=out_warn,
        )
        self.assertEqual(rep_warn['deltas']['DELTA-01_drop_kushal']['dropped_images'], 89)
        self.assertEqual(rep_warn['deltas']['DELTA-05_drop_cctv']['dropped_images'], 80)
        self.assertEqual(rep_warn['after']['train_images'], 1820 - 89 - 80)
        self.assertTrue(
            any('56.1%' in w and 'correctPosture' in w and 'DELTA-01' in w and 'DELTA-05' in w for w in rep_warn['warnings']),
            rep_warn['warnings'],
        )

        # DELTA-02 swap-lr + DELTA-06 drop-apv5-dhash (4 advisory pairs)
        out_swap_d6 = self.root / 'delta02_06.json'
        _, rep_d26 = delta_remediation.plan_delta_remediation(
            self.live_manifest,
            swap_lr=True,
            drop_apv5_dhash=True,
            output_path=out_swap_d6,
        )
        d2 = rep_d26['deltas']['DELTA-02_swap_lr']
        self.assertEqual(d2['video_counts'], {'1_mp4': 82, '2_mp4': 265})
        self.assertEqual(d2['swapped_images'], 347)
        self.assertGreater(d2['swapped_left_to_right_boxes'] + d2['swapped_right_to_left_boxes'], 0)

        d6 = rep_d26['deltas']['DELTA-06_drop_apv5_dhash']
        self.assertEqual(d6['advisory_pairs_count'], 4)
        self.assertEqual(d6['dropped_images'], 4)
        self.assertEqual(rep_d26['after']['train_images'], 1816)

        # Refuses to write dry-run report under 04_datasets/
        with self.assertRaises(ValueError):
            delta_remediation.plan_delta_remediation(
                self.live_manifest,
                output_path=CLEAN_DATASETS_DIR / 'forbidden_delta_plan.json',
            )

    def test_malprac_video_id_matches_unprefixed_and_materialized_style_rows_and_full_1291(self):
        # (a) materialize_dataset.py-style row: image is index+sha12, source_image is unprefixed 1_mp4-...
        mat_style_row = {
            'source_id': 'class_room_malpractice_v2',
            'image': r'E:\Mo_Hinh_Train\04_datasets\clean\ds_v2\train\images\000001_a1b2c3d4e5f6.jpg',
            'source_image': r'E:\raw\train\images\1_mp4-0000_jpg.rf.5f2191df.jpg',
        }
        self.assertEqual(delta_remediation._malprac_video_id(mat_style_row), '1_mp4')

        # (b) unprefixed image filename directly
        unprefixed_row = {
            'source_id': 'class_room_malpractice_v2',
            'image': r'E:\Mo_Hinh_Train\04_datasets\clean\ds_v2\train\images\2_mp4-0010.jpg',
        }
        self.assertEqual(delta_remediation._malprac_video_id(unprefixed_row), '2_mp4')

        # (c) end-to-end swap-lr + cap-malprac-per-video on a synthetic materialized-style manifest
        img1, lbl1 = self.pair('train', '000001_a1b2c3d4e5f6', (10, 20, 30), '2 0.5 0.5 0.2 0.2\n')
        img2, lbl2 = self.pair('train', '000002_b2c3d4e5f6a1', (40, 50, 60), '4 0.5 0.5 0.2 0.2\n')
        img3, lbl3 = self.pair('train', '2_mp4-0010', (70, 80, 90), '2 0.5 0.5 0.2 0.2\n')
        synth_manifest = self.manifest([
            self.row(img1, lbl1, source_id='class_room_malpractice_v2', source_image=r'E:\raw\1_mp4-0000_jpg.rf.5f2191df.jpg'),
            self.row(img2, lbl2, source_id='class_room_malpractice_v2', source_image=r'E:\raw\1_mp4-0005_jpg.rf.6f2191df.jpg'),
            self.row(img3, lbl3, source_id='class_room_malpractice_v2'),
        ])
        _, synth_rep = delta_remediation.plan_delta_remediation(
            synth_manifest,
            swap_lr=True,
            cap_malprac_per_video=1,
            output_path=self.root / 'synth_mat_style_delta.json',
        )
        self.assertEqual(synth_rep['deltas']['DELTA-02_swap_lr']['video_counts'], {'1_mp4': 2, '2_mp4': 1})
        self.assertEqual(synth_rep['deltas']['DELTA-02_swap_lr']['swapped_images'], 3)
        self.assertEqual(synth_rep['deltas']['cap_malprac_per_video']['before_by_video'], {'1_mp4': 2, '2_mp4': 1})
        self.assertEqual(synth_rep['deltas']['cap_malprac_per_video']['after_by_video'], {'1_mp4': 1, '2_mp4': 1})
        self.assertEqual(synth_rep['after']['train_images'], 2)

        # (d) live user_confirmed_1820 matches 1291/1291 malprac rows (1_mp4=82, 2_mp4=265)
        live_rows = read_json(self.live_manifest)
        malprac_rows = [r for r in live_rows if r.get('split') == 'train' and r.get('source_id') == 'class_room_malpractice_v2']
        vids = [delta_remediation._malprac_video_id(r) for r in malprac_rows]
        self.assertEqual(len(malprac_rows), 1291)
        self.assertTrue(all(v is not None for v in vids))
        self.assertEqual(vids.count('1_mp4'), 82)
        self.assertEqual(vids.count('2_mp4'), 265)


class Wp09CliHelpAndImportSafetyTests(FixtureCase):
    def test_materialize_and_delta_plan_cli_help_and_import_safe(self):
        for cmd, expected_flags in (
            ([sys.executable, '-B', str(CODE_DIR / 'main.py'), 'materialize', '--help'], ('--manifest', '--dataset-name', '--dry-run', '--execute')),
            ([sys.executable, '-B', str(CODE_DIR / 'main.py'), 'delta-plan', '--help'], ('--manifest', '--drop-kushal', '--swap-lr', '--drop-unverified-malprac-pn', '--keep-empty-after-drop', '--cap-malprac-per-video', '--drop-cctv', '--drop-apv5-dhash')),
        ):
            with self.subTest(cmd=cmd):
                proc = subprocess.run(
                    cmd,
                    cwd=WORKSPACE_ROOT,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                for flag in expected_flags:
                    self.assertIn(flag, proc.stdout)
                self.assertNotIn('Traceback', proc.stderr)

        heavy_targets = ('torch', 'ultralytics', 'cv2', 'numpy', 'PIL', 'yaml')
        for mod_name in ('scripts.materialize_dataset', 'scripts.delta_remediation'):
            with self.subTest(module=mod_name):
                code = (
                    'import importlib, json, sys\n'
                    f'importlib.import_module({mod_name!r})\n'
                    f'targets = {heavy_targets!r}\n'
                    'heavy = [m for m in targets if m in sys.modules]\n'
                    'print(json.dumps({"heavy": heavy}))\n'
                )
                proc = subprocess.run(
                    [sys.executable, '-B', '-c', code],
                    cwd=CODE_DIR,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                payload = json.loads(proc.stdout.strip())
                self.assertEqual(payload['heavy'], [], f'Heavy modules loaded on import of {mod_name}: {payload["heavy"]}')
