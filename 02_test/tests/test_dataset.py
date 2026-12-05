import json
import shutil
import tempfile
import unicodedata
import unittest
from pathlib import Path
from unittest.mock import patch
from tests.support import FixtureCase
from core.dataset import (validate, parse_label, load_yaml, preparation_plan,
                          images_in_split, label_path, training_data_gate,
                          _known_recording_id)
from core.review import create_session, save_decision, export_manifest
from core.runtime import CLEAN_DATASETS_DIR, NAMES, read_json, setup, sha256

class DatasetTests(FixtureCase):
    def test_valid_detection_and_background(self):
        self.pair()
        self.pair(name='background', label='')
        result = validate(self.yaml(train='train/images'))
        self.assertTrue(result['technical_passed'])
        self.assertEqual(result['splits']['train']['empty_labels'], 1)
        self.assertFalse(result['training_ready'])

    def test_invalid_id_geometry_and_polygon(self):
        _, label = self.pair()
        cases = ['5 .5 .5 .2 .2', '-1 .5 .5 .2 .2', '0.5 .5 .5 .2 .2',
                 '0 nan .5 .2 .2', '0 .5 .5 inf .2', '0 .5 .5 0 .2',
                 '0 .5 .5 -.2 .2', '0 .95 .5 .2 .2', '0 .5 .5 1.1 .2',
                 '0 .1 .1 .2 .2 .3 .3']
        for text in cases:
            with self.subTest(label=text):
                label.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError):
                    parse_label(label)

    def test_duplicate_bbox_rejected(self):
        _, label = self.pair(label='0 .5 .5 .2 .2\n0 .5 .5 .2 .2\n')
        with self.assertRaisesRegex(ValueError, 'duplicate bbox'):
            parse_label(label)

    def test_missing_label(self):
        image, _ = self.pair()
        image.rename(image.with_name('without-label.png'))
        result = validate(self.yaml(train='train/images'))
        self.assertFalse(result['technical_passed'])
        self.assertTrue(any('missing_label' in e['error'] for e in result['errors']))
        self.assertTrue(any('orphan' in e['error'] for e in result['errors']))

    def test_orphan_in_empty_image_directory(self):
        images = self.root / 'train/images'
        labels = self.root / 'train/labels'
        images.mkdir(parents=True)
        labels.mkdir()
        (labels / 'lonely.txt').write_text('0 .5 .5 .2 .2', encoding='utf-8')
        result = validate(self.yaml(train='train/images'))
        self.assertTrue(any('orphan' in e['error'] for e in result['errors']))

    def test_corrupted_image(self):
        image, _ = self.pair()
        image.write_bytes(b'not an image')
        result = validate(self.yaml(train='train/images'))
        self.assertFalse(result['technical_passed'])

    def test_corrupt_image_never_calls_optional_codec_installation(self):
        import ultralytics.utils.checks as checks
        image, _ = self.pair()
        image.write_bytes(b'bad png')
        with patch.object(checks, 'check_requirements', side_effect=AssertionError('No codec installs')):
            result = validate(self.yaml(train='train/images'))
        self.assertFalse(result['technical_passed'])

    def test_exact_cross_split_duplication_even_when_label_invalid(self):
        self.pair()
        self.pair('val', label='99 .5 .5 .2 .2')
        result = validate(self.yaml(train='train/images', val='val/images'))
        self.assertTrue(any('cross-split' in e['error'] for e in result['errors']))
        self.assertFalse(result['technical_passed'])

    def test_near_duplicate_is_review_candidate(self):
        self.pair(color=(30, 60, 90))
        self.pair('val', color=(31, 61, 91))
        result = validate(self.yaml(train='train/images', val='val/images'))
        self.assertGreater(result['near_duplicate_cross_split_candidates'], 0)
        self.assertFalse(result['training_ready'])

    def test_subset_list_does_not_make_other_paired_labels_orphans(self):
        image, _ = self.pair()
        self.pair(name='other', color=(150, 70, 20))
        listing = self.root / 'val.txt'
        listing.write_text(str(image), encoding='utf-8')
        result = validate(self.yaml(val=str(listing)))
        self.assertTrue(result['technical_passed'])
        self.assertEqual(len(result['records']), 1)

    def test_repeated_image_path(self):
        image, _ = self.pair()
        listing = self.root / 'train.txt'
        listing.write_text(str(image) + '\n' + str(image), encoding='utf-8')
        self.assertFalse(validate(self.yaml(train=str(listing)))['technical_passed'])

    def test_relative_image_list(self):
        self.pair()
        listing = self.root / 'train.txt'
        listing.write_text('train/images/sample.png', encoding='utf-8')
        self.assertEqual(len(images_in_split(self.yaml(train='train.txt'), 'train')), 1)

    def test_class_order_and_nc_are_locked(self):
        import yaml
        for names, nc in [(list(reversed(NAMES)), 5), (list(NAMES), 3),
                          ({0: NAMES[0], '0': NAMES[0], 2: NAMES[2], 3: NAMES[3], 4: NAMES[4]}, 5)]:
            with self.subTest(names=names, nc=nc):
                p = self.root / 'bad.yaml'
                p.write_text(yaml.safe_dump({'names': names, 'nc': nc}), encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_yaml(p)

    def test_download_directive_rejected_even_empty(self):
        p = self.yaml()
        p.write_text(p.read_text() + '\ndownload: null\n', encoding='utf-8')
        with self.assertRaises(ValueError):
            load_yaml(p)

    def test_malformed_yaml_clear_error(self):
        p = self.root / 'bad.yaml'
        p.write_text('names: [ broken', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Invalid dataset YAML'):
            load_yaml(p)

    def test_missing_split_path_rejected(self):
        with self.assertRaises(FileNotFoundError):
            validate(self.yaml(train='not_here/images'))

    def test_training_gate_rejects_external_fixture_dataset(self):
        self.pair()
        with self.assertRaises(ValueError):
            training_data_gate(self.yaml(train='train/images'))

class PreparationTests(FixtureCase):
    def test_unapproved_records_rejected(self):
        image, label = self.pair('val')
        with self.assertRaises(ValueError):
            preparation_plan(self.manifest([self.row(image, label, split='val', approved=False)]))

    def test_validation_and_test_metadata_cannot_be_moved_to_train(self):
        image, label = self.pair()
        for extra in [{'original_role': 'validation'}, {'original_role': 'test'},
                      {'original_split': 'valid'}, {'original_split': 'test'},
                      {'source_image': str(self.root / 'test/images/original.png')}]:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                preparation_plan(self.manifest([self.row(image, label, **extra)]))

    def test_reserved_validation_hash_survives_rename(self):
        image, label = self.pair()
        with patch('core.dataset.reserved_validation_hashes', return_value={sha256(image)}):
            with self.assertRaisesRegex(ValueError, 'Reserved'):
                preparation_plan(self.manifest([self.row(image, label)]))

    def test_edited_input_fails_frozen_hash(self):
        image, label = self.pair('val')
        row = self.row(image, label, split='val', original_role='validation')
        label.write_text('1 .5 .5 .2 .2', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            preparation_plan(self.manifest([row]))

    def test_duplicate_manifest_image_rejected(self):
        image, label = self.pair('val')
        row = self.row(image, label, split='val', original_role='validation')
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            preparation_plan(self.manifest([row, row]))

    def test_multiple_dataset_versions_not_merged(self):
        a, al = self.pair('val')
        b, bl = self.pair('val', name='b', color=(180, 10, 30))
        rows = [self.row(a, al, split='val', original_role='validation'),
                self.row(b, bl, split='val', original_role='validation', dataset_id='other')]
        with self.assertRaisesRegex(ValueError, 'merging'):
            preparation_plan(self.manifest(rows))

    def test_scene_group_cannot_span_splits(self):
        a, al = self.pair('val')
        b, bl = self.pair('test', color=(180, 10, 30))
        rows = [self.row(a, al, split='val', original_role='validation'),
                self.row(b, bl, split='test', original_role='test')]
        with self.assertRaisesRegex(ValueError, 'Scene group'):
            preparation_plan(self.manifest(rows))

    def test_plan_preserves_source_and_does_not_copy_or_train(self):
        a, al = self.pair('val')
        frozen = (sha256(a), sha256(al))
        result = preparation_plan(self.manifest([self.row(a, al, split='val', original_role='validation')]))
        self.assertFalse(result['copy_performed'])
        self.assertFalse(result['training_started'])
        self.assertFalse(result['training_ready'])
        self.assertEqual((sha256(a), sha256(al)), frozen)

    def test_known_recording_id_filters_vietnamese_and_unknown_placeholders(self):
        unknown_values = [
            'chưa xác định',
            'Chưa Xác Định',
            'CHUA XAC DINH',
            unicodedata.normalize('NFD', 'chưa xác định'),
            '  chưa xác định  ',
            'unknown',
            'UNKNOWN',
            'unverified',
            'N/A',
            'n/a',
            'none',
            'None',
            'ch?a x?c ??nh',
            '',
            '   ',
            None,
            123,
        ]
        for value in unknown_values:
            with self.subTest(unknown=value):
                self.assertFalse(_known_recording_id(value))

        valid_values = ['session_01', 'room_a_cam1', 'scene-a', 'grp_train', 'phong_thi_01']
        for value in valid_values:
            with self.subTest(valid=value):
                self.assertTrue(_known_recording_id(value))

    def test_preparation_plan_treats_vietnamese_placeholder_as_unknown(self):
        a, al = self.pair('val')
        b, bl = self.pair('test', color=(180, 10, 30))
        rows = [
            self.row(a, al, split='val', original_role='validation',
                     group_id='chưa xác định', session_id='chưa xác định'),
            self.row(b, bl, split='test', original_role='test',
                     group_id='Chưa Xác Định', session_id=unicodedata.normalize('NFD', 'chưa xác định')),
        ]
        result = preparation_plan(self.manifest(rows))
        self.assertEqual(result['mode'], 'plan_only')
        self.assertFalse(result['copy_performed'])
        self.assertFalse(result['training_ready'])


class TrainingGateTests(unittest.TestCase):
    def setUp(self):
        setup()

    def _build_reviewed_dataset(
        self,
        *,
        train_classes=(0, 1, 2, 3, 4),
        val_classes=(0, 1, 2, 3, 4),
        include_test=False,
        share_group=False,
        share_session=False,
        duplicate_cross_split_image=False,
        group_id=None,
        session_id=None,
    ):
        import numpy as np
        import yaml
        from PIL import Image

        temp_clean = tempfile.TemporaryDirectory(prefix='unittest_gate_', dir=CLEAN_DATASETS_DIR)
        self.addCleanup(temp_clean.cleanup)
        base = Path(temp_clean.name).resolve()
        self.assertTrue(base.is_relative_to(CLEAN_DATASETS_DIR))

        splits_spec = [('train', train_classes, 'train_candidate'), ('val', val_classes, 'validation')]
        if include_test:
            splits_spec.append(('test', (0, 1), 'test'))

        intake_rows = []
        target_classes_by_image = {}
        first_train_image = None
        seed = 100
        for split, classes, original_role in splits_spec:
            img_dir = base / split / 'images'
            lbl_dir = base / split / 'labels'
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            for idx, cid in enumerate(classes):
                seed += 37
                img_path = img_dir / f'{split}_c{cid}_{idx}.png'
                if duplicate_cross_split_image and split == 'val' and idx == 0 and first_train_image is not None:
                    shutil.copyfile(first_train_image, img_path)
                else:
                    arr = np.random.default_rng(seed).integers(0, 256, (64, 64, 3), dtype=np.uint8)
                    Image.fromarray(arr).save(img_path)
                if split == 'train' and first_train_image is None:
                    first_train_image = img_path
                target_classes_by_image[str(img_path.resolve())] = cid
                intake_rows.append({
                    'image': str(img_path),
                    'dataset_id': 'synthetic_gate_v1',
                    'source_id': 'synthetic_gate_source',
                    'session_id': session_id if session_id is not None else ('sess_shared' if share_session else f'sess_{split}'),
                    'group_id': group_id if group_id is not None else ('grp_shared' if share_group else f'grp_{split}'),
                    'scene_id': f'scene_{split}',
                    'person_ids': [f'person_{split}_{idx}'],
                    'split': split,
                    'original_role': original_role,
                    'approved': False,
                    'training_accepted': False,
                })

        intake_path = base / 'intake_manifest.json'
        intake_path.write_text(json.dumps(intake_rows, indent=2), encoding='utf-8')

        session = create_session(intake_path)
        self.addCleanup(shutil.rmtree, session, ignore_errors=True)
        session_data = read_json(session / 'session.json')
        for rec in session_data['records']:
            cid = target_classes_by_image[str(Path(rec['image']).resolve())]
            kept = [{
                'object_id': 'b0001',
                'class_id': cid,
                'xyxy_px': [16.0, 16.0, 48.0, 48.0],
                'action': 'keep',
            }]
            save_decision(
                session,
                rec['item_id'],
                kept,
                status='approved',
                reviewer='gate_reviewer_unit',
                all_people_checked=True,
                people_count=len(kept),
                notes='verified synthetic fixture',
            )

        exported = export_manifest(session)
        manifest_path = base / 'manifest.json'
        shutil.copyfile(exported, manifest_path)
        exported_rows = read_json(manifest_path)

        # Materialize the exact reviewed annotations onto the disk YOLO labels/ directory.
        for row in exported_rows:
            shutil.copyfile(row['label'], label_path(row['image']))

        yaml_cfg = {
            'path': str(base),
            'train': 'train/images',
            'val': 'val/images',
            'nc': 5,
            'names': list(NAMES),
        }
        if include_test:
            yaml_cfg['test'] = 'test/images'
        data_yaml = base / 'data.yaml'
        data_yaml.write_text(yaml.safe_dump(yaml_cfg), encoding='utf-8')
        return base, data_yaml, session, exported_rows

    def test_valid_reviewed_dataset_passes_and_freezes_disk_and_ledger_labels(self):
        base, data_yaml, _, rows = self._build_reviewed_dataset(include_test=True)
        result = training_data_gate(data_yaml)
        self.assertTrue(result['passed'])
        self.assertEqual(result['splits_verified'], ['test', 'train', 'val'])
        self.assertTrue(all(result['checks'].values()))

        frozen = result['frozen_inputs']
        self.assertEqual(frozen[str(data_yaml)], sha256(data_yaml))
        self.assertEqual(frozen[str(base / 'manifest.json')], sha256(base / 'manifest.json'))
        for row in rows:
            actual_label = label_path(row['image'])
            ledger_label = Path(row['label']).resolve()
            self.assertNotEqual(actual_label, ledger_label)
            self.assertEqual(frozen[str(Path(row['image']).resolve())], row['image_sha256'])
            self.assertEqual(frozen[str(actual_label)], row['label_sha256'])
            self.assertEqual(frozen[str(ledger_label)], row['label_sha256'])
            self.assertEqual(frozen[str(Path(row['review_decision']).resolve())], row['review_decision_sha256'])

    def test_tampered_disk_yolo_label_rejected_even_when_image_and_ledger_unchanged(self):
        base, data_yaml, _, rows = self._build_reviewed_dataset()
        self.assertTrue(training_data_gate(data_yaml)['passed'])

        target = next(r for r in rows if r['split'] == 'train')
        image_path = Path(target['image']).resolve()
        ledger_label = Path(target['label']).resolve()
        disk_label = label_path(image_path)
        manifest_path = base / 'manifest.json'

        before_hashes = (sha256(image_path), sha256(ledger_label), sha256(manifest_path))
        # Modify ONLY the on-disk YOLO label while preserving valid syntax and all 5 classes.
        disk_label.write_text('0 0.45 0.55 0.25 0.25\n', encoding='utf-8')

        self.assertEqual((sha256(image_path), sha256(ledger_label), sha256(manifest_path)), before_hashes)
        self.assertTrue(validate(data_yaml)['technical_passed'])
        self.assertTrue(preparation_plan(manifest_path)['review_ledger_verified'])
        with self.assertRaisesRegex(ValueError, 'YOLO label SHA-256'):
            training_data_gate(data_yaml)

    def test_missing_class_in_train_or_val_rejected(self):
        for label_case, kwargs in [
            ('train_missing_passingNotes', {'train_classes': (0, 1, 2, 4), 'val_classes': (0, 1, 2, 3, 4)}),
            ('val_missing_passingNotes', {'train_classes': (0, 1, 2, 3, 4), 'val_classes': (0, 1, 2, 4)}),
        ]:
            with self.subTest(case=label_case):
                _, data_yaml, _, _ = self._build_reviewed_dataset(**kwargs)
                with self.assertRaisesRegex(ValueError, 'five classes'):
                    training_data_gate(data_yaml)

    def test_cross_split_duplicate_image_rejected(self):
        _, data_yaml, _, _ = self._build_reviewed_dataset(duplicate_cross_split_image=True)
        with self.assertRaisesRegex(ValueError, 'duplicate|leakage'):
            training_data_gate(data_yaml)

    def test_cross_split_group_or_session_leak_rejected(self):
        for label_case, kwargs, pattern in [
            ('shared_group', {'share_group': True}, 'Scene group'),
            ('shared_session', {'share_session': True}, 'Session/scene'),
        ]:
            with self.subTest(case=label_case):
                _, data_yaml, _, _ = self._build_reviewed_dataset(**kwargs)
                with self.assertRaisesRegex(ValueError, pattern):
                    training_data_gate(data_yaml)

    def test_protected_catalog_image_in_train_rejected(self):
        _, data_yaml, _, rows = self._build_reviewed_dataset()
        train_hash = next(r['image_sha256'] for r in rows if r['split'] == 'train')
        with patch('core.dataset.reserved_validation_hashes', return_value={train_hash}):
            with self.assertRaisesRegex(ValueError, 'Reserved'):
                training_data_gate(data_yaml)

    def test_training_data_gate_marks_vietnamese_placeholder_unverified_independence(self):
        for case_name, kwargs in [
            ('nfc_group_and_session', {'group_id': 'chưa xác định', 'session_id': 'chưa xác định'}),
            ('nfd_session_only', {'session_id': unicodedata.normalize('NFD', 'chưa xác định')}),
            ('ascii_folded_group', {'group_id': 'CHUA XAC DINH'}),
        ]:
            with self.subTest(case=case_name):
                _, data_yaml, _, _ = self._build_reviewed_dataset(**kwargs)
                result = training_data_gate(data_yaml)
                self.assertTrue(result['passed'])
                self.assertFalse(result['checks']['scene_group_independence_verified'])
