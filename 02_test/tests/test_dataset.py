import json
from unittest.mock import patch
from tests.support import FixtureCase
from core.dataset import (validate, parse_label, load_yaml, preparation_plan,
                          images_in_split, label_path, training_data_gate)
from core.runtime import NAMES, sha256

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
