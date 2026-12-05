"""Real synthetic image/ZIP tests for source preservation, five-class filtering and leakage isolation."""
import hashlib
import importlib
import json
from pathlib import Path
import random
import zipfile
from unittest.mock import patch

from tests.support import FixtureCase
from core.runtime import NAMES, sha256
from core.dataset import parse_label, validate, preparation_plan
from scripts import clean_dataset as cleaner


class DatasetCleanerTests(FixtureCase):
    def setUp(self):
        super().setUp()
        self.source = self.root / 'input'
        self.source.mkdir()
        self.clean_root = self.root / 'clean'
        self.clean_root.mkdir()
        self.mock_clean = patch.object(cleaner, 'CLEAN_DATASETS_DIR', self.clean_root)
        self.mock_clean.start()
        self.addCleanup(self.mock_clean.stop)
        self.mock_history = patch.object(cleaner, 'historical_references', return_value=[])
        self.history = self.mock_history.start()
        self.addCleanup(self.mock_history.stop)

    def metadata(self, names=None, **paths):
        import yaml
        names = list(NAMES) if names is None else names
        path = self.source / 'data.yaml'
        path.write_text(yaml.safe_dump({'names': names, 'nc': len(names), **paths}), encoding='utf-8')
        return path

    def pair_at(self, split='train', stem='one', text='0 .5 .5 .2 .2\n', seed=None):
        from PIL import Image
        image = self.source / split / 'images' / f'{stem}.png'
        label = self.source / split / 'labels' / f'{stem}.txt'
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed if seed is not None else f'{split}/{stem}')
        pixels = bytes(rng.randrange(256) for _ in range(64 * 64 * 3))
        Image.frombytes('RGB', (64, 64), pixels).save(image)
        label.write_text(text, encoding='utf-8')
        return image, label

    def mapping(self, names, targets):
        path = self.root / 'mapping.json'
        path.write_text(json.dumps({'source_names': names, 'mapping': targets}), encoding='utf-8')
        return path

    def run_clean(self, **kwargs):
        return cleaner.clean(self.source, output_parent=self.clean_root / 'filtered', **kwargs)

    def summary_rows(self, output):
        return [json.loads(line) for line in (output / 'reports/ITEMS.jsonl').read_text(encoding='utf-8').splitlines()]

    def test_export_reorders_source_ids_and_never_changes_source_or_approves(self):
        names = [NAMES[4], NAMES[0], NAMES[1], NAMES[2], NAMES[3]]
        metadata = self.metadata(names, train='train/images', val='valid/images', test='test/images')
        pair = self.pair_at(text='1 .5 .5 .2 .2\n0 .2 .2 .1 .1\n')
        self.pair_at('valid', 'v', '2 .5 .5 .2 .2\n')
        self.pair_at('test', 't', '4 .5 .5 .2 .2\n')
        before = {str(p): sha256(p) for p in (metadata, *pair)}
        output, result = self.run_clean(execute=True)
        self.assertEqual({'train': 1, 'val': 1, 'test': 1}, result['candidate_images_by_split'])
        self.assertEqual(before, {p: sha256(p) for p in before})
        records = json.loads((output / 'manifest.json').read_text(encoding='utf-8'))
        self.assertTrue(all(r['approved'] is False and not r['human_verified'] for r in records))
        train = next(r for r in records if r['split'] == 'train')
        self.assertEqual([0, 4], [b[0] for b in parse_label(train['label'])])
        heldout = next(r for r in records if r['split'] == 'val')
        self.assertEqual('val', heldout['original_split'])
        self.assertIn('valid', Path(heldout['source_image']).parts)
        self.assertFalse(result['training_ready'])
        self.assertTrue(validate(output / 'data.yaml')['technical_passed'])
        with self.assertRaisesRegex(ValueError, 'approved=true'):
            preparation_plan(output / 'manifest.json')

    def test_audit_only_does_not_copy_images_or_create_training_yaml(self):
        self.metadata(train='train/images')
        self.pair_at()
        output, result = self.run_clean()
        self.assertEqual(1, result['candidate_images'])
        self.assertFalse((output / 'data.yaml').exists())
        self.assertFalse(list(output.rglob('*.png')))

    def test_unknown_class_in_mixed_image_holds_whole_image(self):
        self.metadata([NAMES[0], 'phone'], train='train/images')
        self.pair_at(text='0 .5 .5 .2 .2\n1 .2 .2 .1 .1\n')
        output, result = self.run_clean(execute=True)
        self.assertEqual(0, result['candidate_images'])
        self.assertEqual('quarantined', self.summary_rows(output)[0]['status'])

    def test_only_explicit_ignore_removes_non_target_row(self):
        names = [NAMES[0], 'phone']
        self.metadata(names, train='train/images')
        self.pair_at(text='0 .5 .5 .2 .2\n1 .2 .2 .1 .1\n')
        mapping = self.mapping(names, {'0': NAMES[0], '1': 'ignore'})
        output, result = self.run_clean(execute=True, mapping_path=mapping)
        self.assertEqual(1, result['candidate_images'])
        label = next((output / 'train/labels').glob('*.txt'))
        self.assertEqual(1, len(parse_label(label)))

    def test_source_id_does_not_imply_target_behavior(self):
        self.metadata(['phone', 'person', 'paper', 'calculator', 'standing'], train='train/images')
        self.pair_at()
        output, result = self.run_clean(execute=True)
        self.assertEqual(0, result['candidate_images'])
        template = json.loads((output / 'reports/MAPPING_TEMPLATE.json').read_text(encoding='utf-8'))
        self.assertTrue(all(v is None for v in template['mapping'].values()))

    def test_mapping_bound_to_exact_source_names(self):
        self.metadata(train='train/images')
        self.pair_at()
        mapping = self.mapping(list(reversed(NAMES)), {str(i): n for i, n in enumerate(NAMES)})
        with self.assertRaisesRegex(ValueError, 'source_names differ'):
            self.run_clean(mapping_path=mapping)

    def test_invalid_mapping_target_rejected(self):
        self.metadata(train='train/images')
        self.pair_at()
        mapping = self.mapping(list(NAMES), {str(i): 'not_a_behavior' for i in range(5)})
        with self.assertRaisesRegex(ValueError, 'Invalid mapping'):
            self.run_clean(mapping_path=mapping)

    def test_invalid_boxes_ids_polygons_nan_and_missing_labels_are_quarantined(self):
        self.metadata(train='train/images')
        for i, text in enumerate(['7 .5 .5 .2 .2', '0 .95 .5 .4 .2', '0 nan .5 .2 .2',
                                  '0 .1 .1 .2 .1 .2 .2', '0 .5 .5 0 .2']):
            self.pair_at(stem=f'bad{i}', text=text)
        image, label = self.pair_at(stem='missing')
        label.unlink()  # Synthetic fixture only.
        output, result = self.run_clean(execute=True)
        self.assertEqual(6, result['status_counts']['quarantined'])
        self.assertEqual(0, result['candidate_images'])

    def test_corrupt_image_quarantined_and_orphan_label_reported(self):
        self.metadata(train='train/images')
        image, label = self.pair_at()
        image.write_bytes(b'not an image')
        (label.parent / 'orphan.txt').write_text('0 .5 .5 .2 .2', encoding='utf-8')
        output, result = self.run_clean(execute=True)
        self.assertEqual(1, result['unreferenced_labels'])
        self.assertEqual(0, result['candidate_images'])

    def test_empty_label_is_not_unverified_background_training_sample(self):
        self.metadata(train='train/images')
        self.pair_at(text='')
        _, result = self.run_clean(execute=True)
        self.assertEqual({'excluded_no_target': 1}, result['status_counts'])

    def test_identical_decoded_pixels_deduplicated_despite_different_file_bytes(self):
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        self.metadata(train='train/images')
        a, _ = self.pair_at(stem='a', seed=42)
        b, _ = self.pair_at(stem='b', seed=42)
        info = PngInfo()
        info.add_text('different-file', 'same pixels')
        with Image.open(b) as im:
            im.save(b, pnginfo=info)
        self.assertNotEqual(sha256(a), sha256(b))
        _, result = self.run_clean(execute=True)
        self.assertEqual(1, result['candidate_images'])
        self.assertEqual(1, result['status_counts']['duplicate_same_split'])

    def test_conflicting_annotations_on_identical_image_hold_all(self):
        self.metadata(train='train/images')
        self.pair_at(stem='a', seed=42)
        self.pair_at(stem='b', seed=42, text='1 .5 .5 .2 .2\n')
        _, result = self.run_clean(execute=True)
        self.assertEqual(0, result['candidate_images'])

    def test_exact_cross_split_duplicate_does_not_move_holdout_into_train(self):
        self.metadata(train='train/images', val='valid/images')
        self.pair_at(stem='a', seed=42)
        self.pair_at('valid', 'b', seed=42)
        _, result = self.run_clean(execute=True)
        self.assertEqual(2, result['status_counts']['quarantined'])

    def test_yaml_cannot_redeclare_heldout_directory_as_train(self):
        self.metadata(train='valid/images')
        self.pair_at('valid', 'v')
        output, result = self.run_clean(execute=True)
        self.assertEqual(0, result['candidate_images'])
        self.assertIn('train_declaration_points_to_validation_or_test_path', self.summary_rows(output)[0]['reasons'])

    def test_unmapped_heldout_still_protects_identical_train_image(self):
        self.metadata([NAMES[0], 'unknown'], train='train/images', val='valid/images')
        self.pair_at(stem='a', seed=42)
        self.pair_at('valid', 'b', seed=42, text='1 .5 .5 .2 .2\n')
        _, result = self.run_clean(execute=True)
        self.assertEqual(0, result['candidate_images'])

    def test_known_project_holdout_hash_cannot_be_train(self):
        self.metadata(train='train/images')
        image, _ = self.pair_at()
        self.history.return_value = [{'image_sha256': sha256(image)}]
        _, result = self.run_clean(execute=True)
        self.assertEqual(0, result['candidate_images'])

    def test_near_cross_split_requires_review_without_claiming_same_session(self):
        self.metadata(train='train/images', val='valid/images')
        self.pair_at()
        self.pair_at('valid', 'v')
        with patch.object(cleaner, 'descriptor', return_value=((64, 64), [123456, 123456])):
            output, result = self.run_clean(execute=True)
        self.assertEqual(0, result['candidate_images'])
        pair = json.loads((output / 'reports/NEAR_DUPLICATES.jsonl').read_text(encoding='utf-8').splitlines()[0])
        self.assertFalse(pair['is_proof_of_same_session'])

    def test_near_same_split_retained_but_flagged(self):
        self.metadata(train='train/images')
        self.pair_at(stem='a')
        self.pair_at(stem='b')
        with patch.object(cleaner, 'descriptor', return_value=((64, 64), [123456, 123456])):
            output, result = self.run_clean(execute=True)
        self.assertEqual(2, result['candidate_images'])
        self.assertTrue(all('near_same_split_candidate_not_automatically_deleted' in r['review_flags']
                            for r in self.summary_rows(output)))

    def test_flat_dataset_stays_unsplit_and_is_not_assigned_train(self):
        import yaml
        self.metadata()
        self.pair_at(split='')
        output, result = self.run_clean(execute=True)
        self.assertEqual({'unsplit': 1}, result['candidate_images_by_split'])
        self.assertIsNone(yaml.safe_load((output / 'data.yaml').read_text(encoding='utf-8'))['train'])

    def test_no_metadata_requires_explicit_source_names_mapping(self):
        self.pair_at(split='')
        mapping = self.mapping(['looking-back'], {'0': NAMES[0]})
        _, result = self.run_clean(execute=True, mapping_path=mapping)
        self.assertEqual(1, result['candidate_images'])

    def test_roboflow_parent_split_path_resolves_only_inside_input(self):
        self.metadata(train='../train/images')
        self.pair_at()
        _, result = self.run_clean(execute=True)
        self.assertEqual(1, result['candidate_images'])
        self.assertEqual(1, len(result['path_rewrites']))

    def test_yaml_download_and_external_paths_are_rejected(self):
        self.metadata(train='train/images', download='https://example.invalid/data.zip')
        self.pair_at()
        with self.assertRaisesRegex(ValueError, 'download directive'):
            self.run_clean(execute=True)
        self.metadata(train=str(self.root / 'elsewhere'))
        with self.assertRaisesRegex(ValueError, 'escapes'):
            self.run_clean(execute=True)

    def test_archive_extracts_on_e_without_changing_zip(self):
        self.metadata(train='train/images')
        self.pair_at()
        archive = self.root / 'source.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            for p in self.source.rglob('*'):
                if p.is_file():
                    z.write(p, 'nested/' + p.relative_to(self.source).as_posix())
        before = sha256(archive)
        output, result = cleaner.clean(archive, output_parent=self.clean_root / 'filtered', execute=True)
        self.assertEqual(1, result['candidate_images'])
        self.assertEqual(before, sha256(archive))
        self.assertTrue((output / '_extracted_source').is_relative_to(self.root))

    def test_roboflow_parent_paths_inside_enclosing_zip_directory(self):
        self.metadata(train='../train/images')
        self.pair_at()
        archive = self.root / 'wrapped.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            for p in self.source.rglob('*'):
                if p.is_file():
                    z.write(p, 'wrapped_dataset/' + p.relative_to(self.source).as_posix())
        _, result = cleaner.clean(archive, output_parent=self.clean_root / 'filtered', execute=True)
        self.assertEqual(1, result['candidate_images'])
        self.assertEqual(1, len(result['path_rewrites']))

    def test_unsafe_zip_traversal_and_case_collision_rejected(self):
        for n, members in enumerate([['../escape.txt'], ['C:/escape.txt'], ['a.txt', 'A.txt'], ['CON.txt']]):
            archive = self.root / f'bad{n}.zip'
            with zipfile.ZipFile(archive, 'w') as z:
                for member in members:
                    z.writestr(member, 'data')
            with self.assertRaises(ValueError):
                cleaner.clean(archive, output_parent=self.clean_root / 'filtered', execute=True)
        self.assertFalse((self.root / 'escape.txt').exists())

    def test_zip_symlink_and_size_limit_rejected(self):
        import stat
        archive = self.root / 'symlink.zip'
        info = zipfile.ZipInfo('linked')
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr(info, 'E:/outside')
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            cleaner.clean(archive, output_parent=self.clean_root / 'filtered', execute=True)
        archive = self.root / 'limit.zip'
        with zipfile.ZipFile(archive, 'w') as z:
            z.writestr('a.txt', '12345')
        with patch.object(cleaner, 'MAX_ZIP_BYTES', 3):
            with self.assertRaisesRegex(ValueError, 'exceeds'):
                cleaner.clean(archive, output_parent=self.clean_root / 'filtered', execute=True)

    def test_existing_output_is_never_overwritten(self):
        self.metadata(train='train/images')
        self.pair_at()
        first, _ = self.run_clean(execute=True)
        before = sha256(first / 'manifest.json')
        second, _ = self.run_clean(execute=True)
        self.assertNotEqual(first, second)
        self.assertEqual(before, sha256(first / 'manifest.json'))

    def test_source_class_count_override_keeps_existing_five_class_default(self):
        _, label = self.pair_at(text='8 .5 .5 .2 .2\n')
        with self.assertRaises(ValueError):
            parse_label(label)
        self.assertEqual(8, parse_label(label, class_count=9)[0][0])

    def test_import_has_no_setup_write_or_training(self):
        with patch('core.runtime.setup') as setup:
            importlib.reload(cleaner)
        setup.assert_not_called()
