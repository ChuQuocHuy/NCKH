"""Subset selection and isolated training input regression tests; never trains a model."""
from pathlib import Path
import importlib.util
from unittest.mock import patch
from tests.support import FixtureCase
from core.runtime import HOME, sha256
from scripts.prepare_subset import select_records
from scripts.train import _stage_training_inputs


class TrainingSubsetTests(FixtureCase):
    def runner(self):
        path = HOME / 'outputs/finetune_stable_20261126_073734_UTC/run_authorized_training.py'
        spec = importlib.util.spec_from_file_location('_subset_runner_test', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_cli_rejects_1820_when_command_requires_200(self):
        module = self.runner()
        with patch.object(module, 'setup'), patch.object(module.train, 'build_training_plan', return_value={}), \
             patch('core.dataset.images_in_split', side_effect=[['image'] * 1820, ['val'] * 122]), \
             patch.object(module, 'run') as actual_training:
            with self.assertRaises(SystemExit) as failure:
                module.cli(['--data', str(self.root / 'data.yaml'), '--expect-train-images', '200', '--check'])
            self.assertEqual(2, failure.exception.code)
            actual_training.assert_not_called()

    def test_cli_check_does_not_train_and_selects_isolated_inputs(self):
        module = self.runner()
        with patch.object(module, 'setup'), patch.object(module.train, 'build_training_plan', return_value={}), \
             patch('core.dataset.images_in_split', side_effect=[['image'] * 200, ['val'] * 122]), \
             patch.object(module, 'new_run', return_value=self.root), patch.object(module, 'write_json'), \
             patch.object(module, 'run') as actual_training:
            self.assertEqual(0, module.cli(['--data', str(self.root / 'data.yaml'), '--expect-train-images', '200', '--check']))
            actual_training.assert_not_called()
            self.assertTrue(module.ISOLATE_INPUTS)
            self.assertEqual(200, module.TRAIN_IMAGE_COUNT)

    def make_rows(self, per_class=4):
        rows = []
        for cid in range(5):
            for n in range(per_class):
                image, label = self.pair(name=f'c{cid}_{n}', color=(cid * 30, n * 30, 50),
                                         label=f'{cid} .5 .5 .2 .2\n')
                rows.append(self.row(image, label, source_id=f'source{n % 2}'))
        return rows

    def test_selection_exact_unique_and_all_classes_without_modifying_records(self):
        rows = self.make_rows()
        before = [dict(r) for r in rows]
        selected = select_records(rows, 10)
        self.assertEqual(10, len(selected))
        self.assertEqual(10, len({r['image_sha256'] for r in selected}))
        self.assertEqual(rows, before)
        self.assertEqual(selected, select_records(rows, 10))

    def test_validation_records_never_selected(self):
        rows = self.make_rows()
        heldout = dict(rows[0], split='val')
        train = rows[1:] + [heldout]
        result = select_records(train, 10)
        self.assertNotIn(heldout, result)
        self.assertTrue(all(r['split'] == 'train' for r in result))

    def test_missing_class_fails_without_silent_fallback(self):
        with self.assertRaisesRegex(ValueError, 'class quota'):
            select_records(self.make_rows()[:16], 5)

    def test_invalid_count_rejected(self):
        with self.assertRaises(ValueError):
            select_records(self.make_rows(), 0)

    def test_duplicate_hash_rejected(self):
        rows = self.make_rows()
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            select_records(rows + [rows[0]], 10)

    def staging_fixture(self):
        image, label = self.pair(name='one')
        val_image, val_label = self.pair(split='val', name='two', color=(150, 50, 40))
        data = self.yaml(train='train/images', val='val/images')
        frozen = {str(p): sha256(p) for p in (image, label, val_image, val_label)}
        run = self.root / 'run'
        run.mkdir()
        return data, frozen, run

    def test_staging_copies_only_frozen_approved_content_and_keeps_sources(self):
        data, frozen, run = self.staging_fixture()
        with patch('core.runtime.CLEAN_DATASETS_DIR', self.root / 'isolated_clean'):
            staged = _stage_training_inputs({'data': str(data), 'data_gate': {'frozen_inputs': frozen}}, run)
        self.assertTrue(staged.is_file())
        self.assertTrue((run / 'STAGED_INPUTS.json').is_file())
        self.assertTrue(all(sha256(p) == expected for p, expected in frozen.items()))
        self.assertEqual(2, len(list(staged.parent.rglob('*.png'))))
        self.assertEqual(2, len(list(staged.parent.rglob('*.txt'))))

    def test_staging_rejects_changed_source_before_training(self):
        data, frozen, run = self.staging_fixture()
        first = next(iter(frozen))
        frozen[first] = '0' * 64
        with patch('core.runtime.CLEAN_DATASETS_DIR', self.root / 'isolated_clean'):
            with self.assertRaisesRegex(ValueError, 'frozen approved input'):
                _stage_training_inputs({'data': str(data), 'data_gate': {'frozen_inputs': frozen}}, run)
