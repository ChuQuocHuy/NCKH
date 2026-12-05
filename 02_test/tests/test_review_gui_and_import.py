"""Comprehensive WP-08 headless tests for review_gui upgrades (undo, drag preview, jump) and import-yolo drafts."""
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from tests.support import FixtureCase
from core.dataset import parse_label, preparation_plan
from core.review import (
    create_session,
    export_manifest,
    import_yolo_drafts,
    latest_decision,
    save_decision,
)
from core.review_gui import Editor, next_pending_index
from core.runtime import CODE_DIR, WORKSPACE_ROOT, read_json, sha256
from scripts import review_dataset


class ReviewGuiUpgradesTests(FixtureCase):
    def _intake_row(self, name='sample', color=(30, 100, 170), label='0 .5 .5 .2 .2\n', split='train'):
        image, annotation = self.pair(split, name, color, label)
        return self.row(
            image,
            annotation,
            split=split,
            source_id='mock-room',
            session_id=f'session-{split}',
            scene_id='scene-front',
            group_id=f'group-{split}',
            original_role='train_candidate' if split == 'train' else 'validation',
        )

    def test_editor_undo_restores_state_revokes_confirmation_and_enforces_bound(self):
        initial = [{'object_id': 'b0001', 'class_id': 0, 'xyxy_px': [4, 4, 24, 24], 'action': 'pending'}]
        editor = Editor(initial, 64, 64)

        # Empty history returns False without setting dirty
        self.assertFalse(editor.undo())
        self.assertFalse(editor.dirty)

        # Invalid edits must not push spurious history
        with self.assertRaises(ValueError):
            editor.rectangle((5, 5), (5, 10))
        with self.assertRaises(ValueError):
            editor.action('keep')
        with self.assertRaises(ValueError):
            editor.set_class(5)
        self.assertFalse(editor.undo())

        # Edit 1: select and redraw
        editor.select(10, 10)
        self.assertEqual(editor.selected, 0)
        editor.rectangle((6, 8), (30, 34))
        # Edit 2: change class on selected box
        editor.set_class(4)
        # Edit 3: mark keep
        editor.action('keep')
        editor.all_people_checked = True
        editor.dirty = False

        # Undo Edit 3 -> restores action='pending', revokes all_people_checked, marks dirty
        self.assertTrue(editor.undo())
        self.assertEqual(editor.objects[0]['action'], 'pending')
        self.assertEqual(editor.objects[0]['class_id'], 4)
        self.assertEqual(editor.class_id, 4)
        self.assertFalse(editor.all_people_checked)
        self.assertTrue(editor.dirty)

        # Undo Edit 2 -> restores class_id=0 on both box and editor
        self.assertTrue(editor.undo())
        self.assertEqual(editor.objects[0]['class_id'], 0)
        self.assertEqual(editor.class_id, 0)
        self.assertEqual(editor.objects[0]['xyxy_px'], [6, 8, 30, 34])

        # Undo Edit 1 -> restores original bbox
        self.assertTrue(editor.undo())
        self.assertEqual(editor.objects[0]['xyxy_px'], [4, 4, 24, 24])
        self.assertFalse(editor.undo())

        # Bounded history max 50
        editor2 = Editor([], 100, 100)
        for i in range(60):
            editor2.selected = None
            x = (i % 40) + 1
            editor2.rectangle((x, 1), (x + 10, 20))
        self.assertEqual(len(editor2._history), 50)
        undo_count = 0
        while editor2.undo():
            undo_count += 1
        self.assertEqual(undo_count, 50)
        self.assertEqual(len(editor2.objects), 10)

    def test_editor_live_drag_preview_geometry_clamping_cancel_and_commit(self):
        editor = Editor([], 80, 60)
        self.assertIsNone(editor.preview_rectangle())
        self.assertIsNone(editor.update_drag((20, 20)))

        # Drag backwards & out-of-bounds -> sorted and clamped cleanly to [0, 80] x [0, 60]
        editor.begin_drag((50, 40))
        preview = editor.update_drag((-15, 95))
        self.assertEqual(preview, [0.0, 40.0, 50.0, 60.0])
        self.assertEqual(editor.preview_rectangle(), [0.0, 40.0, 50.0, 60.0])

        # Cancel leaves objects untouched and clears preview
        editor.cancel_drag()
        self.assertIsNone(editor.preview_rectangle())
        self.assertEqual(editor.objects, [])

        # Commit via end_drag creates pending bbox, pushes undo history, revokes confirmation
        editor.all_people_checked = True
        editor.begin_drag((10, 12))
        editor.update_drag((45, 50))
        committed = editor.end_drag((95, 70))
        self.assertEqual(committed, [10.0, 12.0, 80.0, 60.0])
        self.assertIsNone(editor.preview_rectangle())
        self.assertEqual(len(editor.objects), 1)
        self.assertEqual(editor.objects[0]['xyxy_px'], [10.0, 12.0, 80.0, 60.0])
        self.assertFalse(editor.all_people_checked)
        self.assertTrue(editor.undo())
        self.assertEqual(editor.objects, [])

        # Degenerate drag raises ValueError and clears drag state cleanly
        editor.begin_drag((10, 10))
        with self.assertRaises(ValueError):
            editor.end_drag((10, 10))
        self.assertIsNone(editor.preview_rectangle())

    def test_next_pending_index_wrap_around_and_all_done_behavior(self):
        records = [{'item_id': f'R{i:06}'} for i in range(1, 5)]

        # Forward jump skipping approved/rejected
        statuses = {'R000001': 'approved', 'R000002': 'rejected', 'R000003': None, 'R000004': 'draft'}
        self.assertEqual(next_pending_index(records, statuses, 0), 2)
        self.assertEqual(next_pending_index(records, statuses, 2), 3)

        # Wrap-around back to earlier index
        statuses_wrap = {'R000001': 'draft', 'R000002': 'approved', 'R000003': 'rejected', 'R000004': 'approved'}
        self.assertEqual(next_pending_index(records, statuses_wrap, 2), 0)
        # Only current index pending/draft -> returns current index
        self.assertEqual(next_pending_index(records, statuses_wrap, 0), 0)

        # Missing entry in dict treated as None (unreviewed)
        self.assertEqual(next_pending_index(records, {'R000001': 'approved', 'R000002': 'approved'}, 0), 2)

        # All approved/rejected -> returns None
        statuses_done = {'R000001': 'approved', 'R000002': 'rejected', 'R000003': 'approved', 'R000004': 'rejected'}
        self.assertIsNone(next_pending_index(records, statuses_done, 0))
        self.assertIsNone(next_pending_index([], {}, 0))

    def test_headless_run_editor_drag_preview_undo_and_jump_hotkeys(self):
        import cv2
        from core.review_gui import run_editor

        rows = [
            self._intake_row('img1', color=(40, 80, 120), label='0 .5 .5 .2 .2\n'),
            self._intake_row('img2', color=(80, 120, 40), label='1 .5 .5 .2 .2\n'),
            self._intake_row('img3', color=(120, 40, 80), label='2 .5 .5 .2 .2\n'),
        ]
        session = create_session(self.manifest(rows))
        # Pre-approve R000001 and reject R000002 so R000003 is the only pending item
        r1_objs = copy.deepcopy(read_json(session / 'session.json')['records'][0]['objects'])
        r1_objs[0]['action'] = 'keep'
        save_decision(
            session, 'R000001', r1_objs, status='approved',
            reviewer='tester', all_people_checked=True, people_count=1,
        )
        save_decision(session, 'R000002', [], status='rejected', reviewer='tester', notes='blurry')

        callback_holder = {}
        line_calls = []

        def capture_cb(win, cb):
            callback_holder['cb'] = cb

        # Sequence on waitKey:
        # 1) 'j' -> jumps from R000001 straight to R000003
        # 2) simulate LBUTTONDOWN + MOUSEMOVE before next frame renders dashed preview via cv2.line
        # 3) simulate LBUTTONUP -> commits new box on R000003
        # 4) 'z' -> undoes new box
        # 5) 's' -> saves draft on R000003
        # 6) 'q' -> exits cleanly
        wait_step = [0]

        def fake_wait(_delay):
            step = wait_step[0]
            wait_step[0] += 1
            cb = callback_holder['cb']
            if step == 0:
                return ord('j')
            if step == 1:
                cb(cv2.EVENT_LBUTTONDOWN, 5, 105, 0, None)
                cb(cv2.EVENT_MOUSEMOVE, 30, 130, 0, None)
                return 0  # Trigger next render loop while drag preview is active
            if step == 2:
                cb(cv2.EVENT_LBUTTONUP, 30, 130, 0, None)
                return ord('z')
            if step == 3:
                return ord('s')
            return ord('q')

        real_line = cv2.line

        def spy_line(*args, **kwargs):
            line_calls.append(args)
            return real_line(*args, **kwargs)

        with patch.object(cv2, 'namedWindow'), \
             patch.object(cv2, 'setMouseCallback', side_effect=capture_cb), \
             patch.object(cv2, 'imshow'), \
             patch.object(cv2, 'destroyWindow'), \
             patch.object(cv2, 'line', side_effect=spy_line), \
             patch.object(cv2, 'waitKey', side_effect=fake_wait):
            run_editor(session, 'headless-wp08-tester')

        # Dashed drag preview drew lines on canvas
        self.assertGreater(len(line_calls), 0)
        # R000001 remained approved (untouched), R000002 remained rejected, R000003 got draft with original 1 box (new box undone)
        self.assertEqual(latest_decision(session, 'R000001')['status'], 'approved')
        self.assertEqual(latest_decision(session, 'R000002')['status'], 'rejected')
        d3 = latest_decision(session, 'R000003')
        self.assertIsNotNone(d3)
        self.assertEqual(d3['status'], 'draft')
        self.assertEqual(len(d3['objects']), 1)


class ImportYoloDraftsTests(FixtureCase):
    def _build_session(self, specs):
        rows = []
        for name, color, label in specs:
            image, annotation = self.pair('train', name, color, label)
            rows.append(self.row(
                image,
                annotation,
                split='train',
                source_id='room-wp08',
                session_id='sess-wp08',
                scene_id='cam-wp08',
                group_id='grp-wp08',
                original_role='train_candidate',
            ))
        return create_session(self.manifest(rows))

    def test_import_yolo_drafts_cli_and_full_human_approval_export_flow(self):
        session = self._build_session([
            ('frame_alpha', (30, 90, 150), '0 .5 .5 .2 .2\n'),
            ('frame_beta', (150, 90, 30), '1 .5 .5 .2 .2\n'),
            ('frame_gamma', (90, 150, 30), '2 .5 .5 .2 .2\n'),
        ])
        labels_dir = self.root / 'rebox_labels'
        labels_dir.mkdir()
        # Match R000001 by <item_id>.txt (lowercase case-insensitive)
        f1 = labels_dir / 'r000001.txt'
        f1.write_text('3 0.5 0.5 0.5 0.5\n4 0.25 0.25 0.25 0.25\n', encoding='utf-8')
        # Match R000002 by <image_stem>.txt (uppercase case-insensitive)
        f2 = labels_dir / 'FRAME_BETA.txt'
        f2.write_text('1 0.5 0.5 0.4 0.4\n', encoding='utf-8')
        # Extra LabelImg classes.txt should be ignored/reported as unmatched
        (labels_dir / 'classes.txt').write_text('backwardMove\ncorrectPosture\n', encoding='utf-8')

        f1_sha = sha256(f1)
        f2_sha = sha256(f2)

        # Invoke via CLI scripts.review_dataset import-yolo
        buf = io.StringIO()
        with redirect_stdout(buf):
            review_dataset.main([
                'import-yolo',
                '--session', str(session),
                '--labels-dir', str(labels_dir),
                '--reviewer', 'rebox-operator',
                '--notes', 'labelimg_pass_1',
            ])
        out_text = buf.getvalue()
        self.assertIn('2 draft revisions imported', out_text)
        self.assertIn('approved=False', out_text)

        # Source .txt files strictly unchanged
        self.assertEqual(sha256(f1), f1_sha)
        self.assertEqual(sha256(f2), f2_sha)

        # Verify import receipt JSON under session/imports/
        receipts = sorted((session / 'imports').glob('import_*.json'))
        self.assertEqual(len(receipts), 1)
        receipt = read_json(receipts[0])
        self.assertEqual(receipt['status'], 'draft')
        self.assertIs(receipt['approved'], False)
        self.assertIs(receipt['training_accepted'], False)
        self.assertEqual(receipt['matched_count'], 2)
        self.assertEqual(receipt['unmatched_session_items'], ['R000003'])
        self.assertEqual(receipt['unmatched_label_files_count'], 1)
        self.assertEqual(len(receipt['imported']), 2)
        by_id = {e['item_id']: e for e in receipt['imported']}
        self.assertEqual(by_id['R000001']['match_type'], 'item_id')
        self.assertEqual(by_id['R000001']['label_file_sha256'], f1_sha)
        self.assertEqual(by_id['R000002']['match_type'], 'image_stem')
        self.assertEqual(by_id['R000002']['label_file_sha256'], f2_sha)

        # R000001 & R000002 got immutable draft revisions with ALL objects action='pending'; R000003 untouched
        d1 = latest_decision(session, 'R000001')
        d2 = latest_decision(session, 'R000002')
        self.assertIsNone(latest_decision(session, 'R000003'))
        for dec in (d1, d2):
            self.assertEqual(dec['status'], 'draft')
            self.assertIs(dec['approved'], False)
            self.assertIs(dec['training_accepted'], False)
            self.assertIs(dec['all_people_checked'], False)
            self.assertIsNone(dec['people_count'])
            self.assertEqual(dec['notes'], 'labelimg_pass_1')
            self.assertTrue(all(o['action'] == 'pending' for o in dec['objects']))
        self.assertEqual([o['class_id'] for o in d1['objects']], [3, 4])
        self.assertEqual(d1['objects'][0]['xyxy_px'], [8.0, 8.0, 24.0, 24.0])
        self.assertEqual([o['class_id'] for o in d2['objects']], [1])

        # review check passes on intact revision chain
        chk_buf = io.StringIO()
        with redirect_stdout(chk_buf):
            review_dataset.main(['check', '--session', str(session)])
        self.assertIn('3 frozen sources/revision chains verified', chk_buf.getvalue())

        # Cannot export drafts without explicit human approval
        with self.assertRaises(ValueError):
            export_manifest(session)

        # Full end-to-end human approval after import-yolo -> export_manifest -> preparation_plan
        for item_id, dec in (('R000001', d1), ('R000002', d2)):
            objs = copy.deepcopy(dec['objects'])
            for obj in objs:
                obj['action'] = 'keep'
            save_decision(
                session, item_id, objs, status='approved',
                reviewer='human-approver', all_people_checked=True, people_count=len(objs),
            )
        save_decision(session, 'R000003', [], status='rejected', reviewer='human-approver', notes='excluded')

        exported = export_manifest(session)
        exported_rows = read_json(exported)
        self.assertEqual(len(exported_rows), 2)
        self.assertEqual([b[0] for b in parse_label(exported_rows[0]['label'])], [3, 4])
        plan = preparation_plan(exported)
        self.assertTrue(plan['review_ledger_verified'])

    def test_import_yolo_drafts_fails_closed_with_zero_partial_writes(self):
        session = self._build_session([
            ('ok_one', (10, 20, 30), '0 .5 .5 .2 .2\n'),
            ('bad_two', (40, 50, 60), '1 .5 .5 .2 .2\n'),
        ])

        bad_cases = [
            ('polygon', '0 0.1 0.1 0.2 0.1 0.2 0.2\n'),
            ('class_5', '5 0.5 0.5 0.2 0.2\n'),
            ('oob', '0 0.95 0.5 0.4 0.2\n'),
            ('nan', '0 nan 0.5 0.2 0.2\n'),
            ('duplicate_box', '0 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2 0.2\n'),
        ]
        for case_name, bad_content in bad_cases:
            with self.subTest(case=case_name):
                ldir = self.root / f'bad_{case_name}'
                ldir.mkdir()
                (ldir / 'R000001.txt').write_text('2 0.5 0.5 0.2 0.2\n', encoding='utf-8')
                (ldir / 'R000002.txt').write_text(bad_content, encoding='utf-8')
                with self.assertRaises(ValueError):
                    import_yolo_drafts(session, ldir, reviewer='tester')
                # Atomic fail-closed: R000001 must NOT have received a partial revision
                self.assertIsNone(latest_decision(session, 'R000001'))
                self.assertIsNone(latest_decision(session, 'R000002'))
                self.assertFalse((session / 'imports').exists())

        # Ambiguous: both <item_id>.txt and <image_stem>.txt match the same item
        amb_both = self.root / 'amb_both'
        amb_both.mkdir()
        (amb_both / 'R000001.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        (amb_both / 'ok_one.txt').write_text('1 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            import_yolo_drafts(session, amb_both, reviewer='tester')

        # Ambiguous: duplicate stem in nested subdirectories
        amb_sub = self.root / 'amb_sub'
        (amb_sub / 'a').mkdir(parents=True)
        (amb_sub / 'b').mkdir(parents=True)
        (amb_sub / 'a' / 'ok_one.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        (amb_sub / 'b' / 'ok_one.txt').write_text('1 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Ambiguous'):
            import_yolo_drafts(session, amb_sub, reviewer='tester')

        # Ambiguous: two session records share identical image stem across different splits/dirs
        img_a, lbl_a = self.pair('train', 'shared_stem', (10, 10, 10), '0 .5 .5 .2 .2\n')
        img_b, lbl_b = self.pair('val', 'shared_stem', (20, 20, 20), '1 .5 .5 .2 .2\n')
        dup_session = create_session(self.manifest([
            self.row(img_a, lbl_a, split='train', source_id='s', session_id='s1', group_id='g1', original_role='train_candidate'),
            self.row(img_b, lbl_b, split='val', source_id='s', session_id='s2', group_id='g2', original_role='validation'),
        ]))
        amb_stem = self.root / 'amb_stem'
        amb_stem.mkdir()
        (amb_stem / 'shared_stem.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Ambiguous image stem'):
            import_yolo_drafts(dup_session, amb_stem, reviewer='tester')

        # Empty reviewer / no matches / tampered source image
        empty_dir = self.root / 'empty_labels'
        empty_dir.mkdir()
        with self.assertRaises(ValueError):
            import_yolo_drafts(session, empty_dir, reviewer='tester')
        with self.assertRaises(ValueError):
            import_yolo_drafts(session, empty_dir, reviewer='   ')

        # Tampered source image detected via _entry()
        rec1 = read_json(session / 'session.json')['records'][0]
        Path(rec1['image']).write_bytes(b'corrupted-source')
        tamper_dir = self.root / 'tamper_labels'
        tamper_dir.mkdir()
        (tamper_dir / 'R000001.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'source image changed'):
            import_yolo_drafts(session, tamper_dir, reviewer='tester')

    def test_review_cli_help_and_import_safe(self):
        for cmd, expected in (
            ([sys.executable, '-B', str(CODE_DIR / 'main.py'), 'review', '--help'], 'import-yolo'),
            ([sys.executable, '-B', str(CODE_DIR / 'main.py'), 'review', 'import-yolo', '--help'], '--labels-dir'),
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
                self.assertIn(expected, proc.stdout)
                self.assertNotIn('Traceback', proc.stderr)

        heavy_targets = ('torch', 'ultralytics', 'cv2', 'numpy', 'PIL', 'yaml')
        for mod_name in ('core.review_gui', 'core.review', 'scripts.review_dataset'):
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
