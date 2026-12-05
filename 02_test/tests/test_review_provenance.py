"""Recording metadata revisions remain auditable without rewriting frozen sessions."""
import copy
from unittest.mock import patch

from tests.support import FixtureCase
from core.runtime import read_json, sha256
from core.review import create_session, save_decision, latest_decision, export_manifest
from core.dataset import preparation_plan


class RecordingProvenanceTests(FixtureCase):
    def session(self, **extra):
        image, label = self.pair()
        row = self.row(image, label, source_id='synthetic-room', session_id='unknown', group_id='unknown', **extra)
        return create_session(self.manifest([row]))

    def objects(self, session):
        objects = copy.deepcopy(read_json(session/'session.json')['records'][0]['objects'])
        for obj in objects:
            obj['action'] = 'keep'
        return objects

    def approve(self, session, provenance=None):
        return save_decision(session, 'R000001', self.objects(session), status='approved',
                             reviewer='synthetic-reviewer', all_people_checked=True,
                             people_count=1, provenance=provenance)

    def metadata(self):
        return {'session_id':'clip-one','group_id':'room-one','scene_id':'scene-one','person_ids':['synthetic-p1']}

    def test_unknown_metadata_still_blocks_approval(self):
        with self.assertRaisesRegex(ValueError, 'session_id'):
            self.approve(self.session())

    def test_verified_update_exports_without_changing_frozen_session(self):
        session = self.session()
        frozen = sha256(session/'session.json')
        self.approve(session, self.metadata())
        exported = export_manifest(session)
        row = read_json(exported)[0]
        self.assertEqual(sha256(session/'session.json'), frozen)
        self.assertEqual(read_json(session/'session.json')['records'][0]['session_id'], 'unknown')
        for key, value in self.metadata().items():
            self.assertEqual(row[key], value)
        self.assertTrue(preparation_plan(exported)['review_ledger_verified'])

    def test_draft_metadata_is_inherited_by_next_revision(self):
        session = self.session()
        save_decision(session, 'R000001', self.objects(session), status='draft',
                      reviewer='synthetic-reviewer', provenance=self.metadata())
        self.approve(session)
        decision = latest_decision(session, 'R000001')
        self.assertEqual(decision['revision'], 2)
        self.assertEqual(decision['provenance'], self.metadata())

    def test_metadata_edit_after_approval_invalidates_old_export(self):
        session = self.session()
        self.approve(session, self.metadata())
        exported = export_manifest(session)
        save_decision(session, 'R000001', self.objects(session), status='draft',
                      reviewer='synthetic-reviewer', provenance={'group_id':'room-two'})
        with self.assertRaisesRegex(ValueError, 'superseded'):
            preparation_plan(exported)

    def test_source_identity_and_invalid_updates_are_rejected(self):
        session = self.session()
        for update in ({'source_id':'another-source'}, {'group_id':''},
                       {'person_ids':'one'}, {'person_ids':['one','one']}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.approve(session, update)
        self.assertIsNone(latest_decision(session, 'R000001'))

    def test_optional_none_person_ids_keep_legacy_revision_compatibility(self):
        session = self.session(person_ids=None)
        self.approve(session, {'session_id':'clip-one', 'group_id':'room-one'})
        self.assertEqual(latest_decision(session,'R000001')['status'], 'approved')
        export_manifest(session)

    def test_gui_metadata_edit_saves_a_draft_without_opening_window(self):
        import cv2
        from core.review_gui import run_editor
        session = self.session()
        with patch.object(cv2, 'namedWindow'), patch.object(cv2,'setMouseCallback'), \
             patch.object(cv2,'imshow'), patch.object(cv2,'destroyWindow'), \
             patch.object(cv2,'waitKey',side_effect=[ord('m'),ord('s'),ord('q')]), \
             patch('builtins.input',side_effect=['clip-one','room-one','scene-one','synthetic-p1']):
            run_editor(session,'synthetic-reviewer')
        decision = latest_decision(session,'R000001')
        self.assertEqual(decision['status'],'draft')
        self.assertEqual(decision['provenance'],self.metadata())
        self.assertFalse(decision['approved'])
