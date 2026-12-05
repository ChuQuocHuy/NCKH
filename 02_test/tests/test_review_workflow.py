import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch
from tests.support import FixtureCase
from core.runtime import HOME, CLEAN_DATASETS_DIR, read_json, sha256, NAMES, load_config, on_e
from core.dataset import parse_label, preparation_plan, reserved_validation_hashes
from core.provenance import load_catalog, protected_hashes
from core.review import (create_session, latest_decision, save_decision, export_manifest,
                         verify_review_record, validate_objects, yolo_text, near_duplicates,
                         contact_sheet, render_overlay)
from core.review_gui import Editor

class ReviewTests(FixtureCase):
    def intake(self, split='train', name='sample', color=(30,100,170), label='0 .5 .5 .2 .2\n', **extra):
        image,annotation=self.pair(split,name,color,label)
        row=self.row(image,annotation,split=split,source_id='mock-room',session_id='session-'+split,
                     group_id='group-'+split,original_role='train_candidate'if split=='train'else 'validation',**extra)
        return row
    def session(self, **kwargs):
        row=self.intake(**kwargs)
        return create_session(self.manifest([row]))
    def objects(self, session, item='R000001'):
        return copy.deepcopy(read_json(session/'session.json')['records'][int(item[1:])-1]['objects'])
    def approve(self,session,item='R000001'):
        objects=self.objects(session,item)
        for o in objects:o['action']='keep'
        return save_decision(session,item,objects,status='approved',reviewer='synthetic-tester',all_people_checked=True,people_count=len(objects))

    def test_imported_yolo_is_pending_even_if_manifest_approved(self):
        session=self.session();r=read_json(session/'session.json')['records'][0]
        self.assertFalse(r['approved']);self.assertFalse(r['training_accepted'])
        self.assertEqual(r['objects'][0]['action'],'pending');self.assertIsNone(latest_decision(session,r['item_id']))

    def test_model_proposals_always_pending(self):
        row=self.intake();p=self.root/'proposals.jsonl'
        p.write_text(json.dumps(dict(source=row['image'],frame_index=0,approved=True,detections=[dict(class_id=3,xyxy=[2,2,20,20])]))+'\n',encoding='utf-8')
        session=create_session(self.manifest([row]),p);r=read_json(session/'session.json')['records'][0]
        self.assertEqual(r['annotation_origin'],'automatic_prediction');self.assertEqual(r['objects'][0]['action'],'pending');self.assertFalse(r['approved'])

    def test_video_proposals_not_silently_imported_as_images(self):
        row=self.intake();p=self.root/'proposals.jsonl';p.write_text(json.dumps(dict(source=row['image'],frame_index=1,detections=[])),encoding='utf-8')
        with self.assertRaises(ValueError):create_session(self.manifest([row]),p)

    def test_invalid_bbox_class_and_nonfinite_rejected(self):
        for cid,box in [(True,[0,0,10,10]),(5,[0,0,10,10]),(0,[-1,0,10,10]),(0,[0,0,float('nan'),10]),(0,[5,5,5,10])]:
            with self.subTest(cid=cid,box=box),self.assertRaises(ValueError):
                validate_objects([dict(object_id='b1',class_id=cid,xyxy_px=box,action='keep')],32,32)

    def test_duplicate_kept_boxes_rejected(self):
        box=dict(object_id='b1',class_id=0,xyxy_px=[2,2,20,20],action='keep')
        with self.assertRaises(ValueError):validate_objects([box,dict(box,object_id='b2')],32,32)

    def test_unchecked_scene_cannot_be_approved(self):
        session=self.session();objects=self.objects(session)
        objects[0]['action']='keep'
        with self.assertRaises(ValueError):save_decision(session,'R000001',objects,status='approved',reviewer='tester',people_count=1)

    def test_pending_box_cannot_be_approved(self):
        session=self.session()
        with self.assertRaises(ValueError):save_decision(session,'R000001',self.objects(session),status='approved',reviewer='tester',all_people_checked=True,people_count=0,background=True,notes='background')

    def test_people_count_must_match_kept_boxes(self):
        session=self.session();objects=self.objects(session);objects[0]['action']='keep'
        with self.assertRaises(ValueError):save_decision(session,'R000001',objects,status='approved',reviewer='tester',all_people_checked=True,people_count=2)

    def test_empty_background_requires_explicit_confirmation_and_reason(self):
        session=self.session(label='')
        with self.assertRaises(ValueError):save_decision(session,'R000001',[],status='approved',reviewer='tester',all_people_checked=True,people_count=0)
        p=save_decision(session,'R000001',[],status='approved',reviewer='tester',all_people_checked=True,people_count=0,background=True,notes='No visible people')
        self.assertEqual(read_json(p)['status'],'approved')
        rows=read_json(export_manifest(session));self.assertEqual(parse_label(rows[0]['label']),[])

    def test_keep_drop_and_edit_preserve_sources(self):
        session=self.session(label='0 .3 .5 .2 .2\n1 .7 .5 .2 .2\n');entry=read_json(session/'session.json')['records'][0]
        frozen=(sha256(entry['image']),sha256(entry['source_label']))
        objects=self.objects(session);objects[0].update(class_id=4,xyxy_px=[1,2,12,22],action='keep');objects[1].update(action='drop',reason='duplicate candidate')
        p=save_decision(session,'R000001',objects,status='approved',reviewer='tester',all_people_checked=True,people_count=1)
        d=read_json(p);self.assertEqual(parse_label(d['reviewed_label'])[0][0],4)
        self.assertEqual(frozen,(sha256(entry['image']),sha256(entry['source_label'])))
        self.assertEqual(len(parse_label(d['reviewed_label'])),1)

    def test_drop_requires_reason(self):
        session=self.session();objects=self.objects(session);objects[0]['action']='drop'
        with self.assertRaises(ValueError):save_decision(session,'R000001',objects,status='draft',reviewer='tester')

    def test_approval_requires_provenance(self):
        row=self.intake();row.pop('session_id');session=create_session(self.manifest([row]))
        with self.assertRaises(ValueError):self.approve(session)

    def test_revision_history_is_append_only(self):
        session=self.session();first=self.approve(session);before=sha256(first)
        save_decision(session,'R000001',self.objects(session),status='draft',reviewer='tester')
        self.assertEqual(sha256(first),before);self.assertEqual(latest_decision(session,'R000001')['revision'],2)

    def test_draft_after_approval_invalidates_old_export(self):
        session=self.session();self.approve(session);row=read_json(export_manifest(session))[0]
        save_decision(session,'R000001',self.objects(session),status='draft',reviewer='tester')
        with self.assertRaises(ValueError):verify_review_record(row)
        with self.assertRaises(ValueError):preparation_plan(self.manifest([row]))

    def test_tampered_decision_hash_rejected(self):
        session=self.session();self.approve(session);row=read_json(export_manifest(session))[0];row['review_decision_sha256']='0'*64
        with self.assertRaises(ValueError):verify_review_record(row)

    def test_changed_reviewed_label_rejected(self):
        session=self.session();self.approve(session);row=read_json(export_manifest(session))[0]
        Path(row['label']).write_text('1 .5 .5 .2 .2\n',encoding='utf-8')
        with self.assertRaises(ValueError):verify_review_record(row)

    def test_source_image_change_rejected(self):
        session=self.session();r=read_json(session/'session.json')['records'][0]
        Path(r['image']).write_bytes(b'changed')
        with self.assertRaises(ValueError):latest_decision(session,r['item_id'])

    def test_source_label_change_rejected(self):
        session=self.session();r=read_json(session/'session.json')['records'][0]
        Path(r['source_label']).write_text('1 .5 .5 .2 .2\n',encoding='utf-8')
        with self.assertRaises(ValueError):latest_decision(session,r['item_id'])

    def test_export_rejects_pending_images(self):
        with self.assertRaises(ValueError):export_manifest(self.session())

    def test_reject_requires_reason_and_not_exported(self):
        session=self.session()
        with self.assertRaises(ValueError):save_decision(session,'R000001',[],status='rejected',reviewer='tester')
        save_decision(session,'R000001',[],status='rejected',reviewer='tester',notes='ambiguous scene')
        with self.assertRaisesRegex(ValueError,'No approved'):export_manifest(session)

    def test_review_export_is_plan_only_and_no_dataset_copy(self):
        session=self.session();self.approve(session);manifest=export_manifest(session);plan=preparation_plan(manifest)
        self.assertTrue(plan['review_ledger_verified']);self.assertFalse(plan['copy_performed']);self.assertFalse(plan['training_started'])
        self.assertFalse((session/'data.yaml').exists());self.assertFalse((session/'images').exists())

    def test_exported_group_cannot_be_rewritten(self):
        session=self.session();self.approve(session);row=read_json(export_manifest(session))[0];row['group_id']='fake-group'
        with self.assertRaises(ValueError):verify_review_record(row)

    def test_exported_source_hash_cannot_be_rewritten(self):
        session=self.session();self.approve(session);row=read_json(export_manifest(session))[0]
        row['sha256_source_image']='f'*64
        with self.assertRaises(ValueError):verify_review_record(row)

    def test_automatic_labels_not_approved_by_boolean_alone(self):
        row=self.intake(annotation_origin='automatic_prediction')
        with self.assertRaisesRegex(ValueError,'human review'):preparation_plan(self.manifest([row]))

    def test_shared_session_cannot_span_splits(self):
        a=self.intake();b=self.intake('val',color=(200,40,60));b['session_id']=a['session_id']
        with self.assertRaisesRegex(ValueError,'Session/scene'):preparation_plan(self.manifest([a,b]))

    def test_near_duplicates_within_same_split_and_mirrors(self):
        a=self.intake();b=self.intake(name='other')
        session=create_session(self.manifest([a,b]));path,result=near_duplicates(session,include_history=False)
        self.assertEqual(result['total_candidates'],1);self.assertTrue(result['pairs'][0]['exact_hash']);self.assertFalse(result['pairs'][0]['automatic_rejection'])

    def test_near_candidate_limit_reports_truncation(self):
        rows=[self.intake(name='s'+str(i))for i in range(4)]
        session=create_session(self.manifest(rows));_,result=near_duplicates(session,max_pairs=1,include_history=False)
        self.assertEqual(len(result['pairs']),1);self.assertTrue(result['truncated']);self.assertEqual(result['total_candidates'],6)

    def test_contact_sheet_and_overlay_are_headless(self):
        from PIL import Image
        session=self.session();sheet=contact_sheet(session,limit=20)
        with Image.open(sheet)as im:self.assertGreater(im.width,0)
        row=read_json(session/'session.json')['records'][0]
        overlay=render_overlay(row['image'],row['objects']);self.assertEqual(overlay.size,(32,32))

    def test_editor_redraw_and_class_change_require_reconfirmation(self):
        editor=Editor([dict(object_id='b1',class_id=0,xyxy_px=[1,1,20,20],action='keep')],32,32)
        editor.all_people_checked=True;editor.select(5,5);editor.rectangle((2,3),(22,25));editor.set_class(4)
        self.assertEqual(editor.objects[0]['class_id'],4);self.assertEqual(editor.objects[0]['xyxy_px'],[2,3,22,25])
        self.assertFalse(editor.all_people_checked);self.assertEqual(editor.objects[0]['action'],'pending')

    def test_editor_add_keep_and_drop(self):
        editor=Editor([],32,32);editor.rectangle((2,2),(20,20));editor.action('keep');self.assertEqual(editor.objects[0]['action'],'keep')
        editor.action('drop');self.assertTrue(editor.objects[0]['reason'])

    def test_gui_control_flow_without_opening_window(self):
        import cv2
        from core.review_gui import run_editor
        session=self.session()
        with patch.object(cv2,'namedWindow'),patch.object(cv2,'setMouseCallback'),patch.object(cv2,'imshow'),patch.object(cv2,'destroyWindow'), \
             patch.object(cv2,'waitKey',side_effect=[ord('k'),ord('a'),ord('q')]),patch('builtins.input',side_effect=['1','YES','checked']), \
             patch.object(Editor,'select'):
            # Select the proposed person, as a user right-click would.
            original=Editor.__init__
            def selected(self,*args,**kwargs):original(self,*args,**kwargs);self.selected=0
            with patch.object(Editor,'__init__',selected):run_editor(session,'headless-gui-tester')
        self.assertEqual(latest_decision(session,'R000001')['status'],'approved')

    def test_review_cli_help_does_not_load_model_or_camera(self):
        for module in ('scripts.review_dataset','scripts.check_environment'):
            r=subprocess.run([sys.executable,'-B','-m',module,'--help'],cwd=HOME,capture_output=True,text=True,encoding='utf-8',timeout=30)
            self.assertEqual(r.returncode,0,r.stderr)

class CatalogTests(FixtureCase):
    def test_catalog_matches_frozen_migration_exactly(self):
        migration=read_json(HOME/'config/catalog/history_catalog_v1.migration.json')
        self.assertTrue(migration['equivalent']);self.assertEqual(len(protected_hashes()),migration['old_count'])
        self.assertEqual(reserved_validation_hashes(),protected_hashes())

    def test_catalog_does_not_scan_original_validation_roots(self):
        with patch.object(Path,'rglob',side_effect=AssertionError('No historical filesystem scan')):
            self.assertGreater(len(reserved_validation_hashes()),1000)

    def test_catalog_tamper_fails_closed(self):
        with patch('core.provenance.sha256',return_value='0'*64),self.assertRaises(ValueError):load_catalog()

    def test_unknown_historical_sessions_not_fabricated(self):
        records=load_catalog()['records'];self.assertTrue(any(r['session_id']is None for r in records));self.assertTrue(all('source_id'in r for r in records))

    def test_protected_image_renamed_still_blocked_from_train(self):
        recorded=Path(load_catalog()['records'][0]['source_image'])
        source=recorded if recorded.is_file() else CLEAN_DATASETS_DIR/'val_5classes/images'/recorded.name
        if not source.is_file():
            cfg_ds=load_config('project').get('workspace_layout',{}).get('dataset_dir')
            if cfg_ds:
                source=on_e(cfg_ds)/'clean/val_5classes/images'/recorded.name
        image,label=self.pair();shutil.copyfile(source,image)
        with self.assertRaisesRegex(ValueError,'Reserved'):preparation_plan(self.manifest([self.row(image,label)]))

class EnvironmentTests(FixtureCase):
    def test_pinned_environment_metadata_satisfied(self):
        from core.environment import check_environment
        result=check_environment();self.assertTrue(result['metadata_passed'],result);self.assertFalse(result['installed_environment_modified'])

    def test_requirements_profiles_and_lock_present(self):
        for filename in ('requirements.txt','requirements-data.txt','requirements-review-gui.txt','requirements-optional.txt','requirements-lock-win-py313.txt'):
            self.assertTrue((HOME/'config/deps'/filename).is_file())
        lock=read_json(HOME/'config/environment.lock.json');self.assertTrue(lock['cpu_build_required']);self.assertIsNone(lock['torch_cuda_runtime'])

    def test_data_profile_does_not_require_ai_build_check(self):
        from core.environment import check_environment
        result=check_environment('data')
        self.assertTrue(result['metadata_passed'],result)
        self.assertIsNone(result['cpu_build_verified'])
        self.assertLess(result['packages_checked'],10)
