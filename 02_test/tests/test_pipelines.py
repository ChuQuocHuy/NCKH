import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from tests.support import FixtureCase
from core.runtime import HOME, CLEAN_DATASETS_DIR, NAMES, sha256, load_config, offline, on_e
from core.audit import inspect_project
from scripts import train, predict
from core import evaluation


def _selected_model_path():
    return on_e(load_config('project')['selected_model'])

class FineTunePlanTests(FixtureCase):
    def test_outline_uses_selected_internal_checkpoint_without_training(self):
        with patch.object(train, 'load_model') as loader:
            plan = train.build_training_plan(epochs=12, patience=4)
        self.assertEqual(plan['checkpoint'],str(_selected_model_path()))
        self.assertFalse(plan['training_started'])
        self.assertIsNone(plan['data_gate'])
        loader.assert_not_called()

    def test_missing_or_invalid_training_parameters_rejected(self):
        for epochs, patience in [(0,4),(-1,4),(12,0),(12,-2)]:
            with self.subTest(epochs=epochs,patience=patience), self.assertRaises(ValueError):
                train.build_training_plan(epochs=epochs,patience=patience)
        with self.assertRaises(ValueError):
            train.training_kwargs(train.build_training_plan(),self.root/'train_run')

    def test_execution_is_denied_before_loading_model(self):
        with patch.object(train,'load_model') as loader:
            with self.assertRaises(PermissionError):
                train.execute_training({},authorized=True)
            with self.assertRaises(PermissionError):
                train.execute_training({},authorized=False)
        loader.assert_not_called()

    def test_mock_fine_tuning_call_uses_local_weights_cpu_no_flips_no_overwrite(self):
        data = self.yaml(train='train/images',val='val/images')
        gate = {'passed':True,'frozen_inputs':{str(data):sha256(data)}}
        original = train.load_config
        def enabled(name):
            cfg = original(name)
            return dict(cfg,training_enabled=True) if name=='project' else cfg
        model = SimpleNamespace(train=Mock(return_value='FAKE_NO_TRAIN'))
        with patch.object(train,'training_data_gate',return_value=gate), patch.object(train,'load_config',side_effect=enabled):
            plan = train.build_training_plan(data,12,4)
            with patch.object(train,'load_model',return_value=(model,Path(plan['checkpoint']))) as loader, \
                 patch.object(train,'new_run',return_value=self.root/'fake_fit'):
                run,result = train.execute_training(plan,authorized=True)
        self.assertEqual(result,'FAKE_NO_TRAIN')
        loader.assert_called_once_with(plan['checkpoint'])
        model.train.assert_called_once()
        kwargs = model.train.call_args.kwargs
        for key,value in dict(workers=0,device='cpu',amp=False,fliplr=0.0,flipud=0.0,
                              resume=False,exist_ok=False,cache=False,pretrained=plan['checkpoint']).items():
            self.assertEqual(kwargs[key],value)
        self.assertEqual(kwargs['epochs'],12)
        self.assertEqual(kwargs['patience'],4)
        self.assertEqual(kwargs['project'],str(self.root/'fake_fit'))
        self.assertEqual(sha256(Path(plan['checkpoint'])),plan['checkpoint_sha256'])

    def test_changed_plan_input_is_rejected_before_training(self):
        data = self.yaml()
        def gate(_):
            return {'passed':True,'frozen_inputs':{str(data):sha256(data)}}
        original = train.load_config
        def enabled(name):
            cfg = original(name)
            return dict(cfg,training_enabled=True) if name=='project' else cfg
        with patch.object(train,'training_data_gate',side_effect=gate), patch.object(train,'load_config',side_effect=enabled):
            plan = train.build_training_plan(data,12,4)
            data.write_text(data.read_text()+'\n# changed after review\n',encoding='utf-8')
            with patch.object(train,'load_model') as loader, self.assertRaisesRegex(ValueError,'changed'):
                train.execute_training(plan,authorized=True)
            loader.assert_not_called()

class EvaluationTests(FixtureCase):
    def audit(self):
        return {'technical_passed':True,'near_duplicate_cross_split_candidates':0,'records':[],
                'splits':{'val':{'boxes_by_class':{name:1 for name in NAMES}}}}

    def test_mock_evaluation_keeps_validation_scope_and_fixed_protocol(self):
        data = self.yaml(val='val/images')
        box = SimpleNamespace(ap_class_index=list(range(5)),mp=.2,mr=.3,map50=.1,map=.05,
                              class_result=lambda i:(.2,.3,.1,.05))
        model = SimpleNamespace(val=Mock(return_value=SimpleNamespace(box=box)))
        checkpoint = _selected_model_path()
        with patch.object(evaluation,'require_clean_dataset'), patch.object(evaluation,'validate',return_value=self.audit()), \
             patch.object(evaluation,'load_model',return_value=(model,checkpoint)) as loader, \
             patch.object(evaluation,'new_run',return_value=self.root/'evaluation'):
            run,result = evaluation.evaluate(data)
        loader.assert_called_once_with(None)
        kwargs = model.val.call_args.kwargs
        self.assertEqual({k:kwargs[k]for k in ['imgsz','conf','iou','batch','workers','device','split']},
                         dict(imgsz=416,conf=.001,iou=.7,batch=4,workers=0,device='cpu',split='val'))
        self.assertFalse(result['independent_test'])
        self.assertIn('NOT independent test',result['scope'])
        self.assertEqual([r['name'] for r in result['per_class']],list(NAMES))
        self.assertTrue(Path(kwargs['data']).is_relative_to(run))
        self.assertFalse((run / '_eval_dataset_copy').exists())
        self.assertTrue(result['isolated_eval_copy_cleaned'])
        self.assertEqual(result['source_cache_files_created'], [])

    def test_evaluation_detects_unexpected_source_cache_file_and_cleans_copy(self):
        data = self.yaml(val='val/images')
        box = SimpleNamespace(ap_class_index=list(range(5)),mp=.2,mr=.3,map50=.1,map=.05,
                              class_result=lambda i:(.2,.3,.1,.05))
        def leaky_val(**kwargs):
            (self.root / 'val').mkdir(parents=True, exist_ok=True)
            (self.root / 'val' / 'labels.cache').write_bytes(b'leak')
            return SimpleNamespace(box=box)
        model = SimpleNamespace(val=Mock(side_effect=leaky_val))
        checkpoint = _selected_model_path()
        fake_run = self.root/'evaluation_leak_check'
        with patch.object(evaluation,'require_clean_dataset'), patch.object(evaluation,'validate',return_value=self.audit()), \
             patch.object(evaluation,'load_model',return_value=(model,checkpoint)), \
             patch.object(evaluation,'new_run',return_value=fake_run), \
             self.assertRaisesRegex(RuntimeError, 'cache'):
            evaluation.evaluate(data)
        self.assertFalse((fake_run / '_eval_dataset_copy').exists())

    def test_missing_validation_class_rejected_before_model_load(self):
        data = self.yaml(val='val/images')
        audit = self.audit()
        audit['splits']['val']['boxes_by_class']['passingNotes']=0
        with patch.object(evaluation,'require_clean_dataset'), patch.object(evaluation,'validate',return_value=audit), \
             patch.object(evaluation,'load_model') as loader, self.assertRaises(ValueError):
            evaluation.evaluate(data)
        loader.assert_not_called()

    def test_invalid_pairs_rejected_before_model_load(self):
        data = self.yaml()
        audit = self.audit()
        audit['technical_passed']=False
        with patch.object(evaluation,'require_clean_dataset'), patch.object(evaluation,'validate',return_value=audit), \
             patch.object(evaluation,'load_model') as loader, self.assertRaises(ValueError):
            evaluation.evaluate(data)
        loader.assert_not_called()

class PredictionTests(FixtureCase):
    def test_image_proposals_are_unapproved_and_never_become_train_labels(self):
        image,label = self.pair()
        before = sha256(image),sha256(label)
        model = SimpleNamespace(predict=Mock(return_value=iter([SimpleNamespace(boxes=[])])))
        (self.root/'proposal_output').mkdir()
        with patch.object(predict,'load_model',return_value=(model,_selected_model_path())), \
             patch.object(predict,'new_run',return_value=self.root/'proposal_output'):
            run = predict.predict_source(image)
        result=json.loads((run/'prediction.json').read_text())
        rows=[json.loads(s) for s in (run/'proposals.jsonl').read_text().splitlines()]
        self.assertFalse(result['training_accepted'])
        self.assertFalse(rows[0]['approved'])
        self.assertFalse(rows[0]['training_accepted'])
        self.assertEqual(before,(sha256(image),sha256(label)))
        self.assertFalse(model.predict.call_args.kwargs['save_txt'])
        self.assertEqual(model.predict.call_args.kwargs['device'],'cpu')

    def test_mock_video_stream_is_processed_frame_by_frame(self):
        video=self.root/'new.avi'
        video.write_bytes(b'synthetic unit fixture: mocked decoder')
        stream=(SimpleNamespace(boxes=[]) for _ in range(3))
        model=SimpleNamespace(predict=Mock(return_value=stream))
        (self.root/'video_proposals').mkdir()
        with patch.object(predict,'load_model',return_value=(model,_selected_model_path())), \
             patch.object(predict,'new_run',return_value=self.root/'video_proposals'):
            run=predict.predict_source(video)
        self.assertEqual(json.loads((run/'prediction.json').read_text())['frames'],3)
        self.assertTrue(model.predict.call_args.kwargs['stream'])

    def test_url_directory_and_bad_confidence_rejected_before_model_load(self):
        image,_=self.pair()
        for source,conf in [('https://example.invalid/image.jpg',.45),(self.root,.45),(image,float('nan'))]:
            with self.subTest(source=source), patch.object(predict,'load_model') as loader, self.assertRaises((ValueError,FileNotFoundError)):
                predict.predict_source(source,conf=conf)
            loader.assert_not_called()

class MediaCpuSmokeTests(FixtureCase):
    @classmethod
    def setUpClass(cls):
        from core.runtime import setup
        from core.models import load_model
        setup()
        cls.model,cls.path=load_model()

    def test_real_cpu_validation_on_synthetic_five_class_fixture(self):
        import tempfile
        import yaml
        import numpy as np
        from PIL import Image
        temporary = tempfile.TemporaryDirectory(prefix='unittest_eval_',dir=CLEAN_DATASETS_DIR)
        base=Path(temporary.name).resolve()
        self.assertTrue(base.is_relative_to(CLEAN_DATASETS_DIR))
        self.addCleanup(temporary.cleanup)
        (base/'val/images').mkdir(parents=True)
        (base/'val/labels').mkdir()
        Image.fromarray(np.random.default_rng(42).integers(0,256,(64,64,3),dtype=np.uint8)).save(base/'val/images/toy.png')
        (base/'val/labels/toy.txt').write_text(''.join(f'{i} .5 .5 .2 .2\n' for i in range(5)),encoding='utf-8')
        data=base/'data.yaml'
        data.write_text(yaml.safe_dump({'path':str(base),'train':None,'val':'val/images','nc':5,'names':list(NAMES)}),encoding='utf-8')
        frozen_hashes = {
            str(data): sha256(data),
            str(base/'val/images/toy.png'): sha256(base/'val/images/toy.png'),
            str(base/'val/labels/toy.txt'): sha256(base/'val/labels/toy.txt'),
        }
        with patch.object(evaluation,'load_model',return_value=(self.model,self.path)):
            run,result=evaluation.evaluate(data)
        self.assertEqual(len(result['per_class']),5)
        self.assertFalse(result['independent_test'])
        self.assertEqual(result['config']['device'],'cpu')
        self.assertFalse(result['training_started'])
        self.assertTrue(result['isolated_eval_copy_cleaned'])
        self.assertEqual(result['source_cache_files_created'], [])
        self.assertFalse((run / '_eval_dataset_copy').exists())
        self.assertEqual(list(base.rglob('*.cache')), [])
        for file_path, expected_hash in frozen_hashes.items():
            self.assertEqual(sha256(file_path), expected_hash)

    def test_real_cpu_validation_with_txt_list_leaves_zero_cache_in_source_dataset(self):
        import tempfile
        import yaml
        import numpy as np
        from PIL import Image
        temporary = tempfile.TemporaryDirectory(prefix='unittest_eval_txt_',dir=CLEAN_DATASETS_DIR)
        base=Path(temporary.name).resolve()
        self.assertTrue(base.is_relative_to(CLEAN_DATASETS_DIR))
        self.addCleanup(temporary.cleanup)
        (base/'images').mkdir(parents=True)
        (base/'labels').mkdir()
        img_path = base/'images/toy_list.png'
        lbl_path = base/'labels/toy_list.txt'
        Image.fromarray(np.random.default_rng(7).integers(0,256,(64,64,3),dtype=np.uint8)).save(img_path)
        lbl_path.write_text(''.join(f'{i} .5 .5 .2 .2\n' for i in range(5)),encoding='utf-8')
        val_list = base/'val.txt'
        val_list.write_text(str(img_path) + '\n', encoding='utf-8')
        data = base/'data.yaml'
        data.write_text(yaml.safe_dump({'path':str(base),'train':None,'val':'val.txt','nc':5,'names':list(NAMES)}),encoding='utf-8')
        frozen_hashes = {
            str(data): sha256(data),
            str(val_list): sha256(val_list),
            str(img_path): sha256(img_path),
            str(lbl_path): sha256(lbl_path),
        }
        with patch.object(evaluation,'load_model',return_value=(self.model,self.path)):
            run,result=evaluation.evaluate(data)
        self.assertEqual(len(result['per_class']),5)
        self.assertTrue(result['isolated_eval_copy_cleaned'])
        self.assertEqual(result['source_cache_files_created'], [])
        self.assertFalse((run / '_eval_dataset_copy').exists())
        self.assertEqual(list(base.rglob('*.cache')), [])
        for file_path, expected_hash in frozen_hashes.items():
            self.assertEqual(sha256(file_path), expected_hash)

    def test_real_cpu_inference_on_synthetic_image(self):
        image,_=self.pair('incoming')
        with patch.object(predict,'load_model',return_value=(self.model,self.path)):
            run=predict.predict_source(image)
        result=json.loads((run/'prediction.json').read_text())
        self.assertEqual(result['frames'],1)
        self.assertFalse(result['training_accepted'])

    def test_real_cpu_inference_on_synthetic_video(self):
        import cv2
        import numpy as np
        video=self.root/'toy.avi'
        writer=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'MJPG'),5,(64,64))
        self.assertTrue(writer.isOpened(),'MJPG writer unavailable locally')
        for i in range(3):
            frame=np.full((64,64,3),20+i*60,dtype=np.uint8)
            writer.write(frame)
        writer.release()
        frozen=sha256(video)
        with patch.object(predict,'load_model',return_value=(self.model,self.path)):
            run=predict.predict_source(video)
        result=json.loads((run/'prediction.json').read_text())
        self.assertEqual(result['frames'],3)
        self.assertEqual(sha256(video),frozen)
        self.assertFalse(result['approved'])

class AuditTests(FixtureCase):
    def test_audit_does_not_execute_inspected_code(self):
        (self.root/'danger.py').write_text("raise RuntimeError('must not execute')",encoding='utf-8')
        result=inspect_project(self.root)
        self.assertEqual(result['count'],1)
        self.assertFalse(result['errors'])

    def test_audit_reports_syntax_errors_and_continues(self):
        (self.root/'bad.py').write_text('def broken(',encoding='utf-8')
        (self.root/'good.py').write_text('a=1',encoding='utf-8')
        result=inspect_project(self.root)
        self.assertEqual(result['count'],1)
        self.assertEqual(len(result['errors']),1)

    def test_audit_nonexistent_root_rejected(self):
        with self.assertRaises(FileNotFoundError):
            inspect_project(self.root/'missing')
