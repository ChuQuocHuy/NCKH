"""Explicit batch acceptance is hash-bound and never inferred from approved=true."""
import copy
from unittest.mock import patch
from tests.support import FixtureCase
from core.runtime import NAMES, sha256, write_json
from core.review import verify_batch_record
from core.dataset import preparation_plan
from scripts import train


class UserBatchConfirmationTests(FixtureCase):
    def accepted(self, *, consent=True, role='train'):
        image,label=self.pair()
        row=self.row(image,label,source_id='synthetic-only',session_id='unknown',group_id='unknown',
                     annotation_origin='user_confirmed_batch',split=role)
        receipt=self.root/'batch_confirmation.json'
        write_json(receipt,{'schema_version':1,'names':list(NAMES),
                           'user_confirmation':{'training_authorized':consent,
                             'approval_method':'explicit_user_batch_confirmation',
                             'user_statement':'synthetic fixture approval','approved_image_count':int(role=='train')},
                           'accepted_records':{row['image_sha256']:copy.deepcopy(row)}})
        row.update(review_batch_file=str(receipt),review_batch_sha256=sha256(receipt))
        return row,receipt

    def test_explicit_confirmation_verifies_and_is_cached_in_one_audit(self):
        row,receipt=self.accepted()
        cache={}
        verify_batch_record(row,cache)
        verify_batch_record(row,cache)
        self.assertEqual(len(cache),1)
        plan=preparation_plan(self.manifest([row]))
        self.assertTrue(plan['review_ledger_verified'])

    def test_boolean_approval_without_user_consent_is_rejected(self):
        row,_=self.accepted(consent=False)
        with self.assertRaisesRegex(ValueError,'Explicit user'):
            verify_batch_record(row,{})

    def test_changed_record_cannot_reuse_confirmation(self):
        row,_=self.accepted()
        row['label_sha256']='0'*64
        with self.assertRaisesRegex(ValueError,'snapshot'):
            verify_batch_record(row,{})

    def test_training_confirmation_does_not_authorize_validation_role(self):
        row,_=self.accepted(role='val')
        with self.assertRaisesRegex(ValueError,'held-out role'):
            verify_batch_record(row,{})

    def test_edited_receipt_fails_hash_verification(self):
        row,receipt=self.accepted()
        receipt.write_text(receipt.read_text()+'\n',encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            verify_batch_record(row,{})

    def test_training_cli_calls_existing_executor_only_when_enabled(self):
        with patch.object(train,'load_config',return_value={'training_enabled':True}), \
             patch.object(train,'build_training_plan',return_value={'synthetic':True}) as planner, \
             patch.object(train,'execute_training',return_value=(self.root,'synthetic-only')) as executor:
            train.main(['--data',str(self.root/'data.yaml'),'--epochs','30','--patience','5','--execute'])
        planner.assert_called_once_with(str(self.root/'data.yaml'),30,5)
        executor.assert_called_once_with({'synthetic':True},authorized=True)


    def test_installed_ultralytics_receives_selected_weights_before_any_optimizer_step(self):
        from core.models import load_model
        from core.runtime import offline
        model, checkpoint = load_model()
        expected = {name: tensor.detach().clone() for name,tensor in model.model.state_dict().items()}
        captured = {}

        class StopAfterSeeding(Exception):
            pass

        class ProbeTrainer:
            def __init__(self, overrides, _callbacks):
                captured['pretrained'] = overrides['pretrained']

            def get_model(self, weights, cfg):
                if weights is None:
                    raise AssertionError('Fine-tuning lost its checkpoint weights')
                for name,tensor in weights.state_dict().items():
                    if not expected[name].equal(tensor):
                        raise AssertionError('Selected checkpoint tensor changed before training: '+name)
                captured['weights_verified'] = True
                return weights

            def train(self):
                raise StopAfterSeeding()

        plan = train.build_training_plan(epochs=1,patience=1)
        plan['data_gate'] = {'passed':True}
        plan['data'] = str(self.root/'synthetic_no_dataset_read.yaml')
        kwargs = train.training_kwargs(plan,self.root/'probe')
        with offline(), self.assertRaises(StopAfterSeeding):
            model.train(trainer=ProbeTrainer,**kwargs)
        self.assertEqual(captured['pretrained'],str(checkpoint))
        self.assertTrue(captured['weights_verified'])


    def test_new_internal_registry_accepts_only_registered_local_hashes(self):
        from core import models
        candidate = self.root/'internal_candidate.pt'
        candidate.write_bytes(b'synthetic hash fixture, no actual model load')
        registry = self.root/'trained_models.json'
        with patch.object(models,'INTERNAL_REGISTRY',registry):
            with self.assertRaisesRegex(ValueError,'not registered'):
                models.checkpoint_path(candidate)
            write_json(registry,[{'sha256':sha256(candidate),'compatible':True,'loadable':True}])
            self.assertEqual(models.checkpoint_path(candidate),candidate)


    def test_fine_tuning_warmup_bias_stays_below_base_learning_rate(self):
        plan = train.build_training_plan(epochs=30,patience=5)
        plan.update(data='synthetic',data_gate={'passed':True})
        kwargs = train.training_kwargs(plan,self.root/'warmup-fixture')
        self.assertEqual(kwargs['lr0'],.0003)
        self.assertEqual(kwargs['warmup_bias_lr'],0.0)
        self.assertEqual(kwargs['warmup_epochs'],1.0)

    def test_excessive_fine_tuning_bias_learning_rate_is_rejected(self):
        from core import runtime
        original = runtime.read_json
        def excessive(path):
            data = original(path)
            if str(path).endswith('fine_tune_plan.json'):
                return dict(data,lr0=.0003,warmup_bias_lr=.1)
            return data
        with patch.object(runtime,'read_json',side_effect=excessive), self.assertRaisesRegex(ValueError,'Warmup bias'):
            runtime.load_config('fine_tune_plan')
