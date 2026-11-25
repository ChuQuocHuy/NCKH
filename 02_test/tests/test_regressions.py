import json
from unittest.mock import patch
from tests.support import FixtureCase
from core import models
from core.dataset import validate, preparation_plan
from core.runtime import HOME

class RegressionTests(FixtureCase):
    def test_orphan_label_is_reported(self):
        image, label = self.pair()
        label.with_name("orphan.txt").write_text("0 .5 .5 .2 .2\n", encoding="utf-8")
        result = validate(self.yaml(train="train/images"))
        self.assertFalse(result["technical_passed"])
        self.assertTrue(any("orphan" in e["error"] for e in result["errors"]))

    def test_validation_path_cannot_be_declared_train_candidate(self):
        image, label = self.pair("val")
        with self.assertRaises(ValueError):
            preparation_plan(self.manifest([self.row(image, label)]))

    def test_default_checkpoint_checks_selected_hash(self):
        original = models.read_json
        def modified(path):
            data = original(path)
            if str(path).replace("\\", "/").endswith("/SELECTED_MODEL.json"):
                data = dict(data, sha256="0" * 64)
            return data
        with patch.object(models, "read_json", side_effect=modified):
            with self.assertRaises(ValueError):
                models.checkpoint_path()
