from pathlib import Path
import json, shutil, tempfile, unittest
from core.runtime import HOME, CODE_RUNS_DIR, TEST_RUNS_DIR, USER_RUNS_DIR, NAMES, setup, sha256

class FixtureCase(unittest.TestCase):
    def setUp(self):
        setup()
        for run_dir in (CODE_RUNS_DIR, TEST_RUNS_DIR, USER_RUNS_DIR):
            run_dir.mkdir(parents=True, exist_ok=True)
            before = {p.name for p in run_dir.iterdir()}
            def _cleanup(d=run_dir, prev=before):
                if d.is_dir():
                    for child in list(d.iterdir()):
                        if child.name not in prev:
                            shutil.rmtree(child, ignore_errors=True)
            self.addCleanup(_cleanup)
        self.temp = tempfile.TemporaryDirectory(prefix="camera_ai_test_", dir=HOME / ".runtime/temp")
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def pair(self, split="train", name="sample", color=(30, 100, 170), label="0 .5 .5 .2 .2\n"):
        from PIL import Image
        image = self.root / split / "images" / (name + ".png")
        annotation = self.root / split / "labels" / (name + ".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        annotation.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color).save(image)
        annotation.write_text(label, encoding="utf-8")
        return image, annotation

    def yaml(self, **splits):
        import yaml
        p = self.root / "data.yaml"
        p.write_text(yaml.safe_dump({"path": str(self.root), "names": list(NAMES), "nc": 5, **splits}), encoding="utf-8")
        return p

    def manifest(self, rows):
        p = self.root / "manifest.json"
        p.write_text(json.dumps(rows), encoding="utf-8")
        return p

    def row(self, image, label, **extra):
        return {"image": str(image), "label": str(label), "image_sha256": sha256(image),
                "label_sha256": sha256(label), "split": "train", "group_id": "scene-a",
                "dataset_id": "synthetic-only", "original_role": "train_candidate", "approved": True, **extra}
