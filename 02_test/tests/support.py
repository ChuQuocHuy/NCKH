from pathlib import Path
import functools
import json
import shutil
import sys
import tempfile
import threading
import unittest
from core import runtime
from core.runtime import HOME, CODE_RUNS_DIR, TEST_RUNS_DIR, USER_RUNS_DIR, NAMES, setup, sha256

_REAL_NEW_RUN = runtime.new_run
_TRACKER_LOCK = threading.Lock()
_ACTIVE_TRACKERS = []
_ALLOWED_RUN_ROOTS = tuple(p.resolve() for p in (CODE_RUNS_DIR, TEST_RUNS_DIR, USER_RUNS_DIR))


@functools.wraps(_REAL_NEW_RUN)
def _tracked_new_run(kind):
    run_path = _REAL_NEW_RUN(kind)
    with _TRACKER_LOCK:
        if _ACTIVE_TRACKERS:
            _ACTIVE_TRACKERS[-1].append(Path(run_path).resolve())
    return run_path


def _install_new_run_tracker():
    runtime.new_run = _tracked_new_run
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        try:
            mod_dict = vars(mod)
        except TypeError:
            continue
        if mod_dict.get('new_run') is _REAL_NEW_RUN:
            setattr(mod, 'new_run', _tracked_new_run)


def _is_safe_tracked_run(path):
    resolved = Path(path).resolve()
    return any(resolved != root and resolved.is_relative_to(root) for root in _ALLOWED_RUN_ROOTS)


def _remove_tracked_path(path):
    resolved = Path(path).resolve()
    if not _is_safe_tracked_run(resolved) or not resolved.exists():
        return
    if resolved.is_dir():
        shutil.rmtree(resolved, ignore_errors=True)
    else:
        resolved.unlink(missing_ok=True)


class FixtureCase(unittest.TestCase):
    def setUp(self):
        setup()
        for run_dir in (CODE_RUNS_DIR, TEST_RUNS_DIR, USER_RUNS_DIR):
            run_dir.mkdir(parents=True, exist_ok=True)
        self._tracked_runs = []
        _install_new_run_tracker()
        with _TRACKER_LOCK:
            _ACTIVE_TRACKERS.append(self._tracked_runs)

        def _cleanup_tracked(tracked=self._tracked_runs):
            with _TRACKER_LOCK:
                if tracked in _ACTIVE_TRACKERS:
                    _ACTIVE_TRACKERS.remove(tracked)
            for run_path in reversed(list(dict.fromkeys(tracked))):
                _remove_tracked_path(run_path)

        self.addCleanup(_cleanup_tracked)
        self.temp = tempfile.TemporaryDirectory(prefix="camera_ai_test_", dir=HOME / ".runtime/temp")
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def track_run_path(self, path):
        resolved = Path(path).resolve()
        if not _is_safe_tracked_run(resolved):
            raise ValueError(f'Refusing to track path outside managed outputs/: {resolved}')
        self._tracked_runs.append(resolved)
        return resolved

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
