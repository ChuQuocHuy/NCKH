"""Comprehensive WP-07 unit tests for extract_frames CLI, cleaner-to-review bridge, and IMPORT_SAFE."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import patch

from tests.support import FixtureCase
from core.dataset import preparation_plan
from core.review import create_session, export_manifest, save_decision
from core.runtime import (
    CLEAN_DATASETS_DIR,
    CODE_DIR,
    CODE_RUNS_DIR,
    NAMES,
    WORKSPACE_ROOT,
    read_json,
    sha256,
)
from scripts import clean_dataset as cleaner
from scripts import extract_frames as extractor


def _make_distinct_bgr_frames(width=128, height=96):
    """Build three visually distinct synthetic BGR frames with large canonical LANCZOS dHash separation."""
    import numpy as np

    # Scene A: strong horizontal bright-to-dark gradient with top-left white block
    xs = np.linspace(240, 15, width, dtype=np.uint8)
    frame_a = np.zeros((height, width, 3), dtype=np.uint8)
    frame_a[:, :, 0] = xs
    frame_a[:, :, 1] = xs
    frame_a[:, :, 2] = xs
    frame_a[: height // 2, : width // 2] = (250, 250, 250)

    # Scene B: inverted horizontal dark-to-bright gradient with bottom-right white block
    xs_rev = np.linspace(15, 240, width, dtype=np.uint8)
    frame_b = np.zeros((height, width, 3), dtype=np.uint8)
    frame_b[:, :, 0] = xs_rev
    frame_b[:, :, 1] = xs_rev
    frame_b[:, :, 2] = xs_rev
    frame_b[height // 2 :, width // 2 :] = (250, 250, 250)

    # Scene C: bold alternating 4x4 checkerboard pattern
    frame_c = np.zeros((height, width, 3), dtype=np.uint8)
    cell_h = height // 4
    cell_w = width // 4
    for r in range(4):
        for c in range(4):
            val = 245 if (r + c) % 2 == 0 else 10
            frame_c[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = (val, val, val)

    return frame_a, frame_b, frame_c


def _write_synthetic_video(path, frames, fps=10.0):
    import cv2

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), float(fps), (width, height))
    try:
        if not writer.isOpened():
            raise RuntimeError(f'Failed to open OpenCV VideoWriter for {path}')
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()
    return path


class ExtractFramesTests(FixtureCase):
    def _build_demo_video(self, name='classroom_clip.avi'):
        frame_a, frame_b, frame_c = _make_distinct_bgr_frames()
        # 10 FPS, 40 frames (4.0s):
        # 0.0s..0.9s: Scene A, 1.0s..1.9s: Scene A (static duplicate), 2.0s..2.9s: Scene B, 3.0s..3.9s: Scene C
        seq = ([frame_a] * 10) + ([frame_a] * 10) + ([frame_b] * 10) + ([frame_c] * 10)
        return _write_synthetic_video(self.root / name, seq, fps=10.0)

    def test_extract_frames_deduplicates_static_preserves_distinct_and_feeds_review_session(self):
        video = self._build_demo_video()
        before_sha = sha256(video)

        out_dir, summary = extractor.extract_frames(
            video,
            dataset_id='ds-video-wp07',
            session_id='sess-room-101',
            scene_id='cam-front-01',
            group_id='grp-exam-a',
            role='train_candidate',
            every_seconds=1.0,
            dhash_threshold=4,
        )

        # Source video strictly read-only
        self.assertEqual(sha256(video), before_sha)
        self.assertTrue(out_dir.is_relative_to(CODE_RUNS_DIR))
        self.assertTrue(out_dir.name.startswith('extract_frames_'))

        # Static duplicate at 1.0s deduplicated; 3 distinct scenes kept
        self.assertEqual(summary['sampled_frames'], 4)
        self.assertEqual(summary['deduplicated_frames'], 1)
        self.assertEqual(summary['kept_frames'], 3)
        self.assertFalse(summary['approved'])
        self.assertFalse(summary['training_accepted'])
        self.assertFalse(summary['source_video_modified'])
        self.assertEqual(summary['split'], 'train')
        self.assertEqual(summary['original_role'], 'train_candidate')

        summary_file = out_dir / 'EXTRACTION_SUMMARY.json'
        manifest_file = out_dir / 'intake_manifest.json'
        self.assertTrue(summary_file.is_file())
        self.assertTrue(manifest_file.is_file())
        self.assertEqual(read_json(summary_file)['intake_manifest_sha256'], sha256(manifest_file))

        rows = read_json(manifest_file)
        self.assertEqual(len(rows), 3)
        expected_frame_indices = [0, 20, 30]
        expected_timestamps = [0.0, 2.0, 3.0]
        for idx, row in enumerate(rows, 1):
            img_path = out_dir / 'images' / f'{idx:06d}.jpg'
            self.assertTrue(img_path.is_file())
            self.assertEqual(Path(row['image']).resolve(), img_path.resolve())
            self.assertEqual(row['image_sha256'], sha256(img_path))
            self.assertEqual(row['dataset_id'], 'ds-video-wp07')
            self.assertEqual(row['source_id'], 'classroom_clip')
            self.assertEqual(Path(row['source_video']).resolve(), video.resolve())
            self.assertEqual(row['source_video_sha256'], before_sha)
            self.assertEqual(row['frame_index'], expected_frame_indices[idx - 1])
            self.assertAlmostEqual(row['timestamp_seconds'], expected_timestamps[idx - 1], places=4)
            self.assertEqual(row['session_id'], 'sess-room-101')
            self.assertEqual(row['scene_id'], 'cam-front-01')
            self.assertEqual(row['group_id'], 'grp-exam-a')
            self.assertEqual(row['split'], 'train')
            self.assertEqual(row['original_role'], 'train_candidate')
            self.assertIs(row['approved'], False)
            self.assertIs(row['training_accepted'], False)
            self.assertEqual(row['annotation_origin'], 'unlabeled_video_extract')

        # Direct handoff into core.review.create_session()
        session = create_session(manifest_file)
        session_data = read_json(session / 'session.json')
        self.assertEqual(len(session_data['records']), 3)
        for rec in session_data['records']:
            self.assertIs(rec['approved'], False)
            self.assertIs(rec['training_accepted'], False)
            self.assertEqual(rec['review_status'], 'pending')
            self.assertEqual(rec['objects'], [])
            self.assertEqual(rec['session_id'], 'sess-room-101')
            self.assertEqual(rec['scene_id'], 'cam-front-01')
            self.assertEqual(rec['group_id'], 'grp-exam-a')

        # Verify provenance is already complete for downstream human review + preparation_plan
        for rec in session_data['records']:
            save_decision(
                session,
                rec['item_id'],
                [{'object_id': 'b0001', 'class_id': 1, 'xyxy_px': [10, 10, 60, 60], 'action': 'keep'}],
                status='approved',
                reviewer='wp07-synthetic-reviewer',
                all_people_checked=True,
                people_count=1,
            )
        exported = export_manifest(session)
        plan = preparation_plan(exported)
        self.assertTrue(plan['review_ledger_verified'])
        self.assertEqual(len(plan['records']), 3)

    def test_extract_frames_test_role_max_frames_and_output_dir_guards(self):
        video = self._build_demo_video('holdout_clip.avi')
        custom_out = self.root / 'custom_extract'

        out_dir, summary = extractor.extract_frames(
            video,
            dataset_id='ds-holdout-01',
            session_id='sess-holdout',
            scene_id='cam-side-02',
            group_id='grp-holdout-b',
            role='test',
            every_seconds=1.0,
            dhash_threshold=4,
            max_frames=2,
            output_dir=custom_out,
        )
        self.assertEqual(out_dir.resolve(), custom_out.resolve())
        self.assertEqual(summary['kept_frames'], 2)
        self.assertEqual(summary['split'], 'test')
        self.assertEqual(summary['original_role'], 'test')

        rows = read_json(out_dir / 'intake_manifest.json')
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r['split'] == 'test' and r['original_role'] == 'test' for r in rows))

        # Refuses to overwrite existing non-empty output directory
        with self.assertRaises(FileExistsError):
            extractor.extract_frames(
                video,
                dataset_id='ds-holdout-01',
                session_id='sess-holdout',
                scene_id='cam-side-02',
                group_id='grp-holdout-b',
                role='test',
                output_dir=custom_out,
            )

        # Refuses output directory outside managed write roots (e.g. under 04_datasets/clean)
        with self.assertRaises(ValueError):
            extractor.extract_frames(
                video,
                dataset_id='ds-holdout-01',
                session_id='sess-holdout',
                scene_id='cam-side-02',
                group_id='grp-holdout-b',
                role='test',
                output_dir=CLEAN_DATASETS_DIR / 'forbidden_extract_dir',
            )

    def test_extract_frames_preserves_horizontal_mirror_left_right_distinction(self):
        frame_a, _, _ = _make_distinct_bgr_frames()
        frame_mirror = frame_a[:, ::-1, :].copy()
        mirror_video = _write_synthetic_video(
            self.root / 'mirror_clip.avi',
            ([frame_a] * 10) + ([frame_mirror] * 10),
            fps=10.0,
        )
        _, summary = extractor.extract_frames(
            mirror_video,
            dataset_id='ds-mirror',
            session_id='sess-lr',
            scene_id='cam-lr',
            group_id='grp-lr',
            role='train_candidate',
            every_seconds=1.0,
            dhash_threshold=4,
        )
        self.assertEqual(summary['sampled_frames'], 2)
        self.assertEqual(summary['deduplicated_frames'], 0)
        self.assertEqual(summary['kept_frames'], 2)

    def test_extract_frames_rejects_unknown_recording_ids_and_invalid_parameters(self):
        video = self._build_demo_video('validate_args.avi')
        bad_ids = ('', '   ', 'unknown', 'UNKNOWN', 'chưa xác định', 'Chưa Xác Định', 'chua xac dinh', 'N/A', 'unverified')

        for field in ('session_id', 'scene_id', 'group_id'):
            flag = '--' + field.replace('_', '-')
            for bad in bad_ids:
                kwargs = {
                    'dataset_id': 'ds-1',
                    'session_id': 'sess-ok',
                    'scene_id': 'scene-ok',
                    'group_id': 'grp-ok',
                    'role': 'train_candidate',
                }
                kwargs[field] = bad
                with self.subTest(field=field, bad=bad), self.assertRaisesRegex(ValueError, flag):
                    extractor.extract_frames(video, **kwargs)

        # Invalid numeric/path/role arguments
        for bad_kwargs in (
            {'dataset_id': '   '},
            {'role': 'val'},
            {'every_seconds': 0.0},
            {'every_seconds': -1.0},
            {'every_seconds': float('nan')},
            {'every_seconds': float('inf')},
            {'every_seconds': True},
            {'dhash_threshold': -1},
            {'dhash_threshold': 17},
            {'dhash_threshold': True},
            {'max_frames': 0},
            {'max_frames': -3},
            {'max_frames': True},
        ):
            base = {
                'dataset_id': 'ds-1',
                'session_id': 'sess-ok',
                'scene_id': 'scene-ok',
                'group_id': 'grp-ok',
                'role': 'train_candidate',
                **bad_kwargs,
            }
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                extractor.extract_frames(video, **base)

        # Unsupported extension / missing video
        not_video = self.root / 'not_a_video.txt'
        not_video.write_text('hello', encoding='utf-8')
        with self.assertRaises(ValueError):
            extractor.extract_frames(
                not_video,
                dataset_id='ds-1',
                session_id='sess-ok',
                scene_id='scene-ok',
                group_id='grp-ok',
                role='train_candidate',
            )

    def test_extract_frames_cli_main_and_code_entrypoint_help(self):
        video = self._build_demo_video('cli_clip.avi')
        out_dir = self.root / 'cli_out'
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = extractor.main([
                '--video', str(video),
                '--dataset-id', 'ds-cli',
                '--session-id', 'sess-cli',
                '--scene-id', 'scene-cli',
                '--group-id', 'grp-cli',
                '--role', 'train_candidate',
                '--every-seconds', '1.0',
                '--dhash-threshold', '4',
                '--output-dir', str(out_dir),
            ])
        self.assertEqual(rc, 0)
        self.assertIn('Frames kept: 3', buf.getvalue())
        self.assertTrue((out_dir / 'intake_manifest.json').is_file())
        self.assertTrue((out_dir / 'EXTRACTION_SUMMARY.json').is_file())

        for cmd in (
            [sys.executable, '-B', str(CODE_DIR / 'main.py'), 'extract-frames', '--help'],
            [sys.executable, '-B', '-m', 'scripts.extract_frames', '--help'],
        ):
            with self.subTest(cmd=cmd):
                proc = subprocess.run(
                    cmd,
                    cwd=CODE_DIR if '-m' in cmd else WORKSPACE_ROOT,
                    capture_output=True,
                    text=True,
                    encoding='utf-8',
                    timeout=30,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                for flag in (
                    '--video',
                    '--dataset-id',
                    '--session-id',
                    '--scene-id',
                    '--group-id',
                    '--role',
                    '--every-seconds',
                    '--dhash-threshold',
                    '--max-frames',
                    '--output-dir',
                ):
                    self.assertIn(flag, proc.stdout)
                self.assertNotIn('Traceback', proc.stderr)


class CleanerToReviewBridgeTests(FixtureCase):
    def setUp(self):
        super().setUp()
        self.source = self.root / 'cleaner_input'
        self.source.mkdir()
        self.clean_root = self.root / 'cleaner_out_root'
        self.clean_root.mkdir()
        self._patch_clean = patch.object(cleaner, 'CLEAN_DATASETS_DIR', self.clean_root)
        self._patch_clean.start()
        self.addCleanup(self._patch_clean.stop)
        self._patch_hist = patch.object(cleaner, 'historical_references', return_value=[])
        self._patch_hist.start()
        self.addCleanup(self._patch_hist.stop)

    def _make_source_dataset(self):
        import yaml
        from PIL import Image

        (self.source / 'data.yaml').write_text(
            yaml.safe_dump({
                'names': list(NAMES),
                'nc': 5,
                'train': 'train/images',
                'val': 'valid/images',
            }),
            encoding='utf-8',
        )
        specs = [
            ('train', 'tr1', '0 .5 .5 .2 .2\n2 .2 .3 .15 .15\n', 101),
            ('train', 'tr2', '1 .5 .5 .25 .25\n', 202),
            ('valid', 'vl1', '4 .5 .5 .2 .2\n', 303),
        ]
        for split, stem, label_text, seed in specs:
            img = self.source / split / 'images' / f'{stem}.jpg'
            lbl = self.source / split / 'labels' / f'{stem}.txt'
            img.parent.mkdir(parents=True, exist_ok=True)
            lbl.parent.mkdir(parents=True, exist_ok=True)
            rng = random.Random(seed)
            pixels = bytes(rng.randrange(256) for _ in range(64 * 64 * 3))
            Image.frombytes('RGB', (64, 64), pixels).save(img, format='JPEG', quality=95)
            lbl.write_text(label_text, encoding='utf-8')

    def _snapshot_tree(self, root):
        return {
            str(p.relative_to(root).as_posix()): sha256(p)
            for p in sorted(root.rglob('*'))
            if p.is_file()
        }

    def test_cleaner_export_bridges_into_review_session_without_mutating_filtered_dir(self):
        self._make_source_dataset()
        filtered_dir, clean_result = cleaner.clean(
            self.source,
            output_parent=self.clean_root / 'incoming',
            execute=True,
        )
        self.assertEqual(clean_result['candidate_images'], 3)
        before_snapshot = self._snapshot_tree(filtered_dir)

        manifest_path, report = cleaner.export_review_intake_manifest(filtered_dir)

        # Output written under CODE_RUNS_DIR, NEVER inside filtered_dir
        self.assertTrue(manifest_path.is_file())
        self.assertTrue(manifest_path.is_relative_to(CODE_RUNS_DIR))
        self.assertFalse(manifest_path.is_relative_to(filtered_dir))
        self.assertEqual(self._snapshot_tree(filtered_dir), before_snapshot)
        self.assertFalse(report['source_modified'])
        self.assertEqual(report['exported_candidates'], 3)
        self.assertEqual(report['skipped_count'], 0)
        self.assertIs(report['approved'], False)
        self.assertIs(report['training_accepted'], False)
        self.assertTrue(Path(report['report_path']).is_file())

        rows = read_json(manifest_path)
        self.assertEqual(len(rows), 3)
        for row in rows:
            for key in ('image', 'label', 'image_sha256', 'label_sha256', 'dataset_id', 'source_id', 'split', 'original_role'):
                self.assertIn(key, row)
                self.assertTrue(isinstance(row[key], str) and row[key].strip())
            self.assertEqual(row['image_sha256'], sha256(row['image']))
            self.assertEqual(row['label_sha256'], sha256(row['label']))
            self.assertIs(row['approved'], False)
            self.assertIs(row['training_accepted'], False)
            self.assertEqual(row['annotation_origin'], 'imported_yolo_unreviewed')

        # Feeds directly into core.review.create_session() with 0 errors
        session = create_session(manifest_path)
        session_data = read_json(session / 'session.json')
        self.assertEqual(len(session_data['records']), 3)
        self.assertTrue(all(r['approved'] is False and r['training_accepted'] is False for r in session_data['records']))
        self.assertTrue(all(r['annotation_origin'] == 'imported_yolo_unreviewed' for r in session_data['records']))
        self.assertTrue(all(len(r['objects']) >= 1 and all(o['action'] == 'pending' for o in r['objects']) for r in session_data['records']))

    def test_bridge_reports_exif_and_missing_fields_and_strips_approved_without_mutating_sources(self):
        from PIL import Image

        self._make_source_dataset()
        filtered_dir, _ = cleaner.clean(
            self.source,
            output_parent=self.clean_root / 'incoming',
            execute=True,
        )

        # Prepare a synthetic filtered_dir copy with edge cases:
        # row 0: valid, but tampered with approved=True / training_accepted=True (must be reset to False)
        # row 1: non-normal EXIF orientation = 6 (must be skipped/reported without mutating image)
        # row 2: missing required field 'source_id' (must be skipped/reported)
        manifest_file = filtered_dir / 'manifest.json'
        rows = read_json(manifest_file)
        rows[0]['approved'] = True
        rows[0]['training_accepted'] = True

        exif_img = Path(rows[1]['image'])
        with Image.open(exif_img) as im:
            exif = im.getexif()
            exif[274] = 6
            im.save(exif_img, format='JPEG', exif=exif.tobytes())
        exif_sha = sha256(exif_img)
        rows[1]['image_sha256'] = exif_sha

        rows[2].pop('source_id', None)
        manifest_file.write_text(json.dumps(rows, indent=2), encoding='utf-8')
        before_snapshot = self._snapshot_tree(filtered_dir)

        out_manifest = self.root / 'bridge_explicit' / 'review_intake_manifest.json'
        manifest_path, report = cleaner.export_review_intake_manifest(filtered_dir, output_path=out_manifest)

        # Source directory and EXIF image strictly untouched
        self.assertEqual(self._snapshot_tree(filtered_dir), before_snapshot)
        self.assertEqual(sha256(exif_img), exif_sha)

        self.assertEqual(manifest_path.resolve(), out_manifest.resolve())
        self.assertEqual(report['exported_candidates'], 1)
        self.assertEqual(report['skipped_count'], 2)
        reasons = [item['reason'] for item in report['skipped']]
        self.assertTrue(any('non_normal_exif_orientation: 6' in r for r in reasons), reasons)
        self.assertTrue(any('missing_or_invalid_fields' in r and 'source_id' in r for r in reasons), reasons)

        exported_rows = read_json(manifest_path)
        self.assertEqual(len(exported_rows), 1)
        self.assertIs(exported_rows[0]['approved'], False)
        self.assertIs(exported_rows[0]['training_accepted'], False)

        # Still ingests directly into core.review.create_session() with 0 errors
        session = create_session(manifest_path)
        self.assertEqual(len(read_json(session / 'session.json')['records']), 1)

        # If all candidates fail validation (e.g. EXIF != 1 only), fail closed without writing empty manifest
        manifest_file.write_text(json.dumps([rows[1]], indent=2), encoding='utf-8')
        all_bad_out = self.root / 'bridge_all_bad.json'
        with self.assertRaisesRegex(ValueError, 'non_normal_exif_orientation: 6'):
            cleaner.export_review_intake_manifest(filtered_dir, output_path=all_bad_out)
        self.assertFalse(all_bad_out.exists())

    def test_bridge_rejects_audit_only_and_unsafe_output_targets(self):
        self._make_source_dataset()
        audit_dir, _ = cleaner.clean(
            self.source,
            output_parent=self.clean_root / 'incoming',
            execute=False,
        )
        with self.assertRaisesRegex(ValueError, 'audit_only'):
            cleaner.export_review_intake_manifest(audit_dir)

        exported_dir, _ = cleaner.clean(
            self.source,
            output_parent=self.clean_root / 'incoming',
            execute=True,
        )
        with self.assertRaisesRegex(ValueError, 'inside the filtered dataset directory'):
            cleaner.export_review_intake_manifest(exported_dir, output_path=exported_dir / 'review_intake.json')
        with self.assertRaises(ValueError):
            cleaner.export_review_intake_manifest(exported_dir, output_path=CLEAN_DATASETS_DIR / 'forbidden.json')

    def test_clean_cli_bridge_mode_and_code_main_help(self):
        self._make_source_dataset()
        filtered_dir, _ = cleaner.clean(
            self.source,
            output_parent=self.clean_root / 'incoming',
            execute=True,
        )
        out_file = self.root / 'cli_bridge_manifest.json'
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cleaner.main(['--export-review-manifest', str(filtered_dir), '--output', str(out_file)])
        self.assertEqual(rc, 0)
        self.assertIn('approved=False', buf.getvalue())
        self.assertTrue(out_file.is_file())
        session = create_session(out_file)
        self.assertEqual(len(read_json(session / 'session.json')['records']), 3)

        proc = subprocess.run(
            [sys.executable, '-B', str(CODE_DIR / 'main.py'), 'clean', '--help'],
            cwd=WORKSPACE_ROOT,
            capture_output=True,
            text=True,
            encoding='utf-8',
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn('--source', proc.stdout)
        self.assertIn('--export-review-manifest', proc.stdout)
        self.assertIn('--output', proc.stdout)
        self.assertNotIn('Traceback', proc.stderr)


class ImportSafetyTests(FixtureCase):
    def test_extract_frames_and_clean_dataset_are_import_safe(self):
        heavy_targets = ('torch', 'ultralytics', 'cv2', 'numpy', 'PIL', 'yaml')
        for mod_name in ('scripts.extract_frames', 'scripts.clean_dataset'):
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
