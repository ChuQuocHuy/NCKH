"""Extract deduplicated review-intake still frames from a local E: video without modifying sources.

Importing this module performs no filesystem writes, config mutations, or heavy imports (cv2/PIL/torch).
"""
import argparse
from datetime import datetime, timezone
import io
import math

from core.dataset import _BKTree, _known_recording_id, descriptor
from core.runtime import (
    inside_home, is_nonempty_str, new_run, on_e, require_number, run_cli, sha256, write_json,
)

VIDEO_EXTS = frozenset({'.mp4', '.avi', '.mov', '.mkv', '.webm'})
VALID_ROLES = ('train_candidate', 'test')


def _require_known_recording_id(value, field_name):
    if not _known_recording_id(value):
        raise ValueError(
            f'Valid known recording metadata required for {field_name}; '
            f'rejected empty or unknown placeholder: {value!r}'
        )
    return value.strip()


def _validate_output_dir(output_dir):
    if output_dir is None:
        return None
    target = inside_home(output_dir)
    if target.exists():
        if not target.is_dir():
            raise ValueError(f'Output path exists and is not a directory: {target}')
        if any(target.iterdir()):
            raise FileExistsError(f'Output directory already exists and is not empty: {target}')
    return target


def _validate_extract_params(
    video, dataset_id, session_id, scene_id, group_id, role,
    every_seconds, dhash_threshold, max_frames, output_dir, source_id,
):
    video_path = on_e(video)
    if not video_path.is_file() or video_path.suffix.lower() not in VIDEO_EXTS:
        raise ValueError(f'Input --video must be an existing local E: video file ({", ".join(sorted(VIDEO_EXTS))})')
    if not is_nonempty_str(dataset_id):
        raise ValueError('--dataset-id must be a non-empty string')
    dataset_id = dataset_id.strip()
    session_id = _require_known_recording_id(session_id, '--session-id')
    scene_id = _require_known_recording_id(scene_id, '--scene-id')
    group_id = _require_known_recording_id(group_id, '--group-id')
    if role not in VALID_ROLES:
        raise ValueError(f'--role must be one of {VALID_ROLES}; got {role!r}')
    every_seconds = float(require_number(
        every_seconds, '--every-seconds', min_val=0.0, min_inclusive=False,
        message='--every-seconds must be a finite float > 0',
    ))
    require_number(
        dhash_threshold, '--dhash-threshold', min_val=0, max_val=16, integer=True,
        message='--dhash-threshold must be an integer in [0, 16]',
    )
    if max_frames is not None:
        require_number(max_frames, '--max-frames', min_val=1, integer=True, message='--max-frames must be a positive integer')
    resolved_out = _validate_output_dir(output_dir)
    source_video_sha256 = sha256(video_path)
    if source_id is not None:
        resolved_source_id = _require_known_recording_id(source_id, '--source-id')
    else:
        stem = video_path.stem.strip()
        resolved_source_id = stem if _known_recording_id(stem) else f'video_{source_video_sha256[:12]}'
    return {
        'video_path': video_path, 'source_video_sha256': source_video_sha256,
        'dataset_id': dataset_id, 'source_id': resolved_source_id,
        'session_id': session_id, 'scene_id': scene_id, 'group_id': group_id,
        'role': role, 'split': 'train' if role == 'train_candidate' else 'test',
        'every_seconds': every_seconds, 'dhash_threshold': dhash_threshold,
        'max_frames': max_frames, 'resolved_out': resolved_out,
    }


def _read_next_sampled_frame(cv2, cap, fps, frame_index, next_slot, every_seconds):
    frames_read = 0
    while True:
        if fps is not None:
            ts = frame_index / fps
            if (ts + 1e-9) < (next_slot * every_seconds):
                if not cap.grab():
                    return None, frame_index, None, frames_read
                frames_read += 1
                frame_index += 1
                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                return None, frame_index, None, frames_read
            return frame, frame_index, ts, frames_read + 1
        ok, frame = cap.read()
        if not ok or frame is None:
            return None, frame_index, None, frames_read
        pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        ts = (pos_msec / 1000.0) if (math.isfinite(pos_msec) and pos_msec >= 0.0 and (pos_msec > 0.0 or frame_index == 0)) else float(frame_index)
        frames_read += 1
        if (ts + 1e-9) < (next_slot * every_seconds):
            frame_index += 1
            continue
        return frame, frame_index, ts, frames_read


def _decode_and_write_frames(cv2, cap, params):
    raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0.0 else None
    out_dir, images_dir, records, tree = None, None, [], _BKTree()
    total_frames_read = sampled_frames = deduplicated_frames = frame_index = next_slot = 0
    every_seconds, max_frames = params['every_seconds'], params['max_frames']
    while max_frames is None or len(records) < max_frames:
        frame, frame_index, ts, read_delta = _read_next_sampled_frame(cv2, cap, fps, frame_index, next_slot, every_seconds)
        total_frames_read += read_delta
        if frame is None:
            break
        next_slot = int(math.floor((ts + 1e-9) / every_seconds)) + 1
        sampled_frames += 1
        encoded, buf = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not encoded:
            raise RuntimeError(f'Failed to encode video frame {frame_index} to JPEG')
        jpg_bytes = buf.tobytes()
        # Compare unmirrored canonical LANCZOS dHash only so leftSideMove / rightSideMove stay distinct.
        size, hashes = descriptor(io.BytesIO(jpg_bytes))
        dhash_val = hashes[0]
        if tree.search(dhash_val, params['dhash_threshold']):
            deduplicated_frames += 1
            frame_index += 1
            continue
        if out_dir is None:
            if params['resolved_out'] is None:
                out_dir = new_run('extract_frames')
            else:
                params['resolved_out'].mkdir(parents=True, exist_ok=True)
                out_dir = params['resolved_out']
            images_dir = inside_home(out_dir / 'images')
            images_dir.mkdir(parents=False, exist_ok=False)
        idx = len(records) + 1
        image_out = inside_home(images_dir / f'{idx:06d}.jpg')
        with image_out.open('xb') as stream:
            stream.write(jpg_bytes)
        tree.add(dhash_val, idx)
        records.append({
            'image': str(image_out), 'image_sha256': sha256(image_out),
            'dataset_id': params['dataset_id'], 'source_id': params['source_id'],
            'source_video': str(params['video_path']), 'source_video_sha256': params['source_video_sha256'],
            'frame_index': frame_index, 'timestamp_seconds': round(float(ts), 6),
            'session_id': params['session_id'], 'scene_id': params['scene_id'], 'group_id': params['group_id'],
            'split': params['split'], 'original_role': params['role'],
            'approved': False, 'training_accepted': False, 'annotation_origin': 'unlabeled_video_extract',
            'width': size[0], 'height': size[1], 'dhash': f'{dhash_val:016x}',
        })
        frame_index += 1
    return out_dir, images_dir, records, {
        'fps': fps, 'total_video_frames_read': total_frames_read,
        'sampled_frames': sampled_frames, 'deduplicated_frames': deduplicated_frames,
    }


def extract_frames(
    video, *, dataset_id, session_id, scene_id, group_id, role,
    every_seconds=1.0, dhash_threshold=4, max_frames=None, output_dir=None, source_id=None,
):
    """Sample clean JPEG frames from a local E: video with canonical LANCZOS dHash deduplication."""
    params = _validate_extract_params(
        video, dataset_id, session_id, scene_id, group_id, role,
        every_seconds, dhash_threshold, max_frames, output_dir, source_id,
    )
    import cv2
    cap = cv2.VideoCapture(str(params['video_path']))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f'Unable to open video file: {params["video_path"]}')
    try:
        out_dir, images_dir, records, stats = _decode_and_write_frames(cv2, cap, params)
    finally:
        cap.release()
    if sha256(params['video_path']) != params['source_video_sha256']:
        raise RuntimeError(f'Source video changed during frame extraction: {params["video_path"]}')
    if not records or out_dir is None:
        raise ValueError('No video frames could be decoded from source video')
    manifest_path = out_dir / 'intake_manifest.json'
    write_json(manifest_path, records)
    summary_path = out_dir / 'EXTRACTION_SUMMARY.json'
    summary = {
        'schema_version': 1, 'completed': True,
        'source_video': str(params['video_path']), 'source_video_sha256': params['source_video_sha256'],
        'source_video_modified': False, 'output_dir': str(out_dir), 'images_dir': str(images_dir),
        'intake_manifest': str(manifest_path), 'intake_manifest_sha256': sha256(manifest_path),
        'summary_path': str(summary_path), 'dataset_id': params['dataset_id'],
        'source_id': params['source_id'], 'session_id': params['session_id'],
        'scene_id': params['scene_id'], 'group_id': params['group_id'],
        'split': params['split'], 'original_role': params['role'],
        'every_seconds': params['every_seconds'], 'dhash_threshold': params['dhash_threshold'],
        'max_frames': params['max_frames'], **stats, 'kept_frames': len(records),
        'approved': False, 'training_accepted': False, 'annotation_origin': 'unlabeled_video_extract',
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    write_json(summary_path, summary)
    return out_dir, summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, help='Local E: video path (.mp4/.avi/.mov/.mkv/.webm); verified read-only')
    parser.add_argument('--dataset-id', required=True, help='Non-empty dataset identifier shared across all extracted frames')
    parser.add_argument('--session-id', required=True, help='Known recording session ID (empty/unknown placeholders rejected)')
    parser.add_argument('--scene-id', required=True, help='Known recording scene/camera ID (empty/unknown placeholders rejected)')
    parser.add_argument('--group-id', required=True, help='Known scene-group ID for split isolation (empty/unknown placeholders rejected)')
    parser.add_argument('--role', required=True, choices=list(VALID_ROLES), help='Provenance role: train_candidate (split=train) or test (split=test)')
    parser.add_argument('--every-seconds', type=float, default=1.0, help='Sampling interval in seconds (finite float > 0; default 1.0)')
    parser.add_argument('--dhash-threshold', type=int, default=4, help='Canonical LANCZOS dHash Hamming threshold in [0, 16] for static-frame deduplication (default 4)')
    parser.add_argument('--max-frames', type=int, default=None, help='Optional maximum number of kept frames (positive integer)')
    parser.add_argument('--output-dir', default=None, help='Optional output directory inside managed write roots (defaults to new run under 01_code/outputs)')
    parser.add_argument('--source-id', default=None, help='Optional explicit source_id override (defaults to video filename stem)')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    out_dir, summary = extract_frames(
        args.video, dataset_id=args.dataset_id, session_id=args.session_id,
        scene_id=args.scene_id, group_id=args.group_id, role=args.role,
        every_seconds=args.every_seconds, dhash_threshold=args.dhash_threshold,
        max_frames=args.max_frames, output_dir=args.output_dir, source_id=args.source_id,
    )
    print(f'Output: {out_dir}', flush=True)
    print(f'Intake manifest: {summary["intake_manifest"]}', flush=True)
    print(
        f'Frames kept: {summary["kept_frames"]} '
        f'(sampled={summary["sampled_frames"]}, deduplicated={summary["deduplicated_frames"]}); '
        'approved=False; training_accepted=False',
        flush=True,
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
