"""Strictly read-only dry-run planner for DELTA-01..06 dataset remediation and DELTA-04 rebox queue.

NEVER modifies 04_datasets/, NEVER guesses bbox coordinates, and NEVER fabricates approved=True.
Importing this module performs no filesystem writes, config mutations, or heavy imports.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re

from core.dataset import _BKTree, descriptor, parse_label
from core.runtime import (
    CLEAN_DATASETS_DIR, DATASET_DIR, NAMES, inside_home, is_nonempty_str,
    new_run, on_e, read_json, require_number, run_cli, sha256, write_json,
)

DEFAULT_MANIFEST = CLEAN_DATASETS_DIR / 'user_confirmed_1820_20261126_070836_UTC' / 'manifest.json'
KUSHAL_SOURCE_ID = 'cheating_exam_hall_kushal_v7'
CCTV_SOURCE_ID = 'intake_cctv_v7'
MALPRAC_SOURCE_ID = 'class_room_malpractice_v2'
APV5_SOURCE_ID = 'intake_ai_proctor_v5'
VERIFIED_PN_STATUS = 'two_person_paper_transfer_visually_verified'
SWAP_LR_VIDEOS = frozenset({'1_mp4', '2_mp4'})
APV5_DHASH_RADIUS = 8

_IDX_PREFIX_RE = re.compile(r'^\d+_')
_VIDEO_RE = re.compile(r'^([A-Za-z0-9]+_mp4)(?:[-_.]|$)', re.IGNORECASE)
_FRAME_NUM_RE = re.compile(r'_mp4-(\d+)', re.IGNORECASE)


def _malprac_video_id(row):
    if row.get('source_id') != MALPRAC_SOURCE_ID:
        return None
    for key in ('source_image', 'original_source_image', 'image'):
        val = row.get(key)
        if is_nonempty_str(val):
            raw_name = Path(val).name
            match = _VIDEO_RE.match(raw_name) or _VIDEO_RE.match(_IDX_PREFIX_RE.sub('', raw_name))
            if match:
                return match.group(1).lower()
    return None


def _malprac_frame_sort_key(entry):
    row = entry['row']
    name = Path(row.get('source_image') or row.get('image') or '').name
    match = _FRAME_NUM_RE.search(name)
    frame_no = int(match.group(1)) if match else -1
    return (frame_no, name.casefold(), str(row.get('image_sha256') or ''), str(row.get('image') or ''))


def _uniform_sample_indices(total, cap):
    if total <= cap:
        return list(range(total))
    if cap == 1:
        return [0]
    return [int(round(i * (total - 1) / (cap - 1))) for i in range(cap)]


def _find_apv5_val_dhash_pairs(train_entries, val_rows, radius=APV5_DHASH_RADIUS):
    """Detect advisory dHash pairs between intake_ai_proctor_v5 train images and val split."""
    apv5_entries = [e for e in train_entries if e['row'].get('source_id') == APV5_SOURCE_ID]
    if not apv5_entries or not val_rows:
        return set(), []
    val_tree, val_refs = _BKTree(), []
    for vrow in val_rows:
        _, hashes = descriptor(on_e(vrow['image']))
        val_tree.add(hashes[0], len(val_refs))
        val_refs.append(vrow)
    matched_train_indices, advisory_pairs = set(), []
    for entry in apv5_entries:
        timg = on_e(entry['row']['image'])
        _, hashes = descriptor(timg)
        best_by_val = {}
        for view in hashes:
            for val_idx, dist in val_tree.search(view, radius):
                best_by_val[val_idx] = min(dist, best_by_val.get(val_idx, 99))
        if best_by_val:
            matched_train_indices.add(entry['orig_index'])
            for val_idx, dist in sorted(best_by_val.items()):
                vrow = val_refs[val_idx]
                advisory_pairs.append({
                    'train_image': str(timg), 'train_image_sha256': entry['row'].get('image_sha256'),
                    'val_image': str(on_e(vrow['image'])), 'val_image_sha256': vrow.get('image_sha256'),
                    'hamming_distance': dist,
                })
    return matched_train_indices, advisory_pairs


def _resolve_report_output(output_path):
    if output_path is None:
        return new_run('delta_plan') / 'DELTA_REMEDIATION_PLAN.json'
    target = inside_home(output_path)
    if target.is_relative_to(DATASET_DIR):
        raise ValueError('Dry-run delta plan output must never be written under 04_datasets/')
    if target.exists() and target.is_dir():
        target = inside_home(target / 'DELTA_REMEDIATION_PLAN.json')
    if target.exists():
        raise FileExistsError(f'Delta remediation report already exists: {target}')
    return target


def _load_delta_manifest_entries(manifest_file):
    rows = read_json(manifest_file)
    if not isinstance(rows, list) or not rows:
        raise ValueError(f'Manifest must be a non-empty JSON list: {manifest_file}')
    train_entries, val_rows, other_split_rows = [], [], []
    before_boxes, before_cp_by_source = Counter(), Counter()
    for orig_idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f'Invalid manifest row at index {orig_idx}')
        split = row.get('split')
        if split == 'val':
            val_rows.append(row)
        elif split != 'train':
            other_split_rows.append(row)
        else:
            class_ids = [b[0] for b in parse_label(on_e(row['label']))]
            before_boxes.update(NAMES[cid] for cid in class_ids)
            before_cp_by_source[row.get('source_id', 'unknown')] += sum(1 for cid in class_ids if cid == 1)
            train_entries.append({'orig_index': orig_idx, 'row': row, 'class_ids': class_ids})
    if not train_entries:
        raise ValueError(f'No train records found in manifest: {manifest_file}')
    return train_entries, val_rows, other_split_rows, before_boxes, before_cp_by_source


def _drop_entries_by_predicate(active, predicate):
    kept, dropped_images, dropped_boxes = [], 0, Counter()
    for entry in active:
        if predicate(entry):
            dropped_images += 1
            dropped_boxes.update(NAMES[cid] for cid in entry['class_ids'])
        else:
            kept.append(entry)
    return kept, dropped_images, dropped_boxes


def _apply_delta02_swap_lr(active, enabled):
    swapped_images = l2r = r2l = 0
    video_counts = Counter()
    if enabled:
        for entry in active:
            vid = _malprac_video_id(entry['row'])
            if vid not in SWAP_LR_VIDEOS:
                continue
            swapped_images += 1
            video_counts[vid] += 1
            new_ids = []
            for cid in entry['class_ids']:
                if cid == 2:
                    new_ids.append(4)
                    l2r += 1
                elif cid == 4:
                    new_ids.append(2)
                    r2l += 1
                else:
                    new_ids.append(cid)
            entry['class_ids'] = new_ids
    return {
        'enabled': bool(enabled), 'target_videos': sorted(SWAP_LR_VIDEOS), 'swapped_images': swapped_images,
        'swapped_left_to_right_boxes': l2r, 'swapped_right_to_left_boxes': r2l,
        'video_counts': dict(sorted(video_counts.items())),
    }


def _apply_delta03_box_filter(active, enabled, keep_empty_after_drop):
    affected = removed_pn = preserved_imgs = preserved_boxes = empty_after = dropped_empty = kept_empty = 0
    preserved_by_class = Counter()
    next_active = active
    if enabled:
        next_active = []
        for entry in active:
            row = entry['row']
            is_unverified = row.get('source_id') == MALPRAC_SOURCE_ID and row.get('passing_notes_status') != VERIFIED_PN_STATUS
            if is_unverified and any(cid == 3 for cid in entry['class_ids']):
                affected += 1
                removed_pn += sum(1 for cid in entry['class_ids'] if cid == 3)
                remaining = [cid for cid in entry['class_ids'] if cid != 3]
                entry['class_ids'] = remaining
                if remaining:
                    preserved_imgs += 1
                    preserved_boxes += len(remaining)
                    preserved_by_class.update(NAMES[cid] for cid in remaining)
                    next_active.append(entry)
                else:
                    empty_after += 1
                    if keep_empty_after_drop:
                        kept_empty += 1
                        next_active.append(entry)
                    else:
                        dropped_empty += 1
            else:
                next_active.append(entry)
    warning = (
        f'DELTA-03 warning: {kept_empty} now-empty images were retained via --keep-empty-after-drop; '
        'explicit human background confirmation is required before approval.'
    ) if enabled and keep_empty_after_drop and kept_empty > 0 else None
    stats = {
        'enabled': bool(enabled), 'box_level_only': True, 'keep_empty_after_drop': bool(keep_empty_after_drop),
        'affected_images': affected, 'removed_passing_notes_boxes': removed_pn,
        'multi_label_images_preserved': preserved_imgs, 'preserved_other_class_boxes': preserved_boxes,
        'preserved_other_class_boxes_by_class': {name: preserved_by_class[name] for name in NAMES if name != 'passingNotes'},
        'empty_after_drop_images': empty_after, 'dropped_empty_images': dropped_empty, 'kept_empty_images': kept_empty,
    }
    return next_active, stats, warning


def _apply_malprac_per_video_cap(active, cap_per_video):
    if cap_per_video is None:
        return active, {
            'enabled': False, 'cap': None, 'selection_policy': 'deterministic_uniform_frame_indices',
            'dropped_images': 0, 'before_by_video': {}, 'after_by_video': {},
        }
    by_video, kept_indices = defaultdict(list), set()
    before_by_video, after_by_video, dropped = Counter(), Counter(), 0
    for entry in active:
        vid = _malprac_video_id(entry['row'])
        if vid is not None:
            by_video[vid].append(entry)
            before_by_video[vid] += 1
        else:
            kept_indices.add(entry['orig_index'])
    for vid, group in sorted(by_video.items()):
        ordered = sorted(group, key=_malprac_frame_sort_key)
        chosen = _uniform_sample_indices(len(ordered), cap_per_video)
        after_by_video[vid] = len(chosen)
        dropped += len(ordered) - len(chosen)
        kept_indices.update(ordered[pos]['orig_index'] for pos in chosen)
    next_active = [entry for entry in active if entry['orig_index'] in kept_indices]
    return next_active, {
        'enabled': True, 'cap': cap_per_video, 'selection_policy': 'deterministic_uniform_frame_indices',
        'dropped_images': dropped, 'before_by_video': dict(sorted(before_by_video.items())),
        'after_by_video': dict(sorted(after_by_video.items())),
    }


def _build_rebox_queue(active):
    queue = []
    for entry in active:
        row = entry['row']
        if row.get('rebox_required') is True:
            queue.append({
                'image': row.get('image'), 'image_sha256': row.get('image_sha256'),
                'label': row.get('label'), 'source_id': row.get('source_id'), 'split': row.get('split'),
                'stage3_record_id': row.get('stage3_record_id'),
                'review_blockers': list(row.get('review_blockers') or []),
                'after_boxes_by_class': dict(Counter(NAMES[cid] for cid in entry['class_ids'])),
            })
    return queue


def _build_delta_report(
    manifest_file, manifest_sha, report_path, flags, train_entries, val_rows,
    other_split_rows, before_boxes, active, after_boxes, missing_classes, deltas, rebox_queue, warnings_list,
):
    d3 = deltas['DELTA-03_drop_unverified_malprac_pn']
    return {
        'schema_version': 1, 'mode': 'dry_run', 'read_only': True, 'datasets_modified': False,
        'approved_fabricated': False, 'rebox_coordinates_guessed': False,
        'manifest_path': str(manifest_file), 'manifest_sha256': manifest_sha,
        'report_path': str(report_path), 'flags': flags,
        'before': {
            'train_images': len(train_entries), 'val_images': len(val_rows),
            'other_split_images': len(other_split_rows), 'train_boxes_total': sum(before_boxes.values()),
            'train_boxes_by_class': {name: before_boxes[name] for name in NAMES},
            'train_images_by_source': dict(Counter(e['row'].get('source_id', 'unknown') for e in train_entries)),
        },
        'after': {
            'train_images': len(active), 'val_images': len(val_rows),
            'other_split_images': len(other_split_rows), 'train_boxes_total': sum(after_boxes.values()),
            'train_boxes_by_class': {name: after_boxes[name] for name in NAMES},
            'train_images_by_source': dict(Counter(e['row'].get('source_id', 'unknown') for e in active)),
            'missing_train_classes': missing_classes,
        },
        'deltas': deltas,
        'preserved_multi_label_image_count': d3['multi_label_images_preserved'],
        'preserved_multi_label_box_count': d3['preserved_other_class_boxes'],
        'warnings': warnings_list, 'rebox_queue': rebox_queue,
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }


def _apply_source_and_dhash_drops(active, val_rows, before_boxes, before_cp, *, drop_kushal, drop_cctv, drop_apv5_dhash):
    warnings_list = []
    active, kushal_imgs, kushal_boxes = (
        _drop_entries_by_predicate(active, lambda e: e['row'].get('source_id') == KUSHAL_SOURCE_ID)
        if drop_kushal else (active, 0, Counter())
    )
    active, cctv_imgs, cctv_boxes = (
        _drop_entries_by_predicate(active, lambda e: e['row'].get('source_id') == CCTV_SOURCE_ID)
        if drop_cctv else (active, 0, Counter())
    )
    total_cp = before_boxes['correctPosture']
    combined_cp = before_cp[KUSHAL_SOURCE_ID] + before_cp[CCTV_SOURCE_ID]
    cp_drop_pct = (combined_cp / total_cp * 100.0) if total_cp > 0 else 0.0
    if drop_kushal and drop_cctv:
        warnings_list.append(
            f'DELTA-01 + DELTA-05 warning: combining --drop-kushal and --drop-cctv removes '
            f'{combined_cp}/{total_cp} ({cp_drop_pct:.1f}%) of training correctPosture boxes; '
            'acquire and review replacement correctPosture samples before training.'
        )
    if drop_apv5_dhash:
        matched_idx, apv5_pairs = _find_apv5_val_dhash_pairs(active, val_rows, radius=APV5_DHASH_RADIUS)
        active, apv5_imgs, apv5_boxes = _drop_entries_by_predicate(active, lambda e: e['orig_index'] in matched_idx)
    else:
        apv5_imgs, apv5_boxes, apv5_pairs = 0, Counter(), []
    drop_deltas = {
        'DELTA-01_drop_kushal': {'enabled': bool(drop_kushal), 'dropped_images': kushal_imgs, 'dropped_boxes_by_class': {n: kushal_boxes[n] for n in NAMES}},
        'DELTA-05_drop_cctv': {'enabled': bool(drop_cctv), 'dropped_images': cctv_imgs, 'dropped_boxes_by_class': {n: cctv_boxes[n] for n in NAMES}, 'combined_kushal_cctv_correct_posture_drop_pct': round(cp_drop_pct, 1)},
        'DELTA-06_drop_apv5_dhash': {'enabled': bool(drop_apv5_dhash), 'dhash_radius': APV5_DHASH_RADIUS, 'dropped_images': apv5_imgs, 'dropped_boxes_by_class': {n: apv5_boxes[n] for n in NAMES}, 'advisory_pairs_count': len(apv5_pairs), 'advisory_pairs': apv5_pairs},
    }
    return active, drop_deltas, warnings_list


def plan_delta_remediation(
    manifest_path=DEFAULT_MANIFEST, *, drop_kushal=False, swap_lr=False,
    drop_unverified_malprac_pn=False, keep_empty_after_drop=False,
    cap_malprac_per_video=None, drop_cctv=False, drop_apv5_dhash=False, output_path=None,
):
    """Run strictly read-only DELTA-01..06 remediation dry-run and write a structured JSON report."""
    if cap_malprac_per_video is not None:
        require_number(cap_malprac_per_video, '--cap-malprac-per-video', min_val=1, integer=True,
                       message='--cap-malprac-per-video must be a positive integer')
    manifest_file = on_e(manifest_path)
    before_manifest_sha = sha256(manifest_file)
    explicit_out = _resolve_report_output(output_path) if output_path is not None else None
    train_entries, val_rows, other_rows, before_boxes, before_cp = _load_delta_manifest_entries(manifest_file)
    active, drop_deltas, warnings_list = _apply_source_and_dhash_drops(
        list(train_entries), val_rows, before_boxes, before_cp,
        drop_kushal=drop_kushal, drop_cctv=drop_cctv, drop_apv5_dhash=drop_apv5_dhash,
    )
    d2 = _apply_delta02_swap_lr(active, swap_lr)
    active, d3, d3_warn = _apply_delta03_box_filter(active, drop_unverified_malprac_pn, keep_empty_after_drop)
    if d3_warn:
        warnings_list.append(d3_warn)
    active, cap_info = _apply_malprac_per_video_cap(active, cap_malprac_per_video)
    after_boxes = Counter(NAMES[cid] for entry in active for cid in entry['class_ids'])
    missing_classes = [name for name in NAMES if after_boxes[name] == 0]
    if missing_classes:
        warnings_list.append(f'5-class coverage warning: training split has 0 boxes remaining for {", ".join(missing_classes)}.')
    rebox_queue = _build_rebox_queue(active)
    if rebox_queue:
        warnings_list.append(
            f'DELTA-04 rebox queue: {len(rebox_queue)} remaining training images are flagged rebox_required=True '
            'and require human upper-body reboxing (review gui / review import-yolo); zero coordinates guessed.'
        )
    if sha256(manifest_file) != before_manifest_sha:
        raise RuntimeError(f'Input manifest changed during read-only delta dry-run: {manifest_file}')
    report_path = explicit_out if explicit_out is not None else _resolve_report_output(None)
    flags = {
        'drop_kushal': bool(drop_kushal), 'swap_lr': bool(swap_lr),
        'drop_unverified_malprac_pn': bool(drop_unverified_malprac_pn),
        'keep_empty_after_drop': bool(keep_empty_after_drop), 'cap_malprac_per_video': cap_malprac_per_video,
        'drop_cctv': bool(drop_cctv), 'drop_apv5_dhash': bool(drop_apv5_dhash),
    }
    deltas = {
        'DELTA-01_drop_kushal': drop_deltas['DELTA-01_drop_kushal'],
        'DELTA-02_swap_lr': d2, 'DELTA-03_drop_unverified_malprac_pn': d3,
        'DELTA-04_rebox_queue_summary': {'remaining_rebox_required_images': len(rebox_queue), 'remaining_rebox_not_required_images': len(active) - len(rebox_queue), 'by_source': dict(Counter(item['source_id'] for item in rebox_queue))},
        'DELTA-05_drop_cctv': drop_deltas['DELTA-05_drop_cctv'],
        'DELTA-06_drop_apv5_dhash': drop_deltas['DELTA-06_drop_apv5_dhash'],
        'cap_malprac_per_video': cap_info,
    }
    report = _build_delta_report(
        manifest_file, before_manifest_sha, report_path, flags, train_entries, val_rows,
        other_rows, before_boxes, active, after_boxes, missing_classes, deltas, rebox_queue, warnings_list,
    )
    write_json(report_path, report)
    return report_path, report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default=str(DEFAULT_MANIFEST), help='Read-only dataset manifest JSON path on E: (default user_confirmed_1820)')
    parser.add_argument('--dry-run', action='store_true', default=True, help='Dry-run only (default and enforced; never modifies 04_datasets/)')
    parser.add_argument('--drop-kushal', action='store_true', help='DELTA-01: drop cheating_exam_hall_kushal_v7 train images')
    parser.add_argument('--swap-lr', action='store_true', help='DELTA-02: swap leftSideMove <-> rightSideMove on malprac 1_mp4 & 2_mp4')
    parser.add_argument('--drop-unverified-malprac-pn', action='store_true', help='DELTA-03: box-level removal of unverified class 3 passingNotes boxes on malpractice_v2 while preserving other-class boxes')
    parser.add_argument('--keep-empty-after-drop', action='store_true', help='With --drop-unverified-malprac-pn, retain images that become empty instead of dropping them')
    parser.add_argument('--cap-malprac-per-video', type=int, default=None, metavar='N', help='Deterministically cap class_room_malpractice_v2 train frames to N per video')
    parser.add_argument('--drop-cctv', action='store_true', help='DELTA-05: drop intake_cctv_v7 train images (warns with DELTA-01 on correctPosture drop)')
    parser.add_argument('--drop-apv5-dhash', action='store_true', help='DELTA-06: drop intake_ai_proctor_v5 advisory dHash pairs (radius <= 8 vs val)')
    parser.add_argument('--output', default=None, help='Optional JSON report output path inside managed write roots (default: new run under 01_code/outputs)')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    report_path, report = plan_delta_remediation(
        args.manifest, drop_kushal=args.drop_kushal, swap_lr=args.swap_lr,
        drop_unverified_malprac_pn=args.drop_unverified_malprac_pn,
        keep_empty_after_drop=args.keep_empty_after_drop,
        cap_malprac_per_video=args.cap_malprac_per_video,
        drop_cctv=args.drop_cctv, drop_apv5_dhash=args.drop_apv5_dhash, output_path=args.output,
    )
    print(f'Delta remediation dry-run report: {report_path}', flush=True)
    print(
        f'Train images: {report["before"]["train_images"]} -> {report["after"]["train_images"]}; '
        f'boxes: {report["before"]["train_boxes_total"]} -> {report["after"]["train_boxes_total"]}; '
        f'rebox_queue={len(report["rebox_queue"])}; datasets_modified=False',
        flush=True,
    )
    for warn in report['warnings']:
        print(f'WARNING: {warn}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
