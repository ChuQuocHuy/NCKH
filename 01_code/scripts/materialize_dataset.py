"""Controlled, fail-closed dataset materializer from human-reviewed manifests into versioned 04_datasets/clean/.

Default mode is --dry-run (strictly read-only, zero writes).
--execute requires dataset_materialization_enabled=true in config/project.json and verifies the
materialized dataset with core.dataset.training_data_gate() before returning success.
Importing this module performs no filesystem writes, config mutations, or heavy imports.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil

from core.dataset import _BKTree, descriptor, parse_label, preparation_plan, training_data_gate
from core.runtime import CLEAN_DATASETS_DIR, NAMES, is_nonempty_str, load_config, on_e, run_cli, sha256

_SLUG_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')


def _resolve_slug(dataset_name, dataset_id):
    if dataset_name is not None:
        slug = dataset_name.strip() if isinstance(dataset_name, str) else ''
        if not _SLUG_RE.fullmatch(slug):
            raise ValueError(
                '--dataset-name must match ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ '
                f'(no path separators or dots); got {dataset_name!r}'
            )
        return slug
    sanitized = re.sub(r'[^A-Za-z0-9_-]+', '_', str(dataset_id or '').strip()).strip('_-')
    if not sanitized or not sanitized[0].isalnum():
        sanitized = 'dataset_' + sanitized if sanitized else ''
    sanitized = sanitized[:64]
    if not _SLUG_RE.fullmatch(sanitized):
        raise ValueError(f'Unable to derive a safe dataset slug from dataset_id={dataset_id!r}; pass --dataset-name')
    return sanitized


def _save_json_exclusive(path, value):
    p = on_e(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def _audit_materialization_records(records):
    split_images = Counter()
    boxes_by_split = {split: Counter() for split in ('train', 'val', 'test')}
    source_lineage_splits = defaultdict(set)
    tree, indexed, near_cross_split, total_bytes = _BKTree(), [], 0, 0
    for rec in records:
        split = rec['split']
        image, label = on_e(rec['image']), on_e(rec['label'])
        split_images[split] += 1
        total_bytes += image.stat().st_size + label.stat().st_size
        for lineage_key in ('sha256_source_image', 'source_image_sha256', 'original_source_sha256'):
            if is_nonempty_str(rec.get(lineage_key)):
                source_lineage_splits[('hash', rec[lineage_key])].add(split)
        for path_key in ('source_image', 'original_source_image'):
            if is_nonempty_str(rec.get(path_key)):
                source_lineage_splits[('path', str(Path(rec[path_key])).casefold())].add(split)
        boxes_by_split[split].update(NAMES[b[0]] for b in parse_label(label))
        _, hashes = descriptor(image)
        for view in hashes:
            for j, _dist in tree.search(view, 6):
                if indexed[j] != split:
                    near_cross_split += 1
        tree.add(hashes[0], len(indexed))
        indexed.append(split)
    if any(len(v) > 1 for v in source_lineage_splits.values()):
        raise ValueError('Source image provenance spans splits')
    if near_cross_split:
        raise ValueError(
            f'Unresolved cross-split near-duplicate dHash candidates ({near_cross_split}); '
            'resolve before materialization'
        )
    for required_split in ('train', 'val'):
        if split_images[required_split] == 0:
            raise ValueError(f'Materialization requires non-empty {required_split} split')
        missing = [name for name in NAMES if boxes_by_split[required_split][name] == 0]
        if missing:
            raise ValueError(f'Materialization requires all five classes in {required_split} split; missing: {", ".join(missing)}')
    return split_images, boxes_by_split, total_bytes


def _verify_materialization_plan(manifest_path, dataset_name=None):
    """Fail-closed validation shared by both --dry-run and --execute modes."""
    manifest_file = on_e(manifest_path)
    plan = preparation_plan(manifest_file)
    if plan.get('review_ledger_verified') is not True:
        raise ValueError(
            'Human review ledger verification required before materialization; '
            'unreviewed or declared-only manifests are rejected'
        )
    records = plan['records']
    slug = _resolve_slug(dataset_name, plan['dataset_id'])
    split_images, boxes_by_split, total_bytes = _audit_materialization_records(records)
    mat_enabled = load_config('project').get('dataset_materialization_enabled') is True
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')
    target_preview = on_e(CLEAN_DATASETS_DIR) / f'{slug}_{stamp}'
    active_splits = [s for s in ('train', 'val', 'test') if split_images[s] > 0]
    summary = {
        'schema_version': 1, 'manifest_path': str(manifest_file), 'manifest_sha256': sha256(manifest_file),
        'dataset_id': plan['dataset_id'], 'slug': slug, 'target_root': str(target_preview),
        'review_ledger_verified': True, 'dataset_materialization_enabled': mat_enabled,
        'splits': {
            s: {'images': split_images[s], 'boxes_by_class': {name: boxes_by_split[s][name] for name in NAMES}}
            for s in active_splits
        },
        'total_images': len(records), 'estimated_copy_bytes': total_bytes,
        'checks': {
            'preparation_plan_passed': True, 'review_ledger_verified': True,
            'train_and_val_five_class_coverage': True, 'zero_duplicate_sha256_across_splits': True,
            'zero_history_catalog_leak_into_train': True, 'zero_cross_split_group_session_scene_leak': True,
            'zero_cross_split_near_duplicate_dhash': True,
        },
    }
    return plan, summary, target_preview, total_bytes, mat_enabled


def _copy_materialized_records(records, target_root):
    split_lists = {split: [] for split in ('train', 'val', 'test')}
    materialized_records = []
    for idx, rec in enumerate(records, 1):
        split = rec['split']
        img_src, lbl_src = on_e(rec['image']), on_e(rec['label'])
        if sha256(img_src) != rec['image_sha256'] or sha256(lbl_src) != rec['label_sha256']:
            raise RuntimeError(f'Source review pair changed during materialization: {img_src}')
        stem = f'{idx:06d}_{rec["image_sha256"][:12]}'
        img_dst = target_root / split / 'images' / (stem + img_src.suffix.lower())
        lbl_dst = target_root / split / 'labels' / (stem + '.txt')
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_src, img_dst)
        shutil.copy2(lbl_src, lbl_dst)
        if sha256(img_dst) != rec['image_sha256']:
            raise RuntimeError(f'Materialized image SHA-256 verification failed: {img_dst}')
        if sha256(lbl_dst) != rec['label_sha256']:
            raise RuntimeError(f'Materialized label SHA-256 verification failed: {lbl_dst}')
        materialized_records.append({**rec, 'image': str(img_dst), 'label': str(lbl_dst)})
        split_lists[split].append(str(img_dst))
    return split_lists, materialized_records


def _write_materialized_metadata(target_root, split_lists, materialized_records):
    import yaml
    written_lists = {}
    for split in ('train', 'val', 'test'):
        if not split_lists[split]:
            continue
        list_path = target_root / f'{split}.txt'
        with list_path.open('x', encoding='utf-8') as stream:
            stream.write('\n'.join(split_lists[split]) + '\n')
        written_lists[split] = str(list_path)
    yaml_payload = {'path': str(target_root)}
    for split in ('train', 'val', 'test'):
        if split in written_lists:
            yaml_payload[split] = f'{split}.txt'
    yaml_payload.update(nc=len(NAMES), names=dict(enumerate(NAMES)))
    data_yaml = target_root / 'data.yaml'
    with data_yaml.open('x', encoding='utf-8') as stream:
        stream.write(yaml.safe_dump(yaml_payload, sort_keys=False))
    mat_manifest = target_root / 'manifest.json'
    _save_json_exclusive(mat_manifest, materialized_records)
    return written_lists, data_yaml, mat_manifest


def materialize_dataset(manifest_path, *, dataset_name=None, execute=False):
    """Validate an approved review manifest and optionally materialize a verified clean dataset copy."""
    plan, summary, target_root, total_bytes, mat_enabled = _verify_materialization_plan(
        manifest_path, dataset_name=dataset_name,
    )
    if not execute:
        return {'mode': 'dry_run', 'eligible': True, 'materialized': False, **summary}
    if not mat_enabled:
        raise PermissionError(
            'Dataset materialization is locked: dataset_materialization_enabled is false in 01_code/config/project.json'
        )
    clean_root = on_e(CLEAN_DATASETS_DIR)
    clean_root.mkdir(parents=True, exist_ok=True)
    if not target_root.is_relative_to(clean_root):
        raise ValueError(f'Target dataset directory escapes CLEAN_DATASETS_DIR: {target_root}')
    if shutil.disk_usage(clean_root).free < total_bytes + 64 * 1024**2:
        raise ValueError('Insufficient E: disk space for clean dataset materialization')
    target_root.mkdir(parents=False, exist_ok=False)
    try:
        split_lists, materialized_records = _copy_materialized_records(plan['records'], target_root)
        written_lists, data_yaml, mat_manifest = _write_materialized_metadata(target_root, split_lists, materialized_records)
        gate = training_data_gate(data_yaml)
    except BaseException:
        shutil.rmtree(target_root, ignore_errors=True)
        raise
    return {
        'mode': 'execute', 'eligible': True, 'materialized': True, **summary,
        'target_root': str(target_root), 'data_yaml': str(data_yaml),
        'materialized_manifest': str(mat_manifest), 'materialized_manifest_sha256': sha256(mat_manifest),
        'split_lists': written_lists, 'training_data_gate_passed': bool(gate.get('passed')),
        'training_data_gate_checks': dict(gate.get('checks', {})),
        'completed_utc': datetime.now(timezone.utc).isoformat(),
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='Path to an approved human-reviewed export manifest JSON on E:')
    parser.add_argument('--dataset-name', default=None, help='Optional dataset slug (^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$); defaults to sanitized dataset_id')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Validate all materialization gates without writing files (default)')
    mode.add_argument('--execute', action='store_true', help='Write a new versioned clean dataset under 04_datasets/clean/ (requires dataset_materialization_enabled=true)')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    execute = bool(args.execute)
    try:
        result = materialize_dataset(args.manifest, dataset_name=args.dataset_name, execute=execute)
    except (PermissionError, OSError, ValueError, RuntimeError) as exc:
        error_payload = {
            'mode': 'execute' if execute else 'dry_run', 'eligible': False, 'materialized': False,
            'manifest_path': str(args.manifest), 'error': str(exc),
        }
        print(json.dumps(error_payload, ensure_ascii=False, indent=2), flush=True)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
