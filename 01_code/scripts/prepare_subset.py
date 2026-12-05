"""Select an exact, reproducible subset of an already user-confirmed training batch.

References original accepted records without changing labels or claiming a new visual review.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

from core.dataset import parse_label, training_data_gate
from core.runtime import CLEAN_DATASETS_DIR, NAMES, read_json, require_number, run_cli, sha256


def _subset_record_prefix(row):
    source = row.get('source_id', 'unknown')
    stem = Path(row.get('source_image', row['image'])).stem
    match = re.search(r'(\d+)_mp4', stem)
    return source, (source, match.group(0) if match else stem.split('.rf.')[0])


def select_records(records, count=200):
    require_number(count, 'count', min_val=len(NAMES), integer=True, message='Subset count must be an integer >= 5')
    candidates = [r for r in records if r.get('split') == 'train']
    if len({r['image_sha256'] for r in candidates}) != len(candidates):
        raise ValueError('Duplicate train image hashes')
    if count > len(candidates):
        raise ValueError('Requested more images than available')
    labels = {r['image_sha256']: {row[0] for row in parse_label(r['label'])} for r in candidates}
    selected, used, source_counts, prefix_counts = [], set(), Counter(), Counter()
    for n in range(count):
        cid = n % len(NAMES)
        pool = [r for r in candidates if r['image_sha256'] not in used and cid in labels[r['image_sha256']]]
        if not pool:
            raise ValueError(f'Not enough distinct images for class quota {NAMES[cid]}')
        def priority(r):
            source, prefix = _subset_record_prefix(r)
            tie = hashlib.sha256(('subset-seed-42:' + r['image_sha256']).encode()).hexdigest()
            return source_counts[(cid, source)], prefix_counts[prefix], tie
        row = min(pool, key=priority)
        source, prefix = _subset_record_prefix(row)
        selected.append(row)
        used.add(row['image_sha256'])
        source_counts[(cid, source)] += 1
        prefix_counts[prefix] += 1
    return selected


def prepare(source_manifest, count=200):
    source_manifest = Path(source_manifest).resolve()
    before = sha256(source_manifest)
    records = read_json(source_manifest)
    selected = select_records(records, count)
    validation = [r for r in records if r.get('split') == 'val']
    if len(validation) != 122:
        raise ValueError('Expected the frozen 122-image validation reference')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f_UTC')
    root = CLEAN_DATASETS_DIR / f'trial_{count}_{stamp}'
    root.mkdir(exist_ok=False)
    # Preserve every record byte-for-byte in meaning so its existing receipt remains valid.
    with (root / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(selected + validation, stream, ensure_ascii=False, indent=2)
    for split, rows in [('train', selected), ('val', validation)]:
        (root / f'{split}.txt').write_text(''.join(str(r['image']) + '\n' for r in rows), encoding='utf-8')
    import yaml
    data = {'path': str(root), 'train': 'train.txt', 'val': 'val.txt', 'nc': 5, 'names': dict(enumerate(NAMES))}
    target = root / 'data.yaml'
    target.write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    gate = training_data_gate(target)
    counts = Counter()
    for row in selected:
        counts.update(box[0] for box in parse_label(row['label']))
    summary = {
        'train_images': len(selected), 'validation_images': len(validation),
        'boxes_by_class': {name: counts[cid] for cid, name in enumerate(NAMES)},
        'sources': dict(Counter(r.get('source_id', 'unknown') for r in selected)),
        'source_manifest': str(source_manifest), 'source_manifest_sha256': before,
        'subset_manifest_sha256': sha256(root / 'manifest.json'),
        'gate_passed': gate['passed'], 'training_started': False,
        'new_visual_review_performed': False, 'new_annotation_approval_created': False,
        'scope': 'Diagnostic subset of previously user-confirmed 1820 batch; inherited label/box and unknown-session limitations remain.',
        'selection': '40 assignment slots/class at count=200; multi-label images count once; source-balanced deterministic selection, no claim of scene independence.',
    }
    if sha256(source_manifest) != before:
        raise RuntimeError('Source manifest changed')
    with (root / 'SUBSET_SUMMARY.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
    (root / 'README.txt').write_text(
        f'{count} train images + 122 frozen validation images.\n'
        'No new label corrections or visual approval. Existing batch confirmation preserved.\n'
        'This is a diagnostic trial, not the proposed reviewed/reboxed clean dataset.\n'
        'Images and labels are referenced read-only; execution stages verified private copies.\n', encoding='utf-8',
    )
    return target, summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--count', type=int, default=200)
    args = p.parse_args(argv)
    path, summary = prepare(args.manifest, args.count)
    print(path)
    print(summary)


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
