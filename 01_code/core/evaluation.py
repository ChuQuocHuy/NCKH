"""CPU model-selection validation and isolated independent final test evaluation."""
from pathlib import Path
import shutil
from core.runtime import NAMES, is_nonempty_str, load_config, new_run, offline, on_e, read_json, sha256, write_json
from core.dataset import images_in_split, load_yaml, require_clean_dataset, validate
from core.models import load_model
from core import provenance


def _collect_cache_files(roots, exclude=None):
    found = set()
    excluded = Path(exclude).resolve() if exclude is not None else None
    for root in roots:
        p = Path(root)
        if not p.is_dir():
            continue
        for cache_file in p.rglob('*.cache'):
            if not cache_file.is_file():
                continue
            resolved = cache_file.resolve()
            if excluded is not None and resolved.is_relative_to(excluded):
                continue
            found.add(resolved)
    return found


def _source_list_files(data, base):
    files = []
    for split in ('train', 'val', 'test'):
        values = data.get(split)
        if values is None or values == '':
            continue
        items = values if isinstance(values, list) else [values]
        for value in items:
            if not is_nonempty_str(value):
                continue
            p = on_e(Path(value) if Path(value).is_absolute() else base / value)
            if p.is_file() and p.suffix.lower() == '.txt':
                files.append(p)
    return files


def _stage_eval_dataset(staging_dir, audit, target_split):
    import yaml

    staging_dir.mkdir(parents=True, exist_ok=True)
    split_records = [row for row in audit['records'] if row.get('split') == target_split]
    images_dir = staging_dir / target_split / 'images'
    labels_dir = staging_dir / target_split / 'labels'
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    staged_images = []
    for idx, row in enumerate(split_records):
        src_image = on_e(row['image'])
        src_label = on_e(row['label'])
        stem = f'{idx:06d}_{src_image.stem}'
        dst_image = images_dir / f'{stem}{src_image.suffix}'
        dst_label = labels_dir / f'{stem}.txt'
        shutil.copy2(src_image, dst_image)
        shutil.copy2(src_label, dst_label)
        staged_images.append(dst_image)

    staged_yaml_data = {
        'path': str(staging_dir),
        'train': None,
        'val': None,
        'nc': len(NAMES),
        'names': {i: name for i, name in enumerate(NAMES)},
    }
    if staged_images:
        list_path = staging_dir / f'{target_split}.txt'
        list_path.write_text('\n'.join(str(p) for p in staged_images) + '\n', encoding='utf-8')
        staged_yaml_data[target_split] = list_path.name
    else:
        staged_yaml_data[target_split] = f'{target_split}/images'

    staged_yaml = staging_dir / 'data.yaml'
    staged_yaml.write_text(yaml.safe_dump(staged_yaml_data, sort_keys=False), encoding='utf-8')
    return staged_yaml


def _verify_independent_test_isolation(data_yaml, audit):
    """Fail closed if the test split overlaps train/val or history_catalog_v1."""
    test_info = audit['splits'].get('test')
    if not test_info or test_info.get('requested_images', 0) <= 0:
        raise ValueError('Independent final test requires a non-empty test split in data_yaml')
    counts = test_info.get('boxes_by_class', {})
    if any(counts.get(name, 0) == 0 for name in NAMES):
        raise ValueError('Independent final test must cover all five classes')

    test_records = [row for row in audit['records'] if row.get('split') == 'test']
    other_records = [row for row in audit['records'] if row.get('split') in ('train', 'val')]

    test_hashes = {
        row['image_sha256'] if row.get('image_sha256') else sha256(on_e(row['image']))
        for row in test_records
    }
    if not test_hashes:
        test_images = images_in_split(data_yaml, 'test')
        test_hashes = {sha256(img) for img in test_images}
    if not test_hashes:
        raise ValueError('Independent final test requires at least one test image')

    other_hashes = {
        row['image_sha256'] if row.get('image_sha256') else sha256(on_e(row['image']))
        for row in other_records
    }
    for split_name in ('train', 'val'):
        for img in images_in_split(data_yaml, split_name):
            other_hashes.add(sha256(img))

    split_overlap = test_hashes & other_hashes
    if split_overlap:
        raise ValueError(
            f'Independent final test overlaps with train/val split images ({len(split_overlap)} SHA-256 leak)'
        )

    hist_hashes = provenance.protected_hashes()
    hist_overlap = test_hashes & hist_hashes
    if hist_overlap:
        raise ValueError(
            f'Independent final test overlaps protected history_catalog_v1 ({len(hist_overlap)} SHA-256 leak)'
        )

    catalog = provenance.load_catalog()
    protection_index = provenance.build_protection_index(catalog)
    for row in test_records:
        if provenance.protection_matches(row, catalog, index=protection_index):
            raise ValueError('Independent final test matches protected history_catalog_v1 provenance')

    manifest_path = Path(data_yaml).parent / 'manifest.json'
    manifest_sha = None
    if manifest_path.is_file():
        manifest_sha = sha256(manifest_path)
        manifest_rows = read_json(manifest_path)
        if isinstance(manifest_rows, list):
            for row in manifest_rows:
                if isinstance(row, dict) and row.get('split') == 'test':
                    if provenance.protection_matches(row, catalog, index=protection_index):
                        raise ValueError('Independent final test manifest matches protected history_catalog_v1 provenance')
    return manifest_sha


def _snapshot_eval_inputs(data_yaml, data, orig_base, audit):
    frozen = {str(data_yaml): sha256(data_yaml)}
    for list_file in _source_list_files(data, orig_base):
        frozen[str(list_file)] = sha256(list_file)
    watch_roots = {data_yaml.parent.resolve(), orig_base.resolve()}
    for row in audit['records']:
        frozen[row['image']] = row['image_sha256']
        frozen[row['label']] = row['label_sha256']
        for key in ('image', 'label'):
            parent = on_e(row[key]).parent
            if not any(parent.is_relative_to(r) for r in watch_roots):
                grandparent = parent.parent
                watch_roots.add(grandparent if grandparent.name.lower() not in ('clean', '04_datasets', '') else parent)
    return frozen, watch_roots


def evaluate(data_yaml, weights=None, *, independent_test=False):
    if type(independent_test) is not bool:
        raise ValueError('independent_test must be a boolean')
    data_yaml = on_e(data_yaml)
    require_clean_dataset(data_yaml)
    audit = validate(data_yaml)
    if not audit['technical_passed']:
        raise ValueError('Dataset failed pair/label/leakage integrity checks')
    cfg = dict(load_config('evaluation'))
    independent_test_manifest_sha256 = None
    if independent_test:
        independent_test_manifest_sha256 = _verify_independent_test_isolation(data_yaml, audit)
        target_split = 'test'
        cfg['split'] = 'test'
    else:
        counts = audit['splits'].get('val', {}).get('boxes_by_class', {})
        if any(counts.get(name, 0) == 0 for name in NAMES):
            raise ValueError('Validation must cover all five classes')
        target_split = cfg.get('split', 'val')
    data, orig_base = load_yaml(data_yaml)
    model, path = load_model(weights)
    run = new_run('evaluate')
    frozen, watch_roots = _snapshot_eval_inputs(data_yaml, data, orig_base, audit)
    staging_dir = (run / '_eval_dataset_copy').resolve()
    caches_before = _collect_cache_files(watch_roots, exclude=staging_dir)
    try:
        staged_yaml = _stage_eval_dataset(staging_dir, audit, target_split)
        with offline():
            metrics = model.val(data=str(staged_yaml), project=str(run), name='metrics', exist_ok=False, **cfg)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
    changed = [p for p, expected in frozen.items() if sha256(p) != expected]
    if changed:
        raise RuntimeError(f'Evaluation changed frozen inputs: {changed}')
    new_caches = sorted(_collect_cache_files(watch_roots) - caches_before)
    if new_caches:
        raise RuntimeError(f'Evaluation created cache files in source dataset: {[str(p) for p in new_caches]}')
    actual = [int(c) for c in metrics.box.ap_class_index]
    if actual != list(range(len(NAMES))):
        raise ValueError('Validation metric classes do not match 0..4')
    per_class = [
        dict(zip(('id', 'name', 'precision', 'recall', 'mAP50', 'mAP50_95'), (cid, NAMES[cid], *map(float, metrics.box.class_result(idx)))))
        for idx, cid in enumerate(actual)
    ]
    result = {
        'checkpoint': str(path), 'sha256': sha256(path), 'data_yaml': str(data_yaml),
        'scope': 'independent final test' if independent_test else 'model-selection validation; NOT independent test',
        'independent_test': independent_test, 'precision': float(metrics.box.mp), 'recall': float(metrics.box.mr),
        'mAP50': float(metrics.box.map50), 'mAP50_95': float(metrics.box.map), 'per_class': per_class,
        'config': cfg, 'training_started': False, 'isolated_eval_copy_cleaned': not staging_dir.exists(),
        'source_cache_files_created': [], 'near_duplicate_cross_split_candidates': audit['near_duplicate_cross_split_candidates'],
        'records': audit['records'],
    }
    if independent_test:
        result['independent_test_manifest_sha256'] = independent_test_manifest_sha256
    write_json(run / 'result.json', result)
    return run, result
