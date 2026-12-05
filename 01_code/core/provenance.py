"""Frozen internal historical protection inventory; never scans original datasets."""
from pathlib import Path
from core.runtime import CLEAN_DATASETS_DIR, HOME, check_names, is_valid_sha256, on_e, read_json, sha256


def load_catalog():
    pointer = read_json(HOME / 'config/history_catalog.json')
    path = on_e(pointer['path'])
    if not (path.is_relative_to(CLEAN_DATASETS_DIR) or path.is_relative_to(HOME)):
        raise ValueError('Historical catalog must reside inside managed clean datasets or code folder')
    if sha256(path) != pointer.get('sha256'):
        raise ValueError('Historical catalog hash mismatch; protection must fail closed')
    catalog = read_json(path)
    check_names(catalog.get('names'))
    hashes = catalog.get('protected_sha256')
    if catalog.get('schema_version') != 1 or not isinstance(hashes, list) or not hashes:
        raise ValueError('Invalid/empty historical protection catalog')
    if any(not is_valid_sha256(h, lowercase_only=True) for h in hashes):
        raise ValueError('Invalid historical SHA256')
    if len(hashes) != len(set(hashes)) or len(hashes) != pointer.get('protected_count'):
        raise ValueError('Historical catalog count mismatch')
    records = catalog.get('records')
    if (
        not isinstance(records, list)
        or len(records) != pointer.get('record_count')
        or any(not isinstance(r, dict) for r in records)
        or {r.get('image_sha256') for r in records} != set(hashes)
    ):
        raise ValueError('Historical records and protected hashes differ')
    return catalog


def protected_hashes():
    return set(load_catalog()['protected_sha256'])


def build_protection_index(catalog):
    protected = set(catalog['protected_sha256'])
    historical_paths = {str(Path(r['source_image'])).casefold() for r in catalog['records']}
    historical_paths.update(
        str(r.get('source_metadata', {}).get('original_source_image', '')).casefold()
        for r in catalog['records']
    )
    return protected, historical_paths


def protection_matches(row, catalog=None, *, index=None):
    """Preserve source lineage even if a file is renamed/copied/re-encoded later."""
    if index is None:
        catalog = load_catalog() if catalog is None else catalog
        index = build_protection_index(catalog)
    protected, historical_paths = index
    keys = ('image_sha256', 'sha256_source_image', 'source_image_sha256', 'original_source_sha256')
    matches = [key for key in keys if row.get(key) in protected]
    for key in ('source_image', 'original_source_image'):
        if row.get(key) and str(Path(row[key])).casefold() in historical_paths:
            matches.append(key)
    return matches
