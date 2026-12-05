"""Filter a local YOLO detection dataset/ZIP into five-class candidates; never train or approve labels."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
import stat
import warnings
import zipfile

from core.dataset import EXTS, _BKTree, descriptor, label_path, local_image_open, parse_label
from core.runtime import (
    CLEAN_DATASETS_DIR, NAMES, inside_home, is_nonempty_str, new_run,
    on_e, read_json, require_number, run_cli, sha256, write_json,
)

SPLITS = {'train': 'train', 'val': 'val', 'valid': 'val', 'validation': 'val', 'test': 'test'}
_SPLIT_TO_ROLE = {'train': 'train_candidate', 'val': 'validation', 'test': 'test'}
MAX_ZIP_BYTES = 20 * 1024**3
MAX_ZIP_MEMBERS = 200_000


def save_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def note(row, key, value):
    if value not in row[key]:
        row[key].append(value)


def contained(path, root):
    resolved = Path(path).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):
        raise ValueError(f'Path escapes the input dataset: {path}')
    return resolved


def extract_zip(source, target):
    """Bounded extraction into a new E: directory, rejecting traversal and Windows path aliases."""
    if target.exists():
        raise FileExistsError(target)
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        if len(infos) > MAX_ZIP_MEMBERS or sum(i.file_size for i in infos) > MAX_ZIP_BYTES:
            raise ValueError('ZIP exceeds 200000 entries or 20 GiB uncompressed')
        required = sum(i.file_size for i in infos) * 2 + 256 * 1024**2
        if shutil.disk_usage(target.parent).free < required:
            raise ValueError('Insufficient E: space for extraction and output copies')
        destinations = set()
        for info in infos:
            name = info.filename.replace('\\', '/')
            parts = name.rstrip('/').split('/')
            if (not name or name.startswith('/') or PureWindowsPath(name).drive
                    or any(p in ('', '.', '..') or ':' in p or p.endswith((' ', '.')) for p in parts)
                    or any(PureWindowsPath(p).is_reserved() for p in parts)
                    or stat.S_ISLNK(info.external_attr >> 16) or info.flag_bits & 1):
                raise ValueError(f'Unsafe/encrypted ZIP entry: {info.filename}')
            destination = contained(target / name, target)
            key = str(destination).casefold()
            if key in destinations:
                raise ValueError('ZIP has duplicate case-insensitive paths')
            destinations.add(key)
            if info.file_size > max(info.compress_size, 1) * 1000:
                raise ValueError('ZIP entry compression ratio exceeds 1000')
        target.mkdir()
        for info in infos:
            dst = contained(target / info.filename.replace('\\', '/'), target)
            if info.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as reader, dst.open('xb') as writer:
                total = 0
                while chunk := reader.read(1024 * 1024):
                    total += len(chunk)
                    if total > info.file_size:
                        raise ValueError('ZIP entry expanded beyond declared size')
                    writer.write(chunk)


def class_names(value):
    if isinstance(value, dict):
        expected = set(map(str, range(len(value))))
        if {str(k) for k in value} != expected:
            raise ValueError('Source names IDs must be consecutive 0..nc-1')
        value = [value[i] if i in value else value[str(i)] for i in range(len(value))]
    if not isinstance(value, list) or not value or any(not is_nonempty_str(n) for n in value):
        raise ValueError('Source names must be a nonempty list/dictionary of class names')
    return value


def read_mapping(path, names):
    canonical = {n.casefold(): n for n in NAMES}
    if path is None:
        # Name-based only; source numeric IDs are NEVER assumed to be target IDs.
        return {i: canonical.get(name.casefold()) for i, name in enumerate(names)}
    config = read_json(path)
    if class_names(config.get('source_names')) != names:
        raise ValueError('Mapping source_names differ from this dataset; do not reuse another source mapping')
    mapping = config.get('mapping')
    if not isinstance(mapping, dict) or set(mapping) != set(map(str, range(len(names)))):
        raise ValueError('Mapping must declare every source ID exactly once')
    result = {}
    for cid, target in mapping.items():
        if target is not None and target != 'ignore' and target not in NAMES:
            raise ValueError(f'Invalid mapping target for source ID {cid}')
        result[int(cid)] = target
    return result


def resolve_input(value, base, root, rewrites):
    if not is_nonempty_str(value) or '://' in value:
        raise ValueError('Only local dataset paths are supported; no downloads')
    candidate = Path(value.replace('\\', '/'))
    candidate = candidate if candidate.is_absolute() else base / candidate
    resolved = candidate.resolve()
    if resolved.is_relative_to(root.resolve()) and resolved.exists():
        return resolved
    # Also handle an extra enclosing directory in a Roboflow ZIP.
    parts = list(Path(value.replace('\\', '/')).parts)
    had_parent_prefix = bool(parts and parts[0] == '..')
    while parts and parts[0] == '..':
        parts.pop(0)
    if had_parent_prefix and parts and parts[0].casefold() in SPLITS:
        for anchor in (base, root):
            fallback = contained(anchor.joinpath(*parts), root)
            if fallback.exists():
                rewrites.append({'declared': value, 'resolved': str(fallback), 'rule': 'Roboflow relative split prefix'})
                return fallback
    return contained(candidate, root)


def _collect_split_specs(data, base):
    declared = [key for key in SPLITS if key in data]
    if declared:
        specs = [(SPLITS[key], key, data[key]) for key in declared if data[key]]
    else:
        specs = [
            (canonical, split, relative)
            for split, canonical in SPLITS.items()
            for relative in (f'{split}/images', f'images/{split}')
            if (base / relative).is_dir()
        ]
        if not specs and (base / 'images').is_dir():
            specs = [('unsplit', 'unsplit', 'images')]
    if not specs:
        raise ValueError('No supported YOLO images/labels layout found')
    return specs


def discover(root, mapping_path=None, yaml_hint=None):
    import yaml
    metadata = None
    if yaml_hint:
        metadata = contained(root / yaml_hint, root)
    else:
        candidates = sorted({p for pattern in ('data.yaml', 'data.yml') for p in root.rglob(pattern)})
        if len(candidates) > 1:
            raise ValueError('Multiple data.yaml files; select one using --yaml <relative path>')
        if candidates:
            metadata = contained(candidates[0], root)
    data, rewrites = {}, []
    if metadata:
        try:
            data = yaml.safe_load(metadata.read_text(encoding='utf-8-sig'))
        except yaml.YAMLError as exc:
            raise ValueError(f'Invalid source YAML: {exc}') from exc
        if not isinstance(data, dict) or 'download' in data:
            raise ValueError('Invalid YAML or unsupported download directive')
        names = class_names(data.get('names'))
        require_number(
            data.get('nc', len(names)), 'nc', min_val=len(names), max_val=len(names),
            integer=True, message='Source nc differs from names',
        )
        base = resolve_input(data['path'], metadata.parent, root, rewrites) if data.get('path') else metadata.parent
    else:
        base = root
        if not mapping_path:
            raise ValueError('Missing data.yaml: supply --mapping JSON containing source_names')
        names = class_names(read_json(mapping_path).get('source_names'))
    entries, label_roots = [], set()
    for split, original_split, values in _collect_split_specs(data, base):
        for value in values if isinstance(values, list) else [values]:
            path = resolve_input(value, base, root, rewrites)
            if path.is_dir():
                images = sorted(p for p in path.rglob('*') if p.is_file() and p.suffix.lower() in EXTS)
                label_roots.add(contained(label_path(path / '_placeholder_.jpg').parent, root))
            elif path.is_file() and path.suffix.lower() == '.txt':
                images = [
                    resolve_input(line, path.parent, root, rewrites)
                    for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()
                ]
            else:
                raise ValueError(f'Missing image directory/list: {path}')
            for image in images:
                image = contained(image, root)
                if image.suffix.lower() not in EXTS:
                    raise ValueError(f'Unsupported image extension: {image}')
                label = contained(label_path(image), root)
                label_roots.add(label.parent)
                roles = [
                    p.casefold() for p in image.relative_to(root).parts[:-1]
                    if p.casefold() in ('valid', 'val', 'validation', 'test')
                ]
                entries.append({
                    'image': str(image), 'label': str(label), 'split': split,
                    'original_split': original_split, 'heldout_path_roles': roles,
                    'source_role_conflict': split == 'train' and bool(roles),
                })
    return names, entries, label_roots, metadata, rewrites


def historical_references():
    from core.provenance import load_catalog
    catalog = load_catalog()  # Hash-verified catalog; failure never silently disables protection.
    records = list(catalog['records'])
    current = CLEAN_DATASETS_DIR / 'val_5classes/manifest.json'
    if current.is_file():
        more = read_json(current)
        if not isinstance(more, list):
            raise ValueError('Invalid frozen validation manifest')
        records.extend(more)
    return records


def inspect_entry(entry, names, mapping):
    row = {
        **entry, 'status': 'pending', 'reasons': [], 'review_flags': [], 'approved': False,
        'human_verified': False, 'training_accepted': False, 'training_ready': False,
        'annotation_origin': 'imported_yolo_unreviewed', 'group_id': 'unknown', 'session_id': 'unknown',
    }
    try:
        image, label = Path(entry['image']), Path(entry['label'])
        row['image_sha256'] = sha256(image)
        from PIL import Image
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with local_image_open(image) as im:
                if im.width * im.height > 40_000_000:
                    raise ValueError('Image exceeds 40 megapixels; resize with bbox review before import')
                if getattr(im, 'n_frames', 1) != 1:
                    raise ValueError('Animated/multi-frame images require manual conversion')
                if im.getexif().get(274, 1) != 1:
                    raise ValueError('EXIF orientation requires explicit bbox/image review')
                im.load()
                rgb = im.convert('RGB')
                row['pixel_sha256'] = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        size, hashes = descriptor(image)
        row.update(width=size[0], height=size[1], dhash=f'{hashes[0]:016x}', mirror_dhash=f'{hashes[1]:016x}')
        row['source_label_sha256'] = sha256(label)
        boxes = parse_label(label, class_count=len(names))
        if row.get('source_role_conflict'):
            row['status'] = 'quarantined'
            row['reasons'].append('train_declaration_points_to_validation_or_test_path')
            return row
        mapped, ignored, unresolved = [], [], []
        for cid, x, y, w, h in boxes:
            target = mapping[cid]
            if target == 'ignore':
                ignored.append(cid)
            elif target is None:
                unresolved.append(cid)
            else:
                mapped.append((NAMES.index(target), x, y, w, h))
        row.update(source_boxes=len(boxes), ignored_source_ids=sorted(set(ignored)), unresolved_source_ids=sorted(set(unresolved)))
        if unresolved:
            row['status'] = 'quarantined'
            row['reasons'].append('unmapped_classes_in_image; whole image held to avoid incomplete target labels')
            return row
        if not mapped:
            row['status'] = 'excluded_no_target'
            row['reasons'].append('no_retained_target_boxes; not assumed to be verified background')
            return row
        if len(set(mapped)) != len(mapped):
            raise ValueError('Mapping created duplicate target boxes')
        row['target_label_text'] = ''.join(f'{c} {x:.12g} {y:.12g} {w:.12g} {h:.12g}\n' for c, x, y, w, h in mapped)
        row['target_boxes_by_class'] = dict(Counter(NAMES[b[0]] for b in mapped))
        row['status'] = 'candidate_pending_review'
        row['review_flags'] += [
            'behavior_meaning_and_left_right_unverified', 'upper_body_box_standard_unverified',
            'all_visible_target_behaviors_need_review', 'recording_and_session_unknown',
        ]
    except (OSError, ValueError, UnicodeError, SyntaxError, Warning) as exc:
        row['status'] = 'quarantined'
        row['reasons'].append(f'invalid_pair: {exc}')
    return row


def _filter_exact_pixel_duplicates(rows):
    groups = defaultdict(list)
    # Invalid/unmapped held-out annotations still protect their images from train.
    for row in rows:
        if row.get('pixel_sha256'):
            groups[row['pixel_sha256']].append(row)
    for group in groups.values():
        if len(group) < 2:
            continue
        if len({r['split'] for r in group}) > 1:
            reason = 'exact_decoded_image_cross_split'
            targets, status = group, 'quarantined'
        elif any(r['status'] != 'candidate_pending_review' for r in group):
            reason = 'duplicate_image_with_unresolved_or_invalid_annotation'
            targets, status = group, 'quarantined'
        elif len({r['target_label_text'] for r in group}) > 1:
            reason = 'duplicate_image_conflicting_labels'
            targets, status = group, 'quarantined'
        else:
            reason = 'identical_decoded_image_and_mapped_labels'
            targets, status = group[1:], 'duplicate_same_split'
        for row in targets:
            row['status'] = status
            row['reasons'].append(reason)


def filter_duplicates(rows, references, report_dir, radius=6):
    _filter_exact_pixel_duplicates(rows)
    protected = {r['image_sha256'] for r in references if r.get('image_sha256')}
    tree, indexed = _BKTree(), []
    for ref in references:
        if ref.get('dhash'):
            try:
                value = int(ref['dhash'], 16)
            except (TypeError, ValueError):
                raise ValueError('Invalid historical dHash; cannot disable protection silently')
            tree.add(value, len(indexed))
            indexed.append({'historical': True, 'image': ref.get('source_image', ref.get('image'))})
    near_count, written = 0, 0
    with (report_dir / 'NEAR_DUPLICATES.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            if not row.get('dhash') or row['status'] == 'duplicate_same_split':
                continue
            if row['split'] in ('train', 'unsplit') and row['image_sha256'] in protected:
                row['status'] = 'quarantined'
                row['reasons'].append('matches_project_protected_validation_or_test_sha256')
            hits = {}
            for value in (int(row['dhash'], 16), int(row['mirror_dhash'], 16)):
                for idx, distance in tree.search(value, radius):
                    hits[idx] = min(distance, hits.get(idx, 65))
            for idx, distance in hits.items():
                other = indexed[idx]
                near_count += 1
                if other.get('historical'):
                    if row['split'] in ('train', 'unsplit'):
                        row['status'] = 'quarantined'
                        note(row, 'reasons', 'near_project_holdout_candidate_requires_review')
                elif row['split'] != other['split']:
                    row['status'] = other['status'] = 'quarantined'
                    note(row, 'reasons', 'near_cross_split_candidate_requires_review')
                    note(other, 'reasons', 'near_cross_split_candidate_requires_review')
                else:
                    note(row, 'review_flags', 'near_same_split_candidate_not_automatically_deleted')
                    note(other, 'review_flags', 'near_same_split_candidate_not_automatically_deleted')
                if written < 5000:
                    stream.write(json.dumps({
                        'a': other['image'], 'b': row['image'], 'hamming_distance': distance,
                        'historical': other.get('historical', False), 'is_proof_of_same_session': False,
                    }, ensure_ascii=False) + '\n')
                    written += 1
            # Index even a quarantined current row so a later matching split cannot slip through.
            tree.add(int(row['dhash'], 16), len(indexed))
            indexed.append(row)
    return {
        'near_pair_candidates': near_count, 'near_pairs_saved': written,
        'near_log_truncated': written < near_count, 'history_protected_hashes': len(protected),
        'dhash_radius': radius,
        'policy': 'dHash is candidate evidence, not proof of same session. Cross-split candidates held for review; same-split near images retained and flagged.',
    }


def export_candidates(rows, output, source_root):
    import yaml
    records, split_counts = [], Counter()
    for index, row in enumerate(rows):
        if row['status'] != 'candidate_pending_review':
            continue
        image, label = Path(row['image']), Path(row['label'])
        folder = output / row['split']
        stem = f'{index + 1:07d}_{row["image_sha256"][:12]}'
        image_out = folder / 'images' / (stem + image.suffix.lower())
        label_out = folder / 'labels' / (stem + '.txt')
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        if sha256(image) != row['image_sha256'] or sha256(label) != row['source_label_sha256']:
            raise RuntimeError('Source pair changed during filtering; export aborted')
        shutil.copy2(image, image_out)
        if sha256(image_out) != row['image_sha256']:
            raise RuntimeError('Output image copy hash mismatch')
        label_out.write_text(row['target_label_text'], encoding='utf-8')
        parse_label(label_out)  # Final target-ID/box validation using existing project parser.
        row['output_image'], row['output_label'] = str(image_out), str(label_out)
        split_counts[row['split']] += 1
        records.append({
            'image': str(image_out), 'label': str(label_out), 'image_sha256': row['image_sha256'],
            'label_sha256': sha256(label_out), 'source_image': str(image), 'source_label': str(label),
            'source_label_sha256': row['source_label_sha256'], 'original_split': row['original_split'],
            'split': row['split'], 'original_role': _SPLIT_TO_ROLE.get(row['split'], 'unassigned'),
            'dataset_id': output.name, 'source_id': source_root.stem, 'source_dataset': str(source_root),
            'approved': False, 'human_verified': False, 'training_accepted': False,
            'annotation_origin': 'imported_yolo_unreviewed', 'group_id': 'unknown', 'session_id': 'unknown',
            'review_flags': sorted(set(row['review_flags'])),
        })
    save_json(output / 'manifest.json', records)
    data = {'path': str(output), 'nc': 5, 'names': dict(enumerate(NAMES))}
    for split in ('train', 'val', 'test'):
        data[split] = f'{split}/images' if split_counts[split] else None
    (output / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    return split_counts


def _verify_clean_inputs_unchanged(rows, metadata, meta_hash, source, source_hash, mapping_path, mapping_hash):
    for row in rows:
        for path_key, hash_key in (('image', 'image_sha256'), ('label', 'source_label_sha256')):
            if row.get(hash_key) and sha256(row[path_key]) != row[hash_key]:
                raise RuntimeError(f'Input changed during audit/export: {row[path_key]}')
    if metadata and sha256(metadata) != meta_hash:
        raise RuntimeError('Input YAML changed during filtering')
    if source_hash and sha256(source) != source_hash:
        raise RuntimeError('Input ZIP changed during filtering')
    if mapping_path and sha256(on_e(mapping_path)) != mapping_hash:
        raise RuntimeError('Mapping changed during filtering')


def _write_clean_reports(reports, source, rows, candidates, summary):
    save_json(reports / 'REPORT.json', summary)
    with (reports / 'ITEMS.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps({k: v for k, v in row.items() if k != 'target_label_text'}, ensure_ascii=False) + '\n')
    (reports / 'BAO_CAO.txt').write_text(
        'KET QUA LOC DATASET 5 HANH VI\n'
        f'Source: {source}\nMode: {summary["mode"]}\nScanned: {len(rows)}\nCandidates: {len(candidates)}\n'
        f'Status: {summary["status_counts"]}\nBoxes: {summary["candidate_boxes_by_class"]}\n'
        'Nguon giu nguyen. Validation/test giu vai tro cu; unsplit khong tu chuyen thanh train.\n'
        'Chi loc ky thuat va quy doi ID theo mapping. KHONG tu hieu hanh vi, sua bbox dau thanh than, '
        'hay xac nhan quy uoc trai/phai. Tat ca dau ra can duyet, approved=false, training_ready=false.\n'
        'Anh co class chua quy doi: cach ly ca anh. Chi bo dong class khi mapping ghi ignore ro rang.\n'
        'dHash la ung vien gan trung, khong chung minh cung buoi quay. Xem ITEMS.jsonl va NEAR_DUPLICATES.jsonl.\n'
        'ZIP duoc giai nen rieng trong _extracted_source tren E; khong xoa ZIP/du lieu goc.\n',
        encoding='utf-8',
    )


def _build_clean_summary(
    source, source_hash, output, names, mapping, mapping_path, mapping_hash,
    rows, candidates, orphan, rewrites, execute, duplicate_info,
):
    boxes = Counter()
    for row in candidates:
        boxes.update(row['target_boxes_by_class'])
    return {
        'completed': True, 'mode': 'export_candidates' if execute else 'audit_only',
        'source': str(source), 'source_zip_sha256': source_hash, 'output': str(output),
        'source_names': names, 'target_names': list(NAMES), 'mapping': mapping,
        'mapping_file': str(mapping_path) if mapping_path else None, 'mapping_sha256': mapping_hash,
        'images_scanned': len(rows), 'candidate_images': len(candidates),
        'status_counts': dict(Counter(r['status'] for r in rows)),
        'candidate_images_by_split': dict(Counter(r['split'] for r in candidates)),
        'candidate_boxes_by_class': {name: boxes[name] for name in NAMES},
        'missing_target_classes': [name for name in NAMES if not boxes[name]],
        'unreferenced_labels': len(orphan), 'path_rewrites': rewrites,
        'source_modified': False, 'training_started': False, 'training_ready': False,
        'visual_review_performed': False, 'independent_test_verified': False, **duplicate_info,
    }


def clean(source, *, output_parent=None, mapping_path=None, yaml_hint=None, execute=False, radius=6):
    source = on_e(source)
    if not source.exists() or (source.is_file() and source.suffix.lower() != '.zip'):
        raise ValueError('Input must be a local E: YOLO dataset directory or ZIP')
    parent = on_e(output_parent or CLEAN_DATASETS_DIR / 'incoming_filtered')
    if not parent.is_relative_to(CLEAN_DATASETS_DIR):
        raise ValueError('Output must be under 04_datasets/clean')
    if source.is_dir() and (parent.is_relative_to(source) or source.is_relative_to(parent)):
        raise ValueError('Input/output trees must not overlap')
    require_number(radius, 'radius', min_val=0, max_val=8, integer=True, message='dHash radius must be an integer from 0 to 8')
    output = parent / f'filtered_{datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")}'
    output.mkdir(parents=True, exist_ok=False)
    reports = output / 'reports'
    reports.mkdir()
    source_hash = sha256(source) if source.is_file() else None
    mapping_hash = sha256(on_e(mapping_path)) if mapping_path else None
    try:
        root = source
        if source.is_file():
            root = output / '_extracted_source'
            extract_zip(source, root)
        names, entries, label_roots, metadata, rewrites = discover(root, mapping_path, yaml_hint)
        mapping = read_mapping(mapping_path, names)
        save_json(reports / 'MAPPING_TEMPLATE.json', {
            'source_names': names, 'mapping': {str(i): mapping[i] for i in range(len(names))},
            '_instructions': 'Values: exact target name, null=unresolved/quarantine, ignore=explicitly non-target. Never infer left/right convention by ID alone.',
            'target_names': list(NAMES),
        })
        meta_hash = sha256(metadata) if metadata else None
        rows = []
        for n, entry in enumerate(entries, 1):
            rows.append(inspect_entry(entry, names, mapping))
            if n % 100 == 0:
                print(f'Checked {n}/{len(entries)} images', flush=True)
        discovered_labels = {r['label'].casefold() for r in rows}
        orphan = sorted({
            str(p) for folder in label_roots if folder.exists()
            for p in folder.rglob('*.txt') if str(p.resolve()).casefold() not in discovered_labels
        })
        save_json(reports / 'UNREFERENCED_LABELS.json', orphan)
        duplicate_info = filter_duplicates(rows, historical_references(), reports, radius)
        candidates = [r for r in rows if r['status'] == 'candidate_pending_review']
        if execute:
            required_bytes = sum(Path(r['image']).stat().st_size for r in candidates) + 64 * 1024**2
            if shutil.disk_usage(output).free < required_bytes:
                raise ValueError('Insufficient E: disk space for candidate copies')
            export_candidates(rows, output, source)
        _verify_clean_inputs_unchanged(rows, metadata, meta_hash, source, source_hash, mapping_path, mapping_hash)
        summary = _build_clean_summary(
            source, source_hash, output, names, mapping, mapping_path, mapping_hash,
            rows, candidates, orphan, rewrites, execute, duplicate_info,
        )
        _write_clean_reports(reports, source, rows, candidates, summary)
        return output, summary
    except Exception as exc:
        save_json(reports / 'FAILED.json', {
            'completed': False, 'error': str(exc), 'source': str(source),
            'training_started': False, 'training_ready': False,
            'note': 'Partial output is not accepted; source data is not modified',
        })
        if isinstance(exc, (OSError, ValueError, RuntimeError, ImportError)):
            raise
        raise ValueError(f'Dataset processing failed: {exc}') from exc


def _check_candidate_image_and_boxes(image, label, idx):
    from PIL import Image
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with local_image_open(image) as im:
                exif_orientation = im.getexif().get(274, 1)
                if exif_orientation != 1:
                    return {
                        'index': idx, 'image': str(image), 'exif_orientation': exif_orientation,
                        'reason': f'non_normal_exif_orientation: {exif_orientation}; normalize in a separately approved copy before review',
                    }
                if getattr(im, 'n_frames', 1) != 1:
                    return {'index': idx, 'image': str(image), 'reason': 'animated_or_multiframe_image'}
                im.load()
                width, height = im.size
        if min(width, height) < 10:
            return {'index': idx, 'image': str(image), 'reason': 'image_too_small'}
        for _, x, y, w, h in parse_label(label):
            x1, y1 = max(0.0, (x - w / 2) * width), max(0.0, (y - h / 2) * height)
            x2, y2 = min(float(width), (x + w / 2) * width), min(float(height), (y + h / 2) * height)
            if not (0.0 <= x1 < x2 <= width and 0.0 <= y1 < y2 <= height):
                return {'index': idx, 'image': str(image), 'reason': 'degenerate_pixel_bbox'}
    except (OSError, ValueError, UnicodeError, SyntaxError, Warning) as exc:
        return {'index': idx, 'image': str(image), 'reason': f'invalid_image_or_label: {exc}'}
    return None


def _build_intake_record(raw, image, label, image_sha, label_sha):
    record = {
        'image': str(image), 'label': str(label), 'image_sha256': image_sha, 'label_sha256': label_sha,
        'dataset_id': raw['dataset_id'].strip(), 'source_id': raw['source_id'].strip(),
        'split': raw['split'].strip(), 'original_role': raw['original_role'].strip(),
        'approved': False, 'human_verified': False, 'training_accepted': False,
        'annotation_origin': 'imported_yolo_unreviewed',
        'group_id': raw['group_id'].strip() if is_nonempty_str(raw.get('group_id')) else 'unknown',
        'session_id': raw['session_id'].strip() if is_nonempty_str(raw.get('session_id')) else 'unknown',
    }
    for opt_key in ('source_image', 'source_label', 'source_label_sha256', 'original_split', 'source_dataset', 'scene_id'):
        if is_nonempty_str(raw.get(opt_key)):
            record[opt_key] = raw[opt_key].strip()
    if isinstance(raw.get('review_flags'), list):
        record['review_flags'] = sorted({flag.strip() for flag in raw['review_flags'] if is_nonempty_str(flag)})
    return record


def _verify_filtered_candidate(raw, idx, items_by_output):
    """Validate one candidate_pending_review entry for direct core.review.create_session() intake."""
    if not isinstance(raw, dict):
        return None, {'index': idx, 'image': None, 'reason': 'invalid_record_not_object'}
    if 'status' in raw and raw['status'] != 'candidate_pending_review':
        return None, {'index': idx, 'image': raw.get('image'), 'reason': f'status_not_candidate_pending_review: {raw["status"]!r}'}
    required = ('image', 'label', 'dataset_id', 'source_id', 'split', 'original_role')
    missing = [key for key in required if not is_nonempty_str(raw.get(key))]
    if missing:
        return None, {'index': idx, 'image': raw.get('image'), 'reason': f'missing_or_invalid_fields: {", ".join(missing)}'}
    try:
        image, label = on_e(raw['image']), on_e(raw['label'])
    except ValueError as exc:
        return None, {'index': idx, 'image': raw.get('image'), 'reason': f'invalid_path: {exc}'}
    if items_by_output:
        item_meta = items_by_output.get((str(image).casefold(), str(label).casefold()))
        if item_meta is not None and item_meta.get('status') != 'candidate_pending_review':
            return None, {'index': idx, 'image': str(image), 'reason': f'items_jsonl_status_not_candidate_pending_review: {item_meta.get("status")!r}'}
    if not image.is_file() or image.suffix.lower() not in EXTS:
        return None, {'index': idx, 'image': str(image), 'reason': 'missing_or_unsupported_image'}
    if not label.is_file():
        return None, {'index': idx, 'image': str(image), 'reason': 'missing_label_file'}
    actual_image_sha, actual_label_sha = sha256(image), sha256(label)
    if raw.get('image_sha256') is not None and raw.get('image_sha256') != actual_image_sha:
        return None, {'index': idx, 'image': str(image), 'reason': 'image_sha256_mismatch'}
    if raw.get('label_sha256') is not None and raw.get('label_sha256') != actual_label_sha:
        return None, {'index': idx, 'image': str(image), 'reason': 'label_sha256_mismatch'}
    skip_info = _check_candidate_image_and_boxes(image, label, idx)
    if skip_info is not None:
        return None, skip_info
    return _build_intake_record(raw, image, label, actual_image_sha, actual_label_sha), None


def _resolve_intake_output_paths(filtered, output_path):
    if output_path is None:
        return None, None
    target = inside_home(output_path)
    manifest = inside_home(target / 'review_intake_manifest.json') if target.exists() and target.is_dir() else target
    if manifest.is_relative_to(filtered):
        raise ValueError('Review intake manifest must not be written inside the filtered dataset directory')
    if manifest.exists():
        raise FileExistsError(f'Review intake manifest already exists: {manifest}')
    report = inside_home(manifest.with_name(manifest.stem + '_report.json'))
    if report.is_relative_to(filtered):
        raise ValueError('Review intake report must not be written inside the filtered dataset directory')
    if report.exists():
        raise FileExistsError(f'Review intake report already exists: {report}')
    return manifest, report


def _load_filtered_items_index(items_src):
    items_rows, items_by_output = [], {}
    if not items_src.is_file():
        return items_rows, items_by_output
    for line_no, line in enumerate(items_src.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid JSON at {items_src}:{line_no}: {exc}') from exc
        if not isinstance(item, dict):
            raise ValueError(f'Invalid item record at {items_src}:{line_no}')
        items_rows.append(item)
        if item.get('output_image') and item.get('output_label'):
            try:
                key = (str(on_e(item['output_image'])).casefold(), str(on_e(item['output_label'])).casefold())
                items_by_output[key] = item
            except ValueError:
                pass
    return items_rows, items_by_output


def _load_filtered_raw_candidates(filtered, manifest_src, items_src, items_rows, report_meta):
    if manifest_src.is_file():
        raw_rows = read_json(manifest_src)
        if not isinstance(raw_rows, list):
            raise ValueError(f'Filtered manifest.json must contain a JSON list: {manifest_src}')
        return raw_rows, 'manifest.json'
    if not items_src.is_file():
        raise FileNotFoundError(f'Filtered directory missing manifest.json and reports/ITEMS.jsonl: {filtered}')
    pending_items = [r for r in items_rows if r.get('status') == 'candidate_pending_review']
    if pending_items and not any(r.get('output_image') and r.get('output_label') for r in pending_items):
        raise ValueError(
            'Filtered directory appears to be audit_only (no exported candidate files or manifest.json); '
            're-run clean_dataset with --execute first'
        )
    source_stem = Path(report_meta['source']).stem if is_nonempty_str(report_meta.get('source')) else filtered.name
    raw_rows = []
    for item in pending_items:
        split = item.get('split')
        role = _SPLIT_TO_ROLE.get(split, 'unassigned' if is_nonempty_str(split) else None)
        raw_rows.append({
            'image': item.get('output_image'), 'label': item.get('output_label'),
            'image_sha256': item.get('image_sha256'), 'source_image': item.get('image'),
            'source_label': item.get('label'), 'source_label_sha256': item.get('source_label_sha256'),
            'original_split': item.get('original_split'), 'split': split, 'original_role': role,
            'dataset_id': filtered.name, 'source_id': source_stem, 'source_dataset': report_meta.get('source'),
            'group_id': item.get('group_id', 'unknown'), 'session_id': item.get('session_id', 'unknown'),
            'review_flags': item.get('review_flags'), 'status': item.get('status'),
        })
    return raw_rows, 'reports/ITEMS.jsonl'


def export_review_intake_manifest(filtered_dir, *, output_path=None):
    """Bridge an exported filtered_* candidate directory into a core.review.create_session() intake manifest.

    Reads candidate_pending_review records strictly read-only from filtered_dir and writes
    review_intake_manifest.json inside managed write roots (CODE_RUNS_DIR by default),
    never modifying filtered_dir or setting approved=True.
    """
    filtered = on_e(filtered_dir)
    if not filtered.is_dir():
        raise FileNotFoundError(f'Filtered dataset directory not found: {filtered}')
    explicit_manifest, explicit_report = _resolve_intake_output_paths(filtered, output_path)
    manifest_src = filtered / 'manifest.json'
    items_src = filtered / 'reports' / 'ITEMS.jsonl'
    report_src = filtered / 'reports' / 'REPORT.json'
    source_hashes = {p: sha256(p) for p in (manifest_src, items_src, report_src) if p.is_file()}
    report_meta = read_json(report_src) if report_src.is_file() else {}
    if report_meta and not isinstance(report_meta, dict):
        raise ValueError(f'Invalid REPORT.json in filtered directory: {report_src}')
    items_rows, items_by_output = _load_filtered_items_index(items_src)
    raw_rows, source_kind = _load_filtered_raw_candidates(filtered, manifest_src, items_src, items_rows, report_meta)
    valid_records, skipped = [], []
    for idx, raw in enumerate(raw_rows):
        record, skip_info = _verify_filtered_candidate(raw, idx, items_by_output)
        (skipped if skip_info is not None else valid_records).append(skip_info if skip_info is not None else record)
    if not valid_records:
        sample_reasons = '; '.join(s['reason'] for s in skipped[:3]) if skipped else '0 candidate records'
        raise ValueError(
            f'No reviewable candidate_pending_review records found in {filtered} '
            f'(seen={len(raw_rows)}, skipped={len(skipped)}; {sample_reasons})'
        )
    if len({r['dataset_id'] for r in valid_records}) != 1:
        raise ValueError('One dataset_id per review intake manifest; refusing to merge multiple datasets')
    if explicit_manifest is not None:
        manifest_out, report_out = explicit_manifest, explicit_report
    else:
        run_dir = new_run('review_intake')
        manifest_out, report_out = run_dir / 'review_intake_manifest.json', run_dir / 'REVIEW_INTAKE_REPORT.json'
    write_json(manifest_out, valid_records)
    for src_file, expected_hash in source_hashes.items():
        if sha256(src_file) != expected_hash:
            raise RuntimeError(f'Filtered source metadata changed during review bridge export: {src_file}')
    report = {
        'schema_version': 1, 'completed': True, 'filtered_dir': str(filtered), 'source_file': source_kind,
        'manifest_path': str(manifest_out), 'manifest_sha256': sha256(manifest_out), 'report_path': str(report_out),
        'dataset_id': valid_records[0]['dataset_id'], 'total_candidates_seen': len(raw_rows),
        'exported_candidates': len(valid_records), 'skipped_count': len(skipped), 'skipped': skipped,
        'exported_by_split': dict(Counter(r['split'] for r in valid_records)),
        'source_modified': False, 'approved': False, 'training_accepted': False,
        'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    write_json(report_out, report)
    return manifest_out, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--source', help='E: folder or ZIP in YOLO detection format')
    mode.add_argument('--export-review-manifest', metavar='FILTERED_DIR',
                      help='Read an exported filtered_* directory and write review_intake_manifest.json for core.review.create_session')
    parser.add_argument('--mapping', help='JSON bound to exact source_names; null quarantines, ignore explicitly drops non-target class')
    parser.add_argument('--yaml', help='Relative YAML path inside input/archive when multiple datasets are present')
    parser.add_argument('--output-parent', help='New run parent under 04_datasets/clean (default incoming_filtered)')
    parser.add_argument('--near-radius', type=int, default=6, help='dHash candidate radius 0..8; default 6')
    parser.add_argument('--execute', action='store_true', help='Export pending-review copies; never trains or approves labels')
    parser.add_argument('--output', help='Optional output path inside managed write roots for --export-review-manifest (default: new run under 01_code/outputs)')
    args = parser.parse_args(argv)
    if args.export_review_manifest:
        if args.mapping or args.yaml or args.output_parent or args.execute:
            parser.error('--export-review-manifest cannot be combined with --mapping, --yaml, --output-parent, or --execute')
        manifest_path, report = export_review_intake_manifest(args.export_review_manifest, output_path=args.output)
        print(f'Review intake manifest: {manifest_path}', flush=True)
        print(f'Exported: {report["exported_candidates"]}/{report["total_candidates_seen"]}; skipped={report["skipped_count"]}; approved=False; training_accepted=False', flush=True)
        print(f'Report: {report["report_path"]}', flush=True)
        return 0
    if args.output:
        parser.error('--output is only valid with --export-review-manifest')
    output, result = clean(
        args.source, output_parent=args.output_parent, mapping_path=args.mapping,
        yaml_hint=args.yaml, execute=args.execute, radius=args.near_radius,
    )
    print(f'Output: {output}', flush=True)
    print(f'Candidates: {result["candidate_images"]}/{result["images_scanned"]}; training_ready=False', flush=True)
    return 0 if result['candidate_images'] else 2


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
