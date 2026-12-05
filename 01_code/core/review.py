"""Unified five-behavior review: frozen sources, immutable revisions, explicit approval.
Reuses bounds/whole-image confirmation from the former relabel/editor tools,
dataset.parse_label/descriptor/BK-tree, and contact-sheet sampling ideas.
No legacy module is imported. Review artifacts are not a materialized dataset.
"""
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import textwrap
import uuid
from core import dataset as _dataset
from core.dataset import EXTS, _BKTree, descriptor, label_path, local_image_open, parse_label
from core.runtime import (
    CLEAN_DATASETS_DIR, NAMES, inside_home, is_finite_number, is_nonempty_str,
    new_run, on_e, read_json, require_number, sha256, write_json,
)

METADATA = ('dataset_id', 'source_id', 'session_id', 'group_id', 'split', 'original_role')


def _image(path):
    p = on_e(path)
    if not p.is_file() or p.suffix.lower() not in EXTS:
        raise ValueError('Review requires one existing local still image on E:')
    with local_image_open(p) as src:
        if src.getexif().get(274, 1) != 1:
            raise ValueError('Normalize EXIF orientation in a separately approved copy before labeling')
        src.load()
        return src.convert('RGB')


def validate_objects(objects, width, height):
    if not isinstance(objects, list):
        raise ValueError('objects must be a list')
    ids, geometry, out = set(), set(), []
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError('Invalid object record')
        cid, box, action = obj.get('class_id'), obj.get('xyxy_px'), obj.get('action', 'pending')
        oid = obj.get('object_id')
        if not is_nonempty_str(oid) or oid in ids:
            raise ValueError('Unique nonempty object_id required')
        require_number(cid, 'class_id', min_val=0, max_val=len(NAMES) - 1, integer=True, message='Class must be integer 0..4')
        if not isinstance(box, (list, tuple)) or len(box) != 4 or not all(is_finite_number(x) for x in box):
            raise ValueError('Four finite pixel coordinates required')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('BBox outside image or zero area')
        if action not in {'pending', 'keep', 'drop'}:
            raise ValueError('Object action must be pending/keep/drop')
        if action == 'drop' and not str(obj.get('reason', '')).strip():
            raise ValueError('Dropping a label requires a reason')
        key = (cid, *box)
        if action == 'keep':
            if key in geometry:
                raise ValueError('Duplicate kept bbox')
            geometry.add(key)
        ids.add(oid)
        out.append({
            'object_id': oid, 'class_id': cid, 'xyxy_px': list(map(float, box)),
            'action': action, 'reason': str(obj.get('reason', '')),
        })
    return out


def yolo_text(objects, width, height):
    rows = []
    for o in validate_objects(objects, width, height):
        if o['action'] != 'keep':
            continue
        x1, y1, x2, y2 = o['xyxy_px']
        values = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
        rows.append(f'{o["class_id"]} ' + ' '.join(format(v, '.17g') for v in values))
    return '\n'.join(rows) + ('\n' if rows else '')


def _session(path):
    root = inside_home(path)
    data = read_json(root / 'session.json')
    if data.get('schema_version') != 1 or data.get('names') != list(NAMES):
        raise ValueError('Review schema/mapping mismatch')
    return root, data


def _entry(path, item_id):
    root, data = _session(path)
    hits = [r for r in data['records'] if r['item_id'] == item_id]
    if len(hits) != 1:
        raise ValueError('Unknown review item_id')
    row = hits[0]
    if sha256(on_e(row['image'])) != row['image_sha256']:
        raise ValueError('Review source image changed')
    if row.get('source_label') and sha256(on_e(row['source_label'])) != row['source_label_sha256']:
        raise ValueError('Review source label changed')
    return root, row


def _yolo_boxes_to_pending_objects(label_file, width, height):
    objects = []
    for n, (cid, x, y, w, h) in enumerate(parse_label(label_file), 1):
        x1 = max(0.0, min(float(width), (x - w / 2.0) * width))
        y1 = max(0.0, min(float(height), (y - h / 2.0) * height))
        x2 = max(0.0, min(float(width), (x + w / 2.0) * width))
        y2 = max(0.0, min(float(height), (y + h / 2.0) * height))
        objects.append({'object_id': f'b{n:04}', 'class_id': cid, 'xyxy_px': [x1, y1, x2, y2], 'action': 'pending'})
    return objects


def create_session(manifest_path, proposals_path=None):
    rows = read_json(manifest_path)
    if not isinstance(rows, list) or not rows:
        raise ValueError('Nonempty intake manifest list required')
    predictions = {}
    if proposals_path:
        for line in on_e(proposals_path).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            key = str(on_e(p['source']))
            if p.get('frame_index', 0) != 0 or key in predictions:
                raise ValueError('Review imports still-image proposals only; extract video frames separately')
            predictions[key] = p['detections']
    records = []
    for i, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError('Invalid intake row')
        if not is_nonempty_str(raw.get('image')):
            raise ValueError('Intake image path required')
        image = on_e(raw['image'])
        width, height = _image(image).size
        ih = sha256(image)
        if raw.get('image_sha256', ih) != ih:
            raise ValueError('Intake image hash mismatch')
        label = on_e(raw['label']) if raw.get('label') else None
        objects, origin = [], 'unlabeled'
        if str(image) in predictions:
            origin = 'automatic_prediction'
            objects = [
                {'object_id': f'b{n:04}', 'class_id': box['class_id'], 'xyxy_px': box['xyxy'], 'action': 'pending'}
                for n, box in enumerate(predictions[str(image)], 1)
            ]
        elif label:
            origin = 'imported_yolo_unreviewed'
            objects = _yolo_boxes_to_pending_objects(label, width, height)
        label_sha = sha256(label) if label else None
        if label and raw.get('label_sha256', label_sha) != label_sha:
            raise ValueError('Intake label hash mismatch')
        # Keep provenance verbatim, but never trust imported approval flags.
        row = copy.deepcopy(raw)
        row.update(
            item_id=f'R{i + 1:06}', image=str(image), image_sha256=ih,
            source_label=str(label) if label else None, source_label_sha256=label_sha,
            width=width, height=height, objects=validate_objects(objects, width, height),
            annotation_origin=origin, approved=False, training_accepted=False, review_status='pending',
        )
        records.append(row)
    if len({r.get('dataset_id') for r in records}) != 1:
        raise ValueError('One dataset_id per review session; do not silently merge versions')
    run = new_run('review')
    manifest = on_e(manifest_path)
    write_json(run / 'session.json', {
        'schema_version': 1, 'names': list(NAMES), 'created_utc': datetime.now(timezone.utc).isoformat(),
        'intake_manifest': str(manifest), 'intake_manifest_sha256': sha256(manifest),
        'records': records, 'training_started': False, 'materialized': False,
    })
    return run


def latest_decision(session, item_id):
    root, _ = _entry(session, item_id)
    files = sorted((root / 'decisions' / item_id).glob('*.json'))
    last, previous = None, None
    session_sha = sha256(root / 'session.json')
    for revision, path in enumerate(files, 1):
        d = read_json(path)
        if d.get('revision') != revision or d.get('previous_sha256') != previous or d.get('session_sha256') != session_sha:
            raise ValueError('Review revision chain/session integrity failed')
        last = d
        last['_decision_path'] = str(path)
        previous = sha256(path)
    return last


def reviewed_provenance(row, decision=None, updates=None):
    """Resolve recording metadata from immutable review revisions."""
    allowed = {'session_id', 'group_id', 'scene_id', 'person_ids'}
    result = {key: row[key] for key in allowed if key in row and row[key] is not None}
    for patch in ((decision or {}).get('provenance'), updates):
        if patch is None:
            continue
        if not isinstance(patch, dict) or set(patch) - allowed:
            raise ValueError('Only recording session/group/scene/person IDs can be revised')
        for key, value in patch.items():
            if key == 'person_ids':
                if not isinstance(value, list) or any(not is_nonempty_str(v) for v in value):
                    raise ValueError('person_ids must be a list of nonempty strings')
                if len(value) != len(set(value)):
                    raise ValueError('person_ids must not repeat')
                result[key] = [v.strip() for v in value]
            else:
                if not is_nonempty_str(value):
                    raise ValueError(f'Nonempty recording metadata required: {key}')
                result[key] = value.strip()
    return result


def save_decision(
    session, item_id, objects, *, status, reviewer,
    all_people_checked=False, people_count=None, background=False, notes='', provenance=None,
):
    root, row = _entry(session, item_id)
    if status not in {'draft', 'approved', 'rejected'} or not is_nonempty_str(reviewer):
        raise ValueError('Explicit reviewer and draft/approved/rejected status required')
    previous = latest_decision(root, item_id)
    metadata = reviewed_provenance(row, previous, provenance)
    effective_row = {**row, **metadata}
    objects = validate_objects(objects, row['width'], row['height'])
    if status == 'rejected' and not notes.strip():
        raise ValueError('Rejecting an image requires a reason')
    kept = [o for o in objects if o['action'] == 'keep']
    if status == 'approved':
        count_msg = 'Explicit whole-image confirmation and matching reviewed people count required'
        if all_people_checked is not True:
            raise ValueError(count_msg)
        require_number(people_count, 'people_count', min_val=0, integer=True, message=count_msg)
        if len(kept) != people_count:
            raise ValueError(count_msg)
        if any(o['action'] == 'pending' for o in objects):
            raise ValueError('Every proposed label needs keep/drop review')
        if not kept and (background is not True or not notes.strip()):
            raise ValueError('Empty image requires explicit background approval and notes')
        for key in METADATA:
            if not is_nonempty_str(effective_row.get(key)) or effective_row[key].casefold() == 'unknown':
                raise ValueError('Verified provenance required for approval: ' + key)
    revision = 1 if previous is None else previous['revision'] + 1
    annotation = None
    if status == 'approved':
        annotation = inside_home(root / 'annotations' / item_id / f'{revision:06}.txt')
        annotation.parent.mkdir(parents=True, exist_ok=True)
        with annotation.open('x', encoding='utf-8') as f:
            f.write(yolo_text(objects, row['width'], row['height']))
        parse_label(annotation)
    decision = {
        'schema_version': 1, 'item_id': item_id, 'revision': revision, 'status': status,
        'approved': status == 'approved', 'reviewer': reviewer.strip(),
        'all_people_checked': all_people_checked is True, 'people_count': people_count,
        'background': background is True, 'notes': notes, 'objects': objects, 'provenance': metadata,
        'session': str(root), 'session_sha256': sha256(root / 'session.json'),
        'image': row['image'], 'image_sha256': row['image_sha256'],
        'source_label': row.get('source_label'), 'source_label_sha256': row.get('source_label_sha256'),
        'reviewed_label': str(annotation) if annotation else None,
        'reviewed_label_sha256': sha256(annotation) if annotation else None,
        'previous_sha256': sha256(previous['_decision_path']) if previous else None,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'training_accepted': False, 'materialized': False,
    }
    target = root / 'decisions' / item_id / f'{revision:06}.json'
    write_json(target, decision)
    return target


def _assign_unique_label_match(matched_by_item, item_id, paths, match_type, dup_label):
    if len(paths) > 1:
        raise ValueError(f'Ambiguous duplicate label files for {dup_label}: {[str(p) for p in paths]}')
    if item_id in matched_by_item:
        raise ValueError(
            f'Ambiguous multiple label files matched session item {item_id}: '
            f'{matched_by_item[item_id][0]} and {paths[0]}'
        )
    matched_by_item[item_id] = (paths[0], match_type)


def _match_yolo_label_files(records, labels_root):
    files_by_stem = {}
    for txt in sorted(on_e(p) for p in labels_root.rglob('*.txt') if p.is_file()):
        files_by_stem.setdefault(txt.stem.casefold(), []).append(txt)
    records_by_item_id, records_by_image_stem = {}, {}
    for rec in records:
        records_by_item_id[rec['item_id'].casefold()] = rec
        records_by_image_stem.setdefault(Path(rec['image']).stem.casefold(), []).append(rec)
    matched_by_item, unmatched_label_files = {}, []
    for stem_key, paths in sorted(files_by_stem.items()):
        if stem_key in records_by_item_id:
            target_rec = records_by_item_id[stem_key]
            other_hits = [r for r in records_by_image_stem.get(stem_key, []) if r['item_id'] != target_rec['item_id']]
            if other_hits:
                raise ValueError(
                    f'Ambiguous label stem {stem_key!r} matches item_id {target_rec["item_id"]} '
                    f'and image stem of {[r["item_id"] for r in other_hits]}'
                )
            _assign_unique_label_match(matched_by_item, target_rec['item_id'], paths, 'item_id', f'item {target_rec["item_id"]}')
        elif stem_key in records_by_image_stem:
            candidates = records_by_image_stem[stem_key]
            if len(candidates) > 1:
                raise ValueError(
                    f'Ambiguous image stem {stem_key!r} matches multiple session items '
                    f'{[r["item_id"] for r in candidates]}; rename label files to <item_id>.txt'
                )
            _assign_unique_label_match(matched_by_item, candidates[0]['item_id'], paths, 'image_stem', f'stem {stem_key!r}')
        else:
            unmatched_label_files.extend(str(p) for p in paths)
    return matched_by_item, unmatched_label_files


def _stage_yolo_drafts(root, records, matched_by_item):
    staged, unmatched_items = [], []
    for rec in records:
        item_id = rec['item_id']
        if item_id not in matched_by_item:
            unmatched_items.append(item_id)
            continue
        txt_path, match_type = matched_by_item[item_id]
        _, verified_row = _entry(root, item_id)
        latest_decision(root, item_id)
        label_sha = sha256(txt_path)
        width, height = verified_row['width'], verified_row['height']
        objects = _yolo_boxes_to_pending_objects(txt_path, width, height)
        staged.append((verified_row, txt_path, match_type, label_sha, validate_objects(objects, width, height)))
    return staged, unmatched_items


def _write_yolo_draft_revisions(root, staged, reviewer, notes):
    imported_entries = []
    for rec, txt_path, match_type, label_sha, validated in staged:
        if sha256(txt_path) != label_sha:
            raise RuntimeError(f'Imported YOLO label file changed during import: {txt_path}')
        decision_path = save_decision(
            root, rec['item_id'], validated, status='draft', reviewer=reviewer,
            all_people_checked=False, people_count=None, background=False, notes=notes,
        )
        if sha256(txt_path) != label_sha:
            raise RuntimeError(f'Imported YOLO label file changed after draft write: {txt_path}')
        imported_entries.append({
            'item_id': rec['item_id'], 'match_type': match_type,
            'image': rec['image'], 'image_sha256': rec['image_sha256'],
            'label_file': str(txt_path), 'label_file_sha256': label_sha,
            'box_count': len(validated), 'decision_path': str(decision_path),
            'decision_sha256': sha256(decision_path), 'status': 'draft',
            'approved': False, 'training_accepted': False,
        })
    return imported_entries


def import_yolo_drafts(session, labels_dir, *, reviewer, notes='imported_rebox_draft'):
    """Import external LabelImg/CVAT YOLO .txt boxes as immutable pending draft revisions.

    Strictly fail-closed: validates all matched files, source hashes, YOLO syntax, and pixel bounds
    before writing any decision revision. Never sets approved=True or training_accepted=True.
    """
    root, data = _session(session)
    labels_root = on_e(labels_dir)
    if not labels_root.is_dir():
        raise FileNotFoundError(f'YOLO labels directory not found: {labels_root}')
    if not is_nonempty_str(reviewer):
        raise ValueError('Explicit nonempty reviewer required for import-yolo')
    if not isinstance(notes, str):
        raise ValueError('notes must be a string')
    reviewer_clean = reviewer.strip()
    notes_clean = notes.strip() or 'imported_rebox_draft'
    matched_by_item, unmatched_label_files = _match_yolo_label_files(data['records'], labels_root)
    if not matched_by_item:
        raise ValueError(f'No matching YOLO .txt label files found in {labels_root} for session {root}')
    staged, unmatched_items = _stage_yolo_drafts(root, data['records'], matched_by_item)
    imported_entries = _write_yolo_draft_revisions(root, staged, reviewer_clean, notes_clean)
    receipt = {
        'schema_version': 1, 'session': str(root), 'session_sha256': sha256(root / 'session.json'),
        'labels_dir': str(labels_root), 'reviewer': reviewer_clean, 'notes': notes_clean,
        'status': 'draft', 'approved': False, 'training_accepted': False,
        'total_session_records': len(data['records']), 'matched_count': len(imported_entries),
        'unmatched_session_items_count': len(unmatched_items), 'unmatched_session_items': unmatched_items,
        'unmatched_label_files_count': len(unmatched_label_files),
        'unmatched_label_files': sorted(unmatched_label_files),
        'imported': imported_entries, 'created_utc': datetime.now(timezone.utc).isoformat(),
    }
    receipt_path = inside_home(root / 'imports' / f'import_{uuid.uuid4().hex}.json')
    write_json(receipt_path, receipt)
    return receipt_path, receipt


def verify_batch_record(row, receipts):
    """Verify an explicit user batch confirmation bound to exact accepted records."""
    path = inside_home(row['review_batch_file'])
    expected = row.get('review_batch_sha256')
    key = (str(path), expected)
    if key not in receipts:
        if sha256(path) != expected:
            raise ValueError('Batch confirmation SHA-256 mismatch')
        receipt = read_json(path)
        if receipt.get('schema_version') != 1 or receipt.get('names') != list(NAMES):
            raise ValueError('Batch confirmation schema/class order mismatch')
        consent = receipt.get('user_confirmation', {})
        if (
            consent.get('training_authorized') is not True
            or consent.get('approval_method') != 'explicit_user_batch_confirmation'
            or not consent.get('user_statement')
        ):
            raise ValueError('Explicit user batch confirmation required')
        accepted = receipt.get('accepted_records')
        if not isinstance(accepted, dict) or not accepted:
            raise ValueError('Empty accepted batch')
        if sum(r.get('split') == 'train' for r in accepted.values()) != consent.get('approved_image_count'):
            raise ValueError('User-approved image count differs from accepted training records')
        reference = receipt.get('frozen_validation_reference')
        validation_records = {}
        if reference:
            reference_path = on_e(reference['manifest'])
            if not reference_path.is_relative_to(CLEAN_DATASETS_DIR) or sha256(reference_path) != reference['sha256']:
                raise ValueError('Frozen validation reference changed')
            validation_records = {r['image_sha256']: r for r in read_json(reference_path)}
        receipts[key] = (receipt, validation_records)
    receipt, validation_records = receipts[key]
    snapshot = {k: v for k, v in row.items() if k not in {'review_batch_file', 'review_batch_sha256'}}
    if snapshot != receipt['accepted_records'].get(row.get('image_sha256')):
        raise ValueError('Record differs from user-confirmed batch snapshot')
    if row.get('annotation_origin') == 'user_confirmed_batch':
        if row.get('split') != 'train' or row.get('original_role') != 'train_candidate':
            raise ValueError('Batch training approval cannot reassign a held-out role')
    elif row.get('annotation_origin') == 'frozen_validation_reference':
        reference = validation_records.get(row.get('image_sha256'))
        if (
            row.get('split') != 'val'
            or row.get('original_role') != 'validation'
            or not reference
            or row.get('label_sha256') != reference.get('label_sha256')
        ):
            raise ValueError('Frozen validation sample differs from its reference')
    else:
        raise ValueError('Unsupported batch confirmation origin')
    return receipt


def verify_review_record(row):
    decision_path = inside_home(row['review_decision'])
    if sha256(decision_path) != row.get('review_decision_sha256'):
        raise ValueError('Review decision hash mismatch')
    d = read_json(decision_path)
    root, entry = _entry(d['session'], d['item_id'])
    current = latest_decision(root, d['item_id'])
    if (
        current is None
        or on_e(current['_decision_path']) != decision_path
        or d.get('status') != 'approved'
        or d.get('all_people_checked') is not True
    ):
        raise ValueError('Review approval is missing, revoked or superseded')
    entry = {**entry, **reviewed_provenance(entry, current)}
    for key in METADATA + ('scene_id', 'person_ids', 'original_source_image', 'original_split'):
        if row.get(key) != entry.get(key):
            raise ValueError('Reviewed provenance differs from exported manifest: ' + key)
    if (
        row.get('source_image') != entry.get('source_image', entry['image'])
        or row.get('sha256_source_image') != entry.get('sha256_source_image', entry['image_sha256'])
    ):
        raise ValueError('Reviewed source lineage differs from manifest')
    for key in ('source_image_sha256', 'original_source_sha256', 'sha256_source_label'):
        if row.get(key) != entry.get(key):
            raise ValueError('Reviewed source hash differs from manifest: ' + key)
    clean_root = on_e(_dataset.CLEAN_DATASETS_DIR)
    row_image, entry_image = on_e(row['image']), on_e(entry['image'])
    if row.get('image_sha256') != entry['image_sha256']:
        raise ValueError('Reviewed image mismatch')
    if row_image != entry_image and (
        not row_image.is_relative_to(clean_root)
        or not row_image.is_file()
        or sha256(row_image) != entry['image_sha256']
    ):
        raise ValueError('Reviewed image mismatch')
    label = inside_home(d['reviewed_label'])
    if not label.is_relative_to(root / 'annotations') or sha256(label) != d['reviewed_label_sha256']:
        raise ValueError('Reviewed annotation mismatch')
    row_label = on_e(row['label'])
    if row.get('label_sha256') != d['reviewed_label_sha256']:
        raise ValueError('Reviewed annotation mismatch')
    if row_label != label and (
        not row_label.is_relative_to(clean_root)
        or not row_label.is_file()
        or row_image == entry_image
        or label_path(row_image) != row_label
        or sha256(row_label) != d['reviewed_label_sha256']
    ):
        raise ValueError('Reviewed annotation mismatch')
    validate_objects(d['objects'], entry['width'], entry['height'])
    expected_yolo = yolo_text(d['objects'], entry['width'], entry['height'])
    if label.read_text(encoding='utf-8') != expected_yolo:
        raise ValueError('Reviewed objects and label text differ')
    if row_label != label and row_label.read_text(encoding='utf-8') != expected_yolo:
        raise ValueError('Reviewed objects and label text differ')
    require_number(d.get('people_count'), 'people_count', min_val=0, integer=True, message='Invalid reviewed people count')
    if d['people_count'] != sum(o['action'] == 'keep' for o in d['objects']):
        raise ValueError('Invalid reviewed people count')
    if any(o['action'] == 'pending' for o in d['objects']):
        raise ValueError('Unreviewed label in approval')
    return d


def export_manifest(session):
    root, data = _session(session)
    output = []
    for entry in data['records']:
        d = latest_decision(root, entry['item_id'])
        if d is None or d['status'] == 'draft':
            raise ValueError('All images need explicit approval/rejection before export')
        if d['status'] == 'rejected':
            continue
        row = {k: v for k, v in entry.items() if k not in {'objects', 'width', 'height', 'review_status'}}
        row.update(reviewed_provenance(entry, d))
        row.update(
            image=entry['image'], label=d['reviewed_label'],
            image_sha256=entry['image_sha256'], label_sha256=d['reviewed_label_sha256'],
            sha256_source_image=entry.get('sha256_source_image', entry['image_sha256']),
            source_image=entry.get('source_image', entry['image']),
            approved=True, training_accepted=False, annotation_origin='human_reviewed',
            review_decision=d['_decision_path'], review_decision_sha256=sha256(d['_decision_path']),
        )
        verify_review_record(row)
        output.append(row)
    if not output:
        raise ValueError('No approved images; rejected items remain in the review ledger')
    target = root / 'exports' / f'manifest_{uuid.uuid4().hex}.json'
    write_json(target, output)
    return target


def near_duplicates(session, radius=6, max_pairs=1000, include_history=True):
    require_number(radius, 'radius', min_val=0, max_val=16, integer=True, message='Invalid near-duplicate radius/limit')
    require_number(max_pairs, 'max_pairs', min_val=1, integer=True, message='Invalid near-duplicate radius/limit')
    root, data = _session(session)
    tree, references, pairs, total = _BKTree(), [], [], 0
    if include_history:
        from core.provenance import load_catalog
        for r in load_catalog()['records']:
            if r.get('dhash'):
                tree.add(int(r['dhash'], 16), len(references))
                references.append({
                    'item_id': None, 'image_sha256': r['image_sha256'],
                    'source_image': r['source_image'], 'historical': True, 'role': r['role'],
                })
    for r in data['records']:
        _entry(root, r['item_id'])
        _, hashes = descriptor(r['image'])
        matches = {}
        for value in hashes:
            for index, distance in tree.search(value, radius):
                matches[index] = min(distance, matches.get(index, 65))
        for index, distance in matches.items():
            other = references[index]
            total += 1
            if len(pairs) < max_pairs:
                pairs.append({
                    'a': other,
                    'b': {'item_id': r['item_id'], 'image_sha256': r['image_sha256'], 'source_image': r['image'], 'historical': False},
                    'hamming_distance': distance,
                    'exact_hash': other['image_sha256'] == r['image_sha256'],
                    'review_required': True,
                    'automatic_rejection': False,
                })
        tree.add(hashes[0], len(references))
        references.append({'item_id': r['item_id'], 'image_sha256': r['image_sha256'], 'source_image': r['image'], 'historical': False})
    result = {
        'total_candidates': total, 'truncated': total > len(pairs), 'radius': radius,
        'pairs': pairs, 'training_accepted': False,
        'policy': 'Candidate retrieval only, not automatic merging/deletion or proof of different sessions',
    }
    target = root / 'near_duplicates' / f'candidates_{uuid.uuid4().hex}.json'
    write_json(target, result)
    return target, result


def render_overlay(image, objects, max_size=(960, 640)):
    from PIL import ImageDraw, ImageFont
    im = _image(image)
    width, height = im.size
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=14)
    colors = ('#e63946', '#18a558', '#258bff', '#dc9300', '#b647e0')
    tags = {'keep': 'K', 'drop': 'D', 'pending': '?'}
    for o in validate_objects(objects, width, height):
        color = '#888888' if o['action'] == 'drop' else colors[o['class_id']]
        draw.rectangle(o['xyxy_px'], outline=color, width=2)
        label = f'{o["object_id"]} C{o["class_id"]} {tags[o["action"]]}'
        draw.text((o['xyxy_px'][0], max(0, o['xyxy_px'][1] - 17)), label, fill=color, font=font)
    im.thumbnail(max_size)
    return im


def contact_sheet(session, limit=20, columns=3):
    from PIL import Image, ImageDraw
    require_number(limit, 'limit', min_val=1, max_val=100, integer=True, message='Invalid contact-sheet size')
    require_number(columns, 'columns', min_val=1, max_val=6, integer=True, message='Invalid contact-sheet size')
    root, data = _session(session)
    # Round-robin across source/class buckets, rather than always taking the first N.
    buckets = {}
    for r in data['records']:
        key = (r.get('source_id'), tuple(sorted({o['class_id'] for o in r['objects']})))
        buckets.setdefault(key, []).append(r)
    selected = []
    while len(selected) < limit and any(buckets.values()):
        for queue in buckets.values():
            if queue and len(selected) < limit:
                selected.append(queue.pop(0))
    legend = textwrap.wrap(
        ' | '.join(f'{i}: {name}' for i, name in enumerate(NAMES)) + ' | K keep; D drop; ? pending',
        width=max(40, columns * 48),
    )
    body_height = ((len(selected) + columns - 1) // columns) * 300
    sheet = Image.new('RGB', (columns * 360, body_height + 18 * len(legend) + 8), '#151c24')
    draw = ImageDraw.Draw(sheet)
    for n, r in enumerate(selected):
        d = latest_decision(root, r['item_id'])
        objects = d['objects'] if d else r['objects']
        im = render_overlay(r['image'], objects, (350, 260))
        x, y = (n % columns) * 360, (n // columns) * 300
        sheet.paste(im, (x, y + 25))
        draw.text((x + 4, y + 4), f'{r["item_id"]} {d["status"] if d else "pending"}', fill='white')
    for i, line in enumerate(legend):
        draw.text((5, body_height + 3 + i * 18), line, fill='white')
    target = inside_home(root / 'previews' / f'sheet_{uuid.uuid4().hex}.png')
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('xb') as f:
        sheet.save(f, format='PNG')
    return target
