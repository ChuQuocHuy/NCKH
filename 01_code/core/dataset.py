"""Read-only YOLO checks, paired-file audit and provenance-aware preparation plans."""
from pathlib import Path
from collections import Counter, defaultdict
import math
from core.runtime import HOME, CLEAN_DATASETS_DIR, NAMES, on_e, read_json, sha256, check_names, load_config
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
VALIDATION_ROLES = {'val', 'valid', 'validation', 'test'}

def load_yaml(path):
    import yaml
    p = on_e(path)
    try:
        data = yaml.safe_load(p.read_text(encoding='utf-8-sig'))
    except yaml.YAMLError as exc:
        raise ValueError(f'Invalid dataset YAML: {p}: {exc}') from exc
    if not isinstance(data, dict):
        raise ValueError('Dataset YAML must be a mapping')
    if 'download' in data:
        raise ValueError('Dataset download directives prohibited, even when empty')
    check_names(data.get('names'))
    if type(data.get('nc', 5)) is not int or data.get('nc', 5) != len(NAMES):
        raise ValueError('Dataset must declare exactly five classes')
    base = Path(data.get('path') or p.parent)
    return data, on_e(base if base.is_absolute() else p.parent / base)

def split_inputs(data_yaml, split):
    data, base = load_yaml(data_yaml)
    values = data.get(split)
    if values is None or values == '':
        return [], set()
    if not isinstance(values, (str, list)):
        raise ValueError(f'Invalid dataset split: {split}')
    images, label_roots = [], set()
    for value in values if isinstance(values, list) else [values]:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Invalid path in split {split}')
        p = on_e(Path(value) if Path(value).is_absolute() else base / value)
        if p.is_dir():
            current = sorted(on_e(q) for q in p.rglob('*') if q.is_file() and q.suffix.lower() in EXTS)
            try:
                label_roots.add(label_path(p / '_placeholder_.jpg').parent)
            except ValueError:
                raise ValueError(f'Expected an images/ directory: {p}')
        elif p.is_file() and p.suffix.lower() == '.txt':
            current = [on_e(Path(s.strip()) if Path(s.strip()).is_absolute() else p.parent / s.strip())
                       for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
        elif p.is_file() and p.suffix.lower() in EXTS:
            current = [p]
        else:
            raise FileNotFoundError(p)
        for image in current:
            label_roots.add(label_path(image).parent)
        images.extend(current)
    return images, label_roots

def images_in_split(data_yaml, split):
    return split_inputs(data_yaml, split)[0]

def label_path(image):
    parts = list(on_e(image).parts)
    positions = [i for i, part in enumerate(parts) if part.casefold() == 'images']
    if not positions:
        raise ValueError('Use YOLO images/ and labels/ directories')
    parts[positions[-1]] = 'labels'
    return on_e(Path(*parts).with_suffix('.txt'))


def parse_label(path):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f'{path}:{line_no}: requires class cx cy w h; polygons rejected')
        try:
            c = int(fields[0])
            x, y, w, h = map(float, fields[1:])
        except ValueError:
            raise ValueError(f'{path}:{line_no}: invalid class/coordinates')
        if c not in range(5) or not all((math.isfinite(v) for v in (x, y, w, h))):
            raise ValueError(f'{path}:{line_no}: ID/non-finite coordinates')
        if not (0 <= x <= 1 and 0 <= y <= 1 and (0 < w <= 1) and (0 < h <= 1)):
            raise ValueError(f'{path}:{line_no}: normalized values outside range')
        if min(x - w / 2, y - h / 2) < -1e-06 or max(x + w / 2, y + h / 2) > 1 + 1e-06:
            raise ValueError(f'{path}:{line_no}: bbox beyond image')
        row = (c, x, y, w, h)
        if row in rows:
            raise ValueError(f'{path}:{line_no}: duplicate bbox')
        rows.append(row)
    return rows

def local_image_open(path):
    from PIL import Image
    import sys
    patches = sys.modules.get('ultralytics.utils.patches')
    return getattr(patches, '_image_open', Image.open)(path)


def descriptor(path):
    from PIL import Image, ImageOps
    with local_image_open(path) as src:
        src.load()
        im = ImageOps.exif_transpose(src).convert('RGB')
        size = im.size
        hashes = []
        for view in (im, ImageOps.mirror(im)):
            v = list(view.convert('L').resize((9, 8), Image.Resampling.LANCZOS).get_flattened_data())
            h = 0
            for y in range(8):
                for x in range(8):
                    h = h << 1 | int(v[y * 9 + x] > v[y * 9 + x + 1])
            hashes.append(h)
    if min(size) < 10:
        raise ValueError('Image too small')
    return (size, hashes)

class _BKTree:
    """Adapted from kiem_tra_gan_trung.py; exact Hamming-radius search."""

    def __init__(self):
        self.root = None

    def add(self, value, index):
        if self.root is None:
            self.root = [value, [index], {}]
            return
        node = self.root
        while True:
            d = (value ^ node[0]).bit_count()
            if d == 0:
                node[1].append(index)
                return
            if d not in node[2]:
                node[2][d] = [value, [index], {}]
                return
            node = node[2][d]

    def search(self, value, radius):
        stack = [self.root] if self.root else []
        out = []
        while stack:
            node = stack.pop()
            d = (value ^ node[0]).bit_count()
            if d <= radius:
                out.extend(((i, d) for i in node[1]))
            stack.extend((child for edge, child in node[2].items() if d - radius <= edge <= d + radius))
        return out


def orphan_labels(label_roots):
    missing = []
    for labels in sorted(label_roots):
        if not labels.is_dir():
            continue
        images = labels.with_name('images')
        stems = {q.stem.casefold() for q in images.iterdir() if q.is_file() and q.suffix.lower() in EXTS} if images.is_dir() else set()
        for label in sorted(labels.rglob('*.txt')):
            relative = label.relative_to(labels)
            corresponding = images / relative.parent
            available = stems if relative.parent == Path('.') else {q.stem.casefold() for q in corresponding.iterdir() if q.is_file() and q.suffix.lower() in EXTS} if corresponding.is_dir() else set()
            if label.stem.casefold() not in available:
                missing.append({'label': str(label), 'error': 'orphan_label: label has no corresponding image'})
    return missing

def validate(data_yaml, splits=None):
    data, _ = load_yaml(data_yaml)
    splits = list(dict.fromkeys(splits or [s for s in ('train', 'val', 'test') if data.get(s)]))
    if not splits or any(s not in ('train', 'val', 'test') for s in splits):
        raise ValueError('At least one valid split is required')
    errors, records, duplicates, near = [], [], [], []
    counts, seen_paths = {}, {}
    hash_index, label_roots = defaultdict(list), set()
    tree, near_total = _BKTree(), 0
    for split in splits:
        images, roots = split_inputs(data_yaml, split)
        label_roots.update(roots)
        counter, empty = Counter(), 0
        if not images:
            errors.append({'split': split, 'error': 'empty split'})
        for image in images:
            record = {'image': str(image), 'split': split}
            index = len(records)
            records.append(record)
            key = str(image).casefold()
            if key in seen_paths:
                errors.append({'image': str(image), 'error': 'repeated_path', 'first_split': seen_paths[key], 'split': split})
            seen_paths[key] = split
            try:
                h = sha256(image)
                record['image_sha256'] = h
                for j in hash_index[h]:
                    duplicates.append({'a': records[j]['image'], 'b': str(image), 'a_split': records[j]['split'], 'b_split': split})
                    if records[j]['split'] != split:
                        errors.append({'image': str(image), 'error': 'exact cross-split leak', 'split': split})
                hash_index[h].append(index)
                size, dh = descriptor(image)
                label = label_path(image)
                if not label.is_file():
                    raise ValueError('missing_label: image has no annotation file')
                rows = parse_label(label)
                record.update(label=str(label), label_sha256=sha256(label), size=size,
                              dhash=f'{dh[0]:016x}', mirror_dhash=f'{dh[1]:016x}', boxes=len(rows))
                counter.update(row[0] for row in rows)
                empty += not rows
                candidates = {}
                for view in dh:
                    for j, distance in tree.search(view, 6):
                        if records[j]['split'] != split:
                            candidates[j] = min(distance, candidates.get(j, 65))
                for j, distance in candidates.items():
                    near_total += 1
                    if len(near) < 1000:
                        near.append({'a': records[j]['image'], 'b': str(image), 'distance': distance, 'review_required': True})
                tree.add(dh[0], index)
            except (OSError, ValueError, UnicodeError) as exc:
                errors.append({'image': str(image), 'split': split, 'error': str(exc)})
        counts[split] = {'requested_images': len(images), 'boxes_by_class': {name: counter[c] for c, name in enumerate(NAMES)}, 'empty_labels': empty}
    errors.extend(orphan_labels(label_roots))
    return {'technical_passed': not errors, 'training_ready': False, 'scene_groups_verified': False,
            'visual_review_verified': False, 'near_duplicate_cross_split_candidates': near_total,
            'near_candidates_truncated': near_total > len(near), 'near_candidates': near,
            'exact_duplicate_pairs': duplicates, 'errors': errors, 'splits': counts, 'records': records,
            'policy': 'Read-only: no correction/deletion. Technical pass is not approval to train.'}

def require_clean_dataset(data_yaml):
    data, base = load_yaml(data_yaml)
    if not base.is_relative_to(CLEAN_DATASETS_DIR):
        raise ValueError('Evaluate/train copies inside 04_datasets/clean to contain labels.cache')
    for split in ('train', 'val', 'test'):
        for image in images_in_split(data_yaml, split):
            if not image.is_relative_to(CLEAN_DATASETS_DIR) or not label_path(image).is_relative_to(CLEAN_DATASETS_DIR):
                raise ValueError('Dataset references original/external files')
    return data

def reserved_validation_hashes():
    from core.provenance import protected_hashes
    return protected_hashes()


def path_is_validation(path):
    return any(part.casefold() in VALIDATION_ROLES for part in on_e(path).parts[:-1])

def preparation_plan(manifest_path):
    rows = read_json(manifest_path)
    if not isinstance(rows, list) or not rows:
        raise ValueError('Nonempty manifest list required')
    groups, hashes, datasets, plan = defaultdict(set), set(), set(), []
    sessions = defaultdict(set)
    reserve = None
    for r in rows:
        if not isinstance(r, dict) or r.get('approved') is not True:
            raise ValueError('Every record needs approved=true')
        for key in ('image', 'label', 'split', 'group_id', 'dataset_id', 'original_role', 'image_sha256', 'label_sha256'):
            if not isinstance(r.get(key), str) or not r[key].strip():
                raise ValueError(f'Missing/invalid {key}')
        split = r['split']
        if split not in ('train', 'val', 'test') or r['original_role'] not in {'train_candidate', 'validation', 'test'}:
            raise ValueError('Invalid split or original role')
        image, label = on_e(r['image']), on_e(r['label'])
        if split == 'train':
            source_paths = [r[k] for k in ('image', 'label', 'source_image', 'original_source_image') if r.get(k)]
            if r['original_role'] != 'train_candidate' or str(r.get('original_split', '')).casefold() in VALIDATION_ROLES or any(path_is_validation(p) for p in source_paths):
                raise ValueError('Validation/test provenance cannot be reassigned to train')
        if r.get('review_decision'):
            from core.review import verify_review_record
            verify_review_record(r)
        elif r.get('annotation_origin') in {'automatic_prediction', 'imported_yolo_unreviewed', 'prediction', 'model'}:
            raise ValueError('Automatic/imported labels require explicit human review, not approved=true alone')
        elif label_path(image) != label:
            raise ValueError('Label must correspond to the image stem in labels/')
        if sha256(image) != r['image_sha256'] or sha256(label) != r['label_sha256']:
            raise ValueError('Manifest hash mismatch')
        parse_label(label)
        descriptor(image)
        if split == 'train':
            if reserve is None:
                reserve = reserved_validation_hashes()
            from core.provenance import protection_matches
            if r['image_sha256'] in reserve or r.get('sha256_source_image') in reserve or protection_matches(r):
                raise ValueError('Reserved validation/test image cannot train, even after rename/copy')
        if r['image_sha256'] in hashes:
            raise ValueError('Duplicate image hash in manifest; do not multiply samples')
        hashes.add(r['image_sha256'])
        groups[r['group_id']].add(split)
        for key in ('session_id', 'scene_id'):
            if r.get(key):
                sessions[(r.get('source_id'), key, r[key])].add(split)
        datasets.add(r['dataset_id'])
        plan.append(dict(r))
    if len(datasets) != 1:
        raise ValueError('Automatic merging across dataset versions disabled')
    if any(len(v) > 1 for v in sessions.values()):
        raise ValueError('Session/scene provenance spans splits')
    if any(len(v) > 1 for v in groups.values()):
        raise ValueError('Scene group spans splits')
    return {'mode': 'plan_only', 'copy_performed': False, 'training_ready': False, 'training_started': False,
            'dataset_id': next(iter(datasets)), 'records': plan,
            'review_ledger_verified': all(bool(r.get('review_decision')) for r in plan),
            'remaining_checks': ['scene/near-duplicate visual review', 'independent final test', 'permission to materialize/train']}

def training_data_gate(data_yaml):
    _, base = load_yaml(data_yaml)
    require_clean_dataset(data_yaml)
    audit = validate(data_yaml)
    if not audit['technical_passed'] or audit['near_duplicate_cross_split_candidates'] or audit['exact_duplicate_pairs']:
        raise ValueError('Training requires valid pairs and no unresolved duplicate/leakage candidates')
    for split in ('train', 'val'):
        counts = audit['splits'].get(split, {}).get('boxes_by_class', {})
        if any(counts.get(name, 0) == 0 for name in NAMES):
            raise ValueError('Both train and validation must cover all five classes')
    manifest = base / 'manifest.json'
    plan = preparation_plan(manifest)
    if not plan.get('review_ledger_verified'):
        raise ValueError('Human review ledger required before future training; declared approval alone is plan-only')
    expected = {(str(on_e(r['image'])).casefold(), r['split']) for r in plan['records']}
    actual = {(r['image'].casefold(), r['split']) for r in audit['records']}
    if expected != actual:
        raise ValueError('Reviewed manifest and dataset split lists differ')
    frozen = {str(on_e(data_yaml)): sha256(on_e(data_yaml)), str(manifest): sha256(manifest)}
    for r in plan['records']:
        frozen[r['image']] = r['image_sha256']
        frozen[r['label']] = r['label_sha256']
    return {'passed': True, 'frozen_inputs': frozen, 'scope': 'declared approval + technical checks; human review remains required'}
