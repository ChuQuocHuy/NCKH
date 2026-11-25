"""CPU model-selection validation only; never present these metrics as final test."""
from core.runtime import NAMES, load_config, on_e, sha256, write_json, new_run, offline
from core.dataset import require_clean_dataset, validate
from core.models import load_model

def evaluate(data_yaml, weights=None):
    data_yaml = on_e(data_yaml)
    require_clean_dataset(data_yaml)
    audit = validate(data_yaml)
    if not audit['technical_passed']:
        raise ValueError('Dataset failed pair/label/leakage integrity checks')
    counts = audit['splits'].get('val', {}).get('boxes_by_class', {})
    if any(counts.get(name, 0) == 0 for name in NAMES):
        raise ValueError('Validation must cover all five classes')
    cfg = load_config('evaluation')
    model, path = load_model(weights)
    run = new_run('evaluate')
    frozen = {str(data_yaml): sha256(data_yaml)}
    for row in audit['records']:
        frozen[row['image']] = row['image_sha256']
        frozen[row['label']] = row['label_sha256']
    with offline():
        metrics = model.val(data=str(data_yaml), project=str(run), name='metrics', exist_ok=False, **cfg)
    changed = [p for p, expected in frozen.items() if sha256(p) != expected]
    if changed:
        raise RuntimeError(f'Evaluation changed frozen inputs: {changed}')
    actual = [int(c) for c in metrics.box.ap_class_index]
    if actual != list(range(len(NAMES))):
        raise ValueError('Validation metric classes do not match 0..4')
    per_class = []
    for index, cid in enumerate(actual):
        precision, recall, ap50, ap95 = map(float, metrics.box.class_result(index))
        per_class.append({'id': cid, 'name': NAMES[cid], 'precision': precision,
                          'recall': recall, 'mAP50': ap50, 'mAP50_95': ap95})
    result = {'checkpoint': str(path), 'sha256': sha256(path), 'data_yaml': str(data_yaml),
              'scope': 'model-selection validation; NOT independent test', 'independent_test': False,
              'precision': float(metrics.box.mp), 'recall': float(metrics.box.mr),
              'mAP50': float(metrics.box.map50), 'mAP50_95': float(metrics.box.map),
              'per_class': per_class, 'config': cfg, 'training_started': False,
              'near_duplicate_cross_split_candidates': audit['near_duplicate_cross_split_candidates'],
              'records': audit['records']}
    write_json(run / 'result.json', result)
    return run, result
