"""AST audit: never import or execute the old scripts."""
import ast
from collections import defaultdict
import hashlib
from core.runtime import REPORTS_DIR, on_e, read_json, sha256

_SIDE_EFFECT_METHODS = frozenset({
    'write_text', 'write_bytes', 'dump', 'save', 'copy', 'copy2', 'copyfile',
    'move', 'replace', 'rename', 'unlink', 'remove', 'rmtree', 'train', 'val',
})
_WRITE_OPEN_MODES = frozenset({'w', 'wb', 'a', 'ab', 'x', 'xb', 'r+'})


def _is_write_call(node, method):
    return method in _SIDE_EFFECT_METHODS or (
        method == 'open' and any(
            isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value in _WRITE_OPEN_MODES
            for arg in node.args
        )
    )


def inspect_project(root):
    root = on_e(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    records, errors, groups = [], [], defaultdict(list)
    historical = REPORTS_DIR / 'CODE_AUDIT_DETAILS.json'
    categories = {r['file']: r['category'] for r in read_json(historical)['files']} if historical.is_file() else {}
    for path in sorted(root.glob('*.py')):
        try:
            src = path.read_text(encoding='utf-8-sig')
            tree = ast.parse(src)
        except (OSError, SyntaxError, UnicodeError) as exc:
            errors.append({'file': str(path), 'error': str(exc)})
            continue
        effects = []
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                clone = ast.parse(ast.unparse(node)).body[0]
                clone.name = '_fn'
                if clone.body and isinstance(clone.body[0], ast.Expr) and isinstance(clone.body[0].value, ast.Constant) and isinstance(clone.body[0].value.value, str):
                    clone.body = clone.body[1:]
                key = hashlib.sha256(ast.dump(clone, include_attributes=False).encode()).hexdigest()
                groups[key].append({'file': path.name, 'function': node.name, 'line': node.lineno})
            if isinstance(node, ast.Call):
                name = ast.unparse(node.func)
                if _is_write_call(node, name.rsplit('.', 1)[-1]):
                    effects.append({'line': node.lineno, 'call': name, 'expression': ast.get_source_segment(src, node)})
        records.append({
            'file': str(path), 'sha256': sha256(path), 'lines': len(src.splitlines()),
            'category': categories.get(path.name, 'Chưa phân loại'), 'effects': effects,
        })
    return {
        'root': str(root), 'count': len(records), 'files': records,
        'duplicate_functions': [v for v in groups.values() if len({x['file'] for x in v}) > 1],
        'mode': 'static_read_only', 'errors': errors,
        'historical_report': str(REPORTS_DIR / 'BAO_CAO_KIEM_TOAN_CODE.md'),
    }
