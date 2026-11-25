"""AST audit: never import or execute the old scripts."""
from pathlib import Path
import ast, hashlib, json
from collections import defaultdict
from core.runtime import HOME, REPORTS_DIR, sha256, on_e

def inspect_project(root):
    root = on_e(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    records = []
    groups = defaultdict(list)
    historical = REPORTS_DIR / 'CODE_AUDIT_DETAILS.json'
    categories = {r['file']: r['category'] for r in json.loads(historical.read_text(encoding='utf-8'))['files']} if historical.is_file() else {}
    errors = []
    for p in sorted(root.glob('*.py')):
        try:
            src = p.read_text(encoding='utf-8-sig')
            tree = ast.parse(src)
        except (OSError, SyntaxError, UnicodeError) as exc:
            errors.append({'file': str(p), 'error': str(exc)})
            continue
        effects = []
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                clone = ast.parse(ast.unparse(n)).body[0]
                clone.name = '_fn'
                if clone.body and isinstance(clone.body[0], ast.Expr) and isinstance(clone.body[0].value, ast.Constant) and isinstance(clone.body[0].value.value, str):
                    clone.body = clone.body[1:]
                key = hashlib.sha256(ast.dump(clone, include_attributes=False).encode()).hexdigest()
                groups[key].append({'file': p.name, 'function': n.name, 'line': n.lineno})
            if isinstance(n, ast.Call):
                name = ast.unparse(n.func)
                method = name.rsplit('.', 1)[-1]
                if method in {'write_text', 'write_bytes', 'dump', 'save', 'copy', 'copy2', 'copyfile', 'move', 'replace', 'rename', 'unlink', 'remove', 'rmtree', 'train', 'val'} or (method == 'open' and any((isinstance(a, ast.Constant) and isinstance(a.value, str) and (a.value in ('w', 'wb', 'a', 'ab', 'x', 'xb', 'r+')) for a in n.args))):
                    effects.append({'line': n.lineno, 'call': name, 'expression': ast.get_source_segment(src, n)})
        records.append({'file': str(p), 'sha256': sha256(p), 'lines': len(src.splitlines()), 'category': categories.get(p.name, 'Chưa phân loại'), 'effects': effects})
    return {'root': str(root), 'count': len(records), 'files': records, 'duplicate_functions': [v for v in groups.values() if len({x['file'] for x in v}) > 1], 'mode': 'static_read_only', 'errors': errors, 'historical_report': str(REPORTS_DIR / 'BAO_CAO_KIEM_TOAN_CODE.md')}
