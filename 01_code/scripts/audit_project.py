"""Refresh an AST inventory into a new report; inspected code is never imported."""
import argparse
from core.runtime import HOME, run_cli, write_json, new_run, on_e
from core.audit import inspect_project

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=str(HOME / 'core'))
    args = parser.parse_args(argv)
    result = inspect_project(on_e(args.root))
    run = new_run('audit')
    write_json(run / 'audit.json', result)
    print(f'Read {result["count"]} files. {run / "audit.json"}')
    return 0 if not result.get('errors') else 2

if __name__ == '__main__':
    raise SystemExit(run_cli(main))
