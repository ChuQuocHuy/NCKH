"""Validate a reviewed manifest and write a plan only; no copy, merge or split changes."""
import argparse
from core.runtime import run_cli, write_json, new_run
from core.dataset import preparation_plan

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--execute', action='store_true', help='Disabled in this phase')
    args = parser.parse_args(argv)
    if args.execute:
        parser.error('Dataset materialization is locked; this phase only writes plans')
    result = preparation_plan(args.manifest)
    run = new_run('prepare_plan')
    write_json(run / 'plan.json', result)
    print(run / 'plan.json')

if __name__ == '__main__':
    raise SystemExit(run_cli(main))
