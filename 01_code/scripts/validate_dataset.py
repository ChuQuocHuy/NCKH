"""Read-only image/label, class/bbox and cross-split duplicate checks."""
import argparse
from core.runtime import run_cli, write_json, new_run, on_e
from core.dataset import validate

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--split', action='append', choices=['train', 'val', 'test'])
    args = parser.parse_args(argv)
    result = validate(on_e(args.data), args.split)
    run = new_run('validate')
    write_json(run / 'validation.json', result)
    print(f'Technical checks: {result["technical_passed"]}; training ready: False. {run / "validation.json"}')
    return 0 if result['technical_passed'] else 2

if __name__ == '__main__':
    raise SystemExit(run_cli(main))
