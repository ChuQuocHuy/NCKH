"""Evaluate registered five-class weights on model-selection validation or independent final test."""
import argparse
from core.runtime import run_cli
from core.evaluation import evaluate

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--weights')
    parser.add_argument(
        '--independent-test',
        action='store_true',
        help='Evaluate isolated five-class test split with zero train/val and history_catalog_v1 overlap',
    )
    args = parser.parse_args(argv)
    if args.independent_test:
        run, result = evaluate(args.data, args.weights, independent_test=True)
    else:
        run, result = evaluate(args.data, args.weights)
    scope_label = 'independent final test' if args.independent_test else 'validation only'
    print(f'mAP50={result["mAP50"]:.6f}; mAP50-95={result["mAP50_95"]:.6f}; {scope_label}. {run / "result.json"}')

if __name__ == '__main__':
    raise SystemExit(run_cli(main))
