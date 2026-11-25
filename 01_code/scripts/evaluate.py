"""Evaluate registered five-class weights on model-selection validation only."""
import argparse
from core.runtime import run_cli
from core.evaluation import evaluate

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--weights')
    args = parser.parse_args(argv)
    run, result = evaluate(args.data, args.weights)
    print(f'mAP50={result["mAP50"]:.6f}; mAP50-95={result["mAP50_95"]:.6f}; validation only. {run / "result.json"}')

if __name__ == '__main__':
    raise SystemExit(run_cli(main))
