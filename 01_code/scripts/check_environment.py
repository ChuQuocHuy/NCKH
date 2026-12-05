"""Check pinned metadata; optionally probe a NEW isolated env using offline pip dry-run."""
import argparse
from core.environment import check_environment, isolated_recreation_check
from core.runtime import new_run, on_e, run_cli, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recreate-check', action='store_true')
    parser.add_argument('--wheelhouse')
    parser.add_argument('--profile', choices=['data', 'gui', 'full'], default='full')
    args = parser.parse_args(argv)
    if args.wheelhouse is not None:
        on_e(args.wheelhouse)
    result = check_environment(args.profile)
    run = new_run('environment_metadata')
    write_json(run / 'result.json', result)
    print(f'Metadata passed: {result["metadata_passed"]}. {run / "result.json"}')
    if args.recreate_check:
        target, probe = isolated_recreation_check(args.wheelhouse)
        print(f'Offline wheel resolution: {probe["offline_wheel_resolution_passed"]}; no installation. {target}')
    return 0 if result['metadata_passed'] else 2


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
