"""Check pinned metadata; optionally probe a NEW isolated env using offline pip dry-run."""
import argparse
from core.runtime import run_cli,new_run,write_json
from core.environment import check_environment,isolated_recreation_check

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--recreate-check',action='store_true');p.add_argument('--wheelhouse')
    p.add_argument('--profile',choices=['data','gui','full'],default='full')
    a=p.parse_args(argv);result=check_environment(a.profile);run=new_run('environment_metadata');write_json(run/'result.json',result)
    print(f'Metadata passed: {result["metadata_passed"]}. {run / "result.json"}')
    if a.recreate_check:
        target,probe=isolated_recreation_check(a.wheelhouse)
        print(f'Offline wheel resolution: {probe["offline_wheel_resolution_passed"]}; no installation. {target}')
    return 0 if result['metadata_passed'] else 2

if __name__=='__main__':raise SystemExit(run_cli(main))
