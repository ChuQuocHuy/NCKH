"""Read-only training status monitor: inspect runs, NaN/Inf losses, locks, and epoch progress."""
import argparse
import json
from core.runtime import CODE_RUNS_DIR, new_run, on_e, require_number, run_cli, write_json
from core.train_monitor import (
    DEFAULT_STALE_SECONDS, format_status_report, inspect_outputs_dir, inspect_training_run,
)


def build_parser():
    parser = argparse.ArgumentParser(
        prog='scripts.train_status',
        description='Theo doi luot train chi-doc: tien do epoch, loss NaN/Inf, lock chong chay song song va suc khoe tien trinh.',
    )
    parser.add_argument('--outputs-dir', default=str(CODE_RUNS_DIR),
                        help='Thu muc outputs can kiem tra (mac dinh: 01_code/outputs; chi doc, phai nam tren o E:)')
    parser.add_argument('--run-dir', default=None, help='Kiem tra rieng 1 thu muc train_* hoac finetune_attempt_* tren o E:')
    parser.add_argument('--stale-seconds', type=int, default=DEFAULT_STALE_SECONDS,
                        help=f'Nguong giay khong cap nhat file de danh dau interrupted (mac dinh: {DEFAULT_STALE_SECONDS})')
    parser.add_argument('--json', action='store_true', dest='as_json', help='In toan bo bao cao dang JSON ra stdout')
    parser.add_argument('--check-lock', action='store_true',
                        help='Tra ma thoat 3 neu phat hien luot train dang chay hoac lock file (dung cho script chan chay song song)')
    parser.add_argument('--strict', action='store_true',
                        help='Tra ma thoat 2 neu phat hien su co nghiem trong (loss NaN/Inf, vi pham chinh sach CPU, xung dot song song)')
    parser.add_argument('--write-report', action='store_true',
                        help='Ghi ban luu JSON vao 01_code/outputs/train_status_<timestamp>/status_report.json (mac dinh chi doc)')
    return parser


def _inspect_single_run_with_guards(run_dir, outputs_dir, stale_seconds, write_report):
    run_path = on_e(run_dir)
    run_report = inspect_training_run(run_path, stale_seconds=stale_seconds)
    # A display filter must not narrow the exclusion guard across configured & owning roots.
    guard_roots = list(dict.fromkeys((on_e(outputs_dir), run_path.parent)))
    guard_reports = [inspect_outputs_dir(root, stale_seconds=stale_seconds) for root in guard_roots]
    locks_by_path = {lock['path']: lock for report in guard_reports for lock in report.get('locks', [])}
    return {
        'schema_version': 1, 'checked_utc': run_report.get('latest_activity_utc'),
        'outputs_dir': str(run_path.parent), 'read_only': not write_report,
        'overall_state': run_report['state'], 'overall_health': run_report['health'],
        'active_run_count': 1 if run_report['state'] == 'running' else 0, 'total_runs_found': 1,
        'has_any_nonfinite_loss': run_report['has_nonfinite_loss'], 'project_training_enabled': None,
        'latest_run': run_report, 'runs': [run_report],
        'guard_scope': 'all_outputs_roots', 'guard_outputs_dirs': [str(root) for root in guard_roots],
        'guard_active_run_count': sum(report.get('active_run_count', 0) for report in guard_reports),
        'guard_process_health': [report.get('process_health') for report in guard_reports],
        'blocking_lock_or_run': bool(run_report['state'] == 'running' or any(report.get('blocking_lock_or_run') for report in guard_reports)),
        'concurrent_training_detected': any(report.get('concurrent_training_detected') for report in guard_reports),
        'locks': list(locks_by_path.values()),
        'stale_lock_count': sum(lock.get('status') == 'stale' for lock in locks_by_path.values()),
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    require_number(args.stale_seconds, '--stale-seconds', min_val=1, integer=True,
                   message='--stale-seconds must be a positive integer')
    if args.run_dir:
        summary = _inspect_single_run_with_guards(args.run_dir, args.outputs_dir, args.stale_seconds, args.write_report)
    else:
        summary = inspect_outputs_dir(on_e(args.outputs_dir), stale_seconds=args.stale_seconds)
        if args.write_report:
            summary['read_only'] = False
    if args.write_report:
        report_path = new_run('train_status') / 'status_report.json'
        write_json(report_path, summary)
        summary['report_path'] = str(report_path)
    if args.as_json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_status_report(summary))
        if args.run_dir:
            print(f"Guard scope: all outputs roots | blocks_new_training={summary['blocking_lock_or_run']}")
        if summary.get('report_path'):
            print(f"Saved report: {summary['report_path']}")
    if args.check_lock and summary.get('blocking_lock_or_run'):
        return 3
    if args.strict and summary.get('overall_health') == 'critical':
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
