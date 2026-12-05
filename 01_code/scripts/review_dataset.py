"""Review still images and bbox proposals without changing source datasets."""
import argparse
from core.review import (
    _session, contact_sheet, create_session, export_manifest,
    import_yolo_drafts, latest_decision, near_duplicates, save_decision,
)
from core.runtime import read_json, run_cli

_DECISION_KEYS = frozenset({
    'objects', 'status', 'reviewer', 'all_people_checked',
    'people_count', 'background', 'notes', 'provenance',
})
_SUBCOMMAND_SPECS = (
    ('create', 'Create a frozen review session from an intake manifest', (('--manifest', {'required': True}), ('--proposals', {}))),
    ('gui', 'Open optional still-image OpenCV reviewer', (('--session', {'required': True}), ('--reviewer', {'required': True}))),
    ('decide', 'Record an immutable review revision from JSON', (('--session', {'required': True}), ('--item', {'required': True}), ('--decision', {'required': True}))),
    ('import-yolo', 'Import LabelImg/CVAT YOLO .txt boxes as immutable pending draft revisions', (('--session', {'required': True}), ('--labels-dir', {'required': True}), ('--reviewer', {'required': True}), ('--notes', {'default': 'imported_rebox_draft'}))),
    ('export', 'Export approved review manifest (plan-only)', (('--session', {'required': True}),)),
    ('near', 'Retrieve near-duplicate review candidates', (('--session', {'required': True}), ('--radius', {'type': int, 'default': 6}), ('--limit', {'type': int, 'default': 1000}), ('--no-history', {'action': 'store_true'}))),
    ('sheet', 'Render headless PNG contact sheet', (('--session', {'required': True}), ('--limit', {'type': int, 'default': 20}))),
    ('check', 'Verify frozen sources and revision chains', (('--session', {'required': True}),)),
)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for name, help_text, arg_specs in _SUBCOMMAND_SPECS:
        cmd = sub.add_parser(name, help=help_text)
        for flag, kwargs in arg_specs:
            cmd.add_argument(flag, **kwargs)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == 'create':
        print(create_session(args.manifest, args.proposals))
    elif args.command == 'gui':
        from core.review_gui import run_editor
        run_editor(args.session, args.reviewer)
    elif args.command == 'decide':
        decision = read_json(args.decision)
        if not isinstance(decision, dict) or set(decision) - _DECISION_KEYS or not {'objects', 'status', 'reviewer'} <= decision.keys():
            raise ValueError('Invalid decision schema')
        print(save_decision(args.session, args.item, **decision))
    elif args.command == 'import-yolo':
        path, result = import_yolo_drafts(args.session, args.labels_dir, reviewer=args.reviewer, notes=args.notes)
        print(f'{result["matched_count"]} draft revisions imported (unmatched={result["unmatched_session_items_count"]}, approved=False); {path}')
    elif args.command == 'export':
        print(export_manifest(args.session))
    elif args.command == 'near':
        path, result = near_duplicates(args.session, args.radius, args.limit, not args.no_history)
        print(f'{result["total_candidates"]} candidates; {path}')
    elif args.command == 'sheet':
        print(contact_sheet(args.session, args.limit))
    else:
        root, data = _session(args.session)
        for rec in data['records']:
            latest_decision(root, rec['item_id'])
        print(f'{len(data["records"])} frozen sources/revision chains verified; no training/materialization')


if __name__ == '__main__':
    raise SystemExit(run_cli(main))
