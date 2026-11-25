"""Review still images and bbox proposals without changing source datasets."""
import argparse
from core.runtime import run_cli,read_json
from core.review import create_session,save_decision,export_manifest,near_duplicates,contact_sheet,_session

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='command',required=True)
    create=s.add_parser('create');create.add_argument('--manifest',required=True);create.add_argument('--proposals')
    gui=s.add_parser('gui');gui.add_argument('--session',required=True);gui.add_argument('--reviewer',required=True)
    decide=s.add_parser('decide');decide.add_argument('--session',required=True);decide.add_argument('--item',required=True);decide.add_argument('--decision',required=True)
    export=s.add_parser('export');export.add_argument('--session',required=True)
    near=s.add_parser('near');near.add_argument('--session',required=True);near.add_argument('--radius',type=int,default=6);near.add_argument('--limit',type=int,default=1000);near.add_argument('--no-history',action='store_true')
    sheet=s.add_parser('sheet');sheet.add_argument('--session',required=True);sheet.add_argument('--limit',type=int,default=20)
    check=s.add_parser('check');check.add_argument('--session',required=True)
    a=p.parse_args(argv)
    if a.command=='create':print(create_session(a.manifest,a.proposals))
    elif a.command=='gui':
        from core.review_gui import run_editor
        run_editor(a.session,a.reviewer)
    elif a.command=='decide':
        d=read_json(a.decision)
        allowed={'objects','status','reviewer','all_people_checked','people_count','background','notes'}
        if not isinstance(d,dict)or set(d)-allowed or not {'objects','status','reviewer'}<=d.keys():raise ValueError('Invalid decision schema')
        print(save_decision(a.session,a.item,**d))
    elif a.command=='export':print(export_manifest(a.session))
    elif a.command=='near':
        path,result=near_duplicates(a.session,a.radius,a.limit,not a.no_history);print(f'{result["total_candidates"]} candidates; {path}')
    elif a.command=='sheet':print(contact_sheet(a.session,a.limit))
    else:
        from core.review import latest_decision
        root,data=_session(a.session)
        for r in data['records']:latest_decision(root,r['item_id'])
        print(f'{len(data["records"])} frozen sources/revision chains verified; no training/materialization')

if __name__=='__main__':raise SystemExit(run_cli(main))
