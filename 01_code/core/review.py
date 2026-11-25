"""Unified five-behavior review: frozen sources, immutable revisions, explicit approval.
Reuses bounds/whole-image confirmation from the former relabel/editor tools,
dataset.parse_label/descriptor/BK-tree, and contact-sheet sampling ideas.
No legacy module is imported. Review artifacts are not a materialized dataset.
"""
from pathlib import Path
import copy
import math
import uuid
from datetime import datetime, timezone
from core.runtime import HOME, NAMES, inside_home, on_e, read_json, sha256, write_json, new_run
from core.dataset import parse_label, descriptor, _BKTree, EXTS, local_image_open

METADATA = ('dataset_id', 'source_id', 'session_id', 'group_id', 'split', 'original_role')

def _image(path):
    from PIL import Image
    p = on_e(path)
    if not p.is_file() or p.suffix.lower() not in EXTS:
        raise ValueError('Review requires one existing local still image on E:')
    with local_image_open(p) as src:
        if src.getexif().get(274, 1) != 1:
            raise ValueError('Normalize EXIF orientation in a separately approved copy before labeling')
        src.load()
        return src.convert('RGB')

def validate_objects(objects, width, height):
    if not isinstance(objects, list):
        raise ValueError('objects must be a list')
    ids, geometry, out = set(), set(), []
    for obj in objects:
        if not isinstance(obj, dict):
            raise ValueError('Invalid object record')
        cid, box, action = obj.get('class_id'), obj.get('xyxy_px'), obj.get('action', 'pending')
        oid = obj.get('object_id')
        if not isinstance(oid, str) or not oid.strip() or oid in ids:
            raise ValueError('Unique nonempty object_id required')
        if type(cid) is not int or cid not in range(len(NAMES)):
            raise ValueError('Class must be integer 0..4')
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(x) not in (int, float) or not math.isfinite(x) for x in box):
            raise ValueError('Four finite pixel coordinates required')
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError('BBox outside image or zero area')
        if action not in {'pending', 'keep', 'drop'}:
            raise ValueError('Object action must be pending/keep/drop')
        if action == 'drop' and not str(obj.get('reason', '')).strip():
            raise ValueError('Dropping a label requires a reason')
        key = (cid, *box)
        if action == 'keep' and key in geometry:
            raise ValueError('Duplicate kept bbox')
        if action == 'keep':
            geometry.add(key)
        ids.add(oid)
        out.append(dict(object_id=oid, class_id=cid, xyxy_px=list(map(float, box)), action=action, reason=str(obj.get('reason', ''))))
    return out

def yolo_text(objects, width, height):
    rows = []
    for o in validate_objects(objects, width, height):
        if o['action'] != 'keep':
            continue
        x1, y1, x2, y2 = o['xyxy_px']
        values = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
        rows.append(str(o['class_id']) + ' ' + ' '.join(format(v, '.17g') for v in values))
    return '\n'.join(rows) + ('\n' if rows else '')

def _session(path):
    root = inside_home(path)
    data = read_json(root / 'session.json')
    if data.get('schema_version') != 1 or data.get('names') != list(NAMES):
        raise ValueError('Review schema/mapping mismatch')
    return root, data

def _entry(path, item_id):
    root, data = _session(path)
    hits = [r for r in data['records'] if r['item_id'] == item_id]
    if len(hits) != 1:
        raise ValueError('Unknown review item_id')
    row = hits[0]
    if sha256(on_e(row['image'])) != row['image_sha256']:
        raise ValueError('Review source image changed')
    if row.get('source_label') and sha256(on_e(row['source_label'])) != row['source_label_sha256']:
        raise ValueError('Review source label changed')
    return root, row

def create_session(manifest_path, proposals_path=None):
    rows = read_json(manifest_path)
    if not isinstance(rows, list) or not rows:
        raise ValueError('Nonempty intake manifest list required')
    predictions = {}
    if proposals_path:
        import json
        for line in on_e(proposals_path).read_text(encoding='utf-8-sig').splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            key = str(on_e(p['source']))
            if p.get('frame_index', 0) != 0 or key in predictions:
                raise ValueError('Review imports still-image proposals only; extract video frames separately')
            predictions[key] = p['detections']
    records = []
    for i, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError('Invalid intake row')
        if not isinstance(raw.get('image'), str) or not raw['image'].strip():
            raise ValueError('Intake image path required')
        image = on_e(raw['image'])
        im = _image(image)
        width, height = im.size
        ih = sha256(image)
        if raw.get('image_sha256', ih) != ih:
            raise ValueError('Intake image hash mismatch')
        label = on_e(raw['label']) if raw.get('label') else None
        objects = []
        origin = 'unlabeled'
        if str(image) in predictions:
            origin = 'automatic_prediction'
            for n, box in enumerate(predictions[str(image)]):
                objects.append(dict(object_id=f'b{n+1:04}',class_id=box['class_id'],xyxy_px=box['xyxy'],action='pending'))
        elif label:
            origin = 'imported_yolo_unreviewed'
            for n, (cid, x, y, w, h) in enumerate(parse_label(label)):
                objects.append(dict(object_id=f'b{n+1:04}',class_id=cid,xyxy_px=[max(0,(x-w/2)*width),max(0,(y-h/2)*height),min(width,(x+w/2)*width),min(height,(y+h/2)*height)],action='pending'))
        if label and raw.get('label_sha256', sha256(label)) != sha256(label):
            raise ValueError('Intake label hash mismatch')
        # Keep provenance verbatim, but never trust imported approval flags.
        row = copy.deepcopy(raw)
        row.update(item_id=f'R{i+1:06}',image=str(image),image_sha256=ih,source_label=str(label) if label else None,
                   source_label_sha256=sha256(label) if label else None,width=width,height=height,
                   objects=validate_objects(objects,width,height),annotation_origin=origin,
                   approved=False,training_accepted=False,review_status='pending')
        records.append(row)
    if len({r.get('dataset_id') for r in records}) != 1:
        raise ValueError('One dataset_id per review session; do not silently merge versions')
    run = new_run('review')
    write_json(run/'session.json',dict(schema_version=1,names=list(NAMES),created_utc=datetime.now(timezone.utc).isoformat(),
               intake_manifest=str(on_e(manifest_path)),intake_manifest_sha256=sha256(on_e(manifest_path)),records=records,training_started=False,materialized=False))
    return run

def latest_decision(session, item_id):
    root, row = _entry(session,item_id)
    files = sorted((root/'decisions'/item_id).glob('*.json'))
    last, previous = None, None
    for revision, path in enumerate(files,1):
        d = read_json(path)
        if d.get('revision') != revision or d.get('previous_sha256') != previous or d.get('session_sha256') != sha256(root/'session.json'):
            raise ValueError('Review revision chain/session integrity failed')
        last = d
        last['_decision_path'] = str(path)
        previous = sha256(path)
    return last

def save_decision(session,item_id,objects,*,status,reviewer,all_people_checked=False,people_count=None,background=False,notes=''):
    root, row = _entry(session,item_id)
    if status not in {'draft','approved','rejected'} or not isinstance(reviewer,str) or not reviewer.strip():
        raise ValueError('Explicit reviewer and draft/approved/rejected status required')
    objects = validate_objects(objects,row['width'],row['height'])
    if status == 'rejected' and not notes.strip():
        raise ValueError('Rejecting an image requires a reason')
    kept = [o for o in objects if o['action']=='keep']
    if status == 'approved':
        if all_people_checked is not True or type(people_count) is not int or people_count < 0 or len(kept)!=people_count:
            raise ValueError('Explicit whole-image confirmation and matching reviewed people count required')
        if any(o['action']=='pending' for o in objects):
            raise ValueError('Every proposed label needs keep/drop review')
        if not kept and (background is not True or not notes.strip()):
            raise ValueError('Empty image requires explicit background approval and notes')
        for key in METADATA:
            if not isinstance(row.get(key),str) or not row[key].strip() or row[key].lower()=='unknown':
                raise ValueError('Verified provenance required for approval: '+key)
    previous = latest_decision(root,item_id)
    revision = 1 if previous is None else previous['revision']+1
    annotation = None
    if status == 'approved':
        annotation = inside_home(root/'annotations'/item_id/(f'{revision:06}.txt'))
        annotation.parent.mkdir(parents=True,exist_ok=True)
        with annotation.open('x',encoding='utf-8') as f:
            f.write(yolo_text(objects,row['width'],row['height']))
        parse_label(annotation)
    decision = dict(schema_version=1,item_id=item_id,revision=revision,status=status,approved=status=='approved',
                    reviewer=reviewer.strip(),all_people_checked=all_people_checked is True,people_count=people_count,
                    background=background is True,notes=notes,objects=objects,session=str(root),session_sha256=sha256(root/'session.json'),
                    image=row['image'],image_sha256=row['image_sha256'],source_label=row.get('source_label'),source_label_sha256=row.get('source_label_sha256'),
                    reviewed_label=str(annotation) if annotation else None,reviewed_label_sha256=sha256(annotation) if annotation else None,
                    previous_sha256=sha256(previous['_decision_path']) if previous else None,
                    created_utc=datetime.now(timezone.utc).isoformat(),training_accepted=False,materialized=False)
    target=root/'decisions'/item_id/(f'{revision:06}.json')
    write_json(target,decision)
    return target

def verify_review_record(row):
    decision_path=inside_home(row['review_decision'])
    if sha256(decision_path)!=row.get('review_decision_sha256'):
        raise ValueError('Review decision hash mismatch')
    d=read_json(decision_path)
    root,entry=_entry(d['session'],d['item_id'])
    current=latest_decision(root,d['item_id'])
    if current is None or on_e(current['_decision_path'])!=decision_path or d.get('status')!='approved' or d.get('all_people_checked') is not True:
        raise ValueError('Review approval is missing, revoked or superseded')
    for key in METADATA + ('scene_id', 'person_ids', 'original_source_image', 'original_split'):
        if row.get(key)!=entry.get(key):
            raise ValueError('Reviewed provenance differs from exported manifest: '+key)
    if row.get('source_image') != entry.get('source_image', entry['image']) or row.get('sha256_source_image') != entry.get('sha256_source_image', entry['image_sha256']):
        raise ValueError('Reviewed source lineage differs from manifest')
    for key in ('source_image_sha256', 'original_source_sha256', 'sha256_source_label'):
        if row.get(key) != entry.get(key):
            raise ValueError('Reviewed source hash differs from manifest: '+key)
    if on_e(row['image'])!=on_e(entry['image']) or row.get('image_sha256')!=entry['image_sha256']:
        raise ValueError('Reviewed image mismatch')
    label=inside_home(d['reviewed_label'])
    if not label.is_relative_to(root/'annotations') or on_e(row['label'])!=label or sha256(label)!=d['reviewed_label_sha256'] or row.get('label_sha256')!=d['reviewed_label_sha256']:
        raise ValueError('Reviewed annotation mismatch')
    validate_objects(d['objects'],entry['width'],entry['height'])
    if label.read_text(encoding='utf-8')!=yolo_text(d['objects'],entry['width'],entry['height']):
        raise ValueError('Reviewed objects and label text differ')
    if type(d.get('people_count'))is not int or d['people_count']!=sum(o['action']=='keep' for o in d['objects']):
        raise ValueError('Invalid reviewed people count')
    if any(o['action']=='pending' for o in d['objects']):
        raise ValueError('Unreviewed label in approval')
    return d

def export_manifest(session):
    root,data=_session(session)
    output=[]
    for entry in data['records']:
        d=latest_decision(root,entry['item_id'])
        if d is None or d['status']=='draft':
            raise ValueError('All images need explicit approval/rejection before export')
        if d['status']=='rejected':
            continue
        row={k:v for k,v in entry.items() if k not in {'objects','width','height','review_status'}}
        row.update(image=entry['image'],label=d['reviewed_label'],image_sha256=entry['image_sha256'],label_sha256=d['reviewed_label_sha256'],
                   sha256_source_image=entry.get('sha256_source_image',entry['image_sha256']),source_image=entry.get('source_image',entry['image']),
                   approved=True,training_accepted=False,annotation_origin='human_reviewed',review_decision=d['_decision_path'],review_decision_sha256=sha256(d['_decision_path']))
        verify_review_record(row)
        output.append(row)
    if not output:
        raise ValueError('No approved images; rejected items remain in the review ledger')
    target=root/'exports'/('manifest_'+uuid.uuid4().hex+'.json')
    write_json(target,output)
    return target

def near_duplicates(session,radius=6,max_pairs=1000,include_history=True):
    if type(radius)is not int or not 0<=radius<=16 or type(max_pairs)is not int or max_pairs<1:
        raise ValueError('Invalid near-duplicate radius/limit')
    root,data=_session(session)
    tree=_BKTree();references=[];pairs=[];total=0
    if include_history:
        from core.provenance import load_catalog
        for r in load_catalog()['records']:
            if r.get('dhash'):
                tree.add(int(r['dhash'],16),len(references))
                references.append(dict(item_id=None,image_sha256=r['image_sha256'],source_image=r['source_image'],historical=True,role=r['role']))
    for r in data['records']:
        _entry(root,r['item_id'])
        _,hashes=descriptor(r['image']);matches={}
        for value in hashes:
            for index,distance in tree.search(value,radius):
                matches[index]=min(distance,matches.get(index,65))
        for index,distance in matches.items():
            other=references[index];total+=1
            if len(pairs)<max_pairs:
                pairs.append(dict(a=other,b=dict(item_id=r['item_id'],image_sha256=r['image_sha256'],source_image=r['image'],historical=False),
                                  hamming_distance=distance,exact_hash=other['image_sha256']==r['image_sha256'],review_required=True,automatic_rejection=False))
        tree.add(hashes[0],len(references))
        references.append(dict(item_id=r['item_id'],image_sha256=r['image_sha256'],source_image=r['image'],historical=False))
    result=dict(total_candidates=total,truncated=total>len(pairs),radius=radius,pairs=pairs,training_accepted=False,
                policy='Candidate retrieval only, not automatic merging/deletion or proof of different sessions')
    target=root/'near_duplicates'/('candidates_'+uuid.uuid4().hex+'.json');write_json(target,result)
    return target,result

def render_overlay(image,objects,max_size=(960,640)):
    from PIL import ImageDraw,ImageFont,ImageOps
    im=_image(image);width,height=im.size
    draw=ImageDraw.Draw(im);font=ImageFont.load_default(size=14)
    colors=('#e63946','#18a558','#258bff','#dc9300','#b647e0')
    for o in validate_objects(objects,width,height):
        color='#888888' if o['action']=='drop' else colors[o['class_id']]
        draw.rectangle(o['xyxy_px'],outline=color,width=2)
        draw.text((o['xyxy_px'][0],max(0,o['xyxy_px'][1]-17)),o['object_id']+' C'+str(o['class_id'])+' '+{'keep':'K','drop':'D','pending':'?'}[o['action']],fill=color,font=font)
    im.thumbnail(max_size)
    return im

def contact_sheet(session,limit=20,columns=3):
    from PIL import Image,ImageDraw
    if type(limit)is not int or not 1<=limit<=100 or type(columns)is not int or not 1<=columns<=6:
        raise ValueError('Invalid contact-sheet size')
    root,data=_session(session)
    # Round-robin across source/class buckets, rather than always taking the first N.
    buckets={}
    for r in data['records']:
        key=(r.get('source_id'),tuple(sorted({o['class_id']for o in r['objects']})))
        buckets.setdefault(key,[]).append(r)
    selected=[]
    while len(selected)<limit and any(buckets.values()):
        for queue in buckets.values():
            if queue and len(selected)<limit:selected.append(queue.pop(0))
    import textwrap
    legend=textwrap.wrap(' | '.join(f'{i}: {name}' for i,name in enumerate(NAMES))+' | K keep; D drop; ? pending',width=max(40,columns*48))
    body_height=((len(selected)+columns-1)//columns)*300
    sheet=Image.new('RGB',(columns*360,body_height+18*len(legend)+8),'#151c24')
    draw=ImageDraw.Draw(sheet)
    for n,r in enumerate(selected):
        d=latest_decision(root,r['item_id']);objects=d['objects']if d else r['objects']
        im=render_overlay(r['image'],objects,(350,260));x=(n%columns)*360;y=(n//columns)*300
        sheet.paste(im,(x,y+25));draw.text((x+4,y+4),r['item_id']+' '+(d['status']if d else 'pending'),fill='white')
    for i,line in enumerate(legend):draw.text((5,body_height+3+i*18),line,fill='white')
    target=inside_home(root/'previews'/('sheet_'+uuid.uuid4().hex+'.png'));target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('xb')as f:sheet.save(f,format='PNG')
    return target
