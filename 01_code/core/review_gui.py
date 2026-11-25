"""Optional OpenCV still-image editor. Imported without opening windows/cameras."""
import copy
from core.runtime import read_json
from core.review import _session, _image, latest_decision, save_decision

class Editor:
    """Pure editing state shared with headless tests; any edit revokes confirmation."""
    def __init__(self,objects,width,height):
        self.objects=copy.deepcopy(objects);self.width=width;self.height=height
        self.selected=None;self.class_id=0;self.dirty=False;self.all_people_checked=False
    def changed(self):
        self.dirty=True;self.all_people_checked=False
    def select(self,x,y):
        candidates=[i for i,o in enumerate(self.objects) if o['xyxy_px'][0]<=x<=o['xyxy_px'][2] and o['xyxy_px'][1]<=y<=o['xyxy_px'][3]]
        self.selected=candidates[-1]if candidates else None
    def rectangle(self,start,end):
        x1,x2=sorted((max(0,min(self.width,start[0])),max(0,min(self.width,end[0]))))
        y1,y2=sorted((max(0,min(self.height,start[1])),max(0,min(self.height,end[1]))))
        if x2-x1<1 or y2-y1<1:raise ValueError('BBox must have positive visible area')
        if self.selected is None:
            used={o['object_id']for o in self.objects};n=1
            while f'b{n:04}'in used:n+=1
            self.objects.append(dict(object_id=f'b{n:04}',class_id=self.class_id,xyxy_px=[x1,y1,x2,y2],action='pending'))
            self.selected=len(self.objects)-1
        else:self.objects[self.selected].update(xyxy_px=[x1,y1,x2,y2],action='pending')
        self.changed()
    def set_class(self,cid):
        if type(cid)is not int or cid not in range(5):raise ValueError('Class must be 0..4')
        self.class_id=cid
        if self.selected is not None:self.objects[self.selected].update(class_id=cid,action='pending');self.changed()
    def action(self,action):
        if self.selected is None:raise ValueError('Select a bbox with right-click first')
        if action not in {'keep','drop'}:raise ValueError('Use keep/drop')
        self.objects[self.selected].update(action=action,reason='removed_by_reviewer'if action=='drop'else'')
        self.changed()

def run_editor(session,reviewer):
    import cv2
    import numpy as np
    from core.runtime import NAMES
    root,data=_session(session);index=0;title='Five behaviors review - still images only';state={}
    def load():
        row=data['records'][index];d=latest_decision(root,row['item_id']);im=np.array(_image(row['image']))[:,:,::-1].copy()
        state.clear();state.update(row=row,image=im,editor=Editor(d['objects']if d else row['objects'],row['width'],row['height']),
                                  scale=min(1.5,1200/row['width'],650/row['height']),drag=None,message='Right-click select; left-drag draw/redraw selected bbox')
    def save(status='draft',count=None,background=False,notes=''):
        e=state['editor']
        p=save_decision(root,state['row']['item_id'],e.objects,status=status,reviewer=reviewer,
                        all_people_checked=status=='approved',people_count=count,background=background,notes=notes)
        e.dirty=False;state['message']='Saved '+str(p.name)+' '+status
    def mouse(event,x,y,flags,param):
        if y<100:return
        scale=state['scale'];point=(x/scale,(y-100)/scale);e=state['editor']
        if event==cv2.EVENT_RBUTTONDOWN:e.select(*point)
        if event==cv2.EVENT_LBUTTONDOWN:state['drag']=point
        if event==cv2.EVENT_LBUTTONUP and state['drag']is not None:
            try:e.rectangle(state['drag'],point)
            except ValueError as exc:state['message']=str(exc)
            state['drag']=None
    load();cv2.namedWindow(title,cv2.WINDOW_AUTOSIZE);cv2.setMouseCallback(title,mouse)
    try:
        while True:
            row=state['row'];e=state['editor'];scale=state['scale']
            shown=cv2.resize(state['image'],None,fx=scale,fy=scale)
            canvas=np.zeros((shown.shape[0]+100,max(1050,shown.shape[1]),3),dtype=np.uint8);canvas[100:,:shown.shape[1]]=shown
            def text(s,y):cv2.putText(canvas,s,(8,y),cv2.FONT_HERSHEY_SIMPLEX,.48,(235,235,235),1,cv2.LINE_AA)
            text(f'{index+1}/{len(data["records"])} {row["item_id"]} | class {e.class_id}: {NAMES[e.class_id]} | selected {e.selected}',20)
            text('0-4 class | K keep | D drop | U unselect for new box | S draft | A approve | X reject',42)
            text('N/P next/previous (autosave edits as draft) | Q exit | Approval asks visible-person count in console',63)
            text(state['message'][:140],84)
            for i,o in enumerate(e.objects):
                box=o['xyxy_px'];pts=[int(box[0]*scale),int(box[1]*scale+100),int(box[2]*scale),int(box[3]*scale+100)]
                color=(0,200,0)if o['action']=='keep'else(100,100,100)if o['action']=='drop'else(0,180,255)
                cv2.rectangle(canvas,(pts[0],pts[1]),(pts[2],pts[3]),color,3 if i==e.selected else 1)
                cv2.putText(canvas,f'{o["object_id"]} C{o["class_id"]} {o["action"]}',(pts[0],max(105,pts[1]-4)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
            cv2.imshow(title,canvas);key=cv2.waitKey(30)&255
            try:
                if ord('0')<=key<=ord('4'):e.set_class(key-ord('0'))
                elif key in (ord('k'),ord('K')):e.action('keep')
                elif key in (ord('d'),ord('D')):e.action('drop')
                elif key in (ord('u'),ord('U')):e.selected=None
                elif key in (ord('s'),ord('S')):save()
                elif key in (ord('a'),ord('A')):
                    count=int(input('How many visible people have you checked in the entire image? '))
                    confirm=input('Checked every person, class, left/right and bbox? Type YES: ')
                    if confirm!='YES':raise ValueError('Approval cancelled; save a draft instead')
                    notes=input('Review notes (required for zero-person background): ')
                    save('approved',count,count==0,notes)
                elif key in (ord('x'),ord('X')):save('rejected',notes=input('Reason for rejecting image: '))
                elif key in (ord('n'),ord('N'),ord('p'),ord('P')):
                    if e.dirty:save()
                    index=(index+(1 if key in (ord('n'),ord('N'))else-1))%len(data['records']);load()
                elif key in (ord('q'),ord('Q'),27):
                    if e.dirty:save()
                    break
            except (ValueError,OSError)as exc:state['message']=str(exc)
    finally:cv2.destroyWindow(title)
