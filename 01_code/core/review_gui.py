"""Optional OpenCV still-image editor. Imported without opening windows/cameras."""
import copy
from core.review import _image, _session, latest_decision, reviewed_provenance, save_decision
from core.runtime import NAMES, require_number


def next_pending_index(records, latest_status_by_id, current_index):
    """Return the next index whose status is None or 'draft' (wrapping around), or None if all done."""
    if not records:
        return None
    count = len(records)
    start = int(current_index) % count
    for offset in range(1, count + 1):
        idx = (start + offset) % count
        rec = records[idx]
        item_id = rec['item_id'] if isinstance(rec, dict) else rec
        status = latest_status_by_id.get(item_id)
        if status is None or status == 'draft':
            return idx
    return None


def _draw_dashed_rectangle(cv2, canvas, pt1, pt2, color=(255, 255, 0), thickness=2, dash=8):
    """Draw a high-contrast dashed preview rectangle on canvas during live mouse dragging."""
    x1, y1 = int(pt1[0]), int(pt1[1])
    x2, y2 = int(pt2[0]), int(pt2[1])
    step = max(2, int(dash) * 2)
    for x in range(min(x1, x2), max(x1, x2), step):
        seg_end = min(x + dash, max(x1, x2))
        cv2.line(canvas, (x, y1), (seg_end, y1), color, thickness)
        cv2.line(canvas, (x, y2), (seg_end, y2), color, thickness)
    for y in range(min(y1, y2), max(y1, y2), step):
        seg_end = min(y + dash, max(y1, y2))
        cv2.line(canvas, (x1, y), (x1, seg_end), color, thickness)
        cv2.line(canvas, (x2, y), (x2, seg_end), color, thickness)


class Editor:
    """Pure editing state shared with headless tests; any edit revokes confirmation."""
    MAX_HISTORY = 50

    def __init__(self, objects, width, height):
        self.objects = copy.deepcopy(objects)
        self.width = width
        self.height = height
        self.selected = None
        self.class_id = 0
        self.dirty = False
        self.all_people_checked = False
        self._history = []
        self._drag_start = None
        self._drag_current = None

    def _push_history(self):
        self._history.append((copy.deepcopy(self.objects), self.selected, self.class_id))
        if len(self._history) > self.MAX_HISTORY:
            del self._history[:-self.MAX_HISTORY]

    def _clamp_point(self, point):
        x = max(0.0, min(float(self.width), float(point[0])))
        y = max(0.0, min(float(self.height), float(point[1])))
        return (x, y)

    def changed(self):
        self.dirty = True
        self.all_people_checked = False

    def undo(self):
        if not self._history:
            return False
        self.objects, self.selected, self.class_id = self._history.pop()
        self.cancel_drag()
        self.changed()
        return True

    def begin_drag(self, point):
        pt = self._clamp_point(point)
        self._drag_start = pt
        self._drag_current = pt
        return pt

    def update_drag(self, point):
        if self._drag_start is None:
            return None
        self._drag_current = self._clamp_point(point)
        return self.preview_rectangle()

    def preview_rectangle(self):
        if self._drag_start is None or self._drag_current is None:
            return None
        x1, x2 = sorted((self._drag_start[0], self._drag_current[0]))
        y1, y2 = sorted((self._drag_start[1], self._drag_current[1]))
        return [x1, y1, x2, y2]

    def cancel_drag(self):
        self._drag_start = None
        self._drag_current = None

    def end_drag(self, point=None):
        if self._drag_start is None:
            return None
        start = self._drag_start
        end = self._clamp_point(point) if point is not None else self._drag_current
        self.cancel_drag()
        self.rectangle(start, end)
        return list(self.objects[self.selected]['xyxy_px'])

    def select(self, x, y):
        candidates = [
            i for i, o in enumerate(self.objects)
            if o['xyxy_px'][0] <= x <= o['xyxy_px'][2] and o['xyxy_px'][1] <= y <= o['xyxy_px'][3]
        ]
        self.selected = candidates[-1] if candidates else None

    def rectangle(self, start, end):
        x1, x2 = sorted((max(0, min(self.width, start[0])), max(0, min(self.width, end[0]))))
        y1, y2 = sorted((max(0, min(self.height, start[1])), max(0, min(self.height, end[1]))))
        if x2 - x1 < 1 or y2 - y1 < 1:
            raise ValueError('BBox must have positive visible area')
        self._push_history()
        if self.selected is None:
            used = {o['object_id'] for o in self.objects}
            n = 1
            while f'b{n:04}' in used:
                n += 1
            self.objects.append({'object_id': f'b{n:04}', 'class_id': self.class_id, 'xyxy_px': [x1, y1, x2, y2], 'action': 'pending'})
            self.selected = len(self.objects) - 1
        else:
            self.objects[self.selected].update(xyxy_px=[x1, y1, x2, y2], action='pending')
        self.changed()

    def set_class(self, cid):
        require_number(cid, 'class_id', min_val=0, max_val=4, integer=True, message='Class must be 0..4')
        if self.selected is not None:
            self._push_history()
            self.class_id = cid
            self.objects[self.selected].update(class_id=cid, action='pending')
            self.changed()
        else:
            self.class_id = cid

    def action(self, action):
        if self.selected is None:
            raise ValueError('Select a bbox with right-click first')
        if action not in {'keep', 'drop'}:
            raise ValueError('Use keep/drop')
        self._push_history()
        self.objects[self.selected].update(action=action, reason='removed_by_reviewer' if action == 'drop' else '')
        self.changed()


def _load_review_item(np, root, records, index, state):
    row = records[index]
    decision = latest_decision(root, row['item_id'])
    im = np.array(_image(row['image']))[:, :, ::-1].copy()
    state.clear()
    state.update(
        row=row,
        image=im,
        editor=Editor(decision['objects'] if decision else row['objects'], row['width'], row['height']),
        scale=min(1.5, 1200 / row['width'], 650 / row['height']),
        provenance=reviewed_provenance(row, decision),
        message='Right-click select; left-drag draw/redraw selected bbox',
    )


def _save_review_state(root, state, reviewer, status='draft', count=None, background=False, notes=''):
    editor = state['editor']
    saved = save_decision(
        root, state['row']['item_id'], editor.objects, status=status, reviewer=reviewer,
        all_people_checked=status == 'approved', people_count=count,
        background=background, notes=notes, provenance=state['provenance'],
    )
    editor.dirty = False
    state['message'] = f'Saved {saved.name} {status}'


def _render_editor_canvas(cv2, np, state, index, total):
    row, editor, scale = state['row'], state['editor'], state['scale']
    shown = cv2.resize(state['image'], None, fx=scale, fy=scale)
    canvas = np.zeros((shown.shape[0] + 100, max(1050, shown.shape[1]), 3), dtype=np.uint8)
    canvas[100:, :shown.shape[1]] = shown
    headers = (
        (f'{index + 1}/{total} {row["item_id"]} | class {editor.class_id}: {NAMES[editor.class_id]} | selected {editor.selected}', 20),
        ('0-4 class | K keep | D drop | U unselect | Z undo | S draft | A approve | X reject', 42),
        ('M metadata | N/P next/prev | J next pending | Q exit | Console confirms approval', 63),
        (state['message'][:140], 84),
    )
    for line, y_pos in headers:
        cv2.putText(canvas, line, (8, y_pos), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1, cv2.LINE_AA)
    for i, obj in enumerate(editor.objects):
        x1, y1, x2, y2 = obj['xyxy_px']
        pts = (int(x1 * scale), int(y1 * scale + 100), int(x2 * scale), int(y2 * scale + 100))
        color = (0, 200, 0) if obj['action'] == 'keep' else (100, 100, 100) if obj['action'] == 'drop' else (0, 180, 255)
        cv2.rectangle(canvas, (pts[0], pts[1]), (pts[2], pts[3]), color, 3 if i == editor.selected else 1)
        cv2.putText(canvas, f'{obj["object_id"]} C{obj["class_id"]} {obj["action"]}', (pts[0], max(105, pts[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
    preview = editor.preview_rectangle()
    if preview is not None and preview[2] > preview[0] and preview[3] > preview[1]:
        p1 = (int(preview[0] * scale), int(preview[1] * scale + 100))
        p2 = (int(preview[2] * scale), int(preview[3] * scale + 100))
        _draw_dashed_rectangle(cv2, canvas, p1, p2, color=(255, 255, 0), thickness=2, dash=8)
        cv2.putText(canvas, f'PREVIEW C{editor.class_id}', (p1[0], max(105, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 0), 1)
    return canvas


def _prompt_editor_metadata(state):
    metadata = dict(state['provenance'])
    for field in ('session_id', 'group_id', 'scene_id'):
        current = metadata.get(field, 'unknown')
        value = input(f'{field} [{current}] (Enter keeps current): ').strip()
        metadata[field] = value or current
    current_people = ','.join(metadata.get('person_ids') or [])
    people = input(f'person_ids comma-separated [{current_people}]: ').strip()
    metadata['person_ids'] = [v.strip() for v in people.split(',') if v.strip()] if people else (metadata.get('person_ids') or [])
    state['provenance'] = reviewed_provenance(state['row'], updates=metadata)
    state['editor'].changed()
    state['message'] = 'Recording metadata updated in draft. Verify scene and session before approval.'


def _handle_editor_key(key, np, root, records, index, state, reviewer):
    editor = state['editor']
    if ord('0') <= key <= ord('4'):
        editor.set_class(key - ord('0'))
    elif key in (ord('k'), ord('K')):
        editor.action('keep')
    elif key in (ord('d'), ord('D')):
        editor.action('drop')
    elif key in (ord('u'), ord('U')):
        editor.selected = None
        editor.cancel_drag()
    elif key in (ord('z'), ord('Z')):
        state['message'] = 'Undid last edit (re-confirm before approval)' if editor.undo() else 'Nothing to undo'
    elif key in (ord('m'), ord('M')):
        _prompt_editor_metadata(state)
    elif key in (ord('s'), ord('S')):
        _save_review_state(root, state, reviewer)
    elif key in (ord('a'), ord('A')):
        count = int(input('How many visible people have you checked in the entire image? '))
        if input('Checked every person, class, left/right and bbox? Type YES: ') != 'YES':
            raise ValueError('Approval cancelled; save a draft instead')
        notes = input('Review notes (required for zero-person background): ')
        _save_review_state(root, state, reviewer, 'approved', count, count == 0, notes)
    elif key in (ord('x'), ord('X')):
        _save_review_state(root, state, reviewer, 'rejected', notes=input('Reason for rejecting image: '))
    elif key in (ord('j'), ord('J')):
        if editor.dirty:
            _save_review_state(root, state, reviewer)
        status_by_id = {rec['item_id']: (d['status'] if (d := latest_decision(root, rec['item_id'])) else None) for rec in records}
        target = next_pending_index(records, status_by_id, index)
        if target is None:
            state['message'] = 'All items are already approved or rejected'
        elif target == index:
            state['message'] = f'Current item {state["row"]["item_id"]} is the only remaining pending/draft item'
        else:
            index = target
            _load_review_item(np, root, records, index, state)
    elif key in (ord('n'), ord('N'), ord('p'), ord('P')):
        if editor.dirty:
            _save_review_state(root, state, reviewer)
        index = (index + (1 if key in (ord('n'), ord('N')) else -1)) % len(records)
        _load_review_item(np, root, records, index, state)
    elif key in (ord('q'), ord('Q'), 27):
        if editor.dirty:
            _save_review_state(root, state, reviewer)
        return index, True
    return index, False


def _editor_mouse_event(cv2, state, event, x, y):
    scale, editor = state['scale'], state['editor']
    point = (x / scale, (y - 100) / scale)
    if event == cv2.EVENT_RBUTTONDOWN and y >= 100:
        editor.select(*point)
    elif event == cv2.EVENT_LBUTTONDOWN and y >= 100:
        editor.begin_drag(point)
    elif event == cv2.EVENT_MOUSEMOVE and editor.preview_rectangle() is not None:
        editor.update_drag(point)
    elif event == cv2.EVENT_LBUTTONUP and editor.preview_rectangle() is not None:
        try:
            editor.end_drag(point)
        except ValueError as exc:
            state['message'] = str(exc)


def run_editor(session, reviewer):
    import cv2
    import numpy as np
    root, data = _session(session)
    records = data['records']
    index, title, state = 0, 'Five behaviors review - still images only', {}
    _load_review_item(np, root, records, index, state)
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, lambda event, x, y, flags, param: _editor_mouse_event(cv2, state, event, x, y))
    try:
        while True:
            cv2.imshow(title, _render_editor_canvas(cv2, np, state, index, len(records)))
            key = cv2.waitKey(30) & 255
            try:
                index, should_exit = _handle_editor_key(key, np, root, records, index, state, reviewer)
                if should_exit:
                    break
            except (ValueError, OSError) as exc:
                state['message'] = str(exc)
    finally:
        cv2.destroyWindow(title)
