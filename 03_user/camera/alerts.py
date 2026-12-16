"""Stateful 3-level alert confirmation FSM and paired evidence saver for realtime camera.

Importing this module performs no filesystem writes or heavy ML/OpenCV imports.
"""
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import sys
import threading

_CODE_DIR = str(Path(__file__).resolve().parents[2] / '01_code')
if _CODE_DIR not in sys.path:
    sys.path.insert(0, _CODE_DIR)

from core.runtime import NAMES, inside_home, require_number, sha256, write_json

ALERT_LEVEL_NORMAL = 'NORMAL'
ALERT_LEVEL_SUSPECT = 'SUSPECT'
ALERT_LEVEL_CONFIRMED = 'CONFIRMED_ALERT'

ALERT_CATEGORY_BEHAVIOR = 'behavior'
ALERT_CATEGORY_LOOKUP_ITEM = 'lookup_item'
ALERT_CATEGORY_PAPER_SUSPECT = 'paper_suspect'
ALERT_CATEGORIES = (
    ALERT_CATEGORY_BEHAVIOR,
    ALERT_CATEGORY_LOOKUP_ITEM,
    ALERT_CATEGORY_PAPER_SUSPECT,
)
_PAPER_SUSPECT_CLASS_NAMES = frozenset({
    'small_paper_suspect', 'small_paper', 'cheat_sheet', 'crib_note', 'small paper', 'cheat sheet',
})

ALERT_BADGE_NORMAL = 'BINH THUONG'
ALERT_BADGE_SUSPECT = 'DANG THEO DOI'
ALERT_BADGE_CONFIRMED = 'CANH BAO DA XAC NHAN'

NON_ALERTABLE_CLASSES = frozenset({'correctPosture', 'person', 'exam_paper'})
DEFAULT_ALERTABLE_CLASSES = tuple(name for name in NAMES if name not in NON_ALERTABLE_CLASSES)
AUX_ALERTABLE_CLASSES = ('cell phone', 'remote', 'book', 'small_paper_suspect')

ALERT_CLASS_VI_LABELS = {
    'backwardMove': 'Quay sau',
    'correctPosture': 'Tu the binh thuong',
    'leftSideMove': 'Quay trai',
    'passingNotes': 'Trao giay',
    'rightSideMove': 'Quay phai',
    'person': 'Nguoi',
    'cell phone': 'Dien thoai',
    'remote': 'Thiet bi cam tay',
    'book': 'Sach/Tai lieu',
    'exam_paper': 'Giay thi',
    'small_paper_suspect': 'Giay nho nghi van',
    'small_paper': 'Giay nho nghi van',
    'cheat_sheet': 'Giay nho nghi van',
}

DEFAULT_ALERT_CONFIG = {
    'alert_confirm_frames': 3,
    'alert_confirm_seconds': 1.0,
    'alert_max_gap_frames': 1,
    'alert_release_frames': 3,
    'alert_cooldown_seconds': 5.0,
    'save_alert_evidence': False,
    'alert_min_conf': None,
    'object_confirm_frames': None,
    'object_confirm_seconds': None,
}
EVIDENCE_FRAME_SOURCES = ('peak_precapture', 'confirm_frame')


def _utc_now_iso():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _safe_class_slug(class_name):
    cleaned = ''.join(ch if ch.isalnum() else '_' for ch in str(class_name))
    return cleaned.strip('_') or 'unknown'


def alert_label_vi(class_name):
    return ALERT_CLASS_VI_LABELS.get(str(class_name), str(class_name))


def alert_category_for_class(class_name):
    """Map an alertable class name to canonical category: behavior, lookup_item, or paper_suspect."""
    name = str(class_name)
    if name in NAMES:
        return ALERT_CATEGORY_BEHAVIOR
    if name.strip().lower().replace('-', '_') in _PAPER_SUSPECT_CLASS_NAMES:
        return ALERT_CATEGORY_PAPER_SUSPECT
    return ALERT_CATEGORY_LOOKUP_ITEM


def _count_confirmed_by_category(confirmed_per_class):
    counts = {category: 0 for category in ALERT_CATEGORIES}
    for cls_name, count in (confirmed_per_class or {}).items():
        category = alert_category_for_class(cls_name)
        counts[category] = counts.get(category, 0) + int(count)
    return counts


def _validate_optional_object_confirm(raw):
    obj_frames = raw.get('object_confirm_frames')
    if obj_frames is not None:
        obj_frames = require_number(
            obj_frames, 'object_confirm_frames', min_val=1, integer=True,
            message='object_confirm_frames must be None or an integer >= 1',
        )
    obj_seconds = raw.get('object_confirm_seconds')
    if obj_seconds is not None:
        obj_seconds = float(require_number(
            obj_seconds, 'object_confirm_seconds', min_val=0.0,
            message='object_confirm_seconds must be None or a finite number >= 0',
        ))
    return obj_frames, obj_seconds


def validate_alert_config(config=None):
    """Validate alert confirmation parameters using core.runtime SSoT guards."""
    raw = dict(DEFAULT_ALERT_CONFIG)
    nullable_keys = ('alert_min_conf', 'object_confirm_frames', 'object_confirm_seconds')
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError('Alert confirmation config must be a dict')
        for key, value in config.items():
            if key in raw and (value is not None or key in nullable_keys):
                raw[key] = value

    confirm_frames = require_number(
        raw['alert_confirm_frames'], 'alert_confirm_frames', min_val=1, integer=True,
        message='alert_confirm_frames must be an integer >= 1',
    )
    confirm_seconds = float(require_number(
        raw['alert_confirm_seconds'], 'alert_confirm_seconds', min_val=0.0,
        message='alert_confirm_seconds must be a finite number >= 0',
    ))
    max_gap_frames = require_number(
        raw['alert_max_gap_frames'], 'alert_max_gap_frames', min_val=0, integer=True,
        message='alert_max_gap_frames must be an integer >= 0',
    )
    release_frames = require_number(
        raw['alert_release_frames'], 'alert_release_frames', min_val=1, integer=True,
        message='alert_release_frames must be an integer >= 1',
    )
    cooldown_seconds = float(require_number(
        raw['alert_cooldown_seconds'], 'alert_cooldown_seconds', min_val=0.0,
        message='alert_cooldown_seconds must be a finite number >= 0',
    ))
    save_evidence = raw['save_alert_evidence']
    if type(save_evidence) is not bool:
        raise ValueError('save_alert_evidence must be a boolean')
    min_conf = raw['alert_min_conf']
    if min_conf is not None:
        min_conf = float(require_number(
            min_conf, 'alert_min_conf', min_val=0.0, max_val=1.0,
            min_inclusive=False, max_inclusive=False,
            message='alert_min_conf must be None or a finite number in (0, 1)',
        ))
    obj_frames, obj_seconds = _validate_optional_object_confirm(raw)
    return {
        'alert_confirm_frames': confirm_frames,
        'alert_confirm_seconds': confirm_seconds,
        'alert_max_gap_frames': max_gap_frames,
        'alert_release_frames': release_frames,
        'alert_cooldown_seconds': cooldown_seconds,
        'save_alert_evidence': save_evidence,
        'alert_min_conf': min_conf,
        'object_confirm_frames': obj_frames,
        'object_confirm_seconds': obj_seconds,
    }


def _collect_class_hits(behavior_boxes, object_boxes, alertable_set, min_conf):
    best_by_class = {}
    for coords, cid, conf in behavior_boxes or ():
        if type(cid) is int and 0 <= cid < len(NAMES):
            cls_name = NAMES[cid]
            if cls_name in alertable_set and (min_conf is None or float(conf) >= min_conf):
                prev = best_by_class.get(cls_name)
                if prev is None or float(conf) > prev[1]:
                    best_by_class[cls_name] = ([int(round(v)) for v in coords], float(conf))
    for item in object_boxes or ():
        if not isinstance(item, dict):
            continue
        cls_name = str(item.get('class_name', ''))
        conf = float(item.get('confidence', 0.0))
        coords = item.get('xyxy')
        if cls_name in alertable_set and coords is not None and (min_conf is None or conf >= min_conf):
            prev = best_by_class.get(cls_name)
            if prev is None or conf > prev[1]:
                best_by_class[cls_name] = ([int(round(v)) for v in coords], conf)
    return best_by_class


def _collect_tracked_hits(behavior_boxes, object_boxes, alertable_set, min_conf, behavior_track_ids):
    best_by_key = {}
    tids = behavior_track_ids if isinstance(behavior_track_ids, (list, tuple)) else ()
    for idx, item in enumerate(behavior_boxes or ()):
        coords, cid, conf = item
        if type(cid) is int and 0 <= cid < len(NAMES):
            cls_name = NAMES[cid]
            if cls_name in alertable_set and (min_conf is None or float(conf) >= min_conf):
                raw_tid = tids[idx] if idx < len(tids) else None
                tid = str(raw_tid) if raw_tid else None
                key = (tid, cls_name)
                prev = best_by_key.get(key)
                if prev is None or float(conf) > prev[1]:
                    best_by_key[key] = ([int(round(v)) for v in coords], float(conf))
    for item in object_boxes or ():
        if not isinstance(item, dict):
            continue
        cls_name = str(item.get('class_name', ''))
        conf = float(item.get('confidence', 0.0))
        coords = item.get('xyxy')
        if cls_name in alertable_set and coords is not None and (min_conf is None or conf >= min_conf):
            raw_tid = item.get('track_id')
            tid = str(raw_tid) if raw_tid else None
            key = (tid, cls_name)
            prev = best_by_key.get(key)
            if prev is None or conf > prev[1]:
                best_by_key[key] = ([int(round(v)) for v in coords], conf)
    return best_by_key


def _class_is_evaluated(cls_name, object_evaluated, paper_evaluated):
    category = alert_category_for_class(cls_name)
    if category == ALERT_CATEGORY_PAPER_SUSPECT:
        return paper_evaluated
    if category == ALERT_CATEGORY_LOOKUP_ITEM:
        return object_evaluated
    return True


def _filter_evaluated_object_boxes(object_boxes, object_evaluated, paper_evaluated):
    if not object_boxes or (not object_evaluated and not paper_evaluated):
        return None
    if object_evaluated and paper_evaluated:
        return object_boxes
    kept = []
    for item in object_boxes:
        if not isinstance(item, dict):
            continue
        category = alert_category_for_class(item.get('class_name', ''))
        if category == ALERT_CATEGORY_PAPER_SUSPECT and paper_evaluated:
            kept.append(item)
        elif category == ALERT_CATEGORY_LOOKUP_ITEM and object_evaluated:
            kept.append(item)
    return kept


def _new_class_slot():
    return {
        'level': ALERT_LEVEL_NORMAL,
        'hits': 0,
        'gap': 0,
        'first_seen_at': None,
        'first_seen_utc': None,
        'last_seen_at': None,
        'last_confirmed_at': None,
        'peak_conf': 0.0,
        'peak_frame_id': None,
        'best_bbox': None,
        'active_record': None,
    }


def _reset_slot_episode(slot):
    slot['level'] = ALERT_LEVEL_NORMAL
    slot['hits'] = 0
    slot['gap'] = 0
    slot['first_seen_at'] = None
    slot['first_seen_utc'] = None
    slot['last_seen_at'] = None
    slot['peak_conf'] = 0.0
    slot['peak_frame_id'] = None
    slot['best_bbox'] = None
    slot['active_record'] = None


def _build_dropped_suspect_record(cls_name, slot, now, *, track_id=None):
    duration = 0.0
    if slot['first_seen_at'] is not None:
        duration = max(0.0, round(float(now) - float(slot['first_seen_at']), 3))
    return {
        'class_name': cls_name,
        'category': alert_category_for_class(cls_name),
        'track_id': track_id,
        'hits': int(slot['hits']),
        'peak_confidence': round(float(slot['peak_conf']), 4),
        'bbox_xyxy': (list(slot['best_bbox']) if slot['best_bbox'] is not None else None),
        'started_at_utc': slot['first_seen_utc'],
        'duration_seconds': duration,
        'peak_frame_id': slot.get('peak_frame_id'),
    }


class AlertConfirmationEngine:
    """Thread-safe per-class (or opt-in per-person) 3-state alert FSM (NORMAL -> SUSPECT -> CONFIRMED_ALERT)."""

    def __init__(
        self, *, alert_config=None, alertable_classes=None, per_person_tracking=False, on_suspect_dropped=None,
    ):
        if type(per_person_tracking) is not bool:
            raise ValueError('per_person_tracking must be a boolean')
        if on_suspect_dropped is not None and not callable(on_suspect_dropped):
            raise ValueError('on_suspect_dropped must be None or callable')
        self.config = validate_alert_config(alert_config)
        self.per_person_tracking = per_person_tracking
        self._on_suspect_dropped = on_suspect_dropped
        base_classes = DEFAULT_ALERTABLE_CLASSES if alertable_classes is None else tuple(alertable_classes)
        self.alertable_classes = tuple(dict.fromkeys(
            str(name) for name in base_classes if str(name) not in NON_ALERTABLE_CLASSES
        ))
        self._alertable_set = frozenset(self.alertable_classes)
        self._aux_alertable_set = frozenset(AUX_ALERTABLE_CLASSES) | frozenset(
            name for name in self.alertable_classes if name not in DEFAULT_ALERTABLE_CLASSES
        )
        self._slots = {} if per_person_tracking else {name: _new_class_slot() for name in self.alertable_classes}
        self._confirmed_alerts = []
        self._confirmed_per_class = {name: 0 for name in self.alertable_classes}
        self._suspect_episodes_total = 0
        self._cooldown_suppressed_total = 0
        self._evidence_records = []
        self._dropped_suspects = deque(maxlen=64)
        self._lock = threading.Lock()

    def _confirm_thresholds_for_class(self, cls_name):
        if cls_name is not None and alert_category_for_class(cls_name) in (
            ALERT_CATEGORY_LOOKUP_ITEM, ALERT_CATEGORY_PAPER_SUSPECT,
        ):
            frames = self.config['object_confirm_frames']
            seconds = self.config['object_confirm_seconds']
            return (
                self.config['alert_confirm_frames'] if frames is None else frames,
                self.config['alert_confirm_seconds'] if seconds is None else seconds,
            )
        return self.config['alert_confirm_frames'], self.config['alert_confirm_seconds']

    def _confirm_slot(self, cls_name, slot, now, *, track_id=None):
        slot['level'] = ALERT_LEVEL_CONFIRMED
        cooldown = self.config['alert_cooldown_seconds']
        last_conf = slot['last_confirmed_at']
        if last_conf is not None and (now - last_conf) < cooldown:
            self._cooldown_suppressed_total += 1
            return None
        slot['last_confirmed_at'] = now
        alert_seq = len(self._confirmed_alerts) + 1
        duration = max(0.0, round(now - slot['first_seen_at'], 3))
        record = {
            'alert_id': f'alert_{alert_seq:04d}',
            'class_name': cls_name,
            'category': alert_category_for_class(cls_name),
            'label_vi': alert_label_vi(cls_name),
            'started_at_utc': slot['first_seen_utc'],
            'confirmed_at_utc': _utc_now_iso(),
            'duration_seconds': duration,
            'hit_frames': slot['hits'],
            'peak_confidence': round(slot['peak_conf'], 4),
            'bbox_xyxy': list(slot['best_bbox']),
            'evidence_hud_path': None,
            'evidence_raw_path': None,
        }
        if self.per_person_tracking:
            record['track_id'] = track_id
        slot['active_record'] = record
        self._confirmed_alerts.append(record)
        self._confirmed_per_class[cls_name] = self._confirmed_per_class.get(cls_name, 0) + 1
        return record

    def _step_class_hit(self, cls_name, slot, bbox, conf, now, *, track_id=None, frame_id=None):
        if slot['level'] == ALERT_LEVEL_NORMAL:
            slot['level'] = ALERT_LEVEL_SUSPECT
            slot['hits'] = 1
            slot['gap'] = 0
            slot['first_seen_at'] = now
            slot['first_seen_utc'] = _utc_now_iso()
            slot['last_seen_at'] = now
            slot['peak_conf'] = conf
            slot['peak_frame_id'] = frame_id
            slot['best_bbox'] = list(bbox)
            self._suspect_episodes_total += 1
        else:
            slot['hits'] += 1
            slot['gap'] = 0
            slot['last_seen_at'] = now
            if conf >= slot['peak_conf']:
                slot['peak_conf'] = conf
                slot['peak_frame_id'] = frame_id
                slot['best_bbox'] = list(bbox)

        if slot['level'] == ALERT_LEVEL_SUSPECT:
            elapsed = max(0.0, now - slot['first_seen_at'])
            target_frames, target_seconds = self._confirm_thresholds_for_class(cls_name)
            if slot['hits'] >= target_frames and elapsed >= target_seconds:
                return self._confirm_slot(cls_name, slot, now, track_id=track_id)
            return None

        active = slot['active_record']
        if active is not None:
            active['duration_seconds'] = max(0.0, round(now - slot['first_seen_at'], 3))
            active['hit_frames'] = slot['hits']
            active['peak_confidence'] = round(slot['peak_conf'], 4)
            active['bbox_xyxy'] = list(slot['best_bbox'])
        return None

    def _step_class_miss(self, cls_name, slot, now, *, track_id=None):
        if slot['level'] == ALERT_LEVEL_NORMAL:
            return None
        slot['gap'] += 1
        if slot['level'] == ALERT_LEVEL_SUSPECT and slot['gap'] > self.config['alert_max_gap_frames']:
            dropped = _build_dropped_suspect_record(cls_name, slot, now, track_id=track_id)
            _reset_slot_episode(slot)
            return dropped
        if slot['level'] == ALERT_LEVEL_CONFIRMED and slot['gap'] >= self.config['alert_release_frames']:
            _reset_slot_episode(slot)
        return None

    def _evaluate_tracked_unlocked(self, hits, ts, object_evaluated, paper_evaluated, frame_id):
        newly_confirmed, dropped = [], []
        all_keys = sorted(
            set(self._slots) | set(hits),
            key=lambda item: ('' if item[0] is None else item[0], item[1]),
        )
        for key in all_keys:
            tid, cls_name = key
            if not _class_is_evaluated(cls_name, object_evaluated, paper_evaluated):
                continue
            if key in hits:
                slot = self._slots.setdefault(key, _new_class_slot())
                bbox, conf = hits[key]
                created = self._step_class_hit(cls_name, slot, bbox, conf, ts, track_id=tid, frame_id=frame_id)
                if created is not None:
                    newly_confirmed.append(created)
            else:
                drop_rec = self._step_class_miss(cls_name, self._slots[key], ts, track_id=tid)
                if drop_rec is not None:
                    dropped.append(drop_rec)
        cooldown = self.config['alert_cooldown_seconds']
        for key in list(self._slots):
            slot = self._slots[key]
            if slot['level'] == ALERT_LEVEL_NORMAL:
                last_c = slot['last_confirmed_at']
                if last_c is None or (ts - last_c) >= cooldown:
                    del self._slots[key]
        return newly_confirmed, dropped

    def _evaluate_class_unlocked(self, hits, ts, object_evaluated, paper_evaluated, frame_id):
        newly_confirmed, dropped = [], []
        for cls_name in self.alertable_classes:
            if not _class_is_evaluated(cls_name, object_evaluated, paper_evaluated):
                continue
            slot = self._slots[cls_name]
            if cls_name in hits:
                bbox, conf = hits[cls_name]
                created = self._step_class_hit(cls_name, slot, bbox, conf, ts, frame_id=frame_id)
                if created is not None:
                    newly_confirmed.append(created)
            else:
                drop_rec = self._step_class_miss(cls_name, slot, ts)
                if drop_rec is not None:
                    dropped.append(drop_rec)
        return newly_confirmed, dropped

    def evaluate_frame(
        self, behavior_boxes, *, now, object_boxes=None, object_evaluated=True,
        paper_evaluated=None, behavior_track_ids=None, frame_id=None,
    ):
        """Advance FSM once per AI call; return (newly_confirmed_records, snapshot)."""
        ts = float(require_number(now, 'now', message='now must be a finite number'))
        if type(object_evaluated) is not bool:
            raise ValueError('object_evaluated must be a boolean')
        resolved_paper_eval = object_evaluated if paper_evaluated is None else paper_evaluated
        if type(resolved_paper_eval) is not bool:
            raise ValueError('paper_evaluated must be None or a boolean')
        if frame_id is not None:
            require_number(frame_id, 'frame_id', integer=True, message='frame_id must be an integer or None')
        active_objs = _filter_evaluated_object_boxes(object_boxes, object_evaluated, resolved_paper_eval)
        if self.per_person_tracking:
            hits = _collect_tracked_hits(
                behavior_boxes, active_objs, self._alertable_set, self.config['alert_min_conf'], behavior_track_ids,
            )
        else:
            hits = _collect_class_hits(
                behavior_boxes, active_objs, self._alertable_set, self.config['alert_min_conf'],
            )
        with self._lock:
            if self.per_person_tracking:
                newly_confirmed, dropped = self._evaluate_tracked_unlocked(
                    hits, ts, object_evaluated, resolved_paper_eval, frame_id,
                )
            else:
                newly_confirmed, dropped = self._evaluate_class_unlocked(
                    hits, ts, object_evaluated, resolved_paper_eval, frame_id,
                )
            if dropped:
                self._dropped_suspects.extend(dropped)
            snap = self._build_snapshot_unlocked(ts)
        if dropped and self._on_suspect_dropped is not None:
            for item in dropped:
                self._on_suspect_dropped(dict(item))
        return newly_confirmed, snap

    def consume_dropped_suspects(self):
        with self._lock:
            items = [dict(r) for r in self._dropped_suspects]
            self._dropped_suspects.clear()
            return items

    def _iter_snapshot_slots_unlocked(self):
        if not self.per_person_tracking:
            for cls_name in self.alertable_classes:
                yield None, cls_name, self._slots[cls_name]
            return
        for key in sorted(self._slots, key=lambda item: ('' if item[0] is None else item[0], item[1])):
            yield key[0], key[1], self._slots[key]

    def _build_snapshot_unlocked(self, now=None):
        confirmed_cls, suspect_cls = [], []
        confirmed_tracks, suspect_tracks = [], []
        primary_tid, primary_name, primary_slot = None, None, None
        for tid, cls_name, slot in self._iter_snapshot_slots_unlocked():
            if slot['level'] == ALERT_LEVEL_CONFIRMED:
                if cls_name not in confirmed_cls:
                    confirmed_cls.append(cls_name)
                if self.per_person_tracking:
                    confirmed_tracks.append((tid, cls_name))
                if primary_slot is None or primary_slot['level'] != ALERT_LEVEL_CONFIRMED or slot['peak_conf'] > primary_slot['peak_conf']:
                    primary_tid, primary_name, primary_slot = tid, cls_name, slot
            elif slot['level'] == ALERT_LEVEL_SUSPECT:
                if cls_name not in suspect_cls:
                    suspect_cls.append(cls_name)
                if self.per_person_tracking:
                    suspect_tracks.append((tid, cls_name))
                if primary_slot is None or (primary_slot['level'] == ALERT_LEVEL_SUSPECT and slot['peak_conf'] > primary_slot['peak_conf']):
                    primary_tid, primary_name, primary_slot = tid, cls_name, slot

        if confirmed_cls:
            level, badge = ALERT_LEVEL_CONFIRMED, ALERT_BADGE_CONFIRMED
        elif suspect_cls:
            level, badge = ALERT_LEVEL_SUSPECT, ALERT_BADGE_SUSPECT
        else:
            level, badge = ALERT_LEVEL_NORMAL, ALERT_BADGE_NORMAL

        primary_dur = 0.0
        if primary_slot is not None and primary_slot['first_seen_at'] is not None:
            ref_t = float(now) if now is not None else float(primary_slot['last_seen_at'] or primary_slot['first_seen_at'])
            primary_dur = max(0.0, round(ref_t - primary_slot['first_seen_at'], 3))

        snap = {
            'level': level,
            'badge_text': badge,
            'confirmed_classes': tuple(confirmed_cls),
            'suspect_classes': tuple(suspect_cls),
            'primary_class': primary_name,
            'primary_label_vi': alert_label_vi(primary_name) if primary_name else None,
            'primary_hits': primary_slot['hits'] if primary_slot else 0,
            'confirm_frames_target': self._confirm_thresholds_for_class(primary_name)[0],
            'primary_duration_seconds': primary_dur,
            'confirmed_events_total': len(self._confirmed_alerts),
            'cooldown_suppressed_total': self._cooldown_suppressed_total,
        }
        if self.per_person_tracking:
            snap['primary_track_id'] = primary_tid
            snap['confirmed_tracks'] = tuple(confirmed_tracks)
            snap['suspect_tracks'] = tuple(suspect_tracks)
        return snap

    def get_alert_snapshot(self, now=None):
        ts = None if now is None else float(require_number(now, 'now', message='now must be a finite number'))
        with self._lock:
            return self._build_snapshot_unlocked(ts)

    def shift_pause_offset(self, paused_seconds):
        """Shift active monotonic timestamps forward so paused time never fakes duration."""
        delta = float(require_number(
            paused_seconds, 'paused_seconds', min_val=0.0,
            message='paused_seconds must be a finite number >= 0',
        ))
        if delta == 0.0:
            return
        with self._lock:
            for slot in self._slots.values():
                for key in ('first_seen_at', 'last_seen_at', 'last_confirmed_at'):
                    if slot[key] is not None:
                        slot[key] += delta

    def clear_state(self):
        """Reset active suspect/confirmed streaks on disconnect without deleting logged alerts."""
        with self._lock:
            if self.per_person_tracking:
                self._slots.clear()
            else:
                for slot in self._slots.values():
                    _reset_slot_episode(slot)

    def attach_evidence_record(self, alert_id, evidence_record):
        with self._lock:
            self._evidence_records.append(dict(evidence_record))
            for item in self._confirmed_alerts:
                if item['alert_id'] == alert_id:
                    item['evidence_hud_path'] = evidence_record['hud_path']
                    item['evidence_raw_path'] = evidence_record['raw_path']
                    if 'evidence_frame_source' in evidence_record:
                        item['evidence_frame_source'] = evidence_record['evidence_frame_source']
                    break

    def get_evidence_records(self):
        with self._lock:
            return [dict(r) for r in self._evidence_records]

    def build_alert_summary(self, *, evidence_manifest_path=None):
        with self._lock:
            snap = self._build_snapshot_unlocked()
            by_category = _count_confirmed_by_category(self._confirmed_per_class)
            summary = {
                'schema_version': '1.0',
                'config': {**self.config, 'alert_classes': list(self.alertable_classes)},
                'per_person_tracking': self.per_person_tracking,
                'final_level': snap['level'],
                'suspect_episodes_total': self._suspect_episodes_total,
                'confirmed_alerts_total': len(self._confirmed_alerts),
                'cooldown_suppressed_total': self._cooldown_suppressed_total,
                'confirmed_per_class': dict(self._confirmed_per_class),
                'confirmed_alerts_by_category': by_category,
                'evidence_pairs_saved': len(self._evidence_records),
                'evidence_manifest': str(evidence_manifest_path) if evidence_manifest_path else None,
            }
            alerts_copy = [dict(item) for item in self._confirmed_alerts]
        return summary, alerts_copy


def save_alert_evidence_pair(
    cv2_mod, run_dir, raw_frame, hud_frame, alert_record, *,
    frame_id, source, source_mode, mirror_preview=False, evidence_frame_source='confirm_frame',
):
    """Persist paired clean raw + HUD-annotated JPEGs for one confirmed alert."""
    if evidence_frame_source not in EVIDENCE_FRAME_SOURCES:
        raise ValueError(f'evidence_frame_source must be one of: {", ".join(EVIDENCE_FRAME_SOURCES)}')
    ev_dir = inside_home(Path(run_dir) / 'alert_evidence')
    ev_dir.mkdir(parents=True, exist_ok=True)
    slug = _safe_class_slug(alert_record['class_name'])
    aid = alert_record['alert_id']
    raw_name, hud_name = f'{aid}_{slug}_raw.jpg', f'{aid}_{slug}_hud.jpg'
    raw_path, hud_path = inside_home(ev_dir / raw_name), inside_home(ev_dir / hud_name)
    if not cv2_mod.imwrite(str(raw_path), raw_frame):
        raise OSError(f'Failed to save alert raw evidence: {raw_path}')
    if not cv2_mod.imwrite(str(hud_path), hud_frame):
        raise OSError(f'Failed to save alert HUD evidence: {hud_path}')
    h, w = int(raw_frame.shape[0]), int(raw_frame.shape[1])
    return {
        'alert_id': aid,
        'class_name': alert_record['class_name'],
        'label_vi': alert_record['label_vi'],
        'frame_id': int(frame_id) if frame_id is not None else None,
        'evidence_frame_source': str(evidence_frame_source),
        'width': w,
        'height': h,
        'raw_filename': raw_name,
        'raw_path': str(raw_path),
        'raw_sha256': sha256(raw_path),
        'hud_filename': hud_name,
        'hud_path': str(hud_path),
        'hud_sha256': sha256(hud_path),
        'captured_utc': _utc_now_iso(),
        'source': str(source),
        'source_mode': str(source_mode),
        'mirror_preview': bool(mirror_preview),
        'approved': False,
        'training_accepted': False,
        'annotation_origin': 'alert_evidence_capture',
    }


def write_evidence_manifest(run_dir, records, *, source, source_mode, mirror_preview=False):
    if not records:
        return None
    manifest_path = inside_home(Path(run_dir) / 'alert_evidence' / 'evidence_manifest.json')
    write_json(manifest_path, {
        'schema_version': '1.0',
        'run_dir': str(run_dir),
        'source': str(source),
        'source_mode': str(source_mode),
        'mirror_preview': bool(mirror_preview),
        'approved': False,
        'training_accepted': False,
        'annotation_origin': 'alert_evidence_capture',
        'count': len(records),
        'records': list(records),
    })
    return manifest_path
