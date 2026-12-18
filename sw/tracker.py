"""تتبع بسيط بالـ IoU مع تقادم زمني (مناسب لمعدل إطارات منخفض)."""
from .imutil import box_area, iou


class Track:
    __slots__ = ("id", "kind", "box", "score", "label", "hits", "first_ts", "last_ts",
                 "best_box", "best_area", "state", "meta", "emitted", "lost")

    def __init__(self, tid, kind, box, score, label, ts, meta=None):
        self.id = tid
        self.kind = kind
        self.box = box
        self.score = score
        self.label = label
        self.hits = 1
        self.first_ts = ts
        self.last_ts = ts
        self.best_box = box
        self.best_area = box_area(box)
        self.state = {}
        self.meta = meta or {}
        self.emitted = False
        self.lost = False


class Tracker:
    def __init__(self, iou_thres=0.3, max_age_s=3.0):
        self.iou_thres = float(iou_thres)
        self.max_age_s = float(max_age_s)
        self.active = []
        self.lost = []
        self._next = 1

    def update(self, inputs, ts):
        """inputs: قائمة (kind, box, score, label, meta). يعيد المسارات النشطة."""
        matched = set()
        order = sorted(range(len(inputs)), key=lambda i: -inputs[i][2])
        by_id = {t.id: t for t in self.active}
        for i in order:
            kind, box, score, label, meta = inputs[i]
            best, best_iou = None, self.iou_thres
            for tr in self.active:
                if tr.id in matched or tr.kind != kind:
                    continue
                if kind in ("vehicle", "animal") and tr.label != label:
                    continue
                v = iou(box, tr.box)
                if v > best_iou:
                    best_iou, best = v, tr
            if best is None:
                tr = Track(self._next, kind, box, score, label, ts, meta)
                self._next += 1
                self.active.append(tr)
                matched.add(tr.id)
            else:
                best.box = box
                best.score = score
                best.hits += 1
                best.last_ts = ts
                best.meta = meta or best.meta
                a = box_area(box)
                if a > best.best_area:
                    best.best_box = box
                    best.best_area = a
                matched.add(best.id)
        keep = []
        for tr in self.active:
            if tr.id in matched:
                keep.append(tr)
            elif ts - tr.last_ts > self.max_age_s:
                tr.lost = True
                self.lost.append(tr)
            else:
                keep.append(tr)
        self.active = keep
        return self.active

    def take_lost(self):
        out = self.lost
        self.lost = []
        return out

    def reset(self):
        self.active = []
        self.lost = []
