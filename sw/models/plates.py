"""اكتشاف لوحة السيارة وقراءة رقمها (عربي + لاتيني)."""
import re
from dataclasses import dataclass

import numpy as np

from ..imutil import crop_box
from .detector import YoloDetector

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# مقابل الحروف في اللوحات السعودية/الخليجية
_SAUDI_LETTERS = {
    "أ": "A", "ا": "A", "إ": "A", "آ": "A", "ء": "A", "ئ": "A",
    "ب": "B", "ح": "J", "د": "D", "ر": "R", "س": "S", "ص": "X", "ط": "T",
    "ع": "E", "ق": "G", "ك": "K", "ل": "L", "م": "Z", "ن": "N", "ه": "H",
    "ة": "H", "و": "U", "ؤ": "U", "ى": "V", "ي": "Y",
}

_KEEP = re.compile(r"[^0-9A-Za-zء-ي٠-٩]")


def normalize_plate(text):
    if not text:
        return ""
    t = text.translate(_AR_DIGITS)
    t = _KEEP.sub("", t)
    return t.upper()


def to_latin(text):
    """يحوّل اللوحة العربية إلى ما يقابلها بالحروف اللاتينية (النظام السعودي)."""
    return "".join(_SAUDI_LETTERS.get(ch, ch) for ch in text or "")


def plate_score(text, conf):
    """يرجّح الأرقام على النصوص الجانبية مثل اسم الدولة."""
    if not text:
        return 0.0
    digits = sum(ch.isdigit() for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    n = len(text)
    if digits >= 3 and 4 <= n <= 10:
        k = 1.0
    elif digits >= 1 and n >= 3:
        k = 0.8
    elif digits == 0 and letters >= 3:
        k = 0.35
    else:
        k = 0.5
    return float(conf) * k


@dataclass
class PlateReading:
    text: str
    latin: str
    conf: float
    box: tuple = None
    alt: str = ""
    lang: str = ""


class PlateReader:
    def __init__(self, det_session, rec_models, conf=0.30, imgsz=640):
        self.det = YoloDetector(det_session, ["plate"], imgsz=imgsz, conf=conf, iou=0.45)
        self.rec = dict(rec_models)  # lang -> RecModel

    def read(self, img, max_plates=2):
        """يبحث عن لوحة في الصورة (يُفضّل قصاصة السيارة) ويعيد أفضل قراءة."""
        dets = self.det.detect(img)
        best = None
        for d in dets[:max_plates]:
            crop = crop_box(img, d.box, pad=0.05)
            if crop is None:
                continue
            cands = self._read_crop(crop)
            if not cands:
                continue
            cands.sort(key=lambda c: -c[0])
            score, text, conf, lang = cands[0]
            alt = ""
            for c in cands[1:]:
                if c[1] != text and c[2] >= 0.6:
                    alt = c[1]
                    break
            if best is None or score > best[0]:
                best = (score, PlateReading(text=text, latin=to_latin(text), conf=conf, box=d.box, alt=alt, lang=lang))
        return best[1] if best else None

    def _read_crop(self, crop):
        h, w = crop.shape[:2]
        subs = [crop]
        if h >= 24 and (w / float(h)) < 3.2:
            subs.append(crop[: h // 2 + 2])      # اللوحات ذات السطرين
            subs.append(crop[h // 2 - 2:])
        out = []
        seen = set()
        for si, sub in enumerate(subs):
            for lang, m in self.rec.items():
                text, conf = m.recognize(sub)
                text = normalize_plate(text)
                if not text or text in seen:
                    continue
                seen.add(text)
                out.append((plate_score(text, conf), text, conf, lang, si))
        # في اللوحات ذات السطرين: إذا كانت قراءة أحد النصفين (أرقام) جزءاً من قراءة اللوحة كاملة، نفضّل النصف
        halves = [t for _, t, c, _, si in out if si > 0 and c >= 0.6 and sum(ch.isdigit() for ch in t) >= 3]
        if halves:
            out = [c for c in out if not (c[4] == 0 and any(c[1].endswith(h) and len(c[1]) > len(h) for h in halves))]
        return [c[:4] for c in out]
