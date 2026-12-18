"""قراءة النص (OCR) بنماذج PaddleOCR PP-OCRv5 بصيغة ONNX/TFLite مع فك ترميز CTC."""
import cv2
import numpy as np

from ..imutil import softmax


def load_charset(path):
    """يقرأ قائمة المحارف من ملف inference.yml دون الحاجة لمكتبة YAML."""
    out = []
    on = False
    with open(path, encoding="utf-8") as f:
        for ln in f.read().splitlines():
            if not on:
                if ln.strip() == "character_dict:":
                    on = True
                continue
            if not ln.startswith("  - "):
                if ln.strip():
                    break
                continue
            v = ln[4:]
            if len(v) >= 2 and v[0] == "'" and v[-1] == "'":
                v = v[1:-1].replace("''", "'")
            elif len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                v = v[1:-1]
            out.append(v)
    return out


class RecModel:
    def __init__(self, session, charset, img_h=48, img_w=320):
        self.s = session
        self.charset = list(charset)
        self.img_h = int(img_h)
        shp = session.input_shape or []
        w = shp[-1] if shp and isinstance(shp[-1], int) and shp[-1] > 0 else None
        self.fixed_w = w
        self.img_w = int(w or img_w)

    def recognize(self, bgr):
        """يعيد (النص، الثقة)."""
        if bgr is None or bgr.size == 0:
            return "", 0.0
        h, w = bgr.shape[:2]
        if h < 4 or w < 4:
            return "", 0.0
        ratio = w / float(h)
        tw = int(min(self.img_w, max(8, np.ceil(self.img_h * ratio))))
        img = cv2.resize(bgr, (tw, self.img_h), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = (img - 0.5) / 0.5
        x = img.transpose(2, 0, 1)
        if self.fixed_w:
            pad = self.fixed_w - tw
            if pad > 0:
                x = np.pad(x, ((0, 0), (0, 0), (0, pad)))
        else:
            rem = tw % 32
            if rem:
                x = np.pad(x, ((0, 0), (0, 0), (0, 32 - rem)))
        out = self.s.run({self.s.input_name: np.ascontiguousarray(x[None], dtype=np.float32)})[0]
        return self._decode(out)

    def _decode(self, out):
        out = np.squeeze(out)
        if out.ndim != 2:
            return "", 0.0
        n = len(self.charset) + 1
        if out.shape[1] != n and out.shape[0] == n:
            out = out.T
        row = out.astype(np.float64)
        if row.min() < 0 or np.abs(row.sum(1) - 1).max() > 0.05:
            row = softmax(row)
        idx = row.argmax(1)
        prob = row.max(1)
        chars, confs = [], []
        prev = -1
        for t in range(idx.shape[0]):
            i = int(idx[t])
            if i != 0 and i != prev and i - 1 < len(self.charset):
                chars.append(self.charset[i - 1])
                confs.append(float(prob[t]))
            prev = i
        if not chars:
            return "", 0.0
        return "".join(chars), float(np.mean(confs))
