"""اكتشاف الوجوه (SCRFD) وتمثيلها (MobileFaceNet) والمطابقة مع قاعدة الوجوه المعروفة."""
import cv2
import numpy as np

from ..imutil import nms

ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)


class Face:
    __slots__ = ("box", "kps", "score", "embedding")

    def __init__(self, box, kps, score):
        self.box = box
        self.kps = kps
        self.score = score
        self.embedding = None


class FaceEngine:
    def __init__(self, det_session, emb_session, det_size=640, thresh=0.5, nms_thresh=0.4):
        self.d = det_session
        self.e = emb_session
        self.det_size = int(det_size)
        self.thresh = float(thresh)
        self.nms_thresh = float(nms_thresh)

    def detect(self, bgr):
        if bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        scale = self.det_size / float(max(h, w))
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        canvas = np.zeros((self.det_size, self.det_size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        blob = (canvas.astype(np.float32) - 127.5) / 128.0
        blob = np.ascontiguousarray(blob.transpose(2, 0, 1)[None])
        outs = self.d.run({self.d.input_name: blob})

        groups = {1: [], 4: [], 10: []}
        for o in outs:
            o = np.squeeze(np.asarray(o, dtype=np.float32))
            if o.ndim == 1:
                o = o[:, None]
            if o.ndim != 2:
                continue
            c = o.shape[-1]
            if c in groups:
                groups[c].append(o)
            elif o.shape[0] in groups:
                groups[c if c in groups else o.shape[0]].append(o.T)
        if not (groups[1] and groups[4]):
            return []
        for k in groups:
            groups[k].sort(key=lambda a: -a.shape[0])
        if not groups[10]:
            groups[10] = [np.zeros((a.shape[0], 10), np.float32) for a in groups[1]]

        faces = []
        for si, stride in enumerate((8, 16, 32)):
            if si >= len(groups[1]) or si >= len(groups[4]) or si >= len(groups[10]):
                break
            scores = groups[1][si].reshape(-1)
            bbox = groups[4][si].reshape(-1, 4) * stride
            kps = groups[10][si].reshape(-1, 10) * stride
            n = scores.shape[0]
            fh = self.det_size // stride
            ax, ay = np.meshgrid(np.arange(fh), np.arange(fh))
            centers = np.stack([ax.reshape(-1), ay.reshape(-1)], axis=1).astype(np.float32) * stride
            na = max(1, n // max(1, fh * fh))
            centers = np.repeat(centers[:, None, :], na, axis=1).reshape(-1, 2)
            if centers.shape[0] != n:
                continue
            pos = np.where(scores >= self.thresh)[0]
            if pos.size == 0:
                continue
            b = bbox[pos]
            c = centers[pos]
            boxes = np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], axis=1) / scale
            k = kps[pos]
            cx = c[:, 0:1] + k[:, 0::2]
            cy = c[:, 1:2] + k[:, 1::2]
            kpss = np.stack([cx, cy], axis=2).reshape(-1, 5, 2) / scale
            sc = scores[pos]
            keep = nms(boxes, sc, self.nms_thresh)
            for i in keep:
                x1, y1, x2, y2 = boxes[i]
                x1 = float(min(max(x1, 0), w)); y1 = float(min(max(y1, 0), h))
                x2 = float(min(max(x2, 0), w)); y2 = float(min(max(y2, 0), h))
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                faces.append(Face((x1, y1, x2, y2), kpss[i].astype(np.float32), float(sc[i])))
        faces.sort(key=lambda f: -f.score)
        return faces

    def embed(self, bgr, kps):
        M, _ = cv2.estimateAffinePartial2D(np.asarray(kps, np.float32), ARCFACE_DST, method=cv2.LMEDS)
        if M is None:
            return None
        aligned = cv2.warpAffine(bgr, M, (112, 112), borderValue=0)
        x = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        x = (x - 127.5) / 127.5
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        out = self.e.run({self.e.input_name: x})[0].reshape(-1).astype(np.float32)
        n = float(np.linalg.norm(out))
        return out / n if n > 0 else out

    @staticmethod
    def match(emb, gallery, thresh):
        """gallery: قائمة (الاسم، المتجه). يعيد (الاسم أو None، أفضل تشابه)."""
        best_name, best_sim = None, -1.0
        for name, ref in gallery:
            ref = np.asarray(ref, np.float32).reshape(-1)
            if ref.shape[0] != emb.shape[0]:
                continue
            sim = float(np.dot(emb, ref))
            if sim > best_sim:
                best_sim, best_name = sim, name
        if best_sim >= thresh:
            return best_name, best_sim
        return None, best_sim
