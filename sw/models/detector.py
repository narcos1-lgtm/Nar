"""كاشف YOLO (سيارات، أشخاص، حيوانات، لوحات)."""
from dataclasses import dataclass

import cv2
import numpy as np

from ..imutil import letterbox, nms, xywh2xyxy

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]


@dataclass
class Detection:
    box: tuple
    score: float
    cls: int
    name: str


class YoloDetector:
    """يعمل مع مخرجات YOLO11 (بدون NMS داخل النموذج) ومع النماذج المصدّرة بصيغة TFLite."""

    def __init__(self, session, names, imgsz=640, conf=0.35, iou=0.5):
        self.s = session
        self.names = list(names)
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)

    def _preprocess(self, bgr):
        img, r, (dx, dy) = letterbox(bgr, (self.imgsz, self.imgsz))
        x = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return np.ascontiguousarray(x.transpose(2, 0, 1)[None]), r, dx, dy

    def detect(self, bgr):
        if bgr is None or bgr.size == 0:
            return []
        h, w = bgr.shape[:2]
        x, r, dx, dy = self._preprocess(bgr)
        out = np.asarray(self.s.run({self.s.input_name: x})[0], np.float32)
        nc = len(self.names)
        if out.ndim == 3 and out.shape[-1] == 6:
            # نموذج يحتوي NMS داخله: [1, K, 6] = x1, y1, x2, y2, score, class
            o = out.reshape(-1, 6)
            m = o[:, 4] >= self.conf
            if not m.any():
                return []
            boxes = o[m, :4].astype(np.float32)
            conf = o[m, 4].astype(np.float32)
            cid = o[m, 5].astype(np.int32)
            off = (cid.astype(np.float32) * 4096.0)[:, None]
            keep = nms(boxes + off, conf, self.iou)
            boxes, conf, cid = boxes[keep], conf[keep], cid[keep]
        else:
            out = np.squeeze(out)
            if out.ndim != 2:
                return []
            if out.shape[0] == 4 + nc and out.shape[1] != 4 + nc:
                out = out.T
            elif out.shape[1] != 4 + nc and out.shape[0] < out.shape[1]:
                out = out.T
            if out.shape[1] < 5:
                return []
            boxes = out[:, :4]
            scores = out[:, 4:4 + nc]
            cid = scores.argmax(1)
            conf = scores.max(1)
            m = conf >= self.conf
            if not m.any():
                return []
            boxes = xywh2xyxy(boxes[m].astype(np.float32))
            cid = cid[m]
            conf = conf[m].astype(np.float32)
            # NMS لكل فئة
            off = (cid.astype(np.float32) * 4096.0)[:, None]
            keep = nms(boxes + off, conf, self.iou)
            boxes, conf, cid = boxes[keep], conf[keep], cid[keep]
        dets = []
        for i in keep:
            x1 = (boxes[i, 0] - dx) / r
            y1 = (boxes[i, 1] - dy) / r
            x2 = (boxes[i, 2] - dx) / r
            y2 = (boxes[i, 3] - dy) / r
            x1 = float(min(max(x1, 0), w)); y1 = float(min(max(y1, 0), h))
            x2 = float(min(max(x2, 0), w)); y2 = float(min(max(y2, 0), h))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            dets.append(Detection((x1, y1, x2, y2), float(conf[i]), int(cid[i]), self.names[int(cid[i])]))
        dets.sort(key=lambda d: -d.score)
        return dets
