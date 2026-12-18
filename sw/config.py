"""إعدادات النظام. تُقرأ من config.json بجانب المشروع إن وُجد."""
import json
import os
from dataclasses import dataclass, asdict, field

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@dataclass
class Config:
    # المسارات
    data_dir: str = os.path.join(ROOT, "data")
    model_dir: str = os.path.join(ROOT, "models")

    # الكاميرا (للنسخة المكتبية)
    camera_index: int = 0
    camera_source: str = ""      # ملف فيديو أو رابط RTSP؛ يسبق camera_index
    camera_rotate: int = 0       # 0 / 90 / 180 / 270
    camera_flip: bool = False
    camera_zoom: float = 1.0      # تقريب رقمي (1.0 إلى 10) — يفيد لقراءة اللوحات البعيدة

    # الكشف العام
    det_imgsz: int = 640
    det_conf: float = 0.35
    det_iou: float = 0.50
    vehicles: tuple = ("car", "truck", "bus", "motorcycle")
    animals: tuple = ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe")
    persons: bool = True

    # اللوحات
    plates: bool = True
    plate_conf: float = 0.30
    plate_every: int = 2          # كل كم إطار تُقرأ اللوحة
    max_plate_reads: int = 6      # أقصى عدد قراءات لكل سيارة
    min_vehicle_area: int = 15000  # بكسل مربع

    # الوجوه
    faces: bool = True
    face_conf: float = 0.50
    face_sim_thresh: float = 0.38
    face_every: int = 2
    face_full_frame: bool = True   # كشف الوجوه من كامل الإطار عند عدم اكتشاف شخص
    face_det_size: int = 640
    save_unknown_faces: bool = True

    # الحيوانات
    species: bool = True
    species_min_prob: float = 0.20
    frame_animal_scan: bool = True   # مسح كامل الإطار لاكتشاف حيوانات خارج فئات COCO
    frame_scan_every_s: float = 4.0
    frame_scan_min_prob: float = 0.45

    # التتبع والإخراج
    min_hits: int = 2
    max_age_s: float = 3.0
    emit_after_s: float = 2.0
    track_iou: float = 0.30

    # الإشعارات والحفظ
    notify: bool = True
    notify_vehicles: bool = True
    notify_faces: bool = True
    notify_animals: bool = True
    notify_repeat_s: float = 120.0
    save_full_frame: bool = True
    jpeg_quality: int = 85

    threads: int = 0  # 0 = تلقائي

    def to_json(self):
        d = asdict(self)
        for k, v in list(d.items()):
            if isinstance(v, tuple):
                d[k] = list(v)
        return json.dumps(d, ensure_ascii=False, indent=2)


def load_config(path=None):
    cfg = Config()
    path = path or os.path.join(ROOT, "config.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for k, v in data.items():
            if hasattr(cfg, k):
                cur = getattr(cfg, k)
                if isinstance(cur, tuple) and isinstance(v, list):
                    v = tuple(v)
                setattr(cfg, k, v)
    return cfg
