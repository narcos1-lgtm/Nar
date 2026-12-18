"""خط المعالجة: إطار واحد -> أحداث (سيارة ولوحة، وجه، حيوان)."""
import base64
import os
import time

import cv2
import numpy as np

from .imutil import box_area, nms
from .models.detector import COCO_NAMES, YoloDetector
from .models.faces import FaceEngine
from .models.ocr import RecModel, load_charset
from .models.plates import PlateReader
from .models.species import COARSE_AR, SpeciesClassifier, load_imagenet_names
from .runtime import load_session
from .tracker import Tracker

VEHICLE_AR = {"car": "سيارة", "truck": "شاحنة", "bus": "حافلة", "motorcycle": "دراجة نارية"}


def estimate_color(bgr):
    """لون السيارة التقريبي (بالعربية) من منتصف القصاصة."""
    h, w = bgr.shape[:2]
    if h < 8 or w < 8:
        return ""
    roi = bgr[int(h * 0.25):int(h * 0.75), int(w * 0.2):int(w * 0.8)]
    if roi.size == 0:
        return ""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H = hsv[..., 0].astype(np.float32)
    S = hsv[..., 1].astype(np.float32)
    V = hsv[..., 2].astype(np.float32)
    v_med = float(np.median(V))
    s_med = float(np.median(S))
    if v_med < 55:
        return "أسود"
    if s_med < 45:
        if v_med > 190:
            return "أبيض"
        return "فضي" if v_med > 120 else "رمادي"
    m = (S > 60) & (V > 60)
    if m.sum() < 0.1 * m.size:
        return "أبيض" if v_med > 190 else "رمادي"
    h_med = float(np.median(H[m]))
    if h_med < 8 or h_med >= 170:
        return "أحمر"
    if h_med < 22:
        return "برتقالي" if v_med > 140 else "بني"
    if h_med < 35:
        return "أصفر"
    if h_med < 85:
        return "أخضر"
    if h_med < 130:
        return "أزرق"
    return "بنفسجي"


def _padded_box(box, pad, W, H):
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    return (int(max(0, x1 - bw * pad)), int(max(0, y1 - bh * pad)),
            int(min(W, x2 + bw * pad)), int(min(H, y2 + bh * pad)))


def _crop(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    return img[y1:y2, x1:x2]


class Pipeline:
    def __init__(self, cfg, storage, notifier=None, on_event=None, prefer_java=None):
        self.cfg = cfg
        self.storage = storage
        self.notifier = notifier
        self.on_event = on_event
        self.frame_no = 0
        self.stats = {"frames": 0, "events": 0, "ms": 0.0, "last_events": []}
        self._last_scan = 0.0
        th = cfg.threads

        self.det = YoloDetector(self._load(["yolo11n_nms", "yolo11n", "yolov8n"], th, prefer_java), COCO_NAMES,
                                cfg.det_imgsz, cfg.det_conf, cfg.det_iou)

        self.plates = None
        if cfg.plates:
            rec = {}
            for lang in ("arabic", "latin"):
                s = self._load([f"ocr_{lang}"], th, prefer_java)
                ch = load_charset(os.path.join(cfg.model_dir, f"ocr_{lang}.yml"))
                rec[lang] = RecModel(s, ch)
            self.plates = PlateReader(self._load(["plate_det_nms", "plate_det"], th, prefer_java), rec, cfg.plate_conf)

        self.faces = None
        if cfg.faces:
            self.faces = FaceEngine(self._load(["face_det"], th, prefer_java),
                                    self._load(["face_emb"], th, prefer_java),
                                    cfg.face_det_size, cfg.face_conf)

        self.species = None
        if cfg.species:
            s = self._load(["yolo11n-cls"], th, prefer_java)
            self.species = SpeciesClassifier(s, load_imagenet_names(cfg.model_dir, s))

        self.tracker = Tracker(cfg.track_iou, cfg.max_age_s)
        self.gallery = self.storage.people() if self.faces else []

    # ---------- تحميل ----------
    def _load(self, stems, threads, prefer_java):
        last = None
        for stem in stems:
            try:
                return load_session(self.cfg.model_dir, stem, threads, prefer_java)
            except FileNotFoundError as e:
                last = e
        raise last or FileNotFoundError(str(stems))

    def reload_gallery(self):
        self.gallery = self.storage.people() if self.faces else []

    def close(self):
        self.tracker.reset()

    # ---------- المعالجة ----------
    def process(self, frame, ts=None):
        """يعالج إطاراً واحداً ويعيد قائمة الأحداث الجديدة."""
        if frame is None or frame.size == 0:
            return []
        ts = time.time() if ts is None else ts
        t0 = time.time()
        self.frame_no += 1
        H, W = frame.shape[:2]
        cfg = self.cfg

        dets = self.det.detect(frame)
        inputs = []
        for d in dets:
            if d.name in cfg.vehicles:
                inputs.append(("vehicle", d.box, d.score, d.name, None))
            elif d.name in cfg.animals:
                inputs.append(("animal", d.box, d.score, d.name, None))
            elif d.name == "person" and cfg.persons and self.faces:
                inputs.append(("person", d.box, d.score, d.name, None))

        # وجوه داخل قصاصات الأشخاص (أو كامل الإطار إن لم يُكتشف شخص)
        if self.faces and self.frame_no % max(1, cfg.face_every) == 0:
            regions = []
            persons = [i for i in inputs if i[0] == "person" and box_area(i[1]) >= 2500]
            if persons:
                for _, box, _, _, _ in persons:
                    pb = _padded_box(box, 0.15, W, H)
                    crop = _crop(frame, pb)
                    if crop is not None:
                        regions.append((pb, crop))
            elif cfg.face_full_frame:
                regions.append(((0, 0, W, H), frame))
            cands = []
            for pb, crop in regions:
                try:
                    found = self.faces.detect(crop)
                except Exception:  # noqa: BLE001
                    found = []
                off = np.array([pb[0], pb[1]], np.float32)
                for f in found:
                    fb = (f.box[0] + pb[0], f.box[1] + pb[1], f.box[2] + pb[0], f.box[3] + pb[1])
                    cands.append((fb, f.score, {"kps": f.kps + off}))
            if cands:
                keep = nms(np.array([c[0] for c in cands], np.float32),
                           np.array([c[1] for c in cands], np.float32), 0.5)
                for i in keep:
                    fb, sc, meta = cands[i]
                    inputs.append(("face", tuple(float(v) for v in fb), float(sc), "face", meta))

        active = self.tracker.update(inputs, ts)
        for tr in active:
            if tr.kind == "vehicle":
                self._upd_vehicle(tr, frame)
            elif tr.kind == "animal":
                self._upd_animal(tr, frame)
            elif tr.kind == "face":
                self._upd_face(tr, frame)

        events = []
        for tr in list(active) + self.tracker.take_lost():
            if tr.emitted:
                continue
            if tr.kind == "person":
                tr.emitted = True
                continue
            if tr.hits < cfg.min_hits:
                continue
            if not tr.lost and (ts - tr.first_ts) < cfg.emit_after_s:
                continue
            tr.emitted = True
            ev = self._emit(tr, frame, ts)
            if ev:
                events.append(ev)

        if cfg.frame_animal_scan and self.species and (ts - self._last_scan) >= cfg.frame_scan_every_s:
            self._last_scan = ts
            if not any(i[0] == "animal" for i in inputs):
                ev = self._frame_scan(frame, ts)
                if ev:
                    events.append(ev)

        self.stats["frames"] += 1
        self.stats["ms"] = (time.time() - t0) * 1000.0
        self.stats["events"] += len(events)
        self.stats["last_events"] = events
        return events

    # ---------- تحديث المسارات ----------
    def _snapshot(self, frame):
        h, w = frame.shape[:2]
        if w > 1280:
            frame = cv2.resize(frame, (1280, int(h * 1280.0 / w)), interpolation=cv2.INTER_AREA)
        return frame.copy()

    def _upd_vehicle(self, tr, frame):
        st = tr.state
        cfg = self.cfg
        area = box_area(tr.box)
        if area >= cfg.min_vehicle_area:
            if "color" not in st:
                crop = _crop(frame, tr.box)
                if crop is not None:
                    st["color"] = estimate_color(crop)
            if (self.plates and st.get("reads", 0) < cfg.max_plate_reads
                    and self.frame_no - st.get("last_read", -999) >= max(1, cfg.plate_every)):
                st["last_read"] = self.frame_no
                crop = _crop(frame, _padded_box(tr.box, 0.03, frame.shape[1], frame.shape[0]))
                if crop is not None:
                    st["reads"] = st.get("reads", 0) + 1
                    try:
                        r = self.plates.read(crop)
                    except Exception:  # noqa: BLE001
                        r = None
                    if r is not None and r.text:
                        st.setdefault("cands", []).append((r.text, r.conf, r.latin, r.alt))
        if area >= tr.best_area * 0.999:
            tr.best_box = tr.box
            tr.best_area = area
            if area >= cfg.min_vehicle_area:
                st["best_frame"] = self._snapshot(frame)
                st["best_crop"] = _crop(frame, tr.box)

    def _upd_animal(self, tr, frame):
        st = tr.state
        area = box_area(tr.box)
        if self.species and st.get("cls_n", 0) < 4 and ("species" not in st or area > st.get("cls_area", 0) * 1.2):
            crop = _crop(frame, _padded_box(tr.box, 0.05, frame.shape[1], frame.shape[0]))
            if crop is not None:
                st["cls_n"] = st.get("cls_n", 0) + 1
                st["cls_area"] = area
                try:
                    name, prob, name_ar = self.species.classify(crop, coarse=tr.label)
                except Exception:  # noqa: BLE001
                    name, prob, name_ar = "", 0.0, ""
                if prob > st.get("prob", 0.0):
                    st.update(species=name, prob=prob, species_ar=name_ar)
        if area >= tr.best_area * 0.999:
            tr.best_box = tr.box
            tr.best_area = area
            st["best_frame"] = self._snapshot(frame)
            st["best_crop"] = _crop(frame, tr.box)

    def _upd_face(self, tr, frame):
        st = tr.state
        area = box_area(tr.box)
        kps = tr.meta.get("kps") if tr.meta else None
        need = "emb" not in st or (area > st.get("emb_area", 0) * 1.3 and st.get("emb_n", 0) < 3)
        if self.faces and kps is not None and need and area >= 400:
            try:
                emb = self.faces.embed(frame, kps)
            except Exception:  # noqa: BLE001
                emb = None
            if emb is not None:
                st["emb"] = emb
                st["emb_area"] = area
                st["emb_n"] = st.get("emb_n", 0) + 1
                name, sim = self.faces.match(emb, self.gallery, self.cfg.face_sim_thresh)
                st["name"], st["sim"] = name, sim
        if area >= tr.best_area * 0.999:
            tr.best_box = tr.box
            tr.best_area = area
            st["best_frame"] = self._snapshot(frame)
            st["best_crop"] = _crop(frame, _padded_box(tr.box, 0.35, frame.shape[1], frame.shape[0]))

    # ---------- إخراج الأحداث ----------
    @staticmethod
    def _best_plate(cands):
        if not cands:
            return "", 0.0, "", ""
        votes = {}
        for text, conf, latin, alt in cands:
            if conf < 0.5:
                continue
            e = votes.setdefault(text, [0.0, 0, latin, alt])
            e[0] += conf
            e[1] += 1
        if not votes:
            text, conf, latin, alt = max(cands, key=lambda c: c[1])
            return text, conf, latin, alt
        text, (total, n, latin, alt) = max(votes.items(), key=lambda kv: (kv[1][1], kv[1][0]))
        return text, total / n, latin, alt

    def _emit(self, tr, frame, ts):
        st = tr.state
        cfg = self.cfg
        img = st.get("best_frame", frame)
        crop = st.get("best_crop")
        ev = {"ts": ts, "kind": tr.kind, "label": tr.label}
        extra = {}
        if tr.kind == "vehicle":
            text, conf, latin, alt = self._best_plate(st.get("cands", []))
            ev.update(plate_text=text, plate_latin=latin, plate_conf=conf, color=st.get("color", ""))
            extra = {"alt": alt, "reads": st.get("reads", 0), "score": tr.score}
            vt = VEHICLE_AR.get(tr.label, tr.label)
            title = f"🚗 {vt}" + (f" {ev['color']}" if ev["color"] else "")
            if text:
                t2 = f" ({latin})" if latin and latin != text else ""
                msg = f"اللوحة: {text}{t2} — ثقة {conf:.0%}"
            else:
                msg = "لم تُقرأ اللوحة"
        elif tr.kind == "face":
            name = st.get("name")
            sim = float(st.get("sim", 0.0))
            ev.update(person_name=name or "غير معروف", face_sim=(sim if name else None))
            if st.get("emb") is not None and cfg.save_unknown_faces:
                extra = {"emb": base64.b64encode(np.asarray(st["emb"], np.float32).tobytes()).decode("ascii"),
                         "best_sim": sim}
            if name:
                title = f"👤 وجه معروف: {name}"
                msg = f"تطابق {sim:.0%}"
            else:
                title = "👤 وجه غير معروف"
                msg = "تم حفظ الصورة"
        elif tr.kind == "animal":
            sp = st.get("species", "")
            prob = float(st.get("prob", 0.0))
            ev.update(species=sp, species_conf=prob)
            extra = {"coarse": tr.label, "source": "detector"}
            ar = st.get("species_ar") or COARSE_AR.get(tr.label, "")
            title = f"🐾 حيوان: {ar or sp}"
            msg = f"{sp.replace('_', ' ')} — ثقة {prob:.0%}" if sp else "لم يُحدد النوع"
        else:
            return None

        img_path = self.storage.save_image(img, tr.kind, ts, "full", cfg.jpeg_quality) if cfg.save_full_frame else ""
        crop_path = self.storage.save_image(crop, tr.kind, ts, "crop", cfg.jpeg_quality) if crop is not None else ""
        ev.update(image_path=img_path, crop_path=crop_path, extra=extra, title=title, text=msg)
        ev["id"] = self.storage.add_event(
            ts=ts, kind=tr.kind, label=ev["label"], plate_text=ev.get("plate_text"),
            plate_latin=ev.get("plate_latin"), plate_conf=ev.get("plate_conf"), color=ev.get("color"),
            person_name=ev.get("person_name"), face_sim=ev.get("face_sim"),
            species=ev.get("species"), species_conf=ev.get("species_conf"),
            image_path=img_path, crop_path=crop_path, extra=extra)

        self._notify(ev, key=(tr.kind, ev.get("plate_text") or ev.get("person_name") or ev.get("species") or tr.label))
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:  # noqa: BLE001
                pass
        return ev

    def _frame_scan(self, frame, ts):
        cfg = self.cfg
        try:
            name, prob, name_ar = self.species.classify(frame, coarse=None)
        except Exception:  # noqa: BLE001
            return None
        if prob < cfg.frame_scan_min_prob or not name:
            return None
        img_path = self.storage.save_image(frame, "animal", ts, "scan", cfg.jpeg_quality)
        ev = {"ts": ts, "kind": "animal", "label": "animal", "species": name, "species_conf": prob,
              "image_path": img_path, "crop_path": "", "extra": {"source": "frame_scan"},
              "title": f"🐾 حيوان (مسح الإطار): {name_ar or name}",
              "text": f"{name.replace('_', ' ')} — ثقة {prob:.0%}"}
        ev["id"] = self.storage.add_event(
            ts=ts, kind="animal", label="animal", species=name, species_conf=prob,
            image_path=img_path, crop_path="", extra=ev["extra"])
        self._notify(ev, key=("animal", name))
        if self.on_event:
            try:
                self.on_event(ev)
            except Exception:  # noqa: BLE001
                pass
        return ev

    def _notify(self, ev, key):
        if not self.notifier:
            return
        cfg = self.cfg
        kind = ev["kind"]
        if (kind == "vehicle" and not cfg.notify_vehicles) or (kind == "face" and not cfg.notify_faces) \
                or (kind == "animal" and not cfg.notify_animals):
            return
        img = ev.get("crop_path") or ev.get("image_path") or ""
        if img:
            img = os.path.join(self.storage.data_dir, img)
        try:
            self.notifier.notify(ev["title"], ev["text"], img, key=key, repeat_s=cfg.notify_repeat_s)
        except Exception:  # noqa: BLE001
            pass
