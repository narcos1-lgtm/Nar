#!/usr/bin/env python3
"""اختبار ذاتي: يمرّر صور الاختبار على خط المعالجة ويطبع النتائج."""
import os
import shutil
import sys
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sw.config import Config  # noqa: E402
from sw.pipeline import Pipeline  # noqa: E402
from sw.report import write_report  # noqa: E402
from sw.storage import Storage  # noqa: E402

SAMPLES = os.path.join(ROOT, "samples")


def main():
    data = os.path.join(ROOT, "data", "selftest")
    shutil.rmtree(data, ignore_errors=True)
    os.makedirs(data, exist_ok=True)
    cfg = Config()
    cfg.data_dir = data
    cfg.model_dir = os.path.join(ROOT, "models")
    cfg.min_hits = 1
    cfg.emit_after_s = 0.0
    cfg.max_age_s = 0.01
    cfg.face_every = 1
    cfg.plate_every = 1
    cfg.notify = False
    cfg.frame_animal_scan = False
    storage = Storage(cfg.data_dir)

    # تسجيل وجهين معروفين
    from sw.models.faces import FaceEngine
    from sw.runtime import load_session
    fe = FaceEngine(load_session(cfg.model_dir, "face_det"), load_session(cfg.model_dir, "face_emb"))
    for name, fn in (("Obama", "face_obama.jpg"), ("Biden", "face_biden.jpg")):
        img = cv2.imread(os.path.join(SAMPLES, fn))
        faces = fe.detect(img)
        if faces:
            emb = fe.embed(img, faces[0].kps)
            storage.add_person(name, emb)

    pipe = Pipeline(cfg, storage, None)
    ok = True
    for fn in sorted(os.listdir(SAMPLES)):
        path = os.path.join(SAMPLES, fn)
        img = cv2.imread(path)
        if img is None:
            continue
        t0 = time.time()
        events = pipe.process(img)
        dt = (time.time() - t0) * 1000
        pipe.tracker.reset()
        print(f"\n== {fn} ({img.shape[1]}x{img.shape[0]}) {dt:.0f} ms")
        if not events:
            print("   (لا أحداث)")
        for ev in events:
            if ev["kind"] == "vehicle":
                print(f"   سيارة: {ev['label']} لون={ev.get('color')} لوحة={ev.get('plate_text')!r} "
                      f"لاتيني={ev.get('plate_latin')!r} ثقة={ev.get('plate_conf', 0):.2f}")
            elif ev["kind"] == "face":
                print(f"   وجه: {ev.get('person_name')} sim={ev.get('face_sim') or 0:.2f}")
            else:
                print(f"   حيوان: {ev.get('label')} نوع={ev.get('species')} ثقة={ev.get('species_conf', 0):.2f}")
    print("\nالتقرير:", write_report(storage))
    storage.close()


if __name__ == "__main__":
    main()
