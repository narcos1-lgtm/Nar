#!/usr/bin/env python3
"""تسجيل وجه معروف: python tools/add_face.py IMAGE NAME"""
import argparse
import os
import sys

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sw.config import load_config  # noqa: E402
from sw.models.faces import FaceEngine  # noqa: E402
from sw.runtime import load_session  # noqa: E402
from sw.storage import Storage  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("name")
    ap.add_argument("--data", help="مجلد البيانات (افتراضياً data)")
    args = ap.parse_args()
    cfg = load_config()
    if args.data:
        cfg.data_dir = args.data
    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit("تعذر قراءة الصورة")
    fe = FaceEngine(load_session(cfg.model_dir, "face_det"), load_session(cfg.model_dir, "face_emb"))
    faces = fe.detect(img)
    if not faces:
        raise SystemExit("لم يُكتشف وجه في الصورة")
    emb = fe.embed(img, faces[0].kps)
    if emb is None:
        raise SystemExit("تعذر حساب تمثيل الوجه")
    st = Storage(cfg.data_dir)
    path = st.save_image(img, "face", suffix="known")
    pid = st.add_person(args.name, emb, path)
    st.close()
    print(f"تم تسجيل {args.name} (id={pid}) — درجة الكشف {faces[0].score:.2f}")


if __name__ == "__main__":
    main()
