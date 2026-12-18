#!/usr/bin/env python3
"""تشغيل StreetWatch على الكمبيوتر: كاميرا ويب، ملف فيديو، أو بث RTSP."""
import argparse
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sw.config import load_config  # noqa: E402
from sw.notifier import Notifier  # noqa: E402
from sw.pipeline import Pipeline, VEHICLE_AR  # noqa: E402
from sw.report import write_report  # noqa: E402
from sw.storage import Storage  # noqa: E402


def open_capture(cfg):
    src = cfg.camera_source if cfg.camera_source else cfg.camera_index
    if isinstance(src, str) and src.isdigit():
        src = int(src)
    if isinstance(src, str) and src.lower().startswith(("rtsp://", "rtmp://")):
        cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"تعذر فتح مصدر الفيديو: {src}")
    return cap


def fix_orientation(frame, cfg):
    if cfg.camera_rotate == 90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    elif cfg.camera_rotate == 180:
        frame = cv2.rotate(frame, cv2.ROTATE_180)
    elif cfg.camera_rotate == 270:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if cfg.camera_flip:
        frame = cv2.flip(frame, 1)
    return frame


def draw(frame, pipe):
    for tr in pipe.tracker.active:
        x1, y1, x2, y2 = [int(v) for v in tr.box]
        color = {"vehicle": (255, 160, 60), "animal": (80, 220, 120), "face": (60, 200, 255), "person": (200, 200, 200)}[tr.kind]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = tr.label
        if tr.kind == "face":
            label = tr.state.get("name") or "unknown"
        elif tr.kind == "vehicle":
            c = tr.state.get("cands")
            if c:
                label = max(c, key=lambda k: k[1])[0]
        cv2.putText(frame, str(label), (x1, max(14, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    s = pipe.stats
    cv2.putText(frame, f"{s['ms']:.0f} ms | events {s['events']}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser(description="StreetWatch - مراقبة الشارع")
    ap.add_argument("--source", help="رقم الكاميرا أو ملف فيديو أو رابط RTSP")
    ap.add_argument("--config", help="ملف الإعدادات (config.json)")
    ap.add_argument("--show", action="store_true", help="عرض نافذة الفيديو")
    ap.add_argument("--no-notify", action="store_true")
    ap.add_argument("--frames", type=int, default=0, help="توقف بعد هذا العدد من الإطارات")
    ap.add_argument("--report-every", type=float, default=30.0, help="تحديث التقرير كل كم ثانية")
    ap.add_argument("--data", help="مجلد البيانات")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.source:
        cfg.camera_source = args.source
    if args.data:
        cfg.data_dir = args.data
    os.makedirs(cfg.data_dir, exist_ok=True)

    storage = Storage(cfg.data_dir)
    notifier = Notifier(cfg.notify and not args.no_notify, os.path.join(cfg.data_dir, "notifications.log"))
    pipe = Pipeline(cfg, storage, notifier)
    print("النماذج جاهزة. اضغط q للإيقاف." if args.show else "النماذج جاهزة. Ctrl+C للإيقاف.", flush=True)

    cap = open_capture(cfg)
    src = cfg.camera_source if cfg.camera_source else cfg.camera_index
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    is_file = isinstance(src, str) and not src.lower().startswith(("rtsp://", "rtmp://")) and not src.isdigit()
    t_start = time.time()
    last_report = 0.0
    n = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("انتهى المصدر أو تعذرت قراءة الإطار.", flush=True)
                break
            frame = fix_orientation(frame, cfg)
            # ملف فيديو: نستخدم زمن الفيديو؛ كاميرا حية: الزمن الحقيقي
            ts = (t_start + n / fps) if (is_file and fps > 0) else None
            pipe.process(frame, ts)
            n += 1
            now = time.time()
            if now - last_report >= args.report_every:
                last_report = now
                write_report(storage)
            if args.show:
                vis = frame.copy()
                draw(vis, pipe)
                cv2.imshow("StreetWatch", vis)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
            if args.frames and n >= args.frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        path = write_report(storage)
        cap.release()
        if args.show:
            cv2.destroyAllWindows()
        print(f"التقرير: {path}", flush=True)


if __name__ == "__main__":
    main()
