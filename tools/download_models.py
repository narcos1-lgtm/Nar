#!/usr/bin/env python3
"""تنزيل كل النماذج المطلوبة إلى مجلد models/ (وتجهيز نسخ NMS إن توفرت مكتبة onnx)."""
import ast
import os
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "models")
UA = {"User-Agent": "streetwatch-model-downloader/1.0"}

URLS = {
    "yolo11n.onnx": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx",
    "yolo11n-cls.onnx": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-cls.onnx",
    "plate_det.onnx": "https://github.com/ankandrew/fast-alpr/releases/download/assets/yolo-v9-t-640.onnx",
    "ocr_arabic.onnx": "https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.onnx",
    "ocr_arabic.yml": "https://huggingface.co/PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.yml",
    "ocr_latin.onnx": "https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.onnx",
    "ocr_latin.yml": "https://huggingface.co/PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx/resolve/main/inference.yml",
    "buffalo_sc.zip": "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_sc.zip",
}
FACE_MAP = {"det_500m.onnx": "face_det.onnx", "w600k_mbf.onnx": "face_emb.onnx"}


def get(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print("موجود:", os.path.basename(dest))
        return
    print("تنزيل:", url)
    tmp = dest + ".part"
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                expected = int(r.headers.get("Content-Length") or 0)
                got = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    got += len(b)
            if expected and got != expected:
                raise IOError(f"تنزيل ناقص: {got}/{expected}")
            os.replace(tmp, dest)
            return
        except Exception as e:  # noqa: BLE001
            print(f"  محاولة {attempt + 1} فشلت: {e}")
            if os.path.exists(tmp):
                os.remove(tmp)
    raise SystemExit(f"تعذر تنزيل {url}")


def main():
    os.makedirs(M, exist_ok=True)
    for name, url in URLS.items():
        get(url, os.path.join(M, name))

    z = os.path.join(M, "buffalo_sc.zip")
    if all(os.path.exists(os.path.join(M, d)) for d in FACE_MAP.values()):
        if os.path.exists(z):
            os.remove(z)
    elif os.path.exists(z):
        with zipfile.ZipFile(z) as zf:
            for src, dst in FACE_MAP.items():
                dest = os.path.join(M, dst)
                if not os.path.exists(dest):
                    with zf.open(src) as fi, open(dest, "wb") as fo:
                        fo.write(fi.read())
        os.remove(z)

    try:
        import onnxruntime as ort
        s = ort.InferenceSession(os.path.join(M, "yolo11n-cls.onnx"), providers=["CPUExecutionProvider"])
        names = ast.literal_eval(s.get_modelmeta().custom_metadata_map["names"])
        with open(os.path.join(M, "imagenet_names.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(names[i] for i in range(len(names))) + "\n")
        print("تم حفظ imagenet_names.txt")
    except Exception as e:  # noqa: BLE001
        print("تعذر استخراج أسماء ImageNet:", e)

    try:
        import onnx  # noqa: F401
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import make_nms_models
        make_nms_models.add_nms(os.path.join(M, "yolo11n.onnx"), os.path.join(M, "yolo11n_nms.onnx"), 80)
        make_nms_models.add_nms(os.path.join(M, "plate_det.onnx"), os.path.join(M, "plate_det_nms.onnx"), 1)
    except ImportError:
        print("ملاحظة: ثبّت onnx ثم شغّل tools/make_nms_models.py لإنشاء نسخ NMS (أداء أفضل على الهاتف).")
    print("تم. النماذج في:", M)


if __name__ == "__main__":
    main()
