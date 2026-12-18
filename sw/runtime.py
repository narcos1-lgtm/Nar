"""طبقة تشغيل النماذج.

- على الكمبيوتر: onnxruntime (Python).
- على الأندرويد: واجهة Java لـ ONNX Runtime (مكتبة onnxruntime-android) عبر pyjnius،
  لأن حزمة onnxruntime لا تتوفر لـ Python على أندرويد.
"""
import os
import sys

import numpy as np


def is_android():
    return "ANDROID_ARGUMENT" in os.environ or "ANDROID_PRIVATE" in os.environ or (
        sys.platform.startswith("linux") and os.path.exists("/system/build.prop")
    )


def onnx_available():
    try:
        import onnxruntime  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


class BaseSession:
    kind = "?"

    def __init__(self, path, threads=0):
        self.path = path
        self.input_name = None
        self.input_shape = None
        self.output_names = []
        self.metadata = {}

    def run(self, feeds):
        raise NotImplementedError


class OnnxSession(BaseSession):
    kind = "onnx"

    def __init__(self, path, threads=0):
        super().__init__(path, threads)
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads and threads > 0:
            so.intra_op_num_threads = int(threads)
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        i = self.sess.get_inputs()[0]
        self.input_name = i.name
        self.input_shape = list(i.shape)
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.metadata = dict(self.sess.get_modelmeta().custom_metadata_map or {})

    def run(self, feeds):
        return self.sess.run(None, feeds)


class JavaOrtSession(BaseSession):
    """ONNX Runtime لأندرويد عبر ai.onnxruntime (Java) - يحتاج حزمة onnxruntime-android في الـ APK."""

    kind = "ort-java"

    def __init__(self, path, threads=0):
        super().__init__(path, threads)
        from jnius import autoclass, cast  # noqa: F401
        self._cast = cast
        self._OrtSession = autoclass("ai.onnxruntime.OrtSession")
        self._OnnxTensor = autoclass("ai.onnxruntime.OnnxTensor")
        self._ByteBuffer = autoclass("java.nio.ByteBuffer")
        self._ByteOrder = autoclass("java.nio.ByteOrder")
        self._HashMap = autoclass("java.util.HashMap")
        self.env = autoclass("ai.onnxruntime.OrtEnvironment").getEnvironment()
        opts = self._OrtSession.SessionOptions()
        opts.setIntraOpNumThreads(int(threads or 4))
        self.sess = self.env.createSession(path, opts)
        self.input_name = str(self.sess.getInputNames().iterator().next())
        self.output_names = [str(n) for n in self.sess.getOutputNames().toArray()]
        self.input_shape = None

    def _shape(self, arr):
        dims = [int(v) for v in arr.shape]
        try:
            from jnius import array as jarray
            for sig in ("j", "J"):
                try:
                    return jarray(sig, dims)
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            pass
        return dims  # قائمة Python: يحولها pyjnius إلى long[]

    def run(self, feeds):
        arr = np.ascontiguousarray(feeds[self.input_name], dtype=np.float32)
        bb = self._ByteBuffer.allocateDirect(int(arr.size) * 4).order(self._ByteOrder.nativeOrder())
        fb = bb.asFloatBuffer()
        fb.put(arr.ravel().tolist())
        tensor = self._OnnxTensor.createTensor(self.env, fb, self._shape(arr))
        inputs = self._HashMap()
        inputs.put(self.input_name, tensor)
        results = self.sess.run(inputs)
        outs = []
        for name in self.output_names:
            value = self._cast("ai.onnxruntime.OnnxTensor", results.get(name))
            shape = [int(x) for x in value.getInfo().getShape()]
            buf = value.getFloatBuffer()
            n = int(buf.remaining())
            data = self._read(buf, n)
            if all(s > 0 for s in shape) and int(np.prod(shape)) == n:
                data = data.reshape(shape)
            outs.append(data)
        return outs

    @staticmethod
    def _read(buf, n):
        try:
            from jnius import array as jarray
            arr = jarray("f", [0.0] * n)
            buf.get(arr)
            return np.array(arr.tolist(), dtype=np.float32)
        except Exception:  # noqa: BLE001
            return np.array([buf.get(i) for i in range(n)], dtype=np.float32)


def load_session(model_dir, stem, threads=0, prefer_java=None):
    """يفتح <stem>.onnx: Python أولاً ثم Java على أندرويد."""
    path = os.path.join(model_dir, stem + ".onnx")
    if not os.path.exists(path):
        raise FileNotFoundError(f"النموذج غير موجود: {path}")
    if prefer_java is None:
        prefer_java = is_android() or not onnx_available()
    order = ("java", "python") if prefer_java else ("python", "java")
    last = None
    for which in order:
        try:
            return JavaOrtSession(path, threads) if which == "java" else OnnxSession(path, threads)
        except Exception as e:  # noqa: BLE001
            last = e
    raise RuntimeError(f"تعذر تحميل النموذج {stem}: {last}")
