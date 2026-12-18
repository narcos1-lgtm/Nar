"""تطبيق StreetWatch على الأندرويد (Kivy): معاينة الكاميرا + تحليل في خيط خلفي."""
import os
import queue
import sys
import threading
import time
import traceback

os.environ.setdefault("KIVY_NO_ARGS", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from kivy.app import App  # noqa: E402
from kivy.clock import Clock  # noqa: E402
from kivy.uix.boxlayout import BoxLayout  # noqa: E402
from kivy.uix.button import Button  # noqa: E402
from kivy.uix.gridlayout import GridLayout  # noqa: E402
from kivy.uix.image import Image as KImage  # noqa: E402
from kivy.uix.label import Label  # noqa: E402
from kivy.uix.scrollview import ScrollView  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sw.android as android  # noqa: E402
from sw.config import Config, load_config  # noqa: E402
from sw.notifier import Notifier  # noqa: E402
from sw.pipeline import Pipeline  # noqa: E402
from sw.report import write_report  # noqa: E402
from sw.storage import Storage  # noqa: E402


class TrialStorage(Storage):
    """Startup test: keep general events, never save camera images."""
    def save_image(self, *args, **kwargs):
        return ""


class StreetWatchApp(App):
    def build(self):
        self.cfg = load_config()
        # Test build: no identities, plate numbers or saved images.
        self.cfg.faces = False
        self.cfg.plates = False
        self.cfg.persons = False
        self.cfg.save_unknown_faces = False
        self.cfg.save_full_frame = False
        self.cfg.frame_animal_scan = False
        self.cfg.notify = False
        self.cfg.data_dir = android.data_dir()
        self.cfg.model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        if android.is_android():
            self.cfg.det_imgsz = min(self.cfg.det_imgsz, 480)
            self.cfg.face_det_size = min(self.cfg.face_det_size, 320)
            if not self.cfg.threads:
                self.cfg.threads = 4
        os.makedirs(self.cfg.data_dir, exist_ok=True)
        self.storage = TrialStorage(self.cfg.data_dir)
        self.notifier = Notifier(self.cfg.notify, os.path.join(self.cfg.data_dir, "notifications.log"))
        self.pipe = None
        self.q = queue.Queue(maxsize=1)
        self.running = False
        self.busy = False
        self.events = []
        self.cam = None
        self._worker_started = False
        self._permission_pending = False
        self._last_status = 0.0

        root = BoxLayout(orientation="vertical", padding=6, spacing=6)
        self.status = Label(text="جارٍ تحميل النماذج…", size_hint_y=None, height=34, font_size=15)
        root.add_widget(self.status)

        self.camera_slot = BoxLayout(size_hint_y=0.62)
        self.camera_slot.add_widget(Label(text="Camera is off"))
        root.add_widget(self.camera_slot)

        row = BoxLayout(size_hint_y=None, height=46, spacing=6)
        self.btn_run = Button(text="تشغيل التحليل", disabled=True)
        self.btn_run.bind(on_release=self.toggle)
        btn_rep = Button(text="تحديث التقرير")
        btn_rep.bind(on_release=self.make_report)
        self.btn_camera = Button(text="Open camera")
        self.btn_camera.bind(on_release=self._request_camera)
        row.add_widget(self.btn_camera)
        row.add_widget(self.btn_run)
        row.add_widget(btn_rep)
        root.add_widget(row)

        self.list = GridLayout(cols=1, size_hint_y=None, spacing=4)
        self.list.bind(minimum_height=self.list.setter("height"))
        sv = ScrollView(size_hint_y=0.28)
        sv.add_widget(self.list)
        root.add_widget(sv)
        return root

    def on_start(self):
        Clock.schedule_interval(self._grab, 1.0 / 8.0)
        Clock.schedule_interval(self._tick, 1.0)
        self._load_events()
        self._set_status("Startup test — open camera to begin")

    def _request_camera(self, *_):
        if self.cam is not None or self._permission_pending:
            return
        if android.is_android():
            try:
                from android.permissions import Permission, check_permission, request_permissions
                if not check_permission(Permission.CAMERA):
                    self._permission_pending = True
                    self._set_status("Waiting for camera permission")

                    def granted(permissions, results):
                        allowed = check_permission(Permission.CAMERA)
                        Clock.schedule_once(lambda dt: self._camera_permission_result(allowed), 0)

                    request_permissions([Permission.CAMERA], granted)
                    return
            except Exception as exc:
                self._permission_pending = False
                traceback.print_exc()
                self._set_status(f"Permission error: {exc}")
                return
        self._open_camera()

    def _camera_permission_result(self, allowed):
        self._permission_pending = False
        if allowed:
            self._open_camera()
        else:
            self._set_status("Camera permission denied. Allow Camera in Android Settings.")

    def _open_camera(self):
        if self.cam is not None:
            return
        try:
            from kivy.uix.camera import Camera
            self.cam = Camera(play=True, resolution=(640, 480), keep_ratio=True)
            self.camera_slot.clear_widgets()
            self.camera_slot.add_widget(self.cam)
        except Exception as exc:
            self.cam = None
            traceback.print_exc()
            self._set_status(f"Camera error: {exc}")
            return
        self.btn_camera.disabled = True
        self._set_status("Camera open — loading models")
        if not self._worker_started:
            self._worker_started = True
            threading.Thread(target=self._worker, daemon=True).start()
        elif self.pipe is not None:
            self._models_ready()

    def _models_ready(self):
        self.btn_run.disabled = self.cam is None
        self._set_status("Ready — general objects only; no faces, plates or images saved")

    def _stop_camera(self):
        self.running = False
        self.btn_run.disabled = True
        self.btn_run.text = "تشغيل التحليل"
        if self.cam is not None:
            try:
                self.cam.play = False
            except Exception:
                traceback.print_exc()
            self.camera_slot.clear_widgets()
            self.camera_slot.add_widget(Label(text="Camera is off"))
            self.cam = None
        self.btn_camera.disabled = False

    def on_pause(self):
        if self.cam is not None:
            self._stop_camera()
        return True

    def on_stop(self):
        self._stop_camera()

    # ---------- التقاط الإطارات ----------
    def _grab(self, dt):
        if not self.running or self.cam is None or self.pipe is None or self.busy:
            return
        tex = self.cam.texture
        if tex is None:
            return
        w, h = tex.size
        try:
            arr = np.frombuffer(tex.pixels, np.uint8).reshape(h, w, 4)
            frame = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)[::-1]
        except Exception:  # noqa: BLE001
            return
        frame = np.ascontiguousarray(frame)
        if self.cfg.camera_rotate == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif self.cfg.camera_rotate == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif self.cfg.camera_rotate == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if self.cfg.camera_flip:
            frame = cv2.flip(frame, 1)
        try:
            self.q.put_nowait(frame)
        except queue.Full:
            pass

    # ---------- خيط التحليل ----------
    def _worker(self):
        try:
            self.pipe = Pipeline(self.cfg, self.storage, self.notifier, on_event=self._on_event)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            message = f"Model loading error: {e}"
            Clock.schedule_once(lambda dt, msg=message: self._set_status(msg), 0)
            return
        Clock.schedule_once(lambda dt: self._models_ready(), 0)
        while True:
            frame = self.q.get()
            self.busy = True
            try:
                self.pipe.process(frame)
            except Exception as e:  # noqa: BLE001
                print("process error:", e)
            self.busy = False

    def _on_event(self, ev):
        self.events.append(ev)
        Clock.schedule_once(lambda dt: self._add_row(ev), 0)

    # ---------- الواجهة ----------
    def _set_status(self, text):
        self.status.text = text

    def _tick(self, dt):
        if self.pipe is None or self.cam is None or not self.running:
            return
        s = self.pipe.stats
        state = "يعمل" if self.running else "متوقف"
        self.status.text = f"{state} · {s['ms']:.0f} مللي ثانية/إطار · أحداث: {s['events']}"
        now = time.time()
        if self.running and now - self._last_status >= 15:
            self._last_status = now
            self.notifier.status(self.status.text)

    def toggle(self, *_):
        if self.cam is None or self.pipe is None:
            return
        self.running = not self.running
        self.btn_run.text = "إيقاف التحليل" if self.running else "تشغيل التحليل"

    def _add_row(self, ev):
        row = BoxLayout(size_hint_y=None, height=64, spacing=6)
        img = ev.get("crop_path") or ev.get("image_path") or ""
        if img:
            row.add_widget(KImage(source=os.path.join(self.cfg.data_dir, img), size_hint_x=0.25))
        txt = f"{time.strftime('%H:%M:%S', time.localtime(ev['ts']))}  {ev.get('title', '')}\n{ev.get('text', '')}"
        row.add_widget(Label(text=txt, halign="right", valign="middle", font_size=14))
        self.list.add_widget(row, index=0)
        while len(self.list.children) > 40:
            self.list.remove_widget(self.list.children[-1])

    def _load_events(self):
        for ev in self.storage.recent(20):
            self._add_row(ev)

    def make_report(self, *_):
        path = write_report(self.storage)
        android.toast(f"تم حفظ التقرير: {path}")
        self._set_status(f"التقرير: {path}")

if __name__ == "__main__":
    StreetWatchApp().run()
