"""تطبيق StreetWatch على الأندرويد (Kivy): معاينة الكاميرا + تحليل في خيط خلفي."""
import os
import queue
import sys
import threading
import time

os.environ.setdefault("KIVY_NO_ARGS", "1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from kivy.app import App  # noqa: E402
from kivy.camera import Camera  # noqa: E402
from kivy.clock import Clock  # noqa: E402
from kivy.uix.boxlayout import BoxLayout  # noqa: E402
from kivy.uix.button import Button  # noqa: E402
from kivy.uix.gridlayout import GridLayout  # noqa: E402
from kivy.uix.image import Image as KImage  # noqa: E402
from kivy.uix.label import Label  # noqa: E402
from kivy.uix.scrollview import ScrollView  # noqa: E402
from kivy.uix.textinput import TextInput  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import sw.android as android  # noqa: E402
from sw.config import Config, load_config  # noqa: E402
from sw.notifier import Notifier  # noqa: E402
from sw.pipeline import Pipeline  # noqa: E402
from sw.report import write_report  # noqa: E402
from sw.storage import Storage  # noqa: E402


class StreetWatchApp(App):
    def build(self):
        self.cfg = load_config()
        self.cfg.data_dir = android.data_dir()
        self.cfg.model_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
        if android.is_android():
            self.cfg.det_imgsz = min(self.cfg.det_imgsz, 480)
            self.cfg.face_det_size = min(self.cfg.face_det_size, 320)
            if not self.cfg.threads:
                self.cfg.threads = 4
        os.makedirs(self.cfg.data_dir, exist_ok=True)
        self.storage = Storage(self.cfg.data_dir)
        self.notifier = Notifier(self.cfg.notify, os.path.join(self.cfg.data_dir, "notifications.log"))
        self.pipe = None
        self.q = queue.Queue(maxsize=1)
        self.running = False
        self.busy = False
        self.events = []
        self._last_face = None

        root = BoxLayout(orientation="vertical", padding=6, spacing=6)
        self.status = Label(text="جارٍ تحميل النماذج…", size_hint_y=None, height=34, font_size=15)
        root.add_widget(self.status)

        self.cam = Camera(play=True, resolution=(1280, 720), size_hint_y=0.62, keep_ratio=True)
        try:
            self.cam.zoom = float(getattr(self.cfg, "camera_zoom", 1.0) or 1.0)
        except Exception:  # noqa: BLE001
            pass
        root.add_widget(self.cam)

        row = BoxLayout(size_hint_y=None, height=46, spacing=6)
        self.btn_run = Button(text="تشغيل التحليل")
        self.btn_run.bind(on_release=self.toggle)
        btn_rep = Button(text="تحديث التقرير")
        btn_rep.bind(on_release=self.make_report)
        row.add_widget(self.btn_run)
        row.add_widget(btn_rep)
        root.add_widget(row)

        row2 = BoxLayout(size_hint_y=None, height=46, spacing=6)
        self.name_in = TextInput(hint_text="اسم الوجه المجهول الأخير", multiline=False)
        btn_name = Button(text="حفظ الاسم")
        btn_name.bind(on_release=self.name_last_face)
        row2.add_widget(self.name_in)
        row2.add_widget(btn_name)
        root.add_widget(row2)

        self.list = GridLayout(cols=1, size_hint_y=None, spacing=4)
        self.list.bind(minimum_height=self.list.setter("height"))
        sv = ScrollView(size_hint_y=0.28)
        sv.add_widget(self.list)
        root.add_widget(sv)
        return root

    def on_start(self):
        android.request_permissions()
        android.keep_screen_on()
        self._wake = android.acquire_wake_lock()
        self._last_status = 0.0
        threading.Thread(target=self._worker, daemon=True).start()
        Clock.schedule_interval(self._grab, 1.0 / 8.0)
        Clock.schedule_interval(self._tick, 1.0)
        self._load_events()

    # ---------- التقاط الإطارات ----------
    def _grab(self, dt):
        if not self.running or self.pipe is None or self.busy:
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
            Clock.schedule_once(lambda dt: self._set_status(f"فشل تحميل النماذج: {e}"), 0)
            return
        Clock.schedule_once(lambda dt: self._set_status("جاهز — اضغط تشغيل التحليل"), 0)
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
        if self.pipe is None:
            return
        s = self.pipe.stats
        state = "يعمل" if self.running else "متوقف"
        self.status.text = f"{state} · {s['ms']:.0f} مللي ثانية/إطار · أحداث: {s['events']}"
        now = time.time()
        if self.running and now - self._last_status >= 15:
            self._last_status = now
            self.notifier.status(self.status.text)

    def toggle(self, *_):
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

    def name_last_face(self, *_):
        name = self.name_in.text.strip()
        if not name:
            android.toast("اكتب الاسم أولاً")
            return
        rows = [e for e in self.storage.recent(50, "face") if e.get("person_name") == "غير معروف"]
        if not rows:
            android.toast("لا يوجد وجه مجهول مسجل")
            return
        ev = rows[0]
        import base64
        import json
        try:
            extra = json.loads(ev.get("extra") or "{}")
            emb = np.frombuffer(base64.b64decode(extra["emb"]), np.float32)
        except Exception:  # noqa: BLE001
            android.toast("لا يوجد تمثيل محفوظ لهذا الوجه")
            return
        self.storage.add_person(name, emb, ev.get("crop_path"))
        self.storage.update_event(ev["id"], person_name=name)
        if self.pipe:
            self.pipe.reload_gallery()
        self.name_in.text = ""
        android.toast(f"تم تسجيل {name}")


if __name__ == "__main__":
    StreetWatchApp().run()
