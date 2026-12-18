"""الإشعارات: محلية على الأندرويد، و notify-send أو سجل نصي على الكمبيوتر."""
import os
import subprocess
import time

from .runtime import is_android


class Notifier:
    def __init__(self, enabled=True, log_path=None):
        self.enabled = bool(enabled)
        self.android = is_android()
        self.log_path = log_path
        self._last = {}
        self._android_ctx = None

    def notify(self, title, text, image_path=None, key=None, repeat_s=0.0):
        if not self.enabled:
            return False
        if key and repeat_s > 0:
            now = time.time()
            if now - self._last.get(key, 0) < repeat_s:
                return False
            self._last[key] = now
        self._log(title, text)
        if self.android:
            try:
                self._android(title, text, image_path)
                return True
            except Exception as e:  # noqa: BLE001
                self._log("فشل الإشعار", str(e))
                return False
        return self._desktop(title, text, image_path)

    def status(self, text):
        """إشعار دائم بحالة التطبيق (أندرويد فقط) يُحدَّث دورياً."""
        if not self.enabled or not self.android:
            return False
        try:
            from jnius import autoclass
            NotificationManager = autoclass("android.app.NotificationManager")
            manager, n = self._build("StreetWatch", text, channel_id="streetwatch_status",
                                     channel_name="حالة StreetWatch",
                                     importance=NotificationManager.IMPORTANCE_LOW, ongoing=True)
            manager.notify(1, n)
            return True
        except Exception:  # noqa: BLE001
            return False

    # ---------- سطح المكتب ----------
    def _log(self, title, text):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {title} | {text}"
        if self.log_path:
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except Exception:  # noqa: BLE001
                pass
        print(line, flush=True)

    def _desktop(self, title, text, image_path):
        try:
            cmd = ["notify-send", "-a", "StreetWatch", title, text]
            if image_path and os.path.exists(image_path):
                cmd[1:1] = ["-i", image_path]
            if subprocess.run(cmd, timeout=5, capture_output=True).returncode == 0:
                return True
        except Exception:  # noqa: BLE001
            pass
        return False

    # ---------- أندرويد ----------
    def _context(self):
        if self._android_ctx is not None:
            return self._android_ctx
        from jnius import autoclass
        try:
            self._android_ctx = autoclass("org.kivy.android.PythonActivity").mActivity
        except Exception:  # noqa: BLE001
            self._android_ctx = autoclass("org.kivy.android.PythonService").mService
        return self._android_ctx

    def _build(self, title, text, image_path=None, channel_id="streetwatch_events",
               channel_name="StreetWatch", importance=None, ongoing=False):
        from jnius import autoclass, cast
        ctx = self._context()
        Context = autoclass("android.content.Context")
        NotificationBuilder = autoclass("android.app.Notification$Builder")
        NotificationManager = autoclass("android.app.NotificationManager")
        Build = autoclass("android.os.Build")
        manager = cast("android.app.NotificationManager", ctx.getSystemService(Context.NOTIFICATION_SERVICE))
        if int(Build.VERSION.SDK_INT) >= 26:
            NotificationChannel = autoclass("android.app.NotificationChannel")
            imp = importance if importance is not None else NotificationManager.IMPORTANCE_DEFAULT
            manager.createNotificationChannel(NotificationChannel(channel_id, channel_name, imp))
            builder = NotificationBuilder(ctx, channel_id)
        else:
            builder = NotificationBuilder(ctx)
        builder.setContentTitle(title)
        builder.setContentText(text)
        builder.setSmallIcon(int(ctx.getApplicationInfo().icon))
        builder.setAutoCancel(not ongoing)
        if ongoing:
            builder.setOngoing(True)
        if image_path and os.path.exists(image_path):
            try:
                BitmapFactory = autoclass("android.graphics.BitmapFactory")
                bmp = BitmapFactory.decodeFile(image_path)
                if bmp is not None:
                    style = autoclass("android.app.Notification$BigPictureStyle")()
                    style.bigPicture(bmp)
                    builder.setStyle(style)
            except Exception:  # noqa: BLE001
                pass
        return manager, builder.build()

    def _android(self, title, text, image_path):
        manager, n = self._build(title, text, image_path)
        manager.notify(int(time.time() * 1000) % 1000000, n)
