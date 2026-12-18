"""أدوات خاصة بأندرويد: الأذونات، الخدمة الأمامية، قفل الشاشة، مسار التخزين."""
import os

from .runtime import is_android


def context():
    from jnius import autoclass
    try:
        return autoclass("org.kivy.android.PythonActivity").mActivity
    except Exception:  # noqa: BLE001
        return autoclass("org.kivy.android.PythonService").mService


def data_dir():
    """مجلد بيانات التطبيق (خارجي خاص بالتطبيق على أندرويد)."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if is_android():
        try:
            ctx = context()
            f = ctx.getExternalFilesDir(None)
            if f is not None:
                return str(f.getAbsolutePath())
            return str(ctx.getFilesDir().getAbsolutePath())
        except Exception:  # noqa: BLE001
            return os.path.join(root, "data")
    return os.path.join(root, "data")


def request_permissions():
    if not is_android():
        return
    try:
        from android.permissions import Permission, request_permissions  # type: ignore
        perms = [Permission.CAMERA]
        try:
            perms.append(Permission.POST_NOTIFICATIONS)
        except Exception:  # noqa: BLE001
            pass
        request_permissions(perms)
    except Exception:  # noqa: BLE001
        pass


def keep_screen_on():
    if not is_android():
        return
    try:
        from jnius import autoclass
        WindowManager = autoclass("android.view.WindowManager$LayoutParams")
        context().getWindow().addFlags(WindowManager.FLAG_KEEP_SCREEN_ON)
    except Exception:  # noqa: BLE001
        pass


def acquire_wake_lock(tag="streetwatch"):
    if not is_android():
        return None
    try:
        from jnius import autoclass, cast
        Context = autoclass("android.content.Context")
        PowerManager = autoclass("android.os.PowerManager")
        ctx = context()
        pm = cast("android.os.PowerManager", ctx.getSystemService(Context.POWER_SERVICE))
        lock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, tag)
        lock.setReferenceCounted(False)
        lock.acquire()
        return lock
    except Exception:  # noqa: BLE001
        return None


def toast(msg):
    if not is_android():
        print(msg)
        return
    try:
        from jnius import autoclass, cast
        Toast = autoclass("android.widget.Toast")
        String = autoclass("java.lang.String")
        Toast.makeText(context(), cast("java.lang.CharSequence", String(msg)), Toast.LENGTH_LONG).show()
    except Exception:  # noqa: BLE001
        pass
