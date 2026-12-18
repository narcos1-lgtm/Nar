[app]

title = StreetWatch Test
package.name = streetwatchtest
package.domain = org.n8a8r

source.dir = .
source.include_exts = py,txt,yml,onnx,json,html
source.exclude_dirs = data,samples,_build,.github,__pycache__,bin,.buildozer
source.exclude_patterns = models/yolo11n.onnx,models/plate_det.onnx,*.zip,README.md

version = 1.0.1

# onnxruntime لا يتوفر لـ Python على أندرويد، لذلك يستخدم التطبيق واجهة Java
# (com.microsoft.onnxruntime) عبر pyjnius — انظر sw/runtime.py
requirements = python3,kivy,numpy,opencv,pyjnius,android

orientation = landscape
fullscreen = 0

android.permissions = CAMERA
android.api = 34
android.minapi = 26
android.ndk_api = 26
android.archs = arm64-v8a
# ONNX Runtime Android: use the supported Buildozer dependency key.
android.gradle_dependencies = com.microsoft.onnxruntime:onnxruntime-android:1.22.0
android.allow_backup = False
android.logcat_filters = *:S python:D
android.accept_sdk_license = True

# لا توجد خدمة أمامية: الكاميرا لا تعمل في الخلفية على أندرويد 11+، والتطبيق يبقي الشاشة مضاءة.
# الإشعار الدائم بالحالة يُرسل من الواجهة نفسها (sw/notifier.py → status).

[buildozer]
log_level = 2
warn_on_root = 0
