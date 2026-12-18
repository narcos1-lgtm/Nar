"""تقرير HTML قابل للتصفح لكل الأحداث المسجلة."""
import html
import os
import time
from datetime import datetime

KIND_AR = {"vehicle": "سيارة", "face": "وجه", "animal": "حيوان"}
LABEL_AR = {"car": "سيارة", "truck": "شاحنة", "bus": "حافلة", "motorcycle": "دراجة نارية"}


def _details(ev):
    parts = []
    if ev["kind"] == "vehicle":
        parts.append(LABEL_AR.get(ev.get("label"), ev.get("label") or ""))
        if ev.get("color"):
            parts.append(ev["color"])
        if ev.get("plate_text"):
            t = ev["plate_text"]
            if ev.get("plate_latin") and ev["plate_latin"] != t:
                t += f" ({ev['plate_latin']})"
            conf = ev.get("plate_conf") or 0
            parts.append(f"لوحة: <b>{html.escape(str(t))}</b> — {conf:.0%}")
        else:
            parts.append("اللوحة غير مقروءة")
    elif ev["kind"] == "face":
        nm = ev.get("person_name") or "غير معروف"
        sim = ev.get("face_sim")
        parts.append(f"<b>{html.escape(str(nm))}</b>" + (f" — تطابق {sim:.0%}" if sim else ""))
    else:
        sp = (ev.get("species") or "").replace("_", " ")
        conf = ev.get("species_conf") or 0
        parts.append(f"<b>{html.escape(sp)}</b> — {conf:.0%}")
    return " · ".join(p for p in parts if p)


def write_report(storage, path=None, limit=300):
    path = path or os.path.join(storage.data_dir, "report.html")
    events = storage.recent(limit)
    counts = storage.counts()
    people = storage.people_full()
    rows = []
    for ev in events:
        img = ev.get("crop_path") or ev.get("image_path") or ""
        full = ev.get("image_path") or img
        thumb = f'<a href="{html.escape(full)}" target="_blank"><img src="{html.escape(img)}" loading="lazy"></a>' if img else ""
        dt = datetime.fromtimestamp(ev["ts"]).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(
            f'<tr class="k-{ev["kind"]}"><td class="t">{dt}</td>'
            f'<td><span class="badge b-{ev["kind"]}">{KIND_AR.get(ev["kind"], ev["kind"])}</span></td>'
            f'<td>{_details(ev)}</td><td class="i">{thumb}</td></tr>'
        )
    ppl = "".join(f"<li>{html.escape(p['name'])}</li>" for p in people) or "<li>لا يوجد</li>"
    doc = f"""<!doctype html>
<html lang="ar" dir="rtl"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="30">
<title>تقرير StreetWatch</title>
<style>
body{{font-family:system-ui,"Noto Naskh Arabic",Tahoma,Arial,sans-serif;background:#0f1720;color:#e8eef5;margin:0;padding:16px}}
h1{{font-size:20px;margin:0 0 12px}}
.cards{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px}}
.card{{background:#17222e;border:1px solid #243447;border-radius:10px;padding:10px 14px;min-width:110px}}
.card b{{display:block;font-size:22px}}
.filters button{{background:#17222e;color:#e8eef5;border:1px solid #2c4057;border-radius:8px;padding:6px 12px;margin:0 0 12px 6px;cursor:pointer}}
.filters button.on{{background:#2563eb;border-color:#2563eb}}
table{{width:100%;border-collapse:collapse;background:#131c26;border-radius:10px;overflow:hidden}}
th,td{{padding:8px 10px;border-bottom:1px solid #22303f;text-align:right;vertical-align:middle;font-size:14px}}
th{{background:#1b2836}}
td.t{{white-space:nowrap;direction:ltr;text-align:right;color:#9fb3c8}}
td.i{{width:120px}}
img{{width:110px;height:74px;object-fit:cover;border-radius:6px;display:block}}
.badge{{padding:2px 8px;border-radius:999px;font-size:12px}}
.b-vehicle{{background:#1d4ed8}}.b-face{{background:#b45309}}.b-animal{{background:#15803d}}
ul{{margin:6px 0 0;padding-inline-start:18px}}
small{{color:#8aa0b6}}
</style></head><body>
<h1>تقرير StreetWatch</h1>
<div class="cards">
  <div class="card"><b>{counts.get('vehicle', 0)}</b>سيارات</div>
  <div class="card"><b>{counts.get('face', 0)}</b>وجوه</div>
  <div class="card"><b>{counts.get('animal', 0)}</b>حيوانات</div>
  <div class="card"><b>{len(people)}</b>أشخاص مسجلون</div>
</div>
<div class="filters">
  <button class="on" onclick="flt('all',this)">الكل</button>
  <button onclick="flt('vehicle',this)">سيارات</button>
  <button onclick="flt('face',this)">وجوه</button>
  <button onclick="flt('animal',this)">حيوانات</button>
</div>
<table><thead><tr><th>الوقت</th><th>النوع</th><th>التفاصيل</th><th>الصورة</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan="4">لا توجد أحداث بعد</td></tr>'}</tbody></table>
<p><small>آخر تحديث: {time.strftime('%Y-%m-%d %H:%M:%S')} · يتجدد تلقائياً كل 30 ثانية</small></p>
<details><summary>الأشخاص المسجلون</summary><ul>{ppl}</ul></details>
<script>
function flt(k,btn){{document.querySelectorAll('.filters button').forEach(b=>b.classList.remove('on'));btn.classList.add('on');
document.querySelectorAll('tbody tr').forEach(r=>{{r.style.display=(k==='all'||r.classList.contains('k-'+k))?'':'none'}});}}
</script>
</body></html>"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(doc)
    os.replace(tmp, path)
    return path
