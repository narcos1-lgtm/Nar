"""قاعدة بيانات SQLite وحفظ الصور."""
import json
import os
import sqlite3
import threading
import time
from datetime import datetime

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,
    label TEXT,
    plate_text TEXT, plate_latin TEXT, plate_conf REAL, color TEXT,
    person_name TEXT, face_sim REAL,
    species TEXT, species_conf REAL,
    image_path TEXT, crop_path TEXT,
    extra TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);
CREATE TABLE IF NOT EXISTS people (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    embedding BLOB NOT NULL,
    image_path TEXT,
    created_ts REAL
);
"""


class Storage:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.img_dir = os.path.join(data_dir, "images")
        os.makedirs(self.img_dir, exist_ok=True)
        self.db_path = os.path.join(data_dir, "streetwatch.db")
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
        except Exception:  # noqa: BLE001
            pass
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ---------- صور ----------
    def save_image(self, img, kind, ts=None, suffix="full", quality=85):
        if img is None or img.size == 0:
            return ""
        ts = ts or time.time()
        d = datetime.fromtimestamp(ts)
        sub = os.path.join(self.img_dir, d.strftime("%Y-%m-%d"))
        os.makedirs(sub, exist_ok=True)
        name = f"{d.strftime('%H%M%S')}_{kind}_{suffix}_{int(ts * 1000) % 100000}.jpg"
        path = os.path.join(sub, name)
        try:
            cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        except Exception:  # noqa: BLE001
            return ""
        return os.path.relpath(path, self.data_dir).replace(os.sep, "/")

    # ---------- أحداث ----------
    def add_event(self, ts, kind, **kw):
        cols = ["ts", "kind", "label", "plate_text", "plate_latin", "plate_conf", "color",
                "person_name", "face_sim", "species", "species_conf", "image_path", "crop_path", "extra"]
        vals = [ts, kind]
        for c in cols[2:]:
            v = kw.get(c)
            if c == "extra" and v is not None and not isinstance(v, str):
                v = json.dumps(v, ensure_ascii=False)
            vals.append(v)
        with self._lock:
            cur = self._conn.execute(
                f"INSERT INTO events ({','.join(cols)}) VALUES ({','.join(['?'] * len(cols))})", vals)
            self._conn.commit()
            return cur.lastrowid

    def recent(self, limit=100, kind=None):
        q = "SELECT * FROM events"
        args = []
        if kind:
            q += " WHERE kind=?"
            args.append(kind)
        q += " ORDER BY ts DESC LIMIT ?"
        args.append(int(limit))
        with self._lock:
            return [dict(r) for r in self._conn.execute(q, args).fetchall()]

    def counts(self):
        with self._lock:
            rows = self._conn.execute("SELECT kind, COUNT(*) c FROM events GROUP BY kind").fetchall()
        return {r["kind"]: r["c"] for r in rows}

    def get_event(self, eid):
        with self._lock:
            r = self._conn.execute("SELECT * FROM events WHERE id=?", (int(eid),)).fetchone()
        return dict(r) if r else None

    def update_event(self, eid, **kw):
        if not kw:
            return
        sets = ", ".join(f"{k}=?" for k in kw)
        with self._lock:
            self._conn.execute(f"UPDATE events SET {sets} WHERE id=?", list(kw.values()) + [int(eid)])
            self._conn.commit()

    # ---------- أشخاص معروفون ----------
    def add_person(self, name, embedding, image_path=None):
        emb = np.asarray(embedding, np.float32).reshape(-1)
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO people (name, embedding, image_path, created_ts) VALUES (?,?,?,?)",
                (name, emb.tobytes(), image_path, time.time()))
            self._conn.commit()
            return cur.lastrowid

    def people(self):
        with self._lock:
            rows = self._conn.execute("SELECT name, embedding FROM people ORDER BY id").fetchall()
        return [(r["name"], np.frombuffer(r["embedding"], np.float32).copy()) for r in rows]

    def people_full(self):
        with self._lock:
            rows = self._conn.execute("SELECT id, name, image_path, created_ts FROM people ORDER BY name").fetchall()
        return [dict(r) for r in rows]

    def close(self):
        try:
            self._conn.close()
        except Exception:  # noqa: BLE001
            pass
