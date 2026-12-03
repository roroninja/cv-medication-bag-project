"""SQLite 資料存取。只存遮蔽後的資料；原始照片不落地。"""
from __future__ import annotations

import json
import random
import secrets
import sqlite3
import threading
from datetime import datetime, timedelta

import config

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo(config.TIMEZONE)
except Exception:  # Windows 沒裝 tzdata 時的備援：固定 UTC+8
    from datetime import timezone
    TZ = timezone(timedelta(hours=8))

_lock = threading.RLock()
_conn = None

SCHEMA = """
CREATE TABLE IF NOT EXISTS users(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  token TEXT UNIQUE NOT NULL,
  line_user_id TEXT UNIQUE,
  display_name TEXT DEFAULT '長輩',
  family_group_id TEXT,
  bind_code TEXT,
  meals TEXT,
  created_at TEXT
);
CREATE TABLE IF NOT EXISTS scans(
  id TEXT PRIMARY KEY,
  user_id INTEGER,
  result TEXT,
  masked_image TEXT,
  confirmed INTEGER DEFAULT 0,
  created_at TEXT
);
CREATE TABLE IF NOT EXISTS meds(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER,
  scan_id TEXT,
  name TEXT,
  summary TEXT,
  data TEXT,
  times TEXT,
  start_date TEXT,
  end_date TEXT,
  active INTEGER DEFAULT 1,
  created_at TEXT
);
CREATE TABLE IF NOT EXISTS doses(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  med_id INTEGER,
  user_id INTEGER,
  scheduled_at TEXT,
  label TEXT,
  status TEXT DEFAULT 'pending',
  remind_count INTEGER DEFAULT 0,
  last_remind_at TEXT,
  taken_at TEXT,
  UNIQUE(med_id, scheduled_at)
);
CREATE TABLE IF NOT EXISTS notifications(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  user_id INTEGER,
  audience TEXT,
  kind TEXT,
  text TEXT,
  payload TEXT,
  created_at TEXT
);
"""


def now() -> datetime:
    return datetime.now(TZ).replace(tzinfo=None, microsecond=0)


def fmt(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%d %H:%M")


def conn():
    global _conn
    with _lock:
        if _conn is None:
            _conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
            _conn.row_factory = sqlite3.Row
            _conn.executescript(SCHEMA)
            _conn.commit()
        return _conn


def q(sql, args=(), one=False):
    with _lock:
        cur = conn().execute(sql, args)
        rows = cur.fetchall()
        return (rows[0] if rows else None) if one else rows


def x(sql, args=()):
    with _lock:
        cur = conn().execute(sql, args)
        conn().commit()
        return cur.lastrowid


# ---------------- 使用者 ----------------
def _user(row):
    if row is None:
        return None
    u = dict(row)
    u["meals"] = json.loads(u["meals"]) if u.get("meals") else dict(config.DEFAULT_MEALS)
    return u


def create_user(line_user_id=None, name="長輩"):
    token = secrets.token_urlsafe(12)
    x("INSERT INTO users(token, line_user_id, display_name, meals, created_at) VALUES(?,?,?,?,?)",
      (token, line_user_id, name, json.dumps(config.DEFAULT_MEALS), fmt(now())))
    return get_user_by_token(token)


def get_user_by_token(token):
    return _user(q("SELECT * FROM users WHERE token=?", (token,), one=True))


def get_user(uid):
    return _user(q("SELECT * FROM users WHERE id=?", (uid,), one=True))


def get_or_create_line_user(line_user_id, name="長輩"):
    u = _user(q("SELECT * FROM users WHERE line_user_id=?", (line_user_id,), one=True))
    return u or create_user(line_user_id, name)


def set_meals(uid, meals: dict):
    x("UPDATE users SET meals=? WHERE id=?", (json.dumps(meals), uid))


def new_bind_code(uid) -> str:
    code = f"{random.randint(0, 999999):06d}"
    x("UPDATE users SET bind_code=? WHERE id=?", (code, uid))
    return code


def bind_family_group(code, group_id):
    u = _user(q("SELECT * FROM users WHERE bind_code=?", (code,), one=True))
    if not u:
        return None
    x("UPDATE users SET family_group_id=?, bind_code=NULL WHERE id=?", (group_id, u["id"]))
    return get_user(u["id"])


# ---------------- 辨識結果 ----------------
def save_scan(scan_id, uid, result: dict):
    x("INSERT OR REPLACE INTO scans(id, user_id, result, masked_image, created_at) VALUES(?,?,?,?,?)",
      (scan_id, uid, json.dumps(result, ensure_ascii=False), result.get("masked_image"), fmt(now())))


def get_scan(scan_id):
    r = q("SELECT * FROM scans WHERE id=?", (scan_id,), one=True)
    if not r:
        return None
    d = dict(r)
    d["result"] = json.loads(d["result"])
    return d


# ---------------- 用藥與服藥紀錄 ----------------
def add_med(uid, scan_id, med: dict, times: list[dict], start: datetime):
    days = med.get("days") or 0
    end = (start + timedelta(days=max(days, 1) - 1)).strftime("%Y-%m-%d") if days else None
    mid = x("INSERT INTO meds(user_id, scan_id, name, summary, data, times, start_date, end_date, created_at)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (uid, scan_id, med.get("name") or "未命名藥品", med.get("summary", ""),
             json.dumps(med, ensure_ascii=False), json.dumps(times, ensure_ascii=False),
             start.strftime("%Y-%m-%d"), end, fmt(now())))
    if scan_id:
        x("UPDATE scans SET confirmed=1 WHERE id=?", (scan_id,))
    return mid


def active_meds(uid=None):
    sql = "SELECT * FROM meds WHERE active=1" + (" AND user_id=?" if uid else "")
    rows = q(sql, (uid,) if uid else ())
    out = []
    for r in rows:
        d = dict(r)
        d["times"] = json.loads(d["times"] or "[]")
        d["data"] = json.loads(d["data"] or "{}")
        out.append(d)
    return out


def deactivate_med(uid, mid):
    x("UPDATE meds SET active=0 WHERE id=? AND user_id=?", (mid, uid))
    x("DELETE FROM doses WHERE med_id=? AND status='pending' AND scheduled_at>=?", (mid, fmt(now())))


def ensure_dose(med_id, uid, at: str, label: str):
    try:
        x("INSERT INTO doses(med_id, user_id, scheduled_at, label) VALUES(?,?,?,?)", (med_id, uid, at, label))
    except sqlite3.IntegrityError:
        pass


def doses_between(uid, start: str, end: str):
    return [dict(r) for r in q(
        "SELECT d.*, m.name, m.summary FROM doses d JOIN meds m ON m.id=d.med_id "
        "WHERE d.user_id=? AND d.scheduled_at>=? AND d.scheduled_at<? ORDER BY d.scheduled_at", (uid, start, end))]


def due_doses(until: str):
    return [dict(r) for r in q(
        "SELECT d.*, m.name, m.summary FROM doses d JOIN meds m ON m.id=d.med_id "
        "WHERE d.status='pending' AND d.scheduled_at<=? AND m.active=1 ORDER BY d.scheduled_at", (until,))]


def mark_group(uid, at: str, status: str, **fields):
    sets = ", ".join([f"{k}=?" for k in fields] + ["status=?"])
    x(f"UPDATE doses SET {sets} WHERE user_id=? AND scheduled_at=? AND status='pending'",
      (*fields.values(), status, uid, at))


def bump_remind(uid, at: str):
    x("UPDATE doses SET remind_count=remind_count+1, last_remind_at=? "
      "WHERE user_id=? AND scheduled_at=? AND status='pending'", (fmt(now()), uid, at))


def take_group(uid, at: str) -> int:
    n = q("SELECT COUNT(*) c FROM doses WHERE user_id=? AND scheduled_at=? AND status IN ('pending','missed')",
          (uid, at), one=True)["c"]
    x("UPDATE doses SET status='taken', taken_at=? WHERE user_id=? AND scheduled_at=? "
      "AND status IN ('pending','missed')", (fmt(now()), uid, at))
    return n


# ---------------- 通知紀錄（網頁 Demo 收件匣）----------------
def add_notification(uid, audience, kind, text, payload=None):
    return x("INSERT INTO notifications(user_id, audience, kind, text, payload, created_at) VALUES(?,?,?,?,?,?)",
             (uid, audience, kind, text, json.dumps(payload or {}, ensure_ascii=False), fmt(now())))


def notifications_since(uid, since_id: int, audience=None):
    sql = "SELECT * FROM notifications WHERE user_id=? AND id>?"
    args = [uid, since_id]
    if audience:
        sql += " AND audience=?"
        args.append(audience)
    rows = q(sql + " ORDER BY id", args)
    return [dict(r) | {"payload": json.loads(r["payload"] or "{}")} for r in rows]
