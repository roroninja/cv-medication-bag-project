"""服藥提醒排程與通知。

流程：吃藥時間到 → 提醒（LINE 推播＋網頁）→ RE_REMIND_MIN 分鐘沒回應再提醒一次
     → 再 FAMILY_NOTIFY_MIN 分鐘仍沒回應 → 通知家庭群組。
     長輩按「我吃了」→ 記錄，並（可選）通知家屬已按時服藥。

同一時間要吃的多顆藥合併成「一則」提醒，節省 LINE 免費訊息額度。
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from datetime import datetime, timedelta

import config
from . import db, line_api

_started = False


# ---------------- 建立提醒 ----------------
def create_meds_from_confirmation(user, scan_id, meds: list[dict]):
    """長輩/家屬按確認後呼叫。回傳建立的藥品數。"""
    start = db.now()
    n = 0
    for m in meds:
        if not m.get("name"):
            continue
        times = m.get("reminders") or []
        db.add_med(user["id"], scan_id, m, times, start)
        n += 1
    generate_doses(days_ahead=1)
    return n


def generate_doses(days_ahead=1):
    """把每個有效藥品，今天到 days_ahead 天後的服藥時間展開成 doses。"""
    today = db.now().date()
    for med in db.active_meds():
        start = datetime.strptime(med["start_date"], "%Y-%m-%d").date()
        end = datetime.strptime(med["end_date"], "%Y-%m-%d").date() if med["end_date"] else None
        created = datetime.strptime(med["created_at"], "%Y-%m-%d %H:%M")
        for k in range(days_ahead + 1):
            day = today + timedelta(days=k)
            if day < start or (end and day > end):
                continue
            for t in med["times"]:
                at = f"{day:%Y-%m-%d} {t['time']}"
                # 建立當下已經過去的時段不補提醒
                if datetime.strptime(at, "%Y-%m-%d %H:%M") < created:
                    continue
                db.ensure_dose(med["id"], med["user_id"], at, t.get("label", ""))


# ---------------- 通知 ----------------
def notify_elder(user, at, doses, attempt):
    names = "、".join(d["name"] for d in doses)
    msg = ("吃藥時間到了：" if attempt == 1 else "再提醒您一次，記得吃藥：") + names
    db.add_notification(user["id"], "elder", "reminder", msg, {"at": at, "attempt": attempt,
                                                               "meds": [d["name"] for d in doses]})
    if user.get("line_user_id"):
        line_api.push(user["line_user_id"], [line_api.reminder_flex(at, doses, attempt)])


def notify_family(user, kind, msg, payload=None):
    db.add_notification(user["id"], "family", kind, msg, payload)
    if user.get("family_group_id"):
        line_api.push(user["family_group_id"], [line_api.text(msg)])


def mark_taken(user, at) -> int:
    n = db.take_group(user["id"], at)
    if n and config.NOTIFY_FAMILY_ON_TAKEN:
        notify_family(user, "taken", f"✅ {user['display_name']} 已在 {db.now():%H:%M} 吃了 {at[-5:]} 的藥。",
                      {"at": at})
    return n


# ---------------- 排程主迴圈 ----------------
def tick():
    now = db.now()
    generate_doses(days_ahead=1)
    groups = defaultdict(list)
    for d in db.due_doses(db.fmt(now)):
        groups[(d["user_id"], d["scheduled_at"])].append(d)
    for (uid, at), doses in groups.items():
        user = db.get_user(uid)
        sched = datetime.strptime(at, "%Y-%m-%d %H:%M")
        count = min(d["remind_count"] for d in doses)
        last = max((datetime.strptime(d["last_remind_at"], "%Y-%m-%d %H:%M")
                    for d in doses if d["last_remind_at"]), default=None)
        if count == 0:
            if now - sched > timedelta(hours=3):   # 伺服器關機期間錯過的，不再補發
                db.mark_group(uid, at, "expired")
                continue
            notify_elder(user, at, doses, 1)
            db.bump_remind(uid, at)
        elif count == 1 and last and now - last >= timedelta(minutes=config.RE_REMIND_MIN):
            notify_elder(user, at, doses, 2)
            db.bump_remind(uid, at)
        elif count >= 2 and last and now - last >= timedelta(minutes=config.FAMILY_NOTIFY_MIN):
            names = "、".join(d["name"] for d in doses)
            notify_family(user, "missed",
                          f"⚠️ {user['display_name']} {at[-5:]} 的藥（{names}）提醒兩次仍未回應，請關心一下。",
                          {"at": at})
            db.mark_group(uid, at, "missed")


def _loop():
    while True:
        try:
            tick()
        except Exception as e:  # noqa: BLE001
            print("[scheduler]", repr(e))
        time.sleep(config.SCHEDULER_TICK_SEC)


def start():
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_loop, daemon=True, name="reminder-scheduler").start()
    print(f"[scheduler] 已啟動，每 {config.SCHEDULER_TICK_SEC} 秒檢查一次")
