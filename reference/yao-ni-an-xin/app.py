"""「藥」你安心 主程式（Flask）。

    python app.py            啟動伺服器（含提醒排程）
    ngrok http 5000          把網址設成 .env 的 PUBLIC_BASE_URL，LINE Webhook 設成 <網址>/callback

沒有設定 LINE 也能完整 Demo：開 http://<筆電IP>:5000 ，手機上用網頁拍照、網頁收提醒。
（注意：手機瀏覽器只有在 https 或 localhost 下才允許開相機，所以手機測試請走 ngrok 的 https 網址）
"""
from __future__ import annotations

import json
import threading
from datetime import timedelta
from urllib.parse import parse_qs

from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory

import config
from core import parser as P
from core.guidance import analyze_frame
from core.pipeline import decode_image, process
from services import db, line_api, reminders

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024
_process_lock = threading.Semaphore(1)  # 筆電 CPU 一次處理一筆，避免卡死


def _user_or_404(token):
    u = db.get_user_by_token(token or "")
    if not u:
        abort(404, "找不到使用者，請從 LINE 或首頁重新進入")
    return u


def _public(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def _recompute(meds, meals):
    for m in meds:
        for k in ("dose_amount",):
            if m.get(k) in ("", None):
                m[k] = None
            elif m.get(k) is not None:
                m[k] = float(m[k])
        for k in ("times_per_day", "days", "interval_hours"):
            m[k] = int(m[k]) if m.get(k) not in ("", None) else None
        if m.get("meal_relation") == "":
            m["meal_relation"] = None
        m["prn"] = bool(m.get("prn"))
        if not m.get("custom_times"):
            m["reminders"] = P.reminder_times(m, meals)
        m["summary"] = P.describe(m)
    return meds


# ---------------- 頁面 ----------------
@app.get("/")
def index():
    return render_template("index.html", line_enabled=config.LINE_ENABLED)


@app.post("/demo/new")
def demo_new():
    u = db.create_user(name=request.form.get("name") or "長輩")
    return redirect(f"/u/{u['token']}")


@app.get("/u/<token>")
def elder_home(token):
    u = _user_or_404(token)
    return render_template("elder.html", user=u, line_enabled=config.LINE_ENABLED)


@app.get("/family/<token>")
def family_home(token):
    u = _user_or_404(token)
    return render_template("family.html", user=u)


@app.get("/camera")
def camera():
    u = _user_or_404(request.args.get("t"))
    return render_template("camera.html", user=u, scan=None)


@app.get("/confirm")
def confirm_page():
    u = _user_or_404(request.args.get("t"))
    s = db.get_scan(request.args.get("scan", ""))
    if not s or s["user_id"] != u["id"]:
        abort(404)
    return render_template("camera.html", user=u, scan=s["result"])


@app.get("/masked/<path:name>")
def masked(name):
    # 只提供「已遮蔽」影像
    return send_from_directory(config.MASKED_DIR, name)


# ---------------- API：影像 ----------------
@app.post("/api/frame")
def api_frame():
    f = request.files.get("frame")
    if not f:
        return jsonify(error="no frame"), 400
    return jsonify(analyze_frame(decode_image(f.read())))


@app.post("/api/process")
def api_process():
    u = _user_or_404(request.args.get("t") or request.form.get("t"))
    files = request.files.getlist("images")
    if not files:
        return jsonify(error="沒有收到照片"), 400
    imgs = [decode_image(f.read()) for f in files]
    if config.SAVE_RAW_IMAGES:
        import cv2
        for i, im in enumerate(imgs):
            cv2.imwrite(str(config.DEBUG_DIR / f"raw_{db.now():%Y%m%d%H%M%S}_{i}.jpg"), im)
    with _process_lock:
        result = process(imgs, meals=u["meals"])
    del imgs
    pub = _public(result)
    db.save_scan(result["id"], u["id"], pub)
    return jsonify(pub)


@app.post("/api/preview")
def api_preview():
    """確認卡片上修改欄位後，重新計算提醒時間與說明文字。"""
    data = request.get_json(force=True)
    u = _user_or_404(data.get("t"))
    return jsonify(medications=_recompute(data.get("medications", []), u["meals"]))


@app.post("/api/confirm")
def api_confirm():
    data = request.get_json(force=True)
    u = _user_or_404(data.get("t"))
    meds = _recompute(data.get("medications", []), u["meals"])
    n = reminders.create_meds_from_confirmation(u, data.get("scan_id"), meds)
    lines = [f"• {m['summary']}\n  提醒：{'、'.join(r['time'] for r in m['reminders']) or '需要時服用'}"
             for m in meds if m.get("name")]
    msg = "已建立服藥提醒：\n" + "\n".join(lines)
    if u.get("line_user_id"):
        line_api.push(u["line_user_id"], [line_api.text(msg, line_api.MAIN_MENU)])
    reminders.notify_family(u, "new_meds", f"📋 {u['display_name']} 新增了 {n} 種藥的提醒。")
    return jsonify(ok=True, created=n, message=msg)


# ---------------- API：提醒與紀錄 ----------------
@app.get("/api/today")
def api_today():
    u = _user_or_404(request.args.get("t"))
    reminders.generate_doses(days_ahead=0)
    today = db.now().strftime("%Y-%m-%d")
    tomorrow = (db.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    doses = db.doses_between(u["id"], today, tomorrow)
    meds = [{"id": m["id"], "name": m["name"], "summary": m["summary"], "times": m["times"],
             "end_date": m["end_date"]} for m in db.active_meds(u["id"])]
    return jsonify(now=db.fmt(db.now()), doses=doses, meds=meds, meals=u["meals"],
                   family_bound=bool(u.get("family_group_id")))


@app.post("/api/taken")
def api_taken():
    data = request.get_json(force=True)
    u = _user_or_404(data.get("t"))
    return jsonify(ok=True, updated=reminders.mark_taken(u, data["at"]))


@app.get("/api/notifications")
def api_notifications():
    u = _user_or_404(request.args.get("t"))
    return jsonify(items=db.notifications_since(u["id"], int(request.args.get("since", 0)),
                                                request.args.get("audience")))


@app.post("/api/settings")
def api_settings():
    data = request.get_json(force=True)
    u = _user_or_404(data.get("t"))
    meals = {k: data["meals"][k] for k in ("breakfast", "lunch", "dinner", "bedtime") if k in data.get("meals", {})}
    db.set_meals(u["id"], {**u["meals"], **meals})
    return jsonify(ok=True)


@app.post("/api/med/stop")
def api_med_stop():
    data = request.get_json(force=True)
    u = _user_or_404(data.get("t"))
    db.deactivate_med(u["id"], int(data["med_id"]))
    return jsonify(ok=True)


@app.post("/api/demo/trigger")
def api_demo_trigger():
    """Demo 用：一分鐘後對每個藥品觸發一次提醒，不用等到真正的吃藥時間。"""
    u = _user_or_404((request.get_json(silent=True) or {}).get("t") or request.args.get("t"))
    at = db.fmt(db.now() + timedelta(minutes=1))
    meds = db.active_meds(u["id"])
    for m in meds:
        db.ensure_dose(m["id"], u["id"], at, "Demo 提醒")
    return jsonify(ok=True, at=at, count=len(meds))


# ---------------- LINE Webhook ----------------
@app.post("/callback")
def callback():
    if not config.LINE_ENABLED:
        return "LINE not configured", 200
    body = request.get_data()
    if not line_api.verify_signature(body, request.headers.get("X-Line-Signature", "")):
        abort(400)
    for ev in json.loads(body).get("events", []):
        try:
            handle_event(ev)
        except Exception as e:  # noqa: BLE001
            print("[LINE event error]", repr(e))
    return "OK"


def handle_event(ev):
    src = ev.get("source", {})
    rt = ev.get("replyToken")
    etype = ev["type"]

    # ---- 群組：家屬綁定 ----
    if src.get("type") in ("group", "room"):
        gid = src.get("groupId") or src.get("roomId")
        if etype == "join":
            line_api.reply(rt, [line_api.text("大家好！請長輩在和我的一對一聊天輸入「家人綁定」取得六位數代碼，"
                                              "再到這個群組輸入「綁定 代碼」，之後未服藥提醒就會通知這個群組。")])
        elif etype == "message" and ev["message"]["type"] == "text":
            t = ev["message"]["text"].strip()
            if t.startswith("綁定"):
                code = t.replace("綁定", "").strip()
                u = db.bind_family_group(code, gid)
                line_api.reply(rt, [line_api.text(
                    f"✅ 已綁定 {u['display_name']}，之後會在這裡通知服藥狀況。" if u else "代碼不正確或已過期，請重新取得。")])
        return

    uid_line = src.get("userId")
    if not uid_line:
        return
    u = db.get_or_create_line_user(uid_line, line_api.get_profile_name(uid_line))

    if etype == "follow":
        line_api.reply(rt, [line_api.text(
            f"{u['display_name']} 您好！我是「藥」你安心 💊\n拍一下藥袋，我就會按時提醒您吃藥。\n"
            "請點下方「拍藥袋」開始。", line_api.MAIN_MENU)])
        return

    if etype == "postback":
        data = {k: v[0] for k, v in parse_qs(ev["postback"]["data"]).items()}
        if data.get("action") == "confirm":
            s = db.get_scan(data.get("scan", ""))
            if not s or s["user_id"] != u["id"]:
                line_api.reply(rt, [line_api.text("找不到這筆資料，請重拍一次。", ["拍藥袋"])])
                return
            if s["confirmed"]:
                line_api.reply(rt, [line_api.text("這包藥已經建立過提醒囉。", line_api.MAIN_MENU)])
                return
            meds = _recompute(s["result"]["medications"], u["meals"])
            # 安全機制：次數或藥名沒認出來，不可以直接用預設值建立提醒
            if any(not m.get("name") or (not m.get("prn") and not m.get("times_per_day")) for m in meds):
                line_api.reply(rt, [line_api.text(
                    "有些內容沒有認出來，為了安全請點「有錯，我要修改」補上，或重拍一次。\n" +
                    line_api.page_url("/confirm", scan=s["id"], t=u["token"]), ["拍藥袋"])])
                return
            n = reminders.create_meds_from_confirmation(u, s["id"], meds)
            times = sorted({r["time"] for m in meds for r in m["reminders"]})
            line_api.reply(rt, [line_api.text(f"✅ 已建立 {n} 種藥的提醒，時間：{'、'.join(times) or '需要時服用'}",
                                              line_api.MAIN_MENU)])
        elif data.get("action") == "taken":
            n = reminders.mark_taken(u, data["at"])
            line_api.reply(rt, [line_api.text("👍 好的，已經幫您記錄！" if n else "這次的藥已經記錄過囉。")])
        return

    if etype != "message":
        return
    msg = ev["message"]
    if msg["type"] == "image":
        img = decode_image(line_api.get_content(msg["id"]))
        with _process_lock:
            result = process([img], meals=u["meals"])
        pub = _public(result)
        db.save_scan(result["id"], u["id"], pub)
        msgs = []
        if result["retake"]:
            msgs.append(line_api.text("照片有點不清楚（" + "、".join(result["retake"]) +
                                      "），建議用「拍藥袋」重新拍，手機會一步步引導您。"))
        msgs.append(line_api.confirm_flex(result["id"], u["token"], pub["medications"]))
        line_api.reply(rt, msgs)
        return
    if msg["type"] != "text":
        return
    t = msg["text"].strip()
    if t in ("拍藥袋", "拍照", "拍藥"):
        line_api.reply(rt, [line_api.camera_flex(u["token"])])
    elif t in ("今日用藥", "今天吃什麼", "今天的藥"):
        reminders.generate_doses(0)
        today = db.now().strftime("%Y-%m-%d")
        ds = db.doses_between(u["id"], today, (db.now() + timedelta(days=1)).strftime("%Y-%m-%d"))
        icon = {"taken": "✅", "missed": "❌", "pending": "⏰", "expired": "—"}
        body = "\n".join(f"{icon.get(d['status'], '')} {d['scheduled_at'][-5:]} {d['name']}" for d in ds)
        line_api.reply(rt, [line_api.text("今天的藥：\n" + (body or "今天沒有要吃的藥"), line_api.MAIN_MENU)])
    elif t in ("家人綁定", "綁定家人"):
        code = db.new_bind_code(u["id"])
        line_api.reply(rt, [line_api.text(
            f"請把我加入家人的 LINE 群組，然後在群組裡輸入：\n\n綁定 {code}\n\n綁定後，若您沒回應吃藥提醒，會通知群組裡的家人。")])
    elif t in ("我的頁面", "設定", "用餐時間"):
        line_api.reply(rt, [line_api.text("您的頁面（可以改用餐時間、看今天的藥）：\n" +
                                          line_api.page_url(f"/u/{u['token']}"))])
    else:
        line_api.reply(rt, [line_api.text("請選擇下方的功能，或直接傳藥袋照片給我 😊", line_api.MAIN_MENU)])


if __name__ == "__main__":
    reminders.start()
    print(f"伺服器：http://localhost:{config.PORT}   LINE：{'已設定' if config.LINE_ENABLED else '未設定（網頁 Demo 模式）'}")
    app.run(host=config.HOST, port=config.PORT, debug=False, threaded=True)
