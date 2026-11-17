"""LINE Messaging API（直接呼叫 REST，不需額外 SDK）。

計費提醒（台灣「輕用量」免費方案每月 200 則）：
  - reply（回覆使用者剛傳的訊息/按鈕）不計費 → 確認卡片、「已服用」回覆都用 reply
  - push（主動推播）會計費，傳到群組時依群組人數計算 → 服藥提醒、家屬通知
"""
from __future__ import annotations

import base64
import hashlib
import hmac
from urllib.parse import urlencode

import requests

import config

API = "https://api.line.me/v2/bot"
DATA_API = "https://api-data.line.me/v2/bot"


def _headers():
    return {"Authorization": f"Bearer {config.LINE_CHANNEL_ACCESS_TOKEN}", "Content-Type": "application/json"}


def verify_signature(body: bytes, signature: str) -> bool:
    mac = hmac.new(config.LINE_CHANNEL_SECRET.encode(), body, hashlib.sha256).digest()
    return hmac.compare_digest(base64.b64encode(mac).decode(), signature or "")


def reply(reply_token: str, messages: list[dict]):
    if not config.LINE_ENABLED:
        return None
    r = requests.post(f"{API}/message/reply", headers=_headers(), timeout=10,
                      json={"replyToken": reply_token, "messages": messages[:5]})
    if r.status_code >= 300:
        print("[LINE reply]", r.status_code, r.text[:300])
    return r


def push(to: str, messages: list[dict]):
    if not config.LINE_ENABLED or not to:
        return None
    r = requests.post(f"{API}/message/push", headers=_headers(), timeout=10,
                      json={"to": to, "messages": messages[:5]})
    if r.status_code >= 300:
        print("[LINE push]", r.status_code, r.text[:300])
    return r


def get_content(message_id: str) -> bytes:
    r = requests.get(f"{DATA_API}/message/{message_id}/content", headers=_headers(), timeout=20)
    r.raise_for_status()
    return r.content


def get_profile_name(user_id: str) -> str:
    try:
        r = requests.get(f"{API}/profile/{user_id}", headers=_headers(), timeout=5)
        return r.json().get("displayName", "長輩")
    except Exception:  # noqa: BLE001
        return "長輩"


# ---------------- 訊息樣板 ----------------
def text(t: str, quick: list[str] | None = None) -> dict:
    m = {"type": "text", "text": t}
    if quick:
        m["quickReply"] = {"items": [{"type": "action", "action": {"type": "message", "label": q, "text": q}}
                                     for q in quick]}
    return m


MAIN_MENU = ["拍藥袋", "今日用藥", "家人綁定", "我的頁面"]


def page_url(path: str, **params) -> str:
    if config.LINE_OPEN_EXTERNAL_BROWSER:
        params["openExternalBrowser"] = 1
    return f"{config.PUBLIC_BASE_URL}{path}?{urlencode(params)}"


def _btn(label, action, primary=True):
    return {"type": "button", "style": "primary" if primary else "secondary", "height": "md",
            "color": "#1F7A4D" if primary else None, "action": action}


def camera_flex(token: str) -> dict:
    return {
        "type": "flex", "altText": "請點按鈕開始拍藥袋",
        "contents": {"type": "bubble", "body": {"type": "box", "layout": "vertical", "spacing": "md", "contents": [
            {"type": "text", "text": "📷 拍藥袋", "size": "xxl", "weight": "bold"},
            {"type": "text", "text": "把藥袋平放在桌上，點下面的按鈕。手機會用聲音告訴您怎麼拍。",
             "size": "lg", "wrap": True},
            {"type": "text", "text": "也可以直接傳藥袋照片給我。", "size": "md", "color": "#666666", "wrap": True},
        ]}, "footer": {"type": "box", "layout": "vertical", "contents": [
            _btn("開始拍照", {"type": "uri", "label": "開始拍照", "uri": page_url("/camera", t=token)})]}}}


def _strip_none(d):
    if isinstance(d, dict):
        return {k: _strip_none(v) for k, v in d.items() if v is not None}
    if isinstance(d, list):
        return [_strip_none(v) for v in d]
    return d


def confirm_flex(scan_id: str, token: str, meds: list[dict]) -> dict:
    rows = []
    for m in meds:
        rows += [
            {"type": "text", "text": m.get("name") or "（藥名未辨識）", "size": "xl", "weight": "bold", "wrap": True},
            {"type": "text", "text": m["summary"].split("：", 1)[-1], "size": "lg", "wrap": True},
            {"type": "text", "text": "提醒時間：" + ("、".join(r["time"] for r in m.get("reminders", [])) or "需要時服用"),
             "size": "lg", "color": "#1F7A4D", "wrap": True},
        ]
        if m.get("missing"):
            rows.append({"type": "text", "text": "⚠️ 有欄位沒認出來，請按「有錯，我要修改」補上",
                         "size": "md", "color": "#B9470B", "wrap": True})
        rows.append({"type": "separator", "margin": "lg"})
    bubble = {"type": "bubble", "body": {"type": "box", "layout": "vertical", "spacing": "md", "contents": [
        {"type": "text", "text": "請確認藥袋內容", "size": "xxl", "weight": "bold"}, *rows,
        {"type": "text", "text": "個資已自動遮蔽，不會外流。", "size": "sm", "color": "#888888", "wrap": True}]},
        "footer": {"type": "box", "layout": "vertical", "spacing": "sm", "contents": [
            _btn("確認", {"type": "postback", "label": "✅ 正確，建立提醒",
                          "data": f"action=confirm&scan={scan_id}", "displayText": "正確，建立提醒"}),
            _btn("修改", {"type": "uri", "label": "✏️ 有錯，我要修改",
                          "uri": page_url("/confirm", scan=scan_id, t=token)}, primary=False),
            _btn("重拍", {"type": "message", "label": "📷 重拍", "text": "拍藥袋"}, primary=False)]}}
    return {"type": "flex", "altText": "請確認藥袋內容", "contents": _strip_none(bubble)}


def reminder_flex(at: str, doses: list[dict], attempt: int) -> dict:
    hm = at[-5:]
    head = "⏰ 吃藥時間到了" if attempt == 1 else "⏰ 再提醒您一次，記得吃藥"
    items = [{"type": "text", "text": f"• {d['name']}", "size": "xl", "wrap": True} for d in doses]
    label = doses[0].get("label") or ""
    return {"type": "flex", "altText": f"{head}（{hm}）", "contents": {
        "type": "bubble", "body": {"type": "box", "layout": "vertical", "spacing": "md", "contents": [
            {"type": "text", "text": head, "size": "xxl", "weight": "bold", "wrap": True},
            {"type": "text", "text": f"{hm}　{label}", "size": "xl", "color": "#1F7A4D"}, *items]},
        "footer": {"type": "box", "layout": "vertical", "contents": [
            {"type": "button", "style": "primary", "height": "md", "color": "#1F7A4D",
             "action": {"type": "postback", "label": "✅ 我吃了", "data": f"action=taken&at={at}",
                        "displayText": "我吃了"}}]}}}
