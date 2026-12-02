"""D 組 LINE Bot 試玩版（Flask webhook）。

試玩模式（DEMO_MODE=1，預設）：使用者傳任何照片，都回覆 samples/ 裡的虛構資料圖卡，
不下載、不保存使用者的照片。用來在手機上走完「圖卡 → 修改 → 確認 → 數量確認」流程。

正式模式（DEMO_MODE=0）：需要把 get_review_from_image() 接上 C 組的辨識程式，
並且資料要通過 d_review.transmission_allowed(review, 'line') 才會送出。

啟動：
    pip install flask
    python bot_app.py            # 預設 port 5000
    ngrok http 5000              # 另開一個視窗
把 ngrok 給的 https 網址加上 /callback 填到 LINE Developers 的 Webhook URL。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import pathlib
import urllib.error
import urllib.request
from typing import Any

from flask import Flask, abort, request

import d_flex as f
import d_review as d

ROOT = pathlib.Path(__file__).resolve().parent


def load_dotenv(path: pathlib.Path = ROOT / '.env') -> None:
    """讀 .env（KEY=VALUE 每行一個）。已存在的環境變數不覆蓋。"""
    if not path.exists():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line and not line.startswith('#') and '=' in line:
            key, value = line.split('=', 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv()
CHANNEL_SECRET = os.environ.get('LINE_CHANNEL_SECRET', '')
CHANNEL_ACCESS_TOKEN = os.environ.get('LINE_CHANNEL_ACCESS_TOKEN', '')
DEMO_MODE = os.environ.get('DEMO_MODE', '1') == '1'
DEMO_SAMPLE = os.environ.get('DEMO_SAMPLE', 'case_a_multi_as_needed')

REPLY_URL = 'https://api.line.me/v2/bot/message/reply'

app = Flask(__name__)

# 每位使用者目前的審查資料與「正在修改的欄位」。試玩用，重開伺服器就會清空。
SESSIONS: dict[str, dict[str, Any]] = {}

WELCOME = '您好！把藥袋拍照傳給我，我就會幫您整理怎麼吃藥。'
DEMO_NOTICE = '（試玩模式）以下是虛構的測試資料，不是您照片上的藥。'


# ---------------------------------------------------------------- LINE API

def verify_signature(body: bytes, signature: str) -> bool:
    if not CHANNEL_SECRET or not signature:
        return False
    digest = hmac.new(CHANNEL_SECRET.encode('utf-8'), body, hashlib.sha256).digest()
    return hmac.compare_digest(base64.b64encode(digest).decode('utf-8'), signature)


def send_reply(reply_token: str, messages: list[dict[str, Any]]) -> None:
    """呼叫 LINE Reply API。一次最多 5 則訊息。"""
    if not messages:
        return
    payload = json.dumps({'replyToken': reply_token, 'messages': messages[:5]}).encode('utf-8')
    req = urllib.request.Request(REPLY_URL, data=payload, method='POST', headers={
        'Content-Type': 'application/json',
        'Authorization': f'Bearer {CHANNEL_ACCESS_TOKEN}',
    })
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:  # 印出 LINE 回的錯誤，方便除錯 Flex 格式
        app.logger.error('LINE reply 失敗 %s: %s', exc.code, exc.read().decode('utf-8', 'replace'))


# ---------------------------------------------------------------- 取得審查資料

def demo_review() -> dict[str, Any]:
    raw = json.loads((ROOT / 'samples' / f'{DEMO_SAMPLE}.json').read_text(encoding='utf-8'))
    return d.load_review(raw)


def get_review_from_image(user_id: str, message_id: str) -> dict[str, Any]:
    """正式模式：下載照片 → C 組辨識 → create_local_review_payload → d.load_review。

    尚未與 C 組整合。整合時在這裡呼叫 C 組的函式，處理完立刻刪除原圖。
    """
    raise NotImplementedError('C 組辨識尚未接上')


# ---------------------------------------------------------------- 事件處理

def handle_event(event: dict[str, Any]) -> list[dict[str, Any]]:
    etype = event.get('type')
    user_id = (event.get('source') or {}).get('userId', 'unknown')
    session = SESSIONS.setdefault(user_id, {'review': None, 'pending_edit': None})

    if etype == 'follow':
        return [{'type': 'text', 'text': WELCOME}]

    if etype == 'message':
        message = event.get('message') or {}
        mtype = message.get('type')
        if mtype == 'image':
            if DEMO_MODE:
                review = demo_review()
                notice = [{'type': 'text', 'text': DEMO_NOTICE}]
            else:
                try:
                    review = get_review_from_image(user_id, message.get('id', ''))
                except NotImplementedError:
                    return [{'type': 'text', 'text': '辨識功能還在準備中，請稍後再試。'}]
                notice = []
            session.update(review=review, pending_edit=None)
            return notice + [f.build_review_message(review, preview=DEMO_MODE)]
        if mtype == 'text':
            pending = session.get('pending_edit')
            if pending and session.get('review') is not None:
                cid, field = pending
                session['pending_edit'] = None
                try:
                    session['review'] = d.apply_edit(session['review'], cid, field, message.get('text', ''))
                except d.ReviewError as exc:
                    return [{'type': 'text', 'text': f'⚠️ {exc}'}]
                return [f.build_review_message(session['review'], preview=DEMO_MODE)]
            return [{'type': 'text', 'text': '請把藥袋拍照傳給我就可以了喔。'}]
        return [{'type': 'text', 'text': '請把藥袋拍照傳給我就可以了喔。'}]

    if etype == 'postback':
        data_str = (event.get('postback') or {}).get('data', '')
        if session.get('review') is None:
            return [{'type': 'text', 'text': '這個按鈕已經過期了，請重新傳一次藥袋照片。'}]
        data = f.parse_postback(data_str)
        # 選好要改的欄位後，記住它，使用者直接打字也能修改
        session['pending_edit'] = (data['id'], data['field']) if data.get('action') == 'edit_field' else None
        review, replies = f.handle_postback(session['review'], data_str, preview=DEMO_MODE)
        session['review'] = review
        return replies

    return []


@app.post('/callback')
def callback():
    body = request.get_data()
    if not verify_signature(body, request.headers.get('X-Line-Signature', '')):
        abort(400)
    for event in json.loads(body.decode('utf-8')).get('events', []):
        token = event.get('replyToken')
        try:
            replies = handle_event(event)
        except Exception:  # 單一事件出錯不影響其他事件，也不讓 LINE 重送
            app.logger.exception('處理事件失敗')
            replies = [{'type': 'text', 'text': '系統有點問題，請稍後再試一次。'}]
        if token and replies:
            send_reply(token, replies)
    return 'OK'


@app.get('/')
def health():
    return f'D 組 LINE Bot 運作中（{"試玩模式" if DEMO_MODE else "正式模式"}）'


if __name__ == '__main__':
    if not CHANNEL_SECRET or not CHANNEL_ACCESS_TOKEN:
        print('⚠️ 找不到 LINE_CHANNEL_SECRET 或 LINE_CHANNEL_ACCESS_TOKEN，請先建立 .env（參考 .env.example）')
    app.run(port=int(os.environ.get('PORT', '5000')))
