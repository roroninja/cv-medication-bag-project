"""D 組 LINE Bot 試玩版（Flask webhook）。

試玩模式（DEMO_MODE=1，預設）：使用者傳任何照片，都回覆 samples/ 裡的虛構資料圖卡，
不下載、不保存使用者的照片。用來在手機上走完「圖卡 → 修改 → 確認 → 數量確認」流程。

正式模式（DEMO_MODE=0）：
    照片 → 下載到暫存檔 → C 組辨識（.env 的 C_RECOGNIZER，見 c_bridge.py）→ 刪除暫存檔
    → 本機個資檢查（C 組 privacy_filter，設定 privacy_review = passed / failed / required）
    → 通過才問使用者同意（d_flex.consent_message，不含任何藥品資料）
    → 同意後才打開 data_transfer_allowed、把圖卡送到 LINE（必須通過 d_review.transmission_allowed）。
    can_send_to_llm 依 C 組要求維持 false，所以正式模式不呼叫 Gemini，圖卡用模板句。

.env 有 GEMINI_API_KEY 時，圖卡上的說明句會由 Gemini 改寫（試玩模式只送虛構資料）。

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
import logging
import os
import pathlib
import urllib.error
import urllib.request
from typing import Any

from flask import Flask, abort, request

import c_bridge
import d_flex as f
import d_llm
import d_reminder as r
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
# 提醒時間存在本機 SQLite（已列入 .gitignore）
REMINDER_DB = os.environ.get('REMINDER_DB', str(ROOT / 'reminders.db'))

REPLY_URL = 'https://api.line.me/v2/bot/message/reply'
CONTENT_URL = 'https://api-data.line.me/v2/bot/message/{message_id}/content'
MAX_IMAGE_BYTES = 10 * 1024 * 1024

app = Flask(__name__)
# 讓 d_llm 的訊息（Gemini 成功／失敗）顯示在這個視窗
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', datefmt='%H:%M:%S')

# 每位使用者目前的審查資料與「正在修改的欄位」。試玩用，重開伺服器就會清空。
SESSIONS: dict[str, dict[str, Any]] = {}
_store: r.ReminderStore | None = None


def get_store() -> r.ReminderStore:
    global _store
    if _store is None or _store.path != REMINDER_DB:
        _store = r.ReminderStore(REMINDER_DB)
    return _store

WELCOME = '您好！把藥袋拍照傳給我，我就會幫您整理怎麼吃藥。'
NOT_READY = '辨識功能還在準備中，請稍後再試。'
RECOGNITION_FAILED = '這次沒辦法辨識，請再拍一次藥袋正面（字要清楚、整個藥袋入鏡），或稍後再試。'
DECLINED = '好的，這次就不整理了。照片已經刪除，想整理的時候再傳一次照片就可以了。'
PRIVACY_PENDING = '資料還在做個資檢查，暫時不能顯示，請稍後再試。'
PRIVACY_FAILED = '照片裡可能有個人資料，沒辦法安全地整理。請只拍藥袋上「藥名和用法」那一區，再傳一次。'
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


def get_display_name(user_id: str) -> str | None:
    """用 LINE Get Profile API 取得使用者的 LINE 名稱，失敗回傳 None。

    名稱只在本機用來打招呼，不會送給 Gemini。結果暫存在 session，避免每次都查。
    """
    if not user_id or user_id == 'unknown' or not CHANNEL_ACCESS_TOKEN:
        return None
    req = urllib.request.Request(f'https://api.line.me/v2/bot/profile/{user_id}', headers={
        'Authorization': f'Bearer {CHANNEL_ACCESS_TOKEN}'})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            name = json.loads(resp.read().decode('utf-8')).get('displayName')
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None
    return name.strip()[:20] if isinstance(name, str) and name.strip() else None


def greeting(session: dict[str, Any], user_id: str) -> dict[str, Any]:
    if 'display_name' not in session:
        session['display_name'] = get_display_name(user_id)
    name = session.get('display_name')
    text = f'{name}您好！這是我從藥袋上看到的藥，請一張一張確認：' if name else '您好！這是我從藥袋上看到的藥，請一張一張確認：'
    return {'type': 'text', 'text': text}


# ---------------------------------------------------------------- 取得審查資料

def demo_review() -> dict[str, Any]:
    raw = json.loads((ROOT / 'samples' / f'{DEMO_SAMPLE}.json').read_text(encoding='utf-8'))
    return d.load_review(raw)


def download_image(message_id: str) -> bytes:
    """用 LINE Get content API 下載使用者傳的照片（只在記憶體，不存檔）。"""
    if not message_id:
        raise c_bridge.RecognitionFailed('沒有 message id')
    req = urllib.request.Request(CONTENT_URL.format(message_id=message_id), headers={
        'Authorization': f'Bearer {CHANNEL_ACCESS_TOKEN}'})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read(MAX_IMAGE_BYTES + 1)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise c_bridge.RecognitionFailed(f'下載照片失敗：{exc}') from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise c_bridge.RecognitionFailed('照片超過 10 MB')
    return data


_recognizer: c_bridge.Recognizer | None = None


def get_recognizer() -> c_bridge.Recognizer:
    """第一次使用時載入 C 組函式，之後重複使用（OCR 模型只載入一次）。"""
    global _recognizer
    if _recognizer is None:
        _recognizer = c_bridge.load_recognizer()
    return _recognizer


def get_review_from_image(user_id: str, message_id: str) -> dict[str, Any]:
    """正式模式：下載照片 → C 組辨識 → create_local_review_payload → d.load_review。

    照片只寫到暫存檔給 C 組讀，辨識完立刻刪除（c_bridge.recognize_image_bytes）。
    回傳的審查資料尚未同意，不能直接送 LINE 或 Gemini。
    """
    recognizer = get_recognizer()  # 先檢查設定，沒設定就不下載照片
    return c_bridge.recognize_image_bytes(download_image(message_id), recognizer)


def show_review(session: dict[str, Any], user_id: str, review: dict[str, Any],
                notice: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """呼叫 Gemini（失敗用模板句）並產生圖卡。正式模式需已同意且通過個資審查。"""
    sentences = d_llm.generate_sentences(review, preview=DEMO_MODE)
    session.update(review=review, pending_edit=None, sentences=sentences)
    message = f.build_review_message(review, sentences, preview=DEMO_MODE)
    if message.get('type') == 'flex':  # 有辨識到藥才打招呼；沒有藥時是重拍訊息
        notice = notice + [greeting(session, user_id)]
    return notice + [message]


def handle_consent(session: dict[str, Any], user_id: str, agreed: bool) -> list[dict[str, Any]]:
    """使用者按了同意詢問的按鈕。"""
    review = session['review']
    if not agreed:
        session.update(review=None, pending_edit=None, sentences={})
        return [{'type': 'text', 'text': DECLINED}]
    if review.get(d.D_CONSENT_KEY) is True and d.transmission_allowed(review, 'line'):
        # 重複按「好」：不再呼叫 Gemini，直接重送圖卡
        return [f.build_review_message(review, session.get('sentences'), preview=DEMO_MODE)]
    review = d.record_consent(review, True)
    try:  # 同意 ＋ 個資檢查已通過，才打開 data_transfer_allowed；同意本身不會讓檢查通過
        review = d.allow_transfer_after_consent(review)
    except d.ReviewError:
        session['review'] = review
        app.logger.warning('使用者已同意，但 privacy_review=%r，不能送 LINE', review.get('privacy_review'))
        return [{'type': 'text', 'text': PRIVACY_PENDING}]
    session['review'] = review
    return show_review(session, user_id, review, [])


# ---------------------------------------------------------------- 提醒時間確認（展示版，不推播）

REMINDER_ACTIONS = {'rtime', 'rdel', 'rok', 'rsim', 'rtaken'}


def handle_reminder(session: dict[str, Any], user_id: str, data: dict[str, str],
                    params: dict[str, Any]) -> list[dict[str, Any]]:
    plan = session.get('plan')
    if not plan:
        return [{'type': 'text', 'text': '這個按鈕已經過期了，請重新傳一次藥袋照片。'}]
    action = data.get('action')
    try:
        if action == 'rtime':
            value = params.get('time')
            if not value:  # 使用者沒選時間就關掉選單
                return [f.reminder_plan_message(plan)]
            session['plan'] = r.set_time(plan, data['id'], int(data['i']), value)
            return [f.reminder_plan_message(session['plan'])]
        if action == 'rdel':
            session['plan'] = r.remove_time(plan, data['id'], int(data['i']))
            return [f.reminder_plan_message(session['plan'])]
        if action == 'rok':
            review, plan = r.confirm_plan(session['review'], plan)
            get_store().save_plan(user_id, plan)
            session.update(review=review, plan=plan)
            return [f.reminder_confirmed_message(plan)]
        if action == 'rsim':
            return [f.simulated_reminder_message(plan)]
        if action == 'rtaken':
            at = data.get('t', '')
            get_store().log_taken(user_id, at, simulated=True)
            return [{'type': 'text', 'text': f'好的，已經記錄 {at} 這次吃藥了 👍'}]
    except (r.ReminderError, d.ReviewError) as exc:
        return [{'type': 'text', 'text': f'⚠️ {exc}'}]
    except (KeyError, ValueError):
        return [{'type': 'text', 'text': '這個按鈕已經過期了，請重新傳一次藥袋照片。'}]
    return []


# ---------------------------------------------------------------- 事件處理

def handle_event(event: dict[str, Any]) -> list[dict[str, Any]]:
    etype = event.get('type')
    user_id = (event.get('source') or {}).get('userId', 'unknown')
    session = SESSIONS.setdefault(user_id, {'review': None, 'pending_edit': None, 'sentences': {}})

    if etype == 'follow':
        return [{'type': 'text', 'text': WELCOME}]

    if etype == 'message':
        message = event.get('message') or {}
        mtype = message.get('type')
        if mtype == 'image':
            session['plan'] = None  # 新的藥袋：舊的提醒時間確認作廢（已存檔的不受影響）
            if DEMO_MODE:
                return show_review(session, user_id, demo_review(), [{'type': 'text', 'text': DEMO_NOTICE}])
            try:
                review = get_review_from_image(user_id, message.get('id', ''))
            except c_bridge.RecognizerNotConfigured as exc:
                app.logger.error('C 組辨識未設定：%s', exc)
                return [{'type': 'text', 'text': NOT_READY}]
            except c_bridge.RecognitionFailed as exc:
                app.logger.warning('%s', exc)
                return [{'type': 'text', 'text': RECOGNITION_FAILED}]
            summary = review.get('c_summary') or {}
            reason = d.retake_reason(review)
            # 只記錄是哪一關、什麼原因與數字，不記錄 OCR 文字
            app.logger.info('辨識結果：reason=%s status=%s method=%s strategy=%s 藥品數=%d OCR 行數=%s 完整性=%s 秒數=%s',
                            reason or 'OK', summary.get('status'), summary.get('detect_method'),
                            summary.get('grouping_strategy'), len(review['medications']),
                            summary.get('ocr_item_count'), (summary.get('completeness') or {}).get('found'),
                            summary.get('processing_seconds'))
            if reason:  # A 組品質不合格、藥袋不完整或沒讀到藥
                session.update(review=None, pending_edit=None, sentences={})
                return [f.retake_message(reason)]
            if review.get('privacy_review') == 'failed':
                session.update(review=None, pending_edit=None, sentences={})
                return [{'type': 'text', 'text': PRIVACY_FAILED}]
            if review.get('privacy_review') != 'passed':
                session.update(review=None, pending_edit=None, sentences={})
                app.logger.error('個資過濾器無法執行（privacy_review=%r），不顯示結果', review.get('privacy_review'))
                return [{'type': 'text', 'text': NOT_READY}]
            # 先問同意：這則訊息不含任何藥品資料。同意之前不送 Gemini、不送圖卡。
            session.update(review=review, pending_edit=None, sentences={})
            return [f.consent_message()]
        if mtype == 'text':
            pending = session.get('pending_edit')
            if pending and session.get('review') is not None:
                cid, field = pending
                session['pending_edit'] = None
                try:
                    session['review'] = d.apply_edit(session['review'], cid, field, message.get('text', ''))
                except d.ReviewError as exc:
                    return [{'type': 'text', 'text': f'⚠️ {exc}'}]
                return [f.build_review_message(session['review'], session.get('sentences'), preview=DEMO_MODE)]
            return [{'type': 'text', 'text': '請把藥袋拍照傳給我就可以了喔。'}]
        return [{'type': 'text', 'text': '請把藥袋拍照傳給我就可以了喔。'}]

    if etype == 'postback':
        data_str = (event.get('postback') or {}).get('data', '')
        if session.get('review') is None:
            return [{'type': 'text', 'text': '這個按鈕已經過期了，請重新傳一次藥袋照片。'}]
        data = f.parse_postback(data_str)
        if data.get('action') == 'consent':
            session['pending_edit'] = None
            return handle_consent(session, user_id, data.get('agree') == '1')
        if not DEMO_MODE and not d.transmission_allowed(session['review'], 'line'):
            # 還沒同意（或個資審查未通過）時，其他按鈕都不處理，避免狀態被改動
            return [f.consent_message()]
        if data.get('action') in REMINDER_ACTIONS:
            session['pending_edit'] = None
            params = (event.get('postback') or {}).get('params') or {}
            return handle_reminder(session, user_id, data, params)
        # 選好要改的欄位後，記住它，使用者直接打字也能修改
        session['pending_edit'] = (data['id'], data['field']) if data.get('action') == 'edit_field' else None
        review, replies = f.handle_postback(session['review'], data_str, preview=DEMO_MODE,
                                            sentences=session.get('sentences'))
        session['review'] = review
        if data.get('action') == 'count' and d.ready_for_reminders(review):
            # 全部確認完：接著確認提醒時間（PRN 不排）
            plan = r.build_plan(review)
            session['plan'] = plan
            if plan['items']:
                replies = replies + [f.reminder_plan_message(plan)]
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
    if not DEMO_MODE:
        try:  # 正式模式先載入 C 組程式，避免第一張照片等太久
            get_recognizer()
            print(f'✅ 已載入 C 組辨識：{os.environ.get("C_RECOGNIZER")}')
        except c_bridge.RecognizerNotConfigured as exc:
            print(f'⚠️ {exc}（收到照片時會回覆「辨識功能還在準備中」）')
        if c_bridge.load_privacy_checker() is None:
            print('⚠️ 找不到 src/privacy_filter.py：個資檢查無法執行，收到照片會回覆「辨識功能還在準備中」')
    app.run(port=int(os.environ.get('PORT', '5000')))
