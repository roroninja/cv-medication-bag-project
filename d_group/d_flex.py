"""D 組：把 d_review 的資料轉成 LINE Flex Message 與 Quick Reply。

只產生訊息 JSON（dict），不呼叫 LINE API。送出由 LINE Bot 程式負責，例如：
    line_bot_api.reply_message(token, FlexSendMessage.new_from_json_dict(msg))
或直接把 dict 放進 Messaging API 的 messages 陣列。

按鈕都使用 postback，data 格式為 query string（例如 action=confirm&id=local-1），
用 parse_postback() 解析。

注意：依 C 組程式註解，真實資料送到 LINE 前必須通過 d_review.transmission_allowed(review, 'line')。
preview=True 只能用在虛構測試資料（Flex Simulator 預覽、單元測試）。
"""
from __future__ import annotations

from typing import Any
from urllib.parse import parse_qs, urlencode

import d_reminder as r
import d_review as d

# 顏色（高對比，長輩易讀）
INK = '#111111'
QUIET = '#555555'
WARN = '#C62828'
WARN_BG = '#FFF3E0'
OK = '#2E7D32'
ACCENT = '#1565C0'

# 圖示代號 → 暫用 emoji。之後可換成自製圖片（Flex image 元件需 https 網址）。
ICON_TEXT = {
    'morning': '☀️ 早上',
    'noon': '🌤️ 中午',
    'evening': '🌙 晚上',
    'bedtime': '🛏️ 睡前',
    'before_meal': '🍚 飯前',
    'after_meal': '🍚 飯後',
    'half_pill': '💊 半顆',
    'as_needed': '⚠️ 需要時才吃',
}

# 「修改」時提供的常見選項（Quick Reply 最多 13 個）
EDIT_CHOICES = {
    'dose': ['半顆', '1 顆', '2 顆', '3 顆', '1 包', '5 毫升'],
    'frequency': ['每日一次', '每日兩次', '每日三次', '每日四次', '睡前一次'],
    'timing': ['飯前', '飯後', '睡前', '空腹', '早上', '晚上'],
    'duration': ['3 天', '5 天', '7 天', '14 天', '28 天'],
    'route': ['口服', '外用', '舌下', '吸入'],
}
EDIT_FIELD_ORDER = ('dose', 'frequency', 'timing', 'duration', 'route', 'name')

MAX_BUBBLES = 12  # LINE carousel 上限


class FlexError(ValueError):
    pass


def _gate(review: dict[str, Any], preview: bool) -> None:
    if not preview and not d.transmission_allowed(review, 'line'):
        raise FlexError('尚未通過個資審查或使用者未同意，不能送到 LINE')


def postback(action: str, **params: Any) -> str:
    data = urlencode({'action': action, **params})
    if len(data.encode('utf-8')) > 300:
        raise FlexError('postback data 超過 300 bytes')
    return data


def parse_postback(data: str) -> dict[str, str]:
    """把 postback data 轉回 dict，例如 {'action': 'confirm', 'id': 'local-1'}。"""
    return {k: v[0] for k, v in parse_qs(data, keep_blank_values=True).items()}


def _text(text: str, **kw: Any) -> dict[str, Any]:
    return {'type': 'text', 'text': text, 'wrap': True, **kw}


def _button(label: str, data: str, display: str, style: str = 'primary', color: str = ACCENT) -> dict[str, Any]:
    return {'type': 'button', 'style': style, 'color': color, 'height': 'md',
            'action': {'type': 'postback', 'label': label[:20], 'data': data, 'displayText': display}}


def medication_bubble(card: dict[str, Any], sentence: str | None = None) -> dict[str, Any]:
    """一種藥一張圖卡。sentence 可傳入通過 check_llm_sentence 的 LLM 句子，否則用模板句。"""
    cid = card['candidate_id']
    body: list[dict[str, Any]] = []

    if card['icons']:
        body.append(_text('　'.join(ICON_TEXT.get(i, i) for i in card['icons']), size='lg', color=INK))

    for row in card['rows']:
        body.append({
            'type': 'box', 'layout': 'baseline', 'spacing': 'md', 'margin': 'md',
            'contents': [
                _text(row['label'], size='lg', color=QUIET, flex=2),
                _text(row['value'], size='xl', weight='bold', flex=5,
                      color=WARN if row['missing'] else INK),
            ],
        })

    body.append({'type': 'separator', 'margin': 'lg'})
    body.append(_text(sentence or card['sentence'], size='lg', color=INK, margin='lg'))

    if card['issues']:
        body.append({
            'type': 'box', 'layout': 'vertical', 'margin': 'lg', 'paddingAll': '12px',
            'backgroundColor': WARN_BG, 'cornerRadius': '8px',
            'contents': [_text('⚠️ ' + issue, size='md', color=WARN) for issue in card['issues']],
        })

    if card['confirmed']:
        footer = [_text('✅ 已確認', size='xl', weight='bold', color=OK, align='center')]
    else:
        footer = []
        if card['can_confirm']:
            footer.append(_button('✅ 對，沒問題', postback('confirm', id=cid), f'第 {card["index"]} 種藥沒問題', color=OK))
        else:
            footer.append(_text('有資料還沒填，請先按「修改」', size='md', color=WARN, align='center'))
        footer.append(_button('✏️ 修改', postback('edit', id=cid), f'我要修改第 {card["index"]} 種藥', style='secondary', color='#E0E0E0'))
        footer.append(_button('🗑️ 這不是藥', postback('remove', id=cid), f'第 {card["index"]} 種不是藥', style='link', color=QUIET))

    return {
        'type': 'bubble', 'size': 'giga',
        'header': {
            'type': 'box', 'layout': 'vertical',
            'backgroundColor': WARN_BG if card['highlight'] and not card['confirmed'] else '#E3F2FD',
            'contents': [
                _text(f'第 {card["index"]} 種藥', size='md', color=QUIET),
                _text(card['title'], size='xxl', weight='bold',
                      color=WARN if card['title_missing'] else INK),
            ],
        },
        'body': {'type': 'box', 'layout': 'vertical', 'contents': body},
        'footer': {'type': 'box', 'layout': 'vertical', 'spacing': 'sm', 'contents': footer},
    }


def build_review_message(review: dict[str, Any], sentences: dict[str, str] | None = None,
                         *, preview: bool = False) -> dict[str, Any]:
    """整份審查資料 → 一則 Flex Message（carousel）。沒有藥時改回重拍訊息。

    sentences：{candidate_id: 已通過 check_llm_sentence 的句子}，沒有就用模板句。
    """
    _gate(review, preview)
    if d.needs_retake(review):
        return retake_message(d.retake_reason(review))
    cards = d.build_cards(review)
    if len(cards) > MAX_BUBBLES:
        raise FlexError(f'一次最多顯示 {MAX_BUBBLES} 種藥，收到 {len(cards)} 種')
    sentences = sentences or {}
    # 使用者修改過的藥，LLM 句子已經過時，改用依新資料產生的模板句
    edited = {m['candidate_id'] for m in review['medications'] if m.get('d_edited_fields')}
    bubbles = [medication_bubble(c, None if c['candidate_id'] in edited else sentences.get(c['candidate_id']))
               for c in cards]
    return {
        'type': 'flex',
        'altText': f'藥袋辨識結果：共 {len(cards)} 種藥，請確認',
        'contents': {'type': 'carousel', 'contents': bubbles},
    }


def edit_field_quick_reply(review: dict[str, Any], candidate_id: str, *, preview: bool = False) -> dict[str, Any]:
    """按「修改」後：問要改哪一項。缺漏的欄位排在前面。"""
    _gate(review, preview)
    card = next((c for c in d.build_cards(review) if c['candidate_id'] == candidate_id), None)
    if card is None:
        raise FlexError(f'找不到藥品 {candidate_id}')
    missing = {r['field'] for r in card['rows'] if r['missing']} | ({'name'} if card['title_missing'] else set())
    fields = sorted(EDIT_FIELD_ORDER, key=lambda f: (f not in missing, EDIT_FIELD_ORDER.index(f)))
    items = []
    for f in fields:
        label = d.FIELD_LABELS[f] + ('（未填）' if f in missing else '')
        items.append({'type': 'action', 'action': {
            'type': 'postback', 'label': label[:20],
            'data': postback('edit_field', id=candidate_id, field=f), 'displayText': f'改{d.FIELD_LABELS[f]}'}})
    if card['as_needed']:
        items.append({'type': 'action', 'action': {
            'type': 'postback', 'label': '改成固定時間吃',
            'data': postback('set', id=candidate_id, field='as_needed', value='false'), 'displayText': '這個藥是固定時間吃'}})
    else:
        items.append({'type': 'action', 'action': {
            'type': 'postback', 'label': '需要時才吃',
            'data': postback('set', id=candidate_id, field='as_needed', value='true'), 'displayText': '這個藥是需要時才吃'}})
    return {'type': 'text', 'text': f'第 {card["index"]} 種藥，要改哪一項？',
            'quickReply': {'items': items[:13]}}


def edit_value_quick_reply(candidate_id: str, field: str) -> dict[str, Any]:
    """選好欄位後：提供常見選項。沒有選項的欄位（藥名）請使用者直接打字。"""
    if field not in d.EDITABLE_FIELDS:
        raise FlexError(f'不能修改欄位 {field}')
    label = d.FIELD_LABELS.get(field, field)
    choices = EDIT_CHOICES.get(field)
    if not choices:
        return {'type': 'text', 'text': f'請直接打字輸入{label}，例如照著藥袋上的字打。'}
    items = [{'type': 'action', 'action': {
        'type': 'postback', 'label': c[:20], 'data': postback('set', id=candidate_id, field=field, value=c),
        'displayText': f'{label}：{c}'}} for c in choices]
    return {'type': 'text', 'text': f'{label}是多少？可以點下面的選項，或直接打字。',
            'quickReply': {'items': items[:13]}}


def apply_postback_set(review: dict[str, Any], data: dict[str, str]) -> dict[str, Any]:
    """處理 action=set 的 postback，回傳修改後的 review。"""
    field, value = data.get('field'), data.get('value')
    if field == 'as_needed':
        value = {'true': True, 'false': False}.get(value)
    return d.apply_edit(review, data['id'], field, value)


def count_confirm_message(review: dict[str, Any], *, preview: bool = False) -> dict[str, Any]:
    """全部逐筆確認後，問「共 N 種藥，對嗎？」。"""
    _gate(review, preview)
    n = len(review['medications'])
    return {
        'type': 'flex', 'altText': f'藥袋上共有 {n} 種藥，對嗎？',
        'contents': {
            'type': 'bubble', 'size': 'giga',
            'body': {'type': 'box', 'layout': 'vertical', 'spacing': 'md', 'contents': [
                _text('最後確認', size='lg', color=QUIET),
                _text(f'藥袋上共有 {n} 種藥，對嗎？', size='xxl', weight='bold', color=INK),
            ]},
            'footer': {'type': 'box', 'layout': 'vertical', 'spacing': 'sm', 'contents': [
                _button(f'✅ 對，共 {n} 種', postback('count', n=n), f'對，共 {n} 種藥', color=OK),
                _button('❌ 不對，重新看', postback('count_wrong'), '數量不對', style='secondary', color='#E0E0E0'),
                _button('📷 重新拍照', postback('retake'), '我要重新拍照', style='link', color=QUIET),
            ]},
        },
    }


def consent_message() -> dict[str, Any]:
    """送出前的同意詢問（只說明會送出哪些資料）。"""
    return {
        'type': 'flex', 'altText': '要幫您把藥袋上的用藥資訊整理成好讀的說明嗎？',
        'contents': {
            'type': 'bubble', 'size': 'giga',
            'body': {'type': 'box', 'layout': 'vertical', 'spacing': 'md', 'contents': [
                _text('要幫您整理成好讀的說明嗎？', size='xl', weight='bold', color=INK),
                _text('只會用到藥名、吃法、劑量和天數。姓名、病歷號碼等個人資料都已經遮住，不會送出。',
                      size='lg', color=INK),
            ]},
            'footer': {'type': 'box', 'layout': 'vertical', 'spacing': 'sm', 'contents': [
                _button('✅ 好，幫我整理', postback('consent', agree='1'), '好，幫我整理', color=OK),
                _button('不要', postback('consent', agree='0'), '不要', style='secondary', color='#E0E0E0'),
            ]},
        },
    }


# 依「哪一關沒過」給不同的重拍說明。A 組的 retake_reason 與 D 組的內容檢查（d_review.retake_reason）共用。
RETAKE_TEXTS = {
    'no_bag': '我沒有看到藥袋。請把藥袋平放在顏色不同的桌面上，從正上方拍整個藥袋。',
    'cut_off': '藥袋沒有拍完整，有一邊被切掉了。請退後一點，讓藥袋四個角都在畫面裡。',
    'too_far': '藥袋太小了。請靠近一點，讓藥袋占滿大部分畫面（四個角都要在畫面裡）。',
    'too_dark': '照片太暗了。請到亮一點的地方，或打開燈再拍一次。',
    'too_tilted': '藥袋拍得太斜了。請把手機放平，從藥袋正上方拍。',
    'blurry': '照片有點模糊。請拿穩手機，等對焦清楚再拍。',
    'glare': '藥袋上有反光，看不清楚字。請換個角度或避開燈光再拍一次。',
    'no_text': '照片裡看不到藥袋上的字。請拍藥袋印有藥名和用法的那一面。',
    'incomplete': '藥袋上的資料好像沒有拍完整（有些藥品列沒看到）。請把整個藥袋拍進來再試一次。',
    'user': '好的，請再拍一次藥袋正面：整個藥袋入鏡、光線充足、字要清楚。',
    'no_medication': '我在照片裡找不到藥名和用法。請拍藥袋印有藥名和用法的那一面，整個藥袋都要入鏡。',
}
DEFAULT_RETAKE = '這張照片沒辦法辨識，請再拍一次藥袋正面：整個藥袋入鏡、光線充足、字要清楚。'


def retake_message(reason: str | None = None) -> dict[str, Any]:
    return {'type': 'text', 'text': RETAKE_TEXTS.get(reason or '', DEFAULT_RETAKE)}


def done_message(review: dict[str, Any]) -> dict[str, Any]:
    if not d.ready_for_reminders(review):
        raise FlexError('資料尚未全部確認')
    n = len(review['medications'])
    fixed = len(d.reminder_candidates(review))
    text = f'好的，{n} 種藥都確認了！'
    if fixed:
        text += f'接下來請確認 {fixed} 種藥的提醒時間。'
    if fixed < n:
        text += '需要時才吃的藥不會定時提醒。'
    return {'type': 'text', 'text': text}


# ---------------------------------------------------------------- 定點提醒（時間確認＋模擬）

def _time_picker(label: str, data: str, initial: str | None = None, style: str = 'link',
                 color: str = ACCENT) -> dict[str, Any]:
    action = {'type': 'datetimepicker', 'label': label[:20], 'data': data, 'mode': 'time'}
    if initial:
        action['initial'] = initial
    return {'type': 'button', 'style': style, 'color': color, 'height': 'sm', 'action': action}


def _reminder_bubble(item: dict[str, Any]) -> dict[str, Any]:
    cid = item['candidate_id']
    rows: list[dict[str, Any]] = []
    for i, t in enumerate(item['times']):
        rows.append({'type': 'box', 'layout': 'horizontal', 'alignItems': 'center', 'contents': [
            _text(f'⏰ {t}', size='xl', weight='bold', color=INK, flex=3),
            {**_time_picker('改時間', postback('rtime', id=cid, i=i), t), 'flex': 3},
            {'type': 'button', 'style': 'link', 'height': 'sm', 'color': QUIET, 'flex': 2,
             'action': {'type': 'postback', 'label': '刪除', 'data': postback('rdel', id=cid, i=i),
                        'displayText': f'刪除 {t} 的提醒'}},
        ]})
    if not rows:
        rows.append(_text('還沒有提醒時間，請按下面「加一個時間」設定。', size='md', color=WARN))
    sub = '、'.join(x for x in (item.get('dose') and f"每次 {item['dose']}", item.get('timing')) if x)
    end = f"提醒到 {item['end_date']}" if item.get('end_date') else '天數不確定，請再看一下藥袋'
    return {
        'type': 'bubble', 'size': 'mega',
        'header': {'type': 'box', 'layout': 'vertical', 'contents': [
            _text(item['name'], size='xl', weight='bold', color=INK),
            _text(sub or '吃法請看藥袋', size='md', color=QUIET),
        ]},
        'body': {'type': 'box', 'layout': 'vertical', 'spacing': 'sm', 'contents': rows + [
            _text(end, size='sm', color=QUIET)]},
        'footer': {'type': 'box', 'layout': 'vertical', 'contents': [
            _time_picker('➕ 加一個時間', postback('rtime', id=cid, i=len(item['times'])), style='secondary',
                         color='#E0E0E0')]},
    }


def reminder_plan_message(plan: dict[str, Any]) -> dict[str, Any]:
    """提醒時間確認：一種藥一張卡，最後一張是「時間都對」與「模擬提醒」。"""
    if not plan['items']:
        return {'type': 'text', 'text': '這次沒有需要固定時間提醒的藥。'}
    if len(plan['items']) > MAX_BUBBLES - 1:
        raise FlexError(f'一次最多設定 {MAX_BUBBLES - 1} 種藥的提醒')
    bubbles = [_reminder_bubble(i) for i in plan['items']]
    note = '需要時才吃的藥不會定時提醒。' if plan.get('skipped_as_needed') else ''
    bubbles.append({
        'type': 'bubble', 'size': 'mega',
        'body': {'type': 'box', 'layout': 'vertical', 'spacing': 'md', 'contents': [
            _text('提醒時間對嗎？', size='xl', weight='bold', color=INK),
            _text('可以在前面的卡片按「改時間」調整。' + note, size='md', color=QUIET),
        ]},
        'footer': {'type': 'box', 'layout': 'vertical', 'spacing': 'sm', 'contents': [
            _button('✅ 時間都對', postback('rok'), '提醒時間都對', color=OK),
            _button('🔔 模擬提醒', postback('rsim'), '看看提醒長什麼樣子', style='secondary', color='#E0E0E0'),
        ]},
    })
    return {'type': 'flex', 'altText': '請確認吃藥提醒的時間',
            'contents': {'type': 'carousel', 'contents': bubbles}}


def reminder_confirmed_message(plan: dict[str, Any]) -> dict[str, Any]:
    lines = ['好的，提醒時間設定好了：']
    for at, items in r.due_groups(plan):
        lines.append(f"・{at} {'、'.join(i['name'] for i in items)}")
    lines.append('（目前是展示版，時間到不會真的推播。按「模擬提醒」可以看提醒長什麼樣子。）')
    return {'type': 'text', 'text': '\n'.join(lines),
            'quickReply': {'items': [{'type': 'action', 'action': {
                'type': 'postback', 'label': '🔔 模擬提醒', 'data': postback('rsim'), 'displayText': '模擬提醒'}}]}}


def simulated_reminder_message(plan: dict[str, Any]) -> dict[str, Any]:
    """【模擬】每個提醒時間「時間到時會送出的提醒」，一個時間一張卡，用回覆訊息顯示（不用推播額度）。"""
    groups = r.due_groups(plan)
    if not groups:
        return {'type': 'text', 'text': '還沒有設定任何提醒時間。'}
    bubbles = []
    for at, items in groups[:MAX_BUBBLES]:
        bubbles.append({
            'type': 'bubble', 'size': 'mega',
            'header': {'type': 'box', 'layout': 'vertical', 'contents': [
                _text('【模擬提醒】', size='sm', color=QUIET)]},
            'body': {'type': 'box', 'layout': 'vertical', 'contents': [
                _text(r.reminder_text(at, items), size='lg', color=INK)]},
            'footer': {'type': 'box', 'layout': 'vertical', 'contents': [
                _button('✅ 我吃了', postback('rtaken', t=at), '我吃了', color=OK)]},
        })
    return {'type': 'flex', 'altText': '【模擬】吃藥時間到了',
            'contents': {'type': 'carousel', 'contents': bubbles}}


def handle_postback(review: dict[str, Any], data_str: str, *, preview: bool = False,
                    sentences: dict[str, str] | None = None
                    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """LINE Bot 收到 postback 時呼叫。回傳 (新的 review, 要回覆的訊息清單)。

    review 要由 Bot 依使用者 ID 自行保存（例如 dict 或檔案），這裡不處理儲存。
    使用者「打字」輸入的值，Bot 需記住上一次選的欄位，再呼叫 d.apply_edit。
    """
    data = parse_postback(data_str)
    action = data.get('action')
    try:
        if action == 'consent':
            review = d.record_consent(review, data.get('agree') == '1')
            return review, []
        if action == 'confirm':
            review = d.confirm_medication(review, data['id'])
            if all(m['confirmed'] for m in review['medications']):
                return review, [count_confirm_message(review, preview=preview)]
            return review, [build_review_message(review, sentences, preview=preview)]
        if action == 'edit':
            return review, [edit_field_quick_reply(review, data['id'], preview=preview)]
        if action == 'edit_field':
            return review, [edit_value_quick_reply(data['id'], data['field'])]
        if action == 'set':
            review = apply_postback_set(review, data)
            return review, [build_review_message(review, sentences, preview=preview)]
        if action == 'remove':
            review = d.remove_medication(review, data['id'])
            return review, [build_review_message(review, sentences, preview=preview)]
        if action == 'count':
            review = d.finalize(d.confirm_count(review, int(data['n'])))
            return review, [done_message(review)]
        if action == 'count_wrong':
            return review, [{'type': 'text', 'text': '好的，請對照藥袋，把多的按「這不是藥」，少的請重新拍照。'},
                            build_review_message(review, sentences, preview=preview)]
        if action == 'retake':
            return d.cancel(review), [retake_message('user')]
    except (d.ReviewError, FlexError) as exc:  # 這兩種的訊息是給使用者看的中文
        return review, [{'type': 'text', 'text': f'⚠️ {exc}'}]
    except (KeyError, ValueError, TypeError):  # 按鈕資料不完整或資料壞掉，不顯示技術訊息
        return review, [{'type': 'text', 'text': '系統有點問題，請重新傳一次藥袋照片。'}]
    return review, [{'type': 'text', 'text': '這個按鈕已經過期了，請重新傳一次藥袋照片。'}]
