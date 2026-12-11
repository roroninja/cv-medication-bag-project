"""D 組核心邏輯：讀入 C 組的審查 JSON、顯示資料、使用者修改與確認。

輸入是 C 組 `create_local_review_payload()` 的回傳值（schema
`c-to-d-local-review-v1`）。本模組不連 LINE、不呼叫 LLM、不建立提醒；
只負責：

1. 檢查與讀入 JSON（load_review）
2. 產生卡片用的顯示資料與模板說明句（build_cards / template_sentence）
3. 使用者修改、刪除、逐筆確認、確認藥品數量（apply_edit 等）
4. 判斷能否送出到 LINE / LLM、能否交給提醒模組（transmission_allowed 等）
5. 準備送 LLM 的最小欄位，並檢查 LLM 改寫的句子（llm_fields / check_llm_sentence）

所有函式都不修改傳入的 dict，而是回傳新的 dict。
"""
from __future__ import annotations

import copy
import re
from typing import Any, Callable

SCHEMA_VERSION = 'c-to-d-local-review-v1'

MED_FIELDS = ('name', 'route', 'dose', 'frequency', 'timing', 'duration', 'total_quantity')
EDITABLE_FIELDS = MED_FIELDS + ('as_needed',)
# 逐筆確認前必須有值的欄位（需要時服用的藥可以沒有 frequency）
REQUIRED_FIELDS = ('name', 'dose', 'frequency')

FIELD_LABELS = {
    'name': '藥名',
    'route': '用法',
    'dose': '每次',
    'frequency': '一天',
    'timing': '時間',
    'duration': '天數',
    'total_quantity': '總量',
}
MISSING_TEXT = '未辨識，請核對'
# 需要時服用的藥，這些欄位空白是正常的
AS_NEEDED_TEXT = {'frequency': '需要時才吃', 'timing': '依需要', 'duration': '依需要'}

# D 組自己的狀態欄位（C 組 2026-12-03 同意新增）。C 組的 status 不由 D 組改寫。
D_CONSENT_KEY = 'd_user_consent'
D_STATUS_KEY = 'd_review_status'   # pending / confirmed / cancelled
PRIVACY_STATES = ('required', 'passed', 'failed')


class ReviewError(ValueError):
    """輸入不符合規格，或操作不被允許。訊息為中文，可直接給開發者看。"""


# ---------------------------------------------------------------- 讀入與檢查

def load_review(payload: Any) -> dict[str, Any]:
    """檢查 C 組 JSON 並回傳一份深拷貝。不符規格時丟 ReviewError。"""
    if not isinstance(payload, dict):
        raise ReviewError('審查資料必須是 JSON 物件')
    if payload.get('schema_version') != SCHEMA_VERSION:
        raise ReviewError(f'schema_version 必須是 {SCHEMA_VERSION}，收到 {payload.get("schema_version")!r}')
    meds = payload.get('medications')
    if not isinstance(meds, list):
        raise ReviewError('medications 必須是清單')
    seen = set()
    for i, med in enumerate(meds):
        if not isinstance(med, dict):
            raise ReviewError(f'medications[{i}] 必須是物件')
        cid = med.get('candidate_id')
        if not isinstance(cid, str) or not cid:
            raise ReviewError(f'medications[{i}] 缺少 candidate_id')
        if cid in seen:
            raise ReviewError(f'candidate_id 重複：{cid}')
        seen.add(cid)
        for field in MED_FIELDS:
            value = med.get(field)
            if value is not None and not isinstance(value, str):
                raise ReviewError(f'{cid}.{field} 必須是字串或 null')
        if med.get('as_needed') not in (True, False, None):
            raise ReviewError(f'{cid}.as_needed 必須是 true、false 或 null')
        if not isinstance(med.get('review_issues', []), list):
            raise ReviewError(f'{cid}.review_issues 必須是清單')
    review = copy.deepcopy(payload)
    for med in review['medications']:
        med.setdefault('review_issues', [])
        med.setdefault('confirmed', False)
        med.setdefault('needs_confirmation', True)
    # C 組的輸出一律從未確認開始；D 組不信任外部傳進來的確認狀態。
    # status 是 C 組的欄位，原樣保留；D 組的進度記在 d_review_status。
    review[D_STATUS_KEY] = 'pending'
    review['medication_count_confirmed'] = False
    review['can_schedule_reminders'] = False
    for med in review['medications']:
        med['confirmed'] = False
    return review


def _sorted_meds(review: dict[str, Any]) -> list[dict[str, Any]]:
    def key(item):
        idx, med = item
        row = med.get('row_number')
        return (0, row, idx) if isinstance(row, int) else (1, 0, idx)
    return [med for _, med in sorted(enumerate(review['medications']), key=key)]


def _find(review: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    for med in review['medications']:
        if med['candidate_id'] == candidate_id:
            return med
    raise ReviewError(f'找不到藥品 {candidate_id}')


# ---------------------------------------------------------------- 顯示資料

def missing_required(med: dict[str, Any]) -> list[str]:
    """回傳尚未填寫的必填欄位名稱。需要時服用的藥不要求 frequency。"""
    fields = [f for f in REQUIRED_FIELDS if not (med.get(f) or '').strip()]
    if med.get('as_needed') is True and 'frequency' in fields:
        fields.remove('frequency')
    return fields


def pick_icons(med: dict[str, Any]) -> list[str]:
    """依欄位選預先做好的圖示代號，不讓 LLM 產生圖片。"""
    icons: list[str] = []
    timing = med.get('timing') or ''
    freq = med.get('frequency') or ''
    if med.get('as_needed') is True:
        icons.append('as_needed')
    if '早' in timing or '早' in freq:
        icons.append('morning')
    if '午' in timing or '午' in freq:
        icons.append('noon')
    if '晚' in timing or '晚' in freq:
        icons.append('evening')
    if '睡' in timing or '睡' in freq:
        icons.append('bedtime')
    if '飯前' in timing or '餐前' in timing:
        icons.append('before_meal')
    elif '飯後' in timing or '餐後' in timing:
        icons.append('after_meal')
    if '半' in (med.get('dose') or ''):
        icons.append('half_pill')
    return icons


# 依用法換動詞：打針不能說「吃」
ROUTE_VERBS = (('注射', '打'), ('皮下', '打'), ('外用', '擦'), ('塗', '擦'), ('吸入', '吸'),
               ('滴眼', '點'), ('點眼', '點'), ('鼻噴', '噴'), ('舌下', '含'), ('直腸', '塞'))


def use_verb(med: dict[str, Any]) -> str:
    """這種藥要說「吃」「打」「擦」……；看不出來就說「吃」。"""
    route = med.get('route') or ''
    for key, verb in ROUTE_VERBS:
        if key in route:
            return verb
    return '吃'


def template_sentence(med: dict[str, Any]) -> str:
    """固定模板產生的口語說明句。LLM 失敗或不允許送出時使用。"""
    name = med.get('name') or '這包藥'
    verb = use_verb(med)
    if med.get('as_needed') is True:
        parts = [f'{name}是需要的時候才{verb}']
    else:
        freq = med.get('frequency')
        parts = [f'{name}{freq}' if freq else f'{name}一天{verb}幾次還不確定']
    timing = med.get('timing')
    if timing:
        parts.append(f'{timing}{verb}')
    dose = med.get('dose')
    parts.append(f'每次{dose}' if dose else f'每次{verb}多少請再看一下藥袋')
    duration = med.get('duration')
    if duration:
        parts.append(f'要{verb}{duration}')
    return '，'.join(parts) + '。'


def build_cards(review: dict[str, Any]) -> list[dict[str, Any]]:
    """產生每種藥一張卡片的顯示資料，給 Flex Message 或網頁使用。"""
    cards = []
    for i, med in enumerate(_sorted_meds(review), start=1):
        rows = []
        as_needed = med.get('as_needed') is True
        for field in MED_FIELDS[1:]:
            value = med.get(field)
            if not value and as_needed and field in AS_NEEDED_TEXT:
                # 需要時服用的藥本來就沒有固定次數，不算缺漏
                rows.append({'field': field, 'label': FIELD_LABELS[field],
                             'value': AS_NEEDED_TEXT[field], 'missing': False})
                continue
            rows.append({'field': field, 'label': FIELD_LABELS[field],
                         'value': value if value else MISSING_TEXT, 'missing': not value})
        missing = missing_required(med)
        cards.append({
            'candidate_id': med['candidate_id'],
            'index': i,
            'title': med.get('name') or MISSING_TEXT,
            'title_missing': not med.get('name'),
            'rows': rows,
            'as_needed': med.get('as_needed') is True,
            'icons': pick_icons(med),
            'sentence': template_sentence(med),
            'issues': list(med.get('review_issues', [])),
            'highlight': bool(med.get('needs_confirmation')) or bool(missing),
            'missing_required': missing,
            'confirmed': bool(med.get('confirmed')),
            'can_confirm': not missing,
        })
    return cards


def retake_reason(review: dict[str, Any]) -> str | None:
    """要請使用者重拍的原因代碼；不用重拍回傳 None。

    依序檢查（c_summary 由 c_bridge 從 C 組結果保留下來，只有狀態與數字）：
    1. A 組影像品質不合格（C status=rejected）→ A 組的 retake_reason（no_bag、cut_off、blurry…）
    2. 讀完內容後判定藥袋不完整（C 結果的 completeness 不合格）→ 'incomplete'
    3. 有編號的藥品列中間缺號 → 'incomplete'
    4. 一筆藥都沒有 → 'no_text'（OCR 沒讀到字）或 'no_medication'
    """
    summary = review.get('c_summary') or {}
    if summary.get('status') == 'rejected':
        return summary.get('retake_reason') or 'no_bag'
    completeness = summary.get('completeness') or {}
    if completeness.get('ok') is False:
        return 'incomplete'
    if summary.get('missing_numbered_rows'):
        return 'incomplete'
    if not review['medications']:
        return 'no_text' if summary.get('grouping_strategy') == 'no_ocr_evidence' else 'no_medication'
    return None


def needs_retake(review: dict[str, Any]) -> bool:
    """影像品質不合格、藥袋不完整或沒有辨識到任何藥時，引導重拍而不是顯示確認按鈕。"""
    return retake_reason(review) is not None


# ---------------------------------------------------------------- 使用者操作

def _reset_after_change(review: dict[str, Any]) -> None:
    review[D_STATUS_KEY] = 'pending'
    review['medication_count_confirmed'] = False
    review['can_schedule_reminders'] = False


def apply_edit(review: dict[str, Any], candidate_id: str, field: str, value: Any) -> dict[str, Any]:
    """使用者修改一個欄位。該筆退回未確認，整份退回待確認。"""
    if field not in EDITABLE_FIELDS:
        raise ReviewError(f'不能修改欄位 {field}')
    if field == 'as_needed':
        if value not in (True, False, None):
            raise ReviewError('as_needed 必須是 true、false 或 null')
    else:
        if value is not None and not isinstance(value, str):
            raise ReviewError(f'{field} 必須是文字')
        value = value.strip() if isinstance(value, str) and value.strip() else None
    new = copy.deepcopy(review)
    med = _find(new, candidate_id)
    med[field] = value
    med['confirmed'] = False
    med['needs_confirmation'] = True
    med.setdefault('d_edited_fields', [])
    if field not in med['d_edited_fields']:
        med['d_edited_fields'].append(field)
    _reset_after_change(new)
    return new


def remove_medication(review: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    """使用者表示「這不是藥」。藥品數量需要重新確認。"""
    new = copy.deepcopy(review)
    med = _find(new, candidate_id)
    new['medications'].remove(med)
    _reset_after_change(new)
    return new


def confirm_medication(review: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    """使用者按下該藥的「確認」。必填欄位有缺時不允許。"""
    new = copy.deepcopy(review)
    med = _find(new, candidate_id)
    missing = missing_required(med)
    if missing:
        labels = '、'.join(FIELD_LABELS[f] for f in missing)
        raise ReviewError(f'{labels}還沒填，不能確認')
    med['confirmed'] = True
    med['needs_confirmation'] = False
    return new


def confirm_count(review: dict[str, Any], user_count: int) -> dict[str, Any]:
    """所有藥逐筆確認後，再問「共 N 種藥，對嗎？」。數字不符時不通過。"""
    meds = review['medications']
    if not meds:
        raise ReviewError('沒有任何藥品，請重新拍攝')
    if not all(m.get('confirmed') for m in meds):
        raise ReviewError('還有藥沒有確認')
    if user_count != len(meds):
        raise ReviewError(f'使用者說有 {user_count} 種藥，但清單上有 {len(meds)} 種，請再核對藥袋')
    new = copy.deepcopy(review)
    new['medication_count_confirmed'] = True
    return new


def finalize(review: dict[str, Any]) -> dict[str, Any]:
    """全部確認後把 d_review_status 改為 confirmed。不打開 can_schedule_reminders。"""
    if not review.get('medication_count_confirmed'):
        raise ReviewError('藥品數量尚未確認')
    if not review['medications'] or not all(m.get('confirmed') for m in review['medications']):
        raise ReviewError('還有藥沒有確認')
    new = copy.deepcopy(review)
    new[D_STATUS_KEY] = 'confirmed'
    return new


def cancel(review: dict[str, Any]) -> dict[str, Any]:
    """使用者選「重拍」或取消。C 組的 status='rejected' 專指影像品質不合格，所以 D 組用 d_review_status。"""
    new = copy.deepcopy(review)
    new[D_STATUS_KEY] = 'cancelled'
    new['medication_count_confirmed'] = False
    new['can_schedule_reminders'] = False
    new['data_transfer_allowed'] = False
    return new


reject = cancel  # 舊名稱，保留相容


def ready_for_reminders(review: dict[str, Any]) -> bool:
    """交給提醒模組前的檢查。是否真的建立提醒，仍由提醒模組看 can_schedule_reminders。"""
    return (review.get(D_STATUS_KEY) == 'confirmed'
            and review.get('medication_count_confirmed') is True
            and bool(review['medications'])
            and all(m.get('confirmed') for m in review['medications']))


def reminder_candidates(review: dict[str, Any]) -> list[dict[str, Any]]:
    """可排固定提醒的藥：已確認且不是需要時服用。"""
    if not ready_for_reminders(review):
        raise ReviewError('資料尚未全部確認，不能交給提醒模組')
    return [copy.deepcopy(m) for m in _sorted_meds(review) if m.get('as_needed') is not True]


# ---------------------------------------------------------------- 送出閘門

def record_consent(review: dict[str, Any], agreed: bool) -> dict[str, Any]:
    """記錄使用者是否同意把藥品欄位（不含個資）送到 LINE 與 LLM。"""
    new = copy.deepcopy(review)
    new[D_CONSENT_KEY] = bool(agreed)
    return new


# 個資檢查函式：收「會顯示給使用者的文字」清單，回傳 (是否有要阻擋的內容, 過濾器自己的狀態字串)
PrivacyChecker = Callable[[list], tuple]


def displayed_texts(review: dict[str, Any]) -> list[str]:
    """會送到 LINE 顯示的所有文字：每種藥的欄位與 review_issues。"""
    texts: list[str] = []
    for med in review['medications']:
        texts.extend(v for v in (med.get(f) for f in MED_FIELDS) if isinstance(v, str))
        texts.extend(v for v in med.get('review_issues', []) if isinstance(v, str))
    return texts


def apply_privacy_check(review: dict[str, Any], checker: PrivacyChecker | None) -> dict[str, Any]:
    """實際執行本機個資檢查，依結果設定 privacy_review（C/D 2026-12-03 約定）。

    - checker 為 None（過濾器無法載入）→ 'required'，不能送出。
    - 會顯示給使用者的文字裡有要阻擋的內容，或過濾器出錯 → 'failed'。
    - 都沒有 → 'passed'。
    C 組 create_local_review_payload() 已先把疑似個資的欄位清成 null；這裡檢查的是清完後
    真正會送到 LINE 的內容。同意按鈕不會改變這個結果。
    過濾器自己的狀態（例如 C 組 filter_ocr 的 candidate_only / needs_review）記在 privacy_filter_status，
    只供除錯參考，不影響 passed / failed。
    """
    new = copy.deepcopy(review)
    if checker is None:
        new['privacy_review'] = 'required'
        return new
    try:
        blocked, filter_status = checker(displayed_texts(new))
    except Exception:  # 過濾器本身出錯 → 視為無法確認
        new['privacy_review'] = 'failed'
        return new
    new['privacy_review'] = 'failed' if blocked else 'passed'
    if filter_status is not None:
        new['privacy_filter_status'] = str(filter_status)
    return new


def allow_transfer_after_consent(review: dict[str, Any]) -> dict[str, Any]:
    """使用者同意，且本機個資檢查已通過 → 打開 data_transfer_allowed（只限送到 LINE 顯示確認畫面）。

    不會改 privacy_review，也不會打開 can_send_to_llm（C 組要求維持 false）
    與 can_schedule_reminders（要等全部確認後由提醒模組判斷）。
    """
    if review.get(D_CONSENT_KEY) is not True:
        raise ReviewError('使用者尚未同意，不能打開送出開關')
    if review.get('privacy_review') != 'passed':
        raise ReviewError('個資檢查尚未通過，不能打開送出開關')
    new = copy.deepcopy(review)
    new['data_transfer_allowed'] = True
    return new


def transmission_allowed(review: dict[str, Any], purpose: str) -> bool:
    """purpose = 'line' 或 'llm'。

    C 組程式註解要求：未經審查與同意，不能把資料送到 LINE 或雲端 LLM。
    這裡要求三件事都成立：privacy_review 已通過、使用者已同意、對應開關為 true。
    privacy_review 由 apply_privacy_check() 依實際檢查結果設定；can_send_to_llm 依 C 組要求維持 false，
    所以正式模式不會呼叫 Gemini，圖卡用模板句。
    """
    if purpose not in ('line', 'llm'):
        raise ReviewError("purpose 必須是 'line' 或 'llm'")
    if review.get('privacy_review') != 'passed' or review.get(D_CONSENT_KEY) is not True:
        return False
    if purpose == 'line':
        return review.get('data_transfer_allowed') is True
    return review.get('can_send_to_llm') is True


def llm_fields(review: dict[str, Any]) -> list[dict[str, Any]]:
    """送 LLM 改寫說明句時，只送這些欄位。沒有許可時丟 ReviewError。"""
    if not transmission_allowed(review, 'llm'):
        raise ReviewError('尚未通過個資審查或使用者未同意，不能送 LLM')
    keep = ('candidate_id', 'name', 'route', 'dose', 'frequency', 'timing', 'duration', 'as_needed')
    return [{k: m.get(k) for k in keep} for m in _sorted_meds(review)]


_NUM = re.compile(r'\d+(?:\.\d+)?|[一二兩三四五六七八九十半]')
# 時機詞 → 句子裡可接受的說法（LLM 常把「飯後」說成「吃完飯」）
_TIMING_WORDS = {
    '飯前': ('飯前', '吃飯前', '餐前'),
    '飯後': ('飯後', '吃完飯', '吃飽', '餐後'),
    '餐前': ('餐前', '飯前', '吃飯前'),
    '餐後': ('餐後', '飯後', '吃完飯', '吃飽'),
    '睡前': ('睡前', '睡覺前'),
    '空腹': ('空腹', '肚子空空'),
    '早': ('早',),
    '午': ('午',),
    '晚': ('晚',),
}


def check_llm_sentence(med: dict[str, Any], sentence: Any) -> str:
    """檢查 LLM 改寫的句子沒有改掉數值。不合格就回傳模板句。

    規則：JSON 裡每個數字與時機詞都要出現在句子裡；句子不能出現 JSON 沒有的數字；
    欄位是 null 時，句子要有「請」字（提醒核對），長度不超過 80 字。
    """
    fallback = template_sentence(med)
    if not isinstance(sentence, str) or not sentence.strip() or len(sentence) > 80:
        return fallback
    sentence = sentence.strip()
    source = ' '.join(str(med.get(f) or '') for f in ('dose', 'frequency', 'timing', 'duration'))
    want_nums = set(_NUM.findall(source))
    got_nums = set(_NUM.findall(sentence))
    if not want_nums <= got_nums:
        return fallback
    if re.findall(r'\d+', sentence) and not set(re.findall(r'\d+', sentence)) <= set(re.findall(r'\d+', source)):
        return fallback
    for word, accepted in _TIMING_WORDS.items():
        if word in source and not any(a in sentence for a in accepted):
            return fallback
    if any(med.get(f) is None for f in ('dose', 'frequency')) and med.get('as_needed') is not True:
        if '請' not in sentence:
            return fallback
    return sentence
