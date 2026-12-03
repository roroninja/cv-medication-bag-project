"""D 組：用 Gemini 把藥品欄位改寫成長輩聽得懂的一句話。

- 一份審查資料只呼叫一次 API（所有藥一起改寫），回傳 {candidate_id: 句子}。
- 每句都經過 d_review.check_llm_sentence() 檢查，數字或飯前飯後被改掉就換回模板句。
- 沒有 API key、沒有送出許可、逾時或任何錯誤 → 回傳 {}，圖卡自動使用模板句。
- 只送 d_review.llm_fields() 的藥品欄位，不送姓名、照片或 OCR 原文。

設定（.env）：
    GEMINI_API_KEY=...            # Google AI Studio 取得
    GEMINI_MODEL=gemini-3.5-flash-lite # 可在 AI Studio 確認目前可用的模型名稱
"""
from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from typing import Any, Callable

import d_review as d

log = logging.getLogger(__name__)

API_URL = 'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
TIMEOUT_SECONDS = 8

PROMPT = """你是幫長輩看藥袋的小幫手。請把下面每一種藥的資料，各改寫成一句長輩聽得懂的話。

規則：
1. 每句不超過 40 個字，用口語、親切的說法。
2. 資料裡的數字、劑量單位、飯前／飯後／睡前等時間詞，一定要原樣保留，不能改、不能省略。
3. 不可以加入資料裡沒有的資訊（例如副作用、藥效、建議）。
4. 欄位是 null 的，要說「請再看一下藥袋」，不能自己猜。
5. as_needed 為 true 的藥，要說明是需要的時候才吃；這種藥的 frequency、timing、duration 是 null 很正常，不要說「請再看一下藥袋」。
6. 不要用「阿公」「阿嬤」等稱呼開頭（使用者也可能是家屬），直接從藥名說起。

只輸出 JSON 物件，key 是 candidate_id，value 是那一句話。

藥品資料：
{fields}
"""


def _post_json(url: str, payload: dict[str, Any], api_key: str) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), method='POST', headers={
        'Content-Type': 'application/json',
        'x-goog-api-key': api_key,
    })
    with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as resp:
        return json.loads(resp.read().decode('utf-8'))


def call_gemini(fields: list[dict[str, Any]], *, api_key: str, model: str,
                post: Callable[[str, dict[str, Any], str], dict[str, Any]] = _post_json) -> dict[str, str]:
    """呼叫 Gemini，回傳模型產生的 {candidate_id: 句子}（尚未檢查）。"""
    prompt = PROMPT.format(fields=json.dumps(fields, ensure_ascii=False, indent=2))
    payload = {
        'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
        'generationConfig': {'temperature': 0.2, 'responseMimeType': 'application/json'},
    }
    data = post(API_URL.format(model=model), payload, api_key)
    text = data['candidates'][0]['content']['parts'][0]['text']
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError('Gemini 回傳的不是 JSON 物件')
    return {str(k): v for k, v in result.items() if isinstance(v, str)}


def generate_sentences(review: dict[str, Any], *, preview: bool = False,
                       api_key: str | None = None, model: str | None = None,
                       post: Callable[[str, dict[str, Any], str], dict[str, Any]] = _post_json) -> dict[str, str]:
    """回傳通過檢查的 {candidate_id: 句子}。任何問題都回傳 {} 或略過該藥，不丟例外。

    preview=True 只限虛構測試資料（試玩模式），會略過個資審查與同意的檢查。
    """
    api_key = api_key if api_key is not None else os.environ.get('GEMINI_API_KEY', '')
    model = model or os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash-lite')
    if not api_key:
        log.info('沒有設定 GEMINI_API_KEY，使用模板句')
        return {}
    if not review.get('medications'):
        return {}
    if preview:
        keep = ('candidate_id', 'name', 'route', 'dose', 'frequency', 'timing', 'duration', 'as_needed')
        fields = [{k: m.get(k) for k in keep} for m in review['medications']]
    else:
        try:
            fields = d.llm_fields(review)  # 未通過審查或未同意會丟 ReviewError
        except d.ReviewError:
            return {}
    try:
        raw = call_gemini(fields, api_key=api_key, model=model, post=post)
    except urllib.error.HTTPError as exc:  # 印出 Google 回的原因（key 錯、模型名稱錯、額度用完）
        detail = exc.read().decode('utf-8', 'replace')[:300]
        log.warning('Gemini 呼叫失敗（HTTP %s），改用模板句：%s', exc.code, detail)
        return {}
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        log.warning('Gemini 呼叫失敗，改用模板句：%s', exc)
        return {}
    checked: dict[str, str] = {}
    for med in review['medications']:
        cid = med['candidate_id']
        sentence = raw.get(cid)
        if sentence is None:
            continue
        ok = d.check_llm_sentence(med, sentence)
        if ok == sentence.strip():
            checked[cid] = ok
        else:
            log.info('Gemini 句子未通過檢查（%s），改用模板句：%s', cid, sentence)
    log.info('Gemini 呼叫成功：%d 種藥中有 %d 句採用 AI 說明', len(review['medications']), len(checked))
    return checked
