"""（選用）AI 語言模型整理用藥資訊。

只會送出「已遮蔽個資、再經 scrub_text 二次過濾」的文字，絕不送影像。
LLM 失敗或沒設定時回傳 None，系統自動改用規則式解析。
"""
from __future__ import annotations

import json
import re

import requests

import config
from .privacy import scrub_text

PROMPT = """你是藥師助理。以下是台灣藥袋經 OCR 辨識（個資已遮蔽）的文字，可能有錯字。
請整理出藥袋中的每一種藥，只輸出 JSON，不要任何說明文字。格式：
{"medications":[{"name":"藥名(盡量用藥袋上的中文或英文商品名)","dose_amount":每次數量(數字),
"dose_unit":"顆/包/毫升…","times_per_day":每日次數(整數或null),
"slots":["breakfast","lunch","dinner","bedtime"]中適用者或null,
"meal_relation":"before|after|with|bedtime|null","interval_hours":間隔小時或null,
"prn":是否需要時才吃(true/false),"days":天數或null,"total_qty":總量或null}]}
看不出來的欄位填 null，不要猜。

OCR 文字：
"""


def _extract_json(s: str):
    m = re.search(r"\{.*\}", s, re.S)
    return json.loads(m.group(0)) if m else None


def parse_with_llm(rows: list[str]):
    if config.LLM_PROVIDER == "none" or not config.LLM_API_KEY or not config.LLM_MODEL:
        return None
    text = scrub_text("\n".join(r for r in rows if "■已遮蔽" not in r))
    prompt = PROMPT + text
    try:
        if config.LLM_PROVIDER == "gemini":
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
                   f"{config.LLM_MODEL}:generateContent")
            r = requests.post(url, params={"key": config.LLM_API_KEY}, timeout=30, json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}})
            r.raise_for_status()
            out = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        else:  # openai 相容 API
            r = requests.post(f"{config.LLM_BASE_URL}/chat/completions", timeout=30,
                              headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
                              json={"model": config.LLM_MODEL, "temperature": 0,
                                    "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            out = r.json()["choices"][0]["message"]["content"]
        data = _extract_json(out)
        return data.get("medications") if data else None
    except Exception as e:  # noqa: BLE001
        print("[LLM] 失敗，改用規則式：", e)
        return None
