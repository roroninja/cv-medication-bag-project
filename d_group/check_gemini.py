"""單獨測試 Gemini 是否能呼叫成功。用法：python check_gemini.py

會讀 .env 的 GEMINI_API_KEY 與 GEMINI_MODEL，用虛構測試資料呼叫一次，
印出 AI 句子和模板句的對照。不需要開 LINE Bot。
"""
import json
import logging
import os
import pathlib

import d_llm
import d_review as d
from bot_app import load_dotenv

logging.basicConfig(level=logging.INFO, format='%(message)s')
ROOT = pathlib.Path(__file__).resolve().parent
load_dotenv()

if not os.environ.get('GEMINI_API_KEY'):
    raise SystemExit('❌ .env 裡沒有 GEMINI_API_KEY')

review = d.load_review(json.loads((ROOT / 'samples' / 'case_a_multi_as_needed.json').read_text(encoding='utf-8')))
print(f'模型：{os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")}，呼叫中…\n')
sentences = d_llm.generate_sentences(review, preview=True)
for med in review['medications']:
    cid = med['candidate_id']
    print(f'【{med["name"]}】')
    print(f'  模板句：{d.template_sentence(med)}')
    print(f'  AI 句子：{sentences.get(cid, "（沒有，會用模板句）")}\n')
print('✅ 呼叫成功' if sentences else '❌ 沒有拿到可用的 AI 句子，請看上面的訊息')
