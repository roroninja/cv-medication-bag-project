"""C -> D LOCAL review JSON contract.

Never use this module as cloud-transfer authorization. Only a reviewed,
consented workflow may transmit necessary medication fields to LINE or an LLM.
No raw OCR lines or patient identifiers are copied to the preview.
"""
from __future__ import annotations

from typing import Any
import re

_FIELDS = ('medication_name', 'route', 'dose', 'frequency', 'timing', 'duration', 'total_quantity')
_PII_HINTS = re.compile(
    r'姓名|病歷|身分證|健保卡|出生|生日|年齡|性別|電話|手機|'
    r'地址|住址|患者|病患|病人|看診日期|領藥號|藥師|醫師|'
    r'Patient Name|History No\.?', re.I,
)
_PHONE = re.compile(r'(?:09\d{8}|0[2-8][- ]?\d{6,8})')
_LONG_ID = re.compile(r'(?<!\w)[A-Z][12]\d{8}(?!\w)|(?<!\d)\d{8,}(?!\d)', re.I)
# D adds "每次" itself (d_review.template_sentence, d_reminder.reminder_text) and its
# samples use bare amounts ("1 顆"), so the projection sends "1粒", not "每次1粒".
_DOSE_PREFIX = re.compile(r'^(?:每次|一次|每回)\s*[:：]?\s*(?:服用|使用)?\s*')


def _as_text(group: dict[str, Any], field: str) -> str | None:
    raw = group.get(field)
    value = raw.get('value') if isinstance(raw, dict) else None
    if not isinstance(value, str) or not value.strip():
        return None
    value = value.strip()
    # An additional hard gate for obvious identifiers: do not include a field
    # in the local D preview, and make the review issue visible.
    if len(value) > 85 or _PII_HINTS.search(value) or _PHONE.search(value) or _LONG_ID.search(value):
        return None
    if field == 'dose':
        value = _DOSE_PREFIX.sub('', value) or value
    return value


def create_local_review_payload(grouping_result: dict[str, Any]) -> dict[str, Any]:
    """Project a v2/v3 grouping JSON into an explicit *unconfirmed* UI contract.

    It can be used to develop D's confirmation screen offline. It MUST NOT be
    sent to the LINE platform, a cloud LLM, or a reminder scheduler as-is.
    """
    if not isinstance(grouping_result, dict) or not isinstance(grouping_result.get('medications'), list):
        raise ValueError('grouping_result 必須有 medications 清單')
    medications = []
    for idx, group in enumerate(grouping_result['medications'], start=1):
        if not isinstance(group, dict):
            continue
        extracted = {field: _as_text(group, field) for field in _FIELDS}
        problems = [str(v)[:100] for v in group.get('issues', []) if isinstance(v, str)]
        if any(isinstance(group.get(field), dict) and group[field].get('value') and not extracted[field]
               for field in _FIELDS):
            problems.append('有欄位觸發敏感資料或異常長度檢查，已從預覽中移除')
        mode = group.get('grouping_mode')
        if mode and str(mode).startswith('unstructured'):
            problems.append('候選群組不等於一種藥，需先由使用者確認藥品數量')
        if group.get('as_needed') is True:
            problems.append('需要時用藥，不得建立固定提醒')
        medications.append({
            'candidate_id': f'local-{idx}',
            'row_number': group.get('row_number') if type(group.get('row_number')) is int else None,
            'grouping_mode': mode,
            'name': extracted['medication_name'],
            'route': extracted['route'],
            'dose': extracted['dose'],
            'frequency': extracted['frequency'],
            'timing': extracted['timing'],
            'duration': extracted['duration'],
            'total_quantity': extracted['total_quantity'],
            'as_needed': True if group.get('as_needed') is True else None,
            'needs_confirmation': True,
            'confirmed': False,
            'review_issues': list(dict.fromkeys(problems)),
        })
    return {
        'schema_version': 'c-to-d-local-review-v1',
        'status': 'needs_confirmation',
        'privacy_review': 'required',
        'data_transfer_allowed': False,
        'can_send_to_llm': False,
        'can_schedule_reminders': False,
        'medication_count_confirmed': False,
        'medications': medications,
        'disclaimer': '僅供本機開發 D 組確認畫面，不是已核對處方；不得上傳雲端或排程。',
    }
