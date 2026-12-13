"""本機藥袋 OCR 候選文字分組（不呼叫 LLM、不建立提醒）。

輸入是 src/privacy_filter.py 的 filter_ocr() 輸出 safe_ocr_lines。
即使 privacy_status 似乎通過規則，本模組也永遠不能授權資料上雲端。

from medication_grouper import group_medications
result = group_medications(safe_ocr_lines, privacy_status)

注意：OCR 漏字、勾選框和多藥品對應必須由使用者核對。
"""
from __future__ import annotations

import re
from typing import Any

ROW_NAME = re.compile(r"^\s*(?P<row>[1-9]\d?)\s*(?:[.．、)]\s*)?(?P<name>[A-Za-z\u4e00-\u9fff][^\n]{2,})$")
ROUTE = re.compile(r"口服|外用|吸入|舌下(?:含服)?|滴眼|點眼|鼻噴|直腸(?:給藥)?|注射", re.I)
INSTRUCTION = re.compile(r"^(?:口服|外用|吸入|舌下(?:含服)?|滴眼|點眼|鼻噴|每次|每日|每天|一日|一天|需要時|必要時|睡前|飯前|飯後|早晚)", re.I)
PRN = re.compile(r"需要時|必要時|\bP\.?R\.?N\.?\b|\bas\s+needed\b"
                 # conditional use only with a usage verb right after it ("發燒時...使用1粒");
                 # a warning such as "肌肉疼痛時，務必告知醫師" is NOT as-needed use
                 r"|(?:發燒|發熱|疼痛|頭痛|失眠|咳嗽|不適|氣喘|噁心|嘔吐|便祕|腹瀉)時[^，,。；;]{0,12}?(?:使用|服用|吃|塗抹|點用)", re.I)
FREQUENCY = re.compile(
    r"(?:每日|每天|[一1]\s*天|[一1]\s*日)\s*(?:[一二三四五六七八九十]|\d+)\s*次|每\s*\d+\s*小時|每\s*\d+\s*次"
    # 每日3餐後 / 一天三餐飯前: N meals a day means N times a day
    r"|(?:每日|每天|一天|一日)\s*(?:[一二三四]|[1-4])\s*餐\s*飯?\s*[前後中]?"
    r"|每(?:晚|早|晨)", re.I)
# Fallback wording only: an explicit "每日N次" style frequency on the bag wins.
#   English (three times a day, BID) and time-of-day lists (早、晚使用 = twice a day,
#   早、午、晚 = three times a day) that do not state a count.
FREQUENCY_FALLBACK = re.compile(
    r"\b(?:once|twice|(?:three|four|[1-4])\s+times)\s+(?:a|per|each)\s+day\b"
    r"|\bevery\s+\d+\s+hours?\b|\b(?:QD|BID|TID|QID|Q\d{1,2}H)\b"
    r"|早\s*[、,，及和]?\s*午\s*[、,，及和]?\s*晚(?:\s*[、,，及和]?\s*睡前)?\s*(?:各)?\s*(?:使用|服用|一次|各一次)"
    r"|早\s*[、,，及和]?\s*晚\s*(?:各)?\s*(?:使用|服用|一次|各一次)", re.I)
FREQUENCY_EN = FREQUENCY_FALLBACK  # backwards-compatible name
DOSE = re.compile(r"(?:每次|一次|每回)\s*[:：]?\s*(?:服用|使用)?\s*(?:\d+(?:\.\d+)?|半)\s*(?:錠|顆|粒|包|片|滴|支|毫升|ml|mL|噴|吸|單位|cc)", re.I)
DURATION = re.compile(r"(?:共|給藥天數\s*[:：]?|給藥天份\s*[:：]?|(?:處方|用藥|給藥)?(?:天數|日數)\s*[】\]]?\s*[:：]?)\s*\d{1,3}\s*(?:天|日|天份|日份)"
                      r"|(?<![\d/.])\d{1,3}\s*(?:天份|日份)", re.I)
QUANTITY = re.compile(r"(?:共|(?:發藥量|總量|總數量|數量|藥量)\s*[:：]?)\s*\d+(?:\.\d+)?\s*(?:錠|顆|粒|包|片|瓶|支|袋|盒|罐|條|ml|mL)", re.I)
TIMING = re.compile(r"(?:睡前|飯前|飯後|空腹|早晚|早餐後|午餐後|晚餐後|早上|中午|晚上|三餐後|[一二三四1-4]?餐\s*[前後中]|隨餐)", re.I)
# An OCR line can contain name + route + numeric dose (e.g. row 6 of 015.jpg).
ROUTE_BOUNDARY = re.compile(r"\s+(?=口服\s*[（(]?ORAL|外用\s*[（(]?|口服[（(]|口服\s+\d)", re.I)
# Merely matching a numeric column value is not enough to infer dose units.
UNKNOWN_UNIT = re.compile(r"(?:口服|ORAL|外用)\s*[）)]?\s*(\d+(?:\.\d+)?)\s*$", re.I)


def _evidence(value: str | None = None, ids: list[int] | None = None) -> dict[str, Any]:
    return {"value": value, "source_line_ids": list(ids or [])}


def _new_group(*, row_number: int | None = None, mode: str = "numbered") -> dict[str, Any]:
    return {
        "row_number": row_number,
        "grouping_mode": mode,
        "medication_name": _evidence(),
        "additional_name_candidates": [],
        "route": _evidence(),
        "dose": _evidence(),
        "frequency": _evidence(),
        "timing": _evidence(),
        "duration": _evidence(),
        "total_quantity": _evidence(),
        "as_needed": None,
        "as_needed_line_ids": [],
        "safety_warnings": [],
        "unassigned_source_line_ids": [],
        "issues": [],
        "source_line_ids": [],
    }


def _record(group: dict[str, Any], field: str, value: str, line_id: int) -> None:
    if not value.strip():
        return
    entry = group[field]
    if entry["value"] is None:
        group[field] = _evidence(value.strip(), [line_id])
    elif entry["value"] != value.strip():
        # Multiple distinct candidates may be caused by mixed OCR rows.
        group["issues"].append(f"{field} 有多筆不同候選，需核對")
        group["unassigned_source_line_ids"].append(line_id)


def _name_text(value: str) -> str:
    """Trim row index and a clearly separated route; preserve OCR spelling."""
    match = ROW_NAME.match(value)
    name = match.group("name").strip() if match else value.strip()
    if ROUTE_BOUNDARY.search(name):
        name = ROUTE_BOUNDARY.split(name, 1)[0].strip()
    return name


def _classify_to_group(group: dict[str, Any], line: dict[str, Any]) -> None:
    line_id = line["id"]
    text = line["text"].strip()
    category = line.get("category", "")
    group["source_line_ids"].append(line_id)

    if category == "drug_name":
        name = _name_text(text)
        if group["medication_name"]["value"] is None:
            _record(group, "medication_name", name, line_id)
        elif group["medication_name"]["value"] != name:
            group["additional_name_candidates"].append(_evidence(name, [line_id]))
            if group["grouping_mode"] != "numbered":
                group["issues"].append("無列編號且存在多個藥名；可能是同藥異名或多種藥")

    if category == "safety_warning":
        group["safety_warnings"].append(_evidence(text, [line_id]))

    route = ROUTE.search(text)
    if route and category in {"dosage_instruction", "drug_name"}:
        _record(group, "route", route.group(0), line_id)

    dose = DOSE.search(text)
    if dose and category == "dosage_instruction":
        _record(group, "dose", dose.group(0), line_id)
    elif category in {"dosage_instruction", "drug_name"} and UNKNOWN_UNIT.search(text):
        group["issues"].append("疑似數值劑量沒有單位，禁止自動換算")
        group["unassigned_source_line_ids"].append(line_id)

    frequency = FREQUENCY.search(text)
    if frequency and category == "dosage_instruction":
        _record(group, "frequency", frequency.group(0), line_id)

    timing = TIMING.search(text)
    if timing and category == "dosage_instruction":
        _record(group, "timing", timing.group(0), line_id)

    duration = DURATION.search(text)
    if duration and category in {"duration", "quantity_duration", "dosage_instruction"}:
        _record(group, "duration", duration.group(0), line_id)
    quantity = QUANTITY.search(text)
    if quantity and category in {"quantity", "quantity_duration", "dosage_instruction"}:
        _record(group, "total_quantity", quantity.group(0), line_id)

    if PRN.search(text) and category == "dosage_instruction":
        group["as_needed"] = True
        group["as_needed_line_ids"].append(line_id)

    # Unknown dosage/instruction fragments remain attributed only by row range,
    # not converted into dosage facts.
    if category == "dosage_instruction" and not any([
        route, dose, frequency, timing, PRN.search(text), duration, quantity
    ]):
        group["unassigned_source_line_ids"].append(line_id)


def _check_lines(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(lines, list):
        raise TypeError("safe_ocr_lines 必須是 list")
    seen: set[int] = set()
    cleaned: list[dict[str, Any]] = []
    for i, item in enumerate(lines):
        if not isinstance(item, dict):
            raise TypeError(f"第 {i} 行必須是 dict")
        line_id = item.get("id")
        value = item.get("text")
        if type(line_id) is not int or line_id < 0 or line_id in seen:
            raise ValueError("每個 OCR id 必須為不重複的非負整數")
        if not isinstance(value, str) or not value.strip():
            raise ValueError("候選 OCR 文字必須是非空字串")
        seen.add(line_id)
        cleaned.append({"id": line_id, "text": value.strip(), "category": item.get("category", "")})
    return sorted(cleaned, key=lambda x: x["id"])


def group_medications(
    safe_ocr_lines: list[dict[str, Any]],
    privacy_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Group ONLY local privacy-filtered medication candidates.

    Return is always an unverified review draft. Never schedule medication
    reminders or call a cloud LLM directly from this result.

    Numbered rows: deterministic mapping by OCR reading order.
    Unnumbered rows: one unverified cluster, explicitly not a confirmed drug.
    """
    lines = _check_lines(safe_ocr_lines)
    if privacy_status is not None and not isinstance(privacy_status, dict):
        raise TypeError("privacy_status 必須是 dict")

    starts: list[tuple[int, int]] = []
    for position, line in enumerate(lines):
        if line["category"] != "drug_name":
            continue
        match = ROW_NAME.match(line["text"])
        if match:
            starts.append((position, int(match.group("row"))))

    groups: list[dict[str, Any]] = []
    warnings: list[str] = []
    unassigned: list[int] = []
    missing_rows: list[int] = []

    if starts:
        # Reject repeated row numbers or out-of-order OCR. Do not guess row linkage.
        numbers = [n for _, n in starts]
        if len(numbers) != len(set(numbers)) or numbers != sorted(numbers):
            warnings.append("藥品列號重複或順序混亂，配對結果僅供人工檢查")
        missing_rows = [i for i in range(1, max(numbers) + 1) if i not in numbers]
        if missing_rows:
            warnings.append("藥品列編號不連續，疑似 OCR 漏掉藥名：" + ", ".join(map(str, missing_rows)))
        if starts[0][0] > 0:
            unassigned.extend(line["id"] for line in lines[:starts[0][0]])
            warnings.append("第一個藥品列之前有無法安全配對的文字")
        for seq, (start, row_number) in enumerate(starts):
            end = starts[seq + 1][0] if seq + 1 < len(starts) else len(lines)
            group = _new_group(row_number=row_number)
            for line in lines[start:end]:
                _classify_to_group(group, line)
            groups.append(group)
    elif lines:
        group = _new_group(mode="unstructured_review_cluster")
        for line in lines:
            _classify_to_group(group, line)
        groups.append(group)
        warnings.append("沒有明確的藥品列號，無法確認是否只有一種藥；不可自動配對與排程")
    else:
        warnings.append("沒有可用的候選文字；需要重拍或重新辨識")

    for group in groups:
        if not group["medication_name"]["value"]:
            group["issues"].append("無可辨識藥名")
        if group["dose"]["value"] is None:
            group["issues"].append("缺少有明確單位的每次劑量")
        if group["frequency"]["value"] is None and group["as_needed"] is not True:
            group["issues"].append("缺少明確用藥頻率")
        if group["as_needed"] is True:
            group["issues"].append("需要時用藥（PRN）：不可建立固定時間提醒")
        # Keep stable unique IDs; no raw OCR besides the candidate text.
        group["source_line_ids"] = list(dict.fromkeys(group["source_line_ids"]))
        group["unassigned_source_line_ids"] = list(dict.fromkeys(group["unassigned_source_line_ids"]))
        group["as_needed_line_ids"] = list(dict.fromkeys(group["as_needed_line_ids"]))
        group["issues"] = list(dict.fromkeys(group["issues"]))

    if privacy_status and privacy_status.get("can_send_to_llm") is not False:
        warnings.append("此模組不接受或提供任何雲端傳送授權；仍須獨立隱私審核")

    return {
        "schema_version": "0.1-local-candidate",
        "status": "needs_user_confirmation",
        "can_send_to_llm": False,
        "can_schedule_reminders": False,
        "detected_numbered_rows": [n for _, n in starts],
        "missing_numbered_rows": missing_rows,
        "candidate_group_count": len(groups),
        "medications": groups,
        "unassigned_source_line_ids": list(dict.fromkeys(unassigned)),
        "warnings": list(dict.fromkeys(warnings)),
    }

# --- v2: complete local OCR + cropped re-OCR alignment ---------------------
# The original group_medications() API above is deliberately preserved for
# backwards compatibility with the existing tests/batch_medication_grouping.py.
# This second API uses full LOCAL OCR and coordinates before later privacy review.

from statistics import median as _median

_DRUG_ROW = re.compile(
    r'^\s*(?P<row>[1-9]\d?)\s*(?:[.．、)]\s*)?(?P<name>[^\n]{4,})$', re.I
)
_DRUG_FORM = re.compile(
    r'\b(?:TABLETS?|CAPSULES?|TABS?|CAPS?)\b|錠|膠囊|眼藥水|點眼液|藥水|藥膏|貼片',
    re.I,
)
_ENGLISH_NAME = re.compile(
    r'^(?P<name>.*?\b(?:TABLETS?|CAPSULES?)\b(?:\s*\d+(?:\.\d+)?\s*(?:MG|G|MCG))?)\b',
    re.I,
)
_NUMBER_ONLY = re.compile(r'^\d{1,3}(?:\.\d+)?$')
_OCR_MOJIBAKE = re.compile(r'[\ue000-\uf8ff\ufffd]')


def _v2_rectangle(box: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(box, (list, tuple)) or len(box) < 4:
        return None
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        if any(not (-1e8 < v < 1e8) for v in xs + ys):
            return None
        return min(xs), min(ys), max(xs), max(ys)
    except (ValueError, TypeError, IndexError):
        return None


def _v2_anchor(line: dict[str, Any]) -> tuple[int, str] | None:
    text = line['text'].strip()
    match = _DRUG_ROW.match(text)
    if not match or not _DRUG_FORM.search(match.group('name')):
        return None
    name = match.group('name').strip()
    if _ENGLISH_NAME.match(name):
        name = _ENGLISH_NAME.match(name).group('name').strip()
    elif ROUTE_BOUNDARY.search(name):
        name = ROUTE_BOUNDARY.split(name, 1)[0].strip()
    # Mixed text after the name (e.g. OCR merged name+???(ORAL)) is uncertain;
    # keep only the explicit drug-form substring when available.
    return int(match.group('row')), name


def _v2_norm_lines(items: list[dict[str, Any]], *, origin: str,
                   crop: list[float] | None = None,
                   variant_index: int = 0) -> list[dict[str, Any]]:
    if not isinstance(items, list):
        raise TypeError('OCR results 必須是 list')
    out = []
    for i, source in enumerate(items):
        if not isinstance(source, dict):
            continue
        content = source.get('text')
        if not isinstance(content, str) or not content.strip():
            continue
        b = source.get('box')
        rect = _v2_rectangle(b)
        if rect is None:
            continue  # do not associate unpositioned OCR fragments with a drug
        if crop is not None:
            # recover_medication_rows.py creates 2x crops for all three variants.
            # The crop rectangle is in ORIGINAL (not rectified) coordinates.
            x0, y0 = crop[0], crop[1]
            b = [[x0 + float(pt[0]) / 2.0, y0 + float(pt[1]) / 2.0] for pt in b]
            rect = _v2_rectangle(b)
        try:
            confidence = float(source.get('confidence') or 0)
        except (TypeError, ValueError):
            confidence = 0.0
        out.append({
            'id': i if crop is None else (1_000_000 + variant_index * 10_000 + i),
            'text': content.strip(), 'box': b, 'rect': rect,
            'y_top': rect[1], 'y_mid': (rect[1] + rect[3]) / 2,
            'x_mid': (rect[0] + rect[2]) / 2,
            'confidence': confidence, 'source': origin,
        })
    return out


def _v2_make_candidate(anchor: dict[str, Any], name: str, number: int,
                       *, recovered: bool, confirmation: int) -> dict[str, Any]:
    g = _new_group(row_number=number, mode='numbered_coordinates_v2')
    g['medication_name'] = _evidence(name, [anchor['id']])
    g['source_line_ids'].append(anchor['id'])
    g['name_source'] = anchor['source']
    g['name_confidence'] = round(anchor['confidence'], 4)
    g['recovered_from_crop'] = recovered
    g['recovery_variant_agreement'] = confirmation
    g['unresolved_numeric_columns'] = []
    g['geometry_original_xyxy'] = [round(float(v), 1) for v in anchor['rect']]
    if recovered:
        g['issues'].append('藥名由局部重辨識補回，尚需核對原始影像')
        if confirmation < 2:
            g['issues'].append('藥名僅由一種重辨識版本支持')
    return g


def _v2_feed(group: dict[str, Any], line: dict[str, Any]) -> None:
    text = line['text']
    lid = line['id']
    if lid not in group['source_line_ids']:
        group['source_line_ids'].append(lid)
    if _NUMBER_ONLY.fullmatch(text):
        if not any(d['source_line_ids'] == [lid] for d in group['unresolved_numeric_columns']):
            group['unresolved_numeric_columns'].append({
                'value': text, 'source_line_ids': [lid],
                'x_center_original': round(line['x_mid'], 1),
                'source': line['source'],
            })
        return  # bare 1.00 / 3 / 9.0 cannot be used as dose/frequency/quantity
    if _OCR_MOJIBAKE.search(text):
        return  # don't treat garbled OCR as medication facts
    for field, regex in (
        ('dose', DOSE), ('frequency', FREQUENCY),
        ('timing', TIMING), ('duration', DURATION),
        ('total_quantity', QUANTITY), ('route', ROUTE),
    ):
        match = regex.search(text)
        if match:
            found = match.group(0)
            if field in ('duration', 'total_quantity'):
                # keep the amount, drop a printed label: "【天數】28天" / "發藥量：84粒" -> "28天" / "84粒"
                found = re.sub(r'^[^\d共]*', '', found) or found
            current = group[field]['value']
            if field == 'frequency' and current and FREQUENCY_FALLBACK.fullmatch(current):
                group[field] = _evidence(found.strip(), [lid])  # explicit wording wins
            else:
                _record(group, field, found, lid)
    fallback = FREQUENCY_FALLBACK.search(text)
    if fallback and group['frequency']['value'] is None:
        _record(group, 'frequency', fallback.group(0), lid)
    if re.search(r'\bORAL\b', text, re.I) and group['route']['value'] is None:
        _record(group, 'route', 'ORAL', lid)
    if PRN.search(text):
        group['as_needed'] = True
        group['as_needed_line_ids'].append(lid)
    if UNKNOWN_UNIT.search(text):
        group['issues'].append('用量只有數值、沒有明確單位，保留待確認')
        group['unassigned_source_line_ids'].append(lid)



# --- v3: conservative numbered-table validation and unnumbered fallback ----
# These rules yield LOCAL candidates, not confirmed prescriptions or a privacy
# clearance. Strong negative cases are intentionally left for human review.
_V3_MAX_NUMBERED_ROWS = 12
_V3_LABEL = re.compile(
    r'^\s*(?:學名含量|學名|主?成[份分]名稱?|商品名稱?|英文藥名|中文藥名|中文品名|中文名稱?|英文名稱?|'
    r'藥品名稱(?:/廠牌)?|藥品名|藥名(?:與含量)?|品名|Drug\s*Name|Generic\s*Name)'
    r'(?:\s*[（(][A-Za-z &/]+[)）])?\s*[:：]?\s*(.*)$', re.I,
)
# OCR often splits a label into two boxes: "藥" + "名：xxx".
_V3_SPLIT_LABEL_TAIL = re.compile(r'^\s*名\s*[:：]\s*(.*)$')
_V3_SPLIT_LABEL_HEAD = re.compile(r'^\s*藥(?:品)?\s*$')
# Printed column / field titles are never medication names.
_V3_FIELD_HEADER = re.compile(
    r'^(?:Medication(?:\s+and\s+content)?|Drug\s*name|Generic\s*name|Trade\s*name(?:/Brand)?|'
    r'Brand|Quantity|Total\s+Quantity|Unit|Days?(?:\(s\))?|Duration|Appearance|Indications?|'
    r'Dosage|Administration|Usage(?:\s+and\s+dosage)?|Side\s+effects?|Warnings?|Precautions?|'
    r'Physician|Pharmacist|Storage|Use\s+before|Clinical\s+uses?|Name|Content|'
    r'總量|單位|天數|數量|外觀|用法|用量|用途|含量)$', re.I,
)
# Text after these words in a labelled value is packaging/brand/claim data.
_V3_VALUE_STOP = re.compile(
    r'\s*[-－]?\s*(?:申報|廠牌|成[份分]\s*[:：]|總量|數量|Quantity\b|領藥|Brand\s*[:：]'
    # product code in brackets, or a company name ("新加坡商…", "…股份有限公司")
    r'|[(（]\d{4,}[)）]|新加坡商|美商|德商|英商|日商|瑞士商|法商|荷商|韓商|(?:股份)?有限公司)', re.I)
_V3_LABELLED_OK = re.compile(
    r'[A-Za-z]{3,}|\d+(?:\.\d+)?\s*(?:mg|mcg|μg|g|ml|毫克|公克|毫升|IU)'
    r'|錠|膠囊|劑|眼藥水|點眼液|懸浮液|凝膠|藥膏|乳膏|軟膏|貼片|糖漿|口服液', re.I)
_V3_PRIVATE = re.compile(
    r'姓名|患者|病患|病人|病歷|健保|身分證|出生|生日|年齡|性別|'
    r'地址|住址|電話|手機|調劑|審核藥師|醫師|醫院|藥局|領藥|'
    r'掛號|診間|日期|適應症|副作用|外觀|注意事項|服藥後|'
    r'製造商|許可證|保存方式|用藥諮詢|院址|調劑日期|使用期限', re.I,
)
_V3_CHINESE_DRUG = re.compile(
    r'^(?=.{3,55}$)[\u4e00-\u9fffA-Za-z0-9【】()./\-\s%]+'
    r'(?:錠|膠囊|眼藥水|點眼液|眼用懸浮液|藥膏|口服液|吸入劑|噴劑|噴霧劑|懸液劑|凝膠|乳膏|軟膏|栓劑|貼片|糖漿)'
    r'(?:\s*\d+(?:\.\d+)?\s*(?:毫克|mg|ml|mL))?(?:\s*[（(][^（()）]{1,20}[)）])?$', re.I,
)
_V3_LATIN_DRUG = re.compile(
    r'^(?=.{3,70}$)[A-Za-z][A-Za-z0-9+./\- ]*'
    r'(?:\s\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml|mL)|\s+TABLETS?|\s+CAPSULES?)'
    r'(?:\s*[【(].{1,20}[】)])?$', re.I,
)
_V3_NAME_STOP = re.compile(
    r'^(?:早上|中午|晚上|睡前|飯前|飯後|Morning|Noon|Night|Bedtime|'
    r'After Meal|Before Meal|ORAL|內服|外用)$', re.I,
)


_V3_NOT_NAME = re.compile(r'^(?:共|每|一次|約|總量|發藥量)|^[<\[].*[>\]]$')


def _v3_simple_name(text: str, *, labelled: bool = False) -> str | None:
    """Only clearly medication-shaped strings enter a fallback candidate.

    This cannot identify arbitrary personal names: never approve for transfer.
    """
    text = re.sub(r'\s+', ' ', text).strip(' ：:，,')
    if not text or len(text) > 90 or _V3_PRIVATE.search(text):
        return None
    if _V3_NOT_NAME.search(text) or DOSE.search(text) or QUANTITY.search(text):
        return None
    if _V3_NAME_STOP.fullmatch(text) or _OCR_MOJIBAKE.search(text):
        return None
    # Remove manufacturer / barcode suffixes from a clear English drug name.
    if re.match(r'^[A-Za-z][A-Za-z0-9+./\- ]*\s+\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml)', text, re.I):
        m = re.match(r'^([A-Za-z][A-Za-z0-9+./\- ]*?\s+\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml))\b', text, re.I)
        if m:
            text = m.group(1)
    if _V3_CHINESE_DRUG.fullmatch(text) or _V3_LATIN_DRUG.fullmatch(text):
        return text
    if labelled and re.fullmatch(r'[A-Za-z][A-Za-z0-9./\- ]{2,45}', text):
        return text
    return None


def _v3_clean_value(text: str) -> str:
    """Normalize OCR spacing and cut trailing packaging/brand data from a value."""
    text = re.sub(r'(\d)\.\s+(\d)', r'\1.\2', text)      # "2. 5mcg" -> "2.5mcg"
    text = _V3_VALUE_STOP.split(text, 1)[0]
    text = re.sub(r'^[#*★☆●○•\s]+', '', text)
    text = re.sub(r'^\d(?=[A-Z][a-z]{2,})', '', text)        # "1Telowsin" <- "】Telowsin"
    return re.sub(r'\s+', ' ', text).strip(' ,，;；:：-－#/')


def _v3_unbracket_label(text: str) -> str:
    """'【 藥 名 】Telowsin' / '[藥品名稱] X' -> '藥名：Telowsin' / '藥品名稱：X'."""
    m = re.match(r'^\s*[【\[]\s*((?:[\u4e00-\u9fff]\s*){2,6}?)\s*[】\]]\s*(.*)$', text)
    if not m:
        return text
    return re.sub(r'\s+', '', m.group(1)) + '：' + m.group(2)


def _v3_labelled_name(text: str) -> str | None:
    """A value printed right after a medication-name label.

    The label is strong evidence, so a wider shape is accepted than for free
    text, but field titles, personal-data fields and text without any
    medication-like token (Latin word, strength or dosage form) are rejected.
    """
    text = _v3_clean_value(text)
    if not text or len(text) > 80 or _V3_FIELD_HEADER.fullmatch(text):
        return None
    if _V3_NOT_NAME.search(text) or DOSE.search(text) or QUANTITY.search(text):
        return None
    if _V3_PRIVATE.search(text) or _V3_NAME_STOP.fullmatch(text) or _OCR_MOJIBAKE.search(text):
        return None
    if _V3_LABEL.match(text):
        return None
    return text if _V3_LABELLED_OK.search(text) else None


def _v3_is_reliable_numbered(candidates: dict[int, list[tuple[dict[str, Any], str]]]) -> bool:
    """Avoid '60 tablets' etc. Two aligned, sequential rows beginning at 1
    are the minimum evidence for a true numbered medication table.
    """
    nums = sorted(candidates)
    if len(nums) < 2 or nums[0] != 1 or nums[-1] > _V3_MAX_NUMBERED_ROWS:
        return False
    gaps = [right - left for left, right in zip(nums, nums[1:])]
    if any(g > 2 for g in gaps):
        return False
    if sum(g - 1 for g in gaps) > 1 or (len(nums) == 2 and any(g != 1 for g in gaps)):
        return False
    chosen = []
    for n in nums:
        options = [it for it, _ in candidates[n] if it['source'] == 'original'] or [it for it, _ in candidates[n]]
        chosen.append(max(options, key=lambda it: it['confidence']))
    xs = [it['rect'][0] for it in chosen]
    ys = [it['y_mid'] for it in chosen]
    width = max(it['rect'][2] for it in chosen)
    if max(xs) - min(xs) > max(85.0, width * .065):
        return False
    if any(right <= left + 8 for left, right in zip(ys, ys[1:])):
        return False
    return True


def _v3_unstructured(originals: list[dict[str, Any]], *, had_spurious_rows: bool) -> dict[str, Any]:
    """Create ONE unverified review cluster, never an inferred drug count.

    Preserve evidence of candidate medication names only; do not copy arbitrary
    OCR text (which can contain patient identifiers) to the output.
    """
    warnings = ['無法確認有編號的藥品表格，輸出一組待人工核對的文字候選；不代表只有一種藥']
    if had_spurious_rows:
        warnings.append('已忽略不可信的藥品列號，以免將數量、劑量或其他文字當成列號')
    if not originals:
        return {
            'schema_version': '0.3-local-review-candidate',
            'status': 'needs_user_confirmation',
            'can_send_to_llm': False, 'can_schedule_reminders': False,
            'grouping_strategy': 'no_ocr_evidence',
            'candidate_group_count': 0, 'detected_numbered_rows': [],
            'missing_numbered_rows': [], 'medications': [],
            'warnings': warnings + ['無有效 OCR 區塊，需重拍或人工輸入'],
        }
    group = _new_group(mode='unstructured_review_cluster_v3')
    group.update({
        'name_source': 'original', 'name_confidence': None,
        'recovered_from_crop': False, 'recovery_variant_agreement': 0,
        'unresolved_numeric_columns': [], 'geometry_original_xyxy': None,
    })
    # OCR output can read columns in a non-linear order; use a limited window
    # after explicit name labels, not a blanket next-line assumption.
    name_candidates: list[tuple[str, int, float]] = []

    def label_value(index: int, item: dict[str, Any]) -> str | None:
        """Value text if this item is a medication-name label, else None."""
        label = _V3_LABEL.match(_v3_unbracket_label(item['text']))
        if label:
            return label.group(1)
        tail = _V3_SPLIT_LABEL_TAIL.match(item['text'])
        if tail:
            height = item['rect'][3] - item['rect'][1]
            for other in originals:
                if (other is not item and _V3_SPLIT_LABEL_HEAD.match(other['text'])
                        and abs(other['y_mid'] - item['y_mid']) <= max(12.0, .6 * height)
                        and 0 <= item['rect'][0] - other['rect'][2] <= 3 * height):
                    return tail.group(1)
        return None

    def value_near(index: int, item: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """Value for a label printed alone: same row to the right, else just below."""
        height = max(10.0, item['rect'][3] - item['rect'][1])
        same_row = sorted(
            (o for o in originals if o is not item
             and abs(o['y_mid'] - item['y_mid']) <= max(20.0, .8 * height)
             and o['rect'][0] > item['rect'][2] - 5),
            key=lambda o: o['rect'][0])
        below = sorted(
            (o for o in originals if o is not item
             and 0 < o['y_mid'] - item['y_mid'] <= 95
             and item['rect'][0] - 3 * height <= o['rect'][0] <= item['rect'][2] + 6 * height),
            key=lambda o: o['y_mid'])[:4]
        for other in same_row[:2] + below:
            cleaned = _v3_labelled_name(other['text'])
            if cleaned:
                return cleaned, other
        return None

    for index, item in enumerate(originals):
        value = label_value(index, item)
        if value is not None:
            cleaned = _v3_labelled_name(value) if value.strip() else None
            if cleaned:
                name_candidates.append((cleaned, item['id'], item['confidence']))
                continue
            found = value_near(index, item)
            if found:
                name_candidates.append((found[0], found[1]['id'], found[1]['confidence']))
            continue
        cleaned = _v3_simple_name(_v3_clean_value(item['text']))
        if cleaned and not _V3_FIELD_HEADER.fullmatch(cleaned):
            name_candidates.append((cleaned, item['id'], item['confidence']))
    # Include at most six distinct snippets. In unstructured bags they might
    # represent brand/generic/Chinese names or DIFFERENT medications.
    seen_names: set[str] = set()
    for value, lid, confidence in name_candidates:
        norm = re.sub(r'\s+', '', value).casefold()
        if any(norm.startswith(n) or n.startswith(norm) for n in seen_names):
            continue
        seen_names.add(norm)
        if group['medication_name']['value'] is None:
            group['medication_name'] = _evidence(value, [lid])
            group['name_confidence'] = round(confidence, 4)
        else:
            group['additional_name_candidates'].append(_evidence(value, [lid]))
        if len(seen_names) >= 6:
            break
    def joined_fragments() -> list[dict[str, Any]]:
        """'每次' + '1粒' or '給藥天份：30' + '天' printed as separate OCR boxes.
        Only pairs on one row with a small gap, and only if neither box alone
        yields a field: a fact split by OCR, not two different columns."""
        fields = (DOSE, FREQUENCY, FREQUENCY_FALLBACK, DURATION, QUANTITY)
        out = []
        for a in originals:
            if any(r.search(a['text']) for r in fields) or _V3_PRIVATE.search(a['text']):
                continue
            h = max(10.0, a['rect'][3] - a['rect'][1])
            right = [b for b in originals if b is not a
                     and abs(b['y_mid'] - a['y_mid']) <= .6 * h
                     and 0 <= b['rect'][0] - a['rect'][2] <= 6 * h]
            if not right:
                continue
            b = min(right, key=lambda o: o['rect'][0])
            if any(r.search(b['text']) for r in fields):
                continue
            text = a['text'] + b['text']
            if any(r.search(text) for r in fields):
                out.append({**a, 'text': text})
        return out

    for item in originals + joined_fragments():
        if _V3_PRIVATE.search(item['text']):
            continue
        if (DOSE.search(item['text']) or FREQUENCY.search(item['text']) or
                FREQUENCY_FALLBACK.search(item['text']) or DURATION.search(item['text']) or QUANTITY.search(item['text']) or
                (PRN.search(item['text']) and len(item['text']) < 75) or
                (ROUTE.search(item['text']) and len(item['text']) < 75)):
            _v2_feed(group, item)
    if group['medication_name']['value'] is None:
        group['issues'].append('未找到可信的藥名候選，需手動確認或補輸入')
    if group['additional_name_candidates']:
        group['issues'].append('多個藥名候選可能是同藥異名或多種藥，不可自動配對')
    group['issues'].append('無藥品列號或版面配對證據，所有欄位必須由使用者核對')
    if group['dose']['value'] is None:
        group['issues'].append('缺少可確認的每次劑量')
    if group['frequency']['value'] is None and group['as_needed'] is not True:
        group['issues'].append('缺少可確認的服藥頻率')
    if group['as_needed'] is True:
        group['issues'].append('PRN 需要時用藥，不建立固定提醒')
    group['source_line_ids'] = list(dict.fromkeys(group['source_line_ids']))
    group['issues'] = list(dict.fromkeys(group['issues']))
    warnings.append('本機候選資料尚未經個資審查、醫囑確認，不得上傳 LLM 或建立提醒')
    return {
        'schema_version': '0.3-local-review-candidate',
        'status': 'needs_user_confirmation',
        'can_send_to_llm': False, 'can_schedule_reminders': False,
        'grouping_strategy': 'unstructured_review_cluster',
        'candidate_group_count': 1, 'detected_numbered_rows': [],
        'missing_numbered_rows': [], 'medications': [group],
        'warnings': warnings,
    }

def group_medications_from_full_ocr(
    original_results: list[dict[str, Any]],
    recovered_variants: dict[str, list[dict[str, Any]]] | None = None,
    crop_rect_original_xyxy: list[float] | None = None,
) -> dict[str, Any]:
    """Create LOCAL, unverified medication-row candidates.

    Complete original-image OCR comes FIRST. Cropped upscaled/contrast OCR can
    supply missing numbered rows. Coordinates are mapped into the *original*
    image using the recovery script's 2x resize and original crop rect.

    This is NOT a privacy/clinical verification or dosing recommendation.
    In particular, bare column numbers remain unresolved, and no reminder
    can be scheduled. No LLM calls, networking, or data transmission occur.
    """
    originals = _v2_norm_lines(original_results, origin='original')
    recovery = []
    recovered_variants = recovered_variants or {}
    if recovered_variants:
        if not isinstance(crop_rect_original_xyxy, (list, tuple)) or len(crop_rect_original_xyxy) != 4:
            raise ValueError('合併局部 OCR 時必須提供 crop_rect_original_xyxy（原圖座標）')
        x0, y0, x1, y1 = [float(v) for v in crop_rect_original_xyxy]
        if not (x1 > x0 >= 0 and y1 > y0 >= 0):
            raise ValueError('crop_rect_original_xyxy 無效')
        crop = [x0, y0, x1, y1]
        for vi, variant in enumerate(('upscaled', 'contrast')):
            if variant in recovered_variants:
                recovery += _v2_norm_lines(recovered_variants[variant],
                                           origin=variant, crop=crop,
                                           variant_index=vi)

    # Prioritize complete original OCR; only fill numbered rows that are absent.
    candidates: dict[int, list[tuple[dict[str, Any], str]]] = {}
    for item in originals + recovery:
        parsed = _v2_anchor(item)
        if parsed is not None:
            row, name = parsed
            candidates.setdefault(row, []).append((item, name))

    groups = []
    warnings = []
    # Reject unreliable numeric anchors BEFORE computing missing row numbers.
    # Never report fictitious missing rows 1..59 for a '60 TABLETS' label.
    if not _v3_is_reliable_numbered(candidates):
        return _v3_unstructured(originals, had_spurious_rows=bool(candidates))

    anchor_rows = []
    for number, options in sorted(candidates.items()):
        original_options = [(it, name) for it, name in options if it['source'] == 'original']
        pool = original_options or options
        chosen, name = sorted(pool,
                              key=lambda pair: (pair[0]['confidence'],
                                                pair[0]['source'] == 'upscaled'),
                              reverse=True)[0]
        recovered = not original_options
        confirmations = len({it['source'] for it, candidate_name in options
                             if candidate_name.casefold()[:18] == name.casefold()[:18]})
        group = _v2_make_candidate(chosen, name, number,
                                   recovered=recovered, confirmation=confirmations)
        anchor_rows.append((chosen['y_top'], number, chosen, group))

    anchor_rows.sort(key=lambda x: x[0])
    if [r[1] for r in anchor_rows] != sorted(candidates):
        warnings.append('藥品列號與縱向座標順序不符，分組不可自動採用')
    rows = sorted(candidates)
    missing_rows = [n for n in range(1, max(rows) + 1) if n not in candidates]
    if missing_rows:
        warnings.append('仍缺少藥品列號：' + ','.join(map(str, missing_rows)))

    distances = [anchor_rows[i+1][0]-anchor_rows[i][0]
                 for i in range(len(anchor_rows)-1)
                 if anchor_rows[i+1][0] > anchor_rows[i][0]]
    typical_gap = float(_median(distances)) if distances else 70.0
    for i, (y, number, anchor, g) in enumerate(anchor_rows):
        # Use start-of-row boundaries: descriptions under row N belong to N,
        # even if they fall past the midpoint to row N+1.
        start_y = y - min(12.0, typical_gap * .12)
        end_y = (anchor_rows[i+1][0] - min(12.0, typical_gap * .12)
                 if i+1 < len(anchor_rows) else y + typical_gap * .92)
        if i+1 < len(anchor_rows) and end_y <= start_y:
            g['issues'].append('列間高度異常，無法可靠配對')
            continue
        from_rec = anchor['source'] != 'original'
        # Original-image cells are source of truth for the whole row.
        # Re-OCR cells are used only for rows that original OCR missed.
        row_items = [item for item in originals
                     if start_y <= item['y_mid'] < end_y]
        if from_rec:
            variant_items = [item for item in recovery
                             if item['source'] == anchor['source']
                             and start_y <= item['y_mid'] < end_y]
            row_items += variant_items
        for item in row_items:
            if item['id'] == anchor['id']:
                # Route/PRN may also appear on the row-name line.
                _v2_feed(g, item)
            elif _v2_anchor(item) is None:
                _v2_feed(g, item)
        # If row name itself is a combined name/route string, parse route only.
        _v2_feed(g, anchor)
        if g['dose']['value'] is None:
            g['issues'].append('每次劑量或單位未確定，不得自行推算')
        if g['frequency']['value'] is None and g['as_needed'] is not True:
            g['issues'].append('服藥頻率未確定，需核對表格標題與處方')
        if g['as_needed'] is True:
            g['issues'].append('PRN 需要時用藥：禁止建立固定時間提醒')
        if g['unresolved_numeric_columns']:
            g['issues'].append('存在純數字欄位：不可把 1.00 / 3 / 9.0 擅自解釋成用量、頻率或總量')
        g['source_line_ids'] = list(dict.fromkeys(g['source_line_ids']))
        g['unassigned_source_line_ids'] = list(dict.fromkeys(g['unassigned_source_line_ids']))
        g['issues'] = list(dict.fromkeys(g['issues']))
        groups.append(g)

    if any(g['recovered_from_crop'] for g in groups):
        warnings.append('補回的藥品列必須核對原始影像，OCR 列號存在誤判可能')
    warnings.append('本機候選資料尚未經個資審查、欄位確認；不得上傳 LLM 或自動建立提醒')
    return {
        'schema_version': '0.3-local-review-candidate',
        'status': 'needs_user_confirmation',
        'can_send_to_llm': False,
        'can_schedule_reminders': False,
        'candidate_group_count': len(groups),
        'grouping_strategy': 'numbered_coordinates',
        'detected_numbered_rows': rows,
        'missing_numbered_rows': missing_rows,
        'medications': groups,
        'warnings': warnings,
    }
