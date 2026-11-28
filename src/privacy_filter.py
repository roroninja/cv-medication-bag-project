"""Conservative local OCR medication-field candidate filter (v2).

This is NOT a de-identification guarantee. It emits *candidate* medical lines, never
approves cloud transfer; a separate reviewed, consent-aware release gate is needed.

Usage in project:
  Copy this file to src/privacy_filter.py (back up the old version first).
  from privacy_filter import filter_ocr
  safe_ocr_lines, privacy_status = filter_ocr(ocr_lines)

Local-only optional tests:
  python src/privacy_filter.py --input .../ocr_review.json --output .../candidate_v2.json
  python src/privacy_filter.py --evaluate .../privacy_review_labeled.csv

Only the Python standard library is required. No network or LLM calls.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Important: OCR text is UNTRUSTED. Exclusion happens before any allow-list checks.
# A med-looking line mixed with identifier or date is rejected as a whole.
PERSONAL_OR_ADMIN = re.compile(
    r"姓名|患者|病人|病患|病歷|病歷號|身分證|身份證|出生|生日|年齡|性別|"
    r"健保卡|保卡|卡序號|領藥號|取藥號|掛號|門診號|"
    r"就診|看診|下次領藥|調劑日期|處方日期|領藥日期|"
    r"醫師姓名|處方醫師|調劑藥師|覆核藥師|"
    r"電話|手機|聯絡|住址|地址|院址|"
    r"Patient\s*(?:Name|ID)|Medical\s*Record|"
    r"Prescription\s*No\.|Date\s*(?:Dispensed|Prescribed)|"
    r"Sex\s*/\s*Age|Patient\s*Name\s*/\s*Tel",
    re.I,
)

DATE = re.compile(
    r"(?<!\d)(?:20\d{2}|19\d{2}|1\d{2})\s*[./-]\s*"
    r"\d{1,2}\s*[./-]\s*\d{1,2}(?!\d)"
)
ID = re.compile(r"(?<![A-Za-z0-9])[A-Z][12]\d{8}(?!\d)", re.I)
PHONE = re.compile(r"(?<!\d)(?:09\d{2}[- ]?\d{3}[- ]?\d{3}|0[2-8][- ]?\d{6,8})(?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")
LONG_NUMBER = re.compile(r"(?<!\d)\d{8,}(?!\d)")
ADMIN_NAME_START = re.compile(
    r"^(?:科別)?醫師\s*[:：]|^藥師\s*[:：]|^調劑藥師|^覆核藥師|^處方醫師",
    re.I,
)

# These are headings and checkbox captions, not evidence that a dosing time was selected.
HEADING_ONLY = {
    "藥品總量", "用法用量", "藥品名稱", "藥名", "商品名", "學名", "學名含量",
    "注意事項", "藥品外觀", "治療用途", "副作用", "主要副作用", "主要適應症",
    "儲存方式", "保存方式", "給藥天數", "給藥天份", "用藥須知",
    "早上", "中午", "晚上", "睡前", "飯前", "飯後", "三餐",
    "morning", "noon", "night", "bedtime", "before meal", "after meal",
    "早上(morning)", "中午(noon)", "晚上(night)", "睡前(bedtime)",
    "飯前(before meals)", "飯後(after meals)", "口服", "外用",
    "藥品資訊", "藥品名medication", "medication", "tab", "tablet",
    "藥膏·藥水", "藥水：每天", "每天", "每日", "每次服用", "內服藥", "外用藥",
}

NAME_LABEL = re.compile(
    r"^(?:學名含量|學名|商品名|藥品名稱|藥品名|藥名|中文品名|英文品名|"
    r"中文名稱|成份名|成分名|主要成份|主成份名|"
    r"藥品名稱\s*/\s*廠牌|Trade\s*Name|Generic\s*Name)\s*[:：]?\s*(.*)$",
    re.I,
)

# Valid quantity, duration, strength and dosage forms (kept short by design).
UNIT = r"(?:錠|片|粒|顆|包|瓶|盒|滴|支|袋|毫升|ml|mL|tab(?:let)?s?|caps?|tub|bt|bot)"
NUM = r"(?:\d+(?:\.\d+)?|半)"
STRENGTH = re.compile(
    r"^(?:\d+(?:\.\d+)?\s*/\s*)?\d+(?:\.\d+)?\s*"
    r"(?:mg|g|mcg|µg|毫克|微克|ml|mL|%)"
    r"(?:\s*/\s*(?:tab|cap|pack|ml|mL|bt|bot|錠|粒|包))?$",
    re.I,
)
QUANTITY = re.compile(
    rf"^(?:共\s*)?{NUM}\s*{UNIT}\s*(?:\(\d+\))?$",
    re.I,
)
DURATION = re.compile(
    r"^(?:(?:共|給藥天份\s*[:：]?|給藥天數\s*[:：]?)\s*)?"
    r"\d{1,3}\s*(?:天份|日份|天|日)$",
)
QUANTITY_WITH_DURATION = re.compile(
    rf"^(?:每次\s*{NUM}\s*{UNIT}\s*[、,，]\s*)?"
    rf"\d{{1,3}}\s*[日天]份\s*[、,，]\s*共\s*{NUM}\s*{UNIT}$",
    re.I,
)

DRUG_SUFFIX = re.compile(
    r"(?:膜衣錠|發泡錠|糖衣錠|口溶錠|錠|膠囊|軟膠囊|散劑|顆粒|"
    r"點眼液|眼藥水|眼用凝膠|眼用懸浮液|口服液|藥水|栓劑|貼片|"
    r"TABLETS?\b|CAPSULES?\b|\bTAB\b|\bCAP\b|EYE\s*DROP|\bGEL\b)",
    re.I,
)
DRUG_WITH_STRENGTH = re.compile(
    r"(?i)(?:[A-Za-z][A-Za-z0-9.\-]*(?:\s+[A-Za-z][A-Za-z0-9.\-]*){0,4})"
    r"[\s【】()]*\d+(?:\.\d+)?\s*(?:mg|g|mcg|ml|mL|%)"
)
APPEARANCE = re.compile(
    r"藥品外觀|外觀/形狀|白色|黃色|藍色|粉紅色|灰白色|刻痕|一面有|"
    r"字元|扁圓|凸圓|圓形|形狀|外觀：", re.I
)

INSTRUCTION_LABEL = re.compile(
    r"^(?:用法\s*/\s*一次用量|用法用量|用量用法|用法|服用方法|"
    r"其他用藥指示|Administration\s*/\s*Dosage|Dosage|"
    r"每次(?:服用)?|每(?:日|天)|一天|每日|早上|中午|晚上|睡前|"
    r"早晚|三餐|口服|外用|內服藥|使用方法|給藥途徑)\s*[:：、，,]?",
    re.I,
)
INSTRUCTION_EVIDENCE = re.compile(
    r"每次|每日|每天|一天|一日|每\s*\d+\s*(?:小時|時)|"
    r"需要時|必要時|飯前|飯後|睡前|早晚|三餐|早午晚|"
    r"口服|外用|內服藥|滴眼|每眼|雙眼|每12小時|"
    r"一(?:次|天)|\d+\s*次|ORAL|every\s+\w+\s+hours|"
    r"after\s+meals|before\s+meals",
    re.I,
)
EXPLICIT_DOSE = re.compile(rf"^(?:每次|一次|用量)\s*(?:服用|使用)?\s*{NUM}\s*{UNIT}", re.I)
WARNING = re.compile(
    r"避免飲酒|不可磨粉|不可剝半|勿咬碎|不可咀嚼|"
    r"請整粒吞服|勿自行停藥|未經醫師指示勿|"
    r"請按時服藥|勿自行調|嚴重皮膚|若發現有嚴重腹瀉|"
    r"服藥後.{0,12}(?:開車|操作機械)",
    re.I,
)
MAYBE_MED = re.compile(
    r"藥品|藥名|成份|學名|服用|用量|用法|每次|每天|每日|"
    r"口服|外用|睡前|飯前|飯後|錠|粒|膠囊|毫克|mg|"
    r"藥水|滴|警語|禁忌|需要時|不可磨粉",
    re.I,
)


def has_sensitive_marker(value: str) -> bool:
    """Proactively exclude explicit identifier context, dates, numbers and contacts."""
    return bool(
        PERSONAL_OR_ADMIN.search(value)
        or ADMIN_NAME_START.search(value)
        or DATE.search(value)
        or ID.search(value)
        or PHONE.search(value)
        or EMAIL.search(value)
        or LONG_NUMBER.search(value)
    )


def _drug_like_name(value: str) -> bool:
    value = value.strip()
    if not (3 <= len(value) <= 110) or has_sensitive_marker(value):
        return False
    if value.lower() in HEADING_ONLY or APPEARANCE.search(value):
        return False
    if DRUG_SUFFIX.search(value):
        # Reject header-only / numeric sample instructions. Allow drug rows
        # numbered in multi-drug tables (e.g., "1 ABC TABLETS") and names
        # preceded by an OCR strength annotation in brackets.
        return bool(
            re.match(r"^(?:[A-Za-z]{3}|[\u4e00-\u9fff]{2})", value)
            or re.match(r"^\d{1,2}\s+[A-Za-z]{3,}", value)
            or re.match(r"^[（(【][^\n]{0,35}[】）)][^\n]{0,35}[A-Za-z]{4,}", value)
            or re.match(r"^【[^\n]{1,30}】[^\n]{0,25}[A-Za-z]{4,}", value)
        )
    if DRUG_WITH_STRENGTH.search(value):
        return True
    # After an explicit ingredient/name label, allow Latin ingredient names,
    # but only if not a generic instruction/administrative heading.
    if re.fullmatch(r"[A-Za-z][A-Za-z\s./+\-()0-9]{2,64}", value):
        return bool(re.search(r"[A-Za-z]{4}", value))
    return False


def _classification(value: str) -> str | None:
    """Classify positive medication evidence only; unknown text is dropped."""
    text = value.strip()
    if not text or text.lower() in HEADING_ONLY:
        return None
    if APPEARANCE.search(text):
        return None
    if re.match(r"^(?:睡前|早上|中午|晚上|飯前|飯後|早晚|三餐)(?!.*(?:使用|服用|每次|口服|外用|\d+次|滴))", text):
        return None

    if STRENGTH.fullmatch(text):
        return "strength"
    if QUANTITY_WITH_DURATION.fullmatch(text):
        return "quantity_duration"
    if DURATION.fullmatch(text) or re.fullmatch(r"共\s*\d{1,3}\s*[日天]", text):
        return "duration"
    if re.fullmatch(rf"共\s*{NUM}\s*{UNIT}(?:\s*\(\d+\))?", text, re.I):
        return "quantity"
    if re.match(r"^給藥天[份數]\s*[:：]\s*\d{1,3}", text):
        return "duration"
    if EXPLICIT_DOSE.search(text):
        return "dosage_instruction"

    name_match = NAME_LABEL.match(text)
    if name_match:
        remainder = name_match.group(1).strip()
        if remainder and _drug_like_name(remainder):
            return "drug_name"
        if remainder and re.fullmatch(r"[A-Za-z][A-Za-z .()/-]{3,70}", remainder):
            return "drug_name"

    if INSTRUCTION_LABEL.match(text) and INSTRUCTION_EVIDENCE.search(text):
        if len(text) <= 210 and re.search(
            r"\d|適量|半|使用|服用|每次|每眼|口服|外用|ORAL|次|飯後", text, re.I
        ) and text.lower() not in HEADING_ONLY:
            return "dosage_instruction"
    # Full sentences with dosing times, including Chinese free text.
    if len(text) <= 135 and (
        (re.search(r"[早午晚睡前後日天]+.{0,8}使用.{0,8}每次", text) and re.search(r"\d|適量|半", text))
        or re.match(r"^(?:外用|口服)[、，\s].*(?:每眼|雙眼|使用|每日|每次)", text)
        or re.match(r"^(?:需要時|必要時)(?:使用|服用)", text)
        or re.match(r"^每日\s*[一二三四五六七八九十\d]+\s*次", text)
        or re.match(r"^每次適量", text)
        or re.match(r"^用法\s*[:：]", text)
    ):
        return "dosage_instruction"

    if len(text) <= 90 and WARNING.search(text):
        return "safety_warning"

    # Do not include generic appearance, indication, side effects or storage
    # merely because these are health-related.
    if _drug_like_name(text) and len(text) <= 100:
        # Drug-name-like lines need explicit pharmaceutical terminology,
        # not an arbitrary Latin word that might be a person's name.
        if DRUG_SUFFIX.search(text) or DRUG_WITH_STRENGTH.search(text):
            return "drug_name"

    return None


def filter_ocr(ocr_lines: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return candidate medication lines and a fail-closed privacy status.

    IMPORTANT: can_send_to_llm remains False until separate real-world privacy
    validation, user authorization, and a release gate have been implemented.
    """
    if not isinstance(ocr_lines, list):
        raise TypeError("ocr_lines 必須是 list")

    candidate_lines: list[dict[str, Any]] = []
    mixed_ids: list[Any] = []
    review_ids: list[Any] = []
    seen_ids: set[Any] = set()
    for n, line in enumerate(ocr_lines):
        if not isinstance(line, dict):
            raise TypeError(f"OCR 第 {n} 列不是 dict")
        line_id = line.get("id", n)
        if not isinstance(line_id, int) or isinstance(line_id, bool) or line_id in seen_ids:
            raise ValueError("OCR id 必須是不重複的整數")
        seen_ids.add(line_id)
        value = line.get("text")
        if not isinstance(value, str):
            raise TypeError("OCR 文字必須是 str")
        value = value.strip()
        if not value or len(value) > 500:
            continue

        if has_sensitive_marker(value):
            if MAYBE_MED.search(value):
                mixed_ids.append(line_id)
            continue

        category = _classification(value)
        if category:
            candidate_lines.append({"id": line_id, "text": value, "category": category})
        elif MAYBE_MED.search(value) and value.lower() not in HEADING_ONLY:
            review_ids.append(line_id)

    categories = Counter(r["category"] for r in candidate_lines)
    core_fields = bool(categories["drug_name"]) and bool(categories["dosage_instruction"])
    reasons = ["尚未完成人工隱私驗證；不得直接傳送至雲端"]
    if not core_fields:
        reasons.append("藥名或用法用量資訊不足，需重新辨識或檢查版面")
    if mixed_ids:
        reasons.append("疑似個資與用藥資訊混在同一行，已排除")
    if review_ids:
        reasons.append("存在未分類的疑似用藥資訊")

    return candidate_lines, {
        "status": "needs_review" if (not core_fields or mixed_ids or review_ids) else "candidate_only",
        "can_send_to_llm": False,
        "original_line_count": len(ocr_lines),
        "safe_line_count": len(candidate_lines),
        "excluded_line_count": len(ocr_lines) - len(candidate_lines),
        "mixed_sensitive_line_ids": mixed_ids,
        "review_line_ids": review_ids,
        "categories": dict(categories),
        "reasons": reasons,
    }


def _load_lines(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("ocr_lines"), list):
        return raw["ocr_lines"]
    if isinstance(raw, dict) and isinstance(raw.get("results"), list):
        return [{"id": i, **item} for i, item in enumerate(raw["results"])]
    raise ValueError("JSON 必須包含 ocr_lines 或 results")


def _evaluate_csv(path: Path) -> None:
    """Compare against AI-assisted provisional labels. Does not prove privacy."""
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_img: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        by_img[row["image_id"]].append(row)
    counts: Counter[tuple[str, str]] = Counter()
    image_stats: Counter[str] = Counter()
    for image_id, rgroup in by_img.items():
        test_lines = [
            {"id": int(r["line_id"]), "text": r["text"].lstrip("'") if r["text"].startswith("'=") else r["text"]}
            for r in rgroup
        ]
        candidates, status = filter_ocr(test_lines)
        kept = {r["id"] for r in candidates}
        image_stats[status["status"]] += 1
        for r in rgroup:
            label = r.get("gt_label", "").strip().lower()
            if label in {"pii", "med", "other", "unsure"}:
                counts[(label, "keep" if int(r["line_id"]) in kept else "drop")] += 1
    print("僅比較 AI 輔助初標；不是正式人工 GT，不能證明零個資外洩。")
    print("影像數:", len(by_img), "逐筆數:", len(rows))
    print("規則狀態:", dict(image_stats))
    for label in ("pii", "med", "other", "unsure"):
        print(f"{label}: keep={counts[label,'keep']} drop={counts[label,'drop']}")
    print("雲端傳送門檻：未開放（can_send_to_llm=False）")


def main() -> None:
    p = argparse.ArgumentParser(description="本機 OCR 用藥候選過濾 v2；不呼叫 API")
    p.add_argument("--input", type=Path, help="單張 OCR JSON")
    p.add_argument("--output", type=Path, help="輸出的本機候選 JSON")
    p.add_argument("--evaluate", type=Path, help="以本機標註 CSV 試算初步結果")
    args = p.parse_args()
    if args.evaluate:
        _evaluate_csv(args.evaluate)
    elif args.input and args.output:
        lines = _load_lines(args.input)
        candidates, privacy_status = filter_ocr(lines)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({
            "safe_ocr_lines": candidates, "privacy_status": privacy_status
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        print("候選用藥筆數", len(candidates), "狀態", privacy_status["status"])
        print("未呼叫雲端 API。")
    else:
        p.error("指定 --evaluate CSV，或同時指定 --input JSON --output JSON")


if __name__ == "__main__":
    main()
