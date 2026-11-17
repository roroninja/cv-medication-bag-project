"""把（已遮蔽個資的）OCR 文字整理成結構化用藥資訊，並換算提醒時間。

預設用規則式解析（不需網路、不花錢、結果可解釋），
設定 LLM_PROVIDER 後會先請 AI 語言模型整理，再用規則式補漏與檢查。
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta

import config
from .drugdb import get_db

ZH_NUM = {"一": 1, "壹": 1, "二": 2, "兩": 2, "貳": 2, "三": 3, "參": 3, "四": 4, "肆": 4,
          "五": 5, "六": 6, "半": 0.5, "½": 0.5, "1/2": 0.5}
NUM = r"(\d+(?:\.\d+)?|1/2|½|[一二兩三四五六半壹貳參肆])"
UNIT = r"(顆|粒|錠|包|片|膠囊|cc|CC|ml|mL|ML|毫升|格|匙|滴|TAB|Tab|tab|CAP|Cap|cap|#)"

ABBR_FREQ = [  # (regex, 次數, 時段, 間隔小時)
    (r"\bQID\b", 4, None, None), (r"\bTID\b", 3, None, None), (r"\bBID\b", 2, None, None),
    (r"\bQ6H\b", 4, None, 6), (r"\bQ8H\b", 3, None, 8), (r"\bQ12H\b", 2, None, 12),
    (r"\bQ24H\b", 1, None, None), (r"\b(QD|QDAY|DAILY)\b", 1, None, None),
    (r"\bHS\b", 1, ["bedtime"], None), (r"\bQAM\b", 1, ["breakfast"], None),
    (r"\bQPM\b", 1, ["dinner"], None), (r"\bQN\b", 1, ["bedtime"], None),
]
SLOT_ZH = {"breakfast": "早餐", "lunch": "午餐", "dinner": "晚餐", "bedtime": "睡前"}
MEAL_ZH = {"before": "飯前", "after": "飯後", "with": "隨餐", "bedtime": "睡前", "none": ""}


def _num(s):
    if s is None:
        return None
    s = s.strip()
    if s in ZH_NUM:
        return ZH_NUM[s]
    try:
        return float(s)
    except ValueError:
        return None


# ---------------- 欄位擷取 ----------------
def find_frequency(text: str):
    """回傳 (每日次數, 指定時段 or None, 間隔小時 or None, 是否需要時使用)"""
    up = text.upper()
    prn = bool(re.search(r"\bPRN\b|需要時|必要時|不舒服時|疼痛時|發燒時", up))
    m = re.search(r"(每日|一日|每天|一天|1日|1天|每\s*1\s*日)\s*" + NUM + r"\s*次", text)
    if m:
        tpd = int(_num(m.group(2)) or 0) or None
        return tpd, None, None, prn
    m = re.search(r"每\s*(\d+)\s*(小時|hr|HR|H)\s*(一次|1次)?", text)
    if m:
        hrs = int(m.group(1))
        return max(1, 24 // hrs), None, hrs, prn
    for pat, tpd, slots, hrs in ABBR_FREQ:
        if re.search(pat, up):
            return tpd, slots, hrs, prn
    if re.search(r"三餐.{0,4}(及|和|與|、|\+)?\s*睡前", text):
        return 4, ["breakfast", "lunch", "dinner", "bedtime"], None, prn
    if re.search(r"三餐|早午晚", text):
        return 3, None, None, prn
    if re.search(r"早晚|早、晚|早上.{0,3}晚上", text):
        return 2, ["breakfast", "dinner"], None, prn
    if re.search(r"睡前", text):
        return 1, ["bedtime"], None, prn
    if re.search(r"早上|早餐", text):
        return 1, ["breakfast"], None, prn
    if re.search(r"晚上|晚餐", text):
        return 1, ["dinner"], None, prn
    return None, None, None, prn


def find_meal(text: str):
    up = text.upper()
    if re.search(r"飯前|餐前|空腹|\bAC\b", up):
        return "before"
    if re.search(r"飯後|餐後|\bPC\b", up):
        return "after"
    if re.search(r"隨餐|與食物|和食物|吃飯時", text):
        return "with"
    if re.search(r"睡前|\bHS\b", up):
        return "bedtime"
    return None


def find_dose(text: str):
    m = re.search(r"(每次|一次|每回|1次)\s*(服用|吃|使用|口服)?\s*" + NUM + r"\s*" + UNIT, text)
    if not m:
        m = re.search(r"(?:用量|劑量)\s*[:：]?\s*" + NUM + r"\s*" + UNIT, text)
        if m:
            return _num(m.group(1)), _unit(m.group(2))
        return None, None
    return _num(m.group(3)), _unit(m.group(4))


def _unit(u):
    if u is None:
        return None
    return {"TAB": "顆", "CAP": "顆", "#": "顆", "粒": "顆", "錠": "顆", "膠囊": "顆",
            "CC": "毫升", "ML": "毫升"}.get(u.upper(), u)


def find_days(text: str):
    m = re.search(r"(天數|日數|給藥日數|用藥天數)\s*[:：]?\s*(\d+)", text)
    if m:
        return int(m.group(2))
    m = re.search(r"(共|給藥|用藥|服用)?\s*(\d+)\s*(天|日)\s*(份|量)?", text)
    if m and (m.group(1) or m.group(4)):
        return int(m.group(2))
    return None


def find_total(text: str):
    m = re.search(r"(總量|數量|總數|共)\s*[:：]?\s*(\d+(?:\.\d+)?)\s*" + UNIT, text)
    return float(m.group(2)) if m else None


DRUG_HINT = re.compile(r"(\d+(\.\d+)?\s*(MG|mg|Mg|MCG|mcg|毫克|微克|G\b|g\b))|(錠|膠囊|TAB|CAP|Tablets?|Capsules?)",
                       re.I)
LABEL_NAME = re.compile(r"(藥名|品名|藥品名稱|商品名|學名)\s*[:：]?\s*(.+)")
NOT_NAME = re.compile(r"外觀|用途|適應|注意|副作用|警語|保存|藥師|醫師|電話|地址|日期|診所|醫院|藥局")


def find_drug_rows(rows):
    """找出可能是藥名的那幾行，回傳 [(row_index, candidate_text, db_match)]。"""
    db = get_db()
    out = []
    for i, r in enumerate(rows):
        if "■已遮蔽" in r or NOT_NAME.search(r):
            continue
        cand = None
        m = LABEL_NAME.search(r)
        if m:
            cand = m.group(2)
        elif DRUG_HINT.search(r) and re.search(r"[A-Za-z]{4,}|[一-鿿]{2,}錠|膠囊", r):
            cand = r
        if not cand:
            continue
        # 用法說明的句子不算藥名
        if re.search(r"每日|一天|每天|每次|飯前|飯後|天數|日數|總量|數量", cand) and not m:
            continue
        match = db.match(cand) if len(db) else None
        out.append((i, cand.strip(), match))
    # 同一顆藥常常中英文各一行 → 合併比對到同一筆的
    merged = []
    for item in out:
        if merged and item[2] and merged[-1][2] and item[2]["en"] == merged[-1][2]["en"] \
                and item[0] - merged[-1][0] <= 2:
            if item[2]["score"] > merged[-1][2]["score"]:
                merged[-1] = (merged[-1][0], merged[-1][1] + " / " + item[1], item[2])
            continue
        if merged and not item[2] and item[0] - merged[-1][0] == 1 and not merged[-1][2]:
            merged[-1] = (merged[-1][0], merged[-1][1] + " " + item[1], None)
            continue
        merged.append(item)
    return merged


def _clean_name(s: str) -> str:
    s = re.sub(r"^.{0,6}?(藥名|品名|藥品名稱)\s*[:：]?", "", s).strip()
    return s[:60]


def parse_text_rules(rows: list[str]) -> list[dict]:
    """規則式解析。rows：已遮蔽個資、按閱讀順序排列的文字行。"""
    drugs = find_drug_rows(rows)
    if not drugs:
        drugs = [(0, "", None)]
    meds = []
    for k, (start, cand, match) in enumerate(drugs):
        end = drugs[k + 1][0] if k + 1 < len(drugs) else len(rows)
        seg_rows = rows[start:end] if len(drugs) > 1 else rows
        seg = "\n".join(r for r in seg_rows if "■已遮蔽" not in r)
        tpd, slots, hrs, prn = find_frequency(seg)
        meal = find_meal(seg)
        dose, unit = find_dose(seg)
        days = find_days(seg)
        total = find_total(seg)
        if days is None and total and dose and tpd:
            days = int(round(total / (dose * tpd)))
        med = {
            "name": (match["zh"] or match["en"]) if match else _clean_name(cand),
            "name_en": match["en"] if match else "",
            "name_zh": match["zh"] if match else "",
            "ocr_name": _clean_name(cand),
            "db_match": match,
            "dose_amount": dose, "dose_unit": unit or "顆",
            "times_per_day": tpd, "slots": slots, "interval_hours": hrs,
            "meal_relation": meal or ("bedtime" if slots == ["bedtime"] else None),
            "prn": prn, "days": days, "total_qty": total,
        }
        med["missing"] = [f for f in ("name", "dose_amount", "times_per_day", "meal_relation", "days")
                          if not med.get(f)]
        meds.append(med)
    return meds


# ---------------- 提醒時間 ----------------
def default_slots(tpd: int | None, meal_relation: str | None):
    if meal_relation == "bedtime" and (tpd in (None, 1)):
        return ["bedtime"]
    return {1: ["breakfast"], 2: ["breakfast", "dinner"], 3: ["breakfast", "lunch", "dinner"],
            4: ["breakfast", "lunch", "dinner", "bedtime"]}.get(tpd or 0, ["breakfast"])


def _hm_add(hm: str, minutes: int) -> str:
    t = datetime.strptime(hm, "%H:%M") + timedelta(minutes=minutes)
    return t.strftime("%H:%M")


def reminder_times(med: dict, meals: dict | None = None) -> list[dict]:
    """依長輩的用餐時間換算提醒時間。回傳 [{"time": "07:30", "label": "早餐飯前"}]"""
    meals = meals or config.DEFAULT_MEALS
    if med.get("prn"):
        return []
    hrs = med.get("interval_hours")
    if hrs and hrs in (6, 8, 12):
        start = {6: "06:00", 8: "06:00", 12: "08:00"}[hrs]
        return [{"time": _hm_add(start, i * hrs * 60), "label": f"每{hrs}小時"}
                for i in range(24 // hrs)]
    slots = med.get("slots") or default_slots(med.get("times_per_day"), med.get("meal_relation"))
    rel = med.get("meal_relation") or "after"
    out = []
    for s in slots:
        if s == "bedtime":
            out.append({"time": meals["bedtime"], "label": "睡前"})
            continue
        base = meals[s]
        if rel == "before":
            t = _hm_add(base, -config.BEFORE_MEAL_MIN)
        elif rel == "after":
            t = _hm_add(base, config.AFTER_MEAL_MIN)
        else:
            t = base
        out.append({"time": t, "label": SLOT_ZH[s] + MEAL_ZH.get(rel, "")})
    return sorted(out, key=lambda x: x["time"])


def describe(med: dict) -> str:
    """產生給長輩看/聽的一句話。"""
    if med.get("prn"):
        freq = "需要時再吃"
    elif med.get("interval_hours"):
        freq = f"每 {med['interval_hours']} 小時一次"
    elif med.get("times_per_day"):
        freq = f"一天 {med['times_per_day']} 次"
    else:
        freq = "次數未辨識"
    dose = med.get("dose_amount")
    dose_s = ("半" if dose == 0.5 else (f"{dose:g}" if dose else "?")) + (med.get("dose_unit") or "顆")
    meal = MEAL_ZH.get(med.get("meal_relation") or "none", "")
    days = f"，共 {med['days']} 天" if med.get("days") else ""
    return f"{med.get('name') or '（藥名未辨識）'}：{freq}，每次 {dose_s}{('，' + meal) if meal else ''}{days}"
