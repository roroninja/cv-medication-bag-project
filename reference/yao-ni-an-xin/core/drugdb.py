"""藥名校正：與健保署公開藥品清單比對，修正 OCR 錯字。

把健保署「健保用藥品項」CSV 放到 data/ 並設定 DRUG_LIST_CSV 即可；
程式會自動找欄位名稱含「英文」「中文」的欄位，編碼自動判斷（UTF-8 / Big5）。
專案附的 data/drugs_sample.csv 只是示範用的小清單。
"""
from __future__ import annotations

import csv
import re
from difflib import SequenceMatcher

import config

try:
    from rapidfuzz import fuzz, process
except ImportError:  # 沒裝 rapidfuzz 就用標準庫 difflib（較慢）
    fuzz = process = None

FORM_WORDS = r"(FILM[- ]?COATED|ENTERIC|SUGAR[- ]?COATED|EXTENDED[- ]?RELEASE|SUSTAINED[- ]?RELEASE|" \
             r"MICROENCAPSULE|TABLETS?|CAPSULES?|INJECTION|SYRUP|ORAL|SOLUTION|F\.?C\.?|S\.?R\.?|E\.?C\.?)"


def norm_en(s: str) -> str:
    s = s.upper()
    s = re.sub(r"[\"'“”()（）\[\]]", " ", s)
    s = re.sub(FORM_WORDS, " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def norm_zh(s: str) -> str:
    s = re.sub(r"[\s\"“”()（）]", "", s)
    s = re.sub(r"(膜衣錠|腸溶|微粒|膠囊|持續性藥效|緩釋|錠|口服液|糖漿)", "", s)
    return s


class DrugDB:
    def __init__(self, path=None):
        self.rows = []
        self.path = path or config.DRUG_LIST_CSV
        self._load()
        self.en_keys = [norm_en(r["en"]) for r in self.rows]
        self.zh_keys = [norm_zh(r["zh"]) for r in self.rows]

    def _load(self):
        raw = None
        for enc in ("utf-8-sig", "cp950", "big5"):
            try:
                raw = open(self.path, encoding=enc).read()
                break
            except (UnicodeDecodeError, FileNotFoundError):
                continue
        if raw is None:
            return
        reader = csv.reader(raw.splitlines())
        header = next(reader, [])
        en_i = next((i for i, h in enumerate(header) if "英文" in h), None)
        zh_i = next((i for i, h in enumerate(header) if "中文" in h), None)
        ing_i = next((i for i, h in enumerate(header) if "成分" in h), None)
        seen = set()
        for row in reader:
            if not row:
                continue
            en = row[en_i].strip() if en_i is not None and en_i < len(row) else ""
            zh = row[zh_i].strip() if zh_i is not None and zh_i < len(row) else ""
            if not (en or zh) or (en, zh) in seen:
                continue
            seen.add((en, zh))
            self.rows.append({"en": en, "zh": zh,
                              "ingredient": row[ing_i].strip() if ing_i is not None and ing_i < len(row) else ""})

    def __len__(self):
        return len(self.rows)

    def _best(self, query, keys):
        if not query or not keys:
            return None, 0.0
        if process is not None:
            hit = process.extractOne(query, keys, scorer=fuzz.WRatio)
            return (hit[2], hit[1] / 100.0) if hit else (None, 0.0)
        best_i, best_s = None, 0.0
        for i, k in enumerate(keys):
            if not k:
                continue
            # 支援「OCR 只認出部分藥名」：取 query 與 key 前綴/包含關係中較好的分數
            s = SequenceMatcher(None, query, k).ratio()
            if k.startswith(query) or query in k:
                s = max(s, 0.6 + 0.4 * len(query) / max(len(k), 1))
            if s > best_s:
                best_i, best_s = i, s
        return best_i, best_s

    def match(self, text: str, threshold: float = 0.72):
        """輸入 OCR 出來的藥名（中/英皆可），回傳最接近的藥品與分數；低於門檻回傳 None。"""
        en_q = norm_en(text)
        zh_q = norm_zh("".join(re.findall(r"[一-鿿\d/]+", text)))
        cands = []
        if re.search(r"[A-Za-z]{3,}", text):
            i, s = self._best(en_q, self.en_keys)
            if i is not None:
                cands.append((s, i, "en"))
        if re.search(r"[一-鿿]{2,}", text):
            i, s = self._best(zh_q, self.zh_keys)
            if i is not None:
                cands.append((s, i, "zh"))
        if not cands:
            return None
        s, i, by = max(cands)
        if s < threshold:
            return None
        r = self.rows[i]
        return {"en": r["en"], "zh": r["zh"], "ingredient": r["ingredient"],
                "score": round(s, 3), "matched_by": by}


_db = None


def get_db() -> DrugDB:
    global _db
    if _db is None:
        _db = DrugDB()
    return _db
