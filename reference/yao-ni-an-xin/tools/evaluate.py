"""消融實驗：量化每個處理步驟對辨識準確率的貢獻（報告用）。

資料夾格式（每個樣本一個資料夾）：
    data/samples/<樣本名>/burst_1.jpg, burst_2.jpg, ...   連拍照片（至少 1 張）
    data/samples/<樣本名>/groundtruth.json                  正確答案

groundtruth.json 欄位：
    drug_name       藥名（中文或英文，和藥袋一致）
    times_per_day   每日次數        meal_relation  before/after/with/bedtime
    dose_amount     每次數量        days           天數
    key_text        ["藥袋上幾行關鍵文字", ...]   → 算字元正確率
    pii_strings     ["姓名", "病歷號", ...]       → 算個資外洩率（應為 0）

比較的版本：
    A_原圖       不校正、不去反光、只用第一張
    B_校正       + 透視校正
    C_校正去反光 + 多張對齊去反光（完整流程）

用法：python tools/evaluate.py --data data/samples --out results
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.pipeline import process  # noqa: E402

VARIANTS = {
    "A_原圖": dict(use_warp=False, use_deglare=False, first_only=True),
    "B_校正": dict(use_warp=True, use_deglare=False, first_only=True),
    "C_校正去反光": dict(use_warp=True, use_deglare=True, first_only=False),
}


def substring_edit_distance(pattern: str, text: str) -> int:
    """pattern 與 text 中「最相近的子字串」的編輯距離（Sellers 演算法）。"""
    m = len(pattern)
    prev = [0] * (len(text) + 1)
    for i in range(1, m + 1):
        cur = [i] + [0] * len(text)
        for j in range(1, len(text) + 1):
            cost = 0 if pattern[i - 1] == text[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return min(prev)


def norm(s: str) -> str:
    return "".join(s.split()).upper()


def char_accuracy(keys, text) -> float:
    t = norm(text)
    scores = []
    for k in keys:
        k = norm(k)
        if k:
            scores.append(max(0.0, 1 - substring_edit_distance(k, t) / len(k)))
    return statistics.mean(scores) if scores else float("nan")


def pii_leaks(pii, text) -> int:
    t = norm(text)
    return sum(1 for p in pii if p and substring_edit_distance(norm(p), t) <= max(0, len(norm(p)) // 5))


def field_hits(gt, meds):
    m = meds[0] if meds else {}
    name_ok = bool(m.get("name")) and (
        norm(gt.get("drug_name", "")) in norm(m.get("name_zh", "") + m.get("name", ""))
        or (gt.get("drug_en") and norm(gt["drug_en"]).split()[0] in norm(m.get("name_en", ""))))
    out = {"藥名": name_ok}
    for f, zh in (("times_per_day", "次數"), ("meal_relation", "飯前後"), ("dose_amount", "劑量"), ("days", "天數")):
        if f in gt:
            g, p = gt[f], m.get(f)
            if f == "meal_relation" and g == "bedtime":
                out[zh] = p == "bedtime" or (m.get("slots") or [None])[-1] == "bedtime"
            else:
                out[zh] = p is not None and (float(p) == float(g) if isinstance(g, (int, float)) else p == g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/samples")
    ap.add_argument("--out", default="results")
    ap.add_argument("--llm", action="store_true", help="用 AI 語言模型整理（預設只用規則式，結果較可重現）")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    samples = sorted(p for p in Path(a.data).iterdir() if (p / "groundtruth.json").exists())
    if not samples:
        sys.exit(f"{a.data} 底下找不到含 groundtruth.json 的樣本資料夾")
    rows = []
    for sd in samples:
        gt = json.loads((sd / "groundtruth.json").read_text(encoding="utf-8"))
        imgs = [cv2.imread(str(f)) for f in sorted(sd.glob("burst_*.*"))]
        imgs = [i for i in imgs if i is not None]
        for vname, v in VARIANTS.items():
            use = imgs[:1] if v["first_only"] else imgs
            r = process(use, use_warp=v["use_warp"], use_deglare=v["use_deglare"],
                        use_llm=a.llm, save=False)
            text = "\n".join(r["rows"])
            hits = field_hits(gt, r["medications"])
            row = {"樣本": sd.name, "版本": vname,
                   "字元正確率": round(char_accuracy(gt.get("key_text", []), text), 4),
                   "欄位正確數": sum(hits.values()), "欄位總數": len(hits),
                   "個資外洩數": pii_leaks(gt.get("pii_strings", []), text),
                   "反光比例_處理前": r["glare"]["glare_before"], "反光比例_處理後": r["glare"]["glare_after"],
                   "處理秒數": r["timing"]["total"], **{f"欄位_{k}": int(v) for k, v in hits.items()}}
            rows.append(row)
            print(f"{sd.name:16s} {vname:8s} 字元正確率={row['字元正確率']:.3f} "
                  f"欄位={row['欄位正確數']}/{row['欄位總數']} 個資外洩={row['個資外洩數']} "
                  f"{row['處理秒數']:.1f}s")

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    lines = ["| 版本 | 字元正確率 | 欄位正確率 | 個資外洩（筆） | 平均處理秒數 |", "|---|---|---|---|---|"]
    for vname in VARIANTS:
        vr = [r for r in rows if r["版本"] == vname]
        ca = statistics.mean(r["字元正確率"] for r in vr)
        fa = sum(r["欄位正確數"] for r in vr) / max(1, sum(r["欄位總數"] for r in vr))
        lk = sum(r["個資外洩數"] for r in vr)
        tm = statistics.mean(r["處理秒數"] for r in vr)
        lines.append(f"| {vname} | {ca:.1%} | {fa:.1%} | {lk} | {tm:.2f} |")
    summary = "\n".join(lines)
    (out / "summary.md").write_text(f"樣本數：{len(samples)}\n\n{summary}\n", encoding="utf-8")
    print("\n" + summary + f"\n\n結果已寫入 {out}/results.csv 與 summary.md")


if __name__ == "__main__":
    main()
