"""OCR vs. E's GT v2 benchmark (four local engines).

Place this file at <project>/tests/score_ocr_local.py and run it in VS Code.

Requires:
  <project>/reference/ocr-benchmark/gt.json
  <project>/reference/ocr-benchmark/gt_format.py
  <project>/tests/test_images/ocr_results/<model>_<filename>.json

Install once in the Python environment used to run this scorer:
  python -m pip install opencc-python-reimplemented

Scores E's seven CORE printed-field strings exactly as in score.py, separately
for raw OCR and OpenCC s2t OCR. It does NOT score ticked, meaning, or page CER.
"""

import argparse
import csv
import json
import math
import re
import statistics as stats
import sys
import unicodedata
from pathlib import Path

MODELS = ("paddleocr", "rapidocr", "easyocr", "tesseract")
PUNCT = re.compile(r"[\s,，、。:：;；/\\()（）\[\]【】「」<>\"'`~_|★※#*]+")


def get_root():
    """Assumes this script is in <project>/tests."""
    return Path(__file__).resolve().parent.parent


def as_float(value):
    try:
        f = float(value)
        return f if math.isfinite(f) and f >= 0 else None
    except (TypeError, ValueError):
        return None


def norm(text, converter=None):
    # Matches E's score.py: NFKC, optional OpenCC s2t, punctuation, upper-case.
    text = unicodedata.normalize("NFKC", str(text))
    if converter is not None:
        text = converter.convert(text)
    return PUNCT.sub("", text).upper()


def xyxy(box, model):
    if box is None:
        return None
    if not isinstance(box, (list, tuple)) or not box:
        return None
    try:
        if model == "tesseract" and len(box) == 4 and not isinstance(box[0], (list, tuple)):
            x, y, w, h = [float(z) for z in box]
            if w < 0 or h < 0:
                return None
            return [x, y, x + w, y + h]
        if len(box) == 4 and not isinstance(box[0], (list, tuple)):
            # Support already converted [xmin,ymin,xmax,ymax] when applicable.
            x1, y1, x2, y2 = [float(z) for z in box]
            return [x1, y1, x2, y2] if x2 >= x1 and y2 >= y1 else None
        points = [[float(p[0]), float(p[1])] for p in box]
        return [min(p[0] for p in points), min(p[1] for p in points),
                max(p[0] for p in points), max(p[1] for p in points)]
    except (ValueError, TypeError, IndexError):
        return None


def e_rows(items):
    """E's score.py rows() order reconstruction, with no-box fallback."""
    if not items:
        return []
    if any(i["b"] is None for i in items):
        return [i["t"] for i in items]  # original output order; not E-equivalent
    its = sorted(items, key=lambda i: (i["b"][1] + i["b"][3]) / 2)
    grouped, cur = [], []
    for it in its:
        if cur:
            l, c = cur[-1]["b"], it["b"]
            if min(l[3], c[3]) - max(l[1], c[1]) < 0.5 * min(l[3] - l[1], c[3] - c[1]):
                grouped.append(cur)
                cur = []
        cur.append(it)
    if cur:
        grouped.append(cur)
    return [" ".join(i["t"] for i in sorted(row, key=lambda i: i["b"][0]))
            for row in grouped]


def load_ocr(input_dir, model, image_filename):
    """Both batch_ocr.py's new and test_ocr_model.py's earlier naming."""
    image = Path(image_filename)
    candidates = [
        input_dir / f"{model}_{image.name}.json",  # batch_ocr.py
        input_dir / f"{model}_{image.stem}.json",  # earlier test_ocr_model.py
    ]
    existing = [p for p in candidates if p.is_file()]
    if not existing:
        return None, "missing", None
    path = existing[0]  # new batch file wins over an old one-off test
    is_legacy = path == candidates[1]
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("model") != model:
            return None, f"model mismatch in {path.name}", path
        recorded = data.get("image_id", "")
        if recorded not in (image.name, image.stem):
            return None, f"image_id mismatch in {path.name}: {recorded}", path
        if not isinstance(data.get("results"), list):
            return None, f"missing results list in {path.name}", path
        items = []
        for r in data["results"]:
            if not isinstance(r, dict):
                return None, f"invalid result item in {path.name}", path
            t = str(r.get("text", ""))
            if not t.strip():
                continue
            items.append({"t": t, "b": xyxy(r.get("box"), model)})
        return {"items": items, "sec": as_float(data.get("ocr_seconds")),
                "load_sec": as_float(data.get("model_load_seconds")),
                "has_boxes": all(i["b"] is not None for i in items)}, ("legacy" if is_legacy else "ok"), path
    except (OSError, UnicodeError, json.JSONDecodeError) as e:
        return None, f"invalid JSON: {type(e).__name__}", path


def percent(numerator, denominator):
    return round(100 * numerator / denominator, 2) if denominator else None


def fmt(value, digits=2):
    return f"{value:.{digits}f}" if value is not None else "N/A"


def write_csv(path, rows, columns):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="Compare local OCR JSON with E's GT v2")
    root = get_root()
    ap.add_argument("--gt", type=Path, default=root / "reference" / "ocr-benchmark" / "gt.json")
    ap.add_argument("--input", type=Path, default=root / "tests" / "test_images" / "ocr_results")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    out_dir = args.output if args.output is not None else args.input / "gt_report"

    if not args.gt.is_file():
        ap.error(f"找不到 GT：{args.gt}。請先將 E 的 gt.json 和 gt_format.py 放入 reference/ocr-benchmark/")
    if not args.input.is_dir():
        ap.error(f"找不到 OCR JSON 資料夾：{args.input}。請先執行 batch_ocr.py")
    benchmark_dir = args.gt.resolve().parent
    sys.path.insert(0, str(benchmark_dir))
    try:
        from gt_format import CORE, EXTRA, load_flat
    except ImportError as e:
        ap.error(f"無法載入 E 的 gt_format.py：{e}")
    try:
        from opencc import OpenCC
    except ImportError:
        ap.error("缺少 OpenCC。請在執行本程式的 Python 環境安裝：python -m pip install opencc-python-reimplemented")
    converter = OpenCC("s2t")

    gt_by_stem = load_flat(args.gt)
    valid = [(img, flat) for _, (img, flat) in gt_by_stem.items() if not flat.get("dup_of")]
    all_images = [(img, flat) for _, (img, flat) in gt_by_stem.items()]
    total_expected_fields = sum(len(g.get(f, [])) for _, g in valid for f in CORE)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"GT: {len(all_images)} 張（含重複）；正式評分：{len(valid)} 張；核心欄位字串：{total_expected_fields}")

    summary_rows, image_rows, field_rows, timing_rows = [], [], [], []
    for model in MODELS:
        reads = {img: load_ocr(args.input, model, img) for img, _ in all_images}
        core_raw, core_s2t = 0, 0
        sample_raw, sample_s2t, sample_total = 0, 0, 0
        field_counts = {f: [0, 0, 0] for f in CORE + EXTRA} # raw,s2t,n
        all_valid_times, all_times = [], []
        successes, missing, failures, no_box_count, legacy_count = 0, 0, 0, 0, 0
        load_candidates = []
        for filename, gt in all_images:
            record, status, source = reads[filename]
            is_duplicate = bool(gt.get("dup_of"))
            sec = record["sec"] if record else None
            if sec is not None:
                all_times.append(sec)
                if not is_duplicate:
                    all_valid_times.append(sec)
            if record and record["load_sec"] is not None:
                load_candidates.append(record["load_sec"])
            timing_rows.append({
                "model": model, "image_id": filename, "scored": int(not is_duplicate),
                "status": status, "ocr_seconds": sec, "model_load_seconds": record["load_sec"] if record else None,
                "source": source.name if source else "",
            })
            if is_duplicate:
                continue
            if record is None:
                missing += status == "missing"
                failures += status != "missing"
            else:
                successes += 1
                legacy_count += (status == "legacy")
                if not record["has_boxes"]:
                    no_box_count += 1
            items = record["items"] if record else []
            reading_rows = e_rows(items)
            hay_raw = norm("".join(reading_rows))
            hay_s2t = norm("".join(reading_rows), converter)
            lines_raw = [norm(i["t"]) for i in items]
            lines_s2t = [norm(i["t"], converter) for i in items]
            img_raw, img_s2t, img_total = 0, 0, 0
            for field in CORE + EXTRA:
                for needle in gt.get(field, []):
                    n = norm(needle, converter) # E normalizes GT even in raw mode
                    ok_raw = bool(n) and (n in hay_raw or any(n in s for s in lines_raw))
                    ok_s2t = bool(n) and (n in hay_s2t or any(n in s for s in lines_s2t))
                    field_counts[field][0] += ok_raw
                    field_counts[field][1] += ok_s2t
                    field_counts[field][2] += 1
                    field_rows.append({
                        "model": model, "image_id": filename, "field": field,
                        "gt_text": needle, "raw_hit": int(ok_raw), "s2t_hit": int(ok_s2t),
                        "status": status,
                    })
                    if field in CORE:
                        img_total += 1
                        img_raw += ok_raw
                        img_s2t += ok_s2t
            core_raw += img_raw
            core_s2t += img_s2t
            if record is not None:
                sample_raw += img_raw
                sample_s2t += img_s2t
                sample_total += img_total
            image_rows.append({
                "model": model, "image_id": filename, "status": status,
                "n_core": img_total, "raw_hits": img_raw, "s2t_hits": img_s2t,
                "raw_hit_pct": percent(img_raw, img_total),
                "s2t_hit_pct": percent(img_s2t, img_total),
                "ocr_seconds": sec, "has_boxes": int(record["has_boxes"]) if record else 0,
            })
        ordered = sorted(all_valid_times)
        p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else None
        complete = (successes == len(valid) and legacy_count == 0)
        row = {
            "model": model,
            "complete": int(complete),
            "n_gt_images": len(valid), "n_gt_core_fields": total_expected_fields,
            "images_success": successes, "images_missing": missing, "images_failed": failures,
            "images_missing_boxes": no_box_count, "images_legacy_files": legacy_count,
            "core_raw_hits": core_raw, "core_s2t_hits": core_s2t,
            "core_raw_pct": percent(core_raw, total_expected_fields) if complete else None,
            "core_s2t_pct": percent(core_s2t, total_expected_fields) if complete else None,
            "trial_raw_pct": percent(sample_raw, sample_total),
            "trial_s2t_pct": percent(sample_s2t, sample_total),
            "trial_core_count": sample_total,
            "timed_images_26": len(all_valid_times),
            "mean_seconds_26": round(stats.mean(all_valid_times), 4) if all_valid_times else None,
            "median_seconds_26": round(stats.median(all_valid_times), 4) if all_valid_times else None,
            "std_seconds_26": round(stats.stdev(all_valid_times), 4) if len(all_valid_times) > 1 else None,
            "p95_seconds_26": round(p95, 4) if p95 is not None else None,
            "timed_images_all27": len(all_times),
            "mean_seconds_all27": round(stats.mean(all_times), 4) if all_times else None,
            "model_load_seconds": round(load_candidates[0], 4) if load_candidates else None,
        }
        for field in CORE + EXTRA:
            a, b, count = field_counts[field]
            row[f"{field}_raw_pct"] = percent(a, count) if complete else None
            row[f"{field}_s2t_pct"] = percent(b, count) if complete else None
        summary_rows.append(row)
        if complete:
            print(f"{model:11s} 已完成 {successes}/{len(valid)} | "
                  f"原文 {fmt(row['core_raw_pct'])}% | 簡轉繁 {fmt(row['core_s2t_pct'])}% | "
                  f"平均 {fmt(row['mean_seconds_26'], 3)} 秒")
        else:
            print(f"{model:11s} 僅試跑 {successes}/{len(valid)} | "
                  f"已完成圖片的原文 {fmt(row['trial_raw_pct'])}%、簡轉繁 {fmt(row['trial_s2t_pct'])}% "
                  f"（非正式總成績）")
        if no_box_count:
            print(f"  注意：{no_box_count} 張結果缺少座標，使用原始模型輸出順序，與 E 的座標排序不完全一致")
        if legacy_count:
            print(f"  注意：{legacy_count} 張使用舊版單張測試 JSON；正式測試請重新跑 batch_ocr.py")
    write_csv(out_dir / "summary.csv", summary_rows, list(summary_rows[0]))
    write_csv(out_dir / "per_image.csv", image_rows, list(image_rows[0]))
    write_csv(out_dir / "per_field.csv", field_rows, list(field_rows[0]))
    write_csv(out_dir / "timings.csv", timing_rows, list(timing_rows[0]))

    lines = [
        "# OCR 與人工 Ground Truth 比較報告",
        "",
        f"資料：E 的 gt.json v2；共 {len(all_images)} 張（包含重複影像），正式計分 {len(valid)} 張；核心 GT 字串 {total_expected_fields} 筆。",
        "",
        "評分沿用 E 的 score.py：以 `gt_format.py` 展平 GT，七個 printed 核心欄位，NFKC + 去除指定空白/標點 + 大寫；S2T 使用 OpenCC。對同一張照片的辨識文字進行座標排序、串接後，用完整字串是否存在計算讀出率。這不是 CER，也不是語意正確率。",
        "",
        "| 模型 | 完成/26 | 原文讀出率 | 簡轉繁讀出率 | 平均 OCR 秒/張 | 中位數秒/張 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['model']} | {r['images_success']}/{r['n_gt_images']} | "
            f"{fmt(r['core_raw_pct']) + '%' if r['core_raw_pct'] is not None else '未完成'} | "
            f"{fmt(r['core_s2t_pct']) + '%' if r['core_s2t_pct'] is not None else '未完成'} | "
            f"{fmt(r['mean_seconds_26'], 3)} | {fmt(r['median_seconds_26'], 3)} |"
        )
    lines += [
        "",
        "## 評估注意事項",
        "",
        "- 只有跑齊全部 26 張非重複照片且全部使用 batch_ocr.py 的新版 JSON，才顯示正式整體讀出率。否則 summary.csv 的核心總分留空，可先看 per_image.csv 的試跑分數。",
        "- 平均耗時只使用成功輸出且具有 `ocr_seconds` 的非重複照片；缺失數值不當成 0。若完成數不同，速度不能直接做公平排名。",
        "- `model_load_seconds` 和預熱不包含在 `ocr_seconds`。平均時間是在每個模型的執行環境、圖片條件一致時才有比較意義。",
        "- E 的 GT 只包含與用藥有關的 `printed` 文字，不包含整張藥袋逐字稿；因此本報告不能宣稱整頁 OCR CER。",
        "- 此分數檢查文字是否出現在整張藥袋，不會驗證該文字是否對應正確藥品或正確欄位位置；多藥品照片更需人工核對。",
        "- `ticked`（勾選格）和 `meaning`（語意）不在本次評分範圍，不能僅憑文字讀出率自動設定服藥提醒。",
        "- 這些檔案應保留本機，請勿上傳包含未經確認個資的 OCR 原始結果。",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n已輸出到：{out_dir}")
    print("- summary.csv  四模型總表")
    print("- per_image.csv  逐張評分")
    print("- per_field.csv  逐欄 GT 命中明細")
    print("- timings.csv  全 27 張圖片時間紀錄")
    print("- report.md  比較報告")
    if any(not r["complete"] for r in summary_rows):
        print("\n警告：至少一個模型尚未完整完成 26 張有效照片，現在的報告是部分結果，不可作為最終模型排名。")


if __name__ == "__main__":
    main()
