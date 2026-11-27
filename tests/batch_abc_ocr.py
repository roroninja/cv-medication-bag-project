r"""A/B image preprocessing -> RapidOCR -> E's GT v2 benchmark.

Put at <project>/tests/batch_abc_ocr.py and run from project root:
    .\.venv_rapid\Scripts\python.exe tests\batch_abc_ocr.py

Quick smoke test:
    .\.venv_rapid\Scripts\python.exe tests\batch_abc_ocr.py --only 001.png

Prerequisites:
    tests/test_images/<original filenames>
    rectification/rectification/module_a.py, module_b.py
    reference/ocr-benchmark/gt.json, gt_format.py
    tests/score_ocr_local.py
    rapidocr, numpy, opencv-python, Pillow, opencc-python-reimplemented

Only 26 nonduplicate images are included in aggregate GT accuracy; the duplicate
photo is still processed and timed. This script never uploads images or results.
"""

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
AB_DIR = ROOT / "rectification" / "rectification"
GT_DIR = ROOT / "reference" / "ocr-benchmark"
IMAGES_DIR = ROOT / "tests" / "test_images"
DEFAULT_OUT = IMAGES_DIR / "ocr_results" / "abc"
CONDITIONS = ("original", "rectified", "enhanced")

sys.path.insert(0, str(AB_DIR))
sys.path.insert(0, str(GT_DIR))


def write_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def scalar(value):
    if hasattr(value, "item"):
        value = value.item()
    return float(value) if value is not None else None


def recognize(ocr, image):
    """Convert RapidOCR output to the same results format as batch_ocr.py."""
    start = time.perf_counter()
    result = ocr(image)
    duration = time.perf_counter() - start
    texts = getattr(result, "txts", None)
    boxes = getattr(result, "boxes", None)
    scores = getattr(result, "scores", None)
    texts = list(texts) if texts is not None else []
    if len(texts) and (boxes is None or len(boxes) != len(texts)):
        raise ValueError("RapidOCR 回傳的文字與座標數量不一致")
    if len(texts) and (scores is None or len(scores) != len(texts)):
        raise ValueError("RapidOCR 回傳的文字與信心分數數量不一致")
    items = []
    for i, text in enumerate(texts):
        # All coordinates are in each condition's own image coordinate system.
        points = np.asarray(boxes[i]).tolist()
        items.append({
            "text": str(text),
            "confidence": scalar(scores[i]),
            "box": points,
        })
    return items, duration


def score_items(items, gt, converter, xyxy, e_rows, norm, fields):
    formatted = [{"t": d["text"], "b": xyxy(d["box"], "rapidocr")} for d in items]
    lines = e_rows(formatted)
    raw_all = norm("".join(lines))
    s2t_all = norm("".join(lines), converter)
    raw_blocks = [norm(d["text"]) for d in items]
    s2t_blocks = [norm(d["text"], converter) for d in items]
    scores = []
    for field in fields:
        for gt_value in gt.get(field, []):
            needle = norm(gt_value, converter)  # Matches E's scoring rule.
            raw_hit = bool(needle) and (
                needle in raw_all or any(needle in txt for txt in raw_blocks)
            )
            s2t_hit = bool(needle) and (
                needle in s2t_all or any(needle in txt for txt in s2t_blocks)
            )
            scores.append((field, gt_value, int(raw_hit), int(s2t_hit)))
    return scores


def main():
    ap = argparse.ArgumentParser(description="Batch A/B/C + 26-image Ground Truth comparison")
    ap.add_argument("--only", nargs="+", metavar="FILENAME", help="只跑指定原始檔名；不產生正式總成績")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUT, help="輸出資料夾")
    args = ap.parse_args()

    for path in [AB_DIR / "module_a.py", AB_DIR / "module_b.py",
                 GT_DIR / "gt.json", GT_DIR / "gt_format.py",
                 ROOT / "tests" / "score_ocr_local.py"]:
        if not path.is_file():
            ap.error(f"缺少必要檔案：{path}")

    try:
        from rapidocr import RapidOCR
        from opencc import OpenCC
        from module_a import load_image, check_quality
        from module_b import rectify, enhance
        from gt_format import CORE, load_flat
        from score_ocr_local import norm, e_rows, xyxy
    except ImportError as exc:
        ap.error(f"缺少 Python 套件或程式：{exc}。請使用 .venv_rapid，並確認已安裝 opencc-python-reimplemented")

    gt_by_stem = load_flat(GT_DIR / "gt.json")
    expected = {filename: flat for filename, flat in gt_by_stem.values()}
    if args.only:
        selected = set(args.only)
        unknown = selected.difference(expected)
        if unknown:
            ap.error(f"--only 檔名不在 GT 中：{sorted(unknown)}")
    else:
        selected = set(expected)
    names = [filename for filename in expected if filename in selected]
    if not names:
        ap.error("沒有符合條件的 GT 圖片")
    missing = [filename for filename in names if not (IMAGES_DIR / filename).is_file()]
    if missing:
        ap.error(f"缺少 {len(missing)} 張原始圖片：{missing}")

    out_dir = args.output.resolve()
    for condition in CONDITIONS:
        (out_dir / condition).mkdir(parents=True, exist_ok=True)
    converter = OpenCC("s2t")

    print(f"讀取 {len(names)} 張照片；完整 GT 共 {len(expected)} 張（含重複照片）")
    print("載入 RapidOCR（只載入一次）……")
    begin = time.perf_counter()
    ocr = RapidOCR()
    load_seconds = time.perf_counter() - begin
    # Warmup is excluded from per-image OCR timing.
    first_image = load_image(str(IMAGES_DIR / names[0]))
    ocr(first_image)
    print(f"RapidOCR 載入 {load_seconds:.3f} 秒，預熱完成。")

    manifest, image_scores, field_scores = [], [], []
    for ix, filename in enumerate(names):
        file_path = IMAGES_DIR / filename
        gt = expected[filename]
        is_dup = bool(gt.get("dup_of"))
        a_sec = rect_sec = enhance_sec = None
        q = None
        rectified = enhanced = None
        errors = {}

        try:
            original = load_image(str(file_path))
        except Exception as exc:
            original = None
            errors["original"] = f"讀取失敗：{type(exc).__name__}: {exc}"

        if original is not None:
            try:
                start = time.perf_counter()
                q = check_quality(original)
                a_sec = time.perf_counter() - start
                if q.get("corners") is not None:
                    start = time.perf_counter()
                    rectified, _, _ = rectify(original, q["corners"])
                    rect_sec = time.perf_counter() - start
                    start = time.perf_counter()
                    enhanced = enhance(rectified)
                    enhance_sec = time.perf_counter() - start
                else:
                    errors["rectified"] = "A 未找到藥袋四角（no_bag）"
                    errors["enhanced"] = "A 未找到藥袋四角（no_bag）"
            except Exception as exc:
                errors["rectified"] = f"A/B 失敗：{type(exc).__name__}: {exc}"
                errors["enhanced"] = errors["rectified"]

        images = {"original": original, "rectified": rectified, "enhanced": enhanced}
        if not images["rectified"] is None and not images["enhanced"] is None:
            # Rotate condition execution order across photos to reduce order bias.
            order = CONDITIONS[ix % 3:] + CONDITIONS[:ix % 3]
        else:
            order = CONDITIONS
        output_records = {}
        for condition in order:
            image = images[condition]
            json_path = out_dir / condition / f"rapidocr_{filename}.json"
            if image is None:
                json_path.unlink(missing_ok=True)  # Avoid stale successful output on rerun.
                output_records[condition] = {"status": "failed", "error": errors.get(condition, "未產生圖片"), "items": None, "sec": None}
                continue
            try:
                items, ocr_sec = recognize(ocr, image)
                payload = {
                    "model": "rapidocr", "image_id": filename,
                    "condition": condition, "model_load_seconds": round(load_seconds, 6),
                    "ocr_seconds": round(ocr_sec, 6), "detected_items": len(items),
                    "results": items,
                }
                json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                output_records[condition] = {"status": "ok", "error": "", "items": items, "sec": ocr_sec}
            except Exception as exc:
                json_path.unlink(missing_ok=True)
                output_records[condition] = {"status": "failed", "error": f"RapidOCR 失敗：{type(exc).__name__}: {exc}", "items": None, "sec": None}

        qual_ok = q.get("quality_ok") if q else None
        retake_reason = q.get("retake_reason") if q else None
        for condition in CONDITIONS:
            rec = output_records[condition]
            sec = rec["sec"]
            # Path-specific end-to-end compute time; excludes image I/O and OCR model load.
            extra = 0.0
            required = []
            if condition != "original":
                required.extend([a_sec, rect_sec])
            if condition == "enhanced":
                required.append(enhance_sec)
            pipeline_sec = sec + sum(required) if sec is not None and all(v is not None for v in required) else None
            manifest.append({
                "image_id": filename, "condition": condition, "scored": int(not is_dup),
                "status": rec["status"], "error": rec["error"],
                "quality_ok": qual_ok, "retake_reason": retake_reason,
                "a_seconds": a_sec, "rectify_seconds": rect_sec,
                "enhance_seconds": enhance_sec, "ocr_seconds": sec,
                "pipeline_seconds": pipeline_sec,
                "n_detected": len(rec["items"]) if rec["items"] is not None else "",
            })
            if is_dup:
                continue
            if rec["status"] != "ok":
                image_scores.append({
                    "condition": condition, "image_id": filename,
                    "status": "failed", "n_core": sum(len(gt.get(f, [])) for f in CORE),
                    "raw_hits": "", "s2t_hits": "", "s2t_hit_pct": "",
                })
                continue
            hits = score_items(rec["items"], gt, converter, xyxy, e_rows, norm, CORE)
            raw_hits = sum(x[2] for x in hits)
            s2t_hits = sum(x[3] for x in hits)
            n = len(hits)
            image_scores.append({
                "condition": condition, "image_id": filename,
                "status": "ok", "n_core": n,
                "raw_hits": raw_hits, "s2t_hits": s2t_hits,
                "s2t_hit_pct": round(s2t_hits / n * 100, 2) if n else "",
            })
            for field, gt_text, raw_hit, s2t_hit in hits:
                field_scores.append({
                    "condition": condition, "image_id": filename,
                    "field": field, "gt_text": gt_text,
                    "raw_hit": raw_hit, "s2t_hit": s2t_hit,
                })

        statuses = ", ".join(f"{c}={output_records[c]['status']}" for c in CONDITIONS)
        print(f"[{ix+1:02d}/{len(names)}] {filename}: {statuses}; quality_ok={qual_ok}")

    required_valid = [name for name, gt in expected.items() if not gt.get("dup_of")]
    total_core = sum(len(expected[n].get(f, [])) for n in required_valid for f in CORE)
    comparison = []
    for condition in CONDITIONS:
        rows = [r for r in manifest if r["condition"] == condition and r["scored"]]
        ok_names = {r["image_id"] for r in rows if r["status"] == "ok"}
        complete = ok_names == set(required_valid)
        scored_rows = [r for r in image_scores if r["condition"] == condition and r["status"] == "ok"]
        n_fields = sum(int(r["n_core"]) for r in scored_rows)
        raw_hits = sum(int(r["raw_hits"]) for r in scored_rows)
        s2t_hits = sum(int(r["s2t_hits"]) for r in scored_rows)
        sec_values = [float(r["ocr_seconds"]) for r in rows if r["ocr_seconds"] is not None]
        pipe_values = [float(r["pipeline_seconds"]) for r in rows if r["pipeline_seconds"] is not None]
        comparison.append({
            "condition": condition, "complete": int(complete),
            "images_ok": len(ok_names), "images_expected": len(required_valid),
            "n_gt_core_fields": total_core,
            "raw_hits": raw_hits if complete else "",
            "s2t_hits": s2t_hits if complete else "",
            "raw_hit_pct": round(raw_hits / total_core * 100, 2) if complete else "",
            "s2t_hit_pct": round(s2t_hits / total_core * 100, 2) if complete else "",
            "trial_fields": n_fields,
            "trial_s2t_pct": round(s2t_hits / n_fields * 100, 2) if n_fields else "",
            "timed_images": len(sec_values),
            "mean_ocr_seconds": round(statistics.mean(sec_values), 4) if sec_values else "",
            "median_ocr_seconds": round(statistics.median(sec_values), 4) if sec_values else "",
            "mean_pipeline_seconds": round(statistics.mean(pipe_values), 4) if pipe_values else "",
        })

    write_csv(out_dir / "manifest.csv", manifest, [
        "image_id", "condition", "scored", "status", "error", "quality_ok",
        "retake_reason", "a_seconds", "rectify_seconds", "enhance_seconds",
        "ocr_seconds", "pipeline_seconds", "n_detected",
    ])
    write_csv(out_dir / "comparison.csv", comparison, list(comparison[0]))
    write_csv(out_dir / "per_image.csv", image_scores, [
        "condition", "image_id", "status", "n_core", "raw_hits", "s2t_hits", "s2t_hit_pct",
    ])
    write_csv(out_dir / "per_field.csv", field_scores, [
        "condition", "image_id", "field", "gt_text", "raw_hit", "s2t_hit",
    ])

    print("\n=== 三種影像條件 × RapidOCR + GT ===")
    for r in comparison:
        if r["complete"]:
            print(f"{r['condition']:10s} {r['s2t_hits']}/{total_core} = {r['s2t_hit_pct']:.2f}% | "
                  f"OCR {r['mean_ocr_seconds']:.3f}s | 全流程 {r['mean_pipeline_seconds']:.3f}s")
        else:
            print(f"{r['condition']:10s} {r['images_ok']}/{len(required_valid)} 張成功；"
                  f"僅試跑結果 {r['trial_s2t_pct']}%，不得作為正式排名")
    print(f"\n報告與三組 OCR JSON：{out_dir}")
    print("comparison.csv：完整結果總表；per_image.csv：逐張表；per_field.csv：GT 命中明細；manifest.csv：時間與失敗紀錄")
    if any(not x["complete"] for x in comparison):
        print("注意：至少一組未完整完成 26 張，正式 GT 準確率已保留空白。")


if __name__ == "__main__":
    main()
