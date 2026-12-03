
"""
OCR 批次測試程式

執行方式：
直接使用 VS Code 的 Run Python File 執行本檔案。

功能：
1. 自動執行四套 OCR
2. 每個模型只載入一次
3. 預熱後批次辨識所有圖片
4. 儲存各張圖片的 JSON
5. 輸出每張圖片與各模型的時間統計
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
IMAGE_DIR = ROOT / "tests" / "test_images"
OUTPUT_DIR = IMAGE_DIR / "ocr_results"

MODELS = {
    "paddleocr": ROOT / ".venv" / "Scripts" / "python.exe",
    "rapidocr": ROOT / ".venv_rapid" / "Scripts" / "python.exe",
    "easyocr": ROOT / ".venv_easy" / "Scripts" / "python.exe",
    "tesseract": ROOT / ".venv_tesseract" / "Scripts" / "python.exe",
}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def get_images():
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"找不到圖片資料夾：{IMAGE_DIR}")

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not images:
        raise RuntimeError("測試資料夾內沒有圖片")

    # 使用檔名（含副檔名）區分不同圖片
    return images


def load_model(model):
    start = time.perf_counter()

    if model == "paddleocr":
        from paddleocr import PaddleOCR

        engine = PaddleOCR(
            ocr_version="PP-OCRv5",
            lang="chinese_cht",
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    elif model == "rapidocr":
        from rapidocr import RapidOCR
        engine = RapidOCR()

    elif model == "easyocr":
        import easyocr
        engine = easyocr.Reader(["ch_tra", "en"], gpu=False)

    elif model == "tesseract":
        import pytesseract
        import shutil

        executable = Path(
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        )

        if executable.is_file():
            pytesseract.pytesseract.tesseract_cmd = str(executable)
        elif shutil.which("tesseract"):
            pytesseract.pytesseract.tesseract_cmd = "tesseract"
        else:
            raise FileNotFoundError("找不到 tesseract.exe")

        engine = pytesseract

    else:
        raise ValueError(f"不支援的模型：{model}")

    load_seconds = time.perf_counter() - start
    return engine, load_seconds


def recognize(model, engine, image_path):
    lines = []

    if model == "paddleocr":
        results = engine.predict(str(image_path))

        for res in results:
            data = res.json.get("res", res.json)
            texts = data.get("rec_texts", [])
            scores = data.get("rec_scores", [])
            boxes = data.get("rec_polys", [])

            for i, text in enumerate(texts):
                item = {
                    "text": str(text),
                    "confidence": (
                        float(scores[i]) if i < len(scores) else None
                    ),
                }

                if i < len(boxes):
                    box = boxes[i]
                    if hasattr(box, "tolist"):
                        box = box.tolist()

                    item["box"] = [
                        [int(x), int(y)] for x, y in box
                    ]

                lines.append(item)

    elif model == "rapidocr":
        result = engine(str(image_path))

        texts = result.txts if result.txts is not None else []
        scores = result.scores if result.scores is not None else []
        boxes = result.boxes if result.boxes is not None else []

        if not (len(texts) == len(scores) == len(boxes)):
            raise ValueError("RapidOCR 文字、分數和座標數量不一致")

        for text, score, box in zip(texts, scores, boxes):
            lines.append({
                "text": str(text),
                "confidence": float(score),
                "box": [
                    [int(x), int(y)] for x, y in box
                ],
            })

    elif model == "easyocr":
        result = engine.readtext(str(image_path))

        for box, text, score in result:
            lines.append({
                "text": str(text),
                "confidence": float(score),
                "box": [
                    [int(x), int(y)] for x, y in box
                ],
            })

    elif model == "tesseract":
        data = engine.image_to_data(
            str(image_path),
            lang="chi_tra+eng",
            config="--psm 3",
            output_type=engine.Output.DICT,
        )

        for i, text in enumerate(data["text"]):
            text = str(text).strip()
            confidence = float(data["conf"][i])

            if not text or confidence < 0:
                continue

            lines.append({
                "text": text,
                "confidence": confidence / 100.0,
                "box": [
                    int(data["left"][i]),
                    int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                ],
            })

    return lines


def save_csv(path, rows, fieldnames):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_worker(model):
    images = get_images()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n========== {model.upper()} ==========", flush=True)
    print(f"圖片數量：{len(images)}", flush=True)

    engine, load_seconds = load_model(model)
    print(f"初始化：{load_seconds:.3f} 秒", flush=True)

    # 預熱不納入正式測速
    print("正在預熱模型...", flush=True)
    recognize(model, engine, images[0])

    timings = []

    for index, image_path in enumerate(images, start=1):
        print(
            f"[{index}/{len(images)}] {image_path.name}",
            flush=True,
        )

        try:
            start = time.perf_counter()
            lines = recognize(model, engine, image_path)
            elapsed = time.perf_counter() - start

            output = {
                "model": model,
                "image_id": image_path.name,
                "model_load_seconds": round(load_seconds, 3),
                "ocr_seconds": round(elapsed, 4),
                "detected_items": len(lines),
                "results": lines,
            }

            # 使用完整檔名避免 001.png / 001.jpg 混淆
            output_file = (
                OUTPUT_DIR / f"{model}_{image_path.name}.json"
            )

            output_file.write_text(
                json.dumps(output, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            timings.append({
                "model": model,
                "image_id": image_path.name,
                "ocr_seconds": round(elapsed, 4),
                "detected_items": len(lines),
                "status": "success",
                "error": "",
            })

            print(
                f"  成功｜{elapsed:.3f} 秒｜{len(lines)} 項",
                flush=True,
            )

        except Exception as exc:
            timings.append({
                "model": model,
                "image_id": image_path.name,
                "ocr_seconds": "",
                "detected_items": 0,
                "status": "failed",
                "error": str(exc),
            })

            print(f"  失敗：{exc}", flush=True)

    save_csv(
        OUTPUT_DIR / f"timings_{model}.csv",
        timings,
        [
            "model",
            "image_id",
            "ocr_seconds",
            "detected_items",
            "status",
            "error",
        ],
    )


def summarize():
    all_rows = []
    summary = []

    for model in MODELS:
        csv_path = OUTPUT_DIR / f"timings_{model}.csv"

        if not csv_path.exists():
            continue

        with csv_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as f:
            rows = list(csv.DictReader(f))

        all_rows.extend(rows)

        times = [
            float(row["ocr_seconds"])
            for row in rows
            if row["status"] == "success"
        ]

        if not times:
            continue

        ordered = sorted(times)
        p95_index = math.ceil(len(ordered) * 0.95) - 1

        summary.append({
            "model": model,
            "total_images": len(rows),
            "success_count": len(times),
            "failure_count": len(rows) - len(times),
            "mean_seconds": round(statistics.mean(times), 4),
            "median_seconds": round(statistics.median(times), 4),
            "std_seconds": (
                round(statistics.stdev(times), 4)
                if len(times) > 1 else 0.0
            ),
            "min_seconds": round(min(times), 4),
            "max_seconds": round(max(times), 4),
            "p95_seconds": round(ordered[p95_index], 4),
        })

    save_csv(
        OUTPUT_DIR / "batch_timings.csv",
        all_rows,
        [
            "model",
            "image_id",
            "ocr_seconds",
            "detected_items",
            "status",
            "error",
        ],
    )

    save_csv(
        OUTPUT_DIR / "batch_summary.csv",
        summary,
        [
            "model",
            "total_images",
            "success_count",
            "failure_count",
            "mean_seconds",
            "median_seconds",
            "std_seconds",
            "min_seconds",
            "max_seconds",
            "p95_seconds",
        ],
    )

    print("\n========== 平均時間比較 ==========")

    for row in summary:
        print(
            f"{row['model']:12s} "
            f"平均 {row['mean_seconds']:.3f} 秒 | "
            f"成功 {row['success_count']}/"
            f"{row['total_images']}"
        )


def run_all():
    images = get_images()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"找到 {len(images)} 張測試圖片")

    for model, python_exe in MODELS.items():
        if not python_exe.is_file():
            print(f"略過 {model}：找不到 {python_exe}")
            continue

        # 各模型使用自己的 Python 環境執行
        # 同一個模型的所有圖片共用一次模型載入
        command = [
            str(python_exe),
            str(Path(__file__).resolve()),
            "--worker",
            model,
        ]

        result = subprocess.run(command, cwd=str(ROOT))

        if result.returncode != 0:
            print(f"警告：{model} 執行失敗")

    summarize()
    print(f"\n全部完成，結果儲存在：{OUTPUT_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--worker",
        choices=list(MODELS),
        default=None,
    )
    args = parser.parse_args()

    if args.worker:
        run_worker(args.worker)
    else:
        run_all()


if __name__ == "__main__":
    main()
