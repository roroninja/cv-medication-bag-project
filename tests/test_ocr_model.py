
import argparse
import json
import time
import re
import html
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "--model",
    required=True,
    choices=["paddleocr", "rapidocr", "easyocr", "tesseract", "surya"]
)
parser.add_argument("--image", required=True)
args = parser.parse_args()

image_path = Path(args.image).resolve()

if not image_path.is_file():
    raise FileNotFoundError(f"找不到圖片：{image_path}")

# 結果放在圖片所在資料夾，不放進 GitHub
output_dir = image_path.parent / "ocr_results"
output_dir.mkdir(exist_ok=True)

lines = []

print(f"模型：{args.model}")
print(f"圖片：{image_path}")

# ========== RapidOCR ==========
if args.model == "rapidocr":
    from rapidocr import RapidOCR

    start_load = time.perf_counter()
    engine = RapidOCR()
    load_time = time.perf_counter() - start_load

    start_ocr = time.perf_counter()
    result = engine(str(image_path))
    ocr_time = time.perf_counter() - start_ocr

    
    texts = result.txts if result.txts is not None else []
    scores = result.scores if result.scores is not None else []
    boxes = result.boxes if result.boxes is not None else []

    if not (len(texts) == len(scores) == len(boxes)):
        raise ValueError("RapidOCR 文字、分數與座標數量不一致")

    for text, score, box in zip(texts, scores, boxes):
        lines.append({
            "text": str(text),
            "confidence": float(score),
            "box": [
                [float(x), float(y)]
                for x, y in box
            ]
        })


# ========== PaddleOCR (PP-OCRv5) ==========
elif args.model == "paddleocr":
    from paddleocr import PaddleOCR

    # 1. 載入 OCR 模型
    start_load = time.perf_counter()

    engine = PaddleOCR(
        ocr_version="PP-OCRv5",
        lang="chinese_cht",
        device="cpu",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )

    load_time = time.perf_counter() - start_load

    # 2. 執行 OCR
    start_ocr = time.perf_counter()

    results = engine.predict(str(image_path))

    ocr_time = time.perf_counter() - start_ocr

    # 3. 整理辨識結果
    for res in results:
        data = res.json.get("res", res.json)

        texts = data.get("rec_texts", [])
        scores = data.get("rec_scores", [])
        polys = data.get("rec_polys", [])

        for i, text in enumerate(texts):
            item = {
                "text": str(text),
                "confidence": (
                    float(scores[i])
                    if i < len(scores)
                    else None
                )
            }

            # 4. 取得文字區域座標
            if i < len(polys):
                poly = polys[i]

                # NumPy array 轉成 Python list
                if hasattr(poly, "tolist"):
                    poly = poly.tolist()

                item["box"] = [
                    [int(coord) for coord in point]
                    for point in poly
                ]

            lines.append(item)


# ========== EasyOCR ==========
elif args.model == "easyocr":
    import easyocr

    start_load = time.perf_counter()
    reader = easyocr.Reader(["ch_tra", "en"], gpu=False)
    load_time = time.perf_counter() - start_load

    start_ocr = time.perf_counter()
    result = reader.readtext(str(image_path))
    ocr_time = time.perf_counter() - start_ocr

    for box, text, score in result:
        # 將 NumPy int32 轉成 Python int
        box = [
            [int(coord) for coord in point]
            for point in box
        ]

        lines.append({
            "text": str(text),
            "confidence": float(score),
            "box": box
        })


# ========== Tesseract ==========
elif args.model == "tesseract":
    import pytesseract

    # 如果找不到 tesseract，取消下一行註解
    pytesseract.pytesseract.tesseract_cmd = (
         r"C:\Program Files\Tesseract-OCR\tesseract.exe"
 )

    load_time = 0.0

    start_ocr = time.perf_counter()
    result = pytesseract.image_to_data(
        str(image_path),
        lang="chi_tra+eng",
        config="--psm 3",
        output_type=pytesseract.Output.DICT
    )
    ocr_time = time.perf_counter() - start_ocr

    for i, text in enumerate(result["text"]):
        text = text.strip()
        score = float(result["conf"][i])

        if text and score >= 0:
            lines.append({
                "text": text,
                "confidence": score / 100.0,
                "box": [
                    result["left"][i],
                    result["top"][i],
                    result["width"][i],
                    result["height"][i]
                ]
            })

# ========== Surya OCR v2 ==========
elif args.model == "surya":
    from PIL import Image
    from surya.inference import SuryaInferenceManager
    from surya.recognition import RecognitionPredictor

    start_load = time.perf_counter()
    manager = SuryaInferenceManager()
    predictor = RecognitionPredictor(manager)
    load_time = time.perf_counter() - start_load

    with Image.open(image_path) as img:
        image = img.convert("RGB")

    start_ocr = time.perf_counter()
    result = predictor([image])
    ocr_time = time.perf_counter() - start_ocr

    for block in result[0].blocks:
        raw_html = block.html or ""
        text = html.unescape(
            re.sub(r"<[^>]+>", " ", raw_html)
        ).strip()

        if text:
            lines.append({
                "text": text,
                "confidence": (
                    float(block.confidence)
                    if block.confidence is not None
                    else None
                ),
                "box": block.bbox
            })

# ========== 統一輸出 ==========
output = {
    "model": args.model,
    "image_id": image_path.name,
    "model_load_seconds": round(load_time, 3),
    "ocr_seconds": round(ocr_time, 3),
    "detected_items": len(lines),
    "results": lines
}

output_file = (
    output_dir / f"{args.model}_{image_path.stem}.json"
)

with output_file.open("w", encoding="utf-8") as f:
    json.dump(output, f, ensure_ascii=False, indent=2)

print("\n========== OCR RESULT ==========")

for item in lines:
    score = item["confidence"]
    score_str = "N/A" if score is None else f"{score:.3f}"
    print(f"{item['text']} | {score_str}")

print(f"\n模型載入：{load_time:.2f} 秒")
print(f"OCR 處理：{ocr_time:.2f} 秒")
print(f"辨識項目：{len(lines)}")
print(f"輸出檔案：{output_file}")
