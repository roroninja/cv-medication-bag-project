
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = ROOT / "tests" / "test_images" / "ocr_results"

OUTPUT_DIR = ROOT / "reference" / "ocr-benchmark" / "out"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAMES = {
    "paddleocr": "local_paddleocr",
    "rapidocr": "local_rapidocr",
    "easyocr": "local_easyocr",
    "tesseract": "local_tesseract",
}


def convert_box(box, model):
    if box is None:
        raise ValueError(f"{model} 缺少文字框座標")

    # Tesseract: [left, top, width, height]
    if model == "tesseract":
        x, y, w, h = map(float, box)
        return [x, y, x + w, y + h]

    # 其他模型: [[x, y], ...] 四個頂點
    points = [[float(x), float(y)] for x, y in box]

    return [
        min(p[0] for p in points),
        min(p[1] for p in points),
        max(p[0] for p in points),
        max(p[1] for p in points),
    ]


outputs = {}

for model, config in MODEL_NAMES.items():
    outputs[model] = {}

    for source in sorted(INPUT_DIR.glob(f"{model}_*.json")):
        data = json.loads(source.read_text(encoding="utf-8"))
        image_id = Path(data["image_id"]).stem

        items = []

        for result in data["results"]:
            items.append({
                "t": result["text"],
                "b": convert_box(result.get("box"), model),
                "c": result.get("confidence"),
            })

        outputs[model][image_id] = {
            "items": items,
            "sec": data["ocr_seconds"],
            "err": None,
        }

    if not outputs[model]:
        print(f"略過 {model}：找不到輸入 JSON")
        continue

    destination = OUTPUT_DIR / f"{config}__clean.json"

    destination.write_text(
        json.dumps(outputs[model], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(
        f"{model}: {len(outputs[model])} 張圖片 → {destination.name}"
    )

print("轉換完成")
