
from paddleocr import PaddleOCR
from pathlib import Path
import time

# 1. 測試圖片位置
image_path = Path(r"C:\Users\chenini\cv-medication-bag-project\tests\test_images\004.png")

# 2. 輸出結果的位置（放在 GitHub 專案外）
output_dir = image_path.parent / "results"
output_dir.mkdir(parents=True, exist_ok=True)

if not image_path.exists():
    raise FileNotFoundError(f"找不到圖片：{image_path}")

# 3. 載入 OCR 模型
print("正在載入 PaddleOCR...")

ocr = PaddleOCR(
    ocr_version="PP-OCRv5",
    lang="chinese_cht",
    device="cpu",
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False
)

# 4. 執行 OCR
print("開始辨識圖片...")
start = time.perf_counter()

results = ocr.predict(str(image_path))

elapsed = time.perf_counter() - start

# 5. 顯示文字與信心分數
for res in results:
    data = res.json.get("res", res.json)

    texts = data.get("rec_texts", [])
    scores = data.get("rec_scores", [])

    print("\n========== OCR 辨識結果 ==========")

    for text, score in zip(texts, scores):
        print(f"{text}  |  信心分數: {float(score):.3f}")

    # 6. 儲存辨識結果
    res.save_to_img(str(output_dir))
    res.save_to_json(str(output_dir))

print(f"\nOCR 處理時間：{elapsed:.2f} 秒")
print(f"結果儲存在：{output_dir}")
