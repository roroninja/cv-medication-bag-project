
from pathlib import Path
import sys
import time

from rapidocr import RapidOCR

# 專案根目錄
ROOT = Path(__file__).resolve().parent.parent

# A、B 模組所在資料夾
AB_DIR = ROOT / "rectification" / "rectification"
sys.path.insert(0, str(AB_DIR))

from module_a import load_image
from module_b import process


def main():
    image_path = ROOT / "tests" / "test_images" / "001.png"

    if not image_path.exists():
        raise FileNotFoundError(f"找不到照片：{image_path}")

    # Step A + B：品質檢查與影像校正
    original = load_image(str(image_path))
    ab_result = process(original)

    quality = ab_result["module_a"]
    print("照片：", image_path.name)
    print("A 品質合格：", quality["quality_ok"])
    print("重拍原因：", quality["retake_reason"])

    # 三種影像條件
    images = {
        "original": original,
        "rectified": ab_result["rectified"],
        "enhanced": ab_result["enhanced"],
    }

    # Step C：RapidOCR 只載入一次
    ocr = RapidOCR()

    for name, image in images.items():
        if image is None:
            print(f"\n{name}：沒有圖片，略過")
            continue

        start = time.perf_counter()
        output = ocr(image)
        seconds = time.perf_counter() - start

        texts = getattr(output, "txts", None)
        if texts is None:
            texts = []

        print(f"\n===== {name.upper()} =====")
        print("圖片尺寸：", image.shape)
        print("偵測文字區塊數：", len(texts))
        print(f"OCR 耗時：{seconds:.3f} 秒")

        print("前 10 筆辨識文字：")
        for index, text in enumerate(texts[:10], start=1):
            print(f"  {index}. {text}")

    print("\nA → B → C 單張整合測試完成！")


if __name__ == "__main__":
    main()
