
from pathlib import Path
import sys

# 專案根目錄
ROOT = Path(__file__).resolve().parent.parent

# 匯入 A、B 模組
AB_DIR = ROOT / "rectification" / "rectification"
sys.path.insert(0, str(AB_DIR))

from module_a import load_image
from module_b import process


def main():
    # 使用你之前的測試照片
    image_path = ROOT / "tests" / "test_images" / "001.png"

    if not image_path.exists():
        print(f"找不到圖片：{image_path}")
        return

    # 讀取圖片
    image = load_image(str(image_path))
    print("原始圖片：", image.shape)

    # 執行 A + B
    result = process(image)

    # A：影像品質檢查
    quality = result["module_a"]
    print("品質合格：", quality["quality_ok"])
    print("建議重拍原因：", quality["retake_reason"])

    # B：影像校正
    for name in ("rectified", "enhanced"):
        output = result.get(name)

        if output is None:
            print(f"{name}：沒有產生圖片")
        else:
            print(f"{name}：成功，尺寸 {output.shape}")

    print("A → B 測試完成！")


if __name__ == "__main__":
    main()
