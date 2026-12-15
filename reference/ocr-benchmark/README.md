# OCR 測試（參考用）

比較六種 OCR 設定在真實藥袋照片上的表現。結果與建議請看 [REPORT.zh-TW.md](REPORT.zh-TW.md)。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `REPORT.zh-TW.md` | 測試總結報告（中文） |
| `findings.html` | 主要發現（英文，會放進逐張對照報告的開頭） |
| `gt.json` | 標準答案 v2：每張照片的每種藥分成 `printed`（照抄）、`ticked`（勾選格）、`meaning`（統一後的意思）（Claude 撰寫初稿，2026-11-16 人工檢查完畢） |
| `GT_RULES.zh-TW.md` | 標準答案的格式與撰寫規則 |
| `gt_format.py` | 讀取 `gt.json`（v1 或 v2），供 `score.py` 和 `build_report.py` 使用 |
| `make_variants.py` | 產生正常、模糊、光線不足、歪斜四種版本的照片 |
| `run_engine.py` | 用一種 OCR 設定跑所有照片；每張存檔一次，中斷後可接續 |
| `run_all_linux.sh` | 依序跑完所有引擎，再計分並產生報告 |
| `score.py` | 計分，輸出 `summary.csv` 和 `score_output.txt` |
| `build_report.py` | 產生逐張對照報告（原圖、OCR 掃描結果、標準答案並排） |
| `summary.csv`、`score_output.txt` | 測試結果（OCR 2026-11-07 執行，2026-11-16 用檢查過的標準答案重新計分） |
| `gt_viz.py` | 把人工檢查過的標準答案畫成 PNG（只讀 `gt.json`，不開任何照片） |
| `gt_png/` | 標準答案圖（只有文字和統計圖，**不含照片**）：`00_overview.png` 總覽統計、`01_drugs.png` 每種藥一列的總表、`cards/<照片>.png` 每張藥袋一張答案卡 |

## 怎麼跑

需要 Python 3.12，每種引擎各一個虛擬環境（版本與本次測試相同）：

- paddle：`paddleocr==3.7.0 paddlepaddle==3.2.0 paddlex==3.7.2 opencc-python-reimplemented rapidfuzz pillow`
- rapid：`rapidocr-onnxruntime==1.4.4 onnxruntime opencv-python-headless opencc-python-reimplemented rapidfuzz pillow`
- easy：`easyocr==1.7.2`，搭配 CPU 版 torch

```bash
python make_variants.py tests/test_images <variants資料夾>
python run_engine.py paddle_v5_mobile <variants資料夾> out      # 其他設定見 run_engine.py
python score.py . <demo資料夾>
python build_report.py . <variants資料夾> <demo資料夾>

# 匯出 PNG（無損，每張約 2000 px 寬）
PNG_DIR=detection_png python build_report.py . <variants資料夾> <demo資料夾>
#   -> detection_png/<clean|blur|dim|skew>/<引擎>/<照片>.png：左邊照片加偵測框，右邊辨識出的文字
ANSWER_PNG_DIR=answer_png python build_report.py . <variants資料夾> <demo資料夾>
#   -> answer_png/<照片>.png：左邊原始照片，右邊標準答案（printed、ticked、meaning、note）

# 標準答案圖（不含照片，可以分享；需要 pillow、matplotlib）
python gt_viz.py gt.json gt_png

# 含照片版（左邊原始照片、右邊答案卡，加一張全部藥袋總覽）：只能留在本機
python gt_viz.py gt.json detection_png/answer_png_v3 tests/test_images
```

`SCAN_W` 可調整每半邊的寬度（預設 1000 px）。

## 不在 repo 裡的東西（含個資）

- `out/`：OCR 原始輸出文字
- `report/`：含原始照片的逐張對照報告
- `detection_png/`、`answer_png/`、`answer_png_v3/`：匯出的 PNG（含原始照片）

這些資料夾請不要提交或分享。

## 貢獻者

| 貢獻者 | 負責內容 |
| --- | --- |
| [AndrewW031225](https://github.com/AndrewW031225) | 資料集、實驗評估、USR；測試規劃與執行；標準答案人工檢查 |
| Claude（Anthropic，Claude Code） | 測試腳本、標準答案初稿（`gt.json`）、計分、逐張對照報告、測試總結報告 |

本資料夾的每個 commit 都以 `Co-authored-by: Claude <noreply@anthropic.com>` 標註 Claude 為共同作者。
