# A＋B＋C 影像前處理與 OCR 整合實驗

## 1. 專案簡介

本實驗為「藥」你安心——長者藥袋智慧辨識與服藥提醒系統的一部分，整合三個電腦視覺模組：

- **Module A：影像品質檢測**，檢查藥袋輪廓、四角座標及拍攝品質。
- **Module B：影像校正與增強**，利用 Homography 進行透視校正，並提供光線均勻化及 CLAHE 處理。
- **Module C：OCR 文字辨識**，使用 RapidOCR 擷取藥袋文字，再透過 OpenCC 進行簡轉繁處理。

本次實驗主要評估影像前處理是否能改善 OCR 的核心用藥欄位讀出率，並比較各條件的運算時間。

## 2. 專案檔案

| 檔案 | 說明 |
|---|---|
| `rectification/rectification/module_a.py` | 影像品質檢查 |
| `rectification/rectification/module_b.py` | 透視校正與影像增強 |
| `tests/test_ab_integration.py` | A → B 單張整合測試 |
| `tests/test_abc_integration.py` | A → B → C 單張 OCR 測試 |
| `tests/batch_abc_ocr.py` | 27 張照片批次整合與人工 GT 評估 |
| `tests/score_ocr_local.py` | OCR 與人工 GT 評分工具 |
| `reference/ocr-benchmark/gt.json` | E 模組建立的人工 GT |

以上路徑均以專案根目錄為起點。

## 3. 執行環境

- Python 3.10
- Windows
- RapidOCR
- OpenCV
- NumPy
- Pillow
- OpenCC

本實驗使用專案的 `.venv_rapid` 虛擬環境。

如需安裝主要套件，可於專案根目錄執行：

`.\.venv_rapid\Scripts\python.exe -m pip install rapidocr opencv-python numpy Pillow opencc-python-reimplemented`

請先確認 A、B 模組及人工 GT 檔案均位於前述指定路徑。

## 4. 執行方式

以下指令皆在專案根目錄執行。

**4.1 A → B 單張測試**

`.\.venv_rapid\Scripts\python.exe tests\test_ab_integration.py`

確認影像品質檢測、透視校正及增強均能正常執行。

**4.2 A → B → C 單張 OCR 測試**

`.\.venv_rapid\Scripts\python.exe tests\test_abc_integration.py`

比較原始影像、透視校正後影像，以及校正加增強影像的 OCR 輸出。

**4.3 批次測試單張照片**

`.\.venv_rapid\Scripts\python.exe tests\batch_abc_ocr.py --only 001.png`

**4.4 完整批次測試**

`.\.venv_rapid\Scripts\python.exe tests\batch_abc_ocr.py`

完整批次會處理 27 張照片，並依人工 GT 設定排除 1 張重複影像，以 26 張非重複照片進行正式評分。

## 5. 實驗設計

本實驗使用同一套 RapidOCR 設定，比較三種影像輸入條件。

| 條件 | 處理流程 |
|---|---|
| Original | 原始影像 → RapidOCR |
| Rectified | 品質檢查 → Homography 透視校正 → RapidOCR |
| Enhanced | 品質檢查 → 透視校正 → 光線增強與 CLAHE → RapidOCR |

三組條件使用相同的人工 GT，並記錄 OCR 呼叫時間及各條件所需的前處理運算時間。

評估資料包含 26 張非重複藥袋照片，共 182 筆核心用藥欄位 GT。

評分採用核心欄位完整字串讀出率（Exact Field Hit Rate），同時計算原始文字與簡轉繁後的結果。

## 6. 實驗結果

### 6.1 OCR 讀出率

| 指標 | Original | Rectified | Enhanced |
|---|---:|---:|---:|
| 原文讀出率 | 97.25% | 97.25% | 95.05% |
| 簡轉繁後讀出率 | 98.35% | **98.90%** | 97.80% |
| 成功讀出核心欄位 | 179/182 | **180/182** | 178/182 |
| 平均 OCR 時間 | 3.335 秒 | 3.160 秒 | 3.161 秒 |
| 平均流程運算時間 | 3.335 秒 | 3.229 秒 | 3.530 秒 |

三種條件均完成 26 張正式評估影像。

時間不包含模型初始化、預熱及圖片讀取；Original 不包含 A／B 前處理。

### 6.2 主要發現

1. **透視校正略有改善。** Rectified 的核心欄位讀出率從 98.35% 提升至 98.90%，增加 1 筆成功讀出的欄位。
2. **影像增強不一定有益。** Enhanced 的讀出率為 97.80%，低於原圖及單純透視校正。
3. **原始圖片已有較高讀出率。** 目前資料集的原圖讀出率達 98.35%，因此前處理的改善空間有限。
4. **前處理具有額外運算成本。** 選擇正式處理流程時，應同時考慮辨識率、處理時間及拍攝品質。

### 6.3 值得檢查的案例

| 圖片 | 欄位 | 觀察 |
|---|---|---|
| `BD40B317...jpeg` | 每次服用1粒 | 原圖未命中，透視校正後成功 |
| `020.jpg` | 共2包 | 原圖及校正圖成功，增強後未命中 |
| `EF343937...jpeg` | 1.0瓶 | 原圖及校正圖成功，增強後未命中 |

其中 `020.jpg` 被 A 模組判定為 `cut_off`，應進一步檢查是否適合進入正式辨識流程。

## 7. 結果輸出

執行批次測試後，資料預設儲存於：

`tests/test_images/ocr_results/abc/`

主要輸出：

| 檔案 | 內容 |
|---|---|
| `comparison.csv` | 三組條件的整體評估結果 |
| `per_image.csv` | 每張影像的欄位讀出率 |
| `per_field.csv` | 各核心 GT 欄位的命中情況 |
| `manifest.csv` | 品質判斷、執行狀態及耗時 |
| `original/` | 原始圖片 OCR JSON |
| `rectified/` | 校正圖片 OCR JSON |
| `enhanced/` | 增強圖片 OCR JSON |

上述逐張輸出預設保留在本機，不上傳 GitHub。供組員分享的整體彙總表另存於本 README 所在資料夾。

## 8. 研究限制

- 本實驗衡量完整欄位字串讀出率，並非整頁字元錯誤率（CER）。
- 未驗證同一藥袋內多種藥品與各自劑量、頻率的正確配對。
- 目前結果不足以證明透視校正在所有拍攝條件下均能提升辨識表現。
- 尚未針對嚴重傾斜、反光及模糊情境進行系統性壓力測試。
- 正式用藥提醒仍需經過資訊解析與使用者確認。

## 9. 後續工作

1. 補充傾斜、反光與光線不均等測試照片。
2. 分析影像處理前後辨識率下降的案例。
3. 評估是否需要依影像品質決定是否啟用透視校正。
4. 封裝 C 模組為正式 OCR 服務函式。
5. 與 D 模組整合，讓使用者確認辨識出的用藥資訊後，再建立提醒。

## 10. 結論

本次實驗成功完成 A、B、C 三個模組的初步整合，並建立影像前處理與 OCR 的比較流程。

在目前測試資料中，**RapidOCR 搭配透視校正獲得最高核心欄位讀出率（98.90%）**，而額外光線增強並未帶來進一步改善。

因此，後續可優先以 RapidOCR 與透視校正作為整合候選流程，再使用不同拍攝條件進行驗證，確認其實際應用效果。