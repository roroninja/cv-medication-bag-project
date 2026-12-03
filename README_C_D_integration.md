# C → D 辨識整合：本機可執行入口

## 放置位置

在既有 `integration/abc-ocr` 分支操作：

| 下載檔 | 放到專案 | 備註 |
|---|---|---|
| `c_recognizer.py` | `src/c_recognizer.py` | **新增**，不覆蓋 D 組的 `ocr_extract.py` |
| `test_c_recognizer.py` | `tests/test_c_recognizer.py` | 新增，模擬測試不需 OCR 模型 |
| `run_c_recognizer_once.py` | `tests/run_c_recognizer_once.py` | 新增，用真實本機照片測一次，只印非個資摘要 |
| `README_C_D_integration.md` | 專案根目錄 | 新增 |

**不需要重新複製** `src/medication_grouper.py`、`src/c_to_d_interface.py`：它們是你已完成的 v3 程式，保持不變。原始 `tests/test_images/`、OCR JSON、API 金鑰與 `.venv*` 都不得提交 GitHub。

需要的本機依賴：Python 3.10、`rapidocr`、`numpy`、`opencv-python`、`opencc-python-reimplemented`，以及 RapidOCR 執行時所需的模型依賴；A/B 模組必須在 `rectification/rectification/module_a.py`、`module_b.py`。使用已經測試過的 `.venv_rapid`。

## 測試（VS Code 專案根目錄）

```powershell
# 1. 先測試邏輯（不讀真實藥袋）
.\.venv_rapid\Scripts\python.exe tests\test_c_recognizer.py

# 2. 再用本機測試影像實測 A → B → RapidOCR → grouping
.\.venv_rapid\Scripts\python.exe tests\run_c_recognizer_once.py --image tests\test_images\015.jpg
```

第 2 個指令只輸出狀態、群組數、辨識耗時等摘要，不輸出姓名或藥名，適合貼回協作訊息。當品質檢查沒通過，會回 `status=rejected` 和 `retake_reason`，應請使用者重拍。若偵測缺失藥品列號，會嘗試局部放大與對比增強 OCR；無法確認的劑量仍然是 null。

## 與 D 組串接

公開入口：

```python
from c_recognizer import recognize
result = recognize(image_path)
# result 是既有 grouping JSON，medications 每欄保留 {value, source_line_ids}
```

D 組目前規劃 `.env` 使用 `C_RECOGNIZER=ocr_extract:recognize`。有兩個方案：

1. **最少程式改動**：如果 D 的動態匯入器能找到 `src/`，改成 `C_RECOGNIZER=c_recognizer:recognize`，無需碰 `ocr_extract.py`。
2. **保留 D 的入口**：在 D 的 `src/ocr_extract.py` 中，由 D 組把既有 `recognize()` 委派給 `from c_recognizer import recognize as c_recognize`，然後 `return c_recognize(image_path)`。保留原本 D 的錯誤處理與測試，不要直接覆蓋整個檔案。

兩者只能選一種；請先與 D 組確認他們 `bot_app.py` 的匯入路徑和 `validate_grouping()` 契約。目前無法直接檢視 D 的分支，這個契約尚未在 D 的實際 Bot 上測過。

如果 D 組的骨架**一定要求** `parse(lines)`，新版 `c_recognizer.py` 也提供：

```python
from c_recognizer import parse
result = parse(lines)
```

`lines` 每項都必須包含 `text`、`box`（四角座標），可包含 `confidence`。**這是降級的離線接口**：已沒有圖片，不會執行 A/B 或局部補列；LINE 正式流程仍以 `recognize(image_path)` 為優先。

**座標提醒：** 新版 `recognize()` 以 B 校正後的影像作為 OCR 與局部修復的共同座標系。v3 分組器歷史欄名 `geometry_original_xyxy` 在此路徑實際表示「OCR 工作影像座標」；不可當作原始相機照片座標直接畫框。如需回畫原照，必須用 B 的逆 Homography 轉換。

### 與 D 組約定的狀態

- `status=needs_user_confirmation`：有候選用藥資料，但**未確認藥名、藥品數量、劑量、時間**。
- `status=rejected`：A 組品質檢查失敗；請重拍，`medications=[]`。
- `privacy_review=required`、`data_transfer_allowed=false`、`can_send_to_llm=false`、`can_schedule_reminders=false`：均為**預設固定關閉**。使用者同意 `d_user_consent` 不能自動把 `privacy_review` 改成 passed。
- D 組先用**虛構資料**測試 LINE；在隱私驗證與適當授權完成前，不要把真實候選資料推送到 LINE/LLM。
- 劑量、頻率、服藥時機必須由使用者確認，PRN 不能自動建立固定提醒。

### Git 指令

```powershell
git switch integration/abc-ocr
git add src/c_recognizer.py tests/test_c_recognizer.py tests/run_c_recognizer_once.py README_C_D_integration.md
git diff --cached --check
git diff --cached --stat
git commit -m "feat: expose local ABC medication recognizer for D integration"
git push origin integration/abc-ocr
```

**隱私注意：** D 組已發現 `tests/test_images/results/*.json` 可能有真實姓名/病歷資訊，須在合併前由專案維護者確認並清除敏感追蹤與必要的歷史版本，不能僅新增 `.gitignore`。

## 尚未通過的驗證

- 單元測試採用虛構 OCR 及模擬 RapidOCR；須在使用者 Windows `.venv_rapid` 執行一次完整流程才能確認執行環境。
- D 的 `src/ocr_extract.py`、`tests/test_ocr_extract.py` 尚未取得，無法宣稱通過 D 組自己的整合測試。
- 局部 OCR 的裁切策略在不同醫院版型仍需確認，尤其無編號藥袋可能產生一組不確定的候選群組，**不代表只偵測到一種藥**。
- 先前 3.5 秒是 RapidOCR 的歷史平均估計，非這個新入口的端到端時間；以 `processing_seconds` 實測，LINE 回覆權杖超時要先回「辨識中」再採取平台允許的後續訊息方式。
