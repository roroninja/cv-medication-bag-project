# 藥袋 C 模組：分組修正版 v3 ＋ C→D 本機預覽格式

> **這是本機候選辨識功能，不是核准的用藥處方或安全去識別化成果。**
> 結果不可直接傳送 LINE、LLM、GitHub，也不可在未確認前排程服藥提醒。

## 安裝：把下面檔案放回原本的專案

| 套件中的檔案 | 你專案內的位置 | 操作 |
|---|---|---|
| `src/medication_grouper.py` | `src/medication_grouper.py` | 備份後**覆蓋** v2 |
| `src/c_to_d_interface.py` | `src/c_to_d_interface.py` | **新增** |
| `tests/batch_medication_grouping_v3.py` | `tests/batch_medication_grouping_v3.py` | **新增** |
| `tests/test_medication_grouper_v3.py` | `tests/test_medication_grouper_v3.py` | **新增** |
| `README_medication_grouping_v3.md` | 根目錄（README 旁邊） | 選用 |
| `sample_c_to_d_review.json` | 可留在下載資料夾 | 虛構測試範例，提供 D 組測試，不含真實患者資料 |

**不要刪除** `privacy_filter.py`、`medication_extractor.py`、先前的 OCR JSON、`recovery_local/`。`tests/batch_medication_grouping_v2.py` 可留著做比較。

## 執行方式（專案根目錄）

```powershell
# 先跑合成資料單元測試
.\.venv_rapid\Scripts\python.exe tests\test_medication_grouper_v3.py

# 全部 27 張（讀取已儲存 OCR，不會再跑辨識或呼叫網路）
.\.venv_rapid\Scripts\python.exe tests\batch_medication_grouping_v3.py --all
```

若只測第 15 張：

```powershell
.\.venv_rapid\Scripts\python.exe tests\batch_medication_grouping_v3.py --image 015.jpg
```

## 輸出位置

`tests/test_images/ocr_results/medication_groups_v3/`

- `medication_grouping_summary_v3.csv`：每張照片採用哪種分組模式、候選群組數、有無程式錯誤。
- `015.jpg.json` 等：本機較完整候選分組（**不可上傳**）。
- `c_to_d_preview/015.jpg.json` 等：D 組開發「確認畫面」用的**本機精簡預覽**，欄位包括 `name`、`dose`、`frequency`、`timing`、`as_needed` 等；**不是經過可靠去識別化的可傳送 JSON**。

D 組先用套件內的 `sample_c_to_d_review.json` 開發畫面，不要拿真實 OCR 檔案上傳 Github、LINE 或 LLM。

## 這版修正了什麼？

1. **可信的編號表格**：須從 1 開始、有至少兩列、列號大致連續、文字框左側對齊且由上往下排列；只有此時才自動按行分組。`015.jpg` 的補回第 5 列邏輯保留。
2. **不可信列號**：如單獨 `60`、`40`、`10`，不再推斷「缺少 1～59 號藥」。改成一個**無編號待確認群組**。
3. **無編號藥袋**：從明確藥名標籤與藥物型態擷取少量候選，無法證實有幾種藥，**不自動拆成多藥**。
4. **不推算用量**：單獨 `1.00`、`3`、`9.0` 仍需回看欄位標題與原始影像；PRN 不會變成固定提醒。
5. **C→D 本機預覽**：只投影必要欄位，不直接附原始 OCR；預設 `data_transfer_allowed=false`、`can_schedule_reminders=false`、`privacy_review=required`。

## C→D 後續正式上線仍需的事

- 人工或可靠的隱私審查：目前規則只能攔截部分明顯識別資料，**不是去識別化保證**。藥物資料本身也屬敏感資訊。
- 使用者在 LINE 上核對**實際藥品數量及逐筆藥名、每次用量、頻率、時間、天數**；有疑慮的欄位不自動補值。
- D 組收到確認資料後才規劃後續提醒流程；PRN 應採不同於固定時段的提醒邏輯。

## 重要限制

- 本套件僅使用座標與規則，**沒有驗證勾選框**。
- 無編號群組可能含同一藥的多個別名，也可能是多種藥；`candidate_groups=1` 並不是「辨識出 1 種藥」。
- 本次提供的測試為合成資料，以及本機已持有的 `001.png` OCR 煙霧測試。完整 27 張 OCR 原始 JSON 在你的 Windows 電腦上，需由你執行 `--all` 才能確認本機結果。
