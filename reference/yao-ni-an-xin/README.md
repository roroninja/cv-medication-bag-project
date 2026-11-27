> [!WARNING]
> **這是參考用的 Demo，不是正式程式碼，請勿用於真實提醒或真實用藥決策。**
>
> - 由 Claude 產生，尚未經過組員審查，也尚未在真實藥袋上跑過完整流程。
> - **飯前／飯後判斷有已知錯誤**：初步測試（25 張真實藥袋、PaddleOCR v5 mobile）正確率約 10%，提醒時間可能算錯。
> - 不會讀取藥袋上的 `V` 勾選框；OCR 輸出的簡體字（如 `锭`）也會造成劑量漏抓，需要先做繁體轉換。
> - 下方 90.2% 的數字來自**模擬藥袋與 Tesseract**，不能當成真實效能引用。
> - `SECRET_KEY` 預設值與對外開放的 `HOST=0.0.0.0` 只適合本機測試，請勿直接部署。
>
> 為遵守本 Repo 的 `.gitignore` 資料規則，模擬藥袋照片沒有放進來，需要時請在此資料夾執行：
> `python tools/make_synthetic_bag.py --out data/samples --n 5`

# 「藥」你安心：藥袋智慧辨識與服藥提醒系統

長輩用手機拍一下藥袋，系統用語音引導拍照、拉正照片、去除反光、辨識文字、自動遮蔽個資，
整理成大字確認卡片；確認後按時提醒吃藥，沒回應就再提醒並通知家屬。

整套系統跑在**一台筆電**上（一般 CPU 即可），手機透過 ngrok 的 https 網址連進來。
沒有設定 LINE 也能用「網頁 Demo 模式」跑完整流程。

```
手機（LINE / 瀏覽器）                      筆電（Flask）
 ├ 拍照頁：每 0.35 秒送預覽畫面 ─────────▶ 拍照引導：亮度/位置/距離/角度/模糊/反光 → 語音提示
 ├ 條件符合 1 秒 → 自動連拍 3 張 ─────────▶ 透視校正 → 多張對齊去反光 → OCR → 個資遮蔽
 │                                          → 健保藥品清單校正藥名 → 規則式／AI 整理用藥資訊
 ├ 大字確認卡片（可修改、可朗讀）◀─────────
 ├ 按「確認」──────────────────────────────▶ 依用餐時間換算提醒時間，寫入 SQLite
 └ 吃藥時間：LINE 推播／網頁全螢幕提醒 ◀─── 提醒排程：準時提醒 → 再提醒 → 通知家庭群組
```

---

## 1. 快速開始（Windows 筆電）

1. 安裝 Python 3.10～3.12（安裝時勾選 Add to PATH）。
2. 解壓縮本資料夾，雙擊 `start.bat`。第一次會自動建立虛擬環境並安裝套件（約幾分鐘）。
3. 瀏覽器開 <http://localhost:5000> → 「建立 Demo 帳號並開始」。

手動安裝也可以：
```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env          # macOS/Linux: cp .env.example .env
python app.py
```

### 用手機測試

手機瀏覽器**只有在 https 下才允許開相機**，所以要用 ngrok：

1. 到 ngrok 官網註冊並安裝，執行 `ngrok http 5000`。
2. 把它給的 `https://xxxx.ngrok-free.app` 填到 `.env` 的 `PUBLIC_BASE_URL`，重開 `start.bat`。
3. 手機開這個網址。ngrok 免費版第一次會出現警告頁，按 **Visit Site** 即可。
4. ngrok 每次重開網址可能會變，變了要更新 `.env` 和 LINE Webhook。

### 先用模擬藥袋測試（還沒拍真實藥袋前）

```bash
python tools/make_synthetic_bag.py --out data/samples --n 5
```
會產生 5 包「斜拍＋反光壓在藥名上」的模擬藥袋（每包 3 張連拍）與正確答案。
可以在拍照頁按「用手機相機拍 / 選照片」一次選 3 張上傳測試。

---

## 2. 串接 LINE

1. 用 LINE 官方帳號管理後台建立官方帳號，並在設定中啟用 **Messaging API**（會連到 LINE Developers 的 channel）。
2. 在 LINE Developers 的 channel：
   - Basic settings → 複製 **Channel secret**
   - Messaging API → 發行 **Channel access token（long-lived）**
   - Webhook URL 填 `https://xxxx.ngrok-free.app/callback`，打開 **Use webhook**，按 Verify。
3. 官方帳號管理後台：
   - 回應設定 → 關閉「自動回應訊息」，避免和機器人搶著回。
   - 帳號設定 → 允許「加入群組或多人聊天室」（家屬通知要用）。
   - （建議）建立圖文選單，四個按鈕分別傳送文字：`拍藥袋`、`今日用藥`、`家人綁定`、`我的頁面`。
4. 把 secret 和 token 填進 `.env`，重開伺服器。

LINE 上的使用方式：

| 長輩輸入／動作 | 系統回應 |
|---|---|
| 加好友 | 歡迎訊息＋快速按鈕 |
| `拍藥袋` | 按鈕 → 開啟有聲音引導的拍照頁（預設用手機外部瀏覽器開，相機相容性較好） |
| 直接傳藥袋照片 | 單張辨識 → 回傳大字確認卡片（確認／修改／重拍） |
| 按「✅ 正確，建立提醒」 | 建立提醒；若次數或藥名沒認出來，**不會用預設值硬建**，會請長輩修改 |
| 吃藥時間 | 推播提醒卡片，按「✅ 我吃了」即記錄 |
| `家人綁定` | 取得 6 位數代碼 → 把機器人加進家庭群組，在群組輸入 `綁定 代碼` |
| `今日用藥` | 今天每個時段的服藥狀態 |

**訊息額度**：台灣免費方案每月 200 則推播。回覆（reply）不計費，所以確認卡片、「我吃了」的回覆都用 reply；
會計費的是服藥提醒、家屬通知（推到群組時依群組人數計）。同一時間的多顆藥合併成一則提醒以節省額度。
Demo 期間若擔心額度，可以在 `.env` 設 `NOTIFY_FAMILY_ON_TAKEN=0`。

---

## 3. 現場 Demo 建議腳本

1. `.env` 設 `RE_REMIND_MIN=1`、`FAMILY_NOTIFY_MIN=1`，現場幾分鐘就能看完整個提醒升級流程。
2. 筆電開長輩頁面 `/u/<token>`，另開家屬頁面（長輩頁面 → 家屬與 Demo 工具 → 開啟家屬頁面）。
3. 手機拍藥袋：示範語音引導（太遠、有反光…）→ 自動連拍 → 確認卡片（展開「技術細節」可秀反光比例與處理時間）。
4. 按「確認」→ 在長輩頁面按「一分鐘後觸發提醒」→ 全螢幕提醒＋語音。
5. 不按「我吃了」→ 1 分鐘後再提醒 → 再 1 分鐘家屬頁面（或 LINE 群組）收到警示。
6. 按「我吃了」→ 家屬收到「已服藥」。

---

## 4. 電腦視覺技術對照（課堂報告用）

| 系統功能 | 方法 | 程式位置 |
|---|---|---|
| 找出藥袋位置 | Canny 邊緣偵測、形態學閉運算、輪廓偵測、`approxPolyDP` 多邊形近似；失敗時 Otsu 二值化＋`minAreaRect` | `core/document.py` |
| 判斷亮度、模糊、反光 | HSV 色彩空間（V 平均＝亮度）、Laplacian 變異數（清晰度）、「比紙張底色更亮且低飽和」的反光遮罩＋連通元件 | `core/guidance.py` |
| 距離、角度 | 四邊形面積佔畫面比例、對邊長度比 | `core/document.py` `quad_metrics` |
| 透視校正 | 四角求 Homography，`warpPerspective` | `core/document.py` |
| 多張對齊去反光 | ORB／SIFT 特徵＋Lowe ratio test＋RANSAC Homography 對齊；反光像素以其他張「非反光」像素的中位數補回，遮罩羽化融合，殘留小區塊 `inpaint` | `core/deglare.py` |
| OCR 前處理 | LAB 空間 L 通道 CLAHE 對比增強 | `core/ocr.py` |
| 文字偵測與辨識 | RapidOCR（PaddleOCR 模型 ONNX 版）／PaddleOCR 繁中模型／Tesseract | `core/ocr.py` |
| 個資定位與遮蔽 | 標籤（姓名、病歷號…，含 OCR 錯字容錯）＋格式（身分證、7 位以上數字、先生/女士）；`QRCodeDetector`、`BarcodeDetector`；梯度方向找條碼紋理 | `core/privacy.py` |
| 藥名校正 | 與健保藥品清單模糊比對 | `core/drugdb.py` |

拍照引導的門檻集中在 `core/guidance.py` 的 `TH`，用真實藥袋實測後調整，也可以當作報告中的參數分析。

### 消融實驗（量化每一步的貢獻）

```bash
python tools/evaluate.py --data data/samples --out results
```
比較三個版本：**A 原圖直接辨識**、**B ＋透視校正**、**C ＋多張對齊去反光**，
輸出字元正確率、欄位正確率（藥名/次數/飯前後/劑量/天數）、個資外洩數、處理時間到 `results/`。

真實藥袋資料請照同樣格式放：`data/samples/<名稱>/burst_1.jpg …` ＋ `groundtruth.json`
（欄位見 `tools/evaluate.py` 開頭說明）。設定 `SAVE_DEBUG_STEPS=1` 會把每一步的中間影像存到 `data/debug/`，可直接放進報告。

**以下僅為模擬資料的結果，不代表真實藥袋效能。** 在模擬藥袋（反光刻意壓在藥名與用法上）用 Tesseract 跑的結果供參考：

| 版本 | 字元正確率 | 欄位正確率 | 個資外洩 |
|---|---|---|---|
| A 原圖 | 51.4% | 36.0% | 0 |
| B ＋校正 | 47.6% | 36.0% | 0 |
| C ＋校正去反光 | 90.2% | 92.0% | 0 |

模擬資料的反光是設計來擋住字的，所以「只校正」幫助不大；真實藥袋的結果才是報告要用的數據。

---

## 5. 隱私設計（USR 可強調的創新點）

- **原圖不落地**：照片只在筆電記憶體處理，只保存遮蔽後的影像（`SAVE_RAW_IMAGES` 預設關閉）。
- **先遮蔽、再整理**：OCR 後立刻遮蔽個資，之後的資料庫、AI 語言模型、LINE 訊息都只看得到遮蔽後的文字。
- **AI 只拿文字不拿照片**，送出前再用正規表示式做第二道過濾（`core/privacy.py` 的 `scrub_text`）。
- **寧可多遮**：標籤容錯（例如 OCR 把「姓名」認成「放名」也會遮）、整行遮蔽、條碼與 QR code 一律遮。
- **辨識結果一律經人確認**才建立提醒；關鍵欄位沒認出來時不會用預設值。

---

## 6. 設定 AI 語言模型（選用）

預設用規則式解析（不需網路、結果可解釋）。若要讓 AI 整理比較亂的藥袋，在 `.env` 設：
```
LLM_PROVIDER=gemini      # 或 openai（含 openai 相容服務，改 LLM_BASE_URL）
LLM_API_KEY=你的金鑰
LLM_MODEL=模型名稱        # 請到官方文件確認目前有免費額度的模型名稱
```
AI 失敗或逾時會自動退回規則式。

## 7. 健保藥品清單

`data/drugs_sample.csv` 只有十幾種示範藥品。請到政府資料開放平台搜尋「健保用藥品項」下載 CSV，
放到 `data/`，在 `.env` 設 `DRUG_LIST_CSV=data/檔名.csv`。程式會自動找名稱含「英文」「中文」的欄位，
編碼（UTF-8／Big5）自動判斷。

---

## 8. 資料夾結構

```
app.py                  Flask 主程式：網頁、API、LINE Webhook
config.py               所有設定（讀 .env）
core/
  guidance.py           拍照引導（每張預覽畫面的品質檢查）
  document.py           找藥袋＋透視校正
  deglare.py            多張對齊去反光
  ocr.py                OCR 後端切換
  privacy.py            個資定位與遮蔽
  drugdb.py             健保藥品清單比對
  parser.py             用藥資訊整理＋提醒時間換算
  llm.py                （選用）AI 語言模型
  pipeline.py           串起整個流程
services/
  db.py                 SQLite
  reminders.py          提醒排程、再提醒、家屬通知
  line_api.py           LINE Messaging API 與訊息卡片
templates/ static/      手機網頁（拍照引導、確認卡片、長輩頁、家屬頁）
tools/
  make_synthetic_bag.py 產生模擬藥袋
  evaluate.py           消融實驗
```

## 9. 已知限制與下一步

- 已測試：模擬藥袋的完整流程（Tesseract OCR）、網頁流程、提醒升級、LINE Webhook（以模擬的 LINE API 測試）。
  **RapidOCR 與真實 LINE 帳號尚未實測**，第一週請先跑一次真實藥袋的基準測試。
- 一個藥袋多種藥時，會依藥名行切段解析，版面特殊的藥袋可能要在確認卡片手動修正。
- 伺服器要一直開著才會提醒；筆電關機期間錯過超過 3 小時的提醒不會補發。
- LINE 內建瀏覽器在部分 iPhone 開相機不穩，預設改用外部瀏覽器；也可直接在 LINE 傳照片（單張、不做去反光）。
- 延伸功能（提案中的台語朗讀、藥丸外觀比對）尚未實作。
