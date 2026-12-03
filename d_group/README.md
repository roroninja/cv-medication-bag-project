# D 組：用藥確認核心程式

輸入：C 組 `create_local_review_payload()` 的回傳值（`c-to-d-local-review-v1`）。
輸出：卡片顯示資料、使用者修改與確認後的 JSON。本模組不連 LINE、不呼叫 LLM、不建立提醒。

## 檔案

| 檔案 | 內容 |
| --- | --- |
| `d_review.py` | D 組核心邏輯 |
| `c_to_d_interface.py` | C 組提供的介面程式（參考用副本，以 C 組 repo 版本為準） |
| `samples/` | 虛構測試資料：原樣本、多種藥含需要時服用、藥名缺漏、整張辨識失敗 |
| `d_flex.py` | 轉成 LINE Flex Message 圖卡、修改用 Quick Reply、數量確認、同意詢問；`handle_postback()` 處理按鈕 |
| `flex_preview/` | 可直接貼到 Flex Message Simulator 的預覽 JSON |
| `bot_app.py` | LINE Bot（Flask webhook）。試玩模式回覆虛構資料；正式模式接 C 組辨識並先問同意 |
| `d_reminder.py` | 定點提醒第一階段：依次數排建議時間、改時間、確認後存本機 SQLite（`reminders.db`）、模擬提醒內容 |
| `c_bridge.py` | 接 C 組辨識：載入 `C_RECOGNIZER`、照片寫暫存檔給 C 組、辨識完立刻刪除、轉成審查資料 |
| `d_llm.py` | 呼叫 Gemini 把每種藥改寫成口語說明句；逐句檢查數字與時間詞，不合格或失敗就用模板句 |
| `.env.example` | 金鑰設定範本，複製成 `.env` 後填入（`.env` 不會上傳 GitHub） |
| `tests/` | 86 個測試（d_review、d_flex、d_llm、c_bridge、bot_app 試玩與正式模式） |

## 執行測試

```bash
cd d_group
python -m unittest discover -s tests
```

核心程式只用 Python 標準函式庫，Python 3.9 以上。`bot_app.py` 需要 `pip install -r requirements.txt`（Flask），沒裝時它的測試會自動略過。

## 使用流程

```python
import d_review as d
from c_to_d_interface import create_local_review_payload

review = d.load_review(create_local_review_payload(grouping_result))
if d.needs_retake(review):
    ...  # 回覆「我沒有看到藥袋，請再拍一次」
cards = d.build_cards(review)          # 給 Flex Message 用
review = d.apply_edit(review, 'local-1', 'dose', '1 顆')
review = d.confirm_medication(review, 'local-1')
review = d.confirm_count(review, user_count=1)
review = d.finalize(review)            # status -> confirmed
if d.ready_for_reminders(review):
    meds = d.reminder_candidates(review)   # 需要時服用的藥不排固定提醒
```

送 LLM 改寫說明句前：

```python
review = d.record_consent(review, True)
if d.transmission_allowed(review, 'llm'):
    fields = d.llm_fields(review)          # 只含藥品欄位
    sentence = d.check_llm_sentence(med, llm_output)  # 不合格自動改用模板句
```

## LINE Bot 接法（d_flex）

```python
import d_flex as f
msg = f.build_review_message(review, sentences)   # 一則 carousel，一種藥一張卡
# 收到 postback 時：
review, replies = f.handle_postback(review, event.postback.data)
```

`review` 由 Bot 依使用者 ID 保存。真實資料必須先通過 `d.transmission_allowed(review, 'line')`；
`preview=True` 只限虛構資料。圖示目前用 emoji 代替，之後可換成自製圖片。

預覽：打開 https://developers.line.biz/flex-simulator/ ，按「View as JSON」，貼上 `flex_preview/` 裡任一檔案內容。

## 在手機上試玩（bot_app）

1. `pip install -r requirements.txt`
2. 複製 `.env.example` 為 `.env`，填入 Channel secret 與 Channel access token。
3. `python bot_app.py`（開在 port 5000）。
4. 另開一個視窗執行 `ngrok http 5000`，複製它給的 `https://....ngrok-free.app` 網址。
5. LINE Developers → Messaging API → Webhook URL 填 `https://....ngrok-free.app/callback`，按 Verify，並開啟 Use webhook。
6. 用手機加官方帳號好友，傳任一張照片。

試玩模式（`DEMO_MODE=1`）不會下載或保存照片，一律回覆 `samples/` 的虛構資料。
選好要改的欄位後，可以點選項，也可以直接打字。使用者資料存在記憶體，重開伺服器就清空。

## AI 說明句（d_llm）

在 `.env` 填入 `GEMINI_API_KEY`（Google AI Studio → Get API key）後重開 `bot_app.py` 即啟用。
一份藥袋只呼叫一次 API。句子裡的數字、劑量或飯前飯後和原資料不一致時，自動改用模板句；
使用者修改過的藥也會改用模板句。沒填 key、逾時、額度用完都不影響流程。
正式模式需通過個資審查且使用者同意後才會送出；試玩模式只送虛構資料。

## 正式模式（接 C 組辨識）

流程：照片 → 下載（只在記憶體）→ 寫暫存檔 → `src/ocr_extract.recognize()` → C 組 `c_recognizer.recognize()`
（A 品質檢查 → B 透視校正 → RapidOCR → 分組）→ **立刻刪除暫存檔** → `create_local_review_payload()`
→ **本機個資檢查**（C 組 `privacy_filter`）→ 通過才送「同意詢問」（不含藥品資料）→ 使用者按「好」→ 才送圖卡。

| 欄位 | 誰設定、怎麼設定 |
| --- | --- |
| `status` | C 組的欄位，D 組不改寫（`rejected` = A 組品質不合格，bot 請使用者重拍） |
| `d_review_status` | D 組：`pending` → `confirmed`／`cancelled` |
| `privacy_review` | `d_review.apply_privacy_check()` 實際檢查會送到 LINE 的文字：檢查器載入失敗 `required`、有個資 `failed`、沒有 `passed`。同意按鈕不會改變它 |
| `d_user_consent` | 使用者按「好」／「不要」 |
| `data_transfer_allowed` | `allow_transfer_after_consent()`：已同意 **且** `privacy_review == passed` 才打開 |
| `can_send_to_llm` | 一律 `false`（C/D 約定），正式模式不呼叫 Gemini，圖卡用模板句 |
| `can_schedule_reminders` | D 組不在確認流程中打開，交給之後的提醒模組判斷 |

`.env` 設定：

```
DEMO_MODE=0
C_RECOGNIZER=ocr_extract:recognize   # repo 根目錄 src/ocr_extract.py，c_bridge 會自動把 src/ 加進路徑
```

正式模式要用 C 組的環境（`.venv_rapid`，`requirements-c-rapidocr.txt`）再加裝 Flask 執行 bot。
沒有 C 組環境時，可用 `C_RECOGNIZER=c_bridge:stub_recognize` 以虛構資料測試流程。

## 定點提醒（展示版：時間確認＋模擬）

全部藥確認完、數量也確認後，bot 會送出「提醒時間」卡片：
- 依「一天幾次」與「飯前／飯後／睡前」排建議時間（例如每日三次飯後 → 08:30、12:30、18:30）。看不出次數的藥不猜，要使用者自己加時間。
- 需要時才吃（PRN）的藥不排固定提醒。
- 每個時間可以按「改時間」（LINE 內建時間選單）或「刪除」，也可以「➕ 加一個時間」。
- 按「✅ 時間都對」：存到 `reminders.db`（只存 LINE userId、藥名、劑量、時間、起訖日期），並把 `can_schedule_reminders` 設為 true。
- 按「🔔 模擬提醒」：用回覆訊息顯示「時間到時會收到的提醒」，每個時間一張卡，可按「我吃了」（記錄在 `dose_logs`，標記為模擬）。

**目前不會真的定時推播**（不用 Push API、不花訊息額度）。之後要真的推播時，再加背景排程與 Push API。

## 與 C 組的約定（2026-12-03 C 組回覆）

- 入口 `c_recognizer.recognize(image_path) -> grouping JSON`，D 組由 `src/ocr_extract.py` 委派。
- `privacy_review` 依實際執行的本機過濾決定，不由同意按鈕決定；`can_send_to_llm` 維持 false。
- D 組用 `d_review_status`，不覆蓋 C 組的 `status`；`d_user_consent`、`d_edited_fields` 可新增。
- PRN（需要時用藥）不建立固定提醒；提醒由 D 組負責。
- 無編號候選群組（`unstructured_review_cluster_v3`）一組不等於一種藥，要讓使用者核對數量。
