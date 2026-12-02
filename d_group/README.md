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
| `bot_app.py` | LINE Bot 試玩版（Flask webhook），手機上可走完整確認流程 |
| `.env.example` | 金鑰設定範本，複製成 `.env` 後填入（`.env` 不會上傳 GitHub） |
| `tests/` | 41 個測試（d_review 23、d_flex 12、bot_app 6） |

## 執行測試

```bash
cd d_group
python -m unittest discover -s tests
```

核心程式只用 Python 標準函式庫，Python 3.9 以上。`bot_app.py` 需要 `pip install -r requirements.txt`（Flask），沒裝時它的 6 個測試會自動略過。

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

## 尚待與 C 組約定

- `privacy_review` 通過後的值（程式暫定 `passed`）與由誰修改。
- `data_transfer_allowed`、`can_send_to_llm` 由誰改成 true。
- `status: rejected`、`d_user_consent`、`d_edited_fields` 是 D 組新增的欄位，需確認 C 組不會衝突。
- 必填欄位暫定為藥名、每次劑量、一天幾次。
