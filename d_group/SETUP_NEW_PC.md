# 在另一台 Windows 電腦架設 D 組 LINE Bot

新電腦可以沿用同一組 LINE 金鑰和 ngrok 帳號：LINE 的 Channel secret／access token 綁的是官方帳號，
ngrok 的 authtoken 和固定網址綁的是 ngrok 帳號，兩者都不綁電腦。

> 本文件不含任何金鑰。金鑰只放在 `.env` 和 ngrok 設定檔，**不要** commit、不要貼到聊天或 GitHub。

## 換電腦前必看

- **同一個 ngrok 固定網址一次只能有一台電腦在線**（免費版）。先在舊電腦按 `Ctrl+C` 關掉 ngrok 和 bot，再開新電腦的。
- 網址不變，所以 LINE Developers 的 Webhook URL **不用改**，只要在新電腦開好後按一次 Verify。
- `d_group/reminders.db`（已確認的提醒時間）只存在舊電腦，不會跟著 git 搬過來。新電腦會從空的開始；要沿用就手動複製這個檔到新電腦同一個位置。
- 使用者正在進行中的確認流程存在記憶體，換電腦或重開 bot 後要重新傳照片。

## 1. 安裝 Python 3.10 與 Git

```powershell
py install 3.10
py -0                 # 確認清單裡有 3.10
git --version         # 沒有的話到 https://git-scm.com 安裝
```

## 2. 取得程式

```powershell
cd C:\
git clone https://github.com/roroninja/cv-medication-bag-project.git
cd C:\cv-medication-bag-project
git switch d-group-core
git pull
```

## 3. 建立 Python 環境（C 組辨識＋bot）

在 repo 根目錄：

```powershell
py -3.10 -m venv .venv_rapid
.\.venv_rapid\Scripts\python.exe -m pip install --upgrade pip
.\.venv_rapid\Scripts\python.exe -m pip install -r requirements-c-rapidocr.txt
.\.venv_rapid\Scripts\python.exe -m pip install -r d_group\requirements.txt
.\.venv_rapid\Scripts\python.exe -c "import rapidocr, cv2, numpy, opencc, flask; print('OK')"
```

第一次辨識照片時 RapidOCR 可能要初始化模型，展示前先用一張照片試跑一次：

```powershell
.\.venv_rapid\Scripts\python.exe tests\run_c_recognizer_once.py --image <一張已授權的測試照片>
```

## 4. 建立 `.env`（手動，不在 git 裡）

把舊電腦的 `d_group\.env` 用隨身碟等方式複製到新電腦的 `C:\cv-medication-bag-project\d_group\.env`；
或複製 `d_group\.env.example` 改名為 `.env` 再填。需要的設定：

```
LINE_CHANNEL_SECRET=（LINE Developers → Basic settings → Channel secret）
LINE_CHANNEL_ACCESS_TOKEN=（Messaging API → Channel access token）
DEMO_MODE=0
C_RECOGNIZER=ocr_extract:recognize
```

`GEMINI_API_KEY` 只有試玩模式會用到，正式模式不呼叫 Gemini，可以留空。

## 5. 安裝並設定 ngrok

1. 到 https://ngrok.com/download 下載 Windows 版，解壓到例如 `C:\ngrok\`。
2. 登入同一個 ngrok 帳號，在 Dashboard → **Your Authtoken** 複製 token，執行一次：

```powershell
C:\ngrok\ngrok.exe config add-authtoken <你的 authtoken>
```

3. 固定網址在 Dashboard → **Domains**（就是 LINE Webhook 用的那個網址）。

## 6. 啟動（每次開機都要做）

開兩個 PowerShell 視窗。

視窗一：bot

```powershell
cd C:\cv-medication-bag-project
.\.venv_rapid\Scripts\python.exe d_group\bot_app.py
```

看到 `✅ 已載入 C 組辨識` 和 `Running on http://127.0.0.1:5000` 就好了。

視窗二：ngrok

```powershell
C:\ngrok\ngrok.exe http 5000 --url https://<你的固定網址>
```

## 7. 確認 Webhook

LINE Developers → Messaging API → Webhook settings → 按 **Verify**，出現 Success 就完成。
用手機傳一張藥袋照片測試。

## 常見問題

| 狀況 | 先檢查 |
| --- | --- |
| ngrok 說網址已在使用 | 舊電腦的 ngrok 還開著，先關掉 |
| Verify 失敗 | bot 視窗是否還在跑、ngrok 是否指向 5000 |
| bot 回「辨識功能還在準備中」 | `.env` 的 `C_RECOGNIZER`、是否用 `.venv_rapid` 的 python 啟動、`src/privacy_filter.py` 是否存在 |
| `ModuleNotFoundError: rapidocr` | 用錯 python，請用 `.\.venv_rapid\Scripts\python.exe` |
| 找不到 LINE 金鑰 | `.env` 要放在 `d_group\` 資料夾裡 |
