@echo off
chcp 65001 >nul
cd /d %~dp0
if not exist .venv (
  echo 第一次執行：建立虛擬環境並安裝套件...
  python -m venv .venv
  call .venv\Scripts\activate
  pip install -r requirements.txt
) else (
  call .venv\Scripts\activate
)
if not exist .env copy .env.example .env >nul
echo.
echo 伺服器啟動中，另開一個視窗執行：ngrok http 5000
echo 再把 ngrok 網址填進 .env 的 PUBLIC_BASE_URL（改完要重開這個視窗）
echo.
python app.py
pause
