"""全域設定：全部可用環境變數或 .env 覆寫。"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv():
    env = BASE_DIR / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _get(name, default=None, cast=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if cast is bool:
        return v.lower() in ("1", "true", "yes", "on")
    return cast(v)


# ---- 伺服器 ----
HOST = _get("HOST", "0.0.0.0")
PORT = _get("PORT", 5000, int)
# ngrok 給的 https 網址，例如 https://xxxx.ngrok-free.app （LINE 按鈕連結會用到）
PUBLIC_BASE_URL = _get("PUBLIC_BASE_URL", f"http://localhost:{_get('PORT', 5000, int)}").rstrip("/")
SECRET_KEY = _get("SECRET_KEY", "change-me-please")

DATA_DIR = Path(_get("DATA_DIR", str(BASE_DIR / "data")))
DB_PATH = DATA_DIR / "app.db"
MASKED_DIR = DATA_DIR / "masked"        # 只保存「已遮蔽個資」的影像
DEBUG_DIR = DATA_DIR / "debug"          # 實驗用中間結果（預設關閉）
DRUG_LIST_CSV = Path(_get("DRUG_LIST_CSV", str(BASE_DIR / "data" / "drugs_sample.csv")))
for d in (DATA_DIR, MASKED_DIR, DEBUG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# 是否保留原始照片（含個資）。預設 False：原圖只在記憶體處理，不落地。
SAVE_RAW_IMAGES = _get("SAVE_RAW_IMAGES", False, bool)
# 是否輸出每個處理步驟的中間影像（報告/實驗用）
SAVE_DEBUG_STEPS = _get("SAVE_DEBUG_STEPS", False, bool)

# ---- OCR ----
# auto：依序嘗試 rapidocr → paddleocr → tesseract
OCR_BACKEND = _get("OCR_BACKEND", "auto")
TESSERACT_CMD = _get("TESSERACT_CMD", None)  # Windows 例：C:\Program Files\Tesseract-OCR\tesseract.exe

# ---- 影像處理 ----
WARP_WIDTH = _get("WARP_WIDTH", 1400, int)   # 拉正後藥袋寬度（像素）
FEATURE = _get("FEATURE", "ORB")             # ORB 或 SIFT

# ---- AI 語言模型（可不設，不設就用規則式解析）----
LLM_PROVIDER = _get("LLM_PROVIDER", "none")  # none / gemini / openai
LLM_API_KEY = _get("LLM_API_KEY", "")
LLM_MODEL = _get("LLM_MODEL", "")            # 例：gemini 的 flash 系列或 openai 的 mini 系列
LLM_BASE_URL = _get("LLM_BASE_URL", "https://api.openai.com/v1")  # openai 相容服務可改

# ---- LINE Messaging API（可不設，不設就只用網頁 Demo）----
LINE_CHANNEL_SECRET = _get("LINE_CHANNEL_SECRET", "")
LINE_CHANNEL_ACCESS_TOKEN = _get("LINE_CHANNEL_ACCESS_TOKEN", "")
LINE_ENABLED = bool(LINE_CHANNEL_SECRET and LINE_CHANNEL_ACCESS_TOKEN)
# LINE 內建瀏覽器開相機在部分手機不穩，預設改用手機外部瀏覽器開拍照頁
LINE_OPEN_EXTERNAL_BROWSER = _get("LINE_OPEN_EXTERNAL_BROWSER", True, bool)

# ---- 提醒規則 ----
DEFAULT_MEALS = {
    "breakfast": _get("MEAL_BREAKFAST", "08:00"),
    "lunch": _get("MEAL_LUNCH", "12:00"),
    "dinner": _get("MEAL_DINNER", "18:00"),
    "bedtime": _get("MEAL_BEDTIME", "22:00"),
}
BEFORE_MEAL_MIN = _get("BEFORE_MEAL_MIN", 30, int)   # 飯前 = 用餐前 30 分
AFTER_MEAL_MIN = _get("AFTER_MEAL_MIN", 30, int)     # 飯後 = 用餐後 30 分
RE_REMIND_MIN = _get("RE_REMIND_MIN", 15, int)       # 未回應多久再提醒一次
FAMILY_NOTIFY_MIN = _get("FAMILY_NOTIFY_MIN", 15, int)  # 再提醒後多久通知家屬
NOTIFY_FAMILY_ON_TAKEN = _get("NOTIFY_FAMILY_ON_TAKEN", True, bool)
SCHEDULER_TICK_SEC = _get("SCHEDULER_TICK_SEC", 20, int)
TIMEZONE = _get("TIMEZONE", "Asia/Taipei")
