"""文字偵測與辨識（OCR）。可切換三種後端，回傳統一格式：

    [{"text": "...", "box": [x1, y1, x2, y2], "conf": 0.0~1.0}, ...]  （由上到下、由左到右）

建議順序：
  rapidocr   ：pip 安裝即附模型（PaddleOCR 模型的 ONNX 版），筆電 CPU 快，最好裝
  paddleocr  ：可用繁中模型 lang="chinese_cht"，較準但安裝較重
  tesseract  ：需另外安裝程式與 chi_tra 語言檔，作為最後備援
"""
from __future__ import annotations

import re
import threading

import cv2
import numpy as np

import config

_engine = None
_engine_name = None
_lock = threading.Lock()

CJK = r"㐀-鿿豈-﫿"


def _clean(text: str) -> str:
    text = text.strip()
    # Tesseract 常在中文字之間插空白
    text = re.sub(rf"(?<=[{CJK}])\s+(?=[{CJK}])", "", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text


def _poly_to_box(poly):
    p = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
    return [int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())]


# ---------------- 各後端 ----------------
class _Rapid:
    name = "rapidocr"

    def __init__(self):
        try:
            from rapidocr_onnxruntime import RapidOCR  # 1.x
        except ImportError:
            from rapidocr import RapidOCR  # 2.x/3.x
        self.eng = RapidOCR()

    def __call__(self, img):
        out = self.eng(img)
        res = []
        if isinstance(out, tuple):  # 1.x: (result, elapse)
            for poly, text, score in (out[0] or []):
                res.append({"text": text, "box": _poly_to_box(poly), "conf": float(score)})
        else:  # 2.x/3.x: RapidOCROutput
            boxes = getattr(out, "boxes", None)
            if boxes is not None:
                for poly, text, score in zip(boxes, out.txts, out.scores):
                    res.append({"text": text, "box": _poly_to_box(poly), "conf": float(score)})
        return res


class _Paddle:
    name = "paddleocr"

    def __init__(self):
        from paddleocr import PaddleOCR
        try:  # 3.x
            self.eng = PaddleOCR(lang="chinese_cht", use_doc_orientation_classify=False,
                                 use_doc_unwarping=False, use_textline_orientation=False)
            self.v3 = True
        except TypeError:  # 2.x
            self.eng = PaddleOCR(use_angle_cls=True, lang="chinese_cht", show_log=False)
            self.v3 = False

    def __call__(self, img):
        res = []
        if self.v3:
            for r in self.eng.predict(img):
                d = r.json["res"] if hasattr(r, "json") else r
                for poly, text, score in zip(d["rec_polys"], d["rec_texts"], d["rec_scores"]):
                    res.append({"text": text, "box": _poly_to_box(poly), "conf": float(score)})
        else:
            out = self.eng.ocr(img, cls=True)
            for line in (out[0] or []) if out else []:
                poly, (text, score) = line
                res.append({"text": text, "box": _poly_to_box(poly), "conf": float(score)})
        return res


class _Tess:
    name = "tesseract"

    def __init__(self):
        import pytesseract
        if config.TESSERACT_CMD:
            pytesseract.pytesseract.tesseract_cmd = config.TESSERACT_CMD
        langs = pytesseract.get_languages(config="")
        if "chi_tra" not in langs:
            raise RuntimeError("tesseract 缺少 chi_tra 語言檔")
        self.pt = pytesseract

    def __call__(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        d = self.pt.image_to_data(gray, lang="chi_tra+eng", config="--psm 3",
                                  output_type=self.pt.Output.DICT)
        lines = {}
        for i, word in enumerate(d["text"]):
            if not word.strip() or float(d["conf"][i]) < 0:
                continue
            key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
            x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
            L = lines.setdefault(key, {"words": [], "box": [x, y, x + w, y + h], "confs": []})
            L["words"].append(word)
            L["confs"].append(float(d["conf"][i]) / 100.0)
            b = L["box"]
            L["box"] = [min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)]
        return [{"text": " ".join(L["words"]), "box": L["box"], "conf": float(np.mean(L["confs"]))}
                for L in lines.values()]


_BACKENDS = {"rapidocr": _Rapid, "paddleocr": _Paddle, "tesseract": _Tess}


def get_engine():
    global _engine, _engine_name
    with _lock:
        if _engine is not None:
            return _engine
        order = list(_BACKENDS) if config.OCR_BACKEND == "auto" else [config.OCR_BACKEND]
        errors = []
        for name in order:
            try:
                _engine = _BACKENDS[name]()
                _engine_name = name
                return _engine
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {e}")
        raise RuntimeError("找不到可用的 OCR 引擎，請安裝 rapidocr_onnxruntime。\n" + "\n".join(errors))


def engine_name():
    get_engine()
    return _engine_name


def enhance_for_ocr(bgr: np.ndarray) -> np.ndarray:
    """OCR 前處理：CLAHE 局部對比增強（L 通道），讓淡色字更清楚。"""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def run_ocr(bgr: np.ndarray, enhance: bool = True):
    eng = get_engine()
    img = enhance_for_ocr(bgr) if enhance else bgr
    with _lock:  # 部分後端非執行緒安全
        items = eng(img)
    out = []
    for it in items:
        t = _clean(it["text"])
        if t:
            out.append({"text": t, "box": [int(v) for v in it["box"]], "conf": round(it["conf"], 3)})
    return sort_reading_order(out)


def sort_reading_order(items):
    """依「行」排序：y 中心相近（重疊過半）視為同一行，行內由左到右。"""
    items = sorted(items, key=lambda it: (it["box"][1] + it["box"][3]) / 2)
    rows, cur = [], []
    for it in items:
        if cur:
            last = cur[-1]["box"]
            b = it["box"]
            overlap = min(last[3], b[3]) - max(last[1], b[1])
            if overlap < 0.5 * min(last[3] - last[1], b[3] - b[1]):
                rows.append(cur)
                cur = []
        cur.append(it)
    if cur:
        rows.append(cur)
    result = []
    for r_i, r in enumerate(rows):
        for it in sorted(r, key=lambda it: it["box"][0]):
            it["row"] = r_i
            result.append(it)
    return result


def rows_text(items) -> list[str]:
    """把同一行的片段合併成一行字串。"""
    rows = {}
    for it in items:
        rows.setdefault(it.get("row", 0), []).append(it["text"])
    return [" ".join(v) for _, v in sorted(rows.items())]
