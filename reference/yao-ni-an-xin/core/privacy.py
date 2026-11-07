"""個資定位與遮蔽。

原則：寧可多遮，不可漏遮。遮蔽發生在「任何資料離開這台筆電之前」，
之後的 AI 語言模型、資料庫、LINE 訊息都只會看到遮蔽後的內容。

偵測方式：
  1. 標籤法：OCR 找到「姓名、病歷號、出生、身分證、地址…」等標籤，
     遮蔽標籤本身＋同一行右側的值（遇到「藥名、用法」等安全欄位才停）；
     若標籤自成一格，則遮蔽下方對齊的那一格（表格式藥袋）。
  2. 格式法：身分證/居留證字號、7 位以上連續數字（病歷號、卡號、電話）。
  3. 稱謂法：「○○○ 先生/女士/小姐」。
  4. 條碼與 QR code：OpenCV QRCodeDetector / BarcodeDetector，
     另以梯度方向（Scharr）找條碼紋理作備援。
"""
from __future__ import annotations

import re

import cv2
import numpy as np

PII_LABELS = ["姓名", "病患", "患者", "病人", "病歷號", "病歷", "病號", "身分證", "身份證",
              "統一證號", "出生", "生日", "年齡", "性別", "地址", "住址", "健保卡", "卡號", "床號",
              "電話", "手機", "收件人", "Name", "NAME", "Chart", "ID No"]
SAFE_LABELS = ["藥名", "藥品", "品名", "用法", "用量", "劑量", "頻率", "天數", "日數", "數量",
               "總量", "調劑", "領藥", "處方", "醫師", "藥師", "科別", "外觀", "副作用", "注意",
               "適應", "用途", "飯前", "飯後", "睡前"]

# OCR 常把 0/O、1/I/l 認錯，比對身分證前先正規化
_ID_RE = re.compile(r"[A-Z][12389]\d{8}")
_LONG_DIGITS = re.compile(r"\d[\d\-\s]{5,}\d")
# OCR 把「姓名」認錯成「放名」「姓各」之類：「?名:」但不是藥名/品名/學名/商品名
_FUZZY_NAME_LABEL = re.compile(r"(?:^|[^\u4e00-\u9fff])(?![藥品學商稱])[\u4e00-\u9fff]名\s*[:：]"
                               r"|姓[\u4e00-\u9fff]\s*[:：]|病[\u4e00-\u9fff]號")
_HONORIFIC = re.compile(r"[一-鿿]{2,4}\s*(先生|女士|小姐|君)")


def _norm_for_id(t: str) -> str:
    t = t.upper().replace(" ", "")
    head, tail = t[:1], t[1:]
    return head + tail.replace("O", "0").replace("I", "1").replace("L", "1")


def _digit_count(s: str) -> int:
    return sum(ch.isdigit() for ch in s)


def text_is_pii(text: str) -> str | None:
    """純文字層面判斷，回傳原因或 None。"""
    t = text.replace(" ", "")
    if any(lbl in t for lbl in PII_LABELS) or _FUZZY_NAME_LABEL.search(text):
        return "label"
    nt = _norm_for_id(t)
    if _ID_RE.search(nt) or _ID_RE.search(re.sub(r"(?<=[A-Z])[O]|(?<=\d)[O]", "0", t.upper())):
        return "id_number"
    for m in _LONG_DIGITS.finditer(text):
        if _digit_count(m.group()) >= 7:
            return "long_number"
    if _HONORIFIC.search(t):
        return "honorific"
    return None


def scrub_text(text: str) -> str:
    """最後一道防線：在送出的文字中再把可疑字串換掉。"""
    text = _ID_RE.sub("[已遮蔽]", text)
    text = _LONG_DIGITS.sub(lambda m: "[已遮蔽]" if _digit_count(m.group()) >= 7 else m.group(), text)
    text = _HONORIFIC.sub("[已遮蔽]", text)
    return text


def _same_row(a, b):
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    return overlap > 0.5 * min(a[3] - a[1], b[3] - b[1])


def _label_only(text: str) -> bool:
    t = re.sub(r"[\s:：]", "", text)
    return any(t == lbl or (t.startswith(lbl) and len(t) <= len(lbl) + 1) for lbl in PII_LABELS)


def find_pii_items(items):
    """回傳要遮蔽的 OCR 片段索引與原因。"""
    hits = {}
    for i, it in enumerate(items):
        why = text_is_pii(it["text"])
        if why:
            hits[i] = why
    # 標籤 → 同一行右側的值
    for i, why in list(hits.items()):
        if why != "label":
            continue
        a = items[i]["box"]
        right = [j for j, it in enumerate(items)
                 if j != i and _same_row(a, it["box"]) and it["box"][0] >= a[0]]
        right.sort(key=lambda j: items[j]["box"][0])
        stopped = False
        for j in right:
            if any(s in items[j]["text"] for s in SAFE_LABELS):
                stopped = True
                break
            hits.setdefault(j, "label_value")
        # 標籤自成一格、右邊沒東西 → 遮下面那一格
        if _label_only(items[i]["text"]) and not right and not stopped:
            h = a[3] - a[1]
            below = [j for j, it in enumerate(items)
                     if 0 <= it["box"][1] - a[3] <= 1.5 * h
                     and min(a[2], it["box"][2]) - max(a[0], it["box"][0]) > 0]
            for j in below[:1]:
                hits.setdefault(j, "label_value_below")
    return hits


# ---------------- 條碼 / QR code ----------------
def find_codes(bgr: np.ndarray, items=None):
    boxes = []
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # QR code
    try:
        ok, pts = cv2.QRCodeDetector().detectMulti(gray)
        if ok and pts is not None:
            for p in pts:
                boxes.append(("qrcode", _pad(_bbox(p), gray.shape, 0.15)))
    except cv2.error:
        pass
    # 一維條碼（OpenCV 4.8+ 內建）
    det_cls = getattr(cv2, "barcode_BarcodeDetector", None) or getattr(getattr(cv2, "barcode", None),
                                                                      "BarcodeDetector", None)
    if det_cls is not None:
        try:
            ok, pts = det_cls().detect(gray)
            if ok and pts is not None:
                for p in np.asarray(pts).reshape(-1, 4, 2):
                    boxes.append(("barcode", _pad(_bbox(p), gray.shape, 0.1)))
        except cv2.error:
            pass
    # 備援：條碼是「大量垂直邊、幾乎沒有水平邊」的區域
    boxes += [("barcode_texture", b) for b in _barcode_by_gradient(gray, items)]
    return boxes


def _bbox(p):
    p = np.asarray(p).reshape(-1, 2)
    return [int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())]


def _pad(b, shape, r):
    h, w = shape[:2]
    dx, dy = int((b[2] - b[0]) * r), int((b[3] - b[1]) * r)
    return [max(0, b[0] - dx), max(0, b[1] - dy), min(w - 1, b[2] + dx), min(h - 1, b[3] + dy)]


def _barcode_by_gradient(gray, items):
    h, w = gray.shape
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=-1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=-1)
    grad = cv2.convertScaleAbs(cv2.subtract(np.abs(gx), np.abs(gy)))
    grad = cv2.blur(grad, (9, 9))
    _, th = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 60), max(5, h // 150)))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, k)
    th = cv2.erode(th, None, iterations=3)
    th = cv2.dilate(th, None, iterations=3)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw * bh < 0.004 * w * h or bh < 0.03 * h or bw < 2.0 * bh:
            continue
        roi_x = np.abs(gx[y:y + bh, x:x + bw]).mean()
        roi_y = np.abs(gy[y:y + bh, x:x + bw]).mean()
        if roi_x < 3.0 * max(roi_y, 1e-3):   # 條碼的垂直邊能量遠大於水平邊
            continue
        # 和中英文字重疊的不算（避免把文字行當條碼）
        if items and any(_iou_frac([x, y, x + bw, y + bh], it["box"]) > 0.3
                         and re.search(r"[A-Za-z一-鿿]", it["text"]) for it in items):
            continue
        out.append(_pad([x, y, x + bw, y + bh], gray.shape, 0.05))
    return out


def _iou_frac(a, b):
    """b 有多少比例落在 a 裡。"""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / area_b


# ---------------- 主函式 ----------------
def mask_pii(bgr: np.ndarray, items):
    """回傳 (masked_img, safe_items, regions)。

    safe_items：被遮的片段 text 改成「■已遮蔽」並標 pii=True，其餘不變。
    """
    img = bgr.copy()
    hits = find_pii_items(items)
    regions = []
    safe_items = []
    for i, it in enumerate(items):
        it = dict(it)
        if i in hits:
            x1, y1, x2, y2 = _pad(it["box"], img.shape, 0.08)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), -1)
            regions.append({"type": hits[i], "box": [x1, y1, x2, y2]})
            it["text"], it["pii"] = "■已遮蔽", True
        else:
            it["pii"] = False
        safe_items.append(it)
    for kind, b in find_codes(bgr, items):
        cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), (0, 0, 0), -1)
        regions.append({"type": kind, "box": b})
    return img, safe_items, regions
