"""拍照引導：每秒分析數張預覽畫面，判斷光線、藥袋位置、距離、角度、模糊、反光。

一次只回傳「一個」最優先要修正的問題，搭配語音與畫面框線。

CV 方法：
  - 亮度：HSV 色彩空間的 V 通道平均
  - 模糊：Laplacian 變異數（越小越糊）
  - 反光：HSV 中 V 很高且 S 很低的像素（白色鏡面反射）比例 + 最大連通區塊
  - 位置/距離/角度：document.detect_document 找四角後計算面積比與對邊比
"""
from __future__ import annotations

import cv2
import numpy as np

from .document import detect_document, quad_metrics, warp_document

# 門檻（可依實測調整，報告中可做敏感度分析）
TH = {
    "dark": 70,            # V 平均 < 70 → 太暗
    "bright": 235,         # V 平均 > 235 → 過曝
    "blur": 80.0,          # Laplacian 變異數 < 80 → 模糊（於 640 寬的藥袋區域計算）
    "glare_ratio": 0.012,  # 反光像素比例 > 1.2%
    "glare_blob": 0.004,   # 最大反光區塊 > 0.4% 藥袋面積
    "near": 0.30,          # 藥袋佔畫面 < 30% → 太遠
    "far": 0.92,           # 佔 > 92% 或貼邊 → 太近
    "skew": 0.72,          # 對邊比 < 0.72 → 太斜
}

# 優先順序：先能看到藥袋，再處理距離、角度、穩定度，最後反光
HINTS = {
    "too_dark": "光線太暗，請開燈或移到亮一點的地方",
    "too_bright": "畫面太亮，請避開直射的燈光",
    "no_document": "請把藥袋放在桌上，整個藥袋放進畫面裡",
    "too_far": "再靠近一點",
    "too_near": "再退後一點，讓四個角都在畫面裡",
    "skewed": "手機請拿正，和藥袋平行",
    "blurry": "請拿穩，不要晃動",
    "glare": "有反光，請把手機稍微轉一下",
    "ok": "很好，請不要動，準備拍照",
}


def glare_stats(bgr: np.ndarray) -> dict:
    """反光 = 比「紙張本身的白」更亮、而且幾乎沒有顏色的成塊區域。

    紙張亮度用 V 通道的第 60 百分位估計（藥袋大部分面積是底色），
    門檻 = 紙張亮度 + 12，限制在 240~252 之間，避免把白紙本身當成反光。
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    paper = float(np.percentile(v, 60))
    th = float(np.clip(paper + 12, 240, 252))
    m = ((v >= th) & (s <= 40)).astype(np.uint8) * 255
    # 開運算去掉零星亮點，只留「一塊一塊」的反光
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    total = m.size
    ratio = float(np.count_nonzero(m)) / total
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    biggest = float(stats[1:, cv2.CC_STAT_AREA].max()) / total if n > 1 else 0.0
    return {"ratio": ratio, "biggest_blob": biggest, "mask": m, "threshold": th}


def blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def analyze_frame(bgr: np.ndarray) -> dict:
    """分析一張預覽畫面，回傳每項檢查結果 + 一個最優先的提示。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v_mean = float(hsv[..., 2].mean())

    checks = {"brightness": v_mean}
    corners, method = detect_document(bgr)
    checks["document_found"] = corners is not None
    checks["detect_method"] = method

    issue = None
    if v_mean < TH["dark"]:
        issue = "too_dark"
    elif v_mean > TH["bright"]:
        issue = "too_bright"
    elif corners is None:
        issue = "no_document"

    if corners is not None:
        qm = quad_metrics(corners, bgr.shape)
        checks.update(qm)
        warped, _ = warp_document(bgr, corners, out_width=640)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        checks["blur"] = blur_score(gray)
        gs = glare_stats(warped)
        checks["glare_ratio"] = gs["ratio"]
        checks["glare_blob"] = gs["biggest_blob"]
        if issue is None:
            if qm["area_ratio"] < TH["near"]:
                issue = "too_far"
            elif qm["area_ratio"] > TH["far"] or qm["touching_edge"]:
                issue = "too_near"
            elif qm["skew"] < TH["skew"]:
                issue = "skewed"
            elif checks["blur"] < TH["blur"]:
                issue = "blurry"
            elif gs["ratio"] > TH["glare_ratio"] or gs["biggest_blob"] > TH["glare_blob"]:
                issue = "glare"

    issue = issue or "ok"
    return {
        "ok": issue == "ok",
        "issue": issue,
        "hint": HINTS[issue],
        # 給前端畫框用的正規化座標（0~1）
        "corners": (corners / np.array([w, h])).round(4).tolist() if corners is not None else None,
        "checks": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in checks.items()},
    }
