"""找出藥袋位置（四個角）並做透視校正。

CV 方法：
  1. 邊緣偵測（Canny）+ 形態學閉運算，把藥袋外框連起來
  2. 輪廓偵測（findContours），取面積最大的候選
  3. 多邊形近似（approxPolyDP）找四邊形；失敗則用 Otsu 亮區 + minAreaRect 備援
  4. 由四角計算 Homography，warpPerspective 把藥袋「拉正」
"""
from __future__ import annotations

import cv2
import numpy as np


def order_corners(pts: np.ndarray) -> np.ndarray:
    """回傳順序：左上、右上、右下、左下。"""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def _quad_from_contour(cnt, min_area):
    area = cv2.contourArea(cnt)
    if area < min_area:
        return None
    peri = cv2.arcLength(cnt, True)
    for eps in (0.02, 0.03, 0.04, 0.05):
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(4, 2).astype(np.float32)
    return None


def detect_document(img: np.ndarray, min_area_ratio: float = 0.12):
    """在 BGR 影像中找藥袋四角。

    回傳 (corners[4,2] 或 None, method 字串)。為了速度，內部縮到寬 640 再找。
    """
    h, w = img.shape[:2]
    scale = 640.0 / max(w, h) if max(w, h) > 640 else 1.0
    small = cv2.resize(img, None, fx=scale, fy=scale) if scale != 1.0 else img
    sh, sw = small.shape[:2]
    min_area = min_area_ratio * sh * sw

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    best, method = None, None
    # --- 方法一：Canny 邊緣 + 多邊形近似 ---
    med = float(np.median(gray))
    lo, hi = int(max(0, 0.66 * med)), int(min(255, 1.33 * med))
    edges = cv2.Canny(gray, lo, hi)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        q = _quad_from_contour(c, min_area)
        if q is not None:
            best, method = q, "canny+approxPoly"
            break

    # --- 方法二：藥袋通常比桌面亮 → Otsu 二值化 + 最小外接矩形 ---
    if best is None:
        _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            if cv2.contourArea(c) >= min_area:
                q = _quad_from_contour(c, min_area)
                if q is None:
                    q = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
                    method = "otsu+minAreaRect"
                else:
                    method = "otsu+approxPoly"
                best = q

    if best is None:
        return None, "not_found"
    best = order_corners(best) / scale
    best[:, 0] = np.clip(best[:, 0], 0, w - 1)
    best[:, 1] = np.clip(best[:, 1], 0, h - 1)
    return best, method


def quad_metrics(corners: np.ndarray, img_shape) -> dict:
    """用於拍照引導：面積比例、是否貼邊、透視傾斜程度。"""
    h, w = img_shape[:2]
    tl, tr, br, bl = corners
    area = cv2.contourArea(corners.astype(np.float32))
    top, bottom = np.linalg.norm(tr - tl), np.linalg.norm(br - bl)
    left, right = np.linalg.norm(bl - tl), np.linalg.norm(br - tr)
    # 對邊長度比越接近 1 越正；<0.75 代表斜得厲害
    skew = min(min(top, bottom) / max(top, bottom, 1e-6),
               min(left, right) / max(left, right, 1e-6))
    margin = 0.01 * max(w, h)
    touching = bool((corners[:, 0] <= margin).any() or (corners[:, 0] >= w - 1 - margin).any()
                    or (corners[:, 1] <= margin).any() or (corners[:, 1] >= h - 1 - margin).any())
    return {"area_ratio": float(area / (w * h)), "skew": float(skew), "touching_edge": touching}


def warp_document(img: np.ndarray, corners: np.ndarray, out_width: int = 1400):
    """透視校正：用四角求 Homography，輸出寬 out_width 的正視圖。回傳 (warped, H)。"""
    tl, tr, br, bl = order_corners(corners)
    width_est = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    height_est = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    aspect = height_est / max(width_est, 1e-6)
    out_w = int(out_width)
    out_h = int(round(out_w * aspect))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    H = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], np.float32), dst)
    warped = cv2.warpPerspective(img, H, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    return warped, H


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, int(round(h * width / w))),
                      interpolation=cv2.INTER_CUBIC if width > w else cv2.INTER_AREA)
