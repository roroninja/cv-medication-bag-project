"""多張照片對齊去反光。

想法：塑膠藥袋的反光位置會隨拍攝角度移動，但字不會。
所以連拍數張（拍的時候提示長輩稍微轉動手機），對齊後，
參考影像中「有反光」的區域，從其他「同位置沒反光」的照片補回來。

CV 方法：
  1. 特徵擷取與比對：ORB（或 SIFT）+ BFMatcher + Lowe ratio test
  2. RANSAC 估計 Homography，把其他張對齊到參考張
  3. 反光遮罩（HSV 高 V 低 S、相對局部背景更亮）
  4. 融合：反光像素取其他張「非反光」候選的中位數，遮罩邊緣羽化避免接縫
  5. 仍救不回的小區塊用 inpaint 修補，並回報「救不回」的比例（太高就請重拍）
"""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from .guidance import glare_stats, blur_score


def _detector(kind: str):
    if kind.upper() == "SIFT" and hasattr(cv2, "SIFT_create"):
        return cv2.SIFT_create(nfeatures=4000), cv2.NORM_L2
    return cv2.ORB_create(nfeatures=5000, scaleFactor=1.2), cv2.NORM_HAMMING


def align_to(ref: np.ndarray, img: np.ndarray, feature: str = "ORB", ref_mask=None, img_mask=None):
    """把 img 對齊到 ref。回傳 (aligned, info)。失敗時 aligned=None。"""
    det, norm = _detector(feature)
    g1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # 反光區域的特徵點不可靠 → 用遮罩排除
    m1 = cv2.bitwise_not(cv2.dilate(ref_mask, np.ones((9, 9), np.uint8))) if ref_mask is not None else None
    m2 = cv2.bitwise_not(cv2.dilate(img_mask, np.ones((9, 9), np.uint8))) if img_mask is not None else None
    k1, d1 = det.detectAndCompute(g1, m1)
    k2, d2 = det.detectAndCompute(g2, m2)
    if d1 is None or d2 is None or len(k1) < 12 or len(k2) < 12:
        return None, {"matches": 0, "inliers": 0}
    bf = cv2.BFMatcher(norm)
    raw = bf.knnMatch(d2, d1, k=2)
    good = [m for m, n in (p for p in raw if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 12:
        return None, {"matches": len(good), "inliers": 0}
    src = np.float32([k2[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k1[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    n_in = int(inl.sum()) if inl is not None else 0
    if H is None or n_in < 12:
        return None, {"matches": len(good), "inliers": n_in}
    h, w = ref.shape[:2]
    aligned = cv2.warpPerspective(img, H, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return aligned, {"matches": len(good), "inliers": n_in}


def choose_reference(images):
    """反光最少、且最清楚的那張當參考。"""
    scores = []
    for im in images:
        gs = glare_stats(im)
        sharp = blur_score(cv2.cvtColor(cv2.resize(im, (640, int(640 * im.shape[0] / im.shape[1]))),
                                        cv2.COLOR_BGR2GRAY))
        scores.append(gs["ratio"] * 100 - min(sharp, 500) / 500.0)
    return int(np.argmin(scores))


def fuse_glare(images, feature: str = "ORB", same_size_width: int | None = None):
    """images：已拉正（尺寸可能略不同）的 BGR 影像串列。回傳 (fused, report)。"""
    if not images:
        raise ValueError("no images")
    if same_size_width:
        images = [cv2.resize(im, (same_size_width, int(round(im.shape[0] * same_size_width / im.shape[1]))))
                  for im in images]
    ref_i = choose_reference(images)
    ref = images[ref_i]
    h, w = ref.shape[:2]
    ref_gs = glare_stats(ref)
    ref_mask = ref_gs["mask"]
    report = {"n_images": len(images), "reference": ref_i,
              "glare_before": round(ref_gs["ratio"], 5), "alignments": []}

    if len(images) == 1 or ref_gs["ratio"] < 1e-4:
        report.update(glare_after=report["glare_before"], unrecovered=report["glare_before"],
                      note="single image or no glare")
        return ref.copy(), report

    candidates, cand_masks = [], []
    for i, im in enumerate(images):
        if i == ref_i:
            continue
        im = cv2.resize(im, (w, h)) if im.shape[:2] != (h, w) else im
        aligned, info = align_to(ref, im, feature, ref_mask, glare_stats(im)["mask"])
        info["index"] = i
        report["alignments"].append(info)
        if aligned is None:
            continue
        candidates.append(aligned)
        cand_masks.append(glare_stats(aligned)["mask"])

    if not candidates:
        report.update(glare_after=report["glare_before"], unrecovered=report["glare_before"],
                      note="alignment failed")
        return ref.copy(), report

    # 反光區域稍微擴張，連反光邊緣的光暈一起換掉
    need = cv2.dilate(ref_mask, np.ones((7, 7), np.uint8)) > 0
    valid = np.stack([cv2.dilate(m, np.ones((5, 5), np.uint8)) == 0 for m in cand_masks])  # N,H,W
    cnt = valid.sum(axis=0)
    recoverable = need & (cnt > 0)
    unrecovered = need & (cnt == 0)

    # 只在「需要補」的像素上算：取沒有反光的候選影像的中位數（NaN 代表該張該點有反光）
    fused = ref.astype(np.float32)
    patch = fused.copy()
    ys, xs = np.nonzero(recoverable)
    if len(ys):
        vals = np.stack([c[ys, xs].astype(np.float32) for c in candidates])   # N,K,3
        ok = valid[:, ys, xs][..., None]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            patch[ys, xs] = np.nanmedian(np.where(ok, vals, np.nan), axis=0)
    # 羽化遮罩，避免補丁邊緣出現明顯接縫
    alpha = cv2.GaussianBlur(recoverable.astype(np.float32), (0, 0), 3)
    alpha = np.where(recoverable, 1.0, alpha)[..., None]
    fused = fused * (1 - alpha) + patch * alpha
    fused = np.clip(fused, 0, 255).astype(np.uint8)

    # 少量救不回的地方用 inpaint 補（只補小區塊，大區塊應請使用者重拍）
    un = unrecovered.astype(np.uint8) * 255
    if un.any():
        fused = cv2.inpaint(fused, un, 3, cv2.INPAINT_TELEA)

    after = glare_stats(fused)["ratio"]
    report.update(glare_after=round(after, 5),
                  recovered=round(float(recoverable.sum()) / need.size, 5),
                  unrecovered=round(float(unrecovered.sum()) / need.size, 5))
    return fused, report
