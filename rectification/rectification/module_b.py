"""
Module B: perspective rectification and image enhancement of a medication bag.

Input : Module A's corners (TL, TR, BR, BL in original image coordinates).
Output: a front view of the bag, ready for OCR.

Public interface:

    rectify(image, corners, long_side=1600, margin=0.02, aspect="auto")
        -> (rectified BGR image, H 3x3 homography, info dict)

    enhance(image, mode="auto") -> BGR image
        mode: "none", "shadow" (shadow removal + global contrast),
              "full" (shadow removal + CLAHE), "auto" ("shadow" only if the light is uneven).

    process(image, use_enhance=True, enhance_mode="auto") -> dict
        Runs Module A's check_quality, then rectify (+ enhance).

CV methods used (for the report):
  1. Homography from 4 point correspondences (cv2.getPerspectiveTransform),
     image warping with cv2.warpPerspective.
  2. True aspect-ratio estimation of a rectangle seen in perspective
     (Zhang & He, "Whiteboard scanning and image enhancement", 2007):
     the four corners give the camera focal length, which gives the real
     width / height of the bag. Averaging the side lengths instead (the
     simple method) makes a tilted bag look too short or too wide.
  3. Illumination flattening: estimate the paper background with a large
     morphological closing (text removed), divide the image by it, then CLAHE.
"""

import cv2
import numpy as np

DEFAULT_LONG_SIDE = 1600   # long side of the rectified bag in pixels
DEFAULT_MARGIN = 0.02      # enlarge the quadrilateral by this fraction, so text
                           # touching the bag edge is not cut off
ASPECT_MIN, ASPECT_MAX = 0.25, 4.0   # plausible height / width of a bag
FOCAL_MIN, FOCAL_MAX = 0.3, 5.0      # plausible focal length / image long side


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def order_corners(pts):
    """Order 4 points as TL, TR, BR, BL (same convention as Module A)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]])


def expand_quad(corners, margin):
    """Move every corner away from the centre by margin * (corner - centre)."""
    c = np.asarray(corners, dtype=np.float64)
    centre = c.mean(axis=0)
    return centre + (c - centre) * (1.0 + margin)


def naive_aspect(corners):
    """height / width from the average lengths of opposite sides."""
    tl, tr, br, bl = corners
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    return h / max(w, 1e-9)


def estimate_aspect(corners, image_shape):
    """Real height / width of the rectangle seen in perspective.

    Zhang & He (2007). Assumes square pixels and the principal point at the
    image centre, which holds for phone photos that were not cropped.
    Returns (aspect, method, focal_length or None). Falls back to the
    side-length average when the photo is almost frontal (focal length cannot
    be determined) or the estimate is implausible.
    """
    h_img, w_img = image_shape[:2]
    u0, v0 = w_img / 2.0, h_img / 2.0
    tl, tr, br, bl = np.asarray(corners, dtype=np.float64)
    # Zhang & He naming: m1 = TL, m2 = TR, m3 = BL, m4 = BR (homogeneous)
    m1, m2, m3, m4 = (np.array([p[0], p[1], 1.0]) for p in (tl, tr, bl, br))

    k2 = np.dot(np.cross(m1, m4), m3) / np.dot(np.cross(m2, m4), m3)
    k3 = np.dot(np.cross(m1, m4), m2) / np.dot(np.cross(m3, m4), m2)
    n2 = k2 * m2 - m1       # image of the width direction (vanishing point)
    n3 = k3 * m3 - m1       # image of the height direction

    fallback = naive_aspect(np.array([tl, tr, br, bl]))
    # Almost frontal: both vanishing points at infinity, focal length unknown,
    # but then the image is an affine view and side lengths are already correct
    if abs(n2[2]) < 1e-6 or abs(n3[2]) < 1e-6:
        return fallback, "affine", None

    f2 = -((n2[0] * n3[0] - (n2[0] * n3[2] + n2[2] * n3[0]) * u0 + n2[2] * n3[2] * u0 ** 2)
           + (n2[1] * n3[1] - (n2[1] * n3[2] + n2[2] * n3[1]) * v0 + n2[2] * n3[2] * v0 ** 2)) \
        / (n2[2] * n3[2])
    long_side = max(w_img, h_img)
    if not f2 > 0 or not FOCAL_MIN * long_side <= np.sqrt(f2) <= FOCAL_MAX * long_side:
        return fallback, "naive (focal length implausible)", None

    f = np.sqrt(f2)
    a_inv = np.linalg.inv(np.array([[f, 0, u0], [0, f, v0], [0, 0, 1.0]]))
    w_len = np.linalg.norm(a_inv @ n2)
    h_len = np.linalg.norm(a_inv @ n3)
    aspect = h_len / max(w_len, 1e-12)
    if not ASPECT_MIN <= aspect <= ASPECT_MAX:
        return fallback, "naive (aspect implausible)", None
    return aspect, "zhang_he", float(f)


# ---------------------------------------------------------------------------
# Rectification
# ---------------------------------------------------------------------------
def rectify(image, corners, long_side=DEFAULT_LONG_SIDE, margin=DEFAULT_MARGIN, aspect="auto"):
    """Warp the bag to a front view.

    aspect: "auto" (Zhang & He with fallback), "naive" (average side lengths),
            or a number (height / width, e.g. measured with a ruler).
    """
    c = order_corners(corners)
    if aspect == "auto":
        ratio, method, focal = estimate_aspect(c, image.shape)
    elif aspect == "naive":
        ratio, method, focal = naive_aspect(c), "naive", None
    else:
        ratio, method, focal = float(aspect), "given", None

    if ratio >= 1:
        out_h, out_w = long_side, int(round(long_side / ratio))
    else:
        out_w, out_h = long_side, int(round(long_side * ratio))

    # Map the corners to the inner rectangle and let the margin fall outside it,
    # so text right at the bag edge stays in the output
    src = c.astype(np.float32)
    mx, my = margin * out_w / 2, margin * out_h / 2
    dst = np.float32([[mx, my], [out_w - 1 - mx, my], [out_w - 1 - mx, out_h - 1 - my],
                      [mx, out_h - 1 - my]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, H, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    info = {"aspect": round(float(ratio), 4), "aspect_method": method,
            "focal_px": None if focal is None else round(focal, 1),
            "naive_aspect": round(float(naive_aspect(c)), 4),
            "size": [out_w, out_h]}
    return warped, H, info


# ---------------------------------------------------------------------------
# Enhancement
# ---------------------------------------------------------------------------
def flatten_illumination(image):
    """Remove shadows and uneven lighting.

    Text is thin and dark, so a large morphological closing removes it and leaves
    an estimate of the paper brightness at every pixel. Dividing by that estimate
    makes the paper uniformly white while keeping the text.
    """
    h, w = image.shape[:2]
    k = max(15, (min(h, w) // 30) | 1)            # larger than a character stroke
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    out = np.empty_like(image)
    for ch in range(image.shape[2]):
        plane = image[..., ch]
        background = cv2.morphologyEx(plane, cv2.MORPH_CLOSE, kernel)
        background = cv2.GaussianBlur(background, (0, 0), k / 3)
        out[..., ch] = cv2.divide(plane, background, scale=255)
    return out


ENHANCE_MODES = ("none", "shadow", "full", "auto")
DEFAULT_ENHANCE = "shadow"   # change after comparing the modes with evaluate_rectification.py
UNEVEN_LIGHT = 1.20        # "auto": flatten only when the brightest / darkest paper area exceeds this


def illumination_ratio(image):
    """How uneven the light on the paper is: bright / dark percentile of the
    estimated paper brightness (1.0 = perfectly even)."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, int(64 * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA)
    background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    lo, hi = np.percentile(background, [5, 95])
    return float(hi / max(lo, 1.0))


def stretch_contrast(image, low=1, high=99):
    """Global (not local) contrast stretch: the same mapping for the whole image,
    so paper texture and creases are not amplified more than the text."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    lo, hi = np.percentile(L, [low, high])
    if hi - lo > 10:
        lab[..., 0] = np.clip((L.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def enhance(image, mode=DEFAULT_ENHANCE, clahe_clip=2.0):
    """Improve a rectified bag for OCR.

    mode:
      "none"    no change
      "shadow"  remove shadows / uneven light, then a global contrast stretch.
                No local contrast enhancement, so creases are not amplified.
      "full"    remove shadows, then CLAHE (local contrast). Strongest; it also
                amplifies creases and paper texture on crumpled bags.
      "auto"    "shadow" when the light on the bag is uneven, otherwise "none".
    """
    if mode == "none":
        return image.copy()
    if mode == "auto":
        return enhance(image, "shadow" if illumination_ratio(image) > UNEVEN_LIGHT else "none")
    flat = flatten_illumination(image)
    if mode == "shadow":
        return stretch_contrast(flat)
    if mode == "full":
        lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(lab[..., 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    raise ValueError(f"unknown enhance mode {mode!r}, use one of {ENHANCE_MODES}")


# ---------------------------------------------------------------------------
# Full step: Module A -> Module B
# ---------------------------------------------------------------------------
def process(image, use_enhance=True, require_quality=False, enhance_mode=DEFAULT_ENHANCE,
            **rectify_kwargs):
    """Run Module A, then rectify (and enhance) the bag.

    require_quality=False rectifies whenever corners were found, even if Module A
    asked for a retake (useful for evaluation). Returns a dict with:
      module_a, rectified (or None), enhanced (or None), H, info
    """
    from module_a import check_quality
    result = check_quality(image)
    out = {"module_a": result, "rectified": None, "enhanced": None, "H": None, "info": None}
    if result["corners"] is None or (require_quality and not result["quality_ok"]):
        return out
    rect, H, info = rectify(image, result["corners"], **rectify_kwargs)
    out.update(rectified=rect, H=H, info=info,
               enhanced=enhance(rect, enhance_mode) if use_enhance else None)
    info["enhance_mode"] = enhance_mode
    return out


if __name__ == "__main__":
    import sys
    from pathlib import Path
    from module_a import load_image

    if len(sys.argv) != 3:
        print("Usage: python module_b.py <photo> <output_folder>")
        sys.exit(1)
    photo, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    res = process(load_image(photo))
    a = res["module_a"]
    if res["rectified"] is None:
        print(f"{photo.name}: no bag found ({a['retake_reason']})")
        sys.exit(0)
    cv2.imwrite(str(out_dir / f"{photo.stem}_rectified.jpg"), res["rectified"])
    cv2.imwrite(str(out_dir / f"{photo.stem}_enhanced.jpg"), res["enhanced"])
    print(f"{photo.name}: quality_ok={a['quality_ok']} reason={a['retake_reason']} {res['info']}")