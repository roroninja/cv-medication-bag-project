"""
Module A: image quality assessment and medication bag localization.

Public interface (agreed with the integration lead and Module B):

    check_quality(image) -> dict
        image : BGR numpy array at original resolution
        returns {
            "quality_ok":    bool,
            "retake_reason": None or one of RETAKE_REASONS,
            "corners":       [[x, y], ...] ordered TL, TR, BR, BL in original
                             image coordinates, or None if no bag was found,
            "metrics":       dict of the raw quality values (for tuning/reports),
        }

All thresholds live in THRESHOLDS. The current values are initial guesses and
must be tuned on our own photos (compare photos OCR reads correctly vs. not).
"""

import cv2
import numpy as np
from PIL import Image, ImageOps

# Order also defines priority: only the first failing reason is reported.
RETAKE_REASONS = ["no_bag", "cut_off", "too_far", "too_dark",
                  "too_tilted", "blurry", "glare"]

THRESHOLDS = {
    "min_area_ratio": 0.15,     # bag area / image area; below -> too_far
    "min_border_margin": 0.01,  # min corner distance to image border / short side
    "max_side_ratio": 1.45,     # longest / shortest of opposite side pairs
    "max_angle_dev": 25.0,      # max deviation of a corner angle from 90 deg
    "min_brightness": 70.0,     # mean gray level inside the bag (0-255)
    "min_sharpness": 60.0,      # variance of Laplacian on normalized bag image
    "max_glare_ratio": 0.02,    # glare pixels / bag pixels
    "max_glare_blob": 0.008,    # largest glare blob / bag pixels
}

WORK_LONG_SIDE = 600           # detection runs on a downscaled copy
FULL_FRAME_AREA = 0.90         # bag area ratio above which the bag fills the frame
CLEAR_MARGIN = 0.05            # paper outline this far from a border leaves background visible
TEXT_STRIP = 0.02              # width of the border strip checked for printed text
TEXT_COVER = 0.50              # text covering this much of a border strip reaches that border
REFINE_BAND = 0.03             # contour points within this distance belong to a side
REFINE_TRIM = 0.15             # ignore this fraction at both ends of each side
REFINE_FINE_EPS = 0.01         # finer polygon used to detect cut corners
REFINE_RADIUS = 0.10           # vertices this close to a corner indicate a cut corner
NORM_SIZE = (600, 800)         # (w, h) of the normalized bag used for metrics


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_image(path):
    """Read an image and apply its EXIF orientation (phone photos)."""
    pil = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def order_corners(pts):
    """Order 4 points as TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()          # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def touched_sides(corners, shape, tol):
    """Image borders (left/top/right/bottom) that the quadrilateral touches,
    with tolerance tol given as a fraction of the shorter image side."""
    h, w = shape[:2]
    t = tol * min(h, w)
    xs, ys = corners[:, 0], corners[:, 1]
    sides = []
    if xs.min() <= t:
        sides.append("left")
    if ys.min() <= t:
        sides.append("top")
    if xs.max() >= w - 1 - t:
        sides.append("right")
    if ys.max() >= h - 1 - t:
        sides.append("bottom")
    return sides


def side_lengths(c):
    """Lengths of top, right, bottom, left sides for ordered corners."""
    return [float(np.linalg.norm(c[i] - c[(i + 1) % 4])) for i in range(4)]


def corner_angles(c):
    """Interior angle (degrees) at each ordered corner."""
    angles = []
    for i in range(4):
        a, b, p = c[i - 1], c[(i + 1) % 4], c[i]
        v1, v2 = a - p, b - p
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        angles.append(float(np.degrees(np.arccos(np.clip(cos, -1, 1)))))
    return angles


# ---------------------------------------------------------------------------
# Bag localization
# ---------------------------------------------------------------------------
def _quad_from_hull(cnt):
    """Fit a quadrilateral to the convex hull of a contour.
    Falls back to the minimum-area rectangle if no 4-point fit exists."""
    hull = cv2.convexHull(cnt)
    peri = cv2.arcLength(hull, True)
    for eps in np.arange(0.01, 0.12, 0.005):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32), hull
        if len(approx) < 4:
            break
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32), hull


def _text_mask(small):
    """Printed text merges into solid regions after edge detection and dilation,
    while plain backgrounds stay empty."""
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 30, 100)
    blob = cv2.dilate(edges, np.ones((5, 5), np.uint8), iterations=3)
    return cv2.morphologyEx(blob, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))


def _blob_candidates(small):
    """Strategy 1 (text blob): the bag is full of printed text, so its edges
    merge into one solid blob, which outlines the bag."""
    contours, _ = cv2.findContours(_text_mask(small), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _text_sides(small):
    """Image borders reached by printed text: text covering a large part of the
    strip along a border means the bag continues beyond that border."""
    mask = _text_mask(small) > 0
    k = max(3, int(TEXT_STRIP * min(mask.shape)))
    cover = {"left": mask[:, :k].mean(), "top": mask[:k, :].mean(),
             "right": mask[:, -k:].mean(), "bottom": mask[-k:, :].mean()}
    return [s for s, c in cover.items() if c >= TEXT_COVER]


def _clear_sides(quad, shape):
    """Number of image borders the quadrilateral stays clearly away from."""
    h, w = shape[:2]
    t = CLEAR_MARGIN * min(h, w)
    xs, ys = quad[:, 0], quad[:, 1]
    return int(xs.min() >= t) + int(ys.min() >= t) + int(xs.max() <= w - 1 - t) + int(ys.max() <= h - 1 - t)


def _paper_candidates(small):
    """Strategy 2 (white paper): bright, low-saturation region.
    Traces the bag outline more tightly on textured backgrounds."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    if hsv[..., 2].std() < 10:          # nearly uniform image: nothing to separate
        return []
    otsu, _ = cv2.threshold(hsv[..., 2], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((hsv[..., 2] > otsu) & (hsv[..., 1] < 70)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours


def _best_candidate(contours, img_shape, min_area=0.05, min_fit=0.85):
    """Largest contour whose hull is well approximated by a plausible quadrilateral."""
    h, w = img_shape[:2]
    area = h * w
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        if cv2.contourArea(cnt) < min_area * area:
            break
        quad, hull = _quad_from_hull(cnt)
        qa, ha = cv2.contourArea(quad), cv2.contourArea(hull)
        fit = min(qa, ha) / (max(qa, ha) + 1e-9)
        angles = corner_angles(order_corners(quad))
        if fit >= min_fit and all(50 <= a <= 130 for a in angles):
            return {"quad": quad, "area": qa / area, "contour": cnt,
                    "touched": touched_sides(quad, img_shape, THRESHOLDS["min_border_margin"])}
    return None


def _line_intersection(l1, l2):
    """Intersection of two lines given as (vx, vy, x0, y0), or None if parallel."""
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    a = np.array([[vx1, -vx2], [vy1, -vy2]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    t = np.linalg.solve(a, np.array([x2 - x1, y2 - y1]))[0]
    return np.array([x1 + t * vx1, y1 + t * vy1])


def _refine_cut_corners(quad, contour, shape):
    """Move curled, folded or cut corners to the intersection of the two
    neighbouring sides, each fitted as a straight line (cv2.fitLine).

    Only "cut" corners are moved: such a corner becomes a short extra edge, so a
    finer polygon approximation has two or more vertices close to that corner.
    Well-formed corners are already accurate and are kept unchanged."""
    q = order_corners(quad)
    h, w = shape[:2]
    pts = contour.reshape(-1, 2).astype(np.float32)
    band = REFINE_BAND * min(h, w)

    hull = cv2.convexHull(contour)
    fine = cv2.approxPolyDP(hull, REFINE_FINE_EPS * cv2.arcLength(hull, True), True).reshape(-1, 2)
    radius = REFINE_RADIUS * min(h, w)
    cut = [np.sum(np.linalg.norm(fine - c, axis=1) < radius) >= 2 for c in q]
    if not any(cut):
        return q

    # Fit one straight line per side, using contour points near the middle part
    # of the side (the ends are where curling happens)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        ab = b - a
        t = np.clip(((pts - a) @ ab) / (ab @ ab + 1e-9), 0, 1)
        dist = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        sel = pts[(dist < band) & (t > REFINE_TRIM) & (t < 1 - REFINE_TRIM)]
        on_border = (sel[:, 0] <= 1) | (sel[:, 1] <= 1) | (sel[:, 0] >= w - 2) | (sel[:, 1] >= h - 2)
        sel = sel[~on_border]
        if len(sel) < 10:                      # e.g. side lies on the frame border
            d = ab / (np.linalg.norm(ab) + 1e-9)
            lines.append((d[0], d[1], a[0], a[1]))
        else:
            lines.append(tuple(cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()))

    refined = q.copy()
    for i in range(4):                         # corner i joins side i-1 and side i
        if cut[i]:
            p = _line_intersection(lines[i - 1], lines[i])
            if p is not None:
                refined[i] = [np.clip(p[0], 0, w - 1), np.clip(p[1], 0, h - 1)]

    # Sanity checks: plausible angles and no large change of area
    if not all(50 <= a <= 130 for a in corner_angles(refined)):
        return q
    if abs(cv2.contourArea(refined) - cv2.contourArea(q)) > 0.2 * cv2.contourArea(q):
        return q
    return refined


def _locate(image):
    """Find the bag quadrilateral.
    Returns (corners in original coordinates ordered TL,TR,BR,BL, method, text_sides)
    or (None, None, []). method is one of "full_frame", "paper", "blob".
    text_sides lists the borders reached by printed text; it is empty when a clean
    paper outline lies inside the frame (the text blob may then leak into a
    textured background, so it says nothing about the bag)."""
    h, w = image.shape[:2]
    scale = min(1.0, WORK_LONG_SIDE / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale)))

    blob = _best_candidate(_blob_candidates(small), small.shape)
    paper = _best_candidate(_paper_candidates(small), small.shape)

    paper_inside = paper is not None and not paper["touched"] and paper["area"] >= 0.3
    text_sides = [] if paper_inside else _text_sides(small)

    # A paper outline that stays clear of two or more borders shows background
    # around the bag. A looser fit is accepted here because shadows on the bag
    # make its outline ragged. One clear border alone is not enough: a bag that
    # fills the frame can leave a small gap on one side.
    loose = paper or _best_candidate(_paper_candidates(small), small.shape, min_fit=0.75)
    background_visible = paper_inside or (
        loose is not None and loose["area"] >= 0.3 and _clear_sides(loose["quad"], small.shape) >= 2)

    # The bag fills the whole frame (close-up or already cropped photo).
    # The text blob alone is not enough: on a textured background or with a second
    # bag behind it, it can cover the frame even though background is visible.
    if blob is not None and blob["area"] >= FULL_FRAME_AREA and not background_visible:
        # The outline of the text blob follows the bag where its edges are visible
        # and the frame border elsewhere, which is closer than the four image corners
        return order_corners(blob["quad"] / scale), "full_frame", text_sides

    # Prefer the tighter white-paper outline, unless it leaks into a white
    # background, i.e. it touches more image borders than the text blob
    if paper is not None and (blob is None or len(paper["touched"]) <= len(blob["touched"])):
        quad = _refine_cut_corners(paper["quad"], paper["contour"], small.shape)
        return order_corners(quad / scale), "paper", text_sides
    if blob is not None:
        # The text blob may include a thin strip of background; a slightly larger
        # outline is safer than one that cuts off printed text
        return order_corners(blob["quad"] / scale), "blob", text_sides
    return None, None, []


def detect_bag(image):
    """Return (corners ordered TL,TR,BR,BL in original coordinates, method) or (None, None)."""
    corners, method, _ = _locate(image)
    return corners, method


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------
def compute_metrics(image, corners):
    h, w = image.shape[:2]
    c = np.asarray(corners, dtype=np.float32)
    sides = side_lengths(c)                         # top, right, bottom, left
    angles = corner_angles(c)

    margin = min(min(x, y, w - 1 - x, h - 1 - y) for x, y in c) / min(h, w)
    side_ratio = max(max(sides[0], sides[2]) / (min(sides[0], sides[2]) + 1e-9),
                     max(sides[1], sides[3]) / (min(sides[1], sides[3]) + 1e-9))

    # Normalize the bag to a fixed size so sharpness does not depend on resolution
    dst = np.float32([[0, 0], [NORM_SIZE[0], 0], [NORM_SIZE[0], NORM_SIZE[1]], [0, NORM_SIZE[1]]])
    norm = cv2.warpPerspective(image, cv2.getPerspectiveTransform(c, dst), NORM_SIZE)
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(norm, cv2.COLOR_BGR2HSV)

    glare = ((hsv[..., 2] > 240) & (hsv[..., 1] < 40)).astype(np.uint8)
    n_lab, _, stats, _ = cv2.connectedComponentsWithStats(glare, connectivity=8)
    largest_blob = stats[1:, cv2.CC_STAT_AREA].max() if n_lab > 1 else 0
    total = gray.size

    return {
        "area_ratio": float(cv2.contourArea(c) / (h * w)),
        "border_margin": float(margin),
        "touched_sides": "+".join(touched_sides(c, image.shape, THRESHOLDS["min_border_margin"])),
        "side_ratio": float(side_ratio),
        "angle_dev": float(max(abs(a - 90.0) for a in angles)),
        "brightness": float(gray.mean()),
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "glare_ratio": float(glare.sum() / total),
        "glare_blob": float(largest_blob / total),
    }


def _is_cut_off(touched, text_sides=""):
    """The bag may touch two opposite borders (it fills the width or the height
    of the frame); touching any other combination of borders means part of the
    bag is probably outside the frame. Borders reached by printed text count as
    touched, because the outline can stop short of the border in a shadow."""
    sides = set(filter(None, touched.split("+"))) | set(filter(None, text_sides.split("+")))
    return bool(sides) and sides not in ({"left", "right"}, {"top", "bottom"})


def decide(m, th=THRESHOLDS):
    """Return the first failing reason in priority order, or None.
    A full-frame photo has no visible border, so cut_off / too_far / too_tilted
    cannot be judged from the outline and are skipped."""
    full = m.get("detect_method") == "full_frame"
    checks = [
        ("cut_off", not full and _is_cut_off(m["touched_sides"], m.get("text_sides", ""))),
        ("too_far", not full and m["area_ratio"] < th["min_area_ratio"]),
        ("too_dark", m["brightness"] < th["min_brightness"]),
        ("too_tilted", not full and (m["side_ratio"] > th["max_side_ratio"]
                                     or m["angle_dev"] > th["max_angle_dev"])),
        ("blurry", m["sharpness"] < th["min_sharpness"]),
        ("glare", m["glare_ratio"] > th["max_glare_ratio"] or m["glare_blob"] > th["max_glare_blob"]),
    ]
    for reason, failed in checks:
        if failed:
            return reason
    return None


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def _large_region_touches_border(image):
    """True if a large bright paper-like region touches the image border,
    which usually means the bag is partly outside the frame."""
    h, w = image.shape[:2]
    scale = min(1.0, WORK_LONG_SIDE / max(h, w))
    small = cv2.resize(image, (int(w * scale), int(h * scale)))
    sh, sw = small.shape[:2]
    for cnt in list(_paper_candidates(small)) + list(_blob_candidates(small)):
        if cv2.contourArea(cnt) < 0.15 * sh * sw:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= 2 or y <= 2 or x + bw >= sw - 3 or y + bh >= sh - 3:
            return True
    return False


def check_quality(image, thresholds=THRESHOLDS):
    corners, method, text_sides = _locate(image)
    if corners is None:
        reason = "cut_off" if _large_region_touches_border(image) else "no_bag"
        return {"quality_ok": False, "retake_reason": reason,
                "corners": None, "metrics": {"detect_method": None}}
    metrics = compute_metrics(image, corners)
    metrics["detect_method"] = method
    metrics["text_sides"] = "+".join(text_sides)
    reason = decide(metrics, thresholds)
    return {"quality_ok": reason is None, "retake_reason": reason,
            "corners": corners.astype(np.float64).round(1).tolist(), "metrics": metrics}


def draw_result(image, result):
    """Overlay the detected bag, corner order and verdict for visual checking."""
    vis = image.copy()
    scale = max(vis.shape[:2]) / 1000.0
    thick = max(2, int(3 * scale))
    color = (0, 200, 0) if result["quality_ok"] else (0, 0, 255)
    if result["corners"] is not None:
        c = np.int32(result["corners"])
        cv2.polylines(vis, [c], True, color, thick)
        for i, (x, y) in enumerate(c):
            cv2.circle(vis, (int(x), int(y)), int(10 * scale), (0, 165, 255), -1)
            cv2.putText(vis, ["TL", "TR", "BR", "BL"][i], (int(x) + 12, int(y) - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (0, 165, 255), thick)
    label = "OK" if result["quality_ok"] else f"RETAKE: {result['retake_reason']}"
    cv2.putText(vis, label, (int(20 * scale), int(50 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4 * scale, color, thick + 1)
    return vis
