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
PAPER_FILL_AREA = 0.95         # white-paper region this large (touching all borders) fills the frame
FULL_FRAME_TEXT_AREA = 0.70    # ... then text covering this much is enough to call it full frame
CLEAR_MARGIN = 0.05            # paper outline this far from a border leaves background visible
TEXT_STRIP = 0.02              # width of the border strip checked for printed text
TEXT_COVER = 0.50              # text covering this much of a border strip reaches that border
REFINE_BAND = 0.03             # contour points within this distance belong to a side
REFINE_TRIM = 0.15             # ignore this fraction at both ends of each side
REFINE_FINE_EPS = 0.01         # finer polygon used to detect cut corners
REFINE_RADIUS = 0.10           # vertices this close to a corner indicate a cut corner
NORM_SIZE = (600, 800)         # (w, h) of the normalized bag used for metrics
GLARE_MIN_V = 240              # glare is at least this bright (0-255)
GLARE_ABOVE_PAPER = 15         # ... and this much brighter than the paper around it
GLARE_MAX_S = 40               # ... and almost colourless (low saturation)
LINE_MIN_LEN = 0.20            # Hough segments shorter than this (x short side) are ignored
LINE_TOP_K = 8                 # strongest candidate lines kept per direction
EDGE_TOL = 0.012               # an outline point within this distance of an edge is supported
SIDE_CONTRAST = 10.0           # min gray-level step across every side of a real bag outline
SIDE_CONTRAST_RATIO = 0.30     # weakest side step / strongest side step
MIN_EDGE_SUPPORT = 0.55        # min fraction of the outline lying on image edges
MIN_COVERAGE = 0.97            # min share of the bag region the outline must contain
COVERAGE_SLIVER = 0.03         # bag outside the outline thinner than this (x short side) is ignored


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


# ---------------------------------------------------------------------------
# Outline verification and line-based refinement (shadows on the bag)
# ---------------------------------------------------------------------------
def _edge_map(small):
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    med = float(np.median(gray))
    return gray, cv2.Canny(gray, int(max(10, 0.5 * med)), int(min(255, 1.2 * med)))


def _edge_support(quad, dist, tol, n=240, region=None):
    """Fraction of points sampled along the outline that lie near an image edge.

    When the bag runs out of the frame, its outline follows the frame border there.
    With region (a mask of the bag region) given, a point on the frame border also
    counts, but only where the bag region actually reaches the border."""
    q = order_corners(quad)
    pts = np.concatenate([q[i] + (q[(i + 1) % 4] - q[i]) * t[:, None]
                          for i in range(4) for t in [np.linspace(0, 1, n // 4, endpoint=False)]])
    h, w = dist.shape
    xy = np.clip(np.round(pts).astype(int), 0, [w - 1, h - 1])
    ok = dist[xy[:, 1], xy[:, 0]] <= tol
    if region is not None:
        near = ((pts[:, 0] <= tol) | (pts[:, 1] <= tol) | (pts[:, 0] >= w - 1 - tol)
                | (pts[:, 1] >= h - 1 - tol))
        ok |= near & (region[xy[:, 1], xy[:, 0]] > 0)
    return float(ok.mean())


def _side_contrast(quad, gray, offset):
    return min(_side_steps(quad, gray, offset))


def _contrast_ok(quad, gray, offset):
    """Every side must show a clear paper-vs-table step, and no side may be much
    weaker than the others: a side that cuts across the bag (e.g. a diagonal where
    the outline skipped a corner) has paper on both sides and only a small step."""
    steps = [x for x in _side_steps(quad, gray, offset) if np.isfinite(x)]
    if not steps:
        return True
    return min(steps) >= SIDE_CONTRAST and min(steps) >= SIDE_CONTRAST_RATIO * max(steps)


def _side_steps(quad, gray, offset):
    """Brightness step between just inside and just outside, for each side
    (inf for a side lying on the frame border).
    A real bag outline separates paper from table on all four sides; a shadow
    border or a printed frame line does not."""
    q = order_corners(quad)
    centre = q.mean(axis=0)
    h, w = gray.shape
    steps = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        t = np.linspace(0.15, 0.85, 40)[:, None]
        p = a + (b - a) * t
        normal = np.array([-(b - a)[1], (b - a)[0]], dtype=np.float32)
        normal /= np.linalg.norm(normal) + 1e-9
        if np.dot(centre - (a + b) / 2, normal) < 0:      # make the normal point inwards
            normal = -normal
        inside, outside = p + normal * offset, p - normal * offset
        # round first, then check the range (a point at x = 446.6 rounds to 447)
        oo = np.round(outside).astype(int)
        ok = (oo[:, 0] >= 0) & (oo[:, 0] < w) & (oo[:, 1] >= 0) & (oo[:, 1] < h)
        if ok.mean() < 0.5:                                # side lies on the frame border
            steps.append(np.inf)
            continue
        oo = oo[ok]
        ii = np.clip(np.round(inside[ok]).astype(int), 0, [w - 1, h - 1])
        diff = gray[ii[:, 1], ii[:, 0]].astype(np.float32) - gray[oo[:, 1], oo[:, 0]]
        steps.append(float(np.median(np.abs(diff))))
    return steps


def _hough_lines(edges, min_len):
    """Long straight segments, merged into lines (theta, rho), split into
    mostly-horizontal and mostly-vertical families."""
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=40, minLineLength=min_len, maxLineGap=12)
    fam = {"h": [], "v": []}
    if segs is None:
        return fam
    for x1, y1, x2, y2 in segs.reshape(-1, 4).astype(np.float32):
        length = np.hypot(x2 - x1, y2 - y1)
        theta = np.arctan2(x2 - x1, -(y2 - y1)) % np.pi       # normal angle
        rho = x1 * np.cos(theta) + y1 * np.sin(theta)
        key = "h" if abs(x2 - x1) >= abs(y2 - y1) else "v"
        for line in fam[key]:                                 # merge almost identical lines
            dt = abs((theta - line[0] + np.pi / 2) % np.pi - np.pi / 2)
            if dt < np.radians(3) and abs(rho - line[1]) < 8:
                line[2] += length
                break
        else:
            fam[key].append([theta, rho, length])
    for key in fam:
        fam[key] = sorted(fam[key], key=lambda l: -l[2])[:LINE_TOP_K]
    return fam


def _intersect_polar(l1, l2):
    a = np.array([[np.cos(l1[0]), np.sin(l1[0])], [np.cos(l2[0]), np.sin(l2[0])]])
    if abs(np.linalg.det(a)) < 1e-6:
        return None
    return np.linalg.solve(a, np.array([l1[1], l2[1]]))


def _region_mask(contour, shape):
    mask = np.zeros(shape[:2], np.uint8)
    if contour is not None:
        cv2.fillPoly(mask, [cv2.convexHull(contour).reshape(-1, 2).astype(np.int32)], 255)
    return mask


def _coverage(quad, region):
    """Share of the bag region (convex hull of its contour) inside the quadrilateral.
    An outline that cuts across the bag (e.g. a diagonal where a corner left the
    frame) leaves part of the region outside."""
    total = cv2.countNonZero(region)
    if total == 0:
        return 1.0
    q = np.zeros_like(region)
    cv2.fillPoly(q, [np.round(order_corners(quad)).astype(np.int32)], 255)
    outside = cv2.bitwise_and(region, cv2.bitwise_not(q))
    # A thin sliver along the sides is normal (the region is a little blurred and
    # padded); only a thick piece of bag outside the outline counts.
    k = max(3, int(COVERAGE_SLIVER * min(region.shape[:2])) | 1)
    outside = cv2.erode(outside, np.ones((k, k), np.uint8))
    return 1.0 - cv2.countNonZero(outside) / total


def _refine_with_lines(quad, small, contour=None):
    """Replace an outline that does not follow real edges (e.g. cut short by a
    shadow on the bag) with the best quadrilateral built from 4 straight lines.

    Candidate = 2 horizontal + 2 vertical Hough lines. It must have plausible
    angles, contain the original outline, lie on edges and show paper-vs-table
    contrast on all four sides. The original is kept unless it fails these checks
    and a candidate passes them."""
    gray, edges = _edge_map(small)
    h, w = gray.shape
    short = min(h, w)
    dist = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    tol, offset = EDGE_TOL * short, 0.012 * short + 3
    q0 = order_corners(quad)
    region = _region_mask(contour, gray.shape) if contour is not None else None

    def good(q):
        return (_edge_support(q, dist, tol, region=region) >= MIN_EDGE_SUPPORT
                and _contrast_ok(q, gray, offset)
                and (region is None or _coverage(q, region) >= MIN_COVERAGE))

    if good(q0):
        return q0, False
    fam = _hough_lines(edges, int(LINE_MIN_LEN * short))
    if region is not None:
        # Where the bag runs out of the frame, the frame border is one of its sides
        reach = 0.02 * short
        if cv2.countNonZero(region[:2, :]) > reach:
            fam["h"].append([np.pi / 2, 0.0, 0.0])
        if cv2.countNonZero(region[-2:, :]) > reach:
            fam["h"].append([np.pi / 2, float(h - 1), 0.0])
        if cv2.countNonZero(region[:, :2]) > reach:
            fam["v"].append([0.0, 0.0, 0.0])
        if cv2.countNonZero(region[:, -2:]) > reach:
            fam["v"].append([0.0, float(w - 1), 0.0])
    area0 = cv2.contourArea(q0)
    margin = 0.02 * short
    best, best_score = None, -1.0
    hs, vs = fam["h"], fam["v"]
    for i in range(len(hs)):
        for j in range(i + 1, len(hs)):
            for k in range(len(vs)):
                for m in range(k + 1, len(vs)):
                    pts = [_intersect_polar(a, b) for a in (hs[i], hs[j]) for b in (vs[k], vs[m])]
                    if any(p is None for p in pts):
                        continue
                    q = order_corners(np.array(pts))
                    if (q[:, 0].min() < -margin or q[:, 1].min() < -margin
                            or q[:, 0].max() > w - 1 + margin or q[:, 1].max() > h - 1 + margin):
                        continue
                    if not all(50 <= a <= 130 for a in corner_angles(q)):
                        continue
                    area = cv2.contourArea(q)
                    if area < 0.95 * area0:          # must not shrink (e.g. to a printed frame)
                        continue
                    support = _edge_support(q, dist, tol, region=region)
                    if support < MIN_EDGE_SUPPORT or not _contrast_ok(q, gray, offset):
                        continue
                    if region is not None and _coverage(q, region) < MIN_COVERAGE:
                        continue
                    score = support * area
                    if score > best_score:
                        best, best_score = q, score
    if best is None:
        return q0, False
    best[:, 0] = np.clip(best[:, 0], 0, w - 1)
    best[:, 1] = np.clip(best[:, 1], 0, h - 1)
    return best, True


def _locate(image):
    """Find the bag quadrilateral.
    Returns (corners in original coordinates ordered TL,TR,BR,BL, method, text_sides)
    or (None, None, []). method is one of "full_frame", "paper", "blob";
    "+lines" is appended when the outline was rebuilt from straight edges.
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
    # The paper itself also covers the whole frame (all four borders) while the
    # printed text covers most of it: a close-up, a scan or a digital image.
    paper_fills = (paper is not None and paper["area"] >= PAPER_FILL_AREA
                   and len(paper["touched"]) == 4)
    if blob is not None and not background_visible and (
            blob["area"] >= FULL_FRAME_AREA
            or (paper_fills and blob["area"] >= FULL_FRAME_TEXT_AREA)):
        # No bag edge is visible, so the bag cannot be located more exactly than the
        # frame. The outline of the text blob is not a bag edge (its sides follow
        # wherever the text ends), and warping to it would skew an image that is
        # already straight, so the four image corners are used: no perspective change.
        frame = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        return frame, "full_frame", text_sides

    # Prefer the tighter white-paper outline, unless it leaks into a white
    # background, i.e. it touches more image borders than the text blob
    if paper is not None and (blob is None or len(paper["touched"]) <= len(blob["touched"])):
        quad = _refine_cut_corners(paper["quad"], paper["contour"], small.shape)
        quad, moved = _refine_with_lines(quad, small, paper["contour"])
        return order_corners(quad / scale), "paper+lines" if moved else "paper", text_sides
    if blob is not None:
        # The text blob may include a thin strip of background; a slightly larger
        # outline is safer than one that cuts off printed text
        quad, moved = _refine_with_lines(blob["quad"], small, blob["contour"])
        return order_corners(quad / scale), "blob+lines" if moved else "blob", text_sides
    return None, None, []


def detect_bag(image):
    """Return (corners ordered TL,TR,BR,BL in original coordinates, method) or (None, None)."""
    corners, method, _ = _locate(image)
    return corners, method


# ---------------------------------------------------------------------------
# Quality metrics
# ---------------------------------------------------------------------------
def glare_mask(hsv):
    """Glare = clearly brighter than the bag's own paper, almost saturated, colourless.

    A fixed rule (brightness > 240) counts the paper itself as glare when the paper
    is very white: a scanned or digital image (paper = 255) or a well-lit photo.
    So the paper brightness is estimated first (the median: most of a bag is paper),
    and only pixels at least GLARE_ABOVE_PAPER brighter than it count. When the paper
    itself is already near the maximum, glare cannot be told apart from it, and none
    is reported."""
    v, s = hsv[..., 2], hsv[..., 1]
    paper = float(np.median(v))
    level = max(GLARE_MIN_V, paper + GLARE_ABOVE_PAPER)
    if level > 255:
        return np.zeros(v.shape, bool)
    return (v >= level) & (s < GLARE_MAX_S)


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

    glare = glare_mask(hsv).astype(np.uint8)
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