"""
Evaluate rectification: how much do contour detection, perspective correction and
enhancement help? Compares, for every photo:

    original     the photo as taken (resized to the same long side)
    rect_naive   rectified, aspect ratio from average side lengths
    rectified    rectified, aspect ratio from Zhang & He (module_b default)
    shadow       rectified + shadow removal + global contrast stretch
    clahe        rectified + shadow removal + CLAHE (local contrast)
    auto         "shadow" when the light on the bag is uneven, otherwise rectified

Metrics (each one is reported only when its ground truth exists):

  Contour detection   (needs <name>.corners.json, make with annotate_corners.py)
    corner_err_pct    mean corner distance / image diagonal x 100
    iou               overlap of detected and true bag outline
  Aspect ratio        (needs "aspect" in <name>.corners.json, i.e. measured with a ruler)
    aspect_err_pct    |estimated - true| / true x 100
  Text geometry       (no ground truth needed)
    skew_mean         mean |angle| of text lines in degrees (0 = horizontal)
    skew_std          spread of text-line angles (perspective makes lines converge)
  OCR                 (needs an OCR engine; CER/recall need <name>.txt)
    field_recall      share of gt.json fields found in the OCR text (--gt gt.json)
    name_recall       ... drug-name fields only (generic, en, zh)
    usage_recall      ... usage fields only (freq, timing, dose, total, days)
    n_chars, conf     number of characters read, mean confidence
    cer               character error rate vs. ground-truth text (lower is better)
    line_recall       share of ground-truth lines found (similarity >= 0.8)

Usage:
    python evaluate_rectification.py --images data/real --out results/rectify
    python evaluate_rectification.py --images data/real --out results/rectify --ocr none
    python evaluate_rectification.py --images test_images --out results/real --gt gt.json

Outputs:
    results.csv     one row per photo and variant
    summary.csv     mean per variant
    summary.png     bar charts for the report
    vis/<name>.jpg  original with detected (green) / true (magenta) outline | rectified | shadow | clahe
"""

import argparse
import csv
import difflib
import json
import re
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np

from module_a import check_quality, load_image
from module_b import enhance, order_corners, rectify

LONG_SIDE = 1600   # can be changed with --long-side
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VARIANTS = ["original", "rect_naive", "rectified", "shadow", "clahe", "auto"]


# ---------------------------------------------------------------------------
# OCR backends
# ---------------------------------------------------------------------------
class TesseractOCR:
    def __init__(self, lang):
        import shutil
        import pytesseract
        if shutil.which("tesseract") is None:
            # Not on PATH (e.g. a new Windows command window): try the usual install folders
            for exe in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                        str(Path.home() / "AppData/Local/Programs/Tesseract-OCR/tesseract.exe")):
                if Path(exe).exists():
                    pytesseract.pytesseract.tesseract_cmd = exe
                    break
            else:
                raise SystemExit("找不到 Tesseract：請先安裝（UB-Mannheim 版，勾選 Chinese (Traditional)），"
                                 "或改用 --ocr rapidocr / --ocr none")
        self.pt, self.lang = pytesseract, lang

    def __call__(self, img):
        d = self.pt.image_to_data(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), lang=self.lang,
                                  config="--psm 3", output_type=self.pt.Output.DICT)
        lines = {}
        for i, word in enumerate(d["text"]):
            if word.strip() and float(d["conf"][i]) >= 0:
                key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
                lines.setdefault(key, []).append((word, float(d["conf"][i]) / 100))
        return [("".join(w for w, _ in ws), float(np.mean([c for _, c in ws]))) for ws in lines.values()]


class RapidOCR:
    def __init__(self):
        try:
            from rapidocr import RapidOCR as R
        except ImportError:
            from rapidocr_onnxruntime import RapidOCR as R
        self.eng = R()

    def __call__(self, img):
        out = self.eng(img)
        if isinstance(out, tuple):
            return [(t, float(s)) for _, t, s in (out[0] or [])]
        return [(t, float(s)) for t, s in zip(out.txts or [], out.scores or [])]


def make_ocr(name, lang):
    if name == "none":
        return None
    if name == "tesseract":
        return TesseractOCR(lang)
    if name == "rapidocr":
        return RapidOCR()
    raise SystemExit(f"unknown OCR engine {name}")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def normalize_text(t):
    t = unicodedata.normalize("NFKC", t)
    return re.sub(r"\s+", "", t)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def ocr_metrics(lines, gt_lines):
    text = normalize_text("".join(t for t, _ in lines))
    m = {"n_chars": len(text),
         "conf": round(float(np.mean([c for _, c in lines])), 3) if lines else 0.0}
    if gt_lines:
        gt = normalize_text("".join(gt_lines))
        m["cer"] = round(edit_distance(text, gt) / max(len(gt), 1), 4)
        found = [normalize_text(t) for t, _ in lines]
        hits = 0
        for g in gt_lines:
            g = normalize_text(g)
            if g and max((difflib.SequenceMatcher(None, g, f).ratio() for f in found), default=0) >= 0.8:
                hits += 1
        m["line_recall"] = round(hits / max(sum(1 for g in gt_lines if g.strip()), 1), 4)
    return m


# ---------------------------------------------------------------------------
# Field ground truth (gt.json)
# ---------------------------------------------------------------------------
NAME_FIELDS = ("generic", "en", "zh")                       # drug names
USAGE_FIELDS = ("freq", "timing", "dose", "total", "days")  # what the reminder needs
FIELD_TOLERANCE = 0.2   # a field counts as read if at most 20% of its characters differ


def load_field_gt(path):
    """gt.json -> {photo stem: [(field name, printed text), ...]}.

    Only the printed text of each drug ("drugs" -> "printed") is used: that is what
    OCR can read. Photos marked "dup_of" (same bag photographed twice) are skipped."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    gt = {}
    for key, entry in data.items():
        if not isinstance(entry, dict) or entry.get("dup_of"):
            continue
        fields = []
        for drug in entry.get("drugs", []):
            for name, values in (drug.get("printed") or {}).items():
                for v in values if isinstance(values, list) else [values]:
                    if isinstance(v, str) and normalize_field(v):
                        fields.append((name, v))
        if fields:
            gt[Path(key).stem.lower()] = fields
    return gt


def normalize_field(t):
    t = unicodedata.normalize("NFKC", t).lower()
    return re.sub(r"[\s:：,，、。.()（）]+", "", t)


def substring_distance(needle, hay):
    """Smallest edit distance between needle and any substring of hay (Sellers)."""
    if not needle:
        return 0
    prev = [0] * (len(hay) + 1)
    for i, c in enumerate(needle, 1):
        cur = [i] + [0] * len(hay)
        for j, h in enumerate(hay, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (c != h))
        prev = cur
    return min(prev)


def field_metrics(lines, fields):
    """Share of ground-truth fields found in the OCR text (fuzzy substring match)."""
    hay = normalize_field("".join(t for t, _ in lines))
    found = {}
    for name, value in fields:
        v = normalize_field(value)
        ok = substring_distance(v, hay) <= int(FIELD_TOLERANCE * len(v))
        found.setdefault(name, []).append(ok)
    def rate(names):
        hits = [ok for n in names for ok in found.get(n, [])]
        return round(sum(hits) / len(hits), 4) if hits else None
    m = {"field_recall": rate(list(found))}
    for key, names in (("name_recall", NAME_FIELDS), ("usage_recall", USAGE_FIELDS)):
        r = rate(names)
        if r is not None:
            m[key] = r
    return m


def text_line_angles(img):
    """Angles (degrees) of text lines: binarize, smear characters horizontally into
    line blobs, keep long thin connected components, measure them with minAreaRect.
    Connected components (not outer contours) are used so that a printed frame
    around the text does not swallow the lines inside it."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                               max(15, (min(h, w) // 40) | 1), 15)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(9, w // 60), 3)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    angles = []
    for i in range(1, n):
        x, y, bw_, bh_, area = stats[i]
        if max(bw_, bh_) < 0.12 * w or area < max(bw_, bh_):
            continue
        ys, xs = np.nonzero(labels[y:y + bh_, x:x + bw_] == i)
        pts = np.column_stack([xs, ys]).astype(np.float32)
        if len(pts) > 4000:
            pts = pts[:: len(pts) // 4000]
        (_, _), (rw, rh), ang = cv2.minAreaRect(np.ascontiguousarray(pts))
        long_, short_ = max(rw, rh), min(rw, rh)
        # a text line: long, thin, mostly filled (a frame or a table border is hollow)
        if long_ < 0.12 * w or short_ < 4 or long_ < 4 * short_ or area < 0.35 * long_ * short_:
            continue
        if rw < rh:
            ang -= 90
        ang = (ang + 90) % 180 - 90
        if abs(ang) <= 45:
            angles.append(float(ang))
    return angles


def skew_metrics(img):
    a = text_line_angles(img)
    if len(a) < 2:
        return {"n_lines": len(a)}
    return {"n_lines": len(a), "skew_mean": round(float(np.mean(np.abs(a))), 2),
            "skew_std": round(float(np.std(a)), 2)}


def polygon_iou(a, b, shape):
    m1 = np.zeros(shape[:2], np.uint8)
    m2 = m1.copy()
    cv2.fillPoly(m1, [np.int32(np.round(a))], 1)
    cv2.fillPoly(m2, [np.int32(np.round(b))], 1)
    return float((m1 & m2).sum() / max((m1 | m2).sum(), 1))


def resize_long(img, long_side):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(img, (int(round(w * s)), int(round(h * s))),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------
def side_by_side(original, corners, gt_corners, panels, height=900):
    vis = original.copy()
    t = max(3, int(max(vis.shape[:2]) / 400))
    if gt_corners is not None:
        cv2.polylines(vis, [np.int32(gt_corners)], True, (255, 0, 255), t)
    if corners is not None:
        cv2.polylines(vis, [np.int32(corners)], True, (0, 200, 0), t)
    out = []
    for img, label in [(vis, "original")] + panels:
        s = height / img.shape[0]
        im = cv2.resize(img, (int(img.shape[1] * s), height))
        cv2.putText(im, label, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 255), 3)
        out.append(im)
    return np.hstack(out)


def plot_summary(summary, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    keys = [k for k in ("skew_mean", "field_recall", "usage_recall", "cer", "conf")
            if any(k in r for r in summary)]
    if not keys:
        return False
    names = {"skew_mean": "Mean text-line angle (deg, lower is better)",
             "field_recall": "Fields read correctly (higher is better)",
             "usage_recall": "Usage fields read correctly (higher is better)",
             "cer": "Character error rate (lower is better)",
             "line_recall": "Line recall (higher is better)",
             "conf": "Mean OCR confidence (higher is better)"}
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6))
    axes = np.atleast_1d(axes)
    for ax, k in zip(axes, keys):
        rows = [r for r in summary if k in r]
        ax.bar([r["variant"] for r in rows], [r[k] for r in rows], color="#4C72B0")
        ax.set_title(names[k], fontsize=9)
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
        for i, r in enumerate(rows):
            ax.text(i, r[k], f"{r[k]:.3g}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def evaluate(images_dir, out_dir, ocr_name="tesseract", lang="chi_tra+eng", save_vis=True, gt_json=None):
    images_dir, out_dir = Path(images_dir), Path(out_dir)
    (out_dir / "vis").mkdir(parents=True, exist_ok=True)
    ocr = make_ocr(ocr_name, lang)
    field_gt = load_field_gt(gt_json) if gt_json else {}
    if gt_json:
        print(f"gt.json: {len(field_gt)} photos with field answers")
    photos = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not photos:
        raise SystemExit(f"{images_dir} 裡沒有照片")

    rows = []
    for photo in photos:
        image = load_image(photo)
        gt_txt = photo.with_suffix(".txt")
        gt_lines = gt_txt.read_text(encoding="utf-8").splitlines() if gt_txt.exists() else None
        gt_fields = field_gt.get(photo.stem.lower())
        gt_json = photo.with_name(photo.stem + ".corners.json")
        gt = json.loads(gt_json.read_text(encoding="utf-8")) if gt_json.exists() else {}
        gt_corners = order_corners(gt["corners"]) if gt.get("corners") else None

        t0 = time.time()
        a = check_quality(image)
        t_detect = time.time() - t0
        base = {"photo": photo.name, "quality_ok": a["quality_ok"], "retake_reason": a["retake_reason"],
                "detect_method": a["metrics"].get("detect_method"), "detect_ms": round(1000 * t_detect, 1)}

        corners = order_corners(a["corners"]) if a["corners"] is not None else None
        if corners is not None and gt_corners is not None:
            diag = float(np.hypot(*image.shape[:2]))
            base["corner_err_pct"] = round(100 * float(np.linalg.norm(corners - gt_corners, axis=1).mean()) / diag, 3)
            base["iou"] = round(polygon_iou(corners, gt_corners, image.shape), 4)

        variants = {"original": resize_long(image, LONG_SIDE)}
        info = {}
        if corners is not None:
            t0 = time.time()
            variants["rect_naive"], _, info["rect_naive"] = rectify(image, corners, aspect="naive", long_side=LONG_SIDE)
            variants["rectified"], _, info["rectified"] = rectify(image, corners, long_side=LONG_SIDE)
            base["rectify_ms"] = round(1000 * (time.time() - t0) / 2, 1)
            t0 = time.time()
            for v, mode in (("shadow", "shadow"), ("clahe", "full"), ("auto", "auto")):
                variants[v] = enhance(variants["rectified"], mode)
                info[v] = info["rectified"]
            base["enhance_ms"] = round(1000 * (time.time() - t0) / 3, 1)

        for name in VARIANTS:
            if name not in variants:
                continue
            img = variants[name]
            row = dict(base, variant=name)
            if name in info:
                row["aspect"] = info[name]["aspect"]
                row["aspect_method"] = info[name]["aspect_method"]
                if gt.get("aspect"):
                    row["aspect_err_pct"] = round(100 * abs(info[name]["aspect"] - gt["aspect"]) / gt["aspect"], 3)
            row.update(skew_metrics(img))
            if ocr is not None:
                t0 = time.time()
                lines = ocr(img)
                row.update(ocr_metrics(lines, gt_lines))
                if gt_fields:
                    row.update(field_metrics(lines, gt_fields))
                row["ocr_ms"] = round(1000 * (time.time() - t0), 1)
            rows.append(row)

        if save_vis:
            panels = [(variants[k], k) for k in ("rectified", "shadow", "clahe") if k in variants]
            cv2.imwrite(str(out_dir / "vis" / f"{photo.stem}.jpg"),
                        side_by_side(image, corners, gt_corners, panels), [cv2.IMWRITE_JPEG_QUALITY, 85])
        key = "field_recall" if gt_fields else "cer"
        msg = " ".join(f"{r['variant']}:{key}={r.get(key, '-')}" for r in rows if r["photo"] == photo.name)
        print(f"{photo.name}: {base['detect_method']} ok={a['quality_ok']} {msg}")

    # results.csv
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    # summary: mean per variant, only over photos where the bag was found,
    # so every variant is compared on the same photos
    found = {r["photo"] for r in rows if r["variant"] == "rectified"}
    metric_keys = ["corner_err_pct", "iou", "aspect_err_pct", "skew_mean", "skew_std",
                   "n_chars", "conf", "cer", "line_recall",
                   "field_recall", "name_recall", "usage_recall", "ocr_ms"]
    summary = []
    for v in VARIANTS:
        sel = [r for r in rows if r["variant"] == v and r["photo"] in found]
        if not sel:
            continue
        s = {"variant": v, "n_photos": len(sel)}
        for k in metric_keys:
            vals = [r[k] for r in sel if k in r]
            if vals:
                s[k] = round(float(np.mean(vals)), 4)
        summary.append(s)
    skeys = ["variant", "n_photos"] + [k for k in metric_keys if any(k in s for s in summary)]
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=skeys)
        w.writeheader()
        w.writerows(summary)
    plotted = plot_summary(summary, out_dir / "summary.png")

    n_found = len(found)
    n_ok = sum(1 for r in rows if r["variant"] == "original" and r["quality_ok"])
    print(f"\n{len(photos)} photos, bag found in {n_found}, quality_ok {n_ok}")
    print(" | ".join(f"{k:>14s}" for k in skeys))
    for s in summary:
        print(" | ".join(f"{str(s.get(k, '-')):>14s}" for k in skeys))
    print(f"\nWrote {out_dir / 'results.csv'}, {out_dir / 'summary.csv'}"
          + (f", {out_dir / 'summary.png'}" if plotted else "") + f", {out_dir / 'vis'}/")
    return rows, summary


def main():
    ap = argparse.ArgumentParser(description="Evaluate rectification before vs. after")
    ap.add_argument("--images", required=True, help="folder with photos (+ optional .txt / .corners.json)")
    ap.add_argument("--out", default="results/rectify")
    ap.add_argument("--ocr", default="tesseract", choices=["tesseract", "rapidocr", "none"])
    ap.add_argument("--lang", default="chi_tra+eng", help="Tesseract languages")
    ap.add_argument("--no-vis", action="store_true")
    ap.add_argument("--long-side", type=int, default=LONG_SIDE,
                    help="long side in pixels of every variant (try 1600 vs 2400)")
    ap.add_argument("--gt", help="gt.json with printed field answers (drugs -> printed)")
    args = ap.parse_args()
    globals()["LONG_SIDE"] = args.long_side
    evaluate(args.images, args.out, args.ocr, args.lang, not args.no_vis, args.gt)


if __name__ == "__main__":
    main()