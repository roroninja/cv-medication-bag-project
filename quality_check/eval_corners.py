"""
Evaluate Module A's corner detection against manually annotated corners.

Usage:
    python eval_corners.py <photo_folder> <ground_truth_json> <output_csv>

For each annotated photo, the error of each corner is the pixel distance between
the detected and the annotated corner. To compare photos of different sizes,
errors are also reported as a percentage of the image diagonal.
"""

import csv
import json
import statistics
import sys
from pathlib import Path

import numpy as np

from module_a import check_quality, load_image

ORDER = ["TL", "TR", "BR", "BL"]
PASS_LEVELS = [1.0, 2.0, 5.0]     # mean error below this % of the diagonal


def main(photo_dir, gt_json, out_csv):
    gt = json.loads(Path(gt_json).read_text(encoding="utf-8"))
    rows = []
    for name, true_pts in sorted(gt.items()):
        path = Path(photo_dir) / name
        if not path.exists():
            print(f"missing photo: {name}")
            continue
        image = load_image(path)
        h, w = image.shape[:2]
        diag = float(np.hypot(w, h))
        result = check_quality(image)
        row = {"file": name, "detect_method": result["metrics"].get("detect_method"),
               "quality_ok": result["quality_ok"], "retake_reason": result["retake_reason"]}
        if result["corners"] is None:
            row.update({"detected": False, "mean_px": "", "max_px": "", "mean_pct": ""})
        else:
            err = np.linalg.norm(np.float32(result["corners"]) - np.float32(true_pts), axis=1)
            row.update({"detected": True,
                        "mean_px": round(float(err.mean()), 1),
                        "max_px": round(float(err.max()), 1),
                        "mean_pct": round(float(err.mean()) / diag * 100, 2)})
            for k, e in zip(ORDER, err):
                row[f"{k}_px"] = round(float(e), 1)
        rows.append(row)

    fields = ["file", "detect_method", "quality_ok", "retake_reason", "detected",
              "mean_px", "max_px", "mean_pct"] + [f"{k}_px" for k in ORDER]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    found = [r for r in rows if r["detected"]]
    print(f"Photos evaluated: {len(rows)}, bag detected: {len(found)}")
    if found:
        pct = [r["mean_pct"] for r in found]
        px = [r["mean_px"] for r in found]
        print(f"Mean corner error: {statistics.mean(px):.1f} px "
              f"({statistics.mean(pct):.2f}% of diagonal), median {statistics.median(pct):.2f}%")
        for level in PASS_LEVELS:
            n = sum(p < level for p in pct)
            print(f"  mean error < {level:.0f}% of diagonal: {n}/{len(rows)} photos")
        print("Worst photos:")
        for r in sorted(found, key=lambda r: r["mean_pct"], reverse=True)[:5]:
            print(f"  {r['file']}: {r['mean_pct']}% ({r['detect_method']})")
    print(f"Details written to {out_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
