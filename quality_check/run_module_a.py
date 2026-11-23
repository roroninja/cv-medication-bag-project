"""
Run Module A on a folder of photos.

Usage:
    python run_module_a.py <photo_folder> <output_folder>

Outputs:
    <output_folder>/overlay_<name>.jpg  detected bag, corner order and verdict
    <output_folder>/metrics.csv         one row per photo, for threshold tuning
"""

import csv
import sys
import time
from pathlib import Path

import cv2

from module_a import check_quality, draw_result, load_image

EXTS = {".jpg", ".jpeg", ".png", ".heic", ".bmp"}
FIELDS = ["file", "quality_ok", "retake_reason", "detect_method", "touched_sides", "text_sides",
          "area_ratio",
          "border_margin", "side_ratio", "angle_dev", "brightness", "sharpness",
          "glare_ratio", "glare_blob", "time_ms"]


def main(src, dst):
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS):
        image = load_image(path)
        start = time.perf_counter()
        result = check_quality(image)
        elapsed = (time.perf_counter() - start) * 1000
        cv2.imwrite(str(dst / f"overlay_{path.stem}.jpg"), draw_result(image, result))
        row = {"file": path.name, "quality_ok": result["quality_ok"],
               "retake_reason": result["retake_reason"], "time_ms": round(elapsed, 1)}
        row.update({k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in result["metrics"].items()})
        rows.append(row)
        print(f"{path.name}: ok={result['quality_ok']} reason={result['retake_reason']} "
              f"method={result['metrics'].get('detect_method')} time={elapsed:.0f} ms")

    with open(dst / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    ok = sum(r["quality_ok"] for r in rows)
    print(f"Done: {len(rows)} photos, {ok} passed, results in {dst}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
