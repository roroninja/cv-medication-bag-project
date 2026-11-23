"""
Example: use Module A's output to rectify a medication bag photo (Module B's input).

Usage:
    python example_for_module_b.py <photo> <output_folder>

Outputs:
    <output_folder>/<name>_module_a.json   Module A result (corners, verdict, metrics)
    <output_folder>/<name>_rectified.jpg   bag warped to a front view (only if quality_ok)
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from module_a import check_quality, load_image


def output_size(corners, long_side=1600):
    """Output (w, h) that keeps the bag's measured aspect ratio."""
    tl, tr, br, bl = corners
    w = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
    h = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    scale = long_side / max(w, h)
    return int(round(w * scale)), int(round(h * scale))


def rectify(image, corners):
    """Warp the quadrilateral given by corners (TL, TR, BR, BL) to a rectangle."""
    src = np.float32(corners)
    w, h = output_size(src)
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    H = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(image, H, (w, h), flags=cv2.INTER_CUBIC), H


def main(photo, out_dir):
    photo, out_dir = Path(photo), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always read with load_image: it applies the phone's EXIF orientation,
    # so the corners match the image (cv2.imread would not rotate the photo)
    image = load_image(photo)
    result = check_quality(image)

    with open(out_dir / f"{photo.stem}_module_a.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if not result["quality_ok"]:
        print(f"{photo.name}: retake ({result['retake_reason']}), nothing to rectify")
        return

    rectified, H = rectify(image, result["corners"])
    cv2.imwrite(str(out_dir / f"{photo.stem}_rectified.jpg"), rectified)
    print(f"{photo.name}: method={result['metrics']['detect_method']} "
          f"corners={result['corners']} output={rectified.shape[1]}x{rectified.shape[0]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
