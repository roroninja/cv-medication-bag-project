"""
Draw Module A's detected bag outline on every photo and save the results to
a separate folder, to check contour detection and retake decisions by eye.

Usage (run inside the rectification/ folder):
    python test_module_a.py
    python test_module_a.py --images ../tests/test_images --out results/module_a

Outputs (in --out):
    <photo name>.jpg   photo with the outline (green = OK, red = retake),
                       corner labels TL/TR/BR/BL, verdict and detection method
    module_a.csv       verdict, retake reason and all quality metrics per photo
    overview.jpg       all results as small thumbnails on one page
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from module_a import check_quality, draw_result, load_image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
THUMB_W, THUMB_H, COLS = 300, 400, 6


def annotate(image, result):
    """Module A's own drawing, plus the detection method under the verdict."""
    vis = draw_result(image, result)
    scale = max(vis.shape[:2]) / 1000.0
    method = result["metrics"].get("detect_method") or "not found"
    cv2.putText(vis, f"method: {method}", (int(20 * scale), int(100 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (255, 120, 0), max(2, int(2 * scale)))
    return vis


def thumbnail(vis, name, ok):
    h, w = vis.shape[:2]
    s = min(THUMB_W / w, (THUMB_H - 30) / h)
    small = cv2.resize(vis, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    tile = np.full((THUMB_H, THUMB_W, 3), 255, np.uint8)
    y0, x0 = (THUMB_H - 30 - small.shape[0]) // 2, (THUMB_W - small.shape[1]) // 2
    tile[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    cv2.putText(tile, name[:28], (5, THUMB_H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 150, 0) if ok else (0, 0, 220), 1)
    return tile


def main():
    ap = argparse.ArgumentParser(description="Save Module A's detected outlines")
    ap.add_argument("--images", default="test_images", help="photo folder")
    ap.add_argument("--out", default="results/module_a", help="output folder")
    args = ap.parse_args()

    images_dir, out_dir = Path(args.images), Path(args.out)
    if not images_dir.is_dir():
        raise SystemExit(f"找不到資料夾 {images_dir}（目前位置：{Path.cwd()}）")
    photos = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not photos:
        raise SystemExit(f"{images_dir} 裡沒有照片")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, tiles = [], []
    errors = []
    for photo in photos:
        try:
            image = load_image(photo)
            result = check_quality(image)
        except Exception as e:  # noqa: BLE001  one bad photo must not stop the batch
            print(f"{photo.name:30s} ERROR  {type(e).__name__}: {e}")
            errors.append(photo.name)
            continue
        vis = annotate(image, result)
        cv2.imwrite(str(out_dir / f"{photo.stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tiles.append(thumbnail(vis, photo.name, result["quality_ok"]))

        row = {"photo": photo.name, "quality_ok": result["quality_ok"],
               "retake_reason": result["retake_reason"], "corners": result["corners"]}
        row.update({k: (round(v, 4) if isinstance(v, float) else v)
                    for k, v in result["metrics"].items()})
        rows.append(row)
        print(f"{photo.name:30s} {'OK    ' if result['quality_ok'] else 'RETAKE'} "
              f"{str(result['retake_reason'] or ''):12s} {result['metrics'].get('detect_method')}")

    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    with open(out_dir / "module_a.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    blank = np.full((THUMB_H, THUMB_W, 3), 255, np.uint8)
    tiles += [blank] * (-len(tiles) % COLS)
    grid = np.vstack([np.hstack(tiles[i:i + COLS]) for i in range(0, len(tiles), COLS)])
    cv2.imwrite(str(out_dir / "overview.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])

    n_ok = sum(r["quality_ok"] for r in rows)
    reasons = {}
    for r in rows:
        if not r["quality_ok"]:
            reasons[r["retake_reason"]] = reasons.get(r["retake_reason"], 0) + 1
    if errors:
        print(f"\n處理失敗 {len(errors)} 張：{', '.join(errors)}（請把錯誤訊息貼給負責的人）")
    print(f"\n{len(rows)} 張：OK {n_ok} 張，要重拍 {len(rows) - n_ok} 張 {reasons}")
    print(f"結果存在 {out_dir}/（每張的框線圖、module_a.csv、overview.jpg 總覽）")


if __name__ == "__main__":
    main()
