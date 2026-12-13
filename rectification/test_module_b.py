"""
Rectify every photo in a folder and save the images for the OCR team.

Usage (run inside the rectification/ folder):
    python test_module_b.py
    python test_module_b.py --images test_images --out results/module_b
    python test_module_b.py --only-ok          # skip photos Module A says to retake
    python test_module_b.py --enhance shadow   # none / shadow / full / auto (default)

Outputs (in --out):
    enhanced/<photo>.jpg    rectified + enhancement chosen with --enhance  <- give this to OCR
    rectified/<photo>.jpg   rectified only (perspective correction)
    failed/<photo>.jpg      photos where no bag was found (original, for checking)
    manifest.csv            per photo: status, Module A verdict, corners, aspect ratio, file names
"""

import argparse
import csv
from pathlib import Path

import cv2

from module_a import load_image
from module_b import DEFAULT_ENHANCE, ENHANCE_MODES, process

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main():
    ap = argparse.ArgumentParser(description="Batch rectification for the OCR team")
    ap.add_argument("--images", default="test_images", help="photo folder")
    ap.add_argument("--out", default="results/module_b", help="output folder")
    ap.add_argument("--only-ok", action="store_true",
                    help="only rectify photos that pass Module A's quality check")
    ap.add_argument("--enhance", default=DEFAULT_ENHANCE, choices=ENHANCE_MODES,
                    help="enhancement for enhanced/: none, shadow, full (CLAHE), auto (default)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality (1-100)")
    args = ap.parse_args()

    images_dir, out_dir = Path(args.images), Path(args.out)
    if not images_dir.is_dir():
        raise SystemExit(f"找不到資料夾 {images_dir}（目前位置：{Path.cwd()}）")
    photos = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not photos:
        raise SystemExit(f"{images_dir} 裡沒有照片")
    for sub in ("enhanced", "rectified", "failed"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    jpeg = [cv2.IMWRITE_JPEG_QUALITY, args.quality]
    rows, counts = [], {"ok": 0, "retake_but_rectified": 0, "skipped": 0, "no_bag": 0}
    errors = []
    for photo in photos:
        try:
            res = process(load_image(photo), require_quality=args.only_ok, enhance_mode=args.enhance)
        except Exception as e:  # noqa: BLE001  one bad photo must not stop the batch
            print(f"{photo.name:30s} ERROR  {type(e).__name__}: {e}")
            errors.append(photo.name)
            continue
        a = res["module_a"]
        row = {"photo": photo.name, "quality_ok": a["quality_ok"],
               "retake_reason": a["retake_reason"],
               "detect_method": a["metrics"].get("detect_method"), "corners": a["corners"]}

        if res["rectified"] is None:
            status = "skipped" if a["corners"] is not None else "no_bag"
            cv2.imwrite(str(out_dir / "failed" / f"{photo.stem}.jpg"), load_image(photo), jpeg)
            row.update(status=status, enhanced="", rectified="")
        else:
            status = "ok" if a["quality_ok"] else "retake_but_rectified"
            name = f"{photo.stem}.jpg"
            cv2.imwrite(str(out_dir / "enhanced" / name), res["enhanced"], jpeg)
            cv2.imwrite(str(out_dir / "rectified" / name), res["rectified"], jpeg)
            row.update(status=status, enhanced=f"enhanced/{name}", rectified=f"rectified/{name}",
                       aspect=res["info"]["aspect"], aspect_method=res["info"]["aspect_method"],
                       width=res["info"]["size"][0], height=res["info"]["size"][1])
        counts[status] += 1
        rows.append(row)
        note = "" if status == "ok" else f"  ({status}: {a['retake_reason']})"
        print(f"{photo.name:30s} {status}{note}")

    cols = ["photo", "status", "quality_ok", "retake_reason", "detect_method", "enhanced",
            "rectified", "aspect", "aspect_method", "width", "height", "corners"]
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    if errors:
        print(f"\n處理失敗 {len(errors)} 張：{', '.join(errors)}")
    print(f"\n共 {len(photos)} 張："
          f"校正成功 {counts['ok']} 張，"
          f"品質未通過但仍有校正 {counts['retake_but_rectified']} 張，"
          f"品質未通過而略過 {counts['skipped']} 張，"
          f"找不到藥袋 {counts['no_bag']} 張")
    print(f"光線改善模式：{args.enhance}")
    print(f"給 OCR 用：{out_dir / 'enhanced'}/   清單：{out_dir / 'manifest.csv'}")
    if counts["retake_but_rectified"]:
        print("提醒：品質未通過的照片也有校正，請看 manifest.csv 的 status 欄，"
              "或加 --only-ok 只輸出品質通過的照片")


if __name__ == "__main__":
    main()