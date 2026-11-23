"""
Manually annotate the four corners of the medication bag in each photo.
The result is the ground truth for evaluating Module A's corner detection.

Usage:
    python annotate_corners.py <photo_folder> <output_json>
    python annotate_corners.py <photo_folder> <output_json> 003.png 006.png
        (re-annotate only the listed photos; other annotations are kept)

Controls (click inside the image window):
    Left click   place the next corner, in order TL -> TR -> BR -> BL
    u            undo the last corner
    r            reset all corners of this photo
    Enter/Space  save this photo and go to the next one (needs 4 corners)
    s            skip this photo (not saved)
    q / Esc      save and quit (run again later to continue)
    Closing the window also saves and quits.

Coordinates are saved in original image pixels.
Photos already in the output file are skipped, so you can stop and resume.
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from module_a import load_image

ORDER = ["TL", "TR", "BR", "BL"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_W, MAX_H = 1400, 900       # display size limit
WIN = "annotate corners"


def save(gt, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(gt, f, indent=2)


def annotate_one(image, name, index, total):
    """Return a list of 4 [x, y] corners, "skip", or "quit"."""
    h, w = image.shape[:2]
    scale = min(MAX_W / w, MAX_H / h, 1.0)
    view = cv2.resize(image, (int(w * scale), int(h * scale)))
    pts = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([x / scale, y / scale])

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)

    while True:
        disp = view.copy()
        # Already placed corners and the outline between them
        for i, (x, y) in enumerate(pts):
            p = (int(x * scale), int(y * scale))
            cv2.circle(disp, p, 6, (0, 165, 255), -1)
            cv2.putText(disp, ORDER[i], (p[0] + 8, p[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        if len(pts) >= 2:
            poly = np.int32([[x * scale, y * scale] for x, y in pts])
            cv2.polylines(disp, [poly], len(pts) == 4, (0, 200, 0), 2)

        status = (f"[{index}/{total}] {name}  next: {ORDER[len(pts)]}" if len(pts) < 4
                  else f"[{index}/{total}] {name}  Enter=save  u=undo  r=reset")
        cv2.putText(disp, status, (10, disp.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow(WIN, disp)

        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and pts:
            pts.pop()
        elif key == ord("r"):
            pts.clear()
        elif key in (13, 32) and len(pts) == 4:
            return [[round(x, 1), round(y, 1)] for x, y in pts]
        elif key == ord("s"):
            return "skip"
        elif key in (ord("q"), 27):          # q or Esc
            return "quit"
        # The window was closed with its X button
        if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
            return "quit"


def main(photo_dir, out_json, redo=()):
    out_path = Path(out_json)
    gt = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    photos = sorted(p for p in Path(photo_dir).iterdir() if p.suffix.lower() in EXTS)
    if redo:
        missing = [n for n in redo if n not in {p.name for p in photos}]
        if missing:
            print(f"not found in {photo_dir}: {', '.join(missing)}")
        todo = [p for p in photos if p.name in redo]
    else:
        todo = [p for p in photos if p.name not in gt]
    print(f"{len(photos)} photos, {len(gt)} already annotated, {len(todo)} to go")

    for i, path in enumerate(todo, start=1):
        result = annotate_one(load_image(path), path.name, i, len(todo))
        if result == "quit":
            break
        if result != "skip":
            gt[path.name] = result      # replaces the old annotation when redoing
            save(gt, out_path)
            print(f"saved {path.name}")

    save(gt, out_path)
    cv2.destroyAllWindows()
    print(f"Done: {len(gt)} photos annotated in {out_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], redo=sys.argv[3:])
