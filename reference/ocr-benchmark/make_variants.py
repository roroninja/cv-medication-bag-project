"""Make deterministic degraded copies: clean, blur, dim, skew. Outside the repo clone."""
import sys, json
from pathlib import Path
import cv2, numpy as np
src, out = Path(sys.argv[1]), Path(sys.argv[2])
gt = json.load(open(Path(__file__).parent / "gt.json", encoding="utf-8"))
rng = np.random.default_rng(42)
for v in ("clean", "blur", "dim", "skew"):
    (out / v).mkdir(parents=True, exist_ok=True)
for name in gt:
    im = cv2.imdecode(np.fromfile(str(src / name), np.uint8), cv2.IMREAD_COLOR)
    stem = Path(name).stem + ".jpg"
    h, w = im.shape[:2]
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(out / "clean" / stem))
    # handheld motion/defocus: sigma scales with image width
    s = max(1.0, w / 600)
    cv2.imencode(".jpg", cv2.GaussianBlur(im, (0, 0), s), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / "blur" / stem))
    # dim indoor light + sensor noise
    d = (np.clip((im / 255.0) ** 1.8 * 0.55, 0, 1) * 255).astype(np.float32)
    d = np.clip(d + rng.normal(0, 8, d.shape), 0, 255).astype(np.uint8)
    cv2.imencode(".jpg", d, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(out / "dim" / stem))
    # phone held at an angle: perspective + about 6 degree roll, no rectification
    o = 0.08
    a = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    b = np.float32([[w*o, h*o*0.3], [w*(1-o*0.2), 0], [w, h*(1-o*0.2)], [0, h*(1-o*0.6)]])
    M = cv2.getPerspectiveTransform(a, b)
    sk = cv2.warpPerspective(im, M, (w, h), borderValue=(110, 110, 110))
    R = cv2.getRotationMatrix2D((w/2, h/2), 6, 1.0)
    sk = cv2.warpAffine(sk, R, (w, h), borderValue=(110, 110, 110))
    cv2.imencode(".jpg", sk, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(str(out / "skew" / stem))
print("variants done", len(gt))
