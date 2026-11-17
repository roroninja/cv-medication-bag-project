"""Usage: run_engine.py <config> <variants_dir> <out_dir>. Writes one JSON per config+variant."""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np

cfg, vdir, odir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
odir.mkdir(parents=True, exist_ok=True)


def box(p):
    p = np.asarray(p, dtype=np.float32).reshape(-1, 2)
    return [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


def paddle(**kw):
    from paddleocr import PaddleOCR
    eng = PaddleOCR(device="cpu", cpu_threads=int(os.environ.get("BENCH_THREADS", "6")), use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, **kw)
    def run(path):
        out = []
        for r in eng.predict(path):
            d = r.json.get("res", r.json)
            for poly, t, s in zip(d["rec_polys"], d["rec_texts"], d["rec_scores"]):
                out.append({"t": t, "b": box(poly), "c": float(s)})
        return out
    return run


if cfg == "paddle_v5_cht_team":          # exact teammate settings from tests/test_paddle.py
    run = paddle(ocr_version="PP-OCRv5", lang="chinese_cht")
elif cfg == "paddle_v5_mobile":
    run = paddle(text_detection_model_name="PP-OCRv5_mobile_det", text_recognition_model_name="PP-OCRv5_mobile_rec")
elif cfg == "paddle_v3_cht":             # dedicated Traditional-only recogniser
    run = paddle(ocr_version="PP-OCRv3", lang="chinese_cht")
elif cfg == "paddle_v5det_v3chtrec":     # strong detector + Traditional-only recogniser
    run = paddle(text_detection_model_name="PP-OCRv5_server_det", text_recognition_model_name="chinese_cht_PP-OCRv3_mobile_rec")
elif cfg == "rapidocr_default":          # what the demo uses by default
    from rapidocr_onnxruntime import RapidOCR
    eng = RapidOCR()
    def run(path):
        res, _ = eng(path)
        return [{"t": t, "b": box(p), "c": float(s)} for p, t, s in (res or [])]
elif cfg == "easyocr_cht":
    import easyocr
    eng = easyocr.Reader(["ch_tra", "en"], gpu=False, verbose=False)
    def run(path):
        return [{"t": t, "b": box(p), "c": float(s)} for p, t, s in eng.readtext(path)]
else:
    sys.exit("unknown config " + cfg)

import os
for variant in os.environ.get("BENCH_VARIANTS", "clean").split(","):
    outf = odir / f"{cfg}__{variant}.json"
    results = json.loads(outf.read_text(encoding="utf-8")) if outf.exists() else {}  # resume
    for f in sorted((vdir / variant).glob("*.jpg")):
        if f.stem in results and not results[f.stem].get("err"):
            continue
        t0 = time.perf_counter()
        try:
            items, err = run(str(f)), None
        except Exception:
            items, err = [], traceback.format_exc(limit=2)
        results[f.stem] = {"items": items, "sec": time.perf_counter() - t0, "err": err}
        print(cfg, variant, f.stem[:8], len(items), round(results[f.stem]["sec"], 2), flush=True)
        tmp = outf.with_suffix(".tmp")  # save after every image, atomically
        tmp.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, outf)
print("DONE", cfg, flush=True)
