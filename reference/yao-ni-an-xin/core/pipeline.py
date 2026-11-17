"""完整處理流程：

  連拍影像 → 找藥袋＋透視校正 → 多張對齊去反光 → OCR → 個資遮蔽
          → 藥名校正（健保清單）→ 用藥資訊整理（規則式 / AI）→ 提醒時間

每個步驟都可以開關（use_warp / use_deglare / enhance），方便做消融實驗。
"""
from __future__ import annotations

import time
import uuid

import cv2
import numpy as np

import config
from . import parser as P
from .deglare import fuse_glare
from .document import detect_document, warp_document, resize_to_width
from .drugdb import get_db
from .guidance import glare_stats
from .llm import parse_with_llm
from .ocr import run_ocr, rows_text, engine_name
from .privacy import mask_pii


def decode_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("無法讀取影像")
    return img


def _merge_llm(rule_meds, llm_meds):
    db = get_db()
    merged = []
    for i, lm in enumerate(llm_meds):
        rm = rule_meds[i] if i < len(rule_meds) else {}
        med = dict(rm)
        for k in ("dose_amount", "dose_unit", "times_per_day", "slots", "meal_relation",
                  "interval_hours", "prn", "days", "total_qty"):
            if lm.get(k) not in (None, "", []):
                med[k] = lm[k]
        name = lm.get("name") or rm.get("ocr_name", "")
        match = db.match(name) if name and len(db) else None
        med.update(ocr_name=name, db_match=match,
                   name=(match["zh"] or match["en"]) if match else name,
                   name_en=match["en"] if match else "", name_zh=match["zh"] if match else "")
        med["missing"] = [f for f in ("name", "dose_amount", "times_per_day", "meal_relation", "days")
                          if not med.get(f)]
        merged.append(med)
    return merged


def process(images, *, use_warp=True, use_deglare=True, enhance=True, use_llm=True,
            meals=None, save=True, tag=None):
    t0 = time.time()
    timing = {}
    rid = tag or uuid.uuid4().hex[:12]
    debug = {}

    # 1) 找藥袋＋透視校正
    warped, detect_info = [], []
    for im in images:
        im = resize_to_width(im, 2000) if im.shape[1] > 2000 else im
        corners, method = detect_document(im) if use_warp else (None, "disabled")
        if corners is not None:
            w, _ = warp_document(im, corners, config.WARP_WIDTH)
        else:
            w = resize_to_width(im, config.WARP_WIDTH)
        warped.append(w)
        detect_info.append({"found": corners is not None, "method": method})
    timing["warp"] = time.time() - t0
    if config.SAVE_DEBUG_STEPS:
        debug["1_warped"] = warped[0]

    # 2) 多張對齊去反光
    t1 = time.time()
    if use_deglare and len(warped) > 1:
        img, glare = fuse_glare(warped, config.FEATURE, same_size_width=config.WARP_WIDTH)
    else:
        img = warped[0]
        g = glare_stats(img)["ratio"]
        glare = {"n_images": 1, "glare_before": round(g, 5), "glare_after": round(g, 5),
                 "unrecovered": round(g, 5)}
    timing["deglare"] = time.time() - t1
    if config.SAVE_DEBUG_STEPS:
        debug["2_deglared"] = img

    # 3) OCR
    t2 = time.time()
    items = run_ocr(img, enhance=enhance)
    timing["ocr"] = time.time() - t2

    # 4) 個資遮蔽（之後的資料都只用遮蔽後版本）
    t3 = time.time()
    masked_img, safe_items, pii_regions = mask_pii(img, items)
    rows = rows_text(safe_items)
    timing["privacy"] = time.time() - t3
    del items  # 含個資的 OCR 結果不再使用

    # 5) 用藥資訊整理
    t4 = time.time()
    meds = P.parse_text_rules(rows)
    source = "rules"
    if use_llm:
        llm_meds = parse_with_llm(rows)
        if llm_meds:
            meds = _merge_llm(meds, llm_meds)
            source = "llm+rules"
    for m in meds:
        m["reminders"] = P.reminder_times(m, meals)
        m["summary"] = P.describe(m)
    timing["parse"] = time.time() - t4
    timing["total"] = time.time() - t0

    # 品質判斷：要不要請長輩重拍
    n_chars = sum(len(r) for r in rows)
    retake = []
    if glare.get("unrecovered", 0) > 0.03:
        retake.append("反光太嚴重")
    if n_chars < 20:
        retake.append("辨識到的文字太少")
    if not any(m.get("name") for m in meds):
        retake.append("找不到藥名")

    masked_url = None
    if save:
        path = config.MASKED_DIR / f"{rid}.jpg"
        cv2.imwrite(str(path), masked_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        masked_url = f"/masked/{rid}.jpg"
        if config.SAVE_DEBUG_STEPS:
            for k, v in debug.items():
                cv2.imwrite(str(config.DEBUG_DIR / f"{rid}_{k}.jpg"), v)
            cv2.imwrite(str(config.DEBUG_DIR / f"{rid}_3_masked.jpg"), masked_img)

    return {
        "id": rid,
        "ocr_engine": engine_name(),
        "detect": detect_info,
        "glare": glare,
        "pii_masked": len(pii_regions),
        "pii_types": sorted({r["type"] for r in pii_regions}),
        "rows": rows,                 # 已遮蔽
        "ocr_items": [{k: it[k] for k in ("text", "box", "conf", "pii")} for it in safe_items],
        "medications": meds,
        "parse_source": source,
        "retake": retake,
        "masked_image": masked_url,
        "timing": {k: round(v, 3) for k, v in timing.items()},
        "_masked_img": masked_img,    # 給程式內部用，API 回傳前會移除
    }
