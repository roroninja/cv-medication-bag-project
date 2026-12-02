"""C group: local image -> unverified medication grouping JSON.

Public API:
    recognize(image_path: str) -> dict

It loads module A/B and RapidOCR lazily, processes only in local memory,
optionally recovers missing numbered rows with crop OCR, and returns the
existing medication_grouper v3 schema. This does NOT verify privacy, doses,
consent, or permit transmission/scheduling. Do not send its output to LINE,
an LLM, or a reminder engine without an independently verified workflow.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path
import re
import sys
import time
from typing import Any, Callable


PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Locate the existing A/B modules without moving or copying their source files.
_AB_CANDIDATES = (
    PROJECT_ROOT / 'rectification' / 'rectification',
    PROJECT_ROOT / 'rectification',
    PROJECT_ROOT / 'src',
)
_DRUG_ROW = re.compile(
    r'^\s*([1-9]|1[0-2])\s*(?:[.．、)]\s*)?'
    r'[A-Za-z\u4e00-\u9fff][^\n]{2,}', re.I
)
_DRUG_FORM = re.compile(r'\b(?:TABLETS?|CAPSULES?)\b|錠|膠囊', re.I)
_HEADER = re.compile(r'藥品名稱|藥品名|药品名称|藥物名稱', re.I)


@lru_cache(maxsize=1)
def _ab_components() -> tuple[Callable[..., Any], Callable[..., Any], Callable[..., Any]]:
    for folder in _AB_CANDIDATES:
        if (folder / 'module_a.py').is_file() and (folder / 'module_b.py').is_file():
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
            from module_a import load_image, check_quality
            from module_b import rectify
            return load_image, check_quality, rectify
    raise RuntimeError('找不到 A/B 模組：請確認 rectification/rectification/module_a.py 與 module_b.py')


@lru_cache(maxsize=1)
def _ocr_engine() -> Any:
    try:
        from rapidocr import RapidOCR
    except ImportError as exc:
        raise RuntimeError('缺少 rapidocr，請使用 .venv_rapid 執行') from exc
    return RapidOCR()


@lru_cache(maxsize=1)
def _s2t() -> Any:
    try:
        from opencc import OpenCC
    except ImportError as exc:
        raise RuntimeError('缺少 opencc，請安裝 opencc-python-reimplemented') from exc
    return OpenCC('s2t')


def _check_file(image_path: str) -> Path:
    if not isinstance(image_path, str) or not image_path.strip():
        raise ValueError('image_path 必須是非空字串')
    path = Path(image_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError('找不到輸入圖片檔案')
    if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}:
        raise ValueError('不支援的圖片格式')
    return path


def _point_box(box: Any) -> list[list[float]] | None:
    try:
        import numpy as np
        a = np.asarray(box, dtype=float)
        if a.ndim != 2 or a.shape[0] < 4 or a.shape[1] != 2 or not np.isfinite(a).all():
            return None
        return [[float(x), float(y)] for x, y in a]
    except (TypeError, ValueError):
        return None


def _ocr_items(engine: Any, image: Any, converter: Any) -> list[dict[str, Any]]:
    output = engine(image)
    txts = getattr(output, 'txts', None)
    boxes = getattr(output, 'boxes', None)
    scores = getattr(output, 'scores', None)
    txts = list(txts) if txts is not None else []
    if txts and (boxes is None or scores is None or len(boxes) != len(txts)
                 or len(scores) != len(txts)):
        raise ValueError('RapidOCR 的文字、座標與信心分數長度不一致')
    items = []
    for i, item in enumerate(txts):
        box = _point_box(boxes[i])
        if box is None:
            continue
        text = converter.convert(str(item)).strip()
        if not text:
            continue
        confidence = float(scores[i])
        if not math.isfinite(confidence):
            confidence = 0.0
        items.append({'text': text, 'confidence': confidence, 'box': box})
    return items


def _xyxy(box: Any) -> tuple[float, float, float, float] | None:
    points = _point_box(box)
    if not points:
        return None
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _roi_for_numbered_table(items: list[dict[str, Any]], shape: tuple[int, ...]) -> tuple[int, int, int, int] | None:
    """Conservative ROI, only after a genuine numbered-table gap is reported."""
    h, w = shape[:2]
    anchors = []
    headers = []
    for item in items:
        rect = _xyxy(item.get('box'))
        if rect is None:
            continue
        txt = item['text']
        if _DRUG_ROW.match(txt) and _DRUG_FORM.search(txt):
            anchors.append(rect)
        if _HEADER.search(txt):
            headers.append(rect)
    if len(anchors) < 2:
        return None
    anchors.sort(key=lambda b: b[1])
    gap = max(35.0, (anchors[-1][1] - anchors[0][1]) / max(len(anchors)-1, 1))
    first_y = anchors[0][1]
    good_headers = [b[1] for b in headers if 0 <= first_y - b[1] <= min(200, .25*h)]
    top = (min(good_headers) - 25 if good_headers else first_y - max(55, gap))
    bottom = anchors[-1][3] + max(2.8 * gap, h * .055)
    left = min(b[0] for b in anchors) - w * .035
    # Include the medication's right-hand table columns.
    x0, y0 = max(0, int(left)), max(0, int(top))
    x1, y1 = min(w, int(w*.98)), min(h, int(bottom))
    if x1-x0 < 160 or y1-y0 < 80:
        return None
    return x0, y0, x1, y1


def _recover(image: Any, items: list[dict[str, Any]], engine: Any, converter: Any) -> tuple[dict[str, list[dict[str, Any]]], list[float] | None]:
    """Use two same-frame 2x crops; grouper v3 maps coordinates back /2."""
    roi = _roi_for_numbered_table(items, image.shape)
    if roi is None:
        return {}, None
    import cv2
    x0, y0, x1, y1 = roi
    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return {}, None
    large = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(large, cv2.COLOR_BGR2GRAY)
    contrast = cv2.createCLAHE(clipLimit=2, tileGridSize=(8,8)).apply(gray)
    found = {
        'upscaled': _ocr_items(engine, large, converter),
        'contrast': _ocr_items(engine, contrast, converter),
    }
    return found, [float(x0), float(y0), float(x1), float(y1)]


def _rejected(reason: str, *, quality_ok: bool = False) -> dict[str, Any]:
    return {
        'schema_version': '0.3-local-review-candidate',
        'status': 'rejected',
        'error_code': 'image_quality_failed',
        'retake_reason': reason,
        'quality_ok': quality_ok,
        'privacy_review': 'required',
        'data_transfer_allowed': False,
        'can_send_to_llm': False,
        'can_schedule_reminders': False,
        'candidate_group_count': 0,
        'grouping_strategy': 'rejected',
        'detected_numbered_rows': [],
        'missing_numbered_rows': [],
        'medications': [],
        'warnings': ['影像品質未通過，請重新拍攝；不可建立提醒'],
    }


def _run(image_path: str, *, load_image: Callable[..., Any],
         check_quality: Callable[..., Any], rectify: Callable[..., Any],
         engine: Any, converter: Any, enable_crop_recovery: bool = True) -> dict[str, Any]:
    try:
        from .medication_grouper import group_medications_from_full_ocr
    except ImportError:
        from medication_grouper import group_medications_from_full_ocr

    path = _check_file(image_path)
    t0 = time.perf_counter()
    image = load_image(str(path))
    if image is None or getattr(image, 'ndim', None) not in (2, 3):
        raise ValueError('無法讀取圖片')
    qa = check_quality(image)
    if not isinstance(qa, dict):
        raise ValueError('A 組回傳無效的品質結果')
    if not qa.get('quality_ok') or qa.get('corners') is None:
        return _rejected(str(qa.get('retake_reason') or 'no_bag'))

    try:
        rectified, _homography, _info = rectify(image, qa['corners'])
    except Exception as exc:
        # Do not silently bypass A/B quality checks or mix coordinate frames.
        raise RuntimeError('B 組透視校正失敗') from exc
    if rectified is None:
        raise RuntimeError('B 組未回傳校正影像')

    start = time.perf_counter()
    items = _ocr_items(engine, rectified, converter)
    ocr_seconds = time.perf_counter()-start
    # OCR boxes and optional crop boxes are BOTH in rectified-image pixels.
    grouping = group_medications_from_full_ocr(items)
    crop_used = False
    if enable_crop_recovery and grouping.get('missing_numbered_rows'):
        recovered, crop_rect = _recover(rectified, items, engine, converter)
        if recovered and crop_rect is not None:
            grouping = group_medications_from_full_ocr(items, recovered, crop_rect)
            crop_used = True
    grouping['quality_ok'] = True
    grouping['privacy_review'] = 'required'
    grouping['data_transfer_allowed'] = False
    grouping['retake_reason'] = None
    grouping['ocr_condition'] = 'rectified'
    grouping['ocr_item_count'] = len(items)
    grouping['ocr_seconds'] = round(ocr_seconds, 3)
    grouping['processing_seconds'] = round(time.perf_counter()-t0, 3)
    grouping['local_crop_recovery_attempted'] = crop_used
    # Invariant: nobody downstream can confuse candidates with a confirmed order.
    grouping['can_send_to_llm'] = False
    grouping['can_schedule_reminders'] = False
    return grouping


def recognize(image_path: str) -> dict[str, Any]:
    """D-group contract: locally recognize one image, return grouping JSON.

    This function does not write OCR JSON or upload anything. The input photo
    remains D's temporary file to delete after this function returns.

    Raises FileNotFoundError/ValueError for bad inputs, RuntimeError if the
    local OCR environment cannot be loaded. D should catch these and show a
    generic error without exposing raw patient text or internal file paths.
    """
    loader, qa, rectify = _ab_components()
    return _run(image_path, load_image=loader, check_quality=qa, rectify=rectify,
                engine=_ocr_engine(), converter=_s2t())


def parse(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Optional D skeleton adapter for already-computed positional OCR lines.

    Without the image this cannot run A/B or crop recovery. Prefer recognize()
    for the actual LINE image flow. Every returned field remains unconfirmed.
    """
    if not isinstance(lines, list):
        raise TypeError('parse(lines) 需要 OCR dict list')
    if any(not isinstance(item, dict) or _point_box(item.get('box')) is None for item in lines):
        raise ValueError('parse(lines) 需要每筆文字的 box 四角座標')
    try:
        from .medication_grouper import group_medications_from_full_ocr
    except ImportError:
        from medication_grouper import group_medications_from_full_ocr
    result = group_medications_from_full_ocr(lines)
    result['privacy_review'] = 'required'
    result['data_transfer_allowed'] = False
    result['can_send_to_llm'] = False
    result['can_schedule_reminders'] = False
    return result
