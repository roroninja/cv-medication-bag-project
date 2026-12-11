"""D 組：把 C 組的辨識程式接到 bot（照片 → 審查資料）。

在 .env 設定 C_RECOGNIZER=模組名稱:函式名稱，bot 會載入那個函式。
正式入口是 repo 根目錄 src/ocr_extract.py 的 recognize()（C_RECOGNIZER=ocr_extract:recognize），
src/ 會自動加進搜尋路徑。parse() 由 C 組完成前會丟 NotImplementedError，bot 回覆「準備中」。

C 組函式的約定（暫定，需與 C 組確認）：
    recognize(image_path: str) -> dict
回傳下列其中一種：
    1. C 組的 v2/v3 grouping JSON（有 medications 清單，每個欄位是 {'value': ...}）
       → 這裡會再呼叫 create_local_review_payload() 轉成 c-to-d-local-review-v1
    2. 已經是 c-to-d-local-review-v1 的 dict → 直接使用

照片只存在暫存檔，辨識完（不論成功或失敗）立刻刪除。

C 組還沒交程式前，可設定 C_RECOGNIZER=c_bridge:stub_recognize，
用虛構資料在手機上測試「正式模式」的流程（同意 → 圖卡），不會真的辨識照片。
"""
from __future__ import annotations

import importlib
import logging
import os
import pathlib
import sys
import tempfile
from typing import Any, Callable

import d_review as d
from c_to_d_interface import create_local_review_payload

log = logging.getLogger(__name__)

Recognizer = Callable[[str], dict]

# repo 根目錄的 src/（C 組的 ocr_extract.py 放這裡），讓 C_RECOGNIZER=ocr_extract:recognize 找得到
SRC_DIR = pathlib.Path(__file__).resolve().parents[1] / 'src'


class RecognizerNotConfigured(RuntimeError):
    """.env 沒有設定 C_RECOGNIZER，或載入失敗。"""


class RecognitionFailed(RuntimeError):
    """C 組程式執行失敗，或回傳格式不對。訊息只給開發者看。"""


def _add_src_to_path() -> None:
    if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
        sys.path.append(str(SRC_DIR))


def make_privacy_checker(filter_ocr: Callable, has_sensitive_marker: Callable[[str], bool]) -> d.PrivacyChecker:
    """用 C 組 privacy_filter 組出 D 組的個資檢查函式。

    檢查的對象是「轉換後真的會送到 LINE 的文字」（藥名、用法、review_issues），
    不是整張藥袋的 OCR 原文：原文一定有姓名、病歷號，那些不會被送出。
    - filter_ocr() 實際跑一次，狀態（candidate_only / needs_review）記錄下來供除錯，
      它的 needs_review 主要是「藥名或用法不完整」，不代表有個資，所以不拿來判斷通過與否。
    - 任何一段文字 has_sensitive_marker() 為真，或被 filter_ocr 列為「個資與用藥混在同一行」→ 要阻擋。
    """
    def check(texts: list) -> tuple:
        lines = [{'id': i, 'text': t} for i, t in enumerate(texts)]
        _candidates, status = filter_ocr(lines)
        mixed = status.get('mixed_sensitive_line_ids') or []
        blocked = bool(mixed) or any(has_sensitive_marker(t) for t in texts)
        return blocked, status.get('status')
    return check


def load_privacy_checker() -> d.PrivacyChecker | None:
    """載入 C 組 src/privacy_filter.py 並組成檢查函式；載入失敗回傳 None（privacy_review 維持 required）。"""
    _add_src_to_path()
    try:
        from privacy_filter import filter_ocr, has_sensitive_marker
    except Exception as exc:
        log.warning('無法載入 privacy_filter：%s', exc)
        return None
    return make_privacy_checker(filter_ocr, has_sensitive_marker)


def load_recognizer(spec: str | None = None) -> Recognizer:
    """依 'module:function' 載入 C 組的辨識函式。"""
    spec = (spec if spec is not None else os.environ.get('C_RECOGNIZER', '')).strip()
    if not spec:
        raise RecognizerNotConfigured('.env 沒有設定 C_RECOGNIZER')
    module_name, _, func_name = spec.partition(':')
    if not module_name or not func_name:
        raise RecognizerNotConfigured(f'C_RECOGNIZER 格式應為 模組:函式，收到 {spec!r}')
    _add_src_to_path()
    try:
        func = getattr(importlib.import_module(module_name), func_name)
    except (ImportError, AttributeError) as exc:
        raise RecognizerNotConfigured(f'載入 {spec} 失敗：{exc}') from exc
    if not callable(func):
        raise RecognizerNotConfigured(f'{spec} 不是函式')
    return func


_UNSET = object()

# C 組結果裡「判斷要不要重拍」需要的欄位。只有狀態與數字，不含任何 OCR 文字。
SUMMARY_KEYS = ('status', 'retake_reason', 'grouping_strategy', 'detected_numbered_rows',
                'missing_numbered_rows', 'ocr_item_count', 'processing_seconds',
                'detect_method', 'completeness')


def c_summary(result: dict[str, Any]) -> dict[str, Any]:
    """保留 C 組的辨識狀態（create_local_review_payload 會丟掉 status/retake_reason）。"""
    return {k: result.get(k) for k in SUMMARY_KEYS if k in result}


def to_review(result: Any, is_sensitive: Any = _UNSET) -> dict[str, Any]:
    """把 C 組回傳的東西轉成 D 組讀得進的審查資料（未確認、未同意），並實際跑一次個資檢查。

    is_sensitive 預設用 load_privacy_checker()；測試可傳入自己的函式或 None。
    """
    if is_sensitive is _UNSET:
        is_sensitive = load_privacy_checker()
    if not isinstance(result, dict):
        raise RecognitionFailed(f'C 組回傳的不是 dict，而是 {type(result).__name__}')
    try:
        if result.get('schema_version') == d.SCHEMA_VERSION:
            payload = result
        else:
            payload = create_local_review_payload(result)
        review = d.apply_privacy_check(d.load_review(payload), is_sensitive)
        review['c_summary'] = result.get('c_summary') or c_summary(result)
        return review
    except (ValueError, d.ReviewError) as exc:
        raise RecognitionFailed(f'C 組回傳格式不對：{exc}') from exc


def recognize_image_bytes(image: bytes, recognizer: Recognizer, suffix: str = '.jpg') -> dict[str, Any]:
    """把照片寫到暫存檔交給 C 組，回傳審查資料。暫存檔一定會被刪除。"""
    fd, path = tempfile.mkstemp(prefix='medbag_', suffix=suffix)
    try:
        with os.fdopen(fd, 'wb') as fh:
            fh.write(image)
        try:
            result = recognizer(path)
        except (NotImplementedError, ImportError) as exc:  # 入口還沒寫好，或缺套件
            raise RecognizerNotConfigured(f'C 組辨識尚未就緒：{type(exc).__name__}: {exc}') from exc
        except Exception as exc:  # C 組程式的任何錯誤都不讓 bot 當掉
            raise RecognitionFailed(f'C 組辨識失敗：{type(exc).__name__}: {exc}') from exc
        return to_review(result)
    finally:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def stub_recognize(image_path: str) -> dict[str, Any]:
    """虛構的 C 組輸出（grouping JSON 格式），只用來測試正式模式流程。不會讀照片內容。"""
    def v(text):
        return {'value': text}
    return {
        'medications': [
            {'row_number': 1, 'grouping_mode': 'numbered_coordinates_v2',
             'medication_name': v('測試藥甲 500mg'), 'route': v('口服'), 'dose': v('1 顆'),
             'frequency': v('每日三次'), 'timing': v('飯後'), 'duration': v('7 天'),
             'total_quantity': v('21 顆'), 'issues': []},
            {'row_number': 2, 'grouping_mode': 'numbered_coordinates_v2',
             'medication_name': v('測試藥乙 10mg'), 'route': v('口服'), 'dose': None,
             'frequency': v('睡前一次'), 'timing': v('睡前'), 'duration': v('7 天'),
             'total_quantity': v('7 顆'), 'issues': ['每次劑量看不清楚']},
        ],
    }
