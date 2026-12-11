"""D 組的 C 組入口：藥袋照片 → grouping JSON（委派給 C 組 c_recognizer）。

D 組 LINE bot 的 .env 設定 C_RECOGNIZER=ocr_extract:recognize，bot 會這樣呼叫：

    result = recognize('/tmp/medbag_xxx.jpg')

實際辨識由 C 組 src/c_recognizer.py 完成（A 組品質檢查 → B 組透視校正 → RapidOCR
→ medication_grouper v3 分組 → 必要時局部補辨識）。本檔只負責：
  1. 委派給 c_recognizer.recognize()
  2. 用 validate_grouping() 檢查回傳格式，格式不對就丟 ValueError
照片是 D 組的暫存檔，recognize() 回傳後由 D 組（c_bridge.py）立刻刪除。

──────────────── 回傳格式（C 組 grouping JSON，重點欄位）────────────────

    {
      "status": "needs_user_confirmation",      # A 組品質不合格時是 "rejected"，medications 為空
      "retake_reason": null,
      "grouping_strategy": "numbered_coordinates",
      "medications": [
        {
          "row_number": 1,
          "grouping_mode": "numbered_coordinates_v2",   # unstructured_review_cluster_v3 表示一組≠一種藥
          "medication_name": {"value": "藥名", "source_line_ids": [...]},
          "dose": {"value": null, ...},                 # 看不清楚就是 null，不猜
          ...
          "as_needed": null,                            # PRN 才是 true
          "issues": ["..."]
        }
      ],
      "privacy_review": "required", "data_transfer_allowed": false,
      "can_send_to_llm": false, "can_schedule_reminders": false
    }

之後由 c_to_d_interface.create_local_review_payload() 轉成 c-to-d-local-review-v1。
"""
from __future__ import annotations

from typing import Any

FIELDS = ('medication_name', 'route', 'dose', 'frequency', 'timing', 'duration', 'total_quantity')


def validate_grouping(result: Any) -> dict[str, Any]:
    """檢查 C 組回傳的格式，不合就丟 ValueError（訊息說明哪裡不對）。"""
    if not isinstance(result, dict) or not isinstance(result.get('medications'), list):
        raise ValueError('回傳必須是 dict，且有 medications 清單')
    if result.get('status') == 'rejected' and result['medications']:
        raise ValueError('status=rejected 時 medications 必須是空的')
    for i, med in enumerate(result['medications']):
        where = f'medications[{i}]'
        if not isinstance(med, dict):
            raise ValueError(f'{where} 必須是 dict')
        for field in FIELDS:
            value = med.get(field)
            if value is None:
                continue
            if not isinstance(value, dict) or not isinstance(value.get('value'), (str, type(None))):
                raise ValueError(f'{where}.{field} 必須是 {{"value": 字串}} 或 None')
        if med.get('row_number') is not None and type(med.get('row_number')) is not int:
            raise ValueError(f'{where}.row_number 必須是整數或 None')
        if med.get('as_needed') not in (True, None):
            raise ValueError(f'{where}.as_needed 只能是 True 或 None')
        issues = med.get('issues', [])
        if not isinstance(issues, list) or not all(isinstance(x, str) for x in issues):
            raise ValueError(f'{where}.issues 必須是字串清單')
    return result


# ---------------------------------------------------------------- 藥袋完整性（讀完內容後）
# A 組在「藥袋占滿畫面」（full_frame）時看不到藥袋邊緣，無法判斷有沒有被切掉，
# 所以 OCR 之後再看一次：文字框被畫面邊緣切斷 → 藥袋有一部分在畫面外。
EDGE_TOL = 0.012        # 文字框離畫面邊緣小於短邊的 1.2% 算「碰到邊」
# 同一邊有超過這麼多個文字框碰到邊 → 判定該邊被切掉。
# full_frame（看不到藥袋邊緣）只靠這一關，所以比較嚴；其他情況 A 組已經檢查過外框，
# 校正後的影像就是藥袋本身，底部圖示等貼邊的字比較多，放寬一些（實測完整照片最多 4 個）。
MAX_EDGE_BOXES = {'full_frame': 2}
MAX_EDGE_BOXES_DEFAULT = 4
MIN_TEXT_BOXES = 8      # 整張藥袋讀到的文字框少於這個數 → 內容不夠，請重拍


def check_completeness(shape: Any, boxes: Any, detect_method: str | None = None) -> dict[str, Any]:
    """依第一次 OCR（整張校正後影像）的文字框位置判斷藥袋是否完整。只看座標，不看文字內容。"""
    if shape is None:
        return {'ok': None, 'reason': 'no_ocr_probe'}
    height, width = int(shape[0]), int(shape[1])
    tol = EDGE_TOL * min(height, width)
    touch = {'left': 0, 'top': 0, 'right': 0, 'bottom': 0}
    count = 0
    for box in boxes or []:
        try:
            xs = [float(p[0]) for p in box]
            ys = [float(p[1]) for p in box]
        except (TypeError, ValueError, IndexError):
            continue
        if not xs:
            continue
        count += 1
        touch['left'] += min(xs) <= tol
        touch['top'] += min(ys) <= tol
        touch['right'] += max(xs) >= width - 1 - tol
        touch['bottom'] += max(ys) >= height - 1 - tol
    limit = MAX_EDGE_BOXES.get(detect_method or '', MAX_EDGE_BOXES_DEFAULT)
    cut = sorted(side for side, n in touch.items() if n > limit)
    ok = not cut and count >= MIN_TEXT_BOXES
    return {'ok': ok, 'text_boxes': count, 'cut_sides': cut, 'edge_boxes': touch,
            'found': 'OK' if ok else (('cut:' + '+'.join(cut)) if cut else f'few_text:{count}')}


class _FirstOCRProbe:
    """包住 C 組的 OCR 引擎，記下第一次（整張校正後影像）的影像大小與文字框座標。不記文字。"""

    def __init__(self, engine: Any):
        self.engine = engine
        self.shape = None
        self.boxes = None

    def __call__(self, image: Any) -> Any:
        result = self.engine(image)
        if self.shape is None:
            self.shape = getattr(image, 'shape', None)
            boxes = getattr(result, 'boxes', None)
            self.boxes = [] if boxes is None else [[(p[0], p[1]) for p in b] for b in boxes]
        return result


def recognize(image_path: str) -> dict[str, Any]:
    """D 組 bot 呼叫的入口：照片路徑 → C 組 grouping JSON（已檢查格式）。

    走 C 組同一套流程（A → B → RapidOCR → 分組），另外加兩個欄位給 D 組判斷要不要重拍：
      detect_method：A 組怎麼找到藥袋（paper / blob / full_frame…）
      completeness：讀完內容後的完整性檢查（見 check_completeness）；不合格時 D 組請使用者重拍
    C 組沒有 _run/_ab_components（介面改了）時，直接用 c_recognizer.recognize()，不做完整性檢查。

    C 組在輸入錯誤時丟 FileNotFoundError / ValueError，環境或 B 組校正失敗時丟 RuntimeError；
    這些都交給 D 組 c_bridge 接住，回覆使用者一般性的錯誤訊息。
    """
    import c_recognizer as c  # 放在這裡，沒裝 rapidocr 也能 import 本檔做測試
    if not all(hasattr(c, name) for name in ('_run', '_ab_components', '_ocr_engine', '_s2t')):
        return validate_grouping(c.recognize(image_path))
    load_image, check_quality, rectify = c._ab_components()
    seen: dict[str, Any] = {}

    def quality(image: Any) -> Any:
        qa = check_quality(image)
        if isinstance(qa, dict):
            seen['detect_method'] = (qa.get('metrics') or {}).get('detect_method')
        return qa

    probe = _FirstOCRProbe(c._ocr_engine())
    result = c._run(image_path, load_image=load_image, check_quality=quality, rectify=rectify,
                    engine=probe, converter=c._s2t())
    result = validate_grouping(result)
    result['detect_method'] = seen.get('detect_method')
    if result.get('status') != 'rejected':
        result['completeness'] = check_completeness(probe.shape, probe.boxes, seen.get('detect_method'))
    return result


def parse(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """離線用：已經有 OCR 文字與四角座標時直接分組（C 組 c_recognizer.parse）。

    不會跑 A/B，也不會局部補辨識；LINE 照片流程請用 recognize()。
    """
    from c_recognizer import parse as c_parse
    return validate_grouping(c_parse(lines))
