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


def recognize(image_path: str) -> dict[str, Any]:
    """D 組 bot 呼叫的入口：照片路徑 → C 組 grouping JSON（已檢查格式）。

    C 組在輸入錯誤時丟 FileNotFoundError / ValueError，環境或 B 組校正失敗時丟 RuntimeError；
    這些都交給 D 組 c_bridge 接住，回覆使用者一般性的錯誤訊息。
    """
    from c_recognizer import recognize as c_recognize  # 放在這裡，沒裝 rapidocr 也能 import 本檔做測試
    return validate_grouping(c_recognize(image_path))


def parse(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """離線用：已經有 OCR 文字與四角座標時直接分組（C 組 c_recognizer.parse）。

    不會跑 A/B，也不會局部補辨識；LINE 照片流程請用 recognize()。
    """
    from c_recognizer import parse as c_parse
    return validate_grouping(c_parse(lines))
