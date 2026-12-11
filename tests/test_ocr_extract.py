"""src/ocr_extract.py 與 C→D 串接測試。只用虛構文字，不需要 rapidocr 或真實照片。

執行（在 repo 根目錄，用 C 組的環境）：
    .\\.venv_rapid\\Scripts\\python.exe -m unittest tests/test_ocr_extract.py
（不要用 discover：tests/test_paddle.py 一 import 就會跑 OCR）
整合測試需要 numpy 和 C 組的 src/c_recognizer.py，缺少時自動略過。
"""
import pathlib
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'd_group'))

import ocr_extract as c  # noqa: E402

try:
    import numpy as np
    import c_recognizer
except ImportError:  # 沒有 numpy 或 C 組程式
    np = None
    c_recognizer = None

GOOD = {'status': 'needs_user_confirmation', 'medications': [{
    'row_number': 1, 'grouping_mode': 'numbered_coordinates_v2',
    'medication_name': {'value': '測試藥甲', 'source_line_ids': [3]}, 'route': {'value': '口服'},
    'dose': None, 'frequency': {'value': '每日三次'}, 'timing': {'value': None},
    'duration': {'value': '7 天'}, 'total_quantity': {'value': '21 顆'},
    'as_needed': None, 'issues': ['每次劑量看不清楚'],
}]}


class ValidateTest(unittest.TestCase):
    def test_good(self):
        self.assertIs(c.validate_grouping(GOOD), GOOD)
        rejected = {'status': 'rejected', 'retake_reason': 'blur', 'medications': []}
        self.assertIs(c.validate_grouping(rejected), rejected)

    def test_bad(self):
        bad_meds = [
            {'medication_name': '直接放字串'},
            {'dose': {'value': 1}},
            {'row_number': '1'},
            {'as_needed': False},
            {'issues': '不是清單'},
        ]
        for med in bad_meds:
            with self.assertRaises(ValueError, msg=med):
                c.validate_grouping({'medications': [med]})
        for bad in (None, [], {'medications': 'x'}, {'status': 'rejected', 'medications': [{}]}):
            with self.assertRaises(ValueError):
                c.validate_grouping(bad)


class DelegateTest(unittest.TestCase):
    def fake_module(self, result):
        return types.SimpleNamespace(recognize=lambda path: result, parse=lambda lines: result)

    def test_recognize_delegates_and_validates(self):
        with mock.patch.dict(sys.modules, {'c_recognizer': self.fake_module(GOOD)}):
            self.assertIs(c.recognize('x.jpg'), GOOD)
        with mock.patch.dict(sys.modules, {'c_recognizer': self.fake_module({'medications': [{'dose': '1'}]})}):
            with self.assertRaises(ValueError):
                c.recognize('x.jpg')

    def test_parse_delegates(self):
        with mock.patch.dict(sys.modules, {'c_recognizer': self.fake_module(GOOD)}):
            self.assertIs(c.parse([]), GOOD)


def item(text, x, y, width=180):
    return {'text': text, 'confidence': .99,
            'box': [[x, y], [x + width, y], [x + width, y + 24], [x, y + 24]]}


class FakeOCR:
    def __init__(self, sets):
        self.sets = iter(sets)

    def __call__(self, image):
        results = next(self.sets)
        return SimpleNamespace(txts=[r['text'] for r in results],
                               boxes=[r['box'] for r in results], scores=[r['confidence'] for r in results])


class Identity:
    @staticmethod
    def convert(text):
        return text


@unittest.skipIf(c_recognizer is None, '需要 numpy 與 src/c_recognizer.py')
class EndToEndTest(unittest.TestCase):
    """C 組流程（A/B/OCR 用替身）→ ocr_extract → D 組 c_bridge（真的 privacy_filter）。"""

    def run_c(self, ocr_sets, quality_ok=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = str(pathlib.Path(tmp.name) / 'fake.jpg')
        pathlib.Path(path).write_bytes(b'fake')
        image = np.zeros((1400, 1000, 3), dtype=np.uint8)
        qa = ({'quality_ok': True, 'corners': [[0, 0], [999, 0], [999, 1399], [0, 1399]],
               'metrics': {'detect_method': 'full_frame'}} if quality_ok
              else {'quality_ok': False, 'retake_reason': 'blur', 'corners': None})
        ab = lambda: (lambda _: image, lambda _: qa, lambda img, corners: (img, None, {}))  # noqa: E731
        with mock.patch.object(c_recognizer, '_ab_components', ab), \
                mock.patch.object(c_recognizer, '_ocr_engine', lambda: FakeOCR(ocr_sets)), \
                mock.patch.object(c_recognizer, '_s2t', lambda: Identity()):
            return c.recognize(path)

    def to_review(self, grouping):
        import c_bridge
        return c_bridge.to_review(grouping)

    BAG = [item('姓名：虛構測試', 60, 35), item('學名含量Lorazepam', 80, 350),
           item('每次1錠', 80, 460), item('口服需要時睡前使用', 80, 540)] + \
          [item(f'注意事項{i}', 80, 650 + 60 * i) for i in range(6)]

    def test_photo_to_review_privacy_passed(self):
        grouping = self.run_c([self.BAG])
        self.assertTrue(grouping['completeness']['ok'], grouping['completeness'])
        review = self.to_review(grouping)
        self.assertEqual(review['medications'][0]['name'], 'Lorazepam')
        self.assertNotIn('虛構測試', str(review))
        self.assertEqual(review['privacy_review'], 'passed')  # privacy_filter 真的有跑
        self.assertIn('privacy_filter_status', review)
        self.assertFalse(review['data_transfer_allowed'])  # 還沒同意
        self.assertFalse(review['can_send_to_llm'])
        self.assertEqual(review['d_review_status'], 'pending')
        self.assertEqual(review['status'], 'needs_confirmation')  # C 組欄位原樣

    def test_quality_rejected_means_retake(self):
        import d_review as d
        review = self.to_review(self.run_c([], quality_ok=False))
        self.assertTrue(d.needs_retake(review))
        self.assertEqual(d.retake_reason(review), 'blur')

    def test_text_cut_by_edge_means_retake(self):
        import d_review as d
        cut = self.BAG + [item(f'被切斷的字{i}', 900, 100 + 80 * i, width=100) for i in range(4)]  # 右緣 x=1000
        grouping = self.run_c([cut])
        self.assertEqual(grouping['detect_method'], 'full_frame')
        self.assertEqual(grouping['completeness']['cut_sides'], ['right'])
        review = self.to_review(grouping)
        self.assertEqual(d.retake_reason(review), 'incomplete')
        self.assertTrue(d.needs_retake(review))


class CompletenessTest(unittest.TestCase):
    def box(self, x0, y0, x1, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def test_rules(self):
        inside = [self.box(100, 100 + 50 * i, 500, 130 + 50 * i) for i in range(10)]
        self.assertTrue(c.check_completeness((1400, 1000, 3), inside)['ok'])
        few = c.check_completeness((1400, 1000, 3), inside[:3])
        self.assertFalse(few['ok'])
        self.assertEqual(few['found'], 'few_text:3')
        two_edge = inside + [self.box(0, 300, 200, 330), self.box(0, 400, 200, 430)]
        self.assertTrue(c.check_completeness((1400, 1000, 3), two_edge)['ok'])  # 偶爾 1、2 個碰邊不算
        bottom = inside + [self.box(100 * i, 1390, 100 * i + 80, 1399) for i in range(3)]
        result = c.check_completeness((1400, 1000, 3), bottom, 'full_frame')
        self.assertEqual(result['cut_sides'], ['bottom'])
        self.assertFalse(result['ok'])
        self.assertTrue(c.check_completeness((1400, 1000, 3), bottom, 'paper')['ok'])  # 看得到外框時放寬
        five = inside + [self.box(100 * i, 1390, 100 * i + 80, 1399) for i in range(5)]
        self.assertFalse(c.check_completeness((1400, 1000, 3), five, 'paper')['ok'])
        self.assertIsNone(c.check_completeness(None, [])['ok'])


if __name__ == '__main__':
    unittest.main()
