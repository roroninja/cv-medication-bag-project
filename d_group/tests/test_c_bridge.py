"""C 組接口測試：載入辨識函式、格式轉換、暫存照片一定刪除。不連網路。"""
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import c_bridge  # noqa: E402
import d_review as d  # noqa: E402


class LoadRecognizerTest(unittest.TestCase):
    def test_empty_spec(self):
        with self.assertRaises(c_bridge.RecognizerNotConfigured):
            c_bridge.load_recognizer('')

    def test_bad_format(self):
        with self.assertRaises(c_bridge.RecognizerNotConfigured):
            c_bridge.load_recognizer('c_bridge')

    def test_missing_module(self):
        with self.assertRaises(c_bridge.RecognizerNotConfigured):
            c_bridge.load_recognizer('no_such_module_xyz:run')

    def test_stub(self):
        self.assertIs(c_bridge.load_recognizer('c_bridge:stub_recognize'), c_bridge.stub_recognize)


class ToReviewTest(unittest.TestCase):
    def test_grouping_json_converted(self):
        review = c_bridge.to_review(c_bridge.stub_recognize('x.jpg'))
        self.assertEqual(review['schema_version'], d.SCHEMA_VERSION)
        self.assertEqual(len(review['medications']), 2)
        self.assertEqual(review['medications'][0]['name'], '測試藥甲 500mg')
        self.assertIsNone(review['medications'][1]['dose'])
        self.assertFalse(review['can_send_to_llm'])

    def test_c_summary_kept_without_text(self):
        result = {'status': 'rejected', 'retake_reason': 'cut_off', 'grouping_strategy': 'rejected',
                  'missing_numbered_rows': [], 'detect_method': 'full_frame', 'medications': [],
                  'warnings': ['不應帶過來的文字']}
        summary = c_bridge.to_review(result, is_sensitive=None)['c_summary']
        self.assertEqual(summary['status'], 'rejected')
        self.assertEqual(summary['retake_reason'], 'cut_off')
        self.assertEqual(summary['detect_method'], 'full_frame')
        self.assertNotIn('warnings', summary)
        review = c_bridge.to_review(dict(c_bridge.stub_recognize('x'), completeness={'ok': False}),
                                    is_sensitive=None)
        self.assertEqual(d.retake_reason(review), 'incomplete')

    def test_review_payload_used_directly(self):
        payload = {'schema_version': d.SCHEMA_VERSION, 'medications': [], 'privacy_review': 'required'}
        self.assertEqual(c_bridge.to_review(payload)['medications'], [])

    def test_bad_result(self):
        for bad in (None, [], {'no': 'medications'}):
            with self.assertRaises(c_bridge.RecognitionFailed):
                c_bridge.to_review(bad)


class RecognizeBytesTest(unittest.TestCase):
    def test_temp_file_deleted_after_success(self):
        seen = {}

        def rec(path):
            seen['path'] = path
            seen['bytes'] = pathlib.Path(path).read_bytes()
            return c_bridge.stub_recognize(path)

        review = c_bridge.recognize_image_bytes(b'fake-jpeg', rec)
        self.assertEqual(seen['bytes'], b'fake-jpeg')
        self.assertFalse(os.path.exists(seen['path']))
        self.assertEqual(len(review['medications']), 2)

    def test_temp_file_deleted_after_error(self):
        seen = {}

        def rec(path):
            seen['path'] = path
            raise RuntimeError('OCR crashed')

        with self.assertRaises(c_bridge.RecognitionFailed):
            c_bridge.recognize_image_bytes(b'x', rec)
        self.assertFalse(os.path.exists(seen['path']))

    def test_not_implemented_means_not_ready(self):
        def rec(path):
            raise NotImplementedError('C 組尚未完成 parse()')
        with self.assertRaises(c_bridge.RecognizerNotConfigured):
            c_bridge.recognize_image_bytes(b'x', rec)


class PrivacyCheckTest(unittest.TestCase):
    def test_privacy_check_runs_on_conversion(self):
        review = c_bridge.to_review(c_bridge.stub_recognize('x'), lambda texts: (False, 'candidate_only'))
        self.assertEqual(review['privacy_review'], 'passed')
        review = c_bridge.to_review(c_bridge.stub_recognize('x'), lambda texts: (any('測試藥甲' in t for t in texts), None))
        self.assertEqual(review['privacy_review'], 'failed')
        review = c_bridge.to_review(c_bridge.stub_recognize('x'), None)
        self.assertEqual(review['privacy_review'], 'required')

    def test_make_checker_uses_filter_ocr(self):
        calls = []

        def fake_filter(lines):
            calls.append(lines)
            return [], {'status': 'needs_review', 'mixed_sensitive_line_ids': []}

        check = c_bridge.make_privacy_checker(fake_filter, lambda t: '姓名' in t)
        self.assertEqual(check(['1 顆', '飯後']), (False, 'needs_review'))
        self.assertEqual(calls[0][1], {'id': 1, 'text': '飯後'})
        self.assertTrue(check(['姓名 王小明'])[0])

        mixed = c_bridge.make_privacy_checker(
            lambda lines: ([], {'status': 'needs_review', 'mixed_sensitive_line_ids': [0]}), lambda t: False)
        self.assertTrue(mixed(['x'])[0])

    def test_consent_alone_does_not_pass(self):
        review = c_bridge.to_review(c_bridge.stub_recognize('x'), None)
        with self.assertRaises(d.ReviewError):
            d.allow_transfer_after_consent(d.record_consent(review, True))


if __name__ == '__main__':
    unittest.main()
