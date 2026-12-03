"""Gemini 說明句測試：用假的 HTTP 回應，不連網路。"""
import json
import pathlib
import sys
import unittest
import urllib.error

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import d_flex as f  # noqa: E402
import d_llm  # noqa: E402
import d_review as d  # noqa: E402

SAMPLES = ROOT / 'samples'


def sample(name):
    return d.load_review(json.loads((SAMPLES / f'{name}.json').read_text(encoding='utf-8')))


def fake_post(sentences, calls=None):
    def post(url, payload, key):
        if calls is not None:
            calls.append((url, payload, key))
        return {'candidates': [{'content': {'parts': [{'text': json.dumps(sentences, ensure_ascii=False)}]}}]}
    return post


GOOD_A = '虛構測試藥 A 一天吃三次，吃完飯再吃，每次 1 顆，連續吃 7 天。'


class GenerateTest(unittest.TestCase):
    def test_no_key_no_call(self):
        calls = []
        out = d_llm.generate_sentences(sample('case_a_multi_as_needed'), preview=True, api_key='',
                                       post=fake_post({}, calls))
        self.assertEqual(out, {})
        self.assertEqual(calls, [])

    def test_blocked_without_consent(self):
        calls = []
        out = d_llm.generate_sentences(sample('case_a_multi_as_needed'), api_key='k',
                                       post=fake_post({'local-1': GOOD_A}, calls))
        self.assertEqual(out, {})
        self.assertEqual(calls, [])

    def test_allowed_after_consent(self):
        r = sample('case_a_multi_as_needed')
        r['privacy_review'] = 'passed'
        r['can_send_to_llm'] = True
        r = d.record_consent(r, True)
        out = d_llm.generate_sentences(r, api_key='k', model='m', post=fake_post({'local-1': GOOD_A}))
        self.assertEqual(out, {'local-1': GOOD_A})

    def test_bad_sentence_dropped_good_kept(self):
        calls = []
        out = d_llm.generate_sentences(
            sample('case_a_multi_as_needed'), preview=True, api_key='k', model='m',
            post=fake_post({'local-1': GOOD_A.replace('1 顆', '2 顆'),
                            'local-2': '虛構測試藥 B 是不舒服、需要的時候才吃，每次 1 顆。'}, calls))
        self.assertNotIn('local-1', out)  # 劑量被改掉 → 用模板句
        self.assertIn('local-2', out)
        url, payload, key = calls[0]
        self.assertIn('/models/m:generateContent', url)
        self.assertEqual(key, 'k')
        prompt = payload['contents'][0]['parts'][0]['text']
        self.assertIn('虛構測試藥 A', prompt)
        self.assertNotIn('review_issues', prompt)

    def test_network_error_returns_empty(self):
        def boom(url, payload, key):
            raise urllib.error.URLError('down')
        self.assertEqual(d_llm.generate_sentences(sample('case_a_multi_as_needed'), preview=True,
                                                  api_key='k', post=boom), {})

    def test_garbage_response_returns_empty(self):
        def garbage(url, payload, key):
            return {'candidates': [{'content': {'parts': [{'text': 'not json'}]}}]}
        self.assertEqual(d_llm.generate_sentences(sample('case_a_multi_as_needed'), preview=True,
                                                  api_key='k', post=garbage), {})


class CardIntegrationTest(unittest.TestCase):
    def test_edited_med_uses_template(self):
        r = sample('case_a_multi_as_needed')
        sentences = {'local-1': GOOD_A}
        texts = lambda m: [n.get('text') for n in json.loads(json.dumps(m))['contents']['contents'][0]['body']['contents']]  # noqa: E731
        self.assertIn(GOOD_A, texts(f.build_review_message(r, sentences, preview=True)))
        r = d.apply_edit(r, 'local-1', 'dose', '2 顆')
        out = texts(f.build_review_message(r, sentences, preview=True))
        self.assertNotIn(GOOD_A, out)
        self.assertTrue(any('2 顆' in (t or '') for t in out))


if __name__ == '__main__':
    unittest.main()
