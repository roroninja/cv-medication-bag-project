"""Flex Message 產生器測試。"""
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import d_flex as f  # noqa: E402
import d_review as d  # noqa: E402

SAMPLES = ROOT / 'samples'


def sample(name):
    return d.load_review(json.loads((SAMPLES / f'{name}.json').read_text(encoding='utf-8')))


def walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from walk(v)


class GateTest(unittest.TestCase):
    def test_real_send_blocked_by_default(self):
        with self.assertRaises(f.FlexError):
            f.build_review_message(sample('case_a_multi_as_needed'))

    def test_allowed_after_review_and_consent(self):
        r = sample('case_a_multi_as_needed')
        r['privacy_review'] = 'passed'
        r['data_transfer_allowed'] = True
        r = d.record_consent(r, True)
        self.assertEqual(f.build_review_message(r)['type'], 'flex')


class MessageTest(unittest.TestCase):
    def test_carousel_shape(self):
        msg = f.build_review_message(sample('case_a_multi_as_needed'), preview=True)
        self.assertEqual(msg['contents']['type'], 'carousel')
        self.assertEqual(len(msg['contents']['contents']), 2)
        self.assertIn('2 種藥', msg['altText'])

    def test_limits(self):
        msg = f.build_review_message(sample('sample_c_to_d_review'), preview=True)
        for node in walk(msg):
            action = node.get('action') if isinstance(node.get('action'), dict) else None
            if action:
                self.assertLessEqual(len(action['label']), 20)
                self.assertLessEqual(len(action['data'].encode()), 300)
        self.assertLess(len(json.dumps(msg, ensure_ascii=False).encode()), 50_000)

    def test_missing_dose_has_no_confirm_button(self):
        msg = f.build_review_message(sample('sample_c_to_d_review'), preview=True)
        datas = [n['action']['data'] for n in walk(msg) if isinstance(n.get('action'), dict)]
        self.assertFalse(any(x.startswith('action=confirm') for x in datas))
        self.assertTrue(any(x.startswith('action=edit') for x in datas))
        texts = [n['text'] for n in walk(msg) if n.get('type') == 'text']
        self.assertIn(d.MISSING_TEXT, texts)

    def test_llm_sentence_used(self):
        msg = f.build_review_message(sample('case_a_multi_as_needed'), {'local-1': '測試句子'}, preview=True)
        texts = [n['text'] for n in walk(msg) if n.get('type') == 'text']
        self.assertIn('測試句子', texts)

    def test_empty_gives_retake(self):
        msg = f.build_review_message(sample('case_c_no_medication'), preview=True)
        self.assertEqual(msg['type'], 'text')

    def test_edit_quick_reply_missing_first(self):
        msg = f.edit_field_quick_reply(sample('sample_c_to_d_review'), 'local-1', preview=True)
        first = msg['quickReply']['items'][0]['action']
        self.assertIn('field=dose', first['data'])
        self.assertLessEqual(len(msg['quickReply']['items']), 13)


class FlowTest(unittest.TestCase):
    def test_full_postback_flow(self):
        r = sample('sample_c_to_d_review')
        r, out = f.handle_postback(r, f.postback('edit', id='local-1'), preview=True)
        self.assertIn('quickReply', out[0])
        r, out = f.handle_postback(r, f.postback('edit_field', id='local-1', field='dose'), preview=True)
        self.assertIn('1 顆', [i['action']['label'] for i in out[0]['quickReply']['items']])
        r, out = f.handle_postback(r, f.postback('set', id='local-1', field='dose', value='1 顆'), preview=True)
        self.assertEqual(r['medications'][0]['dose'], '1 顆')
        r, out = f.handle_postback(r, f.postback('confirm', id='local-1'), preview=True)
        self.assertIn('1 種藥', out[0]['altText'])
        r, out = f.handle_postback(r, f.postback('count', n=1), preview=True)
        self.assertEqual(r['d_review_status'], 'confirmed')
        self.assertIn('1 種藥的提醒時間', out[0]['text'])

    def test_errors_become_messages(self):
        r = sample('sample_c_to_d_review')
        r2, out = f.handle_postback(r, f.postback('confirm', id='local-1'), preview=True)
        self.assertFalse(r2['medications'][0]['confirmed'])
        self.assertIn('還沒填', out[0]['text'])

    def test_as_needed_toggle_and_done(self):
        r = sample('case_a_multi_as_needed')
        for cid in ('local-1', 'local-2'):
            r, _ = f.handle_postback(r, f.postback('confirm', id=cid), preview=True)
        r, out = f.handle_postback(r, f.postback('count', n=2), preview=True)
        self.assertIn('需要時才吃的藥不會定時提醒', out[0]['text'])

    def test_unknown_action(self):
        r = sample('sample_c_to_d_review')
        _, out = f.handle_postback(r, 'action=zzz', preview=True)
        self.assertIn('過期', out[0]['text'])


if __name__ == '__main__':
    unittest.main()
