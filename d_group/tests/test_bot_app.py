"""LINE Bot 試玩版測試：模擬 LINE 送來的事件，不連網路。需要先 pip install flask。"""
import base64
import hashlib
import hmac
import json
import os
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import flask  # noqa: F401
except ImportError:  # 沒裝 flask 時跳過，不影響其他測試
    flask = None

SECRET = 'test-secret'


@unittest.skipIf(flask is None, '需要 pip install flask')
class BotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ['LINE_CHANNEL_SECRET'] = SECRET
        os.environ['LINE_CHANNEL_ACCESS_TOKEN'] = 'test-token'
        os.environ['DEMO_MODE'] = '1'
        os.environ['DEMO_SAMPLE'] = 'sample_c_to_d_review'
        import bot_app
        cls.bot = bot_app
        bot_app.CHANNEL_SECRET = SECRET
        bot_app.DEMO_SAMPLE = 'sample_c_to_d_review'

    def setUp(self):
        self.sent = []
        self.bot.SESSIONS.clear()
        self.bot.send_reply = lambda token, msgs: self.sent.append(msgs)
        self.client = self.bot.app.test_client()

    def post(self, *events, secret=SECRET):
        body = json.dumps({'events': list(events)}).encode()
        sig = base64.b64encode(hmac.new(secret.encode(), body, hashlib.sha256).digest()).decode()
        return self.client.post('/callback', data=body, headers={'X-Line-Signature': sig})

    @staticmethod
    def ev(etype, **kw):
        return {'type': etype, 'replyToken': 'r', 'source': {'userId': 'U1'}, **kw}

    def postback(self, data):
        return self.post(self.ev('postback', postback={'data': data}))

    def test_bad_signature_rejected(self):
        self.assertEqual(self.post(self.ev('follow'), secret='wrong').status_code, 400)
        self.assertEqual(self.sent, [])

    def test_follow_welcome(self):
        self.post(self.ev('follow'))
        self.assertIn('拍照', self.sent[0][0]['text'])

    def test_full_flow_with_typing(self):
        import d_flex as f
        self.post(self.ev('message', message={'type': 'image', 'id': 'm1'}))
        self.assertIn('試玩模式', self.sent[-1][0]['text'])
        self.assertEqual(self.sent[-1][1]['type'], 'flex')

        self.postback(f.postback('edit', id='local-1'))
        self.assertIn('quickReply', self.sent[-1][0])
        self.postback(f.postback('edit_field', id='local-1', field='dose'))
        # 使用者直接打字輸入劑量
        self.post(self.ev('message', message={'type': 'text', 'text': '2 顆'}))
        self.assertEqual(self.bot.SESSIONS['U1']['review']['medications'][0]['dose'], '2 顆')

        self.postback(f.postback('confirm', id='local-1'))
        self.assertIn('1 種藥', self.sent[-1][0]['altText'])
        self.postback(f.postback('count', n=1))
        self.assertEqual(self.bot.SESSIONS['U1']['review']['status'], 'confirmed')
        self.assertIn('確認了', self.sent[-1][0]['text'])

    def test_postback_without_session(self):
        self.postback('action=confirm&id=local-1')
        self.assertIn('過期', self.sent[-1][0]['text'])

    def test_plain_text_hint(self):
        self.post(self.ev('message', message={'type': 'text', 'text': '你好'}))
        self.assertIn('拍照', self.sent[-1][0]['text'])

    def test_error_does_not_crash(self):
        self.bot.SESSIONS['U1'] = {'review': {'broken': True}, 'pending_edit': None}
        r = self.postback('action=confirm&id=local-1')
        self.assertEqual(r.status_code, 200)
        self.assertIn('問題', self.sent[-1][0]['text'])


if __name__ == '__main__':
    unittest.main()
