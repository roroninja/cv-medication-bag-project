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
        os.environ['GEMINI_API_KEY'] = ''  # 測試不連網路
        os.environ['DEMO_SAMPLE'] = 'sample_c_to_d_review'
        import bot_app
        cls.bot = bot_app
        bot_app.CHANNEL_SECRET = SECRET
        bot_app.DEMO_SAMPLE = 'sample_c_to_d_review'

    def setUp(self):
        self.sent = []
        self.bot.SESSIONS.clear()
        self.bot.send_reply = lambda token, msgs: self.sent.append(msgs)
        self.bot.get_display_name = lambda uid: '王小美'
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
        self.assertIn('王小美您好', self.sent[-1][1]['text'])
        self.assertEqual(self.sent[-1][2]['type'], 'flex')

        self.postback(f.postback('edit', id='local-1'))
        self.assertIn('quickReply', self.sent[-1][0])
        self.postback(f.postback('edit_field', id='local-1', field='dose'))
        # 使用者直接打字輸入劑量
        self.post(self.ev('message', message={'type': 'text', 'text': '2 顆'}))
        self.assertEqual(self.bot.SESSIONS['U1']['review']['medications'][0]['dose'], '2 顆')

        self.postback(f.postback('confirm', id='local-1'))
        self.assertIn('1 種藥', self.sent[-1][0]['altText'])
        self.postback(f.postback('count', n=1))
        self.assertEqual(self.bot.SESSIONS['U1']['review']['d_review_status'], 'confirmed')
        self.assertIn('確認了', self.sent[-1][0]['text'])

    def test_reminder_time_confirm_and_simulate(self):
        import tempfile
        import d_flex as f
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bot.REMINDER_DB = str(pathlib.Path(tmp.name) / 'r.db')
        self.post(self.ev('message', message={'type': 'image', 'id': 'm1'}))
        self.postback(f.postback('set', id='local-1', field='dose', value='1 顆'))
        self.postback(f.postback('confirm', id='local-1'))
        self.postback(f.postback('count', n=1))
        self.assertEqual(self.sent[-1][-1]['altText'], '請確認吃藥提醒的時間')
        plan = self.bot.SESSIONS['U1']['plan']
        n = len(plan['items'][0]['times'])
        # 用時間選單新增一個時間（LINE 會把選的時間放在 postback.params.time）
        self.post(self.ev('postback', postback={'data': f.postback('rtime', id='local-1', i=n),
                                                'params': {'time': '21:00'}}))
        self.assertIn('21:00', self.bot.SESSIONS['U1']['plan']['items'][0]['times'])
        self.postback(f.postback('rok'))
        self.assertIn('設定好了', self.sent[-1][0]['text'])
        self.assertTrue(self.bot.SESSIONS['U1']['review']['can_schedule_reminders'])
        self.assertIn('21:00', json.dumps(self.bot.get_store().load_plan('U1')))
        self.postback(f.postback('rsim'))
        self.assertIn('模擬', self.sent[-1][0]['altText'])
        self.postback(f.postback('rtaken', t='21:00'))
        self.assertIn('已經記錄', self.sent[-1][0]['text'])
        self.assertEqual(self.bot.get_store().taken_count('U1'), 1)

    def test_greeting_without_name(self):
        self.bot.get_display_name = lambda uid: None
        self.post(self.ev('message', message={'type': 'image', 'id': 'm1'}))
        self.assertTrue(self.sent[-1][1]['text'].startswith('您好'))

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


@unittest.skipIf(flask is None, '需要 pip install flask')
class FormalModeTest(unittest.TestCase):
    """正式模式：用 c_bridge.stub_recognize 代替 C 組，下載照片也換成假的。"""

    @classmethod
    def setUpClass(cls):
        os.environ['LINE_CHANNEL_SECRET'] = SECRET
        os.environ['GEMINI_API_KEY'] = ''
        import bot_app
        import c_bridge
        cls.bot = bot_app
        cls.c_bridge = c_bridge

    def setUp(self):
        self.sent = []
        b = self.bot
        self._saved = (b.DEMO_MODE, b.download_image, b._recognizer,
                       b.send_reply, b.get_display_name, self.c_bridge.load_privacy_checker)
        b.DEMO_MODE = False
        self.c_bridge.load_privacy_checker = lambda: (lambda texts: (False, 'candidate_only'))  # 假的過濾器：都沒有個資
        b.CHANNEL_SECRET = SECRET
        b.download_image = lambda mid: b'fake-jpeg'
        b._recognizer = self.c_bridge.stub_recognize
        b.send_reply = lambda token, msgs: self.sent.append(msgs)
        b.get_display_name = lambda uid: None
        b.SESSIONS.clear()
        self.client = b.app.test_client()

    def tearDown(self):
        b = self.bot
        (b.DEMO_MODE, b.download_image, b._recognizer,
         b.send_reply, b.get_display_name, self.c_bridge.load_privacy_checker) = self._saved

    post = BotTest.post
    ev = staticmethod(BotTest.ev)
    postback = BotTest.postback

    def photo(self):
        self.post(self.ev('message', message={'type': 'image', 'id': 'm1'}))

    def test_consent_first_then_cards(self):
        import d_flex as f
        self.photo()
        first = self.sent[-1]
        self.assertEqual(len(first), 1)
        self.assertIn('整理', first[0]['altText'])  # 同意詢問
        self.assertNotIn('測試藥', json.dumps(first, ensure_ascii=False))  # 同意前不含藥品資料
        self.postback(f.postback('consent', agree='1'))
        self.assertEqual(self.sent[-1][-1]['type'], 'flex')
        self.assertIn('2 種藥', self.sent[-1][-1]['altText'])
        review = self.bot.SESSIONS['U1']['review']
        self.assertEqual(review['privacy_review'], 'passed')
        self.assertTrue(review['data_transfer_allowed'])
        self.assertFalse(review['can_send_to_llm'])
        # 同意後可以正常修改與確認
        self.postback(f.postback('set', id='local-2', field='dose', value='1 顆'))
        self.postback(f.postback('confirm', id='local-1'))
        self.postback(f.postback('confirm', id='local-2'))
        self.postback(f.postback('count', n=2))
        self.assertEqual(self.bot.SESSIONS['U1']['review']['d_review_status'], 'confirmed')

    def test_buttons_blocked_before_consent(self):
        import d_flex as f
        self.photo()
        self.postback(f.postback('confirm', id='local-1'))
        self.assertIn('整理', self.sent[-1][0]['altText'])  # 再問一次同意
        self.assertFalse(self.bot.SESSIONS['U1']['review']['medications'][0]['confirmed'])

    def test_decline_clears_review(self):
        import d_flex as f
        self.photo()
        self.postback(f.postback('consent', agree='0'))
        self.assertIn('不整理', self.sent[-1][0]['text'])
        self.assertIsNone(self.bot.SESSIONS['U1']['review'])

    def test_privacy_failed_no_consent_no_cards(self):
        self.c_bridge.load_privacy_checker = lambda: (lambda texts: (any('測試藥甲' in t for t in texts), None))
        self.photo()
        self.assertIn('個人資料', self.sent[-1][0]['text'])
        self.assertIsNone(self.bot.SESSIONS['U1']['review'])

    def test_privacy_filter_missing_means_not_ready(self):
        self.c_bridge.load_privacy_checker = lambda: None
        self.photo()
        self.assertIn('準備中', self.sent[-1][0]['text'])
        self.assertNotIn('測試藥', json.dumps(self.sent, ensure_ascii=False))

    def test_c_quality_rejected_asks_retake(self):
        self.bot._recognizer = lambda path: {'status': 'rejected', 'retake_reason': 'blur', 'medications': []}
        self.photo()
        self.assertIn('再拍一次', self.sent[-1][0]['text'])  # 不認得的原因 → 一般重拍說明

    def test_retake_message_follows_a_reason(self):
        self.bot._recognizer = lambda path: {'status': 'rejected', 'retake_reason': 'cut_off', 'medications': []}
        self.photo()
        self.assertIn('四個角', self.sent[-1][0]['text'])
        self.assertNotIn('沒有看到藥袋', self.sent[-1][0]['text'])
        self.assertIsNone(self.bot.SESSIONS['U1']['review'])

    def test_incomplete_bag_asks_retake_even_with_medications(self):
        good = self.c_bridge.stub_recognize('x')
        good['completeness'] = {'ok': False, 'found': 'cut:right'}
        self.bot._recognizer = lambda path: good
        self.photo()
        self.assertIn('沒有拍完整', self.sent[-1][0]['text'])
        self.assertIsNone(self.bot.SESSIONS['U1']['review'])
        self.assertNotIn('測試藥', json.dumps(self.sent, ensure_ascii=False))

    def test_recognizer_not_configured(self):
        def boom():
            raise self.c_bridge.RecognizerNotConfigured('沒設定')
        self.bot._recognizer = None
        saved = self.bot.get_recognizer
        self.bot.get_recognizer = boom
        try:
            self.photo()
        finally:
            self.bot.get_recognizer = saved
        self.assertIn('準備中', self.sent[-1][0]['text'])

    def test_recognition_failed_asks_retake(self):
        def bad(path):
            raise RuntimeError('OCR crashed')
        self.bot._recognizer = bad
        self.photo()
        self.assertIn('再拍一次', self.sent[-1][0]['text'])

    def test_no_medication_asks_retake(self):
        self.bot._recognizer = lambda path: {'medications': []}
        self.photo()
        self.assertIn('找不到藥名', self.sent[-1][0]['text'])
        self.bot._recognizer = lambda path: {'grouping_strategy': 'no_ocr_evidence', 'medications': []}
        self.photo()
        self.assertIn('看不到藥袋上的字', self.sent[-1][0]['text'])


if __name__ == '__main__':
    unittest.main()
