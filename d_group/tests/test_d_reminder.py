"""定點提醒（時間確認＋模擬）測試。不連網路。"""
import datetime as dt
import json
import pathlib
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import d_flex as f  # noqa: E402
import d_reminder as r  # noqa: E402
import d_review as d  # noqa: E402

SAMPLES = ROOT / 'samples'


def confirmed(name='case_a_multi_as_needed', n=2):
    review = d.load_review(json.loads((SAMPLES / f'{name}.json').read_text(encoding='utf-8')))
    for med in review['medications']:
        for field in d.missing_required(med):
            review = d.apply_edit(review, med['candidate_id'], field, '1 顆' if field == 'dose' else '每日一次')
    for med in review['medications']:
        review = d.confirm_medication(review, med['candidate_id'])
    return d.finalize(d.confirm_count(review, n))


class SuggestTest(unittest.TestCase):
    def test_times_per_day(self):
        self.assertEqual(r.times_per_day('每日三次'), 3)
        self.assertEqual(r.times_per_day('一天2次'), 2)
        self.assertEqual(r.times_per_day('睡前一次'), 1)
        self.assertIsNone(r.times_per_day('每 8 小時'))
        self.assertIsNone(r.times_per_day(None))

    def test_suggest(self):
        s = r.suggest_times
        self.assertEqual(s({'frequency': '每日三次', 'timing': '飯後'}), ['08:30', '12:30', '18:30'])
        self.assertEqual(s({'frequency': '每日三次', 'timing': '飯前'}), ['07:30', '11:30', '17:30'])
        self.assertEqual(s({'frequency': '睡前一次', 'timing': '睡前'}), ['21:30'])
        self.assertEqual(s({'frequency': '每日兩次', 'timing': None}), ['08:30', '18:30'])
        self.assertEqual(s({'frequency': '每日四次'}), ['08:30', '12:30', '18:30', '21:30'])
        self.assertEqual(s({'frequency': '每 8 小時'}), [])  # 看不出來就不猜
        self.assertEqual(s({'frequency': '每日三次', 'as_needed': True}), [])

    def test_duration(self):
        self.assertEqual(r.duration_days('7 天'), 7)
        self.assertEqual(r.duration_days('28日'), 28)
        self.assertIsNone(r.duration_days(None))


class PlanTest(unittest.TestCase):
    def test_plan_skips_prn_and_needs_confirmed_review(self):
        review = confirmed()
        plan = r.build_plan(review, today=dt.date(2026, 12, 4))
        names = [i['name'] for i in plan['items']]
        self.assertEqual(names, ['虛構測試藥 A'])
        self.assertEqual(plan['skipped_as_needed'], ['虛構測試藥 B'])
        self.assertFalse(plan['confirmed'])
        with self.assertRaises(d.ReviewError):
            r.build_plan(d.load_review(json.loads((SAMPLES / 'case_a_multi_as_needed.json').read_text(encoding='utf-8'))))

    def test_end_date_from_duration(self):
        plan = r.build_plan(confirmed(), today=dt.date(2026, 12, 4))
        item = plan['items'][0]
        if r.duration_days(confirmed()['medications'][0].get('duration')):
            self.assertIsNotNone(item['end_date'])

    def test_edit_times_and_confirm(self):
        review = confirmed()
        plan = r.build_plan(review)
        cid = plan['items'][0]['candidate_id']
        plan = r.set_time(plan, cid, len(plan['items'][0]['times']), '22:00')
        self.assertIn('22:00', plan['items'][0]['times'])
        plan = r.set_time(plan, cid, 0, '09:00')
        self.assertEqual(plan['items'][0]['times'], sorted(plan['items'][0]['times']))
        with self.assertRaises(r.ReminderError):
            r.set_time(plan, cid, 0, '25:00')
        self.assertFalse(review['can_schedule_reminders'])
        review2, plan2 = r.confirm_plan(review, plan)
        self.assertTrue(review2['can_schedule_reminders'])
        self.assertTrue(plan2['confirmed'])

    def test_cannot_confirm_without_times(self):
        review = confirmed()
        plan = r.build_plan(review)
        cid = plan['items'][0]['candidate_id']
        while plan['items'][0]['times']:
            plan = r.remove_time(plan, cid, 0)
        with self.assertRaises(r.ReminderError):
            r.confirm_plan(review, plan)

    def test_due_groups_merge_same_time(self):
        plan = {'items': [{'name': 'A', 'dose': '1 顆', 'timing': '飯後', 'times': ['08:30', '18:30']},
                          {'name': 'B', 'dose': None, 'timing': None, 'times': ['08:30']}]}
        groups = r.due_groups(plan)
        self.assertEqual([g[0] for g in groups], ['08:30', '18:30'])
        self.assertEqual(len(groups[0][1]), 2)
        text = r.reminder_text(*groups[0])
        self.assertIn('A，每次 1 顆（飯後）', text)
        self.assertIn('・B', text)


class StoreTest(unittest.TestCase):
    def test_save_load_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = r.ReminderStore(str(pathlib.Path(tmp) / 'x.db'))
            plan = {'items': [{'candidate_id': 'local-1', 'name': 'A', 'dose': '1 顆', 'timing': None,
                               'times': ['08:30'], 'start_date': '2026-12-04', 'end_date': None,
                               'review_issues': ['不該存']}], 'confirmed': True}
            store.save_plan('U1', plan)
            loaded = store.load_plan('U1')
            self.assertEqual(loaded['items'][0]['times'], ['08:30'])
            self.assertNotIn('review_issues', loaded['items'][0])
            self.assertIsNone(store.load_plan('U2'))
            store.log_taken('U1', '08:30')
            self.assertEqual(store.taken_count('U1'), 1)


class FlexTest(unittest.TestCase):
    def test_plan_message(self):
        plan = r.build_plan(confirmed())
        msg = f.reminder_plan_message(plan)
        self.assertEqual(msg['type'], 'flex')
        dump = json.dumps(msg, ensure_ascii=False)
        self.assertIn('datetimepicker', dump)
        self.assertIn('"mode": "time"', dump)
        self.assertIn('action=rok', dump)
        self.assertIn('需要時才吃', dump)

    def test_simulated(self):
        plan = {'items': [{'candidate_id': 'local-1', 'name': 'A', 'dose': '1 顆', 'timing': '飯後',
                           'times': ['08:30', '18:30']}]}
        msg = f.simulated_reminder_message(plan)
        self.assertEqual(len(msg['contents']['contents']), 2)
        self.assertIn('action=rtaken', json.dumps(msg))


if __name__ == '__main__':
    unittest.main()
