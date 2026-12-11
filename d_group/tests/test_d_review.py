"""D 組核心邏輯測試。執行：在 d_group 資料夾內 `python -m unittest discover -s tests`"""
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import d_review as d  # noqa: E402
from c_to_d_interface import create_local_review_payload  # noqa: E402

SAMPLES = ROOT / 'samples'


def sample(name):
    return d.load_review(json.loads((SAMPLES / f'{name}.json').read_text(encoding='utf-8')))


def confirm_all(review):
    for m in list(review['medications']):
        review = d.confirm_medication(review, m['candidate_id'])
    return review


class LoadTest(unittest.TestCase):
    def test_original_sample_loads(self):
        r = sample('sample_c_to_d_review')
        self.assertEqual(len(r['medications']), 1)

    def test_wrong_schema_rejected(self):
        with self.assertRaises(d.ReviewError):
            d.load_review({'schema_version': 'v0', 'medications': []})

    def test_duplicate_id_rejected(self):
        raw = json.loads((SAMPLES / 'case_a_multi_as_needed.json').read_text(encoding='utf-8'))
        raw['medications'][1]['candidate_id'] = 'local-1'
        with self.assertRaises(d.ReviewError):
            d.load_review(raw)

    def test_incoming_confirmation_is_not_trusted(self):
        raw = json.loads((SAMPLES / 'sample_c_to_d_review.json').read_text(encoding='utf-8'))
        raw['d_review_status'] = 'confirmed'
        raw['medications'][0]['confirmed'] = True
        r = d.load_review(raw)
        self.assertEqual(r['d_review_status'], 'pending')
        self.assertEqual(r['status'], raw['status'])  # C 組的 status 原樣保留
        self.assertFalse(r['medications'][0]['confirmed'])

    def test_works_with_c_group_function(self):
        grouping = {'medications': [
            {'row_number': 1, 'grouping_mode': 'numbered_coordinates_v2',
             'medication_name': {'value': '虛構測試藥 C'}, 'dose': {'value': '1 顆'},
             'frequency': {'value': '每日兩次'}, 'timing': {'value': '飯後'}},
            {'row_number': 2, 'grouping_mode': 'unstructured_v3',
             'medication_name': {'value': '姓名 王小明'}, 'as_needed': True},
        ]}
        r = d.load_review(create_local_review_payload(grouping))
        cards = d.build_cards(r)
        self.assertEqual(cards[0]['title'], '虛構測試藥 C')
        self.assertEqual(cards[1]['title'], d.MISSING_TEXT)  # 個資被 C 組清掉
        self.assertTrue(cards[1]['as_needed'])


class CardTest(unittest.TestCase):
    def test_missing_fields_show_placeholder(self):
        card = d.build_cards(sample('sample_c_to_d_review'))[0]
        dose = next(row for row in card['rows'] if row['field'] == 'dose')
        self.assertEqual(dose['value'], d.MISSING_TEXT)
        self.assertFalse(card['can_confirm'])
        self.assertIn('每次劑量尚未確認，請使用者核對', card['issues'])

    def test_icons_and_sentence(self):
        cards = d.build_cards(sample('case_a_multi_as_needed'))
        self.assertIn('after_meal', cards[0]['icons'])
        self.assertEqual(cards[0]['sentence'], '虛構測試藥 A每日三次，飯後吃，每次1 顆，要吃7 天。')
        self.assertIn('as_needed', cards[1]['icons'])
        self.assertTrue(cards[1]['can_confirm'])  # 需要時服用不要求 frequency

    def test_as_needed_blank_fields_not_red(self):
        card = d.build_cards(sample('case_a_multi_as_needed'))[1]
        rows = {r['field']: r for r in card['rows']}
        self.assertEqual(rows['frequency']['value'], '需要時才吃')
        self.assertFalse(rows['frequency']['missing'])
        self.assertFalse(rows['duration']['missing'])

    def test_missing_name(self):
        card = d.build_cards(sample('case_b_missing_name'))[0]
        self.assertTrue(card['title_missing'])
        self.assertIn('half_pill', card['icons'])
        self.assertIn('bedtime', card['icons'])

    def test_empty_means_retake(self):
        r = sample('case_c_no_medication')
        self.assertTrue(d.needs_retake(r))
        self.assertEqual(d.build_cards(r), [])

    def test_injection_sentence_does_not_say_eat(self):
        med = {'name': '測試胰島素', 'route': '注射', 'timing': '晚上', 'dose': None, 'frequency': None}
        sentence = d.template_sentence(med)
        self.assertNotIn('吃', sentence)
        self.assertIn('晚上打', sentence)
        self.assertIn('每次打多少', sentence)
        self.assertIn('吃', d.template_sentence({'name': '測試藥', 'route': '口服'}))

    def test_retake_reason_order(self):
        r = sample('sample_c_to_d_review')
        self.assertIsNone(d.retake_reason(r))
        self.assertFalse(d.needs_retake(r))
        r['c_summary'] = {'status': 'rejected', 'retake_reason': 'glare'}
        self.assertEqual(d.retake_reason(r), 'glare')
        r['c_summary'] = {'status': 'rejected'}
        self.assertEqual(d.retake_reason(r), 'no_bag')
        r['c_summary'] = {'status': 'needs_user_confirmation', 'completeness': {'ok': False}}
        self.assertEqual(d.retake_reason(r), 'incomplete')
        r['c_summary'] = {'status': 'needs_user_confirmation', 'completeness': {'ok': None}}
        self.assertIsNone(d.retake_reason(r))  # 沒做檢查不等於不完整
        r['c_summary'] = {'missing_numbered_rows': [2]}
        self.assertEqual(d.retake_reason(r), 'incomplete')
        empty = sample('case_c_no_medication')
        self.assertEqual(d.retake_reason(empty), 'no_medication')
        empty['c_summary'] = {'grouping_strategy': 'no_ocr_evidence'}
        self.assertEqual(d.retake_reason(empty), 'no_text')


class FlowTest(unittest.TestCase):
    def test_full_flow(self):
        r = sample('sample_c_to_d_review')
        with self.assertRaises(d.ReviewError):
            d.confirm_medication(r, 'local-1')
        r = d.apply_edit(r, 'local-1', 'dose', ' 1 顆 ')
        self.assertEqual(r['medications'][0]['dose'], '1 顆')
        r = confirm_all(r)
        with self.assertRaises(d.ReviewError):
            d.confirm_count(r, 2)
        r = d.confirm_count(r, 1)
        r = d.finalize(r)
        self.assertTrue(d.ready_for_reminders(r))
        self.assertFalse(r['can_schedule_reminders'])  # D 組不打開此開關

    def test_edit_after_confirm_resets(self):
        r = confirm_all(sample('case_a_multi_as_needed'))
        r = d.finalize(d.confirm_count(r, 2))
        r = d.apply_edit(r, 'local-1', 'timing', '飯前')
        self.assertEqual(r['d_review_status'], 'pending')
        self.assertFalse(r['medication_count_confirmed'])
        self.assertFalse(r['medications'][0]['confirmed'])
        self.assertFalse(d.ready_for_reminders(r))

    def test_remove_and_reminder_candidates(self):
        r = confirm_all(sample('case_a_multi_as_needed'))
        r = d.finalize(d.confirm_count(r, 2))
        names = [m['name'] for m in d.reminder_candidates(r)]
        self.assertEqual(names, ['虛構測試藥 A'])  # 需要時服用不排固定提醒
        r2 = d.remove_medication(r, 'local-2')
        self.assertFalse(r2['medication_count_confirmed'])
        self.assertEqual(len(r2['medications']), 1)

    def test_cannot_edit_unknown_field(self):
        with self.assertRaises(d.ReviewError):
            d.apply_edit(sample('sample_c_to_d_review'), 'local-1', 'confirmed', True)

    def test_inputs_not_mutated(self):
        r = sample('sample_c_to_d_review')
        d.apply_edit(r, 'local-1', 'dose', '1 顆')
        self.assertIsNone(r['medications'][0]['dose'])

    def test_cancel(self):
        raw = sample('case_c_no_medication')
        r = d.cancel(raw)
        self.assertEqual(r['d_review_status'], 'cancelled')
        self.assertEqual(r['status'], raw['status'])  # 不覆蓋 C 組的 status
        self.assertIs(d.reject, d.cancel)


class PrivacyCheckTest(unittest.TestCase):
    @staticmethod
    def checker(bad=None):
        return lambda texts: (any(bad and bad in t for t in texts), 'candidate_only')

    def test_passed_failed_required(self):
        r = sample('case_a_multi_as_needed')
        ok = d.apply_privacy_check(r, self.checker())
        self.assertEqual(ok['privacy_review'], 'passed')
        self.assertEqual(ok['privacy_filter_status'], 'candidate_only')
        self.assertEqual(d.apply_privacy_check(r, self.checker('虛構'))['privacy_review'], 'failed')
        self.assertEqual(d.apply_privacy_check(r, None)['privacy_review'], 'required')

    def test_checker_error_is_failed(self):
        def boom(texts):
            raise RuntimeError('x')
        self.assertEqual(d.apply_privacy_check(sample('case_a_multi_as_needed'), boom)['privacy_review'], 'failed')

    def test_transfer_needs_both_consent_and_check(self):
        r = sample('case_a_multi_as_needed')
        with self.assertRaises(d.ReviewError):
            d.allow_transfer_after_consent(d.record_consent(r, True))  # 檢查未跑
        with self.assertRaises(d.ReviewError):
            d.allow_transfer_after_consent(d.apply_privacy_check(r, self.checker()))  # 未同意
        r = d.allow_transfer_after_consent(d.record_consent(d.apply_privacy_check(r, self.checker()), True))
        self.assertTrue(d.transmission_allowed(r, 'line'))
        self.assertFalse(d.transmission_allowed(r, 'llm'))  # can_send_to_llm 維持 false
        self.assertFalse(r['can_schedule_reminders'])


class GateTest(unittest.TestCase):
    def test_default_blocks_everything(self):
        r = sample('case_a_multi_as_needed')
        self.assertFalse(d.transmission_allowed(r, 'line'))
        self.assertFalse(d.transmission_allowed(r, 'llm'))
        with self.assertRaises(d.ReviewError):
            d.llm_fields(r)

    def test_needs_privacy_consent_and_flag(self):
        r = sample('case_a_multi_as_needed')
        r['privacy_review'] = 'passed'
        r['can_send_to_llm'] = True
        self.assertFalse(d.transmission_allowed(r, 'llm'))  # 尚未同意
        r = d.record_consent(r, True)
        self.assertTrue(d.transmission_allowed(r, 'llm'))
        self.assertFalse(d.transmission_allowed(r, 'line'))  # data_transfer_allowed 仍為 false
        fields = d.llm_fields(r)
        self.assertNotIn('review_issues', fields[0])
        self.assertNotIn('grouping_mode', fields[0])


class LlmSentenceTest(unittest.TestCase):
    med = {'name': '虛構測試藥 A', 'dose': '1 顆', 'frequency': '每日三次', 'timing': '飯後',
           'duration': '7 天', 'as_needed': None}

    def test_good_sentence_kept(self):
        s = '虛構測試藥 A 一天吃三次，吃完飯再吃，每次 1 顆，連續吃 7 天。'
        self.assertEqual(d.check_llm_sentence(self.med, s), s)

    def test_changed_number_falls_back(self):
        s = '虛構測試藥 A 一天吃三次，吃完飯再吃，每次 2 顆，連續吃 7 天。'
        self.assertEqual(d.check_llm_sentence(self.med, s), d.template_sentence(self.med))

    def test_missing_timing_falls_back(self):
        s = '虛構測試藥 A 一天吃三次，每次 1 顆，連續吃 7 天。'
        self.assertEqual(d.check_llm_sentence(self.med, s), d.template_sentence(self.med))

    def test_null_field_requires_check_prompt(self):
        med = dict(self.med, dose=None, duration=None)
        self.assertEqual(d.check_llm_sentence(med, '虛構測試藥 A 一天三次，飯後吃。'), d.template_sentence(med))
        s = '虛構測試藥 A 一天三次，飯後吃，每次吃多少請再看一下藥袋。'
        self.assertEqual(d.check_llm_sentence(med, s), s)

    def test_bad_types(self):
        self.assertEqual(d.check_llm_sentence(self.med, None), d.template_sentence(self.med))


if __name__ == '__main__':
    unittest.main()
