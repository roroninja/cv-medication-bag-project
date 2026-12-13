r"""C grouping on label-style (unnumbered) bag layouts, with synthetic OCR boxes.

All drug names, numbers and layouts below are made up; no real patient data.
Each case mirrors a layout pattern seen on real bags:
  * label split by OCR into two boxes ("藥" + "名：...")
  * label alone, value on the same row / in a table cell below
  * English label ("Drug Name:") and field titles that are not names
  * 每日3餐後 / 1天2次 / English frequency fallback / 7日份 / 發藥量
  * conditional use ("發燒時...使用") is PRN, a warning ("疼痛時，務必...") is not

Run from project root:
  .\.venv_rapid\Scripts\python.exe tests\test_c_label_layouts.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from medication_grouper import group_medications_from_full_ocr  # noqa: E402


def box(x: float, y: float, w: float, h: float = 30) -> list[list[float]]:
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def ocr(*rows: tuple[float, float, str]) -> list[dict]:
    """rows: (x, y, text); box width follows text length."""
    return [{'text': t, 'confidence': .99, 'box': box(x, y, 18 * len(t))} for x, y, t in rows]


def single(items: list[dict]) -> dict:
    result = group_medications_from_full_ocr(items)
    assert result['candidate_group_count'] == 1, result
    return result['medications'][0]


def val(group: dict, field: str):
    return group[field]['value']


def names(group: dict) -> list[str]:
    return [val(group, 'medication_name')] + [a['value'] for a in group['additional_name_candidates']]


class LabelLayoutTests(unittest.TestCase):
    def test_split_label_and_english_label(self):
        g = single(ocr(
            (80, 300, '姓名：測試者'),
            (80, 360, '藥'),
            (170, 360, '名：示範藥 長效膜衣錠 100毫克（示範成分）'),
            (80, 410, 'Drug Name: DEMOTAB XR * tab 100 mg (Demoxin)'),
            (80, 460, '用法用量：口服'),
            (240, 505, '每日3餐後'), (740, 505, '每次1粒'),
            (80, 550, 'Three times a day after meals'),
            (750, 720, '發藥量：84粒'), (80, 735, '處方天數：28天'),
        ))
        self.assertEqual(val(g, 'medication_name'), '示範藥 長效膜衣錠 100毫克（示範成分）')
        self.assertIn('DEMOTAB XR * tab 100 mg (Demoxin)', names(g))
        self.assertEqual(val(g, 'frequency'), '每日3餐後')          # Chinese wins over English
        self.assertEqual(val(g, 'dose'), '每次1粒')
        self.assertEqual(val(g, 'route'), '口服')
        self.assertIn('28天', val(g, 'duration'))
        self.assertIn('84粒', val(g, 'total_quantity'))
        self.assertNotEqual(g['as_needed'], True)

    def test_label_alone_value_on_same_row_and_field_title_not_a_name(self):
        g = single(ocr(
            (230, 314, 'Demovent Inhaler 2. 5mcg/puff, 總量 1盒'),
            (70, 324, '藥名'),
            (75, 371, 'Medication'),
            (240, 399, '示範舒噴吸入劑'),
            (240, 539, '【吸入】，每晚睡前使用，每次2噴，共28天'),
        ))
        self.assertEqual(val(g, 'medication_name'), 'Demovent Inhaler 2.5mcg')
        self.assertNotIn('Medication', names(g))
        self.assertIn('示範舒噴吸入劑', names(g))
        self.assertEqual(val(g, 'dose'), '每次2噴')
        self.assertEqual(val(g, 'frequency'), '每晚')
        self.assertEqual(val(g, 'route'), '吸入')

    def test_table_header_label_value_in_cell_below(self):
        g = single(ocr(
            (150, 486, '藥品名Medication'),
            (900, 489, '總量'), (1000, 489, '單位'), (1120, 487, '天數'),
            (900, 513, 'Quantity'), (1000, 514, 'Unit'), (1120, 515, 'Days'),
            (180, 534, '3'),
            (200, 556, 'Demomycin F.C. Tab 500mg'),
            (160, 592, '用量用法：每12小時使用一次，每次1粒，口服用藥'),
        ))
        self.assertEqual(val(g, 'medication_name'), 'Demomycin F.C. Tab 500mg')
        for header in ('總量', '單位', 'Quantity'):
            self.assertNotIn(header, names(g))
        self.assertEqual(val(g, 'frequency'), '每12小時')

    def test_label_value_cut_before_brand_and_claim_code(self):
        g = single(ocr(
            (176, 541, '藥品名稱/廠牌:DEMOSTAT2mg示範之錠（28T/盒）-申報#/DEMOSTATIN 廠牌：'),
            (180, 613, '用法/一次用量：口服，一天一次'),
            (177, 641, 'Administration/Dosage每次：1粒'),
            (180, 940, '其他用藥指示：出現不明原因之肌肉疼痛時，務必立即告知醫師'),
        ))
        self.assertEqual(val(g, 'medication_name'), 'DEMOSTAT2mg示範之錠（28T/盒）')
        self.assertEqual(val(g, 'frequency'), '一天一次')
        self.assertEqual(val(g, 'dose'), '每次：1粒')
        self.assertNotEqual(g['as_needed'], True)                 # a warning, not PRN

    def test_conditional_use_is_prn_and_codes_are_not_names(self):
        g = single(ocr(
            (465, 427, '<AB123>'), (664, 417, '<CODEX>'),
            (66, 440, '藥名與含量(Medication and content)'),
            (66, 455, '【25mg/tab】Demofenac TAB.'),
            (45, 717, '發燒時(>38)度使用1粒'),
        ))
        self.assertEqual(val(g, 'medication_name'), '【25mg/tab】Demofenac TAB.')
        self.assertTrue(all('<' not in n for n in names(g)))
        self.assertTrue(g['as_needed'])

    def test_split_dose_fragments_and_digit_frequency(self):
        g = single(ocr(
            (73, 428, '藥名：'), (162, 435, '# DEMOL 500mg tab(Demo Brand)'),
            (261, 341, '一天四次，每三餐飯後及睡前使用'),
            (230, 375, '每次'), (385, 376, '1粒'),
            (110, 611, '用法用量：內服藥，1天2次，早晚使用，口服'),
            (771, 526, '每次1錠，7日份'),
        ))
        self.assertEqual(val(g, 'medication_name'), 'DEMOL 500mg tab(Demo Brand)')
        self.assertIsNotNone(val(g, 'dose'))
        self.assertEqual(val(g, 'duration'), '7日份')

    def test_quantity_strings_are_not_names(self):
        g = single(ocr(
            (137, 418, '學名含量Demopam'),
            (263, 612, '共28錠'), (286, 790, '每次1錠'),
        ))
        self.assertEqual(names(g), ['Demopam'])

    def test_brand_label_value_cut_at_product_code_and_company(self):
        g = single(ocr(
            (297, 678, 'DEMOLET (1234567)新加坡商示範醫藥'),
            (97, 697, '藥品名稱/廠牌：'),
            (299, 788, '成份名:DEMOVOLOL'),
        ))
        self.assertEqual(val(g, 'medication_name'), 'DEMOLET')
        self.assertIn('DEMOVOLOL', names(g))

    def test_company_marker_never_erases_whole_name(self):
        g = single(ocr((80, 300, '藥名：示範錠5毫克美商示範藥廠')))
        self.assertEqual(val(g, 'medication_name'), '示範錠5毫克')

    def test_label_with_cheng_suffix(self):
        g = single(ocr((134, 710, '中文名稱：示範康錠50毫克')))
        self.assertEqual(val(g, 'medication_name'), '示範康錠50毫克')

    def test_bracketed_label_and_time_of_day_frequency(self):
        g = single(ocr(
            (854, 433, '【天數】28天'),
            (60, 527, '【 藥 名 】Demotin 2mg tab'),
            (218, 579, '示範降錠'),
            (61, 791, '【用法用量】口服'),
            (216, 832, '早、晚使用'),
            (212, 874, '每次1粒'),
        ))
        self.assertEqual(val(g, 'medication_name'), 'Demotin 2mg tab')
        self.assertIn('示範降錠', names(g))
        self.assertEqual(val(g, 'frequency'), '早、晚使用')
        self.assertEqual(val(g, 'duration'), '28天')
        self.assertEqual(val(g, 'dose'), '每次1粒')

    def test_ocr_junk_digit_before_latin_name(self):
        # low-resolution photo: "】" of an unreadable label OCR'd as "1"
        g = single(ocr((60, 527, '[2W】'), (186, 523, '1Demotin 2mg tab'),
                       (217, 621, 'Demozosin 2mg')))
        self.assertEqual(val(g, 'medication_name'), 'Demotin 2mg')
        self.assertIn('Demozosin 2mg', names(g))

    def test_explicit_frequency_wins_over_time_of_day_list(self):
        g = single(ocr((109, 611, '用法用量：早晚使用，口服'), (109, 650, '1天2次'),
                       (109, 700, '藥名：Demotab 5mg')))
        self.assertEqual(val(g, 'frequency'), '1天2次')
        self.assertNotIn('frequency 有多筆不同候選，需核對', g['issues'])

    def test_three_times_time_of_day_list(self):
        g = single(ocr((109, 700, '藥名：Demotab 5mg'), (109, 750, '早、午、晚飯後使用')))
        self.assertIsNone(val(g, 'frequency'))          # "飯後使用" is timing wording, no count
        g = single(ocr((109, 700, '藥名：Demotab 5mg'), (109, 750, '早、午、晚各使用一次')))
        self.assertIsNotNone(val(g, 'frequency'))

    def test_payload_dose_without_prefix_for_d_template(self):
        # D writes "每次{dose}" itself; C must not send "每次1粒" (-> "每次每次1粒")
        from c_to_d_interface import create_local_review_payload
        result = group_medications_from_full_ocr(ocr(
            (80, 300, '藥名：Demotab 5mg'), (80, 350, '每次服用 0.5 顆'), (80, 400, '每日1次')))
        med = create_local_review_payload(result)['medications'][0]
        self.assertEqual(med['dose'], '0.5 顆')
        self.assertEqual(med['frequency'], '每日1次')                 # frequency untouched
        self.assertEqual(set(med), {'candidate_id', 'row_number', 'grouping_mode', 'name', 'route',
                                    'dose', 'frequency', 'timing', 'duration', 'total_quantity',
                                    'as_needed', 'needs_confirmation', 'confirmed', 'review_issues'})

    def test_personal_fields_never_become_names(self):
        g = single(ocr(
            (80, 300, '姓名：示範者'), (80, 340, '醫師：示範醫師'),
            (80, 380, '藥名：'), (80, 420, '病歷號：0000000'),
        ))
        self.assertIsNone(val(g, 'medication_name'))


if __name__ == '__main__':
    unittest.main()
