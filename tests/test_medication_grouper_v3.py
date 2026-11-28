"""Synthetic privacy-safe checks; no patient text or real OCR photos."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from medication_grouper import group_medications_from_full_ocr
from c_to_d_interface import create_local_review_payload


def src(text, x1, y1, x2=None, y2=None, confidence=.97):
    x2 = x2 if x2 is not None else x1 + 100
    y2 = y2 if y2 is not None else y1 + 18
    return {'text': text, 'confidence': confidence,
            'box': [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]}


class CoordinateGroupingTest(unittest.TestCase):
    def setUp(self):
        # Crop 100,600 with scale 2. The recovered fifth row at crop y=500
        # corresponds to original y=850, between row 4 and 6.
        self.raw = [
            src('醫院名稱', 10, 20),
            src('1 ALUDENE TABLETS', 85, 640),
            src('需要時使用', 700, 658),
            src('2 SUMINCON TABLETS', 85, 690),
            src('口服(ORAL)1.00', 700, 691),
            src('3 GOWELL TABLETS', 85, 740),
            src('3', 1350, 740, 1375, 758),
            src('9.0', 1440, 740, 1510, 758),
            src('4 CEPHALEXIN CAPSULES', 85, 790),
            src('5', 1350, 852, 1375, 869),
            src('1.00', 1000, 852, 1070, 869),
            src('6 SODICON-G TABLETS', 85, 910),
            src('6', 1350, 911, 1375, 929),
            src('9.0', 1440, 911, 1510, 929),
            src('某個患者姓名', 150, 100),
        ]
        # original = crop origin + OCR /2
        self.crop = [71, 624, 931, 1091]
        self.upscaled = [
            src('5 SUZYME TABLETS 90MG "YU SHE ??? (ORAL)', 70, 456, 990, 500),
            src('1.00', 987, 456, 1080, 502),
            src('3', 1340, 457, 1380, 501),
            src('9.0', 1460, 456, 1525, 500),
        ]
        self.contrast = [src('5 SUZYME TABLETS 90MG', 70, 457, 980, 499)]

    def test_recovery_and_no_dosage_guess(self):
        data = group_medications_from_full_ocr(
            self.raw, recovered_variants={'upscaled': self.upscaled,
                                          'contrast': self.contrast},
            crop_rect_original_xyxy=self.crop,
        )
        self.assertEqual(data['detected_numbered_rows'], [1, 2, 3, 4, 5, 6])
        self.assertEqual(data['missing_numbered_rows'], [])
        self.assertEqual(data['candidate_group_count'], 6)
        fifth = next(g for g in data['medications'] if g['row_number'] == 5)
        self.assertTrue(fifth['recovered_from_crop'])
        self.assertIn('SUZYME TABLETS 90MG', fifth['medication_name']['value'])
        self.assertEqual(fifth['recovery_variant_agreement'], 2)
        self.assertIsNone(fifth['dose']['value'])
        self.assertIsNone(fifth['frequency']['value'])
        self.assertTrue(any(x['value'] == '1.00' for x in fifth['unresolved_numeric_columns']))
        self.assertTrue(any(x['value'] == '3' for x in fifth['unresolved_numeric_columns']))
        self.assertTrue(data['medications'][0]['as_needed'])
        self.assertFalse(data['can_send_to_llm'])
        self.assertFalse(data['can_schedule_reminders'])
        self.assertNotIn('患者', str(data))

    def test_no_recovery_keeps_gap(self):
        data = group_medications_from_full_ocr(self.raw)
        self.assertEqual(data['detected_numbered_rows'], [1, 2, 3, 4, 6])
        self.assertEqual(data['missing_numbered_rows'], [5])
        self.assertFalse(data['can_send_to_llm'])

    def test_bad_crop_fails_closed(self):
        with self.assertRaises(ValueError):
            group_medications_from_full_ocr(self.raw,
                recovered_variants={'upscaled': self.upscaled},
                crop_rect_original_xyxy=None)

    def test_unnumbered_bag_no_guess(self):
        data = group_medications_from_full_ocr([src('藥品名稱 ABC', 20, 80)])
        self.assertEqual(data['candidate_group_count'], 1)
        self.assertEqual(data['grouping_strategy'], 'unstructured_review_cluster')
        self.assertEqual(data['medications'][0]['medication_name']['value'], 'ABC')
        self.assertFalse(data['can_schedule_reminders'])


    def test_spurious_60_tablets_no_fictitious_missing_rows(self):
        data = group_medications_from_full_ocr([
            src('60 TABLETS', 90, 100),
            src('學名含量Lorazepam', 90, 160),
            src('每次1錠', 90, 260),
        ])
        self.assertEqual(data['grouping_strategy'], 'unstructured_review_cluster')
        self.assertEqual(data['detected_numbered_rows'], [])
        self.assertEqual(data['missing_numbered_rows'], [])
        self.assertEqual(data['candidate_group_count'], 1)
        self.assertEqual(data['medications'][0]['medication_name']['value'], 'Lorazepam')

    def test_gap_1_and_5_is_not_a_reliable_table(self):
        data = group_medications_from_full_ocr([
            src('1 DRUGA TABLETS', 90, 100),
            src('5 DRUGB TABLETS', 91, 150),
        ])
        self.assertEqual(data['grouping_strategy'], 'unstructured_review_cluster')
        self.assertEqual(data['missing_numbered_rows'], [])

    def test_unnumbered_does_not_copy_patient_name(self):
        data = group_medications_from_full_ocr([
            src('姓名：虛構測試者', 80, 15),
            src('學名含量Lorazepam', 80, 120),
            src('商品名', 80, 150),
            src('Ativan【0.5mg金鋁箔】', 120, 185),
            src('每次1錠', 80, 260),
        ])
        payload = create_local_review_payload(data)
        self.assertEqual(payload['status'], 'needs_confirmation')
        self.assertFalse(payload['data_transfer_allowed'])
        self.assertFalse(payload['can_schedule_reminders'])
        self.assertEqual(payload['medications'][0]['name'], 'Lorazepam')
        self.assertNotIn('虛構測試者', str(payload))

    def test_preview_blocks_sensitive_field_and_prn(self):
        group = {'medication_name': {'value': '姓名：虛構測試者'},
                 'route': {'value': '口服'},
                 'dose': {'value': None},
                 'as_needed': True, 'issues': [], 'grouping_mode': 'unstructured_review_cluster_v3'}
        payload = create_local_review_payload({'medications': [group]})
        self.assertIsNone(payload['medications'][0]['name'])
        self.assertTrue(payload['medications'][0]['as_needed'])
        self.assertFalse(payload['data_transfer_allowed'])

    def test_no_ocr_coverage(self):
        result = group_medications_from_full_ocr([])
        self.assertEqual(result['candidate_group_count'], 0)
        self.assertEqual(result['grouping_strategy'], 'no_ocr_evidence')


if __name__ == '__main__':
    unittest.main()
