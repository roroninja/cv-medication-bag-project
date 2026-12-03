"""Offline contract tests; use fabricated images/text, no patient records."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from c_recognizer import _run, recognize, parse, _roi_for_numbered_table
from c_to_d_interface import create_local_review_payload


class IdentityConverter:
    @staticmethod
    def convert(text):
        return text


def item(text, x, y, width=180):
    return {'text':text, 'confidence':.99,
            'box':[[x,y],[x+width,y],[x+width,y+24],[x,y+24]]}


class FakeOCR:
    def __init__(self, sets):
        self.sets=iter(sets)
        self.calls=0
    def __call__(self, image):
        self.calls += 1
        results = next(self.sets)
        return SimpleNamespace(txts=[r['text'] for r in results],
            boxes=[r['box'] for r in results], scores=[r['confidence'] for r in results])


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=str(Path(self.temp.name)/'fake.png')
        Path(self.path).write_bytes(b'fake photo read by test double')
        self.image=np.zeros((1400,1000,3),dtype=np.uint8)
        self.qa=lambda img: {'quality_ok':True, 'corners':[[0,0],[999,0],[999,1399],[0,1399]]}
        self.rectify=lambda img, corners:(img,None,{})
        self.load=lambda path:self.image
    def run_mock(self, responses, qa=None):
        ocr=FakeOCR(responses)
        result=_run(self.path,load_image=self.load,check_quality=qa or self.qa,
            rectify=self.rectify,engine=ocr,converter=IdentityConverter())
        return result,ocr.calls
    def test_unstructured_pipeline(self):
        result,calls=self.run_mock([[item('姓名：虛構測試',15,35),
              item('學名含量Lorazepam',80,350),item('每次1錠',80,460),
              item('口服需要時睡前使用',80,540)]])
        self.assertEqual(calls,1)
        self.assertEqual(result['candidate_group_count'],1)
        self.assertFalse(result['can_send_to_llm'])
        self.assertFalse(result['can_schedule_reminders'])
        payload=create_local_review_payload(result)
        self.assertEqual(payload['medications'][0]['name'],'Lorazepam')
        self.assertNotIn('虛構測試',str(payload))
    def test_quality_rejection_no_ocr(self):
        result,calls=self.run_mock([],qa=lambda i:{'quality_ok':False,'retake_reason':'blur','corners':None})
        self.assertEqual(result['status'],'rejected')
        self.assertEqual(calls,0)
    def test_table_recovery_after_gap(self):
        # Six rows with row 5 missing from full-image OCR. The 2x crop OCR
        # returns the missing row in both variants; no real patient text used.
        full=[item('1 ALUDENE TABLETS',80,500),item('需要時使用',700,523),
              item('2 SUMINCON TABLETS',80,580),
              item('3 GOWELL TABLETS',80,660),
              item('4 CEPHALEXIN CAPSULES',80,740),
              item('6 SODICON-G TABLETS',80,900)]
        # ROI from full image: x0=45 y0=420. For row 5 at y=820 -> crop 2x y=800.
        # Actual location computed from returned ROI to keep test robust.
        roi=_roi_for_numbered_table(full,self.image.shape)
        self.assertIsNotNone(roi)
        x0,y0,_,_=roi
        recovered=[item('5 SUZYME TABLETS 90MG',int(2*(80-x0)),int(2*(820-y0)),width=500)]
        result,calls=self.run_mock([full,recovered,recovered])
        self.assertEqual(calls,3)
        self.assertEqual(result['detected_numbered_rows'],[1,2,3,4,5,6])
        self.assertEqual(result['missing_numbered_rows'],[])
        self.assertTrue(result['local_crop_recovery_attempted'])
        self.assertFalse(result['can_schedule_reminders'])
    def test_parse_for_d_skeleton(self):
        result = parse([item('學名含量Lorazepam', 20, 20)])
        self.assertEqual(result['candidate_group_count'], 1)
        self.assertFalse(result['data_transfer_allowed'])
        with self.assertRaises(ValueError):
            parse([{'text': 'no box'}])

    def test_invalid_path(self):
        with self.assertRaises(FileNotFoundError):
            _run(self.path+'-missing',load_image=self.load,check_quality=self.qa,
                rectify=self.rectify,engine=FakeOCR([]),converter=IdentityConverter())


if __name__ == '__main__':
    unittest.main()
