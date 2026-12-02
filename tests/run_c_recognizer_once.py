r"""Use real local A+B+RapidOCR once; print NO medical text / patient PII.

Run from project root:
  .\.venv_rapid\Scripts\python.exe tests\run_c_recognizer_once.py --image tests\test_images\015.jpg
"""
from __future__ import annotations
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from c_recognizer import recognize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    args = parser.parse_args()
    try:
        result = recognize(args.image)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        # Do not print an exception that might include the patient file path.
        print('status=error')
        print('error_type=' + type(exc).__name__)
        sys.exit(1)
    print('status=' + str(result.get('status')))
    print('quality_ok=' + str(result.get('quality_ok')))
    print('retake_reason=' + str(result.get('retake_reason')))
    print('grouping_strategy=' + str(result.get('grouping_strategy')))
    print('candidate_group_count=' + str(result.get('candidate_group_count')))
    print('detected_numbered_rows=' + str(result.get('detected_numbered_rows')))
    print('missing_numbered_rows=' + str(result.get('missing_numbered_rows')))
    print('local_crop_recovery_attempted=' + str(result.get('local_crop_recovery_attempted')))
    print('ocr_item_count=' + str(result.get('ocr_item_count')))
    print('ocr_seconds=' + str(result.get('ocr_seconds')))
    print('processing_seconds=' + str(result.get('processing_seconds')))
    print('privacy_review=' + str(result.get('privacy_review')))
    print('data_transfer_allowed=' + str(result.get('data_transfer_allowed')))
    print('can_send_to_llm=' + str(result.get('can_send_to_llm')))
    print('can_schedule_reminders=' + str(result.get('can_schedule_reminders')))
    print('Note: count/row results are candidates and not a verified prescription.')


if __name__ == '__main__':
    main()
