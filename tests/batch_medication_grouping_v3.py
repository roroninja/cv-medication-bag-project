"""v3 batch grouping and local C -> D UI preview. No cloud calls.

From project root:
 .\\.venv_rapid\\Scripts\\python.exe tests\\batch_medication_grouping_v3.py --all
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from medication_grouper import group_medications_from_full_ocr
from c_to_d_interface import create_local_review_payload

OCR_DIR = ROOT / 'tests' / 'test_images' / 'ocr_results'
ORIGINAL_DIR = OCR_DIR / 'abc' / 'original'
RECOVERY_DIR = OCR_DIR / 'recovery_local'
OUTPUT_DIR = OCR_DIR / 'medication_groups_v3'
PREVIEW_DIR = OUTPUT_DIR / 'c_to_d_preview'


def read_json(path: Path) -> dict:
    data = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data, dict):
        raise ValueError(f'JSON 頂層必須是 object: {path.name}')
    return data


def process(image: str) -> dict:
    source = ORIGINAL_DIR / f'rapidocr_{image}.json'
    if not source.is_file():
        raise FileNotFoundError(f'找不到 OCR：{source}')
    raw = read_json(source)
    if not isinstance(raw.get('results'), list):
        raise ValueError(f'原始 OCR 缺少 results：{source.name}')
    summary_path = RECOVERY_DIR / image / 'recovery_summary.json'
    variants: dict[str, list] = {}
    crop = None
    if summary_path.is_file():
        summary = read_json(summary_path)
        if summary.get('image_id') != image:
            raise ValueError('局部 OCR 的 image_id 不一致')
        crop = summary.get('crop_rect_original_xyxy')
        for variant in ('upscaled', 'contrast'):
            path = summary_path.parent / f'reocr_{variant}.json'
            if path.is_file():
                data = read_json(path)
                if not isinstance(data.get('ocr_lines'), list):
                    raise ValueError(f'局部 OCR 沒有 ocr_lines：{path.name}')
                variants[variant] = data['ocr_lines']
    result = group_medications_from_full_ocr(raw['results'], variants, crop)
    result['image_id'] = image
    result['recovery_variants_used'] = sorted(variants)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f'{image}.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    preview = create_local_review_payload(result)
    (PREVIEW_DIR / f'{image}.json').write_text(
        json.dumps(preview, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description='v3 本機藥品候選分組與 C→D 資料預覽')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--image', default='015.jpg', help='指定單張圖片（預設 015.jpg）')
    mode.add_argument('--all', action='store_true', help='處理所有已存的 RapidOCR JSON')
    args = parser.parse_args()
    if args.all:
        images = sorted(p.name[len('rapidocr_'):-len('.json')]
                        for p in ORIGINAL_DIR.glob('rapidocr_*.json'))
        if not images:
            parser.error(f'找不到任何 OCR JSON：{ORIGINAL_DIR}')
    else:
        if Path(args.image).name != args.image or '/' in args.image or '\\' in args.image:
            parser.error('請只填圖片檔名，例如 015.jpg')
        images = [args.image]
    rows = []
    for name in images:
        try:
            result = process(name)
            recovered = [g['row_number'] for g in result['medications'] if g['recovered_from_crop']]
            issues = sum(len(g['issues']) for g in result['medications'])
            strategy = result.get('grouping_strategy', 'unknown')
            print(f'{name}｜模式={strategy}｜候選群組={result["candidate_group_count"]}｜'
                  f'有效列號={result["detected_numbered_rows"]}｜補回={recovered}｜需確認={issues}')
            rows.append({'image_id': name, 'status': result['status'], 'strategy': strategy,
                         'candidate_groups': result['candidate_group_count'],
                         'detected_rows': ','.join(map(str, result['detected_numbered_rows'])),
                         'missing_rows': ','.join(map(str, result['missing_numbered_rows'])),
                         'recovered_rows': ','.join(map(str, recovered)),
                         'review_issues': issues, 'error': ''})
        except (OSError, ValueError, TypeError) as exc:
            print(f'[ERROR] {name}: {exc}')
            rows.append({'image_id': name, 'status': 'error', 'strategy': '',
                         'candidate_groups': 0, 'detected_rows': '', 'missing_rows': '',
                         'recovered_rows': '', 'review_issues': '', 'error': str(exc)[:120]})
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUTPUT_DIR / 'medication_grouping_summary_v3.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'\n輸出：{OUTPUT_DIR}')
    print('D 組預覽：c_to_d_preview/；只供本機畫面開發，未通過隱私及用藥確認，禁止傳 LINE/LLM 或自動排程。')


if __name__ == '__main__':
    main()
