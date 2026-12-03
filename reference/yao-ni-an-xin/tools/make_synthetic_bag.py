"""產生「模擬藥袋」連拍照片＋正確答案，用來在拿到真實藥袋前測試整個流程。

每個樣本會產生：斜拍、不同位置反光的 3 張連拍 + groundtruth.json
（真實實驗請改用組員拍攝的藥袋，並以同樣格式寫 groundtruth.json）

用法：python tools/make_synthetic_bag.py --out data/samples --n 4
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/mingliu.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
]

CASES = [
    {"name": "脈優錠 5毫克", "en": "NORVASC 5MG", "usage": "口服 一天1次 每次1顆 飯後", "days": 28, "total": 28,
     "use": "降血壓", "gt": {"times_per_day": 1, "dose_amount": 1, "meal_relation": "after", "days": 28}},
    {"name": "庫魯化膜衣錠 500毫克", "en": "GLUCOPHAGE 500MG", "usage": "口服 一天3次 每次1顆 飯後", "days": 7,
     "total": 21, "use": "降血糖",
     "gt": {"times_per_day": 3, "dose_amount": 1, "meal_relation": "after", "days": 7}},
    {"name": "加斯清錠 5毫克", "en": "GASMOTIN 5MG", "usage": "口服 一天3次 每次1顆 飯前", "days": 7, "total": 21,
     "use": "腸胃蠕動", "gt": {"times_per_day": 3, "dose_amount": 1, "meal_relation": "before", "days": 7}},
    {"name": "愛憶欣膜衣錠 5毫克", "en": "ARICEPT 5MG", "usage": "口服 一天1次 每次1顆 睡前", "days": 28,
     "total": 28, "use": "失智症",
     "gt": {"times_per_day": 1, "dose_amount": 1, "meal_relation": "bedtime", "days": 28}},
    {"name": "普拿疼錠 500毫克", "en": "PANADOL 500MG", "usage": "口服 一天4次 每次1顆 飯後及睡前", "days": 3,
     "total": 12, "use": "止痛退燒",
     "gt": {"times_per_day": 4, "dose_amount": 1, "meal_relation": "after", "days": 3}},
]
FAKE_PEOPLE = [("王小明", "A123456789", "0012345678"), ("陳美麗", "B234567890", "0098765432"),
               ("林大同", "F129876543", "0055501234")]


def font(size):
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    sys.exit("找不到中文字型，請在 FONT_CANDIDATES 加入你電腦上的字型路徑")


def render_bag(case, person, rng):
    W, H = 1000, 1400
    im = Image.new("RGB", (W, H), (232, 232, 226))  # 真實照片中白紙通常不會到 255
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 150], fill=(40, 110, 170))
    d.text((40, 35), "安心示範診所  藥袋", font=font(64), fill="white")
    y = 190
    f = font(40)
    name, pid, chart = person
    lines = [
        f"姓名：{name}   性別：男   年齡：78",
        f"病歷號：{chart}",
        f"身分證：{pid}",
        "調劑日期：115/11/05",
        "",
        f"藥名：{case['en']}",
        f"　　　{case['name']}",
        f"用法：{case['usage']}",
        f"給藥日數：{case['days']}天   總量：{case['total']}顆",
        "外觀：白色圓形錠",
        f"用途：{case['use']}",
        "注意：如有不適請洽醫師或藥師",
        "",
        "藥師：張藥師   電話：02-2345-6789",
    ]
    for ln in lines:
        d.text((50, y), ln, font=f, fill=(20, 20, 20))
        y += 66
    # QR code（藥袋常見，屬於要遮蔽的內容）
    qr = cv2.QRCodeEncoder.create().encode(f"{chart}|{pid}")
    qr = cv2.resize(qr, (220, 220), interpolation=cv2.INTER_NEAREST)
    im.paste(Image.fromarray(qr).convert("RGB"), (W - 270, H - 280))
    # 一維條碼（假的）
    x = 60
    while x < 520:
        bw = rng.choice([3, 4, 6, 8])
        d.rectangle([x, H - 230, x + bw, H - 80], fill="black")
        x += bw + rng.choice([3, 4, 6])
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR), lines


def place_in_scene(bag, rng, glare_pos, tilt_seed):
    H, W = 1200, 1600
    bg = np.full((H, W, 3), (60, 85, 120), np.uint8)  # 木頭桌面色
    noise = rng.normal(0, 12, (H, W, 1)).astype(np.float32)
    bg = np.clip(bg.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    bh, bw = bag.shape[:2]
    r = np.random.default_rng(tilt_seed)
    cx, cy, s = W / 2 + r.uniform(-60, 60), H / 2 + r.uniform(-40, 40), 0.78
    hh = H * s / 2 * 0.98
    hw = hh * bw / bh
    dst = np.float32([[cx - hw + r.uniform(-40, 40), cy - hh + r.uniform(-20, 30)],
                      [cx + hw + r.uniform(-40, 40), cy - hh + r.uniform(-20, 30)],
                      [cx + hw * 1.05 + r.uniform(-30, 30), cy + hh + r.uniform(-30, 10)],
                      [cx - hw * 1.05 + r.uniform(-30, 30), cy + hh + r.uniform(-30, 10)]])
    src = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(bag, M, (W, H))
    mask = cv2.warpPerspective(np.full((bh, bw), 255, np.uint8), M, (W, H))
    out = np.where(mask[..., None] > 0, warped, bg).astype(np.float32)
    # 塑膠袋反光：高斯形狀的白色光斑，每張位置不同
    gx, gy = glare_pos
    yy, xx = np.mgrid[0:H, 0:W]
    g = np.exp(-(((xx - gx) / 170.0) ** 2 + ((yy - gy) / 60.0) ** 2))
    g = np.clip(g * 1.6, 0, 1)[..., None] * (mask[..., None] > 0)
    out = out * (1 - g) + 255 * g
    out = cv2.GaussianBlur(out, (3, 3), 0)
    out += rng.normal(0, 3, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/samples")
    ap.add_argument("--n", type=int, default=len(CASES))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    prng = random.Random(a.seed)
    out = Path(a.out)
    for i in range(a.n):
        case, person = CASES[i % len(CASES)], FAKE_PEOPLE[i % len(FAKE_PEOPLE)]
        bag, lines = render_bag(case, person, prng)
        sd = out / f"synthetic_{i + 1:02d}"
        sd.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sd / "flat_reference.png"), bag)  # 不參與辨識，只是給人看
        # 連拍三張：反光位置不同、手機角度略不同；反光刻意壓在「用法」那幾行
        base_y = 560 + rng.uniform(-40, 40)
        for k, gx in enumerate([700, 880, 560]):
            img = place_in_scene(bag, rng, (gx + rng.uniform(-30, 30), base_y), tilt_seed=a.seed * 10 + i * 3 + k)
            cv2.imwrite(str(sd / f"burst_{k + 1}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        gt = {"drug_name": case["name"], "drug_en": case["en"], **case["gt"],
              "pii_strings": [person[0], person[1], person[2]],
              "key_text": [case["en"], case["name"], case["usage"].split(" ", 1)[1]]}
        (sd / "groundtruth.json").write_text(json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
        print("wrote", sd)


if __name__ == "__main__":
    main()
