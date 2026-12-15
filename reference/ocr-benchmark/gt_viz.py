"""Draw the checked answer keys (gt.json v2) as PNG images.

Default mode reads only gt.json and never opens a bag photo, so the PNGs hold
nothing that is not already in gt.json:

    python gt_viz.py [gt.json] [out_dir]        (default: ./gt.json, ./gt_png)

Photo mode (LOCAL ONLY: the real photos show personal details; never commit
or share the output):

    python gt_viz.py gt.json <out_dir> <photo_dir>
    -> <out_dir>/00_photos.png (all bags with their drug names) and
       <out_dir>/cards/<photo>.png (photo left, answer card right)

Writes
    00_overview.png   counts: bag layouts, times per day, meal timing, time slots,
                      days supplied, which fields are printed on the bags
    01_drugs.png      one row per drug: name, frequency, meal, slots, dose, total, days, ticks
    cards/<photo>.png one card per photo: printed text, ticked boxes, unified meaning, note
The duplicate photo (dup_of) is left out of the counts and the table, as in score.py.
Needs pillow and matplotlib; uses Microsoft JhengHei or Noto Sans CJK for Chinese.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
from PIL import Image, ImageDraw, ImageFont

GT = Path(sys.argv[1] if len(sys.argv) > 1 else "gt.json")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "gt_png")
PHOTOS = Path(sys.argv[3]) if len(sys.argv) > 3 else None  # photo mode: local only
FONT = next(f for f in ["C:/Windows/Fonts/msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                        "/usr/share/fonts/truetype/arphic/uming.ttc"] if Path(f).exists())
BOLD = next((f for f in ["C:/Windows/Fonts/msjhbd.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]
             if Path(f).exists()), FONT)

# chart colours (one series per chart -> one hue, no legend)
BLUE, INK, INK2, GRID, AXIS, PAGE = "#257de0", "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#f9f9f9"

ZH = {"generic": "學名", "en": "英文藥名", "zh": "中文藥名", "strength": "含量", "freq": "頻率",
      "timing": "服用時機", "dose": "每次劑量", "total": "總量", "days": "天數"}
SLOT = {"breakfast": "早", "lunch": "午", "dinner": "晚", "bedtime": "睡前"}
MEAL = {"before": "飯前", "after": "飯後", "with": "隨餐"}
ROUTE = {"oral": "口服", "eye": "眼用"}
SITE = {"each_eye": "每眼", "right_eye": "右眼", "left_eye": "左眼", "both_eyes": "雙眼"}


def num(v):
    return "—" if v is None else (f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v))


def freq_text(m):
    out = []
    if m["as_needed"]:
        out.append("需要時" + (f"（{m['as_needed_when']}）" if m.get("as_needed_when") else ""))
    if m["times_per_day"]:
        out.append(f"一天{num(m['times_per_day'])}次")
    if m["every_hours"]:
        out.append(f"每{num(m['every_hours'])}小時")
    return "，".join(out) or "—"


def amount(a, unit):
    if a is None:
        return unit or "—"
    return f"{num(a)} {unit or ''}".strip()


gt = json.load(open(GT, encoding="utf-8"))
photos = list(gt.items())
unique = [(k, v) for k, v in photos if not v.get("dup_of")]
drugs = [(k, v, d) for k, v in unique for d in v["drugs"]]
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "cards").mkdir(exist_ok=True)

# ------------------------------------------------------------------ 00_overview.png
font_manager.fontManager.addfont(FONT)
plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams["axes.unicode_minus"] = False


def times_cat(m):
    if m["times_per_day"]:
        return f"{num(m['times_per_day'])} 次"
    if m["every_hours"]:
        return "每 N 小時"
    return "需要時 / 未固定"


def days_cat(m):
    d = m["days"]
    if d is None:
        return "未印"
    return "1–7 天" if d <= 7 else "8–14 天" if d <= 14 else "15–28 天" if d <= 28 else "29 天以上"


layouts = Counter(v.get("layout") or "?" for _, v in unique)
times = Counter(times_cat(d["meaning"]) for *_, d in drugs)
meal = Counter(MEAL.get(d["meaning"]["meal"], "未標示") for *_, d in drugs)
slots = Counter(SLOT[s] for *_, d in drugs for s in d["meaning"]["slots"])
days = Counter(days_cat(d["meaning"]) for *_, d in drugs)
printed = Counter(f for *_, d in drugs for f, vals in d["printed"].items() if vals)
n_drugs = len(drugs)

panels = [
    ("藥袋版型（每張藥袋）", sorted(layouts.items(), key=lambda x: -x[1]), None),
    ("一天幾次（每種藥）", [(k, times[k]) for k in ["1 次", "2 次", "3 次", "4 次", "每 N 小時", "需要時 / 未固定"] if times[k]], None),
    ("飯前／飯後（每種藥）", [(k, meal[k]) for k in ["飯前", "飯後", "隨餐", "未標示"] if meal[k]], None),
    ("服藥時段（每種藥，可多選）", [(k, slots[k]) for k in ["早", "午", "晚", "睡前"]], None),
    ("給藥天數（每種藥）", [(k, days[k]) for k in ["1–7 天", "8–14 天", "15–28 天", "29 天以上", "未印"] if days[k]], None),
    (f"藥袋上有印的欄位（{n_drugs} 種藥中幾種）", [(ZH[f], printed[f]) for f in ZH], n_drugs),
]

fig = plt.figure(figsize=(16, 10.2), dpi=120, facecolor="white")
n_layout = len(layouts)
fig.text(0.04, 0.955, "標準答案總覽 Ground truth overview（已由 E 組人工檢查）", fontsize=22, color=INK, weight="bold")
fig.text(0.04, 0.925, "資料：gt.json v2，人工檢查 2026-11-16。重複照片 1 張不列入統計。圖中不含任何藥袋照片。",
         fontsize=12, color=INK2)
tiles = [(len(photos), "張照片"), (len(unique), "張不同藥袋"), (n_drugs, "種藥品"), (n_layout, "種版型"),
         (sum(1 for _, v in photos if v.get("checked")), f"/ {len(photos)} 已人工檢查")]
for i, (v, lab) in enumerate(tiles):
    x = 0.04 + i * 0.19
    fig.text(x, 0.855, str(v), fontsize=30, color=INK, weight="bold")
    fig.text(x, 0.832, lab, fontsize=12.5, color=INK2)

for i, (title, items, cap) in enumerate(panels):
    cx, cy = 0.04 + (i % 3) * 0.32, 0.47 - (i // 3) * 0.41
    fig.text(cx, cy + 0.305, title, fontsize=13.5, color=INK)
    ax = fig.add_axes([cx + 0.09, cy, 0.19, 0.28])
    labels = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]
    ax.barh(labels, vals, color=BLUE, height=0.62)
    top = cap or max(vals)
    for y, v in enumerate(vals):
        ax.text(v + top * 0.02, y, str(v), va="center", fontsize=11.5, color=INK)
    ax.set_xlim(0, top * 1.15)
    ax.tick_params(axis="y", length=0, labelsize=11.5, colors=INK)
    ax.tick_params(axis="x", labelsize=10, colors=INK2, length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(AXIS)
if not PHOTOS:
    fig.savefig(OUT / "00_overview.png", facecolor="white")
    print("wrote", OUT / "00_overview.png")
plt.close(fig)

# ------------------------------------------------------------------ PIL helpers
def F(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, size)


def fit(dr, text, font, width):
    if dr.textlength(text, font=font) <= width:
        return text
    while text and dr.textlength(text + "…", font=font) > width:
        text = text[:-1]
    return text + "…"


# ------------------------------------------------------------------ 01_drugs.png
cols = [("照片", 90), ("版型", 220), ("中文藥名", 290), ("英文藥名 / 學名", 430), ("頻率", 290), ("飯前後", 90),
        ("時段", 190), ("每次", 120), ("總量", 120), ("天數", 80), ("勾選格", 330)]
rows = []
for k, v, d in drugs:
    p, m = d["printed"], d["meaning"]
    en = " / ".join(dict.fromkeys((p.get("en") or []) + (p.get("generic") or [])))
    route = "" if m["route"] == "oral" else f"［{ROUTE.get(m['route'], m['route'])}{'·' + SITE.get(m['site'], m['site']) if m.get('site') else ''}］"
    t = d["ticked"]
    rows.append([Path(k).stem, v.get("layout") or "", "、".join(p.get("zh") or []) or "—", en or "—",
                 route + freq_text(m), MEAL.get(m["meal"], "—"), "、".join(SLOT[s] for s in m["slots"]) or "—",
                 amount(m["dose_amount"], m["dose_unit"]), amount(m["total_amount"], m["total_unit"]), num(m["days"]),
                 "（無勾選格）" if t is None else ("、".join(t) or "（都沒勾）")])
pad, rh, hh = 40, 44, 52
W = pad * 2 + sum(w for _, w in cols)
H = 150 + hh + rh * len(rows) + 70
im = Image.new("RGB", (W, H), "white")
dr = ImageDraw.Draw(im)
dr.text((pad, 34), f"標準答案：每種藥一列（{len(rows)} 種藥，{len(unique)} 張藥袋）", font=F(34, True), fill=INK)
dr.text((pad, 88), "頻率／飯前後／時段／每次／總量／天數為統一後的 meaning；勾選格為藥袋上打 V 的格子。重複照片不列入。",
        font=F(20), fill=INK2)
y = 150
x = pad
dr.rectangle([pad, y, W - pad, y + hh], fill="#eef4fc")
for name, w in cols:
    dr.text((x + 10, y + 13), name, font=F(21, True), fill=INK)
    x += w
y += hh
fb = F(20)
prev = None
for i, r in enumerate(rows):
    if i % 2:
        dr.rectangle([pad, y, W - pad, y + rh], fill=PAGE)
    x = pad
    for j, ((_, w), val) in enumerate(zip(cols, r)):
        if j == 0 and val == prev:
            val = "〃"
        dr.text((x + 10, y + 10), fit(dr, val, fb, w - 18), font=fb, fill=INK if val not in ("—", "〃") else INK2)
        x += w
    prev = r[0]
    y += rh
dr.line([pad, y, W - pad, y], fill=AXIS, width=1)
dr.text((pad, y + 22), "資料來源：gt.json v2（E 組建立，2026-11-16 人工檢查完成）。本圖只含文字，不含任何照片。", font=F(18), fill=INK2)
if not PHOTOS:
    im.save(OUT / "01_drugs.png", optimize=True)
    print("wrote", OUT / "01_drugs.png")

# ------------------------------------------------------------------ cards/<photo>.png
CW = 1000
PW = 1000  # photo width in photo mode


def load_photo(name):
    from PIL import ImageOps
    return ImageOps.exif_transpose(Image.open(PHOTOS / name)).convert("RGB")


font ={"T": F(36, True), "H": F(25, True), "B": F(25), "S": F(21), "N": F(22)}
step = {"T": 54, "H": 38, "B": 36, "S": 32, "N": 33, "gap": 14}
color = {"T": (20, 60, 140), "H": (20, 60, 140), "B": (25, 25, 25), "S": (102, 102, 102), "N": (170, 90, 0)}


def wrap(kind, text, width=CW - 72):
    out, cur = [], ""
    for ch in text:
        if font[kind].getlength(cur + ch) > width:
            out.append((kind, cur))
            cur = "    " + ch
        else:
            cur += ch
    return out + [(kind, cur)]


for k, v in photos:
    stem = Path(k).stem
    L = [("T", f"標準答案 {stem}"),
         ("S", f"{k} · 版型 {v.get('layout', '')} · " + ("已人工檢查" if v.get("checked") else "尚未人工檢查")),
         ("gap", "")]
    if v.get("dup_of"):
        L.append(("N", f"與 {v['dup_of']} 為同一張藥袋，不計分"))
    for i, d in enumerate(v["drugs"], 1):
        if len(v["drugs"]) > 1:
            L.append(("H", f"藥品 {i} / {len(v['drugs'])}"))
        L.append(("H", "照抄 printed（OCR 評分用）"))
        for f, vals in d["printed"].items():
            if vals:
                L += wrap("B", f"  {ZH.get(f, f)}：" + " ／ ".join(vals))
        t = d["ticked"]
        L.append(("B", "  勾選：" + ("（沒有勾選格）" if t is None else ("、".join(t) or "（都沒勾）"))))
        m = d["meaning"]
        L.append(("H", "統一 meaning（提醒用）"))
        L += wrap("B", f"  途徑 {ROUTE.get(m['route'], m['route'])}" + (f"（{SITE.get(m['site'], m['site'])}）" if m.get("site") else "")
                  + f"   頻率 {freq_text(m)}")
        L += wrap("B", f"  時段 {'、'.join(SLOT[s] for s in m['slots']) or '—'}   飯前後 {MEAL.get(m['meal'], '—')}")
        L += wrap("B", f"  每次 {amount(m['dose_amount'], m['dose_unit'])}   總量 {amount(m['total_amount'], m['total_unit'])}"
                  f"   天數 {num(m['days'])}" + (f"   每日最多 {num(m['max_per_day'])}" if m.get("max_per_day") else ""))
        L.append(("gap", ""))
    if v.get("note"):
        L += wrap("N", "備註：" + v["note"])
    L += [("gap", ""), ("S", "gt.json v2 · 含原始照片：僅限本機，勿上傳或分享" if PHOTOS else "gt.json v2 · 只含文字，不含照片")]
    im = Image.new("RGB", (CW, 40 + sum(step[x] for x, _ in L) + 24), "white")
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 8, im.height], fill=BLUE)
    y = 36
    for kind, text in L:
        if kind != "gap":
            dr.text((40, y), text, font=font[kind], fill=color[kind])
        y += step[kind]
    if PHOTOS:
        ph = load_photo(k)
        ph = ph.resize((PW, round(ph.height * PW / ph.width)))
        pic = Image.new("RGB", (PW + 8 + CW, max(ph.height, im.height)), (235, 235, 235))
        ImageDraw.Draw(pic).rectangle([PW + 8, 0, pic.width, pic.height], fill="white")
        ImageDraw.Draw(pic).rectangle([PW + 8, 0, PW + 16, pic.height], fill=BLUE)
        pic.paste(ph, (0, 0))
        pic.paste(im, (PW + 8, 0))
        im = pic
    im.save(OUT / "cards" / f"{stem}.png", optimize=True)
print("wrote", len(photos), "cards in", OUT / "cards")

# ------------------------------------------------------------------ photo mode: 00_photos.png
if PHOTOS:
    TW, TH, CAP, NC = 320, 420, 74, 7
    rows_n = -(-len(photos) // NC)
    sheet = Image.new("RGB", (40 + NC * (TW + 16), 130 + rows_n * (TH + CAP + 16) + 50), "white")
    dr = ImageDraw.Draw(sheet)
    dr.text((40, 30), f"藥袋照片與標準答案（{len(photos)} 張照片）", font=F(34, True), fill=INK)
    dr.text((40, 80), "含原始照片與個資：僅限本機，勿上傳 GitHub 或分享。", font=F(20), fill=(170, 90, 0))
    for i, (k, v) in enumerate(photos):
        x, y = 40 + (i % NC) * (TW + 16), 130 + (i // NC) * (TH + CAP + 16)
        th = load_photo(k)
        th.thumbnail((TW, TH))
        dr.rectangle([x, y, x + TW, y + TH], fill=PAGE)
        sheet.paste(th, (x + (TW - th.width) // 2, y + (TH - th.height) // 2))
        names = [(d["printed"].get("zh") or d["printed"].get("en") or ["?"])[0] for d in v["drugs"]]
        dr.text((x, y + TH + 8), fit(dr, Path(k).stem + ("（重複）" if v.get("dup_of") else ""), F(19, True), TW), font=F(19, True), fill=INK)
        label = names[0] + (f" 等 {len(names)} 種" if len(names) > 1 else "")
        dr.text((x, y + TH + 38), fit(dr, label, F(18), TW), font=F(18), fill=INK2)
    sheet.save(OUT / "00_photos.png", optimize=True)
    print("wrote", OUT / "00_photos.png")
