"""Build the local OCR report: summary tables plus, for every photo, the original image,
the code's scan (boxes + recognised text) and Claude's answer key side by side.

Usage (venv-rapid): build_report.py <bench_dir> <variants_dir> <demo_dir>
Writes <bench_dir>/report/index.html and report/img/. The report contains real,
unmasked bag photos: keep it local, do not commit or share without the team's OK.
"""
import csv, html, json, re, sys, unicodedata
from pathlib import Path

import cv2
import numpy as np
from opencc import OpenCC
from PIL import Image, ImageDraw, ImageFont

sys.stdout.reconfigure(encoding="utf-8")
bench, vdir, demo = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(demo))
from core import parser as P  # noqa: E402  the demo's rule parser
from core.ocr import rows_text, sort_reading_order  # noqa: E402
from core.privacy import find_pii_items  # noqa: E402

cc = OpenCC("s2t")
rep = bench / "report"
(rep / "img").mkdir(parents=True, exist_ok=True)
FONT = next((f for f in ["C:/Windows/Fonts/msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/arphic/uming.ttc"] if Path(f).exists()))
W = 760  # width of each half of the scan picture

CFGS = [  # (config id, label) in display order
    ("paddle_v5_mobile", "PaddleOCR v5 mobile"),
    ("rapidocr_default", "RapidOCR (demo default)"),
    ("paddle_v5_cht_team", "PaddleOCR v5 server, Traditional (team setup)"),
    ("paddle_v5det_v3chtrec", "v5 detection + v3 Traditional recognition"),
    ("paddle_v3_cht", "PaddleOCR v3 Traditional"),
    ("easyocr_cht", "EasyOCR Traditional"),
]
FIELDS = [("en", "English name"), ("zh", "Chinese name"), ("freq", "Frequency"), ("timing", "Meal timing"),
          ("dose", "Dose"), ("total", "Total qty"), ("days", "Days")]
PUNCT = re.compile(r"[\s,，、。:：;；/\\()（）\[\]【】「」<>\"'`~_|★※#*]+")

# Claude's expected parser values (same table as score.py): times/day, dose, meal, days
EXPECT = {
    "001": (None, 1, "bedtime", 28), "002": (1, .5, "after", 30), "003": (2, 1, "after", 21), "004": (2, 1, "after", 28),
    "005": (1, 1, "after", 28), "006": (1, .5, "after", 30), "007": (3, 1, "after", 21), "008": (2, 1, "after", 28),
    "009": (2, 1, None, 7), "010": (None, 1, "after", 1), "011": (2, 1, None, 5), "012": (1, 1, "bedtime", 7),
    "013": (2, 1, "after", 7), "014": (3, 1, "after", None), "016": (2, None, "after", 28), "017": (1, None, "bedtime", 28),
    "018": (4, None, "after", 28), "019": (3, None, "after", 28), "020": (None, 1, None, 1), "022": (1, 1, "bedtime", 21),
    "023": (1, 2, "bedtime", 8), "415E4D54-7A42-4456-B27F-36EC1EC26967": (4, 1, "after", 16),
    "8941BE78-0AD3-4060-A3BF-A926D2A5E491": (1, 1, None, 30), "BD40B317-D27E-4F4B-A573-CE0E914F87BF": (1, 1, "after", 30),
    "EF343937-9026-4AE1-9AE1-F1DC16CE288B": (4, 1, None, 28)}
PNAMES = [("times_per_day", "Times per day"), ("dose_amount", "Dose per time"),
          ("meal_relation", "Meal timing"), ("days", "Days")]


def norm(s):
    return PUNCT.sub("", cc.convert(unicodedata.normalize("NFKC", s))).upper()


def score_rows(items):  # same row grouping as score.py
    its = sorted(items, key=lambda i: (i["b"][1] + i["b"][3]) / 2)
    grouped, cur = [], []
    for it in its:
        if cur:
            l, c = cur[-1]["b"], it["b"]
            if min(l[3], c[3]) - max(l[1], c[1]) < 0.5 * min(l[3] - l[1], c[3] - c[1]):
                grouped.append(cur); cur = []
        cur.append(it)
    if cur:
        grouped.append(cur)
    return [" ".join(i["t"] for i in sorted(r, key=lambda i: i["b"][0])) for r in grouped]


def key_hits(items, g):
    hay = norm("".join(score_rows(items)))
    lines = [norm(i["t"]) for i in items]
    out = {}
    for f, _ in FIELDS:
        out[f] = [(k, (n := norm(k)) in hay or any(n in l for l in lines)) for k in g.get(f, [])]
    return out


def run_code(items):
    """Demo pipeline after OCR: Traditional conversion, reading order, privacy filter, rule parser."""
    its = sort_reading_order([{"text": cc.convert(i["t"]), "box": [int(v) for v in i["b"]], "conf": i["c"]}
                              for i in items if i["t"].strip()])
    pii = find_pii_items(its)
    safe = [it for k, it in enumerate(its) if k not in pii]
    rows = rows_text(safe)
    meds = P.parse_text_rules(rows)
    seg = "\n".join(rows)  # whole-page fields, as scored in score.py
    tpd = P.find_frequency(seg)[0]
    page = dict(times_per_day=tpd, dose_amount=P.find_dose(seg)[0], meal_relation=P.find_meal(seg), days=P.find_days(seg))
    return its, set(pii), meds, page


def load_img(stem):
    im = cv2.imdecode(np.fromfile(str(vdir / "clean" / f"{stem}.jpg"), np.uint8), cv2.IMREAD_COLOR)
    return Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))


def scan_picture(im, its, pii, out):
    """PaddleOCR-style visual: boxes on the photo (left), recognised text at the same place (right)."""
    s = W / im.width
    left = im.resize((W, round(im.height * s)))
    right = Image.new("RGB", left.size, "white")
    dl, dr = ImageDraw.Draw(left), ImageDraw.Draw(right)
    for k, it in enumerate(its):
        x0, y0, x1, y1 = [v * s for v in it["box"]]
        col = (200, 40, 40) if k in pii else ((20, 150, 70) if it["conf"] >= 0.8 else (230, 140, 0))
        dl.rectangle([x0, y0, x1, y1], outline=col, width=2)
        dr.rectangle([x0, y0, x1, y1], outline=(190, 190, 190), width=1)
        if k in pii:
            dr.rectangle([x0, y0, x1, y1], fill=(60, 60, 60))
            continue
        h = max(9, min(int((y1 - y0) * 0.8), 30))
        f = ImageFont.truetype(FONT, h)
        txt = it["text"]
        while f.getlength(txt) > (x1 - x0) * 1.15 and h > 9:  # shrink to fit the box
            h -= 1; f = ImageFont.truetype(FONT, h)
        dr.text((x0 + 1, y0), txt, fill=(20, 20, 20) if it["conf"] >= 0.8 else (200, 110, 0), font=f)
    pic = Image.new("RGB", (W * 2 + 8, left.height), (235, 235, 235))
    pic.paste(left, (0, 0)); pic.paste(right, (W + 8, 0))
    pic.save(out, quality=82)


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:g}"
    return P.MEAL_ZH.get(v, str(v)) if isinstance(v, str) and v in P.MEAL_ZH else str(v)


gt = {Path(k).stem: (k, v) for k, v in json.load(open(bench / "gt.json", encoding="utf-8")).items()}

# PNG export mode: PNG_DIR=<folder> [SCAN_W=1000] -> every result file in out/, as lossless PNGs
# at <folder>/<variant>/<engine>/<photo>.png, then stop (the HTML report is left untouched).
import os  # noqa: E402
if os.environ.get("PNG_DIR"):
    W = int(os.environ.get("SCAN_W", "1000"))
    pdir = Path(os.environ["PNG_DIR"])
    for f in sorted((bench / "out").glob("*__*.json")):
        cfg, variant = f.stem.split("__")
        res = json.load(open(f, encoding="utf-8"))
        (pdir / variant / cfg).mkdir(parents=True, exist_ok=True)
        for stem, r in res.items():
            im = cv2.imdecode(np.fromfile(str(vdir / variant / f"{stem}.jpg"), np.uint8), cv2.IMREAD_COLOR)
            its, pii, _, _ = run_code(r["items"])
            scan_picture(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)), its, pii,
                         pdir / variant / cfg / f"{stem}.png")
        print("png", variant, cfg, len(res), flush=True)
    sys.exit(0)

# Answer-key PNG mode: ANSWER_PNG_DIR=<folder> -> one PNG per photo: original (left) | Claude's answer key (right).
if os.environ.get("ANSWER_PNG_DIR"):
    W = int(os.environ.get("SCAN_W", "1000"))
    adir = Path(os.environ["ANSWER_PNG_DIR"]); adir.mkdir(parents=True, exist_ok=True)
    ZH = {"en": "英文藥名 English name", "zh": "中文藥名 Chinese name", "freq": "頻率 Frequency",
          "timing": "服用時機 Meal timing", "dose": "劑量 Dose", "total": "總量 Total qty", "days": "天數 Days"}
    PZH = {"times_per_day": "一天幾次 Times/day", "dose_amount": "每次劑量 Dose/time",
           "meal_relation": "飯前飯後 Meal", "days": "天數 Days"}
    MEAL = {"before": "飯前 before", "after": "飯後 after", "with": "隨餐 with meal", "bedtime": "睡前 bedtime"}
    fT, fH, fB, fS = (ImageFont.truetype(FONT, s) for s in (40, 27, 30, 22))
    for stem, (fname, g) in gt.items():
        im = load_img(stem)
        s = W / im.width
        left = im.resize((W, round(im.height * s)))
        lines = [("T", "Claude 標準答案  Ground truth"), ("S", f"{fname} · {g.get('layout', '')} · 尚未人工檢查 not yet checked by a person"), ("gap", "")]
        if g.get("dup_of"):
            lines.append(("S", f"與 {g['dup_of']} 重複，不計分  duplicate of {g['dup_of']}, not scored"))
        for f, lab in ZH.items():
            if g.get(f):
                lines.append(("H", lab))
                lines += [("B", "  " + v) for v in g[f]]
        exp = EXPECT.get(stem)
        lines.append(("gap", ""))
        if exp:
            lines.append(("H", "解析器應讀出  Expected parser values"))
            for (n, lab), v in zip(PZH.items(), exp):
                vs = "—" if v is None else (MEAL.get(v, v) if isinstance(v, str) else f"{v:g}")
                lines.append(("B", f"  {lab}: {vs}"))
        else:
            lines.append(("S", "解析器未評分（多種藥品或重複照片）  Parser not scored for this photo"))
        font = {"T": fT, "H": fH, "B": fB, "S": fS}
        step = {"T": 58, "H": 44, "B": 42, "S": 34, "gap": 18}
        need = 50 + sum(step[k] for k, _ in lines)
        H = max(left.height, need)
        pic = Image.new("RGB", (W * 2 + 8, H), (235, 235, 235))
        pic.paste(left, (0, 0))
        panel = Image.new("RGB", (W, H), "white"); d = ImageDraw.Draw(panel)
        y = 40
        for k, t in lines:
            if k != "gap":
                col = {"T": (20, 60, 140), "H": (110, 110, 110), "B": (20, 20, 20), "S": (120, 120, 120)}[k]
                d.text((40, y), t, font=font[k], fill=col)
            y += step[k]
        pic.paste(panel, (W + 8, 0))
        pic.save(adir / f"{stem}.png")
        print("answer", stem, flush=True)
    sys.exit(0)

results ={c: json.load(open(f, encoding="utf-8")) for c, _ in CFGS if (f := bench / "out" / f"{c}__clean.json").exists()}
engines = [(c, l) for c, l in CFGS if c in results]
data = {}  # stem -> engine -> view data
for stem, (fname, g) in gt.items():
    im = load_img(stem)
    o = rep / "img" / f"{stem}__orig.jpg"
    th = im.copy(); th.thumbnail((900, 1400)); th.save(o, quality=85)
    data[stem] = {}
    for c, _ in engines:
        r = results[c].get(stem)
        if r is None:
            continue
        its, pii, meds, page = run_code(r["items"])
        scan_picture(im, its, pii, rep / "img" / f"{stem}__{c}.jpg")
        hits = key_hits(r["items"], g)
        flat = [ok for v in hits.values() for _, ok in v]
        exp = EXPECT.get(stem)
        data[stem][c] = dict(
            sec=round(r["sec"], 1), n=len(its), n_pii=len(pii), err=bool(r.get("err")),
            hits=hits, hit_rate=(sum(flat) / len(flat)) if flat else None,
            page=page, meds=[P.describe(m) for m in meds],
            parse=[(n, lab, exp[i] if exp else None, page[n]) for i, (n, lab) in enumerate(PNAMES)] if exp else None)
    print("built", stem, flush=True)

summary = list(csv.DictReader(open(bench / "summary.csv", encoding="utf-8-sig")))
LABEL = dict(CFGS)
E = html.escape


def summary_table():
    rows = [r for r in summary if r["variant"] == "clean"]
    rows.sort(key=lambda r: -float(r["hit_s2t"]))
    head = "<tr><th>Engine</th><th>Photos</th><th>Key fields found<br><small>with Traditional conversion</small></th><th>Without conversion</th><th>95% range (per photo)</th><th>Sec / photo</th>" + "".join(f"<th>{l}</th>" for _, l in FIELDS) + "</tr>"
    body = ""
    for r in rows:
        body += (f"<tr><td>{E(LABEL.get(r['cfg'], r['cfg']))}</td><td class=num>{r['n_images']}{' (partial)' if int(r['n_images']) < 26 else ''}</td><td class=num><b>{float(r['hit_s2t']):.1%}</b></td>"
                 f"<td class=num>{float(r['hit_raw']):.1%}</td><td class=num>{float(r['img_lo']):.0%}–{float(r['img_hi']):.0%}</td>"
                 f"<td class=num>{r['sec_median'] or '—'}</td>"
                 + "".join(f"<td class=num>{float(r[f'f_{f}']):.0%}</td>" if r.get(f"f_{f}") else "<td>—</td>" for f, _ in FIELDS) + "</tr>")
    return f"<table>{head}{body}</table>"


def variant_table():
    rows = [r for r in summary if r["variant"] != "clean" or any(x["cfg"] == r["cfg"] and x["variant"] != "clean" for x in summary)]
    cfgs = list(dict.fromkeys(r["cfg"] for r in rows))
    if not cfgs:
        return "<p>Not run.</p>"
    vs = ["clean", "blur", "dim", "skew"]
    get = {(r["cfg"], r["variant"]): r for r in summary}
    head = "<tr><th>Engine</th>" + "".join(f"<th>{v}</th>" for v in vs) + "</tr>"
    body = "".join("<tr><td>" + E(LABEL.get(c, c)) + "</td>" + "".join(
        f"<td class=num>{float(get[(c, v)]['hit_s2t']):.1%}</td>" if (c, v) in get else "<td>—</td>" for v in vs) + "</tr>" for c in cfgs)
    return f"<table>{head}{body}</table>"


def parse_table():
    head = "<tr><th>Engine</th>" + "".join(f"<th>{l}</th>" for _, l in PNAMES) + "<th>All fields</th></tr>"
    body = ""
    for c, l in engines:
        ok = {n: [] for n, _ in PNAMES}
        for stem in EXPECT:
            d = data.get(stem, {}).get(c)
            if d and d["parse"]:
                for n, _, e, g in d["parse"]:
                    if e is not None:
                        ok[n].append(e == g)
        allv = [x for v in ok.values() for x in v]
        if not allv:
            continue
        body += f"<tr><td>{E(l)}</td>" + "".join(f"<td class=num>{sum(v)/len(v):.0%}</td>" for v in ok.values()) + f"<td class=num><b>{sum(allv)/len(allv):.0%}</b></td></tr>"
    return f"<table>{head}{body}</table>"


cards = []
for stem, (fname, g) in gt.items():
    dup = g.get("dup_of")
    keys = "".join(f"<tr><th>{l}</th><td>{'<br>'.join(E(k) for k in g.get(f, [])) or '—'}</td></tr>" for f, l in FIELDS if g.get(f))
    cards.append(f"""
<section class=card id="p-{E(stem)}" data-stem="{E(stem)}">
  <h3>{E(fname)} <span class=tag>{E(g.get('layout', ''))}</span>{' <span class="tag warn">duplicate of ' + E(dup) + ' – not scored</span>' if dup else ''}<span class="score"></span></h3>
  <div class=grid>
    <figure><figcaption>Original photo</figcaption><img loading=lazy src="img/{E(stem)}__orig.jpg" alt="original {E(fname)}"></figure>
    <figure class=scan><figcaption>Scanned by the code: <span class=eng></span></figcaption><img loading=lazy class=scanimg alt="OCR result {E(fname)}"><div class=meta></div></figure>
    <div class=cmp>
      <h4>Claude's answer key vs the code</h4>
      <table class=keys><tr><th>Field</th><th>Claude (ground truth)</th><th>Found by OCR?</th></tr>
      {''.join(f'<tr data-f="{f}"><th>{l}</th><td>{"<br>".join(E(k) for k in g.get(f, []))}</td><td class=hit></td></tr>' for f, l in FIELDS if g.get(f))}
      </table>
      <table class=parse></table>
      <div class=meds></div>
    </div>
  </div>
</section>""")

page = f"""<!doctype html><html lang=zh-Hant><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>OCR Benchmark Report</title>
<style>
:root{{--bg:#f6f6f3;--card:#fff;--ink:#1d1d1b;--mute:#6b6b66;--line:#dcdcd6;--ok:#17803d;--bad:#c0312b;--warn:#b36b00;--acc:#2f5fb3}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#161615;--card:#20201e;--ink:#ecece8;--mute:#a3a39c;--line:#3a3a36;--ok:#4cc27a;--bad:#ef6b62;--warn:#e0a040;--acc:#7ea6f0}}}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 "Microsoft JhengHei","Noto Sans TC",system-ui,sans-serif}}
main{{max-width:1500px;margin:0 auto;padding:24px 16px 80px}}
h1{{font-size:26px;margin:0 0 4px}} h2{{margin:36px 0 10px;font-size:20px}} h3{{margin:0 0 10px;font-size:17px;display:flex;gap:8px;align-items:center;flex-wrap:wrap}}
h4{{margin:0 0 6px;font-size:14px}} .sub{{color:var(--mute)}}
.note{{background:var(--card);border-left:4px solid var(--warn);padding:10px 14px;margin:12px 0;border-radius:4px}}
table{{border-collapse:collapse;background:var(--card);font-size:13.5px;margin:6px 0 10px;max-width:100%}}
th,td{{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}} .num{{text-align:right;font-variant-numeric:tabular-nums}}
.wrap{{overflow-x:auto}}
.bar{{position:sticky;top:0;z-index:5;background:var(--bg);padding:10px 0;border-bottom:1px solid var(--line);display:flex;gap:12px;flex-wrap:wrap;align-items:center}}
select{{font:inherit;padding:4px 8px;background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:4px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px;margin:16px 0}}
.grid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,2fr) minmax(0,1.1fr);gap:14px}}
@media (max-width:1100px){{.grid{{grid-template-columns:1fr}}}}
figure{{margin:0}} figcaption{{font-size:13px;color:var(--mute);margin-bottom:4px}} figure img{{width:100%;border:1px solid var(--line);border-radius:4px;background:#fff}}
.tag{{font-size:12px;font-weight:normal;border:1px solid var(--line);border-radius:10px;padding:0 8px;color:var(--mute)}} .tag.warn{{color:var(--warn);border-color:var(--warn)}}
.score{{margin-left:auto;font-size:14px}}
.y{{color:var(--ok);font-weight:bold}} .n{{color:var(--bad);font-weight:bold}} .meta{{font-size:12.5px;color:var(--mute);margin-top:4px}}
.meds{{font-size:13.5px}} .meds li{{margin:2px 0}} .legend span{{margin-right:12px}} pre{{background:var(--card);padding:10px;overflow-x:auto;font-size:12.5px;border:1px solid var(--line)}}
</style></head><body><main>
<h1>藥你安心 OCR benchmark</h1>
<div class=sub>Run 2026-11-07 on CPU (Windows laptop i9-13900HX, then Ubuntu lab PC). {len(gt)} real bag photos ({sum(1 for _, (_, g) in gt.items() if not g.get('dup_of'))} unique). Ground truth = Claude's answer keys.</div>
<div class=note><b>Read with care.</b> The answer keys were written by Claude and have not been checked by a person. The photos are real and unmasked; they show personal details. Keep this report local and do not commit or share it until the team decides how to handle the photos.</div>
{(bench / "findings.html").read_text(encoding="utf-8") if (bench / "findings.html").exists() else ""}

<h2>1. Which OCR reads the bags best (original photos)</h2>
<p class=sub>"Key fields found" = share of answer-key strings (drug names, frequency, dose, totals, days) that appear in the OCR text. Speed = median seconds per photo on CPU, excluding the first photo (model warm-up). Speeds were measured on two machines (see findings), so compare speed only within one machine.</p>
<div class=wrap>{summary_table()}</div>
<h2>2. Harder photos: blur, dim light, skew</h2>
<p class=sub>Same photos, artificially degraded. Key fields found, with Traditional conversion.</p>
<div class=wrap>{variant_table()}</div>
<h2>3. The demo's parser on the OCR text</h2>
<p class=sub>The OCR text goes through the demo's own code: reading order, privacy filter, rule parser. Scored against Claude's expected values on the 25 single-drug bags.</p>
<div class=wrap>{parse_table()}</div>

<h2>4. Every photo, side by side</h2>
<div class=bar><label>Engine shown: <select id=eng>{''.join(f'<option value="{c}">{E(l)}</option>' for c, l in engines)}</select></label>
<span class=legend><span style="color:#14964a">■ text, confidence ≥ 0.8</span><span style="color:#e68c00">■ low confidence</span><span style="color:#c82828">■ personal data, masked by the code</span></span></div>
{''.join(cards)}
</main>
<script>
const D={json.dumps(data, ensure_ascii=False)};
const L={json.dumps(dict(engines), ensure_ascii=False)};
const MEAL={json.dumps(P.MEAL_ZH, ensure_ascii=False)};
const f=v=>v===null||v===undefined?'—':(MEAL[v]!==undefined&&typeof v==='string'?(MEAL[v]||'none'):String(v));
function show(c){{
  try{{localStorage.setItem('eng',c)}}catch(e){{}}
  document.querySelectorAll('.card').forEach(card=>{{
    const s=card.dataset.stem, d=(D[s]||{{}})[c];
    card.querySelector('.eng').textContent=L[c];
    const img=card.querySelector('.scanimg'), meta=card.querySelector('.meta');
    if(!d){{img.removeAttribute('src');meta.textContent='No result for this engine.';card.querySelector('.score').textContent='';return;}}
    img.src='img/'+s+'__'+c+'.jpg';
    meta.textContent=`${{d.n}} text boxes · ${{d.n_pii}} masked as personal data · ${{d.sec}} s`+(d.err?' · ERROR':'');
    card.querySelector('.score').innerHTML=d.hit_rate===null?'':`Key fields found: <b class="${{d.hit_rate>=.9?'y':'n'}}">${{Math.round(d.hit_rate*100)}}%</b>`;
    card.querySelectorAll('.keys tr[data-f]').forEach(tr=>{{
      tr.querySelector('.hit').innerHTML=(d.hits[tr.dataset.f]||[]).map(([k,ok])=>ok?'<span class=y>✓ yes</span>':'<span class=n>✗ no</span>').join('<br>');
    }});
    card.querySelector('.parse').innerHTML=d.parse?'<tr><th>Parsed field</th><th>Claude</th><th>Code</th></tr>'+d.parse.map(([n,l,e,g])=>
      `<tr><th>${{l}}</th><td>${{f(e)}}</td><td class="${{e===null?'':(e===g?'y':'n')}}">${{f(g)}}${{e===null?'':(e===g?' ✓':' ✗')}}</td></tr>`).join(''):
      '<tr><td>Parser not scored for this photo (multi-drug or duplicate).</td></tr>';
    card.querySelector('.meds').innerHTML='<h4>What the app would tell the user</h4><ul>'+d.meds.map(m=>`<li>${{m.replace(/[<&]/g,x=>x=='<'?'&lt;':'&amp;')}}</li>`).join('')+'</ul>';
  }});
}}
const sel=document.getElementById('eng');
try{{const v=localStorage.getItem('eng');if(v&&L[v])sel.value=v}}catch(e){{}}
sel.onchange=()=>show(sel.value); show(sel.value);
</script></body></html>"""
(rep / "index.html").write_text(page, encoding="utf-8")
print("WROTE", rep / "index.html")
