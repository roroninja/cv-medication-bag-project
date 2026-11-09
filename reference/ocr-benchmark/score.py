"""Score OCR output against gt.json. Run with venv-rapid. argv: bench_dir demo_dir"""
import csv, json, random, re, statistics as st, sys, unicodedata
from pathlib import Path
from opencc import OpenCC

sys.stdout.reconfigure(encoding="utf-8")
b, demo = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(demo))
from core import parser as P  # noqa: E402  (the demo's real rule parser)

cc = OpenCC("s2t")
gt = json.load(open(b / "gt.json", encoding="utf-8"))
gts = {Path(k).stem: v for k, v in gt.items()}
FIELDS = ["en", "zh", "freq", "timing", "dose", "total", "days"]
CFG = ["paddle_v5_cht_team", "paddle_v3_cht", "paddle_v5det_v3chtrec", "paddle_v5_mobile", "rapidocr_default", "easyocr_cht"]
VARS = ["clean", "blur", "dim", "skew"]
PUNCT = re.compile(r"[\s,，、。:：;；/\\()（）\[\]【】「」<>\"'`~_|★※#*]+")


def norm(s, s2t=True):
    s = unicodedata.normalize("NFKC", s)
    if s2t:
        s = cc.convert(s)
    s = s.replace("鍵", "錠") if False else s
    return PUNCT.sub("", s).upper()


def rows(items):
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


def sellers(p, t):
    prev = [0] * (len(t) + 1)
    for i in range(1, len(p) + 1):
        cur = [i] + [0] * len(t)
        for j in range(1, len(t) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (p[i - 1] != t[j - 1]))
        prev = cur
    return min(prev)


def load(cfg, v):
    f = b / "out" / f"{cfg}__{v}.json"
    return json.load(open(f, encoding="utf-8")) if f.exists() else None


def image_score(items, g, s2t=True):
    rs = rows(items)
    hay = norm("".join(rs), s2t)
    lines = [norm(i["t"], s2t) for i in items]
    hits, sims, byf = [], [], {}
    for f in FIELDS:
        for k in g.get(f, []):
            n = norm(k, True)
            ok = n in hay or any(n in l for l in lines)
            hits.append(ok); byf.setdefault(f, []).append(ok)
            sims.append(max(0.0, 1 - sellers(n, hay) / len(n)) if hay else 0.0)
    return hits, sims, byf


def boot(vals, n=2000):
    random.seed(0)
    ms = sorted(st.mean(random.choices(vals, k=len(vals))) for _ in range(n))
    return ms[int(.025 * n)], ms[int(.975 * n)]


summary, per_image, skip = [], {}, {k for k, v in gts.items() if v.get("dup_of")}
for cfg in CFG:
    for v in VARS:
        d = load(cfg, v)
        if d is None:
            continue
        H, Hraw, S, F, secs, errs, img = [], [], [], {}, [], 0, {}
        for i, (stem, r) in enumerate(d.items()):
            g = gts[stem]
            errs += bool(r.get("err"))
            if i:
                secs.append(r["sec"])
            if stem in skip:
                continue
            h, s, byf = image_score(r["items"], g)
            hr, _, _ = image_score(r["items"], g, s2t=False)
            H += h; Hraw += hr; S += s
            img[stem] = sum(h) / len(h)
            for f, x in byf.items():
                F.setdefault(f, []).extend(x)
        per_image[(cfg, v)] = img
        lo, hi = boot(list(img.values()))
        summary.append(dict(cfg=cfg, variant=v, n_images=len(img), n_items=len(H),
                            hit_s2t=round(sum(H) / len(H), 4), hit_raw=round(sum(Hraw) / len(Hraw), 4),
                            sim=round(st.mean(S), 4), img_lo=round(lo, 3), img_hi=round(hi, 3),
                            sec_median=round(st.median(secs), 2) if secs else None, errors=errs,
                            **{f"f_{k}": round(sum(x) / len(x), 3) for k, x in F.items()}))

keys = list(dict.fromkeys(k for r in summary for k in r))
with open(b / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(summary)
print(f"{'config':24s}{'var':6s}{'hit+s2t':>8s}{'raw':>7s}{'sim':>7s}{'95%CI':>14s}{'sec':>7s} err | en zh freq tim dose tot days")
for r in summary:
    print(f"{r['cfg']:24s}{r['variant']:6s}{r['hit_s2t']:8.3f}{r['hit_raw']:7.3f}{r['sim']:7.3f}  [{r['img_lo']:.2f},{r['img_hi']:.2f}]{(r['sec_median'] or 0):7.2f} {r['errors']:3d} | "
          + " ".join(f"{r.get('f_'+k, 0):.2f}" for k in FIELDS))

# paired comparison on clean + overall against the team's configuration
base = "paddle_v5_cht_team"
print("\nPaired per-image vs team config (wins/ties/losses)")
for cfg in CFG:
    if cfg == base:
        continue
    for v in VARS:
        a, c = per_image.get((base, v)), per_image.get((cfg, v))
        if a and c:
            d = [c[k] - a[k] for k in a]
            print(f"{cfg:24s}{v:6s} W{sum(x > 0 for x in d):3d} T{sum(x == 0 for x in d):3d} L{sum(x < 0 for x in d):3d} mean_diff {st.mean(d):+.3f}")

# End-to-end: feed OCR rows into the demo's actual rule parser, with and without s2t.
print("\nDemo parser end-to-end on clean images (first med only; multi-drug 015 excluded)")
FMAP = {"times_per_day": lambda g: None}
EXPECT = {  # times_per_day, dose_amount, meal_relation, days
 "001": (None, 1, "bedtime", 28), "002": (1, .5, "after", 30), "003": (2, 1, "after", 21), "004": (2, 1, "after", 28),
 "005": (1, 1, "after", 28), "006": (1, .5, "after", 30), "007": (3, 1, "after", 21), "008": (2, 1, "after", 28),
 "009": (2, 1, None, 7), "010": (None, 1, "after", 1), "011": (2, 1, None, 5), "012": (1, 1, "bedtime", 7),
 "013": (2, 1, "after", 7), "014": (3, 1, "after", None), "016": (2, None, "after", 28), "017": (1, None, "bedtime", 28),
 "018": (4, None, "after", 28), "019": (3, None, "after", 28), "020": (None, 1, None, 1), "022": (1, 1, "bedtime", 21),
 "023": (1, 2, "bedtime", 8), "415E4D54-7A42-4456-B27F-36EC1EC26967": (4, 1, "after", 16),
 "8941BE78-0AD3-4060-A3BF-A926D2A5E491": (1, 1, None, 30), "BD40B317-D27E-4F4B-A573-CE0E914F87BF": (1, 1, "after", 30),
 "EF343937-9026-4AE1-9AE1-F1DC16CE288B": (4, 1, None, 28)}
NAMES = ["times_per_day", "dose_amount", "meal_relation", "days"]
for cfg in CFG:
    d = load(cfg, "clean")
    if d is None or not all(k in d for k in EXPECT):
        continue
    for label, conv in (("raw", lambda s: s), ("s2t", cc.convert)):
        ok = {n: [] for n in NAMES}
        for stem, exp in EXPECT.items():
            rs = [conv(x) for x in rows(d[stem]["items"])]
            seg = "\n".join(rs)
            # score fields on the whole page so drug-row segmentation does not mask OCR effects
            tpd, slots, hrs, prn = P.find_frequency(seg)
            got = dict(times_per_day=tpd, dose_amount=P.find_dose(seg)[0], meal_relation=P.find_meal(seg), days=P.find_days(seg))
            for n, e in zip(NAMES, exp):
                if e is not None:
                    ok[n].append(got[n] == e)
        allv = [x for v in ok.values() for x in v]
        print(f"{cfg:24s}{label:4s} all={sum(allv)/len(allv):.3f} " + " ".join(f"{n}={sum(v)/len(v):.2f}" for n, v in ok.items()))
