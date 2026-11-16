"""Read gt.json (answer keys) for score.py and build_report.py.

gt.json v2 (2026-11-11): one entry per photo with "drugs"; each drug has
  printed  - text copied exactly as printed (scored against OCR output)
  ticked   - labels of the boxes marked with a V (null if the bag has no tick boxes)
  meaning  - unified values (scored against the parser)
See GT_RULES.zh-TW.md. The old flat format (v1) is still accepted.
"""
import json
from pathlib import Path

CORE = ["en", "zh", "freq", "timing", "dose", "total", "days"]  # headline score (same as v1)
EXTRA = ["generic", "strength"]  # scored and reported separately


def flatten(g):
    """v2 photo entry -> v1-style dict: each printed field = unique strings over all drugs."""
    if "drugs" not in g:
        return dict(g)
    out = {k: g[k] for k in ("layout", "dup_of", "checked", "note") if k in g}
    for d in g["drugs"]:
        for f, vals in d["printed"].items():
            lst = out.setdefault(f, [])
            lst += [v for v in vals if v not in lst]
    out["_v2"] = g
    return out


def load_flat(path):
    """{stem: (file name, flat entry)} in file order."""
    gt = json.load(open(path, encoding="utf-8"))
    return {Path(k).stem: (k, flatten(v)) for k, v in gt.items()}


def expect(g):
    """Parser target (times_per_day, dose_amount, meal_relation, days) for single-drug, non-duplicate photos.
    meal_relation follows the demo parser: before/after/with, or 'bedtime' when bedtime is the only slot."""
    v2 = g.get("_v2")
    if not v2 or g.get("dup_of") or len(v2["drugs"]) != 1:
        return None
    m = v2["drugs"][0]["meaning"]
    meal = m["meal"] or ("bedtime" if m["slots"] == ["bedtime"] else None)
    return (m["times_per_day"], m["dose_amount"], meal, m["days"])


def expect_table(flat_by_stem):
    return {s: e for s, g in flat_by_stem.items() if (e := expect(g)) is not None}
