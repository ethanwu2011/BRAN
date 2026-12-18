"""Write source_data/fig5c_liver.csv for Fig. 6c (liver stiffness in NHANES).

Percent difference in conditional geometric mean liver stiffness per SD of the
frozen BRAN profile and of the matched raw-measurement profile, in the August
2021 to August 2023 NHANES test cycle.

  Base adjustment    D121 run aggregate, effects/effects/bran_stiffness and raw_stiffness
  Liver tests added  D123 run aggregate (post hoc, platelet count, albumin and bilirubin added
                     to the adjustment set), analysis/effects/bran_extended and raw_extended

Intervals are 98.75% intervals, the four-test Holm family of each run
(1 - 0.05 / 4). Both aggregates record interval_percent 98.75, and the CSV
carries that level in its interval_level column. The report tables
(D121 REPORT_V3/effects.tsv and D123 REPORT_V1/effects.tsv, AG17 and AG18 of
the release provenance) print the same numbers, and the script checks that
every value equals them exactly.

All numbers are read at full precision.

Run with python extract/extract_fig5c_liver.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D121 = ROOT / "BRAN_LIVER_STIFFNESS_D121_ATTEMPT1" / "aggregate.json"
D121_REPORT = ROOT / "BRAN_LIVER_STIFFNESS_D121_REPORT_V3" / "effects.tsv"
D123 = ROOT / "BRAN_LIVER_MARKER_D123_ATTEMPT1" / "aggregate.json"
D123_REPORT = ROOT / "BRAN_LIVER_MARKER_D123_REPORT_V1" / "effects.tsv"

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)


def load(p):
    raw = p.read_bytes()
    return str(p.relative_to(ROOT)), hashlib.sha256(raw).hexdigest(), json.loads(raw)


def tsv(p):
    lines = p.read_text().splitlines()
    head = lines[0].split("\t")
    return {r["slot"]: r for r in (dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln)}


f121, s121, a121 = load(D121)
f123, s123, a123 = load(D123)
for a in (a121, a123):
    assert a["patient_content_emitted"] is False and a["encoder_updated"] is False
e121, e123 = a121["effects"], a123["analysis"]
assert e121["interval_percent"] == 98.75 == e123["interval_percent"]
assert e121["family_size"] == 4 == e123["family_size"]
r121, r123 = tsv(D121_REPORT), tsv(D123_REPORT)

SPEC = [("Base adjustment", "BRAN", f121, s121, e121["effects"], r121, "bran_stiffness", "effects/effects/bran_stiffness"),
        ("Base adjustment", "Raw measurements", f121, s121, e121["effects"], r121, "raw_stiffness",
         "effects/effects/raw_stiffness"),
        ("Liver tests added", "BRAN", f123, s123, e123["effects"], r123, "bran_extended", "analysis/effects/bran_extended"),
        ("Liver tests added", "Raw measurements", f123, s123, e123["effects"], r123, "raw_extended",
         "analysis/effects/raw_extended")]
rows = []
for adjustment, profile, sf, ss, effects, report, slot, key in SPEC:
    e = effects[slot]
    assert e["status"] == "supported", slot
    est, lo, hi = e["percent_difference"], e["ci98_75_low_percent_difference"], e["ci98_75_high_percent_difference"]
    assert lo < est < hi, slot
    r = report[slot]
    assert r["status"] == "supported"
    if "estimate_percent_difference" in r:
        want = (r["estimate_percent_difference"], r["ci_98_75_low_percent_difference"], r["ci_98_75_high_percent_difference"])
    else:
        want = (r["estimate"], r["ci_98_75_low"], r["ci_98_75_high"])
    assert tuple(float(x) for x in want) == (est, lo, hi), (slot, want)
    rows.append(dict(adjustment=adjustment, profile=profile, pct_difference=repr(est), ci_low=repr(lo), ci_high=repr(hi),
                     interval_level=98.75, slot=slot,
                     unit="percent difference in conditional geometric mean liver stiffness per profile SD",
                     source_file=sf, source_key=key, source_sha256=ss))

out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "fig5c_liver.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out_dir / "fig5c_liver.csv", len(rows), "rows")
