"""Check source_data/fig5c_liver_paired_change.csv against its aggregate, the report tables and fig5c_liver.csv.

1. Columns and slots are the pinned lists, and every row names one file, key and SHA-256.
2. The SHA-256 of the named file equals source_sha256, and every value cell equals, as text, the repr of the
   value at source_key in that file. Empty cells are exactly the ones that do not apply.
3. The report tables effects.tsv and base_references.tsv give the same numbers.
4. Holm step-down recomputed from p_unadjusted over the four positions gives p_holm.
5. The two extended rows equal the Liver tests added rows of fig5c_liver.csv, the table Fig. 6c draws.
6. Each paired change equals the extended minus the base coefficient to 1e-12.

Prints one line per failure and ends with FAILURES n. Exit status is 1 when n > 0.
Run with python extract/check_fig5c_liver_paired.py [--dir DIR]
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
SD = Path(ap.parse_args().dir)
COLS = ["row", "slot", "profile", "quantity", "estimate_log", "ci_low_log", "ci_high_log", "estimate_pct", "ci_low_pct",
        "ci_high_pct", "interval_level", "p_unadjusted", "p_holm", "n", "design_df", "unit_log", "unit_pct",
        "source_file", "source_key", "source_sha256"]
SLOTS = ["bran_base", "raw_base", "bran_extended", "raw_extended", "bran_change", "raw_change"]
FIELD = {  # Aggregate field of each column, per kind of row
    "base": {"estimate_log": "log_coefficient", "estimate_pct": "percent_difference"},
    "extended": {"estimate_log": "log_coefficient", "ci_low_log": "ci98_75_low_log", "ci_high_log": "ci98_75_high_log",
                 "estimate_pct": "percent_difference", "ci_low_pct": "ci98_75_low_percent_difference",
                 "ci_high_pct": "ci98_75_high_percent_difference", "p_unadjusted": "p_unadjusted", "p_holm": "p_holm",
                 "n": "n", "design_df": "df"},
    "change": {"estimate_log": "log_coefficient_change", "ci_low_log": "ci98_75_low_log_change",
               "ci_high_log": "ci98_75_high_log_change", "p_unadjusted": "p_unadjusted", "p_holm": "p_holm",
               "n": "n", "design_df": "df"},
}
VALUE_COLS = ["estimate_log", "ci_low_log", "ci_high_log", "estimate_pct", "ci_low_pct", "ci_high_pct",
              "p_unadjusted", "p_holm", "n", "design_df"]
fails = []


def report(ok, msg):
    if not ok:
        fails.append(msg)
        print("FAIL", msg)


def walk(d, key):
    for part in key.split("/"):
        d = d[int(part)] if isinstance(d, list) else d[part]
    return d


def text(x):
    return repr(x) if isinstance(x, float) else str(x)


def tsv(p):
    lines = p.read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return {r["slot"]: r for r in (dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln)}


path = SD / "fig5c_liver_paired_change.csv"
raw_csv = path.read_bytes()
report(b"\r\n" not in raw_csv, "line endings are LF")
with open(path, newline="", encoding="utf-8") as fh:
    rd = csv.DictReader(fh)
    rows = list(rd)
    report(rd.fieldnames == COLS, f"columns {rd.fieldnames}")
report([r["slot"] for r in rows] == SLOTS, f"slots {[r['slot'] for r in rows]}")
report([r["row"] for r in rows] == [str(i) for i in range(1, len(SLOTS) + 1)], "row numbers")

aggs = {}
for r in rows:
    for c in ("source_file", "source_key", "source_sha256"):
        report(r[c] != "", f"{r['slot']} {c} empty")
    p = ROOT / r["source_file"]
    if p not in aggs:
        b = p.read_bytes()
        aggs[p] = (hashlib.sha256(b).hexdigest(), json.loads(b))
    sha, agg = aggs[p]
    report(sha == r["source_sha256"], f"{r['slot']} sha256 of {r['source_file']}")
    report(agg["patient_content_emitted"] is False, f"{r['slot']} aggregate patient_content_emitted")
    node = walk(agg, r["source_key"])
    kind = r["slot"].split("_", 1)[1]
    fmap = FIELD[kind]
    for c in VALUE_COLS:
        if c in fmap:
            report(r[c] == text(node[fmap[c]]), f"{r['slot']} {c} {r[c]} against {fmap[c]} {text(node[fmap[c]])}")
        else:
            report(r[c] == "", f"{r['slot']} {c} should be empty")
    report(r["interval_level"] == ("" if kind == "base" else text(walk(agg, "analysis/interval_percent"))), f"{r['slot']} interval_level")
    if kind != "base":
        report(walk(agg, "analysis/family_size") == 4, "family size 4")

# report tables
d123 = ROOT / "BRAN_LIVER_MARKER_D123_REPORT_V1"
eff, base = tsv(d123 / "effects.tsv"), tsv(d123 / "base_references.tsv")
by = {r["slot"]: r for r in rows}
for s in ("bran_base", "raw_base"):
    report(float(base[s]["point_log_coefficient"]) == float(by[s]["estimate_log"]), f"{s} log against base_references.tsv")
    report(float(base[s]["point_percent_difference"]) == float(by[s]["estimate_pct"]), f"{s} percent against base_references.tsv")
for s in ("bran_extended", "raw_extended", "bran_change", "raw_change"):
    for c, t in (("estimate_log", "estimate_log_coefficient"), ("ci_low_log", "ci_98_75_low_log"), ("ci_high_log", "ci_98_75_high_log"),
                 ("p_unadjusted", "p_unadjusted"), ("p_holm", "p_holm")):
        report(float(eff[s][t]) == float(by[s][c]), f"{s} {c} against effects.tsv")
    report(eff[s]["n"] == by[s]["n"] and eff[s]["design_df"] == by[s]["design_df"], f"{s} n and df against effects.tsv")

# Holm step-down over the four positions
fam = ["bran_extended", "raw_extended", "bran_change", "raw_change"]
order = sorted(fam, key=lambda s: float(by[s]["p_unadjusted"]))
running = 0.0
for k, s in enumerate(order):
    running = max(running, min(1.0, (len(fam) - k) * float(by[s]["p_unadjusted"])))
    report(abs(running - float(by[s]["p_holm"])) < 1e-15, f"{s} Holm {running} against {by[s]['p_holm']}")

# drawn table
with open(SD / "fig5c_liver.csv", newline="", encoding="utf-8") as fh:
    drawn = {r["slot"]: r for r in csv.DictReader(fh)}
for s in ("bran_extended", "raw_extended"):
    for c, t in (("estimate_pct", "pct_difference"), ("ci_low_pct", "ci_low"), ("ci_high_pct", "ci_high")):
        report(drawn[s][t] == by[s][c], f"{s} {c} against fig5c_liver.csv {t}")
    report(drawn[s]["source_sha256"] == by[s]["source_sha256"], f"{s} same aggregate as fig5c_liver.csv")

for p in ("bran", "raw"):
    d = float(by[f"{p}_extended"]["estimate_log"]) - float(by[f"{p}_base"]["estimate_log"])
    report(abs(d - float(by[f"{p}_change"]["estimate_log"])) < 1e-12, f"{p} change equals extended minus base")

print(f"FAILURES {len(fails)}")
sys.exit(1 if fails else 0)
