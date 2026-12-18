#!/usr/bin/env python3
"""Source data for Extended Data Figure 2, the forest plot of BRAN minus comparator.

Reads files in ../aggregates and, for the retina-only row, the native versus
foundation-model aggregate (AG03) at its path in the project, and writes
../source_data/ed2_paired_auroc_difference.csv (or the same name in --out-dir).
Values are copied at full precision. Nothing is rounded. Every row carries the
SHA-256 of the file it names in source_file.
Run with python extract/extract_ed2.py [--out-dir DIR]
"""
import argparse
import hashlib
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "aggregates"
_ap = argparse.ArgumentParser()
_ap.add_argument("--out-dir", default=str(ROOT / "source_data"))
OUT = Path(_ap.parse_args().out_dir) / "ed2_paired_auroc_difference.csv"

CORE_FILE = "core_claims.json"
FIG5_FILE = "missing_and_external_fig5_source_data.json"
TEXT_FILE = "manuscript_text_with_old_numbering.md"

core = json.loads((AGG / CORE_FILE).read_text(encoding="utf-8"))
fig5 = json.loads((AGG / FIG5_FILE).read_text(encoding="utf-8"))
text = (AGG / TEXT_FILE).read_text(encoding="utf-8")
# SHA-256 of every file a row names in source_file. Files in ../aggregates are named by
# their bare file name, the AG03 aggregate by its path from the project root.
SHA = {name: hashlib.sha256((AGG / name).read_bytes()).hexdigest() for name in (CORE_FILE, FIG5_FILE)}

FULL = "full precision"
rows = []


def add(group, label, estimate, ci_low, ci_high, decimals, source_file, source_key, precision=FULL):
    rows.append(
        {
            "group": group,
            "label": label,
            "estimate": estimate,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "decimals_printed": decimals,
            "precision": precision,
            "source_file": source_file,
            "source_key": source_key,
        }
    )


def panel_rows(letter):
    panel = fig5["panels"][letter]
    return [dict(zip(panel["columns"], r)) for r in panel["rows"]]


def one(records, **where):
    hits = [r for r in records if all(r[k] == v for k, v in where.items())]
    assert len(hits) == 1, (where, len(hits))
    return hits[0]


# Detection. BRAN embedding readout minus each comparator, 26 conditions, AI-READI development folds.
paired = core["foundation_comparisons"]["paired_combined_minus_arm"]
detection = [
    ("labrador_clinical_age", "Best single-modality foundation model (Labrador)"),
    ("raw_clinical_age", "Raw clinical values plus age"),
    ("visionfm_last4_pca64_clinical_age", "Best logistic combined model (VisionFM PCA-64)"),
    ("mlp_dinov3_generic_clinical_age", "Best perceptron combined model (DINOv3)"),
]
for arm, label in detection:
    x = paired[arm]
    add("Detection", label, x["delta"], x["ci95"][0], x["ci95"][1], 4, CORE_FILE,
        f"foundation_comparisons.paired_combined_minus_arm.{arm}")

# Missing fields. Native heads minus each comparator, mean over five removal patterns.
d = panel_rows("d")
missing = [
    ("GBM", "Gradient boosting, five-pattern mean"),
    ("LATE_FUSION", "Late fusion, five-pattern mean"),
]
for arm, label in missing:
    x = one(d, quantity="BRAN minus comparator, paired", arm_or_comparator=arm, pattern="mean")
    add("Missing fields", label, x["estimate"], x["ci95_low"], x["ci95_high"], 4, FIG5_FILE,
        f"panels.d.rows quantity=BRAN minus comparator, paired arm_or_comparator={arm} pattern=mean")

# Retina only. BRAN retinal-only embedding minus VisionFM, both with age.
# Read from the native versus foundation-model aggregate (AG03), which core_claims.json copies.
# The prespecified eye-alone family of AG03 stores the paired macro AUROC difference
# bran_retinal_state minus visionfm_last4_age with its 95% percentile interval from the shared
# participant bootstrap (1,000 draws paired within outer folds, seed 91501), under
# results/families/eye_alone_bran_retinal_minus_fm_age/macro/paired_differences/visionfm_last4_age.
# The estimate below must equal the difference of the two macro AUROCs that core_claims.json
# holds, and the Extended Data Fig. 1 legend quote must equal the aggregate interval rounded half
# up to three decimals with the sign reversed. Both are checked.
AG03 = ROOT.parent / "BRAN_OVERNIGHT_2026-10-01" / "native_vs_fm" / "runs" / "execute_attempt3" / "aggregate.json"
AG03_FILE = str(AG03.relative_to(ROOT.parent))
ag03_raw = AG03.read_bytes()
ag03 = json.loads(ag03_raw)
SHA[AG03_FILE] = hashlib.sha256(ag03_raw).hexdigest()
assert ag03["patient_level_output_emitted"] is False and ag03["bootstrap_draws_emitted"] is False
assert ag03["results"]["bootstrap"]["draws"] == 1000 and ag03["results"]["bootstrap"]["seed"] == 91501
eye_alone = ag03["results"]["families"]["eye_alone_bran_retinal_minus_fm_age"]
assert eye_alone["reference"] == "bran_retinal_state" and eye_alone["status"] == "prespecified_eye_alone"
retina = eye_alone["macro"]["paired_differences"]["visionfm_last4_age"]
arms = core["foundation_comparisons"]["macro_arms"]
assert retina["delta"] == arms["bran_retinal_state"]["auroc"] - arms["visionfm_last4_age"]["auroc"]
quote = re.search(
    r"RETFound-Green, DINOv3 and VisionFM scored above BRAN\\?'s retinal-only embedding "
    r"\(([0-9.]+)\) by ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\), ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\) "
    r"and ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\)",
    text,
)
assert quote, "retina-only sentence not found in the manuscript text"


def half_up3(v):
    return Decimal(repr(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


quoted = tuple(Decimal(quote.group(i)) for i in (8, 9, 10))
assert quoted == (half_up3(-retina["delta"]), half_up3(-retina["ci95"][1]), half_up3(-retina["ci95"][0])), quoted
add("Retina only", "Best retinal foundation model (VisionFM)", retina["delta"], retina["ci95"][0], retina["ci95"][1], 3,
    AG03_FILE,
    "results.families.eye_alone_bran_retinal_minus_fm_age.macro.paired_differences.visionfm_last4_age")

# KNHANES 2024. Survey-weighted macro AUROC, mean over three input patterns.
# The aggregate records these intervals as survey bootstrap intervals (interval_method).
e = panel_rows("e")
knhanes = [
    ("raw_gbm_masktrained", "Mask-trained gradient boosting", 4),
    ("raw_logistic_masktrained", "Mask-trained logistic regression", 3),
]
for arm, label, decimals in knhanes:
    x = one(e, block="BRAN minus comparator, three-pattern mean", arm_or_comparator=arm, pattern="mean3")
    assert x["interval_method"] == "PSU bootstrap percentile", (arm, x["interval_method"])
    add("KNHANES 2024", label, x["estimate"], x["ci95_low"], x["ci95_high"], decimals, FIG5_FILE,
        f"panels.e.rows block=BRAN minus comparator, three-pattern mean arm_or_comparator={arm} pattern=mean3")

# INSPIRE. Postoperative mortality AUROC, interval adjusted for two comparisons (interval_type).
f = panel_rows("f")
x = one(f, quantity="BRAN + context minus comparator", row="vs blood tests + context")
assert x["interval_type"] == "adjusted for two comparisons", x["interval_type"]
add("INSPIRE", "Raw blood tests plus context", x["estimate"], x["ci95_low"], x["ci95_high"], 3, FIG5_FILE,
    "panels.f.rows quantity=BRAN + context minus comparator row=vs blood tests + context")

table = pd.DataFrame(rows)
table.insert(0, "row", range(1, len(table) + 1))
table["excludes_zero"] = (table["ci_low"] > 0) | (table["ci_high"] < 0)
table["interval_vs_zero"] = "includes zero"
table.loc[table["ci_low"] > 0, "interval_vs_zero"] = "above zero"
table.loc[table["ci_high"] < 0, "interval_vs_zero"] = "below zero"
table["source_sha256"] = table["source_file"].map(SHA)
assert table["source_sha256"].notna().all(), "a row names a file without a recorded SHA-256"
table = table[
    ["row", "group", "label", "estimate", "ci_low", "ci_high", "excludes_zero", "interval_vs_zero",
     "decimals_printed", "precision", "source_file", "source_key", "source_sha256"]
]

OUT.parent.mkdir(exist_ok=True)
table.to_csv(OUT, index=False)
print(f"wrote {OUT} ({len(table)} rows)")
print(table[["row", "group", "label", "estimate", "ci_low", "ci_high", "interval_vs_zero"]].to_string(index=False))
