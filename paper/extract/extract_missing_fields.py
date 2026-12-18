"""Write the two Source Data CSVs of Fig. 3 (detection as clinical fields are removed).

missing_fields_auroc.csv             Fig. 3a, 26-condition macro AUROC of BRAN and four comparators with
                                     0%, 25%, 50% and 75% of clinical fields removed
missing_fields_paired_difference.csv Fig. 3b, BRAN minus each comparator, paired, mean over the five
                                     prespecified removal patterns

Values are read at full precision from the aggregate of the
missing-field analysis (AG05, patient_level_output_emitted, predictions_emitted
and bootstrap_draws_emitted all False). Intervals are 95% percentile intervals
from 1,000 participant bootstrap draws paired within outer fold (seed 98551),
as the run protocol records. The script checks that the protocol file next to
the aggregate is the one whose SHA-256 the aggregate records.

The pattern names of the aggregate map to the percent of clinical fields
removed as available = 0, clinical_drop25 = 25, clinical_drop50 = 50 and
clinical_drop75 = 75. The locked October Source Data (IF6, panel b) stores the
same mapping and the same arm labels for rows that name this aggregate by
SHA-256, and the script checks every value against it.

Run with python extract/extract_missing_fields.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "missingness_baselines" / "results" / "attempt1"
AGG = RUN / "aggregate.json"
PROTOCOL = RUN / "protocol.json"
IF6 = ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "aggregates" / "missing_and_external_fig5_source_data.json"

ARMS = [("BRAN", "BRAN"), ("GBM", "Gradient boosting"), ("MICE_LR", "MICE"), ("MEDIAN_LR", "Median imputation"),
        ("LATE_FUSION", "Late fusion")]
PATTERNS = [("available", 0), ("clinical_drop25", 25), ("clinical_drop50", 50), ("clinical_drop75", 75)]
CONTRASTS = ["GBM", "MICE_LR", "MEDIAN_LR", "LATE_FUSION"]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
for k in ("patient_level_output_emitted", "predictions_emitted", "bootstrap_draws_emitted", "embeddings_or_states_emitted"):
    assert d[k] is False, k
assert d["status"] == "completed" and d["reference_pattern"] == "available"
assert d["arms"] == [a for a, _ in ARMS], d["arms"]
proto_raw = PROTOCOL.read_bytes()
assert hashlib.sha256(proto_raw).hexdigest() == d["protocol_sha256"], "protocol.json is not the recorded protocol"
boot = json.loads(proto_raw)["parameters"]["bootstrap"]
assert boot["draws"] == 1000 and boot["ci"] == 0.95, boot
SRC = str(AGG.relative_to(ROOT))
COMMON = dict(bootstrap_draws=boot["draws"], bootstrap_seed=boot["seed"])

rows_a = []
for arm, label in ARMS:
    for pattern, pct in PATTERNS:
        assert pattern in d["patterns"]
        prof = d["profiles"][pattern]
        assert prof["complete_26_panel"] is True and prof["macro"]["status"] == "supported", pattern
        m = prof["macro"]["arms"][arm]
        lo, hi = m["ci95"]
        assert lo < m["auroc"] < hi, (arm, pattern)
        rows_a.append(dict(method=label, fields_removed_pct=pct, macro_auroc=repr(m["auroc"]), ci95_low=repr(lo),
                           ci95_high=repr(hi), arm_key=arm, pattern_key=pattern, n_conditions=len(d["endpoint_names"]),
                           **COMMON, source_file=SRC, source_key=f"profiles/{pattern}/macro/arms/{arm}",
                           source_sha256=sha))

five = d["five_pattern"]
assert five["status"] == "supported" and five["complete_26_panel"] is True and five["endpoint_count"] == 26
assert sorted(five["patterns"]) == sorted(d["primary_patterns"]) and len(d["primary_patterns"]) == 5
rows_d = []
for arm in CONTRASTS:
    c = five["summary"]["contrasts"][f"BRAN_minus_{arm}"]
    lo, hi = c["ci95"]
    assert lo < c["delta"] < hi, arm
    rows_d.append(dict(comparator=dict(ARMS)[arm], estimate=repr(c["delta"]), ci95_low=repr(lo), ci95_high=repr(hi),
                       contrast_key=f"BRAN_minus_{arm}", patterns="; ".join(d["primary_patterns"]),
                       n_conditions=five["endpoint_count"], **COMMON, source_file=SRC,
                       source_key=f"five_pattern/summary/contrasts/BRAN_minus_{arm}", source_sha256=sha))
# The primary contrast of the run is the gradient boosting row.
assert d["primary"]["contrast"] == "BRAN_minus_GBM" and d["primary"]["delta"] == float(rows_d[0]["estimate"])

# Cross-check against the locked October Source Data, rows that name this aggregate.
if6 = json.loads(IF6.read_text())
for letter in ("b", "d"):
    for r in if6["panels"][letter]["rows"]:
        r = dict(zip(if6["panels"][letter]["columns"], r))
        assert r["source"] == SRC and r["source_sha256"] == sha, (letter, r["source"])
pb = [dict(zip(if6["panels"]["b"]["columns"], r)) for r in if6["panels"]["b"]["rows"]]
for row in rows_a:
    hit = [r for r in pb if r["arm"] == row["arm_key"] and r["pattern"] == row["pattern_key"]]
    assert len(hit) == 1, (row["arm_key"], row["pattern_key"])
    h = hit[0]
    assert h["arm_label"] == row["method"] and h["clinical_fields_withheld_pct"] == row["fields_removed_pct"]
    assert (h["macro_auroc"], h["ci95_low"], h["ci95_high"]) == tuple(float(row[k]) for k in ("macro_auroc", "ci95_low", "ci95_high"))
pd_ = [dict(zip(if6["panels"]["d"]["columns"], r)) for r in if6["panels"]["d"]["rows"]]
for row, arm in zip(rows_d, CONTRASTS):
    hit = [r for r in pd_ if r["quantity"] == "BRAN minus comparator, paired" and r["pattern"] == "mean"
           and r["arm_or_comparator"] == arm]
    assert len(hit) == 1, arm
    assert (hit[0]["estimate"], hit[0]["ci95_low"], hit[0]["ci95_high"]) == tuple(float(row[k]) for k in ("estimate", "ci95_low", "ci95_high"))

out_dir.mkdir(parents=True, exist_ok=True)
for name, rows in (("missing_fields_auroc.csv", rows_a), ("missing_fields_paired_difference.csv", rows_d)):
    with open(out_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_dir / name, len(rows), "rows")
print("source sha256", sha[:12])
