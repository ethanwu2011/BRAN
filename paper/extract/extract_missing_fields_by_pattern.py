"""Write missing_fields_paired_by_pattern.csv, Fig. 3 Source Data for the paired contrasts of each pattern.

missing_fields_paired_difference.csv holds only the five-pattern means that Fig. 3b draws. The Results
also print the paired contrasts with all inputs available and with the retina removed, and the
Discussion summarizes the contrasts with late fusion in the clinical-removal patterns. This file holds
BRAN minus each comparator, paired, for the reference pattern (available, 0% of clinical fields removed)
and for each of the five prespecified removal patterns, so every printed contrast is in Source Data.

Values are read at full precision from the aggregate of the missing-field analysis
(AG05, keys profiles/<pattern>/macro/contrasts/BRAN_minus_<arm>). Intervals are 95% percentile intervals
from 1,000 participant bootstrap draws paired within outer fold, as the run protocol records, and are not
adjusted for multiplicity. The script checks that each value equals
  - five_pattern/patterns/<pattern>/contrasts in the same aggregate, for the five removal patterns, and
  - the locked October Source Data (IF6) panel c rows (profile available and no_retina) and panel d rows
    (each removal pattern), which name this aggregate by SHA-256.
Nothing is rounded or recomputed.

Run with python extract/extract_missing_fields_by_pattern.py [--out-dir DIR]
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

COMPARATORS = [("GBM", "Gradient boosting"), ("MICE_LR", "MICE"), ("MEDIAN_LR", "Median imputation"),
               ("LATE_FUSION", "Late fusion")]
PATTERNS = [("available", "All inputs", "reference"), ("clinical_drop25", "25% of clinical fields removed", "primary"),
            ("clinical_drop50", "50% of clinical fields removed", "primary"),
            ("clinical_drop75", "75% of clinical fields removed", "primary"),
            ("no_retina", "Retina removed", "primary"),
            ("all_clinical_hidden", "All clinical measurements removed", "primary")]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
for k in ("patient_level_output_emitted", "predictions_emitted", "bootstrap_draws_emitted", "embeddings_or_states_emitted"):
    assert d[k] is False, k
assert d["status"] == "completed" and d["reference_pattern"] == "available"
assert sorted(p for p, _, role in PATTERNS if role == "primary") == sorted(d["primary_patterns"])
proto_raw = PROTOCOL.read_bytes()
assert hashlib.sha256(proto_raw).hexdigest() == d["protocol_sha256"], "protocol.json is not the recorded protocol"
boot = json.loads(proto_raw)["parameters"]["bootstrap"]
assert boot["draws"] == 1000 and boot["ci"] == 0.95, boot
SRC = str(AGG.relative_to(ROOT))

if6 = json.loads(IF6.read_text())
pc = [dict(zip(if6["panels"]["c"]["columns"], r)) for r in if6["panels"]["c"]["rows"]]
pd_ = [dict(zip(if6["panels"]["d"]["columns"], r)) for r in if6["panels"]["d"]["rows"]]
for r in pc + pd_:
    assert r["source"] == SRC and r["source_sha256"] == sha, r["source"]

rows = []
n_if6 = n_five = 0
for order, (pattern, label, role) in enumerate(PATTERNS, 1):
    prof = d["profiles"][pattern]
    assert prof["complete_26_panel"] is True and prof["macro"]["status"] == "supported", pattern
    for arm, arm_label in COMPARATORS:
        key = f"profiles/{pattern}/macro/contrasts/BRAN_minus_{arm}"
        c = prof["macro"]["contrasts"][f"BRAN_minus_{arm}"]
        lo, hi = c["ci95"]
        assert lo < c["delta"] < hi, (pattern, arm)
        if role == "primary":
            f = d["five_pattern"]["patterns"][pattern]["contrasts"][f"BRAN_minus_{arm}"]
            assert (f["delta"], f["ci95"][0], f["ci95"][1]) == (c["delta"], lo, hi), (pattern, arm)
            n_five += 1
        hits = [r for r in pc if r["quantity"] == "BRAN minus comparator, paired" and r["profile"] == pattern
                and r["arm_or_comparator"] == arm]
        hits += [r for r in pd_ if r["quantity"] == "BRAN minus comparator, paired" and r["pattern"] == pattern
                 and r["arm_or_comparator"] == arm]
        for h in hits:
            assert (h["estimate"], h["ci95_low"], h["ci95_high"]) == (c["delta"], lo, hi), (pattern, arm)
            n_if6 += 1
        assert hits or pattern not in ("available", "no_retina"), (pattern, arm)
        rows.append(dict(pattern_order=order, pattern_key=pattern, pattern_label=label, pattern_role=role,
                         comparator=arm_label, contrast_key=f"BRAN_minus_{arm}", estimate=repr(c["delta"]),
                         ci95_low=repr(lo), ci95_high=repr(hi),
                         interval_vs_zero="above" if lo > 0 else ("below" if hi < 0 else "includes"),
                         interval="95% percentile, paired, not adjusted for multiplicity",
                         n_conditions=len(d["endpoint_names"]), bootstrap_draws=boot["draws"],
                         bootstrap_seed=boot["seed"], source_file=SRC, source_key=key, source_sha256=sha))

out_dir.mkdir(parents=True, exist_ok=True)
name = "missing_fields_paired_by_pattern.csv"
with open(out_dir / name, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out_dir / name, len(rows), "rows,", n_five, "equal to five_pattern, ", n_if6, "equal to IF6 rows")
print("source sha256", sha[:12])
