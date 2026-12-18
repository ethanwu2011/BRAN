"""Write ed1_bran_state_by_input.csv, the logistic readout of the BRAN embedding by input.

The Results and Discussion compare the combined BRAN embedding with its retinal-only and clinical-only parts. The
combined value is drawn as the reference line of Extended Data Fig. 1a, and no other Source Data table holds the other
two. This table gives all three, with the paired difference of the combined embedding minus each part.

All values are read at full precision from the aggregate of the native versus foundation-model
analysis, attempt 3 (AG03), the same file that extract_fig3_native_vs_fm.py reads. Intervals are 95% percentile
intervals from 1,000 paired participant bootstrap draws within outer folds (seed 91501).

Run with python -I extract/extract_ed1_bran_state_by_input.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "native_vs_fm" / "runs" / "execute_attempt3" / "aggregate.json"
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
res = json.loads(raw)["results"]
assert json.loads(raw)["results"]["patient_level_output_emitted"] is False
macro = res["absolute"]["macro"]
diffs = macro["bran_combined_logistic_minus_arm"]
SRC = "BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/aggregate.json"
ARMS = [("Retinal-only embedding", "bran_retinal_state"), ("Clinical-only embedding", "bran_clinical_state"),
        ("Combined embedding", "bran_combined_state")]
rows = []
for label, a in ARMS:
    v = macro["arms"][a]
    lo, hi = v["ci95"]
    assert lo < v["auroc"] < hi
    row = dict(embedding=label, arm_key=a, readout=res["readout"][a], n_conditions=macro["endpoint_count"],
               auroc=repr(v["auroc"]), ci_low=repr(lo), ci_high=repr(hi))
    if a in diffs:
        d = diffs[a]
        row.update(combined_minus_this=repr(d["delta"]), diff_ci_low=repr(d["ci95"][0]), diff_ci_high=repr(d["ci95"][1]),
                   diff_source_key=f"results/absolute/macro/bran_combined_logistic_minus_arm/{a}")
    else:
        row.update(combined_minus_this="", diff_ci_low="", diff_ci_high="", diff_source_key="")
    row.update(bootstrap_draws=1000, bootstrap_seed=91501, source_file=SRC,
               source_key=f"results/absolute/macro/arms/{a}", source_sha256=sha)
    rows.append(row)
assert rows[2]["auroc"] == repr(0.695379772395968)
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "ed1_bran_state_by_input.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "rows, source sha256", sha[:12])
