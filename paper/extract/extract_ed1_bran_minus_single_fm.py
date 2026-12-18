"""Write ed1_bran_minus_single_fm.csv, the BRAN embedding minus each single-modality foundation-model readout.

The Results state the paired gain of the BRAN embedding's logistic readout over each of the four
foundation models given its own modality and age. This table gives all four, with 95% intervals. The Labrador row is
also drawn in Extended Data Fig. 2.

Values are read at full precision from the aggregate of the native versus foundation-model analysis,
attempt 3 (AG03), key results/absolute/macro/bran_combined_logistic_minus_arm. Intervals are 95% percentile intervals
from 1,000 paired participant bootstrap draws within outer folds (seed 91501).

Run with python -I extract/extract_ed1_bran_minus_single_fm.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL = "BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/aggregate.json"
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)
raw = (ROOT / REL).read_bytes()
sha = hashlib.sha256(raw).hexdigest()
res = json.loads(raw)["results"]
assert res["patient_level_output_emitted"] is False and res["predictions_emitted"] is False
macro = res["absolute"]["macro"]
diffs = macro["bran_combined_logistic_minus_arm"]
MODELS = [("RETFound-Green", "Retinal photographs and age", "retfound_green_age"),
          ("DINOv3", "Retinal photographs and age", "dinov3_generic_age"),
          ("VisionFM", "Retinal photographs and age", "visionfm_last4_age"),
          ("Labrador", "Laboratory values and age", "labrador_clinical_age")]
rows = []
for fm, inputs, a in MODELS:
    v, d = macro["arms"][a], diffs[a]
    lo, hi = d["ci95"]
    assert lo < d["delta"] < hi and lo > 0, a
    rows.append(dict(foundation_model=fm, inputs=inputs, arm_key=a, readout=res["readout"][a],
                     n_conditions=macro["endpoint_count"], foundation_model_auroc=repr(v["auroc"]),
                     bran_embedding_auroc=repr(macro["arms"]["bran_combined_state"]["auroc"]),
                     bran_minus_foundation_model=repr(d["delta"]), ci_low=repr(lo), ci_high=repr(hi),
                     interval_vs_zero="above zero", bootstrap_draws=1000, bootstrap_seed=91501, source_file=REL,
                     source_key=f"results/absolute/macro/bran_combined_logistic_minus_arm/{a}", source_sha256=sha))
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "ed1_bran_minus_single_fm.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "rows, source", sha[:12])
