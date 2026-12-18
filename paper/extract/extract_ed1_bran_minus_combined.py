"""Write ed1_bran_minus_combined.csv, the BRAN embedding minus each combined model.

The combined models are new prediction models that join one foundation model's frozen features with the complementary
data source (clinical measurements, their observation flags and age, and for Labrador also BRAN retinal features). The
table gives, for all 11 of them (four with all features and a logistic readout, three with the retinal features reduced
to 64 principal components and a logistic readout, and four with a perceptron readout), the paired difference of the
BRAN embedding's logistic readout minus the combined model, with its 95% interval and whether the interval lies above
zero, includes zero or lies below zero. The Results and Discussion summarize it.

Values are read at full precision from the aggregate of the native versus foundation-model analysis,
attempt 3 (AG03), key results/absolute/macro/bran_combined_logistic_minus_arm. Intervals are 95% percentile intervals
from 1,000 paired participant bootstrap draws within outer folds (seed 91501).

Run with python -I extract/extract_ed1_bran_minus_combined.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL = "BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/aggregate.json"
AGG = ROOT / REL
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
res = json.loads(raw)["results"]
assert res["patient_level_output_emitted"] is False and res["predictions_emitted"] is False
macro = res["absolute"]["macro"]
diffs = macro["bran_combined_logistic_minus_arm"]
MODELS = [
    ("RETFound-Green", "All features, logistic", "retfound_green_clinical_age"),
    ("DINOv3", "All features, logistic", "dinov3_generic_clinical_age"),
    ("VisionFM", "All features, logistic", "visionfm_last4_clinical_age"),
    ("Labrador", "All features, logistic", "labrador_clinical_retinal_age"),
    ("RETFound-Green", "64 principal components, logistic", "retfound_green_pca64_clinical_age"),
    ("DINOv3", "64 principal components, logistic", "dinov3_generic_pca64_clinical_age"),
    ("VisionFM", "64 principal components, logistic", "visionfm_last4_pca64_clinical_age"),
    ("RETFound-Green", "All features, perceptron", "mlp_retfound_green_clinical_age"),
    ("DINOv3", "All features, perceptron", "mlp_dinov3_generic_clinical_age"),
    ("VisionFM", "All features, perceptron", "mlp_visionfm_last4_clinical_age"),
    ("Labrador", "All features, perceptron", "mlp_labrador_clinical_retinal_age"),
]
rows = []
for fm, variant, a in MODELS:
    v, d = macro["arms"][a], diffs[a]
    lo, hi = d["ci95"]
    assert lo < d["delta"] < hi
    side = "above zero" if lo > 0 else ("below zero" if hi < 0 else "includes zero")
    rows.append(dict(foundation_model=fm, combined_model=variant, arm_key=a, readout=res["readout"][a],
                     n_conditions=macro["endpoint_count"], combined_auroc=repr(v["auroc"]),
                     bran_embedding_auroc=repr(macro["arms"]["bran_combined_state"]["auroc"]),
                     bran_minus_combined=repr(d["delta"]), ci_low=repr(lo), ci_high=repr(hi), interval_vs_zero=side,
                     bootstrap_draws=1000, bootstrap_seed=91501, source_file=REL,
                     source_key=f"results/absolute/macro/bran_combined_logistic_minus_arm/{a}", source_sha256=sha))
assert len(rows) == 11 and not any(r["interval_vs_zero"] == "below zero" for r in rows), "a combined model above BRAN"
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "ed1_bran_minus_combined.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
n_same = sum(r["interval_vs_zero"] == "includes zero" for r in rows)
print("wrote", out, len(rows), "rows,", n_same, "include zero,", len(rows) - n_same, "above zero, source", sha[:12])
