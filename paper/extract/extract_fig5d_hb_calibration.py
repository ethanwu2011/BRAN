"""Write source_data/fig5d_hb_calibration.csv for Fig. 5d.

Measured against estimated hemoglobin by band of the measured value, from the
aggregate of the erased-CBC completion analysis
(patient_level_output_emitted is False). For each measured-hemoglobin band and
arm the aggregate stores the mean estimate and the mean bias (estimate minus
measured) with a 95% interval from 1,000 paired participant bootstrap draws.
The mean measured value of a band is mean_prediction minus mean_bias, and the
interval of the mean estimate is that mean measured value plus the bias
interval. Only bands whose status is "supported" (released under the
disclosure rule) are written. Same cohort and bootstrap as Fig. 5b and 5c.

Run with python extract/extract_fig5d_hb_calibration.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "eye_blood_completion" / "EXECUTE_ATTEMPT1" / "aggregate.json"
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
OUT = Path(ap.parse_args().out_dir) / "fig5d_hb_calibration.csv"
BANDS = [("below_11", "Below 11"), ("11_to_12", "11 to 12"), ("12_to_13", "12 to 13"), ("13_to_14", "13 to 14"),
         ("14_to_15", "14 to 15"), ("15_to_16", "15 to 16"), ("16_and_above", "16 and above")]
ARMS = [("bran_i_cbc_hidden_with_retina", "BRAN with retina", True),
        ("bran_ii_cbc_hidden_no_retina", "BRAN without retina", True),
        ("bran_iii_retina_and_age_only", "Retina and age", True),
        ("ridge_noncbc_pca64_age", "Ridge, clinical, retina and age", False),  # drawn in Extended Data only
        ("ref_iv_age_only", "Age only", True)]

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
assert d["patient_level_output_emitted"] is False
boot = d["bootstrap"]
cal = d["hb_calibration_by_true_band"]["cbc_cohort_with_retina"]
rows = []
for bi, (band, blabel) in enumerate(BANDS, 1):
    entry = cal[band]
    assert entry["status"] == "supported", (band, entry["status"])
    for ai, (arm, alabel, drawn) in enumerate(ARMS, 1):
        a = entry["arms"][arm]
        mp, bias = a["mean_prediction"], a["mean_bias"]
        measured = mp - bias["value"]
        rows.append(dict(band_order=bi, band_key=band, band_label=blabel, arm_order=ai, arm_key=arm,
                         arm_label=alabel, drawn_in_fig5d=drawn, mean_measured_g_dl=repr(measured),
                         mean_estimated_g_dl=repr(mp), estimated_ci95_low=repr(measured + bias["ci95"][0]),
                         estimated_ci95_high=repr(measured + bias["ci95"][1]), mean_bias_g_dl=repr(bias["value"]),
                         bias_ci95_low=repr(bias["ci95"][0]), bias_ci95_high=repr(bias["ci95"][1]),
                         mae_g_dl=repr(a["mae"]), status=entry["status"], cohort="cbc_cohort_with_retina",
                         bootstrap_draws=boot["draws"], bootstrap_seed=boot["seed"],
                         source_file=str(AGG.relative_to(ROOT)), source_sha256=sha,
                         source_key=f"hb_calibration_by_true_band/cbc_cohort_with_retina/{band}/arms/{arm}"))
# The mean measured value of a band is the same for every arm, up to the six
# decimals the aggregate stores mean_prediction with.
for band, _ in BANDS:
    ms = [float(r["mean_measured_g_dl"]) for r in rows if r["band_key"] == band]
    assert max(ms) - min(ms) < 1e-5, (band, ms)
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT, len(rows), "rows")
for r in rows:
    if r["arm_key"] in ("bran_i_cbc_hidden_with_retina", "ref_iv_age_only"):
        print(f'{r["band_label"]:>12} {r["arm_label"]:<18} measured {float(r["mean_measured_g_dl"]):6.2f} estimated {float(r["mean_estimated_g_dl"]):6.2f} [{float(r["estimated_ci95_low"]):.2f}, {float(r["estimated_ci95_high"]):.2f}]')
