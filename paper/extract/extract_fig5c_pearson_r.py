"""Write source_data/fig5c_pearson_r.csv for Fig. 5c.

Pearson r between measured and estimated values for the nine complete blood
count values, read from the aggregate of the erased-CBC
completion analysis (patient_level_output_emitted is False). The cohort is
cbc_cohort_with_retina, the same cohort and bootstrap as Fig. 5b, which the
script checks by matching the BRAN-with-retina MAE to cbc_b_mae.csv exactly.
Intervals are 95% percentile intervals from 1,000 paired participant bootstrap
draws within outer folds.

display_label, the last column, is the label the figure prints. It is value_label with red cells and
white cells abbreviated to RBC and WBC, as in Fig. 5a and the legends.

The output goes to --out-dir. cbc_b_mae.csv, which the script is bound to, is always
read from source_data.

Run with python extract/extract_fig5c_pearson_r.py [--out-dir DIR]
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
OUT = Path(ap.parse_args().out_dir) / "fig5c_pearson_r.csv"
MAE = ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data" / "cbc_b_mae.csv"

VALUES = [("hemoglobin", "Hemoglobin"), ("hct", "Hematocrit"), ("rbc", "Red cells"), ("mcv", "MCV"),
          ("mch", "MCH"), ("mchc", "MCHC"), ("rdw", "RDW"), ("wbc", "White cells"), ("plt", "Platelets")]
DISPLAY = {"Red cells": "RBC", "White cells": "WBC"}
ARMS = [("bran_i_cbc_hidden_with_retina", "BRAN with retina", True),
        ("bran_ii_cbc_hidden_no_retina", "BRAN without retina", True),
        ("bran_iii_retina_and_age_only", "Retina and age", True),
        ("ridge_noncbc_pca64_age", "Ridge, clinical, retina and age", False),  # drawn in Extended Data only
        ("ref_iv_age_only", "Age only", False)]

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
assert d["patient_level_output_emitted"] is False
boot = d["bootstrap"]
assert boot["draws"] == 1000 and boot["sampling"] == "paired_participant_within_outer_fold"
cohort = d["regression"]["cbc_cohort_with_retina"]

# Same cohort as Fig. 5b. BRAN-with-retina MAE must match cbc_b_mae.csv exactly.
mae_rows = {r["value_key"]: r for r in csv.DictReader(open(MAE)) if r["setting_key"] == "bran_with_retina"}
key_map = {"hemoglobin": "hemoglobin", "hct": "hematocrit", "rbc": "red_cells", "mcv": "mcv", "mch": "mch",
           "mchc": "mchc", "rdw": "rdw", "wbc": "white_cells", "plt": "platelets"}
for code, _ in VALUES:
    m = cohort[code]["arms"]["bran_i_cbc_hidden_with_retina"]["mae"]
    r = mae_rows.get(key_map[code]) or next(v for k, v in mae_rows.items() if k.startswith(key_map[code][:3]))
    assert repr(m["value"]) == repr(float(r["mae"])), (code, m["value"], r["mae"])

rows = []
for vi, (code, label) in enumerate(VALUES, 1):
    for ai, (arm, arm_label, drawn) in enumerate(ARMS, 1):
        p = cohort[code]["arms"][arm]["pearson_r"]
        rows.append(dict(value_order=vi, value_key=code, value_label=label, arm_order=ai, arm_key=arm,
                         arm_label=arm_label, drawn_in_fig5c=drawn, pearson_r=repr(p["value"]),
                         ci95_low=repr(p["ci95"][0]), ci95_high=repr(p["ci95"][1]),
                         cohort="cbc_cohort_with_retina", bootstrap_draws=boot["draws"], bootstrap_seed=boot["seed"],
                         source_file=str(AGG.relative_to(ROOT)), source_sha256=sha,
                         source_key=f"regression/cbc_cohort_with_retina/{code}/arms/{arm}/pearson_r",
                         display_label=DISPLAY.get(label, label)))
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT, len(rows), "rows, source sha256", sha[:12])
