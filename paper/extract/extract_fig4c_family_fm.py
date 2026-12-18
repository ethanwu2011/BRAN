"""Write source_data/fig4c_family_fm.csv for Fig. 4c.

Macro AUROC by condition family for the three retinal image foundation models
given the retina and age (RETFound-Green, DINOv3 generic and VisionFM last4,
each with a tuned logistic readout), read from the
aggregate of the native versus foundation-model analysis, attempt 3
(patient_level_output_emitted, predictions_emitted and
bootstrap_draws_emitted are all False). The condition families are the three
Amendment 1 groups, which equal the Figure 2 groups.

The script binds this aggregate to the CSVs that Fig. 4 already draws.
- The 26-condition macro of each image model, of the BRAN embedding readout
  (bran_combined_state) and of the BRAN built-in heads (bran_native_heads)
  must equal fig3a_macro_auroc.csv exactly, which fixes the arm mapping.
- Each family's size must equal n_conditions in fig3c_family_auroc.csv, and
  the family macro of raw clinical values with age, the BRAN embedding and
  the BRAN built-in heads must equal fig3c_family_auroc.csv exactly.
  extract_fig3_native_vs_fm.py writes fig3c at full precision from this
  aggregate.
Intervals are marginal 95% percentile intervals from 1,000 paired participant
bootstrap draws within outer folds (seed 91501), the same draws as Fig. 4a.

The output goes to --out-dir. The two CSVs it is bound to are always read from source_data.

Run with python extract/extract_fig4c_family_fm.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "native_vs_fm" / "runs" / "execute_attempt3" / "aggregate.json"
SRC = ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(SRC))
OUT = Path(ap.parse_args().out_dir) / "fig4c_family_fm.csv"
FIG3A = SRC / "fig3a_macro_auroc.csv"
FIG3C = SRC / "fig3c_family_auroc.csv"

FAMILIES = [("eye", "Eye"), ("cardiometabolic_vascular", "Cardiometabolic and vascular"), ("other", "Other")]
IMAGE_ARMS = [("retfound_green_age", "RETFound-Green"), ("dinov3_generic_age", "DINOv3"),
              ("visionfm_last4_age", "VisionFM")]
# Arms already drawn from fig3a and fig3c, used here only to bind the sources.
BOUND_A = {"bran_combined_state": "BRAN embedding", "bran_native_heads": "BRAN built-in",
           "labrador_clinical_age": "Labrador", **dict(IMAGE_ARMS)}
BOUND_C = {"raw_clinical_age": "Raw clinical values + age", "bran_combined_state": "BRAN embedding",
           "bran_native_heads": "BRAN built-in"}


raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
res = d["results"]
for k in ("patient_level_output_emitted", "predictions_emitted", "bootstrap_draws_emitted"):
    assert d[k] is False and res[k] is False, k
boot = res["bootstrap"]
assert boot["draws"] == 1000 and boot["seed"] == 91501, boot
for arm, _ in IMAGE_ARMS:
    assert res["readout"][arm] == "tuned_logistic", arm

# 26-condition macro equals fig3a exactly.
macro = res["absolute"]["macro"]
assert macro["endpoint_count"] == 26, macro["endpoint_count"]
fig3a = {r["model"]: r for r in csv.DictReader(open(FIG3A))}
for arm, model in BOUND_A.items():
    m = macro["arms"][arm]
    want = fig3a[model]
    assert repr(m["auroc"]) == repr(float(want["auroc"])), (arm, m["auroc"], want["auroc"])
    assert repr(m["ci95"][0]) == repr(float(want["ci_low"])), (arm, "low")
    assert repr(m["ci95"][1]) == repr(float(want["ci_high"])), (arm, "high")

# Family sizes and the fig3c arms equal fig3c exactly.
groups = res["absolute"]["groups"]
assert sorted(groups) == sorted(k for k, _ in FAMILIES), sorted(groups)
members = res["amendment_1"]["condition_groups"]
fig3c = list(csv.DictReader(open(FIG3C)))
for key, label in FAMILIES:
    rows_c = [r for r in fig3c if r["family"] == label]
    n = {int(r["n_conditions"]) for r in rows_c}
    assert n == {groups[key]["group_size"]} == {len(members[key])}, (key, n, groups[key]["group_size"])
    for arm, arm_label in BOUND_C.items():
        r = next(r for r in rows_c if r["arm"] == arm_label)
        g = groups[key]["arms"][arm]
        for got, want in ((g["auroc"], r["auroc"]), (g["ci95"][0], r["ci_low"]), (g["ci95"][1], r["ci_high"])):
            assert repr(got) == repr(float(want)), (key, arm, got, want)
assert sum(groups[k]["group_size"] for k, _ in FAMILIES) == 26

rows = []
for fi, (key, label) in enumerate(FAMILIES, 1):
    for ai, (arm, model) in enumerate(IMAGE_ARMS, 1):
        g = groups[key]["arms"][arm]
        lo, hi = g["ci95"]
        assert lo < g["auroc"] < hi, (key, arm)
        rows.append(dict(family_order=fi, family_key=key, family=label, n_conditions=groups[key]["group_size"],
                         arm_order=ai, arm_key=arm, model=model, inputs="retina and age",
                         readout=res["readout"][arm], auroc=repr(g["auroc"]), ci_low=repr(lo), ci_high=repr(hi),
                         bootstrap_draws=boot["draws"], bootstrap_seed=boot["seed"],
                         source_file=str(AGG.relative_to(ROOT)), source_sha256=sha,
                         source_key=f"results/absolute/groups/{key}/arms/{arm}"))

# No column name may refer to patients, identifiers, predictions, draws or embeddings.
assert len(rows) == len(FAMILIES) * len(IMAGE_ARMS)
banned = {"participant", "patient", "id", "subject", "prediction", "draw", "embedding"}
assert not any(b in col.split("_") for col in rows[0] for b in banned), list(rows[0])
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", OUT, len(rows), "rows, source sha256", sha[:12])
