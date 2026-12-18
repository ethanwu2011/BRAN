"""Write ed1_condition_set_sensitivity.csv, Source Data for the foundation-model comparisons with and without
the six conditions that may be defined from BRAN's inputs.

The Methods state that six conditions (elevated A1C, high blood pressure, high cholesterol, obesity,
prediabetes and type 2 diabetes) may be defined from measurements that BRAN receives, and that the
comparisons reach the same conclusions without them. This file holds the paired macro AUROC differences
of the four comparison families of the native versus foundation-model run (AG03), over all 26 conditions
(key macro) and over the 20 conditions left after removing the six (key macro_secondary).

Values are read at full precision from AG03 (patient_level_output_emitted, predictions_emitted and
bootstrap_draws_emitted all False), keys results/families/<family>/<macro or macro_secondary>/
paired_differences/<comparator>/{delta, ci95} and .../one_sided_bonferroni_lower/<comparator>.
Intervals are paired 95% percentile intervals from the run's participant bootstrap. The one-sided
Bonferroni lower bounds are within each family. The script asserts that the six removed conditions are
the ones the aggregate lists as secondary_excluded_endpoints, that every family keeps the sign of each
paired interval relative to zero when the six are removed, and it prints the result. Nothing is rounded.

Run with python extract/extract_ed1_condition_set.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "native_vs_fm" / "runs" / "execute_attempt3" / "aggregate.json"
SIX = ["mh_a1c", "mhoccur_clsh", "mhoccur_hbp", "mhoccur_obs", "mhterm_dm2", "mhterm_predm"]
SIX_NAMES = "elevated A1C; high cholesterol; high blood pressure; obesity; type 2 diabetes; prediabetes"
FAMILIES = [
    ("primary_native_minus_tuned_logistic", "BRAN native heads minus logistic comparators"),
    ("secondary_native_minus_fm_mlp", "BRAN native heads minus perceptron combined models"),
    ("secondary_bran_mlp_minus_fm_mlp", "BRAN embedding perceptron minus perceptron combined models"),
    ("eye_alone_bran_retinal_minus_fm_age", "BRAN retinal-only embedding minus image models given the retina and age"),
]
LABELS = {
    "raw_clinical_age": "Raw clinical values + age",
    "retfound_green_clinical_age": "RETFound-Green + clinical values + age",
    "visionfm_last4_clinical_age": "VisionFM + clinical values + age",
    "dinov3_generic_clinical_age": "DINOv3 + clinical values + age",
    "labrador_clinical_retinal_age": "Labrador + clinical values + BRAN retinal features + age",
    "mlp_retfound_green_clinical_age": "RETFound-Green + clinical values + age, perceptron",
    "mlp_visionfm_last4_clinical_age": "VisionFM + clinical values + age, perceptron",
    "mlp_dinov3_generic_clinical_age": "DINOv3 + clinical values + age, perceptron",
    "mlp_labrador_clinical_retinal_age": "Labrador + clinical values + BRAN retinal features + age, perceptron",
    "retfound_green_age": "RETFound-Green + age",
    "visionfm_last4_age": "VisionFM + age",
    "dinov3_generic_age": "DINOv3 + age",
}
SETS = [("macro", "All 26 conditions", 26), ("macro_secondary", "20 conditions without the six input-definable conditions", 20)]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
for k in ("patient_level_output_emitted", "predictions_emitted", "bootstrap_draws_emitted"):
    assert d[k] is False, k
res = d["results"]
assert sorted(res["secondary_excluded_endpoints"]) == sorted(SIX), res["secondary_excluded_endpoints"]
assert len(res["endpoint_names"]) == 26
SRC = str(AGG.relative_to(ROOT))

rows = []
for fam, fam_label in FAMILIES:
    f = res["families"][fam]
    signs = {}
    for set_key, set_label, n in SETS:
        block = f[set_key]
        for comp in f["comparators"]:
            c = block["paired_differences"][comp]
            lo, hi = c["ci95"]
            assert lo < c["delta"] < hi, (fam, set_key, comp)
            side = "above" if lo > 0 else ("below" if hi < 0 else "includes")
            signs.setdefault(comp, []).append(side)
            bonf = block["one_sided_bonferroni_lower"][comp]
            rows.append(dict(family_key=fam, family=fam_label, family_status=f["status"], reference=f["reference"],
                             comparator_key=comp, comparator=LABELS[comp], condition_set=set_label, n_conditions=n,
                             excluded_conditions="" if set_key == "macro" else SIX_NAMES,
                             estimate=repr(c["delta"]), ci95_low=repr(lo), ci95_high=repr(hi), interval_vs_zero=side,
                             one_sided_bonferroni_lower=repr(bonf), family_size=f["family_size"],
                             adjustment=f["adjustment"], source_file=SRC,
                             source_key=f"results/families/{fam}/{set_key}/paired_differences/{comp}",
                             source_sha256=sha))
    for comp, s in signs.items():
        assert s[0] == s[1], (fam, comp, s)          # the same conclusion with and without the six conditions
    print(fam, {c: s[0] for c, s in signs.items()})

out_dir.mkdir(parents=True, exist_ok=True)
name = "ed1_condition_set_sensitivity.csv"
with open(out_dir / name, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out_dir / name, len(rows), "rows")
print("source sha256", sha[:12])
