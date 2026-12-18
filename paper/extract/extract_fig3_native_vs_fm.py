"""Write the four Source Data CSVs of Fig. 4a, Fig. 4c and Extended Data Fig. 1.

fig3a_macro_auroc.csv      Fig. 4a, 26-condition macro AUROC of BRAN and the four foundation models
fig3c_family_auroc.csv     Fig. 4c, macro AUROC by condition family for raw clinical values with age,
                           the BRAN built-in heads and the BRAN embedding readout
ed1_single_vs_combined.csv Extended Data Fig. 1a, each foundation model alone and with the other modality
ed1_bran_reference.csv     Extended Data Fig. 1a, the BRAN embedding reference line

All values are read at full precision from the aggregate of
the native versus foundation-model analysis, attempt 3 (AG03,
patient_level_output_emitted, predictions_emitted and bootstrap_draws_emitted
all False). Intervals are marginal 95% percentile intervals from 1,000 paired
participant bootstrap draws within outer folds (seed 91501).

IF8, the Figure 4 binding file of the October package, pins AG03 by SHA-256.
This script reads AG03 directly and checks that IF8 holds the same values,
exactly for panels a and b and, for the family table, as the three-decimal
strings IF8 prints (rounded half up). The family table is written at full
precision.

Model to arm mapping, fixed by the keys IF8 records for each plotted row.
  BRAN built-in   bran_native_heads (native heads, no refit)
  BRAN embedding  bran_combined_state (tuned logistic readout of the BRAN state)
  RETFound-Green, DINOv3, VisionFM  <model>_age (retina and age), combined <model>_clinical_age
  Labrador        labrador_clinical_age, combined labrador_clinical_retinal_age
  Raw clinical values + age  raw_clinical_age

Run with python extract/extract_fig3_native_vs_fm.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "native_vs_fm" / "runs" / "execute_attempt3" / "aggregate.json"
IF8 = (ROOT / "BRAN_for_Justin_2026-10-24_v2" / "03_Evidence_and_source_maps" / "Figure_source_data"
       / "Figure4_current_source_binding_and_values.json")

FIG3A = [("BRAN built-in", "bran_native_heads", "c.native"),
         ("BRAN embedding", "bran_combined_state", "c.combined"),
         ("RETFound-Green", "retfound_green_age", "a.auc.retfound_green_age"),
         ("DINOv3", "dinov3_generic_age", "a.auc.dinov3_generic_age"),
         ("VisionFM", "visionfm_last4_age", "a.auc.visionfm_last4_age"),
         ("Labrador", "labrador_clinical_age", "a.auc.labrador_clinical_age")]
ED1 = [("RETFound-Green", "retfound_green_age", "retfound_green_clinical_age"),
       ("DINOv3", "dinov3_generic_age", "dinov3_generic_clinical_age"),
       ("VisionFM", "visionfm_last4_age", "visionfm_last4_clinical_age"),
       ("Labrador", "labrador_clinical_age", "labrador_clinical_retinal_age")]
FAMILIES = [("eye", "Eye"), ("cardiometabolic_vascular", "Cardiometabolic and vascular"), ("other", "Other")]
FIG3C_ARMS = [("Raw clinical values + age", "raw_clinical_age", "Raw clinical + age"),
              ("BRAN built-in", "bran_native_heads", "BRAN native heads"),
              ("BRAN embedding", "bran_combined_state", "BRAN embedding readout")]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
res = d["results"]
for k in ("patient_level_output_emitted", "predictions_emitted", "bootstrap_draws_emitted"):
    assert d[k] is False and res[k] is False, k
boot = res["bootstrap"]
assert boot["draws"] == 1000 and boot["seed"] == 91501, boot
macro = res["absolute"]["macro"]
assert macro["endpoint_count"] == 26, macro["endpoint_count"]
groups = res["absolute"]["groups"]
assert sorted(groups) == sorted(k for k, _ in FAMILIES), sorted(groups)
SRC = str(AGG.relative_to(ROOT))
COMMON = dict(bootstrap_draws=boot["draws"], bootstrap_seed=boot["seed"], source_file=SRC)


def arm(a):
    m = macro["arms"][a]
    lo, hi = m["ci95"]
    assert lo < m["auroc"] < hi, a
    return m["auroc"], lo, hi


def half_up3(v):
    return str(Decimal(repr(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


# IF8 must pin this aggregate and hold the same values.
if8_raw = IF8.read_bytes()
if8 = json.loads(if8_raw)
assert if8["sources"][SRC] == sha, "IF8 does not pin this aggregate"
plotted = {(r["panel"], r["row"]): r for r in if8["plotted_panels_a_b"] if "low" in r}
IF8_ARM = {"c.native": "bran_native_heads", "c.combined": "bran_combined_state"}
IF8_ROW = {"BRAN built-in": "BRAN native heads", "BRAN embedding": "BRAN embedding readout"}
for (panel, row), r in plotted.items():
    if r["key"] == "a.eye_route":
        continue  # BRAN retinal-only row of the old Extended Data Fig. 1, not written here
    a = IF8_ARM.get(r["key"], r["key"].split(".")[-1])
    assert (r["estimate"], r["low"], r["high"]) == arm(a), (panel, row)

rows_a = []
for model, a, if8_key in FIG3A:
    auc, lo, hi = arm(a)
    assert plotted[("a", IF8_ROW.get(model, model))]["key"] == if8_key, model
    rows_a.append(dict(model=model, auroc=repr(auc), ci_low=repr(lo), ci_high=repr(hi), arm_key=a,
                       readout=res["readout"][a], n_conditions=macro["endpoint_count"], **COMMON,
                       source_key=f"results/absolute/macro/arms/{a}", source_sha256=sha))

rows_ed1 = []
for model, single, combined in ED1:
    for inputs, a in (("Single", single), ("Combined", combined)):
        auc, lo, hi = arm(a)
        assert plotted[("b", f"{model} {inputs}")]["key"].split(".")[-1] == a, (model, inputs)
        rows_ed1.append(dict(model=model, inputs=inputs, auroc=repr(auc), ci_low=repr(lo), ci_high=repr(hi),
                             arm_key=a, readout=res["readout"][a], n_conditions=macro["endpoint_count"], **COMMON,
                             source_key=f"results/absolute/macro/arms/{a}", source_sha256=sha))

ref_auc = macro["arms"]["bran_combined_state"]["auroc"]
rows_ref = [dict(model="BRAN embedding", auroc=repr(ref_auc), arm_key="bran_combined_state",
                 readout=res["readout"]["bran_combined_state"], n_conditions=macro["endpoint_count"], **COMMON,
                 source_key="results/absolute/macro/arms/bran_combined_state/auroc", source_sha256=sha)]

# Family table. IF8 table_c holds a header block of four cells, then per family
# one name cell and three value cells, each value cell [auroc, "[low, high]"].
tc = if8["table_c"]
assert [c[0] for c in tc[:4]] == ["Condition group"] + [x for _, _, x in FIG3C_ARMS], tc[:4]
cells = tc[4:]
assert len(cells) == 4 * len(FAMILIES)
members = res["amendment_1"]["condition_groups"]
rows_c = []
for fi, (key, label) in enumerate(FAMILIES):
    name, *vals = cells[4 * fi:4 * fi + 4]
    n = groups[key]["group_size"]
    assert name == [label, f"{n} conditions"] and n == len(members[key]), (name, key, n)
    for (arm_label, a, _), cell in zip(FIG3C_ARMS, vals):
        g = groups[key]["arms"][a]
        lo, hi = g["ci95"]
        assert lo < g["auroc"] < hi, (key, a)
        assert cell == [half_up3(g["auroc"]), f"[{half_up3(lo)}, {half_up3(hi)}]"], (key, a, cell)
        rows_c.append(dict(family=label, n_conditions=n, arm=arm_label, auroc=repr(g["auroc"]), ci_low=repr(lo),
                           ci_high=repr(hi), family_key=key, arm_key=a, readout=res["readout"][a], **COMMON,
                           source_key=f"results/absolute/groups/{key}/arms/{a}", source_sha256=sha))
assert sum(groups[k]["group_size"] for k, _ in FAMILIES) == macro["endpoint_count"]

banned = {"participant", "patient", "id", "subject", "prediction", "draw", "embedding"}
for rows in (rows_a, rows_ed1, rows_ref, rows_c):
    assert not any(b in col.split("_") for col in rows[0] for b in banned), list(rows[0])

out_dir.mkdir(parents=True, exist_ok=True)
for name, rows in (("fig3a_macro_auroc.csv", rows_a), ("fig3c_family_auroc.csv", rows_c),
                   ("ed1_single_vs_combined.csv", rows_ed1), ("ed1_bran_reference.csv", rows_ref)):
    with open(out_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_dir / name, len(rows), "rows")
print("source sha256", sha[:12], "IF8 sha256", hashlib.sha256(if8_raw).hexdigest()[:12])
