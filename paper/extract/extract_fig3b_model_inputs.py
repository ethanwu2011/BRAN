"""Write source_data/fig3b_model_inputs.csv and fig3b_model_inputs_basis.csv for Fig. 4b.

Fig. 4b is a design table. It says which inputs each model accepts and whether
it has built-in outputs and an encoder trained with the condition labels. It
holds no measured value. The table is written here, not read from a result,
because it describes the design of the comparison.

So that each Yes or No can be traced, the script also writes a long basis
table with one row per cell and, where a cell rests on two facts, one row per
fact. Every basis row names the field of a saved aggregate that records the
fact, and the script asserts that the field holds what the basis says. If an
aggregate changed, the script would stop.

Sources
  AG03  native versus foundation-model aggregate, attempt 3. Native route
        definitions (parameters/native/arms), the native head
        (parameters/native/head), the readout of each arm (results/readout)
        and the disclosure that the BRAN encoder and native heads saw the 26
        condition labels while the foundation models did not.
  AG06  erased blood count aggregate. native_heads_refit is False, so the BRAN
        blood count estimates of Fig. 5 come from the native heads.

fig3b_model_inputs.csv keeps its five design columns unchanged, because the
Fig. 4 build and check scripts read exactly those columns. Its provenance is in
the basis table.

Run with python extract/extract_fig3b_model_inputs.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AG03 = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "native_vs_fm" / "runs" / "execute_attempt3" / "aggregate.json"
AG06 = ROOT / "BRAN_OVERNIGHT_2026-10-01" / "eye_blood_completion" / "EXECUTE_ATTEMPT1" / "aggregate.json"

MODELS = ["BRAN", "RETFound-Green", "DINOv3", "VisionFM", "Labrador"]
COLS = ["Retina", "Clinical", "Either or both", "Built-in condition and blood count outputs",
        "Encoder trained with condition labels"]
IMAGE = {"RETFound-Green": "retfound_green", "DINOv3": "dinov3_generic", "VisionFM": "visionfm_last4"}
LABEL_DISCLOSURE = ("BRAN encoder and native heads saw the 26 condition labels in outer-fold training while "
                    "the foundation models did not")
LABRADOR_DISCLOSURE = "RETFound-Green is not the original RETFound model and Labrador is a blood and clinical model"

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

files = {}
for tag, p in (("AG03", AG03), ("AG06", AG06)):
    raw = p.read_bytes()
    files[tag] = (str(p.relative_to(ROOT)), hashlib.sha256(raw).hexdigest(), json.loads(raw))
a3 = files["AG03"][2]
a6 = files["AG06"][2]
assert a3["patient_level_output_emitted"] is False and a6["patient_level_output_emitted"] is False


def get(doc, key):
    for part in key.split("/"):
        doc = doc[int(part)] if isinstance(doc, list) else doc[part]
    return doc


basis = []


def add(model, col, value, tag, key, expected, text):
    """Record one fact behind one cell, after checking the aggregate holds it."""
    got = get(files[tag][2], key)
    ok = expected(got) if callable(expected) else got == expected
    assert ok, (model, col, key, got)
    basis.append(dict(model=model, attribute=col, value=value, basis=text, source_file=files[tag][0],
                      source_key=key, recorded_value=json.dumps(got), source_sha256=files[tag][1]))


label_idx = a3["disclosures"].index(LABEL_DISCLOSURE)
labrador_idx = a3["disclosures"].index(LABRADOR_DISCLOSURE)
native = "parameters/native/arms"

# BRAN.
add("BRAN", "Retina", "Yes", "AG03", f"{native}/bran_native_retinal_head", "retinal",
    "BRAN has a native retinal route, scored as arm bran_native_retinal_head.")
add("BRAN", "Clinical", "Yes", "AG03", f"{native}/bran_native_clinical_head", "clinical",
    "BRAN has a native clinical route, scored as arm bran_native_clinical_head.")
add("BRAN", "Either or both", "Yes", "AG03", native,
    {"bran_native_clinical_head": "clinical", "bran_native_heads": "both", "bran_native_retinal_head": "retinal"},
    "The same native heads score the clinical route, the retinal route and both together.")
add("BRAN", COLS[3], "Yes", "AG03", "parameters/native/head", lambda v: "192 to 26" in v and "refit" not in v,
    "Condition outputs. A frozen joint head maps the 192-dimensional state to 26 condition probabilities.")
add("BRAN", COLS[3], "Yes", "AG06", "native_heads_refit", False,
    "Blood count outputs. The erased blood count analysis scores the BRAN estimates without refitting the native heads.")
add("BRAN", COLS[4], "Yes", "AG03", f"disclosures/{label_idx}", LABEL_DISCLOSURE,
    "The BRAN encoder and native heads saw the 26 condition labels in outer-fold training.")

# Retinal image foundation models.
for model, key in IMAGE.items():
    single, combined = f"{key}_age", f"{key}_clinical_age"
    add(model, "Retina", "Yes", "AG03", f"results/readout/{single}", "tuned_logistic",
        f"Retinal image model. Fig. 3c scores arm {single}, a tuned logistic readout of its retinal features with age.")
    add(model, "Clinical", "No", "AG03", f"results/readout/{combined}", "tuned_logistic",
        f"The model reads no clinical values. They enter only in the separate combined arm {combined} of Extended "
        "Data Fig. 1, where clinical values are added beside its features.")
    add(model, "Either or both", "No", "AG03", f"results/readout/{single}", "tuned_logistic",
        "The model reads one modality.")
    add(model, COLS[3], "No", "AG03", f"results/readout/{single}", "tuned_logistic",
        "No native output head. Conditions are scored by a logistic readout fitted on outer-training labels.")
    add(model, COLS[4], "No", "AG03", f"disclosures/{label_idx}", LABEL_DISCLOSURE,
        "The foundation models did not see the condition labels.")

# Labrador.
add("Labrador", "Retina", "No", "AG03", f"disclosures/{labrador_idx}", LABRADOR_DISCLOSURE,
    "Labrador is a blood and clinical model. Fig. 3c scores arm labrador_clinical_age.")
add("Labrador", "Clinical", "Yes", "AG03", "results/readout/labrador_clinical_age", "tuned_logistic",
    "Fig. 3c scores arm labrador_clinical_age, a tuned logistic readout of its clinical features with age.")
add("Labrador", "Either or both", "No", "AG03", "results/readout/labrador_clinical_age", "tuned_logistic",
    "The model reads one modality. Retinal features enter only in the combined arm of Extended Data Fig. 1.")
add("Labrador", COLS[3], "No", "AG03", "results/readout/labrador_clinical_age", "tuned_logistic",
    "No native output head. Conditions are scored by a logistic readout fitted on outer-training labels.")
add("Labrador", COLS[4], "No", "AG03", f"disclosures/{label_idx}", LABEL_DISCLOSURE,
    "The foundation models did not see the condition labels.")

# Fold the basis into the wide design table. Every cell must have one value.
table = {m: {} for m in MODELS}
for b in basis:
    prev = table[b["model"]].setdefault(b["attribute"], b["value"])
    assert prev == b["value"], (b["model"], b["attribute"])
assert all(sorted(table[m]) == sorted(COLS) for m in MODELS), table
rows = [dict(model=m, **{c: table[m][c] for c in COLS}) for m in MODELS]

out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "fig3b_model_inputs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["model"] + COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
with open(out_dir / "fig3b_model_inputs_basis.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(basis[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(basis)
print("wrote", out_dir / "fig3b_model_inputs.csv", len(rows), "rows and the basis table with", len(basis), "rows")
