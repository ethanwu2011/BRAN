"""Write source_data/fig1a_training_sources.csv for Fig. 1a.

Lower bounds on the people (and, for BRSET, the retinal photographs) that each
training source contributed to fold 0 of the continuation stage, the final
training stage of BRAN. They are read from the E4 aggregate
(patient_level_output_emitted is False). The aggregate stores every count as a
lower bound rounded down to a multiple of 20 (keys ending in _lower_bound_20,
and RESULTS.md next to it says so). Counts are per source. The aggregate marks
fold exposures as not to be summed and cross-source identity as unresolved,
which the script asserts, so the CSV carries no total.

The kind of each source (retina only, paired, clinical only) is the
training_role the aggregate stores for it. The source labels are the names the
figure prints. Nothing is rounded or recomputed here.

Run with python extract/extract_fig1a_training_sources.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGG = ROOT / "BRAN_R7_TRAINING_EXPOSURE_E4_2026-09-25" / "aggregate_table.json"
OUT_NAME = "fig1a_training_sources.csv"

# (dataset key in the aggregate, label printed in Fig. 1a, kind printed in Fig. 1a, count key, unit)
ROWS = [
    ("brset", "BRSET", "Retina only", "source_local_people_lower_bound_20", "people"),
    ("brset", "BRSET", "Retina only", "unique_retinal_images_lower_bound_20", "photographs"),
    ("aireadi", "AI-READI", "Retina and clinical, paired", "paired_people_lower_bound_20", "people"),
    ("eicu", "eICU", "Clinical only", "source_local_people_lower_bound_20", "people"),
    ("mimiciv", "MIMIC-IV", "Clinical only", "source_local_people_lower_bound_20", "people"),
    ("nwicu", "NWICU", "Clinical only", "source_local_people_lower_bound_20", "people"),
    ("nhanes_exposed", "NHANES", "Clinical only", "source_local_people_lower_bound_20", "people"),
    ("mimiciii", "MIMIC-III", "Clinical only", "source_local_people_lower_bound_20", "people"),
]
ROLE_OF_KIND = {"Retina only": "retinal-only", "Retina and clinical, paired": "paired", "Clinical only": "clinical-only"}

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out = Path(ap.parse_args().out_dir) / OUT_NAME

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
assert d["schema"] == "bran-r7-training-exposure-e4-aggregate", d["schema"]
assert d["status"] == "authenticated_completed", d["status"]
assert d["patient_level_output_emitted"] is False
assert d["stage"] == "R7_continuation_fold0", d["stage"]
fold0 = d["fold0_exposure"]
assert fold0["fold_exposures_must_not_be_summed"] is True and d["fold_exposures_must_not_be_summed"] is True
assert fold0["cross_source_identity_resolved"] is False and fold0["global_unique_people"] is None
per_source = fold0["per_source"]
assert sorted(per_source) == sorted({k for k, *_ in ROWS}), sorted(per_source)
# The rows list repeats the per-source block. Both must agree.
rows_by_source = {r["source"]: r for r in d["rows"]}
assert sorted(rows_by_source) == sorted(per_source)

rows = []
for order, (key, label, kind, count_key, unit) in enumerate(ROWS, 1):
    role = d["source_roles"][key]
    assert role == ROLE_OF_KIND[kind] == rows_by_source[key]["training_role"], (key, role, kind)
    assert rows_by_source[key]["stage"] == d["stage"]
    n = per_source[key][count_key]
    assert n == rows_by_source[key]["counts"][count_key], (key, count_key)
    assert isinstance(n, int) and n > 0 and n % 20 == 0, (key, count_key, n)
    rows.append(dict(row_order=order, kind=kind, source=label, dataset_key=key, training_role=role, unit=unit,
                     count_at_least=n, count_rounding="lower bound rounded down to a multiple of 20",
                     stage=d["stage"], source_file=str(AGG.relative_to(ROOT)),
                     source_key=f"fold0_exposure/per_source/{key}/{count_key}", source_sha256=sha))
# BRSET contributes photographs as well as people. The photograph count is the
# unique retinal image count, which the aggregate also stores as unique examples.
assert per_source["brset"]["unique_retinal_images_lower_bound_20"] == per_source["brset"]["unique_examples_lower_bound_20"]

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "rows, source sha256", sha[:12])
