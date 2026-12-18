"""Write source_data/fig5d_mortality.csv for Fig. 6d (distance from health and mortality).

All-cause mortality hazard ratio per SD of the BRAN distance from a healthy
KNHANES 2022 reference, in NHANES 1999 to 2004 adults aged 40 to 79 (part H of
the death replication run), from survey-weighted Cox models.

  Base adjustment             result/outcomes/part_h/endpoints/all_cause/models/base
  19 laboratory values added  result/outcomes/part_h/endpoints/all_cause/models/base_plus_raw_labs

Both rows are read from the aggregate (AG19,
patient_level_output_emitted and per_person_rows_written False). The aggregate
stores each hazard ratio and its 95% interval rounded to four decimals, and
the CSV copies them unchanged into hazard_ratio, hr_ci95_low and hr_ci95_high.
The figure draws 100 x (HR - 1), the percent higher hazard per SD, which the
legend states. The script computes that in exact decimal arithmetic from the
stored four-decimal values, so the percent columns carry no float error and no
further rounding. The same two models are family members P2 and S6 of the
aggregate, and the script checks that both records agree. The number 19 is the
count of raw laboratory fields the run lists (unit_concordance_u1/ratios),
which its report calls "Plus 19 raw labs".

Run with python extract/extract_fig5d_mortality.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "BRAN_NATMED_PHASE2_2026-10-05" / "death_replication_9904" / "EXECUTE_ATTEMPT1"
AGG = RUN / "aggregate.json"
REPORT = RUN / "report.md"
MODELS = [("Base adjustment", "base", "P2", "primary"),
          ("19 laboratory values added", "base_plus_raw_labs", "S6", "key_secondary")]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
d = json.loads(raw)
assert d["patient_level_output_emitted"] is False and d["per_person_rows_written"] is False
assert d["status"] == "completed" and d["result"]["status"] == "completed"
res = d["result"]
n_labs = len(res["unit_concordance_u1"]["ratios"])
assert n_labs == 19 and "Plus 19 raw labs" in REPORT.read_text()
endpoint = res["outcomes"]["part_h"]["endpoints"]["all_cause"]


def pct(hr):
    return format((Decimal(repr(hr)) - 1) * 100, "f").rstrip("0").rstrip(".")


rows = []
for label, model, member, family in MODELS:
    m = endpoint["models"][model]
    assert m["status"] == "fitted", model
    e = m["bran_reference_distance_per_sd"]
    fam = res["families"][family]["members"][member]
    assert (fam["part"], fam["endpoint"], fam["model"], fam["exposure"]) == ("H", "all_cause", model,
                                                                              "bran_reference_distance"), member
    assert fam["per_sd"] == e, member
    assert e["ci95_low"] < e["ratio"] < e["ci95_high"], model
    rows.append(dict(adjustment=label, pct_higher_hazard=pct(e["ratio"]), ci_low=pct(e["ci95_low"]),
                     ci_high=pct(e["ci95_high"]), hazard_ratio=repr(e["ratio"]), hr_ci95_low=repr(e["ci95_low"]),
                     hr_ci95_high=repr(e["ci95_high"]), transform="100 x (HR - 1), exact decimal",
                     stored_decimals=4, family_member=member, holm_p_value=repr(fam["holm_p_value"]),
                     source_file=str(AGG.relative_to(ROOT)),
                     source_key=f"result/outcomes/part_h/endpoints/all_cause/models/{model}/bran_reference_distance_per_sd",
                     source_sha256=sha))

out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "fig5d_mortality.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out_dir / "fig5d_mortality.csv", len(rows), "rows")
