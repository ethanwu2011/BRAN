"""Write fig5d_injury_negative_control.csv, the injury mortality negative control of the NHANES 1999 to 2004 mortality
analysis.

The Results report this control in one sentence. The value is read at full precision from the
aggregate that fig5d_mortality.csv also reads, base adjustment set, hazard ratio per SD of BRAN reference distance.

Run with python -I extract/extract_fig5d_injury_control.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL = "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/EXECUTE_ATTEMPT1/aggregate.json"
AGG = ROOT / REL
ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

raw = AGG.read_bytes()
sha = hashlib.sha256(raw).hexdigest()
with open(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data" / "fig5d_mortality.csv") as f:
    assert {r["source_file"] for r in csv.DictReader(f)} == {REL}
ep = json.loads(raw)["result"]["outcomes"]["part_h"]["endpoints"]["injury_negative_control"]
assert ep["status"] == "fitted"
rows = []
for model, label in (("base", "Base adjustment"), ("base_plus_raw_labs", "Base adjustment plus 19 laboratory values")):
    m = ep["models"][model]["bran_reference_distance_per_sd"]
    assert m["ci95_low"] < m["ratio"] < m["ci95_high"]
    rows.append(dict(outcome="Injury mortality (negative control)", model=label, term="BRAN reference distance per SD",
                     hazard_ratio=repr(m["ratio"]), ci_low=repr(m["ci95_low"]), ci_high=repr(m["ci95_high"]),
                     p_value=repr(m["p_value"]), source_file=REL,
                     source_key=f"result/outcomes/part_h/endpoints/injury_negative_control/models/{model}/"
                                "bran_reference_distance_per_sd", source_sha256=sha))
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "fig5d_injury_negative_control.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "rows, source sha256", sha[:12])
