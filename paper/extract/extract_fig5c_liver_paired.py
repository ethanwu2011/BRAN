"""Write source_data/fig5c_liver_paired_change.csv, the full post hoc liver marker family behind Fig. 6c.

fig5c_liver.csv holds the four points that Fig. 6c draws. This table holds the post hoc analysis that added log
platelet count, log albumin and log total bilirubin, each with its square, to the base adjustment in the
participants of the August 2021 to August 2023 NHANES cycle who had all three markers. It has six rows.

  bran_base, raw_base          base adjustment refitted in the same participants, point estimates only
                               (analysis/base_references/<slot>)
  bran_extended, raw_extended  coefficient with the markers added (analysis/effects/<slot>)
  bran_change, raw_change      paired change, extended minus base coefficient in the same participants
                               (analysis/effects/<slot>), in log-stiffness coefficient units only, because the
                               run's analysis plan excludes a percentage attenuation ratio

The two extended coefficients and the two paired changes form one four-position Holm family (family_size 4 in
the aggregate). Intervals are two-sided 98.75% t intervals with the design degrees of freedom. Every value is
read at full precision from the run aggregate BRAN_LIVER_MARKER_D123_ATTEMPT1/aggregate.json and checked
against the report tables BRAN_LIVER_MARKER_D123_REPORT_V1/effects.tsv and base_references.tsv. Cells that do
not apply (a percent for a paired change, an interval or P value for a base reference) are empty.

Run with python extract/extract_fig5c_liver_paired.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D123 = ROOT / "BRAN_LIVER_MARKER_D123_ATTEMPT1" / "aggregate.json"
D123_EFFECTS = ROOT / "BRAN_LIVER_MARKER_D123_REPORT_V1" / "effects.tsv"
D123_BASE = ROOT / "BRAN_LIVER_MARKER_D123_REPORT_V1" / "base_references.tsv"
OUT_NAME = "fig5c_liver_paired_change.csv"

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)


def tsv(p):
    lines = p.read_text(encoding="utf-8").splitlines()
    head = lines[0].split("\t")
    return {r["slot"]: r for r in (dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln)}


raw = D123.read_bytes()
SHA = hashlib.sha256(raw).hexdigest()
FILE = str(D123.relative_to(ROOT))
agg = json.loads(raw)
assert agg["patient_content_emitted"] is False and agg["encoder_updated"] is False
an = agg["analysis"]
assert an["interval_percent"] == 98.75 and an["family_size"] == 4
eff, base = an["effects"], an["base_references"]
rep_eff, rep_base = tsv(D123_EFFECTS), tsv(D123_BASE)

PROFILE = {"bran": "BRAN", "raw": "Raw measurements"}
UNIT_LOG = "log kPa coefficient per SD of the original 2017 to 2018 profile"
UNIT_CHANGE = "change in log kPa coefficient per SD of the original 2017 to 2018 profile"
UNIT_PCT = "percent difference in conditional geometric mean liver stiffness per SD of the original 2017 to 2018 profile"
COLS = ["row", "slot", "profile", "quantity", "estimate_log", "ci_low_log", "ci_high_log", "estimate_pct", "ci_low_pct",
        "ci_high_pct", "interval_level", "p_unadjusted", "p_holm", "n", "design_df", "unit_log", "unit_pct",
        "source_file", "source_key", "source_sha256"]


def f(x):
    """Full-precision text of an aggregate float (repr), or an int as is."""
    assert not isinstance(x, bool)
    return repr(x) if isinstance(x, float) else str(x)


rows = []
for prof in ("bran", "raw"):
    slot = f"{prof}_base"
    b = base[slot]
    assert b["available"] is True
    r = rep_base[slot]
    assert r["available"] == "true"
    assert float(r["point_log_coefficient"]) == b["log_coefficient"] and float(r["point_percent_difference"]) == b["percent_difference"], slot
    rows.append(dict(slot=slot, profile=PROFILE[prof], quantity="Base adjustment, participants with all three markers",
                     estimate_log=f(b["log_coefficient"]), ci_low_log="", ci_high_log="", estimate_pct=f(b["percent_difference"]),
                     ci_low_pct="", ci_high_pct="", interval_level="", p_unadjusted="", p_holm="", n="", design_df="",
                     unit_log=UNIT_LOG, unit_pct=UNIT_PCT, source_file=FILE, source_key=f"analysis/base_references/{slot}",
                     source_sha256=SHA))
for prof in ("bran", "raw"):
    slot = f"{prof}_extended"
    e = eff[slot]
    assert e["status"] == "supported" and e["ci98_75_low_log"] < e["log_coefficient"] < e["ci98_75_high_log"]
    r = rep_eff[slot]
    assert r["status"] == "supported"
    want = (e["log_coefficient"], e["ci98_75_low_log"], e["ci98_75_high_log"], e["percent_difference"],
            e["ci98_75_low_percent_difference"], e["ci98_75_high_percent_difference"], e["p_unadjusted"], e["p_holm"])
    got = tuple(float(r[k]) for k in ("estimate_log_coefficient", "ci_98_75_low_log", "ci_98_75_high_log", "estimate_percent_difference",
                                      "ci_98_75_low_percent_difference", "ci_98_75_high_percent_difference", "p_unadjusted", "p_holm"))
    assert got == want, (slot, got, want)
    assert int(r["n"]) == e["n"] and int(r["design_df"]) == e["df"]
    rows.append(dict(slot=slot, profile=PROFILE[prof], quantity="Markers added to the base adjustment",
                     estimate_log=f(e["log_coefficient"]), ci_low_log=f(e["ci98_75_low_log"]), ci_high_log=f(e["ci98_75_high_log"]),
                     estimate_pct=f(e["percent_difference"]), ci_low_pct=f(e["ci98_75_low_percent_difference"]),
                     ci_high_pct=f(e["ci98_75_high_percent_difference"]), interval_level=f(an["interval_percent"]),
                     p_unadjusted=f(e["p_unadjusted"]), p_holm=f(e["p_holm"]), n=f(e["n"]), design_df=f(e["df"]),
                     unit_log=UNIT_LOG, unit_pct=UNIT_PCT, source_file=FILE, source_key=f"analysis/effects/{slot}", source_sha256=SHA))
for prof in ("bran", "raw"):
    slot = f"{prof}_change"
    e = eff[slot]
    assert e["status"] == "supported" and e["ci98_75_low_log_change"] < e["log_coefficient_change"] < e["ci98_75_high_log_change"]
    r = rep_eff[slot]
    assert r["status"] == "supported" and r["estimate_percent_difference"] == "" and r["units"] == "change in log kPa coefficient per original J profile SD"
    want = (e["log_coefficient_change"], e["ci98_75_low_log_change"], e["ci98_75_high_log_change"], e["p_unadjusted"], e["p_holm"])
    got = tuple(float(r[k]) for k in ("estimate_log_coefficient", "ci_98_75_low_log", "ci_98_75_high_log", "p_unadjusted", "p_holm"))
    assert got == want, (slot, got, want)
    assert int(r["n"]) == e["n"] and int(r["design_df"]) == e["df"]
    # the change is the extended minus the base coefficient (agrees to floating point, the run computes it from influence vectors)
    assert abs(e["log_coefficient_change"] - (eff[f"{prof}_extended"]["log_coefficient"] - base[f"{prof}_base"]["log_coefficient"])) < 1e-12
    rows.append(dict(slot=slot, profile=PROFILE[prof], quantity="Paired change, markers added minus base adjustment, same participants",
                     estimate_log=f(e["log_coefficient_change"]), ci_low_log=f(e["ci98_75_low_log_change"]),
                     ci_high_log=f(e["ci98_75_high_log_change"]), estimate_pct="", ci_low_pct="", ci_high_pct="",
                     interval_level=f(an["interval_percent"]), p_unadjusted=f(e["p_unadjusted"]), p_holm=f(e["p_holm"]),
                     n=f(e["n"]), design_df=f(e["df"]), unit_log=UNIT_CHANGE, unit_pct="", source_file=FILE,
                     source_key=f"analysis/effects/{slot}", source_sha256=SHA))
for i, row in enumerate(rows, 1):
    row["row"] = str(i)

out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / OUT_NAME
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
print("wrote", out, len(rows), "rows")
