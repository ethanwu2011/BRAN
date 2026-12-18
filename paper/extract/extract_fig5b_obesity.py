"""Write the two Source Data CSVs of Fig. 6b (glycemic groups among participants with obesity).

fig5b_groups.csv    mean BMI and mean CGM glucose of the three groups of the combined
                    (blood, retina and age) route in the evaluation fold
fig5b_recovery.csv  log loss in bits per person for recovering the group label, three
                    input sets each without and with the retinal-only state

Sources
  AG14  obesity modality aggregate (attempt 4). Group means are read from
        result/clinical/profiles/combined/groups/<g>. The result/clinical block
        is the evaluation fold (heldout_outcomes_used is True). The report table
        group_means.tsv (role evaluation, route combined) prints the same means
        to four decimals, and the script checks that rounding.
  AG15  obesity label recovery aggregate. Log loss and its 95% percentile
        interval from 1,000 evaluation-participant bootstrap draws paired across
        arms (seed 106222) are read from result/recovery/arms/<arm>. The report
        table arm_metrics.tsv prints them to four decimals, and the script
        checks that rounding.

All numbers are read from the aggregates at full precision.

Group letters. Group A, B and C are combined-route groups 0, 1 and 2. Group C
is the target group of the analysis (result/clinical/target_combined_label is
2), the one the figure highlights.

Arm labels, as the recovery report defines them (clinical_reading.txt).
  raw    All clinical inputs (all eligible clinical fields and age)
  G      Age, BMI, glucose, HbA1c (the four-input glycemic context block)
  state  Clinical state + glycemia (the clinical-only BRAN state with the G inputs)
  <arm>_eye adds the separate retinal-only state.

Run with python extract/extract_fig5b_obesity.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AG14 = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT4" / "aggregate.json"
AG14_REPORT = ROOT / "BRAN_R7_OBESITY_MODALITY_REPORT_V2_2026-10-22" / "group_means.tsv"
AG15 = ROOT / "BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1" / "aggregate.json"
AG15_PROTOCOL = ROOT / "BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1" / "protocol.json"
AG15_REPORT = ROOT / "BRAN_R7_OBESITY_RECOVERY_REPORT_V3_2026-10-22" / "arm_metrics.tsv"
GROUPS = [("0", "Group A"), ("1", "Group B"), ("2", "Group C")]
INPUTS = [("raw", "All clinical inputs"), ("G", "Age, BMI, glucose, HbA1c"), ("state", "Clinical state + glycemia")]
RETINA = [("", "Without retina"), ("_eye", "With retina")]

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)


def load(p):
    raw = p.read_bytes()
    return str(p.relative_to(ROOT)), hashlib.sha256(raw).hexdigest(), raw


def round4(v):
    return Decimal(repr(v)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def tsv(p):
    lines = p.read_text().splitlines()
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:] if ln]


# Group means.
f14, s14, raw14 = load(AG14)
d14 = json.loads(raw14)
assert d14["patient_rows_values_identifiers_states_or_assignments_emitted"] is False
assert d14["bootstrap_draws_emitted"] is False
clin = d14["result"]["clinical"]
assert clin["status"] == "supported" and clin["heldout_outcomes_used"] is True
assert clin["target_combined_label"] == 2 == d14["result"]["structure"]["target_combined_label"]
prof = clin["profiles"]["combined"]
assert prof["status"] == "supported"
report14 = [r for r in tsv(AG14_REPORT) if r["role"] == "evaluation" and r["route"] == "combined"]
rows_g = []
for g, label in GROUPS:
    grp = prof["groups"][g]
    assert grp["support"] == "supported"
    bmi, cgm = grp["bmi"], grp["raw_cgm"]
    assert bmi["status"] == "reported" and cgm["status"] == "reported", g
    for measure, value in (("bmi", bmi["mean"]), ("raw_cgm", cgm["mean"])):
        hit = [r for r in report14 if r["combined_reference_group"] == g and r["measure"] == measure]
        assert len(hit) == 1 and hit[0]["status"] == "reported", (g, measure)
        assert Decimal(hit[0]["mean"]) == round4(value), (g, measure, hit[0]["mean"], value)
    rows_g.append(dict(group=label, mean_bmi=repr(bmi["mean"]), mean_cgm_glucose=repr(cgm["mean"]),
                       group_index=int(g), is_target_group=int(g) == clin["target_combined_label"],
                       route="combined (blood, retina and age)", role="evaluation", bmi_unit="kg/m^2",
                       cgm_unit="mg/dL", source_file=f14,
                       source_key=f"result/clinical/profiles/combined/groups/{g}/bmi/mean and /raw_cgm/mean",
                       source_sha256=s14))

# Label recovery.
f15, s15, raw15 = load(AG15)
d15 = json.loads(raw15)
assert d15["patient_rows_values_identifiers_states_assignments_scores_or_probabilities_emitted"] is False
assert d15["bootstrap_draws_emitted"] is False
assert hashlib.sha256(AG15_PROTOCOL.read_bytes()).hexdigest() == d15["protocol_sha256"]
rec = d15["result"]["recovery"]
assert rec["status"] == "completed" and rec["estimand"] == "fixed_R7_H_membership_recovery_logloss_bits_per_person"
boot = rec["bootstrap"]
assert boot["replicates"] == 1000 and boot["jointly_valid_draws"] == 1000, boot
report15 = {r["arm"]: r for r in tsv(AG15_REPORT)}
rows_r = []
for arm0, inputs in INPUTS:
    for suffix, retina in RETINA:
        arm = arm0 + suffix
        a = rec["arms"][arm]
        assert a["status"] == "supported", arm
        ll = a["logloss_bits_per_person"]
        lo, hi = ll["ci95"]
        assert ll["bootstrap_successes"] == 1000 and lo < ll["mean"] < hi, arm
        r = report15[arm]
        assert r["status"] == "supported"
        for col, v in (("logloss_mean", ll["mean"]), ("logloss_ci95_low", lo), ("logloss_ci95_high", hi)):
            assert Decimal(r[col]) == round4(v), (arm, col, r[col], v)
        rows_r.append(dict(inputs=inputs, retina=retina, log_loss=repr(ll["mean"]), ci_low=repr(lo), ci_high=repr(hi),
                           arm_key=arm, unit="bits per person", interval="95% percentile, paired bootstrap",
                           bootstrap_draws=boot["replicates"], bootstrap_seed=boot["seed"], source_file=f15,
                           source_key=f"result/recovery/arms/{arm}/logloss_bits_per_person", source_sha256=s15))

out_dir.mkdir(parents=True, exist_ok=True)
for name, rows in (("fig5b_groups.csv", rows_g), ("fig5b_recovery.csv", rows_r)):
    with open(out_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_dir / name, len(rows), "rows")
