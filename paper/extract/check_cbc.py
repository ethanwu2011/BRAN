#!/usr/bin/env python3
"""Check of the blood count source data (CSV files with the prefix cbc_ in ../source_data).

Part 1 re-reads the aggregates with its own code (nothing is imported from extract_cbc.py and,
wherever the aggregates hold a second copy of a number, a different copy is read than the one the
extract script used) and asserts that every CSV value equals its source value.

Part 1 also establishes the cohort of every row. For the Figure_5 files, and for panel a (BRAN rows)
and panel e of the Extended Data figure, the row must be reproduced by the exact MAE values that
core_claims.json stores for that cohort and must not be reproduced by the other cohort. For the other
Extended Data rows the cohort is the one that the methods note of the locked source states.

The eight Extended Data files are compared with both copies inside the locked source data of the
ridge comparator figure (panels and draw), with earlier aggregates wherever they hold the same
number, and with the identities the source states (for example, panel b equals the gap between the
BRAN and Ridge points of panel a).

Part 1 ends with the provenance columns. Every row must name one file of ../aggregates in
source_file, the row's position and selecting fields in source_key, and that file's SHA-256 in
source_sha256. The keys are rebuilt here from the aggregates and compared as text. Files with a
value_label column end with display_label after those three columns. It must equal value_label,
except that red cells and white cells print as RBC and WBC, the abbreviations of Fig. 5a and the
legends.

Part 2 reads the CSVs the way a plotting script does (pandas) and asserts that the numbers survive
a default read and that the reference-interval text survives the read that SPEC_cbc.md prescribes.

Part 3 asserts the statements of SPEC_cbc.md that depend on CSV or aggregate values (axis ranges of
the old figure against the plotted values, whiskers beyond the outer ticks, the off-scale slopes,
the cohort of each file, the locked controls source, the paired effect of the retina on the BRAN
series of panel a and the panels whose BRAN series share a row and so need a second cue).

Part 4 prints each statement of the Extended Data legend next to the CSV values that bear on it,
the numbers that the manuscript text and legends quote, and the rounded numbers of the methods note
of the source, so that a person can compare them. Part 4 asserts nothing.

Run with python extract/check_cbc.py
"""
import csv
import hashlib
import json
import math
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "aggregates"
SRC = ROOT / "source_data"

fig4 = json.loads((AGG / "cbc_fig4_source_data.json").read_text(encoding="utf-8"))
core = json.loads((AGG / "core_claims.json").read_text(encoding="utf-8"))
fig2 = json.loads((AGG / "Figure2_locked_condition_source_data.json").read_text(encoding="utf-8"))
text = (AGG / "manuscript_text_with_old_numbering.md").read_text(encoding="utf-8")

# Printed label to (name in the aggregates, short key in the aggregates, unit in the aggregates)
NAMES = {
    "Hemoglobin": ("Haemoglobin", "hemoglobin", "g/dL"),
    "Hematocrit": ("Haematocrit", "hct", "%"),
    "Red cells": ("Red cells", "rbc", "10^6/µL"),
    "MCV": ("MCV", "mcv", "fL"),
    "MCH": ("MCH", "mch", "pg"),
    "MCHC": ("MCHC", "mchc", "g/dL"),
    "RDW": ("RDW", "rdw", "%"),
    "White cells": ("White cells", "wbc", "10^3/µL"),
    "Platelets": ("Platelets", "plt", "10^3/µL"),
}
ROW_ORDER = list(NAMES)
PRINT_UNIT = {"g/dL": "g/dL", "%": "%", "fL": "fL", "pg": "pg", "10^6/µL": "10⁶/µL", "10^3/µL": "10³/µL"}
# Label printed on the figures (display_label), typed here independently of extract_cbc.py.
DISPLAY = {label: {"Red cells": "RBC", "White cells": "WBC"}.get(label, label) for label in NAMES}

n_checked = 0
covered = {}


def load(name):
    with (SRC / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert rows, name
    for r in rows:
        for k, v in r.items():
            assert "aem" not in v or k.startswith("source_"), f"{name}: British spelling in column {k}: {v}"
    covered[name] = {(i, c): False for i in range(len(rows)) for c in rows[0] if not c.startswith("source_")}
    return rows


def eq(name, i, row, column, source, what=""):
    """Assert that one CSV cell equals one source value. Floats must match to the last digit."""
    global n_checked
    got = row[column]
    if source is None:
        ok = got == ""
    elif isinstance(source, bool):
        ok = got == ("True" if source else "False")
    elif isinstance(source, int):
        ok = got == str(source)
    elif isinstance(source, float):
        ok = float(got) == source and got == repr(source)
    else:
        ok = got == source
    assert ok, f"{name} row {i + 2} column {column}: CSV {got!r} differs from source {source!r} {what}"
    covered[name][(i, column)] = True
    n_checked += 1


def known(name, i, row, column, allowed):
    """Assert that a key cell is one of the keys this check knows how to verify."""
    global n_checked
    assert row[column] in allowed, f"{name} row {i + 2} column {column}: unknown key {row[column]!r}"
    covered[name][(i, column)] = True
    n_checked += 1


def close(a, b, what, rel=1e-12):
    assert math.isclose(a, b, rel_tol=rel, abs_tol=1e-15), f"{what}: {a!r} versus {b!r}"


def all_covered(name):
    missed = [k for k, v in covered[name].items() if not v]
    assert not missed, f"{name}: cells never compared with a source: {missed[:5]}"


def records(panel):
    p = fig4["panels"][panel]
    return [dict(zip(p["columns"], r)) for r in p["rows"]]


def labels(name, i, row, label):
    """The label, key, order and unit columns that every per-value file shares."""
    known(name, i, row, "value_label", NAMES)
    agg_name, short, unit = NAMES[label]
    eq(name, i, row, "value_order", ROW_ORDER.index(label) + 1)
    eq(name, i, row, "value_key", label.lower().replace(" ", "_"))
    if "display_label" in row:
        eq(name, i, row, "display_label", DISPLAY[label])
    if "unit" in row:
        eq(name, i, row, "unit", unit)
        eq(name, i, row, "unit_label", PRINT_UNIT[unit])
    return agg_name, short


# The two cohorts for which core_claims stores exact MAE values, arm by arm.
populations = core["completion"]["exact_native_mae_by_population"]
assert set(populations) == {"cbc_cohort", "cbc_cohort_with_retina"}, sorted(populations)
OTHER = {"cbc_cohort": "cbc_cohort_with_retina", "cbc_cohort_with_retina": "cbc_cohort"}

# Part 1. Every CSV value against the aggregates.

# cbc_b_mae.csv. Three copies of the numbers exist. All three must agree with the CSV.
F = "cbc_b_mae.csv"
rows = load(F)
assert len(rows) == 27
tsv_lines = (AGG / "Figure3_whole_CBC_aggregate_MAE.tsv").read_text(encoding="utf-8").splitlines()
head = tsv_lines[0].split("\t")
tsv = {}
for line in tsv_lines[1:]:
    parts = dict(zip(head, line.split("\t")))
    tsv[(parts["analyte"], parts["setting"])] = parts
json_d = {(r["field"], r["setting"]): r for r in records("d") if r["element"] == "MAE, bracket half-width"}
core_t = {(r[0], r[1]): r for r in core["completion"]["table_all_nine_maes"]}
assert len(tsv) == len(json_d) == len(core_t) == 27
SETTING_COLUMNS = {
    # setting: (order, key, is_bran, is_reference, shown_in_table, arm in core_claims)
    # The table shows BRAN with retina and the training median, the comparison the text cites it for.
    "BRAN with retina": (1, "bran_with_retina", True, False, True, "bran_i_cbc_hidden_with_retina"),
    "Retina and age": (2, "retina_and_age", True, False, False, "bran_iii_retina_and_age_only"),
    "Training median": (3, "training_median", False, True, True, "training_median"),
}
assert core["completion"]["table_population"] == "cbc_cohort_with_retina"
median_b = {}
for i, r in enumerate(rows):
    agg_name, short = labels(F, i, r, r["value_label"])
    known(F, i, r, "setting_label", SETTING_COLUMNS)  # the setting names are those of the TSV
    key = (agg_name, r["setting_label"])
    order, skey, is_bran, is_ref, in_table, arm = SETTING_COLUMNS[r["setting_label"]]
    eq(F, i, r, "setting_order", order)
    eq(F, i, r, "setting_key", skey)
    eq(F, i, r, "is_bran", is_bran)
    eq(F, i, r, "is_reference", is_ref)
    eq(F, i, r, "shown_in_table", in_table)
    t, j, c = tsv[key], json_d[key], core_t[key]
    for column, tcol, jcol, cidx in [
        ("mae", "mae_estimate", "estimate", 2),
        ("mae_ci_low", "ci95_low", "low_or_ci95_low", 3),
        ("mae_ci_high", "ci95_high", "high_or_ci95_high", 4),
    ]:
        eq(F, i, r, column, t[tcol], "(TSV text)")
        eq(F, i, r, column, j[jcol], "(cbc_fig4 panels.d)")
        eq(F, i, r, column, c[cidx], "(core_claims table_all_nine_maes)")
    eq(F, i, r, "mae_ratio_to_training_median", t["ratio_to_fixed_training_median_mae"], "(TSV text)")
    eq(F, i, r, "n_at_least", t["n_floor20"], "(TSV text)")
    eq(F, i, r, "n_at_least", j["n_floor20"], "(cbc_fig4 panels.d)")
    assert t["unit"] == j["unit"] == c[5] == r["unit"]
    # Cohort. core_claims names the population of this table, that population holds exactly these
    # numbers for the arm, and the other population does not.
    eq(F, i, r, "cohort", core["completion"]["table_population"], "(core_claims completion.table_population)")
    mine = populations[r["cohort"]][short][arm]
    eq(F, i, r, "mae", mine["value"], f"(core_claims {r['cohort']} {arm})")
    eq(F, i, r, "mae_ci_low", mine["ci95"][0], f"(core_claims {r['cohort']} {arm})")
    eq(F, i, r, "mae_ci_high", mine["ci95"][1], f"(core_claims {r['cohort']} {arm})")
    theirs = populations[OTHER[r["cohort"]]][short].get(arm)
    assert theirs is None or theirs["value"] != float(r["mae"]), f"{F} row {i + 2}: the other cohort holds the same MAE"
    if key[1] == "Training median":
        median_b[r["value_label"]] = float(r["mae"])
for r in rows:  # the stored ratio is the MAE over the training-median MAE of the same value
    close(float(r["mae"]) / median_b[r["value_label"]], float(r["mae_ratio_to_training_median"]), f"{F} ratio {r['value_label']}")
assert [(r["value_label"], r["setting_label"]) for r in rows] == [(v, s) for v in ROW_ORDER for s in SETTING_COLUMNS]
# The table rows are BRAN with retina and the training median for each value, and BRAN is the lower.
table = [r for r in rows if r["shown_in_table"] == "True"]
assert [(r["value_label"], r["setting_key"]) for r in table] == [(v, k) for v in ROW_ORDER for k in ("bran_with_retina", "training_median")]
for bran, median in zip(table[0::2], table[1::2]):
    assert bran["is_bran"] == "True" and median["is_reference"] == "True"
    assert float(bran["mae"]) < float(median["mae"]), f"{F}: BRAN MAE is not below the training median for {bran['value_label']}"
all_covered(F)
b_mae = rows

# cbc_b_reference_intervals.csv. Numbers against the drawn bands (text) and against panels.d (floats).
F = "cbc_b_reference_intervals.csv"
rows = load(F)
assert len(rows) == 12
SEX = {"female": (1, "Women"), "male": (2, "Men"), "both": (1, "Women and men")}
json_ref = {(r["field"], r["setting"]): r for r in records("d") if r["element"] == "adult reference interval"}
assert len(json_ref) == 12
seen = set()
for i, r in enumerate(rows):
    agg_name, short = labels(F, i, r, r["value_label"])
    ref = fig4["draw"]["d"]["ref"][short]
    bands = {b[0]: b for b in ref["bands"]}
    known(F, i, r, "sex_key", bands)
    band = bands[r["sex_key"]]
    eq(F, i, r, "sex_order", SEX[band[0]][0])
    eq(F, i, r, "sex_label", SEX[band[0]][1])
    eq(F, i, r, "reference_low_text", band[1])
    eq(F, i, r, "reference_high_text", band[2])
    eq(F, i, r, "reference_low", float(band[1]), "(draw.d.ref bands)")
    eq(F, i, r, "reference_high", float(band[2]), "(draw.d.ref bands)")
    j = json_ref[(agg_name, r["sex_key"])]
    eq(F, i, r, "reference_low", j["low_or_ci95_low"], "(panels.d)")
    eq(F, i, r, "reference_high", j["high_or_ci95_high"], "(panels.d)")
    assert ref["unit"] == j["unit"] == r["unit"]
    seen.add((agg_name, r["sex_key"]))
assert seen == set(json_ref)
for label, (agg_name, short, _) in NAMES.items():  # the combined adult span of the aggregate covers the bands
    mine = [r for r in rows if r["value_label"] == label]
    ref = fig4["draw"]["d"]["ref"][short]
    assert min(float(r["reference_low"]) for r in mine) == ref["lo"] and max(float(r["reference_high"]) for r in mine) == ref["hi"]
all_covered(F)
b_ref = rows

# cbc_b_retina_age_paired_difference.csv. Units against core_claims, percent against the Fig. 2 source data.
F = "cbc_b_retina_age_paired_difference.csv"
rows = load(F)
assert len(rows) == 18
core_c = {r["field_key"]: r for r in core["completion"]["retina_age_contrasts"]}
p2 = fig2["panels"]["c"]
fig2_c = {r[p2["columns"].index("field_key")]: dict(zip(p2["columns"], r)) for r in p2["rows"]}
CONTRAST = {
    "retina_and_age_minus_age_only": (1, "Retina and age minus age only", "vs_age_only", "diff"),
    "retina_and_age_minus_training_median": (2, "Retina and age minus training median", "vs_median", "minus_med"),
}
for i, r in enumerate(rows):
    agg_name, short = labels(F, i, r, r["value_label"])
    known(F, i, r, "contrast_key", CONTRAST)
    order, clabel, stem, drawn = CONTRAST[r["contrast_key"]]
    eq(F, i, r, "contrast_order", order)
    eq(F, i, r, "contrast_label", clabel)
    c, f2, d4 = core_c[short], fig2_c[short], fig4["draw"]["c"][short][drawn]
    for column, suffix, k in [("difference", "", 0), ("difference_ci_low", "_low", 1), ("difference_ci_high", "_high", 2)]:
        eq(F, i, r, column, c[f"{stem}_units{suffix}"], "(core_claims retina_age_contrasts)")
        eq(F, i, r, column, f2[f"{stem}_units{suffix}"], "(Figure2 panels.c)")
        eq(F, i, r, column, d4[k], "(cbc_fig4 draw.c)")
    for column, suffix in [("difference_pct_of_training_median_mae", ""), ("difference_pct_ci_low", "_low"), ("difference_pct_ci_high", "_high")]:
        eq(F, i, r, column, f2[f"{stem}_pct{suffix}"], "(Figure2 panels.c)")
    # The percent point estimate is the unit difference over the training-median MAE of panel b.
    # The percent interval bounds were bootstrapped as ratios, so they are not the unit bounds rescaled.
    close(
        float(r["difference"]) / median_b[r["value_label"]] * 100,
        float(r["difference_pct_of_training_median_mae"]),
        f"{F} percent {r['value_label']} {r['contrast_key']}",
        rel=1e-9,
    )
    eq(F, i, r, "n_at_least", c["people_lower_bound"], "(core_claims)")
    eq(F, i, r, "n_at_least", f2["people_lower_bound"], "(Figure2 panels.c)")
    # Cohort. The difference is the retina-and-age arm minus the reference arm of the cohort with
    # retinal images. The other cohort has no retina-and-age arm at all.
    eq(F, i, r, "cohort", "cbc_cohort_with_retina")
    arms = populations[r["cohort"]][short]
    reference_arm = {"vs_age_only": "ref_iv_age_only", "vs_median": "training_median"}[stem]
    close(
        arms["bran_iii_retina_and_age_only"]["value"] - arms[reference_arm]["value"],
        float(r["difference"]),
        f"{F} cohort {r['value_label']} {r['contrast_key']}",
        rel=1e-9,
    )
    assert "bran_iii_retina_and_age_only" not in populations[OTHER[r["cohort"]]][short]
assert [(r["value_label"], r["contrast_key"]) for r in rows] == [(v, k) for v in ROW_ORDER for k in CONTRAST]
all_covered(F)
b_diff = rows

# Extended Data Figure 3 (was Extended Data Fig. 4). All eight files come from the locked source
# data of the ridge comparator figure. Each value is compared with the table copy (panels) and the
# drawing copy (draw) of that file, and with an earlier aggregate wherever one holds the same number.
ED4_NAME = "cbc_ridge_comparators_ed4_source_data.json"
ed4_bytes = (AGG / ED4_NAME).read_bytes()
locked = core["sources"]["locked_controls"]
assert hashlib.sha256(ed4_bytes).hexdigest() == locked["sha256"], f"{ED4_NAME} is not the locked controls source"
assert Path(locked["path"]).name == "ed4_source_data.json"
ed4 = json.loads(ed4_bytes.decode("utf-8"))
assert ed4["figure"] == "ed4" and set(ed4["panels"]) == set("abcdefgh")
note = ed4["methods_notes"]["panels"]
draw = ed4["draw"]
WHOLE, RETINA = "cbc_cohort", "cbc_cohort_with_retina"
NOT_BRAN = "none"

# The cohort of every Extended Data row is the one the methods note of the source states.
COHORT_SENTENCES = [
    "All results are five-fold cross-validated AI-READI development data on at least 1,880 people with all "
    "nine CBC values observed and at least one other physiological input.",
    "Panels f and h and the retina-and-age points in e use the people in that cohort with visible retinal "
    "features, also at least 1,880.",
]
for s in COHORT_SENTENCES:
    assert s in note, f"the methods note no longer says: {s}"


def ed4_table(letter):
    p = ed4["panels"][letter]
    return [dict(zip(p["columns"], r)) for r in p["rows"]]


ed4_seen = {letter: [] for letter in "abcdefgh"}


def ed4_source(F, i, r, letter, element, setting, field):
    """The one source row with these keys. The CSV must name the same row in source_key."""
    hits = [j for j, rec in enumerate(ed4_table(letter)) if (rec["element"], rec["setting"], rec["field"]) == (element, setting, field)]
    assert len(hits) == 1, (F, letter, element, setting, field, hits)
    j = hits[0]
    assert r["source_file"] == ED4_NAME, f"{F} row {i + 2}: source_file {r['source_file']!r}"
    assert r["source_key"] == f"panels.{letter}.rows[{j}] element={element} setting={setting} field={field}", f"{F} row {i + 2}: source_key {r['source_key']!r}"
    ed4_seen[letter].append(j)
    return ed4_table(letter)[j]


def ed4_values(F, i, r, rec, triple, columns=("estimate", "ci_low", "ci_high")):
    """Estimate and interval against the table copy (rec) and the drawing copy (triple)."""
    for column, jcol, k in zip(columns, ("estimate", "ci95_low", "ci95_high"), range(3)):
        eq(F, i, r, column, rec[jcol], "(ED4 panels)")
        if triple is not None:
            eq(F, i, r, column, triple[k], "(ED4 draw)")
    eq(F, i, r, "n_at_least", rec["n_floor20"], "(ED4 panels n_floor20)")


def all_rows_used(letter):
    assert sorted(ed4_seen[letter]) == list(range(len(ed4["panels"][letter]["rows"]))), f"panel {letter}: source rows used {sorted(ed4_seen[letter])}"


# cbc_ed_a_mae_relative_to_median.csv
F = "cbc_ed_a_mae_relative_to_median.csv"
rows = load(F)
assert len(rows) == 27
SERIES_A = {
    # key: (order, label, setting in the source, is_bran, BRAN setting, context in cbc_fig4, arm in core_claims)
    "ridge": (1, "Ridge", "ridge", False, NOT_BRAN, None, None),
    "bran_without_retina": (2, "BRAN without retina", "native_no_retina", True, "without_retina", "whole_cbc_no_retina", "bran_ii_cbc_hidden_no_retina"),
    "bran_with_retina": (3, "BRAN with retina", "native_with_retina", True, "with_retina", "whole_cbc_hidden", "bran_i_cbc_hidden_with_retina"),
}
for i, r in enumerate(rows):
    agg_name, short = labels(F, i, r, r["value_label"])
    known(F, i, r, "series_key", SERIES_A)
    order, slabel, setting, is_bran, bran_setting, context, arm = SERIES_A[r["series_key"]]
    eq(F, i, r, "series_order", order)
    eq(F, i, r, "series_label", slabel)
    eq(F, i, r, "is_bran", is_bran)
    eq(F, i, r, "bran_setting", bran_setting)
    rec = ed4_source(F, i, r, "a", "MAE ratio", setting, agg_name)
    eq(F, i, r, "mae_ratio_to_training_median", rec["estimate"], "(ED4 panels)")
    eq(F, i, r, "mae_ratio_to_training_median", draw["a"][short][setting], "(ED4 draw)")
    eq(F, i, r, "ci_low", rec["ci95_low"], "(ED4 panels, no interval stored)")
    eq(F, i, r, "ci_high", rec["ci95_high"], "(ED4 panels, no interval stored)")
    eq(F, i, r, "n_at_least", rec["n_floor20"], "(ED4 panels n_floor20)")
    eq(F, i, r, "cohort", WHOLE, "(methods note)")
    if context is not None:
        # The same ratios as the earlier Fig. 4 source data, and reproduced by the stored MAE values of
        # the whole CBC cohort but not by those of the cohort with retinal images.
        eq(F, i, r, "mae_ratio_to_training_median", fig4["draw"]["b"]["ratio"][context][short], "(cbc_fig4 draw.b.ratio)")
        mine = populations[WHOLE][short]
        close(mine[arm]["value"] / mine["training_median"]["value"], float(r["mae_ratio_to_training_median"]), f"{F} cohort {r['value_label']} {r['series_key']}", rel=1e-9)
        theirs = populations[RETINA][short]
        assert not math.isclose(theirs[arm]["value"] / theirs["training_median"]["value"], float(r["mae_ratio_to_training_median"]), rel_tol=1e-6), f"{F} row {i + 2}: both cohorts reproduce the ratio"
all_rows_used("a")
assert [(r["value_label"], r["series_key"]) for r in rows] == [(v, k) for v in ROW_ORDER for k in SERIES_A]
all_covered(F)
ed_a = rows

# cbc_ed_b_bran_without_retina_minus_ridge.csv
F = "cbc_ed_b_bran_without_retina_minus_ridge.csv"
rows = load(F)
assert len(rows) == 9
ratio_a = {(r["value_label"], r["series_key"]): float(r["mae_ratio_to_training_median"]) for r in ed_a}
for i, r in enumerate(rows):
    agg_name, short = labels(F, i, r, r["value_label"])
    eq(F, i, r, "series_order", 1)
    eq(F, i, r, "series_key", "bran_without_retina_minus_ridge")
    eq(F, i, r, "series_label", "BRAN without retina minus Ridge")
    eq(F, i, r, "is_bran", True)
    eq(F, i, r, "bran_setting", "without_retina")
    rec = ed4_source(F, i, r, "b", "paired difference", "BRAN minus Ridge", agg_name)
    ed4_values(F, i, r, rec, draw["b"][short], ("difference_pct_of_training_median_mae", "ci_low", "ci_high"))
    eq(F, i, r, "cohort", WHOLE, "(methods note)")
    # The methods note says each point equals the gap between the BRAN and Ridge points of panel a.
    gap = 100 * (ratio_a[(r["value_label"], "bran_without_retina")] - ratio_a[(r["value_label"], "ridge")])
    close(gap, float(r["difference_pct_of_training_median_mae"]), f"{F} {r['value_label']} against the gap in panel a", rel=1e-9)
all_rows_used("b")
assert [r["value_label"] for r in rows] == ROW_ORDER, f"{F}: rows are not in the plotted order"
all_covered(F)
ed_b = rows

# cbc_ed_c_low_hemoglobin.csv
F = "cbc_ed_c_low_hemoglobin.csv"
rows = load(F)
assert len(rows) == 6
low = draw["c"]
old_low = fig4["draw"]["g"]
old_rows = {r["setting"]: r for r in records("g")}
EXPECT_C = {
    # (subplot, arm_key): (row_order, arm_label, element, setting, is_bran, bran_setting, is_reference, open_marker, drawing copy, earlier copy)
    ("mae", "training_median"): (1, "Training median", "MAE below 12 g/dL (g/dL)", "median", False, NOT_BRAN, True, True, low["lowarm"]["median"], ("lowarm", "median", "Training median")),
    ("mae", "ridge"): (2, "Ridge", "MAE below 12 g/dL (g/dL)", "ridge", False, NOT_BRAN, False, False, low["lowarm"]["ridge"], None),
    ("mae", "bran_without_retina"): (3, "BRAN without retina", "MAE below 12 g/dL (g/dL)", "native_no_retina", True, "without_retina", False, False, low["lowarm"]["native_no_retina"], ("lowarm", "native_no_retina", "Without retina")),
    ("mae", "bran_with_retina"): (4, "BRAN with retina", "MAE below 12 g/dL (g/dL)", "native_with_retina", True, "with_retina", False, False, low["lowarm"]["native_with_retina"], ("lowarm", "native_with_retina", "With retina")),
    ("paired_difference", "without_retina_minus_ridge"): (1, "Without retina minus Ridge", "paired difference (g/dL)", "BRAN minus Ridge", True, "without_retina", False, False, low["low_ridge"], None),
    ("paired_difference", "without_retina_minus_median"): (2, "Without retina minus median", "paired difference (g/dL)", "BRAN minus median", True, "without_retina", False, False, low["low_median"], ("low_minus_median", None, "BRAN without retina minus training median")),
}
for i, r in enumerate(rows):
    known(F, i, r, "subplot", {k[0] for k in EXPECT_C})
    known(F, i, r, "arm_key", {k[1] for k in EXPECT_C})
    order, label, element, setting, is_bran, bran_setting, is_ref, open_marker, triple, earlier = EXPECT_C[(r["subplot"], r["arm_key"])]
    eq(F, i, r, "row_order", order)
    eq(F, i, r, "arm_label", label)
    eq(F, i, r, "is_bran", is_bran)
    eq(F, i, r, "bran_setting", bran_setting)
    eq(F, i, r, "is_reference", is_ref)
    eq(F, i, r, "open_marker", open_marker)
    eq(F, i, r, "unit_label", "g/dL")
    rec = ed4_source(F, i, r, "c", element, setting, "Haemoglobin")
    ed4_values(F, i, r, rec, triple)
    eq(F, i, r, "cohort", WHOLE, "(methods note)")
    if earlier is not None:  # the same numbers in the earlier Fig. 4 source data
        group, key, old_setting = earlier
        old_triple = old_low[group][key] if key else old_low[group]
        for column, k, jcol in [("estimate", 0, "estimate"), ("ci_low", 1, "ci95_low"), ("ci_high", 2, "ci95_high")]:
            eq(F, i, r, column, old_triple[k], "(cbc_fig4 draw.g)")
            eq(F, i, r, column, old_rows[old_setting][jcol], "(cbc_fig4 panels.g)")
        eq(F, i, r, "n_at_least", old_rows[old_setting]["n_floor20"], "(cbc_fig4 panels.g)")
all_rows_used("c")
assert [(r["subplot"], r["arm_key"]) for r in rows] == list(EXPECT_C), f"{F}: rows are not in the plotted order"
est_c = {r["arm_key"]: float(r["estimate"]) for r in rows}
close(est_c["bran_without_retina"] - est_c["ridge"], est_c["without_retina_minus_ridge"], f"{F} difference with Ridge", rel=1e-9)
close(est_c["bran_without_retina"] - est_c["training_median"], est_c["without_retina_minus_median"], f"{F} difference with the median", rel=1e-9)
all_covered(F)
ed_c = rows

# cbc_ed_d_downstream_macro_auroc.csv and cbc_ed_g_downstream_four_arms.csv
MARGINAL = "95% bootstrap"
BONFERRONI = "Bonferroni, joint 95% over 2 contrasts"
ARM_D = {
    # arm_key: (arm_label, setting in panels d and g, key in draw.d.auc and draw.g.auc, is_bran, bran_setting, is_reference, open_marker)
    "training_median": ("Training median", "Training median", "median", False, NOT_BRAN, True, True),
    "ridge": ("Ridge", "Ridge", "ridge", False, NOT_BRAN, False, False),
    "bran_without_retina": ("BRAN without retina", "BRAN without retina", "native_no_retina", True, "without_retina", False, False),
    "bran_with_retina": ("BRAN with retina", "BRAN with retina", "native_with_retina", True, "with_retina", False, False),
    "observed_cbc": ("Observed CBC", "Observed CBC", "observed_cbc", False, NOT_BRAN, True, False),
    "no_cbc_input": ("No CBC input", "No CBC input", "noncbc_only", False, NOT_BRAN, True, True),
}
DIFF_D = {
    # arm_key: (arm_label, setting in panel d, drawing copy in panel d, setting in panel g)
    "without_retina_minus_ridge": ("Without retina minus Ridge", "native_minus_ridge", draw["d"]["actr"]["native_minus_ridge"], None),
    "without_retina_minus_median": ("Without retina minus median", "native_minus_median", draw["d"]["actr"]["native_minus_median"], "BRAN minus median"),
}
ORDER_D = ["training_median", "ridge", "bran_without_retina", "bran_with_retina", "observed_cbc", "no_cbc_input"]
ORDER_G = ["observed_cbc", "bran_without_retina", "training_median", "no_cbc_input"]
# Old figure order of the arms. Open circles mark the training median and the classifier with no CBC
# input, which the methods note calls references. The note calls the observed CBC a reference too.
assert "Open circles mark the training median and the classifier with no CBC input, which are references." in note
assert "The observed CBC and a separately fitted classifier with no CBC input are references." in note
assert "use Bonferroni intervals for joint 95% coverage" in note
downstream = {}
for F, letter, arm_order, diffs in [
    ("cbc_ed_d_downstream_macro_auroc.csv", "d", ORDER_D, ["without_retina_minus_ridge", "without_retina_minus_median"]),
    ("cbc_ed_g_downstream_four_arms.csv", "g", ORDER_G, ["without_retina_minus_median"]),
]:
    rows = load(F)
    assert len(rows) == len(arm_order) + len(diffs)
    for i, r in enumerate(rows):
        known(F, i, r, "subplot", {"macro_auroc", "paired_difference"})
        eq(F, i, r, "cohort", WHOLE, "(methods note)")
        if r["subplot"] == "macro_auroc":
            known(F, i, r, "arm_key", arm_order)
            label, setting, dkey, is_bran, bran_setting, is_ref, open_marker = ARM_D[r["arm_key"]]
            eq(F, i, r, "row_order", arm_order.index(r["arm_key"]) + 1)
            eq(F, i, r, "arm_label", label)
            eq(F, i, r, "is_bran", is_bran)
            eq(F, i, r, "bran_setting", bran_setting)
            eq(F, i, r, "is_reference", is_ref)
            eq(F, i, r, "open_marker", open_marker)
            eq(F, i, r, "interval_type", MARGINAL)
            rec = ed4_source(F, i, r, letter, "macro AUROC", setting, "25 conditions")
            ed4_values(F, i, r, rec, draw[letter]["auc"][dkey])
        else:
            known(F, i, r, "arm_key", diffs)
            label, setting_d, triple_d, setting_g = DIFF_D[r["arm_key"]]
            eq(F, i, r, "row_order", diffs.index(r["arm_key"]) + 1)
            eq(F, i, r, "arm_label", label)
            eq(F, i, r, "is_bran", True)
            eq(F, i, r, "bran_setting", "without_retina")
            eq(F, i, r, "is_reference", False)
            eq(F, i, r, "open_marker", False)
            eq(F, i, r, "interval_type", BONFERRONI)
            setting = setting_d if letter == "d" else setting_g
            rec = ed4_source(F, i, r, letter, "paired AUROC difference, Bonferroni family 95%", setting, "25 conditions")
            ed4_values(F, i, r, rec, triple_d if letter == "d" else draw["g"]["dmm"])
    all_rows_used(letter)
    assert [r["arm_key"] for r in rows] == arm_order + diffs, f"{F}: rows are not in the plotted order"
    all_covered(F)
    downstream[letter] = rows
ed_d, ed_g = downstream["d"], downstream["g"]
est_d = {r["arm_key"]: float(r["estimate"]) for r in ed_d}
close(est_d["bran_without_retina"] - est_d["ridge"], est_d["without_retina_minus_ridge"], "panel d difference with Ridge", rel=1e-9)
close(est_d["bran_without_retina"] - est_d["training_median"], est_d["without_retina_minus_median"], "panel d difference with the median", rel=1e-9)
VALUE_COLUMNS = ("estimate", "ci_low", "ci_high", "n_at_least", "interval_type", "is_reference", "open_marker", "cohort")
for r in ed_g:  # panel g repeats panel d
    twin = next(x for x in ed_d if x["arm_key"] == r["arm_key"])
    assert all(r[c] == twin[c] for c in VALUE_COLUMNS), f"panel g {r['arm_key']} differs from panel d"

# cbc_ed_e_bran_minus_ridge_retinal.csv
F = "cbc_ed_e_bran_minus_ridge_retinal.csv"
rows = load(F)
assert len(rows) == 18
controls = {(c["setting"], c["field"]): c for c in core["completion"]["ridge_controls"]}
assert len(controls) == 18
SERIES_E = {
    # key: (order, label, setting in the source, key in draw.e, BRAN setting, cohort, BRAN arm, ridge arm)
    "retina_and_age_only": (1, "Retina and age only", "retina and age only", "eye", "retina_and_age", RETINA, "bran_iii_retina_and_age_only", "ridge_pca64_age"),
    "panel_hidden_with_retina": (2, "Panel hidden, with retina", "whole panel hidden with retina", "wr", "with_retina", WHOLE, "bran_i_cbc_hidden_with_retina", "ridge_noncbc_pca64_age"),
}
for i, r in enumerate(rows):
    agg_name, short = labels(F, i, r, r["value_label"])
    known(F, i, r, "series_key", SERIES_E)
    order, slabel, setting, dkey, bran_setting, pop, bran_arm, ridge_arm = SERIES_E[r["series_key"]]
    eq(F, i, r, "series_order", order)
    eq(F, i, r, "series_label", slabel)
    eq(F, i, r, "is_bran", True)
    eq(F, i, r, "bran_setting", bran_setting)
    rec = ed4_source(F, i, r, "e", "BRAN minus ridge, % of median MAE", setting, agg_name)
    ed4_values(F, i, r, rec, draw["e"][short][dkey], ("difference_pct_of_training_median_mae", "ci_low", "ci_high"))
    c = controls[(setting, agg_name)]  # the same numbers in core_claims
    eq(F, i, r, "difference_pct_of_training_median_mae", c["estimate"], "(core_claims ridge_controls)")
    eq(F, i, r, "ci_low", c["ci95_low"], "(core_claims ridge_controls)")
    eq(F, i, r, "ci_high", c["ci95_high"], "(core_claims ridge_controls)")
    eq(F, i, r, "n_at_least", c["n_floor20"], "(core_claims ridge_controls)")
    # Cohort. The methods note states it, and the stored MAE values of that cohort reproduce the
    # percentage. The other cohort either lacks one of the two arms or gives a different percentage.
    eq(F, i, r, "cohort", pop, "(methods note)")
    arms = populations[pop][short]
    again = (arms[bran_arm]["value"] - arms[ridge_arm]["value"]) / arms["training_median"]["value"] * 100
    close(again, c["estimate"], f"{F} recomputed {r['value_label']} {r['series_key']}", rel=1e-9)
    theirs = populations[OTHER[pop]][short]
    if bran_arm in theirs and ridge_arm in theirs:
        wrong = (theirs[bran_arm]["value"] - theirs[ridge_arm]["value"]) / theirs["training_median"]["value"] * 100
        assert not math.isclose(wrong, c["estimate"], rel_tol=1e-6), f"{F} row {i + 2}: both cohorts reproduce the row"
all_rows_used("e")
assert [(r["value_label"], r["series_key"]) for r in rows] == [(v, k) for v in ROW_ORDER for k in SERIES_E]
all_covered(F)
ed_e = rows

# cbc_ed_f_low_hemoglobin_auroc.csv
F = "cbc_ed_f_low_hemoglobin_auroc.csv"
rows = load(F)
assert len(rows) == 9
EXPECT_F = [
    # (subplot, arm_key, arm_label, setting in the source, is_bran, bran_setting, pair_setting, drawing copy)
    ("auroc", "bran_with_retina", "BRAN with retina", "bran_i_cbc_hidden_with_retina", True, "with_retina", "with_retina"),
    ("auroc", "ridge_clinical_retina_age", "Ridge, clinical, retina, age", "ridge_noncbc_pca64_age", False, NOT_BRAN, "with_retina"),
    ("auroc", "bran_without_retina", "BRAN without retina", "bran_ii_cbc_hidden_no_retina", True, "without_retina", "without_retina"),
    ("auroc", "ridge_clinical_age", "Ridge, clinical and age", "ridge_noncbc_age", False, NOT_BRAN, "without_retina"),
    ("auroc", "retina_and_age", "Retina and age", "bran_iii_retina_and_age_only", True, "retina_and_age", "retina_and_age"),
    ("auroc", "ridge_retina_age", "Ridge, retina and age", "ridge_pca64_age", False, NOT_BRAN, "retina_and_age"),
    ("paired_difference", "with_retina_minus_ridge", "With retina minus Ridge", "i_minus_ridge_noncbc_pca64_age", True, "with_retina", "with_retina"),
    ("paired_difference", "without_retina_minus_ridge", "Without retina minus Ridge", "ii_minus_ridge_noncbc_age", True, "without_retina", "without_retina"),
    ("paired_difference", "retina_and_age_minus_ridge", "Retina and age minus Ridge", "iii_minus_ridge_pca64_age", True, "retina_and_age", "retina_and_age"),
]
assert [(e[0], e[1]) for e in EXPECT_F] == [(r["subplot"], r["arm_key"]) for r in rows], [(r["subplot"], r["arm_key"]) for r in rows]
for i, (r, (subplot, key, label, setting, is_bran, bran_setting, pair)) in enumerate(zip(rows, EXPECT_F)):
    known(F, i, r, "subplot", {"auroc", "paired_difference"})
    known(F, i, r, "arm_key", {e[1] for e in EXPECT_F})
    eq(F, i, r, "row_order", [e[1] for e in EXPECT_F if e[0] == subplot].index(key) + 1)
    eq(F, i, r, "arm_label", label)
    eq(F, i, r, "is_bran", is_bran)
    eq(F, i, r, "bran_setting", bran_setting)
    eq(F, i, r, "pair_setting", pair)
    if subplot == "auroc":
        rec = ed4_source(F, i, r, "f", "AUROC below 12 g/dL", setting, "Haemoglobin")
        ed4_values(F, i, r, rec, draw["f"]["auc"][setting])
    else:
        rec = ed4_source(F, i, r, "f", "paired AUROC difference", setting, "Haemoglobin")
        ed4_values(F, i, r, rec, draw["f"]["dcon"][setting])
    eq(F, i, r, "cohort", RETINA, "(methods note)")
all_rows_used("f")
est_f = {r["arm_key"]: float(r["estimate"]) for r in rows}
for diff, bran, ridge in [
    ("with_retina_minus_ridge", "bran_with_retina", "ridge_clinical_retina_age"),
    ("without_retina_minus_ridge", "bran_without_retina", "ridge_clinical_age"),
    ("retina_and_age_minus_ridge", "retina_and_age", "ridge_retina_age"),
]:
    close(est_f[bran] - est_f[ridge], est_f[diff], f"{F} {diff}", rel=1e-9)
all_covered(F)
ed_f = rows

# cbc_ed_h_calibration_low_hemoglobin.csv
F = "cbc_ed_h_calibration_low_hemoglobin.csv"
rows = load(F)
assert len(rows) == 32
ARMS_H = {
    # arm_key: (arm_order, arm_block, arm_label, key in draw.h, is_bran, bran_setting, is_reference)
    "bran_with_retina": (1, 1, "BRAN with retina", "eye_plus_remaining", True, "with_retina", False),
    "bran_without_retina": (2, 1, "BRAN without retina", "remaining_no_eye", True, "without_retina", False),
    "retina_and_age": (3, 1, "Retina and age", "eye_and_age", True, "retina_and_age", False),
    "age_only": (4, 1, "Age only", "age_only", False, NOT_BRAN, True),
    "ridge_clinical_retina_age": (5, 2, "Ridge, clinical, retina, age", "ridge_remaining_plus_retinal_pca64", False, NOT_BRAN, False),
    "ridge_clinical_age": (6, 2, "Ridge, clinical and age", "ridge_remaining_no_eye", False, NOT_BRAN, False),
    "ridge_retina_age": (7, 2, "Ridge, retina and age", "ridge_retinal_pca64_and_age", False, NOT_BRAN, False),
    "ridge_age_predicted_sex": (8, 2, "Ridge, age and predicted sex", "ridge_age_and_predicted_sex", False, NOT_BRAN, False),
}
MAPS_H = {
    # map_key: (map_order, map_label, marker, map in the source)
    "logistic": (1, "Logistic map", "circle", "logistic_recalibration"),
    "normal_residual": (2, "Normal residual map", "square", "gaussian_residual"),
}
METRIC_H = {"calibration_slope": ("calibration slope", 0), "observed_over_expected": ("observed over expected", 1)}
# The source names the off-scale marks in one note. Find the one pair of arm labels that spells it.
(h_note,) = ed4["panels"]["h"]["notes"]
pairs = [(x[2], y[2]) for x in ARMS_H.values() for y in ARMS_H.values() if h_note == f"Slopes of {x[2]} and {y[2]} are off scale on the canvas."]
assert len(pairs) == 1, (h_note, pairs)
off_arms = set(pairs[0])
assert off_arms == {"Age only", "Ridge, age and predicted sex"}, off_arms
for i, r in enumerate(rows):
    known(F, i, r, "subplot", METRIC_H)
    known(F, i, r, "arm_key", ARMS_H)
    known(F, i, r, "map_key", MAPS_H)
    aorder, block, alabel, dkey, is_bran, bran_setting, is_ref = ARMS_H[r["arm_key"]]
    morder, mlabel, marker, mapping = MAPS_H[r["map_key"]]
    element, k = METRIC_H[r["subplot"]]
    eq(F, i, r, "arm_order", aorder)
    eq(F, i, r, "arm_block", block)
    eq(F, i, r, "arm_label", alabel)
    eq(F, i, r, "is_bran", is_bran)
    eq(F, i, r, "bran_setting", bran_setting)
    eq(F, i, r, "is_reference", is_ref)
    eq(F, i, r, "map_order", morder)
    eq(F, i, r, "map_label", mlabel)
    eq(F, i, r, "marker", marker)
    rec = ed4_source(F, i, r, "h", element, f"{alabel}, {mapping}", "below 12 g/dL")
    ed4_values(F, i, r, rec, draw["h"][f"{dkey}|{mapping}"][k])
    eq(F, i, r, "off_scale", r["subplot"] == "calibration_slope" and alabel in off_arms, "(note of panel h)")
    eq(F, i, r, "cohort", RETINA, "(methods note)")
all_rows_used("h")
assert [(r["subplot"], r["arm_key"], r["map_key"]) for r in rows] == [(s, a, mp) for s in METRIC_H for a in ARMS_H for mp in MAPS_H], f"{F}: rows are not in the plotted order"
assert "age_only_reference_is_a_fitted_ridge_not_the_native_model" in core["completion"]["limitations"]
all_covered(F)
ed_h = rows

# Provenance columns of every file. The Extended Data keys were compared above (ed4_source). Here every
# row's hash is compared with its file and the Figure_5 keys are rebuilt from the aggregates.
TSV_NAME, FIG4_NAME, FIG2_NAME = "Figure3_whole_CBC_aggregate_MAE.tsv", "cbc_fig4_source_data.json", "Figure2_locked_condition_source_data.json"
FILE_SHA = {n: hashlib.sha256((AGG / n).read_bytes()).hexdigest() for n in (TSV_NAME, FIG4_NAME, FIG2_NAME, ED4_NAME)}
tsv_position = {}
for i, line in enumerate(tsv_lines[1:]):
    parts = dict(zip(head, line.split("\t")))
    tsv_position[(parts["analyte"], parts["setting"])] = i
ref_position = {(rec["field"], rec["setting"]): j for j, rec in enumerate(records("d")) if rec["element"] == "adult reference interval"}
fig2_position = {rec[p2["columns"].index("field_key")]: j for j, rec in enumerate(p2["rows"])}
STEM = {"retina_and_age_minus_age_only": "vs_age_only", "retina_and_age_minus_training_median": "vs_median"}
n_provenance = 0
for name, rows_ in [
    ("cbc_b_mae.csv", b_mae), ("cbc_b_reference_intervals.csv", b_ref), ("cbc_b_retina_age_paired_difference.csv", b_diff),
    ("cbc_ed_a_mae_relative_to_median.csv", ed_a), ("cbc_ed_b_bran_without_retina_minus_ridge.csv", ed_b),
    ("cbc_ed_c_low_hemoglobin.csv", ed_c), ("cbc_ed_d_downstream_macro_auroc.csv", ed_d),
    ("cbc_ed_e_bran_minus_ridge_retinal.csv", ed_e), ("cbc_ed_f_low_hemoglobin_auroc.csv", ed_f),
    ("cbc_ed_g_downstream_four_arms.csv", ed_g), ("cbc_ed_h_calibration_low_hemoglobin.csv", ed_h),
]:
    with (SRC / name).open(encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle))
    tail = ["source_file", "source_key", "source_sha256"] + (["display_label"] if "value_label" in header else [])
    assert header[-len(tail):] == tail, (name, header[-len(tail):])
    for i, r in enumerate(rows_):
        agg_name = NAMES[r["value_label"]][0] if "value_label" in r else None
        if name == "cbc_b_mae.csv":
            want = (TSV_NAME, f"rows[{tsv_position[(agg_name, r['setting_label'])]}] analyte={agg_name} setting={r['setting_label']}")
        elif name == "cbc_b_reference_intervals.csv":
            want = (FIG4_NAME, f"panels.d.rows[{ref_position[(agg_name, r['sex_key'])]}] element=adult reference interval "
                               f"field={agg_name} setting={r['sex_key']}")
        elif name == "cbc_b_retina_age_paired_difference.csv":
            short = NAMES[r["value_label"]][1]
            want = (FIG2_NAME, f"panels.c.rows[{fig2_position[short]}] field_key={short} prefix={STEM[r['contrast_key']]}")
        else:
            want = (ED4_NAME, r["source_key"])  # compared with the source row in ed4_source above
        assert (r["source_file"], r["source_key"]) == want, f"{name} row {i + 2}: source {r['source_file']!r} {r['source_key']!r}, expected {want}"
        assert r["source_sha256"] == FILE_SHA[r["source_file"]], f"{name} row {i + 2}: source_sha256 is not the SHA-256 of {r['source_file']}"
        n_provenance += 1

expected_files = {
    "cbc_b_mae.csv", "cbc_b_reference_intervals.csv", "cbc_b_retina_age_paired_difference.csv",
    "cbc_ed_a_mae_relative_to_median.csv", "cbc_ed_b_bran_without_retina_minus_ridge.csv",
    "cbc_ed_c_low_hemoglobin.csv", "cbc_ed_d_downstream_macro_auroc.csv", "cbc_ed_e_bran_minus_ridge_retinal.csv",
    "cbc_ed_f_low_hemoglobin_auroc.csv", "cbc_ed_g_downstream_four_arms.csv", "cbc_ed_h_calibration_low_hemoglobin.csv",
}
found_files = {p.name for p in SRC.glob("cbc_*.csv")}
assert found_files == expected_files, f"unexpected or missing cbc_ files: {sorted(found_files ^ expected_files)}"
assert {p.name for p in SRC.glob("cbc_ed_*.csv")} == {f for f in expected_files if f.startswith("cbc_ed_")}
assert sorted(p.name[7] for p in SRC.glob("cbc_ed_*.csv")) == list("abcdefgh"), "one file per Extended Data panel"

print(f"PART 1 PASSED. {n_checked} comparisons of CSV cells with the aggregates, in {len(expected_files)} files, all equal.")
print(f"  {ED4_NAME} has the sha256 of core_claims sources.locked_controls ({locked['sha256'][:12]}...).")
print("  Every row of its eight source tables was written exactly once.")
print(f"  All {n_provenance} rows name one source file, a key rebuilt here from the aggregates, and that file's SHA-256.")
print()

# Part 2. The CSVs as a plotting script reads them (SPEC_first_four.md rule 4, pandas).
import pandas as pd  # noqa: E402

FLAGS = ("is_bran", "is_reference", "shown_in_table", "open_marker", "off_scale")
n_float = n_empty = 0
for name in sorted(expected_files):
    with (SRC / name).open(encoding="utf-8", newline="") as f:
        raw = list(csv.DictReader(f))
    frame = pd.read_csv(SRC / name, float_precision="round_trip")
    assert len(frame) == len(raw) and list(frame.columns) == list(raw[0])
    for column in frame.columns:
        if column in FLAGS:
            assert frame[column].dtype == bool, f"{name} {column} is not read as True or False"
            assert [str(v) for v in frame[column]] == [r[column] for r in raw]
        elif frame[column].dtype.kind == "f" and not column.endswith("_text"):
            for got, r in zip(frame[column], raw):
                if r[column] == "":
                    assert math.isnan(got), f"{name} {column}: pandas reads {got!r} from an empty cell"
                    n_empty += 1
                else:
                    assert got == float(r[column]), f"{name} {column}: pandas reads {got!r} from {r[column]!r}"
                    n_float += 1
        elif column == "bran_setting":
            assert not frame[column].isna().any(), f"{name} {column}: pandas reads a missing value"
# The only empty cells of the Extended Data files are the interval columns of panel a.
for name in sorted(f for f in expected_files if f.startswith("cbc_ed_")):
    frame = pd.read_csv(SRC / name, float_precision="round_trip")
    holes = sorted({c for c in frame.columns if frame[c].isna().any()})
    assert holes == (["ci_high", "ci_low"] if name == "cbc_ed_a_mae_relative_to_median.csv" else []), (name, holes)

F = "cbc_b_reference_intervals.csv"
TEXT_DTYPE = {"reference_low_text": str, "reference_high_text": str}
typed = pd.read_csv(SRC / F, dtype=TEXT_DTYPE)
plain = pd.read_csv(SRC / F)
altered = []
for column in TEXT_DTYPE:
    assert [str(v) for v in typed[column]] == [r[column] for r in b_ref], f"{F} {column}: the prescribed read does not keep the text"
    altered += [(r[column], str(v)) for v, r in zip(plain[column], b_ref) if str(v) != r[column]]
print(f"PART 2 PASSED. A pandas read with float_precision='round_trip' returns all {n_float} numeric cells exactly, and the flag columns as True or False.")
print(f"  The {n_empty} empty cells (ci_low and ci_high of Extended Data panel a, no interval stored) are read as NaN.")
print(f"  {F} read with dtype={{'reference_low_text': str, 'reference_high_text': str}} keeps all 24 text cells.")
print(f"  A default read would alter {len(altered)} of the 24 text cells, for example {', '.join(f'{a} to {b}' for a, b in altered[:4])}.")
print()

# Part 3. Statements of SPEC_cbc.md that depend on CSV or aggregate values.
spec = (ROOT / "spec" / "SPEC_cbc.md").read_text(encoding="utf-8")
n_spec = 0


def stated(fragment, what):
    global n_spec
    assert fragment in spec, f"SPEC_cbc.md does not state {what}: {fragment!r}"
    n_spec += 1


def decimals(value, places):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def minus(text):
    return text.replace("-", "−")


# Axes of the old picture as the spec describes them. (start of the axis line, end of the axis
# line, first tick, last tick). The ends of the lines were measured on current/old_ED_Figure_4.png
# (_crosscheck_cbc/pixels_ed4_locked.py) and are approximate. Every plotted number must lie on the
# line. Numbers beyond the outer ticks are the ones that limits set to the tick labels would clip.
OLD_AXES = {
    "a": (0.80, 1.01, 0.80, 1.00),
    "b": (-9.0, 5.0, -8.0, 4.0),
    "c upper": (1.8, 2.8, 1.8, 2.8),
    "c lower": (-0.5, 0.35, -0.4, 0.2),
    "d upper": (0.66, 0.70, 0.66, 0.70),
    "d lower": (-0.004, 0.010, -0.004, 0.008),
    "e": (-9.0, 5.0, -8.0, 4.0),
    "f upper": (0.60, 0.85, 0.60, 0.85),
    "f lower": (-0.05, 0.05, -0.04, 0.04),
    "g left": (0.66, 0.70, 0.66, 0.70),
    "g right": (-0.002, 0.009, 0.0, 0.008),
    "h slope": (0.50, 1.35, 0.6, 1.2),
    "h observed over expected": (0.65, 1.32, 0.7, 1.3),
}


def marks(rows_, value_col, what, keep=lambda r: True, with_interval=True):
    out = []
    for r in rows_:
        if not keep(r):
            continue
        for c in (value_col, "ci_low", "ci_high") if with_interval else (value_col,):
            out.append((f"{what(r)} {c}", r[c]))
    return out


plotted = {
    "a": marks(ed_a, "mae_ratio_to_training_median", lambda r: f"{r['value_label']} {r['series_label']}", with_interval=False),
    "b": marks(ed_b, "difference_pct_of_training_median_mae", lambda r: r["value_label"]),
    "c upper": marks(ed_c, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "mae"),
    "c lower": marks(ed_c, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "paired_difference"),
    "d upper": marks(ed_d, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "macro_auroc"),
    "d lower": marks(ed_d, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "paired_difference"),
    "e": marks(ed_e, "difference_pct_of_training_median_mae", lambda r: f"{r['value_label']} {r['series_label']}"),
    "f upper": marks(ed_f, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "auroc"),
    "f lower": marks(ed_f, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "paired_difference"),
    "g left": marks(ed_g, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "macro_auroc"),
    "g right": marks(ed_g, "estimate", lambda r: r["arm_label"], lambda r: r["subplot"] == "paired_difference"),
    "h slope": marks(ed_h, "estimate", lambda r: f"{r['arm_label']} {r['map_label']}", lambda r: r["subplot"] == "calibration_slope" and r["off_scale"] == "False"),
    "h observed over expected": marks(ed_h, "estimate", lambda r: f"{r['arm_label']} {r['map_label']}", lambda r: r["subplot"] == "observed_over_expected"),
}
beyond = {}
for axis_name, (line_low, line_high, tick_low, tick_high) in OLD_AXES.items():
    assert plotted[axis_name], axis_name
    for what, value in plotted[axis_name]:
        assert line_low <= float(value) <= line_high, f"panel {axis_name}: {what} = {value} lies off the old axis line"
        if not tick_low <= float(value) <= tick_high:
            beyond.setdefault(axis_name, []).append((what, value))
assert beyond == {
    "c lower": [
        ("Without retina minus Ridge ci_high", "0.2793066100996746"),
        ("Without retina minus median ci_low", "-0.45770581804565014"),
    ],
    "e": [
        ("Hemoglobin Retina and age only ci_high", "4.097356194324658"),
        ("Platelets Retina and age only ci_high", "4.283506862097012"),
    ],
    "f lower": [("Retina and age minus Ridge ci_low", "-0.04098825701994339")],
    "h slope": [
        ("BRAN without retina Normal residual map ci_high", "1.263"),
        ("Retina and age Logistic map ci_low", "0.596"),
        ("Ridge, retina and age Logistic map ci_high", "1.223"),
    ],
    "h observed over expected": [("Retina and age Normal residual map ci_low", "0.687")],
}, beyond
n_beyond = sum(len(v) for v in beyond.values())
assert n_beyond == 9
for axis_name, items in beyond.items():
    for what, value in items:
        stated(minus(value), f"the value beyond the outer tick of panel {axis_name} ({what})")
stated("Nine whiskers end beyond the outer tick labels of the old figure", "the count of whiskers beyond the outer ticks")

# The off-scale slopes lie below the start of the slope axis, and every other mark of panel h is on it.
off = [r for r in ed_h if r["off_scale"] == "True"]
assert [(r["arm_label"], r["map_label"]) for r in off] == [(a, mp) for a in ("Age only", "Ridge, age and predicted sex") for mp in ("Logistic map", "Normal residual map")]
assert all(float(r["estimate"]) < OLD_AXES["h slope"][0] for r in off)
stated(", ".join(minus(r["estimate"]) for r in off), "the four off-scale slopes")

# Axis statements of the spec.
for fragment, what in [
    ("The old axis line ran from 0.80 to about 1.01", "the axis of panel a"),
    ("Its line ran from about −9 to +5 with ticks every 2 from −8 to +4", "the axis of panel b"),
    ("The old axis line ran from about −9 to +5 with ticks every 2 from −8 to +4", "the axis of panel e"),
    ("The old axis ran from 1.8 to 2.8", "the axis of the upper plot of panel c"),
    ("The old axis line ran from about −0.5 to 0.35 with ticks at −0.4, −0.2, 0 and 0.2", "the axis of the lower plot of panel c"),
    ("axis from 0.66 to 0.70 with ticks every 0.01", "the AUROC axes of panels d and g"),
    ("The axis line ran from −0.004 to about 0.010 with ticks at −0.004, 0, 0.004 and 0.008", "the lower axis of panel d"),
    ("axis from 0.60 to 0.85 with ticks every 0.05", "the upper axis of panel f"),
    ("The axis line ran from about −0.05 to 0.05 with ticks at −0.04, 0 and 0.04", "the lower axis of panel f"),
    ("The axis line ran from about −0.002 to 0.009 with ticks at 0, 0.004 and 0.008", "the right axis of panel g"),
    ("The axis line ran from about 0.50 to 1.35 with ticks at 0.6, 0.8, 1.0 and 1.2", "the slope axis of panel h"),
    ("The axis line ran from about 0.65 to 1.32 with ticks at 0.7, 0.9, 1.1 and 1.3", "the observed over expected axis of panel h"),
]:
    stated(fragment, what)

# The cohort of each file, as tabulated in the spec.
for name, rows_, key in [
    ("cbc_b_mae.csv", b_mae, None),
    ("cbc_b_retina_age_paired_difference.csv", b_diff, None),
    ("cbc_ed_a_mae_relative_to_median.csv", ed_a, None),
    ("cbc_ed_b_bran_without_retina_minus_ridge.csv", ed_b, None),
    ("cbc_ed_c_low_hemoglobin.csv", ed_c, None),
    ("cbc_ed_d_downstream_macro_auroc.csv", ed_d, None),
    ("cbc_ed_e_bran_minus_ridge_retinal.csv", ed_e, "series_label"),
    ("cbc_ed_f_low_hemoglobin_auroc.csv", ed_f, None),
    ("cbc_ed_g_downstream_four_arms.csv", ed_g, None),
    ("cbc_ed_h_calibration_low_hemoglobin.csv", ed_h, None),
]:
    groups = {}
    for r in rows_:
        groups.setdefault(r[key] if key else None, set()).add(r["cohort"])
    for group, cohorts in groups.items():
        assert len(cohorts) == 1
        n_rows = sum(1 for r in rows_ if (r[key] if key else None) == group)
        which = f"all {n_rows}" if group is None else f"{n_rows} rows of `{group}`"
        stated(f"| `{name}` | {which} | `{cohorts.pop()}` |", f"the cohort of {name}")
pop = core["completion"]["populations"]["cbc_cohort"]["coverage_of_paired_development_people"]
stated(f"{pop['supported']:,} of {pop['total']:,} in `core_claims.json`", "the size of the whole CBC cohort")
assert core["completion"]["populations"]["cbc_cohort_with_retina"]["coverage_within_cbc_cohort"]["status"] == "withheld"
for s in COHORT_SENTENCES:
    stated(s, "the cohort sentences of the methods note")

# The same quantity in the two cohorts, and the two ratios above 1, as quoted in the spec.
b_hb = next(r for r in b_mae if r["value_label"] == "Hemoglobin" and r["setting_key"] == "bran_with_retina")
a_hb = next(r for r in ed_a if r["value_label"] == "Hemoglobin" and r["series_key"] == "bran_with_retina")
stated(f"hemoglobin MAE {decimals(b_hb['mae'], 4)}, ratio {decimals(b_hb['mae_ratio_to_training_median'], 4)}", "hemoglobin in the cohort with retinal images")
stated(f"ratio {decimals(a_hb['mae_ratio_to_training_median'], 4)}", "hemoglobin ratio in the whole CBC cohort")
above_one = [(r["value_label"], r["mae_ratio_to_training_median"]) for r in b_mae if r["setting_key"] == "retina_and_age" and float(r["mae_ratio_to_training_median"]) > 1]
assert [v for v, _ in above_one] == ["MCV", "Platelets"]
stated(" and ".join(f"{v} ({decimals(x, 4)})" for v, x in above_one), "the Retina and age ratios above 1")

# The Ridge of panel a is not the ridge_noncbc_age arm stored in core_claims.
rdw = populations[WHOLE]["rdw"]
rdw_core = rdw["ridge_noncbc_age"]["value"] / rdw["training_median"]["value"]
rdw_a = next(float(r["mae_ratio_to_training_median"]) for r in ed_a if r["value_label"] == "RDW" and r["series_key"] == "ridge")
assert not math.isclose(rdw_core, rdw_a, rel_tol=1e-3)
stated(f"RDW {decimals(rdw_a, 4)} in panel a against {decimals(rdw_core, 4)}", "the RDW ratio of the two ridge fits")
assert "This fixed-penalty Ridge is used in a to d." in note
assert "with the penalty chosen by inner five-fold cross-validation, unlike the fixed-penalty Ridge in a to d" in note

# Panel a, BRAN with retina against BRAN without retina. core_claims stores the paired difference as a
# percentage of the training-median MAE. Each point estimate must equal the gap between the two BRAN
# series of panel a and must be reproduced by the exact MAE values of the whole CBC cohort and not by
# those of the cohort with retinal images. The spec quotes the adverse platelet result at full precision.
retina_effect = {r["field"]: r for r in core["completion"]["whole_panel_retina_effect_pct_median"]}
assert sorted(retina_effect) == sorted(NAMES[v][0] for v in ROW_ORDER), sorted(retina_effect)
effect_by_label = {}
for label in ROW_ORDER:
    agg_name, short, _ = NAMES[label]
    rec = retina_effect[agg_name]
    assert rec["ci95_low"] <= rec["estimate"] <= rec["ci95_high"], (label, rec)
    gap = 100 * (ratio_a[(label, "bran_with_retina")] - ratio_a[(label, "bran_without_retina")])
    close(gap, rec["estimate"], f"retina effect {label} against the gap between the BRAN series of panel a", rel=1e-9)
    mine = populations[WHOLE][short]
    close(100 * (mine["bran_i_cbc_hidden_with_retina"]["value"] - mine["bran_ii_cbc_hidden_no_retina"]["value"]) / mine["training_median"]["value"], rec["estimate"], f"retina effect {label} in {WHOLE}")
    theirs = populations[RETINA][short]
    assert not math.isclose(100 * (theirs["bran_i_cbc_hidden_with_retina"]["value"] - theirs["bran_ii_cbc_hidden_no_retina"]["value"]) / theirs["training_median"]["value"], rec["estimate"], rel_tol=1e-6), f"retina effect {label}: both cohorts reproduce it"
    effect_by_label[label] = rec
worse_point = [v for v in ROW_ORDER if effect_by_label[v]["estimate"] > 0]
worse_ci = [v for v in ROW_ORDER if effect_by_label[v]["ci95_low"] > 0]
better_ci = [v for v in ROW_ORDER if effect_by_label[v]["ci95_high"] < 0]
assert worse_point == ["MCV", "MCH", "MCHC", "Platelets"], worse_point
assert worse_ci == ["Platelets"], worse_ci
assert better_ci == ["Hemoglobin", "Hematocrit", "White cells"], better_ci
plt_effect = effect_by_label["Platelets"]
stated(
    f"for Platelets ({ratio_a[('Platelets', 'bran_with_retina')]!r} against {ratio_a[('Platelets', 'bran_without_retina')]!r})",
    "the two BRAN platelet ratios of panel a",
)
stated(
    f"+{plt_effect['estimate']!r}% of the training-median MAE (95% interval {plt_effect['ci95_low']!r} to {plt_effect['ci95_high']!r}, "
    "`core_claims.json` `completion.whole_panel_retina_effect_pct_median`, cohort `cbc_cohort`)",
    "the platelet retina effect in the panel a bullet",
)
stated(
    f"+{plt_effect['estimate']!r}% of the training-median MAE ({plt_effect['ci95_low']!r} to {plt_effect['ci95_high']!r}) in `cbc_cohort`",
    "the platelet retina effect among the results the legend does not mention",
)
stated(
    "MCV, MCH and MCHC point estimates are also higher with the retina, "
    + ", ".join(f"+{effect_by_label[v]['estimate']!r}" for v in ("MCV", "MCH")) + f" and +{effect_by_label['MCHC']['estimate']!r}, with intervals including zero",
    "the other retina effects above zero",
)
assert all(effect_by_label[v]["ci95_low"] <= 0 <= effect_by_label[v]["ci95_high"] for v in ("MCV", "MCH", "MCHC"))
stated("The interval excludes zero in favor of the retina for Hemoglobin, Hematocrit and White cells", "the retina effects below zero")
stated("The legend does not mention four results that the data show.", "the count of results the legend leaves out")
stated('The Results sentence "Adding retinal information reduced error for hemoglobin, hematocrit and white blood cells" also leaves out the platelet result', "the flag on the Results sentence")
assert "Adding retinal information reduced error for hemoglobin, hematocrit and white blood cells." in text
i_ed4 = text.index("**Extended Data Fig. 4 \\|")
j_ed4 = text.find("\n\n", i_ed4)
legend_ed4_text = text[i_ed4 : j_ed4 if j_ed4 > 0 else None]
assert "platelet" not in legend_ed4_text.lower(), "the Extended Data legend now mentions platelets, update the spec"

# Under one BRAN color, a panel whose BRAN series share a row without a row label of their own needs a
# second cue for the setting (Conventions). Only panels a and e have such rows. In the panels with arm
# labels every label names one setting, and panel b has one series.
shared = []
for letter, rows_ in zip("abcdefgh", (ed_a, ed_b, ed_c, ed_d, ed_e, ed_f, ed_g, ed_h)):
    if "arm_label" in rows_[0]:
        settings_of_label = {}
        for r in rows_:
            settings_of_label.setdefault(r["arm_label"], set()).add(r["bran_setting"])
        assert all(len(s) == 1 for s in settings_of_label.values()), (letter, settings_of_label)
        continue
    assert "series_key" in rows_[0], letter
    per_row = {}
    for r in rows_:
        if r["is_bran"] == "True":
            per_row.setdefault(r["value_label"], set()).add(r["bran_setting"])
    if any(len(s) > 1 for s in per_row.values()):
        shared.append(letter)
assert shared == ["a", "e"], shared
assert len({r["series_key"] for r in ed_b}) == 1
stated("panels a and e still need a second cue for the setting", "the panels that need a second cue under one BRAN color")
stated("In panels c, d, f, g and h the row labels already name the setting, and panel b has a single BRAN series.", "the panels whose row labels name the setting")
stated("The two BRAN series share each value row and have no row label of their own.", "the second cue in the panel a bullet")

# The reading instruction for the reference-interval text, and the locked source.
stated('pd.read_csv(path, dtype={"reference_low_text": str, "reference_high_text": str})', "how to read the reference-interval text")
stated("/".join(Path(locked["path"]).parts[-4:]), "the path of the locked controls source")
stated(locked["sha256"], "the checksum of the locked controls source")
stated(f"`{ED4_NAME}`", "the staged name of the locked controls source")
assert [k for k in core["sources"] if "control" in k] == ["locked_controls"]

# Every Extended Data CSV is named in the spec, and the h values are stored with three decimals.
for name in sorted(f for f in expected_files if f.startswith("cbc_ed_")):
    stated(f"`{name}`", f"the file {name}")
assert all(len(r[c].split(".")[1]) <= 3 for r in ed_h for c in ("estimate", "ci_low", "ci_high") if "." in r[c])
stated("three decimals", "the precision of panel h")

# American spelling throughout the spec, panel titles included.
assert "aem" not in spec, "British spelling in SPEC_cbc.md"
for title in [
    "| a | Whole-panel completion |", "| b | Per-value Ridge contrast |", "| c | Hemoglobin below 12 g/dL |",
    "| d | Downstream readout |", "| e | Ridge on retinal features |", "| f | Low hemoglobin detection |",
    "| g | Downstream readout, four arms |", "| h | Calibration, low hemoglobin |",
]:
    stated(title, "an old panel title")
ed_section = spec.split("\n## ED_Figure_3\n")[1].split("\n## ")[0]
assert "PLACEHOLDER" not in ed_section, "a PLACEHOLDER mark is left in the Extended Data section of the spec"
print(f"PART 3 PASSED. {n_spec} statements of SPEC_cbc.md agree with the CSVs and the aggregates.")
print("  Every plotted number lies on the old axis lines. Beyond the outer tick labels:")
for axis_name, items in beyond.items():
    for what, value in items:
        print(f"    panel {axis_name:26s} {what} = {value}")
print("  Off scale in the old slope plot of panel h (estimate below the axis start of 0.50):")
for r in off:
    print(f"    {r['arm_label']:30s} {r['map_label']:20s} {r['estimate']} ({r['ci_low']} to {r['ci_high']})")
print()

# Part 4. Manuscript numbers next to the CSV values. Nothing is asserted here.
NUM = r"(\d+\.\d+)"
SIGNED = r"([−-]?\d+\.\d+)"


def paragraph(start):
    i = text.index(start)
    j = text.find("\n\n", i)
    return text[i : j if j > 0 else None]


i0 = text.index("### BRAN estimates a complete blood count")
results = text[i0 : text.index("**Fig. 4 \\|", i0)]
legend4 = paragraph("**Fig. 4 \\|")
legend_ed4 = paragraph("**Extended Data Fig. 4 \\|")


def find(pattern, where):
    m = re.search(pattern, where)
    return m.groups() if m else None


def shown(value, like):
    """A CSV value rounded half up to the number of decimals of the quoted text."""
    like = like.replace("−", "-").lstrip("+")
    places = len(like.split(".")[1]) if "." in like else 0
    q = Decimal(str(value)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return str(q)


def verdict(quoted, values):
    ok = all(shown(v, q) == q.replace("−", "-").lstrip("+") for q, v in zip(quoted, values))
    return "MATCH" if ok else "DIFFERS"


def line(what, quoted, values, unit=""):
    if quoted is None:
        print(f"  {what}\n      manuscript  SENTENCE NOT FOUND IN THE MANUSCRIPT TEXT")
        return
    q = f"{quoted[0]} ({quoted[1]} to {quoted[2]})"
    c = f"{shown(values[0], quoted[0])} ({shown(values[1], quoted[1])} to {shown(values[2], quoted[2])})"
    print(f"  {what}")
    print(f"      manuscript  {q} {unit}")
    print(f"      CSV         {c} {unit}   {verdict(quoted, values)}")
    print(f"      CSV, full   {values[0]} ({values[1]} to {values[2]})")


def mae_row(label, setting="BRAN with retina"):
    r = next(r for r in b_mae if r["value_label"] == label and r["setting_label"] == setting)
    return r["mae"], r["mae_ci_low"], r["mae_ci_high"]


print("PART 4. Numbers quoted in the manuscript next to the CSV values (for a person to compare).")
print()
print("Figure_5 panel b (was Fig. 4b). Results text. CSV cbc_b_mae.csv, setting BRAN with retina.")
line("Hemoglobin MAE", find(rf"\(MAE\) was {NUM} g/dL for hemoglobin \(95% CI {NUM} to {NUM}\)", results), mae_row("Hemoglobin"), "g/dL")
line("Hematocrit MAE", find(rf"{NUM} percentage points for hematocrit \({NUM} to {NUM}\)", results), mae_row("Hematocrit"), "percentage points")
line("White cells MAE", find(rf"{NUM} × 10³/µL for white blood cells \({NUM} to {NUM}\)", results), mae_row("White cells"), "× 10³/µL")
line("Platelets MAE", find(rf"{NUM} × 10³/µL for platelets \({NUM} to {NUM}\)", results), mae_row("Platelets"), "× 10³/µL")

q = find(r"MAE point estimates were lower than training-median imputation for all (\w+) measurements", results)
below = [r["value_label"] for r in b_mae if r["setting_label"] == "BRAN with retina" and float(r["mae_ratio_to_training_median"]) < 1]
print("  MAE lower than training-median imputation")
print(f"      manuscript  all {q[0] if q else 'SENTENCE NOT FOUND'} measurements")
print(f"      CSV         {len(below)} of 9 values have mae_ratio_to_training_median below 1 for BRAN with retina")
above = [r["value_label"] for r in b_mae if r["setting_label"] == "Retina and age" and float(r["mae_ratio_to_training_median"]) > 1]
print(f"      CSV, note   the Retina and age setting is above 1 for {', '.join(above)} (point estimates)")
discussion = find(r"(the model estimated every measurement with lower error than training-median imputation)[^.]*\((Fig\. 4b)\)", text)
print("  The same comparison in the Discussion")
print(f"      manuscript  {'SENTENCE NOT FOUND' if discussion is None else discussion[0] + ' (' + discussion[1] + ')'}")
print("      CSV         the two MAE columns of the table (shown_in_table True), full precision")
for label in ROW_ORDER:
    bran, median = mae_row(label), mae_row(label, "Training median")
    unit = next(r["unit_label"] for r in b_mae if r["value_label"] == label)
    print(f"        {label:12s} BRAN with retina {bran[0]:20s} Training median {median[0]:20s} {unit:7s} {'BRAN lower' if float(bran[0]) < float(median[0]) else 'BRAN NOT LOWER'}")

q = find(r"in at least ([\d,]+) AI-READI development participants with a complete CBC and retinal images", legend4)
print("  Participants (Fig. 4 legend, b)")
print(f"      manuscript  at least {q[0] if q else 'SENTENCE NOT FOUND'}")
print(f"      CSV         n_at_least = {sorted({r['n_at_least'] for r in b_mae})}")
q = find(r"Among ([\d,]+) AI-READI participants with complete CBC measurements", results)
pop = core["completion"]["populations"]["cbc_cohort"]["coverage_of_paired_development_people"]
print("  Participants with a complete CBC (Results text, not a plotted value, no CSV)")
print(f"      manuscript  {q[0] if q else 'SENTENCE NOT FOUND'}")
print(f"      aggregate   {pop['supported']} of {pop['total']} (core_claims completion.populations.cbc_cohort)")
q = find(r"from ([\d,]+) paired bootstrap draws in at least", legend4)
print("  Bootstrap draws (Fig. 4 legend, b, not a plotted value, no CSV)")
print(f"      manuscript  {q[0] if q else 'SENTENCE NOT FOUND'}")
print(f"      aggregate   {core['completion']['bootstrap']['draws']} (core_claims completion.bootstrap.draws)")
print("  Reference intervals (Fig. 4 legend, b). The legend names the laboratory and quotes no number.")
print("      CSV cbc_b_reference_intervals.csv")
for label in ROW_ORDER:
    mine = [r for r in b_ref if r["value_label"] == label]
    bands = ", ".join(f"{r['sex_label']} {r['reference_low_text']} to {r['reference_high_text']}" for r in mine)
    print(f"        {label:12s} {mine[0]['unit_label']:8s} {bands}")
print()

print("Fig. 4 legend, retina and age against the age-only reference. CSV cbc_b_retina_age_paired_difference.csv.")


def diff_row(label):
    r = next(r for r in b_diff if r["value_label"] == label and r["contrast_key"] == "retina_and_age_minus_age_only")
    return r["difference"], r["difference_ci_low"], r["difference_ci_high"]


line("MCV, higher error than age only", find(rf"mean corpuscular volume \(by {NUM} fL, 95% CI {NUM} to {NUM}\)", legend4), diff_row("MCV"), "fL")
line("Platelets, higher error than age only", find(rf"platelets \(by {NUM} × 10³/µL, {NUM} to {NUM}\)", legend4), diff_row("Platelets"), "× 10³/µL")
print()

# Extended Data Figure 3. Each statement of the legend against the CSVs.
print("Extended Data Figure 3 (was Extended Data Fig. 4). Each statement of the manuscript legend against the CSVs.")


def said(fragment):
    return "QUOTED" if fragment in legend_ed4 else "NOT IN THE LEGEND"


def row_of(rows_, **where):
    return next(r for r in rows_ if all(r[k] == v for k, v in where.items()))


def iv(r, col="estimate"):
    return f"{r[col]} ({r['ci_low']} to {r['ci_high']})"


q = find(r"At least ([\d,]+) development participants, five-fold cross-validated \(c, at least ([\d,]+) below 12 g/dL\)", legend_ed4)
all_ed = ed_a + ed_b + ed_d + ed_e + ed_f + ed_g + ed_h
print("  1. Participants")
print(f"      manuscript  at least {q[0] if q else 'NOT FOUND'}, and in c at least {q[1] if q else 'NOT FOUND'} below 12 g/dL")
print(f"      CSV         n_at_least {sorted({r['n_at_least'] for r in all_ed})} in a, b, d to h, and {sorted({r['n_at_least'] for r in ed_c})} in c")

ra = [r for r in ed_e if r["series_key"] == "retina_and_age_only"]
hid = [r for r in ed_e if r["series_key"] == "panel_hidden_with_retina"]
q = find(r"Ridge was more accurate than BRAN for (\w+) of (\w+) values with the retina and age alone", legend_ed4)
print("  2. Panel e, retina and age alone. A positive difference means BRAN had the higher error.")
print(f"      manuscript  ridge more accurate for {q[0] + ' of ' + q[1] if q else 'SENTENCE NOT FOUND'} values")
print(f"      CSV         interval wholly above zero for {sum(float(r['ci_low']) > 0 for r in ra)} of 9 ({', '.join(r['value_label'] for r in ra if float(r['ci_low']) > 0)})")
print(f"      CSV         point estimate above zero for {sum(float(r['difference_pct_of_training_median_mae']) > 0 for r in ra)} of 9, interval includes zero for {', '.join(r['value_label'] for r in ra if float(r['ci_low']) <= 0 <= float(r['ci_high']))}")
print(f"      CSV, note   interval wholly below zero (BRAN more accurate) for {', '.join(r['value_label'] for r in ra if float(r['ci_high']) < 0)}")
print(f"      CSV, note   smallest lower bound above zero is MCHC, {row_of(ra, value_label='MCHC')['ci_low']}")
print("  3. Panel e, panel hidden with retina")
print(f"      manuscript  ridge more accurate for hemoglobin and hematocrit with the panel hidden: {said('for hemoglobin and hematocrit with the panel hidden (e)')}")
print(f"      CSV         interval wholly above zero for {', '.join(r['value_label'] for r in hid if float(r['ci_low']) > 0)}")
print(f"      CSV, note   interval wholly below zero (BRAN more accurate) for {', '.join(r['value_label'] for r in hid if float(r['ci_high']) < 0)}, not mentioned in the legend")
r = row_of(ed_c, arm_key="without_retina_minus_ridge")
print("  4. Panel c, ridge more accurate below 12 g/dL without the retina")
print(f"      manuscript  {said('and below 12 g/dL without the retina (c)')}")
print(f"      CSV         Without retina minus Ridge {iv(r)} g/dL, interval {'wholly above zero' if float(r['ci_low']) > 0 else 'includes zero'}")
print(f"      CSV, note   BRAN with retina {row_of(ed_c, arm_key='bran_with_retina')['estimate']} against Ridge {row_of(ed_c, arm_key='ridge')['estimate']} g/dL, no paired difference in the source")
print("  5. Panel f, every ridge AUROC point estimate exceeded that of its BRAN setting")
print(f"      manuscript  {said('every ridge AUROC point estimate exceeded that of its BRAN setting (f)')}")
for pair in ("with_retina", "without_retina", "retina_and_age"):
    bran = next(r for r in ed_f if r["subplot"] == "auroc" and r["pair_setting"] == pair and r["is_bran"] == "True")
    ridge = next(r for r in ed_f if r["subplot"] == "auroc" and r["pair_setting"] == pair and r["is_bran"] == "False")
    diff = next(r for r in ed_f if r["subplot"] == "paired_difference" and r["pair_setting"] == pair)
    print(f"      CSV         {ridge['arm_label']:30s} {ridge['estimate']:20s} above {bran['arm_label']:20s} {bran['estimate']:20s} {float(ridge['estimate']) > float(bran['estimate'])}, paired {iv(diff)} {'includes zero' if float(diff['ci_low']) <= 0 <= float(diff['ci_high']) else 'EXCLUDES ZERO'}")
nocbc = row_of(ed_d, arm_key="no_cbc_input")
print("  6. Panel d, no completed arm beat a classifier without blood count input")
print(f"      manuscript  {said('No completed arm beat a classifier without blood count input (d)')}")
for r in ed_d:
    if r["subplot"] == "macro_auroc" and r["arm_key"] not in ("no_cbc_input", "observed_cbc"):
        print(f"      CSV         {r['arm_label']:22s} {r['estimate']:20s} below No CBC input {nocbc['estimate']}: {float(r['estimate']) < float(nocbc['estimate'])}")
print("      CSV, note   point estimates only. The source has no paired difference with the classifier without CBC input.")
print(f"      CSV, note   Observed CBC {row_of(ed_d, arm_key='observed_cbc')['estimate']} is below No CBC input too")
print(f"      CSV, note   Without retina minus Ridge {iv(row_of(ed_d, arm_key='without_retina_minus_ridge'))}, Bonferroni interval includes zero")
hs = [r for r in ed_h if r["subplot"] == "calibration_slope" and r["map_key"] == "normal_residual" and r["off_scale"] == "False"]
print("  7. Panel h, normal-residual map, BRAN with the retina and its ridge analog gave risks that were too extreme (slope below 1)")
print(f"      manuscript  {said('BRAN with the retina and its ridge analog gave risks that were too extreme')}")
for r in hs:
    print(f"      CSV         slope {r['arm_label']:30s} {iv(r)} {'interval below 1' if float(r['ci_high']) < 1 else 'includes 1' if float(r['ci_low']) <= 1 else 'interval above 1'}")
ho = [r for r in ed_h if r["subplot"] == "observed_over_expected" and r["map_key"] == "normal_residual"]
print("  8. Panel h, normal-residual map, the retina-and-age arm over-predicted (observed over expected below 1)")
print(f"      manuscript  {said('the retina-and-age arm over-predicted (h)')}")
for r in ho:
    print(f"      CSV         observed over expected {r['arm_label']:30s} {iv(r)} {'interval below 1' if float(r['ci_high']) < 1 else 'includes 1' if float(r['ci_low']) <= 1 else 'interval above 1'}")
lo = [r for r in ed_h if r["map_key"] == "logistic"]
print("  9. Panel h, logistic map (methods note of the source, not in the manuscript legend)")
logistic_note = find(r"(With the logistic map every slope interval included 1 and observed over expected ran from \d+\.\d+ to \d+\.\d+)", note)
print(f"      note        {logistic_note[0] if logistic_note else 'SENTENCE NOT FOUND'}")
print(f"      CSV         slope intervals including 1 {sum(float(r['ci_low']) <= 1 <= float(r['ci_high']) for r in lo if r['subplot'] == 'calibration_slope')} of 8")
oe = [float(r["estimate"]) for r in lo if r["subplot"] == "observed_over_expected"]
print(f"      CSV         observed over expected from {min(oe)} to {max(oe)}, the maximum is {next(r['arm_label'] for r in lo if r['subplot'] == 'observed_over_expected' and float(r['estimate']) == max(oe))}")
print(" 10. Panels a and b, BRAN without the retina against the fixed-penalty Ridge (no statement in the manuscript legend)")
for r in ed_b:
    tag = "favors BRAN" if float(r["ci_high"]) < 0 else "favors Ridge" if float(r["ci_low"]) > 0 else "includes zero"
    print(f"      CSV         {r['value_label']:12s} {iv(r, 'difference_pct_of_training_median_mae')} {tag}")
worse = [r["value_label"] for r in ed_a if r["series_key"] == "bran_with_retina" and float(r["mae_ratio_to_training_median"]) > ratio_a[(r["value_label"], "ridge")]]
print(f"      CSV, note   BRAN with retina has a higher ratio than Ridge (point estimate, no paired comparison) for {', '.join(worse)}")
worse = [r["value_label"] for r in ed_a if r["series_key"] == "bran_without_retina" and float(r["mae_ratio_to_training_median"]) > ratio_a[(r["value_label"], "ridge")]]
print(f"      CSV, note   BRAN without retina has a higher ratio than Ridge for {', '.join(worse)}")
q = find(r"paired 95% intervals from ([\d,]+) bootstrap draws", legend_ed4)
print(" 11. Bootstrap draws (not a plotted value, no CSV)")
draws_source = find(r"\(([0-9,]+) draws\)", ed4["legend"])
print(f"      manuscript  {q[0] if q else 'SENTENCE NOT FOUND'}, source legend {draws_source[0] if draws_source else 'NOT FOUND'}, core_claims {core['completion']['bootstrap']['draws']}")
print(" 12. Panel a, BRAN with retina minus BRAN without retina, % of the training-median MAE (core_claims")
print("     completion.whole_panel_retina_effect_pct_median, cbc_cohort, equal to the gap between the two BRAN series)")
print(f"      manuscript  Extended Data legend mentions platelets: {'yes' if 'platelet' in legend_ed4.lower() else 'no'}")
results_retina = find(r"(Adding retinal information reduced error for [^.]*\.)", results)
print(f"      manuscript  Results: {results_retina[0] if results_retina else 'SENTENCE NOT FOUND'}")
for label in ROW_ORDER:
    rec = effect_by_label[label]
    tag = "retina worse, interval excludes zero" if rec["ci95_low"] > 0 else "retina better, interval excludes zero" if rec["ci95_high"] < 0 else "interval includes zero"
    print(f"      aggregate   {label:12s} {rec['estimate']!r} ({rec['ci95_low']!r} to {rec['ci95_high']!r}) {tag}")
print()

print("Numbers of the source's methods note, rounded there, against the CSVs (for a person to compare).")


NOTE_PANEL = {p[0]: p for p in note.split("\n") if re.match(r"[a-h], ", p)}
assert sorted(NOTE_PANEL) == list("abcdefgh")


def note_triple(pattern, letter):
    m = re.search(pattern, NOTE_PANEL[letter])
    return m.groups() if m else None


for what, pattern, r, col in [
    ("c Training median", rf"MAE was {NUM} \[{NUM}, {NUM}\] g/dL for the training median", row_of(ed_c, arm_key="training_median"), "estimate"),
    ("c Ridge", rf"{NUM} \[{NUM}, {NUM}\] for Ridge", row_of(ed_c, arm_key="ridge"), "estimate"),
    ("c BRAN without retina", rf"{NUM} \[{NUM}, {NUM}\] for BRAN without retina and", row_of(ed_c, arm_key="bran_without_retina"), "estimate"),
    ("c BRAN with retina", rf"{NUM} \[{NUM}, {NUM}\] for BRAN with retina, and", row_of(ed_c, arm_key="bran_with_retina"), "estimate"),
    ("c Without retina minus median", rf"BRAN without retina minus median was {SIGNED} \[{SIGNED}, {SIGNED}\] g/dL", row_of(ed_c, arm_key="without_retina_minus_median"), "estimate"),
    ("c Without retina minus Ridge", rf"paired difference \+{NUM} \[{NUM}, {NUM}\] g/dL", row_of(ed_c, arm_key="without_retina_minus_ridge"), "estimate"),
    ("d Training median", rf"Macro AUROC was {NUM} \[{NUM}, {NUM}\] for the training median", row_of(ed_d, arm_key="training_median"), "estimate"),
    ("d Ridge", rf"{NUM} \[{NUM}, {NUM}\] for Ridge, ", row_of(ed_d, arm_key="ridge"), "estimate"),
    ("d BRAN without retina", rf"{NUM} \[{NUM}, {NUM}\] for BRAN without retina, ", row_of(ed_d, arm_key="bran_without_retina"), "estimate"),
    ("d BRAN with retina", rf"{NUM} \[{NUM}, {NUM}\] for BRAN with retina, ", row_of(ed_d, arm_key="bran_with_retina"), "estimate"),
    ("d Observed CBC", rf"{NUM} \[{NUM}, {NUM}\] for the observed CBC", row_of(ed_d, arm_key="observed_cbc"), "estimate"),
    ("d No CBC input", rf"{NUM} \[{NUM}, {NUM}\] for the classifier with no CBC input", row_of(ed_d, arm_key="no_cbc_input"), "estimate"),
    ("d Without retina minus Ridge", rf"BRAN without retina minus Ridge was \+{NUM} \[{SIGNED}, {NUM}\]", row_of(ed_d, arm_key="without_retina_minus_ridge"), "estimate"),
    ("d Without retina minus median", rf"BRAN without retina minus median \+{NUM} \[{NUM}, {NUM}\]\. BRAN completion matched", row_of(ed_d, arm_key="without_retina_minus_median"), "estimate"),
    ("f BRAN with retina", rf"BRAN with retina scored AUROC {NUM} \[{NUM}, {NUM}\]", row_of(ed_f, arm_key="bran_with_retina"), "estimate"),
    ("f Ridge, clinical, retina, age", rf"against {NUM} \[{NUM}, {NUM}\] for ridge on clinical values, retina and age", row_of(ed_f, arm_key="ridge_clinical_retina_age"), "estimate"),
    ("f With retina minus Ridge", rf"retina and age, paired difference {SIGNED} \[{SIGNED}, {NUM}\]", row_of(ed_f, arm_key="with_retina_minus_ridge"), "estimate"),
    ("f BRAN without retina", rf"BRAN without retina scored AUROC {NUM} \[{NUM}, {NUM}\]", row_of(ed_f, arm_key="bran_without_retina"), "estimate"),
    ("f Ridge, clinical and age", rf"against {NUM} \[{NUM}, {NUM}\] for ridge on clinical values and age", row_of(ed_f, arm_key="ridge_clinical_age"), "estimate"),
    ("f Without retina minus Ridge", rf"clinical values and age, paired difference {SIGNED} \[{SIGNED}, {NUM}\]", row_of(ed_f, arm_key="without_retina_minus_ridge"), "estimate"),
    ("f Retina and age", rf"Retina and age scored AUROC {NUM} \[{NUM}, {NUM}\]", row_of(ed_f, arm_key="retina_and_age"), "estimate"),
    ("f Ridge, retina and age", rf"against {NUM} \[{NUM}, {NUM}\] for ridge on retina and age", row_of(ed_f, arm_key="ridge_retina_age"), "estimate"),
    ("f Retina and age minus Ridge", rf"ridge on retina and age, paired difference {SIGNED} \[{SIGNED}, {NUM}\]", row_of(ed_f, arm_key="retina_and_age_minus_ridge"), "estimate"),
    ("h slope BRAN with retina, normal residual", rf"lay below 1 for BRAN with retina, {NUM} \[{NUM}, {NUM}\]", row_of(ed_h, subplot="calibration_slope", arm_key="bran_with_retina", map_key="normal_residual"), "estimate"),
    ("h slope Ridge, clinical, retina, age, normal residual", rf"and Ridge, clinical, retina, age, {NUM} \[{NUM}, {NUM}\]", row_of(ed_h, subplot="calibration_slope", arm_key="ridge_clinical_retina_age", map_key="normal_residual"), "estimate"),
    ("h observed over expected Retina and age, normal residual", rf"predicted more cases than observed, {NUM} \[{NUM}, {NUM}\]", row_of(ed_h, subplot="observed_over_expected", arm_key="retina_and_age", map_key="normal_residual"), "estimate"),
    ("h slope Age only, logistic", rf"slopes {SIGNED} \[{SIGNED}, {NUM}\] and {NUM} \[{SIGNED}, {NUM}\] with the logistic map", row_of(ed_h, subplot="calibration_slope", arm_key="age_only", map_key="logistic"), "estimate"),
    ("h slope Ridge, age and predicted sex, logistic", rf"and {NUM} \[{SIGNED}, {NUM}\] with the logistic map", row_of(ed_h, subplot="calibration_slope", arm_key="ridge_age_predicted_sex", map_key="logistic"), "estimate"),
    ("h slope Age only, normal residual", rf"and {SIGNED} \[{SIGNED}, {NUM}\] and {NUM} \[{SIGNED}, {NUM}\] with the normal residual map", row_of(ed_h, subplot="calibration_slope", arm_key="age_only", map_key="normal_residual"), "estimate"),
    ("h slope Ridge, age and predicted sex, normal residual", rf"and {NUM} \[{SIGNED}, {NUM}\] with the normal residual map", row_of(ed_h, subplot="calibration_slope", arm_key="ridge_age_predicted_sex", map_key="normal_residual"), "estimate"),
]:
    quoted = note_triple(pattern, what[0])
    values = (r[col], r["ci_low"], r["ci_high"])
    if quoted is None:
        print(f"  {what:58s} NOT FOUND IN THE NOTE")
    else:
        quoted = quoted[:3]
        print(f"  {what:58s} note {quoted[0]} [{quoted[1]}, {quoted[2]}]   CSV {shown(values[0], quoted[0])} [{shown(values[1], quoted[1])}, {shown(values[2], quoted[2])}]   {verdict(quoted, values)}")
# Panel b in original units. Each difference and its interval are the percentage times the
# training-median MAE of the whole CBC cohort, as the note says, so the rounded units can be compared.
print("  b in original units (note) against CSV percentage times the training-median MAE of the whole CBC cohort / 100")
units_b = re.search(r"In original units the differences were (.*?)\. Intervals excluded zero", NOTE_PANEL["b"]).group(1)
NOTE_NAME = {"Hemoglobin": "haemoglobin", "Hematocrit": "haematocrit", "Red cells": "red cells", "MCV": "MCV", "MCH": "MCH", "MCHC": "MCHC", "RDW": "RDW", "White cells": "white cells", "Platelets": "platelets"}
U = r"([−+]?\d+\.\d+)"
for r in ed_b:
    agg_name, short, _ = NAMES[r["value_label"]]
    med = populations[WHOLE][short]["training_median"]["value"]
    m = re.search(rf"(?:^|, ){NOTE_NAME[r['value_label']]} {U} \[{U}, {U}\]", units_b)
    vals = [float(r[c]) * med / 100 for c in ("difference_pct_of_training_median_mae", "ci_low", "ci_high")]
    if m is None:
        print(f"    {r['value_label']:12s} NOT FOUND IN THE NOTE")
    else:
        print(f"    {r['value_label']:12s} note {m.group(1)} [{m.group(2)}, {m.group(3)}]   CSV {shown(vals[0], m.group(1))} [{shown(vals[1], m.group(2))}, {shown(vals[2], m.group(3))}]   {verdict(m.groups(), vals)}")
# Panel e in original units. Only the point estimates can be rebuilt, from the stored MAE values of
# the cohort of each series. The unit intervals were bootstrapped and are not in the aggregates.
print("  e in original units (note, point estimates) against BRAN MAE minus ridge MAE stored in core_claims for the cohort of each series")
units_e = re.search(r"In original units the retina and age only differences were (.*?), and the whole panel hidden differences were (.*?)\. With the retina", NOTE_PANEL["e"])
for series, text_e in zip(SERIES_E, units_e.groups()):
    _, slabel, _, _, _, pop_e, bran_arm, ridge_arm = SERIES_E[series]
    for label in ROW_ORDER:
        agg_name, short, _ = NAMES[label]
        arms = populations[pop_e][short]
        value = arms[bran_arm]["value"] - arms[ridge_arm]["value"]
        m = re.search(rf"(?:^|, ){NOTE_NAME[label]} {U} \[", text_e)
        got = "NOT FOUND IN THE NOTE" if m is None else f"note {m.group(1):7s} stored {shown(value, m.group(1)):7s} {verdict((m.group(1),), (value,))}"
        print(f"    {slabel:26s} {label:12s} {got}")
mae_e = re.search(rf"Haemoglobin MAE was {NUM} g/dL for ridge against {NUM} for BRAN, and haematocrit {NUM}% against {NUM}%", NOTE_PANEL["e"])
arms_hb, arms_hct = populations[RETINA]["hemoglobin"], populations[RETINA]["hct"]
stored = (arms_hb["ridge_pca64_age"]["value"], arms_hb["bran_iii_retina_and_age_only"]["value"], arms_hct["ridge_pca64_age"]["value"], arms_hct["bran_iii_retina_and_age_only"]["value"])
print("  e, retina and age only, MAE of ridge and BRAN for hemoglobin then hematocrit")
print(f"      note        {' '.join(mae_e.groups()) if mae_e else 'NOT FOUND'}")
print(f"      stored      {' '.join(shown(v, q) for v, q in zip(stored, mae_e.groups()))}   {verdict(mae_e.groups(), stored)}   core_claims {RETINA}")
print("  Text only in the source, with no data row and no CSV: the AUROC of Age only and of Ridge, age and predicted sex,")
text_only = find(r"(AUROC \d+\.\d+ \[\d+\.\d+, \d+\.\d+\] and \d+\.\d+ \[\d+\.\d+, \d+\.\d+\])", NOTE_PANEL["h"])
print(f"    {text_only[0] if text_only else 'NOT FOUND'}, and the unit-scale differences of b and e.")
print()

print("Cohort of each file (cohort column, established in Part 1).")
for name, rows_, key in [
    ("cbc_b_mae.csv", b_mae, "setting_label"),
    ("cbc_b_retina_age_paired_difference.csv", b_diff, "contrast_label"),
    ("cbc_ed_a_mae_relative_to_median.csv", ed_a, "series_label"),
    ("cbc_ed_b_bran_without_retina_minus_ridge.csv", ed_b, "series_label"),
    ("cbc_ed_c_low_hemoglobin.csv", ed_c, "subplot"),
    ("cbc_ed_d_downstream_macro_auroc.csv", ed_d, "subplot"),
    ("cbc_ed_e_bran_minus_ridge_retinal.csv", ed_e, "series_label"),
    ("cbc_ed_f_low_hemoglobin_auroc.csv", ed_f, "subplot"),
    ("cbc_ed_g_downstream_four_arms.csv", ed_g, "subplot"),
    ("cbc_ed_h_calibration_low_hemoglobin.csv", ed_h, "subplot"),
]:
    for group in dict.fromkeys(r[key] for r in rows_):
        mine = [r for r in rows_ if r[key] == group]
        print(f"  {name:46s} {group:38s} {len(mine):2d} rows  {', '.join(sorted({r['cohort'] for r in mine}))}")
print()

print("Same quantity in two cohorts (both kept, see SPEC_cbc.md). BRAN with retina, whole panel hidden.")
print("  value          Figure_5 b, cohort with retinal images   Extended Data a, whole CBC cohort")
for label in ROW_ORDER:
    b = next(r for r in b_mae if r["value_label"] == label and r["setting_label"] == "BRAN with retina")
    a = next(r for r in ed_a if r["value_label"] == label and r["series_key"] == "bran_with_retina")
    print(f"  {label:12s}   MAE {b['mae']:20s} ratio {b['mae_ratio_to_training_median']:20s}   ratio {a['mae_ratio_to_training_median']}")
print()

print("Other numbers of the old Fig. 4 legend and Results paragraph. They belong to no panel extracted here")
print("and have no CSV. The aggregate value is printed for reference only.")
rows_f = {(r["element"], r["arm"], r["field_or_setting"]): r for r in records("f")}
rows_h = {(r["element"], r["setting"]): r for r in records("h")}


def context(what, quoted, values, where):
    q = "SENTENCE NOT FOUND" if quoted is None else f"{quoted[0]} ({quoted[1]} to {quoted[2]})"
    print(f"  {what}\n      manuscript  {q}\n      aggregate   {values[0]} ({values[1]} to {values[2]})   {where}")


q = find(rf"raised interval coverage below 12 g/dL from {NUM}% to {NUM}% \({NUM} to {NUM}%\)", legend4)
nat = rows_f[("coverage below 12 g/dL", "native", "with retina")]
qua = rows_f[("coverage below 12 g/dL", "quantile", "with retina")]
print("  Interval coverage below 12 g/dL, native then quantile model")
print(f"      manuscript  {'SENTENCE NOT FOUND' if q is None else f'{q[0]}% to {q[1]}% ({q[2]} to {q[3]}%)'}")
print(f"      aggregate   {nat['estimate']} to {qua['estimate']} ({qua['ci95_low']} to {qua['ci95_high']}) as proportions   cbc_fig4 panels.f")
h = rows_h[("haemoglobin MAE, with minus without retina, g/dL", "official test, fold 0 model, sensitivity")]
context("Official test, single deployed model, hemoglobin MAE with minus without retina", find(rf"changed hemoglobin MAE by {SIGNED} g/dL \(95% CI {SIGNED} to {SIGNED}\) for the single deployed model", legend4), (h["estimate"], h["ci95_low"], h["ci95_high"]), "cbc_fig4 panels.h")
h = rows_h[("net benefit at 0.10, with minus without retina", "development, logistic risk map, primary")]
context("Net benefit gain at 0.10, development", find(rf"threshold of 0\.10 in development data \({SIGNED}, 95% CI {SIGNED} to {SIGNED}\)", legend4), (h["estimate"], h["ci95_low"], h["ci95_high"]), "cbc_fig4 panels.h")
q = find(rf"where it was {SIGNED} \({SIGNED} to {SIGNED}\) for the single deployed model and {SIGNED} \({SIGNED} to {SIGNED}\) for the five-fold mean", legend4)
h = rows_h[("net benefit at 0.10, with minus without retina", "official test, fold 0 deployed model, primary")]
context("Net benefit gain at 0.10, official test, single deployed model", q[:3] if q else None, (h["estimate"], h["ci95_low"], h["ci95_high"]), "cbc_fig4 panels.h")
h = rows_h[("net benefit at 0.10, with minus without retina", "official test, five-fold mean, descriptive")]
context("Net benefit gain at 0.10, official test, five-fold mean", q[3:] if q else None, (h["estimate"], h["ci95_low"], h["ci95_high"]), "cbc_fig4 panels.h")
h = rows_h[("haemoglobin MAE, with minus without retina, g/dL", "development, cohort with retina")]
context("Hemoglobin error reduction with the retina, development (the text gives the reduction, the aggregate the signed difference)", find(rf"the reduction was {NUM} g/dL in development data \(95% CI {NUM} to {NUM}\)", results), (h["estimate"], h["ci95_low"], h["ci95_high"]), "cbc_fig4 panels.h")
h = rows_h[("haemoglobin MAE, with minus without retina, g/dL", "official test, five-fold ensemble, primary")]
context("Hemoglobin error reduction with the retina, official test, five-fold ensemble (same sign convention)", find(rf"five-fold ensemble showed a reduction of {NUM} g/dL \({NUM} to {NUM}\)", results), (h["estimate"], h["ci95_low"], h["ci95_high"]), "cbc_fig4 panels.h")
print()
print("check_cbc.py finished without an assertion error.")
sys.exit(0)
