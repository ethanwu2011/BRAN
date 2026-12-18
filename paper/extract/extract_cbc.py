#!/usr/bin/env python3
"""Source data for the blood count panels.

Figure_5 panel b (was Fig. 4b) and Extended Data Figure 3 (was Extended Data Fig. 4).

Reads only files in ../aggregates and writes CSV files with the prefix cbc_ into ../source_data.
Values are copied at full precision. Nothing is rounded, derived or adjusted.
The cohort column is a label, not a result. For the Figure_5 files it names the population of
core_claims.json whose stored exact MAE values reproduce the row (see "Cohorts" below). For the
Extended Data files it is the cohort that the methods note of the locked source states, and for
panel a (BRAN rows) and panel e the stored MAE values of that cohort are asserted to reproduce the row.
All eight Extended Data panels are read from the locked source data of the ridge comparator figure
(ED4_FILE), whose sha256 equals core_claims.json sources.locked_controls.

Every row has source_file (the one file in ../aggregates that holds every number of the row),
source_key (where the row sits in that file, with its list position in square brackets and the
fields that select it) and source_sha256 (the SHA-256 of that file). These three columns end every
file, except that files with a value_label column add display_label after them. display_label is
the label the figures print, which is value_label with red cells and white cells abbreviated to RBC
and WBC as in Fig. 5a and the legends. It comes after the provenance columns, so the earlier columns
keep their positions.

Run with python extract/extract_cbc.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "aggregates"
_ap = argparse.ArgumentParser()
_ap.add_argument("--out-dir", default=str(ROOT / "source_data"))
OUT = Path(_ap.parse_args().out_dir)

TSV_FILE = "Figure3_whole_CBC_aggregate_MAE.tsv"
FIG4_FILE = "cbc_fig4_source_data.json"
CORE_FILE = "core_claims.json"
FIG2_FILE = "Figure2_locked_condition_source_data.json"
ED4_FILE = "cbc_ridge_comparators_ed4_source_data.json"
# SHA-256 of every file a row can name in source_file.
SHA = {name: hashlib.sha256((AGG / name).read_bytes()).hexdigest() for name in (TSV_FILE, FIG4_FILE, FIG2_FILE, ED4_FILE)}
PROVENANCE = ["source_file", "source_key", "source_sha256"]

fig4 = json.loads((AGG / FIG4_FILE).read_text(encoding="utf-8"))
core = json.loads((AGG / CORE_FILE).read_text(encoding="utf-8"))
fig2 = json.loads((AGG / FIG2_FILE).read_text(encoding="utf-8"))

# The nine values in the order of the old figures.
# (value_key, name in the aggregates, short key in the aggregates, label to print)
VALUES = [
    ("hemoglobin", "Haemoglobin", "hemoglobin", "Hemoglobin"),
    ("hematocrit", "Haematocrit", "hct", "Hematocrit"),
    ("red_cells", "Red cells", "rbc", "Red cells"),
    ("mcv", "MCV", "mcv", "MCV"),
    ("mch", "MCH", "mch", "MCH"),
    ("mchc", "MCHC", "mchc", "MCHC"),
    ("rdw", "RDW", "rdw", "RDW"),
    ("white_cells", "White cells", "wbc", "White cells"),
    ("platelets", "Platelets", "plt", "Platelets"),
]
ORDER = {name: i + 1 for i, (_, name, _, _) in enumerate(VALUES)}
# Map from value_label to display_label, the label printed on the figures.
DISPLAY = {label: label for _, _, _, label in VALUES} | {"Red cells": "RBC", "White cells": "WBC"}
KEY = {name: key for key, name, _, _ in VALUES}
LABEL = {name: label for _, name, _, label in VALUES}
SHORT = {name: short for _, name, short, _ in VALUES}

# Unit strings of the aggregates and the same units as they should print.
UNIT_LABEL = {
    "g/dL": "g/dL",
    "%": "%",
    "fL": "fL",
    "pg": "pg",
    "10^6/µL": "10⁶/µL",
    "10^3/µL": "10³/µL",
}
UNIT = {name: fig4["draw"]["d"]["ref"][short]["unit"] for _, name, short, _ in VALUES}


def cell(v):
    """Text of one CSV cell. Floats keep every digit of the aggregate."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "True" if v else "False"
    if isinstance(v, float):
        return repr(v)
    return str(v)


def write(name, columns, rows):
    """Write one CSV. Every row names one source file, and its SHA-256 is added here.
    A file with value_label also gets display_label, after the provenance columns."""
    assert columns[-3:] == PROVENANCE, (name, columns[-3:])
    labelled = "value_label" in columns
    if labelled:
        columns = columns + ["display_label"]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            r = {**r, "source_sha256": SHA[r["source_file"]]}
            if labelled:
                r["display_label"] = DISPLAY[r["value_label"]]
            assert set(r) == set(columns), (name, sorted(set(r) ^ set(columns)))
            w.writerow([cell(r[c]) for c in columns])
    print(f"wrote {name}  {len(rows)} rows")


def panel(letter):
    p = fig4["panels"][letter]
    return [dict(zip(p["columns"], r)) for r in p["rows"]]


def one(records, **where):
    hits = [r for r in records if all(r[k] == v for k, v in where.items())]
    assert len(hits) == 1, (where, len(hits))
    return hits[0]


# Cohorts. core_claims.json stores exact MAE values for two populations.
#   cbc_cohort              every development participant with a complete blood count
#   cbc_cohort_with_retina  those of them who also have retinal images
# Both floor to the same n of 1,880, so n cannot tell them apart. The cohort of a row is the one
# population whose stored values reproduce the row. Exactly one population must do so.
POPULATIONS = core["completion"]["exact_native_mae_by_population"]
assert set(POPULATIONS) == {"cbc_cohort", "cbc_cohort_with_retina"}, sorted(POPULATIONS)


def cohort_of(short, reproduces):
    """Key of the one population whose arms for this value satisfy reproduces(arms)."""
    hits = [pop for pop, by_value in POPULATIONS.items() if reproduces(by_value[short])]
    assert len(hits) == 1, (short, hits)
    return hits[0]


def same(a, b):
    """Equal up to floating-point error of one subtraction and one division."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


# Figure_5 panel b. MAE of three settings for nine values, whole panel erased.
# The source is the TSV. Its number cells are copied as text, character for character.
# shown_in_table marks the two MAE columns of the table. BRAN with retina is the result and Training
# median is the comparison that the Results cite this panel for ("lower than training-median
# imputation for all nine measurements"). Retina and age is drawn only in the relative-error version.
SETTINGS = [
    # (setting in the TSV, key, order, is_bran, is_reference, shown_in_table, arm in core_claims)
    ("BRAN with retina", "bran_with_retina", 1, True, False, True, "bran_i_cbc_hidden_with_retina"),
    ("Retina and age", "retina_and_age", 2, True, False, False, "bran_iii_retina_and_age_only"),
    ("Training median", "training_median", 3, False, True, True, "training_median"),
]
SETTING = {s[0]: s for s in SETTINGS}
# core_claims names the population of this table outright.
TABLE_COHORT = core["completion"]["table_population"]
assert TABLE_COHORT in POPULATIONS, TABLE_COHORT

with (AGG / TSV_FILE).open(encoding="utf-8", newline="") as f:
    tsv = list(csv.DictReader(f, delimiter="\t"))
assert len(tsv) == 27, len(tsv)

rows = []
for i, r in enumerate(tsv):
    name = r["analyte"]
    _, skey, sorder, is_bran, is_ref, in_table, arm = SETTING[r["setting"]]
    assert r["unit"] == UNIT[name], (name, r["unit"])
    # The named population must hold this MAE, and it must be the only one that does.
    mae = float(r["mae_estimate"])
    assert cohort_of(SHORT[name], lambda arms: arm in arms and arms[arm]["value"] == mae) == TABLE_COHORT, (name, r["setting"])
    rows.append(
        {
            "value_order": ORDER[name],
            "value_key": KEY[name],
            "value_label": LABEL[name],
            "unit": r["unit"],
            "unit_label": UNIT_LABEL[r["unit"]],
            "setting_order": sorder,
            "setting_key": skey,
            "setting_label": r["setting"],
            "is_bran": is_bran,
            "is_reference": is_ref,
            "shown_in_table": in_table,
            "mae": r["mae_estimate"],
            "mae_ci_low": r["ci95_low"],
            "mae_ci_high": r["ci95_high"],
            "mae_ratio_to_training_median": r["ratio_to_fixed_training_median_mae"],
            "n_at_least": r["n_floor20"],
            "cohort": TABLE_COHORT,
            "source_file": TSV_FILE,
            # rows[i] is data line i of the TSV, counted from 0 below the header.
            "source_key": f"rows[{i}] analyte={name} setting={r['setting']}",
        }
    )
rows.sort(key=lambda r: (r["value_order"], r["setting_order"]))
write(
    "cbc_b_mae.csv",
    [
        "value_order", "value_key", "value_label", "unit", "unit_label",
        "setting_order", "setting_key", "setting_label", "is_bran", "is_reference", "shown_in_table",
        "mae", "mae_ci_low", "mae_ci_high", "mae_ratio_to_training_median", "n_at_least", "cohort",
        "source_file", "source_key", "source_sha256",
    ],
    rows,
)

# Figure_5 panel b. Illustrative adult reference intervals.
# Numbers from panels.d rows, printed text (with the laboratory's decimals) from draw.d.ref.
SEX = {"female": (1, "Women"), "male": (2, "Men"), "both": (1, "Women and men")}
rows = []
for j, r in enumerate(panel("d")):
    if r["element"] != "adult reference interval":
        continue
    name = r["field"]
    bands = {b[0]: b for b in fig4["draw"]["d"]["ref"][SHORT[name]]["bands"]}
    band = bands[r["setting"]]
    assert r["estimate"] is None and r["unit"] == UNIT[name]
    rows.append(
        {
            "value_order": ORDER[name],
            "value_key": KEY[name],
            "value_label": LABEL[name],
            "unit": r["unit"],
            "unit_label": UNIT_LABEL[r["unit"]],
            "sex_order": SEX[r["setting"]][0],
            "sex_key": r["setting"],
            "sex_label": SEX[r["setting"]][1],
            "reference_low": r["low_or_ci95_low"],
            "reference_high": r["high_or_ci95_high"],
            "reference_low_text": band[1],
            "reference_high_text": band[2],
            "source_file": FIG4_FILE,
            "source_key": f"panels.d.rows[{j}] element=adult reference interval field={name} setting={r['setting']}",
        }
    )
assert len(rows) == 12, len(rows)
rows.sort(key=lambda r: (r["value_order"], r["sex_order"]))
write(
    "cbc_b_reference_intervals.csv",
    [
        "value_order", "value_key", "value_label", "unit", "unit_label",
        "sex_order", "sex_key", "sex_label",
        "reference_low", "reference_high", "reference_low_text", "reference_high_text",
        "source_file", "source_key", "source_sha256",
    ],
    rows,
)

# Figure_5 panel b, supplementary. Paired MAE differences of the retina-and-age setting.
# Not drawn in the old panel b. The Fig. 4 legend quotes two of these numbers.
# Every number of a row is read from one row of panel c of the Fig. 2 source data, which holds the
# differences in clinical units, the same differences as a percentage of the training-median MAE and
# the lower bound on people. The unit differences must equal, to the last digit, the second copy in
# cbc_fig4_source_data.json (panels.c for the age-only contrast, draw.c minus_med for the median).
fig2c = fig2["panels"]["c"]
fig2c_rows = [dict(zip(fig2c["columns"], r), index=j) for j, r in enumerate(fig2c["rows"])]
pc = panel("c")
rows = []
for _, name, short, _ in VALUES:
    age = one(pc, element="retina and age minus age only, native units", field=name)
    med = fig4["draw"]["c"][short]["minus_med"]
    pct = one(fig2c_rows, field_key=short)
    assert pct["field"] == name
    units = {stem: [pct[f"{stem}_units{suffix}"] for suffix in ("", "_low", "_high")] for stem in ("vs_age_only", "vs_median")}
    assert list(map(repr, units["vs_age_only"])) == list(map(repr, (age["estimate"], age["ci95_low"], age["ci95_high"]))), name
    assert list(map(repr, units["vs_median"])) == list(map(repr, med[:3])), name
    assert isinstance(pct["people_lower_bound"], int) and pct["people_lower_bound"] == age["n_floor20"], name
    # Both contrasts start from the retina-and-age arm. The cohort is the population in which
    # that arm minus the reference arm gives the stored difference.
    cohort_age = cohort_of(
        short,
        lambda arms: "bran_iii_retina_and_age_only" in arms
        and same(arms["bran_iii_retina_and_age_only"]["value"] - arms["ref_iv_age_only"]["value"], units["vs_age_only"][0]),
    )
    cohort_med = cohort_of(
        short,
        lambda arms: "bran_iii_retina_and_age_only" in arms
        and same(arms["bran_iii_retina_and_age_only"]["value"] - arms["training_median"]["value"], units["vs_median"][0]),
    )
    common = {
        "value_order": ORDER[name],
        "value_key": KEY[name],
        "value_label": LABEL[name],
        "unit": UNIT[name],
        "unit_label": UNIT_LABEL[UNIT[name]],
        "n_at_least": pct["people_lower_bound"],
    }
    rows.append(
        {
            **common,
            "contrast_order": 1,
            "contrast_key": "retina_and_age_minus_age_only",
            "contrast_label": "Retina and age minus age only",
            "difference": units["vs_age_only"][0],
            "difference_ci_low": units["vs_age_only"][1],
            "difference_ci_high": units["vs_age_only"][2],
            "difference_pct_of_training_median_mae": pct["vs_age_only_pct"],
            "difference_pct_ci_low": pct["vs_age_only_pct_low"],
            "difference_pct_ci_high": pct["vs_age_only_pct_high"],
            "cohort": cohort_age,
            "source_file": FIG2_FILE,
            # Columns vs_age_only_units, vs_age_only_pct (each with _low and _high) and people_lower_bound.
            "source_key": f"panels.c.rows[{pct['index']}] field_key={short} prefix=vs_age_only",
        }
    )
    rows.append(
        {
            **common,
            "contrast_order": 2,
            "contrast_key": "retina_and_age_minus_training_median",
            "contrast_label": "Retina and age minus training median",
            "difference": units["vs_median"][0],
            "difference_ci_low": units["vs_median"][1],
            "difference_ci_high": units["vs_median"][2],
            "difference_pct_of_training_median_mae": pct["vs_median_pct"],
            "difference_pct_ci_low": pct["vs_median_pct_low"],
            "difference_pct_ci_high": pct["vs_median_pct_high"],
            "cohort": cohort_med,
            "source_file": FIG2_FILE,
            # Columns vs_median_units, vs_median_pct (each with _low and _high) and people_lower_bound.
            "source_key": f"panels.c.rows[{pct['index']}] field_key={short} prefix=vs_median",
        }
    )
write(
    "cbc_b_retina_age_paired_difference.csv",
    [
        "value_order", "value_key", "value_label", "unit", "unit_label",
        "contrast_order", "contrast_key", "contrast_label",
        "difference", "difference_ci_low", "difference_ci_high",
        "difference_pct_of_training_median_mae", "difference_pct_ci_low", "difference_pct_ci_high",
        "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
    ],
    rows,
)


# Extended Data Figure 3 (was Extended Data Fig. 4), all eight panels.
# The source is the locked source data of the ridge comparator figure, ED4_FILE. Its sha256 equals the
# locked controls source that core_claims.json names (sources.locked_controls), and its own title
# calls the figure Extended Data Fig. 5, an older number for the same figure.
# Each panel is read from ed4["panels"][letter]["rows"]. check_cbc.py compares every value with the
# second copy in ed4["draw"] and, where one exists, with the earlier aggregates.
ED4 = AGG / ED4_FILE
assert hashlib.sha256(ED4.read_bytes()).hexdigest() == core["sources"]["locked_controls"]["sha256"], "not the locked controls source"
ed4 = json.loads(ED4.read_text(encoding="utf-8"))
assert set(ed4["panels"]) == set("abcdefgh"), sorted(ed4["panels"])
NOTE = ed4["methods_notes"]["panels"]

# Cohort of each panel. The methods note of the source states it in one sentence, quoted here and
# asserted to be present. For panel a (BRAN rows) and panel e the exact MAE values of core_claims.json
# confirm the same cohort below.
COHORT_SENTENCE = (
    "Panels f and h and the retina-and-age points in e use the people in that cohort with visible "
    "retinal features, also at least 1,880."
)
assert COHORT_SENTENCE in NOTE, "the cohort sentence of the methods note changed"
WHOLE, RETINA = "cbc_cohort", "cbc_cohort_with_retina"
# bran_setting of rows that are not BRAN (comparators and references). A word, so that pandas does not read NaN.
NONE = "none"


def ed4_rows(letter):
    p = ed4["panels"][letter]
    assert p["columns"] == ["element", "setting", "field", "estimate", "ci95_low", "ci95_high", "n_floor20", "source", "source_sha256"]
    return [dict(zip(p["columns"], r), index=i) for i, r in enumerate(p["rows"])]


def ed4_one(records, **where):
    hits = [r for r in records if all(r[k] == v for k, v in where.items())]
    assert len(hits) == 1, (where, len(hits))
    return hits[0]


def ed4_key(letter, r):
    return f"panels.{letter}.rows[{r['index']}] element={r['element']} setting={r['setting']} field={r['field']}"


def ed4_used(letter, used):
    """Every row of the source panel must be written exactly once."""
    assert sorted(used) == list(range(len(ed4["panels"][letter]["rows"]))), (letter, sorted(used))


# Panel a. MAE relative to the training-median MAE, whole panel hidden. Three series per value.
# The source stores no interval for these ratios (ci95_low and ci95_high are null). The interval
# columns are written empty so that a plotter cannot mistake another interval for theirs.
SERIES_A = [
    # (setting in the source, order in the old legend, key, label, is_bran, BRAN setting, arm in core_claims)
    ("ridge", 1, "ridge", "Ridge", False, NONE, None),
    ("native_no_retina", 2, "bran_without_retina", "BRAN without retina", True, "without_retina", "bran_ii_cbc_hidden_no_retina"),
    ("native_with_retina", 3, "bran_with_retina", "BRAN with retina", True, "with_retina", "bran_i_cbc_hidden_with_retina"),
]
src = ed4_rows("a")
rows, used = [], []
for _, name, short, _ in VALUES:
    for setting, sorder, skey, slabel, is_bran, bran_setting, arm in SERIES_A:
        r = ed4_one(src, element="MAE ratio", setting=setting, field=name)
        assert r["ci95_low"] is None and r["ci95_high"] is None
        if arm is not None:
            # The cohort stated by the methods note must be the one population whose stored MAE
            # over its stored training-median MAE gives this ratio.
            assert cohort_of(
                short,
                lambda arms: arm in arms and same(arms[arm]["value"] / arms["training_median"]["value"], r["estimate"]),
            ) == WHOLE, (name, setting)
        used.append(r["index"])
        rows.append(
            {
                "value_order": ORDER[name],
                "value_key": KEY[name],
                "value_label": LABEL[name],
                "series_order": sorder,
                "series_key": skey,
                "series_label": slabel,
                "is_bran": is_bran,
                "bran_setting": bran_setting,
                "mae_ratio_to_training_median": r["estimate"],
                "ci_low": r["ci95_low"],
                "ci_high": r["ci95_high"],
                "n_at_least": r["n_floor20"],
                "cohort": WHOLE,
                "source_file": ED4_FILE,
                "source_key": ed4_key("a", r),
            }
        )
ed4_used("a", used)
write(
    "cbc_ed_a_mae_relative_to_median.csv",
    [
        "value_order", "value_key", "value_label", "series_order", "series_key", "series_label", "is_bran", "bran_setting",
        "mae_ratio_to_training_median", "ci_low", "ci_high", "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
    ],
    rows,
)

# Panel b. BRAN without retina minus Ridge, MAE difference as a percentage of the training-median MAE.
src = ed4_rows("b")
rows, used = [], []
for _, name, short, _ in VALUES:
    r = ed4_one(src, element="paired difference", setting="BRAN minus Ridge", field=name)
    used.append(r["index"])
    rows.append(
        {
            "value_order": ORDER[name],
            "value_key": KEY[name],
            "value_label": LABEL[name],
            "series_order": 1,
            "series_key": "bran_without_retina_minus_ridge",
            "series_label": "BRAN without retina minus Ridge",
            "is_bran": True,
            "bran_setting": "without_retina",
            "difference_pct_of_training_median_mae": r["estimate"],
            "ci_low": r["ci95_low"],
            "ci_high": r["ci95_high"],
            "n_at_least": r["n_floor20"],
            "cohort": WHOLE,
            "source_file": ED4_FILE,
            "source_key": ed4_key("b", r),
        }
    )
ed4_used("b", used)
write(
    "cbc_ed_b_bran_without_retina_minus_ridge.csv",
    [
        "value_order", "value_key", "value_label", "series_order", "series_key", "series_label", "is_bran", "bran_setting",
        "difference_pct_of_training_median_mae", "ci_low", "ci_high", "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
    ],
    rows,
)

# Panels c, d, f and g. One row per arm or paired difference, in the order of the old picture.
# (subplot, row_order, element, setting, arm_key, arm_label, is_bran, bran_setting, is_reference, open_marker)
ARMS_C = [
    ("mae", 1, "MAE below 12 g/dL (g/dL)", "median", "training_median", "Training median", False, NONE, True, True),
    ("mae", 2, "MAE below 12 g/dL (g/dL)", "ridge", "ridge", "Ridge", False, NONE, False, False),
    ("mae", 3, "MAE below 12 g/dL (g/dL)", "native_no_retina", "bran_without_retina", "BRAN without retina", True, "without_retina", False, False),
    ("mae", 4, "MAE below 12 g/dL (g/dL)", "native_with_retina", "bran_with_retina", "BRAN with retina", True, "with_retina", False, False),
    ("paired_difference", 1, "paired difference (g/dL)", "BRAN minus Ridge", "without_retina_minus_ridge", "Without retina minus Ridge", True, "without_retina", False, False),
    ("paired_difference", 2, "paired difference (g/dL)", "BRAN minus median", "without_retina_minus_median", "Without retina minus median", True, "without_retina", False, False),
]
src = ed4_rows("c")
rows, used = [], []
for subplot, order, element, setting, key, label, is_bran, bran_setting, is_ref, open_marker in ARMS_C:
    r = ed4_one(src, element=element, setting=setting, field="Haemoglobin")
    used.append(r["index"])
    rows.append(
        {
            "subplot": subplot,
            "row_order": order,
            "arm_key": key,
            "arm_label": label,
            "is_bran": is_bran,
            "bran_setting": bran_setting,
            "is_reference": is_ref,
            "open_marker": open_marker,
            "estimate": r["estimate"],
            "ci_low": r["ci95_low"],
            "ci_high": r["ci95_high"],
            "unit_label": "g/dL",
            "n_at_least": r["n_floor20"],
            "cohort": WHOLE,
            "source_file": ED4_FILE,
            "source_key": ed4_key("c", r),
        }
    )
ed4_used("c", used)
write(
    "cbc_ed_c_low_hemoglobin.csv",
    [
        "subplot", "row_order", "arm_key", "arm_label", "is_bran", "bran_setting", "is_reference", "open_marker",
        "estimate", "ci_low", "ci_high", "unit_label", "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
    ],
    rows,
)

MARGINAL = "95% bootstrap"
BONFERRONI = "Bonferroni, joint 95% over 2 contrasts"
AUROC_ARM = "macro AUROC"
AUROC_DIFF = "paired AUROC difference, Bonferroni family 95%"
# (subplot, row_order, element, setting, arm_key, arm_label, is_bran, bran_setting, is_reference, open_marker, interval_type)
ARMS_D = [
    ("macro_auroc", 1, AUROC_ARM, "Training median", "training_median", "Training median", False, NONE, True, True, MARGINAL),
    ("macro_auroc", 2, AUROC_ARM, "Ridge", "ridge", "Ridge", False, NONE, False, False, MARGINAL),
    ("macro_auroc", 3, AUROC_ARM, "BRAN without retina", "bran_without_retina", "BRAN without retina", True, "without_retina", False, False, MARGINAL),
    ("macro_auroc", 4, AUROC_ARM, "BRAN with retina", "bran_with_retina", "BRAN with retina", True, "with_retina", False, False, MARGINAL),
    ("macro_auroc", 5, AUROC_ARM, "Observed CBC", "observed_cbc", "Observed CBC", False, NONE, True, False, MARGINAL),
    ("macro_auroc", 6, AUROC_ARM, "No CBC input", "no_cbc_input", "No CBC input", False, NONE, True, True, MARGINAL),
    ("paired_difference", 1, AUROC_DIFF, "native_minus_ridge", "without_retina_minus_ridge", "Without retina minus Ridge", True, "without_retina", False, False, BONFERRONI),
    ("paired_difference", 2, AUROC_DIFF, "native_minus_median", "without_retina_minus_median", "Without retina minus median", True, "without_retina", False, False, BONFERRONI),
]
ARMS_G = [
    ("macro_auroc", 1, AUROC_ARM, "Observed CBC", "observed_cbc", "Observed CBC", False, NONE, True, False, MARGINAL),
    ("macro_auroc", 2, AUROC_ARM, "BRAN without retina", "bran_without_retina", "BRAN without retina", True, "without_retina", False, False, MARGINAL),
    ("macro_auroc", 3, AUROC_ARM, "Training median", "training_median", "Training median", False, NONE, True, True, MARGINAL),
    ("macro_auroc", 4, AUROC_ARM, "No CBC input", "no_cbc_input", "No CBC input", False, NONE, True, True, MARGINAL),
    ("paired_difference", 1, AUROC_DIFF, "BRAN minus median", "without_retina_minus_median", "Without retina minus median", True, "without_retina", False, False, BONFERRONI),
]
for letter, arms, name in [("d", ARMS_D, "cbc_ed_d_downstream_macro_auroc.csv"), ("g", ARMS_G, "cbc_ed_g_downstream_four_arms.csv")]:
    src = ed4_rows(letter)
    rows, used = [], []
    for subplot, order, element, setting, key, label, is_bran, bran_setting, is_ref, open_marker, interval in arms:
        r = ed4_one(src, element=element, setting=setting, field="25 conditions")
        used.append(r["index"])
        rows.append(
            {
                "subplot": subplot,
                "row_order": order,
                "arm_key": key,
                "arm_label": label,
                "is_bran": is_bran,
                "bran_setting": bran_setting,
                "is_reference": is_ref,
                "open_marker": open_marker,
                "estimate": r["estimate"],
                "ci_low": r["ci95_low"],
                "ci_high": r["ci95_high"],
                "interval_type": interval,
                "n_at_least": r["n_floor20"],
                "cohort": WHOLE,
                "source_file": ED4_FILE,
                "source_key": ed4_key(letter, r),
            }
        )
    ed4_used(letter, used)
    write(
        name,
        [
            "subplot", "row_order", "arm_key", "arm_label", "is_bran", "bran_setting", "is_reference", "open_marker",
            "estimate", "ci_low", "ci_high", "interval_type", "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
        ],
        rows,
    )

# Panel f. Each BRAN setting is followed by its ridge match. pair_setting links each row to its pair.
# (subplot, row_order, element, setting, arm_key, arm_label, is_bran, bran_setting, pair_setting)
ARMS_F = [
    ("auroc", 1, "AUROC below 12 g/dL", "bran_i_cbc_hidden_with_retina", "bran_with_retina", "BRAN with retina", True, "with_retina", "with_retina"),
    ("auroc", 2, "AUROC below 12 g/dL", "ridge_noncbc_pca64_age", "ridge_clinical_retina_age", "Ridge, clinical, retina, age", False, NONE, "with_retina"),
    ("auroc", 3, "AUROC below 12 g/dL", "bran_ii_cbc_hidden_no_retina", "bran_without_retina", "BRAN without retina", True, "without_retina", "without_retina"),
    ("auroc", 4, "AUROC below 12 g/dL", "ridge_noncbc_age", "ridge_clinical_age", "Ridge, clinical and age", False, NONE, "without_retina"),
    ("auroc", 5, "AUROC below 12 g/dL", "bran_iii_retina_and_age_only", "retina_and_age", "Retina and age", True, "retina_and_age", "retina_and_age"),
    ("auroc", 6, "AUROC below 12 g/dL", "ridge_pca64_age", "ridge_retina_age", "Ridge, retina and age", False, NONE, "retina_and_age"),
    ("paired_difference", 1, "paired AUROC difference", "i_minus_ridge_noncbc_pca64_age", "with_retina_minus_ridge", "With retina minus Ridge", True, "with_retina", "with_retina"),
    ("paired_difference", 2, "paired AUROC difference", "ii_minus_ridge_noncbc_age", "without_retina_minus_ridge", "Without retina minus Ridge", True, "without_retina", "without_retina"),
    ("paired_difference", 3, "paired AUROC difference", "iii_minus_ridge_pca64_age", "retina_and_age_minus_ridge", "Retina and age minus Ridge", True, "retina_and_age", "retina_and_age"),
]
src = ed4_rows("f")
rows, used = [], []
for subplot, order, element, setting, key, label, is_bran, bran_setting, pair in ARMS_F:
    r = ed4_one(src, element=element, setting=setting, field="Haemoglobin")
    used.append(r["index"])
    rows.append(
        {
            "subplot": subplot,
            "row_order": order,
            "arm_key": key,
            "arm_label": label,
            "is_bran": is_bran,
            "bran_setting": bran_setting,
            "pair_setting": pair,
            "estimate": r["estimate"],
            "ci_low": r["ci95_low"],
            "ci_high": r["ci95_high"],
            "n_at_least": r["n_floor20"],
            "cohort": RETINA,
            "source_file": ED4_FILE,
            "source_key": ed4_key("f", r),
        }
    )
ed4_used("f", used)
write(
    "cbc_ed_f_low_hemoglobin_auroc.csv",
    [
        "subplot", "row_order", "arm_key", "arm_label", "is_bran", "bran_setting", "pair_setting",
        "estimate", "ci_low", "ci_high", "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
    ],
    rows,
)

# Panel e. BRAN minus ridge models given the same inputs plus 64 retinal components, as a percentage
# of the training-median MAE. The same 18 numbers are in core_claims.json (completion.ridge_controls).
# The cohort stated by the methods note must be the one population whose stored MAE values give
# (BRAN MAE minus ridge MAE) over the training-median MAE.
SERIES_E = {
    # setting in the source: (order in the old legend, key, label, BRAN setting, cohort, BRAN arm, ridge arm)
    "retina and age only": (1, "retina_and_age_only", "Retina and age only", "retina_and_age", RETINA, "bran_iii_retina_and_age_only", "ridge_pca64_age"),
    "whole panel hidden with retina": (2, "panel_hidden_with_retina", "Panel hidden, with retina", "with_retina", WHOLE, "bran_i_cbc_hidden_with_retina", "ridge_noncbc_pca64_age"),
}
src = ed4_rows("e")
rows, used = [], []
for _, name, short, _ in VALUES:
    for setting, (sorder, skey, slabel, bran_setting, cohort, bran_arm, ridge_arm) in SERIES_E.items():
        r = ed4_one(src, element="BRAN minus ridge, % of median MAE", setting=setting, field=name)
        assert cohort_of(
            short,
            lambda arms: bran_arm in arms
            and ridge_arm in arms
            and same((arms[bran_arm]["value"] - arms[ridge_arm]["value"]) / arms["training_median"]["value"] * 100, r["estimate"]),
        ) == cohort, (name, setting)
        used.append(r["index"])
        rows.append(
            {
                "value_order": ORDER[name],
                "value_key": KEY[name],
                "value_label": LABEL[name],
                "series_order": sorder,
                "series_key": skey,
                "series_label": slabel,
                "is_bran": True,
                "bran_setting": bran_setting,
                "difference_pct_of_training_median_mae": r["estimate"],
                "ci_low": r["ci95_low"],
                "ci_high": r["ci95_high"],
                "n_at_least": r["n_floor20"],
                "cohort": cohort,
                "source_file": ED4_FILE,
                "source_key": ed4_key("e", r),
            }
        )
ed4_used("e", used)
write(
    "cbc_ed_e_bran_minus_ridge_retinal.csv",
    [
        "value_order", "value_key", "value_label", "series_order", "series_key", "series_label", "is_bran", "bran_setting",
        "difference_pct_of_training_median_mae", "ci_low", "ci_high", "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
    ],
    rows,
)

# Panel h. Calibration slope and observed over expected below 12 g/dL, eight arms, two risk maps.
# The source stores these values with three decimals. They are copied as stored.
# off_scale marks the slope marks that the old figure replaced with the words "Off scale". The
# source names them in a note of panel h.
ARMS_H = [
    # (arm in the source, arm_order, block, arm_key, is_bran, BRAN setting, is_reference)
    ("BRAN with retina", 1, 1, "bran_with_retina", True, "with_retina", False),
    ("BRAN without retina", 2, 1, "bran_without_retina", True, "without_retina", False),
    ("Retina and age", 3, 1, "retina_and_age", True, "retina_and_age", False),
    ("Age only", 4, 1, "age_only", False, NONE, True),
    ("Ridge, clinical, retina, age", 5, 2, "ridge_clinical_retina_age", False, NONE, False),
    ("Ridge, clinical and age", 6, 2, "ridge_clinical_age", False, NONE, False),
    ("Ridge, retina and age", 7, 2, "ridge_retina_age", False, NONE, False),
    ("Ridge, age and predicted sex", 8, 2, "ridge_age_predicted_sex", False, NONE, False),
]
MAPS_H = [
    # (map in the source, map_order, map_key, map_label, marker)
    ("logistic_recalibration", 1, "logistic", "Logistic map", "circle"),
    ("gaussian_residual", 2, "normal_residual", "Normal residual map", "square"),
]
METRICS_H = [
    # (element in the source, subplot)
    ("calibration slope", "calibration_slope"),
    ("observed over expected", "observed_over_expected"),
]
OFF_SCALE_NOTE = "Slopes of Age only and Ridge, age and predicted sex are off scale on the canvas."
assert ed4["panels"]["h"]["notes"] == [OFF_SCALE_NOTE], ed4["panels"]["h"]["notes"]
OFF_SCALE = {("calibration slope", "Age only"), ("calibration slope", "Ridge, age and predicted sex")}
src = ed4_rows("h")
rows, used = [], []
for element, subplot in METRICS_H:
    for arm, aorder, block, akey, is_bran, bran_setting, is_ref in ARMS_H:
        for mapping, morder, mkey, mlabel, marker in MAPS_H:
            r = ed4_one(src, element=element, setting=f"{arm}, {mapping}", field="below 12 g/dL")
            used.append(r["index"])
            rows.append(
                {
                    "subplot": subplot,
                    "arm_order": aorder,
                    "arm_block": block,
                    "arm_key": akey,
                    "arm_label": arm,
                    "is_bran": is_bran,
                    "bran_setting": bran_setting,
                    "is_reference": is_ref,
                    "map_order": morder,
                    "map_key": mkey,
                    "map_label": mlabel,
                    "marker": marker,
                    "estimate": r["estimate"],
                    "ci_low": r["ci95_low"],
                    "ci_high": r["ci95_high"],
                    "off_scale": (element, arm) in OFF_SCALE,
                    "n_at_least": r["n_floor20"],
                    "cohort": RETINA,
                    "source_file": ED4_FILE,
                    "source_key": ed4_key("h", r),
                }
            )
ed4_used("h", used)
write(
    "cbc_ed_h_calibration_low_hemoglobin.csv",
    [
        "subplot", "arm_order", "arm_block", "arm_key", "arm_label", "is_bran", "bran_setting", "is_reference",
        "map_order", "map_key", "map_label", "marker", "estimate", "ci_low", "ci_high", "off_scale",
        "n_at_least", "cohort", "source_file", "source_key", "source_sha256",
    ],
    rows,
)

print("All eight Extended Data panels written from " + ED4_FILE + ".")
