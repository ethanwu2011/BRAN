#!/usr/bin/env python3
"""Source data for Extended Data Figure 4 panels b to d, the three external cohorts without retinal images.

This figure was Extended Data Fig. 5 in the old numbering. Panel a is a schematic and has no data.

Reads only files in ../aggregates and writes three files in ../source_data
    external_b_knhanes_macro_auroc.csv
    external_c_inspire_mortality_auroc.csv
    external_d_hirid_hemoglobin_mae.csv

One row per plotted mark. Values are copied at the precision saved in the aggregates. Nothing is rounded,
averaged or recomputed. Every file carries interval_type, the kind of 95% interval of each row, for the legend.
Every row ends with source_file (the file in ../aggregates that holds the numbers of the row), source_key
(where the row sits in that file, with its list position in square brackets and the fields that select it)
and source_sha256 (the SHA-256 of that file).
Run with python extract/extract_external.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "aggregates"
_ap = argparse.ArgumentParser()
_ap.add_argument("--out-dir", default=str(ROOT / "source_data"))
OUT = Path(_ap.parse_args().out_dir)

SOURCE_FILE = "missing_and_external_fig5_source_data.json"
BINDING_FILE = "Figure5_current_source_binding_and_values.json"
SHA = {name: hashlib.sha256((AGG / name).read_bytes()).hexdigest() for name in (SOURCE_FILE, BINDING_FILE)}

source = json.loads((AGG / SOURCE_FILE).read_text(encoding="utf-8"))
binding = json.loads((AGG / BINDING_FILE).read_text(encoding="utf-8"))

# Text printed on the old figure, with line breaks turned into spaces. Display labels are checked against it.
OLD_FIGURE_TEXT = {run["text"].replace("\n", " ") for run in binding["text_runs"]}


def printed(label, old_spelling=None):
    """Return a display label after confirming the old figure printed it.

    old_spelling is given when the old figure used British spelling and the label is its American form.
    """
    assert (old_spelling or label) in OLD_FIGURE_TEXT, f"label not on the old figure, {label!r}"
    return label


PANEL_TITLE = {
    "b": printed("KNHANES 2024, 7 self-reported diagnoses"),
    "c": printed("INSPIRE, mortality after surgery"),
    "d": printed("HiRID, hemoglobin error", old_spelling="HiRID, haemoglobin error"),
}


def panel_rows(letter):
    panel = source["panels"][letter]
    assert "index" not in panel["columns"]
    return [dict(zip(panel["columns"], row), index=i) for i, row in enumerate(panel["rows"])]


def one(records, **where):
    hits = [r for r in records if all(r[k] == v for k, v in where.items())]
    assert len(hits) == 1, (where, len(hits))
    return hits[0]


def key(letter, index, **where):
    return f"panels.{letter}.rows[{index}] " + " ".join(f"{k}={v}" for k, v in where.items())


def number(x):
    """Write a float with every saved digit and without an exponent."""
    if x is None:
        return ""
    assert isinstance(x, float), x
    text = format(Decimal(repr(x)), "f")
    assert float(text) == x, (text, x)
    return text


def versus_zero(low, high):
    if low > 0:
        return "above zero"
    if high < 0:
        return "below zero"
    return "includes zero"


def write(name, columns, rows):
    """Write one CSV. Every row names one source file, and its SHA-256 is added here."""
    assert columns[-3:] == ["source_file", "source_key", "source_sha256"], columns[-3:]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            row = {**row, "source_sha256": SHA[row["source_file"]]}
            assert set(row) <= set(columns), set(row) - set(columns)
            writer.writerow({c: row.get(c, "") for c in columns})
    print(f"wrote {name} ({len(rows)} rows)")


def mark(panel, cohort, subplot, order, label, is_bran, x, axis_label, where, low="ci95_low", high="ci95_high",
         value="estimate", difference=None, letter=None):
    row = {
        "panel": panel,
        "cohort": cohort,
        "panel_title": PANEL_TITLE[panel],
        "subplot": subplot,
        "row_order": order,
        "label": label,
        "is_bran": is_bran,
        "estimate": number(x[value]),
        "ci95_low": number(x[low]),
        "ci95_high": number(x[high]),
        "axis_label": axis_label,
        "source_file": SOURCE_FILE,
        "source_key": key(letter, x["index"], **where),
    }
    if difference:
        row["difference_definition"] = difference
        row["interval_vs_zero"] = versus_zero(x[low], x[high])
    return row


# Panel b. KNHANES 2024, survey-weighted macro AUROC over seven self-reported diagnoses.
# The plotted value is the prespecified mean of three missing-data patterns (pattern mean3).
e = panel_rows("e")
knhanes_arms = [
    ("bran_state_logistic", printed("BRAN"), True),
    ("raw_gbm_masktrained", printed("Gradient boosting"), False),
    ("raw_logistic_masktrained", printed("Raw logistic"), False),
]
knhanes_contrasts = [
    ("raw_gbm_masktrained", printed("vs gradient boosting")),
    ("raw_logistic_masktrained", printed("vs raw logistic")),
]
rows_b = []
for order, (arm, label, is_bran) in enumerate(knhanes_arms, start=1):
    where = dict(block="survey-weighted macro AUROC", arm_or_comparator=arm, pattern="mean3")
    x = one(e, **where)
    row = mark("b", "KNHANES 2024", "auroc", order, label, is_bran, x, printed("Macro AUROC"), where, letter="e")
    row["interval_type"] = x["interval_method"]
    rows_b.append(row)
for order, (arm, label) in enumerate(knhanes_contrasts, start=1):
    where = dict(block="BRAN minus comparator, three-pattern mean", arm_or_comparator=arm, pattern="mean3")
    x = one(e, **where)
    row = mark("b", "KNHANES 2024", "paired_difference", order, label, True, x, printed("AUROC difference"), where,
               difference=printed("BRAN minus comparator"), letter="e")
    row["noninferiority_margin"] = number(x["margin"])
    row["interval_type"] = x["interval_method"]
    rows_b.append(row)
assert [r["noninferiority_margin"] for r in rows_b[3:]] == ["-0.01", ""], "margin belongs to gradient boosting only"

write(
    "external_b_knhanes_macro_auroc.csv",
    ["panel", "cohort", "panel_title", "subplot", "row_order", "label", "is_bran", "estimate", "ci95_low", "ci95_high",
     "axis_label", "difference_definition", "interval_vs_zero", "noninferiority_margin", "interval_type",
     "source_file", "source_key", "source_sha256"],
    rows_b,
)

# Panel c. INSPIRE, AUROC for death in hospital after surgery.
# Paired differences carry intervals adjusted for the family of two comparisons.
f = panel_rows("f")
inspire_arms = [
    ("BRAN + context", True),
    ("Blood tests + context", False),
    ("Context", False),
]
inspire_contrasts = ["vs blood tests + context", "vs context"]
rows_c = []
for order, (label, is_bran) in enumerate(inspire_arms, start=1):
    where = dict(quantity="AUROC", row=label)
    x = one(f, **where)
    row = mark("c", "INSPIRE", "auroc", order, printed(label), is_bran, x, printed("AUROC"), where, letter="f")
    row["interval_type"] = x["interval_type"]
    rows_c.append(row)
for order, label in enumerate(inspire_contrasts, start=1):
    where = dict(quantity="BRAN + context minus comparator", row=label)
    x = one(f, **where)
    row = mark("c", "INSPIRE", "paired_difference", order, printed(label), True, x, printed("AUROC difference"),
               where, difference=printed("BRAN + context minus comparator"), letter="f")
    row["interval_type"] = x["interval_type"]
    rows_c.append(row)

write(
    "external_c_inspire_mortality_auroc.csv",
    ["panel", "cohort", "panel_title", "subplot", "row_order", "label", "is_bran", "estimate", "ci95_low", "ci95_high",
     "axis_label", "difference_definition", "interval_vs_zero", "interval_type", "source_file", "source_key",
     "source_sha256"],
    rows_c,
)

# Panel d. HiRID, mean absolute error of estimated hemoglobin in g/dL.
# Direct use and local fit were scored on different admissions. The aggregates hold these errors to three
# decimals and the printed bias to two.
g = panel_rows("g")

# The HiRID rows have no interval column of their own. The panel note and the methods note state one kind of
# interval for the whole panel, the paired difference of the local fit included.
HIRID_INTERVAL_TYPE = "fixed-fit admission bootstrap"
hirid_note = source["panels"]["g"]["notes"][0]
assert hirid_note.startswith("Fixed-fit 95% admission-bootstrap intervals, 1,000 draws"), hirid_note
hirid_methods = [p for p in source["methods_notes"].split("\n\n") if p.startswith("g, ICU haemoglobin.")]
assert len(hirid_methods) == 1
assert "which tied raw inputs with ridge" in hirid_methods[0]
assert "Intervals are fixed-fit 95% admission-bootstrap intervals" in hirid_methods[0]
hirid_arms = [
    ("Direct use", "BRAN", True),
    ("Direct use", "AI-READI median", False),
    ("Local fit", "BRAN + ridge", True),
    ("Local fit", "BRAN + offset", True),
    ("Local fit", "Raw inputs + ridge", False),
    ("Local fit", "Local median", False),
]
mae_axis = printed("Mean absolute error (g/dL)")
rows_d = []
for order, (group, label, is_bran) in enumerate(hirid_arms, start=1):
    where = dict(block=group, row=label)
    x = one(g, **where)
    row = mark("d", "HiRID", "mae", order, printed(label), is_bran, x, mae_axis, where, value="mae_g_dl", letter="g")
    row["group"] = group
    row["bias_g_dl"] = number(x["signed_bias_g_dl_printed"])
    row["interval_type"] = HIRID_INTERVAL_TYPE
    rows_d.append(row)
assert [r["bias_g_dl"] for r in rows_d] == ["2.31", "", "", "", "", ""], "bias is printed for direct-use BRAN only"

# The paired difference of the local fit is saved only in the binding file of the old figure.
estimate, low, high = binding["plotted"]["d_paired_state_ridge_minus_raw_ridge"]
rows_d.append({
    "panel": "d",
    "cohort": "HiRID",
    "panel_title": PANEL_TITLE["d"],
    "subplot": "paired_difference",
    "group": "Local fit",
    "row_order": 1,
    "label": printed("vs raw inputs + ridge"),
    "is_bran": True,
    "estimate": number(estimate),
    "ci95_low": number(low),
    "ci95_high": number(high),
    "axis_label": printed("MAE difference (g/dL)"),
    "difference_definition": printed("BRAN + ridge minus comparator"),
    "interval_vs_zero": versus_zero(low, high),
    "interval_type": HIRID_INTERVAL_TYPE,
    "source_file": BINDING_FILE,
    "source_key": "plotted.d_paired_state_ridge_minus_raw_ridge",
})

write(
    "external_d_hirid_hemoglobin_mae.csv",
    ["panel", "cohort", "panel_title", "subplot", "group", "row_order", "label", "is_bran", "estimate", "ci95_low", "ci95_high",
     "axis_label", "difference_definition", "interval_vs_zero", "bias_g_dl", "interval_type", "source_file",
     "source_key", "source_sha256"],
    rows_d,
)
