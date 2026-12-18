"""Check the Figure_2 source-data CSVs against the saved aggregates.

This script does not import or reuse extract_fig2.py. It re-reads the aggregates with its
own code, asserts that every numeric cell of every fig2_*.csv equals its source value
exactly, and then prints the numbers quoted in the manuscript text, the legend and the old
figure next to the CSV values so that a person can compare them.

It also checks the statements of spec/SPEC_fig2.md that can be tested. These are the column
lists, the cells written in scientific notation, the count of conditions that are lower with
the retina, the saved marker size rule, the numbers printed on the schematic of panel a and
the locked note on the cardiometabolic and vascular family.

Every row names its source in source_file, source_key and source_sha256. The key is followed
into the named aggregate as a separate route, every number of the row must equal the value at
that key, and the file must have the recorded SHA-256 and the SHA-256 that the plot receipt pins.

Run with
    python extract/check_fig2.py
Exit status 0 means every assertion passed and every quoted number agrees after rounding.
Open points for the author are printed and do not change the exit status.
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
SPEC_FILE = ROOT / "spec" / "SPEC_fig2.md"

FAILURES = []
CHECKED = {"cells": 0}


def load_json(name):
    with open(AGG / name, encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(name):
    with open(SRC / name, encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for i, row in enumerate(rows):
        for key, text in row.items():
            if text is None or text == "" or text.lower() == "nan":
                FAILURES.append(f"{name} row {i + 1} column {key} is empty")
    return rows


def expect(condition, message):
    if not condition:
        FAILURES.append(message)


def same_number(text, source, where, *also):
    """The CSV cell must parse to exactly the source float. Extra sources must agree too."""
    CHECKED["cells"] += 1
    value = float(text)
    if value != source:
        FAILURES.append(f"{where}  CSV {text} differs from source {source!r}")
    elif text != repr(source):
        # Same number, different digits. The CSV must carry the shortest exact form.
        FAILURES.append(f"{where}  CSV text {text} is not written as {source!r}")
    for other in also:
        if other != source:
            FAILURES.append(f"{where}  second source {other!r} differs from first source {source!r}")
    return value


def same_text(text, source, where):
    CHECKED["cells"] += 1
    if text != source:
        FAILURES.append(f"{where}  CSV {text!r} differs from expected {source!r}")


# Sources, read afresh
a3 = load_json("modality_contribution_a3_aggregate.json")
locked = load_json("Figure2_locked_condition_source_data.json")
receipt = load_json("Figure2_current_plot_values_and_receipt.json")
core = load_json("core_claims.json")

A3 = {}
for entry in a3["rows"]:
    A3[entry["endpoint"]] = entry
expect(len(A3) == 26, "A3 aggregate does not hold 26 conditions")
expect(sorted(A3) == sorted(a3["endpoint_names"]), "A3 rows and endpoint_names differ")

locked_cols = locked["panels"]["b"]["columns"]
LOCKED = {}
for entry in locked["panels"]["b"]["rows"]:
    record = dict(zip(locked_cols, entry))
    LOCKED[record["condition_code"]] = record

MARKER = {m["code"]: m for m in receipt["panels"]["condition_map"]["markers"]}
MARKER_ORDER = [m["code"] for m in receipt["panels"]["condition_map"]["markers"]]
POINTS = {
    "combined_minus_clinical": receipt["panels"]["retinal_added"]["points"],
    "combined_minus_retinal": receipt["panels"]["clinical_added"]["points"],
}
SUMMARY = {
    "combined_minus_clinical": receipt["category_summaries"]["retinal"],
    "combined_minus_retinal": receipt["category_summaries"]["clinical"],
}
PANEL_SUMMARY = {
    "combined_minus_clinical": receipt["panels"]["retinal_added"]["category_summaries"],
    "combined_minus_retinal": receipt["panels"]["clinical_added"]["category_summaries"],
}
TITLE = {
    "combined_minus_clinical": receipt["macro_table_values"][0][0],
    "combined_minus_retinal": receipt["macro_table_values"][1][0],
}
expect(TITLE["combined_minus_clinical"] == "Retina added", "receipt table row 1 is not Retina added")
expect(TITLE["combined_minus_retinal"] == "Clinical added", "receipt table row 2 is not Clinical added")

PRINTED_FAMILY = {"eye": "Eye", "cardio": "Cardiometabolic and vascular", "other": "Other"}
FAMILY_CODE = {v: k for k, v in PRINTED_FAMILY.items()}
FAMILY_SEQUENCE = ["Eye", "Cardiometabolic and vascular", "Other"]


def printed_label(code):
    raw = A3[code]["label"]
    return receipt["display_label_overrides"].get(raw, raw)


def family_of(code):
    from_locked = LOCKED[code]["group"]
    from_receipt = {p["code"]: p["group"] for p in POINTS["combined_minus_clinical"]}[code]
    from_receipt_2 = {p["code"]: p["group"] for p in POINTS["combined_minus_retinal"]}[code]
    expect(from_locked == from_receipt == from_receipt_2, f"family of {code} differs between sources")
    return PRINTED_FAMILY[from_locked]


# fig2_b_condition_auroc.csv
b = load_csv("fig2_b_condition_auroc.csv")
name = "fig2_b_condition_auroc.csv"
expect(len(b) == 26, f"{name} has {len(b)} rows, expected 26")
expect([r["condition_code"] for r in b] == MARKER_ORDER, f"{name} row order differs from the receipt marker order")
expect(sorted(r["condition_code"] for r in b) == sorted(A3), f"{name} does not list the 26 A3 conditions once each")
for r in b:
    code = r["condition_code"]
    src, lk, mk = A3[code], LOCKED[code], MARKER[code]
    arms, gain = src["arms"], src["contrasts"]["combined_minus_clinical"]
    point = {p["code"]: p for p in POINTS["combined_minus_clinical"]}[code]
    w = f"{name} {code}"
    expect(lk["condition"] == src["label"], f"{w} label differs between locked file and A3")
    same_text(r["condition"], printed_label(code), f"{w} condition")
    same_text(r["family"], family_of(code), f"{w} family")
    same_number(r["clinical_only_auroc"], arms["clinical"]["auroc"], f"{w} clinical_only_auroc", lk["clinical_only_auroc"], mk["x"])
    same_number(r["clinical_only_ci95_low"], arms["clinical"]["ci95"][0], f"{w} clinical_only_ci95_low")
    same_number(r["clinical_only_ci95_high"], arms["clinical"]["ci95"][1], f"{w} clinical_only_ci95_high")
    same_number(r["retinal_only_auroc"], arms["retinal"]["auroc"], f"{w} retinal_only_auroc", lk["retinal_only_auroc"], mk["y"])
    same_number(r["retinal_only_ci95_low"], arms["retinal"]["ci95"][0], f"{w} retinal_only_ci95_low")
    same_number(r["retinal_only_ci95_high"], arms["retinal"]["ci95"][1], f"{w} retinal_only_ci95_high")
    same_number(r["combined_auroc"], arms["both"]["auroc"], f"{w} combined_auroc", lk["combined_auroc"])
    same_number(r["combined_ci95_low"], arms["both"]["ci95"][0], f"{w} combined_ci95_low")
    same_number(r["combined_ci95_high"], arms["both"]["ci95"][1], f"{w} combined_ci95_high")
    same_number(r["retina_added"], gain["delta"], f"{w} retina_added", lk["added_by_retina"], point["delta"])
    same_number(r["retina_added_ci95_low"], gain["ci95"][0], f"{w} retina_added_ci95_low", lk["added_ci95_low"])
    same_number(r["retina_added_ci95_high"], gain["ci95"][1], f"{w} retina_added_ci95_high", lk["added_ci95_high"])
    same_number(r["retina_added_abs"], mk["abs_retinal_delta"], f"{w} retina_added_abs", abs(gain["delta"]))
    in_receipt = code in receipt["panels"]["condition_map"]["labels"]
    in_locked = code in locked["draw"]["lab"]
    expect(in_receipt == in_locked, f"{w} labeled set differs between receipt and locked file")
    same_text(r["labeled_in_old_figure"], str(in_receipt), f"{w} labeled_in_old_figure")
    if in_receipt:
        expect(receipt["panels"]["condition_map"]["labels"][code] == r["condition"], f"{w} printed label differs from the receipt label")
    expect(float(r["clinical_only_ci95_low"]) <= float(r["clinical_only_auroc"]) <= float(r["clinical_only_ci95_high"]), f"{w} clinical interval does not bracket the estimate")
    expect(float(r["retinal_only_ci95_low"]) <= float(r["retinal_only_auroc"]) <= float(r["retinal_only_ci95_high"]), f"{w} retinal interval does not bracket the estimate")
    expect(float(r["retina_added_ci95_low"]) <= float(r["retina_added"]) <= float(r["retina_added_ci95_high"]), f"{w} gain interval does not bracket the estimate")
labels_printed = [r["condition"] for r in b]
expect("Type 2 diabetes" in labels_printed and "Type II diabetes" not in labels_printed, "Type 2 diabetes label override not applied")
for text in labels_printed:
    for british in ("haem", "colour", "oedema", "anaem", "tumour", "ischaem", "oesoph", "diarrhoea"):
        expect(british not in text.lower(), f"label {text!r} has a British spelling")

# fig2_b_macro_gain_table.csv
t = load_csv("fig2_b_macro_gain_table.csv")
name = "fig2_b_macro_gain_table.csv"
expect([r["contrast"] for r in t] == ["combined_minus_clinical", "combined_minus_retinal"], f"{name} rows are not the two contrasts in order")
for i, r in enumerate(t):
    con = r["contrast"]
    src = a3["macro"]["contrasts"][con]
    rc_label, rc_delta, rc_ci = receipt["macro_table_values"][i]
    cc = core["native_detection"]["a3_macro"]["contrasts"][con]
    w = f"{name} {con}"
    same_text(r["modality_added"], rc_label, f"{w} modality_added")
    same_number(r["n_conditions"], a3["parameters"]["endpoint_count"], f"{w} n_conditions", receipt["condition_count"], len(A3))
    same_number(r["mean_paired_auroc_difference"], src["delta"], f"{w} mean_paired_auroc_difference", rc_delta, cc["delta"])
    same_number(r["ci95_low"], src["ci95"][0], f"{w} ci95_low", rc_ci[0], cc["ci95"][0])
    same_number(r["ci95_high"], src["ci95"][1], f"{w} ci95_high", rc_ci[1], cc["ci95"][1])
    per_condition = [A3[c]["contrasts"][con]["delta"] for c in A3]
    expect(abs(sum(per_condition) / 26 - float(r["mean_paired_auroc_difference"])) < 1e-12, f"{w} is not the mean of the 26 condition differences")

# fig2_text_macro_auroc_by_input.csv
m = load_csv("fig2_text_macro_auroc_by_input.csv")
name = "fig2_text_macro_auroc_by_input.csv"
expect([r["arm"] for r in m] == ["clinical", "retinal", "both"], f"{name} rows are not clinical, retinal, both")
PRINTED_ARM = {"clinical": "Clinical only", "retinal": "Retinal only", "both": "Combined"}
for r in m:
    arm = r["arm"]
    src = a3["macro"]["arms"][arm]
    cc = core["native_detection"]["a3_macro"]["arms"][arm]
    w = f"{name} {arm}"
    same_text(r["inputs"], PRINTED_ARM[arm], f"{w} inputs")
    same_number(r["n_conditions"], a3["parameters"]["endpoint_count"], f"{w} n_conditions")
    same_number(r["macro_auroc"], src["auroc"], f"{w} macro_auroc", cc["auroc"])
    same_number(r["ci95_low"], src["ci95"][0], f"{w} ci95_low", cc["ci95"][0])
    same_number(r["ci95_high"], src["ci95"][1], f"{w} ci95_high", cc["ci95"][1])
    per_condition = [A3[c]["arms"][arm]["auroc"] for c in A3]
    expect(abs(sum(per_condition) / 26 - float(r["macro_auroc"])) < 1e-12, f"{w} is not the mean of the 26 condition AUROCs")

# fig2_c_condition_difference.csv
c = load_csv("fig2_c_condition_difference.csv")
name = "fig2_c_condition_difference.csv"
expect(len(c) == 52, f"{name} has {len(c)} rows, expected 52")
for con in ("combined_minus_clinical", "combined_minus_retinal"):
    part = [r for r in c if r["contrast"] == con]
    expect(len(part) == 26, f"{name} {con} has {len(part)} rows, expected 26")
    expect(sorted(r["condition_code"] for r in part) == sorted(A3), f"{name} {con} does not list the 26 conditions once each")
    expect([r["condition_code"] for r in part] == [p["code"] for p in POINTS[con]], f"{name} {con} row order differs from the receipt")
    receipt_point = {p["code"]: p for p in POINTS[con]}
    for fam in FAMILY_SEQUENCE:
        members = [code for code in A3 if family_of(code) == fam]
        ascending = sorted(members, key=lambda code: A3[code]["contrasts"][con]["delta"])
        rank = {code: i + 1 for i, code in enumerate(ascending)}
        for r in part:
            if r["family"] == fam:
                expect(r["condition_code"] in rank, f"{name} {con} {r['condition_code']} is in the wrong family")
                same_number(r["rank_in_family"], rank.get(r["condition_code"]), f"{name} {con} {r['condition_code']} rank_in_family")
    for r in part:
        code = r["condition_code"]
        src = A3[code]["contrasts"][con]
        w = f"{name} {con} {code}"
        same_text(r["modality_added"], TITLE[con], f"{w} modality_added")
        same_text(r["family"], family_of(code), f"{w} family")
        same_text(r["condition"], printed_label(code), f"{w} condition")
        other_arm = "clinical" if con == "combined_minus_clinical" else "retinal"
        same_number(r["auroc_difference"], src["delta"], f"{w} auroc_difference", receipt_point[code]["delta"])
        same_number(r["ci95_low"], src["ci95"][0], f"{w} ci95_low")
        same_number(r["ci95_high"], src["ci95"][1], f"{w} ci95_high")
        arm_gap = A3[code]["arms"]["both"]["auroc"] - A3[code]["arms"][other_arm]["auroc"]
        expect(abs(arm_gap - float(r["auroc_difference"])) < 1e-12, f"{w} is not combined minus {other_arm}")
        expect(float(r["ci95_low"]) <= float(r["auroc_difference"]) <= float(r["ci95_high"]), f"{w} interval does not bracket the estimate")
by_code_b = {r["condition_code"]: r for r in b}
for r in c:
    if r["contrast"] == "combined_minus_clinical":
        expect(r["auroc_difference"] == by_code_b[r["condition_code"]]["retina_added"], f"{name} and panel b disagree on {r['condition_code']}")

# fig2_c_family_mean.csv
f = load_csv("fig2_c_family_mean.csv")
name = "fig2_c_family_mean.csv"
expect(len(f) == 6, f"{name} has {len(f)} rows, expected 6")
strip_cols = locked["panels"]["b strip"]["columns"]
STRIP = {}
for entry in locked["panels"]["b strip"]["rows"]:
    record = dict(zip(strip_cols, entry))
    STRIP[record["group"]] = record
expected_order = [(con, fam) for con in ("combined_minus_clinical", "combined_minus_retinal") for fam in FAMILY_SEQUENCE]
expect([(r["contrast"], r["family"]) for r in f] == expected_order, f"{name} rows are not in contrast then family order")
for r in f:
    con, code = r["contrast"], FAMILY_CODE[r["family"]]
    src, src2 = SUMMARY[con][code], PANEL_SUMMARY[con][code]
    w = f"{name} {con} {code}"
    same_text(r["modality_added"], TITLE[con], f"{w} modality_added")
    members = [x for x in c if x["contrast"] == con and x["family"] == r["family"]]
    same_number(r["n_conditions"], src["count"], f"{w} n_conditions", src2["count"], len(members))
    same_number(r["mean_auroc_difference"], src["mean"], f"{w} mean_auroc_difference", src2["mean"])
    same_number(r["ci95_low"], src["ci"][0], f"{w} ci95_low", src2["ci"][0])
    same_number(r["ci95_high"], src["ci"][1], f"{w} ci95_high", src2["ci"][1])
    if con == "combined_minus_clinical":
        old = STRIP[code]
        expect(old["macro_difference"] == src["mean"] and old["ci95_low"] == src["ci"][0] and old["ci95_high"] == src["ci"][1] and old["conditions"] == src["count"], f"{w} differs from the locked strip")
    mean_of_points = sum(float(x["auroc_difference"]) for x in members) / len(members)
    expect(abs(mean_of_points - float(r["mean_auroc_difference"])) < 1e-12, f"{w} is not the mean of its condition points")
    expect(float(r["ci95_low"]) <= float(r["mean_auroc_difference"]) <= float(r["ci95_high"]), f"{w} interval does not bracket the mean")

# Columns, as listed in the spec
spec_text = SPEC_FILE.read_text(encoding="utf-8")
LOADED = {
    "fig2_b_condition_auroc.csv": b,
    "fig2_b_macro_gain_table.csv": t,
    "fig2_c_condition_difference.csv": c,
    "fig2_c_family_mean.csv": f,
    "fig2_text_macro_auroc_by_input.csv": m,
}
PROVENANCE_COLUMNS = ["source_file", "source_key", "source_sha256"]
EXPECTED_COLUMNS = {
    "fig2_b_condition_auroc.csv": [
        "condition_code", "condition", "family",
        "clinical_only_auroc", "clinical_only_ci95_low", "clinical_only_ci95_high",
        "retinal_only_auroc", "retinal_only_ci95_low", "retinal_only_ci95_high",
        "combined_auroc", "combined_ci95_low", "combined_ci95_high",
        "retina_added", "retina_added_ci95_low", "retina_added_ci95_high",
        "retina_added_abs", "labeled_in_old_figure",
    ] + PROVENANCE_COLUMNS,
    "fig2_b_macro_gain_table.csv": ["modality_added", "contrast", "n_conditions", "mean_paired_auroc_difference", "ci95_low", "ci95_high"] + PROVENANCE_COLUMNS,
    "fig2_c_condition_difference.csv": ["modality_added", "contrast", "family", "condition_code", "condition", "rank_in_family", "auroc_difference", "ci95_low", "ci95_high"] + PROVENANCE_COLUMNS,
    "fig2_c_family_mean.csv": ["modality_added", "contrast", "family", "n_conditions", "mean_auroc_difference", "ci95_low", "ci95_high"] + PROVENANCE_COLUMNS,
    "fig2_text_macro_auroc_by_input.csv": ["inputs", "arm", "n_conditions", "macro_auroc", "ci95_low", "ci95_high"] + PROVENANCE_COLUMNS,
}
SPEC_TABLE = {}
for line in spec_text.splitlines():
    if line.startswith("| `fig2_"):
        parts = [part.strip() for part in line.strip().strip("|").split("|")]
        SPEC_TABLE[parts[0].strip("`")] = (int(parts[1]), re.findall(r"`([^`]+)`", parts[2]))
expect(sorted(path.name for path in SRC.glob("fig2_*.csv")) == sorted(LOADED), "source_data holds other fig2 files than the five checked here")
expect(sorted(SPEC_TABLE) == sorted(LOADED), "the column table of the spec does not list exactly the five fig2 files")
HEADER = {}
for name, rows in LOADED.items():
    with open(SRC / name, encoding="utf-8", newline="") as handle:
        HEADER[name] = next(csv.reader(handle))
    expect(HEADER[name] == EXPECTED_COLUMNS[name], f"{name} header is {HEADER[name]}, expected {EXPECTED_COLUMNS[name]}")
    if name in SPEC_TABLE:
        expect(SPEC_TABLE[name][1] == HEADER[name], f"{name} columns in the spec table {SPEC_TABLE[name][1]} differ from the file header {HEADER[name]}")
        expect(SPEC_TABLE[name][0] == len(rows), f"{name} has {len(rows)} rows but the spec table says {SPEC_TABLE[name][0]}")

# Provenance columns, followed into the aggregates
A3_NAME = "modality_contribution_a3_aggregate.json"
RECEIPT_NAME = "Figure2_current_plot_values_and_receipt.json"
LOCKED_NAME = "Figure2_locked_condition_source_data.json"
FILE_SHA = {n: hashlib.sha256((AGG / n).read_bytes()).hexdigest() for n in (A3_NAME, RECEIPT_NAME, LOCKED_NAME)}
PINNED = {Path(k).name: v for k, v in receipt["pinned_sha256"].items()}
expect(PINNED.get("aggregate_table.json") == FILE_SHA[A3_NAME], "the A3 aggregate is not the file the plot receipt pins")
expect(PINNED.get("fig2_source_data.json") == FILE_SHA[LOCKED_NAME], "the locked source data is not the file the plot receipt pins")
A3_POSITION = {entry["endpoint"]: i for i, entry in enumerate(a3["rows"])}
RECORD = {A3_NAME: a3, RECEIPT_NAME: receipt}
SUMMARY_KEY = {"combined_minus_clinical": "retinal", "combined_minus_retinal": "clinical"}


def at_key(source_file, key):
    """The value at a slash-separated key path of a JSON aggregate (list positions are numbers)."""
    node = RECORD[source_file]
    for part in key.split("/"):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def expected_source(name, r):
    """The file and key path the row must name, built here from the row's own identifiers."""
    if name == "fig2_b_condition_auroc.csv":
        return A3_NAME, f"rows/{A3_POSITION[r['condition_code']]}"
    if name == "fig2_b_macro_gain_table.csv":
        return A3_NAME, f"macro/contrasts/{r['contrast']}"
    if name == "fig2_text_macro_auroc_by_input.csv":
        return A3_NAME, f"macro/arms/{r['arm']}"
    if name == "fig2_c_condition_difference.csv":
        return A3_NAME, f"rows/{A3_POSITION[r['condition_code']]}/contrasts/{r['contrast']}"
    return RECEIPT_NAME, f"category_summaries/{SUMMARY_KEY[r['contrast']]}/{FAMILY_CODE[r['family']]}"


PROVENANCE_ROWS = 0
for name, rows in LOADED.items():
    for r in rows:
        w = f"{name} provenance {r['source_key']}"
        want_file, want_key = expected_source(name, r)
        same_text(r["source_file"], want_file, f"{w} source_file")
        same_text(r["source_key"], want_key, f"{w} source_key")
        same_text(r["source_sha256"], FILE_SHA[want_file], f"{w} source_sha256")
        node = at_key(want_file, want_key)
        if name == "fig2_b_condition_auroc.csv":
            expect(at_key(want_file, want_key)["endpoint"] == r["condition_code"], f"{w} names another condition")
            for prefix, arm in (("clinical_only", "clinical"), ("retinal_only", "retinal"), ("combined", "both")):
                same_number(r[f"{prefix}_auroc"], node["arms"][arm]["auroc"], f"{w} {prefix}_auroc")
                same_number(r[f"{prefix}_ci95_low"], node["arms"][arm]["ci95"][0], f"{w} {prefix}_ci95_low")
                same_number(r[f"{prefix}_ci95_high"], node["arms"][arm]["ci95"][1], f"{w} {prefix}_ci95_high")
            gain = node["contrasts"]["combined_minus_clinical"]
            same_number(r["retina_added"], gain["delta"], f"{w} retina_added")
            same_number(r["retina_added_ci95_low"], gain["ci95"][0], f"{w} retina_added_ci95_low")
            same_number(r["retina_added_ci95_high"], gain["ci95"][1], f"{w} retina_added_ci95_high")
            same_number(r["retina_added_abs"], abs(gain["delta"]), f"{w} retina_added_abs")
        elif name == "fig2_c_family_mean.csv":
            same_number(r["n_conditions"], node["count"], f"{w} n_conditions")
            same_number(r["mean_auroc_difference"], node["mean"], f"{w} mean_auroc_difference")
            same_number(r["ci95_low"], node["ci"][0], f"{w} ci95_low")
            same_number(r["ci95_high"], node["ci"][1], f"{w} ci95_high")
        else:
            value = {"fig2_b_macro_gain_table.csv": ("mean_paired_auroc_difference", "delta"),
                     "fig2_text_macro_auroc_by_input.csv": ("macro_auroc", "auroc"),
                     "fig2_c_condition_difference.csv": ("auroc_difference", "delta")}[name]
            if name == "fig2_c_condition_difference.csv":
                parent = at_key(want_file, want_key.rsplit("/contrasts/", 1)[0])
                expect(parent["endpoint"] == r["condition_code"], f"{w} names another condition")
            same_number(r[value[0]], node[value[1]], f"{w} {value[0]}")
            same_number(r["ci95_low"], node["ci95"][0], f"{w} ci95_low")
            same_number(r["ci95_high"], node["ci95"][1], f"{w} ci95_high")
        PROVENANCE_ROWS += 1

# Cells written in scientific notation
SCI = []
for name, rows in LOADED.items():
    for r in rows:
        for column, text in r.items():
            try:
                float(text)
            except (TypeError, ValueError):
                continue
            if "e" in text.lower():
                SCI.append((name, r.get("condition_code", ""), column, text))
plm_gain = A3["mhoccur_plm"]["contrasts"]["combined_minus_clinical"]["delta"]
a1c_low = A3["mh_a1c"]["contrasts"]["combined_minus_clinical"]["ci95"][0]
EXPECTED_SCI = [
    ("fig2_b_condition_auroc.csv", "mhoccur_plm", "retina_added", repr(plm_gain)),
    ("fig2_b_condition_auroc.csv", "mhoccur_plm", "retina_added_abs", repr(abs(plm_gain))),
    ("fig2_b_condition_auroc.csv", "mh_a1c", "retina_added_ci95_low", repr(a1c_low)),
    ("fig2_c_condition_difference.csv", "mhoccur_plm", "auroc_difference", repr(plm_gain)),
    ("fig2_c_condition_difference.csv", "mh_a1c", "ci95_low", repr(a1c_low)),
]
expect(sorted(SCI) == sorted(EXPECTED_SCI), f"cells in scientific notation are {sorted(SCI)}, expected {sorted(EXPECTED_SCI)}")
expect("Five cells are written in scientific notation" in spec_text and len(SCI) == 5, "the spec does not say that five cells are written in scientific notation")
expect(repr(plm_gain) in spec_text and repr(a1c_low) in spec_text, "the spec does not give the two very small values in full")

# Panel b, sign of the retina gain
def at_three_decimals(value):
    return Decimal(repr(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)


NEGATIVE_SIGN = [r["condition"] for r in b if float(r["retina_added"]) < 0]
LOWER_3DP = [r["condition"] for r in b if at_three_decimals(float(r["retina_added"])) < 0]
LOCKED_OPEN = sorted(printed_label(code) for code, record in LOCKED.items() if record["open_marker"] is True)
expect(all(isinstance(record["open_marker"], bool) for record in LOCKED.values()), "locked open_marker is not a true or false flag in every row")
expect(len(NEGATIVE_SIGN) == 9, f"{len(NEGATIVE_SIGN)} retina gains have a negative sign, the spec says nine")
expect(len(LOWER_3DP) == 8, f"{len(LOWER_3DP)} retina gains are below zero at three decimals, the spec says eight")
expect(sorted(LOWER_3DP) == LOCKED_OPEN, "conditions lower with the retina at three decimals differ from the locked open_marker flags")
expect(sorted(set(NEGATIVE_SIGN) - set(LOWER_3DP)) == ["Pulmonary problems"], "the negative gain that prints as zero is not Pulmonary problems alone")
found = re.search(r"eight conditions are lower with the retina at three decimals \(([^)]*)\)", spec_text)
expect(found is not None and sorted(found.group(1).split(", ")) == sorted(LOWER_3DP), "the eight conditions named in the spec differ from the CSV")

# Panel b, saved marker size rule
RULE = receipt["bubble_rule_pt"]
expect(RULE["g_ref"] == locked["draw"]["g_ref"], "g_ref of the size rule differs between the receipt and the locked file")
RULE_WORST = 0.0
AT_FLOOR = []
for r in b:
    saved = MARKER[r["condition_code"]]["diameter_pt"]
    unfloored = RULE["max_at_g_ref"] * math.sqrt(float(r["retina_added_abs"]) / RULE["g_ref"])
    RULE_WORST = max(RULE_WORST, abs(max(RULE["min"], unfloored) - saved))
    if unfloored < RULE["min"]:
        AT_FLOOR.append(r["condition"])
FLOOR_GAIN = RULE["g_ref"] * (RULE["min"] / RULE["max_at_g_ref"]) ** 2
expect(RULE_WORST <= 0.0005, f"the size rule misses a saved marker diameter by {RULE_WORST!r} pt")
expect(sorted(AT_FLOOR) == ["Arthritis", "Obesity", "Pulmonary problems", "Stroke"], f"markers at the minimum size are {AT_FLOOR}")
found = re.search(r"four smallest gains \(([^)]*)\)", spec_text)
expect(found is not None and sorted(found.group(1).split(", ")) == sorted(AT_FLOOR), "the four minimum-size conditions named in the spec differ from the rule")
for key in ("max_at_g_ref", "min", "g_ref"):
    expect(repr(RULE[key]) in spec_text, f"the spec does not give {key} of the size rule as {RULE[key]!r}")
expect(Decimal(repr(FLOOR_GAIN)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP) == Decimal("0.0039"), f"the floor of the size rule starts at a gain of {FLOOR_GAIN!r}, the spec says about 0.0039")

# Report of the assertions
print("=" * 100)
print("Figure_2 source data against the aggregates")
print("=" * 100)
for label, rows in (("fig2_b_condition_auroc.csv", b), ("fig2_b_macro_gain_table.csv", t), ("fig2_text_macro_auroc_by_input.csv", m), ("fig2_c_condition_difference.csv", c), ("fig2_c_family_mean.csv", f)):
    print(f"  {label:<36} {len(rows):>3} rows")
print(f"  cells compared with a source value   {CHECKED['cells']}")
print(f"  failures so far                      {len(FAILURES)}")
for message in FAILURES:
    print("  FAIL  " + message)

# Manuscript numbers next to CSV values
manuscript = (AGG / "manuscript_text_with_old_numbering.md").read_text(encoding="utf-8").splitlines()


def find_lines(snippet):
    """Every manuscript line that holds the snippet, as 1-based line numbers."""
    return [number for number, line in enumerate(manuscript, start=1) if snippet in line]


def line_text(numbers):
    return "manuscript line " + ", ".join(str(n) for n in numbers)


def rounds_to(value, printed):
    digits = len(printed.split(".")[1]) if "." in printed else 0
    quantum = Decimal(1).scaleb(-digits)
    rounded = Decimal(repr(value)).quantize(quantum, rounding=ROUND_HALF_UP)
    target = Decimal(printed.replace("+", "").replace("−", "-"))
    return rounded == target, rounded


def cell(rows, column, **where):
    hits = [r for r in rows if all(r[k] == v for k, v in where.items())]
    if len(hits) != 1:
        raise SystemExit(f"lookup {where} matched {len(hits)} rows")
    return float(hits[0][column])


B, T, M = "fig2_b_condition_auroc.csv", "fig2_b_macro_gain_table.csv", "fig2_text_macro_auroc_by_input.csv"
C_MEAN = "fig2_c_family_mean.csv"

QUOTES = [
    ("macro AUROC of 0.7026 (95% CI 0.6931 to 0.7118)", [
        ("0.7026", f"{M} Combined macro_auroc", cell(m, "macro_auroc", arm="both")),
        ("0.6931", f"{M} Combined ci95_low", cell(m, "ci95_low", arm="both")),
        ("0.7118", f"{M} Combined ci95_high", cell(m, "ci95_high", arm="both")),
    ]),
    ("0.6327 using retinal input", [("0.6327", f"{M} Retinal only macro_auroc", cell(m, "macro_auroc", arm="retinal"))]),
    ("0.6868 using blood and clinical inputs", [("0.6868", f"{M} Clinical only macro_auroc", cell(m, "macro_auroc", arm="clinical"))]),
    ("increased macro AUROC by 0.0158 (paired 95% CI 0.0102 to 0.0214)", [
        ("0.0158", f"{T} Retina added mean_paired_auroc_difference", cell(t, "mean_paired_auroc_difference", modality_added="Retina added")),
        ("0.0102", f"{T} Retina added ci95_low", cell(t, "ci95_low", modality_added="Retina added")),
        ("0.0214", f"{T} Retina added ci95_high", cell(t, "ci95_high", modality_added="Retina added")),
    ]),
    ("increased it by 0.0699 (0.0620 to 0.0771)", [
        ("0.0699", f"{T} Clinical added mean_paired_auroc_difference", cell(t, "mean_paired_auroc_difference", modality_added="Clinical added")),
        ("0.0620", f"{T} Clinical added ci95_low", cell(t, "ci95_low", modality_added="Clinical added")),
        ("0.0771", f"{T} Clinical added ci95_high", cell(t, "ci95_high", modality_added="Clinical added")),
    ]),
    ("0.145 for glaucoma", [("0.145", f"{B} Glaucoma retina_added", cell(b, "retina_added", condition="Glaucoma"))]),
    ("0.083 for cataracts", [("0.083", f"{B} Cataracts retina_added", cell(b, "retina_added", condition="Cataracts"))]),
    ("0.038 for hearing impairment", [("0.038", f"{B} Hearing impairment retina_added", cell(b, "retina_added", condition="Hearing impairment"))]),
    ("0.062 for digestive problems", [("0.062", f"{B} Digestive problems retina_added", cell(b, "retina_added", condition="Digestive problems"))]),
    ("an increase of 0.011 after adding retinal input (95% CI 0.004 to 0.018)", [
        ("0.011", f"{B} Type 2 diabetes retina_added", cell(b, "retina_added", condition="Type 2 diabetes")),
        ("0.004", f"{B} Type 2 diabetes retina_added_ci95_low", cell(b, "retina_added_ci95_low", condition="Type 2 diabetes")),
        ("0.018", f"{B} Type 2 diabetes retina_added_ci95_high", cell(b, "retina_added_ci95_high", condition="Type 2 diabetes")),
    ]),
    ("difference -0.024, 95% CI -0.045 to -0.005", [
        ("-0.024", f"{B} Heart attack retina_added", cell(b, "retina_added", condition="Heart attack")),
        ("-0.045", f"{B} Heart attack retina_added_ci95_low", cell(b, "retina_added_ci95_low", condition="Heart attack")),
        ("-0.005", f"{B} Heart attack retina_added_ci95_high", cell(b, "retina_added_ci95_high", condition="Heart attack")),
    ]),
    ("0.676 for type 2 diabetes", [("0.676", f"{B} Type 2 diabetes retinal_only_auroc", cell(b, "retinal_only_auroc", condition="Type 2 diabetes"))]),
    ("0.690 for osteoporosis", [("0.690", f"{B} Osteoporosis retinal_only_auroc", cell(b, "retinal_only_auroc", condition="Osteoporosis"))]),
    ("0.746 for hearing impairment", [("0.746", f"{B} Hearing impairment retinal_only_auroc", cell(b, "retinal_only_auroc", condition="Hearing impairment"))]),
    ("BRAN detected 26 conditions with a macro AUROC of 0.703, exceeding", [("0.703", f"{M} Combined macro_auroc", cell(m, "macro_auroc", arm="both"))]),
    ("26 self-reported conditions in 1,928 AI-READI development participants (five-fold cross-validation). Each point", [
        ("26", f"{B} number of rows", float(len(b))),
        ("26", f"{T} n_conditions", cell(t, "n_conditions", modality_added="Retina added")),
    ]),
]

print()
print("=" * 100)
print("Numbers quoted in the manuscript text and legend, next to the CSV values")
print("=" * 100)
mismatches = 0
for snippet, numbers in QUOTES:
    lines = find_lines(snippet)
    if not lines:
        mismatches += 1
        print(f'\nNOT FOUND IN TEXT  "{snippet}"')
    else:
        print(f'\n{line_text(lines)}  "{snippet}"')
    for printed, where, value in numbers:
        ok, rounded = rounds_to(value, printed)
        mismatches += 0 if ok else 1
        print(f"    quoted {printed:>7}   CSV {value!r:<24} rounds to {str(rounded):>7}   {'agrees' if ok else 'DIFFERS'}   {where}")

print()
print("-" * 100)
print("Old figure, table under panel b (read from current/old_Figure_2.png)")
print("-" * 100)
OLD_TABLE = [
    ("Retina added", "+0.016", "0.010", "0.021"),
    ("Clinical added", "+0.070", "0.062", "0.077"),
]
for row_label, est, low, high in OLD_TABLE:
    for printed, column in ((est, "mean_paired_auroc_difference"), (low, "ci95_low"), (high, "ci95_high")):
        value = cell(t, column, modality_added=row_label)
        ok, rounded = rounds_to(value, printed)
        mismatches += 0 if ok else 1
        print(f"    {row_label:<15} printed {printed:>7}   CSV {value!r:<24} rounds to {str(rounded):>7}   {'agrees' if ok else 'DIFFERS'}   {T} {column}")

print()
print("-" * 100)
print("Legend and Methods statements that are counts or settings, next to the aggregates")
print("-" * 100)
params = a3["parameters"]
facts = [
    ("26 self-reported conditions", f"A3 parameters.endpoint_count = {params['endpoint_count']}, rows in {B} = {len(b)}", params["endpoint_count"] == 26 == len(b)),
    ("five-fold cross-validation", f"A3 parameters.folds = {params['folds']}", params["folds"] == 5),
    ("1,000 bootstrap draws of participants within folds", f"A3 parameters.bootstrap_draws = {params['bootstrap_draws']}, bootstrap = {params['bootstrap']}", params["bootstrap_draws"] == 1000),
    ("1,928 AI-READI development participants", "not a CSV value. core_claims foundation_comparisons.population = "
     + repr(core["foundation_comparisons"]["population"])
     + f", native_detection.population_replay.populations_equal = {core['native_detection']['population_replay']['populations_equal']}"
     + f", A3 matched_population_coverage.status = {a3['matched_population_coverage']['status']}"
     + f". The locked file gives no count for the condition map (legend says n withheld by the source = {'*n* withheld by the source' in locked['legend'].split('**b**')[1].split('**c**')[0]})"
     + f". Its draw.n_paired = {locked['draw']['n_paired']} is the floored count of the older retrieval panel (panel a title mentions 1,920 = {'1,920' in locked['panels']['a']['title']})",
     core["foundation_comparisons"]["population"].startswith("1928 ") and core["native_detection"]["population_replay"]["populations_equal"] is True
     and "*n* withheld by the source" in locked["legend"].split("**b**")[1].split("**c**")[0] and "1,920" in locked["panels"]["a"]["title"]),
]
for quoted, found, ok in facts:
    lines = find_lines(quoted)
    mismatches += 0 if (ok and lines) else 1
    print(f'    {line_text(lines) if lines else "NOT FOUND IN TEXT"}  "{quoted}"')
    print(f"        {found}   {'agrees' if ok else 'DIFFERS'}")

print()
print("-" * 100)
print("Family membership. Methods sentence, then the CSV")
print("-" * 100)
methods_snippet = "The families were eye conditions"
lines = find_lines(methods_snippet)
if not lines:
    mismatches += 1
    print("    NOT FOUND IN TEXT  families sentence")
else:
    sentence = manuscript[lines[0] - 1]
    start = sentence.index(methods_snippet)
    print(f"    {line_text(lines)}  {sentence[start:start + 420]}")
for fam in FAMILY_SEQUENCE:
    members = sorted(r["condition"] for r in b if r["family"] == fam)
    count = int(cell(f, "n_conditions", contrast="combined_minus_clinical", family=fam))
    print(f"    CSV {fam} ({count})  " + ", ".join(members))
    expect(len(members) == count, f"family {fam} has {len(members)} members but n_conditions {count}")

print()
print("-" * 100)
print("Family means drawn in panel c (no number is quoted for them in the text)")
print("-" * 100)
for r in f:
    print(f"    {r['modality_added']:<15} {r['family']:<29} n={r['n_conditions']:<3} mean {float(r['mean_auroc_difference']):+.4f}  95% interval {float(r['ci95_low']):+.4f} to {float(r['ci95_high']):+.4f}")

print()
print("-" * 100)
print("Spec statements checked against the files")
print("-" * 100)
for name in LOADED:
    print(f"    {name:<36} {len(HEADER[name]):>2} columns, same names and order in the file, in this script and in the spec table   {'agrees' if HEADER[name] == EXPECTED_COLUMNS[name] == SPEC_TABLE.get(name, (0, []))[1] else 'DIFFERS'}")
print(f"    provenance columns followed into the aggregates   {PROVENANCE_ROWS} rows, every number equals the value at its source_key")
print(f"        {A3_NAME} sha256 {FILE_SHA[A3_NAME][:16]}..., the file the plot receipt pins   {'agrees' if PINNED.get('aggregate_table.json') == FILE_SHA[A3_NAME] else 'DIFFERS'}")
print(f"        {RECEIPT_NAME} sha256 {FILE_SHA[RECEIPT_NAME][:16]}...")
print(f"    cells written in scientific notation   {len(SCI)}")
for name, code, column, text in SCI:
    print(f"        {name:<32} {code:<12} {column:<22} {text}")
print(f"    retina gains with a negative sign      {len(NEGATIVE_SIGN)}  " + ", ".join(NEGATIVE_SIGN))
print(f"    lower with the retina at 3 decimals    {len(LOWER_3DP)}  " + ", ".join(LOWER_3DP))
print(f"    locked open_marker True                {len(LOCKED_OPEN)}  " + ", ".join(LOCKED_OPEN) + f"   {'agrees' if sorted(LOWER_3DP) == LOCKED_OPEN else 'DIFFERS'}")
print(f"    Pulmonary problems retina_added        {plm_gain!r}  is {'zero' if at_three_decimals(plm_gain) == 0 else 'NOT zero'} at three decimals")
print(f"    size rule of panel b (receipt bubble_rule_pt)  max_at_g_ref {RULE['max_at_g_ref']!r} pt, min {RULE['min']!r} pt, g_ref {RULE['g_ref']!r}")
print(f"        diameter = max(min, max_at_g_ref * sqrt(retina_added_abs / g_ref)) reproduces the 26 saved diameter_pt values, largest miss {RULE_WORST!r} pt")
print(f"        the floor applies below a gain of {FLOOR_GAIN!r}, markers at the floor  " + ", ".join(AT_FLOOR))

print()
print("-" * 100)
print("Old figure, numbers printed on the schematic of panel a (read from current/old_Figure_2.png)")
print("-" * 100)
OLD_CANVAS_CONDITIONS = {"Eye": 4, "Cardiometabolic and vascular": 12, "Other": 10}
OLD_CANVAS_CLINICAL_SOURCES = 5
for fam, printed in OLD_CANVAS_CONDITIONS.items():
    counts = {int(cell(f, "n_conditions", contrast=con, family=fam)) for con in ("combined_minus_clinical", "combined_minus_retinal")}
    points = sum(1 for r in b if r["family"] == fam)
    ok = counts == {printed} and points == printed
    mismatches += 0 if ok else 1
    print(f"    {fam:<29} printed {printed:>2} conditions   n_conditions in fig2_c_family_mean.csv {sorted(counts)}   rows in {B} {points}   {'agrees' if ok else 'DIFFERS'}")
sources_snippet = "the clinical-only sources ("
lines = find_lines(sources_snippet)
if not lines:
    mismatches += 1
    print("    NOT FOUND IN TEXT  Methods sentence that names the clinical-only sources")
else:
    sentence = manuscript[lines[0] - 1]
    inside = sentence[sentence.index(sources_snippet) + len(sources_snippet):].split(")")[0]
    named = [part.strip() for part in inside.replace(" and ", ", ").split(",") if part.strip()]
    ok = len(named) == OLD_CANVAS_CLINICAL_SOURCES
    mismatches += 0 if ok else 1
    print(f"    Clinical only                 printed {OLD_CANVAS_CLINICAL_SOURCES} sources   {line_text(lines)} names {len(named)}  " + ", ".join(named) + f"   {'agrees' if ok else 'DIFFERS'}")
    in_spec = all(source in spec_text for source in named)
    mismatches += 0 if in_spec else 1
    print(f"        every one of these source names is written in the spec   {'agrees' if in_spec else 'DIFFERS'}")

print()
print("-" * 100)
print("Old figure, x axes of panel c (measured on current/old_Figure_2.png, each plot has its own axis)")
print("-" * 100)
OLD_AXIS_LOW, OLD_AXIS_HIGH = -0.055, 0.28
OLD_TICKS = [-0.05, 0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
drawn = [float(r["auroc_difference"]) for r in c] + [float(r[k]) for r in f for k in ("mean_auroc_difference", "ci95_low", "ci95_high")]
inside_axis = OLD_AXIS_LOW < min(drawn) and max(drawn) < OLD_AXIS_HIGH
mismatches += 0 if inside_axis else 1
print(f"    axis about {OLD_AXIS_LOW} to {OLD_AXIS_HIGH} on both plots, ticks " + ", ".join(f"{tick:g}" for tick in OLD_TICKS))
print(f"    smallest drawn value {min(drawn)!r}, largest {max(drawn)!r}   {'inside the axis' if inside_axis else 'OUTSIDE THE AXIS'}")

print()
print("-" * 100)
print("Open point for the author. Locked note on labels that clinical inputs may define")
print("-" * 100)
LOCKED_NOTE = "Cardiometabolic and vascular without the six conditions whose labels clinical inputs may define, descriptive, -0.0070 [-0.0194, +0.0053]."
strip_notes = locked["panels"]["b strip"]["notes"]
note_ok = len(strip_notes) == 4 and strip_notes[3] == LOCKED_NOTE and "Without them the group difference was -0.0070 [-0.0194, +0.0053]" in locked["methods_notes"] and "may define" in locked["legend"]
mismatches += 0 if note_ok else 1
print(f"    locked note, fourth note of panel b strip   {strip_notes[3] if len(strip_notes) == 4 else 'NOT FOUND'}")
print(f"        same value in the locked methods notes and the caveat in the locked legend   {'agrees' if note_ok else 'DIFFERS'}")
quoted_ok = LOCKED_NOTE in spec_text
mismatches += 0 if quoted_ok else 1
print(f"        the spec quotes the note word for word   {'agrees' if quoted_ok else 'DIFFERS'}")
all_twelve = {column: cell(f, column, contrast="combined_minus_clinical", family="Cardiometabolic and vascular") for column in ("mean_auroc_difference", "ci95_low", "ci95_high")}
print(f"    with all 12 conditions ({C_MEAN} Retina added)   {all_twelve['mean_auroc_difference']!r} [{all_twelve['ci95_low']!r}, {all_twelve['ci95_high']!r}]")
for printed, column in (("-0.0022", "mean_auroc_difference"), ("-0.0089", "ci95_low"), ("+0.0044", "ci95_high")):
    ok, rounded = rounds_to(all_twelve[column], printed)
    mismatches += 0 if ok else 1
    print(f"        spec {printed:>7}   CSV rounds to {str(rounded):>7}   {'agrees' if ok else 'DIFFERS'}   {column}")
may_define_lines = find_lines("may define")
legend_lines = find_lines("**Fig. 2 ")
legend_has_caveat = any("define" in manuscript[n - 1] for n in legend_lines)
print(f"    manuscript lines with the words may define   {may_define_lines if may_define_lines else 'none'}")
print(f"    Fig. 2 legend ({line_text(legend_lines)}) mentions label definitions   {legend_has_caveat}")
six_snippet = "Six conditions ("
lines = find_lines(six_snippet)
if not lines:
    mismatches += 1
    print("    NOT FOUND IN TEXT  Methods sentence that names six conditions")
else:
    sentence = manuscript[lines[0] - 1]
    inside = sentence[sentence.index(six_snippet) + len(six_snippet):].split(")")[0]
    named = [part.strip() for part in inside.replace(" and ", ", ").split(",") if part.strip()]
    by_lower = {r["condition"].lower(): r for r in b}
    matched = [by_lower[text.lower()]["condition"] for text in named if text.lower() in by_lower]
    families = sorted({by_lower[text.lower()]["family"] for text in named if text.lower() in by_lower})
    ok = len(named) == 6 and len(matched) == 6 and families == ["Cardiometabolic and vascular"]
    mismatches += 0 if ok else 1
    print(f"    {line_text(lines)} names {len(named)} conditions that may be defined from inputs  " + ", ".join(named))
    print(f"        all six are rows of the cardiometabolic and vascular family   {'agrees' if ok else 'DIFFERS'}")
    in_spec = all(text in spec_text for text in named) and f"manuscript line {lines[0]})" in spec_text
    mismatches += 0 if in_spec else 1
    print(f"        the spec names the same six and the same manuscript line   {'agrees' if in_spec else 'DIFFERS'}")
    for con, quoted_mean in (("combined_minus_clinical", "-0.0070"), ("combined_minus_retinal", "+0.0801")):
        family_rows = [r for r in c if r["contrast"] == con and r["family"] == "Cardiometabolic and vascular"]
        others = [r for r in family_rows if r["condition"] not in matched]
        mean_others = sum(float(r["auroc_difference"]) for r in others) / len(others)
        ok, rounded = rounds_to(mean_others, quoted_mean)
        mismatches += 0 if ok else 1
        if con == "combined_minus_clinical":
            print(f"    {TITLE[con]}, mean of the other {len(others)} condition rows   {mean_others!r} rounds to {rounded}   locked note {quoted_mean}   {'agrees' if ok else 'DIFFERS'}")
            ok, rounded = rounds_to(mean_others, "-0.00703")
            mismatches += 0 if (ok and "is -0.00703," in spec_text) else 1
            print(f"        the spec gives it as -0.00703   rounds to {rounded}   {'agrees' if (ok and 'is -0.00703,' in spec_text) else 'DIFFERS'}")
        else:
            print(f"    {TITLE[con]}, mean of the other {len(others)} condition rows   {mean_others!r} rounds to {rounded}   spec {quoted_mean}   {'agrees' if ok else 'DIFFERS'}")
            print("        computed here from the CSV rows. It is not a saved aggregate and has no interval.")
        print("        rows used  " + ", ".join(sorted(r["condition"] for r in others)))
    top = sorted((r for r in c if r["contrast"] == "combined_minus_retinal"), key=lambda r: float(r["auroc_difference"]), reverse=True)[:3]
    for r, printed in zip(top, ("+0.235", "+0.198", "+0.192")):
        ok, rounded = rounds_to(float(r["auroc_difference"]), printed)
        ok = ok and r["condition"] in matched
        mismatches += 0 if ok else 1
        print(f"    Clinical added, largest gains   {r['condition']:<16} spec {printed}   CSV {float(r['auroc_difference'])!r} rounds to {rounded}, on the list of six   {'agrees' if ok else 'DIFFERS'}")
    clinical_twelve = cell(f, "mean_auroc_difference", contrast="combined_minus_retinal", family="Cardiometabolic and vascular")
    ok, rounded = rounds_to(clinical_twelve, "+0.116")
    mismatches += 0 if ok else 1
    print(f"    Clinical added, family mean with all 12   spec +0.116   CSV {clinical_twelve!r} rounds to {rounded}   {'agrees' if ok else 'DIFFERS'}")
print("    The locked interval -0.0194 to +0.0053 cannot be rebuilt from the aggregates. No CSV row holds this note.")

print()
print("-" * 100)
print("Open point for the author. The combined macro AUROC is quoted as 0.7026 and as 0.7025")
print("-" * 100)
combined_now = cell(m, "macro_auroc", arm="both")
new_lines = find_lines("macro AUROC of 0.7026")
print(f"    {line_text(new_lines)}  \"macro AUROC of 0.7026\"   {M} Combined {combined_now!r}   {'agrees' if rounds_to(combined_now, '0.7026')[0] else 'DIFFERS'}")
old_quote = "0.7025 before additional removal"
old_lines = find_lines(old_quote)
missing_file = SRC / "missing_fields_auroc.csv"
if not old_lines:
    mismatches += 1
    print(f'    "{old_quote}" is no longer in the manuscript text. Remove this open point from the spec.')
elif not missing_file.exists():
    mismatches += 1
    print(f'    {line_text(old_lines)}  "{old_quote}"   source_data/missing_fields_auroc.csv not found. Update this open point in the spec.')
else:
    with open(missing_file, encoding="utf-8", newline="") as handle:
        zero_rows = [r for r in csv.DictReader(handle) if r["method"] == "BRAN" and r["fields_removed_pct"] == "0"]
    mismatches += 0 if len(zero_rows) == 1 else 1
    for r in zero_rows:
        value = float(r["macro_auroc"])
        print(f'    {line_text(old_lines)}  "{old_quote}"   missing_fields_auroc.csv BRAN at 0% {value!r} [{float(r["ci95_low"])!r}, {float(r["ci95_high"])!r}]   {"agrees" if rounds_to(value, "0.7025")[0] else "DIFFERS"}')
        print(f"        that value differs from the current combined macro AUROC by {value - combined_now!r}")
        stated = (
            rounds_to(float(r["ci95_low"]), "0.6929")[0] and rounds_to(float(r["ci95_high"]), "0.7120")[0]
            and r["macro_auroc"] in spec_text and repr(combined_now) in spec_text
            and f"Line {new_lines[0]} (Fig. 2b)" in spec_text and f"Line {old_lines[0]} (missing-field paragraph)" in spec_text
        )
        mismatches += 0 if stated else 1
        print(f"        the spec gives both values in full, the interval 0.6929 to 0.7120 and the two manuscript lines   {'agrees' if stated else 'DIFFERS'}")
print(f"    core_claims native_detection.resolution   {core['native_detection']['resolution']}")
print("    The fig2 CSVs hold the current value. The author decides what line 85 and the missing-field row should say.")

print()
print("-" * 100)
print("Known difference between sources, for the record")
print("-" * 100)
f1 = core["native_detection"]["authoritative_point"]
a3_both = a3["macro"]["arms"]["both"]
print(f"    Combined macro AUROC {a3_both['auroc']!r} has two saved intervals from different bootstrap seeds.")
print(f"        A3 aggregate (seed {core['native_detection']['a3_seed']})     {a3_both['ci95'][0]!r} to {a3_both['ci95'][1]!r}   quoted in the Results next to Fig. 2b and kept in the CSV")
print(f"        core_claims authoritative_point (seed {core['native_detection']['f1_seed']})  {f1['ci95'][0]!r} to {f1['ci95'][1]!r}   the interval carried by source_data/fig3a_macro_auroc.csv for BRAN built-in")
expect(f1["auroc"] == a3_both["auroc"], "combined macro point estimate differs between A3 and core_claims")
f1_arms = core["foundation_comparisons"]["macro_arms"]
for arm, key in (("clinical", "bran_native_clinical_head"), ("retinal", "bran_native_retinal_head")):
    here, there = a3["macro"]["arms"][arm], f1_arms[key]
    expect(here["auroc"] == there["auroc"], f"{arm} macro point estimate differs between A3 and core_claims")
    print(f"    {PRINTED_ARM[arm]} macro AUROC {here['auroc']!r}   A3 interval {here['ci95'][0]!r} to {here['ci95'][1]!r} (kept)   core_claims {key} interval {there['ci95'][0]!r} to {there['ci95'][1]!r}")

print()
print("=" * 100)
if FAILURES or mismatches:
    for message in FAILURES:
        print("FAIL  " + message)
    print(f"RESULT  {len(FAILURES)} assertion failures, {mismatches} quoted numbers or statements that do not agree")
    sys.exit(1)
print(f"RESULT  all {CHECKED['cells']} CSV cells equal their source values, and every quoted number agrees after rounding")
