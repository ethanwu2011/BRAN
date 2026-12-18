#!/usr/bin/env python3
"""Check the source data of Extended Data Figure 4 panels b to d against the saved aggregates.

This script does not import or reuse extract_external.py. It reads the expected values again from records in
../aggregates that the extract script does not use for these numbers
    A  the draw block of Figure5_locked_external_source_data.json
    B  the plotted block of Figure5_current_source_binding_and_values.json
    C  the external block of core_claims.json
A, B and C must agree with each other, and every number in the three CSV files must equal them exactly.
The source pointer written in each CSV row is then followed back into the aggregates as a fourth route,
and the source_sha256 of each row must equal the SHA-256 of the file named in its source_file.
The numbers quoted in the manuscript text and legend are printed beside the CSV values for a reader.
Then the statements of ../spec/SPEC_external.md that rest on a record (size, interval kinds, panel a wording,
legend wording) are checked against the aggregates.
Last, the manuscript wording that the aggregates do not support is listed as open or applied. An open point
does not fail the check, because no plotted value depends on it.

Run with python extract/check_external.py
"""
import csv
import hashlib
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "aggregates"
DATA = ROOT / "source_data"

LOCKED_FILE = "Figure5_locked_external_source_data.json"
TWIN_FILE = "missing_and_external_fig5_source_data.json"
BINDING_FILE = "Figure5_current_source_binding_and_values.json"
CORE_FILE = "core_claims.json"
TEXT_FILE = "manuscript_text_with_old_numbering.md"
SPEC_FILE = "SPEC_external.md"

CSV_B = "external_b_knhanes_macro_auroc.csv"
CSV_C = "external_c_inspire_mortality_auroc.csv"
CSV_D = "external_d_hirid_hemoglobin_mae.csv"

locked = json.loads((AGG / LOCKED_FILE).read_text(encoding="utf-8"))
binding = json.loads((AGG / BINDING_FILE).read_text(encoding="utf-8"))
core = json.loads((AGG / CORE_FILE).read_text(encoding="utf-8"))
manuscript = (AGG / TEXT_FILE).read_text(encoding="utf-8")
spec = (ROOT / "spec" / SPEC_FILE).read_text(encoding="utf-8")

draw = locked["draw"]
plotted = binding["plotted"]
external = core["external"]

checked = {"numbers": 0, "labels": 0}


# The two copies of the Fig. 5 Source Data are one file, and it is the file the old figure was bound to.
def sha256(name):
    return hashlib.sha256((AGG / name).read_bytes()).hexdigest()


assert sha256(LOCKED_FILE) == sha256(TWIN_FILE), "the two Source Data copies differ"
assert sha256(LOCKED_FILE) == binding["source_data"]["sha256"], "Source Data is not the file the old figure pinned"


# Expected values, read three ways.
def agree(what, *triples):
    """Every record must give the same three floats."""
    first = [float(v) for v in triples[0]]
    assert len(first) == 3, what
    for other in triples[1:]:
        assert [float(v) for v in other] == first, f"records disagree for {what}, {triples}"
    return first


def core_row(table, **where):
    hits = [r for r in external[table] if all(r[k] == v for k, v in where.items())]
    assert len(hits) == 1, (table, where, len(hits))
    return hits[0]


def triple(row, value="estimate"):
    return [row[value], row["ci95_low"], row["ci95_high"]]


# Panel b, KNHANES 2024. The plotted value is the three-pattern primary mean.
mean3 = [c[0] for c in draw["e"]["cols"]].index("mean3")
primary = {arm: values for arm, values, _decision in draw["e"]["primary"]}
knhanes = {}
for arm in ("bran_state_logistic", "raw_gbm_masktrained", "raw_logistic_masktrained"):
    knhanes["auroc", arm] = agree(
        f"KNHANES AUROC {arm}",
        draw["e"]["values"][arm][mean3],
        plotted["b_auroc_mean3"][arm],
        triple(core_row("knhanes_2024", block="survey-weighted macro AUROC", arm_or_comparator=arm, pattern="mean3")),
    )
for arm in ("raw_gbm_masktrained", "raw_logistic_masktrained"):
    knhanes["paired_difference", arm] = agree(
        f"KNHANES contrast {arm}",
        primary[arm],
        plotted["b_paired"][arm][:3],
        triple(core_row("knhanes_2024", block="BRAN minus comparator, three-pattern mean", arm_or_comparator=arm,
                        pattern="mean3")),
    )
margin = draw["e"]["margin"]
assert margin == core_row("knhanes_2024", block="BRAN minus comparator, three-pattern mean",
                          arm_or_comparator="raw_gbm_masktrained", pattern="mean3")["margin"]
assert core_row("knhanes_2024", block="BRAN minus comparator, three-pattern mean",
                arm_or_comparator="raw_logistic_masktrained", pattern="mean3")["margin"] is None

# Panel c, INSPIRE.
inspire_draw = {label: values for label, _color, values in draw["f"]["arms"]}
inspire_draw.update({label: values for label, values in draw["f"]["con"]})
inspire = {}
for label in ("BRAN + context", "Blood tests + context", "Context"):
    inspire["auroc", label] = agree(
        f"INSPIRE AUROC {label}",
        inspire_draw[label],
        plotted["c_auroc"][label],
        triple(core_row("inspire", quantity="AUROC", row=label)),
    )
for label in ("vs blood tests + context", "vs context"):
    inspire["paired_difference", label] = agree(
        f"INSPIRE contrast {label}",
        inspire_draw[label],
        plotted["c_paired_two_comparison_adjusted"][label],
        triple(core_row("inspire", quantity="BRAN + context minus comparator", row=label)),
    )

# Panel d, HiRID. The paired difference of the local fit exists in record B only.
hirid = {}
for group, members in draw["g"]["groups"]:
    for label, _color, values in members:
        hirid["mae", group, label] = agree(
            f"HiRID MAE {group} {label}",
            values,
            plotted["d_mae"][f"{group} | {label}"],
            triple(core_row("hirid", block=group, row=label), value="mae_g_dl"),
        )
assert len(hirid) == 6
hirid["paired_difference", "Local fit", "vs raw inputs + ridge"] = agree(
    "HiRID contrast", plotted["d_paired_state_ridge_minus_raw_ridge"])
bias = draw["g"]["bias"]
assert bias == plotted["d_direct_bias_printed"] == core_row("hirid", block="Direct use", row="BRAN")[
    "signed_bias_g_dl_printed"]
assert all(r["signed_bias_g_dl_printed"] is None for r in external["hirid"] if r["row"] != "BRAN")


# What each CSV must contain, row by row and in this order.
# Each entry is subplot, row_order, label, is_bran, expected numbers. Panel d also has the group.
EXPECTED_B = [
    ("auroc", 1, "BRAN", True, knhanes["auroc", "bran_state_logistic"]),
    ("auroc", 2, "Gradient boosting", False, knhanes["auroc", "raw_gbm_masktrained"]),
    ("auroc", 3, "Raw logistic", False, knhanes["auroc", "raw_logistic_masktrained"]),
    ("paired_difference", 1, "vs gradient boosting", True, knhanes["paired_difference", "raw_gbm_masktrained"]),
    ("paired_difference", 2, "vs raw logistic", True, knhanes["paired_difference", "raw_logistic_masktrained"]),
]
EXPECTED_C = [
    ("auroc", 1, "BRAN + context", True, inspire["auroc", "BRAN + context"]),
    ("auroc", 2, "Blood tests + context", False, inspire["auroc", "Blood tests + context"]),
    ("auroc", 3, "Context", False, inspire["auroc", "Context"]),
    ("paired_difference", 1, "vs blood tests + context", True, inspire["paired_difference", "vs blood tests + context"]),
    ("paired_difference", 2, "vs context", True, inspire["paired_difference", "vs context"]),
]
EXPECTED_D = [
    ("mae", 1, "BRAN", True, hirid["mae", "Direct use", "BRAN"], "Direct use"),
    ("mae", 2, "AI-READI median", False, hirid["mae", "Direct use", "AI-READI median"], "Direct use"),
    ("mae", 3, "BRAN + ridge", True, hirid["mae", "Local fit", "BRAN + ridge"], "Local fit"),
    ("mae", 4, "BRAN + offset", True, hirid["mae", "Local fit", "BRAN + offset"], "Local fit"),
    ("mae", 5, "Raw inputs + ridge", False, hirid["mae", "Local fit", "Raw inputs + ridge"], "Local fit"),
    ("mae", 6, "Local median", False, hirid["mae", "Local fit", "Local median"], "Local fit"),
    ("paired_difference", 1, "vs raw inputs + ridge", True,
     hirid["paired_difference", "Local fit", "vs raw inputs + ridge"], "Local fit"),
]
AXIS = {
    (CSV_B, "auroc"): "Macro AUROC",
    (CSV_B, "paired_difference"): "AUROC difference",
    (CSV_C, "auroc"): "AUROC",
    (CSV_C, "paired_difference"): "AUROC difference",
    (CSV_D, "mae"): "Mean absolute error (g/dL)",
    (CSV_D, "paired_difference"): "MAE difference (g/dL)",
}
DIFFERENCE = {
    CSV_B: "BRAN minus comparator",
    CSV_C: "BRAN + context minus comparator",
    CSV_D: "BRAN + ridge minus comparator",
}
HEADER = {
    CSV_B: ("b", "KNHANES 2024", "KNHANES 2024, 7 self-reported diagnoses"),
    CSV_C: ("c", "INSPIRE", "INSPIRE, mortality after surgery"),
    CSV_D: ("d", "HiRID", "HiRID, hemoglobin error"),
}
COLUMNS = {
    CSV_B: ["panel", "cohort", "panel_title", "subplot", "row_order", "label", "is_bran", "estimate", "ci95_low",
            "ci95_high", "axis_label", "difference_definition", "interval_vs_zero", "noninferiority_margin",
            "interval_type", "source_file", "source_key", "source_sha256"],
    CSV_C: ["panel", "cohort", "panel_title", "subplot", "row_order", "label", "is_bran", "estimate", "ci95_low",
            "ci95_high", "axis_label", "difference_definition", "interval_vs_zero", "interval_type", "source_file",
            "source_key", "source_sha256"],
    CSV_D: ["panel", "cohort", "panel_title", "subplot", "group", "row_order", "label", "is_bran", "estimate",
            "ci95_low", "ci95_high", "axis_label", "difference_definition", "interval_vs_zero", "bias_g_dl",
            "interval_type", "source_file", "source_key", "source_sha256"],
}

# Interval descriptions are read from the Source Data rows, the only record that holds them for KNHANES.
panel_e = [dict(zip(locked["panels"]["e"]["columns"], r)) for r in locked["panels"]["e"]["rows"]]
panel_f = [dict(zip(locked["panels"]["f"]["columns"], r)) for r in locked["panels"]["f"]["rows"]]
knhanes_methods = {r["interval_method"] for r in panel_e if r["pattern"] == "mean3"}
assert knhanes_methods == {"PSU bootstrap percentile"}, knhanes_methods
INTERVAL_TYPE = {(CSV_B, "auroc"): "PSU bootstrap percentile", (CSV_B, "paired_difference"): "PSU bootstrap percentile"}
for r in panel_f:
    subplot = "auroc" if r["quantity"] == "AUROC" else "paired_difference"
    assert INTERVAL_TYPE.setdefault((CSV_C, subplot), r["interval_type"]) == r["interval_type"]
    assert r["interval_type"] == core_row("inspire", quantity=r["quantity"], row=r["row"])["interval_type"]
assert INTERVAL_TYPE[CSV_C, "paired_difference"] == "adjusted for two comparisons"

# The HiRID rows have no interval column. The panel note states one kind of interval for the whole panel and
# the methods note repeats it after listing every value of the panel, the paired difference included.
# The CSV label is the wording of the panel note without the level.
notes = locked["methods_notes"]
note_g = locked["panels"]["g"]["notes"][0]
methods_g = [p for p in notes.split("\n\n") if p.startswith("g, ")]
assert len(methods_g) == 1, len(methods_g)
methods_g = methods_g[0]
kind = re.match(r"(Fixed-fit) 95% (admission-bootstrap) intervals, 1,000 draws", note_g)
assert kind, note_g
assert "Intervals are fixed-fit 95% admission-bootstrap intervals, 1,000 draws" in methods_g
INTERVAL_TYPE[CSV_D, "mae"] = INTERVAL_TYPE[CSV_D, "paired_difference"] = (
    f"{kind.group(1).lower()} {kind.group(2).replace('-', ' ')}")
assert INTERVAL_TYPE[CSV_D, "mae"] == "fixed-fit admission bootstrap"


# Compare the CSV files cell by cell.
def same_number(cell, expected, what):
    """The CSV text must parse to the source float and must carry every one of its digits."""
    assert cell != "", f"missing number for {what}"
    assert "e" not in cell.lower(), f"exponent notation in {what}, {cell}"
    assert float(cell) == expected, f"{what} is {cell} in the CSV and {expected!r} in the aggregates"
    assert Decimal(cell) == Decimal(repr(expected)), f"{what} lost digits, {cell} against {expected!r}"
    checked["numbers"] += 1


def same_label(cell, expected, what):
    assert cell == expected, f"{what} is {cell!r} in the CSV and should be {expected!r}"
    checked["labels"] += 1


def versus_zero(low, high):
    return "above zero" if low > 0 else "below zero" if high < 0 else "includes zero"


def follow_pointer(row, name):
    """Resolve source_file and source_key of a CSV row inside the aggregates and return the three numbers.

    The file must have the SHA-256 recorded in source_sha256. A key into a panel table names the row by its
    list position and by the fields that select it, and both must lead to the same one row.
    """
    source_file, pointer = row["source_file"], row["source_key"]
    assert source_file in (TWIN_FILE, BINDING_FILE), source_file
    assert row["source_sha256"] == sha256(source_file), f"{name} {pointer} source_sha256 is not the SHA-256 of {source_file}"
    record = json.loads((AGG / source_file).read_text(encoding="utf-8"))
    if source_file == BINDING_FILE:
        node = record
        for part in pointer.split("."):
            node = node[part]
        return [float(v) for v in node[:3]]
    match = re.fullmatch(r"panels\.([a-g])\.rows\[(\d+)\] (.+)", pointer)
    assert match, pointer
    panel = record["panels"][match.group(1)]
    pieces = re.split(r"(?:^| )(" + "|".join(panel["columns"]) + r")=", match.group(3))
    assert pieces[0] == "", pointer
    where = dict(zip(pieces[1::2], pieces[2::2]))
    hits = [i for i, r in enumerate(dict(zip(panel["columns"], x)) for x in panel["rows"])
            if all(str(r[k]) == v for k, v in where.items())]
    assert hits == [int(match.group(2))], (name, pointer, hits)
    hit = dict(zip(panel["columns"], panel["rows"][hits[0]]))
    value = "mae_g_dl" if "mae_g_dl" in hit else "estimate"
    return [hit[value], hit["ci95_low"], hit["ci95_high"]]


def read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        assert reader.fieldnames == COLUMNS[name], f"{name} columns are {reader.fieldnames}"
    return rows


def check_file(name, expected):
    rows = read(name)
    assert len(rows) == len(expected), f"{name} has {len(rows)} rows and should have {len(expected)}"
    panel, cohort, title = HEADER[name]
    for row, want in zip(rows, expected):
        subplot, order, label, is_bran, numbers = want[:5]
        what = f"{name} {subplot} {label}"
        same_label(row["panel"], panel, what + " panel")
        same_label(row["cohort"], cohort, what + " cohort")
        same_label(row["panel_title"], title, what + " panel_title")
        same_label(row["subplot"], subplot, what + " subplot")
        same_label(row["row_order"], str(order), what + " row_order")
        same_label(row["label"], label, what + " label")
        same_label(row["is_bran"], str(is_bran), what + " is_bran")
        same_label(row["axis_label"], AXIS[name, subplot], what + " axis_label")
        for column, value in zip(("estimate", "ci95_low", "ci95_high"), numbers):
            same_number(row[column], value, f"{what} {column}")
        assert numbers[1] <= numbers[0] <= numbers[2], f"{what} estimate lies outside its interval"
        if subplot == "paired_difference":
            same_label(row["difference_definition"], DIFFERENCE[name], what + " difference_definition")
            same_label(row["interval_vs_zero"], versus_zero(numbers[1], numbers[2]), what + " interval_vs_zero")
        else:
            same_label(row["difference_definition"], "", what + " difference_definition")
            same_label(row["interval_vs_zero"], "", what + " interval_vs_zero")
        same_label(row["interval_type"], INTERVAL_TYPE[name, subplot], what + " interval_type")
        if name == CSV_B:
            if label == "vs gradient boosting":
                same_number(row["noninferiority_margin"], margin, what + " noninferiority_margin")
            else:
                same_label(row["noninferiority_margin"], "", what + " noninferiority_margin")
        if name == CSV_D:
            same_label(row["group"], want[5], what + " group")
            if (want[5], label) == ("Direct use", "BRAN"):
                same_number(row["bias_g_dl"], bias, what + " bias_g_dl")
            else:
                same_label(row["bias_g_dl"], "", what + " bias_g_dl")
        assert follow_pointer(row, name) == numbers, f"{what} source pointer leads to other numbers"

    # A pandas read with float_precision="round_trip", as the figure builds use, must hand a plotting script the same floats.
    frame = pd.read_csv(DATA / name, float_precision="round_trip")
    assert list(frame.columns) == COLUMNS[name]
    assert frame["is_bran"].dtype == bool, f"{name} is_bran did not read as True or False"
    for i, want in enumerate(expected):
        got = [float(frame.loc[i, c]) for c in ("estimate", "ci95_low", "ci95_high")]
        assert got == want[4], f"{name} row {i + 1} reads differently through pandas"
    return rows


csv_rows = {name: check_file(name, expected)
            for name, expected in ((CSV_B, EXPECTED_B), (CSV_C, EXPECTED_C), (CSV_D, EXPECTED_D))}

# Display labels are the text of the old figure, with line breaks removed and one word respelled.
old_text = {run["text"].replace("\n", " ").replace("haemoglobin", "hemoglobin") for run in binding["text_runs"]}
display_columns = ("panel_title", "label", "axis_label", "difference_definition")
for name, rows in csv_rows.items():
    for row in rows:
        for column in display_columns:
            assert row[column] == "" or row[column] in old_text, f"{name} {column} {row[column]!r} not on the old figure"
        assert row["cohort"] in old_text, row["cohort"]
    text = (DATA / name).read_text(encoding="utf-8").lower()
    for british in ("haemo", "colour", "grey", "analyse", "licence", "aemia", "centre", "metre", "favour", "labell"):
        assert british not in text, f"British spelling {british!r} in {name}"
header_groups = {"Direct use, all scoring admissions", "Local fit, evaluation split"}
assert header_groups <= old_text and {r["group"] for r in csv_rows[CSV_D]} == {h.split(",")[0] for h in header_groups}


# Row order. The draw lists of the old figure run from the bottom of each axis upward in c and d, and from
# the top downward in b, which is the order seen in current/old_ED_Figure_5.png.
def order(name, subplot, group=None):
    return [r["label"] for r in csv_rows[name] if r["subplot"] == subplot and group in (None, r.get("group"))]


arm_label = {"bran_state_logistic": "BRAN", "raw_gbm_masktrained": "Gradient boosting",
             "raw_logistic_masktrained": "Raw logistic"}
assert order(CSV_B, "auroc") == [arm_label[a] for a in draw["e"]["arms"]]
assert order(CSV_B, "paired_difference") == ["vs " + arm_label[a].lower() for a, _v, _d in draw["e"]["primary"]]
assert order(CSV_C, "auroc") == [a[0] for a in reversed(draw["f"]["arms"])]
assert order(CSV_C, "paired_difference") == [c[0] for c in reversed(draw["f"]["con"])]
assert [g for g, _m in draw["g"]["groups"]] == ["Direct use", "Local fit"]
for group, members in draw["g"]["groups"]:
    assert order(CSV_D, "mae", group) == [m[0] for m in reversed(members)]

# HiRID errors are saved to three decimals. The one full-precision replay in core_claims.json must round to them.
replay = external["hirid_interval_transport"]["report"]["overall"]["metrics"]["native"]


def rounded(x, places):
    return Decimal(repr(x)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


direct = hirid["mae", "Direct use", "BRAN"]
assert [rounded(replay["mae"]["estimate"], 3), rounded(replay["mae"]["ci95"][0], 3),
        rounded(replay["mae"]["ci95"][1], 3)] == [Decimal(repr(v)) for v in direct]
assert rounded(replay["bias"]["estimate"], 2) == Decimal(repr(bias))


def as_printed(x, digits):
    """A rounded value as the notes and legends print it, with a true minus sign."""
    return str(rounded(x, digits)).replace("-", "−")


def bracket(values, digits):
    return f"{as_printed(values[0], digits)} [{as_printed(values[1], digits)}, {as_printed(values[2], digits)}]"


# The HiRID paired difference has full precision in record B only. The Source Data methods note and the legend
# saved with the old figure hold the same contrast rounded to three decimals, and record B names the pinned
# local-fit aggregate of the Source Data as its origin.
contrast = hirid["paired_difference", "Local fit", "vs raw inputs + ridge"]
contrast_rounded = bracket(contrast, 3)
assert f"which tied raw inputs with ridge {bracket(hirid['mae', 'Local fit', 'Raw inputs + ridge'], 3)}, " \
       f"difference {contrast_rounded}." in methods_g
assert f"tied raw inputs with ridge, {contrast_rounded} g/dL" in binding["legend"]["body"]
assert binding["extra_aggregates"]["H6agg paired contrast"] == locked["sources"]["H6agg"]

# No CSV may carry a HiRID admission count. Every aggregate withholds it.
count_pattern = r"(?<![\d.])8,?960(?!\d)"
for name in csv_rows:
    assert not any("admission" in c or c.startswith("n_") or c == "n" for c in COLUMNS[name]), name
    assert not re.search(count_pattern, (DATA / name).read_text(encoding="utf-8")), f"admission count in {name}"

total_rows = sum(len(rows) for rows in csv_rows.values())
print("CSV against aggregates")
print(f"  {total_rows} rows in 3 files, {checked['numbers']} numbers and {checked['labels']} labels equal their source")
print("  records A, B and C agree for every plotted value, and every source pointer resolves to the same numbers")
print("  every row's source_sha256 is the SHA-256 of the file its source_file names")
print("  the HiRID paired difference has full precision in record B alone, and the Source Data notes and the")
print(f"    legend saved with the old figure hold it rounded, {contrast_rounded}")
print(f"  interval_type is in all 3 files, and all 7 HiRID rows read \"{INTERVAL_TYPE[CSV_D, 'mae']}\" as the panel note states")
print("  no CSV holds a HiRID admission count")
print("  HiRID errors are saved to 3 decimals and the bias to 2")
print(f"    core_claims.json holds an unrounded replay of direct-use BRAN, MAE {replay['mae']['estimate']!r} "
      f"[{replay['mae']['ci95'][0]!r}, {replay['mae']['ci95'][1]!r}]")
print(f"    and bias {replay['bias']['estimate']!r} [{replay['bias']['ci95'][0]!r}, {replay['bias']['ci95'][1]!r}], "
      "which round to the CSV values")


# Manuscript numbers beside the CSV values.
def cell(name, subplot, label, column="estimate"):
    hits = [r for r in csv_rows[name] if r["subplot"] == subplot and r["label"] == label]
    assert len(hits) == 1, (name, subplot, label)
    used.add((name, subplot, label, column))
    return hits[0][column]


def quoted_value(quote):
    return Decimal(quote.replace("−", "-").replace("+", "").replace(",", "").replace("%", ""))


def places(quote):
    return len(quote.split(".")[1].rstrip("%")) if "." in quote else 0


used = set()
differs = []
B, C, D = CSV_B, CSV_C, CSV_D
QUOTES = [
    ("Results, KNHANES", "macro AUROC was 0.731 (95% CI 0.720 to 0.741)", [
        ("0.731", B, "auroc", "BRAN", "estimate"),
        ("0.720", B, "auroc", "BRAN", "ci95_low"),
        ("0.741", B, "auroc", "BRAN", "ci95_high")]),
    ("Results, KNHANES", "exceeding mask-trained gradient boosting by 0.0094 (95% CI 0.0009 to 0.0177)", [
        ("0.0094", B, "paired_difference", "vs gradient boosting", "estimate"),
        ("0.0009", B, "paired_difference", "vs gradient boosting", "ci95_low"),
        ("0.0177", B, "paired_difference", "vs gradient boosting", "ci95_high")]),
    ("Results, KNHANES", "matching logistic regression (difference 0.000, 95% CI −0.005 to 0.006)", [
        ("0.000", B, "paired_difference", "vs raw logistic", "estimate"),
        ("−0.005", B, "paired_difference", "vs raw logistic", "ci95_low"),
        ("0.006", B, "paired_difference", "vs raw logistic", "ci95_high")]),
    ("Legend b", "noninferiority margin for BRAN minus gradient boosting was −0.010", [
        ("−0.010", B, "paired_difference", "vs gradient boosting", "noninferiority_margin")]),
    ("Methods, KNHANES", "with a margin of −0.010", [
        ("−0.010", B, "paired_difference", "vs gradient boosting", "noninferiority_margin")]),
    ("Abstract", "KNHANES survey cohort of 5,600 adults (macro AUROC 0.731)", [
        ("0.731", B, "auroc", "BRAN", "estimate")]),
    ("Summary paragraph", "KNHANES (macro AUROC 0.731)", [("0.731", B, "auroc", "BRAN", "estimate")]),
    ("Discussion", "macro AUROC of 0.731 across seven conditions", [("0.731", B, "auroc", "BRAN", "estimate")]),
    ("Results, INSPIRE", "an AUROC of 0.942 (95% CI 0.917 to 0.964)", [
        ("0.942", C, "auroc", "BRAN + context", "estimate"),
        ("0.917", C, "auroc", "BRAN + context", "ci95_low"),
        ("0.964", C, "auroc", "BRAN + context", "ci95_high")]),
    ("Results, INSPIRE",
     "This exceeded context alone, which achieved 0.869, by 0.073 (family-adjusted 95% CI 0.034 to 0.116)", [
        ("0.869", C, "auroc", "Context", "estimate"),
        ("0.073", C, "paired_difference", "vs context", "estimate"),
        ("0.034", C, "paired_difference", "vs context", "ci95_low"),
        ("0.116", C, "paired_difference", "vs context", "ci95_high")]),
    ("Results, INSPIRE", "achieving an AUROC of 0.930", [
        ("0.930", C, "auroc", "Blood tests + context", "estimate")]),
    ("Abstract and summary", "INSPIRE (AUROC 0.942)", [("0.942", C, "auroc", "BRAN + context", "estimate")]),
    ("Discussion", "predicted postoperative mortality with an AUROC of 0.942", [
        ("0.942", C, "auroc", "BRAN + context", "estimate")]),
    ("Results, HiRID", "an MAE of 2.619 g/dL and overestimated it by 2.31 g/dL", [
        ("2.619", D, "mae", "BRAN", "estimate"),
        ("2.31", D, "mae", "BRAN", "bias_g_dl")]),
    ("Results, HiRID", "(MAE 1.633 and 1.634 g/dL, difference −0.001, 95% CI −0.007 to 0.004)", [
        ("1.633", D, "mae", "BRAN + ridge", "estimate"),
        ("1.634", D, "mae", "Raw inputs + ridge", "estimate"),
        ("−0.001", D, "paired_difference", "vs raw inputs + ridge", "estimate"),
        ("−0.007", D, "paired_difference", "vs raw inputs + ridge", "ci95_low"),
        ("0.004", D, "paired_difference", "vs raw inputs + ridge", "ci95_high")]),
    ("Legend d", "had a bias of +2.31 g/dL", [("+2.31", D, "mae", "BRAN", "bias_g_dl")]),
]

print()
print("Manuscript numbers beside the CSV values (old numbering, Extended Data Fig. 5)")
print(f"  {'quoted':>8}  {'CSV value':>24}  {'CSV rounded':>11}  verdict  CSV cell")
for where, snippet, items in QUOTES:
    assert snippet in manuscript, f"quote not in the manuscript, {snippet!r}"
    line = manuscript[:manuscript.index(snippet)].count("\n") + 1
    print(f"  {where}, manuscript line {line}, \"{snippet}\"")
    for quote, name, subplot, label, column in items:
        assert quote in snippet, (quote, snippet)
        value = cell(name, subplot, label, column)
        shown = rounded(float(value), places(quote))
        verdict = "match" if shown == quoted_value(quote) else "DIFFERS"
        if verdict == "DIFFERS":
            differs.append((snippet, quote, value))
        print(f"  {quote:>8}  {value:>24}  {str(shown).replace('-', '−'):>11}  {verdict:7}  "
              f"{HEADER[name][0]} {subplot}, {label}, {column}")

print()
print("Plotted values that the manuscript does not quote")
for name, rows in csv_rows.items():
    for row in rows:
        if not any(k[:3] == (name, row["subplot"], row["label"]) and k[3] in ("estimate", "ci95_low", "ci95_high")
                   for k in used):
            print(f"  {HEADER[name][0]} {row['subplot']}, {row['label']}, {row['estimate']} "
                  f"[{row['ci95_low']}, {row['ci95_high']}]")
        elif not all((name, row["subplot"], row["label"], c) in used for c in ("ci95_low", "ci95_high")):
            print(f"  {HEADER[name][0]} {row['subplot']}, {row['label']}, interval only "
                  f"[{row['ci95_low']}, {row['ci95_high']}]")

# Legend and Methods numbers that are not plotted. They are not in the CSV files. Shown from the aggregates.
print()
print("Legend and Methods numbers that are not plotted (aggregate value, where one is saved)")


def legend(snippet, quote_and_values, comment=""):
    assert snippet in manuscript, f"quote not in the manuscript, {snippet!r}"
    line = manuscript[:manuscript.index(snippet)].count("\n") + 1
    print(f"  manuscript line {line}, \"{snippet}\"{comment}")
    for quote, value, scale in quote_and_values:
        shown = rounded(value * scale, places(quote))
        verdict = "match" if shown == quoted_value(quote) else "DIFFERS"
        if verdict == "DIFFERS":
            differs.append((snippet, quote, value))
        print(f"  {quote:>8}  {value!r:>24}  {str(shown):>11}  {verdict}")


def text_only(snippet, saved_text):
    assert snippet in manuscript, f"quote not in the manuscript, {snippet!r}"
    line = manuscript[:manuscript.index(snippet)].count("\n") + 1
    found = saved_text in notes
    print(f"  manuscript line {line}, \"{snippet}\"")
    print(f"            aggregates hold rounded text only, \"{saved_text}\", {'present' if found else 'NOT FOUND'}")
    assert found, saved_text


secondary = {r["block"]: r for r in panel_e if r["block"].startswith("key secondary")}
legend("(Holm-adjusted one-sided P = 0.400 and 0.084)", [
    ("0.400", secondary["key secondary, label efficiency"]["holm_adjusted_p_one_sided"], 1),
    ("0.084", secondary["key secondary, haemoglobin error g/dL"]["holm_adjusted_p_one_sided"], 1)],
    comment=f", saved for {secondary['key secondary, label efficiency']['pattern_label']}")
coverage = plotted["legend_only_direct_coverage"]
assert coverage == [replay["coverage"]["estimate"], *replay["coverage"]["ci95"]]
legend("40.6% coverage of nominal 90% intervals (95% CI 39.5 to 41.6%)", [
    ("40.6%", coverage[0], 100), ("39.5", coverage[1], 100), ("41.6%", coverage[2], 100)])
people = {r[0]: r[8] for r in locked["panels"]["a"]["rows"]}
legend("5,600 adults surveyed in 2024", [("5,600", people["KNHANES 2024"], 1)])
legend("10,620 adults surveyed in 2022 and 2023", [("10,620", people["KNHANES 2022–2023"], 1)])
legend("at least 17,660 survivors and 80 deaths", [
    ("17,660", panel_f[0]["test_survivors_lower_bound"], 1), ("80", panel_f[0]["test_deaths_lower_bound"], 1)])
text_only("(−0.004, 95% CI −0.007 to −0.001)", "At 500 labels BRAN was behind, −0.004 [−0.007, −0.001]")
text_only("(−0.885 g/dL in men, 95% CI −0.934 to −0.837, and 0.707 g/dL in women, 0.662 to 0.752)",
          "signed bias −0.885 [−0.934, −0.837] g/dL in men and +0.707 [0.662, 0.752] g/dL in women")

# Statements of the spec that rest on a record.
print()
print(f"Spec against the aggregates ({SPEC_FILE})")
spec_checks = 0


def spec_says(sentence, backing=None, record=None):
    """The spec must contain the sentence, and the record must contain the words that back it."""
    global spec_checks
    assert sentence in spec, f"the spec no longer says {sentence!r}"
    if backing is not None:
        assert backing in record, f"no record backs {sentence!r}, looked for {backing!r}"
    spec_checks += 1


# Printed size. The old canvas and the band of panels b to d are in record B.
width, height = binding["canvas_mm"]
band = binding["layout"]
spec_says(f"ED_Figure_4 is {width:g} mm wide.")
spec_says(f"The old canvas was {width:g} by {height:g} mm")
spec_says(f"from {band['top_of_results_mm']} to {band['bottom_mm']} mm below the top edge")
print(f"  size, the old canvas was {width:g} by {height:g} mm and panels b to d ran from {band['top_of_results_mm']} "
      f"to {band['bottom_mm']} mm")

# Every file, column and interval kind is described.
for name in (CSV_B, CSV_C, CSV_D):
    spec_says(f"`{name}`")
    for column in COLUMNS[name]:
        spec_says(f"`{column}`")
    for value in sorted({r["interval_type"] for r in csv_rows[name]}):
        spec_says(f"`{value}`")
print("  every CSV file, every column and every interval_type value is described")

# Panel a is not in the CSVs. Its two lines that need rewording are in the text of the old figure.
runs = [run["text"].replace("\n", " ") for run in binding["text_runs"]]
british_runs = sorted(r for r in runs if re.search(r"haemo|aemia|colour|grey|centre|labell|favour", r))
assert british_runs == ["HiRID, haemoglobin error", "Native haemoglobin head, no HiRID fit"], british_runs
assert runs[runs.index("Direct use") + 1] == "Native haemoglobin head, no HiRID fit"
checkpoint_runs = [r for r in runs if "checkpoint" in r.lower()]
assert checkpoint_runs == ["Retained model, fold 0 checkpoint, the same weights in all three cohorts"], checkpoint_runs
assert runs[runs.index("Frozen BRAN encoder") + 1] == checkpoint_runs[0]
spec_says("The second line of the Direct use box prints the British spelling of hemoglobin.")
spec_says(f"The encoder box says `{checkpoint_runs[0]}`.")
spec_says("The old figure used the British spelling in the title of panel d and in the Direct use box of panel a.")
print("  panel a, the old figure has the British spelling in 2 places (title of d, Direct use box of a) and")
print(f"    \"{checkpoint_runs[0]}\" in the encoder box")

# The five small headings of the old figure. Their gray color is seen in current/old_ED_Figure_5.png and is
# not in any record, so only their text is checked here.
for heading in ("BRAN minus comparator", "BRAN + context minus comparator", "BRAN + ridge minus comparator",
                "Direct use, all scoring admissions", "Local fit, evaluation split"):
    assert heading in runs, heading
    spec_says(heading)
spec_says("Do not draw gray headings.")
spec_says("Draw it once per panel in black")
spec_says("the notes of the earlier figure name the printed bias as an adverse result kept visible on the image",
          "the HiRID direct-transport failure (position and printed bias in g)", notes)
print("  the 3 direction headings and the 2 group headings of the old figure are named, with the rule for each")


# Direction of every paired difference, arm minus comparator. HiRID errors are rounded to three decimals.
def estimate_of(name, subplot, label):
    hits = [r for r in csv_rows[name] if r["subplot"] == subplot and r["label"] == label]
    assert len(hits) == 1, (name, subplot, label)
    return float(hits[0]["estimate"])


for name, arm, comparator, contrast_label, tolerance in [
    (CSV_B, "BRAN", "Gradient boosting", "vs gradient boosting", 1e-12),
    (CSV_B, "BRAN", "Raw logistic", "vs raw logistic", 1e-12),
    (CSV_C, "BRAN + context", "Blood tests + context", "vs blood tests + context", 1e-12),
    (CSV_C, "BRAN + context", "Context", "vs context", 1e-12),
    (CSV_D, "BRAN + ridge", "Raw inputs + ridge", "vs raw inputs + ridge", 1e-3),
]:
    upper = "mae" if name == CSV_D else "auroc"
    gap = estimate_of(name, upper, arm) - estimate_of(name, upper, comparator)
    assert abs(gap - estimate_of(name, "paired_difference", contrast_label)) <= tolerance, (name, contrast_label)
print("  5 of 5 paired differences equal the BRAN row minus the comparator row (HiRID within its 3-decimal rounding)")

# Suggested legend wording. Each statement of the spec is paired with the words of a record that back it.
old_legend = binding["legend"]["body"]
LEGEND_WORDING = [
    ("Bars, estimates. AUROC axes start at 0.5 (chance).", "AUROC axes start at 0.5 (chance).", old_legend),
    ("Whiskers, 95% intervals from 1,000 bootstrap draws", "Intervals use 1,000 requested draws", notes),
    ("of survey sampling units in b", "percentile 95% intervals from 1,000 stratified PSU bootstrap draws", notes),
    ("of participants in c", "AUROC with marginal 95% participant-bootstrap intervals", notes),
    ("of admissions with the fitted readouts held fixed in d",
     "Intervals are fixed-fit 95% admission-bootstrap intervals, 1,000 draws", methods_g),
    ("BRAN minus comparator in b", "BRAN minus each comparator on the three-pattern mean with paired 95% intervals", notes),
    ("BRAN + context minus comparator in c (adjusted for the two comparisons)",
     "BRAN plus context minus the comparator in the same row, with intervals adjusted for two comparisons", notes),
    ("BRAN + ridge minus raw inputs + ridge in d", "BRAN with local ridge tied raw inputs with ridge", old_legend),
    ("Filled markers, interval excluding zero. Open markers, interval including zero.",
     "Markers, paired differences, filled when the paired interval excludes zero", old_legend),
    ("Dotted line, noninferiority margin.", "Dotted line, noninferiority margin for gradient boosting", old_legend),
    ("Dashed lines, zero.", "Dashed lines, zero.", old_legend),
    ("Direct use rows were scored on all scoring admissions and Local fit rows on the evaluation split",
     "all scoring admissions for direct use and the evaluation split for the local fit", note_g),
    ("AI-READI median, the training median used as a constant estimate.",
     "AI-READI median, a training-median constant.", old_legend),
    ("ridge readouts fitted locally on the BRAN state and on the raw measurements", "a local ridge readout to", methods_g),
    ("BRAN + offset, the BRAN estimate with a local median offset.", "a local median offset brought BRAN to", methods_g),
    ("Local median, a constant local median.", "The local median was", methods_g),
]
for sentence, backing, record in LEGEND_WORDING:
    spec_says(sentence, backing, record)
assert "Offset or ridge fitted in HiRID" in runs
print(f"  {len(LEGEND_WORDING)} statements of the suggested legend wording are each backed by the Source Data notes or by")
print("    the legend saved with the old figure")

# Suggested wording for the key secondary analyses, built from the saved values.
le = secondary["key secondary, label efficiency"]
hb = secondary["key secondary, haemoglobin error g/dL"]
assert [le["estimate"], le["ci95_low"], le["ci95_high"]] == draw["e"]["le"]
assert [hb["estimate"], hb["ci95_low"], hb["ci95_high"]] == draw["e"]["hb"] and hb["margin"] == draw["e"]["hb_margin"]
for row in (le, hb):
    twin = core_row("knhanes_2024", block=row["block"], arm_or_comparator=row["arm_or_comparator"], pattern=row["pattern"])
    assert all(twin[k] == row[k] for k in ("estimate", "ci95_low", "ci95_high", "margin", "decision",
                                           "holm_adjusted_p_one_sided")), row["block"]
    assert row["decision"] == "Not met"
label_size = draw["e"]["le_size"]
assert le["pattern_label"] == f"{label_size} labels" and hb["arm_or_comparator"] == "raw_gbm" and le["margin"] is None
assert "the two key secondaries form one Holm family" in notes
assert f"Label efficiency at {label_size} labels compares two fixed" in notes
assert "At 500 labels BRAN was behind, −0.004 [−0.007, −0.001]" in notes
assert (f"for the state ridge readout against 0.798 [0.779, 0.818] g/dL for raw gradient boosting, difference "
        f"+{bracket(draw['e']['hb'], 3)} g/dL against a noninferiority margin of +{hb['margin']} g/dL") in notes
METHODS_OLD = ("Key secondary analyses tested label efficiency with 500 fitting labels and hemoglobin estimation by the "
               "native head.")
METHODS_NEW = (f"Key secondary analyses tested label efficiency with {label_size} fitting labels and noninferiority of "
               "hemoglobin error for a ridge readout on the BRAN state against gradient boosting on the raw inputs, "
               f"with a margin of {hb['margin']} g/dL.")
LEGEND_B_OLD = "The key secondary criteria for label efficiency and hemoglobin were not met"
LEGEND_B_NEW = (f"The key secondary criteria for label efficiency at {label_size} labels and for hemoglobin error were "
                f"not met (Holm-adjusted one-sided P = {rounded(le['holm_adjusted_p_one_sided'], 3)} and "
                f"{rounded(hb['holm_adjusted_p_one_sided'], 3)}).")
spec_says(f"\"{METHODS_NEW}\"")
spec_says(f"\"{LEGEND_B_NEW}\"")
print("  the suggested Methods and legend sentences for the key secondary analyses carry the saved label count,")
print("    margin and P values")
print(f"  {spec_checks} spec statements checked")

# Manuscript wording that the aggregates do not support. These points are listed and do not fail the check. The
# script does not edit the manuscript copy. A point reads applied once the manuscript copy carries the fix.
print()
print("Open points in the manuscript text (no plotted value or CSV depends on them, suggested wording is in the spec)")
open_points = []
legend_lines = [line for line in manuscript.splitlines()
                if re.match(r"\*\*Extended Data Fig\. \d+ \\\| BRAN without retinal input in three external cohorts\.\*\*", line)]
assert len(legend_lines) == 1, len(legend_lines)
figure_legend = legend_lines[0]
legend_line = manuscript.splitlines().index(figure_legend) + 1


def line_of(snippet):
    return manuscript[:manuscript.index(snippet)].count("\n") + 1


def point(number, state, title, details):
    print(f"  {number}. {state}, {title}")
    for text in details:
        print(f"       {text}")
    if state == "OPEN":
        open_points.append(number)


# 1. Key secondary analyses.
if METHODS_NEW in manuscript and LEGEND_B_NEW in manuscript:
    state, details = "applied", []
elif METHODS_OLD in manuscript or LEGEND_B_OLD in manuscript:
    state = "OPEN"
    details = [f"manuscript line {line_of(s)}, \"{s}\"" for s in (METHODS_OLD, LEGEND_B_OLD) if s in manuscript]
else:
    state, details = "changed in the manuscript, compare by hand", []
details += [
    f"aggregates, label-efficiency key secondary at {label_size} labels, {bracket(draw['e']['le'], 4)}, "
    f"Holm-adjusted one-sided P {rounded(le['holm_adjusted_p_one_sided'], 4)}, {le['decision'].lower()}",
    "aggregates, 500 labels is a separate adverse result outside the Holm family, −0.004 [−0.007, −0.001]",
    f"aggregates, hemoglobin key secondary, ridge readout on the BRAN state minus raw gradient boosting, "
    f"{bracket(draw['e']['hb'], 3)} g/dL against a margin of {hb['margin']}, "
    f"P {rounded(hb['holm_adjusted_p_one_sided'], 4)}, {hb['decision'].lower()}",
]
point(1, state, "key secondary analyses in KNHANES (Methods and legend b)", details)

# 2. HiRID admission count. No aggregate may hold it while this check lists it as withheld.
all_saved = "".join((AGG / f.name).read_text(encoding="utf-8", errors="replace")
                    for f in sorted(AGG.iterdir()) if f.suffix in (".json", ".tsv"))
assert not re.search(count_pattern, all_saved), "an aggregate now holds 8,960, update this check and the spec"
assert people["HiRID"] is None and all(r[7] == "PLACEHOLDER" for r in locked["panels"]["g"]["rows"])
assert all(r["admissions"] == "PLACEHOLDER" for r in external["hirid"])
assert external["hirid_denominator"] == "PLACEHOLDER suppressed admission count"
assert external["hirid_interval_transport"]["report"]["denominator_counts"] == {"status": "suppressed"}
assert "HiRID released admission count" in core["unresolved"]
assert "(admissions, PLACEHOLDER)" in old_legend
count_snippet = "at least 8,960 ICU admissions"
if count_snippet in figure_legend:
    state = "OPEN"
elif "PLACEHOLDER" in figure_legend:
    state = "applied"
else:
    state = "changed in the manuscript, compare by hand"
point(2, state, "HiRID admission count (legend d)", [
    f"manuscript line {legend_line}, \"{count_snippet}\"" if count_snippet in figure_legend else
    f"manuscript line {legend_line} no longer quotes 8,960",
    "aggregates, no file holds 8,960. The Source Data, core_claims.json and the legend saved with the old figure mark",
    "  the count withheld (PLACEHOLDER), and core_claims.json lists the released count as unresolved",
])

# 3. HiRID split.
split_pattern = r"60\s?%, 20\s?% and 20\s?%|60/20/20"
assert not re.search(split_pattern, all_saved), "an aggregate now records a 60, 20, 20 split, update this check and the spec"
assert "Local fit, on the evaluation split" in methods_g
split_snippet = "split 60%, 20% and 20% into fitting, calibration and evaluation sets"
inspire_split = "person-disjoint fitting, calibration and test sets of 60%, 20% and 20%"
state = "OPEN" if split_snippet in figure_legend else "changed in the manuscript, compare by hand"
details = [f"manuscript line {legend_line}, \"{split_snippet}\"" if split_snippet in figure_legend else
           f"manuscript line {legend_line} no longer gives the proportions",
           "aggregates, no file records a HiRID split. They say only that the local fit was scored on its evaluation split"]
if inspire_split in manuscript:
    details.append(f"manuscript line {line_of(inspire_split)} gives the same proportions for INSPIRE, also not in any aggregate")
point(3, state, "HiRID local-fit split (legend d)", details)

# 4. Mark definitions.
needed = ["paired difference", "Filled markers", "Open markers", "Dotted line", "Dashed line", "AI-READI median",
          "BRAN + offset", "Local median"]
missing = [word for word in needed if word.lower() not in figure_legend.lower()]
point(4, "OPEN" if missing else "applied", "mark definitions for panels b to d (legend)",
      [f"manuscript line {legend_line} does not mention {', '.join(missing)}"] if missing else [])

print()
if differs:
    print(f"FAILED, {len(differs)} manuscript numbers differ from the CSV")
    for item in differs:
        print("  ", item)
    raise SystemExit(1)
print(f"{len(open_points)} of 4 manuscript points are open. They concern wording and counts that are not plotted.")
print("ALL CHECKS PASSED")
