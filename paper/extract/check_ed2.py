#!/usr/bin/env python3
"""Check the Extended Data Figure 2 source data against the saved aggregates.

This script does not import extract_ed2.py. It re-reads the aggregates through other routes
(the draw blocks, the second copies of each contrast and the row list of the old build script),
asserts that every CSV value equals its source value, and prints the numbers quoted in the
manuscript and printed on the old figure next to the CSV values. It also checks the statements
of spec/SPEC_ed2.md that can drift from the data (the kind of interval in each row, the shift
against the old drawing and the legend cross-references).
Run with python extract/check_ed2.py
"""
import ast
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "aggregates"
CSV = ROOT / "source_data" / "ed2_paired_auroc_difference.csv"
SPEC = ROOT / "spec" / "SPEC_ed2.md"

MINUS = "−"
passed = 0


def same(what, got, want):
    """Exact equality, no tolerance."""
    global passed
    assert got == want, f"MISMATCH {what}. CSV or check value {got!r}, source value {want!r}"
    passed += 1


def close(what, got, want, tol=1e-12):
    """Consistency between two different aggregate routes, floating point noise only."""
    global passed
    assert abs(got - want) <= tol, f"INCONSISTENT {what}. {got!r} against {want!r}"
    passed += 1


def load(name):
    return json.loads((AGG / name).read_text(encoding="utf-8"))


core = load("core_claims.json")
fig5 = load("missing_and_external_fig5_source_data.json")
fig5_locked = load("Figure5_locked_external_source_data.json")
fig5_current = load("Figure5_current_source_binding_and_values.json")
text = (AGG / "manuscript_text_with_old_numbering.md").read_text(encoding="utf-8")
old_script = (AGG / "how_old_ED2_forest_was_built.py").read_text(encoding="utf-8")
spec = SPEC.read_text(encoding="utf-8")

# The three numeric columns are read as text and converted with float(), which reads back
# exactly the number that was written, whatever the pandas version does by default.
csv = pd.read_csv(CSV, dtype={"estimate": str, "ci_low": str, "ci_high": str})
for column in ("estimate", "ci_low", "ci_high"):
    csv[column] = [float(v) for v in csv[column]]

# Structure
expected_columns = ["row", "group", "label", "estimate", "ci_low", "ci_high", "excludes_zero",
                    "interval_vs_zero", "decimals_printed", "precision", "source_file", "source_key", "source_sha256"]
same("column names", list(csv.columns), expected_columns)
# Each row names one file, in ../aggregates by bare name or in the project by its path from the
# project root, and records its SHA-256.
for _, r in csv.iterrows():
    named = AGG / r["source_file"] if (AGG / r["source_file"]).exists() else ROOT.parent / r["source_file"]
    same(f"row {r['row']} source_sha256 is the SHA-256 of {r['source_file']}",
         hashlib.sha256(named.read_bytes()).hexdigest(), r["source_sha256"])
same("number of rows", len(csv), 10)
same("row numbers", list(csv["row"]), list(range(1, 11)))
same("no missing numbers", bool(csv[["estimate", "ci_low", "ci_high"]].notna().all().all()), True)

# The row list of the old build script
tree = ast.parse(old_script)
row_list = next(n.value for n in ast.walk(tree)
                if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "rows")


def number(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -number(node.operand)
    return None


def lookup(node):
    """c['arm']['delta'] gives ('c', 'arm'). mean_contrast['GBM']['estimate'] gives ('mean_contrast', 'GBM')."""
    keys = []
    while isinstance(node, ast.Subscript):
        keys.append(node.slice.value)
        node = node.value
    return node.id, keys[-1]


old_rows = []
for tup in row_list.elts:
    group, label = tup.elts[0].value, tup.elts[1].value
    literals = [number(e) for e in tup.elts[2:]]
    if literals[0] is None:
        old_rows.append({"group": group, "label": label, "lookup": lookup(tup.elts[2]), "decimals": 4})
    else:
        old_rows.append({"group": group, "label": label, "literal": literals[:3],
                         "decimals": literals[3] if len(literals) > 3 else 4})

same("groups, in the order of the old build script", list(csv["group"]), [r["group"] for r in old_rows])
same("row labels, in the order of the old build script", list(csv["label"]), [r["label"] for r in old_rows])
same("decimals printed, as in the old build script", list(csv["decimals_printed"]), [r["decimals"] for r in old_rows])

# Source values, read independently
fc = core["foundation_comparisons"]
bran_embedding = fc["macro_arms"]["bran_combined_state"]["auroc"]

d_cols = [c[0] for c in fig5["draw"]["d"]["cols"]]
mean_index = d_cols.index("mean")


def panel(doc, letter):
    p = doc["panels"][letter]
    return [dict(zip(p["columns"], r)) for r in p["rows"]]


source = {}      # label to (estimate, low, high)
where = {}       # label to text for the printout

for r in old_rows[:6]:
    base, key = r["lookup"]
    if base == "c":
        x = fc["paired_combined_minus_arm"][key]
        source[r["label"]] = (x["delta"], x["ci95"][0], x["ci95"][1])
        where[r["label"]] = f"core_claims.json paired_combined_minus_arm.{key}"
        close(f"{key} delta against the difference of macro AUROCs",
              x["delta"], bran_embedding - fc["macro_arms"][key]["auroc"])
    elif base == "mean_contrast":
        x = fig5["draw"]["d"]["con"][key][mean_index]
        source[r["label"]] = tuple(x)
        where[r["label"]] = f"fig5 source data draw.d.con.{key} (mean)"
        y = [q for q in panel(fig5_locked, "d")
             if q["quantity"].startswith("BRAN minus") and q["arm_or_comparator"] == key and q["pattern"] == "mean"]
        same(f"{key} second copy (Figure5_locked panels.d)", (y[0]["estimate"], y[0]["ci95_low"], y[0]["ci95_high"]), tuple(x))
        absolute = fig5["draw"]["d"]["abs"]
        close(f"{key} estimate against the difference of five-pattern means", x[0], absolute["BRAN"][0] - absolute[key][0])
    else:
        raise AssertionError(f"unexpected lookup {base}")

same("late fusion five-pattern mean, third copy (Figure5_current)",
     tuple(fig5_current["legend_late_fusion_contrasts_bran_minus_late_fusion"]["five_pattern_mean"]),
     source["Late fusion, five-pattern mean"])

# KNHANES 2024
knhanes_arm = {"Mask-trained gradient boosting": "raw_gbm_masktrained",
               "Mask-trained logistic regression": "raw_logistic_masktrained"}
primary = {p[0]: p[1] for p in fig5["draw"]["e"]["primary"]}
e_values = fig5["draw"]["e"]["values"]
mean3_index = [c[0] for c in fig5["draw"]["e"]["cols"]].index("mean3")
for label, arm in knhanes_arm.items():
    source[label] = tuple(primary[arm])
    where[label] = f"fig5 source data draw.e.primary {arm}"
    y = [q for q in core["external"]["knhanes_2024"]
         if q["block"].startswith("BRAN minus comparator") and q["arm_or_comparator"] == arm]
    same(f"{arm} second copy (core_claims external.knhanes_2024)", (y[0]["estimate"], y[0]["ci95_low"], y[0]["ci95_high"]), source[label])
    same(f"{arm} third copy (Figure5_current plotted.b_paired)", tuple(fig5_current["plotted"]["b_paired"][arm][:3]), source[label])
    close(f"{arm} estimate against the difference of three-pattern means",
          source[label][0], e_values["bran_state_logistic"][mean3_index][0] - e_values[arm][mean3_index][0])

# INSPIRE
inspire_label = "Raw blood tests plus context"
con = dict((c[0], c[1]) for c in fig5["draw"]["f"]["con"])
source[inspire_label] = tuple(con["vs blood tests + context"])
where[inspire_label] = "fig5 source data draw.f.con vs blood tests + context"
y = [q for q in core["external"]["inspire"] if q["row"] == "vs blood tests + context"][0]
same("INSPIRE second copy (core_claims external.inspire)", (y["estimate"], y["ci95_low"], y["ci95_high"]), source[inspire_label])
same("INSPIRE interval type", y["interval_type"], "adjusted for two comparisons")
same("INSPIRE third copy (Figure5_current plotted.c_paired)",
     tuple(fig5_current["plotted"]["c_paired_two_comparison_adjusted"]["vs blood tests + context"]), source[inspire_label])
inspire_arms = {a[0]: a[2][0] for a in fig5["draw"]["f"]["arms"]}
close("INSPIRE estimate against the difference of the two AUROCs",
      source[inspire_label][0], inspire_arms["BRAN + context"] - inspire_arms["Blood tests + context"])

# Retina only. Row 7 is read from the native versus foundation-model
# aggregate itself (AG03), which core_claims.json copies, because the paired interval of this
# contrast is stored only there (eye-alone family). The value is checked here through routes the
# extract script does not use. The estimate must equal the macro AUROC difference of
# core_claims.json, the difference of paired deltas, and the mean of the 26 per-condition paired
# differences of the same family. The interval has one stored copy at full precision, so it is
# compared with that key exactly and with the AG03 run report, which prints it to 4 decimals.
retina_label = "Best retinal foundation model (VisionFM)"
retina_estimate = fc["macro_arms"]["bran_retinal_state"]["auroc"] - fc["macro_arms"]["visionfm_last4_age"]["auroc"]
second_route = (fc["paired_combined_minus_arm"]["visionfm_last4_age"]["delta"]
                - fc["paired_combined_minus_arm"]["bran_retinal_state"]["delta"])
close("retina-only estimate, macro AUROC difference against difference of paired deltas", retina_estimate, second_route)
AG03_DIR = ROOT.parent / "BRAN_OVERNIGHT_2026-10-01" / "native_vs_fm" / "runs" / "execute_attempt3"
ag03 = json.loads((AG03_DIR / "aggregate.json").read_text(encoding="utf-8"))
same("AG03 bootstrap is the core_claims bootstrap (draws)", ag03["results"]["bootstrap"]["draws"], fc["bootstrap"]["draws"])
same("AG03 bootstrap is the core_claims bootstrap (seed)", ag03["results"]["bootstrap"]["seed"], fc["bootstrap"]["seed"])
same("AG03 macro arm bran_retinal_state equals core_claims",
     ag03["results"]["absolute"]["macro"]["arms"]["bran_retinal_state"]["auroc"], fc["macro_arms"]["bran_retinal_state"]["auroc"])
same("AG03 macro arm visionfm_last4_age equals core_claims",
     ag03["results"]["absolute"]["macro"]["arms"]["visionfm_last4_age"]["auroc"], fc["macro_arms"]["visionfm_last4_age"]["auroc"])
eye_alone = ag03["results"]["families"]["eye_alone_bran_retinal_minus_fm_age"]
same("eye-alone family reference", eye_alone["reference"], "bran_retinal_state")
per_condition = [e["visionfm_last4_age"]["delta"] for e in eye_alone["endpoints"].values()]
same("eye-alone family covers 26 conditions", len(per_condition), 26)
close("retina-only estimate against the mean of the 26 per-condition paired differences",
      retina_estimate, sum(per_condition) / len(per_condition))
retina_saved = eye_alone["macro"]["paired_differences"]["visionfm_last4_age"]
close("retina-only estimate against the saved eye-alone macro difference", retina_estimate, retina_saved["delta"])
report_line = next(ln for ln in (AG03_DIR / "report.md").read_text(encoding="utf-8").splitlines()
                   if ln.startswith("| VisionFM last4 + age (tuned logistic) | -0.0212 ["))
same("AG03 report prints the eye-alone VisionFM contrast to 4 decimals",
     report_line.split("|")[2].strip(),
     f"{retina_saved['delta']:.4f} [{retina_saved['ci95'][0]:.4f}, {retina_saved['ci95'][1]:.4f}]")
source[retina_label] = (retina_saved["delta"], retina_saved["ci95"][0], retina_saved["ci95"][1])
where[retina_label] = ("AG03 results.families.eye_alone_bran_retinal_minus_fm_age.macro.paired_differences."
                       "visionfm_last4_age, estimate also equal to core_claims.json macro_arms difference")

# The copies in ../aggregates hold no paired interval for this contrast, which is why row 7 is
# read from AG03 directly. Every saved paired contrast of the foundation comparisons in
# core_claims.json is against the combined embedding, and no number in any JSON file of
# ../aggregates equals the retina-only estimate.
same("paired blocks in foundation_comparisons",
     sorted(k for k in fc if "paired" in k or "minus" in k),
     ["native_minus_refitted_logistic", "paired_combined_minus_arm"])
for arm, x in fc["paired_combined_minus_arm"].items():
    close(f"{arm} saved paired contrast is against the combined embedding",
          x["delta"], bran_embedding - fc["macro_arms"][arm]["auroc"])


def numbers(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from numbers(v)
    elif isinstance(node, list):
        for v in node:
            yield from numbers(v)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield node


scanned = 0
copies_of_retina_estimate = []
for path in sorted(AGG.glob("*.json")):
    for v in numbers(json.loads(path.read_text(encoding="utf-8"))):
        scanned += 1
        if abs(abs(v) - abs(retina_estimate)) < 1e-9:
            copies_of_retina_estimate.append((path.name, v))
same("no saved contrast equals the retina-only estimate in any JSON aggregate", copies_of_retina_estimate, [])

# The kind of interval in each row
# Rows 1 to 4. One shared participant bootstrap for every arm and contrast.
bootstrap = fc["bootstrap"]
same("rows 1 to 4 bootstrap draws", bootstrap["draws"], 1000)
same("rows 1 to 4 bootstrap seed", bootstrap["seed"], 91501)
same("rows 1 to 4 bootstrap is shared across arms and contrasts",
     "shared within-fold participant counts, one matrix for every arm and contrast" in bootstrap["helper"], True)
# Rows 5 and 6. Paired participant bootstrap, as the methods notes saved with the aggregate say.
for key in ("GBM", "LATE_FUSION"):
    y = [q for q in panel(fig5, "d") if q["arm_or_comparator"] == key and q["pattern"] == "mean"
         and q["quantity"].startswith("BRAN minus")]
    same(f"{key} five-pattern mean contrast is labeled paired", [q["quantity"] for q in y], ["BRAN minus comparator, paired"])
same("rows 5 and 6 paired participant bootstrap in the saved methods notes",
     "Intervals in b to d are participant bootstrap intervals from 1,000 paired draws within outer folds" in fig5["methods_notes"], True)
# Rows 8 and 9. Survey bootstrap.
for label, arm in knhanes_arm.items():
    for name, doc in (("fig5 source data", fig5), ("Figure5_locked", fig5_locked)):
        y = [q for q in panel(doc, "e") if q["block"].startswith("BRAN minus comparator") and q["arm_or_comparator"] == arm
             and q["pattern"] == "mean3"]
        same(f"{arm} interval method ({name} panels.e)", [q["interval_method"] for q in y], ["PSU bootstrap percentile"])
# Row 10. Adjusted for two comparisons (core_claims copy checked above).
y = [q for q in panel(fig5, "f") if q["row"] == "vs blood tests + context"]
same("INSPIRE interval type (fig5 source data panels.f)", [q["interval_type"] for q in y], ["adjusted for two comparisons"])

# Every CSV value against its source value
for _, r in csv.iterrows():
    est, low, high = source[r["label"]]
    same(f"row {r['row']} estimate", float(r["estimate"]), est)
    same(f"row {r['row']} ci_low", float(r["ci_low"]), low)
    same(f"row {r['row']} ci_high", float(r["ci_high"]), high)
    same(f"row {r['row']} interval ordered", bool(r["ci_low"] <= r["estimate"] <= r["ci_high"]), True)
    excludes = bool(low > 0 or high < 0)
    position = "above zero" if low > 0 else ("below zero" if high < 0 else "includes zero")
    same(f"row {r['row']} excludes_zero", bool(r["excludes_zero"]), excludes)
    same(f"row {r['row']} interval_vs_zero", r["interval_vs_zero"], position)
    same(f"row {r['row']} precision flag", r["precision"], "full precision")

# The rows that the old build script typed in by hand must agree with the CSV after rounding.
for r in old_rows:
    if "literal" in r:
        got = csv.loc[csv["label"] == r["label"]].iloc[0]
        for column, literal in zip(("estimate", "ci_low", "ci_high"), r["literal"]):
            same(f"{r['label']} {column} rounded to {r['decimals']} decimals against the old literal",
                 f"{got[column]:.{r['decimals']}f}".replace("-0.000", "0.000"), f"{literal:.{r['decimals']}f}")

# How far each plotted number of those rows moves relative to the old drawing.
shifts = []      # (absolute shift, row, column)
for r in old_rows:
    if "literal" in r:
        got = csv.loc[csv["label"] == r["label"]].iloc[0]
        for column, literal in zip(("estimate", "ci_low", "ci_high"), r["literal"]):
            shifts.append((abs(float(got[column]) - literal), int(got["row"]), column))
largest_shift = max(shifts)
largest_marker_shift = max(x for x in shifts if x[2] == "estimate")
same("rows typed by hand in the old build script", sorted({x[1] for x in shifts}), [7, 8, 9, 10])
same("largest shift is at the lower bound of row 10", largest_shift[1:], (10, "ci_low"))
same("largest marker shift is in row 10", largest_marker_shift[1:], (10, "estimate"))
same("whisker ends of row 7 move by less than 0.0001",
     [x[0] < 0.0001 for x in shifts if x[1] == 7 and x[2] != "estimate"], [True, True])

# Text printed on the old figure
# Transcribed by eye from current/old_ED_Figure_2.png, top to bottom.
old_canvas = [
    ("+0.0320 (+0.0221 to +0.0420)", "above zero"),
    ("+0.0040 (−0.0039 to +0.0116)", "includes zero"),
    ("−0.0018 (−0.0092 to +0.0054)", "includes zero"),
    ("+0.0243 (+0.0165 to +0.0319)", "above zero"),
    ("+0.0224 (+0.0156 to +0.0292)", "above zero"),
    ("+0.0023 (−0.0026 to +0.0074)", "includes zero"),
    ("−0.021 (−0.030 to −0.013)", "below zero"),
    ("+0.0094 (+0.0009 to +0.0177)", "above zero"),
    ("0.000 (−0.005 to +0.006)", "includes zero"),
    ("+0.013 (−0.002 to +0.030)", "includes zero"),
]
marker_name = {"above zero": "filled", "includes zero": "open", "below zero": "gray"}


def as_printed(e, lo, hi, k):
    """The format string of the old build script."""
    return f"{e:+.{k}f} ({lo:+.{k}f} to {hi:+.{k}f})".replace("+0.000 ", "0.000 ").replace("-", MINUS)


print("=" * 100)
print("Extended Data Fig. 2, CSV against the aggregates and against the old figure")
print("=" * 100)
for (canvas, marker), (_, r) in zip(old_canvas, csv.iterrows()):
    formatted = as_printed(r["estimate"], r["ci_low"], r["ci_high"], int(r["decimals_printed"]))
    same(f"row {r['row']} text on the old figure", formatted, canvas)
    same(f"row {r['row']} marker class on the old figure", r["interval_vs_zero"], marker)
    print(f"row {r['row']:>2}  {r['group']} | {r['label']}")
    print(f"        CSV          {float(r['estimate'])!r} ({float(r['ci_low'])!r} to {float(r['ci_high'])!r})")
    print(f"        source       {where[r['label']]}")
    print(f"        old figure   {canvas}   marker {marker_name[marker]}")
    print(f"        CSV printed  {formatted}   marker {marker_name[r['interval_vs_zero']]}   {r['precision']}")

# Numbers quoted in the manuscript
print()
print("=" * 100)
print("Numbers quoted in the manuscript text and legends, next to the CSV values")
print("=" * 100)


def csv_row(label):
    r = csv.loc[csv["label"] == label].iloc[0].to_dict()
    for column in ("estimate", "ci_low", "ci_high"):
        r[column] = float(r[column])
    return r


def quote(pattern):
    m = re.search(pattern, text)
    assert m, f"manuscript sentence not found for pattern {pattern}"
    return m


def decimals(s):
    return len(s.split(".")[1])


def rounds_to(what, value, quoted):
    quoted_plain = quoted.replace(MINUS, "-")
    got = f"{value:.{decimals(quoted_plain)}f}"
    if float(got) == 0:
        got = got.replace("-", "")
    same(what, got, quoted_plain)


def show(where_quoted, quoted, label, sign=1, note=""):
    r = csv_row(label)
    print(f"row {r['row']:>2}  {label}")
    print(f"        manuscript   {where_quoted}. {quoted}")
    print(f"        CSV          {r['estimate']!r} ({r['ci_low']!r} to {r['ci_high']!r})" + (f"   {note}" if note else ""))


# Row 1, Fig. 3 legend
m = quote(r"ranged from ([0-9.]+) \(Labrador\)")
rounds_to("row 1 estimate against the Fig. 3 legend", csv_row("Best single-modality foundation model (Labrador)")["estimate"], m.group(1))
show("Fig. 3 legend", f"gain over Labrador {m.group(1)}, interval above zero", "Best single-modality foundation model (Labrador)")
same("row 1 interval above zero", csv_row("Best single-modality foundation model (Labrador)")["interval_vs_zero"], "above zero")

# Row 2, Results and Methods
for pattern, place in ((r"scored within ([0-9.]+) of the BRAN embedding", "Results"),
                       (r"scored within ([0-9.]+) of the BRAN state", "Methods")):
    m = quote(pattern)
    rounds_to(f"row 2 estimate against the {place}", csv_row("Raw clinical values plus age")["estimate"], m.group(1))
    show(place, f"raw clinical values with age scored within {m.group(1)} of BRAN", "Raw clinical values plus age")

# Row 3, Extended Data Fig. 1 legend
m = quote(r"scored ([0-9.]+) to ([0-9.]+), with paired intervals against BRAN including zero")
pca = fc["macro_arms"]["visionfm_last4_pca64_clinical_age"]["auroc"]
rounds_to("VisionFM PCA-64 macro AUROC against the Extended Data Fig. 1 legend", pca, m.group(2))
same("row 3 interval includes zero", csv_row("Best logistic combined model (VisionFM PCA-64)")["interval_vs_zero"], "includes zero")
show("Extended Data Fig. 1 legend",
     f"64-component combined models scored {m.group(1)} to {m.group(2)}, paired intervals including zero",
     "Best logistic combined model (VisionFM PCA-64)",
     note=f"BRAN embedding {bran_embedding!r} minus VisionFM PCA-64 {pca!r}")

# Row 4, Extended Data Fig. 1 legend
m = quote(r"all four combined models fell below BRAN by ([0-9.]+) to ([0-9.]+), with all paired intervals excluding zero")
rounds_to("row 4 estimate against the Extended Data Fig. 1 legend", csv_row("Best perceptron combined model (DINOv3)")["estimate"], m.group(1))
same("row 4 interval above zero", csv_row("Best perceptron combined model (DINOv3)")["interval_vs_zero"], "above zero")
show("Extended Data Fig. 1 legend",
     f"perceptron combined models fell below BRAN by {m.group(1)} to {m.group(2)}, intervals excluding zero (this row is the smallest gap)",
     "Best perceptron combined model (DINOv3)")

# Row 5, Results
m = quote(r"BRAN exceeded gradient boosting by ([0-9.]+) AUROC \(paired 95% CI ([0-9.]+) to ([0-9.]+)\)")
r = csv_row("Gradient boosting, five-pattern mean")
for column, g in zip(("estimate", "ci_low", "ci_high"), m.groups()):
    rounds_to(f"row 5 {column} against the Results", r[column], g)
show("Results", f"{m.group(1)} ({m.group(2)} to {m.group(3)})", "Gradient boosting, five-pattern mean")

# Row 6, not quoted
show("not quoted in the text or legends", "the value appears only on the old figure and in the Source Data of the old Extended Data Fig. 3b",
     "Late fusion, five-pattern mean")

# Row 7, Extended Data Fig. 1 legend, quoted as VisionFM minus BRAN
m = quote(r"RETFound-Green, DINOv3 and VisionFM scored above BRAN\\?'s retinal-only embedding "
          r"\(([0-9.]+)\) by ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\), ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\) "
          r"and ([0-9.]+) \(([0-9.]+) to ([0-9.]+)\)")
r = csv_row(retina_label)
rounds_to("row 7 estimate against the Extended Data Fig. 1 legend, sign reversed", -r["estimate"], m.group(8))
rounds_to("row 7 ci_low against minus the quoted upper bound", -r["ci_low"], m.group(10))
rounds_to("row 7 ci_high against minus the quoted lower bound", -r["ci_high"], m.group(9))
rounds_to("BRAN retinal-only embedding macro AUROC against the legend", fc["macro_arms"]["bran_retinal_state"]["auroc"], m.group(1))
retina_sentence = text[text.rfind(". ", 0, m.start()) + 2:m.end()]
same("row 7 legend sentence names no interval method",
     [w for w in ("paired", "bootstrap", "adjusted") if w in retina_sentence], [])
show("Extended Data Fig. 1 legend",
     f"VisionFM above BRAN retinal-only embedding by {m.group(8)} ({m.group(9)} to {m.group(10)}), the figure shows the reverse sign",
     retina_label, note="interval read from the AG03 eye-alone family at full precision")

# Rows 8 and 9, Results
m = quote(r"exceeding mask-trained gradient boosting by ([0-9.]+) \(95% CI ([0-9.]+) to ([0-9.]+)\)")
r = csv_row("Mask-trained gradient boosting")
for column, g in zip(("estimate", "ci_low", "ci_high"), m.groups()):
    rounds_to(f"row 8 {column} against the Results", r[column], g)
show("Results", f"{m.group(1)} ({m.group(2)} to {m.group(3)})", "Mask-trained gradient boosting")

m = quote(r"matching logistic regression \(difference ([0-9.]+), 95% CI ([−\-]?[0-9.]+) to ([0-9.]+)\)")
r = csv_row("Mask-trained logistic regression")
for column, g in zip(("estimate", "ci_low", "ci_high"), m.groups()):
    rounds_to(f"row 9 {column} against the Results", r[column], g)
show("Results", f"{m.group(1)} ({m.group(2)} to {m.group(3)})", "Mask-trained logistic regression")

# Row 10, the contrast itself is not quoted, the two AUROCs are
m1 = quote(r"postoperative hospital mortality with an AUROC of ([0-9.]+)")
m2 = quote(r"Raw blood measurements combined with context also performed well, achieving an AUROC of ([0-9.]+)")
rounds_to("INSPIRE BRAN + context AUROC against the Results", inspire_arms["BRAN + context"], m1.group(1))
rounds_to("INSPIRE blood tests + context AUROC against the Results", inspire_arms["Blood tests + context"], m2.group(1))
show("Results (the contrast is not quoted)",
     f"AUROC {m1.group(1)} for BRAN with context and {m2.group(1)} for raw blood measurements with context",
     inspire_label,
     note=f"{inspire_arms['BRAN + context']!r} minus {inspire_arms['Blood tests + context']!r}")

# Legend of Extended Data Fig. 2 itself
legend = quote(r"\*\*Extended Data Fig\. 2 \\\| BRAN against the strongest comparator in each analysis\.\*\*[^\n]*").group(0)
for phrase in ("26 conditions in 1,928 AI-READI development participants",
               "Filled markers, interval above zero. Open markers, interval including zero. Gray markers, interval below zero."):
    same(f"legend phrase present, {phrase[:40]}", phrase in legend, True)
same("population in core_claims", fc["population"], "1928 AI-READI development participants and 26 self-reported conditions")
counts = csv["interval_vs_zero"].value_counts().to_dict()
print()
print("Extended Data Fig. 2 legend. Detection rows use 26 conditions in 1,928 AI-READI development participants.")
print(f"        aggregates   {fc['population']}")
print("Extended Data Fig. 2 legend. Filled markers above zero, open markers including zero, gray markers below zero.")
print(f"        CSV          {counts.get('above zero', 0)} rows above zero, {counts.get('includes zero', 0)} including zero, "
      f"{counts.get('below zero', 0)} below zero")

# What the legends say about the kind of interval. The Extended Data Fig. 2 legend names the
# survey weighting and the family adjustment only. The survey bootstrap is named in the legend
# of the old Extended Data Fig. 5 and in the aggregates.
same("legend says the KNHANES rows are survey-weighted contrasts", "KNHANES rows are survey-weighted macro AUROC contrasts" in legend, True)
same("legend says the INSPIRE row has family-adjusted intervals", "INSPIRE row is the postoperative mortality AUROC contrast with family-adjusted intervals" in legend, True)
same("legend of Extended Data Fig. 2 names no bootstrap", "bootstrap" in legend, False)
legend_ed5 = quote(r"\*\*Extended Data Fig\. 5 \\\| BRAN without retinal input in three external cohorts\.\*\*[^\n]*").group(0)
same("legend of the old Extended Data Fig. 5 names the survey bootstrap", "intervals from 1,000 stratified survey bootstrap draws" in legend_ed5, True)

# Cross-references in the legend, in the old numbering of the manuscript text.
cross_references = sorted(set(re.findall(r"\(Extended Data Fig\. (\d+)\)", legend)))
same("figures the Extended Data Fig. 2 legend points to (old numbering)", cross_references, ["1", "3"])
same("the old Extended Data Fig. 3 is the missing-fields figure",
     bool(re.search(r"\*\*Extended Data Fig\. 3 \\\| Detection as clinical fields are removed\.\*\*", text)), True)
same("the legend points to it for the missing-field rows",
     "Missing-field rows use the native heads averaged over five removal patterns (Extended Data Fig. 3)" in legend, True)

# Statements of the spec that can drift from the data
m = re.search(r"can move by less than ([0-9.]+) relative to the old drawing \(largest shift ([0-9.]+), the lower bound of row (\d+)\)", spec)
assert m, "spec sentence on the shift against the old drawing not found"
same("spec bound holds for every marker and whisker end", bool(largest_shift[0] < float(m.group(1))), True)
same("spec largest shift", m.group(2), f"{largest_shift[0]:.{decimals(m.group(2))}f}")
same("spec row of the largest shift", (int(m.group(3)), "ci_low"), largest_shift[1:])
m = re.search(r"The largest marker shift is ([0-9.]+), also in row (\d+)", spec)
assert m, "spec sentence on the largest marker shift not found"
same("spec largest marker shift", m.group(1), f"{largest_marker_shift[0]:.{decimals(m.group(1))}f}")
same("spec row of the largest marker shift", int(m.group(2)), largest_marker_shift[1])
for phrase in (
    "Rows 1 to 6 are paired participant bootstrap intervals, rows 8 and 9 are survey bootstrap intervals "
    "(PSU bootstrap percentile in the aggregates) and row 10 is adjusted for two comparisons (family-adjusted in the legend).",
    "Row 7 is the paired 95% percentile interval of the eye-alone family of the native versus foundation-model "
    "aggregate, from the shared participant bootstrap of rows 1 to 4 (1,000 draws, seed 91501), not adjusted "
    "for the three contrasts of that family.",
    "The legend cross-references Extended Data Fig. 1 (unchanged) and the old Extended Data Fig. 3 "
    "(detection as clinical fields are removed).",
):
    same(f"spec states, {phrase[:50]}", phrase in spec, True)
same("spec no longer credits the legend with the three kinds of interval", "as the legend states" in spec, False)
m = re.search(r"\(([0-9,]+) draws, seed (\d+)\)", spec)
assert m, "spec sentence on the bootstrap of row 7 not found"
same("spec bootstrap of row 7", (int(m.group(1).replace(",", "")), int(m.group(2))), (bootstrap["draws"], bootstrap["seed"]))
same("spec records row 7 as a closed item", ("Closed item, row 7" in spec, "Open item, row 7" in spec), (True, False))

print()
print("=" * 100)
print("Shift of each plotted number against the old drawing (rows the old build script typed by hand)")
print("=" * 100)
for shift, row, column in sorted(shifts, key=lambda x: (x[1], ("estimate", "ci_low", "ci_high").index(x[2]))):
    kind = "marker" if column == "estimate" else "whisker end"
    print(f"row {row:>2}  {column:<8}  {kind:<11}  moves by {shift:.7f}")
print(f"largest shift         {largest_shift[0]!r} (row {largest_shift[1]}, {largest_shift[2]})")
print(f"largest marker shift  {largest_marker_shift[0]!r} (row {largest_marker_shift[1]})")

print()
print("=" * 100)
print("Kind of interval in each row, as recorded in the aggregates")
print("=" * 100)
print(f"rows 1 to 4   paired participant bootstrap. core_claims.json foundation_comparisons.bootstrap, "
      f"{bootstrap['draws']} draws, seed {bootstrap['seed']}, {bootstrap['helper']}")
print("rows 5 and 6  paired participant bootstrap. methods notes saved with the fig5 source data, 1,000 paired draws within outer folds")
print(f"row 7         paired participant bootstrap. AG03 eye-alone family, {ag03['results']['bootstrap']['draws']} draws, "
      f"seed {ag03['results']['bootstrap']['seed']}, the bootstrap of rows 1 to 4, not adjusted for the three contrasts of the family")
print("rows 8 and 9  survey bootstrap. fig5 source data panels.e interval_method PSU bootstrap percentile")
print("row 10        adjusted for two comparisons. fig5 source data panels.f interval_type (family-adjusted in the legend)")

print()
print("CLOSED")
print("  Row 7 (Retina only). Closed on 13 December 2026. The copies in ../aggregates hold no paired interval for this")
print(f"     contrast ({scanned} numbers in their JSON files scanned, none equals the estimate), so the row is read from AG03,")
print("     eye-alone family, at full precision, and checked above against core_claims.json, the 26 per-condition")
print("     differences, the AG03 report and the legend quote.")
print()
print("UNRESOLVED")
print("  1. Legend cross-reference. The Extended Data Fig. 2 legend points to Extended Data Fig. 3 for the missing-field")
print("     rows in the old numbering. The new number of the missing-fields panels is not recorded in this folder.")
for name, pattern in (("SPEC_cbc.md", r"Extended Data Figure 3 was Extended Data Fig\. 4"),
                      ("SPEC_external.md", r"Extended Data Figure 4.*\n\n.*This was Extended Data Fig\. 5 in the old numbering")):
    other = ROOT / "spec" / name
    found = other.exists() and re.search(pattern, other.read_text(encoding="utf-8")) is not None
    print(f"     {name} {'gives' if found else 'no longer gives'} "
          f"{'Extended Data Fig. 3 to the old Extended Data Fig. 4' if name == 'SPEC_cbc.md' else 'Extended Data Fig. 4 to the old Extended Data Fig. 5'}"
          f"{'' if found else ' in the wording this check looks for, so reread it'}.")
print()
print(f"All {passed} checks passed.")
