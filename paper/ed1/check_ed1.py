"""Check Extended_Data_Figure_1.pptx against the source CSVs.

Panel a is a native grouped column chart in the SpiceMix bar style. Its bar
values, its 95% interval distances (the custom error bar caches and the
workbook columns that Edit Data shows) and its categories are compared with
ed1_single_vs_combined.csv exactly. The fills (open Single bars, light
modality fills on Combined bars), the thin dark outline on every bar, the
black whiskers and the boxed plot area are checked in the chart XML. The
printed value above each bar is compared with the CSV AUROC rounded half up
to three decimals, and its position is recomputed from the chart geometry
(above its own whisker, inside its own bar slot, clear of the BRAN line).
The BRAN embedding line is a shape, so its position is recomputed from the
chart frame, the pinned plot area and the axis limits stored in the chart,
and compared with ed1_bran_reference.csv. Panel b is read back from its XY
chart and compared with fig2_b_macro_gain_table.csv. The script also checks
that no text box prints a number the CSVs do not hold, that colors follow
the BRAN palette (no purple), that the colors stay apart under simulated
color vision deficiency, and that text stays on the slide without
overlapping. Prints FAILURES 0 when everything matches.
"""
import csv
import io
import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from pptx import Presentation

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "palette"))
import bran_pptx as B  # noqa: E402
from cvd_check import hex2rgb, lab, simulate  # noqa: E402
from build_ed1 import (CHART_A, CHART_B, FILL, INPUTS, MODALITY, BAR_PT, BRAN_PT, LABEL_PT,  # noqa: E402
                       LABEL_OFFSET)
from decimal import Decimal, ROUND_HALF_UP  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
PPTX = bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_1.pptx"
EMU = 36000  # per mm
C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
DML = "{http://schemas.openxmlformats.org/drawingml/2006/main}"

bad = 0


def report(ok, what):
    global bad
    bad += not ok
    print("ok      " if ok else "FAILURE ", what)


# Source values. The csv module gives Python floats with all 17 digits, and
# pandas with round_trip parsing must agree with it exactly.
rows = list(csv.DictReader(open(SRC / "ed1_single_vs_combined.csv")))
models = list(dict.fromkeys(r["model"] for r in rows))
val = {(r["model"], r["inputs"]): (float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])) for r in rows}
for m in models:
    for inp in INPUTS:
        report(sum(1 for r in rows if r["model"] == m and r["inputs"] == inp) == 1, f"one CSV row for {m} {inp}")
report(len(rows) == len(models) * len(INPUTS), f"{len(rows)} CSV rows, no extra inputs")
pdd = pd.read_csv(SRC / "ed1_single_vs_combined.csv", float_precision="round_trip")
report(all(val[(r.model, r.inputs)] == (r.auroc, r.ci_low, r.ci_high) for r in pdd.itertuples()),
       "pandas round_trip and csv module agree on every value")
bref = [r for r in csv.DictReader(open(SRC / "ed1_bran_reference.csv")) if r["model"] == "BRAN embedding"]
report(len(bref) == 1, "one BRAN embedding row in ed1_bran_reference.csv")
bran = float(bref[0]["auroc"])
gain = {r["modality_added"]: r for r in csv.DictReader(open(SRC / "fig2_b_macro_gain_table.csv"))}
ncond = {r["n_conditions"] for r in gain.values()}
report(len(ncond) == 1, f"one condition count in fig2_b_macro_gain_table.csv {sorted(ncond)}")
ncond = ncond.pop()

prs = Presentation(PPTX)
slide = prs.slides[0]
report(len(prs.slides) == 1, "one slide")
wmm, hmm = prs.slide_width / EMU, prs.slide_height / EMU
report(abs(wmm - 180) < 0.01 and hmm <= 170, f"slide {wmm:.1f} x {hmm:.1f} mm")

charts = [s for s in slide.shapes if getattr(s, "has_chart", False) and s.has_chart]
report(len(charts) == 2, "two charts (a and b)")
frame_a = [c for c in charts if c.name == CHART_A][0]
chart = frame_a.chart
frame_b = [c for c in charts if c.name == CHART_B][0]
chart_b = frame_b.chart
cs = chart._chartSpace

# Panel a
bar = cs.find(f".//{C}barChart")
report(bar is not None and len(cs.findall(f".//{C}scatterChart")) == 0, "panel a is a native bar chart")
report(bar.find(f"{C}barDir").get("val") == "col", "bars are vertical columns")
report(bar.find(f"{C}grouping").get("val") == "clustered", "bars are grouped (clustered)")
gap = float(bar.find(f"{C}gapWidth").get("val"))
ovl = bar.find(f"{C}overlap")
ovl = 0.0 if ovl is None else float(ovl.get("val"))
report(ovl == 0, f"bars within a group do not overlap ({ovl})")
cat_ax, val_ax = cs.find(f".//{C}catAx"), cs.find(f".//{C}valAx")
report(cat_ax.find(f"{C}scaling/{C}orientation").get("val") == "minMax",
       "categories run left to right in CSV order")
report(cat_ax.find(f"{C}crosses").get("val") == "autoZero",
       "category axis crosses at the value axis minimum, so bars start at 0.50")
report(cat_ax.find(f"{C}tickLblPos").get("val") == "none", "native category labels hidden (text boxes instead)")
vmin = float(val_ax.find(f"{C}scaling/{C}min").get("val"))
vmax = float(val_ax.find(f"{C}scaling/{C}max").get("val"))
report((vmin, vmax) == (0.5, 0.75), f"value axis {vmin} to {vmax}, bars start at chance")
report(all(vmin < v[1] and v[2] < vmax for v in val.values()) and vmin < bran < vmax,
       "every interval and the BRAN line fall inside the axis")
title = "".join(t.text for t in val_ax.find(f"{C}title").iter(f"{DML}t"))
report(title == f"Macro AUROC ({ncond} conditions)", f"axis title '{title}' with the CSV condition count")

series = list(chart.plots[0].series)
report([s.name for s in series] == INPUTS, f"series in order {[s.name for s in series]}")
blob = chart.part.chart_workbook.xlsx_part.blob
ws = openpyxl.load_workbook(io.BytesIO(blob), data_only=True).active


def wb_read(refstr):
    a, b = refstr.split("!")[1].replace("$", "").split(":")
    return [c.value for row in ws[a:b] for c in row]


def cache(el):
    return [float(v.text) for v in el.iter(f"{C}v")]


cats_cache = [v.text for v in series[0]._element.find(f"{C}cat").iter(f"{C}v")]
report(cats_cache == models, f"chart categories {cats_cache}")
report(wb_read(series[0]._element.find(f"{C}cat").find(f".//{C}f").text) == models, "workbook categories")
for ser in series:
    inp, el = ser.name, ser._element
    want_v = [val[(m, inp)][0] for m in models]
    want_minus = [val[(m, inp)][0] - val[(m, inp)][1] for m in models]
    want_plus = [val[(m, inp)][2] - val[(m, inp)][0] for m in models]
    report(list(ser.values) == want_v, f"{inp} bar values {list(ser.values)}")
    report(cache(el.find(f"{C}val")) == want_v, f"{inp} bar value cache")
    vref = el.find(f"{C}val").find(f".//{C}f").text
    report(wb_read(vref) == want_v, f"{inp} workbook values {vref}")
    hdr = ws[el.find(f"{C}tx").find(f".//{C}f").text.split("!")[1].replace("$", "")].value
    report(hdr == inp, f"{inp} workbook header")
    errs = el.findall(f"{C}errBars")
    report(len(errs) == 1, f"{inp} has one error bar set")
    eb = errs[0]
    report(eb.find(f"{C}errBarType").get("val") == "both" and eb.find(f"{C}errValType").get("val") == "cust",
           f"{inp} error bars are custom, both directions")
    for side, want in (("plus", want_plus), ("minus", want_minus)):
        part = eb.find(f"{C}{side}")
        report(cache(part) == want, f"{inp} {side} distances {cache(part)}")
        ref = part.find(f".//{C}f").text
        report(wb_read(ref) == want, f"{inp} workbook {side} distances {ref}")
        col = ref.split("!")[1].replace("$", "").split(":")[0]
        col = re.sub(r"\d", "", col)
        label = "upper" if side == "plus" else "lower"
        report(ws[f"{col}1"].value == f"{inp} {label} distance", f"{inp} workbook {side} header")
    clr = eb.find(f"{C}spPr/{DML}ln/{DML}solidFill/{DML}srgbClr").get("val")
    report(clr == B.INK, f"{inp} error bars black {clr}")
    # Fill and outline per bar. Single bars are open (white), Combined bars
    # take the light fill of the model's own modality. Every bar has the thin
    # dark outline. A point override wins over the series format.
    sfill = el.find(f"{C}spPr/{DML}solidFill/{DML}srgbClr").get("val")
    sln = el.find(f"{C}spPr/{DML}ln")
    report(sln.find(f"{DML}solidFill/{DML}srgbClr").get("val") == B.BAR_EDGE
           and int(sln.get("w")) == int(BAR_PT * 12700), f"{inp} series outline {B.BAR_EDGE} {BAR_PT} pt")
    for i, m in enumerate(models):
        dpt = [p for p in el.findall(f"{C}dPt") if p.find(f"{C}idx").get("val") == str(i)]
        want = B.WHITE if inp == "Single" else FILL[MODALITY[m]]
        ok = len(dpt) <= 1
        if ok:
            sp = dpt[0].find(f"{C}spPr") if dpt else el.find(f"{C}spPr")
            fill = sp.find(f"{DML}solidFill/{DML}srgbClr").get("val")
            ln_ = sp.find(f"{DML}ln")
            line = ln_.find(f"{DML}solidFill/{DML}srgbClr").get("val")
            ok = fill == want and line == B.BAR_EDGE and int(ln_.get("w")) == int(BAR_PT * 12700)
        report(ok, f"{m} {inp} bar fill {want} with {B.BAR_EDGE} outline")
    if inp == "Single":
        report(sfill == B.WHITE and not el.findall(f"{C}dPt"), "Single bars are all open (white, no overrides)")

# Pinned plot area in slide millimeters, from the chart itself.
ml = cs.find(f".//{C}plotArea/{C}layout/{C}manualLayout")
report(ml.find(f"{C}layoutTarget").get("val") == "inner", "plot area pinned to the inner box")
lx, ly, lw, lh = (float(ml.find(f"{C}{k}").get("val")) for k in ("x", "y", "w", "h"))
fx, fy, fw, fh = (v / EMU for v in (frame_a.left, frame_a.top, frame_a.width, frame_a.height))
px, py, pw, ph = fx + lx * fw, fy + ly * fh, lw * fw, lh * fh
pa_ln = cs.find(f".//{C}plotArea/{C}spPr/{DML}ln")
report(pa_ln is not None and pa_ln.find(f"{DML}solidFill/{DML}srgbClr") is not None
       and pa_ln.find(f"{DML}solidFill/{DML}srgbClr").get("val") == B.INK, "panel a plot area is boxed in black")


def y_of(v):
    """Slide y in mm of an AUROC value on panel a."""
    return py + (1 - (v - vmin) / (vmax - vmin)) * ph


n_cat, n_ser = len(models), len(INPUTS)
wc = pw / n_cat
bw = wc / (n_ser + gap / 100.0)


def bar_x(ci, si):
    """Slide x in mm of the center of one bar, from the chart's gap width."""
    return px + ci * wc + gap / 100.0 * bw / 2 + (si + 0.5) * bw

# BRAN embedding line, a shape at the CSV value across the plot height.
lines = [s for s in slide.shapes if s.name == "BRAN embedding line"]
report(len(lines) == 1, "one BRAN embedding line shape")
ln = lines[0]
want_y = y_of(bran)
by0, by1 = ln.begin_y / EMU, ln.end_y / EMU
report(abs(ln.begin_y - want_y * EMU) <= 1 and abs(ln.end_y - want_y * EMU) <= 1,
       f"BRAN line at y {by0:.4f} mm, expected {want_y:.4f} mm")
implied = vmin + (1 - (by0 - py) / ph) * (vmax - vmin)
report(abs(implied - bran) < 1e-6, f"BRAN line reads back as AUROC {implied:.7f} against {bran:.7f}")
x0_, x1_ = sorted((ln.begin_x / EMU, ln.end_x / EMU))
report(abs(x0_ - px) * EMU <= 1 and abs(x1_ - (px + pw)) * EMU <= 1, f"BRAN line spans the plot width {x0_:.2f} to {x1_:.2f} mm")
lclr = ln._element.find(f".//{DML}ln/{DML}solidFill/{DML}srgbClr").get("val")
report(lclr == B.BRAN_BAR, f"BRAN line slate {lclr}")
report(abs(ln.line.width.pt - BRAN_PT) < 1e-6, f"BRAN line {ln.line.width.pt} pt")
report(list(slide.shapes).index(ln) > list(slide.shapes).index(frame_a), "BRAN line drawn above the bars")
blab = [s for s in slide.shapes if s.name == "Label BRAN embedding"][0]
report(blab.text_frame.text == "BRAN embedding", "BRAN label text")
cy_ = (blab.top + blab.height / 2) / EMU
report(abs(cy_ - by0) < 0.2, f"BRAN label level with its line ({cy_:.2f} against {by0:.2f} mm)")
report(blab.left / EMU >= px + pw, "BRAN label sits just outside the right edge of the plot")
report(blab.left / EMU - (px + pw) < 2.0, "BRAN label close to the end of its line")

# Model labels centered under their groups.
for i, m in enumerate(models):
    lab_ = [s for s in slide.shapes if s.name == f"Label {m}"]
    ok = len(lab_) == 1 and lab_[0].text_frame.text == m
    if ok:
        cxx = (lab_[0].left + lab_[0].width / 2) / EMU
        want_xc = px + (i + 0.5) * pw / len(models)
        ok = abs(cxx - want_xc) < 0.05 and lab_[0].top / EMU >= py + ph
    report(ok, f"label for {m} centered under its group")

# Printed values above the bars. Text is the CSV AUROC rounded half up to
# three decimals (from the CSV text itself, not from the float), drawn at the
# size the build uses, centered on its bar, above its own whisker, inside the
# box and inside its bar slot, and clear of the BRAN embedding line.


def half_up3(txt):
    return format(Decimal(txt).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP), "f")


csv_txt = {(r["model"], r["inputs"]): r for r in rows}
line_half = BRAN_PT * 0.3528 / 2
value_boxes = [s for s in slide.shapes if s.name.startswith("Value ")
               and s.name.split(" ", 2)[1] in INPUTS]
report(len(value_boxes) == len(models) * len(INPUTS), f"{len(value_boxes)} printed values in panel a, one per bar")
printed_a = set()
for si, inp in enumerate(INPUTS):
    for ci, m in enumerate(models):
        box = [s for s in slide.shapes if s.name == f"Value {inp} {m}"]
        if len(box) != 1:
            report(False, f"one printed value for {m} {inp}")
            continue
        box = box[0]
        r = csv_txt[(m, inp)]
        want_t = half_up3(r["auroc"])
        got_t = box.text_frame.text
        printed_a.add(want_t)
        report(got_t == want_t, f"{m} {inp} printed value '{got_t}' against CSV {r['auroc']}")
        sizes = {run.font.size.pt for p in box.text_frame.paragraphs for run in p.runs}
        report(sizes == {LABEL_PT}, f"{m} {inp} printed value at {sorted(sizes)} pt")
        x0, y0 = box.left / EMU, box.top / EMU
        x1, y1 = x0 + box.width / EMU, y0 + box.height / EMU
        report(abs((x0 + x1) / 2 - bar_x(ci, si)) < 0.05, f"{m} {inp} printed value centered on its bar")
        report(bar_x(ci, si) - bw / 2 <= x0 and x1 <= bar_x(ci, si) + bw / 2,
               f"{m} {inp} printed value inside its bar slot ({x1 - x0:.2f} of {bw:.2f} mm)")
        top_whisker = y_of(float(r["ci_high"]))
        report(abs(y1 - (top_whisker - LABEL_OFFSET)) < 0.01 and y1 < top_whisker,
               f"{m} {inp} printed value {LABEL_OFFSET} mm above its whisker")
        report(y0 >= py, f"{m} {inp} printed value inside the box")
        clear = y1 <= by0 - line_half or y0 >= by0 + line_half
        report(clear, f"{m} {inp} printed value clear of the BRAN line ({y0:.2f} to {y1:.2f}, line {by0:.2f} mm)")

# Panel b plot box spans the same width as panel a.
mlb = frame_b.chart._chartSpace.find(f".//{C}plotArea/{C}layout/{C}manualLayout")
blx, blw = (float(mlb.find(f"{C}{k}").get("val")) for k in ("x", "w"))
bpx, bpw = frame_b.left / EMU + blx * frame_b.width / EMU, blw * frame_b.width / EMU
report(abs(bpx - px) < 0.01 and abs(bpw - pw) < 0.01, f"panel b plot {bpx:.2f}+{bpw:.2f} aligned with panel a {px:.2f}+{pw:.2f} mm")

# Legend swatches, each with the thin dark bar outline.
swatch = {"Retina": B.EYE_FILL, "Clinical values": B.BLOOD_FILL, "Single": B.WHITE,
          "Combined swatch retina": B.EYE_FILL, "Combined swatch clinical": B.BLOOD_FILL}
for k, col in swatch.items():
    nm = f"Legend {k}" if k.startswith("Combined") else f"Legend {k} swatch"
    s = [x for x in slide.shapes if x.name == nm]
    ok = len(s) == 1 and s[0].fill.fore_color.rgb == B.rgb(col) and s[0].line.color.rgb == B.rgb(B.BAR_EDGE)
    report(ok, f"legend swatch {k} is {col} with a {B.BAR_EDGE} outline")
sw_r = [x for x in slide.shapes if x.name == "Legend Combined swatch retina"][0]
sw_c = [x for x in slide.shapes if x.name == "Legend Combined swatch clinical"][0]
report(sw_r.left + sw_r.width == sw_c.left and sw_r.top == sw_c.top, "Combined legend halves sit side by side")

# Colors across the slide and both charts.
allowed = {B.EYE, B.BLOOD, B.MIDGRAY, B.INK, B.WHITE, B.EYE_FILL, B.BLOOD_FILL, B.BRAN_BAR, B.BAR_EDGE}
xml = slide.part.blob.decode() + chart.part.blob.decode() + chart_b.part.blob.decode()
used = set(re.findall(r'srgbClr val="([0-9A-Fa-f]{6})"', xml))
report(used <= allowed, f"only palette colors used {sorted(used)}")

# Color vision deficiency. Every pair of data colors stays apart (CIE76 delta E).
data_cols = {"eye": B.EYE, "blood": B.BLOOD, "eye fill": B.EYE_FILL, "blood fill": B.BLOOD_FILL,
             "BRAN line": B.BRAN_BAR, "open bar": B.WHITE}
for kind in ["normal", "protanopia", "deuteranopia", "tritanopia"]:
    labs = {k: lab(simulate(hex2rgb(v), kind)) for k, v in data_cols.items()}
    keys = list(labs)
    dmin, pair = min((float(np.linalg.norm(labs[a] - labs[b])), f"{a} vs {b}")
                     for i, a in enumerate(keys) for b in keys[i + 1:])
    report(dmin >= 20, f"{kind} closest pair {pair} delta E {dmin:.0f}")

# Panel b
from decimal import Decimal as _D, ROUND_HALF_UP as _HU


def _f3(v):
    q = _D(v.lstrip("-")).quantize(_D("0.001"), rounding=_HU)
    return "0.000" if q == 0 else ("+" if not v.startswith("-") else "-") + format(q, "f")


sb = {}
for ser in chart_b.plots[0].series:
    el = ser._element
    sb[ser.name] = ([float(v.text) for v in el.find(".//{*}xVal").iter("{*}v")],
                    [float(v.text) for v in el.find(".//{*}yVal").iter("{*}v")])
for name in ["Retina added", "Clinical added"]:
    r = gain[name]
    report(sb[name][0] == [float(r["mean_paired_auroc_difference"])], f"b {name} estimate")
    report(sb[f"{name} 95% CI"][0] == [float(r["ci95_low"]), float(r["ci95_high"])], f"b {name} interval")
# Panel b workbook, what Edit Data shows, against its chart caches.
ws_b = openpyxl.load_workbook(io.BytesIO(chart_b.part.chart_workbook.xlsx_part.blob), data_only=True).active
for ser in chart_b.plots[0].series:
    el = ser._element
    got_b = []
    for tag in ("xVal", "yVal"):
        a, b_ = el.find(f"{C}{tag}").find(f".//{C}f").text.split("!")[1].replace("$", "").split(":")
        got_b.append([c.value for row in ws_b[a:b_] for c in row])
    report(tuple(got_b) == sb[ser.name], f"b workbook {ser.name}")
want_text = {f'{_f3(r["mean_paired_auroc_difference"])} ({_f3(r["ci95_low"])} to {_f3(r["ci95_high"])})' for r in gain.values()}
got_text = {s.text_frame.text for s in slide.shapes if s.has_text_frame}
report(want_text <= got_text, f"b printed values {sorted(want_text)}")
for name in ["Retina added", "Clinical added"]:
    r = gain[name]
    box = [s for s in slide.shapes if s.name == f"Value {name}"]
    want_b = f'{_f3(r["mean_paired_auroc_difference"])} ({_f3(r["ci95_low"])} to {_f3(r["ci95_high"])})'
    report(len(box) == 1 and box[0].text_frame.text == want_b, f"b {name} printed '{want_b}'")
    report(len(box) == 1 and box[0].left / EMU >= bpx + bpw, f"b {name} printed value right of the plot")

# Text
# No printed number unless it comes from a CSV, formatted as drawn.
texts = [s for s in slide.shapes if s.has_text_frame and s.text_frame.text.strip()]
allowed_nums = set(printed_a)
for t in want_text:
    allowed_nums |= set(re.findall(r"[\u2212-]?\d+(?:[.,]\d+)*", t))
names = sorted(models + ["BRAN embedding"], key=len, reverse=True)
for s in texts:
    t = s.text_frame.text
    stripped = t
    for n in names:
        stripped = stripped.replace(n, "")
    nums = re.findall(r"[\u2212-]?\d+(?:[.,]\d+)*", stripped)
    report(all(n in allowed_nums for n in nums), f"text '{t}' numbers {nums}")
labels = {s.text_frame.text for s in texts}
report("BRAN embedding" in labels, "label for the BRAN embedding line")
report(not any("purple" in t.lower() for t in labels | {title}), "no text names purple")

# Fonts and placement.
for s in texts:
    for p in s.text_frame.paragraphs:
        for r in p.runs:
            ok = r.font.name == "Arial" and r.font.size.pt in (LABEL_PT, 6, 7, 8)
            if not ok:
                report(False, f"font in '{s.text_frame.text}' {r.font.name} {r.font.size.pt}")
boxes = []
for s in texts:
    x0, y0 = s.left / EMU, s.top / EMU
    w = B.text_width(s.text_frame.text)
    x1, y1 = x0 + s.width / EMU, y0 + s.height / EMU
    report(x0 >= 0 and y0 >= 0 and x1 <= wmm and y1 <= hmm, f"'{s.text_frame.text}' on the slide")
    sz = max(r.font.size.pt for p in s.text_frame.paragraphs for r in p.runs)
    bold = any(r.font.bold for p in s.text_frame.paragraphs for r in p.runs)
    w = B.text_width(s.text_frame.text, sz, bold)
    report(w <= s.width / EMU + 0.01, f"'{s.text_frame.text}' fits its box without wrapping")
    report(s.text_frame.word_wrap is False, f"'{s.text_frame.text}' set not to wrap")
    boxes.append((s.text_frame.text, x0, y0, x1, y1))
for i, a in enumerate(boxes):
    for b in boxes[i + 1:]:
        overlap = a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]
        if overlap:
            report(False, f"text boxes overlap '{a[0]}' and '{b[0]}'")
report(True, f"{len(boxes)} text boxes checked for overlap")
# Legend and labels stay outside the plot area of panel a. Only the printed
# bar values sit inside it.
value_ids = {id(s._element) for s in value_boxes}
for s, (t, x0, y0, x1, y1) in zip(texts, boxes):
    inside = x0 < px + pw and px < x1 and y0 < py + ph and py < y1
    if inside and id(s._element) not in value_ids:
        report(False, f"text '{t}' sits inside the panel a plot")
report(True, "no text other than bar values inside the panel a plot")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
