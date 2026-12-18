"""Check that every value drawn or printed in Extended_Data_Figure_4.pptx
equals the source CSVs.

The upper plots of b to d are native bar charts. Their bar values, category
names, error bar distances (from the c:errBars caches) and the embedded
workbook that Edit Data opens are read back and compared with the CSVs
exactly. Their SpiceMix styling is checked too (slate BRAN bars, light gray
comparators fitted on raw measurements, open baselines, the dark outline on
every bar, black error bars, a boxed plot area), and each printed value label
is compared with its CSV value written as a string and rounded half up to
three decimals with the decimal module, independently of the build. The
lower plots are XY charts whose series are read back from the chart XML
caches and from the embedded workbooks and compared exactly. Text
boxes are compared with the CSV strings and numbers formatted as the build
formats them, and every number printed anywhere on the slide must come from a
CSV. CSVs are read with all 17 significant digits.

Every picture must be a Font Awesome Free icon or one of the three BioRender
cohort icons of panel a, and a BioRender picture passes only when its embedded
bytes equal the cut-out file that icons/biorender/crop_people.py writes. The
BioRender icons are expected when all three cut-outs exist and BRAN_BIORENDER
is not 0, as in the build. Their place, size and aspect ratio are checked too.
"""
import hashlib
import io
import os
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import openpyxl
import pandas as pd
from pptx import Presentation
from pptx.enum.chart import XL_CHART_TYPE
from pptx.oxml.ns import qn
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
SRC = bran_paper_config.SOURCE_DATA
PPTX = Path(sys.argv[1]) if len(sys.argv) > 1 else bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_4.pptx"
FILES = {"b": "external_b_knhanes_macro_auroc.csv",
         "c": "external_c_inspire_mortality_auroc.csv",
         "d": "external_d_hirid_hemoglobin_mae.csv"}
RAW_FITTED = {"Gradient boosting", "Raw logistic", "Blood tests + context", "Raw inputs + ridge"}
BASELINE = {"Context", "AI-READI median", "Local median"}
SHARED, MIDGRAY, GRAY, WHITE, INK = "222222", "7F7F7F", "B0B0B0", "FFFFFF", "000000"
# SpiceMix bar colors of bran_pptx (BRAN_BAR, GRAY_FILL, BAR_EDGE), typed here
# so that a change in the toolkit shows up as a failure.
BRAN_BAR, GRAY_FILL, BAR_EDGE = "3A4150", "CDD1D8", "22262E"
VAL_PT = 5.5
# Layout constants of the build (axis range and tick step of each upper plot).
UPPER_X = {"b": (0.5, 0.8, 0.1), "c": (0.5, 1.0, 0.1), "d": (0.0, 4.0, 1.0)}
COL = {"b": 0.0, "c": 60.0, "d": 120.0}


def read_csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def three_decimals_from_text(s):
    """CSV text rounded half up to three decimals."""
    return str(Decimal(s).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def csv_text(path):
    """The CSV as written, every cell a string."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)

bad = 0


def report(ok, what):
    global bad
    bad += not ok
    print("ok      " if ok else "MISMATCH", what)


prs = Presentation(PPTX)
slide = prs.slides[0]
chart_shapes = {s.name: s for s in slide.shapes if getattr(s, "has_chart", False) and s.has_chart}
charts = {k: v.chart for k, v in chart_shapes.items()}


def series(chart):
    """Map each series name to (xs, ys, marker symbol, marker fill, c:order) from the chart XML."""
    out = {}
    for el in chart._chartSpace.findall(".//" + qn("c:ser")):
        name = el.find(qn("c:tx")).find(".//" + qn("c:v")).text
        xs = [float(v.text) for v in el.find(qn("c:xVal")).iter(qn("c:v"))]
        ys = [float(v.text) for v in el.find(qn("c:yVal")).iter(qn("c:v"))]
        mk = el.find(qn("c:marker"))
        sym = mk.find(qn("c:symbol")).get("val") if mk is not None else None
        fill = None
        if mk is not None and mk.find(qn("c:spPr")) is not None:
            c = mk.find(qn("c:spPr")).find(qn("a:solidFill"))
            fill = c.find(qn("a:srgbClr")).get("val") if c is not None else None
        out[name] = (xs, ys, sym, fill, int(el.find(qn("c:order")).get("val")))
    return out


def workbook(chart):
    """Map each series name to (xs, ys) from the embedded workbook that Edit Data shows."""
    wb = openpyxl.load_workbook(io.BytesIO(chart.part.chart_workbook.xlsx_part.blob))
    ws = wb["Sheet1"]
    cols = list(ws.iter_cols(values_only=True))
    out = {}
    for i in range(0, len(cols), 2):
        head = cols[i + 1][0]
        xs = [v for v in cols[i][1:] if v is not None]
        ys = [v for v in cols[i + 1][1:] if v is not None]
        out[head] = (xs, ys)
    return out


def check_chart(chart_name, rows):
    """Lower plot. Paired differences as XY series with 95% interval lines."""
    ch = charts[chart_name]
    s, w = series(ch), workbook(ch)
    for r in rows.itertuples():
        for nm, want in ((r.label, [r.estimate]), (f"{r.label} 95% CI", [r.ci95_low, r.ci95_high])):
            report(nm in s and s[nm][0] == want, f"{chart_name} | {nm} chart cache x")
            report(nm in w and w[nm][0] == want, f"{chart_name} | {nm} Edit Data x")
            report(nm in s and nm in w and s[nm][1] == w[nm][1], f"{chart_name} | {nm} y cache equals Edit Data")
        xs, ys, sym, fill, order = s[r.label]
        report((sym, fill) == ("circle", SHARED) and bool(r.is_bran), f"{chart_name} | {r.label} BRAN marker")
        center = f"{r.label} open center"
        is_open = r.interval_vs_zero == "includes zero"
        report((center in s) == is_open, f"{chart_name} | {r.label} open marker iff interval includes zero "
               f"({r.interval_vs_zero})")
        if is_open:
            cx, cy, csym, cfill, corder = s[center]
            report(cx == [r.estimate] and cy == ys and cfill == WHITE, f"{chart_name} | {center} value")
            report(w.get(center, (None,))[0] == [r.estimate], f"{chart_name} | {center} Edit Data x")
            report(corder == order + 1, f"{chart_name} | {center} drawn over its marker in PowerPoint")
    # No series without a CSV row behind it.
    allowed = set(rows.label) | {f"{v} 95% CI" for v in rows.label} | {f"{v} open center" for v in rows.label}
    allowed |= {"Zero", "Noninferiority margin"}
    extra = set(s) - allowed
    report(not extra, f"{chart_name} | no unexpected series {sorted(extra)}")
    return s, w


def frame_mm(shape):
    return tuple(Emu(v).mm for v in (shape.left, shape.top, shape.width, shape.height))


def plot_box(chart_name):
    """Slide position in mm of the pinned inner plot area of a chart."""
    shp = chart_shapes[chart_name]
    ml = shp.chart._chartSpace.find(".//" + qn("c:plotArea")).find(qn("c:layout")).find(qn("c:manualLayout"))
    lx, ly, lw, lh = (float(ml.find(qn(t)).get("val")) for t in ("c:x", "c:y", "c:w", "c:h"))
    fx, fy, fw, fh = frame_mm(shp)
    return fx + lx * fw, fy + ly * fh, lw * fw, lh * fh


def cache(numref_parent):
    """Map point index to float from a c:numCache, skipping absent points."""
    nc = numref_parent.find(qn("c:numRef")).find(qn("c:numCache"))
    return {int(pt.get("idx")): float(pt.find(qn("c:v")).text) for pt in nc.findall(qn("c:pt"))}


def ref(numref_parent):
    return numref_parent.find(qn("c:numRef")).find(qn("c:f")).text


def slots_for(key, up):
    """Bar chart rows top to bottom. Panel d has an empty slot for each group heading."""
    out, prev = [], None
    for r in up.itertuples():
        if key == "d" and r.group != prev:
            out.append((r.group, None))
            prev = r.group
        out.append((r.label, r))
    return out


def check_bars(key, up):
    """Upper plot. One native horizontal bar series with custom error bars."""
    name = f"Panel {key} estimates"
    ch = charts[name]
    cs = ch._chartSpace
    slots = slots_for(key, up)
    n = len(slots)
    report(ch.chart_type == XL_CHART_TYPE.BAR_CLUSTERED, f"{name} | native clustered bar chart ({ch.chart_type})")
    report(cs.find(".//" + qn("c:barDir")).get("val") == "bar", f"{name} | bars are horizontal")
    report(len(ch.plots) == 1 and len(ch.plots[0].series) == 1, f"{name} | one plot with one bar series")
    ser = ch.plots[0].series[0]
    report(ser.name == up.axis_label.iloc[0], f"{name} | series name {ser.name}")
    cats = list(ch.plots[0].categories)
    report(cats == [c for c, _ in slots], f"{name} | categories top to bottom {cats}")
    vals = list(ser.values)
    sel = cs.find(".//" + qn("c:ser"))
    eb = sel.find(qn("c:errBars"))
    report(eb is not None and eb.find(qn("c:errValType")).get("val") == "cust"
           and eb.find(qn("c:errBarType")).get("val") == "both", f"{name} | custom two-sided error bars")
    plus, minus = cache(eb.find(qn("c:plus"))), cache(eb.find(qn("c:minus")))
    ecol = eb.find(qn("c:spPr")).find(".//" + qn("a:srgbClr")).get("val")
    report(ecol == INK, f"{name} | error bars black ({ecol})")
    # Workbook that Edit Data opens.
    wb = openpyxl.load_workbook(io.BytesIO(ch.part.chart_workbook.xlsx_part.blob))
    rows = list(wb["Sheet1"].iter_rows(values_only=True))
    head = up.axis_label.iloc[0]
    report(rows[0] == ("Category", head, f"{head} lower distance", f"{head} upper distance"),
           f"{name} | Edit Data header {rows[0]}")
    report(len(rows) == n + 1, f"{name} | Edit Data has {len(rows) - 1} rows for {n} slots")
    report(ref(sel.find(qn("c:val"))) == f"Sheet1!$B$2:$B${n + 1}"
           and sel.find(qn("c:cat")).find(".//" + qn("c:f")).text == f"Sheet1!$A$2:$A${n + 1}"
           and ref(eb.find(qn("c:minus"))) == f"Sheet1!$C$2:$C${n + 1}"
           and ref(eb.find(qn("c:plus"))) == f"Sheet1!$D$2:$D${n + 1}",
           f"{name} | bars and error bars point at the Edit Data columns")
    # Bar fills by comparator class and bar outlines, from c:dPt.
    fills, edges = {}, {}
    for dpt in sel.findall(qn("c:dPt")):
        sp = dpt.find(qn("c:spPr"))
        fills[int(dpt.find(qn("c:idx")).get("val"))] = sp.find(
            qn("a:solidFill")).find(qn("a:srgbClr")).get("val")
        ln = sp.find(qn("a:ln"))
        edges[int(dpt.find(qn("c:idx")).get("val"))] = (
            ln.find(qn("a:solidFill")).find(qn("a:srgbClr")).get("val"), int(ln.get("w")))
    for idx, (cat, r) in enumerate(slots):
        wrow = rows[idx + 1] if idx + 1 < len(rows) else (None,) * 4
        if r is None:
            report(vals[idx] is None and idx not in plus and idx not in minus and idx not in fills,
                   f"{name} | heading slot {cat} has no bar and no error bar")
            report(wrow == (cat, None, None, None), f"{name} | heading slot {cat} blank in Edit Data {wrow}")
            continue
        lo_d, hi_d = r.estimate - r.ci95_low, r.ci95_high - r.estimate
        report(vals[idx] == r.estimate, f"{name} | {cat} bar value {vals[idx]!r}")
        report(minus.get(idx) == lo_d and plus.get(idx) == hi_d, f"{name} | {cat} error bar distances")
        report(abs(r.estimate - minus.get(idx, 9) - r.ci95_low) < 1e-12
               and abs(r.estimate + plus.get(idx, 9) - r.ci95_high) < 1e-12,
               f"{name} | {cat} error bar ends at {r.ci95_low!r} and {r.ci95_high!r}")
        report(wrow == (cat, r.estimate, lo_d, hi_d), f"{name} | {cat} Edit Data row {wrow}")
        if r.is_bran:
            want = BRAN_BAR
        elif r.label in RAW_FITTED:
            want = GRAY_FILL
        elif r.label in BASELINE:
            want = WHITE
        else:
            want = None
        report(fills.get(idx) == want, f"{name} | {cat} bar color {fills.get(idx)} (want {want})")
        # Thin dark outline on every bar, 0.5 pt, and 0.75 pt on open bars.
        want_edge = (BAR_EDGE, 9525 if want == WHITE else 6350)
        report(edges.get(idx) == want_edge, f"{name} | {cat} bar outline {edges.get(idx)} (want {want_edge})")
    report(set(plus) == set(minus) == {i for i, (_, r) in enumerate(slots) if r is not None},
           f"{name} | an error bar on every data row and nowhere else")
    pa_ln = cs.find(qn("c:chart")).find(qn("c:plotArea")).find(qn("c:spPr")).find(qn("a:ln"))
    frame_col = pa_ln.find(qn("a:solidFill"))
    report(frame_col is not None and frame_col.find(qn("a:srgbClr")).get("val") == INK,
           f"{name} | plot area boxed with a black frame")
    gw = int(cs.find(".//" + qn("c:gapWidth")).get("val"))
    dba = cs.find(".//" + qn("c:dispBlanksAs"))
    report(dba is not None and dba.get("val") == "gap", f"{name} | empty heading rows drawn as gaps")
    # Axes. Bars start at the axis minimum.
    vmin, vmax, major = UPPER_X[key]
    va, ca = ch.value_axis, ch.category_axis
    report((va.minimum_scale, va.maximum_scale, va.major_unit) == (vmin, vmax, major),
           f"{name} | value axis {va.minimum_scale} to {va.maximum_scale} step {va.major_unit}")
    cax = cs.find(".//" + qn("c:catAx"))
    report(cax.find(qn("c:crosses")).get("val") == "autoZero" and vmin >= 0,
           f"{name} | bars start at the axis minimum {vmin}")
    report(cs.find(".//" + qn("c:valAx")).find(qn("c:crosses")).get("val") == "max" and ca.reverse_order,
           f"{name} | first row on top, value axis at the bottom")
    report(cax.find(qn("c:tickLblPos")).get("val") == "none", f"{name} | category names drawn as text boxes")
    # Value axes of the upper and lower plots line up.
    pu, pl = plot_box(name), plot_box(f"Panel {key} paired differences")
    report(abs(pu[0] - pl[0]) < 0.01 and abs(pu[2] - pl[2]) < 0.01, f"Panel {key} upper and lower plots aligned")
    thick = pu[3] / n / (1 + gw / 100)
    report(thick >= 2.4, f"{name} | bars {thick:.2f} mm thick, room for a value label inside")
    return slots, pu, thick


data = {k: read_csv(SRC / f) for k, f in FILES.items()}
text_data = {k: csv_text(SRC / f) for k, f in FILES.items()}
bar_layout = {}
for key, df in data.items():
    up = df[df.subplot != "paired_difference"].sort_values("row_order")
    lo = df[df.subplot == "paired_difference"].sort_values("row_order")
    bar_layout[key] = check_bars(key, up)
    s, w = check_chart(f"Panel {key} paired differences", lo)
    report(s["Zero"][0] == [0.0, 0.0] and w["Zero"][0] == [0.0, 0.0], f"Panel {key} zero line at 0")
    margins = lo.noninferiority_margin.dropna() if "noninferiority_margin" in lo else pd.Series(dtype=float)
    if len(margins):
        m = float(margins.iloc[0])
        mx, my = s["Noninferiority margin"][0], s["Noninferiority margin"][1]
        gb = lo[lo.noninferiority_margin.notna()].iloc[0].label
        report(mx == [m, m] and w["Noninferiority margin"][0] == [m, m], f"Panel {key} margin at {m}")
        report(abs(sum(my) / 2 - s[gb][1][0]) < 1e-9 and len(margins) == 1,
               f"Panel {key} margin beside {gb} only")
    else:
        report("Noninferiority margin" not in s, f"Panel {key} has no margin line")

# Text


def iter_shapes(shapes):
    for sh in shapes:
        if sh.shape_type == 6:  # group
            yield from iter_shapes(sh.shapes)
        else:
            yield sh


texts = {}
for sh in iter_shapes(slide.shapes):
    if sh.has_text_frame and sh.text_frame.text.strip():
        texts[sh.name] = sh.text_frame.text.replace("\v", "\n")


def flat(t):
    return t.replace("\n", " ")


for key, df in data.items():
    report(texts.get(f"Panel {key}") == f"{key}  {df.panel_title.iloc[0]}", f"Panel {key} title")
    up = df[df.subplot != "paired_difference"]
    lo = df[df.subplot == "paired_difference"]
    for lab in df.label:
        report(flat(texts.get(f"Label {lab}", "")) == lab, f"Panel {key} row label {lab}")
    got = sorted(t for sh in iter_shapes(slide.shapes) if sh.name == f"Panel {key} axis title"
                 for t in [sh.text_frame.text])
    want = sorted([up.axis_label.iloc[0], f"{lo.axis_label.iloc[0]}\n({lo.difference_definition.iloc[0]})"])
    report(got == want, f"Panel {key} axis titles {got}")
    report(texts.get(f"Cohort {df.cohort.iloc[0]}") == df.cohort.iloc[0], f"Panel a cohort {df.cohort.iloc[0]}")

d = data["d"]
groups = list(dict.fromkeys(d[d.subplot == "mae"].group))
for g in groups:
    report(texts.get(f"Group {g}") == g, f"Panel d group heading {g}")
bias = d.bias_g_dl.dropna()
report(len(bias) == 1 and texts.get("Bias annotation") == f"bias {bias.iloc[0]:+.2f} g/dL",
       f"Panel d bias annotation {texts.get('Bias annotation')}")
report(d.loc[d.bias_g_dl.notna(), "label"].iloc[0] == "BRAN"
       and d.loc[d.bias_g_dl.notna(), "group"].iloc[0] == "Direct use", "Panel d bias belongs to the direct-use BRAN row")
bias_boxes = [sh for sh in iter_shapes(slide.shapes) if sh.name == "Bias annotation"]
report(len(bias_boxes) == 1, "one bias annotation")
bias_box = bias_boxes[0]
mid = lambda sh: Emu(sh.top).mm + Emu(sh.height).mm / 2

# Row labels, group headings and the bias annotation sit on their bars.
for key, (slots, (px, py, pw, ph), _) in bar_layout.items():
    n = len(slots)
    center = lambda i: py + (i + 0.5) * ph / n
    for idx, (cat, r) in enumerate(slots):
        nm = f"Label {cat}" if r is not None else f"Group {cat}"
        boxes = [sh for sh in iter_shapes(slide.shapes) if sh.name == nm
                 and COL[key] <= Emu(sh.left).mm < COL[key] + 60 and py <= mid(sh) <= py + ph]
        ok = len(boxes) == 1 and abs(mid(boxes[0]) - center(idx)) < 0.15
        if ok and r is not None:
            ok = Emu(boxes[0].left).mm + Emu(boxes[0].width).mm <= px          # label left of the plot
        elif ok:
            ok = Emu(boxes[0].left).mm > px                                     # heading inside the plot
        report(ok, f"Panel {key} {nm} centered on bar slot {idx}")
# The bias annotation sits in the empty Direct use heading row, right of the
# heading, inside the boxed plot and over the end of the direct-use BRAN bar,
# which is the first row under that heading.
vmin, vmax, _ = UPPER_X["d"]
slots_d, (px, py, pw, ph), _ = bar_layout["d"]
n_d = len(slots_d)
bran_i = [i for i, (_, r) in enumerate(slots_d) if r is not None and pd.notna(r.bias_g_dl)][0]
bran_row = slots_d[bran_i][1]
head_i = [i for i, (c, r) in enumerate(slots_d) if r is None and c == bran_row.group][0]
report(bran_i == head_i + 1, f"Panel d biased BRAN row directly under its {bran_row.group} heading")
x_est = px + (bran_row.estimate - vmin) / (vmax - vmin) * pw
left, right = Emu(bias_box.left).mm, Emu(bias_box.left).mm + Emu(bias_box.width).mm
head_box = [sh for sh in iter_shapes(slide.shapes) if sh.name == f"Group {bran_row.group}"][0]
head_right = Emu(head_box.left).mm + Emu(head_box.width).mm
report(abs(mid(bias_box) - (py + (head_i + 0.5) * ph / n_d)) < 0.15,
       f"Panel d bias annotation centered on the {bran_row.group} heading row")
report(left > head_right + 1.0 and right <= px + pw - 0.5,
       f"Panel d bias annotation right of the heading ({left:.2f} > {head_right:.2f} mm) "
       f"and inside the frame (right edge {right:.2f} <= {px + pw - 0.5:.2f} mm)")
report(left <= x_est <= right, f"Panel d bias annotation over the end of the BRAN bar ({x_est:.2f} mm)")
bias_run_cols = {r.font.color.rgb for p in bias_box.text_frame.paragraphs for r in p.runs}
report({str(c) for c in bias_run_cols} == {SHARED}, "Panel d bias annotation near-black")

# Value labels. One per data row, the CSV estimate rounded half up to three
# decimals, inside its bar next to the axis and clear of the bar end and the
# lower whisker, white and bold on BRAN bars and black on the others.
value_strings = set()
value_boxes = [sh for sh in iter_shapes(slide.shapes) if sh.name.startswith("Value ")]
n_rows = 0
for key, (slots, (px, py, pw, ph), thick) in bar_layout.items():
    vmin, vmax, _ = UPPER_X[key]
    to_x = lambda v: px + (v - vmin) / (vmax - vmin) * pw
    n = len(slots)
    tdf = text_data[key]
    tdf = tdf[tdf.subplot != "paired_difference"]
    for idx, (cat, r) in enumerate(slots):
        if r is None:
            continue
        n_rows += 1
        nm = f"Value {r.axis_label} {r.label}"
        boxes = [sh for sh in value_boxes if sh.name == nm]
        report(len(boxes) == 1, f"Panel {key} {nm} exists once")
        if len(boxes) != 1:
            continue
        bx = boxes[0]
        raw = tdf.loc[tdf.label == r.label, "estimate"]
        want = three_decimals_from_text(raw.iloc[0]) if len(raw) == 1 else None
        value_strings.add(want)
        got = bx.text_frame.text
        report(got == want, f"Panel {key} {nm} prints {got!r} (CSV {raw.iloc[0]} rounded half up {want!r})")
        runs = [rr for p in bx.text_frame.paragraphs for rr in p.runs]
        report(all(bool(rr.font.bold) == bool(r.is_bran) for rr in runs), f"Panel {key} {nm} bold iff BRAN")
        want_col = WHITE if r.is_bran else INK
        report(all(str(rr.font.color.rgb) == want_col for rr in runs), f"Panel {key} {nm} color {want_col}")
        report(all(rr.font.size and rr.font.size.pt == VAL_PT for rr in runs), f"Panel {key} {nm} size {VAL_PT} pt")
        report(bx.text_frame.word_wrap is False, f"Panel {key} {nm} does not wrap")
        bl, bw_ = Emu(bx.left).mm, Emu(bx.width).mm
        c = py + (idx + 0.5) * ph / n
        room = min(to_x(r.estimate), to_x(r.ci95_low)) - 0.3
        report(abs(mid(bx) - c) < 0.3 and bl >= px + 0.3 and bl + bw_ <= room,
               f"Panel {key} {nm} inside its bar (left {bl:.2f} >= {px + 0.3:.2f}, right {bl + bw_:.2f} <= "
               f"{room:.2f} mm, center offset {mid(bx) - c:+.2f} mm)")
report(len(value_boxes) == n_rows, f"{len(value_boxes)} value labels for {n_rows} bars")

# No two text boxes inside an upper plot overlap (value labels, group
# headings and the bias annotation).
for key, (slots, (px, py, pw, ph), _) in bar_layout.items():
    inside = [sh for sh in iter_shapes(slide.shapes) if sh.has_text_frame and sh.text_frame.text.strip()
              and px - 0.01 <= Emu(sh.left).mm and Emu(sh.left).mm + Emu(sh.width).mm <= px + pw + 0.01
              and py - 0.01 <= Emu(sh.top).mm and Emu(sh.top).mm + Emu(sh.height).mm <= py + ph + 0.01]
    rects = [(sh.name, Emu(sh.left).mm, Emu(sh.top).mm, Emu(sh.left).mm + Emu(sh.width).mm,
              Emu(sh.top).mm + Emu(sh.height).mm) for sh in inside]
    clash = [(a[0], b[0]) for i, a in enumerate(rects) for b in rects[i + 1:]
             if a[1] < b[3] - 0.05 and b[1] < a[3] - 0.05 and a[2] < b[4] - 0.05 and b[2] < a[4] - 0.05]
    report(not clash, f"Panel {key} {len(rects)} text boxes inside the plot, no overlaps {clash}")

# Every number printed on the slide must come from a CSV string or value.
allowed = set()
for df in data.values():
    for col in ("panel_title", "cohort", "label", "axis_label", "difference_definition"):
        for v in df[col].dropna().astype(str):
            allowed |= set(re.findall(r"\d+(?:\.\d+)?", v))
allowed.add(f"{bias.iloc[0]:+.2f}".lstrip("+"))
allowed |= value_strings
everything = " ".join(texts.values())
nums = set(re.findall(r"\d+(?:[.,]\d+)?", everything))
report(nums <= allowed, f"every printed number is sourced {sorted(nums)} (unsourced {sorted(nums - allowed)})")
for banned in ("haemoglobin", "Haemoglobin", "checkpoint", "fold 0", "8,960", "8960", "PLACEHOLDER"):
    report(banned not in everything, f"no '{banned}' on the slide")

# Style rules
sw, sh_ = Emu(prs.slide_width).mm, Emu(prs.slide_height).mm
report(abs(sw - 180) < 0.01 and sh_ <= 170, f"slide {sw:.1f} x {sh_:.1f} mm")
fonts, sizes, vsizes = set(), set(), set()
for sh in iter_shapes(slide.shapes):
    if sh.has_text_frame:
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                fonts.add(r.font.name)
                (vsizes if sh.name.startswith("Value ") else sizes).add(r.font.size.pt if r.font.size else None)
report(fonts == {"Arial"} and sizes <= {6.0, 7.0, 8.0} and vsizes == {VAL_PT},
       f"fonts {fonts} sizes {sorted(sizes)}, value labels {sorted(vsizes)}")
geoms, filled = set(), []
for sh in iter_shapes(slide.shapes):
    g = sh._element.find(".//" + qn("a:prstGeom"))
    if sh.shape_type == 1 and g is not None:  # autoshape
        geoms.add(g.get("prst"))
        sp = sh._element.spPr
        if sp.find(qn("a:solidFill")) is not None and sh.name.startswith(("Readout", "Frozen")):
            filled.append(sh.name)
report(geoms <= {"rect", "ellipse"}, f"only square rectangles and ovals {sorted(geoms)}")
report(not filled, f"schematic boxes are outlines only {filled}")
svgs = [p for p in prs.part.package.iter_parts() if str(p.partname).endswith(".svg")]
report(len(svgs) > 0 and all(b"Font Awesome Free" in p.blob for p in svgs),
       f"{len(svgs)} embedded icons, all Font Awesome Free")

# Pictures. Font Awesome icons carry an SVG part. The only other pictures
# allowed are the BioRender cohort icons, byte for byte the cut-out files.
SVG_BLIP = "{http://schemas.microsoft.com/office/drawing/2016/SVG/main}svgBlip"
BR_PEOPLE = bran_paper_config.BIORENDER_PEOPLE  # repo patch, see paper/sync_patch.py
BR_FILE = {"KNHANES 2024": "knhanes_survey_clipboard.png", "INSPIRE": "inspire_patient_iv.png",
           "HiRID": "hirid_icu_ventilator.png"}
FA_COHORT = {"KNHANES 2024": "people-group", "INSPIRE": "hospital", "HiRID": "bed-pulse"}
COHORT_X = {"KNHANES 2024": COL["b"], "INSPIRE": COL["c"], "HiRID": COL["d"]}
FA_LEFT, FA_TOP, FA_H = 4.5, 2.0, 5.2      # mm, Font Awesome cohort icon of the build
BR_TOP, BR_H = 2.1, 5.2                    # mm, BioRender cohort icon of the build
switched_off = os.environ.get("BRAN_BIORENDER", "1") == "0"
present = [f for f in BR_FILE.values() if (BR_PEOPLE / f).is_file()]
report(switched_off or len(present) in (0, len(BR_FILE)), f"BioRender cut-outs all present or all absent ({len(present)} of 3)")
expect_br = not switched_off and len(present) == len(BR_FILE)
pics = [sh for sh in iter_shapes(slide.shapes) if sh.shape_type == 13]
fa_pics = [sh for sh in pics if sh._element.find(".//" + SVG_BLIP) is not None]
br_pics = [sh for sh in pics if sh._element.find(".//" + SVG_BLIP) is None]
report(len(br_pics) == (len(BR_FILE) if expect_br else 0)
       and all(sh.name in {f"BioRender icon {c}" for c in BR_FILE} for sh in br_pics),
       f"{len(pics)} pictures, {len(fa_pics)} Font Awesome and {len(br_pics)} BioRender "
       f"({'cut-outs present' if expect_br else 'Font Awesome only'})")


def rect_mm(sh):
    return (Emu(sh.left).mm, Emu(sh.top).mm, Emu(sh.left + sh.width).mm, Emu(sh.top + sh.height).mm)


def svg_aspect(name):
    vb = re.search(r'viewBox="([^"]+)"', (HERE.parent / "icons" / "svg" / f"{name}.svg").read_text()).group(1).split()
    return float(vb[2]) / float(vb[3])


text_rects = [(sh.name, rect_mm(sh)) for sh in iter_shapes(slide.shapes)
              if sh.has_text_frame and sh.text_frame.text.strip()]
for cohort, fname in BR_FILE.items():
    x0 = COHORT_X[cohort]
    fa_right = x0 + FA_LEFT + FA_H * svg_aspect(FA_COHORT[cohort])
    br = [sh for sh in br_pics if sh.name == f"BioRender icon {cohort}"]
    fa = [sh for sh in fa_pics if sh.name == f"Icon {cohort}"]
    if not expect_br:
        ok = len(fa) == 1 and not br
        l, t, r, b = rect_mm(fa[0]) if ok else (0, 0, 0, 0)
        report(ok and abs(l - (x0 + FA_LEFT)) < 0.001 and abs(t - FA_TOP) < 0.001 and abs(b - t - FA_H) < 0.001,
               f"{cohort} cohort icon is the Font Awesome {FA_COHORT[cohort]} icon in its place")
        continue
    want = (BR_PEOPLE / fname).read_bytes()
    ok = len(br) == 1 and not fa and hashlib.sha256(br[0].image.blob).digest() == hashlib.sha256(want).digest()
    report(ok, f"{cohort} cohort icon is the BioRender cut-out {fname}, embedded bytes identical to the file")
    if len(br) != 1:
        continue
    l, t, r, b = rect_mm(br[0])
    px_w, px_h = br[0].image.size
    report(abs(t - BR_TOP) < 0.001 and abs(b - t - BR_H) < 0.001,
           f"{cohort} cohort icon top {t:.3f} mm and height {b - t:.3f} mm, the header text block")
    report(abs((r - l) / (b - t) / (px_w / px_h) - 1) < 0.001,
           f"{cohort} cohort icon keeps the aspect ratio of its {px_w} x {px_h} px file")
    report(abs(r - fa_right) < 0.001 and l >= x0,
           f"{cohort} cohort icon spans {l:.2f} to {r:.2f} mm, ending where the Font Awesome icon ended "
           f"({fa_right:.2f} mm) and inside its column (from {x0:.1f} mm)")
    hits = [n for n, (a, c, d, e) in text_rects if a < r and l < d and c < b and t < e]
    report(not hits, f"{cohort} cohort icon overlaps no text box {hits}")
colors = set(re.findall(rb'srgbClr val="([0-9A-Fa-f]{6})"',
                        b"".join(p.blob for p in prs.part.package.iter_parts()
                                 if re.match(r"/ppt/(slides/slide|charts/chart)\d+\.xml$", str(p.partname)))))
palette = {b"0072B2", b"E41A1C", b"222222", b"B0B0B0", b"7F7F7F", b"000000", b"FFFFFF",
           BRAN_BAR.encode(), GRAY_FILL.encode(), BAR_EDGE.encode()}
report(colors <= palette, f"colors within the palette {sorted(c.decode() for c in colors)}")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
