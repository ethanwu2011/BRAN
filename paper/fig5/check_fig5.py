"""Check that every value drawn or printed in Figure_5.pptx equals the source CSVs.

Reads the chart series back out of the slide XML and every text box, then
compares them with cbc_b_mae.csv and cbc_b_reference_intervals.csv formatted
the way the build script formats them. Panel c columns, their error bar
distances and the embedded workbook are compared with fig5c_pearson_r.csv
exactly, and so are the printed values above the BRAN with retina columns
(three decimals rounded half up on the CSV text). Panel d points, intervals
and reference lines are compared with fig5d_hb_calibration.csv and
cbc_b_reference_intervals.csv exactly. Also checks the numbers the manuscript
legend quotes from the source data, and that no PLACEHOLDER is left on the
slide.
"""
import io
import re
from decimal import ROUND_HALF_UP, Decimal
import sys
import zipfile
from pathlib import Path

import openpyxl

import pandas as pd
from pptx import Presentation
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
SRC = bran_paper_config.SOURCE_DATA
PPTX = bran_paper_config.FIGURE_OUT / "Figure_5.pptx"

sys.path.insert(0, str(HERE))
from build_fig5 import (ARM_C, ARM_D, ARM_OPEN, C_EDGE, C_GAP, C_LABELED, C_MAJOR, C_TITLE, C_YLIM,  # noqa: E402
                        D_INTERVAL, D_IDENTITY, D_KEY_ORDER, D_LIM, D_MAJOR, D_OMIT, D_THRESHOLD, D_XTITLE,
                        D_YTITLE, XLIM, YLIM, fmt_mae, fmt_ref)

SUP = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"}
# The figure palette plus the SpiceMix bar fills (slate BRAN, light blue,
# light red, bar outline) from bran_pptx.
PALETTE = {"0072B2", "E41A1C", "222222", "B0B0B0", "7F7F7F", "000000", "FFFFFF",
           "3A4150", "80B8D8", "F28C8E", "22262E", "CDD1D8"}
BRAN_BAR, EYE_FILL, BLOOD_FILL, BAR_EDGE = "3A4150", "80B8D8", "F28C8E", "22262E"

bad = 0


def report(ok, what):
    global bad
    bad += not ok
    print("ok      " if ok else "MISMATCH", what)


RT = {"float_precision": "round_trip"}
mae = pd.read_csv(SRC / "cbc_b_mae.csv", **RT)
ref = pd.read_csv(SRC / "cbc_b_reference_intervals.csv", **RT,
                  dtype={"reference_low_text": str, "reference_high_text": str})
diff = pd.read_csv(SRC / "cbc_b_retina_age_paired_difference.csv", **RT)
pr = pd.read_csv(SRC / "fig5c_pearson_r.csv", **RT)
cal = pd.read_csv(SRC / "fig5d_hb_calibration.csv", **RT)
# The same files as text, so printed values are rounded half up on the
# decimal text the CSV holds, independently of the build script.
pr_txt = pd.read_csv(SRC / "fig5c_pearson_r.csv", dtype=str, keep_default_na=False)
cal_txt = pd.read_csv(SRC / "fig5d_hb_calibration.csv", dtype=str, keep_default_na=False)
# The figure prints value names from the display_label column of the Source Data, and every label
# below is compared with that column. display_label must equal value_label except that red cells and
# white cells print as RBC and WBC, the abbreviations that panel a of Fig. 5 and the legends define.
ABBREVIATION = {"Red cells": "RBC", "White cells": "WBC"}
for _name, _df in (("cbc_b_mae.csv", mae), ("fig5c_pearson_r.csv", pr)):
    _want = [ABBREVIATION.get(v, v) for v in _df.value_label]
    report("display_label" in _df.columns and _df.display_label.tolist() == _want
           and set(ABBREVIATION) <= set(_df.value_label),
           f"{_name} display_label equals value_label with red and white cells as RBC and WBC")


def half_up_text(t, nd=3):
    return str(Decimal(t).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))

prs = Presentation(PPTX)
slide = prs.slides[0]


def walk(shapes):
    for s in shapes:
        if s.shape_type == 6:  # group
            yield from walk(s.shapes)
        else:
            yield s


shapes = list(walk(slide.shapes))


def shown_text(shape):
    """Text as printed, with superscript runs mapped to superscript digits."""
    lines = []
    for p in shape.text_frame.paragraphs:
        out = ""
        for r in p.runs:
            base = r.font._rPr.get("baseline")
            out += "".join(SUP.get(c, c) for c in r.text) if base and int(base) > 0 else r.text
        lines.append(out)
    return "\n".join(lines)


texts = {s.name: shown_text(s) for s in shapes if s.has_text_frame and s.text_frame.text.strip()}
tops = {s.name: s.top for s in shapes}
tops_left = {s.name: s.left for s in shapes}

# Chart series
charts = {s.name: s.chart for s in shapes if getattr(s, "has_chart", False) and s.has_chart}
report(set(charts) == {"Panel b chart", "Panel c chart", "Panel d chart"}, f"three charts on the slide {sorted(charts)}")
chart = charts["Panel b chart"]


def series(ch):
    out = {}
    for s in ch.plots[0].series:
        el = s._element
        xs = [float(v.text) for v in el.find(".//{*}xVal").iter("{*}v")]
        ys = [float(v.text) for v in el.find(".//{*}yVal").iter("{*}v")]
        out[s.name] = (xs, ys, el)
    return out


sr = series(chart)
report(set(sr) == {"BRAN with retina", "Retina and age", "Training median"}, f"series names {sorted(sr)}")
color = {"BRAN with retina": "222222", "Retina and age": "0072B2", "Training median": "7F7F7F"}
for key in ["bran_with_retina", "retina_and_age"]:
    d = mae[mae.setting_key == key].sort_values("value_order")
    name = d.setting_label.iloc[0]
    xs, ys, el = sr[name]
    report(xs == d.mae_ratio_to_training_median.tolist(), f"b chart {name} ratios equal the CSV (9 values)")
    report(ys == [10 - v for v in d.value_order], f"b chart {name} rows in the fixed value order")
    report(all(XLIM[0] < x < XLIM[1] for x in xs), f"b chart {name} inside the axis limits {XLIM}")
    cols = {c.get("val") for c in el.iter("{*}srgbClr")}
    report(color[name] in cols, f"b chart {name} drawn in {color[name]}")
med = mae[mae.setting_key == "training_median"]
xs, ys, el = sr["Training median"]
report(set(med.mae_ratio_to_training_median) == {1.0} and set(xs) == {1.0},
       "b chart training median reference line at the CSV ratio 1")
report(min(ys) == YLIM[0] and max(ys) == YLIM[1], "b chart reference line spans every row")
report(not list(chart._chartSpace.iter("{*}errBars")), "b chart has no error bars")


def workbook_matches_cache(ch):
    """Every workbook cell a chart cache points at holds the cached number exactly."""
    ws_b = openpyxl.load_workbook(io.BytesIO(ch.part.chart_workbook.xlsx_part.blob), data_only=True)["Sheet1"]
    n = miss = 0
    for nr in ch._chartSpace.iter("{*}numRef"):
        m = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", nr.find("{*}f").text)
        col, r0 = m.group(1), int(m.group(2))
        for pt in nr.find("{*}numCache").findall("{*}pt"):
            n += 1
            cell = ws_b[f"{col}{r0 + int(pt.get('idx'))}"].value
            miss += cell is None or float(cell) != float(pt.find("{*}v").text)
    return n, miss


n_b, miss_b = workbook_matches_cache(chart)
report(n_b > 0 and miss_b == 0, f"b workbook equals the chart cache exactly ({n_b} cells, {miss_b} differ)")

# Table text
shown = mae[mae.shown_in_table]
report(len(shown) == 18 and set(shown.setting_key) == {"bran_with_retina", "training_median"},
       "table rows are the 18 shown_in_table rows")
expected = {}
for _, v in mae.drop_duplicates("value_order").sort_values("value_order").iterrows():
    k = v.value_key
    expected[f"b value {k}"] = v.display_label
    expected[f"b unit {k}"] = v.unit_label
    for setting, tag in [("bran_with_retina", "BRAN with retina"), ("training_median", "training median")]:
        r = shown[(shown.value_key == k) & (shown.setting_key == setting)].iloc[0]
        expected[f"b MAE {tag} {k}"] = fmt_mae(r)
for _, r in ref.iterrows():
    expected[f"b reference {r.value_key} {r.sex_key}"] = fmt_ref(r)
drawn = pr[pr.drawn_in_fig5c]
for key in ARM_C:
    lab = drawn[drawn.arm_key == key].arm_label.iloc[0]
    expected[f"Key c {lab}"] = lab
# Panel c category names and the values printed above the BRAN with retina columns.
c_lab = drawn[drawn.arm_key == C_LABELED].arm_label.iloc[0]
for _, v in drawn.drop_duplicates("value_order").sort_values("value_order").iterrows():
    expected[f"c category {v.value_key}"] = v.display_label
    t = pr_txt[(pr_txt.value_key == v.value_key) & (pr_txt.arm_key == C_LABELED)].pearson_r
    assert len(t) == 1
    expected[f"Value {c_lab} {v.display_label}"] = half_up_text(t.iloc[0])
# Panel d key.
for key in D_KEY_ORDER:
    lab = cal[cal.arm_key == key].arm_label.iloc[0]
    expected[f"Key d {lab}"] = lab
for name, want in expected.items():
    got = texts.get(name)
    report(got == want, f"{name}: {got!r}" + ("" if got == want else f" expected {want!r}"))

# Reference strings keep the laboratory decimals.
report(texts["b reference hematocrit female"] == "36–48" and texts["b reference red_cells female"] == "3.90–5.00"
       and texts["b reference platelets both"] == "150–400", "reference intervals keep the printed decimals")

# Rows run top to bottom in value_order.
order = mae.drop_duplicates("value_order").sort_values("value_order").value_key.tolist()
ys_rows = [tops[f"b value {k}"] for k in order]
report(ys_rows == sorted(ys_rows), "table rows in the fixed value order")

# No stray numbers. Every text box with a digit is a checked value or a known header.
HEADERS = {"MAE [95% CI]"}
stray = [n for n, t in texts.items() if re.search(r"\d", t) and n not in expected and t not in HEADERS]
report(not stray, f"no unchecked numbers in text boxes {stray}")

# Panel c
cc = charts["Panel c chart"]
cs = cc._chartSpace
report(cs.find(".//{*}barChart") is not None and cs.find(".//{*}barDir").get("val") == "col"
       and cs.find(".//{*}grouping").get("val") == "clustered", "c chart is a native clustered column chart")
report(cs.find(".//{*}scatterChart") is None, "c chart has no XY line series standing in for bars")

# Rows drawn are the three drawn_in_fig5c arms for all nine values, and nothing else.
report(set(pr.drawn_in_fig5c) == {True, False} and len(drawn) == 27
       and sorted(drawn.arm_key.unique()) == sorted(ARM_C), "c draws the 27 drawn_in_fig5c rows, the three BRAN arms")
undrawn = pr[~pr.drawn_in_fig5c].arm_label.unique().tolist()
report(sorted(undrawn) == ["Age only", "Ridge, clinical, retina and age"], f"c leaves out {undrawn}")

vals_c = drawn.drop_duplicates("value_order").sort_values("value_order")
cats_c = list(cc.plots[0].categories)
report(cats_c == vals_c.display_label.tolist(), f"c categories in value_order {cats_c}")
b_labels = [texts[f"b value {k}"] for k in order]
report(cats_c == b_labels, "c categories match the panel b row labels")

csers = list(cc.plots[0].series)
want_names = [drawn[drawn.arm_key == k].arm_label.iloc[0] for k in ARM_C]
report([x.name for x in csers] == want_names, f"c series in order {[x.name for x in csers]}")
report(not any(n in [x.name for x in csers] for n in undrawn), "c has no age-only series")

wbp = cc.part.chart_workbook.xlsx_part
ws = openpyxl.load_workbook(io.BytesIO(wbp.blob), data_only=True)["Sheet1"]
cells = {c.coordinate: c.value for row in ws.iter_rows() for c in row}


def col_letter(i):
    out, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def ref_values(f):
    m = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", f)
    c, r0, r1 = m.group(1), int(m.group(2)), int(m.group(4))
    return [cells.get(f"{c}{r}") for r in range(r0, r1 + 1)]


report([cells.get(f"A{r}") for r in range(2, 11)] == vals_c.display_label.tolist(),
       "c workbook column A holds the nine categories")
for key, ser in zip(ARM_C, csers):
    a = drawn[drawn.arm_key == key].sort_values("value_order")
    name = a.arm_label.iloc[0]
    v, lo, hi = a.pearson_r.tolist(), a.ci95_low.tolist(), a.ci95_high.tolist()
    report(a.value_order.tolist() == list(range(1, 10)), f"c {name} has the nine values in value_order")
    report(list(ser.values) == v, f"c {name} columns equal pearson_r exactly (9 values)")
    el = ser._element
    vf = el.find("{*}val").find("{*}numRef").find("{*}f").text
    report(ref_values(vf) == v, f"c {name} workbook column {vf} equals pearson_r exactly")
    eb = el.findall("{*}errBars")
    report(len(eb) == 1, f"c {name} has one set of error bars")
    eb = eb[0]
    report(eb.find("{*}errBarType").get("val") == "both" and eb.find("{*}errValType").get("val") == "cust",
           f"c {name} error bars are custom and two-sided")
    plus = [float(x.text) for x in eb.find("{*}plus").iter("{*}v")]
    minus = [float(x.text) for x in eb.find("{*}minus").iter("{*}v")]
    report(plus == [h - x for x, h in zip(v, hi)], f"c {name} upper distances equal ci95_high minus r exactly")
    report(minus == [x - lw for x, lw in zip(v, lo)], f"c {name} lower distances equal r minus ci95_low exactly")
    report(max(abs(x + p_ - h) for x, p_, h in zip(v, plus, hi)) < 1e-15
           and max(abs(x - m_ - lw) for x, m_, lw in zip(v, minus, lo)) < 1e-15,
           f"c {name} interval ends rebuild ci95_low and ci95_high")
    pf = eb.find("{*}plus").find(".//{*}f").text
    mf = eb.find("{*}minus").find(".//{*}f").text
    report(ref_values(pf) == plus and ref_values(mf) == minus,
           f"c {name} workbook distance columns {mf} {pf} equal the error bar caches exactly")
    report(all(C_YLIM[0] < x for x in lo) and all(x < C_YLIM[1] for x in hi),
           f"c {name} intervals inside the axis {C_YLIM}")
    sp = el.find("{*}spPr")
    fill = sp.find("{*}solidFill").find("{*}srgbClr").get("val")
    ln = sp.find("{*}ln").find("{*}solidFill").find("{*}srgbClr").get("val")
    want_fill = {"bran_i_cbc_hidden_with_retina": BRAN_BAR, "bran_ii_cbc_hidden_no_retina": BLOOD_FILL,
                 "bran_iii_retina_and_age_only": EYE_FILL, "ridge_noncbc_pca64_age": "FFFFFF"}[key]
    report(ARM_C[key] == want_fill and C_EDGE == BAR_EDGE, f"c {name} build constants are the SpiceMix fills")
    if key in ARM_OPEN:
        report(fill == "FFFFFF" and ln == BAR_EDGE and not el.findall("{*}dPt"),
               f"c {name} open column, white fill and {ln} outline, no per-column override")
    else:
        report(fill == want_fill and ln == BAR_EDGE and not el.findall("{*}dPt"),
               f"c {name} filled {fill} with the {ln} outline, no per-column override")
    report({c.get("val") for c in eb.iter("{*}srgbClr")} == {"000000"}, f"c {name} error bars in black")

va = cc.value_axis
report((va.minimum_scale, va.maximum_scale, va.major_unit) == (C_YLIM[0], C_YLIM[1], C_MAJOR) == (0.0, 0.7, 0.1),
       f"c value axis 0 to 0.7 by 0.1 ({va.minimum_scale}, {va.maximum_scale}, {va.major_unit})")
report(va.tick_labels.number_format == "0.0", "c value axis labels with one decimal")
truns = [(r.text, bool(r.font.italic)) for r in va.axis_title.text_frame.paragraphs[0].runs]
report("".join(t for t, _ in truns) == C_TITLE == "Pearson r, measured against estimated",
       f"c value axis title {''.join(t for t, _ in truns)!r}")
report([t for t, it in truns if it] == ["r"], "c axis title sets r in italics only")
report(max(drawn.ci95_high) < 0.61 and min(drawn.ci95_low) > 0, "c every drawn interval between 0 and 0.61")

# Key, in series order reading row by row, markers in the column fills with the dark outline.
kpos = []
for key in ARM_C:
    lab = drawn[drawn.arm_key == key].arm_label.iloc[0]
    mk = next(x for x in shapes if x.name == f"Key c marker {lab}")
    if key in ARM_OPEN:
        report(str(mk.fill.fore_color.rgb) == "FFFFFF" and str(mk.line.color.rgb) == BAR_EDGE,
               f"c key marker {lab} open with {BAR_EDGE} outline")
    else:
        report(str(mk.fill.fore_color.rgb) == ARM_C[key] and str(mk.line.color.rgb) == BAR_EDGE,
               f"c key marker {lab} in {ARM_C[key]} with {BAR_EDGE} outline")
    kpos.append((mk.top, mk.left))
report(kpos == sorted(kpos) and len({t for t, _ in kpos}) == 2, "c key in series order, two rows read left to right")

# Boxed plot area, hidden native category labels (names are text boxes).
pa_ln = cs.find(".//{*}plotArea").find("{*}spPr").find("{*}ln")
report(pa_ln is not None and pa_ln.find("{*}solidFill") is not None
       and pa_ln.find("{*}solidFill").find("{*}srgbClr").get("val") == "000000", "c plot area boxed in black")
report(cs.find(".//{*}catAx").find("{*}tickLblPos").get("val") == "none", "c native category labels hidden")
report(cc.plots[0].gap_width == C_GAP and cc.plots[0].overlap == 0,
       f"c gap width {C_GAP} and no overlap")
cat_left = [tops_left[f"c category {k}"] for k in vals_c.value_key]
report(cat_left == sorted(cat_left), "c category names left to right in value_order")


def layout(frame, ch):
    """Inner plot area of a chart on the slide, in mm."""
    ml = ch._chartSpace.find(".//{*}plotArea").find("{*}layout").find("{*}manualLayout")
    lx, ly, lw, lh = (float(ml.find(f"{{*}}{t}").get("val")) for t in ("x", "y", "w", "h"))
    fx, fy, fw, fh = (Emu(v).mm for v in (frame.left, frame.top, frame.width, frame.height))
    return fx + lx * fw, fy + ly * fh, lw * fw, lh * fh


# Printed values sit centered over their BRAN with retina column, above its interval.
cframe = next(x for x in shapes if x.name == "Panel c chart")
px, py, pw, ph = layout(cframe, cc)
n_cat, n_ser = len(cats_c), len(csers)
wc = pw / n_cat
bw = wc / (n_ser + C_GAP / 100.0)
si = [x.name for x in csers].index(c_lab)
a_lab = drawn[drawn.arm_key == C_LABELED].sort_values("value_order")
vshapes = [x for x in shapes if x.name.startswith("Value ")]
report(len(vshapes) == 9 and all(x.name.startswith(f"Value {c_lab} ") for x in vshapes),
       f"c values printed for {c_lab} only ({len(vshapes)} labels)")
for ci, (_, r) in enumerate(a_lab.iterrows()):
    vs = next(x for x in vshapes if x.name == f"Value {c_lab} {r.display_label}")
    center = px + ci * wc + C_GAP / 100.0 * bw / 2 + (si + 0.5) * bw
    lx = Emu(vs.left).mm + Emu(vs.width).mm / 2
    y_hi = py + (1 - (r.ci95_high - C_YLIM[0]) / (C_YLIM[1] - C_YLIM[0])) * ph
    bottom = Emu(vs.top + vs.height).mm
    report(abs(lx - center) < 0.05 and bottom < y_hi and Emu(vs.top).mm > py,
           f"c value {r.display_label} centered on its column ({lx - center:+.3f} mm) and "
           f"{y_hi - bottom:.2f} mm above its interval")
    report(vs.text_frame.paragraphs[0].runs[0].font.bold in (False, None), f"c value {r.display_label} not bold")

# Panel d
dc = charts["Panel d chart"]
ds = dc._chartSpace
report(ds.find(".//{*}scatterChart") is not None and ds.find(".//{*}barChart") is None, "d is a native XY chart")
sd = series(dc)
bands = cal.drop_duplicates("band_order").sort_values("band_order")
report(bands.band_order.tolist() == list(range(1, 8)) and len(cal) == 35, "d CSV has seven bands and five arms")
report((cal.status == "supported").all() and cal[cal.arm_key.isin(list(ARM_D))].drawn_in_fig5d.all()
       and not cal[cal.arm_key == "ridge_noncbc_pca64_age"].drawn_in_fig5d.any(),
       "d every band supported under the disclosure rule, ridge rows marked not drawn")
report(set(cal.cohort) == {"cbc_cohort_with_retina"} and set(cal.bootstrap_draws) == {1000}
       and cal.source_sha256.nunique() == 1 and cal.source_key.is_unique,
       "d same cohort and 1,000 bootstrap draws as b and c, one source aggregate")
spread = cal.groupby("band_key").mean_measured_g_dl.agg(lambda v: v.max() - v.min())
report(spread.max() < 1e-5, f"d mean measured value agrees across arms within each band ({spread.max():.1e})")
iv_lab = cal[cal.arm_key == D_INTERVAL].arm_label.iloc[0]
want = {D_IDENTITY, D_THRESHOLD} | {cal[cal.arm_key == k].arm_label.iloc[0] for k in ARM_D}
want |= {f"{iv_lab} 95% CI {b}" for b in bands.band_label}
report(set(sd) == want and len(sd) == len(want), f"d series are the identity, the threshold, two arms and seven intervals ({len(sd)})")
omit_labels = {cal[cal.arm_key == k].arm_label.iloc[0] for k in D_OMIT}
report(omit_labels == {"BRAN without retina", "Retina and age", "Ridge, clinical, retina and age"} and not omit_labels & set(sd),
       f"d leaves out {sorted(omit_labels)}")
report(set(ARM_D) == {"bran_i_cbc_hidden_with_retina", "ref_iv_age_only"},
       "d draws BRAN with retina and age only")


def ser_color(el):
    ln = el.find("{*}spPr").find("{*}ln")
    return ln.find("{*}solidFill").find("{*}srgbClr").get("val"), ln


def dash(el):
    pd_ = el.find("{*}spPr").find("{*}ln").find("{*}prstDash")
    return None if pd_ is None else pd_.get("val")


want_col = {"bran_i_cbc_hidden_with_retina": BRAN_BAR, "ridge_noncbc_pca64_age": "7F7F7F", "ref_iv_age_only": "B0B0B0"}
allpts = []
for key, st in ARM_D.items():
    a = cal[cal.arm_key == key].sort_values("band_order")
    lab = a.arm_label.iloc[0]
    xs, ys, el = sd[lab]
    report(a.band_order.tolist() == list(range(1, 8)), f"d {lab} has the seven bands in order")
    report(xs == a.mean_measured_g_dl.tolist(), f"d {lab} x equals mean_measured_g_dl exactly (7 points)")
    report(ys == a.mean_estimated_g_dl.tolist(), f"d {lab} y equals mean_estimated_g_dl exactly (7 points)")
    col, _ = ser_color(el)
    report(col == want_col[key] == st["color"] and dash(el) is None, f"d {lab} solid line in {col}")
    mk = el.find("{*}marker")
    sym = mk.find("{*}symbol").get("val")
    if st["marker"] == "none":
        report(sym == "none", f"d {lab} line only, no markers")
    else:
        mfill = mk.find("{*}spPr").find("{*}solidFill").find("{*}srgbClr").get("val")
        report(sym == "circle" and mfill == want_col[key], f"d {lab} filled {mfill} circles")
    allpts += list(zip(xs, ys))
# ridge is not drawn in d (Extended Data Fig. 3 only)

a = cal[cal.arm_key == D_INTERVAL].sort_values("band_order")
for _, r in a.iterrows():
    xs, ys, el = sd[f"{iv_lab} 95% CI {r.band_label}"]
    ok = (xs == [r.mean_measured_g_dl, r.mean_measured_g_dl] and ys == [r.estimated_ci95_low, r.estimated_ci95_high])
    report(ok, f"d {iv_lab} interval {r.band_label} equals the CSV exactly")
    report(ser_color(el)[0] == BRAN_BAR and el.find("{*}marker").find("{*}symbol").get("val") == "none",
           f"d interval {r.band_label} drawn as a slate line without markers")
    report(abs((r.estimated_ci95_low - r.mean_measured_g_dl) - r.bias_ci95_low) < 1e-9
           and abs((r.estimated_ci95_high - r.mean_measured_g_dl) - r.bias_ci95_high) < 1e-9,
           f"d interval {r.band_label} is the mean measured value plus the bias interval")
    allpts += list(zip(xs, ys))
report(not list(ds.iter("{*}errBars")), "d has no error bars, intervals are line series")
xs, ys, el = sd[D_IDENTITY]
report(xs == ys and xs[0] == D_LIM[0] and xs[-1] == D_LIM[1] and xs == sorted(xs),
       f"d identity line runs from {D_LIM[0]} to {D_LIM[1]} on both axes")
report(ser_color(el)[0] == "7F7F7F" and dash(el) == "dash", "d identity line dashed gray")
thr = ref[(ref.value_key == "hemoglobin") & (ref.sex_key == "female")]
report(len(thr) == 1 and thr.reference_low_text.iloc[0] == "12.0", "d threshold is the women's lower reference limit, 12.0 g/dL")
xs, ys, el = sd[D_THRESHOLD]
report(set(xs) == {float(thr.reference_low.iloc[0])} == {12.0}, "d dotted line at x = 12 g/dL from the reference interval CSV")
report(ys[0] == D_LIM[0] and ys == sorted(ys) and ys[-1] < D_LIM[1], "d dotted line rises from the x axis and stops below the key")
report(ser_color(el)[0] == "7F7F7F" and dash(el) == "sysDot", "d threshold line dotted gray")
report(all(D_LIM[0] <= x <= D_LIM[1] and D_LIM[0] <= y <= D_LIM[1] for x, y in allpts),
       f"d every point and interval inside {D_LIM}")
xa, ya = dc.category_axis, dc.value_axis
report((xa.minimum_scale, xa.maximum_scale) == (ya.minimum_scale, ya.maximum_scale) == D_LIM == (10.0, 17.0)
       and xa.major_unit == ya.major_unit == D_MAJOR == 1.0, "d equal axis ranges 10 to 17 g/dL by 1")
report(xa.axis_title.text_frame.text == D_XTITLE == "Mean measured hemoglobin (g/dL)"
       and ya.axis_title.text_frame.text == D_YTITLE == "Mean estimated hemoglobin (g/dL)", "d axis titles")
dframe = next(x for x in shapes if x.name == "Panel d chart")
qx, qy, qw, qh = layout(dframe, dc)
report(abs(qw - qh) < 0.01, f"d plot area square ({qw:.2f} by {qh:.2f} mm), so the identity line is at 45 degrees")
report(abs(qy - py) < 0.01 and abs(qh - ph) < 0.01, "c and d plot areas share top and height")
report(qx > px + pw, "d sits to the right of c")
pa_ln = ds.find(".//{*}plotArea").find("{*}spPr").find("{*}ln")
report(pa_ln is not None and pa_ln.find("{*}solidFill") is not None, "d plot area boxed like c")
n_d, miss_d = workbook_matches_cache(dc)
report(n_d > 0 and miss_d == 0, f"d workbook equals the chart cache exactly ({n_d} cells, {miss_d} differ)")
# Key, in its fixed order, lines in the series colors.
ky = []
for key in D_KEY_ORDER:
    lab = cal[cal.arm_key == key].arm_label.iloc[0]
    ln = next(x for x in shapes if x.name == f"Key d line {lab}")
    report(str(ln.line.color.rgb) == want_col[key], f"d key line {lab} in {want_col[key]}")
    mk = [x for x in shapes if x.name == f"Key d marker {lab}"]
    if ARM_D[key]["marker"] == "none":
        report(not mk, f"d key {lab} has no marker")
    else:
        report(len(mk) == 1 and str(mk[0].fill.fore_color.rgb) == want_col[key], f"d key marker {lab} filled {want_col[key]}")
    ky.append(ln.top)
report(ky == sorted(ky), "d key rows in order")

# Same cohort and bootstrap as panel b, as the legend says.
report(set(pr.cohort) == set(mae.cohort) == {"cbc_cohort_with_retina"}, "c cohort is the panel b cohort")
report(set(pr.bootstrap_draws) == {1000}, "c intervals from 1,000 bootstrap draws")
report(pr.source_sha256.nunique() == 1 and pr.source_key.is_unique, "c one source aggregate, one key per row")

# No PLACEHOLDER left anywhere.
alltext = " ".join(s.text_frame.text for s in shapes if s.has_text_frame) + " ".join(s.name for s in shapes)
with zipfile.ZipFile(PPTX) as z:
    every = "".join(z.read(n).decode("utf8", "ignore") for n in z.namelist() if n.endswith(".xml"))
report("placeholder" not in alltext.lower() and "PLACEHOLDER" not in every,
       "no PLACEHOLDER text or shape left on the slide")

# Colors on the slide and in the chart stay in the palette.
with zipfile.ZipFile(PPTX) as z:
    xml = "".join(z.read(n).decode("utf8") for n in z.namelist()
                  if n.startswith("ppt/slides/slide") or n.startswith("ppt/charts/chart"))
used = set(re.findall(r'srgbClr val="([0-9A-Fa-f]{6})"', xml))
report(used <= PALETTE, f"colors in palette {sorted(used)}")

# Everything on the slide.
W, H = prs.slide_width, prs.slide_height
off = [s.name for s in slide.shapes if s.left < 0 or s.top < 0 or s.left + s.width > W or s.top + s.height > H]
report(not off, f"nothing off the slide {off}")
report(round(Emu(W).mm) == 180 and Emu(H).mm <= 170, f"slide {Emu(W).mm:.0f} by {Emu(H).mm:.0f} mm")
low = max(s.top + s.height for s in slide.shapes)
report(0 < Emu(H - low).mm <= 1.5, f"slide height fits the content ({Emu(H - low).mm:.1f} mm below the lowest shape)")

# Numbers the manuscript legend quotes (retina and age against age only).
q = diff[diff.contrast_key == "retina_and_age_minus_age_only"].set_index("value_key")
for k, want in [("mcv", "0.127 0.064 0.188"), ("platelets", "1.838 1.164 2.545")]:
    r = q.loc[k]
    got = f"{r.difference:.3f} {r.difference_ci_low:.3f} {r.difference_ci_high:.3f}"
    report(got == want, f"legend quote {k} against age only: {got}")
# Retina and age against the training median.
q = diff[diff.contrast_key == "retina_and_age_minus_training_median"].set_index("value_key")
for k, want in [("mcv", "0.039 -0.030 0.110"), ("platelets", "0.562 -0.128 1.258")]:
    r = q.loc[k]
    got = f"{r.difference:.3f} {r.difference_ci_low:.3f} {r.difference_ci_high:.3f}"
    report(got == want, f"{k} against training median: {got}")
# Pearson r of the ridge comparator against BRAN with retina.
rq = pr.set_index(["value_key", "arm_key"]).pearson_r
for k, want in [("hemoglobin", "0.574 0.553"), ("hct", "0.547 0.517"), ("rbc", "0.453 0.452")]:
    got = f"{rq[(k, 'ridge_noncbc_pca64_age')]:.3f} {rq[(k, 'bran_i_cbc_hidden_with_retina')]:.3f}"
    report(got == want and rq[(k, "ridge_noncbc_pca64_age")] > rq[(k, "bran_i_cbc_hidden_with_retina")],
           f"ridge above BRAN with retina for {k}: {got}")
ridge_lower = [k for k in pr.value_key.unique()
               if rq[(k, "ridge_noncbc_pca64_age")] < rq[(k, "bran_i_cbc_hidden_with_retina")]]
report(ridge_lower == ["mcv", "mch", "mchc", "rdw", "wbc", "plt"], f"ridge below BRAN with retina for {ridge_lower}")
no_ret = [k for k in pr.value_key.unique()
          if rq[(k, "bran_ii_cbc_hidden_no_retina")] > rq[(k, "bran_i_cbc_hidden_with_retina")]]
report(no_ret == ["mcv", "mch", "plt"], f"BRAN without retina above with retina for {no_ret}")
report(all(rq[(k, "bran_iii_retina_and_age_only")] < rq[(k, a)] for k in pr.value_key.unique()
           for a in ("bran_i_cbc_hidden_with_retina", "bran_ii_cbc_hidden_no_retina")),
       "quote retina and age lowest of the three drawn arms for every value")
report(set(mae.n_at_least) == {1880} and set(mae.cohort) == {"cbc_cohort_with_retina"},
       "legend cohort, at least 1,880 with a complete CBC and retinal images")
report(all(shown[shown.setting_key == "bran_with_retina"].set_index("value_key").mae
           < shown[shown.setting_key == "training_median"].set_index("value_key").mae),
       "BRAN MAE below the training median for all nine values")

# Interval overlaps in panel c.
ci = pr.set_index(["value_key", "arm_key"])


def overlap(k, a1, a2):
    return ci.loc[(k, a1)].ci95_low < ci.loc[(k, a2)].ci95_high and ci.loc[(k, a2)].ci95_low < ci.loc[(k, a1)].ci95_high


report(all(overlap(k, "ridge_noncbc_pca64_age", "bran_i_cbc_hidden_with_retina") for k in ("hemoglobin", "hct", "rbc")),
       "ridge and BRAN with retina intervals overlap for the three red cell values")
report(all(overlap(k, "bran_ii_cbc_hidden_no_retina", "bran_i_cbc_hidden_with_retina") for k in ("mcv", "mch", "plt")),
       "BRAN without and with retina intervals overlap for MCV, MCH and platelets")

# Panel d, the calibration bands.
cd_ = cal.set_index(["band_key", "arm_key"])
ct = cal_txt.set_index(["band_key", "arm_key"])
B1 = "bran_i_cbc_hidden_with_retina"
br = cal[cal.arm_key == B1].sort_values("band_order")
above = (br.mean_estimated_g_dl > br.mean_measured_g_dl).tolist()
report(above == [True] * 4 + [False] * 3, "BRAN estimate above the line in the four lowest bands, below in the three highest")
report(((br.estimated_ci95_low > br.mean_measured_g_dl) | (br.estimated_ci95_high < br.mean_measured_g_dl)).all(),
       "every BRAN interval excludes the line")
report(br.mean_estimated_g_dl.is_monotonic_increasing and br.mean_estimated_g_dl.diff().dropna().gt(0).all(),
       "BRAN estimate rises across every band")
low2 = br[br.mean_measured_g_dl < 12.0]
report(len(low2) == 2 and (low2.estimated_ci95_low > 12.0).all(),
       "both bands below 12 g/dL have BRAN estimates and intervals above 12 g/dL")
age = cal[cal.arm_key == "ref_iv_age_only"].mean_estimated_g_dl
report(age.max() - age.min() < 0.01 and {half_up_text(t, 2) for t in cal_txt[cal_txt.arm_key == "ref_iv_age_only"].mean_estimated_g_dl} == {"13.85"},
       "age only flat at 13.85 g/dL")
rd = cal[cal.arm_key == "ridge_noncbc_pca64_age"].sort_values("band_order").mae_g_dl.to_numpy()
bm = br.mae_g_dl.to_numpy()
report(list(rd < bm) == [True] * 4 + [False] * 3, "ridge MAE lower than BRAN in the four lowest bands, higher in the three highest")
for band, arm, want in [("below_11", B1, "10.31 12.92 12.61 13.22"),
                        ("below_11", "ridge_noncbc_pca64_age", "10.31 12.81 12.48 13.12"),
                        ("16_and_above", B1, "16.68 14.85 14.67 15.01"),
                        ("16_and_above", "ridge_noncbc_pca64_age", "16.68 14.83 14.66 14.99")]:
    r = ct.loc[(band, arm)]
    got = " ".join(half_up_text(r[c], 2) for c in ("mean_measured_g_dl", "mean_estimated_g_dl",
                                                   "estimated_ci95_low", "estimated_ci95_high"))
    report(got == want, f"{band} {arm}: {got}")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
