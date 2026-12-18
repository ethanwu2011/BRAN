"""Check that every value drawn in Extended_Data_Figure_3.pptx equals the source CSVs.

Reads every chart series back from the file (the cached values PowerPoint and
LibreOffice draw, and the embedded workbook that Edit Data opens) and compares
them with the CSVs exactly. Also checks row names, axis titles, colors, the
off-scale rows of panel g, axis limits against whiskers, the series order
LibreOffice needs, and that no text box prints a number.

The three AUROC plots (d, upper e, upper f) are read back as native bar
charts. Bar values, the error bar distances in the c:errBars caches and the
same numbers in the embedded workbook are compared exactly with the CSVs
(estimate, estimate minus ci_low, ci_high minus estimate).

SpiceMix bar style. Each bar's fill follows the rule
(BRAN with retina slate, without retina light red, retina and age light blue,
references light gray, ridge open white), every bar has the thin dark
outline, intervals are black, the plot area is boxed, and every bar has its
value printed beyond its interval. The printed value must equal the CSV
estimate rounded half up to three decimals, computed here from the raw CSV
text, and must sit on its bar, right of its interval and inside the frame.
These value labels are the only text boxes that print numbers.
"""
from decimal import ROUND_HALF_UP, Decimal
import io
import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd
from pptx import Presentation
from pptx.enum.chart import XL_CHART_TYPE
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as TK  # noqa: E402  (palette constants only)
SRC = bran_paper_config.SOURCE_DATA
PPTX = bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_3.pptx"

EYE, BLOOD, SHARED, GRAY, MIDGRAY, WHITE = "0072B2", "E41A1C", "222222", "B0B0B0", "7F7F7F", "FFFFFF"
SETTING_COLOR = {"with_retina": SHARED, "without_retina": BLOOD, "retina_and_age": EYE}
SETTING_NAME = {"with_retina": "BRAN with retina", "without_retina": "BRAN without retina",
                "retina_and_age": "Retina and age"}
WHITE_SUFFIX = ", white center"
EMU_MM = 36000.0
AUROC_BASE = 0.5
BAR_EDGE, BRAN_BAR, EYE_FILL, BLOOD_FILL, GRAY_FILL = TK.BAR_EDGE, TK.BRAN_BAR, TK.EYE_FILL, TK.BLOOD_FILL, TK.GRAY_FILL
SETTING_BAR = {"with_retina": BRAN_BAR, "without_retina": BLOOD_FILL, "retina_and_age": EYE_FILL}
INK = "000000"
VALUE_PT = TK.SIZE - 0.5

bad = 0


def report(ok, what):
    global bad
    if not ok:
        bad += 1
    print(("ok        " if ok else "MISMATCH  ") + what)


# The figure prints value names from the display_label column of the Source Data, and every label
# below is compared with that column. display_label must equal value_label except that red cells and
# white cells print as RBC and WBC, the abbreviations that panel a of Fig. 5 and the legends define.
ABBREVIATION = {"Red cells": "RBC", "White cells": "WBC"}


def csv(name):
    df = pd.read_csv(SRC / name, float_precision="round_trip")
    if "value_label" in df.columns:
        want = [ABBREVIATION.get(v, v) for v in df.value_label]
        report("display_label" in df.columns and df.display_label.tolist() == want
               and set(ABBREVIATION) <= set(df.value_label),
               f"{name} display_label equals value_label with red and white cells as RBC and WBC")
    return df


def raw_estimates(name):
    """The estimate column as the text written in the CSV, by (subplot, arm_key)."""
    raw = pd.read_csv(SRC / name, dtype=str, keep_default_na=False)
    return {(r.subplot, r.arm_key): r.estimate for _, r in raw.iterrows()}


def half_up(text):
    return str(Decimal(text).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


A = csv("cbc_ed_a_mae_relative_to_median.csv")
Bd = csv("cbc_ed_b_bran_without_retina_minus_ridge.csv")
C = csv("cbc_ed_c_low_hemoglobin.csv")
D = csv("cbc_ed_d_downstream_macro_auroc.csv")
E = csv("cbc_ed_e_bran_minus_ridge_retinal.csv")
F = csv("cbc_ed_f_low_hemoglobin_auroc.csv")
G = csv("cbc_ed_g_downstream_four_arms.csv")
H = csv("cbc_ed_h_calibration_low_hemoglobin.csv")
RAW = {"d": raw_estimates("cbc_ed_d_downstream_macro_auroc.csv"),
       "f": raw_estimates("cbc_ed_f_low_hemoglobin_auroc.csv"),
       "g": raw_estimates("cbc_ed_g_downstream_four_arms.csv")}

prs = Presentation(PPTX)
slide = prs.slides[0]
charts = {s.name: s for s in slide.shapes if getattr(s, "has_chart", False) and s.has_chart}
texts = {s.name: s for s in slide.shapes if s.has_text_frame and not getattr(s, "has_chart", False)}


def B_text_width(t):
    return TK.text_width(t, VALUE_PT)


# Readers
def ser_name(el):
    return el.find(qn("c:tx")).find(".//" + qn("c:v")).text


def cache(el, tag):
    return [float(v.text) for v in el.find(qn(tag)).iter(qn("c:v"))]


def series(frame):
    out = {}
    for el in frame.chart._chartSpace.findall(".//" + qn("c:ser")):
        out[ser_name(el)] = dict(xs=cache(el, "c:xVal"), ys=cache(el, "c:yVal"), el=el)
    return out


def workbook_values(frame):
    blob = frame.chart.part.chart_workbook.xlsx_part.blob
    ws = openpyxl.load_workbook(io.BytesIO(blob), data_only=True)["Sheet1"]

    def rng(ref):
        m = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+)(?::\$([A-Z]+)\$(\d+))?", ref)
        c0, r0, c1, r1 = m.group(1), int(m.group(2)), m.group(3) or m.group(1), int(m.group(4) or m.group(2))
        assert c0 == c1
        return [ws[f"{c0}{r}"].value for r in range(r0, r1 + 1)]
    return rng


def geometry(frame):
    ml = frame.chart._chartSpace.find(".//" + qn("c:manualLayout"))
    lay = {k: float(ml.find(qn(f"c:{k}")).get("val")) for k in ("x", "y", "w", "h")}
    xa, ya = frame.chart.category_axis, frame.chart.value_axis
    return dict(left=frame.left / EMU_MM, top=frame.top / EMU_MM, w=frame.width / EMU_MM, h=frame.height / EMU_MM,
                lay=lay, xlim=(xa.minimum_scale, xa.maximum_scale), ylim=(ya.minimum_scale, ya.maximum_scale))


def slide_y(geo, y):
    f = (y - geo["ylim"][0]) / (geo["ylim"][1] - geo["ylim"][0])
    return geo["top"] + (geo["lay"]["y"] + (1 - f) * geo["lay"]["h"]) * geo["h"]


def marker_fill(el):
    sp = el.find(qn("c:marker")).find(qn("c:spPr"))
    fill = sp.find(qn("a:solidFill"))
    nofill = sp.find(qn("a:noFill"))
    ln = sp.find(qn("a:ln"))
    lncol = ln.find(".//" + qn("a:srgbClr")) if ln is not None else None
    return (fill.find(qn("a:srgbClr")).get("val") if fill is not None else ("none" if nofill is not None else None),
            lncol.get("val") if lncol is not None else None)


def line_color(el):
    ln = el.find(qn("c:spPr")).find(qn("a:ln"))
    c = ln.find(".//" + qn("a:srgbClr"))
    return c.get("val") if c is not None else None


# Generic checks applied to every chart
def chart_checks(cname):
    frame = charts[cname]
    sers = series(frame)
    rng = workbook_values(frame)
    els = frame.chart._chartSpace.findall(".//" + qn("c:ser"))
    lengths = [len(cache(el, "c:xVal")) for el in els]
    report(lengths == sorted(lengths, reverse=True), f"{cname}: series longest first (LibreOffice draws all)")
    orders = [int(el.find(qn("c:order")).get("val")) for el in els]
    report(orders == list(range(len(els) - 1, -1, -1)), f"{cname}: c:order is the reverse of file order")
    wb_ok = True
    for el in els:
        xr = el.find(qn("c:xVal")).find(".//" + qn("c:f")).text
        yr = el.find(qn("c:yVal")).find(".//" + qn("c:f")).text
        wb_ok &= [float(v) for v in rng(xr)] == cache(el, "c:xVal")
        wb_ok &= [float(v) for v in rng(yr)] == cache(el, "c:yVal")
    report(wb_ok, f"{cname}: embedded workbook equals the drawn values for all {len(els)} series")
    for name, s in sers.items():
        if name.endswith(WHITE_SUFFIX):
            ring = sers[name[: -len(WHITE_SUFFIX)]]
            same = (s["xs"] == ring["xs"] and s["ys"] == ring["ys"]
                    and s["el"].find(qn("c:xVal")).find(".//" + qn("c:f")).text
                    == ring["el"].find(qn("c:xVal")).find(".//" + qn("c:f")).text)
            report(same, f"{cname}: '{name}' reads the same cells as its ring")
            report(marker_fill(s["el"])[0] == WHITE, f"{cname}: '{name}' is white")
            report(marker_fill(ring["el"]) == ("none", MIDGRAY), f"{cname}: ring of '{name[:-len(WHITE_SUFFIX)]}' is open gray")
    geo = geometry(frame)
    lo, hi = geo["xlim"]
    inside = all(lo < x < hi for n, s in sers.items() for x in s["xs"]
                 if not (n.startswith("Zero") or n.startswith("Reference") or n.startswith("Training median, ratio")))
    report(inside, f"{cname}: every point and whisker lies inside the axis {lo} to {hi}")
    return sers, geo


def check_interval(cname, sers, name, lo, hi, color):
    s = sers.get(name)
    ok = s is not None and s["xs"] == [lo, hi] and s["ys"][0] == s["ys"][1]
    ok = ok and line_color(s["el"]) == color
    report(ok, f"{cname}: {name} = [{lo}, {hi}] in {color}")
    return s["ys"][0] if s else None


def check_point(cname, sers, sname, x, y, color=None):
    """The point at row y of series sname has value x."""
    s = sers.get(sname)
    ok = False
    if s is not None:
        hits = [i for i, yy in enumerate(s["ys"]) if yy == y]
        ok = len(hits) == 1 and s["xs"][hits[0]] == x
        if color is not None:
            ok = ok and marker_fill(s["el"])[0] == color
    report(ok, f"{cname}: '{sname}' point at row {y:.3f} = {x}")


def check_label(cname, text, y_data, geo, label_chart=None):
    key = f"Row label {label_chart or cname} | {text}"
    tb = texts.get(key)
    ok = tb is not None and tb.text_frame.text == text
    if ok and y_data is not None:
        cy = (tb.top + tb.height / 2) / EMU_MM
        ok = abs(cy - slide_y(geo, y_data)) < 0.05
    report(ok, f"{cname}: row label '{text}' present and centered on its row")


def check_title(cname, text):
    tb = texts.get(f"Axis title {cname} | {text}")
    report(tb is not None and tb.text_frame.text == text, f"{cname}: axis title '{text}'")


def open_name(df):
    refs = [bool(v) for v in df.get("is_reference", pd.Series([False] * len(df)))]
    return "References" if all(refs) else ("Ridge" if not any(refs) else "Ridge and references")


def arm_panel(cname, df, title):
    sers, geo = chart_checks(cname)
    check_title(cname, title)
    nb = 0
    op = df[~df.is_bran]
    for _, r in df.iterrows():
        color = SETTING_COLOR[r.bran_setting] if r.is_bran else MIDGRAY
        y = check_interval(cname, sers, f"{r.arm_label} 95% CI", r.ci_low, r.ci_high, color)
        sname = SETTING_NAME[r.bran_setting] if r.is_bran else open_name(op)
        check_point(cname, sers, sname, r.estimate, y, SETTING_COLOR[r.bran_setting] if r.is_bran else None)
        if not r.is_bran:
            check_point(cname, sers, sname + WHITE_SUFFIX, r.estimate, y)
        nb += 1
        yield r, y, sers, geo
    markers = sum(len(s["xs"]) for n, s in sers.items()
                  if not n.endswith("95% CI") and not n.endswith(WHITE_SUFFIX) and n != "Zero")
    report(markers == nb, f"{cname}: {markers} markers for {nb} rows")


# Bar charts (AUROC from tables cbc_ed_d, cbc_ed_f and cbc_ed_g)
def bar_read(frame):
    """Every series of a bar chart. Cached values (what PowerPoint and
    LibreOffice draw) and the workbook cells each cache points at."""
    rng = workbook_values(frame)

    def ref(el):
        return el.find(".//" + qn("c:f")).text
    out = []
    for el in frame.chart._chartSpace.findall(".//" + qn("c:ser")):
        eb = el.find(qn("c:errBars"))
        d = dict(name=ser_name(el), el=el, eb=eb,
                 cats=[v.text for v in el.find(qn("c:cat")).iter(qn("c:v"))],
                 vals=cache(el, "c:val"),
                 wb_name=rng(ref(el.find(qn("c:tx"))))[0],
                 wb_cats=rng(ref(el.find(qn("c:cat")))),
                 wb_vals=rng(ref(el.find(qn("c:val")))))
        if eb is not None:
            d.update(plus=cache(eb, "c:plus"), minus=cache(eb, "c:minus"),
                     wb_plus=rng(ref(eb.find(qn("c:plus")))), wb_minus=rng(ref(eb.find(qn("c:minus")))),
                     err=(eb.find(qn("c:errBarType")).get("val"), eb.find(qn("c:errValType")).get("val")))
        out.append(d)
    return out


def bar_fill(el, idx):
    """(fill, outline) of bar idx, from its c:dPt when it has one, else from the series."""
    sp = None
    for dpt in el.findall(qn("c:dPt")):
        if dpt.find(qn("c:idx")).get("val") == str(idx):
            sp = dpt.find(qn("c:spPr"))
    if sp is None:
        sp = el.find(qn("c:spPr"))
    fill = sp.find(qn("a:solidFill"))
    ln = sp.find(qn("a:ln"))
    lnc = ln.find(".//" + qn("a:srgbClr")) if ln is not None else None
    return (fill.find(qn("a:srgbClr")).get("val") if fill is not None else None,
            lnc.get("val") if lnc is not None else None)


def bar_geometry(frame):
    ml = frame.chart._chartSpace.find(".//" + qn("c:manualLayout"))
    lay = {k: float(ml.find(qn(f"c:{k}")).get("val")) for k in ("x", "y", "w", "h")}
    plot, va = frame.chart.plots[0], frame.chart.value_axis
    return dict(left=frame.left / EMU_MM, top=frame.top / EMU_MM, w=frame.width / EMU_MM, h=frame.height / EMU_MM,
                lay=lay, vlim=(va.minimum_scale, va.maximum_scale), gap=plot.gap_width, overlap=plot.overlap,
                n=len(plot.categories), k=len(plot.series))


def bar_center_y(geo, i, j):
    """Slide y of bar j of category i. Categories run top to bottom (reversed
    axis) and, within a category, the first series is on top."""
    slot = geo["lay"]["h"] * geo["h"] / geo["n"]
    bw = slot / (geo["k"] + geo["gap"] / 100.0)
    return geo["top"] + geo["lay"]["y"] * geo["h"] + (i + 0.5) * slot + (j - (geo["k"] - 1) / 2.0) * bw


def expected_bar_style(r):
    """SpiceMix fills. BRAN in the pastel fill of its setting, references
    light gray, ridge open (white). Every bar has the thin dark outline.
    Returns ((fill, outline), outline width in EMU, description)."""
    if r.is_bran:
        c = SETTING_BAR[r.bran_setting]
        return (c, BAR_EDGE), 6350, f"{c} with the dark outline"
    if bool(r.get("is_reference", False)):
        return (GRAY_FILL, BAR_EDGE), 6350, "light gray with the dark outline"
    return (WHITE, BAR_EDGE), 9525, "open white with the dark outline"


def bar_line_width(el, idx):
    sp = None
    for dpt in el.findall(qn("c:dPt")):
        if dpt.find(qn("c:idx")).get("val") == str(idx):
            sp = dpt.find(qn("c:spPr"))
    if sp is None:
        sp = el.find(qn("c:spPr"))
    ln = sp.find(qn("a:ln"))
    return int(ln.get("w")) if ln is not None and ln.get("w") else None


def errbar_style(eb):
    ln = eb.find(qn("c:spPr")).find(qn("a:ln"))
    c = ln.find(".//" + qn("a:srgbClr"))
    return (c.get("val") if c is not None else None), int(ln.get("w"))


def plot_frame(frame):
    pa = frame.chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    sps = pa.findall(qn("c:spPr"))
    if len(sps) != 1:
        return None
    ln = sps[0].find(qn("a:ln"))
    c = ln.find(".//" + qn("a:srgbClr")) if ln is not None else None
    return (c.get("val") if c is not None else None), sps[0].find(qn("a:noFill")) is not None


def bar_value_x(geo, v):
    f = (v - geo["vlim"][0]) / (geo["vlim"][1] - geo["vlim"][0])
    return geo["left"] + (geo["lay"]["x"] + f * geo["lay"]["w"]) * geo["w"]


VALUE_BOXES = set()


def bar_panel(cname, cats, groups, title, raw, vmax):
    """groups = [(series name, rows top to bottom)]. raw maps (subplot,
    arm_key) to the estimate text of the CSV. Returns the slide y of every
    bar by arm_key and the geometry."""
    frame = charts[cname]
    chart = frame.chart
    report(chart.chart_type == XL_CHART_TYPE.BAR_CLUSTERED, f"{cname}: native horizontal clustered bar chart")
    report(chart._chartSpace.find(".//" + qn("c:scatterChart")) is None
           and chart._chartSpace.find(".//" + qn("c:barDir")).get("val") == "bar",
           f"{cname}: no XY series, bars are horizontal")
    check_title(cname, title)
    sers = bar_read(frame)
    geo = bar_geometry(frame)
    report([s["name"] for s in sers] == [g for g, _ in groups] == [s["wb_name"] for s in sers],
           f"{cname}: series {[g for g, _ in groups]} in the chart and in the workbook")
    report(all(s["cats"] == cats and s["wb_cats"] == cats for s in sers),
           f"{cname}: categories top to bottom {cats}, cached and in the workbook")
    report(list(chart.plots[0].categories) == cats, f"{cname}: python-pptx reads the same categories")
    report(geo["vlim"][0] == AUROC_BASE, f"{cname}: bars start at {AUROC_BASE} (chance)")
    report(geo["vlim"][1] == vmax, f"{cname}: value axis ends at {vmax}")
    report(plot_frame(frame) == (INK, True), f"{cname}: plot area boxed by a thin black frame, no fill")
    plot_right = geo["left"] + (geo["lay"]["x"] + geo["lay"]["w"]) * geo["w"]
    report(chart.category_axis.reverse_order and geo["overlap"] == 0,
           f"{cname}: first category on top, bars of a category side by side (overlap 0)")
    nbars, ys = 0, {}
    for j, ((gname, rows), s, ps) in enumerate(zip(groups, sers, chart.plots[0].series)):
        est = [float(r.estimate) for r in rows]
        minus = [r.estimate - r.ci_low for r in rows]
        plus = [r.ci_high - r.estimate for r in rows]
        report(s["vals"] == est and list(ps.values) == est and s["wb_vals"] == est,
               f"{cname}: {gname} bar values equal the CSV estimates (cache, python-pptx, workbook) {est}")
        ok = s["eb"] is not None and s["err"] == ("both", "cust")
        report(ok, f"{cname}: {gname} has custom error bars in both directions")
        if not ok:
            continue
        report(errbar_style(s["eb"]) == (INK, 6350), f"{cname}: {gname} intervals are black, 0.5 pt")
        report(s["minus"] == minus and s["wb_minus"] == minus,
               f"{cname}: {gname} lower distances equal estimate minus ci_low (c:minus cache and workbook)")
        report(s["plus"] == plus and s["wb_plus"] == plus,
               f"{cname}: {gname} upper distances equal ci_high minus estimate (c:plus cache and workbook)")
        back = all(abs((v - m) - r.ci_low) < 1e-15 and abs((v + p) - r.ci_high) < 1e-15
                   for v, m, p, r in zip(s["vals"], s["minus"], s["plus"], rows))
        report(back, f"{cname}: {gname} error bar ends give back ci_low and ci_high")
        for i, r in enumerate(rows):
            nbars += 1
            inside = geo["vlim"][0] < r.ci_low and r.ci_high < geo["vlim"][1]
            report(inside, f"{cname}: {r.arm_label} bar and interval inside the axis {geo['vlim']}")
            style, width, what = expected_bar_style(r)
            report(bar_fill(s["el"], i) == style, f"{cname}: {r.arm_label} bar is {what}")
            report(bar_line_width(s["el"], i) == width, f"{cname}: {r.arm_label} outline {width / 12700} pt")
            y = bar_center_y(geo, i, j)
            # Printed value. Raw CSV text, rounded half up to three decimals.
            text = raw[(r.subplot, r.arm_key)]
            want = half_up(text)
            report(float(text) == float(r.estimate), f"{cname}: raw CSV text of {r.arm_label} reads back as the estimate")
            vb = texts.get(f"Value {cname} | {r.arm_label}")
            VALUE_BOXES.add(f"Value {cname} | {r.arm_label}")
            ok = vb is not None and vb.text_frame.text == want
            report(ok, f"{cname}: {r.arm_label} prints '{want}' (CSV {text}, half up)")
            if vb is not None:
                runs = [rn for p in vb.text_frame.paragraphs for rn in p.runs]
                l, t = vb.left / EMU_MM, vb.top / EMU_MM
                rgt = l + B_text_width(vb.text_frame.text)
                report(abs(t + vb.height / EMU_MM / 2 - y) < 0.05, f"{cname}: value of {r.arm_label} centered on its bar")
                report(l > bar_value_x(geo, r.ci_high), f"{cname}: value of {r.arm_label} starts right of its interval")
                report(rgt < plot_right, f"{cname}: value of {r.arm_label} ends inside the frame "
                                         f"({rgt:.2f} < {plot_right:.2f} mm)")
                report(all(rn.font.size.pt == VALUE_PT and rn.font.color.rgb == TK.rgb(INK) and not rn.font.bold
                           for rn in runs) and vb.text_frame.word_wrap is False,
                       f"{cname}: value of {r.arm_label} is {VALUE_PT} pt black, not bold, no wrap")
            tb = texts.get(f"Row label {cname} | {r.arm_label}")
            report(tb is not None and tb.text_frame.text == r.arm_label
                   and abs((tb.top + tb.height / 2) / EMU_MM - y) < 0.05,
                   f"{cname}: row label '{r.arm_label}' present and centered on its bar")
            ys[r.arm_key] = y
    report(nbars == sum(len(rows) for _, rows in groups), f"{cname}: {nbars} bars")
    return ys, geo


# Panel a
cname = "Panel a chart"
sers, geo = chart_checks(cname)
check_title(cname, "MAE relative to training median")
for key in ["ridge", "bran_without_retina", "bran_with_retina"]:
    d = A[A.series_key == key].sort_values("value_order")
    s = sers[d.series_label.iloc[0]]
    report(s["xs"] == d.mae_ratio_to_training_median.tolist(), f"{cname}: {d.series_label.iloc[0]} ratios")
    if d.is_bran.iloc[0]:
        report(marker_fill(s["el"])[0] == SETTING_COLOR[d.bran_setting.iloc[0]],
               f"{cname}: {d.series_label.iloc[0]} color")
    else:
        report(sers[d.series_label.iloc[0] + WHITE_SUFFIX]["xs"] == d.mae_ratio_to_training_median.tolist(),
               f"{cname}: {d.series_label.iloc[0]} white center ratios")
report(A.ci_low.isna().all() and not any(n.endswith("CI") for n in sers), f"{cname}: no intervals, as in the source")
report(sers["Training median, ratio 1"]["xs"] == [1.0, 1.0], f"{cname}: dashed line at 1")
mid = sers["BRAN without retina"]
for (_, r), y in zip(A[A.series_key == "bran_without_retina"].sort_values("value_order").iterrows(), mid["ys"]):
    check_label(cname, r.display_label, y, geo)

# Panel b, BRAN minus ridge for the retina-and-age and panel-hidden patterns (table cbc_ed_e)
cname = "Panel b chart"
sers, geo = chart_checks(cname)
check_title(cname, "BRAN minus Ridge MAE (% of median MAE)")
rows = {}
for so in [1, 2]:
    d = E[E.series_order == so].sort_values("value_order")
    s = sers[d.series_label.iloc[0]]
    report(s["xs"] == d.difference_pct_of_training_median_mae.tolist()
           and marker_fill(s["el"])[0] == SETTING_COLOR[d.bran_setting.iloc[0]], f"{cname}: {d.series_label.iloc[0]}")
    for (_, r), y in zip(d.iterrows(), s["ys"]):
        yi = check_interval(cname, sers, f"{r.series_label}, {r.display_label} 95% CI", r.ci_low, r.ci_high,
                            SETTING_COLOR[r.bran_setting])
        report(yi == y, f"{cname}: {r.series_label}, {r.display_label} interval on its point row")
        rows.setdefault(r.value_order, []).append(y)
report(all(ys[0] > ys[1] for ys in rows.values()), f"{cname}: Retina and age only drawn above Panel hidden, with retina")
for _, r in E.drop_duplicates("value_order").iterrows():
    check_label(cname, r.display_label, sum(rows[r.value_order]) / 2, geo)
report(sers["Zero"]["xs"] == [0.0, 0.0], f"{cname}: zero line")
ga, gb = geometry(charts["Panel a chart"]), geo
report(abs((ga["top"] + (ga["lay"]["y"] + ga["lay"]["h"]) * ga["h"]) - (gb["top"] + (gb["lay"]["y"] + gb["lay"]["h"]) * gb["h"])) < 0.01,
       "a and b share one axis line, so their value rows read across")
# Table cbc_ed_b (BRAN without retina minus ridge) is not drawn. Its values stay in the Source Data.
report(not any(n.startswith("Panel h") for n in charts), "no chart keeps the old panel letter h")
report(sorted(n.split(" chart")[0] for n in charts) == sorted(
    ["Panel a", "Panel b", "Panel c", "Panel d", "Panel e", "Panel e", "Panel f", "Panel f", "Panel g", "Panel g"]),
    f"charts are exactly a, b, c, d, e (bars and difference), f (bars and difference), g (two plots): {sorted(charts)}")

# Panel c, hemoglobin MAE below 12 g/dL, four arms
unit = C.unit_label.iloc[0]
cu = C[C.subplot == "mae"].sort_values("row_order")
report(cu.arm_key.tolist() == ["training_median", "ridge", "bran_without_retina", "bran_with_retina"],
       f"c: the four arms are training median, ridge, BRAN without and with retina ({cu.arm_key.tolist()})")
for r, y, sers, geo in arm_panel("Panel c chart MAE", cu, f"MAE ({unit})"):
    check_label("Panel c chart MAE", r.arm_label, y, geo)
report("Panel c chart paired difference" not in charts, "c: the paired-difference plot is not drawn (values in Source Data)")

# Panel d, downstream macro AUROC, training median, ridge and BRAN with retina
D_DRAWN = ["training_median", "ridge", "bran_with_retina"]
du = D[(D.subplot == "macro_auroc") & D.arm_key.isin(D_DRAWN)].sort_values("row_order")
report(du.arm_key.tolist() == D_DRAWN, f"d: drawn arms are {D_DRAWN}")
du_rows = [r for _, r in du.iterrows()]
bar_panel("Panel d chart macro AUROC", du.arm_label.tolist(), [("Macro AUROC", du_rows)], "Macro AUROC",
          RAW["d"], 0.8)
report(du[du.is_reference].arm_key.tolist() == ["training_median"], "d: the one light gray reference bar is the training median")
report(du[~du.is_bran & ~du.is_reference].arm_key.tolist() == ["ridge"], "d: the one open bar is ridge")
report("Panel d chart paired difference" not in charts, "d: the paired-difference plot is not drawn (values in Source Data)")

# Panel e, the other downstream arms with one paired difference (table cbc_ed_g)
gu = G[G.subplot == "macro_auroc"].sort_values("row_order")
gy, ggeo = bar_panel("Panel e chart macro AUROC", gu.arm_label.tolist(),
                     [("Macro AUROC", [r for _, r in gu.iterrows()])], "Macro AUROC", RAW["g"], 0.8)
report(gu[gu.is_reference].arm_key.tolist() == ["observed_cbc", "training_median", "no_cbc_input"],
       "e: the light gray reference bars are observed CBC, training median and no CBC input")
gl = G[G.subplot == "paired_difference"].sort_values("row_order")
report(gl.interval_type.str.startswith("Bonferroni").all(), "e: the paired difference carries a Bonferroni interval")
for r, y, sers, geo in arm_panel("Panel e chart paired difference", gl, "Paired AUROC difference"):
    check_label("Panel e chart paired difference", r.arm_label, y, geo)
    report(geo["top"] > ggeo["top"] + ggeo["h"], "e: the difference plot sits below the bars")
dd = D.set_index(["subplot", "arm_key"])
same = all(dd.loc[(r.subplot, r.arm_key), ["estimate", "ci_low", "ci_high"]].tolist()
           == [r.estimate, r.ci_low, r.ci_high] for _, r in G.iterrows())
report(same, "e: every value equals the row of the same arm in the d table")
undrawn_d = set(D[D.subplot == "macro_auroc"].arm_key) - set(D_DRAWN)
report(undrawn_d <= set(gu.arm_key), f"every downstream arm left out of d is drawn in e ({sorted(undrawn_d)})")

# Panel f
fu = F[F.subplot == "auroc"].sort_values("row_order")
f_bran = [r for _, r in fu[fu.is_bran].iterrows()]
f_ridge = [fu[~fu.is_bran & (fu.pair_setting == r.pair_setting)].iloc[0] for r in f_bran]
report(all(len(fu[~fu.is_bran & (fu.pair_setting == r.pair_setting)]) == 1 for r in f_bran)
       and len(f_bran) + len(f_ridge) == len(fu), "f: every BRAN setting has exactly one matched ridge row")
f_ys, _ = bar_panel("Panel f chart AUROC", [r.arm_label for r in f_bran],
                    [("BRAN", f_bran), ("Matched ridge", f_ridge)], "AUROC", RAW["f"], 0.9)
report(sorted(f_ys, key=f_ys.get) == fu.arm_key.tolist(), "f: bars top to bottom follow the CSV row order")
fl = F[F.subplot == "paired_difference"].sort_values("row_order")
for r, y, sers, geo in arm_panel("Panel f chart paired difference", fl, "Paired AUROC difference"):
    check_label("Panel f chart paired difference", r.arm_label, y, geo)

# Panel g (table cbc_ed_h)
arm_rows = {}
for sub, title in [("calibration_slope", "Calibration slope"), ("observed_over_expected", "Observed over expected")]:
    cname = f"Panel g chart {title.lower()}"
    sers, geo = chart_checks(cname)
    check_title(cname, title)
    d = H[H.subplot == sub].sort_values(["arm_order", "map_order"])
    drawn = d[~d.off_scale]
    for _, r in drawn.iterrows():
        color = SETTING_COLOR[r.bran_setting] if r.is_bran else MIDGRAY
        y = check_interval(cname, sers, f"{r.arm_label}, {r.map_label} 95% CI", r.ci_low, r.ci_high, color)
        if r.is_bran:
            check_point(cname, sers, r.arm_label, r.estimate, y, color)
        else:
            check_point(cname, sers, f"Ridge and references, {r.map_label}", r.estimate, y)
            check_point(cname, sers, f"Ridge and references, {r.map_label}{WHITE_SUFFIX}", r.estimate, y)
        arm_rows.setdefault((sub, r.arm_order), []).append(y)
    for _, r in d[d.off_scale].iterrows():
        drawn_any = any(r.estimate in s["xs"] or r.ci_low in s["xs"] for s in sers.values())
        report(not drawn_any and f"{r.arm_label}, {r.map_label} 95% CI" not in sers,
               f"{cname}: off-scale {r.arm_label}, {r.map_label} ({r.estimate}) not drawn")
    for _, r in H[H.is_bran].drop_duplicates("arm_order").iterrows():
        el = sers[r.arm_label]["el"]
        dpts = el.findall(qn("c:dPt"))
        sym = el.find(qn("c:marker")).find(qn("c:symbol")).get("val")
        ok = sym == "circle" and len(dpts) == 1 and dpts[0].find(qn("c:idx")).get("val") == "1" \
            and dpts[0].find(".//" + qn("c:symbol")).get("val") == "square"
        report(ok, f"{cname}: {r.arm_label} logistic map circle, normal residual map square")
    markers = sum(len(s["xs"]) for n, s in sers.items()
                  if not n.endswith("95% CI") and not n.endswith(WHITE_SUFFIX) and not n.startswith("Reference"))
    report(markers == len(drawn), f"{cname}: {markers} markers for {len(drawn)} drawn rows")
    report(sers["Reference at 1"]["xs"] == [1.0, 1.0], f"{cname}: dashed line at 1")
geo = geometry(charts["Panel g chart observed over expected"])
for _, r in H.drop_duplicates("arm_order").sort_values("arm_order").iterrows():
    ys = arm_rows[("observed_over_expected", r.arm_order)]
    check_label("g", r.arm_label, sum(ys) / 2, geo, label_chart="Panel g chart calibration slope")
off_arms = H[H.off_scale].drop_duplicates("arm_order")
off_boxes = [n for n in texts if n.startswith("Off scale | ")]
report(sorted(off_boxes) == sorted(f"Off scale | {a}" for a in off_arms.arm_label),
       f"g: 'Off scale' printed on exactly {', '.join(off_arms.arm_label)}")
for _, r in off_arms.iterrows():
    tb = texts[f"Off scale | {r.arm_label}"]
    ys = arm_rows[("observed_over_expected", r.arm_order)]
    report(abs((tb.top + tb.height / 2) / EMU_MM - slide_y(geo, sum(ys) / 2)) < 0.05 and tb.text_frame.text == "Off scale",
           f"g: 'Off scale' on the {r.arm_label} row")
report(sorted(H[H.off_scale].estimate.tolist()) == sorted([-0.609, -3.989, 0.208, 0.262]),
       "g: the four off-scale slopes are the ones the spec names")

# Keys
for label in list(A.drop_duplicates("series_key").series_label) + list(E.drop_duplicates("series_key").series_label) \
        + list(H.drop_duplicates("map_key").map_label):
    report(f"Key {label}" in texts and texts[f"Key {label}"].text_frame.text == label, f"key entry '{label}'")

# Printed numbers
numeric = [(n, t.text_frame.text) for n, t in texts.items() if re.search(r"\d", t.text_frame.text)]
others = [(n, t) for n, t in numeric if n not in VALUE_BOXES]
report(not others, f"text boxes printing a number other than the bar values: {len(others)}")
for n, t in others:
    print("          ", n, repr(t))
n_bars = len(du) + len(fu) + len(gu)
report(sorted(n for n, _ in numeric) == sorted(VALUE_BOXES) and len(VALUE_BOXES) == n_bars,
       f"printed numbers are exactly the {n_bars} bar values (d {len(du)}, e {len(gu)}, f {len(fu)}), each checked above")

# Slide
w, h = prs.slide_width / EMU_MM, prs.slide_height / EMU_MM
report(abs(w - 180) < 0.01 and h <= 170, f"slide {w:.1f} x {h:.1f} mm")
for shp in slide.shapes:
    l, t = shp.left / EMU_MM, shp.top / EMU_MM
    r_, b_ = l + shp.width / EMU_MM, t + shp.height / EMU_MM
    if l < -0.01 or t < -0.01 or r_ > w + 0.01 or b_ > h + 0.01:
        report(False, f"{shp.name} runs off the slide ({l:.1f}, {t:.1f}, {r_:.1f}, {b_:.1f})")
colors = set()
for frame in charts.values():
    for el in frame.chart._chartSpace.findall(".//" + qn("a:srgbClr")):
        colors.add(el.get("val"))
for shp in slide.shapes:
    for el in shp._element.iter(qn("a:srgbClr")):
        colors.add(el.get("val"))
allowed = {EYE, BLOOD, SHARED, MIDGRAY, WHITE, "B0B0B0", "000000", BAR_EDGE, BRAN_BAR, EYE_FILL, BLOOD_FILL, GRAY_FILL}
report(colors <= allowed, f"palette only: {sorted(colors)}")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
