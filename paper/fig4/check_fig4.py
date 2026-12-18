"""Check that every value drawn or printed in Figure_4.pptx equals the source
CSVs, that fills follow what each model receives, that BRAN built-in is not
drawn and that nothing sits off the slide or on top of other text. Bar values
and the error bar distances are read back from the chart XML (the cache that
PowerPoint and LibreOffice draw) and from the embedded workbook (what Edit
Data shows) and compared exactly with the CSV values, read with full float
precision. Printed values are compared with the CSV values rounded half up
to three decimals. Prints FAILURES 0 when everything matches."""
import io
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import openpyxl
import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
PPTX = bran_paper_config.FIGURE_OUT / "Figure_4.pptx"

# Palette written out, so a change in the toolkit shows up here.
EYE, BLOOD, SHARED, WHITE, MIDGRAY, INK = "0072B2", "E41A1C", "222222", "FFFFFF", "7F7F7F", "000000"
BRAN_BAR, EYE_FILL, BLOOD_FILL, BAR_EDGE = "3A4150", "80B8D8", "F28C8E", "22262E"
A_ROWS = [("BRAN", "BRAN embedding"), ("RETFound-Green", "RETFound-Green"), ("DINOv3", "DINOv3"),
          ("VisionFM", "VisionFM"), ("Labrador", "Labrador")]
A_CATS = [lab for lab, _ in A_ROWS]
FIG3A_ORDER = ["BRAN built-in", "BRAN embedding", "RETFound-Green", "DINOv3", "VisionFM", "Labrador"]
FAMILIES = ["Eye", "Cardiometabolic and vascular", "Other"]
FAMILY_KEYS = {"Eye": "eye", "Cardiometabolic and vascular": "cardiometabolic_vascular", "Other": "other"}
RAW = "Raw clinical values + age"
IMAGE = ["RETFound-Green", "DINOv3", "VisionFM"]
IMAGE_KEYS = {"RETFound-Green": "retfound_green_age", "DINOv3": "dinov3_generic_age",
              "VisionFM": "visionfm_last4_age"}
C_CATS = ["BRAN"] + IMAGE + [RAW]
FIG3C_ARMS = {RAW, "BRAN built-in", "BRAN embedding"}
A_VLIM, A_MAJOR = (0.5, 0.75), 0.05
C_VLIM, C_MAJOR = (0.5, 0.80), 0.10
VALUE_PT = 5.5
EMU_MM = 36000
FM_SOURCE = "BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/aggregate.json"

a = pd.read_csv(SRC / "fig3a_macro_auroc.csv", float_precision="round_trip").set_index("model")
b = pd.read_csv(SRC / "fig3b_model_inputs.csv").set_index("model")
c = pd.read_csv(SRC / "fig3c_family_auroc.csv", float_precision="round_trip")
fm = pd.read_csv(SRC / "fig4c_family_fm.csv", float_precision="round_trip")

prs = Presentation(PPTX)
slide = prs.slides[0]
shapes = list(slide.shapes)
by_name = {s.name: s for s in shapes}
charts = {s.name: s for s in shapes if getattr(s, "has_chart", False) and s.has_chart}
texts = {s.name: s.text_frame.text for s in shapes if s.has_text_frame and s.text_frame.text}

bad = 0


def report(ok, *msg):
    global bad
    bad += not ok
    print("ok      " if ok else "MISMATCH", *msg)


def fmt3(v):
    return str(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def expected_fill(label):
    if label == RAW:
        return BLOOD_FILL
    r = b.loc[label]
    if r["Retina"] == "Yes" and r["Clinical"] == "Yes":
        return BRAN_BAR
    return EYE_FILL if r["Retina"] == "Yes" else BLOOD_FILL


def dot_color(model):
    r = b.loc[model]
    if r["Retina"] == "Yes" and r["Clinical"] == "Yes":
        return SHARED
    return EYE if r["Retina"] == "Yes" else BLOOD


def workbook(frame):
    return openpyxl.load_workbook(io.BytesIO(frame.chart.part.chart_workbook.xlsx_part.blob), data_only=True)


def cells(wb, ref):
    """Cell values that Edit Data shows for a reference like Sheet1!$B$2:$B$7."""
    sheet, rng = ref.split("!")
    got = wb[sheet][rng.replace("$", "")]
    if not isinstance(got, tuple):
        return [got.value]
    return [row[0].value for row in got]


def cache(numref):
    return [float(p.find("{*}v").text) for p in numref.find("{*}numCache").findall("{*}pt")]


def fill_of(sp):
    """(fill color, outline color or None, outline width in EMU or None, has miter join)."""
    sf = sp.find("{*}solidFill")
    fill = sf.find("{*}srgbClr").get("val") if sf is not None else None
    ln = sp.find("{*}ln")
    lsf = ln.find("{*}solidFill") if ln is not None else None
    line = lsf.find("{*}srgbClr").get("val") if lsf is not None else None
    width = int(ln.get("w")) if ln is not None and ln.get("w") else None
    miter = ln is not None and ln.find("{*}miter") is not None
    return fill, line, width, miter


def check_bar_style(where, sp, label):
    fill, line, width, miter = fill_of(sp)
    want = expected_fill(label)
    report(fill == want, where, "bar fill", fill, want)
    report(line == BAR_EDGE and width == 6350, where, "thin dark 0.5 pt outline", line, width)
    report(miter, where, "outline has square (mitered) joins")


def check_series(frame, wb, ser, label, est, lo, hi, vlim):
    """Bar values and error bar distances, in the chart cache and the workbook."""
    el = ser._element
    vals = list(ser.values)
    report(vals == est, label, "bar values", vals, est)
    vref = el.find("{*}val").find("{*}numRef")
    report(cache(vref) == est, label, "bar value cache")
    wv = cells(wb, vref.find("{*}f").text)
    report(wv == est and all(isinstance(v, float) for v in wv), label, "workbook bar values", wv)
    eb = el.findall("{*}errBars")
    report(len(eb) == 1, label, "one error bar set", len(eb))
    eb = eb[0]
    report(eb.find("{*}errBarType").get("val") == "both" and eb.find("{*}errValType").get("val") == "cust"
           and eb.find("{*}noEndCap").get("val") == "0", label, "custom two-sided error bars with caps")
    ecol = eb.find("{*}spPr").find("{*}ln").find(".//{*}srgbClr").get("val")
    report(ecol == INK, label, "error bar color black", ecol)
    minus_want = [v - l for v, l in zip(est, lo)]
    plus_want = [h - v for v, h in zip(est, hi)]
    for side, want in (("minus", minus_want), ("plus", plus_want)):
        nr = eb.find("{*}" + side).find("{*}numRef")
        got = cache(nr)
        report(got == want, label, f"error bar {side} distances (cache)", got, want)
        wgot = cells(wb, nr.find("{*}f").text)
        report(wgot == want, label, f"error bar {side} distances (workbook)", wgot, want)
        report(all(d > 0 for d in got), label, f"error bar {side} distances positive")
    # The drawn interval ends land on the CSV bounds up to float rounding.
    report(all(abs((v - m) - l) < 1e-12 and abs((v + p) - h) < 1e-12
               for v, m, p, l, h in zip(est, minus_want, plus_want, lo, hi)), label,
           "value minus and plus distance give the CSV interval")
    report(all(vlim[0] < l and h < vlim[1] for l, h in zip(lo, hi)), label,
           f"every interval inside the {vlim[0]:.2f} to {vlim[1]:.2f} axis")


def check_value_axis(frame, title, vlim, major):
    va = frame.chart.value_axis
    report((va.minimum_scale, va.maximum_scale) == vlim, frame.name, "value axis range",
           va.minimum_scale, va.maximum_scale)
    report(va.major_unit == major, frame.name, f"value axis ticks every {major}", va.major_unit)
    report(va.tick_labels.number_format == "0.00", frame.name, "value axis format", va.tick_labels.number_format)
    t = va.axis_title.text_frame.text if va.has_title else None
    report(t == title, frame.name, "value axis title", repr(t))


def check_boxed(frame):
    sp = frame.chart._chartSpace.find(".//{*}plotArea").find("{*}spPr")
    ln = sp.find("{*}ln") if sp is not None else None
    col = ln.find(".//{*}srgbClr").get("val") if ln is not None and ln.find(".//{*}srgbClr") is not None else None
    report(col == INK, frame.name, "plot area boxed with a thin black frame", col)


def plot_box_mm(frame):
    ml = frame.chart._chartSpace.find(".//{*}plotArea").find("{*}layout").find("{*}manualLayout")
    f = {k: float(ml.find("{*}" + k).get("val")) for k in ("x", "y", "w", "h")}
    fx, fy, fw, fh = (v / EMU_MM for v in (frame.left, frame.top, frame.width, frame.height))
    return fx + f["x"] * fw, fy + f["y"] * fh, f["w"] * fw, f["h"] * fh


def box_mm(s):
    return s.left / EMU_MM, s.top / EMU_MM, (s.left + s.width) / EMU_MM, (s.top + s.height) / EMU_MM


def overlap(p, q):
    return p[0] < q[2] and q[0] < p[2] and p[1] < q[3] and q[1] < p[3]


def label_runs(shape):
    return [r for p in shape.text_frame.paragraphs for r in p.runs]


def check_value_labels(tag, frame, cats, rows, horizontal, vlim):
    """Printed values equal the CSV value rounded half up to three decimals,
    BRAN in bold, each label beside its own bar and beyond its interval."""
    px, py, pw, ph = plot_box_mm(frame)
    n = len(cats)
    boxes = []
    for i, (cat, (v, _lo, hi)) in enumerate(zip(cats, rows)):
        nm = f"Value {tag} | {cat}"
        s = by_name.get(nm)
        report(s is not None, "value label present", nm)
        if s is None:
            continue
        want = fmt3(v)
        report(s.text_frame.text == want, nm, "printed value", repr(s.text_frame.text), want)
        runs = label_runs(s)
        report(runs and all(bool(r.font.bold) == (cat == "BRAN") for r in runs), nm,
               "bold only for BRAN")
        report(runs and all(r.font.size is not None and abs(r.font.size.pt - VALUE_PT) < 1e-9
                            and r.font.name == "Arial" for r in runs), nm, "Arial 5.5 pt")
        bx = box_mm(s)
        boxes.append(bx)
        if horizontal:
            ctr = py + (i + 0.5) * ph / n
            x_hi = px + (hi - vlim[0]) / (vlim[1] - vlim[0]) * pw
            report(abs((bx[1] + bx[3]) / 2 - ctr) < 0.05, nm, "centered on its bar",
                   round((bx[1] + bx[3]) / 2, 2), round(ctr, 2))
            report(bx[0] >= x_hi, nm, "starts beyond the upper interval", round(bx[0], 2), round(x_hi, 2))
            report(bx[2] <= px + pw, nm, "inside the plot box on the right", round(bx[2], 2), round(px + pw, 2))
        else:
            ctr = px + (i + 0.5) * pw / n
            y_hi = py + (1 - (hi - vlim[0]) / (vlim[1] - vlim[0])) * ph
            report(abs((bx[0] + bx[2]) / 2 - ctr) < 0.05, nm, "centered over its bar",
                   round((bx[0] + bx[2]) / 2, 2), round(ctr, 2))
            report(bx[3] <= y_hi, nm, "sits above the upper interval", round(bx[3], 2), round(y_hi, 2))
            report(bx[1] >= py, nm, "inside the plot box at the top", round(bx[1], 2), round(py, 2))
    report(not any(overlap(p, q) for i, p in enumerate(boxes) for q in boxes[i + 1:]), tag,
           "value labels do not overlap each other")


n_total = int(c.drop_duplicates("family").n_conditions.sum())

# Palette and sources
report((B.BRAN_BAR, B.EYE_FILL, B.BLOOD_FILL, B.BAR_EDGE) == (BRAN_BAR, EYE_FILL, BLOOD_FILL, BAR_EDGE),
       "toolkit bar palette as expected", B.BRAN_BAR, B.EYE_FILL, B.BLOOD_FILL, B.BAR_EDGE)
report(list(a.index) == FIG3A_ORDER, "fig3a model order matches the spec order", list(a.index))
report(set(c.family) == set(FAMILIES) and set(c.arm) == FIG3C_ARMS, "fig3c families and arms as expected")
report(len(fm) == 9 and set(fm.family) == set(FAMILIES) and set(fm.model) == set(IMAGE),
       "fig4c_family_fm holds the three image models in the three families", len(fm))
report(fm.groupby("family").model.apply(list).to_dict() == {f: IMAGE for f in FAMILIES},
       "fig4c_family_fm model order within each family")
report(set(fm.source_file) == {FM_SOURCE}, "fig4c_family_fm source file recorded", set(fm.source_file))
report(fm.source_sha256.nunique() == 1 and re.fullmatch(r"[0-9a-f]{64}", fm.source_sha256.iloc[0]) is not None,
       "fig4c_family_fm one sha256 recorded for the source")
report(all(r.source_key == f"results/absolute/groups/{FAMILY_KEYS[r.family]}/arms/{IMAGE_KEYS[r.model]}"
           and r.family_key == FAMILY_KEYS[r.family] and r.arm_key == IMAGE_KEYS[r.model]
           for r in fm.itertuples()), "fig4c_family_fm source key matches each family and model")
report((fm.inputs == "retina and age").all() and (fm.readout == "tuned_logistic").all(),
       "fig4c_family_fm image models given the retina and age, tuned logistic readout")
report((fm.bootstrap_draws == 1000).all(), "fig4c_family_fm intervals from 1,000 bootstrap draws")
report(((fm.ci_low < fm.auroc) & (fm.auroc < fm.ci_high)).all(), "fig4c_family_fm each value inside its interval")
for m in IMAGE:
    report(b.loc[m, "Retina"] == "Yes" and b.loc[m, "Clinical"] == "No", "fig3b", m, "given the retina only")
for fam in FAMILIES:
    n3c = set(c[c.family == fam].n_conditions)
    nfm = set(fm[fm.family == fam].n_conditions)
    report(len(n3c) == 1 and n3c == nfm, fam, "condition count agrees between fig3c and fig4c_family_fm", n3c, nfm)
report(n_total == 26, "family sizes sum to 26 conditions", n_total)

# BRAN built-in is not drawn
builtin_vals = {float(a.loc["BRAN built-in", "auroc"])} | set(c[c.arm == "BRAN built-in"].auroc.astype(float))
for nm, fr in charts.items():
    wb = workbook(fr)
    strings = [str(v) for ws in wb for row in ws.iter_rows(values_only=True) for v in row if v is not None]
    cats_names = [str(x) for p in fr.chart.plots for x in p.categories] + [s.name for p in fr.chart.plots for s in p.series]
    report(not any("built-in" in s.lower() for s in strings + cats_names), nm, "no BRAN built-in category, series or cell")
    drawn = [v for p in fr.chart.plots for s in p.series for v in s.values]
    report(not (set(drawn) & builtin_vals), nm, "no bar carries a BRAN built-in value")
report(not any("bran built-in" in t.lower() for t in texts.values()), "no text box names BRAN built-in")
report(not [n for n in by_name if n.startswith("Key c ")], "old panel c key removed, every bar is named directly")

# Panel a
fa = charts["Panel a chart"]
wa = workbook(fa)
pa = fa.chart.plots[0]
report(fa.chart._chartSpace.find(".//{*}barChart") is not None
       and fa.chart._chartSpace.find(".//{*}barDir").get("val") == "col", "Panel a is a vertical column chart")
cats = list(pa.categories)
report(cats == A_CATS, "Panel a categories", cats)
report(cells(wa, pa.series[0]._element.find("{*}cat").find(".//{*}f").text) == A_CATS,
       "Panel a workbook categories")
report(not fa.chart.category_axis.reverse_order, "Panel a models run left to right")
report(fa.chart._chartSpace.find(".//{*}catAx").find("{*}crosses").get("val") == "autoZero" and A_VLIM[0] > 0,
       "Panel a category axis at the bottom (zero lies below the axis)")
report(len(pa.series) == 1, "Panel a holds one series", len(pa.series))
sa = pa.series[0]
a_rows = [(float(a.loc[s, "auroc"]), float(a.loc[s, "ci_low"]), float(a.loc[s, "ci_high"])) for _, s in A_ROWS]
check_series(fa, wa, sa, "Panel a", [r[0] for r in a_rows], [r[1] for r in a_rows], [r[2] for r in a_rows], A_VLIM)
report(sa.values[0] == float(a.loc["BRAN embedding", "auroc"]), "Panel a BRAN bar is the BRAN embedding readout")
dpts = {int(d.find("{*}idx").get("val")): d for d in sa._element.findall("{*}dPt")}
report(sorted(dpts) == list(range(len(A_CATS))), "Panel a every bar carries its own fill", sorted(dpts))
for i, m in enumerate(A_CATS):
    if i in dpts:
        check_bar_style(f"Panel a {m}", dpts[i].find("{*}spPr"), m)
check_value_axis(fa, f"Macro AUROC ({n_total} conditions)", A_VLIM, A_MAJOR)
report(fa.chart.category_axis._element.find("{*}tickLblPos").get("val") != "none",
       "Panel a model names are the native axis labels")
report(fa.chart.category_axis._element.find("{*}txPr").find("{*}bodyPr").get("wrap") == "none",
       "Panel a model names never wrap")
check_boxed(fa)
check_value_labels("a", fa, A_CATS, a_rows, horizontal=False, vlim=A_VLIM)

# Panel b
ovals = [s for s in shapes if s.name.startswith("b | ")]
report(len(ovals) == b.shape[0] * b.shape[1], "Panel b circle count", len(ovals), b.shape[0] * b.shape[1])
seen = set()
for s in ovals:
    _, model, colname, yn = s.name.split(" | ")
    seen.add((model, colname))
    want = b.loc[model, colname]
    report(yn == want, "Panel b", model, colname, yn, want)
    sp = s._element.spPr
    solid = sp.find("{*}solidFill")
    if want == "Yes":
        got = solid.find("{*}srgbClr").get("val") if solid is not None else None
        report(got == dot_color(model), "Panel b filled circle color", model, colname, got)
    else:
        report(solid is None and sp.find("{*}noFill") is not None, "Panel b open circle", model, colname)
report(seen == {(m, k) for m in b.index for k in b.columns}, "Panel b covers every cell of fig3b")
for m in b.index:
    report(texts.get(f"Table row {m}") == m, "Panel b row label", m)
report("BRAN" in b.index and texts.get("Table row BRAN") == "BRAN", "Panel b keeps its BRAN row")
row_tops = [by_name[f"Table row {m}"].top for m in b.index]
report(row_tops == sorted(row_tops), "Panel b rows follow the CSV order")

# Panel c
plot_boxes, title_boxes = [], []
for k, fam in enumerate(FAMILIES):
    nm = f"Panel c chart {fam}"
    fc = charts.get(nm)
    report(fc is not None, nm, "present")
    if fc is None:
        continue
    wc = workbook(fc)
    pc = fc.chart.plots[0]
    report(fc.chart._chartSpace.find(".//{*}barDir").get("val") == "bar", nm, "is a horizontal bar chart")
    cats = list(pc.categories)
    report(cats == C_CATS, nm, "categories", cats)
    report(cells(wc, pc.series[0]._element.find("{*}cat").find(".//{*}f").text) == C_CATS, nm,
           "workbook categories")
    report(fc.chart.category_axis.reverse_order, nm, "categories run top to bottom")
    report(fc.chart.value_axis._element.find("{*}crosses").get("val") == "max", nm, "value axis at the bottom")
    report(len(pc.series) == 1, nm, "holds one series", len(pc.series))
    ser = pc.series[0]
    report(ser.name == f"Macro AUROC, {fam}", nm, "series name", ser.name)
    wname = cells(wc, ser._element.find("{*}tx").find(".//{*}f").text)[0]
    report(wname == f"Macro AUROC, {fam}", nm, "workbook series name", wname)
    cf = c[c.family == fam].set_index("arm")
    ff = fm[fm.family == fam].set_index("model")
    rows = []
    for cat in C_CATS:
        r = cf.loc["BRAN embedding"] if cat == "BRAN" else cf.loc[RAW] if cat == RAW else ff.loc[cat]
        rows.append((float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])))
    check_series(fc, wc, ser, nm, [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], C_VLIM)
    report(ser.values[0] == float(cf.loc["BRAN embedding", "auroc"]) and ser.values[-1] == float(cf.loc[RAW, "auroc"]),
           nm, "BRAN is the BRAN embedding readout and the last bar is raw clinical values with age")
    dpts = {int(d.find("{*}idx").get("val")): d for d in ser._element.findall("{*}dPt")}
    report(sorted(dpts) == list(range(len(C_CATS))), nm, "every bar carries its own fill", sorted(dpts))
    for i, m in enumerate(C_CATS):
        if i in dpts:
            check_bar_style(f"{nm} {m}", dpts[i].find("{*}spPr"), m)
    check_value_axis(fc, "Macro AUROC" if k == 1 else None, C_VLIM, C_MAJOR)
    lbl = fc.chart.category_axis._element.find("{*}tickLblPos").get("val")
    if k == 0:
        report(lbl != "none", nm, "model names are the native axis labels of the first chart")
        report(fc.chart.category_axis._element.find("{*}txPr").find("{*}bodyPr").get("wrap") == "none", nm,
               "model names never wrap")
    else:
        report(lbl == "none", nm, "model names hidden, rows align with the first chart")
    check_boxed(fc)
    check_value_labels(f"c | {fam}", fc, C_CATS, rows, horizontal=True, vlim=C_VLIM)
    pb = plot_box_mm(fc)
    plot_boxes.append(pb)
    # Family title with its condition count, centered over its chart.
    n = int(cf.n_conditions.iloc[0])
    tn = f"Panel c title {fam}"
    t = texts.get(tn)
    report(t == f"{fam} ({n} conditions)", "Panel c title", repr(t))
    runs = by_name[tn].text_frame.paragraphs[0].runs if tn in by_name else []
    report(len(runs) == 2 and runs[0].text == fam and runs[0].font.bold and not runs[1].font.bold,
           "Panel c title family in bold", fam)
    if tn in by_name:
        bx = box_mm(by_name[tn])
        title_boxes.append(bx)
        report(abs((bx[0] + bx[2]) / 2 - (pb[0] + pb[2] / 2)) < 0.05, "Panel c title centered over its chart", fam)
        report(bx[3] <= pb[1], "Panel c title above its chart", fam)
report(len(plot_boxes) == 3 and all(abs(p[1] - plot_boxes[0][1]) < 1e-6 and abs(p[2] - plot_boxes[0][2]) < 1e-6
                                    and abs(p[3] - plot_boxes[0][3]) < 1e-6 for p in plot_boxes),
       "Panel c plot boxes share top, width and height, so rows align")
report(all(plot_boxes[i][0] + plot_boxes[i][2] < plot_boxes[i + 1][0] for i in range(len(plot_boxes) - 1)),
       "Panel c plot boxes side by side without overlap")
report(len(title_boxes) == 3 and not any(overlap(p, q) for i, p in enumerate(title_boxes)
                                          for q in title_boxes[i + 1:]), "Panel c titles do not overlap")

# The adverse eye-family comparison the legend states is drawn (three image
# models given the retina and age at 0.717 to 0.719 against 0.703 for BRAN).
eye_fm = fm[fm.family == "Eye"].auroc.astype(float)
eye_bran = float(c[(c.family == "Eye") & (c.arm == "BRAN embedding")].auroc.iloc[0])
report((eye_fm > eye_bran).all(), "Panel c eye family, every image model above BRAN, as the legend states")
report((fmt3(eye_fm.min()), fmt3(eye_fm.max()), fmt3(eye_bran)) == ("0.717", "0.719", "0.703"),
       "Panel c eye family printed values match the legend sentence", fmt3(eye_fm.min()), fmt3(eye_fm.max()),
       fmt3(eye_bran))

# Layout
W, H = prs.slide_width, prs.slide_height
for s in shapes:
    if s.shape_type == MSO_SHAPE_TYPE.LINE or s.width is None:
        continue
    inside = s.left >= 0 and s.top >= 0 and s.left + s.width <= W and s.top + s.height <= H
    if not inside:
        report(False, "off the slide", s.name)
report(W == 180 * EMU_MM and H <= 170 * EMU_MM, "slide 180 mm wide and at most 170 mm high", H / EMU_MM)
report(box_mm(fa)[3] <= box_mm(by_name["Panel c"])[1], "Panel a chart ends above the panel c letter")
expected_charts = {"Panel a chart"} | {f"Panel c chart {f}" for f in FAMILIES}
report(set(charts) == expected_charts, "Figure holds exactly the expected charts", sorted(charts))
frames = [box_mm(charts[n]) for n in sorted(expected_charts) if n in charts]
report(not any(overlap(p, q) for i, p in enumerate(frames) for q in frames[i + 1:]), "chart frames do not overlap")
tboxes = [(s.name, box_mm(s)) for s in shapes if s.has_text_frame and s.text_frame.text]
clash = [(p, q) for i, (p, bp) in enumerate(tboxes) for q, bq in tboxes[i + 1:] if overlap(bp, bq)]
report(not clash, "no text box overlaps another", clash)
report(all(s.text_frame.word_wrap is False for s in shapes if s.has_text_frame and s.text_frame.text),
       "every text box has wrapping off, so no word breaks across lines")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
