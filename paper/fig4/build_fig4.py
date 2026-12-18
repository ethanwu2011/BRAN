"""Figure 4 (BRAN compared with single-modality foundation models) as one
editable PowerPoint slide, in the SpiceMix bar style.

a. Macro AUROC over 26 conditions for five models with the same logistic
   readout on frozen features. BRAN is the BRAN embedding readout, then
   RETFound-Green, DINOv3, VisionFM and Labrador. Vertical bars with 95%
   intervals and the value printed above each bar, on an axis from 0.50.
b. What each model takes in and gives out, a plain table with filled (yes)
   and open (no) circles.
c. Macro AUROC by condition family as three small boxed charts side by side,
   one per family, each with five horizontal bars (BRAN, the three image
   models given the retina and age, raw clinical values with age).

BRAN built-in (the native heads) is not drawn. Figs. 2 and 3 show it, and the
comparison with foundation models uses the same readout on frozen features
for every model. The BRAN embedding bar is labeled "BRAN".

Bars are native PowerPoint column and bar charts (B.Bars). Values and the
lower and upper interval distances live in the embedded workbook, so Edit
Data shows them. Fills follow what a model receives, read from
fig3b_model_inputs.csv. BRAN (both inputs) is slate B.BRAN_BAR, models given
the retina are light blue B.EYE_FILL, models given clinical values are light
red B.BLOOD_FILL. Every bar has the thin dark B.BAR_EDGE outline and black
intervals. Panel a and the BRAN and raw clinical bars of panel c come from
fig3a_macro_auroc.csv and fig3c_family_auroc.csv. The image model bars of
panel c come from fig4c_family_fm.csv, written by
extract/extract_fig4c_family_fm.py. Every CSV is read with full float
precision. Printed values are rounded half up to three decimals. Run with a
Python that has python-pptx.
"""
import io
import re
import sys
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
OUT = bran_paper_config.FIGURE_OUT / "Figure_4.pptx"

a = pd.read_csv(SRC / "fig3a_macro_auroc.csv", float_precision="round_trip").set_index("model")
b = pd.read_csv(SRC / "fig3b_model_inputs.csv").set_index("model")
c = pd.read_csv(SRC / "fig3c_family_auroc.csv", float_precision="round_trip")
fm = pd.read_csv(SRC / "fig4c_family_fm.csv", float_precision="round_trip")

# Drawn label and the source row it reads. BRAN is the BRAN embedding readout.
A_ROWS = [("BRAN", "BRAN embedding"), ("RETFound-Green", "RETFound-Green"), ("DINOv3", "DINOv3"),
          ("VisionFM", "VisionFM"), ("Labrador", "Labrador")]
A_CATS = [lab for lab, _ in A_ROWS]
assert list(a.index) == ["BRAN built-in", "BRAN embedding", "RETFound-Green", "DINOv3", "VisionFM", "Labrador"]
assert set(A_CATS) == set(b.index)
FAMILIES = ["Eye", "Cardiometabolic and vascular", "Other"]
RAW = "Raw clinical values + age"
IMAGE = ["RETFound-Green", "DINOv3", "VisionFM"]
C_CATS = ["BRAN"] + IMAGE + [RAW]          # top to bottom in every small chart
assert set(c.family) == set(FAMILIES) and set(fm.family) == set(FAMILIES)
assert set(fm.model) == set(IMAGE) and len(fm) == len(FAMILIES) * len(IMAGE)
A_VLIM, A_MAJOR = (0.5, 0.75), 0.05
C_VLIM, C_MAJOR = (0.5, 0.80), 0.10
VALUE_PT = B.SIZE - 0.5


def fmt3(v):
    """Three decimals, rounded half up from the full stored value."""
    return str(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def fill_for(label):
    """Bar fill by what a model receives, read from panel b's source data."""
    if label == RAW:
        return B.BLOOD_FILL
    r = b.loc[label]
    if r["Retina"] == "Yes" and r["Clinical"] == "Yes":
        return B.BRAN_BAR
    if r["Retina"] == "Yes":
        return B.EYE_FILL
    if r["Clinical"] == "Yes":
        return B.BLOOD_FILL
    raise ValueError(label)


def dot_color(model):
    """Saturated color for panel b's circles."""
    r = b.loc[model]
    if r["Retina"] == "Yes" and r["Clinical"] == "Yes":
        return B.SHARED
    if r["Retina"] == "Yes":
        return B.EYE
    if r["Clinical"] == "Yes":
        return B.BLOOD
    raise ValueError(model)


def family_rows(fam):
    """(value, low, high) for each panel c category of one family."""
    cf = c[c.family == fam].set_index("arm")
    ff = fm[fm.family == fam].set_index("model")
    out = []
    for cat in C_CATS:
        if cat == "BRAN":
            r = cf.loc["BRAN embedding"]
        elif cat == RAW:
            r = cf.loc[RAW]
        else:
            r = ff.loc[cat]
        out.append((float(r["auroc"]), float(r["ci_low"]), float(r["ci_high"])))
    return out


def exact_workbook(chart):
    """Write the full value into every workbook cell the chart reads.

    The embedded workbook is written by xlsxwriter, which keeps 16
    significant digits, so a few interval distances lose their last digit
    there while the chart cache keeps all 17. This copies each cached value,
    as written in the chart XML, into the cell its reference names, so Edit
    Data shows exactly the plotted numbers."""
    want = {}
    for nr in chart._chartSpace.iter(qn("c:numRef")):
        ref = nr.find(qn("c:f")).text
        m = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", ref)
        assert m and m.group(1) == m.group(3), ref
        col, r0 = m.group(1), int(m.group(2))
        for p in nr.find(qn("c:numCache")).findall(qn("c:pt")):
            want[f"{col}{r0 + int(p.get('idx'))}"] = p.find(qn("c:v")).text
    part = chart.part.chart_workbook.xlsx_part
    zin = zipfile.ZipFile(io.BytesIO(part.blob))
    buf = io.BytesIO()
    done = set()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                root = etree.fromstring(data)
                ns = root.nsmap[None]
                for cell in root.iter(f"{{{ns}}}c"):
                    if cell.get("r") in want:
                        cell.find(f"{{{ns}}}v").text = want[cell.get("r")]
                        done.add(cell.get("r"))
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            zout.writestr(item, data)
    assert done == set(want), sorted(set(want) - done)
    chart.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())


def square_joins(chart):
    """Mitered joins on every bar outline, so PowerPoint draws square bar
    corners. LibreOffice draws outline joins round whatever the file says,
    which at 0.5 pt is not visible."""
    later = {qn(t) for t in ("a:headEnd", "a:tailEnd", "a:extLst")}
    for sp in chart._chartSpace.iter(qn("c:spPr")):
        if sp.getparent().tag not in (qn("c:ser"), qn("c:dPt")):
            continue
        ln = sp.find(qn("a:ln"))
        for tag in ("a:round", "a:bevel", "a:miter"):
            for el in ln.findall(qn(tag)):
                ln.remove(el)
        miter = etree.SubElement(ln, qn("a:miter"))
        miter.set("lim", "800000")
        nxt = [el for el in ln if el.tag in later]
        if nxt:
            nxt[0].addprevious(miter)


def no_wrap_labels(axis):
    """Keep category labels on one line."""
    body = axis._element.find(qn("c:txPr")).find(qn("a:bodyPr"))
    body.set("wrap", "none")


def letter(x, y, ch):
    """Panel letter, trimmed to the letter so it never runs off the slide."""
    tb = fig.letter(x, y, ch)
    tb.width = B.mm(5)
    return tb


def frame_inner(fx, fy, fw, fh, px, py, pw, ph):
    """Inner plot box in chart-frame fractions from slide millimeters."""
    return ((px - fx) / fw, (py - fy) / fh, pw / fw, ph / fh)


def value_labels(bars, cats, rows, tag):
    """Each value printed just beyond its upper interval, BRAN in bold."""
    for i, (cat, (v, _lo, hi)) in enumerate(zip(cats, rows)):
        txt, bold = fmt3(v), cat == "BRAN"
        tw = B.text_width(txt, VALUE_PT, bold) + 0.6
        ctr = bars.bar_center(i, 0)
        if bars.horizontal:
            fig.text(bars.value_to_slide(hi) + 0.7, ctr - 1.1, tw, 2.2, txt, size=VALUE_PT, bold=bold,
                     anchor="m", wrap=False, name=f"Value {tag} | {cat}")
        else:
            fig.text(ctr - tw / 2, bars.value_to_slide(hi) - 0.7 - 2.2, tw, 2.2, txt, size=VALUE_PT,
                     bold=bold, align="c", anchor="b", wrap=False, name=f"Value {tag} | {cat}")


fig = B.Figure(180, 86.5)
n_total = int(c.drop_duplicates("family").n_conditions.sum())

# Panel a
letter(0, 0.5, "a")
AF = (1.0, 3.0, 89.0, 40.5)          # chart frame x, y, w, h
AP = (13.0, 5.0, 75.5, 32.0)         # plot box x, y, w, h
a_rows = [(float(a.loc[src, "auroc"]), float(a.loc[src, "ci_low"]), float(a.loc[src, "ci_high"]))
          for _, src in A_ROWS]
ba = B.Bars(fig, *AF, A_CATS, A_VLIM, horizontal=False, inner=frame_inner(*AF, *AP),
            name="Panel a chart", gap_width=55)
ba.add("Macro AUROC", [r[0] for r in a_rows], [r[1] for r in a_rows], [r[2] for r in a_rows],
       colors=[fill_for(m) for m in A_CATS])
ba.build(vaxis={"major": A_MAJOR, "fmt": "0.00", "title": f"Macro AUROC ({n_total} conditions)"})
no_wrap_labels(ba.chart.category_axis)
square_joins(ba.chart)
exact_workbook(ba.chart)
value_labels(ba, A_CATS, a_rows, "a")

# Panel b
letter(92, 0.5, "b")
HEAD = {
    "Retina": "Retina",
    "Clinical": "Clinical",
    "Either or both": "Either or\nboth",
    "Built-in condition and blood count outputs": "Built-in condition\nand blood count\noutputs",
    "Encoder trained with condition labels": "Encoder trained\nwith condition\nlabels",
}
assert list(b.columns) == list(HEAD)
TX0, TX1 = 95.0, 179.0
widths = [19.0, 10.0, 10.5, 11.0, 16.5, 17.0]
assert abs(sum(widths) - (TX1 - TX0)) < 1e-9
edges = [TX0]
for w in widths:
    edges.append(edges[-1] + w)
centers = [(edges[i] + edges[i + 1]) / 2 for i in range(len(widths))]
top, head_rule, pitch = 4.5, 13.3, 4.2
fig.line(TX0, top, TX1, top, width=0.5, name="Table rule top")
fig.text(TX0, head_rule - 3.3, widths[0], 2.8, "Model", name="Table header Model", wrap=False)
for j, (colname, lab) in enumerate(HEAD.items()):
    tw = B.text_width(lab) + 0.6
    fig.text(centers[j + 1] - tw / 2, top + 0.6, tw, head_rule - top - 1.1, lab, align="c", anchor="b",
             name=f"Table header {colname}", wrap=False)
fig.line(TX0, head_rule, TX1, head_rule, width=0.5, name="Table rule header")
for i, (model, row) in enumerate(b.iterrows()):
    yc = head_rule + pitch * (i + 0.5)
    fig.text(TX0, yc - 1.5, widths[0], 3.0, model, anchor="m", bold=model == "BRAN",
             name=f"Table row {model}", wrap=False)
    col = dot_color(model)
    for j, colname in enumerate(HEAD):
        yes = row[colname] == "Yes"
        fig.oval(centers[j + 1], yc, 1.8, fill=col if yes else None, line=col if yes else B.MIDGRAY,
                 width=0.5, name=f"b | {model} | {colname} | {'Yes' if yes else 'No'}")
bottom = head_rule + pitch * len(b)
fig.line(TX0, bottom, TX1, bottom, width=0.5, name="Table rule bottom")
ky = bottom + 2.6
fig.oval(TX1 - 17.0, ky, 1.8, fill=B.MIDGRAY, line=B.MIDGRAY, width=0.5, name="Key yes")
fig.text(TX1 - 15.4, ky - 1.3, 5, 2.6, "Yes", name="Key yes text", wrap=False)
fig.oval(TX1 - 8.0, ky, 1.8, fill=None, line=B.MIDGRAY, width=0.5, name="Key no")
fig.text(TX1 - 6.4, ky - 1.3, 5, 2.6, "No", name="Key no text", wrap=False)

# Panel c
letter(0, 44.0, "c")
PY, PH = 49.0, 27.5                  # plot top and height, shared by the three charts
PW, GAP, PX0 = 44.0, 8.5, 28.0       # plot width, gap between plots, left edge of the first plot
FY, FH = 48.0, 37.8                  # chart frame top and height
title_y = 45.4
for k, fam in enumerate(FAMILIES):
    px = PX0 + k * (PW + GAP)
    left = px - 3.5 if k else 1.0    # room for the 0.50 tick label, the first frame holds the model names
    cf = (left, FY, px + PW + 2.5 - left, FH)
    rows = family_rows(fam)
    bc = B.Bars(fig, *cf, C_CATS, C_VLIM, horizontal=True, inner=frame_inner(*cf, px, PY, PW, PH),
                name=f"Panel c chart {fam}", gap_width=60)
    bc.add(f"Macro AUROC, {fam}", [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows],
           colors=[fill_for(m) for m in C_CATS])
    vax = {"major": C_MAJOR, "fmt": "0.00"}
    if k == 1:
        vax["title"] = "Macro AUROC"
    bc.build(vaxis=vax, caxis={"hide_labels": k > 0})
    if k == 0:
        no_wrap_labels(bc.chart.category_axis)
    square_joins(bc.chart)
    exact_workbook(bc.chart)
    value_labels(bc, C_CATS, rows, f"c | {fam}")
    n = int(c[c.family == fam].n_conditions.iloc[0])
    assert (c[c.family == fam].n_conditions == n).all() and (fm[fm.family == fam].n_conditions == n).all()
    count = f" ({n} conditions)"
    tw = B.text_width(fam, bold=True) + B.text_width(count) + 0.6
    fig.text(px + PW / 2 - tw / 2, title_y, tw, 2.6, "", runs=[[(fam, {"bold": True}), (count, {})]],
             align="c", name=f"Panel c title {fam}", wrap=False)

fig.save(OUT)
print("wrote", OUT)
