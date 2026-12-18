"""Extended Data Figure 2 as one editable PowerPoint slide.

A forest plot of paired AUROC differences, BRAN minus the strongest comparator
in each analysis. The plot is a native PowerPoint XY chart with one series per
row, so Edit Data shows every number. Row labels, group headings and the
printed values are text boxes placed with `to_slide`. Every number comes from
ed2_paired_auroc_difference.csv. Run with a Python that has python-pptx.

Each row series has four points in the order estimate, estimate, ci_low,
ci_high, joined by one line. The first point carries the outer square marker
and the second a smaller inner square on top of it. The inner square is white for an
open marker and the marker color otherwise. LibreOffice ignores marker borders
and draws earlier series over later ones, the reverse of PowerPoint. Keeping
the interval and both markers in one series, and drawing the open marker as a
white square over a dark one, makes PowerPoint and LibreOffice draw the same
picture. Markers are drawn over their own line in both. The estimate is
therefore listed twice in Edit Data. Change both cells if it ever changes.
"""
import io
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx.enum.chart import XL_MARKER_STYLE
from pptx.oxml.ns import qn
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
OUT = bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_2.pptx"
CSV = SRC / "ed2_paired_auroc_difference.csv"

MINUS = "-"

# Marker class from the CSV column interval_vs_zero, never from rounded numbers.
# (outer square color, inner square color)
MARKER = {
    "above zero": (B.SHARED, B.SHARED),
    "includes zero": (B.SHARED, B.WHITE),
    "below zero": (B.GRAY, B.GRAY),
}
OUTER_PT, INNER_PT = 5, 4

# Layout constants (mm).
W, H = 180, 62
GROUP_X = 0.0          # group headings, left edge
LABEL_R = 65.5         # row labels, right edge
PX0, PX1 = 68.0, 146.0  # inner plot area, left and right
VALUE_X = 149.0        # printed values, left edge
RIGHT = 178.0          # right end of the group rules
TOP = 1.0              # chart frame top
PITCH = 5.0            # row pitch
XLIM = (-0.04, 0.05)
YLIM = (0.4, 10.6)
PAD_X = 5.0            # chart frame margin either side of the plot, for tick labels
INNER_TOP = 0.5        # chart frame margin above the plot
FRAME_H = 60.5


DECIMALS = 3  # The manuscript reports three decimals throughout.


def fmt(v, d):
    """Signed number with `d` decimals rounded half up, a hyphen-minus sign and no sign on zero."""
    from decimal import Decimal, ROUND_HALF_UP
    s = str(Decimal(repr(abs(float(v)))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
    if float(s) == 0:
        return s
    return ("+" if v > 0 else MINUS) + s


def value_text(r):
    d = min(int(r.decimals_printed), DECIMALS)
    return f"{fmt(r.estimate, d)} ({fmt(r.ci_low, d)} to {fmt(r.ci_high, d)})"


def square(ser, i, size, color):
    """Square marker on point i of a series. The point's own line color is set
    to the same color because LibreOffice takes the symbol color from it. In
    PowerPoint it only styles the segment ending at point i, which has zero
    length here (point 0 starts the line, point 1 repeats point 0)."""
    pt = ser.points[i]
    m = pt.marker
    m.style = XL_MARKER_STYLE.SQUARE
    m.size = size
    m.format.fill.solid()
    m.format.fill.fore_color.rgb = B.rgb(color)
    m.format.line.color.rgb = B.rgb(color)
    m.format.line.width = Pt(0.25)
    pt.format.line.color.rgb = B.rgb(color)
    pt.format.line.width = Pt(B.LINE_PT)


def zero_line_to_back(chart):
    """Draw the zero line under the row markers in both renderers.

    PowerPoint plots series in c:order sequence, later ones on top, so the zero
    line keeps c:order 0. LibreOffice ignores c:order and draws series in
    reverse document order, earlier ones on top, so the zero line's c:ser
    element moves to the end of the document. Without this the dashed line
    shows inside the open marker of row 9, whose estimate is 0.00001."""
    sers = chart._chartSpace.findall(".//" + qn("c:ser"))
    zero = [s for s in sers if s.find(qn("c:tx")).find(".//" + qn("c:v")).text == "Zero"]
    assert len(zero) == 1 and zero[0].find(qn("c:order")).get("val") == "0"
    sers[-1].addnext(zero[0])


def exact_workbook(chart):
    """Write the embedded workbook cells at full double precision.

    The toolkit writes the workbook with xlsxwriter, which keeps 16
    significant digits, so a few cells differ from the CSV in the 17th digit.
    PowerPoint refreshes the chart from the workbook when Edit Data is opened,
    so the cells are rewritten here with the exact values in the chart cache."""
    want = {}
    for ser in chart._chartSpace.findall(".//" + qn("c:ser")):
        for tag in ("c:xVal", "c:yVal"):
            ref = ser.find(qn(tag)).find(qn("c:numRef"))
            col, r0 = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+):\$[A-Z]+\$\d+", ref.find(qn("c:f")).text).groups()
            for i, v in enumerate(ref.find(qn("c:numCache")).iter(qn("c:v"))):
                want[f"{col}{int(r0) + i}"] = v.text
    part = chart.part.chart_workbook.xlsx_part
    zin = zipfile.ZipFile(io.BytesIO(part.blob))
    name = "xl/worksheets/sheet1.xml"
    sheet = etree.fromstring(zin.read(name))
    ns = sheet.nsmap[None]
    done = 0
    for c in sheet.iter(f"{{{ns}}}c"):
        if c.get("r") in want:
            v = c.find(f"{{{ns}}}v")
            assert abs(float(v.text) - float(want[c.get("r")])) <= 1e-15 * max(1, abs(float(v.text)))
            v.text = want[c.get("r")]
            done += 1
    assert done == len(want)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = etree.tostring(sheet, xml_declaration=True, encoding="UTF-8", standalone=True) \
                if item.filename == name else zin.read(item.filename)
            zout.writestr(item, data)
    chart.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())


def row_y(row):
    return 11 - row


def main():
    df = pd.read_csv(CSV, float_precision="round_trip").sort_values("row").reset_index(drop=True)
    assert df.row.tolist() == list(range(1, 11))
    assert min(df.ci_low) > XLIM[0] and max(df.ci_high) < XLIM[1]

    fig = B.Figure(W, H)
    pw = PX1 - PX0
    inner_h = (YLIM[1] - YLIM[0]) * PITCH
    fw = pw + 2 * PAD_X
    inner = (PAD_X / fw, INNER_TOP / FRAME_H, pw / fw, inner_h / FRAME_H)
    sc = B.Scatter(fig, PX0 - PAD_X, TOP, fw, FRAME_H, XLIM, YLIM, inner=inner,
                   name="Forest plot chart")

    # Thin gray rules between groups, drawn first so they sit under the chart.
    groups = df.group.tolist()
    for i in range(1, len(df)):
        if groups[i] != groups[i - 1]:
            yb = (row_y(df.row[i - 1]) + row_y(df.row[i])) / 2
            _, ys = sc.to_slide(0, yb)
            fig.line(GROUP_X, ys, RIGHT, ys, color=B.GRAY, width=0.4,
                     name=f"Rule above {groups[i]}")

    sc.add("Zero", [0, 0], [YLIM[0], YLIM[1]], color=B.MIDGRAY, marker="none", line=True,
           dash=True, line_width=0.5, ref=True)
    for r in df.itertuples():
        sc.add(f"Row {r.row}", [r.estimate, r.estimate, r.ci_low, r.ci_high], [row_y(r.row)] * 4,
               color=B.SHARED, marker="none", line=True, line_width=B.LINE_PT)
    chart = sc.build(xaxis={"major": 0.01, "fmt": '0.00;"-"0.00;0',
                            "title": "BRAN minus comparator, AUROC (95% CI)", "cross_at": YLIM[0]},
                     yaxis={"hide_labels": True, "no_ticks": True, "cross_at": XLIM[0]})
    cls = dict(zip(df.row.map(lambda k: f"Row {k}"), df.interval_vs_zero))
    for ser in chart.plots[0].series:
        if ser.name in cls:
            outer, inner = MARKER[cls[ser.name]]
            square(ser, 0, OUTER_PT, outer)
            square(ser, 1, INNER_PT, inner)
    zero_line_to_back(chart)
    exact_workbook(chart)

    # Text. Group headings once, on the first row of each group.
    seen = set()
    for r in df.itertuples():
        _, yy = sc.to_slide(0, row_y(r.row))
        if r.group not in seen:
            seen.add(r.group)
            tw = B.text_width(r.group, bold=True) + 0.6
            fig.text(GROUP_X, yy - 1.2, tw, 2.6, r.group, bold=True, wrap=False,
                     name=f"Group {r.group}")
        tw = B.text_width(r.label) + 0.6
        fig.text(LABEL_R - tw, yy - 1.2, tw, 2.6, r.label, align="r", wrap=False,
                 name=f"Label row {r.row}")
        vt = value_text(r)
        fig.text(VALUE_X, yy - 1.2, B.text_width(vt) + 0.6, 2.6, vt, wrap=False,
                 name=f"Value row {r.row}")

    fig.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
