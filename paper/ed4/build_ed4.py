"""Extended Data Figure 4 as one editable PowerPoint slide.

BRAN without retinal input in three external cohorts. Panel a is plain shapes
with Font Awesome Free icons. With licensed BioRender cut-outs, the three cohort
icons beside the cohort names are BioRender library artwork instead (see
BIORENDER_HEADER below).
Panels b to d are native PowerPoint charts whose values come from the three
external source data CSVs, so Edit Data in PowerPoint shows the same numbers.

The upper plots of b to d are native horizontal bar charts (B.Bars) in the
SpiceMix bar style. BRAN bars are slate (B.BRAN_BAR),
comparators fitted on the raw measurements are light gray (B.GRAY_FILL) and
constant or context-only baselines are open white bars. Every bar has the thin
dark outline B.BAR_EDGE, the 95% intervals are black custom error bars and
the plot area is boxed. Each estimate is printed to three decimals (rounded
half up) inside its bar next to the axis, because the space beyond the upper
interval is too narrow for a label in c and d with the axis ranges kept.
The lower plots are XY charts of paired differences, where a filled marker
means the 95% interval excludes zero and an open marker means it includes
zero.

Run with a Python that has python-pptx.
"""
import io
import os
import re
import sys
import zipfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
from lxml import etree
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
OUT = bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_4.pptx"

FILES = {"b": "external_b_knhanes_macro_auroc.csv",
         "c": "external_c_inspire_mortality_auroc.csv",
         "d": "external_d_hirid_hemoglobin_mae.csv"}

# Comparator classes, from SPEC_external.md ("What the old figure showed").
RAW_FITTED = {"Gradient boosting", "Raw logistic", "Blood tests + context", "Raw inputs + ridge"}
BASELINE = {"Context", "AI-READI median", "Local median"}

# Axis limits and ticks (layout constants). PowerPoint puts value-axis ticks
# at the minimum plus whole steps, so each minimum sits on a tick.
UPPER_X = {"b": ((0.5, 0.8), 0.1, "0.0"), "c": ((0.5, 1.0), 0.1, "0.0"), "d": ((0.0, 4.0), 1.0, "0")}
DIFF_FMT = '0.00;"-"0.00;0'
LOWER_X = {"b": ((-0.02, 0.03), 0.01, DIFF_FMT), "c": ((-0.04, 0.16), 0.04, DIFF_FMT),
           "d": ((-0.02, 0.02), 0.01, DIFF_FMT)}

LABEL_MAX = 18.0      # mm, longer row labels break over two lines
FIG_H = 119.0
# Bar thickness. Panels b and c have three rows and d has eight slots (six
# rows and two group headings), so b and c get wider gaps to keep the bars of
# all three panels of similar thickness. The d gap is kept narrow so that the
# value labels fit inside its bars.
GAP_WIDTH = {"b": 180, "c": 180, "d": 30}

# Value labels inside the bars, in the toolkit's value-label size.
VAL_SIZE = B.SIZE - 0.5
VAL_INSET = 0.8       # mm from the axis to the start of the label
VAL_CLEAR = 0.6       # mm the label keeps clear of the bar end and the lower whisker
VAL_RAISE = 1.3       # mm from the bar center up to the label box top, which centers the digits


def read_csv(path):
    """All 17 significant digits, as written in the source CSVs."""
    return pd.read_csv(path, float_precision="round_trip")


def three_decimals(v):
    """Three decimals rounded half up, from the shortest repr of the CSV value."""
    return str(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


fig = B.Figure(180, FIG_H)


class GapBars(B.Bars):
    """B.Bars with two additions used by all three upper plots.

    A row whose value is None is an empty slot for a group heading of panel
    d. It has no bar, no error bar and blank workbook cells, and its category
    name is the heading, so Edit Data reads like the figure. A category whose
    color is B.WHITE is an open bar, a white fill with the dark outline, so one
    series can mix filled and open bars."""

    def add(self, name, values, lo=None, hi=None, color=B.BRAN_BAR, colors=None, open_=False,
            err_color=B.INK, line_width=0.5, edge=B.BAR_EDGE):
        fl = lambda vs: None if vs is None else [None if v is None else float(v) for v in vs]
        self.series_specs.append(dict(name=name, values=fl(values), lo=fl(lo), hi=fl(hi), color=color,
                                      colors=colors, open_=open_, err_color=err_color,
                                      line_width=line_width, edge=edge))
        return self

    @staticmethod
    def _style_fill(fmt, color, open_, width, edge=B.BAR_EDGE):
        if color is not None:
            B.Bars._style_fill(fmt, color, open_ or color == B.WHITE, width, edge)

    def build(self, vaxis=None, caxis=None, boxed=True):
        chart = super().build(vaxis, caxis, boxed=boxed)
        gaps = {i for s in self.series_specs for i, v in enumerate(s["values"]) if v is None}
        for ser in chart._chartSpace.findall(".//" + qn("c:ser")):
            for dpt in ser.findall(qn("c:dPt")):
                if int(dpt.find(qn("c:idx")).get("val")) in gaps:
                    ser.remove(dpt)
        return chart

    def _relayout(self, chart):
        """As B.Bars._relayout, with blank cells and no cached points for empty rows."""
        import xlsxwriter
        buf = io.BytesIO()
        wb = xlsxwriter.Workbook(buf, {"in_memory": True})
        ws = wb.add_worksheet("Sheet1")
        n = len(self.categories)
        ws.write_string(0, 0, "Category")
        for r, c in enumerate(self.categories):
            ws.write_string(r + 1, 0, c)
        sers = chart._chartSpace.findall(".//" + qn("c:ser"))
        for k, (spec, ser) in enumerate(zip(self.series_specs, sers), start=1):
            vc = B._col(k)
            ws.write_string(0, k, spec["name"])
            for r, v in enumerate(spec["values"]):
                if v is not None:
                    ws.write_number(r + 1, k, v)
            ser.find(qn("c:tx")).find(qn("c:strRef")).find(qn("c:f")).text = f"Sheet1!${vc}$1"
            ser.find(qn("c:cat")).find(".//" + qn("c:f")).text = f"Sheet1!$A$2:$A${n + 1}"
            ser.find(qn("c:val")).find(qn("c:numRef")).find(qn("c:f")).text = f"Sheet1!${vc}$2:${vc}${n + 1}"
        col = len(self.series_specs) + 1
        for spec, ser in zip(self.series_specs, sers):
            if spec["lo"] is None:
                continue
            vals = spec["values"]
            minus = [None if v is None else v - l for v, l in zip(vals, spec["lo"])]
            plus = [None if v is None else h - v for v, h in zip(vals, spec["hi"])]
            mc, pc = B._col(col), B._col(col + 1)
            ws.write_string(0, col, f"{spec['name']} lower distance")
            ws.write_string(0, col + 1, f"{spec['name']} upper distance")
            for r, (a, b) in enumerate(zip(minus, plus)):
                if a is not None:
                    ws.write_number(r + 1, col, a)
                    ws.write_number(r + 1, col + 1, b)

            def numref(c, vs):
                pts = "".join(f'<c:pt idx="{i}"><c:v>{v!r}</c:v></c:pt>' for i, v in enumerate(vs)
                              if v is not None)
                return (f'<c:numRef><c:f>Sheet1!${c}$2:${c}${n + 1}</c:f><c:numCache>'
                        f'<c:formatCode>General</c:formatCode><c:ptCount val="{n}"/>{pts}'
                        f'</c:numCache></c:numRef>')
            el = parse_xml(
                f'<c:errBars xmlns:c="{B.CNS}" xmlns:a="{B.DML}">'
                f'<c:errBarType val="both"/><c:errValType val="cust"/><c:noEndCap val="0"/>'
                f'<c:plus>{numref(pc, plus)}</c:plus><c:minus>{numref(mc, minus)}</c:minus>'
                f'<c:spPr><a:ln w="{int(0.5 * 12700)}"><a:solidFill><a:srgbClr val="{spec["err_color"]}"/>'
                f'</a:solidFill></a:ln></c:spPr></c:errBars>')
            ser.find(qn("c:cat")).addprevious(el)
            col += 2
        wb.close()
        chart.part.chart_workbook.update_from_xlsx_blob(buf.getvalue())


def exact_workbook(chart):
    """Put the full 17-digit values of the chart caches into the embedded
    workbook. xlsxwriter writes numbers with 16 significant digits, so a few
    source values would lose their last digit in Edit Data. Every cell that a chart
    reference points at is set to the cached value, after confirming that the
    two differ by no more than that rounding."""
    want = {}
    for nr in chart._chartSpace.iter(qn("c:numRef")):
        m = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", nr.find(qn("c:f")).text)
        c0, r0, c1, _ = m.groups()
        assert c0 == c1
        for pt in nr.find(qn("c:numCache")).findall(qn("c:pt")):
            want[f"{c0}{int(r0) + int(pt.get('idx'))}"] = pt.find(qn("c:v")).text
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    zin = zipfile.ZipFile(io.BytesIO(chart.part.chart_workbook.xlsx_part.blob))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                root = etree.fromstring(data)
                done = set()
                for c in root.iter(ns + "c"):
                    v = c.find(ns + "v")
                    if c.get("r") in want and v is not None and c.get("t") in (None, "n"):
                        exact = float(want[c.get("r")])
                        assert float(f"{exact:.16G}") == float(v.text), (c.get("r"), v.text, exact)
                        v.text = repr(exact).upper()
                        done.add(c.get("r"))
                assert done == set(want), sorted(set(want) - done)
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            zout.writestr(item, data)
    chart.part.chart_workbook.update_from_xlsx_blob(out.getvalue())


# Cohort icons beside the cohort names. BioRender library artwork, cut out by
# icons/biorender/crop_people.py from the author's exports of the BioRender
# Team template "Icon Pack - Patient" (patient on a ventilator for HiRID, adult
# patient with an IV pole for INSPIRE) and of "Icon Pack - Human Icons" (survey
# clipboard for KNHANES). Each is placed unchanged, scaled to the height of the
# header text block (cap top of the cohort name at 2.16 mm to the descenders of
# the description at 7.3 mm in the render) with its aspect ratio kept, and ends
# where the Font Awesome icon it replaces ended, so the gap to the cohort name
# is unchanged. Without the cut-outs, or with BRAN_BIORENDER=0, the Font
# Awesome icons are drawn. A partial set stops the build, so the
# panel never mixes the two sets.
BR_PEOPLE = bran_paper_config.BIORENDER_PEOPLE  # repo patch, see paper/sync_patch.py
BIORENDER_HEADER = {"b": "knhanes_survey_clipboard.png", "c": "inspire_patient_iv.png",
                    "d": "hirid_icu_ventilator.png"}
HEADER_TOP, HEADER_H = 2.1, 5.2     # mm, top and height of the cohort icons
FA_LEFT, FA_TOP, FA_H = 4.5, 2.0, 5.2   # mm, the Font Awesome cohort icon


def biorender_header():
    """True when all three cut-outs are present and BRAN_BIORENDER is not 0."""
    if os.environ.get("BRAN_BIORENDER", "1") == "0":
        return False
    present = [f for f in BIORENDER_HEADER.values() if (BR_PEOPLE / f).is_file()]
    if not present:
        return False
    missing = sorted(set(BIORENDER_HEADER.values()) - set(present))
    if missing:
        raise FileNotFoundError(
            f"{BR_PEOPLE} holds some BioRender cut-outs but not {', '.join(missing)}. Add the missing "
            "files, remove the folder, or set BRAN_BIORENDER=0 to use the Font Awesome icons.")
    return True


BIORENDER = biorender_header()


def cohort_icon(key, x0, fa_name, cohort):
    """BioRender cohort icon, right-aligned where the Font Awesome icon ended, or that Font Awesome icon."""
    if not BIORENDER:
        return fig.icon(fa_name, x0 + FA_LEFT, FA_TOP, FA_H, color=B.INK, label=f"Icon {cohort}")
    right = B.mm(x0 + FA_LEFT + icon_w(fa_name, FA_H))
    pic = fig.shapes.add_picture(str(BR_PEOPLE / BIORENDER_HEADER[key]), 0, B.mm(HEADER_TOP),
                                 height=B.mm(HEADER_H))
    pic.left = right - pic.width
    pic.name = f"BioRender icon {cohort}"
    return pic


def icon_w(name, size):
    vb = re.search(r'viewBox="([^"]+)"', (B.ICON_DIR / f"{name}.svg").read_text()).group(1).split()
    return size * float(vb[2]) / float(vb[3])


def icon_c(name, cx, y, size, color, label):
    """Icon centered horizontally on cx."""
    return fig.icon(name, cx - icon_w(name, size) / 2, y, size, color=color, label=label)


def split_label(s):
    """Break a row label over two lines at the space that gives the narrowest block."""
    if B.text_width(s) <= LABEL_MAX:
        return s
    best = None
    for m in re.finditer(" ", s):
        a, b = s[:m.start()], s[m.end():]
        w = max(B.text_width(a), B.text_width(b))
        if best is None or w < best[0]:
            best = (w, a + "\n" + b)
    return best[1]


def label_box(text, x_right, yc, bold=False, name=None):
    tw = B.text_width(text, bold=bold) + 0.6
    nl = text.count("\n") + 1
    th = 2.4 * nl
    fig.text(x_right - tw, yc - th / 2 - 0.05, tw, th, text, bold=bold, align="r", wrap=False,
             color=B.SHARED if bold else B.INK, name=name)


def fit_letter(box, ch, title=None):
    """fig.letter makes a 90 mm box. Trim it to its text so it stays on the slide."""
    w = B.text_width(ch, B.LETTER, True) + 0.6
    if title:
        w += B.text_width("  " + title, B.TITLE, True)
    box.width = int(round(w * 36000))


# Panel a
fit_letter(fig.letter(0, 0.5, "a"), "a")
COL = {"b": 0.0, "c": 60.0, "d": 120.0}
cohorts = [
    ("b", "KNHANES 2024", "Population health survey", "people-group",
     [("stethoscope", "Clinical\nmeasurements", B.BLOOD, False),
      ("calendar-days", "Typed age", B.INK, False),
      ("droplet-slash", "Blood count\nwithheld", B.BLOOD, False),
      ("eye-slash", "No retina", B.EYE, False)]),
    ("c", "INSPIRE", "Surgical patients", "hospital",
     [("flask", "Blood\nchemistry", B.BLOOD, False),
      ("calendar-days", "Typed age", B.INK, False),
      ("droplet", "Partial\nblood count", B.BLOOD, False),
      ("eye-slash", "No retina", B.EYE, False)]),
    ("d", "HiRID", "Intensive care admissions", "bed-pulse",
     [("flask", "Chemistry\nfields", B.BLOOD, False),
      ("calendar-days", "Age\nunknown", B.INK, True),
      ("droplet-slash", "Blood count\nwithheld", B.BLOOD, False),
      ("eye-slash", "No retina", B.EYE, False)]),
]
cohort_names = {k: read_csv(SRC / f).cohort.iloc[0] for k, f in FILES.items()}
IC_Y, IC = 11.2, 4.2
for key, name, desc, ic, inputs in cohorts:
    assert name == cohort_names[key]
    x0 = COL[key]
    cohort_icon(key, x0, ic, name)
    fig.text(x0 + 13.5, 1.5, 44, 3.2, name, bold=True, size=B.TITLE, wrap=False, name=f"Cohort {name}")
    fig.text(x0 + 13.5, 4.8, 44, 2.6, desc, wrap=False, name=f"Cohort {name} description")
    for k, (iname, lab, col, slash) in enumerate(inputs):
        cx = x0 + 7.5 + 15 * k
        pic = icon_c(iname, cx, IC_Y, IC, col, f"Input {name} {lab.replace(chr(10), ' ')}")
        if slash:
            # Font Awesome has no calendar-slash, so the slash is drawn the way
            # Font Awesome draws it, a colored stroke with a white gap.
            w = icon_w(iname, IC)
            xa, xb = cx - w / 2 - 0.5, cx + w / 2 + 0.5
            gap = fig.line(xa, IC_Y - 0.3, xb, IC_Y + IC + 0.3, color=B.WHITE, width=2.6)
            stroke = fig.line(xa, IC_Y - 0.3, xb, IC_Y + IC + 0.3, color=col, width=1.1)
            fig.group([pic, gap, stroke], f"Input {name} {lab.replace(chr(10), ' ')} with slash")
        nl = lab.count("\n") + 1
        fig.text(cx - 7.4, IC_Y + IC + 0.7, 14.8, 2.4 * nl, lab, align="c", wrap=False,
                 name=f"Input label {name} {lab.replace(chr(10), ' ')}")
    fig.line(x0 + 30, 21.6, x0 + 30, 25.9, color=B.BLOOD, arrow=True, name=f"{name} inputs to encoder")

# Frozen encoder.
EY0, EY1 = 26.0, 36.0
fig.rect(1.0, EY0, 178.0, EY1 - EY0, fill=None, line=B.SHARED, name="Frozen BRAN encoder")
widths = [4, 6, 6, 6, 6, 4, 2, 2] + [12] * 13
assert sum(widths) == 192
pitch, cell = 0.4, 0.32
gx0, gy0 = 4.0, EY0 + (EY1 - EY0 - len(widths) * pitch) / 2
cells, k = [], 0
for r, wdt in enumerate(widths):
    c0 = (12 - wdt) / 2
    for c in range(wdt):
        colr = B.EYE if k < 64 else (B.SHARED if k < 128 else B.BLOOD)
        cells.append(fig.rect(gx0 + (c0 + c) * pitch, gy0 + r * pitch, cell, cell, fill=colr, line=None))
        k += 1
fig.group(cells, "BRAN state, 192 coordinates")
fig.text(20, EY0 + 1.6, 140, 3.2, "Frozen BRAN encoder", bold=True, size=B.TITLE, align="c", wrap=False,
         color=B.SHARED, name="Encoder title")
fig.text(20, EY0 + 5.2, 140, 2.6, "Same weights in all three cohorts, no retinal input", align="c",
         wrap=False, name="Encoder description")

# Readouts.
RY0, RY1 = 40.0, 49.4
readouts = [
    ("Locked readouts", "Fitted on earlier survey years\n2024 survey scored once", 8.0, 52.0),
    ("Local readout", "Logistic model on BRAN state\nplus surgical context", 68.0, 112.0),
    ("Direct use", "Native hemoglobin head\nno HiRID fit", 121.5, 148.5),
    ("Local fit", "Offset or ridge\nfitted in HiRID", 151.5, 178.5),
]
for title, body, xa, xb in readouts:
    fig.rect(xa, RY0, xb - xa, RY1 - RY0, fill=None, line=B.SHARED, name=f"Readout {title}")
    fig.text(xa, RY0 + 0.9, xb - xa, 2.6, title, bold=True, align="c", wrap=False, name=f"Readout {title} title")
    fig.text(xa, RY0 + 3.6, xb - xa, 4.8, body, align="c", wrap=False, name=f"Readout {title} text")
    xc = (xa + xb) / 2
    fig.line(xc, EY1, xc, RY0 - 0.1, color=B.SHARED, arrow=True, name=f"Encoder to {title}")
    fig.line(xc, RY1, xc, 53.4, color=B.SHARED, arrow=True, name=f"{title} to results")

# Panels b to d
TITLE_Y = 54.0
UP_Y, UP_H = 60.0, 27.0
LO_Y, LO_H = 97.0, 11.0
PX, PW = 21.0, 35.0           # plot offset from the column edge and plot width
LAB_R = 19.6                  # right edge of row labels from the column edge


def chart(key, top, height, xlim, ylim, major, fmt, name):
    x0 = COL[key]
    # Room on both sides for the end tick labels, so LibreOffice keeps the
    # pinned plot area instead of shrinking it to fit them.
    cx, cy = x0 + PX - 4.0, top - 1.0
    cw, chh = PW + 8.0, height + 1.0 + 4.6
    sc = B.Scatter(fig, cx, cy, cw, chh, xlim, ylim,
                   inner=(4.0 / cw, 1.0 / chh, PW / cw, height / chh), name=name)
    return sc, dict(major=major, fmt=fmt)


def axis_title(key, y, text):
    x0 = COL[key]
    nl = text.count("\n") + 1
    # Box sized to the text and centered on the plot, so it stays on the slide.
    tw = B.text_width(text) + 0.6
    cx = x0 + PX + PW / 2
    fig.text(cx - tw / 2, y, tw, 2.4 * nl, text, align="c", wrap=False, name=f"Panel {key} axis title")



def ser_name(ser_el):
    return ser_el.find(qn("c:tx")).find(".//" + qn("c:v")).text


def set_dash(sc, series_name, style):
    for ser in sc.chart.series:
        if ser.name == series_name:
            ser.format.line.dash_style = style


def draw_centers_last(sc):
    """Put each open-marker center after its near-black marker in c:order.

    The two renderers stack XY series in opposite directions. PowerPoint draws
    in c:order, so the last series is on top. LibreOffice ignores c:order and
    draws in document order with the first series on top. Each white center
    therefore comes just before its marker in the document and just after it
    in c:order, and both renderers show an open circle."""
    sers = sc.chart._chartSpace.findall(".//" + qn("c:ser"))
    names = [ser_name(e) for e in sers]
    order = []
    for n in names:
        if n.endswith(" open center"):
            continue
        order.append(n)
        if n + " open center" in names:
            order.append(n + " open center")
    for e in sers:
        e.find(qn("c:order")).set("val", str(order.index(ser_name(e))))


for key in ["b", "c", "d"]:
    df = read_csv(SRC / FILES[key])
    x0 = COL[key]
    fit_letter(fig.letter(x0, TITLE_Y, key, title=df.panel_title.iloc[0]), key, df.panel_title.iloc[0])
    up = df[df.subplot != "paired_difference"].sort_values("row_order").reset_index(drop=True)
    lo = df[df.subplot == "paired_difference"].sort_values("row_order").reset_index(drop=True)

    # Upper plot, native horizontal bars with 95% interval error bars. Panel d
    # gets an empty slot above each group of rows for the group heading.
    slots, row_slot, heads = [], [], []      # slots are (category, value, low, high, color)
    for i, r in up.iterrows():
        if key == "d" and (i == 0 or r.group != up.group[i - 1]):
            heads.append((r.group, len(slots)))
            slots.append((r.group, None, None, None, None))
        # SpiceMix fills. BRAN slate, comparators fitted on the raw measurements
        # light gray, constant or context-only baselines open (white).
        if r.is_bran:
            col = B.BRAN_BAR
        elif r.label in RAW_FITTED:
            col = B.GRAY_FILL
        elif r.label in BASELINE:
            col = B.WHITE
        else:
            raise ValueError(r.label)
        row_slot.append(len(slots))
        slots.append((r.label, r.estimate, r.ci95_low, r.ci95_high, col))
    cats, vals, los, his, cols = (list(t) for t in zip(*slots))
    vlim, major, fmt = UPPER_X[key]
    # Same frame and pinned plot area as the lower plot, so the two value axes line up.
    cx, cy, cw, chh = x0 + PX - 4.0, UP_Y - 1.0, PW + 8.0, UP_H + 1.0 + 4.6
    series = up.axis_label.iloc[0]
    bars = GapBars(fig, cx, cy, cw, chh, cats, vlim, horizontal=True,
                   inner=(4.0 / cw, 1.0 / chh, PW / cw, UP_H / chh), name=f"Panel {key} estimates",
                   gap_width=GAP_WIDTH[key], overlap=0)
    bars.add(series, vals, los, his, color=B.GRAY_FILL, colors=cols)
    bars.build(vaxis={"major": major, "fmt": fmt}, caxis={"hide_labels": True}, boxed=True)
    exact_workbook(bars.chart)
    # Row labels as text boxes, so BRAN rows can be bold and long labels break
    # between words. The category names stay in the workbook for Edit Data.
    for i, r in up.iterrows():
        yy = bars.category_center(row_slot[i])
        label_box(split_label(r.label), x0 + LAB_R, yy, bold=bool(r.is_bran), name=f"Label {r.label}")
    px, py, pw, ph = bars.plot_box()
    # Value labels inside each bar next to the axis, white and bold on the
    # slate BRAN bars and black on the gray and open bars.
    for i, r in up.iterrows():
        txt = three_decimals(r.estimate)
        bold = bool(r.is_bran)
        tw = B.text_width(txt, VAL_SIZE, bold) + 0.6
        lx = px + VAL_INSET
        room = min(bars.value_to_slide(r.estimate), bars.value_to_slide(r.ci95_low)) - VAL_CLEAR
        assert lx + tw <= room, (key, r.label, lx + tw, room)
        yy = bars.bar_center(row_slot[i], 0)
        fig.text(lx, yy - VAL_RAISE, tw, 2.2, txt, size=VAL_SIZE, bold=bold,
                 color=B.WHITE if r.is_bran else B.INK, wrap=False, name=f"Value {series} {r.label}")
    head_right = {}
    for g, slot in heads:
        yy = bars.category_center(slot)
        tw = B.text_width(g) + 0.6
        fig.text(px + 1.0, yy - 1.25, tw, 2.4, g, wrap=False, name=f"Group {g}")
        head_right[g] = px + 1.0 + tw
    axis_title(key, UP_Y + UP_H + 5.0, series)
    if key == "d":
        # Bias of the direct-use BRAN row. Right of its whisker there is too
        # little room inside the boxed plot, so the annotation sits in the
        # empty Direct use heading row just above the BRAN bar, flush right
        # inside the frame, over the end of the BRAN bar.
        i = int(up.index[up.bias_g_dl.notna()][0])
        r = up.loc[i]
        g, hslot = [(g, s) for g, s in heads if g == r.group][0]
        assert row_slot[i] == hslot + 1, "the biased row is the first row under its heading"
        txt = f"bias {r.bias_g_dl:+.2f} g/dL"
        tw = B.text_width(txt) + 0.3
        rx = px + pw - 1.0
        yy = bars.category_center(hslot)
        assert rx - tw > head_right[g] + 1.0, "bias clear of the heading"
        assert rx - tw <= bars.value_to_slide(r.estimate) <= rx, "bias over the end of the BRAN bar"
        fig.text(rx - tw, yy - 1.25, tw, 2.4, txt, align="r", wrap=False, color=B.SHARED,
                 name="Bias annotation")

    # Lower plot, paired differences with 95% intervals.
    ylim = (0.4, 2.6)
    ypos = [2.0, 1.0] if len(lo) == 2 else [1.5]
    xlim, major, fmt = LOWER_X[key]
    sl, ax = chart(key, LO_Y, LO_H, xlim, ylim, major, fmt, f"Panel {key} paired differences")
    sl.add("Zero", [0, 0], list(ylim), color=B.MIDGRAY, marker="none", line=True, dash=True, line_width=0.5,
           ref=True)
    for i, r in lo.iterrows():
        if pd.notna(r.get("noninferiority_margin", float("nan"))):
            m = float(r.noninferiority_margin)
            sl.add("Noninferiority margin", [m, m], [ypos[i] - 0.38, ypos[i] + 0.38], color=B.MIDGRAY,
                   marker="none", line=True, line_width=0.75)
    for i, r in lo.iterrows():
        sl.interval(f"{r.label} 95% CI", r.ci95_low, r.ci95_high, ypos[i], color=B.SHARED)
    for i, r in lo.iterrows():
        assert r.is_bran and r.interval_vs_zero in ("above zero", "includes zero", "below zero")
        if r.interval_vs_zero == "includes zero":
            # Open marker. LibreOffice does not draw marker outlines, so the
            # open circle is a white center series over the near-black one
            # (see draw_centers_last).
            sl.add(f"{r.label} open center", [r.estimate], [ypos[i]], color=B.WHITE, size=3,
                   marker="circle")
        sl.add(r.label, [r.estimate], [ypos[i]], color=B.SHARED, size=5, marker="circle")
    sl.build(xaxis={"major": ax["major"], "fmt": ax["fmt"], "cross_at": ylim[0]},
             yaxis={"hide_labels": True, "no_ticks": True, "cross_at": xlim[0]})
    set_dash(sl, "Noninferiority margin", MSO_LINE_DASH_STYLE.ROUND_DOT)
    draw_centers_last(sl)
    exact_workbook(sl.chart)
    for i, r in lo.iterrows():
        _, yy = sl.to_slide(xlim[0], ypos[i])
        label_box(split_label(r.label), x0 + LAB_R, yy, name=f"Label {r.label}")
        if pd.notna(r.get("noninferiority_margin", float("nan"))):
            mx, my = sl.to_slide(float(r.noninferiority_margin), ypos[i] + 0.38)
            tw = B.text_width("Margin") + 0.6
            fig.text(mx - tw / 2, my - 2.6, tw, 2.4, "Margin", align="c", wrap=False, color=B.MIDGRAY,
                     name="Noninferiority margin label")
    axis_title(key, LO_Y + LO_H + 5.0, f"{lo.axis_label.iloc[0]}\n({lo.difference_definition.iloc[0]})")

fig.save(OUT)
print("wrote", OUT)
