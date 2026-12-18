"""Figure 5 (estimating an erased complete blood count) as one editable slide.

Panel a is plain shapes and Font Awesome icons. With licensed BioRender cut-outs,
retinal photographs are marked by the BioRender eye (icons/biorender/anatomy/eye.png,
placed unchanged) instead of the Font Awesome image icon. Panel b is a table whose printed numbers come from
the source data CSVs, beside a native PowerPoint XY chart of the MAE relative to
training-median imputation, so Edit Data in PowerPoint shows the drawn values.
Panel c is a native PowerPoint column chart in the SpiceMix bar style (pastel
fills, thin dark outline on every column, black 95% intervals as custom error
bars, boxed plot area, value printed above each BRAN with retina column) of the
Pearson correlation between measured and estimated values for three BRAN
settings. It is built only from the aggregate fig5c_pearson_r.csv. Panel d is a
native XY chart of mean estimated against mean measured hemoglobin in bands of
the measured value, built only from the aggregate fig5d_hb_calibration.csv, with
the women's lower reference limit for hemoglobin from
cbc_b_reference_intervals.csv as a dotted line. Run with a Python that has
python-pptx.
"""
import io
import os
from decimal import ROUND_HALF_UP, Decimal
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
OUT = bran_paper_config.FIGURE_OUT / "Figure_5.pptx"

# With licensed cut-outs, retinal photographs in panel a use the BioRender eye.
BR_EYE = bran_paper_config.BIORENDER_ANATOMY / "eye.png"  # repo patch, see paper/sync_patch.py
USE_BIORENDER_EYE = bran_paper_config.biorender_icons()  # repo patch, see paper/sync_patch.py

# Abbreviations used in the schematic, in the fixed order of value_order.
ABBR = ["Hb", "Hct", "RBC", "MCV", "MCH", "MCHC", "RDW", "WBC", "Plt"]

# Arms. BRAN with the retina is near-black, retina and age is blue, the
# training median is a gray reference. Retina and age also gets a diamond so
# the two BRAN settings differ in shape as well as color.
ARM = {
    "bran_with_retina": dict(color=B.SHARED, marker="circle", size=4),
    "retina_and_age": dict(color=B.EYE, marker="diamond", size=5),
}

# Panel c arms, in drawing order, with the SpiceMix bar fills. BRAN with the
# retina is the slate model-of-interest fill, BRAN without the retina is light
# red (clinical values only), retina and age is light blue. Labels come from
# the CSV.
ARM_C = {
    "bran_i_cbc_hidden_with_retina": B.BRAN_BAR,
    "bran_ii_cbc_hidden_no_retina": B.BLOOD_FILL,
    "bran_iii_retina_and_age_only": B.EYE_FILL,
}
# Ridge regression is shown in Extended Data Fig. 3 only.
ARM_OPEN = set()
C_EDGE = B.BAR_EDGE       # thin dark outline on every column
C_LABELED = "bran_i_cbc_hidden_with_retina"   # values printed above these columns only
C_LABEL_OFFSET = 0.9      # mm between an interval end and its printed value
C_YLIM = (0.0, 0.7)       # Pearson r axis, every drawn upper bound is below 0.61
C_MAJOR = 0.1
C_TITLE = "Pearson r, measured against estimated"
C_GAP = 150               # gap between groups, percent of one column width, wide enough
                          # that each printed value clears the column to its left

# Panel d. BRAN with the retina in slate with its 95% intervals, ridge as small
# filled gray circles on a thin gray line, age only as a flat light gray line.
# Ridge markers are filled because LibreOffice fills a marker on a line series
# with the line color, so open markers would look filled in the preview and
# open in PowerPoint. The ridge marker is smaller than the BRAN marker, so
# where the two nearly coincide both stay visible in either drawing order.
# BRAN without the retina and retina and age are left out to keep the panel
# readable (the legend says so).
ARM_D = {
    "ref_iv_age_only": dict(color=B.GRAY, marker="none", size=2, filled=True, line_width=0.75),
    "bran_i_cbc_hidden_with_retina": dict(color=B.BRAN_BAR, marker="circle", size=5, filled=True,
                                          line_width=0.75),
}
D_KEY_ORDER = ["bran_i_cbc_hidden_with_retina", "ref_iv_age_only"]
D_OMIT = {"bran_ii_cbc_hidden_no_retina", "bran_iii_retina_and_age_only", "ridge_noncbc_pca64_age"}
D_INTERVAL = "bran_i_cbc_hidden_with_retina"
D_LIM = (10.0, 17.0)      # equal x and y ranges (g/dL)
D_MAJOR = 1.0
D_XTITLE = "Mean measured hemoglobin (g/dL)"
D_YTITLE = "Mean estimated hemoglobin (g/dL)"
D_IDENTITY = "Equal values"
D_THRESHOLD = "Women's lower reference limit"

# Row of panels c and d (mm). Both plot areas share top, bottom and height,
# and the panel d plot area is square so equal ranges read as equal lengths.
P = 44.0                  # plot height of c and d, and plot width of d
D_LEFT, D_RIGHT = 8.6, 1.4  # panel d frame margins beside the plot
D_FRAME_RIGHT = 179.0
C_X0, C_LEFT, C_RIGHT = 2.0, 10.4, 1.0
ROW_GAP = 2.0             # between the c frame and the d frame

SUPERSCRIPT = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7",
               "⁸": "8", "⁹": "9"}

# Layout constants (mm). The slide is built at the maximum height and then
# shrunk to the bottom of panel c.
W, H_MAX = 180, 170
PITCH = 4.0          # table row pitch
XLIM = (0.80, 1.05)  # MAE relative to training median
YLIM = (0.5, 9.5)    # one unit per value, value 1 at the top


# Value names are printed from the display_label column of the Source Data, which abbreviates red cells and
# white cells to RBC and WBC as panel a and the legends do (value_label keeps the full names).


def load():
    mae = pd.read_csv(SRC / "cbc_b_mae.csv", float_precision="round_trip")
    ref = pd.read_csv(SRC / "cbc_b_reference_intervals.csv", float_precision="round_trip",
                      dtype={"reference_low_text": str, "reference_high_text": str})
    pr = pd.read_csv(SRC / "fig5c_pearson_r.csv", float_precision="round_trip")
    cal = pd.read_csv(SRC / "fig5d_hb_calibration.csv", float_precision="round_trip")
    for df in (mae, pr):
        assert df.display_label.notna().all() and (df.display_label != "").all()
    return mae, ref, pr, cal


def half_up(v, nd=3):
    """Round half up on the decimal text of the CSV value, not on the binary
    float, so 0.5525 prints as 0.553."""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP))


def fmt_mae(r):
    return f"{r.mae:.3f} [{r.mae_ci_low:.3f}, {r.mae_ci_high:.3f}]"


def fmt_ref(r):
    return f"{r.reference_low_text}–{r.reference_high_text}"


def unit_runs(label):
    """Split a unit such as 10⁶/µL into runs, with the exponent as a
    superscript run. Arial has no superscript six, so every exponent is set
    with PowerPoint's own superscript markup and the printed text stays the same."""
    runs, buf = [], ""
    for ch in label:
        if ch in SUPERSCRIPT:
            if buf:
                runs.append((buf, {}))
                buf = ""
            runs.append((SUPERSCRIPT[ch], {"sup": True}))
        else:
            buf += ch
    if buf:
        runs.append((buf, {}))
    return runs


def text_runs(fig, x, y, w, h, runs, **kw):
    """One-line text box with mixed runs. A run whose style has sup=True is
    raised as a superscript."""
    tb = fig.text(x, y, w, h, "", runs=[runs], **kw)
    for r, (_, st) in zip(tb.text_frame.paragraphs[0].runs, runs):
        if st.get("sup"):
            r.font._rPr.set("baseline", "30000")
    return tb


def label(fig, x, y, s, align="l", name=None, bold=False, color=B.INK, size=B.SIZE, anchor="m", h=2.6):
    """Single-line label whose box is the measured width. x is the left edge,
    the center or the right edge for align l, c or r. y is the vertical center."""
    w = B.text_width(s, size, bold) + 0.6
    x0 = {"l": x, "c": x - w / 2, "r": x - w}[align]
    return fig.text(x0, y - h / 2, w, h, s, align=align, anchor=anchor, wrap=False, bold=bold,
                    color=color, size=size, name=name)


def diamond(fig, cx, cy, d, color, name=None):
    s = fig.shapes.add_shape(MSO_SHAPE.DIAMOND, B.mm(cx - d / 2), B.mm(cy - d / 2), B.mm(d), B.mm(d))
    s.shadow.inherit = False
    s.fill.solid()
    s.fill.fore_color.rgb = B.rgb(color)
    s.line.fill.background()
    B._strip_style(s)
    if name:
        s.name = name
    return s


def boxed_text(shape, s, bold=True, color=B.INK):
    """Put text inside a shape so it moves with the shape."""
    tf = shape.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = s
    r.font.name = B.FONT
    r.font.size = Pt(B.SIZE)
    r.font.bold = bold
    r.font.color.rgb = B.rgb(color)


def cbc_grid(fig, x0, y0, kind, title):
    """Nine CBC values as a 3 by 3 grid of small squares with their
    abbreviations. Erased values are hatched, estimated values are filled."""
    sq, col_pitch, row_pitch = 2.6, 11.0, 4.2
    shapes = []
    label(fig, x0, y0 - 2.4, title, bold=True, name=f"Title {title}")
    for i, ab in enumerate(ABBR):
        r, c = divmod(i, 3)
        x, y = x0 + c * col_pitch, y0 + r * row_pitch
        if kind == "erased":
            s = fig.rect(x, y, sq, sq, pattern=B.BLOOD, line=B.BLOOD, width=0.5, name=f"Erased {ab}")
        else:
            s = fig.rect(x, y, sq, sq, fill=B.BLOOD, line=None, name=f"Estimated {ab}")
        shapes.append(s)
        shapes.append(label(fig, x + sq + 0.9, y + sq / 2, ab, name=f"{kind.title()} label {ab}"))
    fig.group(shapes, f"{title} grid")
    w = 2 * col_pitch + sq + B.text_width("MCHC") + 1.5
    h = 2 * row_pitch + sq
    return w, h


def panel_a(fig):
    fig.letter(0, 0.5, "a")
    gy = 7.6                      # top of the first grid row
    gh = 2 * 4.2 + 2.6            # grid height
    mid = gy + gh / 2             # vertical center of the schematic

    # Erased complete blood count, far left.
    gw, _ = cbc_grid(fig, 4.0, gy, "erased", "Complete blood count, erased")

    # Inputs the native head sees.
    inputs = [
        ("image", "Retinal photographs", B.EYE),
        # Same icons as Fig. 1 (stethoscope for other clinical values, calendar for age).
        ("stethoscope", "Other clinical measurements", B.BLOOD),
        ("calendar-days", "Age", B.INK),
    ]
    ix = 48.0
    row_y = [mid - 6.5, mid, mid + 6.5]
    texts = []
    for (ic, name, col), y in zip(inputs, row_y):
        if ic == "image" and USE_BIORENDER_EYE:
            # The BioRender eye of Figs. 1 and 2, centered where the 4 mm Font Awesome icon was centered.
            from PIL import Image
            w_px, h_px = Image.open(BR_EYE).size
            eh = 3.8
            ew = eh * w_px / h_px
            pic = fig.shapes.add_picture(str(BR_EYE), B.mm(ix + 2.0 - ew / 2), B.mm(y - eh / 2), height=B.mm(eh))
            pic.name = f"BioRender eye Input {name}"
        else:
            fig.icon(ic, ix, y - 2.0, 4.0, color=col, label=f"Input {name}")
        tw = B.text_width(name, B.SIZE, True) + 0.6
        texts.append(fig.text(ix + 5.6, y - 1.3, tw, 2.6, name, bold=True, color=col, anchor="m",
                              wrap=False, name=f"Input label {name}"))
    longest = max(B.text_width(n, B.SIZE, True) for _, n, _ in inputs) + 0.6
    jx = ix + 5.6 + longest + 4.0
    junction = fig.rect(jx, mid - 0.3, 0.6, 0.6, fill=B.SHARED, line=None, name="Junction")
    fig.connect(texts[0], 3, junction, 0, color=B.EYE, arrow=False, name="Retina into BRAN")
    fig.connect(texts[1], 3, junction, 1, color=B.BLOOD, arrow=False, name="Clinical into BRAN")
    fig.connect(texts[2], 3, junction, 2, color=B.INK, arrow=False, name="Age into BRAN")

    # BRAN state glyph, the same 192 coordinates as in Fig. 2 at a smaller pitch.
    widths = [4, 6, 6, 6, 6, 4, 2, 2] + [12] * 13
    assert sum(widths) == 192
    cell, pitch = 0.8, 0.95
    px0 = jx + 6.0
    py0 = mid - len(widths) * pitch / 2
    cells, k = [], 0
    for r, wdt in enumerate(widths):
        c0 = (12 - wdt) / 2
        for c in range(wdt):
            col = B.EYE if k < 64 else (B.SHARED if k < 128 else B.BLOOD)
            cells.append(fig.rect(px0 + (c0 + c) * pitch, py0 + r * pitch, cell, cell, fill=col, line=None))
            k += 1
    fig.group(cells, "BRAN state, 192 coordinates")
    anchor = fig.rect(px0 - 0.2, py0, 12 * pitch, len(widths) * pitch, fill=None, line=None, name="BRAN anchor")
    label(fig, px0 + 12 * pitch / 2 - 0.1, py0 + len(widths) * pitch + 1.8, "BRAN", align="c", bold=True,
          size=B.TITLE, h=3.0)
    fig.connect(junction, 3, anchor, 1, color=B.SHARED, arrow=True, kind="straight", name="Into BRAN")

    # Native head.
    hx = px0 + 12 * pitch + 9.0
    hw, hh = B.text_width("Native head", B.SIZE, True) + 5.0, 7.0
    head = fig.rect(hx, mid - hh / 2, hw, hh, fill=None, line=B.SHARED, width=B.LINE_PT, name="Native head")
    boxed_text(head, "Native head")
    fig.connect(anchor, 3, head, 1, color=B.SHARED, arrow=True, kind="straight", name="BRAN to native head")

    # Nine estimates, far right.
    ex = hx + hw + 10.0
    ew, eh = cbc_grid(fig, ex, gy, "estimated", "Complete blood count, estimated")
    target = fig.rect(ex - 0.3, gy, ew, eh, fill=None, line=None, name="Estimates anchor")
    fig.connect(head, 3, target, 1, color=B.SHARED, arrow=True, kind="straight", name="Native head to estimates")
    return py0 + len(widths) * pitch + 3.4


def panel_b(fig, top, mae, ref):
    fig.letter(0, top, "b")
    values = mae.drop_duplicates("value_order").sort_values("value_order")
    assert values.value_order.tolist() == list(range(1, 10))
    shown = mae[mae.shown_in_table]

    # Columns (mm). Left edges for text, centers for intervals, right edges for numbers.
    X_VAL, X_UNIT = 4.0, 21.0
    X_W, X_M = 41.0, 56.5
    X_BOTH = (X_W + X_M) / 2
    X_BRAN, X_MED = 93.0, 121.0
    T0, T1 = 4.0, 124.0                       # table rules
    CX0, CW = 126.0, 52.0                     # chart frame
    PX0, PW = 130.0, 46.0                     # plot area inside the chart

    rule_top = top + 2.6
    h1 = rule_top + 2.2                       # header line 1 center
    h2 = h1 + 3.6                             # header line 2 center
    rule_head = h2 + 1.9
    body = rule_head + 0.6                    # plot area top
    rule_bot = body + 9 * PITCH

    def row_y(v):
        return body + (v - 0.5) * PITCH

    fig.line(T0, rule_top, CX0 + CW - 2.0, rule_top, width=0.5, name="Table rule top")
    fig.line(T0, rule_head, CX0 + CW - 2.0, rule_head, width=0.5, name="Table rule header")
    fig.line(T0, rule_bot, T1, rule_bot, width=0.5, name="Table rule bottom")

    # Header.
    label(fig, X_BOTH, h1, "Reference interval", align="c", name="Header reference interval")
    fig.line(X_W - 7.0, h1 + 1.7, X_M + 7.0, h1 + 1.7, width=0.4, name="Header rule reference interval")
    label(fig, (X_BRAN - 25.0 + X_MED) / 2, h1, "MAE [95% CI]", align="c", name="Header MAE")
    fig.line(X_BRAN - 25.0, h1 + 1.7, X_MED, h1 + 1.7, width=0.4, name="Header rule MAE")
    label(fig, X_VAL, h2, "Value", name="Header value")
    label(fig, X_UNIT, h2, "Unit", name="Header unit")
    label(fig, X_W, h2, "Women", align="c", name="Header women")
    label(fig, X_M, h2, "Men", align="c", name="Header men")
    label(fig, X_BRAN, h2, "BRAN with retina", align="r", name="Header BRAN with retina")
    label(fig, X_MED, h2, "Training median", align="r", name="Header training median")

    # Rows.
    for _, v in values.iterrows():
        y = row_y(v.value_order)
        key = v.value_key
        label(fig, X_VAL, y, v.display_label, name=f"b value {key}")
        runs = unit_runs(v.unit_label)
        tw = B.text_width(v.unit_label) + 0.8
        text_runs(fig, X_UNIT, y - 1.3, tw, 2.6, runs, anchor="m", wrap=False, name=f"b unit {key}")
        rr = ref[ref.value_key == key].sort_values("sex_order")
        for _, r in rr.iterrows():
            xc = {"female": X_W, "male": X_M, "both": X_BOTH}[r.sex_key]
            label(fig, xc, y, fmt_ref(r), align="c", name=f"b reference {key} {r.sex_key}")
        b = shown[(shown.value_key == key) & (shown.setting_key == "bran_with_retina")].iloc[0]
        m = shown[(shown.value_key == key) & (shown.setting_key == "training_median")].iloc[0]
        label(fig, X_BRAN, y, fmt_mae(b), align="r", name=f"b MAE BRAN with retina {key}")
        label(fig, X_MED, y, fmt_mae(m), align="r", name=f"b MAE training median {key}")

    # MAE relative to the training median, one mark per value and setting.
    ch_top = body - 1.0
    ch_h = 1.0 + 9 * PITCH + 9.0
    inner = ((PX0 - CX0) / CW, 1.0 / ch_h, PW / CW, 9 * PITCH / ch_h)
    sc = B.Scatter(fig, CX0, ch_top, CW, ch_h, XLIM, YLIM, inner=inner, name="Panel b chart")
    med = mae[mae.setting_key == "training_median"].sort_values("value_order")
    one = med.mae_ratio_to_training_median.unique()
    assert len(one) == 1          # the training median relative to itself
    one = float(one[0])
    sc.add("Training median", [one, one], [YLIM[0], YLIM[1]], color=B.MIDGRAY, marker="none", line=True,
           dash=True, line_width=0.5, ref=True)
    for key, st in ARM.items():
        d = mae[mae.setting_key == key].sort_values("value_order")
        assert d.value_order.tolist() == list(range(1, 10))
        lab = d.setting_label.iloc[0]
        sc.add(lab, d.mae_ratio_to_training_median, [10 - v for v in d.value_order], color=st["color"],
               marker=st["marker"], size=st["size"])
        assert all(XLIM[0] < x < XLIM[1] for x in d.mae_ratio_to_training_median)
    chart_b = sc.build(xaxis={"major": 0.05, "fmt": "0.00", "title": "MAE relative to training median",
                              "cross_at": YLIM[0]},
                       yaxis={"hide_labels": True, "no_ticks": True, "hide_line": True, "cross_at": XLIM[0]})
    exact_workbook(chart_b)   # keep all 17 digits in Edit Data for panel b as well

    # Legend for the chart in the header.
    lx = PX0 + 0.6
    fig.oval(lx + 0.7, h1, 4 * 0.3528, fill=B.SHARED, name="Legend BRAN with retina marker")
    t1 = label(fig, lx + 2.0, h1, "BRAN with retina", name="Legend BRAN with retina")
    lx2 = lx + 2.0 + B.text_width("BRAN with retina") + 3.0
    diamond(fig, lx2 + 0.8, h1, 5 * 0.3528, B.EYE, name="Legend retina and age marker")
    label(fig, lx2 + 2.2, h1, "Retina and age", name="Legend retina and age")
    xr, _ = sc.to_slide(one, YLIM[1])
    label(fig, xr, h2, "Training median", align="c", color=B.MIDGRAY, name="Legend training median")
    return sc.y + sc.h


def exact_workbook(chart):
    """Copy the chart caches into the embedded workbook digit for digit.

    The toolkit writes the workbook with xlsxwriter, which stores numbers with
    16 significant digits, so about half of the 17-digit CSV values would come
    back one unit off in the last digit after Edit Data. The chart XML caches
    hold the exact values, so every numeric cell they point at is rewritten
    with the cached text."""
    cells = {}
    for nr in chart._chartSpace.iter(qn("c:numRef")):
        m = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", nr.find(qn("c:f")).text)
        col, r0 = m.group(1), int(m.group(2))
        for pt in nr.find(qn("c:numCache")).findall(qn("c:pt")):
            cells[f"{col}{r0 + int(pt.get('idx'))}"] = pt.find(qn("c:v")).text
    wbp = chart.part.chart_workbook
    src = zipfile.ZipFile(io.BytesIO(wbp.xlsx_part.blob))
    out = io.BytesIO()
    done = set()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                xml = data.decode("utf8")

                def sub(m):
                    ref = m.group(1)
                    if ref in cells:
                        done.add(ref)
                        return f'<c r="{ref}"{m.group(2)}><v>{cells[ref]}</v></c>'
                    return m.group(0)
                xml = re.sub(r'<c r="([A-Z]+\d+)"([^>]*)><v>([^<]*)</v></c>', sub, xml)
                data = xml.encode("utf8")
            dst.writestr(item, data)
    assert done == set(cells), sorted(set(cells) - done)
    wbp.update_from_xlsx_blob(out.getvalue())


def italic_r_title(chart):
    """Set the value axis title with r in italics, as in standard notation."""
    tf = chart.value_axis.axis_title.text_frame
    head, tail = C_TITLE.split(" r", 1)
    p = tf.paragraphs[0]
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    for txt, it in [(head + " ", False), ("r", True), (tail, False)]:
        r = p.add_run()
        r.text = txt
        f = r.font
        f.name, f.size, f.bold, f.italic = B.FONT, Pt(B.SIZE), False, it
        f.color.rgb = B.rgb(B.INK)


def row_geometry(top):
    """Frames and inner plot areas of panels c and d, which sit side by side
    under panel b with plot areas of the same top, bottom and height."""
    plot_top = top + 4.4
    d_fw = P + D_LEFT + D_RIGHT
    d_x = D_FRAME_RIGHT - d_fw
    d_y, d_h = plot_top - 1.0, 1.0 + P + 9.2
    c_w = d_x - ROW_GAP - C_X0
    c_y, c_h = plot_top - 1.0, 1.0 + P + 4.6
    return dict(
        c_frame=(C_X0, c_y, c_w, c_h),
        c_inner=(C_LEFT / c_w, 1.0 / c_h, (c_w - C_LEFT - C_RIGHT) / c_w, P / c_h),
        d_frame=(d_x, d_y, d_fw, d_h),
        d_inner=(D_LEFT / d_fw, 1.0 / d_h, P / d_fw, P / d_h),
    )


def box_plot_area(chart):
    """Thin frame around the plot area of an XY chart, the boxed look the
    toolkit gives bar charts."""
    pa = chart._chartSpace.find(qn("c:chart")).find(qn("c:plotArea"))
    for old in pa.findall(qn("c:spPr")):
        pa.remove(old)
    pa.append(parse_xml(
        f'<c:spPr xmlns:c="{B.CNS}" xmlns:a="{B.DML}"><a:noFill/><a:ln w="{int(0.6 * 12700)}">'
        f'<a:solidFill><a:srgbClr val="{B.INK}"/></a:solidFill></a:ln></c:spPr>'))


def mm_of(emu):
    return emu / 36000.0


def panel_c(fig, top, pr):
    """Grouped columns of Pearson r, one group per CBC value and one column
    per arm, with 95% bootstrap intervals as error bars, in the SpiceMix bar
    style. Values are printed above the BRAN with retina columns only."""
    fig.letter(0, top, "c")
    d = pr[pr.drawn_in_fig5c]
    assert sorted(d.arm_key.unique()) == sorted(ARM_C)
    values = d.drop_duplicates("value_order").sort_values("value_order")
    assert values.value_order.tolist() == list(range(1, 10))
    cats = values.display_label.tolist()

    g = row_geometry(top)
    cx, cy, cw, ch = g["c_frame"]
    b = B.Bars(fig, cx, cy, cw, ch, cats, C_YLIM, horizontal=False, inner=g["c_inner"], gap_width=C_GAP,
               overlap=0, name="Panel c chart")
    for key, color in ARM_C.items():
        a = d[d.arm_key == key].sort_values("value_order")
        assert a.value_order.tolist() == list(range(1, 10))
        assert all(C_YLIM[0] < lo and hi < C_YLIM[1] for lo, hi in zip(a.ci95_low, a.ci95_high))
        b.add(a.arm_label.iloc[0], a.pearson_r, a.ci95_low, a.ci95_high, color=color, open_=key in ARM_OPEN,
              edge=C_EDGE)
    chart = b.build(vaxis={"major": C_MAJOR, "fmt": "0.0", "title": C_TITLE}, caxis={"hide_labels": True},
                    boxed=True)
    italic_r_title(chart)
    exact_workbook(chart)

    # Values above the BRAN with retina columns, three decimals rounded half up.
    lab_name = d[d.arm_key == C_LABELED].arm_label.iloc[0]
    vlabels = b.value_labels(fmt=half_up, series=(lab_name,), offset=C_LABEL_OFFSET)
    assert len(vlabels) == len(cats)

    # Category names as text boxes centered under each group, so no renderer
    # wraps, staggers or tilts them.
    px, py, pw, ph = b.plot_box()
    tw = [B.text_width(c) for c in cats]
    for i in range(len(cats) - 1):     # at least 1 mm of space between neighboring names
        assert pw / len(cats) - (tw[i] + tw[i + 1]) / 2 >= 1.0, (cats[i], cats[i + 1])
    for i, (_, v) in enumerate(values.iterrows()):
        label(fig, b.category_center(i), py + ph + 1.9, v.display_label, align="c", name=f"c category {v.value_key}")

    # Key, two columns at the top right of the plot, above the low groups.
    sq, gap_t, gap_i = 2.0, 1.0, 3.5
    items = [(d[d.arm_key == k].arm_label.iloc[0], c, k in ARM_OPEN) for k, c in ARM_C.items()]
    iw = [sq + gap_t + B.text_width(t) + 0.6 for t, _, _ in items]
    col_w = [max(iw[0::2]), max(iw[1::2])]   # two columns, filled row by row
    x0 = px + pw - 1.5 - sum(col_w) - gap_i
    ky0 = py + 2.3
    key_bottom = ky0 + 3.0 + sq / 2
    # The key must clear every interval and printed value in the groups it covers.
    wc = pw / len(cats)
    under = [i for i in range(len(cats)) if px + (i + 1) * wc > x0 - 0.5]
    tops = [b.value_to_slide(d[(d.value_order == i + 1)].ci95_high.max()) for i in under]
    tops += [mm_of(vlabels[i].top) for i in under]
    assert min(tops) > key_bottom + 1.0, (under, min(tops), key_bottom)
    for j, ((t, c, op), w) in enumerate(zip(items, iw)):
        r, k = divmod(j, 2)
        x = x0 + (0 if k == 0 else col_w[0] + gap_i)
        ky = ky0 + 3.0 * r
        fig.rect(x, ky - sq / 2, sq, sq, fill=B.WHITE if op else c, line=C_EDGE, width=0.75 if op else 0.5,
                 name=f"Key c marker {t}")
        label(fig, x + sq + gap_t, ky, t, name=f"Key c {t}")
    return cy + ch


def panel_d(fig, top, cal, ref):
    """Mean estimated against mean measured hemoglobin, one point per band of
    the measured value, with 95% intervals for BRAN with the retina."""
    g = row_geometry(top)
    dx, dy, dw, dh = g["d_frame"]
    fig.letter(dx - 0.6, top, "d")
    assert (cal.status == "supported").all() and cal[cal.arm_key.isin(list(ARM_D))].drawn_in_fig5d.all()
    bands = cal.drop_duplicates("band_order").sort_values("band_order")
    assert bands.band_order.tolist() == list(range(1, 8))
    thr = ref[(ref.value_key == "hemoglobin") & (ref.sex_key == "female")].reference_low
    assert len(thr) == 1
    thr = float(thr.iloc[0])

    sc = B.Scatter(fig, dx, dy, dw, dh, D_LIM, D_LIM, inner=g["d_inner"], name="Panel d chart")
    px, py, pw, ph = sc.plot_box()
    assert abs(pw - ph) < 1e-9          # square plot area, equal ranges
    unit = ph / (D_LIM[1] - D_LIM[0])   # mm per g/dL on both axes

    # Key rows, upper left, where the identity line and every point leave room.
    kx, k_pitch, k_first, k_line = px + 1.6, 3.0, 2.4, 4.5
    key_y = [py + k_first + i * k_pitch for i in range(len(D_KEY_ORDER))]
    key_bottom = key_y[-1] + 1.3
    # The dotted threshold line stops below the key so it never runs through text.
    thr_top = D_LIM[1] - (key_bottom + 1.2 - py) / unit

    sc.add(D_IDENTITY, [D_LIM[0], D_LIM[1]], [D_LIM[0], D_LIM[1]], color=B.MIDGRAY, marker="none", line=True,
           dash=True, line_width=0.5, ref=True)
    sc.add(D_THRESHOLD, [thr, thr], [D_LIM[0], thr_top], color=B.MIDGRAY, marker="none", line=True,
           line_width=0.5, ref=True)
    pts = []
    labels = {}
    for key, st in ARM_D.items():
        a = cal[cal.arm_key == key].sort_values("band_order")
        assert a.band_order.tolist() == list(range(1, 8))
        lab = a.arm_label.iloc[0]
        labels[key] = lab
        sc.add(lab, a.mean_measured_g_dl, a.mean_estimated_g_dl, color=st["color"], marker=st["marker"],
               size=st["size"], filled=st["filled"], line=True, line_width=st["line_width"])
        assert all(D_LIM[0] < v < D_LIM[1] for v in list(a.mean_measured_g_dl) + list(a.mean_estimated_g_dl))
        pts += list(zip(a.mean_measured_g_dl, a.mean_estimated_g_dl))
    a = cal[cal.arm_key == D_INTERVAL].sort_values("band_order")
    for _, r in a.iterrows():
        assert D_LIM[0] < r.estimated_ci95_low < r.mean_estimated_g_dl < r.estimated_ci95_high < D_LIM[1]
        sc.interval(f"{r.arm_label} 95% CI {r.band_label}", r.estimated_ci95_low, r.estimated_ci95_high,
                    r.mean_measured_g_dl, color=ARM_D[D_INTERVAL]["color"], width=0.75, vertical=True)
        pts.append((r.mean_measured_g_dl, r.estimated_ci95_high))
    for k in sorted(D_OMIT):
        assert k in set(cal.arm_key) and k not in ARM_D
    chart = sc.build(xaxis={"major": D_MAJOR, "fmt": "0", "title": D_XTITLE, "cross_at": D_LIM[0]},
                     yaxis={"major": D_MAJOR, "fmt": "0", "title": D_YTITLE, "cross_at": D_LIM[0]})
    for ser in chart.plots[0].series:
        if ser.name == D_THRESHOLD:
            ser.format.line.dash_style = MSO_LINE_DASH_STYLE.ROUND_DOT
    box_plot_area(chart)
    exact_workbook(chart)

    # Key.
    right_max = kx
    for key, ky in zip(D_KEY_ORDER, key_y):
        st, lab = ARM_D[key], labels[key]
        fig.line(kx, ky, kx + k_line, ky, color=st["color"], width=st["line_width"], name=f"Key d line {lab}")
        if st["marker"] != "none":
            fig.oval(kx + k_line / 2, ky, st["size"] * 0.3528, fill=st["color"] if st["filled"] else B.WHITE,
                     line=st["color"], width=0.5, name=f"Key d marker {lab}")
        label(fig, kx + k_line + 1.1, ky, lab, name=f"Key d {lab}")
        right = kx + k_line + 1.1 + B.text_width(lab) + 0.6
        right_max = max(right_max, right)
        # Clear of the identity line at the bottom of this row.
        yv = D_LIM[1] - (ky + 1.3 - py) / unit
        assert right < sc.to_slide(yv, yv)[0] - 1.0, (lab, right, sc.to_slide(yv, yv)[0])
    # Clear of every point and interval end.
    for x, y in pts:
        sx, sy = sc.to_slide(x, y)
        assert not (kx - 1.0 < sx < right_max + 1.0 and sy < key_bottom + 1.0), (x, y)
    return dy + dh


def main():
    mae, ref, pr, cal = load()
    fig = B.Figure(W, H_MAX)
    a_bottom = panel_a(fig)
    b_bottom = panel_b(fig, a_bottom + 1.0, mae, ref)
    c_bottom = panel_c(fig, b_bottom + 1.0, pr)
    d_bottom = panel_d(fig, b_bottom + 1.0, cal, ref)
    height = round(max(c_bottom, d_bottom) + 1.0, 1)
    assert height <= H_MAX
    fig.prs.slide_height = B.mm(height)
    fig.height_mm = height
    fig.save(OUT)
    print("wrote", OUT, "height", height, "mm")


if __name__ == "__main__":
    main()
