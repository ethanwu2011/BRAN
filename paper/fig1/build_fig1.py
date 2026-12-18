"""Figure 1 (BRAN design and training data) as one editable PowerPoint slide.

A schematic in plain PowerPoint shapes. The training sources of panel a and
the counts printed under them (lower bounds on people and photographs) are
read from the Source Data table fig1a_training_sources.csv, which
extract/extract_fig1a_training_sources.py writes from the training exposure
aggregate. Every other number and name on the figure (feature and value
counts, state size and blocks, heads, blood count names, cohorts, age types)
is read from fig1/FACTS.md. check_fig1.py compares the printed counts with
the table and with the counts typed in FACTS.md. Rectangles are square and
connectors are glued to the shapes they join. Run with a Python that has
python-pptx, or through paper/rebuild_figures.sh.
"""
import csv
import math
import re
import sys
from pathlib import Path

from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Pt

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

FACTS = bran_paper_config.FIGURE_1_FACTS
SRC_CSV = bran_paper_config.SOURCE_DATA / "fig1a_training_sources.csv"
OUT = bran_paper_config.FIGURE_OUT / "Figure_1.pptx"
ICONS = HERE.parent / "icons" / "svg"

LH = 2.5          # line height of 6 pt text, mm
WORDS = {"three": 3, "five": 5, "nine": 9}


# Training sources and counts (Source Data)
def read_training_sources(path=SRC_CSV):
    """One entry per source in table order, with its counts as (n, unit) pairs.

    The table has one row per printed count. Each count is a lower bound
    rounded down to a multiple of 20, and the first count of every source is
    people, which sets the circle area.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        table = sorted(csv.DictReader(handle), key=lambda r: int(r["row_order"]))
    assert [int(r["row_order"]) for r in table] == list(range(1, len(table) + 1))
    rows = []
    for r in table:
        assert r["kind"] in ("Retina only", "Retina and clinical, paired", "Clinical only"), r["kind"]
        assert r["count_rounding"] == "lower bound rounded down to a multiple of 20", r["count_rounding"]
        n = int(r["count_at_least"])
        assert str(n) == r["count_at_least"] and n > 0 and n % 20 == 0, r["count_at_least"]
        if not rows or (rows[-1]["kind"], rows[-1]["source"]) != (r["kind"], r["source"]):
            assert all((x["kind"], x["source"]) != (r["kind"], r["source"]) for x in rows), r["source"]
            rows.append(dict(kind=r["kind"], source=r["source"], counts=[]))
        rows[-1]["counts"].append((n, r["unit"]))
    assert all(x["counts"][0][1] == "people" for x in rows)
    return rows


# Facts
def parse_facts(path=FACTS):
    txt = path.read_text()
    cbc_names = re.search(r"blood count values \(([^)]+)\)", txt).group(1)
    cohorts = re.search(r"without retinal images, (.+)\.\n", txt).group(1)
    f = dict(
        rows=read_training_sources(),
        features=int(re.search(r"becomes (\d+) features", txt).group(1)),
        image_encoder=re.search(r"features from a (\S+) vision transformer", txt).group(1),
        values=int(re.search(r"Clinical measurements\. (\d+) values", txt).group(1)),
        state=int(re.search(r"The state has (\d+) dimensions", txt).group(1)),
        nblocks=WORDS[re.search(r"in (\w+) blocks of \d+", txt).group(1)],
        block=int(re.search(r"blocks of (\d+)", txt).group(1)),
        conditions=int(re.search(r"probabilities for (\d+) conditions", txt).group(1)),
        cbc=WORDS[re.search(r"estimates of (\w+) blood count values", txt).group(1)],
        cbc_names=[s.strip() for s in cbc_names.split(",")],
        ncohorts=WORDS[re.search(r"^- (\w+) external cohorts", txt, re.M).group(1).lower()],
        cohorts=re.findall(r"([A-Za-z]+) \(", cohorts),
        age_types=re.search(r"typed age \(([^)]+)\)", txt).group(1).replace(" or ", ", ").split(", "),
    )
    assert f["nblocks"] * f["block"] == f["state"]
    assert len(f["cbc_names"]) == f["cbc"]
    assert len(f["cohorts"]) == f["ncohorts"]
    return f


F = parse_facts()
KIND_LABEL = {"Retina only": "Retinal only", "Retina and clinical, paired": "Paired", "Clinical only": "Clinical only"}
KIND_COLOR = {"Retina only": B.EYE, "Retina and clinical, paired": B.SHARED, "Clinical only": B.BLOOD}
CBC_ABBR = {"hemoglobin": "Hb", "hematocrit": "Hct", "red cells": "RBC", "MCV": "MCV", "MCH": "MCH",
            "MCHC": "MCHC", "RDW": "RDW", "white cells": "WBC", "platelets": "Plt"}


def fmt_count(n, unit):
    return f"≥{n:,} {unit}"


# Helpers
fig = B.Figure(180, 147)


def runs_width(line, size=B.SIZE, bold=False):
    return sum(B.text_width(t, st.get("size", size), st.get("bold", bold)) for t, st in line)


def T(x, y, s="", size=B.SIZE, bold=False, color=B.INK, align="l", name=None, runs=None):
    """Text box sized to its text, never wrapped. x is the left, center or
    right edge depending on align."""
    if runs is None:
        runs = [[(ln, {})] for ln in s.split("\n")]
    w = max(runs_width(ln, size, bold) for ln in runs) + 0.6
    h = LH * len(runs) * size / B.SIZE
    x0 = x if align == "l" else (x - w / 2 if align == "c" else x - w)
    return fig.text(x0, y, w, h, "", size=size, bold=bold, color=color, align=align, name=name,
                    runs=runs, wrap=False)


def letter(x, y, ch):
    """Panel letter in a box sized to it, so it cannot cover anything."""
    return T(x, y, size=B.LETTER, name=f"Panel {ch}", runs=[[(ch, {"bold": True, "size": B.LETTER})]])


def box(x, y, w, h, lines, line=B.INK, width=B.LINE_PT, dash=False, name=None, color=B.INK,
        bold=False, size=B.SIZE):
    """Square-cornered outlined box with its text inside, so they move together."""
    s = fig.rect(x, y, w, h, fill=None, line=line, width=width, dash=dash, name=name)
    tf = s.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = False
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ln
        r.font.name = B.FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = B.rgb(color)
    return s


# With licensed cut-outs, BioRender library artwork exported by the author
# replaces three Font Awesome icons. The blood tube and the eye come from the BioRender Team template
# "Icon Pack - Anatomy, Physiology and Medicine" (cut out by
# icons/biorender/crop_anatomy.py), and the patient chart from "Icon Pack -
# Patient" (cut out by icons/biorender/crop_people.py). The eye marks retinal
# photographs and the patient chart marks the other clinical values. The narrow
# tube and chart are drawn slightly taller than the Font Awesome icon they replace.
BR_DIR = bran_paper_config.BIORENDER_DIR  # repo patch, see paper/sync_patch.py
BR_TUBE = BR_DIR / "anatomy" / "blood_tube.png"
BR_ART = {"vial": (BR_TUBE, 1.3, "BioRender blood tube"),
          "image": (BR_DIR / "anatomy" / "eye.png", 1.0, "BioRender eye"),
          "stethoscope": (BR_DIR / "people" / "patient_chart.png", 1.15, "BioRender patient chart")}
# Without the cut-outs the Font Awesome vial, image and stethoscope icons are drawn.  # repo patch, see paper/sync_patch.py
if not bran_paper_config.biorender_icons():  # repo patch, see paper/sync_patch.py
    BR_ART = {}  # repo patch, see paper/sync_patch.py
TUBE_SCALE = 1.3


def _aspect(path):
    from PIL import Image
    w, h = Image.open(path).size
    return w / h


_fa_icon = fig.icon


def _icon(name, x, y, size, color=B.INK, label=None):
    if name not in BR_ART:
        return _fa_icon(name, x, y, size, color=color, label=label)
    path, scale, title = BR_ART[name]
    h = size * scale
    pic = fig.shapes.add_picture(str(path), B.mm(x), B.mm(y - (h - size) / 2), height=B.mm(h))
    pic.name = f"{title} {label or ''}".strip()
    return pic


fig.icon = _icon


def icon_w(name, h):
    if name in BR_ART:
        path, scale, _ = BR_ART[name]
        return h * scale * _aspect(path)
    vb = re.search(r'viewBox="0 0 (\d+) (\d+)"', (ICONS / f"{name}.svg").read_text())
    return h * int(vb.group(1)) / int(vb.group(2))


def icon_c(name, cx, cy, h, color, label=None):
    """Icon centered on (cx, cy)."""
    return fig.icon(name, cx - icon_w(name, h) / 2, cy - h / 2, h, color=color, label=label)


def bend_once(c):
    """One bend instead of two. The stored PowerPoint geometry then leaves the
    first shape sideways and enters the second from above or below, which is
    how LibreOffice routes it too."""
    c._element.spPr.find(qn("a:prstGeom")).set("prst", "bentConnector2")
    return c


def anchor(x, y, w, h, name):
    """Invisible rectangle that connectors glue to."""
    return fig.rect(x, y, w, h, fill=None, line=None, name=name)


def cell_row(x, y, n, size, pitch, missing=(), color=B.BLOOD, name="Values"):
    """Row of small squares. Indices in `missing` are hatched."""
    out = []
    for i in range(n):
        if i in missing:
            s = fig.rect(x + i * pitch, y, size, size, pattern=color, line=color, width=0.5,
                         name=f"{name} {i + 1} missing")
        else:
            s = fig.rect(x + i * pitch, y, size, size, fill=color, line=None, name=f"{name} {i + 1} observed")
        out.append(s)
    return out


WIDTHS = [4, 6, 6, 6, 6, 4, 2, 2] + [12] * 13      # pixel person, as in Figure 2a
assert sum(WIDTHS) == F["state"]
BLOCKS = [("retinal-associated", B.EYE), ("shared", B.SHARED), ("clinical-associated", B.BLOOD)]


def pixel_state(x0, y0, pitch, cell, name, prior_block=None, line_w=0.35):
    """The 192-cell state drawn as a pixel person. Cells run top to bottom and
    left to right, so the first 64 are retinal-associated (blue), the next 64
    shared (near-black) and the last 64 clinical-associated (red).
    Cells of `prior_block` are outlined, meaning that block keeps its learned
    prior because its modality is missing."""
    shapes, k = [], 0
    for r, wdt in enumerate(WIDTHS):
        c0 = (12 - wdt) / 2
        for c in range(wdt):
            b = k // F["block"]
            label, col = BLOCKS[b]
            x, y = x0 + (c0 + c) * pitch, y0 + r * pitch
            if b == prior_block:
                ins = line_w * 0.3528 / 2
                s = fig.rect(x + ins, y + ins, cell - 2 * ins, cell - 2 * ins, fill=None, line=col, width=line_w,
                             name=f"{name} cell {k + 1:03d} {label} prior")
            else:
                s = fig.rect(x, y, cell, cell, fill=col, line=None, name=f"{name} cell {k + 1:03d} {label}")
            shapes.append(s)
            k += 1
    fig.group(shapes, name)
    w, h = 12 * pitch - (pitch - cell), len(WIDTHS) * pitch - (pitch - cell)
    return (x0, y0, w, h)


def row_of(k, pitch, y0):
    """Top of the row that holds cell k of the pixel person."""
    acc = 0
    for r, wdt in enumerate(WIDTHS):
        if k < acc + wdt:
            return y0 + r * pitch
        acc += wdt
    raise ValueError(k)


# Panel a
letter(0, 0.5, "a")
AX0, AX1 = 1.5, 55.0
by_kind = {}
for r in F["rows"]:
    by_kind.setdefault(r["kind"], []).append(r)
NMAX = max(r["counts"][0][0] for r in F["rows"])
DMAX = 11.0


def diam(n):
    """Circle area proportional to the lower-bound count of people."""
    return DMAX * math.sqrt(n / NMAX)


GROUPS = [("Retina only", 4.5, 13.4, ["image"]),
          ("Retina and clinical, paired", 19.9, 11.0, ["image", "vial"]),
          ("Clinical only", 32.9, 37.6, ["vial"])]
ICON_COL = {"image": B.EYE, "vial": B.BLOOD}
for kind, gy, gh, icons in GROUPS:
    col = KIND_COLOR[kind]
    fig.rect(AX0, gy, AX1 - AX0, gh, fill=None, line=col, width=0.5, name=f"Group {KIND_LABEL[kind]}")
    T(AX0 + 2.0, gy + 1.4, KIND_LABEL[kind], bold=True, color=col, name=f"Kind {KIND_LABEL[kind]}")
    ix = AX1 - 1.6
    for ic in reversed(icons):
        w = icon_w(ic, 3.0)
        fig.icon(ic, ix - w, gy + 1.3, 3.0, color=ICON_COL[ic], label=f"Icon {ic} {KIND_LABEL[kind]}")
        ix -= w + 1.2
    srcs = by_kind[kind]
    if kind != "Clinical only":
        r = srcs[0]
        lines = [[(r["source"], {"bold": True})]] + [[(fmt_count(n, u), {})] for n, u in r["counts"]]
        ty = gy + 4.9
        cy = ty + LH * len(lines) / 2
        fig.oval(AX0 + 7.0, cy, diam(r["counts"][0][0]), fill=col, name=f"Circle {r['source']}")
        T(AX0 + 12.5, ty, runs=lines, name=f"Source {r['source']}")
    else:
        # Two rows, circles bottom-aligned, names and counts centered below.
        layout = [(18.25, 0), (35.75, 0), (9.5, 1), (27.0, 1), (44.5, 1)]
        base = [gy + 16.8, gy + 30.4]
        for r, (cx, row) in zip(srcs, layout):
            n = r["counts"][0][0]
            d = diam(n)
            fig.oval(AX0 + cx, base[row] - d / 2, d, fill=col, name=f"Circle {r['source']}")
            T(AX0 + cx, base[row] + 0.6, align="c", name=f"Source {r['source']}",
              runs=[[(r["source"], {"bold": True})], [(fmt_count(n, "people"), {})]])

# Panel b
letter(58.5, 0.5, "b")
BXI, BX = 62.0, 65.5               # icon center, row left
SQ, SQP, NSQ = 2.1, 2.7, 8
XT = BX + NSQ * SQP - (SQP - SQ) + 1.5          # tick and bracket
XJ, BRX, BRW, BRH = 108.5, 112.0, 11.0, 5.4    # junction, BRAN box
PX0, PP, PC = 131.5, 1.45, 1.2                  # state left, pitch, cell
PH = len(WIDTHS) * PP - (PP - PC)

rows_b = {"Retinal photograph": (5.0, B.EYE, "image", ()),
          "Other clinical": (20.5, B.BLOOD, "stethoscope", (1, 2, 5, 7)),
          "Blood count": (28.5, B.BLOOD, "vial", (3, 6))}
sq_y = {}
for lab, (ly, col, ic, miss) in rows_b.items():
    T(BX, ly, lab, name=f"Label {lab}")
    y = ly + 3.0
    sq_y[lab] = y
    fig.group(cell_row(BX, y, NSQ, SQ, SQP, missing=miss, color=col, name=lab), f"Glyphs {lab}")
    icon_c(ic, BXI, y + SQ / 2, 3.4, col, label=f"Icon {lab}")

yr = sq_y["Retinal photograph"]
fig.line(XT, yr, XT, yr + SQ, color=B.EYE, name="Tick retinal features")
ret_txt = T(XT + 1.0, yr + SQ / 2 - LH / 2, f"{F['features']} features", name="Retinal features count")
y_top, y_bot = sq_y["Other clinical"], sq_y["Blood count"] + SQ
fig.line(XT, y_top, XT, y_bot, color=B.BLOOD, name="Bracket clinical values")
YB = (y_top + y_bot) / 2                       # height of BRAN and the state center
clin_txt = T(XT + 1.0, YB - LH, f"{F['values']} values\nwith masks", name="Clinical values count")

# Typed age glyphs.
T(BX, 44.0, "Typed age", name="Label Typed age")
icon_c("calendar-days", BXI, 49.0, 3.4, B.INK, label="Icon typed age")
gy = 49.0
age_glyphs = []
# The figure shows two of the age types, reported and unknown. The Methods
# describe all of them.
AGE_SHOWN = ["reported", "unknown"]
assert set(AGE_SHOWN) <= set(F["age_types"]), F["age_types"]
for i, kind in enumerate(AGE_SHOWN):
    cx = BX + 4.0 + i * 10.0
    if kind == "reported":
        a = fig.line(cx - 2.2, gy, cx + 2.2, gy, width=0.5, name="Age reported line")
        b_ = fig.oval(cx, gy, 1.3, fill=B.INK, name="Age reported point")
        age_glyphs += [a, b_]
    elif kind == "interval":
        age_glyphs += [fig.line(cx - 2.0, gy, cx + 2.0, gy, width=1.25, name="Age interval bar"),
                       fig.line(cx - 2.0, gy - 0.8, cx - 2.0, gy + 0.8, width=0.75, name="Age interval lower"),
                       fig.line(cx + 2.0, gy - 0.8, cx + 2.0, gy + 0.8, width=0.75, name="Age interval upper")]
    elif kind == "censored":
        age_glyphs += [fig.line(cx - 2.0, gy - 0.8, cx - 2.0, gy + 0.8, width=0.75, name="Age censored bound"),
                       fig.line(cx - 2.0, gy, cx + 2.3, gy, width=0.75, arrow=True, name="Age censored arrow")]
    elif kind == "unknown":
        unk = fig.rect(cx - 1.0, gy - 1.0, 2.0, 2.0, pattern=B.INK, line=B.INK, width=0.5, name="Age unknown")
        age_glyphs.append(unk)
    T(cx, gy + 2.0, kind, align="c", name=f"Age label {kind}")

# Lines converge on BRAN.
junction = fig.rect(XJ - 0.35, YB - 0.35, 0.7, 0.7, fill=B.SHARED, line=None, name="Junction inputs")
bend_once(fig.connect(ret_txt, 3, junction, 0, color=B.EYE, arrow=False, name="Retinal features into BRAN"))
fig.connect(clin_txt, 3, junction, 1, color=B.BLOOD, arrow=False, kind="straight", name="Clinical values into BRAN")
bend_once(fig.connect(unk, 3, junction, 2, color=B.INK, arrow=False, name="Typed age into BRAN"))
bran = box(BRX, YB - BRH / 2, BRW, BRH, ["BRAN"], line=B.SHARED, bold=True, size=B.TITLE, name="BRAN")
fig.connect(junction, 3, bran, 1, color=B.SHARED, arrow=False, kind="straight", name="Inputs to BRAN")

# The 192-cell state.
PY0 = YB - PH / 2
sx, sy, sw, sh = pixel_state(PX0, PY0, PP, PC, f"BRAN state, {F['state']} cells")
st_anchor = anchor(sx - 0.3, sy, sw + 0.6, sh, "BRAN state anchor")
fig.connect(bran, 3, st_anchor, 1, color=B.SHARED, kind="straight", name="BRAN writes the state")
T(sx + sw / 2, sy - 3.6, f"{F['state']}-dimensional state", bold=True, align="c", name="State title")
# Block brackets and sizes. Row tops of the first and last cell of each block.
bar_x = sx + sw + 2.0
edges = []
for b in range(F["nblocks"]):
    k0, k1 = b * F["block"], (b + 1) * F["block"] - 1
    edges.append((row_of(k0, PP, PY0), row_of(k1, PP, PY0) + PC))
bounds = [edges[0][0]]
for b in range(1, F["nblocks"]):
    bounds.append((edges[b][0] + edges[b - 1][1]) / 2)
bounds.append(edges[-1][1])
for b, (label, col) in enumerate(BLOCKS):
    y0b, y1b = bounds[b] + (0 if b == 0 else 0.4), bounds[b + 1] - (0 if b == F["nblocks"] - 1 else 0.4)
    fig.line(bar_x, y0b, bar_x, y1b, color=col, width=1.0, name=f"Block bar {label}")
    T(bar_x + 1.5, (y0b + y1b) / 2 - LH / 2, name=f"Block size {label}",
      runs=[[(f"{F['block']}", {"bold": True, "color": col}), (f" {label}", {})]])

# Three example states.
EP, EC = 0.72, 0.6
EW = 12 * EP - (EP - EC)
EH = len(WIDTHS) * EP - (EP - EC)
ey = sy + sh + 6.0
examples = [("Retinal only", B.EYE, 2), ("Clinical only", B.BLOOD, 0), ("Both", B.SHARED, None)]
for i, (lab, col, prior) in enumerate(examples):
    ex = sx + i * 14.5
    pixel_state(ex, ey, EP, EC, f"Example state {lab.lower()}", prior_block=prior)
    T(ex + EW / 2, ey + EH + 0.6, lab, color=col, align="c", name=f"Example label {lab}")
kx, kyy = sx, ey + EH + 3.9
fig.rect(kx + 0.06, kyy + 0.56, 1.28, 1.28, fill=None, line=B.SHARED, width=0.5, name="Key learned prior")
T(kx + 2.4, kyy, "outlined, learned prior (modality missing)", name="Key learned prior label")
# Key for observed and missing values, on the same line as the state key.
fig.rect(BX, kyy + 0.35, 1.8, 1.8, fill=B.MIDGRAY, line=None, name="Key observed")
T(BX + 2.6, kyy, "observed", name="Key observed label")
fig.rect(BX + 15.0, kyy + 0.35, 1.8, 1.8, pattern=B.MIDGRAY, line=B.MIDGRAY, width=0.5, name="Key missing")
T(BX + 17.6, kyy, "missing", name="Key missing label")

# Panel c
CY0 = 74.5
letter(0, CY0, "c")
CP, CC = 2.4, 2.0                  # state column cell pitch and size
COLX, COLW = 107.0, 4.0
col_top = CY0 + 6.5
ncell = 4
blk_mid = []
col_cells = []
for b, (label, col) in enumerate(BLOCKS):
    for j in range(ncell):
        y = col_top + (b * ncell + j) * CP
        col_cells.append(fig.rect(COLX, y, COLW, CC, fill=col, line=None, name=f"State column {label} {j + 1}"))
    blk_mid.append(col_top + (b * ncell + (ncell - 1) / 2) * CP + CC / 2)
fig.group(col_cells, "State column")
col_h = 3 * ncell * CP - (CP - CC)
T(COLX + COLW / 2, col_top - 0.4 - 2 * LH, f"{F['state']}-dimensional\nstate", align="c", name="State column title")
y_r, y_p, y_c = blk_mid
blk_anchor = [anchor(COLX, col_top + b * ncell * CP, COLW, ncell * CP - (CP - CC), f"State column anchor {lab}")
              for b, (lab, _) in enumerate(BLOCKS)]
col_anchor = anchor(COLX, col_top, COLW, col_h, "State column anchor")

# Sources, as in Figure 2a.
src_rows = [("Retina only", y_r, by_kind["Retina only"][0]["source"]),
            ("Retina and clinical, paired", y_p, by_kind["Retina and clinical, paired"][0]["source"]),
            ("Clinical only", y_c, f"{len(by_kind['Clinical only'])} sources")]
for kind, y, sub in src_rows:
    col = KIND_COLOR[kind]
    icon_c("database", 3.2, y, 3.6, col, label=f"Source icon {KIND_LABEL[kind]}")
    T(6.3, y - LH, runs=[[(KIND_LABEL[kind], {"bold": True, "color": col})], [(sub, {})]],
      name=f"Source {KIND_LABEL[kind]}")
x0r, xsp, xic = 20.0, 22.5, 24.6
fig.line(x0r, y_r, xic - 0.4, y_r, color=B.EYE, name="Route retinal")
fig.line(x0r, y_c, xic - 0.4, y_c, color=B.BLOOD, name="Route clinical")
fig.line(x0r, y_p, xsp, y_p, color=B.SHARED, name="Route paired")
fig.line(xsp, y_p, xsp, y_r, color=B.EYE, name="Route paired to retinal")
fig.line(xsp, y_p, xsp, y_c, color=B.BLOOD, name="Route paired to clinical")
fig.oval(xsp, y_p, 1.1, fill=B.SHARED, name="Route split")
photo = icon_c("image", xic + 1.8, y_r, 3.6, B.EYE, label="Retinal photographs")
vial = icon_c("vial", xic + 1.8, y_c, 3.6, B.BLOOD, label="Blood count values")
steth = icon_c("stethoscope", xic + 6.3, y_c, 3.6, B.BLOOD, label="Other clinical values")

BH = 8.0
dino = box(33.5, y_r - BH / 2, 19.5, BH, ["Adapted", F["image_encoder"], "(frozen)"], name="Image encoder")
fx = 58.0
fsq = cell_row(fx, y_r - 0.8, 5, 1.6, 2.1, color=B.EYE, name="Retinal feature")
fig.group(fsq, "Glyphs retinal features")
fa = anchor(fx - 0.2, y_r - 0.8, 5 * 2.1 - 0.5 + 0.4, 1.6, "Retinal features anchor")
T(fx + (5 * 2.1 - 0.5) / 2, y_r + 1.5, f"{F['features']} features", align="c", name="Panel c features count")
proj = box(75.0, y_r - BH / 2, 22.0, BH, ["Retinal projection", "and pooling network"], name="Retinal projection")
csq = cell_row(fx, y_c - 0.8, 5, 1.6, 2.1, missing=(2, 4), color=B.BLOOD, name="Clinical value")
fig.group(csq, "Glyphs clinical values")
ca = anchor(fx - 0.2, y_c - 0.8, 5 * 2.1 - 0.5 + 0.4, 1.6, "Clinical values anchor")
T(fx + (5 * 2.1 - 0.5) / 2, y_c + 1.5, f"{F['values']} values with masks", align="c",
  name="Panel c values count")
enc = box(75.0, y_c - BH / 2, 22.0, BH, ["Clinical encoder"], name="Clinical encoder")
age = box(78.0, y_p - 2.2, 16.0, 4.4, ["Typed age"], name="Typed age")

fig.connect(photo, 3, dino, 1, color=B.EYE, kind="straight", name="Photographs to image encoder")
fig.connect(dino, 3, fa, 1, color=B.EYE, kind="straight", name="Image encoder to features")
fig.connect(fa, 3, proj, 1, color=B.EYE, kind="straight", name="Features to retinal projection")
fig.connect(steth, 3, ca, 1, color=B.BLOOD, kind="straight", name="Clinical values to encoder input")
fig.connect(ca, 3, enc, 1, color=B.BLOOD, kind="straight", name="Values to clinical encoder")
fig.connect(age, 2, enc, 0, color=B.INK, kind="straight", name="Typed age to clinical encoder")
fig.connect(proj, 3, blk_anchor[0], 1, color=B.EYE, kind="straight", name="Retinal to retinal-associated block")
fig.connect(enc, 3, blk_anchor[2], 1, color=B.BLOOD, kind="straight", name="Clinical to clinical-associated block")
xjc = 101.5
fig.oval(xjc, y_r, 1.0, fill=B.EYE, name="Branch retinal")
fig.oval(xjc, y_c, 1.0, fill=B.BLOOD, name="Branch clinical")
fig.line(xjc, y_r, xjc, y_p, color=B.EYE, name="Retinal to shared block")
fig.line(xjc, y_c, xjc, y_p, color=B.BLOOD, name="Clinical to shared block")
jsh = fig.rect(xjc - 0.35, y_p - 0.35, 0.7, 0.7, fill=B.SHARED, line=None, name="Junction shared")
fig.connect(jsh, 3, blk_anchor[1], 1, color=B.SHARED, kind="straight", name="Both to shared block")

# Outputs.
OX, OW, OBH = 121.0, 22.5, 4.0
out_rows = []           # (y center, key)
yy = CY0 + 2.0
T(OX, yy, "Native linear heads", name="Header native heads")
heads = [("conditions", f"{F['conditions']} condition logits"), ("cbc", f"{F['cbc']} blood count values")]
y = yy + 2.8
outs = {}
for key, lab in heads:
    outs[key] = box(OX, y, OW, OBH, [lab], name=f"Output {lab}")
    out_rows.append((y + OBH / 2, key))
    y += OBH + 0.8
y += 0.4
T(OX, y, "Auxiliary decoders,\nused in training", name="Header auxiliary decoders")
y += 2 * LH + 0.6
for key, lab in [("values", "Clinical values"), ("features", "Retinal features")]:
    outs[key] = box(OX, y, OW, OBH, [lab], name=f"Output {lab}")
    out_rows.append((y + OBH / 2, key))
    y += OBH + 0.8
y += 0.4
T(OX, y, "Other tasks", name="Header other tasks")
y += LH + 0.6
outs["readout"] = box(OX, y, OW, 6.0, ["Readouts fitted on", "the frozen state"], dash=True,
                      name="Output readouts on the frozen state")
for key, shp in outs.items():
    fig.connect(col_anchor, 3, shp, 1, color=B.SHARED, name=f"State to {key}")

# Which training source supports which objective (FACTS.md).
SUPPORT = {"AI-READI": {"conditions", "cbc", "values", "features"},
           "Clinical only": {"cbc", "values"},
           "BRSET": {"features"}}
TCOL = {"AI-READI": B.SHARED, "Clinical only": B.BLOOD, "BRSET": B.EYE}
tx = {"AI-READI": 151.5, "Clinical only": 163.5, "BRSET": 175.0}
T(163.5, CY0 - 0.7, "Training source", align="c", name="Header training source")
for s, x in tx.items():
    T(x, yy, s, color=TCOL[s], align="c", name=f"Table column {s}")
fig.line(145.5, yy + LH + 0.3, 179.6, yy + LH + 0.3, width=0.5, name="Table rule")
for yc, key in out_rows:
    for s, x in tx.items():
        if key in SUPPORT[s]:
            fig.oval(x, yc, 1.5, fill=TCOL[s], name=f"Dot {key} {s}")

# Panel d
DY0 = 117.5
letter(0, DY0, "d")
BOX_Y, ROW_H = DY0 + 2.0, 13.0
# The frame stops 0.4 mm short of the slide edge so its outline is not cut in half.
COLS = [14.0, 86.0, 132.0, 179.6]
dpx, dpy = 1.5, BOX_Y + ROW_H - (len(WIDTHS) * 0.7 - 0.12) / 2
ds = pixel_state(dpx, dpy, 0.7, 0.58, "Panel d state")
da = anchor(ds[0], ds[1], ds[2], ds[3], "Panel d state anchor")
dbox = fig.rect(COLS[0], BOX_Y, COLS[-1] - COLS[0], 2 * ROW_H, fill=None, line=B.INK, width=0.5, name="Uses frame")
fig.connect(da, 3, dbox, 1, color=B.SHARED, kind="straight", name="State to uses")
for xc in COLS[1:-1]:
    fig.line(xc, BOX_Y, xc, BOX_Y + 2 * ROW_H, color=B.INK, width=0.5, name="Uses divider")
fig.line(COLS[0], BOX_Y + ROW_H, COLS[-1], BOX_Y + ROW_H, color=B.INK, width=0.5, name="Uses divider row")

USES = [  # (column, row, title, figure reference)
    (0, 0, f"{F['conditions']} conditions", "Fig. 2"),
    (1, 0, "Detection as clinical\nfields go missing", "Fig. 3a,b"),
    (2, 0, "Comparison with single-modality\nfoundation models", "Fig. 3c,d"),
    (0, 1, "Erased blood count", "Fig. 4"),
    (1, 1, "Clinical patterns", "Fig. 5"),
    (2, 1, "Three external cohorts\nwithout retinal images", "Extended Data\nFig. 4"),
]
cell = {}
for ci, ri, title, ref in USES:
    x0, x1 = COLS[ci] + 2.0, COLS[ci + 1] - 2.0
    y0 = BOX_Y + ri * ROW_H + 1.5
    key = title.replace("\n", " ")
    T(x0, y0, title, name=f"Use {key}")
    T(x1, y0, ref, bold=True, align="r", name=f"Ref {key}")
    cell[key] = (x0, x1, y0)

GY = 6.8            # glyph top, from the cell's text top
# 26 conditions.
x0, x1, y0 = cell[f"{F['conditions']} conditions"]
half = F["conditions"] // 2
cond = []
for i in range(F["conditions"]):
    cond.append(fig.rect(x0 + (i % half) * 1.9, y0 + GY - 0.4 + (i // half) * 1.9, 1.4, 1.4, fill=B.SHARED,
                         line=None, name=f"Condition {i + 1}"))
fig.group(cond, f"Glyphs {F['conditions']} conditions")
# Detection as clinical fields go missing.
x0, x1, y0 = cell["Detection as clinical fields go missing"]
gx = x0
for g, nmiss in enumerate([0, 2, 4]):
    miss = tuple(range(5 - nmiss, 5))
    fig.group(cell_row(gx, y0 + GY + 0.6, 5, 1.4, 1.8, missing=miss, color=B.BLOOD,
                       name=f"Missingness step {g + 1}"), f"Glyphs missingness step {g + 1}")
    gx += 5 * 1.8 - 0.4
    if g < 2:
        fig.line(gx + 1.2, y0 + GY + 1.3, gx + 4.4, y0 + GY + 1.3, width=0.5, arrow=True, name="Missingness arrow")
        gx += 5.6


def chip(x, y, label, line, w=None, name=None):
    w = w or B.text_width(label) + 1.6
    box(x, y, w, 3.2, [label], line=line, width=0.5, name=name or f"Chip {label}")
    return w


# Comparison with single-modality foundation models.
x0, x1, y0 = cell["Comparison with single-modality foundation models"]
cx = x0
for lab, col in [("BRAN", B.SHARED), ("Retinal models", B.EYE), ("Clinical models", B.BLOOD)]:
    cx += chip(cx, y0 + GY, lab, col, name=f"Comparator {lab}") + 1.0
# Erased blood count.
x0, x1, y0 = cell["Erased blood count"]
chips = [CBC_ABBR[n] for n in F["cbc_names"]]
# Each chip fits its label with the same padding as the other chips in panel d,
# and the row is spread evenly across the cell.
cws = [B.text_width(lab) + 1.6 for lab in chips]
gap = (x1 - x0 - sum(cws)) / (len(chips) - 1)
cx = x0
for lab, cw_ in zip(chips, cws):
    chip(cx, y0 + GY, lab, B.BLOOD, w=cw_)
    cx += cw_ + gap
# Clinical patterns.
x0, x1, y0 = cell["Clinical patterns"]
icon_c("magnifying-glass-chart", x0 + 1.8, y0 + GY + 0.7, 3.6, B.SHARED, label="Icon clinical patterns")
T(x0 + 5.2, y0 + GY - 1.8, "Condition profiles, obesity groups,\nliver stiffness, distance from health",
  name="Clinical patterns list")
# External cohorts.
x0, x1, y0 = cell["Three external cohorts without retinal images"]
icon_c("eye-slash", x0 + 2.0, y0 + GY + 1.6, 3.0, B.EYE, label="Icon no retinal images")
cx = x0 + 5.2
for lab in F["cohorts"]:
    cx += chip(cx, y0 + GY, lab, B.BLOOD, name=f"Cohort {lab}") + 1.0

fig.save(OUT)
print("wrote", OUT)
