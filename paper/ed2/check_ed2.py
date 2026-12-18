"""Check that every value drawn or printed in Extended_Data_Figure_2.pptx
equals ed2_paired_auroc_difference.csv, and check the markers, axes, text and
style of the slide.

The CSV is read with the csv module and float(), so the comparison is with
the exact numbers in the file, independent of the pandas parser used to build.
"""
import csv
import io
import re
import sys
from pathlib import Path

import openpyxl
from pptx import Presentation
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
PPTX = bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_2.pptx"
MINUS = "-"
EMU_MM = 36000
PALETTE = {B.EYE, B.BLOOD, B.SHARED, B.GRAY, B.MIDGRAY, B.INK, B.WHITE}
EXPECTED_MARKERS = {"above zero": (B.SHARED, B.SHARED), "includes zero": (B.SHARED, B.WHITE),
                    "below zero": (B.GRAY, B.GRAY)}

bad = 0


def check(ok, what):
    global bad
    if not ok:
        bad += 1
        print("FAIL", what)
    return ok


# Source data
with open(SRC / "ed2_paired_auroc_difference.csv", newline="") as fh:
    rows = list(csv.DictReader(fh))
for r in rows:
    r["row"] = int(r["row"])
    for k in ("estimate", "ci_low", "ci_high"):
        r[k] = float(r[k])
    r["decimals_printed"] = int(r["decimals_printed"])
rows.sort(key=lambda r: r["row"])
check([r["row"] for r in rows] == list(range(1, 11)), "CSV rows are 1 to 10")

# The marker class column must agree with the interval itself.
for r in rows:
    cls = "above zero" if r["ci_low"] > 0 else ("below zero" if r["ci_high"] < 0 else "includes zero")
    check(cls == r["interval_vs_zero"], f"row {r['row']} interval_vs_zero agrees with the bounds")
    check((r["excludes_zero"] == "True") == (cls != "includes zero"), f"row {r['row']} excludes_zero agrees")


def fmt(v, d):
    from decimal import Decimal, ROUND_HALF_UP
    s = format(Decimal(repr(abs(float(v)))).quantize(Decimal("0." + "0" * (d - 1) + "1"), rounding=ROUND_HALF_UP), "f")
    if set(s) <= {"0", "."}:
        return s
    return ("+" if v > 0 else MINUS) + s


def printed(r):
    d = min(r["decimals_printed"], 3)
    return f"{fmt(r['estimate'], d)} ({fmt(r['ci_low'], d)} to {fmt(r['ci_high'], d)})"


# Spot checks against the strings quoted in SPEC_ed2.md.
check(printed(rows[0]) == "+0.032 (+0.022 to +0.042)", "row 1 at three decimals (spec gave +0.0320 (+0.0221 to +0.0420) at four)")
check(printed(rows[6]) == f"{MINUS}0.021 ({MINUS}0.030 to {MINUS}0.013)", "spec example row 7")
check(printed(rows[8]).startswith("0.000 ("), "spec example row 9 prints 0.000 without a sign")

# Slide
prs = Presentation(PPTX)
check(len(prs.slides) == 1, "one slide")
SW, SH = prs.slide_width, prs.slide_height
check(SW == B.mm(180), "slide is 180 mm wide")
check(SH <= B.mm(170), "slide is at most 170 mm tall")
slide = prs.slides[0]
shapes = list(slide.shapes)
charts = [s for s in shapes if getattr(s, "has_chart", False) and s.has_chart]
check(len(charts) == 1 and charts[0].name == "Forest plot chart", "one chart named Forest plot chart")
frame = charts[0]
chart = frame.chart

for s in shapes:
    check(s.left >= 0 and s.top >= 0 and s.left + s.width <= SW and s.top + s.height <= SH,
          f"shape {s.name} inside the slide")

# Chart series
def series_xy(ser):
    el = ser._element
    xs = [float(v.text) for v in el.find(".//{*}xVal").iter("{*}v")]
    ys = [float(v.text) for v in el.find(".//{*}yVal").iter("{*}v")]
    return xs, ys


sers = {s.name: s for s in chart.plots[0].series}
check(set(sers) == {"Zero"} | {f"Row {k}" for k in range(1, 11)}, "series are Zero and Row 1 to Row 10")
y_of = {r["row"]: 11 - r["row"] for r in rows}
for r in rows:
    name = f"Row {r['row']}"
    if not check(name in sers, f"{name} present"):
        continue
    xs, ys = series_xy(sers[name])
    ok = xs == [r["estimate"], r["estimate"], r["ci_low"], r["ci_high"]]
    check(ok, f"{name} x values equal estimate, estimate, ci_low, ci_high")
    check(ys == [y_of[r["row"]]] * 4, f"{name} sits on its row")
    # Markers on points 0 and 1 only, colors from interval_vs_zero.
    el = sers[name]._element
    sym = el.find("{*}marker/{*}symbol")
    check(sym is not None and sym.get("val") == "none", f"{name} has no series-level marker")
    dpts = {int(d.find("{*}idx").get("val")): d for d in el.findall("{*}dPt")}
    check(sorted(dpts) == [0, 1], f"{name} styles points 0 and 1 only")
    want = EXPECTED_MARKERS[r["interval_vs_zero"]]
    for i, col in zip((0, 1), want):
        d = dpts.get(i)
        if d is None:
            continue
        fill = d.find("{*}marker/{*}spPr/{*}solidFill/{*}srgbClr")
        seg = d.find("{*}spPr/{*}ln/{*}solidFill/{*}srgbClr")
        check(d.find("{*}marker/{*}symbol").get("val") == "square", f"{name} point {i} is a square")
        check(fill is not None and fill.get("val") == col, f"{name} point {i} marker color {col}")
        check(seg is not None and seg.get("val") == col, f"{name} point {i} line color {col}")
    size0 = int(dpts[0].find("{*}marker/{*}size").get("val"))
    size1 = int(dpts[1].find("{*}marker/{*}size").get("val"))
    check(size1 < size0, f"{name} inner square smaller than outer square")
    print(f"row {r['row']:2d} {r['interval_vs_zero']:13s} values ok" if ok else f"row {r['row']} MISMATCH")

xs, ys = series_xy(sers["Zero"])
check(all(v == 0 for v in xs), "zero line at x = 0")
el_order = [s.find(".//{*}tx//{*}v").text for s in chart._chartSpace.findall(".//{*}ser")]
zero_el = chart._chartSpace.findall(".//{*}ser")[-1]
check(el_order[-1] == "Zero" and zero_el.find("{*}order").get("val") == "0",
      "zero line is last in the document and first in c:order")

# Embedded workbook (Edit Data) holds the same numbers.
wb = openpyxl.load_workbook(io.BytesIO(chart.part.chart_workbook.xlsx_part.blob))
ws = wb["Sheet1"]


def ref_values(ref):
    m = re.fullmatch(r"Sheet1!\$([A-Z]+)\$(\d+):\$([A-Z]+)\$(\d+)", ref)
    col, r0, _, r1 = m.groups()
    return [ws[f"{col}{i}"].value for i in range(int(r0), int(r1) + 1)]


for name, ser in sers.items():
    el = ser._element
    cx = ref_values(el.find("{*}xVal/{*}numRef/{*}f").text)
    cy = ref_values(el.find("{*}yVal/{*}numRef/{*}f").text)
    xs, ys = series_xy(ser)
    check([float(v) for v in cx] == xs and [float(v) for v in cy] == ys,
          f"{name} workbook cells equal the chart values")

# Axes
xa, ya = chart.category_axis, chart.value_axis
lo_all = min(r["ci_low"] for r in rows)
hi_all = max(r["ci_high"] for r in rows)
check(xa.minimum_scale < lo_all and xa.maximum_scale > hi_all, "x axis covers every interval")
check(xa.axis_title.text_frame.text == "BRAN minus comparator, AUROC (95% CI)", "x axis title")
check(ya.tick_label_position is not None and ya.tick_label_position.name == "NONE", "no y tick labels")

# Geometry of the inner plot, to place rows on the slide.
ml = chart._chartSpace.find(".//{*}plotArea/{*}layout/{*}manualLayout")
lx, ly, lw, lh = (float(ml.find(f"{{*}}{k}").get("val")) for k in ("x", "y", "w", "h"))
fx, fy, fw, fh = (v / EMU_MM for v in (frame.left, frame.top, frame.width, frame.height))
plot_l, plot_r = fx + lx * fw, fx + (lx + lw) * fw
ymin, ymax = ya.minimum_scale, ya.maximum_scale


def slide_y(v):
    return fy + (ly + (1 - (v - ymin) / (ymax - ymin)) * lh) * fh


# Text
texts = {s.name: s for s in shapes if s.has_text_frame and s.text_frame.text.strip()}
expected = {}
first_row = {}
for r in rows:
    first_row.setdefault(r["group"], r["row"])
    expected[f"Label row {r['row']}"] = (r["label"], r["row"], False)
    expected[f"Value row {r['row']}"] = (printed(r), r["row"], False)
for g, k in first_row.items():
    expected[f"Group {g}"] = (g, k, True)
check(set(texts) == set(expected), "text boxes are exactly the labels, group headings and values")
check(len(first_row) == 5, "five groups")

for name, (txt, row, bold) in expected.items():
    tb = texts.get(name)
    if not check(tb is not None, f"text box {name} present"):
        continue
    check(tb.text_frame.text == txt, f"{name} reads {txt!r}")
    runs = [r for p in tb.text_frame.paragraphs for r in p.runs]
    check(all(r.font.name == "Arial" and r.font.size.pt == B.SIZE for r in runs), f"{name} Arial 6 pt")
    check(all(bool(r.font.bold) == bold for r in runs), f"{name} bold is {bold}")
    check(tb.text_frame.word_wrap is False, f"{name} does not wrap")
    left, top = tb.left / EMU_MM, tb.top / EMU_MM
    w, h = tb.width / EMU_MM, tb.height / EMU_MM
    check(w >= B.text_width(txt, bold=bold), f"{name} box is wide enough for its text")
    check(abs(top + h / 2 - slide_y(11 - row)) < 0.3, f"{name} is level with row {row}")
    if name.startswith("Label") or name.startswith("Group"):
        check(left + w <= plot_l - 1.0, f"{name} ends left of the plot")
    if name.startswith("Value"):
        check(left >= plot_r + 1.0, f"{name} starts right of the plot")
        check("\u2212" not in txt, f"{name} uses a hyphen-minus, not U+2212")

# Group headings must not run into the row labels.
for g, k in first_row.items():
    gb, lb = texts[f"Group {g}"], texts[f"Label row {k}"]
    check(gb.left + gb.width + B.mm(1) <= lb.left, f"group {g} heading clear of its row label")

# Style
xml = slide._element.xml + chart._chartSpace.xml
colors = set(re.findall(r'srgbClr val="([0-9A-Fa-f]{6})"', xml))
check(colors <= PALETTE, f"only palette colors used ({sorted(colors - PALETTE)} extra)")
check("roundRect" not in xml, "no rounded rectangles")
check("outerShdw" not in xml and "gradFill" not in xml, "no shadows or gradients")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
