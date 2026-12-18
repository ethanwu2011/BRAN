"""Extended Data Figure 3 as one editable PowerPoint slide.

Linear and raw-feature comparators for blood count estimation. Every panel
is a native PowerPoint chart whose
values come from the source data CSVs, so Edit Data in PowerPoint shows the
same numbers. Row names and axis titles are text boxes placed from the
pinned plot areas.

The three AUROC plots (d, upper e, upper f) are native horizontal bar
charts (B.Bars) in the SpiceMix bar style. They have pastel fills, a thin
dark outline on every bar, black 95% intervals drawn as custom error bars
whose distances live in the embedded workbook, a boxed plot area, and each
value printed beyond its interval to three decimals (rounded half up from
the CSV value). Bars start at 0.5, chance. All other plots are XY
charts of points and interval lines and keep the saturated colors.

Color rule of this figure
- BRAN with the retina           near-black filled circle, slate bar (B.BRAN_BAR)
- BRAN without the retina        red filled circle, light red bar (B.BLOOD_FILL)
- BRAN given retina and age      blue filled circle, light blue bar (B.EYE_FILL)
- Ridge comparators              gray ring with white center, open bar with the dark outline
- References                     gray ring with white center, light gray bar (B.GRAY_FILL)
Panel g also uses shape. Circles are the logistic map, squares the normal
residual map.

How the open gray markers are built
LibreOffice paints a chart marker in its fill color only and ignores its
outline, so a white marker with a gray outline disappears in the preview.
Each open marker is therefore two series on the same cells. "<name>" is a
gray ring (no fill, gray outline), which is a true open marker in
PowerPoint. "<name>, white center" is a slightly smaller white disc that
punches the center out of the ring in LibreOffice. Both read the same two
workbook columns, so Edit Data changes them together.

Draw order. LibreOffice draws earlier series on top and drops any series
that comes before a longer one. PowerPoint draws by c:order, later on top.
The script writes the series longest first and, within a length, from the
top layer down (white center, ring, BRAN, intervals, reference line), and
sets c:order to the reverse, so both programs stack them the same way.

The per-value difference of BRAN without the retina minus ridge (table
cbc_ed_b) is not drawn, because panel a already shows ridge beside BRAN.
Panel c shows only its four arms, without the paired-difference plot, and
panel d only the training median, ridge and BRAN with the retina. Panels b,
e and g draw tables cbc_ed_e, cbc_ed_g and cbc_ed_h. The undrawn values stay
in the Source Data, and the legend states the two results that are not
plotted.

Run with a Python that has python-pptx.
"""
import io
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
import xlsxwriter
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
OUT = bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_3.pptx"

SETTING_COLOR = {"with_retina": B.SHARED, "without_retina": B.BLOOD, "retina_and_age": B.EYE}
CMP = B.MIDGRAY          # ring and interval color of ridge comparators and references
MSIZE = 4                # marker size in points
WHITE_SIZE = 3           # white center of an open marker, in points
RING_PT = 0.75           # ring width of open markers in PowerPoint
REF_PT = 0.5             # zero line and line at 1
WHITE_SUFFIX = ", white center"
LAYER = {"white": 0, "ring": 1, "bran": 2, "interval": 3, "ref": 4}
SETTING_NAME = {"with_retina": "BRAN with retina", "without_retina": "BRAN without retina",
                "retina_and_age": "Retina and age"}
MARKER_STYLE = {"circle": XL_MARKER_STYLE.CIRCLE, "square": XL_MARKER_STYLE.SQUARE}


def setting_color(row):
    return SETTING_COLOR[row["bran_setting"]]


# Value names are printed from the display_label column of the Source Data, which abbreviates red cells and
# white cells to RBC and WBC as panel a of Fig. 5 and the legends do (value_label keeps the full names).


def csv(name):
    # round_trip keeps every float exactly as written in the CSV (the default
    # parser can change the 17th digit).
    df = pd.read_csv(SRC / name, float_precision="round_trip")
    if "value_label" in df.columns:
        assert df.display_label.notna().all() and (df.display_label != "").all(), name
    return df


A = csv("cbc_ed_a_mae_relative_to_median.csv")
C = csv("cbc_ed_c_low_hemoglobin.csv")
D = csv("cbc_ed_d_downstream_macro_auroc.csv")
E = csv("cbc_ed_e_bran_minus_ridge_retinal.csv")
F = csv("cbc_ed_f_low_hemoglobin_auroc.csv")
G = csv("cbc_ed_g_downstream_four_arms.csv")
H = csv("cbc_ed_h_calibration_low_hemoglobin.csv")

HEIGHT = 166.0
fig = B.Figure(180, HEIGHT)


# Chart helper
class Plot:
    """A Scatter whose inner plot area is exactly (px, py, pw, ph) in mm.

    Series are collected first and written in build(), so the draw order can
    be set for both PowerPoint and LibreOffice."""

    def __init__(self, name, px, py, pw, ph, xlim, ylim, pad_l=3.5, pad_r=3.5, pad_t=1.0, pad_b=5.5):
        pad_r = min(pad_r, fig.width_mm - (px + pw))      # keep the chart frame on the slide
        x, y = px - pad_l, py - pad_t
        w, h = pw + pad_l + pad_r, ph + pad_t + pad_b
        self.sc = B.Scatter(fig, x, y, w, h, xlim, ylim,
                            inner=(pad_l / w, pad_t / h, pw / w, ph / h), name=name)
        self.name, self.px, self.py, self.pw, self.ph = name, px, py, pw, ph
        self.xlim, self.ylim = xlim, ylim
        self.items = []

    # series
    def ref(self, name, x, dash=False):
        self.items.append(dict(layer="ref", name=name, xs=[x, x], ys=list(self.ylim), dash=dash))

    def interval(self, name, lo, hi, y, color):
        assert self.xlim[0] < lo and hi < self.xlim[1], f"{self.name} {name} outside the axis"
        self.items.append(dict(layer="interval", name=name, xs=[lo, hi], ys=[y, y], color=color))

    def bran(self, name, xs, ys, color, markers=None):
        """Filled BRAN markers of one setting, one series. `markers` gives a
        symbol per point (panel g). LibreOffice keeps a per-point symbol but
        not a per-point color, so each setting has its own series."""
        xs, ys = list(xs), list(ys)
        markers = list(markers) if markers is not None else ["circle"] * len(xs)
        self.items.append(dict(layer="bran", name=name, xs=xs, ys=ys, color=color, markers=markers,
                               marker=markers[0]))

    def open(self, name, xs, ys, marker="circle"):
        """Open gray markers (ring plus white center on the same cells)."""
        self.items.append(dict(layer="ring", name=name, xs=list(xs), ys=list(ys), marker=marker))
        self.items.append(dict(layer="white", name=name + WHITE_SUFFIX, xs=list(xs), ys=list(ys),
                               marker=marker, alias=name))

    # text
    def to_slide(self, x, y):
        return self.sc.to_slide(x, y)

    def label(self, text, y, gap=1.6):
        """Row name, right aligned against the plot, centered on row y."""
        _, sy = self.to_slide(self.xlim[0], y)
        tw = B.text_width(text) + 0.4
        fig.text(self.px - gap - tw, sy - 1.5, tw, 3.0, text, align="r", anchor="m", wrap=False,
                 name=f"Row label {self.name} | {text}")

    def title(self, text):
        tw = B.text_width(text) + 0.4
        cx = self.px + self.pw / 2
        fig.text(cx - tw / 2, self.py + self.ph + 5.0, tw, 3.0, text, align="c", anchor="m", wrap=False,
                 name=f"Axis title {self.name} | {text}")

    # build
    def build(self, major, fmt, title):
        for it in self.items:
            if it["layer"] == "ref":
                self.sc.add(it["name"], it["xs"], it["ys"], color=B.MIDGRAY, marker="none", line=True,
                            dash=it["dash"], line_width=REF_PT)
            elif it["layer"] == "interval":
                self.sc.interval(it["name"], it["xs"][0], it["xs"][1], it["ys"][0], color=it["color"],
                                 width=B.LINE_PT)
            elif it["layer"] == "bran":
                self.sc.add(it["name"], it["xs"], it["ys"], color=it["color"], size=MSIZE,
                            marker=it["marker"], filled=True)
            elif it["layer"] == "ring":
                self.sc.add(it["name"], it["xs"], it["ys"], color=CMP, size=MSIZE, marker=it["marker"],
                            filled=False)
            else:
                self.sc.add(it["name"], it["xs"], it["ys"], color=B.WHITE, size=WHITE_SIZE,
                            marker=it["marker"], filled=True)
        self.sc.build(xaxis={"major": major, "fmt": fmt, "cross_at": self.ylim[0]},
                      yaxis={"hide_labels": True, "no_ticks": True, "hide_line": True,
                             "cross_at": self.xlim[0]})
        chart = self.sc.chart
        by_name = {s.name: s for s in chart.plots[0].series}
        assert len(by_name) == len(self.items), f"{self.name} has duplicate series names"
        for it in self.items:
            ser = by_name[it["name"]]
            if it["layer"] == "ring":
                ser.marker.format.fill.background()
                ser.marker.format.line.color.rgb = B.rgb(CMP)
                ser.marker.format.line.width = Pt(RING_PT)
            elif it["layer"] == "white":
                ser.marker.format.line.fill.background()
            elif it["layer"] == "bran":
                for i, mk in enumerate(it["markers"]):
                    if mk == it["marker"]:
                        continue
                    pm = ser.points[i].marker
                    pm.style = MARKER_STYLE[mk]
                    pm.size = MSIZE
                    pm.format.fill.solid()
                    pm.format.fill.fore_color.rgb = B.rgb(it["color"])
                    pm.format.line.color.rgb = B.rgb(it["color"])
                    pm.format.line.width = Pt(0.5)
        self._order(chart)
        self._workbook(chart)
        self.title(title)
        return self

    def _order(self, chart):
        """Longest first, then top layer first. c:order is the reverse."""
        idx = {it["name"]: k for k, it in enumerate(self.items)}
        order = sorted(self.items, key=lambda it: (-len(it["xs"]), LAYER[it["layer"]], idx[it["name"]]))
        lengths = [len(it["xs"]) for it in order]
        assert lengths == sorted(lengths, reverse=True)
        sers = {self._ser_name(s): s for s in chart._chartSpace.findall(".//" + qn("c:ser"))}
        parent = next(iter(sers.values())).getparent()
        start = list(parent).index(parent.findall(qn("c:ser"))[0])
        for s in sers.values():
            parent.remove(s)
        for i, it in enumerate(order):
            parent.insert(start + i, sers[it["name"]])
        written = [self._ser_name(s) for s in parent.findall(qn("c:ser"))]
        assert written == [it["name"] for it in order], (self.name, written)
        n = len(order)
        for i, it in enumerate(order):
            sers[it["name"]].find(qn("c:order")).set("val", str(n - 1 - i))
        self.order = [it["name"] for it in order]

    @staticmethod
    def _ser_name(ser):
        return ser.find(qn("c:tx")).find(".//" + qn("c:v")).text

    def _workbook(self, chart):
        """One pair of columns per series in reading order. A white center
        reads its ring's columns, and its name sits in a column of its own."""
        sers = {self._ser_name(s): s for s in chart._chartSpace.findall(".//" + qn("c:ser"))}
        buf = io.BytesIO()
        wb = xlsxwriter.Workbook(buf, {"in_memory": True})
        ws = wb.add_worksheet("Sheet1")
        refs, col, exact = {}, 0, {}
        items = {it["name"]: it for it in self.items}
        in_order = [items[n] for n in self.order]
        for it in in_order:
            if it["layer"] == "white":
                continue
            n = len(it["xs"])
            xc, yc = B._col(col), B._col(col + 1)
            ws.write(0, col, f"{it['name']} x")
            ws.write(0, col + 1, it["name"])
            for r, (a, b) in enumerate(zip(it["xs"], it["ys"])):
                ws.write_number(r + 1, col, float(a))
                ws.write_number(r + 1, col + 1, float(b))
                exact[f"{xc}{r + 2}"], exact[f"{yc}{r + 2}"] = float(a), float(b)
            refs[it["name"]] = (f"Sheet1!${yc}$1", f"Sheet1!${xc}$2:${xc}${n + 1}",
                                f"Sheet1!${yc}$2:${yc}${n + 1}")
            col += 2
        for it in in_order:
            if it["layer"] != "white":
                continue
            c = B._col(col)
            ws.write(0, col, it["name"])
            refs[it["name"]] = (f"Sheet1!${c}$1",) + refs[it["alias"]][1:]
            col += 1
        wb.close()
        for name, (tx, xr, yr) in refs.items():
            ser = sers[name]
            ser.find(qn("c:tx")).find(qn("c:strRef")).find(qn("c:f")).text = tx
            ser.find(qn("c:xVal")).find(qn("c:numRef")).find(qn("c:f")).text = xr
            ser.find(qn("c:yVal")).find(qn("c:numRef")).find(qn("c:f")).text = yr
        chart.part.chart_workbook.update_from_xlsx_blob(exact_numbers(buf.getvalue(), exact))


def exact_numbers(blob, exact):
    """xlsxwriter writes numbers to 16 significant digits, so a few values lose
    their last digit. Rewrite every numeric cell with Python's shortest exact
    form, so Edit Data holds the CSV values to the last digit."""
    import re
    import zipfile
    src = zipfile.ZipFile(io.BytesIO(blob))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "xl/worksheets/sheet1.xml":
                xml = data.decode("utf-8")

                def fix(m):
                    ref = m.group(1)
                    return f'<c r="{ref}"{m.group(2)}><v>{exact[ref]!r}</v></c>' if ref in exact else m.group(0)
                xml, k = re.subn(r'<c r="([A-Z]+\d+)"([^>]*)><v>[^<]*</v></c>', fix, xml)
                assert k >= len(exact)
                data = xml.encode("utf-8")
            dst.writestr(info, data)
    return out.getvalue()


def letter(x, y, ch):
    """Panel letter in a box only as wide as the letter (the toolkit box is
    90 mm wide and would run off the right edge of the slide)."""
    tb = fig.letter(x, y, ch)
    tb.width = B.mm(B.text_width(ch, B.LETTER, True) + 0.8)
    return tb


def key_marker(cx, cy, color, kind, shape="circle"):
    """Key symbol drawn as a shape. kind is 'filled' or 'open'."""
    d = MSIZE * 0.3528
    fill = color if kind == "filled" else B.WHITE
    lw = 0.5 if kind == "filled" else RING_PT
    if shape == "circle":
        return fig.oval(cx, cy, d, fill=fill, line=color, width=lw, name="Key symbol")
    return fig.rect(cx - d / 2, cy - d / 2, d, d, fill=fill, line=color, width=lw, name="Key symbol")


def key_row(x, y, items, gap=2.4):
    """Horizontal key on the panel letter line. items = (text, color, kind, shape)."""
    cy = y + 1.5
    for text, color, kind, shape in items:
        key_marker(x + 0.75, cy, color, kind, shape)
        tw = B.text_width(text) + 0.4
        fig.text(x + 2.1, cy - 1.5, tw, 3.0, text, anchor="m", wrap=False, name=f"Key {text}")
        x += 2.1 + tw + gap
    return x - gap


# Layout
LETTER_Y = {1: 0.0, 2: 54.0, 3: 115.0}
PLOT_TOP = {1: 5.0, 2: 59.0, 3: 120.0}
COL_X = {1: 0.0, 2: 60.0, 3: 120.0}
PITCH_A = 3.9            # rows of a and b
PITCH_E = 4.7            # rows of e
PITCH_F = 3.6            # rows of the arm plots in c, d, f, g
PITCH_H = 4.1            # arms of h
F_BAR_H = 24.5           # plot height of the AUROC bars in f (three pairs)
VAL_YLIM = (0.4, 10.05)
KEY_DY = 0.35


def value_y(order):
    """The nine values from the top, with the larger gap between MCHC and RDW."""
    slot = order + (0.45 if order >= 7 else 0.0)
    return 10.45 - slot


def rows_y(n, gaps=()):
    """Top-down positions for n rows, with an extra 0.3 before each row index in gaps."""
    ys, y = [], 0.0
    for i in range(n):
        if i in gaps:
            y += 0.3
        ys.append(-y)
        y += 1.0
    top = n + 0.3 * len(gaps)
    return [top + v for v in ys]


def span(ys):
    return (min(ys) - 0.6, max(ys) + 0.6)


def arm_forest(name, df, px, py, pw, xlim, major, fmt, title, ys, zero=False, label=True, ylim=None):
    """One plot of arms. Each row is one estimate and its interval."""
    ylim = ylim or span(ys)
    p = Plot(name, px, py, pw, (ylim[1] - ylim[0]) * PITCH_F, xlim, ylim)
    if zero:
        p.ref("Zero", 0.0, dash=True)   # dashed zero line, as in the other figures
    rows = list(zip([r for _, r in df.iterrows()], ys))
    for r, y in rows:
        p.interval(f"{r.arm_label} 95% CI", r.ci_low, r.ci_high, y,
                   setting_color(r) if r.is_bran else CMP)
    for setting in SETTING_COLOR:
        br = [(r, y) for r, y in rows if r.is_bran and r.bran_setting == setting]
        if br:
            p.bran(SETTING_NAME[setting], [r.estimate for r, _ in br], [y for _, y in br], SETTING_COLOR[setting])
    op = [(r, y) for r, y in rows if not r.is_bran]
    if op:
        refs = [bool(r.get("is_reference", False)) for r, _ in op]
        oname = "References" if all(refs) else ("Ridge" if not any(refs) else "Ridge and references")
        p.open(oname, [r.estimate for r, _ in op], [y for _, y in op])
    p.build(major, fmt, title)
    if label:
        for r, y in rows:
            p.label(r.arm_label, y)
    return p


def bottom_aligned(ys, bottom):
    lim = span(ys)
    return bottom - (lim[1] - lim[0]) * PITCH_F


# AUROC bars
AUROC_BASE = 0.5         # chance, where every AUROC bar starts
BAR_GAP = 50             # gap between bars of the single-series plots, % of bar thickness
PAIR_GAP = 100           # gap between the BRAN and matched ridge pairs of f
SETTING_BAR = {"with_retina": B.BRAN_BAR, "without_retina": B.BLOOD_FILL, "retina_and_age": B.EYE_FILL}
REF_FILL = B.GRAY_FILL   # references, light gray bars
BAR_SERIES = "Macro AUROC"
PAIR_SERIES = ("BRAN", "Matched ridge")
VALUE_PT = B.SIZE - 0.5  # printed AUROC values
VALUE_GAP = 0.7          # mm between the interval end and its printed value


def bar_style(r):
    """(fill, open) of one bar. BRAN in the pastel fill of its setting,
    references light gray, ridge comparators open (white with the dark
    outline that every bar has)."""
    if r.is_bran:
        return SETTING_BAR[r.bran_setting], False
    if bool(r.get("is_reference", False)):
        return REF_FILL, False
    return B.WHITE, True


def three_decimals(v):
    """AUROC printed to three decimals, rounded half up from the CSV value.
    repr gives the shortest decimal that reads back as the same float, which
    is the value as written in the CSV."""
    return str(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


class BarPlot:
    """A B.Bars chart whose inner plot area is exactly (px, py, pw, ph) in mm,
    with row names and the axis title as text boxes, like Plot."""

    def __init__(self, name, px, py, pw, ph, categories, vlim, gap, pad_l=3.5, pad_r=3.5, pad_t=1.0, pad_b=5.5):
        pad_r = min(pad_r, fig.width_mm - (px + pw))
        x, y = px - pad_l, py - pad_t
        w, h = pw + pad_l + pad_r, ph + pad_t + pad_b
        self.b = B.Bars(fig, x, y, w, h, categories, vlim, horizontal=True,
                        inner=(pad_l / w, pad_t / h, pw / w, ph / h), name=name, gap_width=gap, overlap=0)
        self.name, self.px, self.py, self.pw, self.ph = name, px, py, pw, ph
        self.vlim, self.gap, self.n = vlim, gap, len(categories)
        self.specs = []

    def add(self, name, rows, colors, open_=False, color=B.INK):
        for r in rows:
            assert self.vlim[0] < r.ci_low and r.ci_high < self.vlim[1], f"{self.name} {r.arm_label} outside the axis"
        self.b.add(name, [r.estimate for r in rows], [r.ci_low for r in rows], [r.ci_high for r in rows],
                   color=color, colors=colors, open_=open_, err_color=B.INK, edge=B.BAR_EDGE)
        self.specs.append(rows)

    def build(self, major, fmt, title, open_points=()):
        chart = self.b.build(vaxis={"major": major, "fmt": fmt}, caxis={"hide_labels": True}, boxed=True)
        # Open bars inside a series of filled ones (ridge in d). White fill and
        # the same dark outline as every other bar.
        for si, pi in open_points:
            B.Bars._style_fill(chart.plots[0].series[si].points[pi].format, B.WHITE, True, 0.5, B.BAR_EDGE)
        self._exact_workbook(chart)
        tw = B.text_width(title) + 0.4
        fig.text(self.px + self.pw / 2 - tw / 2, self.py + self.ph + 5.0, tw, 3.0, title, align="c", anchor="m",
                 wrap=False, name=f"Axis title {self.name} | {title}")
        self.chart = chart
        return chart

    def values(self):
        """Each AUROC printed just beyond the end of its interval, centered on
        its bar, as an editable text box. Every label must stay inside the
        boxed plot area."""
        right = self.px + self.pw
        for j, rows in enumerate(self.specs):
            for i, r in enumerate(rows):
                txt = three_decimals(r.estimate)
                tw = B.text_width(txt, VALUE_PT) + 0.4
                x = self.b.value_to_slide(r.ci_high) + VALUE_GAP
                assert x + tw < right - 0.3, f"{self.name} value of {r.arm_label} runs past the plot frame"
                fig.text(x, self.bar_center(i, j) - 1.2, tw, 2.4, txt, size=VALUE_PT, anchor="m", wrap=False,
                         name=f"Value {self.name} | {r.arm_label}")

    def _exact_workbook(self, chart):
        """B.Bars writes its workbook with xlsxwriter (16 significant digits).
        Rewrite every number with Python's shortest exact form. The layout
        is the one B.Bars uses. Column A categories, one value column per
        series, then each series' lower and upper distances."""
        exact, k = {}, len(self.specs)
        col = k + 1
        for si, rows in enumerate(self.specs):
            vc = B._col(si + 1)
            mc, pc = B._col(col), B._col(col + 1)
            for i, r in enumerate(rows):
                exact[f"{vc}{i + 2}"] = float(r.estimate)
                exact[f"{mc}{i + 2}"] = float(r.estimate) - float(r.ci_low)
                exact[f"{pc}{i + 2}"] = float(r.ci_high) - float(r.estimate)
            col += 2
        wbp = chart.part.chart_workbook
        wbp.update_from_xlsx_blob(exact_numbers(wbp.xlsx_part.blob, exact))

    def bar_center(self, i, j=0):
        """Slide y of bar j (series j) in category i. Within a category the
        first series is on top, because the category axis is reversed."""
        k = len(self.specs)
        slot = self.ph / self.n
        bw = slot / (k + self.gap / 100.0)
        return self.b.category_center(i) + (j - (k - 1) / 2.0) * bw

    def label(self, text, y, gap=1.6):
        tw = B.text_width(text) + 0.4
        fig.text(self.px - gap - tw, y - 1.5, tw, 3.0, text, align="r", anchor="m", wrap=False,
                 name=f"Row label {self.name} | {text}")


def arm_bars(name, df, px, py, pw, vlim, major, fmt, title):
    """One bar per arm, top to bottom in row order, one series."""
    rows = [r for _, r in df.iterrows()]
    p = BarPlot(name, px, py, pw, len(rows) * PITCH_F, [r.arm_label for r in rows], vlim, BAR_GAP)
    styles = [bar_style(r) for r in rows]
    p.add(BAR_SERIES, rows, [c for c, _ in styles])
    p.build(major, fmt, title, open_points=[(0, i) for i, (_, op) in enumerate(styles) if op])
    for i, r in enumerate(rows):
        p.label(r.arm_label, p.bar_center(i))
    p.values()
    return p


def pair_bars(name, df, px, py, pw, ph, vlim, major, fmt, title):
    """One category per BRAN setting. BRAN bar on top, its matched ridge
    (same pair_setting) below it as an open gray bar."""
    bran = [r for _, r in df[df.is_bran].sort_values("row_order").iterrows()]
    ridge = []
    for r in bran:
        m = df[~df.is_bran & (df.pair_setting == r.pair_setting)]
        assert len(m) == 1, r.pair_setting
        ridge.append(m.iloc[0])
    p = BarPlot(name, px, py, pw, ph, [r.arm_label for r in bran], vlim, PAIR_GAP)
    p.add(PAIR_SERIES[0], bran, [bar_style(r)[0] for r in bran])
    assert all(bar_style(r) == (B.WHITE, True) for r in ridge)
    p.add(PAIR_SERIES[1], ridge, None, open_=True, color=B.WHITE)
    p.build(major, fmt, title)
    for i, (rb, rr) in enumerate(zip(bran, ridge)):
        p.label(rb.arm_label, p.bar_center(i, 0))
        p.label(rr.arm_label, p.bar_center(i, 1))
    p.values()
    return p


row1_axis = PLOT_TOP[1] + (VAL_YLIM[1] - VAL_YLIM[0]) * PITCH_A
row2_axis = PLOT_TOP[2] + (VAL_YLIM[1] - VAL_YLIM[0]) * PITCH_E

# Panel a
letter(COL_X[1], LETTER_Y[1], "a")
pa = Plot("Panel a chart", 14.0, PLOT_TOP[1], 38.0, row1_axis - PLOT_TOP[1], (0.80, 1.01), VAL_YLIM)
pa.ref("Training median, ratio 1", 1.0, dash=True)
A_OFFSET = {"ridge": 0.27, "bran_without_retina": 0.0, "bran_with_retina": -0.27}
key_items = []
for key in ["ridge", "bran_without_retina", "bran_with_retina"]:
    d = A[A.series_key == key].sort_values("value_order")
    r0 = d.iloc[0]
    ys = [value_y(o) + A_OFFSET[key] for o in d.value_order]
    if r0.is_bran:
        pa.bran(r0.series_label, d.mae_ratio_to_training_median, ys, setting_color(r0))
        key_items.append((r0.series_label, setting_color(r0), "filled", "circle"))
    else:
        pa.open(r0.series_label, d.mae_ratio_to_training_median, ys)
        key_items.append((r0.series_label, CMP, "open", "circle"))
pa.build(0.05, "0.00", "MAE relative to training median")
for _, r in A.drop_duplicates("value_order").iterrows():
    pa.label(r.display_label, value_y(r.value_order))
key_end_a = key_row(COL_X[1] + 3.6, LETTER_Y[1] + KEY_DY, key_items)
assert key_end_a < COL_X[2] - 1.0, key_end_a

# Panel b, BRAN minus ridge for the retina-and-age and panel-hidden patterns
# Same nine value rows and row pitch as panel a, so the two plots read across.
letter(COL_X[2], LETTER_Y[1], "b")
pe = Plot("Panel b chart", 75.0, PLOT_TOP[1], 41.0, row1_axis - PLOT_TOP[1], (-8.0, 5.0), VAL_YLIM)
pe.ref("Zero", 0.0, dash=True)
E_OFFSET = {1: 0.2, 2: -0.2}
key_items = []
for so in [1, 2]:
    d = E[E.series_order == so].sort_values("value_order")
    r0 = d.iloc[0]
    for _, r in d.iterrows():
        pe.interval(f"{r.series_label}, {r.display_label} 95% CI", r.ci_low, r.ci_high,
                    value_y(r.value_order) + E_OFFSET[so], setting_color(r))
    pe.bran(r0.series_label, d.difference_pct_of_training_median_mae,
            [value_y(o) + E_OFFSET[so] for o in d.value_order], setting_color(r0))
    key_items.append((r0.series_label, setting_color(r0), "filled", "circle"))
pe.build(2, '"+"0;"-"0;0', "BRAN minus Ridge MAE (% of median MAE)")
for _, r in E.drop_duplicates("value_order").iterrows():
    pe.label(r.display_label, value_y(r.value_order))
key_end_b = key_row(COL_X[2] + 3.6, LETTER_Y[1] + KEY_DY, key_items)
assert key_end_b < COL_X[3] - 1.0, key_end_b

# Panel c, hemoglobin MAE below 12 g/dL, the four arms only
letter(COL_X[3], LETTER_Y[1], "c")
unit = C.unit_label.iloc[0]
cu = C[C.subplot == "mae"].sort_values("row_order")
arm_forest("Panel c chart MAE", cu, 149.5, PLOT_TOP[1], 28.0, (1.8, 2.8), 0.2, "0.0", f"MAE ({unit})",
           rows_y(len(cu)))

# Panel d, downstream macro AUROC for the training median, ridge and BRAN with the retina
D_DRAWN = ["training_median", "ridge", "bran_with_retina"]
letter(COL_X[1], LETTER_Y[2], "d")
du = D[(D.subplot == "macro_auroc") & D.arm_key.isin(D_DRAWN)].sort_values("row_order")
assert du.arm_key.tolist() == D_DRAWN, du.arm_key.tolist()
arm_bars("Panel d chart macro AUROC", du, 29.0, PLOT_TOP[2], 26.0, (AUROC_BASE, 0.80), 0.1, "0.0", "Macro AUROC")

# Panel e, the other arms of the downstream classifier, with the one paired difference below
letter(COL_X[2], LETTER_Y[2], "e")
gu = G[G.subplot == "macro_auroc"].sort_values("row_order")
gl = G[G.subplot == "paired_difference"].sort_values("row_order")
arm_bars("Panel e chart macro AUROC", gu, 88.0, PLOT_TOP[2], 26.0, (AUROC_BASE, 0.80), 0.1, "0.0", "Macro AUROC")
ys = rows_y(len(gl))
# directly under the bars, below their axis numbers and title
arm_forest("Panel e chart paired difference", gl, 88.0, PLOT_TOP[2] + len(gu) * PITCH_F + 12.0, 26.0, (-0.005, 0.010),
           0.005, '0.000;"-"0.000;0', "Paired AUROC difference", ys, zero=True)

# Panel f, AUROC for hemoglobin below 12 g/dL
letter(COL_X[3], LETTER_Y[2], "f")
fu = F[F.subplot == "auroc"].sort_values("row_order")
fl = F[F.subplot == "paired_difference"].sort_values("row_order")
pair_bars("Panel f chart AUROC", fu, 149.5, PLOT_TOP[2], 28.0, F_BAR_H, (AUROC_BASE, 0.9), 0.1, "0.0", "AUROC")
ys = rows_y(len(fl))
arm_forest("Panel f chart paired difference", fl, 149.5, bottom_aligned(ys, row2_axis), 28.0, (-0.05, 0.05),
           0.05, '0.00;"-"0.00;0', "Paired AUROC difference", ys, zero=True)

# Panel g, calibration of the referral risk maps, across the bottom row
letter(COL_X[1], LETTER_Y[3], "g")
MAP_OFFSET = {1: 0.2, 2: -0.2}
arms = H.drop_duplicates("arm_order").sort_values("arm_order")
arm_y = {}
for i, (_, r) in enumerate(arms.iterrows()):
    arm_y[r.arm_order] = (len(arms) + 0.6) - i - (0.6 if r.arm_block == 2 else 0.0)
h_ylim = span(list(arm_y.values()))
for sub, px, pw, xlim, title in [("calibration_slope", 44.0, 60.0, (0.4, 1.4), "Calibration slope"),
                                 ("observed_over_expected", 114.0, 60.0, (0.6, 1.4), "Observed over expected")]:
    d = H[H.subplot == sub].sort_values(["arm_order", "map_order"])
    p = Plot(f"Panel g chart {title.lower()}", px, PLOT_TOP[3], pw, (h_ylim[1] - h_ylim[0]) * PITCH_H,
             xlim, h_ylim)
    p.ref("Reference at 1", 1.0, dash=True)
    drawn = d[~d.off_scale]
    for _, r in drawn.iterrows():
        y = arm_y[r.arm_order] + MAP_OFFSET[r.map_order]
        p.interval(f"{r.arm_label}, {r.map_label} 95% CI", r.ci_low, r.ci_high, y,
                   setting_color(r) if r.is_bran else CMP)
    for arm in drawn[drawn.is_bran].arm_order.unique():
        da = drawn[drawn.arm_order == arm].sort_values("map_order")
        assert len(da) == 2
        p.bran(da.arm_label.iloc[0], da.estimate, [arm_y[arm] + MAP_OFFSET[m] for m in da.map_order],
               setting_color(da.iloc[0]), markers=da.marker)
    for _, m in H.drop_duplicates("map_order").sort_values("map_order").iterrows():
        op = drawn[(drawn.map_order == m.map_order) & ~drawn.is_bran]
        p.open(f"Ridge and references, {m.map_label}", op.estimate,
               [arm_y[a] + MAP_OFFSET[m.map_order] for a in op.arm_order], marker=m.marker)
    p.build(0.2, "0.0", title)
    if sub == "calibration_slope":
        for _, r in arms.iterrows():
            p.label(r.arm_label, arm_y[r.arm_order])
        for arm in d[d.off_scale].arm_order.unique():
            ow = B.text_width("Off scale") + 0.4
            _, oy = p.to_slide(xlim[0], arm_y[arm])
            fig.text(p.px + 1.0, oy - 1.5, ow, 3.0, "Off scale", color=B.MIDGRAY, anchor="m", wrap=False,
                     name=f"Off scale | {d[d.arm_order == arm].arm_label.iloc[0]}")
maps = H.drop_duplicates("map_order").sort_values("map_order")
key_row(COL_X[1] + 4.2, LETTER_Y[3] + KEY_DY, [(r.map_label, B.INK, "filled", r.marker) for _, r in maps.iterrows()])

fig.save(OUT)
print("wrote", OUT)
