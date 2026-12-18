"""Extended Data Figure 1 as one editable PowerPoint slide.

Panel a. Four foundation models, each given its own modality and age
(Single) and given both modalities (Combined). Macro AUROC as grouped
vertical bars from chance (0.50) in the SpiceMix bar style used across the
BRAN figures. Single is an open bar, Combined is filled with the light tint
of the model's own modality (blue for the retina, red for clinical values).
Every bar has a thin dark outline, the black whiskers are marginal 95%
intervals stored in the embedded workbook and drawn as custom error bars,
the plot is boxed and each value is printed above its whisker. The slate
horizontal line is the BRAN embedding. Panel b. BRAN's paired gain from
adding each modality, a dot plot. Every value drawn or printed comes from the
source data CSVs, so Edit Data in PowerPoint shows the same numbers. Run with
a Python that has python-pptx.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
OUT = bran_paper_config.FIGURE_OUT / "Extended_Data_Figure_1.pptx"

# The modality each model receives on its own. The Combined fill follows it.
MODALITY = {"RETFound-Green": "Retina", "DINOv3": "Retina", "VisionFM": "Retina", "Labrador": "Clinical"}
FILL = {"Retina": B.EYE_FILL, "Clinical": B.BLOOD_FILL}
# Series order, left to right within each model group.
INPUTS = ["Single", "Combined"]


def bar_fill(model, inp):
    """Single is an open (white) bar, Combined the light modality fill."""
    return B.WHITE if inp == "Single" else FILL[MODALITY[model]]


# Layout constants (mm, points and axis limits).
W, H = 180, 90
VLIM = (0.50, 0.75)          # AUROC bars start at chance
CX, CY, CW, CH = 14.0, 3.0, 104.0, 56.0
INNER = (0.12, 0.06, 0.86, 0.90)
GAP = 80                     # gap between model groups, percent of one bar
BAR_PT = 0.5                 # outline of every bar in points
BRAN_PT = 1.0                # BRAN embedding line width in points
LABEL_PT = B.SIZE - 0.5      # printed values above the bars
LABEL_OFFSET = 0.7           # mm between a whisker end and its printed value
CHART_A = "Extended Data Fig. 1a chart"
LEG_X = 137.0                # left edge of the legend column
SW, SH = 3.6, 2.0            # legend swatch size
MARK = 5                     # marker size in points (panel b)


GAIN_ROWS = [("Retina added", "Retina added", B.EYE), ("Clinical added", "Clinical added", B.BLOOD)]
BY, BH = 66.5, 22.0
BINNER = (0.02, 0.03, 0.96, 0.52)
BXLIM, BYLIM = (-0.02, 0.08), (0.4, 2.6)
CHART_B = "Extended Data Fig. 1b chart"


def plot_left_right():
    """Left and right edges of the panel a plot box in slide mm."""
    return CX + INNER[0] * CW, CX + (INNER[0] + INNER[2]) * CW


def panel_b_frame():
    """Panel b chart frame placed so its plot box spans the same width as panel a."""
    left, right = plot_left_right()
    bw = (right - left) / BINNER[2]
    return left - BINNER[0] * bw, bw


def fmt3(v):
    """Three decimals rounded half up, hyphen-minus sign, plus sign on positives."""
    from decimal import Decimal, ROUND_HALF_UP
    q = Decimal(repr(abs(float(v)))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    if q == 0:
        return "0.000"
    return ("+" if v > 0 else "-") + format(q, "f")


def gain_text(r):
    return f"{fmt3(r.mean_paired_auroc_difference)} ({fmt3(r.ci95_low)} to {fmt3(r.ci95_high)})"


def exact_workbook(chart):
    """Write every number in the embedded workbook with all its digits.

    xlsxwriter, which the toolkit uses for the workbook, writes numbers with
    16 significant digits, so a value that needs 17 loses its last digit in
    Edit Data (one interval distance here). The chart caches hold the exact
    values, so each workbook cell that a cache points at is rewritten with the
    shortest text that reads back as the same float."""
    import io
    import re
    import zipfile
    from pptx.oxml.ns import qn
    want = {}
    for nr in chart._chartSpace.iter(qn("c:numRef")):
        ref = nr.find(qn("c:f")).text.split("!")[1].replace("$", "")
        a, b = ref.split(":") if ":" in ref else (ref, ref)
        col = re.sub(r"\d", "", a)
        assert col == re.sub(r"\d", "", b), ref
        pts = {int(p.get("idx")): p.find(qn("c:v")).text for p in nr.find(qn("c:numCache")).findall(qn("c:pt"))}
        for i, r in enumerate(range(int(re.sub(r"\D", "", a)), int(re.sub(r"\D", "", b)) + 1)):
            want[f"{col}{r}"] = repr(float(pts[i]))

    def fix(m):
        cell, old = m.group(1), m.group(2)
        if cell not in want:
            return m.group(0)
        new = want.pop(cell)
        assert abs(float(old) - float(new)) <= 1e-15 * max(1.0, abs(float(new))), (cell, old, new)
        return f'<c r="{cell}"><v>{new}</v></c>'

    zin = zipfile.ZipFile(io.BytesIO(chart.part.chart_workbook.xlsx_part.blob))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                data = re.sub(r'<c r="([A-Z]+\d+)"><v>([^<]*)</v></c>', fix, data.decode()).encode()
            zout.writestr(item, data)
    assert not want, f"cells not found in the workbook {sorted(want)}"
    chart.part.chart_workbook.update_from_xlsx_blob(out.getvalue())


def n_conditions():
    """Condition count for the axis title, read from the panel b table."""
    g = pd.read_csv(SRC / "fig2_b_macro_gain_table.csv", float_precision="round_trip")
    vals = g.n_conditions.unique()
    assert len(vals) == 1, vals
    return int(vals[0])


def axis_title():
    return f"Macro AUROC ({n_conditions()} conditions)"


def value_text(v):
    """Printed AUROC above a bar. Three decimals rounded half up."""
    from decimal import Decimal, ROUND_HALF_UP
    return format(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP), "f")


def panel_b(fig):
    """BRAN's paired gain in macro AUROC from adding each modality, as a dot
    plot with the saturated eye and blood colors. Its plot box spans the same
    width as panel a."""
    g = pd.read_csv(SRC / "fig2_b_macro_gain_table.csv", float_precision="round_trip").set_index("modality_added")
    fig.letter(0, BY - 3.5, "b")
    bx, bw = panel_b_frame()
    sc = B.Scatter(fig, bx, BY, bw, BH, BXLIM, BYLIM, inner=BINNER, name=CHART_B)
    sc.add("Zero", [0, 0], list(BYLIM), color=B.MIDGRAY, marker="none", line=True, dash=True, line_width=0.5, ref=True)
    ys = {name: 2 - i for i, (name, _, _) in enumerate(GAIN_ROWS)}
    for name, _, col in GAIN_ROWS:
        r = g.loc[name]
        sc.interval(f"{name} 95% CI", r.ci95_low, r.ci95_high, ys[name], color=col)
    for name, _, col in GAIN_ROWS:
        r = g.loc[name]
        sc.add(name, [r.mean_paired_auroc_difference], [ys[name]], color=col, edge=col, size=MARK)
    sc.build(xaxis={"major": 0.02, "fmt": '0.00;"-"0.00;0',
                    "title": "BRAN, paired difference in macro AUROC (combined minus one modality)",
                    "cross_at": BYLIM[0]},
             yaxis={"hide_labels": True, "no_ticks": True, "cross_at": BXLIM[0]})
    exact_workbook(sc.chart)
    px, py, pw, ph = sc.plot_box()
    for name, label, _ in GAIN_ROWS:
        _, yy = sc.to_slide(BXLIM[0], ys[name])
        tw = B.text_width(label) + 0.6
        fig.text(px - 1.8 - tw, yy - 1.2, tw, 2.6, label, align="r", wrap=False, name=f"Label {label}")
        txt = gain_text(g.loc[name])
        # The printed gain sits just right of the plot, in line with the
        # BRAN embedding label of panel a.
        fig.text(px + pw + 1.0, yy - 1.2, B.text_width(txt) + 0.6, 2.6, txt, wrap=False, name=f"Value {label}")


def legend_swatch(fig, x, yc, fill, name, w=SW):
    """A small bar swatch with the same thin dark outline as the bars."""
    return fig.rect(x, yc - SH / 2, w, SH, fill=fill, line=B.BAR_EDGE, width=BAR_PT, name=name)


def panel_a(fig):
    d = pd.read_csv(SRC / "ed1_single_vs_combined.csv", float_precision="round_trip")
    ref = pd.read_csv(SRC / "ed1_bran_reference.csv", float_precision="round_trip")
    bran = float(ref.loc[ref.model == "BRAN embedding", "auroc"].iloc[0])
    models = list(dict.fromkeys(d.model))

    def row(m, inp):
        r = d[(d.model == m) & (d.inputs == inp)]
        assert len(r) == 1, (m, inp)
        return r.iloc[0]

    b = B.Bars(fig, CX, CY, CW, CH, models, VLIM, horizontal=False, inner=INNER, name=CHART_A,
               gap_width=GAP, overlap=0)
    for inp in INPUTS:
        rows = [row(m, inp) for m in models]
        fills = [bar_fill(m, inp) for m in models]
        # Single bars are all open, so they take one series fill. Combined
        # bars take one fill per model.
        b.add(inp, [r.auroc for r in rows], [r.ci_low for r in rows], [r.ci_high for r in rows],
              color=fills[0], colors=None if inp == "Single" else fills, err_color=B.INK,
              line_width=BAR_PT, edge=B.BAR_EDGE)
    b.build(vaxis={"major": 0.05, "fmt": "0.00", "title": axis_title()},
            caxis={"hide_labels": True}, boxed=True)
    exact_workbook(b.chart)
    px, py, pw, ph = b.plot_box()

    # Each AUROC printed just above its whisker, three decimals.
    b.value_labels(fmt=value_text, size=LABEL_PT, offset=LABEL_OFFSET)

    # Model names centered under their groups.
    for i, m in enumerate(models):
        xc = b.category_center(i)
        tw = B.text_width(m) + 0.6
        fig.text(xc - tw / 2, py + ph + 1.0, tw, 2.6, m, align="c", wrap=False, name=f"Label {m}")

    # BRAN embedding reference, a slate line shape across the plot width,
    # drawn after the chart so it sits on top of the bars, and labeled just
    # outside the right edge of the box.
    by = b.value_to_slide(bran)
    fig.line(px, by, px + pw, by, color=B.BRAN_BAR, width=BRAN_PT, name="BRAN embedding line")
    lab = "BRAN embedding"
    tw = B.text_width(lab) + 0.6
    fig.text(px + pw + 1.0, by - 1.3, tw, 2.6, lab, wrap=False, name="Label BRAN embedding")

    # Legend. Fill is the model's own modality, open against filled is
    # single against combined.
    lx, ly = LEG_X, py + 1.0
    tx = lx + SW + 1.0
    fig.text(lx, ly, B.text_width("Own modality") + 0.6, 2.6, "Own modality", wrap=False, name="Legend heading modality")
    for i, (mod, txt) in enumerate([("Retina", "Retina"), ("Clinical", "Clinical values")]):
        yy = ly + 4.2 + i * 3.4
        legend_swatch(fig, lx, yy, FILL[mod], f"Legend {txt} swatch")
        fig.text(tx, yy - 1.2, B.text_width(txt) + 0.6, 2.6, txt, wrap=False, name=f"Legend {txt}")
    ly2 = ly + 13.0
    fig.text(lx, ly2, B.text_width("Model inputs") + 0.6, 2.6, "Model inputs", wrap=False, name="Legend heading inputs")
    yy = ly2 + 4.2
    legend_swatch(fig, lx, yy, B.WHITE, "Legend Single swatch")
    txt = "Single (own modality and age)"
    fig.text(tx, yy - 1.2, B.text_width(txt) + 0.6, 2.6, txt, wrap=False, name="Legend Single")
    # Combined bars carry the modality fill, so the key shows both halves.
    yy = ly2 + 4.2 + 3.4
    legend_swatch(fig, lx, yy, FILL["Retina"], "Legend Combined swatch retina", w=SW / 2)
    legend_swatch(fig, lx + SW / 2, yy, FILL["Clinical"], "Legend Combined swatch clinical", w=SW / 2)
    txt = "Combined (both modalities)"
    fig.text(tx, yy - 1.2, B.text_width(txt) + 0.6, 2.6, txt, wrap=False, name="Legend Combined")
    return b, bran


def main():
    fig = B.Figure(W, H)
    panel_a(fig)
    fig.letter(0, 0.5, "a")
    panel_b(fig)
    fig.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
