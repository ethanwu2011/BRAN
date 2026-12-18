"""Figure 3 (detection as clinical fields are removed) as one editable slide.

Panel a is a native PowerPoint XY chart and panel b a native bar chart, both
with values from the source data CSVs, so Edit Data in PowerPoint shows the
same numbers. BRAN is near-black. The four comparators are gray and are told
apart by marker shape, with gradient boosting (the primary contrast) in the
darker gray. Run with a Python that has python-pptx.
"""
import sys
from pathlib import Path

from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
OUT = bran_paper_config.FIGURE_OUT / "Figure_3.pptx"

auc = pd.read_csv(SRC / "missing_fields_auroc.csv", float_precision="round_trip")
diff = pd.read_csv(SRC / "missing_fields_paired_difference.csv", float_precision="round_trip")

# Marker plan. Shape tells the comparators apart. Gradient boosting, the
# primary contrast, is the darker gray. Every marker is filled in its line
# color, because LibreOffice ignores marker outlines and an open marker
# would preview differently from PowerPoint.
STYLE = {
    "BRAN": dict(marker="circle", size=5, color=B.SHARED, lw=1.25),
    "Gradient boosting": dict(marker="triangle", size=5, color=B.MIDGRAY, lw=0.75),
    "Late fusion": dict(marker="square", size=4, color=B.GRAY, lw=0.75),
    "Median imputation": dict(marker="diamond", size=5, color=B.GRAY, lw=0.75),
    "MICE": dict(marker="circle", size=4, color=B.GRAY, lw=0.75),
}
COMPARATORS = ["Gradient boosting", "Late fusion", "Median imputation", "MICE"]

FIG_W, FIG_H = 180, 60
fig = B.Figure(FIG_W, FIG_H)


def letter(x, y, ch):
    """Panel letter. The toolkit's letter box is 90 mm wide, which would run
    past the right edge of the slide for panel b, so it is narrowed here."""
    tb = fig.letter(x, y, ch)
    tb.width = B.mm(B.text_width(ch, B.LETTER, True) + 1.0)
    return tb


def inner_for(frame, box):
    """Inner plot-area fractions that put the plot box at `box` (mm) inside `frame`."""
    cx, cy, cw, ch = frame
    px, py, pw, ph = box
    return ((px - cx) / cw, (py - cy) / ch, pw / cw, ph / ch)


def spread(targets, gap):
    """Move label centers apart until neighbors are at least `gap` mm apart,
    keeping each label as close to its line end as possible."""
    names = sorted(targets, key=targets.get)
    pos = {n: targets[n] for n in names}
    for _ in range(200):
        moved = False
        for a, b in zip(names, names[1:]):
            d = pos[b] - pos[a]
            if d < gap - 1e-6:
                push = (gap - d) / 2
                pos[a] -= push
                pos[b] += push
                moved = True
        if not moved:
            break
    return pos


# Panel a
letter(0, 0.5, "a")
XA = (-5, 80)          # layout limits, so the 0% and 75% points sit inside the axes
YA = (0.62, 0.72)
frame_a = (0.5, 2.5, 76.0, 55.0)
box_a = (13.0, 4.5, 61.0, 43.0)
sa = B.Scatter(fig, *frame_a, XA, YA, inner=inner_for(frame_a, box_a), name="Panel a chart")
# Comparators first, then BRAN, so BRAN draws on top of the gray lines.
for m in COMPARATORS + ["BRAN"]:
    d = auc[auc.method == m].sort_values("fields_removed_pct")
    st = STYLE[m]
    sa.add(m, d.fields_removed_pct, d.macro_auroc, color=st["color"], edge=st["color"], size=st["size"],
           marker=st["marker"], filled=True, line=True, line_width=st["lw"])
bran = auc[auc.method == "BRAN"].sort_values("fields_removed_pct")
for _, r in bran.iterrows():
    sa.interval(f"BRAN 95% CI {int(r.fields_removed_pct)}%", r.ci95_low, r.ci95_high, r.fields_removed_pct,
                color=B.SHARED, width=0.5, vertical=True)
sa.build(xaxis={"hide_labels": True, "no_ticks": True, "cross_at": YA[0]},
         yaxis={"major": 0.02, "fmt": "0.00", "title": "Macro AUROC", "cross_at": XA[0]})

# x ticks and tick labels as slide objects, because chart ticks start at the
# axis minimum and the axis has to start before 0% to keep the points clear.
_, ybase = sa.to_slide(0, YA[0])
for pct in sorted(auc.fields_removed_pct.unique()):
    tx, _ = sa.to_slide(pct, YA[0])
    fig.line(tx, ybase, tx, ybase + 1.4, width=B.AXIS_PT, name=f"Panel a x tick {int(pct)}")
    lab = f"{int(pct)}"
    w = B.text_width(lab) + 0.6
    fig.text(tx - w / 2, ybase + 2.2, w, 2.4, lab, align="c", wrap=False, name=f"Panel a x tick label {lab}")
px, py, pw, ph = sa.plot_box()
xt = "Clinical fields removed (%)"
w = B.text_width(xt) + 0.6
fig.text(px + pw / 2 - w / 2, ybase + 6.3, w, 2.4, xt, align="c", wrap=False, name="Panel a x title")

# Direct labels at the right end of each line.
last = auc[auc.fields_removed_pct == auc.fields_removed_pct.max()].set_index("method")
x_end = auc.fields_removed_pct.max()
targets = {m: sa.to_slide(x_end, last.loc[m, "macro_auroc"])[1] for m in COMPARATORS + ["BRAN"]}
pos = spread(targets, 2.45)
lx = sa.to_slide(x_end, YA[0])[0] + 2.2
for m in COMPARATORS + ["BRAN"]:
    bold = m == "BRAN"
    col = B.INK if bold else B.MIDGRAY
    w = B.text_width(m, bold=bold) + 0.6
    fig.text(lx, pos[m] - 1.2, w, 2.4, m, bold=bold, color=col, wrap=False, name=f"Label {m}")

# Panel b
# Macro AUROC of each method averaged over the five missingness patterns (25%, 50% and 75% field removal, retina
# removed, all clinical measurements removed), with its 95% interval, as horizontal bars in the style of the other bar
# charts. BRAN is slate and the comparators gray. The paired differences are in Extended Data Fig. 2 and the Results.
letter(96, 0.5, "b")
fp = pd.read_csv(SRC / "missing_fields_five_pattern_auroc.csv", float_precision="round_trip").set_index("method")
B_ORDER = ["BRAN", "Gradient boosting", "MICE", "Median imputation", "Late fusion"]
assert sorted(B_ORDER) == sorted(fp.index)
XB = (0.50, 0.75)
frame_b = (113.0, 2.5, 66.0, 55.0)
box_b = (125.0, 4.5, 50.0, 43.0)
bb = B.Bars(fig, *frame_b, B_ORDER, XB, horizontal=True, inner=inner_for(frame_b, box_b), name="Panel b chart",
            gap_width=70)
bb.add("Macro AUROC, mean of five patterns", [float(fp.loc[m, "macro_auroc_mean_five_patterns"]) for m in B_ORDER],
       [float(fp.loc[m, "ci95_low"]) for m in B_ORDER], [float(fp.loc[m, "ci95_high"]) for m in B_ORDER],
       colors=[B.BRAN_BAR if m == "BRAN" else B.GRAY_FILL for m in B_ORDER])
bb.build(vaxis={"major": 0.05, "fmt": "0.00", "title": "Macro AUROC, mean of five patterns"},
         caxis={"hide_labels": True})
for i, m in enumerate(B_ORDER):
    ctr = bb.bar_center(i, 0)
    bold = m == "BRAN"
    w = B.text_width(m, bold=bold) + 0.6
    fig.text(box_b[0] - 1.5 - w, ctr - 1.2, w, 2.4, m, align="r", bold=bold, wrap=False, name=f"Row {m}")
    v, hi = float(fp.loc[m, "macro_auroc_mean_five_patterns"]), float(fp.loc[m, "ci95_high"])
    txt = f'{Decimal(repr(v)).quantize(Decimal("0.001"), ROUND_HALF_UP):.3f}'
    tw = B.text_width(txt, B.SIZE - 0.5, bold) + 0.6
    fig.text(bb.value_to_slide(hi) + 0.7, ctr - 1.1, tw, 2.2, txt, size=B.SIZE - 0.5, bold=bold, anchor="m",
             wrap=False, name=f"Value b | {m}")

fig.save(OUT)
print("wrote", OUT)
