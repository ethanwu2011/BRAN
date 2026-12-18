"""Check that every value drawn or printed in Figure_3.pptx equals the source CSVs.

Reads each chart series back out of the slide and compares it exactly with
missing_fields_auroc.csv and missing_fields_paired_difference.csv. Also checks
the printed tick labels, that labels sit at the rows and line ends they name,
that only palette colors are used and that nothing leaves the slide.
"""
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.util import Emu

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
sys.path.insert(0, str(HERE.parent))
import bran_pptx as B  # noqa: E402

SRC = bran_paper_config.SOURCE_DATA
PPTX = Path(sys.argv[1]) if len(sys.argv) > 1 else bran_paper_config.FIGURE_OUT / "Figure_3.pptx"

auc = pd.read_csv(SRC / "missing_fields_auroc.csv", float_precision="round_trip")
diff = pd.read_csv(SRC / "missing_fields_paired_difference.csv", float_precision="round_trip")
prs = Presentation(PPTX)
slide = prs.slides[0]
SW, SH = prs.slide_width / 36000, prs.slide_height / 36000
charts = {s.name: s for s in slide.shapes if getattr(s, "has_chart", False) and s.has_chart}
texts = {s.name: s for s in slide.shapes if s.has_text_frame and s.text_frame.text.strip()}

bad = 0


def report(ok, what):
    global bad
    bad += not ok
    print(("ok        " if ok else "MISMATCH  ") + what)


def series(frame):
    out = {}
    for s in frame.chart.plots[0].series:
        el = s._element
        xs = [float(v.text) for v in el.find(".//{*}xVal").iter("{*}v")]
        ys = [float(v.text) for v in el.find(".//{*}yVal").iter("{*}v")]
        out[s.name] = (xs, ys, el)
    return out


def mapper(frame):
    """Data to slide mm, from the chart frame, its manual inner layout and axis limits."""
    cs = frame.chart._chartSpace
    lay = cs.find(".//{*}plotArea/{*}layout/{*}manualLayout")
    lx, ly, lw, lh = (float(lay.find("{*}" + k).get("val")) for k in ("x", "y", "w", "h"))
    axes = cs.findall(".//{*}valAx")
    lims = []
    for ax in axes:
        sc = ax.find("{*}scaling")
        lims.append((float(sc.find("{*}min").get("val")), float(sc.find("{*}max").get("val"))))
    (x0, x1), (y0, y1) = lims[0], lims[1]
    fx, fy, fw, fh = (v / 36000 for v in (frame.left, frame.top, frame.width, frame.height))

    def f(dx, dy):
        return (fx + (lx + (dx - x0) / (x1 - x0) * lw) * fw, fy + (ly + (1 - (dy - y0) / (y1 - y0)) * lh) * fh)
    return f


def center(shape):
    return ((shape.left + shape.width / 2) / 36000, (shape.top + shape.height / 2) / 36000)


# Panel a, lines for five methods and BRAN interval whiskers
METHODS = ["BRAN", "Gradient boosting", "Late fusion", "Median imputation", "MICE"]
sa = series(charts["Panel a chart"])
bran = auc[auc.method == "BRAN"].sort_values("fields_removed_pct")
expected_a = set(METHODS) | {f"BRAN 95% CI {int(p)}%" for p in bran.fields_removed_pct}
report(set(sa) == expected_a, f"panel a series names {sorted(sa)}")
for m in METHODS:
    d = auc[auc.method == m].sort_values("fields_removed_pct")
    xs, ys, _ = sa[m]
    report(xs == d.fields_removed_pct.astype(float).tolist() and ys == d.macro_auroc.tolist(),
           f"panel a {m} points ({len(xs)})")
for _, r in bran.iterrows():
    xs, ys, _ = sa[f"BRAN 95% CI {int(r.fields_removed_pct)}%"]
    report(xs == [r.fields_removed_pct] * 2 and ys == [r.ci95_low, r.ci95_high],
           f"panel a BRAN 95% CI at {int(r.fields_removed_pct)}%")

# Panel b, macro AUROC averaged over the five patterns, as bars with 95% intervals
from decimal import Decimal, ROUND_HALF_UP
from lxml import etree
fp = pd.read_csv(SRC / "missing_fields_five_pattern_auroc.csv", float_precision="round_trip").set_index("method")
gb = charts["Panel b chart"].chart
B_ORDER = ["BRAN", "Gradient boosting", "MICE", "Median imputation", "Late fusion"]
cats = list(gb.plots[0].categories)
vals = list(gb.plots[0].series[0].values)
report(cats == B_ORDER, f"panel b categories {cats}")
report(vals == [float(fp.loc[m, "macro_auroc_mean_five_patterns"]) for m in B_ORDER], "panel b bar values equal the CSV")
xml = etree.tostring(gb._chartSpace).decode()
for m in B_ORDER:
    up = float(fp.loc[m, "ci95_high"]) - float(fp.loc[m, "macro_auroc_mean_five_patterns"])
    report(repr(up) in xml or str(up) in xml, f"panel b {m} upper error bar from the CSV interval")
diffs = diff.set_index("comparator")
for m in B_ORDER[1:]:
    gap = float(fp.loc["BRAN", "macro_auroc_mean_five_patterns"]) - float(fp.loc[m, "macro_auroc_mean_five_patterns"])
    report(abs(gap - float(diffs.loc[m, "estimate"])) < 1e-12, f"panel b BRAN minus {m} equals the paired estimate")
for m in B_ORDER:
    lab = texts.get(f"Value b | {m}")
    want = f'{Decimal(repr(float(fp.loc[m, "macro_auroc_mean_five_patterns"]))).quantize(Decimal("0.001"), ROUND_HALF_UP):.3f}'
    report(lab is not None and lab.text_frame.text == want, f"panel b value label {m} {want}")

# Printed text
num_like = {n: s.text_frame.text for n, s in texts.items()
            if any(ch.isdigit() for ch in s.text_frame.text) and not n.startswith("Panel a x title")}
ticks = {f"{int(p)}" for p in auc.fields_removed_pct.unique()}
tick_boxes = {n: t for n, t in num_like.items() if n.startswith("Panel a x tick label")}
report({t for t in tick_boxes.values()} == ticks and len(tick_boxes) == len(ticks),
       f"panel a x tick labels {sorted(tick_boxes.values(), key=float)} match CSV percentages")
others = {n: t for n, t in num_like.items() if n not in tick_boxes and not n.startswith("Value b | ")}
report(not others, f"no other numbers printed in text boxes {others}")

fa = mapper(charts["Panel a chart"])
end = auc.fields_removed_pct.max()
last = auc[auc.fields_removed_pct == end].set_index("method").macro_auroc
for m in METHODS:
    report(texts.get(f"Label {m}") is not None and texts[f"Label {m}"].text_frame.text == m, f"panel a label {m}")
order_data = sorted(METHODS, key=lambda m: -last[m])
order_lab = sorted(METHODS, key=lambda m: center(texts[f"Label {m}"])[1])
report(order_data == order_lab, f"panel a labels top to bottom follow the 75% values {order_lab}")
for m in METHODS:
    cx, cy = center(texts[f"Label {m}"])
    _, ty = fa(end, last[m])
    lab = texts[f"Label {m}"]
    report(abs(cy - ty) < 1.0 and lab.left / 36000 > fa(end, 0.7)[0], f"panel a label {m} beside its line end "
           f"(offset {cy - ty:+.2f} mm)")
for p in auc.fields_removed_pct.unique():
    cx, _ = center(texts[f"Panel a x tick label {int(p)}"])
    report(abs(cx - fa(p, 0.7)[0]) < 0.05, f"panel a tick label {int(p)} under its value")

for i, c in enumerate(B_ORDER):
    lab = texts.get(f"Row {c}")
    report(lab is not None and lab.text_frame.text == c, f"panel b row label {c}")
labs_y = [center(texts[f"Row {c}"])[1] for c in B_ORDER]
report(labs_y == sorted(labs_y) and len(set(round(b - a, 3) for a, b in zip(labs_y, labs_y[1:]))) == 1,
       "panel b rows evenly spaced, BRAN on top")

# Colors
PALETTE = {B.EYE, B.BLOOD, B.SHARED, B.GRAY, B.MIDGRAY, B.INK, B.WHITE, B.GRAY_FILL, B.BAR_EDGE, B.BRAN_BAR}
used = set()
for f in (PPTX,):
    import zipfile
    import re
    with zipfile.ZipFile(f) as z:
        for n in z.namelist():
            if n.startswith(("ppt/slides/", "ppt/charts/chart")) and n.endswith(".xml"):
                used |= set(re.findall(r'srgbClr val="([0-9A-Fa-f]{6})"', z.read(n).decode()))
report({u.upper() for u in used} <= PALETTE, f"only palette colors used {sorted(used)}")


def color_of(el, tag):
    v = el.find(f".//{{*}}{tag}//{{*}}srgbClr")
    return v.get("val") if v is not None else None


_, _, el = sa["BRAN"]
report(color_of(el.find("{*}marker"), "spPr") == B.SHARED, "BRAN markers near-black")
for m in METHODS[1:]:
    _, _, el = sa[m]
    want = B.MIDGRAY if m == "Gradient boosting" else B.GRAY
    report(color_of(el.find("{*}marker"), "spPr") == want, f"{m} markers gray ({want})")
shapes = {m: sa[m][2].find("{*}marker/{*}symbol").get("val") for m in METHODS[1:]}
report(len(set(shapes.values())) == 4, f"comparators have four marker shapes {shapes}")

# Geometry
for s in slide.shapes:
    x0, y0 = s.left / 36000, s.top / 36000
    x1, y1 = x0 + s.width / 36000, y0 + s.height / 36000
    if x0 < -0.01 or y0 < -0.01 or x1 > SW + 0.01 or y1 > SH + 0.01:
        report(False, f"{s.name} leaves the slide ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f})")
for n, s in texts.items():
    if n.startswith("Panel ") and len(n) == 7:
        continue
    run = s.text_frame.paragraphs[0].runs[0]
    need = B.text_width(s.text_frame.text, run.font.size.pt, bool(run.font.bold))
    if s.text_frame.word_wrap is not False or need > s.width / 36000:
        report(False, f"text box {n} can wrap or is narrower than its text")
print("FAILURES", bad)
sys.exit(1 if bad else 0)
