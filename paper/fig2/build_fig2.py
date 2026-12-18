"""Figure 2 as one editable PowerPoint slide.

Panel a is plain shapes. Its source names and the count of clinical-only
sources come from fig1a_training_sources.csv and its condition counts from
fig2_c_family_mean.csv. Panels b and c are native PowerPoint charts whose
values come from the source data CSVs, so Edit Data in PowerPoint shows the
same numbers. Run with a Python that has python-pptx.
"""
import math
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
OUT = bran_paper_config.FIGURE_OUT / "Figure_2.pptx"

FAM_ORDER = ["Eye", "Cardiometabolic and vascular", "Other"]
FAM_COLOR = {"Eye": B.EYE, "Cardiometabolic and vascular": B.BLOOD, "Other": B.GRAY}
FAM_TEXT = {"Eye": B.EYE, "Cardiometabolic and vascular": B.BLOOD, "Other": B.MIDGRAY}
FAM_EDGE = {"Eye": B.EYE, "Cardiometabolic and vascular": B.BLOOD, "Other": "8C8C8C"}

fig = B.Figure(180, 114)

# Panel a
fig.letter(0, 0.5, "a")
src_y = {"retinal": 7.0, "paired": 16.0, "clinical": 25.0}
# Training sources of each route, read from the Fig. 1a Source Data table, which
# has one row per printed count and so lists BRSET twice.
train = pd.read_csv(SRC / "fig1a_training_sources.csv")
route = {kind: list(dict.fromkeys(train.source[train.kind == kind])) for kind in train.kind.unique()}
assert len(route["Retina only"]) == 1 and len(route["Retina and clinical, paired"]) == 1
sources = [
    ("retinal", "Retinal only", route["Retina only"][0], B.EYE),
    ("paired", "Paired", route["Retina and clinical, paired"][0], B.SHARED),
    ("clinical", "Clinical only", f"{len(route['Clinical only'])} sources", B.BLOOD),
]
for key, title, sub, col in sources:
    y = src_y[key]
    fig.icon("database", 2.5, y - 2.4, 4.8, color=col, label=f"Source {title}")
    fig.text(8.5, y - 2.6, 18, 6, "", runs=[[(title, {"bold": True, "color": col})], [(sub, {})]])

x0, xs, xi = 26.5, 31.0, 37.0
fig.line(x0, src_y["retinal"], xi - 0.5, src_y["retinal"], color=B.EYE, name="Route retinal")
fig.line(x0, src_y["clinical"], xi - 0.5, src_y["clinical"], color=B.BLOOD, name="Route clinical")
fig.line(x0, src_y["paired"], xs, src_y["paired"], color=B.SHARED, name="Route paired")
fig.line(xs, src_y["paired"], xs, src_y["retinal"], color=B.EYE, name="Route paired to retinal")
fig.line(xs, src_y["paired"], xs, src_y["clinical"], color=B.BLOOD, name="Route paired to clinical")
fig.oval(xs, src_y["paired"], 1.1, fill=B.SHARED, name="Route split")
# BioRender library artwork (template "Icon Pack - Anatomy, Physiology and
# Medicine" by the BioRender Team), exported by the author and cut out by
# icons/biorender/crop_anatomy.py. Placed unchanged, scaled to height.
BR = bran_paper_config.BIORENDER_ANATOMY  # repo patch, see paper/sync_patch.py
BIORENDER = bran_paper_config.biorender_icons()  # repo patch, see paper/sync_patch.py


def br_icon(name, x, y, h, label):
    pic = fig.shapes.add_picture(str(BR / f"{name}.png"), B.mm(x), B.mm(y), height=B.mm(h))
    pic.name = f"BioRender {label}"
    return pic


# With licensed cut-outs, the BioRender eye replaces the Font Awesome photograph icon for retinal photographs.
if BIORENDER:  # repo patch, see paper/sync_patch.py
    photo = br_icon("eye", xi, src_y["retinal"] - 2.2, 4.4, "Retinal photographs")  # repo patch, see paper/sync_patch.py
    vial = br_icon("blood_tube", xi + 1.6, src_y["clinical"] - 2.6, 5.2, "Clinical values")  # repo patch, see paper/sync_patch.py
else:  # repo patch, see paper/sync_patch.py
    photo = fig.icon("image", xi, src_y["retinal"] - 2.2, 4.4, color=B.EYE, label="Retinal photographs")  # repo patch, see paper/sync_patch.py
    vial = fig.icon("vial", xi + 0.6, src_y["clinical"] - 2.2, 4.4, color=B.BLOOD, label="Clinical values")  # repo patch, see paper/sync_patch.py

# BRAN state: 192 cells, 64 retinal-associated, 64 shared, 64 clinical-associated.
widths = [4, 6, 6, 6, 6, 4, 2, 2] + [12] * 13
assert sum(widths) == 192
cell, pitch = 1.0, 1.2
px0, py0 = 53.5, 1.2
cells, k = [], 0
for r, wdt in enumerate(widths):
    c0 = (12 - wdt) / 2
    for c in range(wdt):
        col = B.EYE if k < 64 else (B.SHARED if k < 128 else B.BLOOD)
        cells.append(fig.rect(px0 + (c0 + c) * pitch, py0 + r * pitch, cell, cell, fill=col, line=None))
        k += 1
fig.group(cells, "BRAN state, 192 coordinates")
anchor = fig.rect(px0 - 0.2, py0, 12 * pitch, len(widths) * pitch, fill=None, line=None, name="BRAN anchor")
fig.text(px0 - 2, py0 + len(widths) * pitch + 0.3, 12 * pitch + 4, 3, "BRAN", bold=True, align="c",
         size=B.TITLE)
jy = py0 + len(widths) * pitch / 2
junction = fig.rect(48.4, jy - 0.3, 0.6, 0.6, fill=B.SHARED, line=None, name="Junction")
fig.connect(photo, 3, junction, 0, color=B.EYE, arrow=False, name="Retinal into BRAN")
fig.connect(vial, 3, junction, 2, color=B.BLOOD, arrow=False, name="Clinical into BRAN")
fig.connect(junction, 3, anchor, 1, color=B.SHARED, arrow=True, kind="straight", name="Into BRAN")

if BIORENDER:  # repo patch, see paper/sync_patch.py
    fam_icons = {"Eye": ["eye"], "Cardiometabolic and vascular": ["heart", "kidney"], "Other": ["lungs", "brain_lateral"]}  # repo patch, see paper/sync_patch.py
else:  # repo patch, see paper/sync_patch.py
    fam_icons = {"Eye": ["eye"], "Cardiometabolic and vascular": ["heart-pulse"], "Other": ["lungs", "brain"]}  # repo patch, see paper/sync_patch.py
fam_n = pd.read_csv(SRC / "fig2_c_family_mean.csv", float_precision="round_trip").drop_duplicates("family").set_index("family")["n_conditions"]
for fam, yc in zip(FAM_ORDER, [7.0, 16.0, 25.0]):
    box = fig.rect(86, yc - 3.6, 92, 7.2, fill=None, line=FAM_COLOR[fam] if fam != "Other" else B.MIDGRAY,
                   width=B.LINE_PT, name=f"Family {fam}")
    if BIORENDER:  # repo patch, see paper/sync_patch.py
        xx = 88.5  # repo patch, see paper/sync_patch.py
        for ic in fam_icons[fam]:  # repo patch, see paper/sync_patch.py
            pic = br_icon(ic, xx, yc - 2.6, 5.2, f"{fam} {ic}")  # repo patch, see paper/sync_patch.py
            xx += pic.width / 36000 + 1.0  # repo patch, see paper/sync_patch.py
    else:  # repo patch, see paper/sync_patch.py
        for i, ic in enumerate(fam_icons[fam]):  # repo patch, see paper/sync_patch.py
            fig.icon(ic, 88.5 + i * 5.5, yc - 2.2, 4.4, color=FAM_TEXT[fam])  # repo patch, see paper/sync_patch.py
    fig.text(101, yc - 1.6, 50, 3.4, fam, bold=True, color=FAM_TEXT[fam], size=B.TITLE)
    # The family boxes carry no condition count.
    fig.connect(anchor, 3, box, 1, color=B.SHARED, arrow=True, name=f"BRAN to {fam}")

# Panel b
# A plain scatter. One point size, colored by family, the line of equal AUROC,
# labels set beside their points and the key inside the plot. Points have one
# size because panel c shows the gain from adding the retina.
b = pd.read_csv(SRC / "fig2_b_condition_auroc.csv", float_precision="round_trip")
fig.letter(0, 34, "b")

lo, hi = 0.5, 0.92
cw, ch = 76.0, 75.0
lx, lw = 0.115, 0.85
lh = lw * cw / ch
sc = B.Scatter(fig, 1.0, 36.5, cw, ch, (lo, hi), (lo, hi), inner=(lx, 0.02, lw, lh), name="Panel b chart")
sc.add("Equal AUROC", [lo, hi], [lo, hi], color=B.MIDGRAY, marker="none", line=True, dash=True, line_width=0.5,
       ref=True)
for fam in FAM_ORDER:
    d = b[b.family == fam]
    sc.add(fam, d.clinical_only_auroc, d.retinal_only_auroc, color=FAM_COLOR[fam], edge=FAM_COLOR[fam], size=4)
sc.build(xaxis={"major": 0.1, "fmt": "0.0", "title": "Clinical-only AUROC"},
         yaxis={"major": 0.1, "fmt": "0.0", "title": "Retinal-only AUROC"})

# Labels beside their points. (side, dx mm, dy mm). A leader is drawn only
# where the label has to sit away from a crowded point.
R = 4 * 0.3528 / 2
LABELS = {
    "Cataracts": ("left", -R - 0.8, 0.0, None),
    "Glaucoma": ("right", R + 0.8, 0.0, None),
    "Hearing impairment": ("aboveleft", 0.5, -R - 0.4, None),
    "Macular degeneration": ("above", 0.0, -R - 0.6, None),
    "Heart attack": ("right", R + 0.8, 0.0, None),
    "Type 2 diabetes": ("leader", None, None, (0.835, 0.712)),
}
for _, r in b[b.condition.isin(LABELS)].iterrows():
    side, dx, dy, end = LABELS[r.condition]
    txt = "Macular\ndegeneration" if side == "above" else r.condition
    tw, th = B.text_width(txt) + 0.6, 2.4 * (txt.count("\n") + 1)
    px, py = sc.to_slide(r.clinical_only_auroc, r.retinal_only_auroc)
    if side == "left":
        fig.text(px + dx - tw, py + dy - th / 2, tw, th, txt, align="r", wrap=False, name=f"Label {r.condition}")
    elif side == "right":
        fig.text(px + dx, py + dy - th / 2, tw, th, txt, align="l", wrap=False, name=f"Label {r.condition}")
    elif side == "aboveleft":
        fig.text(px + dx - tw, py + dy - th, tw, th, txt, align="r", wrap=False, name=f"Label {r.condition}")
    elif side == "above":
        fig.text(px - tw / 2, py + dy - th, tw, th, txt, align="c", wrap=False, name=f"Label {r.condition}")
    else:
        qx, qy = sc.to_slide(*end)
        dist = math.hypot(qx - px, qy - py)
        sx, sy = px + (qx - px) * (R + 0.3) / dist, py + (qy - py) * (R + 0.3) / dist
        fig.line(sx, sy, qx, qy, color=B.INK, width=0.4, name=f"Leader {r.condition}")
        if r.condition == "Digestive problems":
            fig.text(qx - 0.3, qy - 2 * th - 0.1, B.text_width("Digestive") + 0.6, 2 * th, "Digestive\nproblems",
                     wrap=False, name=f"Label {r.condition}")
        else:
            fig.text(qx - tw / 2, qy - th - 0.1, tw, th, txt, align="c", wrap=False, name=f"Label {r.condition}")

# Key inside the plot, upper left, where there are no points.
kx, _ = sc.to_slide(0.512, 0)
for i, fam in enumerate(FAM_ORDER):
    _, ky = sc.to_slide(0, 0.905 - i * 0.019)
    fig.oval(kx + 0.7, ky, 1.4, fill=FAM_COLOR[fam], line=None)
    fig.text(kx + 2.0, ky - 1.2, B.text_width(fam) + 0.6, 2.4, fam, wrap=False, name=f"Key {fam}")

# Panel c
cdiff = pd.read_csv(SRC / "fig2_c_condition_difference.csv", float_precision="round_trip")
cmean = pd.read_csv(SRC / "fig2_c_family_mean.csv", float_precision="round_trip")
fig.letter(80, 34, "c")
BASE = {"Eye": 3, "Cardiometabolic and vascular": 2, "Other": 1}
XMIN, XMAX = -0.05, 0.25
for j, mod in enumerate(["Retina added", "Clinical added"]):
    top = 35.0 + j * 40.0
    fig.text(85, top - 0.2, 60, 3.4, mod, bold=True, size=B.TITLE)
    sc2 = B.Scatter(fig, 104.0, top + 4, 75.0, 33.0, (XMIN, XMAX), (0.45, 3.55),
                    inner=(0.02, 0.02, 0.95, 0.66), name=f"Panel c chart {mod}")
    sc2.add("Zero", [0, 0], [0.45, 3.55], color=B.MIDGRAY, marker="none", line=True, dash=True, line_width=0.5,
            ref=True)
    for fam in FAM_ORDER:
        d = cdiff[(cdiff.modality_added == mod) & (cdiff.family == fam)].sort_values("rank_in_family")
        n = len(d)
        ys = [BASE[fam] + 0.32 - (rk - 1) * 0.64 / (n - 1) for rk in d.rank_in_family]
        sc2.add(f"{fam} conditions", d.auroc_difference, ys, color=FAM_COLOR[fam], edge=FAM_EDGE[fam], size=3)
    m = cmean[cmean.modality_added == mod].set_index("family").loc[FAM_ORDER]
    sc2.add("Family mean", m.mean_auroc_difference, [BASE[f] for f in FAM_ORDER], color=B.SHARED, size=5)
    for fam in FAM_ORDER:
        sc2.interval(f"{fam} 95% CI", m.loc[fam, "ci95_low"], m.loc[fam, "ci95_high"], BASE[fam])
    sc2.build(xaxis={"major": 0.05, "fmt": '0.00;"-"0.00;0', "title": "Paired AUROC difference",
                     "cross_at": 0.45},
              yaxis={"hide_labels": True, "no_ticks": True, "cross_at": XMIN})
    for fam in FAM_ORDER:
        _, yy = sc2.to_slide(0, BASE[fam])
        lab = "Cardiometabolic and\nvascular" if fam.startswith("Cardio") else fam
        fig.text(80.5, yy - (2.2 if "\n" in lab else 1.2), 23, 4.6, lab, align="r")
    if j == 0:
        # Key on the right between the cardiometabolic and other rows, where no point falls.
        lgx, lgy = 151.0, top + 15.5
        fig.oval(lgx + 1.6, lgy + 1.2, 1.1, fill=B.MIDGRAY)
        fig.text(lgx + 3.6, lgy, 22, 2.6, "Condition")
        fig.line(lgx + 0.2, lgy + 4.4, lgx + 3.0, lgy + 4.4, color=B.SHARED, width=B.LINE_PT)
        fig.oval(lgx + 1.6, lgy + 4.4, 1.8, fill=B.SHARED)
        fig.text(lgx + 3.6, lgy + 3.2, 24, 2.6, "Family mean, 95% CI")

fig.save(OUT)
print("wrote", OUT)
