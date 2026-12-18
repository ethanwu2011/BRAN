"""Check Figure_6.pptx against the source CSVs.

Reads every chart series back out of the file and compares it with the CSV
values exactly. Checks that the network nodes sit at the fig5a_layout
positions at 1 mm per layout unit, that node shape and fill match the
community, that every edge in fig5a_edges.csv is drawn once and glued to its
two nodes, that the highlighted pair is drawn, that no node label overlaps
another label or another node, and that every text box holding a digit is a
string taken from the CSVs.
"""
import re
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.oxml.ns import qn

HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
SRC = bran_paper_config.SOURCE_DATA
PPTX = bran_paper_config.FIGURE_OUT / "Figure_6.pptx"

EYE, BLOOD, SHARED, GRAY, MIDGRAY, WHITE = "0072B2", "E41A1C", "222222", "B0B0B0", "7F7F7F", "FFFFFF"
ROUTE = {"clinical": BLOOD, "retinal": EYE, "both": SHARED}
TITLES = {"clinical": "Clinical only", "retinal": "Retinal only", "both": "Combined"}
# Display text of two node labels. Each key must occur in fig5a_layout.csv.
LABEL_TEXT = {"Elevated|HbA1c": "Elevated|A1C", "Other neuro|conditions": "Other|neurological|conditions"}
FILLS = [WHITE, GRAY, MIDGRAY]

bad = 0


def report(ok, what):
    global bad
    bad += not ok
    print(("ok        " if ok else "MISMATCH  ") + what)


def emu_mm(v):
    return v / 36000.0


prs = Presentation(PPTX)
slide = prs.slides[0]
SW, SH = emu_mm(prs.slide_width), emu_mm(prs.slide_height)


def walk(shapes):
    for s in shapes:
        if s.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from walk(s.shapes)
        else:
            yield s


allshapes = list(walk(slide.shapes))
byname = {}
for s in allshapes:
    byname.setdefault(s.name, []).append(s)


def one(name):
    lst = byname.get(name, [])
    if len(lst) != 1:
        report(False, f"expected one shape named {name!r}, found {len(lst)}")
        return None
    return lst[0]


def box(s):
    """Visible extent in mm. A box turned by 90 or 270 degrees swaps its sides."""
    x, y, w, h = emu_mm(s.left), emu_mm(s.top), emu_mm(s.width), emu_mm(s.height)
    if round(getattr(s, "rotation", 0.0)) % 180 == 90:
        cx, cy = x + w / 2, y + h / 2
        x, y, w, h = cx - h / 2, cy - w / 2, h, w
    return (x, y, w, h)


def overlap(a, b):
    return not (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1])


# Charts
charts = {s.name: s.chart for s in allshapes if getattr(s, "has_chart", False) and s.has_chart}


def series(chart):
    out = {}
    for s in chart.plots[0].series:
        el = s._element
        xs = [float(v.text) for v in el.find(".//{*}xVal").iter("{*}v")]
        ys = [float(v.text) for v in el.find(".//{*}yVal").iter("{*}v")]
        out[s.name] = (xs, ys)
    return out


def in_axis(chart, name, ser):
    ya = chart.value_axis
    lo, hi = ya.minimum_scale, ya.maximum_scale
    xa = chart.category_axis
    xlo, xhi = xa.minimum_scale, xa.maximum_scale
    ok = all(lo <= y <= hi for xs, ys in ser.values() for y in ys) and \
        all(xlo <= x <= xhi for xs, ys in ser.values() for x in xs)
    report(ok, f"{name}: every point inside the axis limits")


grp = pd.read_csv(SRC / "fig5b_groups.csv", float_precision="round_trip")
sg = series(charts["Panel b groups chart"])
for r in grp.itertuples():
    report(sg.get(r.group) == ([r.mean_bmi], [r.mean_cgm_glucose]), f"b groups {r.group} BMI and CGM glucose")
in_axis(charts["Panel b groups chart"], "b groups", sg)

rec = pd.read_csv(SRC / "fig5b_recovery.csv", float_precision="round_trip")
sr = series(charts["Panel b recovery chart"])
inputs = list(dict.fromkeys(rec.inputs))
for lev in dict.fromkeys(rec.retina):
    d = rec[rec.retina == lev].set_index("inputs").loc[inputs]
    xs, ys = sr[lev]
    report(ys == d.log_loss.tolist(), f"b recovery {lev} log loss")
    for x, (inp, row) in zip(xs, d.iterrows()):
        ix, iy = sr[f"{inp} | {lev} interval"]
        report(iy == [row.ci_low, row.ci_high] and ix == [x, x], f"b recovery {inp} {lev} interval")
in_axis(charts["Panel b recovery chart"], "b recovery", sr)

liv = pd.read_csv(SRC / "fig5c_liver.csv", float_precision="round_trip")
sl = series(charts["Panel c chart"])
adj_c = list(dict.fromkeys(liv.adjustment))
for prof in dict.fromkeys(liv.profile):
    d = liv[liv.profile == prof].set_index("adjustment").loc[adj_c]
    xs, ys = sl[prof]
    report(ys == d.pct_difference.tolist(), f"c {prof} percent difference")
    for x, (a, row) in zip(xs, d.iterrows()):
        ix, iy = sl[f"{a} | {prof} interval"]
        report(iy == [row.ci_low, row.ci_high] and ix == [x, x], f"c {a} {prof} interval")
report(set(sl["Zero"][1]) == {0.0}, "c zero line at 0")
in_axis(charts["Panel c chart"], "c", sl)

mort = pd.read_csv(SRC / "fig5d_mortality.csv", float_precision="round_trip")
sm = series(charts["Panel d chart"])
xs, ys = sm["BRAN distance"]
report(ys == mort.pct_higher_hazard.tolist(), "d percent higher hazard")
for x, row in zip(xs, mort.itertuples()):
    ix, iy = sm[f"{row.adjustment} interval"]
    report(iy == [row.ci_low, row.ci_high] and ix == [x, x], f"d {row.adjustment} interval")
in_axis(charts["Panel d chart"], "d", sm)
report(len(charts) == 4, f"four charts in the slide ({len(charts)})")

# Networks
lay = pd.read_csv(SRC / "fig5a_layout.csv", float_precision="round_trip")
for _k in LABEL_TEXT:
    report(int((lay.label == _k).sum()) == 3, f"layout label {_k!r} present in all three networks")
nodes = pd.read_csv(SRC / "fig5a_nodes.csv", float_precision="round_trip")
edges = pd.read_csv(SRC / "fig5a_edges.csv", float_precision="round_trip")
pair = pd.read_csv(SRC / "fig5a_highlighted_pair.csv", float_precision="round_trip")
nd = lay.merge(nodes, on=["network", "condition"])

expected_texts = set()
offsets = {}
for net in ["clinical", "retinal", "both"]:
    d = nd[nd.network == net]
    t = one(f"Title {TITLES[net]}")
    if t is not None:
        report(t.text_frame.text == TITLES[net], f"{net} title text")
    node_shape, node_box, centers = {}, {}, {}
    for r in d.itertuples():
        s = one(f"Node {net} {r.condition} ({r.community})")
        if s is None:
            continue
        node_shape[r.condition] = s
        node_box[r.condition] = box(s)
        b = box(s)
        centers[r.condition] = (b[0] + b[2] / 2 - r.x_mm, b[1] + b[3] / 2 - r.y_mm)
        k = int(r.community[1:]) - 1
        want = MSO_SHAPE.OVAL if k < 3 else MSO_SHAPE.RECTANGLE
        fill = str(s.fill.fore_color.rgb)
        line = str(s.line.color.rgb)
        report(s.auto_shape_type == want and fill == FILLS[k % 3] and line == ROUTE[net],
               f"{net} node {r.condition} community {r.community} style")
    offs = list(centers.values())
    ox, oy = offs[0]
    ok = all(abs(x - ox) < 0.01 and abs(y - oy) < 0.01 for x, y in offs)
    report(ok and len(offs) == len(d), f"{net} all {len(d)} nodes at layout positions, 1 mm per unit")
    offsets[net] = (ox, oy)

    # Edges, glued to the right nodes.
    want = {(s_, t_) for s_, t_ in zip(edges[edges.network == net].source, edges[edges.network == net].target)}
    got = {}
    for s in allshapes:
        if s.name.startswith(f"Edge {net} "):
            a, b = s.name[len(f"Edge {net} "):].split(" -- ")
            got[(a, b)] = s
    report(set(got) == want and len(got) == len(want), f"{net} edges match CSV ({len(got)} drawn, {len(want)} in CSV)")
    glue_ok = True
    for (a, b), s in got.items():
        cnv = s._element.find(".//" + qn("p:cNvCxnSpPr"))
        st, en = cnv.find(qn("a:stCxn")), cnv.find(qn("a:endCxn"))
        if st is None or en is None or int(st.get("id")) != node_shape[a].shape_id or \
                int(en.get("id")) != node_shape[b].shape_id:
            glue_ok = False
        if str(s.line.color.rgb) != GRAY:
            glue_ok = False
    report(glue_ok, f"{net} every edge glued to its two nodes, gray")

    # Highlighted pair.
    for p in pair[pair.network == net].itertuples():
        s = one(f"Highlighted pair {net} {p.source} -- {p.target}")
        if s is None:
            continue
        path = s._element.find(".//" + qn("a:path"))
        mv = path.find(qn("a:moveTo")).find(qn("a:pt"))
        cb = path.find(qn("a:cubicBezTo"))
        pts = [mv] + list(cb.findall(qn("a:pt")))
        b = box(s)
        pw, ph = float(path.get("w")), float(path.get("h"))

        def pt_mm(e):
            return (b[0] + float(e.get("x")) / pw * b[2], b[1] + float(e.get("y")) / ph * b[3])

        ends = [pt_mm(pts[0]), pt_mm(pts[-1])]
        cs = [(node_box[c][0] + node_box[c][2] / 2, node_box[c][1] + node_box[c][3] / 2) for c in (p.source, p.target)]
        near = all(min(((ex - cx) ** 2 + (ey - cy) ** 2) ** 0.5 for ex, ey in ends) < 1.5 for cx, cy in cs)
        report(near and str(s.line.color.rgb) == ROUTE[net] and s.line.width.pt > 1.0,
               f"{net} highlighted pair {p.source} and {p.target} drawn as a heavy route-colored curve")

    # Labels.
    lab_box = {}
    for r in d.itertuples():
        s = one(f"Label {net} {r.condition}")
        if s is None:
            continue
        want_txt = LABEL_TEXT.get(r.label, r.label).replace("|", "\n")
        expected_texts.add(want_txt)
        report(s.text_frame.text == want_txt, f"{net} label {r.condition!r} text")
        lab_box[r.condition] = box(s)
    clash = []
    names = list(lab_box)
    for i, a in enumerate(names):
        for b2 in names[i + 1:]:
            if overlap(lab_box[a], lab_box[b2]):
                clash.append((a, b2))
        for c, nb in node_box.items():
            if c != a and overlap(lab_box[a], nb):
                clash.append((a, "node " + c))
        bx = lab_box[a]
        if bx[0] < 0 or bx[1] < 0 or bx[0] + bx[2] > SW or bx[1] + bx[3] > SH:
            clash.append((a, "slide edge"))
    report(not clash, f"{net} no label overlaps another label, another node or the slide edge {clash if clash else ''}")

    # Community key.
    for code in sorted(d.community.unique()):
        s = one(f"Key {net} {code}")
        expected_texts.add(code)
        if s is not None:
            report(s.text_frame.text == code, f"{net} key {code}")

ys_ = {round(v[1], 3) for v in offsets.values()}
report(len(ys_) == 1, "networks share one vertical origin")
k = one("Key highlighted pair")
if k is not None:
    report(k.text_frame.text.replace("\n", " ") == "Similarity increased when retina was added", "highlighted pair key text")

# Category, group and key labels
for prefix, cats in [("Panel b", inputs), ("Panel c", adj_c), ("Panel d", list(mort.adjustment))]:
    for c in cats:
        s = one(f"{prefix} category {c}")
        if s is not None:
            shown = {"Liver tests added": "Three markers added"}.get(c, c)
            report(s.text_frame.text.replace("\n", " ") == shown, f"{prefix} category {c!r}")
            expected_texts.add(s.text_frame.text)
for r in grp.itertuples():
    s = one(f"Label {r.group}")
    if s is not None:
        report(s.text_frame.text == r.group, f"b label {r.group}")
        expected_texts.add(r.group)
for lab in list(dict.fromkeys(rec.retina)) + list(dict.fromkeys(liv.profile)):
    s = one(f"Key {lab}")
    if s is not None:
        report(s.text_frame.text == lab, f"key {lab}")

# Any digit printed in a text box must be a string taken from the CSVs.
stray = []
for s in allshapes:
    if s.has_text_frame and re.search(r"[0-9]", s.text_frame.text):
        if s.text_frame.text not in expected_texts:
            stray.append((s.name, s.text_frame.text))
report(not stray, f"every text box holding a digit comes from the CSVs {stray if stray else ''}")

# Every shape on the slide.
off = [s.name for s in allshapes if box(s)[0] < -0.01 or box(s)[1] < -0.01 or
       box(s)[0] + box(s)[2] > SW + 0.01 or box(s)[1] + box(s)[3] > SH + 0.01]
report(not off, f"no shape extends past the slide {off if off else ''}")

print("FAILURES", bad)
sys.exit(1 if bad else 0)
