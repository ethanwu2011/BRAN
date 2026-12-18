"""Figure 6 (clinical patterns in the BRAN embedding) as one editable PowerPoint slide.

Panel a is three condition networks drawn with native shapes. Nodes sit at the
fixed positions in fig5a_layout.csv at 1 mm per layout unit. Edges are straight
connectors glued to the two node shapes, so they follow a node when it is moved
in PowerPoint. Route color is on the network title and the node outlines
(Clinical only red, Retinal only blue, Combined near-black).
Communities are told apart by gray fill (white, light, mid) and, beyond three,
by shape (circle, then square). The highlighted pair is a heavier near-black
curve. Node labels are measured and placed so that none overlaps another
label, a node or the highlighted curve.

Panels b to d are native XY charts whose data come from the source CSVs, so
Edit Data in PowerPoint shows the same numbers.
"""
import math
import sys
from pathlib import Path

import pandas as pd
from pptx.enum.shapes import MSO_CONNECTOR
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
OUT = bran_paper_config.FIGURE_OUT / "Figure_6.pptx"

LH = 2.45          # mm per line of 6 pt Arial
NODE_D = 2.0       # circle diameter, mm
SQ_SIDE = 1.8      # square side, mm
FILLS = [B.WHITE, B.GRAY, B.MIDGRAY]   # white, light gray, mid gray
EDGE_PT = 0.5
HILITE_PT = 1.75

NETS = [("clinical", "Clinical only", B.BLOOD),
        ("retinal", "Retinal only", B.EYE),
        ("both", "Combined", B.SHARED)]
# Display text of the network titles and of two node labels, so the figure uses the manuscript's terms
# (clinical-only, retinal-only, elevated A1C, other neurological conditions). The positions in fig5a_layout.csv
# were laid out for the labels it stores and are unchanged.
LABEL_TEXT = {"Elevated|HbA1c": "Elevated|A1C", "Other neuro|conditions": "Other|neurological|conditions"}
NET_W, NET_H = 57.5, 76.0
GAP = (180 - 3 * NET_W) / 2
X0 = {net: i * (NET_W + GAP) for i, (net, _, _) in enumerate(NETS)}
Y0 = 9.5

# Control points of the highlighted curve, in layout mm. A straight line from
# obesity to digestive problems would run through the cancer node, so the
# curve is a gentle S that keeps at least 2.4 mm from every other node center
# and meets digestive problems from above. The points came from a grid search
# over control points (clearance first, then the least bend). They are layout
# constants, not data.
HILITE_CTRL = ((37.0, 34.0), (48.0, 61.0))

fig = B.Figure(180, 142)

# Panel a
lay = pd.read_csv(SRC / "fig5a_layout.csv", float_precision="round_trip")
nodes = pd.read_csv(SRC / "fig5a_nodes.csv", float_precision="round_trip")
edges = pd.read_csv(SRC / "fig5a_edges.csv", float_precision="round_trip")
pair = pd.read_csv(SRC / "fig5a_highlighted_pair.csv", float_precision="round_trip")
nd = lay.merge(nodes, on=["network", "condition"], validate="one_to_one")
assert len(nd) == len(lay) == len(nodes)



def letter(x, y, ch):
    """Panel letter with a box only as wide as the letter, so it stays on the slide."""
    tb = fig.letter(x, y, ch)
    tb.width = B.mm(B.text_width(ch, B.LETTER, bold=True) + 1.0)
    return tb


letter(0, 0.3, "a")


def comm_index(code):
    return int(code[1:])


def comm_style(code):
    k = comm_index(code) - 1
    return ("circle" if k < 3 else "square"), FILLS[k % 3]


def half(kind):
    return NODE_D / 2 if kind == "circle" else SQ_SIDE / 2


C45 = math.cos(math.pi / 4)
# Connection sites in PowerPoint order. An ellipse has top, top-left, left,
# bottom-left, bottom, bottom-right, right and top-right. A rectangle has top,
# left, bottom and right.
SITES = {"circle": [(0, -1), (-C45, -C45), (-1, 0), (-C45, C45), (0, 1), (C45, C45), (1, 0), (C45, -C45)],
         "square": [(0, -1), (-1, 0), (0, 1), (1, 0)]}


def best_site(n, tx, ty):
    dx, dy = tx - n["x"], ty - n["y"]
    d = math.hypot(dx, dy)
    dx, dy = dx / d, dy / d
    sites = SITES[n["kind"]]
    i = max(range(len(sites)), key=lambda k: sites[k][0] * dx + sites[k][1] * dy)
    hx = half(n["kind"])
    return i, n["x"] + sites[i][0] * hx, n["y"] + sites[i][1] * hx


def glued_line(a, b, color, width, name):
    ia, ax, ay = best_site(a, b["x"], b["y"])
    ib, bx, by = best_site(b, a["x"], a["y"])
    c = fig.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, B.mm(ax), B.mm(ay), B.mm(bx), B.mm(by))
    cnv = c._element.nvCxnSpPr.cNvCxnSpPr
    st = cnv.get_or_add_stCxn()
    st.set("id", str(a["shape"].shape_id))
    st.set("idx", str(ia))
    en = cnv.get_or_add_endCxn()
    en.set("id", str(b["shape"].shape_id))
    en.set("idx", str(ib))
    c.name = name
    B._style_line(c, color, width, False, False)
    return c


def bezier(p0, p1, p2, p3, t):
    u = 1 - t
    return (u ** 3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t ** 3 * p3[0],
            u ** 3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t ** 3 * p3[1])


def curve_shape(p0, p1, p2, p3, color, width, name):
    """One cubic Bezier as a native freeform, editable with Edit Points."""
    fb = fig.shapes.build_freeform(B.mm(p0[0]), B.mm(p0[1]), scale=1.0)
    fb.add_line_segments([(B.mm(p[0]), B.mm(p[1])) for p in (p1, p2, p3)], close=False)
    s = fb.convert_to_shape()
    path = s._element.find(".//" + qn("a:path"))
    lns = path.findall(qn("a:lnTo"))
    cb = parse_xml(f'<a:cubicBezTo xmlns:a="{B.DML}"/>')
    for ln in lns:
        cb.append(ln.find(qn("a:pt")))
        path.remove(ln)
    path.append(cb)
    s.fill.background()
    s.line.color.rgb = B.rgb(color)
    s.line.width = Pt(width)
    s.shadow.inherit = False
    B._strip_style(s)
    s.name = name
    return s


def rects_overlap(a, b, pad=0.0, ypad=None):
    ypad = pad if ypad is None else ypad
    return not (a[0] + a[2] + pad <= b[0] or b[0] + b[2] + pad <= a[0] or
                a[1] + a[3] + ypad <= b[1] or b[1] + b[3] + ypad <= a[1])


def point_rect_dist(x, y, r):
    dx = max(r[0] - x, 0, x - (r[0] + r[2]))
    dy = max(r[1] - y, 0, y - (r[1] + r[3]))
    return math.hypot(dx, dy)


def seg_hits_rect(p, q, r, n=24):
    for i in range(n + 1):
        t = i / n
        x, y = p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t
        if r[0] <= x <= r[0] + r[2] and r[1] <= y <= r[1] + r[3]:
            return True
    return False


def place_labels(ns, segs, curve_pts, bounds):
    """Greedy label placement with refinement passes. Returns {cond: (box, align)}."""
    gap = 0.3
    # Below the node is the rule. Other sides are fallbacks for crowded spots.
    prefs = [("below", 0.0), ("above", 6.0), ("right", 8.0), ("left", 8.0), ("below_r", 9.0),
             ("below_l", 9.0), ("above_r", 10.0), ("above_l", 10.0), ("right_up", 12.0), ("right_down", 12.0),
             ("left_up", 12.0), ("left_down", 12.0)]

    def cands(n):
        w, h = n["lw"], n["lh"]
        cx, cy, r = n["x"], n["y"], half(n["kind"])
        out = []
        for side, pref in prefs:
            if side == "below":
                box, al = (cx - w / 2, cy + r + gap, w, h), "c"
            elif side == "above":
                box, al = (cx - w / 2, cy - r - gap - h, w, h), "c"
            elif side == "right":
                box, al = (cx + r + gap + 0.2, cy - h / 2, w, h), "l"
            elif side == "left":
                box, al = (cx - r - gap - 0.2 - w, cy - h / 2, w, h), "r"
            elif side == "below_r":
                box, al = (cx - min(w / 2, r + 0.6), cy + r + gap, w, h), "l"
            elif side == "below_l":
                box, al = (cx + min(w / 2, r + 0.6) - w, cy + r + gap, w, h), "r"
            elif side in ("right_up", "right_down", "left_up", "left_down"):
                dy = (-h / 2 + LH / 2) if side.endswith("up") else (h / 2 - LH / 2)
                dy = dy if h > LH else (-LH / 2 if side.endswith("up") else LH / 2)
                if side.startswith("right"):
                    box, al = (cx + r + gap + 0.2, cy - h / 2 + dy, w, h), "l"
                else:
                    box, al = (cx - r - gap - 0.2 - w, cy - h / 2 + dy, w, h), "r"
            elif side == "above_r":
                box, al = (cx - min(w / 2, r + 0.6), cy - r - gap - h, w, h), "l"
            else:
                box, al = (cx + min(w / 2, r + 0.6) - w, cy - r - gap - h, w, h), "r"
            out.append((box, al, pref, side))
        return out

    node_boxes = {k: (n["x"] - half(n["kind"]), n["y"] - half(n["kind"]), 2 * half(n["kind"]),
                      2 * half(n["kind"])) for k, n in ns.items()}

    def cost(k, box, placed):
        hard = 0
        for j, (b2, _) in placed.items():
            if j != k and rects_overlap(box, b2, 1.0, 0.7):
                hard += 1
        # Ownership. The label must sit clearly closer to its own node than
        # to any other node, so no reader pairs it with the wrong node.
        own = point_rect_dist(ns[k]["x"], ns[k]["y"], box)
        below = abs(box[1] - (ns[k]["y"] + half(ns[k]["kind"]) + gap)) < 1e-9 and \
            abs(box[0] + box[2] / 2 - ns[k]["x"]) < 1e-9
        amb = 0 if below else sum(1 for j, m in ns.items()
                                  if j != k and point_rect_dist(m["x"], m["y"], box) < own + 0.9)
        near = 0
        for j, nb in node_boxes.items():
            if j != k and rects_overlap(box, nb, 0.25):
                hard += 1
            elif j != k and rects_overlap(box, nb, 0.8):
                near += 1
        for (x, y) in curve_pts:
            if box[0] - 0.4 <= x <= box[0] + box[2] + 0.4 and box[1] - 0.4 <= y <= box[1] + box[3] + 0.4:
                hard += 1
                break
        if box[0] < bounds[0] or box[0] + box[2] > bounds[2] or box[1] < bounds[1] or box[1] + box[3] > bounds[3]:
            hard += 1
        cross = sum(seg_hits_rect(p, q, box) for p, q in segs)
        return hard, 100 * hard + 30 * amb + cross * 0.3 + near * 2.5

    crowd = {k: sum(1 for j, m in ns.items() if j != k and math.hypot(m["x"] - n["x"], m["y"] - n["y"]) < 10)
             for k, n in ns.items()}
    order = sorted(ns, key=lambda k: -crowd[k])
    placed = {}
    for _ in range(6):
        changed = False
        for k in order:
            old = placed.pop(k, None)
            best = min(cands(ns[k]), key=lambda c: cost(k, c[0], placed)[1] + c[2])
            placed[k] = (best[0], best[1])
            if old is None or old[0] != best[0]:
                changed = True
        if not changed:
            break
    # Joint moves for any label still in conflict. Try every pair of candidates
    # for it and each label within reach, and keep the best pair.
    for _ in range(4):
        conflicted = [k for k in ns if cost(k, placed[k][0], placed)[0]]
        if not conflicted:
            break
        for k in conflicted:
            if not cost(k, placed[k][0], placed)[0]:
                continue
            near_ks = [j for j in ns if j != k and
                       math.hypot(ns[j]["x"] - ns[k]["x"], ns[j]["y"] - ns[k]["y"]) < 16]
            best_tot, best_set = None, None
            for j in near_ks:
                rest = {q: v for q, v in placed.items() if q not in (k, j)}
                for ck in cands(ns[k]):
                    hk, sk = cost(k, ck[0], rest)
                    if hk > 1:
                        continue
                    for cj in cands(ns[j]):
                        trial = dict(rest)
                        trial[k] = (ck[0], ck[1])
                        hj, sj = cost(j, cj[0], trial)
                        trial[j] = (cj[0], cj[1])
                        hk2, sk2 = cost(k, ck[0], trial)
                        tot = sk2 + ck[2] + sj + cj[2]
                        if best_tot is None or tot < best_tot:
                            best_tot, best_set = tot, (j, ck, cj)
            if best_set:
                j, ck, cj = best_set
                placed[k], placed[j] = (ck[0], ck[1]), (cj[0], cj[1])
    bad = {k: cost(k, placed[k][0], placed)[0] for k in ns}
    for k in ns:
        box = placed[k][0]
        own = point_rect_dist(ns[k]["x"], ns[k]["y"], box)
        below = abs(box[1] - (ns[k]["y"] + half(ns[k]["kind"]) + gap)) < 1e-9 and \
            abs(box[0] + box[2] / 2 - ns[k]["x"]) < 1e-9
        close = [j for j, m in ns.items() if j != k and point_rect_dist(m["x"], m["y"], box) < own + 0.9]
        if close and not below:
            print("  label near another node:", k, "->", close)
    return placed, {k: v for k, v in bad.items() if v}


net_groups = []
for net, title, rc in NETS:
    x0 = X0[net]
    d = nd[nd.network == net].reset_index(drop=True)
    fig.text(x0, 0.5, NET_W, 3.4, title, bold=True, size=B.TITLE, color=rc, align="c",
             name=f"Title {title}", wrap=False)
    ns = {}
    for r in d.itertuples():
        kind, fill = comm_style(r.community)
        lines = LABEL_TEXT.get(r.label, r.label).split("|")
        ns[r.condition] = dict(x=x0 + r.x_mm, y=Y0 + r.y_mm, kind=kind, fill=fill, comm=r.community,
                               lines=lines, lw=max(B.text_width(s) for s in lines) + 0.3,
                               lh=LH * len(lines))
    e = edges[edges.network == net]
    segs = [((ns[s]["x"], ns[s]["y"]), (ns[t]["x"], ns[t]["y"])) for s, t in zip(e.source, e.target)]
    hp = pair[pair.network == net]
    curve_pts, curve_def = [], None
    for p in hp.itertuples():
        a, b = ns[p.source], ns[p.target]
        # The curve runs from the upper node to the lower node.
        top, bot = (a, b) if a["y"] < b["y"] else (b, a)
        c1 = (x0 + HILITE_CTRL[0][0], Y0 + HILITE_CTRL[0][1])
        c2 = (x0 + HILITE_CTRL[1][0], Y0 + HILITE_CTRL[1][1])

        def trim(n, c):
            dx, dy = c[0] - n["x"], c[1] - n["y"]
            dd = math.hypot(dx, dy)
            hr = half(n["kind"]) + 0.15
            return (n["x"] + dx / dd * hr, n["y"] + dy / dd * hr)

        p0, p3 = trim(top, c1), trim(bot, c2)
        curve_def = (p0, c1, c2, p3, p.source, p.target)
        curve_pts = [bezier(p0, c1, c2, p3, i / 80) for i in range(81)]
        clear = min(math.hypot(x - m["x"], y - m["y"]) for x, y in curve_pts
                    for k, m in ns.items() if k not in (p.source, p.target))
        print(f"highlighted curve clearance from other node centers {clear:.2f} mm")
    bounds = (max(0.2, x0 - 1.6), 4.4, min(179.8, x0 + NET_W + 1.6), Y0 + NET_H + 2.0)
    placed, bad = place_labels(ns, segs, curve_pts, bounds)
    if bad:
        print("LABEL CONFLICTS", net, bad)

    # Nodes first so the edges can be glued to them, then reorder for z.
    for k, n in ns.items():
        if n["kind"] == "circle":
            s = fig.oval(n["x"], n["y"], NODE_D, fill=n["fill"], line=rc, width=B.LINE_PT,
                         name=f"Node {net} {k} ({n['comm']})")
        else:
            s = fig.rect(n["x"] - SQ_SIDE / 2, n["y"] - SQ_SIDE / 2, SQ_SIDE, SQ_SIDE, fill=n["fill"], line=rc,
                         width=B.LINE_PT, name=f"Node {net} {k} ({n['comm']})")
        n["shape"] = s
    edge_shapes = [glued_line(ns[s], ns[t], B.GRAY, EDGE_PT, f"Edge {net} {s} -- {t}")
                   for s, t in zip(e.source, e.target)]
    hl = []
    if curve_def:
        p0, c1, c2, p3, s_, t_ = curve_def
        hl = [curve_shape(p0, c1, c2, p3, rc, HILITE_PT, f"Highlighted pair {net} {s_} -- {t_}")]
    labels = []
    for k, n in ns.items():
        box, al = placed[k]
        labels.append(fig.text(box[0], box[1], box[2], box[3], "\n".join(n["lines"]), align=al,
                               name=f"Label {net} {k}", wrap=False))
    # Stacking order from the bottom up is edges, highlighted curve, nodes, labels.
    tree = fig.shapes._spTree
    for s in edge_shapes + hl + [n["shape"] for n in ns.values()] + labels:
        tree.remove(s._element)
        tree.append(s._element)
    net_groups.append(fig.group(edge_shapes + hl + [n["shape"] for n in ns.values()] + labels,
                                f"Network {title}"))

    # Community key under the network.
    ky = Y0 + NET_H + 2.4
    kx = x0 + 1.5
    key_shapes = []
    for code in sorted(d.community.unique(), key=comm_index):
        kind, fill = comm_style(code)
        if kind == "circle":
            key_shapes.append(fig.oval(kx + 1, ky + 1.2, NODE_D, fill=fill, line=rc, width=B.LINE_PT))
        else:
            key_shapes.append(fig.rect(kx + 1 - SQ_SIDE / 2, ky + 1.2 - SQ_SIDE / 2, SQ_SIDE, SQ_SIDE, fill=fill,
                                       line=rc, width=B.LINE_PT))
        tw = B.text_width(code) + 0.3
        key_shapes.append(fig.text(kx + 2.6, ky, tw, LH, code, name=f"Key {net} {code}", wrap=False))
        kx += 2.6 + tw + 3.0
    if len(hp):
        # Key for the highlighted curve. Use an empty corner of this network
        # if one is free of edges, nodes and labels, otherwise a row below.
        txt = "Similarity increased\nwhen retina was added"
        tw = B.text_width(txt) + 0.4
        kw, kh = 5.6 + tw, 2 * LH
        spot = None
        grid = sorted(((lx * 0.5, ly * 0.5) for lx in range(-2, 40) for ly in range(100, 146)),
                      key=lambda q: (q[0] - 0.0) ** 2 + (q[1] - NET_H) ** 2)
        for lx, ly in grid:
            box = (x0 + lx - 0.5, Y0 + ly - 0.5, kw + 1.0, kh + 1.0)
            if box[0] < x0 - 1.6 or box[1] + box[3] > Y0 + NET_H + 1.5:
                continue
            if any(box[0] - 0.5 <= x <= box[0] + box[2] + 0.5 and box[1] - 0.5 <= y <= box[1] + box[3] + 0.5
                   for x, y in curve_pts):
                continue
            if any(seg_hits_rect(a, b, box, n=60) for a, b in segs):
                continue
            if any(rects_overlap(box, bx) for bx, _ in placed.values()):
                continue
            if any(rects_overlap(box, (m["x"] - 1.5, m["y"] - 1.5, 3, 3)) for m in ns.values()):
                continue
            spot = (x0 + lx, Y0 + ly)
            break
        if spot is None:
            spot = (x0 + 1.5, ky + 4.0)
            print("highlight key placed in a row below the network")
        hx, hy = spot
        key_shapes.append(fig.line(hx, hy + LH, hx + 4.5, hy + LH, color=rc, width=HILITE_PT,
                                   name="Key highlighted pair line"))
        key_shapes.append(fig.text(hx + 5.6, hy, tw, kh, txt, name="Key highlighted pair", wrap=False))
        print(f"highlight key at layout ({hx - x0:.1f}, {hy - Y0:.1f})")
    fig.group(key_shapes, f"Key {title}")

# Panels b to d
YB = 94.5            # panel letter row
PT, PH = YB + 8.0, 30.0
PB = PT + PH
OFF = 0.17           # half spacing of paired points, in category units


def chart(name, px, pw, xlim, ylim, ml, mb=1.2, mt=1.0, mr=1.0):
    x, y = px - ml, PT - mt
    w, h = pw + ml + mr, PH + mt + mb
    return B.Scatter(fig, x, y, w, h, xlim, ylim, inner=(ml / w, mt / h, pw / w, PH / h), name=name)


def wrap(s, width):
    """Greedy word wrap at `width` mm. A line never ends with a lone '+'."""
    lines = []
    for wd in s.split(" "):
        if lines and B.text_width(lines[-1] + " " + wd) <= width:
            lines[-1] += " " + wd
        else:
            lines.append(wd)
    for i in range(len(lines) - 1):
        if lines[i].endswith(" +"):
            lines[i] = lines[i][:-2]
            lines[i + 1] = "+ " + lines[i + 1]
    return "\n".join(lines)


# Display names for category labels whose source-data name is shorter than the text.
# "Liver tests added" in fig5c_liver.csv means platelet count, albumin and bilirubin, which the Fig. 5c legend names
# and the Results call "these three markers".
DISPLAY = {"Liver tests added": "Three markers added"}


def cat_labels(sc, cats, width, prefix):
    boxes = []
    for i, c in enumerate(cats):
        txt = wrap(DISPLAY.get(c, c), width)
        cx, _ = sc.to_slide(i + 1, sc.ylim[0])
        tw = B.text_width(txt) + 0.4
        nl = txt.count("\n") + 1
        fig.text(cx - tw / 2, PB + 1.2, tw, LH * nl, txt, align="c", name=f"{prefix} category {c}", wrap=False)
        boxes.append((cx - tw / 2, tw))
    for (a, wa), (b2, _) in zip(boxes, boxes[1:]):
        assert a + wa + 0.8 <= b2, f"category labels overlap in {prefix}"


def y_title(px, ml, txt, name):
    """Rotated y-axis title as a text box, for titles on two lines."""
    tw = B.text_width(txt) + 0.4
    th = LH * (txt.count("\n") + 1)
    cx, cy = px - ml + 0.2 + th / 2, PT + PH / 2
    tb = fig.text(cx - tw / 2, cy - th / 2, tw, th, txt, align="c", anchor="m", name=name, wrap=False)
    tb.rotation = 270.0
    assert tw <= PH + 2, name
    return tb


def key_row(x, y, items):
    for label, color, edge in items:
        fig.oval(x + 0.9, y + 1.2, 1.8, fill=color, line=edge, width=0.5, name=f"Key marker {label}")
        tw = B.text_width(label) + 0.3
        fig.text(x + 2.4, y, tw, LH, label, name=f"Key {label}", wrap=False)
        x += 2.4 + tw + 3.0
    return x


# b, left. Group means.
grp = pd.read_csv(SRC / "fig5b_groups.csv", float_precision="round_trip")
letter(0, YB, "b")
PX_B1, PW_B1 = 10.0, 22.0
sb1 = chart("Panel b groups chart", PX_B1, PW_B1, (32, 40), (120, 145), ml=9.5, mb=8.5)
HILITE_GROUP = "Group C"
for r in grp.itertuples():
    hi = r.group == HILITE_GROUP
    sb1.add(r.group, [r.mean_bmi], [r.mean_cgm_glucose], color=B.SHARED if hi else B.GRAY,
            edge=B.SHARED if hi else B.MIDGRAY, size=5)
sb1.build(xaxis={"major": 2, "fmt": "0", "title": "Mean BMI (kg/m²)"},
          yaxis={"major": 5, "fmt": "0"})
y_title(PX_B1, 9.5, "Mean CGM glucose (mg/dL)", "Panel b groups y title")
for r in grp.itertuples():
    px, py = sb1.to_slide(r.mean_bmi, r.mean_cgm_glucose)
    hi = r.group == HILITE_GROUP
    tw = B.text_width(r.group, bold=hi) + 0.3
    if px + 1.4 + tw <= PX_B1 + PW_B1 + 1.0:
        fig.text(px + 1.4, py - 1.25, tw, LH, r.group, bold=hi, name=f"Label {r.group}", wrap=False)
    else:
        fig.text(px - 1.4 - tw, py - 1.25, tw, LH, r.group, bold=hi, align="r", name=f"Label {r.group}",
                 wrap=False)

# b, right. Recovery of the group label.
rec = pd.read_csv(SRC / "fig5b_recovery.csv", float_precision="round_trip")
inputs = list(dict.fromkeys(rec.inputs))
retina_levels = list(dict.fromkeys(rec.retina))      # Without retina, With retina
RET_COLOR = {retina_levels[0]: B.BLOOD, retina_levels[1]: B.SHARED}
PX_B2, PW_B2 = 44.5, 44.5
sb2 = chart("Panel b recovery chart", PX_B2, PW_B2, (0.5, len(inputs) + 0.5), (0, 1.0), ml=9.0)
for j, lev in enumerate(retina_levels):
    d = rec[rec.retina == lev].set_index("inputs").loc[inputs]
    xs = [i + 1 + (2 * j - 1) * OFF for i in range(len(inputs))]
    for xx, (inp, row) in zip(xs, d.iterrows()):
        sb2.interval(f"{inp} | {lev} interval", row.ci_low, row.ci_high, xx, color=RET_COLOR[lev], vertical=True)
    sb2.add(lev, xs, d.log_loss, color=RET_COLOR[lev], size=5)
sb2.build(xaxis={"hide_labels": True, "no_ticks": True, "cross_at": 0},
          yaxis={"major": 0.2, "fmt": "0.0", "cross_at": 0.5})
y_title(PX_B2, 9.0, "Log loss (bits per person)", "Panel b recovery y title")
cat_labels(sb2, inputs, 15.0, "Panel b")
key_row(PX_B2, PT - 4.6, [(lev, RET_COLOR[lev], RET_COLOR[lev]) for lev in retina_levels])

# c. Liver stiffness.
liv = pd.read_csv(SRC / "fig5c_liver.csv", float_precision="round_trip")
adj_c = list(dict.fromkeys(liv.adjustment))
profiles = list(dict.fromkeys(liv.profile))          # BRAN, Raw measurements
PROF_FILL = {profiles[0]: B.SHARED, profiles[1]: B.GRAY}
PROF_LINE = {profiles[0]: B.SHARED, profiles[1]: B.MIDGRAY}
PX_C, PW_C, ML_C = 103.0, 29.0, 10.5
letter(PX_C - ML_C - 1.5, YB, "c")
scc = chart("Panel c chart", PX_C, PW_C, (0.5, len(adj_c) + 0.5), (-2, 10), ml=ML_C)
scc.add("Zero", [0.5, len(adj_c) + 0.5], [0, 0], color=B.MIDGRAY, marker="none", line=True, dash=True,
        line_width=0.5, ref=True)
for j, prof in enumerate(profiles):
    d = liv[liv.profile == prof].set_index("adjustment").loc[adj_c]
    xs = [i + 1 + (2 * j - 1) * OFF for i in range(len(adj_c))]
    for xx, (a, row) in zip(xs, d.iterrows()):
        scc.interval(f"{a} | {prof} interval", row.ci_low, row.ci_high, xx, color=PROF_LINE[prof], vertical=True)
for j, prof in enumerate(profiles):
    d = liv[liv.profile == prof].set_index("adjustment").loc[adj_c]
    xs = [i + 1 + (2 * j - 1) * OFF for i in range(len(adj_c))]
    scc.add(prof, xs, d.pct_difference, color=PROF_FILL[prof], edge=PROF_LINE[prof], size=5)
scc.build(xaxis={"hide_labels": True, "no_ticks": True, "cross_at": -2},
          yaxis={"major": 2, "fmt": '0;"-"0;0', "cross_at": 0.5})
y_title(PX_C, ML_C, "Difference in liver stiffness\nper SD of profile (%)", "Panel c y title")
cat_labels(scc, adj_c, 14.2, "Panel c")
key_row(PX_C, PT - 4.6, [(p, PROF_FILL[p], PROF_LINE[p]) for p in profiles])

# d. Mortality.
mort = pd.read_csv(SRC / "fig5d_mortality.csv", float_precision="round_trip")
adj_d = list(mort.adjustment)
PX_D, PW_D, ML_D = 146.5, 32.0, 10.5
letter(PX_D - ML_D - 1.5, YB, "d")
scd = chart("Panel d chart", PX_D, PW_D, (0.5, len(adj_d) + 0.5), (0, 50), ml=ML_D)
for i, row in mort.iterrows():
    scd.interval(f"{row.adjustment} interval", row.ci_low, row.ci_high, i + 1, color=B.SHARED, vertical=True)
scd.add("BRAN distance", [i + 1 for i in range(len(mort))], mort.pct_higher_hazard, color=B.SHARED, size=5)
scd.build(xaxis={"hide_labels": True, "no_ticks": True, "cross_at": 0},
          yaxis={"major": 10, "fmt": "0", "cross_at": 0.5})
y_title(PX_D, ML_D, "Higher mortality hazard\nper SD of distance (%)", "Panel d y title")
cat_labels(scd, adj_d, 14.0, "Panel d")

fig.save(OUT)
print("wrote", OUT)
