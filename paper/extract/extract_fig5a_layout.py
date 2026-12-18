"""Write source_data/fig5a_layout.csv, the node positions of the Fig. 6a networks.

Positions carry no data. They only place each condition label on the slide. A
networkx spring layout with a fixed seed is spread out until no two label boxes
touch, rescaled to the 57.5 by 76.0 mm panel, and rounded to 0.01 mm. The code
of place() is copied unchanged from network_layout.py, the workspace script
that first wrote the CSV, and it gives the same bytes with networkx 3.6.1 and
3.7.

Seeds. clinical 20261212, retinal 20261212, combined 20261214. The original
script records them as the best of 40 candidate seeds per network (the
candidate whose community boxes overlap least among layouts with no touching
labels). Only the chosen seeds were saved, not the search over the 40. The
seed also drives a small jitter inside the clearance loop
(numpy default_rng(seed)), so the positions are fully determined by the seed.

Input. Node order, node labels and edges are read from the network layout
packet IF9 (graph_layout.json). Its edges equal the AG12 display edges, which
extract_fig5a_network.py checks. Label text uses the font metrics of Arial in
matplotlib.

Run with python extract/extract_fig5a_layout.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import networkx as nx
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

ROOT = Path(__file__).resolve().parents[2]
LAYOUT = ROOT / "BRAN_FIGURE6_ROUTE_GRAPHS_2026-10-24_V2" / "build" / "graph_layout.json"
FP = FontProperties(family='Arial')
NET = 5.4
SHORT = {'Mild\ncognitive\nimpairment': 'Mild cognitive\nimpairment'}
SEED = {'clinical': 20261212, 'retinal': 20261212, 'both': 20261214}  # best of 40 seeds each
W, H = 57.5, 76.0  # panel size in mm


def tsize(s, size):
    lines = s.split('\n')
    w = max(TextPath((0, 0), l, size=size, prop=FP).get_extents().width for l in lines) * 25.4 / 72
    return w * 1.04, len(lines) * size * 1.12 * 25.4 / 72


def place(data, W, H, seeds):
    """Spring layout, then push label boxes apart until none touch. Positions carry no effect size."""
    nodes, edges = data['nodes'], data['edges']
    ids = [n['id'] for n in nodes]
    by = {n['id']: n for n in nodes}
    lab = {i: SHORT.get(by[i]['label'], by[i]['label']) for i in ids}
    comm = {}
    for n in nodes:
        comm.setdefault(n['community_label'], []).append(n['id'])
    size = {i: tsize(lab[i], NET) for i in ids}
    cid = [by[i]['community_label'] for i in ids]

    def attempt(seed):
        G = nx.Graph(); G.add_nodes_from(ids)
        for x, y in edges:
            G.add_edge(x, y, weight=3.0 if by[x]['community_label'] == by[y]['community_label'] else 0.15)
        for members in comm.values():
            for i, x in enumerate(members):
                for y in members[i + 1:]:
                    if not G.has_edge(x, y):
                        G.add_edge(x, y, weight=0.9)
        pos = nx.spring_layout(G, seed=seed, iterations=1500, weight='weight', k=1.6 / np.sqrt(len(ids)))
        P = np.array([pos[i] for i in ids], float)
        P = (P - P.min(0)) / (P.max(0) - P.min(0))
        P[:, 0] = 7 + P[:, 0] * (W - 14); P[:, 1] = 3.5 + P[:, 1] * (H - 10)
        rng = np.random.default_rng(seed)
        for it in range(4000):
            D = np.zeros_like(P); over = 0
            for x in range(len(ids)):
                for y in range(x + 1, len(ids)):
                    wx, hx = size[ids[x]]; wy, hy = size[ids[y]]
                    g = 1.0 if cid[x] == cid[y] else 2.0
                    dx = min(P[x, 0] + wx / 2, P[y, 0] + wy / 2) - max(P[x, 0] - wx / 2, P[y, 0] - wy / 2) + g
                    dy = min(P[x, 1] + 1.0 + hx, P[y, 1] + 1.0 + hy) - max(P[x, 1] - 1.2, P[y, 1] - 1.2) + g
                    if dx > 0 and dy > 0:
                        over += 1
                        if dx < dy:
                            m = dx * 0.55 * (1 if P[x, 0] >= P[y, 0] else -1); D[x, 0] += m; D[y, 0] -= m
                        else:
                            m = dy * 0.55 * (1 if P[x, 1] >= P[y, 1] else -1); D[x, 1] += m; D[y, 1] -= m
            if not over:
                return P, 0
            P += D
            if it % 200 == 199:
                P += rng.normal(0, 0.5, P.shape)
            for k in range(len(ids)):
                hw = size[ids[k]][0] / 2 + 1.2
                P[k, 0] = np.clip(P[k, 0], hw, W - hw)
                P[k, 1] = np.clip(P[k, 1], 2.4, H - 2.2 - size[ids[k]][1])
        return P, over

    def hull_overlap(P):
        c = {}
        for k in range(len(ids)):
            c.setdefault(cid[k], []).append(P[k])
        names, tot = list(c), 0.0
        for u in range(len(names)):
            for v in range(u + 1, len(names)):
                A, B = np.array(c[names[u]]), np.array(c[names[v]])
                tot += max(0, min(A[:, 0].max(), B[:, 0].max()) - max(A[:, 0].min(), B[:, 0].min())) * max(0, min(A[:, 1].max(), B[:, 1].max()) - max(A[:, 1].min(), B[:, 1].min()))
        return tot

    best = None
    for seed in seeds:
        P, over = attempt(seed)
        if over == 0:
            sc = hull_overlap(P)
            if best is None or sc < best[0]:
                best = (sc, seed, P)
    if best is None:
        raise SystemExit('no layout without touching labels')
    return ids, by, lab, comm, size, best[2], best[1]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
    out = Path(ap.parse_args().out_dir) / "fig5a_layout.csv"
    raw = LAYOUT.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    g = json.loads(raw)
    rows = []
    for route, data in g['routes'].items():
        data['edges'] = [tuple(e[:2]) for e in data['edges']]
        ids, by, lab, comm, size, P, seed = place(data, W, H, [SEED[route]])
        assert seed == SEED[route]
        for k, i in enumerate(ids):
            assert data['nodes'][k]['id'] == i
            rows.append({'network': route, 'condition': by[i]['condition'], 'label': lab[i].replace('\n', '|'),
                         'x_mm': round(P[k, 0], 2), 'y_mm': round(P[k, 1], 2), 'layout_seed': seed,
                         'layout_code': 'extract/extract_fig5a_layout.py place()',
                         'networkx_version': nx.__version__, 'numpy_version': np.__version__,
                         'matplotlib_version': matplotlib.__version__, 'positions_carry_data': False,
                         'source_file': str(LAYOUT.relative_to(ROOT)), 'source_key': f'routes/{route}/nodes/{k}',
                         'source_sha256': sha})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('wrote', out, len(rows), 'positions')
