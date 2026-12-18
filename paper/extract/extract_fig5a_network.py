"""Write the network Source Data of Fig. 6a.

fig5a_nodes.csv            25 condition profiles per network with their community
fig5a_edges.csv            the edges of each network
fig5a_highlighted_pair.csv the one condition pair whose cosine similarity rose from the
                           clinical to the combined network with a simultaneous 95% band above zero

Sources
  AG12  condition network aggregate (run attempt 4). endpoint_names, the support
        status of each condition profile in each route, and the display edges
        of each route (each condition joined to its three most similar
        profiles). Condition 8 (type 2 diabetes) is class_support_unavailable in
        every route, so each network has 25 nodes.
  AG13  paired network aggregate. Change in cosine similarity, combined minus
        clinical, for all 325 pair slots with simultaneous 95% bands. Exactly
        one pair has direction "increased", and the aggregate counts one
        increased pair in its family summary.
  IF9   network layout packet of 24 October 2026. Only the printed condition
        names are taken from it. It pins AG12 and the paired packet (which
        pins AG13) by SHA-256, which the script checks. The names equal the
        names of the Fig. 2 Source Data for every condition code, which the
        script also checks.

Communities are not stored in AG12. They are the unweighted greedy modularity
communities (networkx, resolution 1) of each route's display edges, numbered in
the order networkx returns them, with prefix C (clinical), E (retinal) and M
(combined). That rule is deterministic and uses no random seed. The script
recomputes the communities from the AG12 edges and checks them against the
communities saved in the packet that built IF9 (routes/<route>/communities)
and against the labels in IF9.

Run with python extract/extract_fig5a_network.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import networkx as nx

ROOT = Path(__file__).resolve().parents[2]
AG12 = ROOT / "BRAN_FIGURE_REVISION_2026-10-21_V2" / "network" / "run_attempt4" / "aggregate.json"
AG13 = ROOT / "BRAN_FIGURE6_PAIRED_2026-10-24" / "RUN_ATTEMPT1" / "aggregate.json"
IF9 = ROOT / "BRAN_FIGURE6_ROUTE_GRAPHS_2026-10-24_V2" / "build" / "graph_layout.json"
PACKET = ROOT / "BRAN_FIGURE6_CLINICAL_MODALITIES_2026-10-23_V3" / "build" / "packet.json"
PAIRED_PACKET = ROOT / "BRAN_FIGURE6_PAIRED_2026-10-24" / "figure_build" / "paired_packet.json"
FIG2 = ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data" / "fig2_b_condition_auroc.csv"
ROUTES = [("clinical", "C"), ("retinal", "E"), ("both", "M")]
COMMUNITY_RULE = "networkx greedy_modularity_communities, weight None, resolution 1, on AG12 display edges"

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)


def load(p):
    raw = p.read_bytes()
    return str(p.relative_to(ROOT)), hashlib.sha256(raw).hexdigest(), json.loads(raw)


f12, s12, net = load(AG12)
f13, s13, paired = load(AG13)
f9, s9, lay = load(IF9)
fp, sp, packet = load(PACKET)
fpp, spp, ppacket = load(PAIRED_PACKET)
assert net["declarations"]["patient_level_output_emitted"] is False and net["status"] == "completed"
assert net["declarations"]["edge_rule"] == "union_of_top3_positive_point_cosine_neighbours_fixed_order_ties"
assert paired["declarations"]["patient_level_output_emitted"] is False
assert paired["declarations"]["bootstrap_draw_output_emitted"] is False
# Binding chain. IF9 pins AG12, the clinical packet and the paired packet. The paired packet pins AG13.
assert lay["original_network_aggregate_sha256"] == s12 and packet["source_sha256"] == s12
assert lay["source_packet_sha256"] == sp and lay["paired_packet_sha256"] == spp
assert ppacket["source_hashes"]["new_paired_aggregate_sha256"] == s13
assert ppacket["source_hashes"]["parent_network_aggregate_sha256"] == s12
assert paired["endpoint_names"] == net["endpoint_names"]
codes = net["endpoint_names"]

# Printed names from IF9, checked against the Fig. 2 Source Data names.
names = {}
for route, _ in ROUTES:
    for n in lay["routes"][route]["nodes"]:
        assert names.setdefault(n["id"], n["condition"]) == n["condition"], n["id"]
fig2 = {r["condition_code"]: r["condition"] for r in csv.DictReader(open(FIG2))}
assert all(fig2[codes[i]] == name for i, name in names.items()), "network names differ from Fig. 2 names"

rows_n, rows_e = [], []
for route, prefix in ROUTES:
    status = net["routes"][route]["profile_status"]
    supported = [i for i, s in enumerate(status) if s == "supported"]
    assert [i for i, s in enumerate(status) if s != "supported"] == [8] and status[8] == "class_support_unavailable"
    assert sorted(names) == supported, route
    edges = net["display"]["edges"][route]
    assert edges == lay["routes"][route]["edges"] == packet["routes"][route]["edges"], route
    assert all(i in supported and j in supported and i < j for i, j in edges), route
    g = nx.Graph()
    g.add_nodes_from(n["id"] for n in packet["nodes"])
    assert [n["id"] for n in packet["nodes"]] == supported
    g.add_edges_from(edges)
    groups = [sorted(c) for c in nx.community.greedy_modularity_communities(g, weight=None, resolution=1)]
    assert groups == packet["routes"][route]["communities"], route
    comm = {i: f"{prefix}{k}" for k, members in enumerate(groups, 1) for i in members}
    assert all(comm[n["id"]] == n["community_label"] for n in lay["routes"][route]["nodes"]), route
    for i in supported:
        rows_n.append(dict(network=route, condition=names[i], community=comm[i], node_index=i, condition_code=codes[i],
                           community_rule=COMMUNITY_RULE, networkx_version=nx.__version__,
                           community_check_file=fp, community_check_sha256=sp, source_file=f12,
                           source_key=f"routes/{route}/profile_status/{i}", source_sha256=s12))
    for k, (i, j) in enumerate(edges):
        rows_e.append(dict(network=route, source=names[i], target=names[j], source_index=i, target_index=j,
                           source_code=codes[i], target_code=codes[j], source_file=f12,
                           source_key=f"display/edges/{route}/{k}", source_sha256=s12))

# Highlighted pair. The one pair the paired aggregate classes as increased.
assert paired["contrast"] == {"label": "both_minus_clinical", "numerator": "both", "reference": "clinical"}
hits = [(k, p) for k, p in enumerate(paired["pairs"]) if p["direction"] == "increased"]
assert len(hits) == 1 == paired["family"]["increased_pairs"] and paired["family"]["decreased_pairs"] == 0
k, p = hits[0]
i, j = p["condition_indices"]
assert p["conditions"] == [codes[i], codes[j]] and p["support_status"] == "supported"
lo, hi = p["simultaneous95_ci"]
assert lo > 0 and p["adjusted_bootstrap_tail"] <= 0.05
summ = lay["paired_summary"]
assert summ["condition_indices"] == [i, j] and summ["delta_both_minus_clinical"] == p["delta"]
assert summ["simultaneous95_ci"] == [lo, hi]
rows_p = [dict(network="both", source=names[i], target=names[j], cosine_change=repr(p["delta"]),
               simultaneous95_low=repr(lo), simultaneous95_high=repr(hi),
               adjusted_bootstrap_tail=repr(p["adjusted_bootstrap_tail"]),
               cosine_clinical=repr(p["cosines"]["clinical"]), cosine_combined=repr(p["cosines"]["both"]),
               bootstrap_draws=paired["declarations"]["bootstrap_draws"], source_code=codes[i], target_code=codes[j],
               source_file=f13, source_key=f"pairs/{k}", source_sha256=s13)]

out_dir.mkdir(parents=True, exist_ok=True)
for name, rows in (("fig5a_nodes.csv", rows_n), ("fig5a_edges.csv", rows_e), ("fig5a_highlighted_pair.csv", rows_p)):
    with open(out_dir / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print("wrote", out_dir / name, len(rows), "rows")
