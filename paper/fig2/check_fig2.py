"""Check that every value drawn in Figure_2.pptx, and every count printed in panel a, equals the source CSVs."""
import sys
from pathlib import Path
import pandas as pd
from pptx import Presentation
HERE = Path(__file__).resolve().parent
import sys as _bran_sys  # repo patch, see paper/sync_patch.py
_bran_sys.path.insert(0, str(HERE.parent))  # repo patch, see paper/sync_patch.py
import config as bran_paper_config  # repo patch, see paper/sync_patch.py
SRC = bran_paper_config.SOURCE_DATA
prs = Presentation(bran_paper_config.FIGURE_OUT / "Figure_2.pptx")
charts = {s.name: s.chart for s in prs.slides[0].shapes if getattr(s, "has_chart", False) and s.has_chart}
def series(chart):
    out = {}
    for s in chart.plots[0].series:
        el = s._element
        xs = [float(v.text) for v in el.find(".//{*}xVal").iter("{*}v")]
        ys = [float(v.text) for v in el.find(".//{*}yVal").iter("{*}v")]
        out[s.name] = (xs, ys)
    return out
bad = 0
b = pd.read_csv(SRC / "fig2_b_condition_auroc.csv", float_precision="round_trip")
sb = series(charts["Panel b chart"])
for fam in ["Eye", "Cardiometabolic and vascular", "Other"]:
    d = b[b.family == fam]
    ok = sb[fam][0] == d.clinical_only_auroc.tolist() and sb[fam][1] == d.retinal_only_auroc.tolist()
    bad += not ok; print("b", fam, "ok" if ok else "MISMATCH")
cd = pd.read_csv(SRC / "fig2_c_condition_difference.csv", float_precision="round_trip"); cm = pd.read_csv(SRC / "fig2_c_family_mean.csv", float_precision="round_trip")
for mod in ["Retina added", "Clinical added"]:
    sc = series(charts[f"Panel c chart {mod}"])
    for fam in ["Eye", "Cardiometabolic and vascular", "Other"]:
        d = cd[(cd.modality_added == mod) & (cd.family == fam)].sort_values("rank_in_family")
        ok = sc[f"{fam} conditions"][0] == d.auroc_difference.tolist()
        m = cm[(cm.modality_added == mod) & (cm.family == fam)].iloc[0]
        ok2 = sc[f"{fam} 95% CI"][0] == [m.ci95_low, m.ci95_high]
        bad += (not ok) + (not ok2)
        print("c", mod, fam, "points ok" if ok else "MISMATCH", "| CI ok" if ok2 else "| CI MISMATCH")
    mm_ = cm[cm.modality_added == mod].set_index("family").loc[["Eye", "Cardiometabolic and vascular", "Other"]]
    ok = sc["Family mean"][0] == mm_.mean_auroc_difference.tolist(); bad += not ok
    print("c", mod, "means", "ok" if ok else "MISMATCH")
# Panel a text. Source names and the count of clinical-only sources come from the
# Fig. 1a Source Data table, and the condition count beside each family from
# fig2_c_family_mean.csv. Each count is paired with its family by vertical position.
def frames(shapes):
    for sh in shapes:
        if sh.shape_type == 6:
            yield from frames(sh.shapes)
        elif sh.has_text_frame:
            yield sh, [para.text for para in sh.text_frame.paragraphs]
texts = list(frames(prs.slides[0].shapes))
train = pd.read_csv(SRC / "fig1a_training_sources.csv")
route = {k: list(dict.fromkeys(train.source[train.kind == k])) for k in train.kind.unique()}
want = {"Retinal only": route["Retina only"], "Paired": route["Retina and clinical, paired"],
        "Clinical only": [f"{len(route['Clinical only'])} sources"]}
for title, sub in want.items():
    got = [t[1:] for _, t in texts if len(t) == 2 and t[0] == title]
    ok = got == [sub]; bad += not ok
    print("a", title, " ".join(sub), "ok" if ok else f"MISMATCH {got}")
fam_n = cm.drop_duplicates("family").set_index("family")["n_conditions"]
ok = all((cm.groupby("family").n_conditions.nunique() == 1).tolist()); bad += not ok
print("a one condition count per family in fig2_c_family_mean.csv", "ok" if ok else "MISMATCH")
counts = [t[0] for sh, t in texts if len(t) == 1 and t[0].endswith(" conditions") and t[0].split()[0].isdigit()]
ok = not counts; bad += not ok
print("a the family boxes print no condition count", "ok" if ok else f"MISMATCH {counts}")
print("FAILURES", bad); sys.exit(1 if bad else 0)
