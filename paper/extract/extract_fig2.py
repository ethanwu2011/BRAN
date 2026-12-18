"""Write the Figure_2 source-data CSVs (panels b and c) from the saved aggregates.

Reads only the three Figure 2 files in ../aggregates and writes ../source_data/fig2_*.csv
(or the same names in --out-dir).
No value is rounded, adjusted or recomputed. Every number is copied from an aggregate.

Every row ends with three provenance columns. source_file names the aggregate in ../aggregates that
holds the numbers of the row, source_key is the key path of the row inside that file (JSON keys and
list positions joined by slashes, for example rows/8 or macro/arms/both) and source_sha256 is the
SHA-256 of that file. The A3 aggregate is a byte copy of the file that the plot receipt
(Figure2_current_plot_values_and_receipt.json) pins, which the script asserts.

Run with
    python extract/extract_fig2.py [--out-dir DIR]

Saved in the aggregates and left out of the CSVs (see spec/SPEC_fig2.md).
  - The marker size rule of panel b (bubble_rule_pt and the 26 diameter_pt values of the plot
    receipt). It is a drawing setting, like the colors, and is written in the spec.
  - The open_marker flags of the locked source data (lower with the retina at three decimals).
    The old figure drew every marker filled. The signed gain is in retina_added.
  - The locked note on the cardiometabolic and vascular family without the six conditions whose
    labels clinical inputs may define, -0.0070 [-0.0194, +0.0053]. It exists as text only, the
    old figure did not draw it, and no matching value is saved for the Clinical added plot.
  - The Holm-adjusted one-sided P values of the family comparisons (category_holm_one_sided).
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AGG = ROOT / "aggregates"
_ap = argparse.ArgumentParser()
_ap.add_argument("--out-dir", default=str(ROOT / "source_data"))
OUT = Path(_ap.parse_args().out_dir)

A3_FILE = AGG / "modality_contribution_a3_aggregate.json"
LOCKED_FILE = AGG / "Figure2_locked_condition_source_data.json"
RECEIPT_FILE = AGG / "Figure2_current_plot_values_and_receipt.json"

# Display names of the three condition families as printed in the old figure.
# The aggregates store the codes eye, cardio and other.
FAMILY_ORDER = ["eye", "cardio", "other"]
FAMILY_LABEL = {
    "eye": "Eye",
    "cardio": "Cardiometabolic and vascular",
    "other": "Other",
}

# The two contrasts of the A3 aggregate, the receipt panel that draws each one,
# and the receipt key of its family summaries.
CONTRASTS = [
    {
        "contrast": "combined_minus_clinical",
        "receipt_panel": "retinal_added",
        "receipt_summary": "retinal",
        "table_row": 0,
    },
    {
        "contrast": "combined_minus_retinal",
        "receipt_panel": "clinical_added",
        "receipt_summary": "clinical",
        "table_row": 1,
    },
]

# Plain names for the three input settings (A3 arm codes clinical, retinal, both).
ARM_ORDER = ["clinical", "retinal", "both"]
ARM_LABEL = {"clinical": "Clinical only", "retinal": "Retinal only", "both": "Combined"}


def load(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(path, key):
    """The three provenance cells of one row. key is the path of the row inside the file."""
    return {"source_file": path.name, "source_key": key, "source_sha256": sha256(path)}


def main():
    a3 = load(A3_FILE)
    locked = load(LOCKED_FILE)
    receipt = load(RECEIPT_FILE)

    # The receipt pins the A3 aggregate and the locked source data it was drawn from by SHA-256.
    # The copies in ../aggregates must be those files.
    pinned = {Path(path).name: digest for path, digest in receipt["pinned_sha256"].items()}
    if pinned.get("aggregate_table.json") != sha256(A3_FILE):
        raise SystemExit("the A3 aggregate copy is not the file the plot receipt pins")
    if pinned.get("fig2_source_data.json") != sha256(LOCKED_FILE):
        raise SystemExit("the locked source data copy is not the file the plot receipt pins")

    a3_rows = {row["endpoint"]: row for row in a3["rows"]}
    a3_index = {row["endpoint"]: i for i, row in enumerate(a3["rows"])}
    if len(a3_rows) != 26 or set(a3_rows) != set(a3["endpoint_names"]):
        raise SystemExit("A3 aggregate does not hold exactly the 26 named conditions")

    # Display label of each condition. The receipt holds the one override
    # (Type II diabetes is printed as Type 2 diabetes).
    overrides = receipt["display_label_overrides"]
    label = {code: overrides.get(row["label"], row["label"]) for code, row in a3_rows.items()}

    # Family of each condition from the locked source data, confirmed by the receipt.
    locked_b = locked["panels"]["b"]
    col = {name: i for i, name in enumerate(locked_b["columns"])}
    family = {row[col["condition_code"]]: row[col["group"]] for row in locked_b["rows"]}
    for spec in CONTRASTS:
        for point in receipt["panels"][spec["receipt_panel"]]["points"]:
            if family[point["code"]] != point["group"]:
                raise SystemExit(f"family of {point['code']} differs between locked file and receipt")
    if set(family) != set(a3_rows) or set(family.values()) != set(FAMILY_ORDER):
        raise SystemExit("family membership does not cover the 26 conditions")

    cmap = receipt["panels"]["condition_map"]
    labeled = cmap["labels"]
    for code, text in labeled.items():
        if text != label[code]:
            raise SystemExit(f"label of {code} differs between receipt and A3 with override")

    # Panel b, one row per plotted condition, in the order the old figure drew them.
    b_rows = []
    for marker in cmap["markers"]:
        code = marker["code"]
        row = a3_rows[code]
        arms = row["arms"]
        gain = row["contrasts"]["combined_minus_clinical"]
        if marker["x"] != arms["clinical"]["auroc"] or marker["y"] != arms["retinal"]["auroc"]:
            raise SystemExit(f"receipt marker of {code} differs from the A3 aggregate")
        if marker["abs_retinal_delta"] != abs(gain["delta"]):
            raise SystemExit(f"receipt marker size of {code} differs from the A3 aggregate")
        b_rows.append(
            {
                "condition_code": code,
                "condition": label[code],
                "family": FAMILY_LABEL[family[code]],
                "clinical_only_auroc": arms["clinical"]["auroc"],
                "clinical_only_ci95_low": arms["clinical"]["ci95"][0],
                "clinical_only_ci95_high": arms["clinical"]["ci95"][1],
                "retinal_only_auroc": arms["retinal"]["auroc"],
                "retinal_only_ci95_low": arms["retinal"]["ci95"][0],
                "retinal_only_ci95_high": arms["retinal"]["ci95"][1],
                "combined_auroc": arms["both"]["auroc"],
                "combined_ci95_low": arms["both"]["ci95"][0],
                "combined_ci95_high": arms["both"]["ci95"][1],
                "retina_added": gain["delta"],
                "retina_added_ci95_low": gain["ci95"][0],
                "retina_added_ci95_high": gain["ci95"][1],
                "retina_added_abs": marker["abs_retinal_delta"],
                "labeled_in_old_figure": code in labeled,
                # arms/clinical, arms/retinal, arms/both and contrasts/combined_minus_clinical of this row.
                **provenance(A3_FILE, f"rows/{a3_index[code]}"),
            }
        )
    if len(b_rows) != 26 or len({r["condition_code"] for r in b_rows}) != 26:
        raise SystemExit("panel b does not hold 26 distinct conditions")
    fig2_b = pd.DataFrame(b_rows)

    # Panel b table, mean paired gain over the 26 conditions from adding each modality.
    table = receipt["macro_table_values"]
    n_conditions = a3["parameters"]["endpoint_count"]
    table_rows = []
    for spec in CONTRASTS:
        row_label, delta, ci = table[spec["table_row"]]
        macro = a3["macro"]["contrasts"][spec["contrast"]]
        if delta != macro["delta"] or list(ci) != list(macro["ci95"]):
            raise SystemExit(f"table row {row_label} differs between receipt and A3 aggregate")
        spec["modality_added"] = row_label
        table_rows.append(
            {
                "modality_added": row_label,
                "contrast": spec["contrast"],
                "n_conditions": n_conditions,
                "mean_paired_auroc_difference": macro["delta"],
                "ci95_low": macro["ci95"][0],
                "ci95_high": macro["ci95"][1],
                **provenance(A3_FILE, f"macro/contrasts/{spec['contrast']}"),
            }
        )
    fig2_b_table = pd.DataFrame(table_rows)

    # Macro AUROC of the three input settings. Quoted in the Results next to Fig. 2b,
    # not drawn in the old figure.
    macro_rows = []
    for arm in ARM_ORDER:
        value = a3["macro"]["arms"][arm]
        macro_rows.append(
            {
                "inputs": ARM_LABEL[arm],
                "arm": arm,
                "n_conditions": n_conditions,
                "macro_auroc": value["auroc"],
                "ci95_low": value["ci95"][0],
                "ci95_high": value["ci95"][1],
                **provenance(A3_FILE, f"macro/arms/{arm}"),
            }
        )
    fig2_macro = pd.DataFrame(macro_rows)

    # Panel c, one row per condition point in each of the two plots, in the old
    # drawing order (family, then ascending difference within the family).
    c_rows = []
    for spec in CONTRASTS:
        seen = {name: 0 for name in FAMILY_ORDER}
        for point in receipt["panels"][spec["receipt_panel"]]["points"]:
            code = point["code"]
            value = a3_rows[code]["contrasts"][spec["contrast"]]
            if point["delta"] != value["delta"]:
                raise SystemExit(f"receipt point of {code} differs from the A3 aggregate")
            seen[point["group"]] += 1
            c_rows.append(
                {
                    "modality_added": spec["modality_added"],
                    "contrast": spec["contrast"],
                    "family": FAMILY_LABEL[point["group"]],
                    "condition_code": code,
                    "condition": label[code],
                    "rank_in_family": seen[point["group"]],
                    "auroc_difference": value["delta"],
                    "ci95_low": value["ci95"][0],
                    "ci95_high": value["ci95"][1],
                    **provenance(A3_FILE, f"rows/{a3_index[code]}/contrasts/{spec['contrast']}"),
                }
            )
    if len(c_rows) != 52:
        raise SystemExit("panel c does not hold 52 condition points")
    fig2_c = pd.DataFrame(c_rows)

    # Panel c, family mean and its 95% interval in each of the two plots.
    strip = locked["panels"]["b strip"]
    scol = {name: i for i, name in enumerate(strip["columns"])}
    strip_rows = {row[scol["group"]]: row for row in strip["rows"]}
    mean_rows = []
    for spec in CONTRASTS:
        summaries = receipt["category_summaries"][spec["receipt_summary"]]
        if summaries != receipt["panels"][spec["receipt_panel"]]["category_summaries"]:
            raise SystemExit("family summaries differ inside the receipt")
        for name in FAMILY_ORDER:
            summary = summaries[name]
            if spec["contrast"] == "combined_minus_clinical":
                old = strip_rows[name]
                same = (
                    old[scol["macro_difference"]] == summary["mean"]
                    and old[scol["ci95_low"]] == summary["ci"][0]
                    and old[scol["ci95_high"]] == summary["ci"][1]
                    and old[scol["conditions"]] == summary["count"]
                )
                if not same:
                    raise SystemExit(f"family mean of {name} differs between locked file and receipt")
            mean_rows.append(
                {
                    "modality_added": spec["modality_added"],
                    "contrast": spec["contrast"],
                    "family": FAMILY_LABEL[name],
                    "n_conditions": summary["count"],
                    "mean_auroc_difference": summary["mean"],
                    "ci95_low": summary["ci"][0],
                    "ci95_high": summary["ci"][1],
                    **provenance(RECEIPT_FILE, f"category_summaries/{spec['receipt_summary']}/{name}"),
                }
            )
    fig2_c_mean = pd.DataFrame(mean_rows)

    OUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "fig2_b_condition_auroc.csv": fig2_b,
        "fig2_b_macro_gain_table.csv": fig2_b_table,
        "fig2_text_macro_auroc_by_input.csv": fig2_macro,
        "fig2_c_condition_difference.csv": fig2_c,
        "fig2_c_family_mean.csv": fig2_c_mean,
    }
    for name, frame in outputs.items():
        # pandas writes each float with its shortest exact repr, so nothing is rounded.
        frame.to_csv(OUT / name, index=False, lineterminator="\n")
        print(f"wrote {name}  {len(frame)} rows  {len(frame.columns)} columns")


if __name__ == "__main__":
    main()
