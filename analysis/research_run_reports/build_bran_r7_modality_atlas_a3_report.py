"""Aggregate-only renderer for the native R7 matched-route A3 atlas.

This module checks only the JSON outputs of the completed run and an
independent replay record. It never calls the source reader, model loader or
inference runner.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import textwrap
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/bran_r7_modality_atlas_a3_mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory


ROOT = Path(__file__).resolve().parent
ATTEMPT = ROOT / "BRAN_R7_MODALITY_ATLAS_A3_ATTEMPT1"
RECEIPT = ROOT / "BRAN_R7_MODALITY_ATLAS_A3_REPLAY.json"
OUT = ROOT / "BRAN_R7_MODALITY_ATLAS_A3_REPORT_2026-09-25"
ERROR = "bran_r7_modality_atlas_a3_report_failed"
RESULT_SCHEMA = "bran-r7-modality-atlas-a3-v1"
AGGREGATE_SCHEMA = "bran-r7-modality-atlas-a3-aggregate-v1"
PROTOCOL_SCHEMA = "bran-r7-modality-atlas-a3-protocol-v1"
REPORT_SCHEMA = "bran-r7-modality-atlas-a3-report-v1"
TABLE_SCHEMA = "bran-r7-modality-atlas-a3-table-v1"
ARMS = ("both", "clinical", "retinal")
CONTRASTS = ("combined_minus_clinical", "combined_minus_retinal")
NAMES = {
    "mh_a1c": "Elevated A1C", "mhoccur_amd": "Macular degeneration", "mhoccur_ca": "Cancer",
    "mhoccur_circ": "Circulation problems", "mhoccur_clsh": "High cholesterol",
    "mhoccur_cns": "Other neurological conditions", "mhoccur_cogn": "Mild cognitive impairment",
    "mhoccur_crt": "Cataracts", "mhoccur_cvdot": "Other heart issues", "mhoccur_ded": "Dry eye",
    "mhoccur_ear": "Hearing impairment", "mhoccur_fall": "Falls in prior year", "mhoccur_gi": "Digestive problems",
    "mhoccur_glc": "Glaucoma", "mhoccur_hbp": "High blood pressure", "mhoccur_lbp": "Low blood pressure",
    "mhoccur_mi": "Heart attack", "mhoccur_oa": "Osteoporosis", "mhoccur_obs": "Obesity",
    "mhoccur_plm": "Pulmonary problems", "mhoccur_ra": "Arthritis", "mhoccur_rnl": "Kidney problems",
    "mhoccur_strk": "Stroke", "mhoccur_ua": "Urinary problems", "mhterm_dm2": "Type II diabetes",
    "mhterm_predm": "Prediabetes",
}
ENDPOINT_NAMES = tuple(sorted(NAMES))
DISPLAY_ENDPOINTS = tuple(sorted(NAMES, key=NAMES.get))
FILES = (
    "aggregate_table.json", "RESULTS.md", "a3_modality_atlas.svg",
    "a3_modality_atlas.png", "a3_modality_atlas.pdf",
)
CODE = (
    "build_bran_r7_modality_atlas_a3_report.py",
    "test_build_bran_r7_modality_atlas_a3_report.py",
    "bran_r7_modality_atlas_a3.py",
    "run_bran_r7_modality_atlas_a3.py",
)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read(path: Path) -> Any:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 5_000_000)

    def unique(items):
        value = {}
        for key, item in items:
            require(key not in value)
            value[key] = item
        return value

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                      parse_constant=lambda _value: require(False))


def _json_safe(value: Any) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except Exception:
        raise ValueError(ERROR) from None


def _kernel_validate(value: dict[str, Any]) -> None:
    """Use the sealed A3 validator without importing its runner."""
    try:
        import bran_r7_modality_atlas_a3 as kernel
        validator = getattr(kernel, "validate_result")
    except Exception:
        raise ValueError(ERROR) from None
    try:
        validator(value)
    except Exception:
        raise ValueError(ERROR) from None


def _validate_ci(value: Any, low: float, high: float) -> None:
    require(type(value) is dict and set(value) == {"estimate", "ci95"})
    estimate = value["estimate"]
    interval = value["ci95"]
    require(type(estimate) in (int, float) and not isinstance(estimate, bool)
            and np.isfinite(float(estimate)))
    require(type(interval) is list and len(interval) == 2)
    require(all(type(item) in (int, float) and not isinstance(item, bool)
                and np.isfinite(float(item)) for item in interval))
    require(low <= float(estimate) <= high and low <= float(interval[0]) <= float(interval[1]) <= high)


def _validate_contrast(value: Any) -> None:
    require(type(value) is dict and set(value) == {"delta", "ci95"})
    delta = value["delta"]
    interval = value["ci95"]
    require(type(delta) in (int, float) and not isinstance(delta, bool)
            and np.isfinite(float(delta)) and -1.0 <= float(delta) <= 1.0)
    require(type(interval) is list and len(interval) == 2
            and all(type(item) in (int, float) and not isinstance(item, bool)
                    and np.isfinite(float(item)) and -1.0 <= float(item) <= 1.0 for item in interval)
            and interval[0] <= interval[1])


def _validate_coverage(value: Any) -> None:
    require(type(value) is dict)
    if value.get("status") == "withheld":
        require(set(value) == {"status"})
        return
    require(value.get("status") == "released" and set(value) == {"status", "supported", "total"})
    require(type(value["supported"]) is int and not isinstance(value["supported"], bool)
            and type(value["total"]) is int and not isinstance(value["total"], bool)
            and 0 <= value["supported"] <= value["total"])


def _validate_cell(cell: Any) -> None:
    require(type(cell) is dict and type(cell.get("status")) is str)
    if cell["status"] == "unsupported":
        require(set(cell) == {"status"})
        return
    require(cell["status"] == "supported" and set(cell) == {"status", "arms", "contrasts"})
    require(type(cell["arms"]) is dict and set(cell["arms"]) == set(ARMS))
    for arm in ARMS:
        value = cell["arms"][arm]
        require(type(value) is dict and set(value) == {"auroc", "ci95"})
        point = value["auroc"]
        require(type(point) in (int, float) and not isinstance(point, bool)
                and np.isfinite(float(point)) and 0.0 <= float(point) <= 1.0)
        interval = value["ci95"]
        require(type(interval) is list and len(interval) == 2
                and all(type(item) in (int, float) and not isinstance(item, bool)
                        and np.isfinite(float(item)) and 0.0 <= float(item) <= 1.0 for item in interval)
                and interval[0] <= interval[1])
    require(type(cell["contrasts"]) is dict and set(cell["contrasts"]) == set(CONTRASTS))
    for contrast in CONTRASTS:
        _validate_contrast(cell["contrasts"][contrast])
    require(abs(float(cell["contrasts"]["combined_minus_clinical"]["delta"])
                - (float(cell["arms"]["both"]["auroc"]) - float(cell["arms"]["clinical"]["auroc"]))) <= 1e-12)
    require(abs(float(cell["contrasts"]["combined_minus_retinal"]["delta"])
                - (float(cell["arms"]["both"]["auroc"]) - float(cell["arms"]["retinal"]["auroc"]))) <= 1e-12)


def _validate_screening(screening: Any) -> None:
    require(type(screening) is dict and set(screening) == {
        "complete_26_panel", "macro", "endpoints", "prediction_coverage", "matched_population_coverage",
    } and type(screening["complete_26_panel"]) is bool)
    require(type(screening["endpoints"]) is dict and set(screening["endpoints"]) == set(ENDPOINT_NAMES))
    for cell in screening["endpoints"].values():
        _validate_cell(cell)
    macro = screening["macro"]
    if screening["complete_26_panel"]:
        require(type(macro) is dict)
        _validate_cell(macro)
    else:
        require(macro is None)
    require(type(screening["prediction_coverage"]) is dict
            and set(screening["prediction_coverage"]) == set(ARMS))
    for value in screening["prediction_coverage"].values():
        _validate_coverage(value)
    _validate_coverage(screening["matched_population_coverage"])


def validate_result(value: Any) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "parameters", "endpoint_names", "screening", "flags",
    } and value["schema"] == RESULT_SCHEMA
            and value["status"] == "descriptive_posthoc_reused_development")
    require(type(value["parameters"]) is dict and type(value["endpoint_names"]) is list
            and value["endpoint_names"] == sorted(ENDPOINT_NAMES))
    require(type(value["flags"]) is dict and set(value["flags"]) == {
        "patient_level_output_emitted", "arrays_or_bootstrap_draws_emitted", "p_values_emitted",
        "significance_classification_emitted", "multiplicity_control_claim", "causal_attribution_claim",
        "external_validation_claim", "encoder_updated", "head_fitted", "new_confirmatory_test",
        "reused_development_population", "joint_availability_coverage_suppressed",
    })
    require(value["flags"]["patient_level_output_emitted"] is False
            and value["flags"]["arrays_or_bootstrap_draws_emitted"] is False
            and value["flags"]["p_values_emitted"] is False
            and value["flags"]["significance_classification_emitted"] is False
            and value["flags"]["multiplicity_control_claim"] is False
            and value["flags"]["causal_attribution_claim"] is False
            and value["flags"]["external_validation_claim"] is False
            and value["flags"]["encoder_updated"] is False
            and value["flags"]["head_fitted"] is False
            and value["flags"]["new_confirmatory_test"] is False
            and value["flags"]["reused_development_population"] is True
            and type(value["flags"]["joint_availability_coverage_suppressed"]) is bool)
    _json_safe(value["parameters"]); _json_safe(value["flags"])
    _validate_screening(value["screening"])
    screening = value["screening"]
    if value["flags"]["joint_availability_coverage_suppressed"]:
        require(all(item == {"status": "withheld"}
                    for item in screening["prediction_coverage"].values())
                and screening["matched_population_coverage"] == {"status": "withheld"})
    _kernel_validate(value)


def _safe_coverage(screening: dict[str, Any]) -> dict[str, Any]:
    return {
        "prediction_coverage": screening["prediction_coverage"],
        "matched_population_coverage": screening["matched_population_coverage"],
    }


def table_from_result(result: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    validate_result(result)
    screening = result["screening"]
    rows = []
    for endpoint in DISPLAY_ENDPOINTS:
        cell = screening["endpoints"][endpoint]
        if cell["status"] == "unsupported":
            rows.append({"endpoint": endpoint, "label": NAMES[endpoint], "status": "unsupported",
                         "arms": None, "contrasts": None})
        else:
            rows.append({"endpoint": endpoint, "label": NAMES[endpoint], "status": "supported",
                         "arms": cell["arms"], "contrasts": cell["contrasts"]})
    table = {
        "schema": TABLE_SCHEMA,
        "status": result["status"],
        "parameters": result["parameters"],
        "endpoint_names": list(sorted(ENDPOINT_NAMES)),
        "arm_order": list(ARMS),
        "contrast_order": list(CONTRASTS),
        "rows": rows,
        "macro": screening["macro"],
        "prediction_coverage": screening["prediction_coverage"],
        "matched_population_coverage": screening["matched_population_coverage"],
        "flags": result["flags"],
        "audit": audit,
        "patient_level_output_emitted": False,
    }
    validate_table(table)
    return table


def validate_table(table: Any) -> None:
    require(type(table) is dict and set(table) == {
        "schema", "status", "parameters", "endpoint_names", "arm_order", "contrast_order",
        "rows", "macro", "prediction_coverage", "matched_population_coverage", "flags", "audit",
        "patient_level_output_emitted",
    } and table["schema"] == TABLE_SCHEMA
            and table["status"] == "descriptive_posthoc_reused_development"
            and table["patient_level_output_emitted"] is False)
    require(table["endpoint_names"] == sorted(ENDPOINT_NAMES)
            and table["arm_order"] == list(ARMS) and table["contrast_order"] == list(CONTRASTS))
    require(type(table["parameters"]) is dict and type(table["flags"]) is dict
            and set(table["flags"]) == {
                "patient_level_output_emitted", "arrays_or_bootstrap_draws_emitted", "p_values_emitted",
                "significance_classification_emitted", "multiplicity_control_claim", "causal_attribution_claim",
                "external_validation_claim", "encoder_updated", "head_fitted", "new_confirmatory_test",
                "reused_development_population", "joint_availability_coverage_suppressed",
            })
    require(table["flags"]["patient_level_output_emitted"] is False
            and table["flags"]["arrays_or_bootstrap_draws_emitted"] is False
            and table["flags"]["p_values_emitted"] is False
            and table["flags"]["significance_classification_emitted"] is False
            and table["flags"]["multiplicity_control_claim"] is False
            and table["flags"]["causal_attribution_claim"] is False
            and table["flags"]["external_validation_claim"] is False
            and table["flags"]["encoder_updated"] is False
            and table["flags"]["head_fitted"] is False
            and table["flags"]["new_confirmatory_test"] is False
            and table["flags"]["reused_development_population"] is True
            and type(table["flags"]["joint_availability_coverage_suppressed"]) is bool)
    _json_safe(table["parameters"]); _json_safe(table["flags"])
    rows = table["rows"]
    require(type(rows) is list and len(rows) == len(DISPLAY_ENDPOINTS))
    require([row.get("endpoint") for row in rows] == list(DISPLAY_ENDPOINTS))
    for row in rows:
        require(type(row) is dict and set(row) == {"endpoint", "label", "status", "arms", "contrasts"}
                and row["label"] == NAMES[row["endpoint"]])
        if row["status"] == "unsupported":
            require(row["arms"] is None and row["contrasts"] is None)
        else:
            require(row["status"] == "supported")
            _validate_cell({"status": row["status"], "arms": row["arms"], "contrasts": row["contrasts"]})
    macro = table["macro"]
    if macro is None:
        require(not all(row["status"] == "supported" for row in rows))
    else:
        _validate_cell(macro)
        require(all(row["status"] == "supported" for row in rows))
    require(type(table["prediction_coverage"]) is dict
            and set(table["prediction_coverage"]) == set(ARMS))
    for value in table["prediction_coverage"].values():
        _validate_coverage(value)
    _validate_coverage(table["matched_population_coverage"])
    if table["flags"].get("joint_availability_coverage_suppressed"):
        require(all(item == {"status": "withheld"}
                    for item in table["prediction_coverage"].values())
                and table["matched_population_coverage"] == {"status": "withheld"})
    audit = table["audit"]
    require(type(audit) is dict and set(audit) == {
                "status", "protocol_sha256", "aggregate_sha256",
                "independent_source_inference_replay", "encoder_updated", "head_fitted",
                "patient_level_output_emitted",
            } and audit.get("status") == "aggregate_terminal_authenticated"
            and type(audit["protocol_sha256"]) is str and len(audit["protocol_sha256"]) == 64
            and set(audit["protocol_sha256"]) <= set("0123456789abcdef")
            and type(audit["aggregate_sha256"]) is str and len(audit["aggregate_sha256"]) == 64
            and set(audit["aggregate_sha256"]) <= set("0123456789abcdef")
            and audit.get("independent_source_inference_replay") is True
            and audit.get("encoder_updated") is False
            and audit.get("head_fitted") is False
            and audit.get("patient_level_output_emitted") is False)


def _fmt_ci(value: dict[str, Any], *, digits: int = 3) -> str:
    return f"{float(value['estimate']):.{digits}f} [{float(value['ci95'][0]):.{digits}f}, {float(value['ci95'][1]):.{digits}f}]"


def _fmt_delta(value: dict[str, Any], *, digits: int = 3) -> str:
    return f"{float(value['delta']):.{digits}f} [{float(value['ci95'][0]):.{digits}f}, {float(value['ci95'][1]):.{digits}f}]"


def _fmt_auc(value: dict[str, Any]) -> str:
    return f"{float(value['auroc']):.3f} [{float(value['ci95'][0]):.3f}, {float(value['ci95'][1]):.3f}]"


def _fmt_coverage(value: dict[str, Any]) -> str:
    if value["status"] == "withheld":
        return "withheld"
    total = value["total"]
    fraction = value["supported"] / total if total else 0.0
    return f"{value['supported']}/{total} ({fraction:.1%})"


def markdown(table: dict[str, Any]) -> bytes:
    validate_table(table)
    lines = [
        "# Native R7 matched-route modality atlas (A3)", "",
        "This is a post hoc descriptive atlas from the unchanged native R7 head. "
        "It compares combined, clinical-only and retinal-only routes on common available people for each endpoint; "
        "it is not a new native-version benchmark, fitted readout, confirmatory test or causal organ assignment.", "",
        "Clinical includes eligible blood and nonblood measurements plus typed age; it is not blood-only. "
        "All routes retain their normal typed-age contract.", "",
        "## Route and matched availability", "",
        "Coverage is separate from endpoint discrimination. Counts/coverage are released only after the full three-route "
        "availability-pattern privacy gate; withheld coverage does not mean zero availability.", "",
        "| Route | Available / denominator |", "|---|---:|",
        f"| Combined | {_fmt_coverage(table['prediction_coverage']['both'])} |",
        f"| Clinical-only | {_fmt_coverage(table['prediction_coverage']['clinical'])} |",
        f"| Retinal-only | {_fmt_coverage(table['prediction_coverage']['retinal'])} |",
        f"| All three routes matched | {_fmt_coverage(table['matched_population_coverage'])} |", "",
        "## All-endpoint AUROC and paired contrasts", "",
        "Values are point estimate [marginal unadjusted 95% interval]. Absolute route intervals and paired "
        "combined-minus-route intervals are separate quantities. No P values, stars, multiplicity labels or "
        "organ-attribution categories are reported.", "",
        "| Endpoint | Combined AUROC | Clinical-only AUROC | Retinal-only AUROC | Added retinal: combined − clinical | Added clinical: combined − retinal |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in table["rows"]:
        if row["status"] == "unsupported":
            lines.append(f"| {row['label']} | unsupported | unsupported | unsupported | unsupported | unsupported |")
        else:
            lines.append("| " + " | ".join([
                row["label"], _fmt_auc(row["arms"]["both"]), _fmt_auc(row["arms"]["clinical"]),
                _fmt_auc(row["arms"]["retinal"]), _fmt_delta(row["contrasts"]["combined_minus_clinical"]),
                _fmt_delta(row["contrasts"]["combined_minus_retinal"]),
            ]) + " |")
    lines += ["", "## Full-panel macro", ""]
    if table["macro"] is None:
        lines += ["Macro AUROC is unavailable because the complete 26-endpoint support condition was not met.", ""]
    else:
        macro = table["macro"]
        lines += ["Macro is the unweighted mean across all 26 supported endpoints; it is not the earlier native-version estimate.", "",
                  "| Route | AUROC |", "|---|---:|"]
        for arm in ARMS:
            lines.append(f"| {arm} | {_fmt_auc(macro['arms'][arm])} |")
        lines += ["", "| Paired contrast | Estimate [95% interval] |", "|---|---:|"]
        for contrast in CONTRASTS:
            lines.append(f"| {contrast} | {_fmt_delta(macro['contrasts'][contrast])} |")
        lines.append("")
    lines += [
        "## Interpretation limits", "",
        "- The same native R7 screening head is applied to each route; no encoder, readout, mask, calibration or model-selection step is added here.",
        "- The common-route population is endpoint-specific and can differ from marginal route populations. Availability is not equivalent to measurement of every field.",
        "- Intervals are marginal and unadjusted across 26 endpoints. They are descriptive and do not establish causal organ contribution, synergy, clinical utility or a validated subtype.",
        "- The reused development population is not a fresh confirmatory test. All negative, null and unsupported endpoints remain visible.",
        "- No blood-only route, FM comparison, native placeholder or native-version relabeling is included.", "",
    ]
    return "\n".join(lines).encode()


def figure(table: dict[str, Any], fmt: str) -> bytes:
    validate_table(table)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "svg.fonttype": "none", "svg.hashsalt": "bran-a3-r7"}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 13),
                                 gridspec_kw={"width_ratios": (1.15, 1.0, 1.0)})
        rows = table["rows"]
        y = np.arange(len(rows))
        matrix = np.full((len(rows), len(ARMS)), np.nan, dtype=float)
        for i, row in enumerate(rows):
            if row["status"] == "supported":
                matrix[i] = [row["arms"][arm]["auroc"] for arm in ARMS]
        masked = np.ma.masked_invalid(matrix)
        heat = axes[0]
        image = heat.imshow(masked, cmap="YlGnBu", vmin=0.4, vmax=1.0, aspect="auto")
        heat.set_facecolor("#edf0f1")
        heat.set_yticks(y, [row["label"] for row in rows], fontsize=8)
        heat.tick_params(axis="y", length=0)
        heat.set_xticks(range(3), ["Combined\n(both)", "Clinical\nonly", "Retinal\nonly"])
        heat.xaxis.tick_top(); heat.tick_params(axis="x", length=0, pad=8)
        for i, row in enumerate(rows):
            for j, arm in enumerate(ARMS):
                if row["status"] == "unsupported":
                    heat.text(j, i, "—", ha="center", va="center", color="#53636a", fontsize=9)
                else:
                    point = row["arms"][arm]["auroc"]
                    heat.text(j, i, f"{point:.3f}", ha="center", va="center",
                              color="white" if point > 0.76 else "#20333b", fontsize=8)
        for ax, contrast, title, color, other in (
            (axes[1], "combined_minus_clinical", "Added retinal information", "#147f79", "clinical"),
            (axes[2], "combined_minus_retinal", "Added clinical information", "#b87333", "retinal"),
        ):
            points = np.full(len(rows), np.nan, dtype=float)
            lows = np.full(len(rows), np.nan, dtype=float)
            highs = np.full(len(rows), np.nan, dtype=float)
            for i, row in enumerate(rows):
                if row["status"] == "supported":
                    cell = row["contrasts"][contrast]
                    points[i] = cell["delta"]; lows[i], highs[i] = cell["ci95"]
            for i in range(len(rows)):
                if np.isfinite(points[i]):
                    ax.hlines(i, lows[i], highs[i], color=color, lw=1.7)
                    ax.scatter(points[i], i, color=color, s=22, zorder=3)
                else:
                    ax.text(0.5, i, "—", transform=blended_transform_factory(ax.transAxes, ax.transData),
                            ha="center", va="center", color="#53636a", fontsize=9)
            interval_values = np.concatenate((lows, highs))
            finite = np.isfinite(interval_values)
            valid_intervals = interval_values[finite]
            low = float(np.min(np.concatenate((valid_intervals, [-0.02])))) - 0.015 if np.any(finite) else -0.05
            high = float(np.max(np.concatenate((valid_intervals, [0.02])))) + 0.015 if np.any(finite) else 0.05
            ax.axvline(0, color="#8c969b", lw=1)
            ax.set_ylim(len(rows) - 0.5, -0.5); ax.set_yticks(y, [])
            ax.set_xlim(min(low, -0.02), max(high, 0.02))
            ax.set_title(title, fontsize=12, fontweight="bold", pad=15)
            ax.set_xlabel(f"Combined − {other} AUROC\nPaired 95% CI", labelpad=8)
            ax.grid(axis="x", color="#e4e9eb", lw=0.7); ax.set_axisbelow(True)
        for ax in axes:
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.suptitle("Native R7 matched-route modality atlas", x=0.06, y=0.975,
                     ha="left", fontsize=19, fontweight="bold", color="#20333b")
        fig.text(0.06, 0.942, "26 recorded-condition endpoints · common available held-out people per endpoint · unadjusted descriptive intervals",
                 fontsize=11, color="#52616a")
        fig.subplots_adjust(left=0.25, right=0.98, top=0.87, bottom=0.14, wspace=0.22)
        cax = fig.add_axes([0.25, 0.095, 0.22, 0.013])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal")
        bar.set_label("AUROC point estimates; full absolute intervals in tables", fontsize=9)
        footnote = textwrap.fill(
            "Clinical includes eligible blood/nonblood measurements and typed age; all routes retain typed age. "
            "No P values, organ attribution, blood-only route or FM comparison.",
            width=125,
        )
        fig.text(0.06, 0.035, footnote,
                 fontsize=8.5, color="#52616a")
        stream = io.BytesIO()
        metadata = ({"Date": None} if fmt == "svg" else
                    {"CreationDate": None, "ModDate": None} if fmt == "pdf" else
                    {"Software": "bran-r7-modality-atlas-a3"})
        fig.savefig(stream, format=fmt, dpi=180, facecolor="white", metadata=metadata)
        plt.close(fig)
        return stream.getvalue()


def contents(table: dict[str, Any]) -> dict[str, bytes]:
    return {
        "aggregate_table.json": canonical(table),
        "RESULTS.md": markdown(table),
        "a3_modality_atlas.svg": figure(table, "svg"),
        "a3_modality_atlas.png": figure(table, "png"),
        "a3_modality_atlas.pdf": figure(table, "pdf"),
    }


def _validate_receipt(receipt: Any, protocol_pin: str, aggregate_pin: str) -> None:
    require(type(receipt) is dict and set(receipt) == {
        "status", "protocol_sha256", "aggregate_sha256",
        "independent_source_inference_replay", "encoder_updated", "head_fitted",
        "patient_level_output_emitted",
    } and receipt["status"] == "aggregate_terminal_authenticated"
            and receipt["protocol_sha256"] == protocol_pin
            and receipt["aggregate_sha256"] == aggregate_pin
            and receipt["independent_source_inference_replay"] is True
            and receipt["encoder_updated"] is False
            and receipt["head_fitted"] is False
            and receipt["patient_level_output_emitted"] is False)


def _code_closure(value: Any) -> dict[str, str]:
    found = {}
    if type(value) is dict:
        for key, item in value.items():
            if key == "code_sha256":
                require(type(item) is dict and bool(item))
                for name, pin in item.items():
                    require(type(name) is str and Path(name).name == name and name not in ("", ".", ".."))
                    require(type(pin) is str and len(pin) == 64 and set(pin) <= set("0123456789abcdef"))
                    require(sha(ROOT / name) == pin)
                    require(name not in found or found[name] == pin)
                    found[name] = pin
            else:
                nested = _code_closure(item)
                for name, pin in nested.items():
                    require(name not in found or found[name] == pin)
                    found[name] = pin
    return found


def authenticate(protocol_pin: str, aggregate_pin: str) -> tuple[dict[str, Any], dict[str, str]]:
    require(type(protocol_pin) is str and len(protocol_pin) == 64
            and type(aggregate_pin) is str and len(aggregate_pin) == 64)
    require(ATTEMPT.is_dir() and not ATTEMPT.is_symlink())
    terminal_name = "completed.json"
    require((ATTEMPT / terminal_name).is_file())
    require({path.name for path in ATTEMPT.iterdir()} ==
            {"protocol.json", "aggregate.json", "progress.json", terminal_name})
    require(all(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1 for path in ATTEMPT.iterdir()))
    protocol_path, aggregate_path = ATTEMPT / "protocol.json", ATTEMPT / "aggregate.json"
    require(sha(protocol_path) == protocol_pin and sha(aggregate_path) == aggregate_pin)
    protocol = read(protocol_path); aggregate = read(aggregate_path)
    terminal = read(ATTEMPT / terminal_name); progress = read(ATTEMPT / "progress.json")
    require(type(protocol) is dict and set(protocol) == {
        "schema", "binding", "parameters", "frozen_before_inference",
        "patient_level_output_emitted", "encoder_updated", "head_fitted",
    } and protocol["schema"] == PROTOCOL_SCHEMA
            and protocol["frozen_before_inference"] is True
            and protocol["patient_level_output_emitted"] is False
            and protocol["encoder_updated"] is False and protocol["head_fitted"] is False)
    binding = protocol["binding"]
    require(type(binding) is dict and set(binding) == {
        "i1_binding", "code_sha256", "encoder_updated", "head_fitted",
        "patient_level_output_emitted",
    } and type(binding["i1_binding"]) is dict and type(binding["code_sha256"]) is dict
            and binding["encoder_updated"] is False and binding["head_fitted"] is False
            and binding["patient_level_output_emitted"] is False)
    producer_code = _code_closure(binding)
    require(producer_code)
    require(type(aggregate) is dict and set(aggregate) == {
        "schema", "protocol_sha256", "report", "state_replay_equal", "aggregate_replay_equal",
        "native_head_identity_checked", "encoder_updated", "head_fitted", "patient_level_output_emitted",
    } and aggregate["schema"] == AGGREGATE_SCHEMA and aggregate["protocol_sha256"] == protocol_pin
            and aggregate["state_replay_equal"] is True and aggregate["aggregate_replay_equal"] is True
            and aggregate["native_head_identity_checked"] is True and aggregate["encoder_updated"] is False
            and aggregate["head_fitted"] is False and aggregate["patient_level_output_emitted"] is False)
    report = aggregate["report"]
    validate_result(report)
    require(protocol["parameters"] == report["parameters"])
    status = report["status"]
    require(terminal == {"status": "authenticated_completed", "protocol_sha256": protocol_pin,
                             "aggregate_sha256": aggregate_pin, "patient_level_output_emitted": False,
                             "encoder_updated": False, "head_fitted": False}
            and progress == {"phase": "completed", "fold": None,
                             "patient_level_output_emitted": False,
                             "encoder_updated": False, "head_fitted": False})
    receipt = read(RECEIPT)
    _validate_receipt(receipt, protocol_pin, aggregate_pin)
    audit = dict(receipt)
    table = table_from_result(report, audit)
    source = {"protocol_sha256": protocol_pin, "aggregate_sha256": aggregate_pin,
              "receipt_sha256": sha(RECEIPT), "producer_code_sha256": producer_code}
    return table, source


def build(protocol_pin: str, aggregate_pin: str, out: Path = OUT) -> dict[str, Any]:
    require(not out.exists() and not out.is_symlink())
    table, source = authenticate(protocol_pin, aggregate_pin)
    payload = contents(table)
    require(authenticate(protocol_pin, aggregate_pin) == (table, source))
    own_code = {name: sha(ROOT / name) for name in ("build_bran_r7_modality_atlas_a3_report.py",
                                                   "test_build_bran_r7_modality_atlas_a3_report.py")}
    out.mkdir(mode=0o700)
    for name, blob in payload.items():
        (out / name).write_bytes(blob)
    manifest = {
        "schema": "bran-r7-modality-atlas-a3-report-manifest-v1",
        "source": source, "code_sha256": own_code,
        "files_sha256": {name: sha(out / name) for name in FILES},
        "patient_level_output_emitted": False,
        "new_inference": False, "new_models_fitted": False, "new_bootstraps": False,
        "new_scientific_test": False,
    }
    (out / "manifest.json").write_bytes(canonical(manifest))
    return verify(out)


def verify(out: Path = OUT) -> dict[str, Any]:
    require(out.is_dir() and not out.is_symlink()
            and {path.name for path in out.iterdir()} == set(FILES) | {"manifest.json"})
    manifest = read(out / "manifest.json")
    source = manifest.get("source")
    require(type(source) is dict and type(source.get("protocol_sha256")) is str
            and type(source.get("aggregate_sha256")) is str)
    table, expected_source = authenticate(source["protocol_sha256"], source["aggregate_sha256"])
    expected_manifest = {
        "schema": "bran-r7-modality-atlas-a3-report-manifest-v1",
        "source": expected_source,
        "code_sha256": {name: sha(ROOT / name) for name in ("build_bran_r7_modality_atlas_a3_report.py",
                                                            "test_build_bran_r7_modality_atlas_a3_report.py")},
        "files_sha256": {name: sha(out / name) for name in FILES},
        "patient_level_output_emitted": False,
        "new_inference": False, "new_models_fitted": False, "new_bootstraps": False,
        "new_scientific_test": False,
    }
    require(manifest == expected_manifest)
    payload = contents(table)
    require(all((out / name).read_bytes() == blob for name, blob in payload.items()))
    return {"status": "aggregate_report_authenticated", "manifest_sha256": sha(out / "manifest.json"),
            "patient_level_output_emitted": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-sha256")
    parser.add_argument("--aggregate-sha256")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    try:
        value = verify() if args.verify else build(args.protocol_sha256, args.aggregate_sha256)
        print(json.dumps(value, sort_keys=True))
        return 0
    except BaseException:
        print(json.dumps({"status": "closed_failure", "patient_level_output_emitted": False}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
