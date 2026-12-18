"""Render the D123 marker interpretation aggregate after the saved-output audit."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
from types import MappingProxyType

import bran_liver_marker_interpretation_d123 as effect
import run_bran_liver_marker_d123 as clinical


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_LIVER_MARKER_D123_REPORT_V1"
REPORT_ADMITTED = False
SCHEMA = "bran-liver-marker-d123-report-v1"
ERROR = "bran_liver_marker_d123_report_invalid"
OUTPUTS = (
    "effects.tsv", "base_references.tsv", "clinical_reading.txt",
    "figure.svg", "figure.pdf", "figure.png",
)
_RECEIPTS = ("protocol.json", "aggregate.json", "completed.json", "audit.json")
_REPORT_CODE = (
    "report_bran_liver_marker_d123.py",
    "tests/test_report_bran_liver_marker_d123.py",
)
_FLAGS = {
    "patient_content_emitted": False,
    "encoder_updated": False,
    "prior_study_rerun": False,
}
_BRANCH_LABELS = {"bran": "BRAN profile", "raw": "Raw measurement control"}


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _hash_file(path: Path) -> str:
    path = Path(path)
    _require(path.is_file() and not path.is_symlink())
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered_effects(aggregate: object) -> MappingProxyType:
    _require(effect.validate_aggregate(aggregate))
    return MappingProxyType({slot: aggregate["effects"][slot]
                             for slot in effect.EFFECTS})


def _ordered_references(aggregate: object) -> MappingProxyType:
    _require(effect.validate_aggregate(aggregate))
    return MappingProxyType({slot: aggregate["base_references"][slot]
                             for slot in effect.BASE_REFERENCES})


def _format(value: object) -> str:
    return "" if value is None else format(value, ".17g")


def render_effects_tsv(aggregate: object) -> str:
    rows = _ordered_effects(aggregate)
    columns = (
        "slot", "branch", "model", "status", "reason",
        "estimate_log_coefficient", "ci_98_75_low_log", "ci_98_75_high_log",
        "estimate_percent_difference", "ci_98_75_low_percent_difference",
        "ci_98_75_high_percent_difference", "units", "n", "design_df",
        "p_unadjusted", "p_holm",
    )
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for slot in effect.EFFECTS:
        cell = rows[slot]
        branch = slot.split("_", 1)[0]
        is_extended = slot.endswith("extended")
        if is_extended:
            log_estimate = cell["log_coefficient"]
            log_low = cell["ci98_75_low_log"]
            log_high = cell["ci98_75_high_log"]
            percent = cell["percent_difference"]
            percent_low = cell["ci98_75_low_percent_difference"]
            percent_high = cell["ci98_75_high_percent_difference"]
            units = ("log kPa coefficient per original J profile SD and percent difference in "
                     "conditional geometric mean stiffness per original J profile SD")
            model = "extended marker context"
        else:
            log_estimate = cell["log_coefficient_change"]
            log_low = cell["ci98_75_low_log_change"]
            log_high = cell["ci98_75_high_log_change"]
            percent = percent_low = percent_high = None
            units = "change in log kPa coefficient per original J profile SD"
            model = "paired extended minus base context"
        writer.writerow({
            "slot": slot,
            "branch": _BRANCH_LABELS[branch],
            "model": model,
            "status": cell["status"],
            "reason": cell["reason"] or "",
            "estimate_log_coefficient": _format(log_estimate),
            "ci_98_75_low_log": _format(log_low),
            "ci_98_75_high_log": _format(log_high),
            "estimate_percent_difference": _format(percent),
            "ci_98_75_low_percent_difference": _format(percent_low),
            "ci_98_75_high_percent_difference": _format(percent_high),
            "units": units,
            "n": "" if cell["n"] is None else cell["n"],
            "design_df": "" if cell["df"] is None else cell["df"],
            "p_unadjusted": _format(cell["p_unadjusted"])
            if cell["status"] == "supported" else "",
            "p_holm": _format(cell["p_holm"])
            if cell["status"] == "supported" else "",
        })
    text = output.getvalue()
    _require(len(list(csv.DictReader(text.splitlines(), delimiter="\t"))) == 4)
    return text


def render_base_references_tsv(aggregate: object) -> str:
    references = _ordered_references(aggregate)
    columns = ("slot", "branch", "model", "available", "point_log_coefficient",
               "point_percent_difference", "units")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for slot in effect.BASE_REFERENCES:
        branch = slot.split("_", 1)[0]
        cell = references[slot]
        writer.writerow({
            "slot": slot,
            "branch": _BRANCH_LABELS[branch],
            "model": "base context on common L domain",
            "available": str(cell["available"]).lower(),
            "point_log_coefficient": _format(cell["log_coefficient"]),
            "point_percent_difference": _format(cell["percent_difference"]),
            "units": ("log kPa coefficient per original J profile SD and percent difference in "
                      "conditional geometric mean stiffness per original J profile SD"),
        })
    text = output.getvalue()
    _require(len(list(csv.DictReader(text.splitlines(), delimiter="\t"))) == 2)
    header = tuple(text.splitlines()[0].split("\t"))
    _require(header == columns and not any(name.startswith("ci_") or name.startswith("p_")
             for name in header))
    return text


def _axis_bounds(values: list[float]) -> tuple[float, float]:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return -1.0, 1.0
    low = min(0.0, *finite)
    high = max(0.0, *finite)
    span = high - low
    pad = span * 0.16 if span > 0 else max(1.0, abs(low), abs(high)) * 0.08
    return low - pad, high + pad


def _assert_text_inside_canvas(figure: object) -> None:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    artists = list(figure.texts)
    for axis in figure.axes:
        artists.extend(axis.texts)
        artists.extend(axis.get_yticklabels())
        artists.extend(axis.get_xticklabels())
        artists.extend((axis.xaxis.label, axis.yaxis.label, axis.title))
    for legend in figure.legends:
        artists.extend(legend.get_texts())
    for artist in artists:
        if not artist.get_visible() or not artist.get_text():
            continue
        bounds = artist.get_window_extent(renderer=renderer)
        _require(bounds.x0 >= canvas.x0 - 1.5 and bounds.y0 >= canvas.y0 - 1.5
                 and bounds.x1 <= canvas.x1 + 1.5 and bounds.y1 <= canvas.y1 + 1.5)


def _assert_no_interpanel_overlap(figure: object, left_axis: object,
                                  right_axis: object) -> None:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    left_edge = left_axis.get_window_extent(renderer=renderer).x1
    for label in right_axis.get_yticklabels():
        if label.get_visible() and label.get_text():
            _require(label.get_window_extent(renderer=renderer).x0 >= left_edge + 2.0)


def _assert_top_band_clearance(figure: object) -> None:
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    _require(len(figure.legends) == 1 and figure._suptitle is not None)
    legend_bounds = figure.legends[0].get_window_extent(renderer=renderer)
    title_bounds = [axis.title.get_window_extent(renderer=renderer) for axis in figure.axes]
    suptitle_bounds = figure._suptitle.get_window_extent(renderer=renderer)
    _require(legend_bounds.y0 >= max(bounds.y1 for bounds in title_bounds) + 4.0
             and suptitle_bounds.y0 >= legend_bounds.y1 + 4.0)


def render_figure(aggregate: object) -> tuple[bytes, bytes, bytes]:
    effects = _ordered_effects(aggregate)
    references = _ordered_references(aggregate)
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    colors = {"bran": "#176b87", "raw": "#7a8793"}
    panel_a_values: list[float] = []
    panel_b_values: list[float] = []
    for branch in effect.BRANCHES:
        base = references[f"{branch}_base"]
        extended = effects[f"{branch}_extended"]
        change = effects[f"{branch}_change"]
        if base["available"]:
            panel_a_values.append(base["percent_difference"])
        if extended["status"] == "supported":
            panel_a_values.extend((extended["ci98_75_low_percent_difference"],
                                   extended["ci98_75_high_percent_difference"]))
        if change["status"] == "supported":
            panel_b_values.extend((change["ci98_75_low_log_change"],
                                   change["ci98_75_high_log_change"]))

    with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        figure = Figure(figsize=(13.0, 7.5))
        FigureCanvasAgg(figure)
        left_axis, right_axis = figure.subplots(1, 2, gridspec_kw={"width_ratios": (1, 1)})
        figure.subplots_adjust(left=0.20, right=0.90, bottom=0.30, top=0.77, wspace=0.75)
        y_positions = {"bran": 0, "raw": 1}

        left_axis.set_title("Common L stiffness coefficients", loc="left", pad=12)
        left_axis.text(0.01, 0.99, "A", transform=left_axis.transAxes,
                       fontsize=10, fontweight="bold", va="top")
        left_axis.set_xlabel("Percent difference in conditional geometric mean stiffness\nper original J profile SD",
                             labelpad=9)
        left_axis.set_yticks((0, 1), (_BRANCH_LABELS["bran"], _BRANCH_LABELS["raw"]))
        left_axis.set_ylim(1.5, -0.5)
        left_axis.set_xlim(*_axis_bounds(panel_a_values))
        left_axis.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        left_axis.axvline(0.0, color="#555555", linewidth=0.9, zorder=1)
        left_axis.grid(axis="x", color="#d9dee5", linewidth=0.65, zorder=0)

        right_axis.set_title("Paired coefficient changes", loc="left", pad=12)
        right_axis.text(0.01, 0.99, "B", transform=right_axis.transAxes,
                        fontsize=10, fontweight="bold", va="top")
        right_axis.set_xlabel("Extended minus base coefficient change\non log kPa scale per original J profile SD",
                              labelpad=9)
        right_axis.set_yticks((0, 1), (_BRANCH_LABELS["bran"], _BRANCH_LABELS["raw"]))
        right_axis.set_ylim(1.5, -0.5)
        right_axis.set_xlim(*_axis_bounds(panel_b_values))
        right_axis.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
        right_axis.axvline(0.0, color="#555555", linewidth=0.9, zorder=1)
        right_axis.grid(axis="x", color="#d9dee5", linewidth=0.65, zorder=0)

        for branch, y in y_positions.items():
            color = colors[branch]
            base = references[f"{branch}_base"]
            extended = effects[f"{branch}_extended"]
            change = effects[f"{branch}_change"]
            if base["available"]:
                left_axis.plot(base["percent_difference"], y, marker="o", linestyle="none",
                               markerfacecolor="white", markeredgecolor=color,
                               markersize=6.5, markeredgewidth=1.4, zorder=3)
            if extended["status"] == "supported":
                estimate = extended["percent_difference"]
                low = extended["ci98_75_low_percent_difference"]
                high = extended["ci98_75_high_percent_difference"]
                left_axis.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]],
                                   fmt="o", color=color, capsize=4, zorder=2)
            else:
                label = (extended["reason"] or "unsupported").replace("_", " ")
                left_axis.text(0.02, y, f"Not estimated, {label}",
                               transform=left_axis.get_yaxis_transform(), va="center", fontsize=8)
            if change["status"] == "supported":
                estimate = change["log_coefficient_change"]
                low = change["ci98_75_low_log_change"]
                high = change["ci98_75_high_log_change"]
                right_axis.errorbar(estimate, y, xerr=[[estimate - low], [high - estimate]],
                                    fmt="o", color=color, capsize=4, zorder=2)
            else:
                label = (change["reason"] or "unsupported").replace("_", " ")
                right_axis.text(0.02, y, f"Not estimated, {label}",
                                transform=right_axis.get_yaxis_transform(), va="center", fontsize=8)

        handles = (
            Line2D([], [], marker="o", linestyle="none", markerfacecolor="white",
                   markeredgecolor="#333333", label="Base context point only"),
            Line2D([], [], marker="o", linestyle="-", color="#333333",
                   label="Extended context with 98.75% interval"),
        )
        figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.885),
                      ncol=2, frameon=False, fontsize=8.5)
        figure.suptitle("Liver stiffness after familiar-marker adjustment", y=0.975, fontsize=14)
        figure.text(0.5, 0.16,
                    "Common L includes the original eligible L domain with observed positive platelets, albumin, and bilirubin.",
                    ha="center", fontsize=8.2)
        figure.text(0.5, 0.125,
                    "Extended context adds log platelet, log albumin, log bilirubin, and each square for six terms.",
                    ha="center", fontsize=8.2)
        figure.text(0.5, 0.09,
                    "Directions were reconstructed on the original eligible J domain, not refit in L.",
                    ha="center", fontsize=8.2)
        figure.text(0.5, 0.055,
                    "Intervals condition on the reconstructed direction and fixed assay harmonization. Holm spans four positions.",
                    ha="center", fontsize=8.2)
        figure.text(0.5, 0.015,
                    "This post-result analysis does not correct prior exploration or establish causality, subtype, or clinical utility.",
                    ha="center", fontsize=8.2)
        _assert_no_interpanel_overlap(figure, left_axis, right_axis)
        _assert_top_band_clearance(figure)
        _assert_text_inside_canvas(figure)

        svg_stream, pdf_stream, png_stream = io.BytesIO(), io.BytesIO(), io.BytesIO()
        figure.savefig(svg_stream, format="svg", metadata={"Date": None})
        figure.savefig(pdf_stream, format="pdf", metadata={"CreationDate": None, "ModDate": None})
        figure.savefig(png_stream, format="png", dpi=160)
    return svg_stream.getvalue(), pdf_stream.getvalue(), png_stream.getvalue()


def _branch_movement(aggregate: object, branch: str) -> str:
    base = aggregate["base_references"][f"{branch}_base"]
    extended = aggregate["effects"][f"{branch}_extended"]
    if not base["available"] or extended["status"] != "supported":
        return f"For the {_BRANCH_LABELS[branch]}, movement toward or away from zero cannot be assessed because a required point estimate is unavailable."
    before, after = base["log_coefficient"], extended["log_coefficient"]
    if math.isclose(before, after, rel_tol=0.0, abs_tol=1e-12):
        movement = "The point coefficient was unchanged"
    elif abs(after) < abs(before):
        movement = "The point coefficient moved toward zero"
    else:
        movement = "The point coefficient moved away from zero"
    return f"{movement} for the {_BRANCH_LABELS[branch]} after adding the six fixed log-marker terms."


def clinical_reading(aggregate: object) -> str:
    rows = _ordered_effects(aggregate)
    references = _ordered_references(aggregate)

    def describe(slot: str) -> str:
        cell = rows[slot]
        branch = slot.split("_", 1)[0]
        label = _BRANCH_LABELS[branch]
        if slot.endswith("extended"):
            if cell["status"] != "supported":
                return (f"The extended-context coefficient for the {label} was unsupported because of "
                        f"{cell['reason'].replace('_', ' ')}. No coefficient or interval is reported.")
            return (
                f"The extended-context coefficient for the {label} was {cell['percent_difference']:.4g} "
                f"percent difference in conditional geometric mean stiffness per original J profile SD. "
                f"Its conditional 98.75% t interval was {cell['ci98_75_low_percent_difference']:.4g} "
                f"to {cell['ci98_75_high_percent_difference']:.4g} percent, with Holm adjusted p "
                f"{cell['p_holm']:.4g}. The log coefficient was {cell['log_coefficient']:.5g} "
                f"with interval {cell['ci98_75_low_log']:.5g} to {cell['ci98_75_high_log']:.5g}.")
        if cell["status"] != "supported":
            return (f"The paired extended-minus-base coefficient change for the {label} was unsupported because of "
                    f"{cell['reason'].replace('_', ' ')}. No change estimate or interval is reported.")
        return (
            f"The paired extended-minus-base change for the {label} was {cell['log_coefficient_change']:.5g} "
            f"log kPa coefficient units per original J profile SD, with conditional 98.75% t interval "
            f"{cell['ci98_75_low_log_change']:.5g} to {cell['ci98_75_high_log_change']:.5g} and Holm "
            f"adjusted p {cell['p_holm']:.4g}.")

    base_lines = []
    for branch in effect.BRANCHES:
        reference = references[f"{branch}_base"]
        if reference["available"]:
            base_lines.append(
                f"The base-context reference for the {_BRANCH_LABELS[branch]} was "
                f"{reference['percent_difference']:.4g} percent difference in conditional geometric "
                "mean stiffness per original J profile SD. This is a point estimate without an interval "
                "or p value and is not the original all-eligible D121 estimate.")
        else:
            base_lines.append(
                f"The base-context point reference for the {_BRANCH_LABELS[branch]} was unavailable.")

    interpretation = (
        "This post-result analysis asks whether the previously retained profile association remains after "
        "adding log platelet count, log albumin, log total bilirubin, and the square of each term. These six "
        "fixed terms test the specified familiar-marker explanation. "
        "It uses the selected common L subpopulation with all three observed positive markers. The fixed "
        "directions were reconstructed from the original eligible J domain because D121 did not archive "
        "attachment or score bytes. No claim of byte identity to a missing attachment hash is made. The "
        "two extended coefficients and two paired changes form one four-position Holm family. The base "
        "references are descriptive only. Intervals condition on the reconstructed J directions and fixed "
        "assay harmonization and omit direction-learning and calibration uncertainty. This family does not "
        "correct the preceding exploratory program. Attenuation would be compatible with this measured-marker "
        "explanation under these model forms, while persistence means only that these terms did not "
        "account for the association. Neither result establishes mediation, causation, fibrosis specificity, "
        "a novel subtype, or clinical utility. The raw profile is contextual and the analysis is not a tested "
        "head-to-head superiority comparison.")
    return (" ".join(describe(slot) for slot in effect.EFFECTS) + "\n\n"
            + " ".join(base_lines) + "\n\n"
            + " ".join(_branch_movement(aggregate, branch) for branch in effect.BRANCHES)
            + "\n\n" + interpretation + "\n")


def build_artifacts(aggregate: object) -> MappingProxyType:
    _ordered_effects(aggregate)
    _ordered_references(aggregate)
    svg, pdf, png = render_figure(aggregate)
    artifacts = {
        "effects.tsv": render_effects_tsv(aggregate).encode("utf-8"),
        "base_references.tsv": render_base_references_tsv(aggregate).encode("utf-8"),
        "clinical_reading.txt": clinical_reading(aggregate).encode("utf-8"),
        "figure.svg": svg,
        "figure.pdf": pdf,
        "figure.png": png,
    }
    _require(tuple(artifacts) == OUTPUTS
             and all(type(content) is bytes for content in artifacts.values()))
    return MappingProxyType(artifacts)


def _validate_saved(saved: object) -> tuple[dict, dict, dict]:
    _require(type(saved) is dict and set(saved) == {"protocol", "aggregate", "pins", "audit"})
    protocol, aggregate, pins, audit = (saved[name] for name in ("protocol", "aggregate", "pins", "audit"))
    _require(type(protocol) is dict and type(aggregate) is dict
             and type(pins) is dict and type(audit) is dict)
    _require(set(pins) == set(_RECEIPTS) and all(_hex(value) for value in pins.values()))
    _require(set(protocol) == {
                 "schema", "status", "contract_sha256", "admission_sha256", "code_sha256",
                 "d123_source_receipts", "d123_source_support", "d121_source_receipts",
                 "d121_clinical_receipts", "d121_cache_sha256", "d121_model_receipts",
                 "r7_fold4", *_FLAGS,
             }
             and protocol.get("schema") == clinical.SCHEMA + "-protocol"
             and protocol.get("status") == "frozen_before_inference"
             and protocol.get("contract_sha256") == clinical.rt.CONTRACT_SHA256
             and _hex(protocol.get("admission_sha256"))
             and type(protocol.get("code_sha256")) is dict
             and protocol["code_sha256"]
             and all(type(name) is str and _hex(value)
                     for name, value in protocol["code_sha256"].items())
             and type(protocol.get("d123_source_support")) is dict
             and protocol.get("d123_source_support") == {"primary": True}
             and type(protocol["d123_source_support"].get("primary")) is bool
             and _hex(protocol.get("d121_cache_sha256"))
             and type(protocol.get("r7_fold4")) is dict
             and protocol["r7_fold4"].get("fold") == 4
             and _hex(protocol["r7_fold4"].get("checkpoint_sha256"))
             and all(protocol.get(name) is value for name, value in _FLAGS.items()))
    for name in ("d123_source_receipts", "d121_source_receipts", "d121_clinical_receipts",
                 "d121_model_receipts"):
        _require(type(protocol.get(name)) is dict and protocol[name]
                 and all(type(key) is str and _hex(value)
                         for key, value in protocol[name].items()))
    _require(type(protocol["r7_fold4"].get("binding")) is dict)
    _require(set(aggregate) == {
        "schema", "protocol_sha256", "analysis", "exact_private_replay",
        "cache_decoded_for_inference", "model_loaded_for_inference", *_FLAGS,
    } and aggregate["schema"] == clinical.SCHEMA + "-aggregate"
       and aggregate["protocol_sha256"] == pins["protocol.json"]
       and aggregate["exact_private_replay"] is True
       and aggregate["cache_decoded_for_inference"] is True
       and aggregate["model_loaded_for_inference"] is True
       and all(aggregate.get(name) is value for name, value in _FLAGS.items())
       and effect.validate_aggregate(aggregate["analysis"]))
    expected_receipts = {name: pins[name] for name in ("protocol.json", "aggregate.json", "completed.json")}
    _require(set(audit) == {
                 "schema", "status", "receipts", "d123_source_receipts",
                 "d121_source_receipts", "d121_clinical_receipts", "d121_cache_sha256",
                 "r7_fold4_checkpoint_sha256", "source_and_code_bindings_verified",
                 "model_loaded", "cache_decoded", *_FLAGS,
             }
             and audit.get("schema") == clinical.SCHEMA + "-audit"
             and audit.get("status") == "saved_bytes_verified"
             and audit.get("receipts") == expected_receipts
             and audit.get("d123_source_receipts") == protocol["d123_source_receipts"]
             and audit.get("d121_source_receipts") == protocol["d121_source_receipts"]
             and audit.get("d121_clinical_receipts") == protocol["d121_clinical_receipts"]
             and audit.get("d121_cache_sha256") == protocol["d121_cache_sha256"]
             and audit.get("r7_fold4_checkpoint_sha256") == protocol["r7_fold4"]["checkpoint_sha256"]
             and audit.get("source_and_code_bindings_verified") is True
             and audit.get("model_loaded") is False
             and audit.get("cache_decoded") is False
             and all(audit.get(name) is value for name, value in _FLAGS.items()))
    return protocol, aggregate, pins


def _report_code_hashes() -> dict[str, str]:
    return {name: _hash_file(ROOT / name) for name in _REPORT_CODE}


def _manifest_base(saved: object, report_code: dict[str, str]) -> dict:
    protocol, aggregate, pins = _validate_saved(saved)
    _require(type(report_code) is dict and set(report_code) == set(_REPORT_CODE)
             and all(_hex(value) for value in report_code.values()))
    return {
        "schema": SCHEMA + "-manifest",
        "status": "report_completed",
        "report_version": "bran-liver-marker-d123-report-v1",
        "clinical_receipt_sha256": dict(pins),
        "source_receipt_sha256": dict(protocol["d123_source_receipts"]),
        "d121_source_receipt_sha256": dict(protocol["d121_source_receipts"]),
        "d121_clinical_receipt_sha256": dict(protocol["d121_clinical_receipts"]),
        "d121_model_receipt_sha256": dict(protocol["d121_model_receipts"]),
        "d121_cache_sha256": protocol["d121_cache_sha256"],
        "r7_fold4_checkpoint_sha256": protocol["r7_fold4"]["checkpoint_sha256"],
        "scientific_contract_sha256": protocol["contract_sha256"],
        "clinical_admission_sha256": protocol["admission_sha256"],
        "clinical_code_sha256": dict(protocol["code_sha256"]),
        "report_code_sha256": dict(report_code),
        "effect_schema": aggregate["analysis"]["schema"],
        "effect_slots": list(effect.EFFECTS),
        "base_reference_slots": list(effect.BASE_REFERENCES),
        "source_projection_reopened": False,
        "private_cache_decoded_by_report": False,
        "model_loaded_by_report": False,
        "patient_content_emitted": False,
        "manifest_excluded_from_its_own_output_hashes": True,
    }


def _write_new(path: Path, content: bytes) -> None:
    _require(type(content) is bytes and path.parent.is_dir() and not path.parent.is_symlink()
             and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def write_bundle(output: Path, artifacts: MappingProxyType, manifest: dict) -> dict:
    output = Path(output)
    _require(type(artifacts) is type(MappingProxyType({})) and tuple(artifacts) == OUTPUTS
             and type(manifest) is dict and manifest.get("schema") == SCHEMA + "-manifest")
    _require(output.parent.is_dir() and not output.parent.is_symlink()
             and not output.exists() and not output.is_symlink())
    output.mkdir(mode=0o700)
    os.chmod(output, 0o700)
    for name in OUTPUTS:
        _write_new(output / name, artifacts[name])
    output_hashes = {name: _hash_file(output / name) for name in OUTPUTS}
    final_manifest = dict(manifest)
    final_manifest["output_sha256"] = output_hashes
    content = (json.dumps(final_manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    _write_new(output / "manifest.json", content)
    return {"status": "report_completed", "output": output.name,
            "output_sha256": output_hashes, "patient_content_emitted": False}


def run() -> dict:
    _require(REPORT_ADMITTED is True)
    try:
        with clinical.rt.quiet_lock():
            saved = clinical.authenticate_saved(require_audit=True)
            _protocol, aggregate, _pins = _validate_saved(saved)
            artifacts = build_artifacts(aggregate["analysis"])
            manifest = _manifest_base(saved, _report_code_hashes())
            return write_bundle(OUT, artifacts, manifest)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def main() -> int:
    if REPORT_ADMITTED is not True:
        print(json.dumps({"status": "report_disabled", "patient_content_emitted": False},
                         sort_keys=True))
        return 2
    try:
        result = run()
    except Exception:
        print(json.dumps({"status": "report_failed", "patient_content_emitted": False},
                         sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
