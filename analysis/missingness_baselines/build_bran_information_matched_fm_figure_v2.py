"""Figures for the BRAN fixed-probe benchmark, drawn from its aggregate results.

The benchmark runner does the computation and checks the source file hashes.
This module only draws figures. It takes the aggregate and the runner's audit
record (``receipt``), validates both, and plots aggregate macro AUROC
results. It never loads a protocol, data file, embedding, model or
patient-level record.

``build_verified`` expects ``receipt`` to hold three digests,
``protocol_sha256``, ``aggregate_sha256`` and ``audit_sha256``. The first
two are checked against the aggregate. The audit digest is passed in by the
caller because the audit files are not opened here. The aggregate digest uses
the same canonical JSON rules as the benchmark runner, so an aggregate changed
in memory is rejected.

The output directory must not already exist. A successful build creates seven
files in it, SVG, PDF and PNG versions of the absolute macro AUROC figure and
of the paired-difference figure, and a manifest. No probability-average
control is accepted or plotted.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import textwrap
from typing import Any, Mapping

import matplotlib

# Select a non-interactive backend before importing pyplot, so the builder
# also runs in a terminal or CI process with no display server.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import patches

import bran_information_matched_fm_v2 as bench


OUTPUT_FILES = (
    "macro_auroc.svg",
    "macro_auroc.pdf",
    "macro_auroc.png",
    "paired_difference.svg",
    "paired_difference.pdf",
    "paired_difference.png",
    "manifest.json",
)

BRAN_TEAL = "#0F766E"
BLOOD_ORANGE = "#C2410C"
SLATE = "#64748B"
INK = "#172033"
GRID = "#D9E0E7"
WHITE = "#FFFFFF"

_DISPLAY_NAMES = {
    "bran_combined_state": "BRAN combined state",
    "bran_clinical_state": "BRAN clinical state",
    "bran_retinal_state": "BRAN retinal state",
    "retfound_green_age": "RETFound green + age",
    "visionfm_last4_age": "VisionFM last4 + age",
    "dinov3_generic_age": "DINOv3 generic + age",
    "retfound_green_clinical_age": "RETFound green + clinical + age",
    "visionfm_last4_clinical_age": "VisionFM last4 + clinical + age",
    "dinov3_generic_clinical_age": "DINOv3 generic + clinical + age",
    "labrador_clinical_age": "Labrador clinical + age",
    "labrador_clinical_retinal_age": "Labrador clinical + retinal + age",
    "blood_age": "Blood + age",
    "raw_clinical_age": "Raw clinical + age",
    "raw_clinical_retinal_age": "Raw clinical + retinal + age",
}


def _require(condition: bool, message: str) -> None:
    """Raise the benchmark's validation error for a figure check that fails."""

    bench.require(condition, message)


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_name(arm: str) -> str:
    # This fallback is not used for a valid aggregate (bench.validate_result
    # fixes the arm set), but lets the helper be called on its own.
    return _DISPLAY_NAMES.get(arm, arm.replace("_", " "))


def _color_for_arm(arm: str) -> str:
    if arm in bench.BRAN_ARMS:
        return BRAN_TEAL
    if arm == "blood_age":
        return BLOOD_ORANGE
    return SLATE


def _validate_aggregate(aggregate: Mapping[str, Any]) -> tuple[str, ...]:
    """Validate the aggregate and return its ordered endpoint names."""

    expected = {
        "schema",
        "status",
        "protocol_sha256",
        "source_binding_sha256",
        "results",
    } | set(bench.FLAGS)
    _require(type(aggregate) is dict and set(aggregate) == expected, "figure_aggregate_schema_invalid")
    _require(
        aggregate["schema"] == "bran-information-matched-fm-aggregate-v2",
        "figure_aggregate_schema_invalid",
    )
    _require(aggregate["status"] == "completed", "figure_aggregate_not_completed")
    _require(_is_sha256(aggregate["protocol_sha256"]), "figure_protocol_digest_invalid")
    _require(_is_sha256(aggregate["source_binding_sha256"]), "figure_source_digest_invalid")
    _require(
        all(aggregate[key] is value for key, value in bench.FLAGS.items()),
        "figure_aggregate_privacy_flags_invalid",
    )

    results = aggregate["results"]
    _require(type(results) is dict, "figure_metrics_schema_invalid")
    endpoints = results.get("endpoints")
    _require(type(endpoints) is dict, "figure_endpoint_schema_invalid")
    endpoint_names = tuple(endpoints.keys())
    # The endpoint names come from the aggregate. They are not hard-coded
    # here, but there must be exactly 26 unique, non-empty strings.
    _require(
        len(endpoint_names) == bench.ENDPOINTS
        and len(set(endpoint_names)) == bench.ENDPOINTS
        and all(isinstance(name, str) and bool(name) for name in endpoint_names),
        "figure_endpoint_schema_invalid",
    )

    # This is the main metric validation. It restricts the arm set to the 14
    # prespecified arms and checks that each paired delta is the BRAN combined
    # minus comparator value.
    bench.validate_result(results, endpoint_names)
    arms = set(results["macro"]["arms"])
    _require("probability_average" not in " ".join(sorted(arms)).lower(),
             "probability_average_control_forbidden")
    return endpoint_names


def _validate_receipt(
    aggregate: Mapping[str, Any],
    receipt: Mapping[str, Any],
    endpoint_names: tuple[str, ...],
) -> dict[str, str]:
    """Validate the protocol, aggregate and audit digests passed in by the caller.

    The runner's audit record already contains the protocol and aggregate
    digests. ``audit_sha256`` is a caller input because the builder does not
    open the audit directory or any file beside the supplied dictionaries. A
    record with digests only is accepted, and optional status, schema and flag
    fields are checked when present.
    """

    _require(type(receipt) is dict, "figure_receipt_schema_invalid")
    hashes = receipt.get("hashes", receipt)
    _require(type(hashes) is dict, "figure_receipt_schema_invalid")
    required = ("protocol_sha256", "aggregate_sha256", "audit_sha256")
    for key in required:
        _require(_is_sha256(hashes.get(key)), "figure_receipt_digest_invalid")
        if key in receipt:
            _require(receipt[key] == hashes[key], "figure_receipt_digest_ambiguous")

    _require(
        hashes["protocol_sha256"] == aggregate["protocol_sha256"],
        "figure_protocol_digest_mismatch",
    )
    # run_bran_information_matched_fm_v2 writes JSON with sort_keys=True and
    # compact separators. bench.canonical_sha256 reproduces that byte
    # representation exactly for the in-memory aggregate.
    _require(
        hashes["aggregate_sha256"] == bench.canonical_sha256(aggregate),
        "figure_aggregate_digest_mismatch",
    )

    if "source_binding_sha256" in receipt:
        _require(
            receipt["source_binding_sha256"] == aggregate["source_binding_sha256"],
            "figure_source_digest_mismatch",
        )
    if "schema" in receipt:
        _require(
            receipt["schema"] == "bran-information-matched-fm-audit-v2",
            "figure_receipt_schema_invalid",
        )
    if "status" in receipt:
        _require(receipt["status"] == "authenticated", "figure_receipt_not_authenticated")
    if "source_bytes_authenticated_independently" in receipt:
        _require(
            receipt["source_bytes_authenticated_independently"] is True,
            "figure_receipt_authentication_invalid",
        )
    if "historical_score_equality_required" in receipt:
        _require(receipt["historical_score_equality_required"] is False,
                 "figure_historical_equality_policy_invalid")

    if "endpoint_names" in receipt:
        names = receipt["endpoint_names"]
        _require(
            isinstance(names, list)
            and len(names) == bench.ENDPOINTS
            and len(set(names)) == bench.ENDPOINTS
            and set(names) == set(endpoint_names)
            and all(isinstance(name, str) and bool(name) for name in names),
            "figure_receipt_endpoint_schema_invalid",
        )
    # Audit records from the runner repeat these flags. A digest-only record
    # need not include them, but any flag that is present must be False.
    for key in bench.FLAGS:
        if key in receipt:
            _require(receipt[key] is False, "figure_receipt_privacy_flags_invalid")

    return {
        "protocol_sha256": hashes["protocol_sha256"],
        "aggregate_sha256": hashes["aggregate_sha256"],
        "audit_sha256": hashes["audit_sha256"],
    }


def _payload_from_results(
    results: Mapping[str, Any], endpoint_names: tuple[str, ...]
) -> dict[str, Any]:
    """Extract only the aggregate values needed by the two figures."""

    macro = results["macro"]
    macro_arms = macro["arms"]
    # Python's stable sort gives deterministic tie handling in the declared
    # bench.ARMS order, while the primary key is descending macro AUROC.
    arm_order = tuple(
        sorted(
            bench.ARMS,
            key=lambda arm: (-float(macro_arms[arm]["auroc"]), bench.ARMS.index(arm)),
        )
    )
    absolute = {
        arm: {
            "auroc": float(macro_arms[arm]["auroc"]),
            "ci95": tuple(float(value) for value in macro_arms[arm]["ci95"]),
        }
        for arm in bench.ARMS
    }
    paired = {
        arm: {
            # Read the paired record. An absolute CI must not be used here,
            # because paired bootstrap bounds are a different quantity and can
            # be much narrower or wider.
            "delta": float(macro["paired_differences"][arm]["delta"]),
            "ci95": tuple(float(value) for value in macro["paired_differences"][arm]["ci95"]),
        }
        for arm in bench.ARMS[1:]
    }
    return {
        "endpoint_names": endpoint_names,
        "arm_order": arm_order,
        "absolute": absolute,
        "paired": paired,
    }


def _extract_payload(aggregate: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the aggregate, then extract the figure values. Used by the tests."""

    endpoint_names = _validate_aggregate(aggregate)
    return _payload_from_results(aggregate["results"], endpoint_names)


def _axis_limits(
    values: list[float], intervals: list[tuple[float, float]], reference: float
) -> tuple[float, float]:
    """Return padded, bounded limits that retain every CI endpoint."""

    lower = min([reference, *values, *(interval[0] for interval in intervals)])
    upper = max([reference, *values, *(interval[1] for interval in intervals)])
    span = upper - lower
    padding = max(0.025, 0.06 * span)
    # For absolute AUROC, keep the chance reference at the lower edge when all
    # intervals are above .50. If an interval crosses below .50, the lower
    # padding is restored so the full bound stays visible on the axis.
    lower_padding = 0.0 if reference == 0.5 and lower >= reference else padding
    # Do not clamp to the metric support. A small margin beyond a validated
    # endpoint keeps whisker caps visible even when a CI reaches 0 or 1, and
    # never crops a bound below .50.
    lower = lower - lower_padding
    upper = upper + padding
    if not lower < upper:
        lower, upper = reference - 0.05, reference + 0.05
    return lower, upper


def _style_axes(ax: Any, *, x_label: str, reference: float, reference_label: str) -> None:
    ax.set_facecolor(WHITE)
    ax.set_xlabel(x_label, color=INK, labelpad=10, fontsize=11)
    ax.tick_params(axis="both", colors=INK, labelsize=10, length=3)
    ax.grid(axis="x", color=GRID, linewidth=0.8, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#A8B3C2")
        spine.set_linewidth(0.8)
    ax.axvline(reference, color=INK, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
    ax.text(
        reference,
        1.015,
        reference_label,
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        color=INK,
        fontsize=9,
    )


def _category_legend(ax: Any) -> None:
    handles = [
        patches.Patch(facecolor="none", edgecolor=BRAN_TEAL, linewidth=1.6, label="BRAN"),
        patches.Patch(facecolor="none", edgecolor=BLOOD_ORANGE, linewidth=1.6, label="blood control"),
        patches.Patch(facecolor="none", edgecolor=SLATE, linewidth=1.6, label="other arms"),
    ]
    ax.legend(
        handles=handles,
        loc="lower right",
        frameon=False,
        fontsize=9,
        handlelength=1.6,
        borderaxespad=0.2,
    )


def _add_ci_value_labels(
    ax: Any,
    values: list[float],
    intervals: list[tuple[float, float]],
    y: list[int],
    formatter: Any,
) -> None:
    """Place compact values just beyond each CI, with room on the right."""

    xmin, xmax = ax.get_xlim()
    span = xmax - xmin
    offset = max(0.008, 0.012 * span)
    # Extend the data domain before placing text so labels cannot be clipped by
    # the axes frame, even when a CI already reaches the initial upper edge.
    text_room = max(0.06, 0.12 * span)
    required_upper = max(interval[1] for interval in intervals) + offset + text_room
    if required_upper > xmax:
        ax.set_xlim(xmin, required_upper)
    for yi, value, interval in zip(y, values, intervals):
        ax.text(
            interval[1] + offset,
            yi,
            formatter(value),
            ha="left",
            va="center",
            color=INK,
            fontsize=8.5,
            clip_on=True,
        )


def _absolute_figure(payload: Mapping[str, Any]) -> Any:
    order = list(payload["arm_order"])
    absolute = payload["absolute"]
    scores = [absolute[arm]["auroc"] for arm in order]
    intervals = [absolute[arm]["ci95"] for arm in order]
    figure, ax = plt.subplots(figsize=(11.4, 8.5), dpi=150)
    figure.patch.set_facecolor(WHITE)
    y = list(range(len(order)))
    widths = [score - 0.5 for score in scores]
    colors = [_color_for_arm(arm) for arm in order]
    ax.barh(
        y,
        widths,
        left=0.5,
        height=0.62,
        color="none",
        edgecolor=colors,
        linewidth=1.7,
        zorder=2,
    )
    lower_errors = [score - interval[0] for score, interval in zip(scores, intervals)]
    upper_errors = [interval[1] - score for score, interval in zip(scores, intervals)]
    # Draw one errorbar per arm so each whisker is unambiguously bound to its
    # arm color on every Matplotlib backend.
    for yi, score, lower_error, upper_error, color in zip(
        y, scores, lower_errors, upper_errors, colors
    ):
        ax.errorbar(
            score,
            yi,
            xerr=[[lower_error], [upper_error]],
            fmt="o",
            markersize=4.7,
            markeredgewidth=0.8,
            markeredgecolor=WHITE,
            markerfacecolor=color,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3.5,
            capthick=1.2,
            zorder=3,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([_display_name(arm) for arm in order], color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_ylim(len(order) - 0.35, -0.35)
    ax.set_xlim(*_axis_limits(scores, intervals, 0.5))
    _style_axes(
        ax,
        x_label="Macro AUROC (absolute; 95% bootstrap CI)",
        reference=0.5,
        reference_label=".50 reference",
    )
    _category_legend(ax)
    figure.suptitle(
        "BRAN fixed-probe benchmark — macro AUROC",
        x=0.5,
        y=0.95,
        ha="center",
        color=INK,
        fontsize=16,
        fontweight="bold",
    )
    _add_ci_value_labels(ax, scores, intervals, y, lambda value: f"{value:.3f}")
    caption = (
        "26 recorded conditions • fixed C=1 logistic probe • five-fold reused development splits • "
        "upstream supervision is mismatched across arms • .50 = chance-level AUROC • "
        "whiskers show full absolute 95% bootstrap CIs • no probability-average control"
    )
    figure.text(
        0.5,
        0.035,
        textwrap.fill(caption, width=126),
        ha="center",
        va="bottom",
        color="#4B5563",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.36, right=0.985, top=0.88, bottom=0.18)
    return figure


def _paired_figure(payload: Mapping[str, Any]) -> Any:
    # Keep the same order as the absolute chart for direct visual comparison.
    # The BRAN combined reference has no comparator delta and is omitted.
    order = [arm for arm in payload["arm_order"] if arm != bench.BRAN_ARMS[0]]
    paired = payload["paired"]
    deltas = [paired[arm]["delta"] for arm in order]
    intervals = [paired[arm]["ci95"] for arm in order]
    figure, ax = plt.subplots(figsize=(11.4, 8.25), dpi=150)
    figure.patch.set_facecolor(WHITE)
    y = list(range(len(order)))
    colors = [_color_for_arm(arm) for arm in order]
    ax.barh(
        y,
        deltas,
        left=0.0,
        height=0.62,
        color="none",
        edgecolor=colors,
        linewidth=1.7,
        zorder=2,
    )
    lower_errors = [delta - interval[0] for delta, interval in zip(deltas, intervals)]
    upper_errors = [interval[1] - delta for delta, interval in zip(deltas, intervals)]
    for yi, delta, lower_error, upper_error, color in zip(
        y, deltas, lower_errors, upper_errors, colors
    ):
        ax.errorbar(
            delta,
            yi,
            xerr=[[lower_error], [upper_error]],
            fmt="o",
            markersize=4.7,
            markeredgewidth=0.8,
            markeredgecolor=WHITE,
            markerfacecolor=color,
            color=color,
            ecolor=color,
            elinewidth=1.4,
            capsize=3.5,
            capthick=1.2,
            zorder=3,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([_display_name(arm) for arm in order], color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_ylim(len(order) - 0.35, -0.35)
    ax.set_xlim(*_axis_limits(deltas, intervals, 0.0))
    _style_axes(
        ax,
        x_label="Δ macro AUROC (BRAN combined minus comparator; 95% bootstrap CI)",
        reference=0.0,
        reference_label="0 difference",
    )
    _category_legend(ax)
    figure.suptitle(
        "Paired macro-AUROC differences: BRAN combined minus comparator",
        x=0.5,
        y=0.95,
        ha="center",
        color=INK,
        fontsize=16,
        fontweight="bold",
    )
    _add_ci_value_labels(ax, deltas, intervals, y, lambda value: f"{value:+.3f}")
    caption = (
        "Δ = BRAN combined − comparator • true paired fold/participant bootstrap CIs are shown "
        "(not absolute-CI substitution) • upstream supervision is mismatched across arms • "
        "no probability-average control"
    )
    figure.text(
        0.5,
        0.035,
        textwrap.fill(caption, width=126),
        ha="center",
        va="bottom",
        color="#4B5563",
        fontsize=9,
    )
    figure.subplots_adjust(left=0.36, right=0.985, top=0.88, bottom=0.18)
    return figure


def _save_figure_variants(figure: Any, output: Path, stem: str, title: str) -> None:
    metadata_by_suffix = {
        # Keep only the metadata keys each backend accepts. PDF document
        # metadata is not sent to SVG.
        "svg": {"Title": title, "Creator": "BRAN fixed-probe benchmark figure builder"},
        "pdf": {
            "Title": title,
            "Author": "BRAN fixed-probe benchmark figure builder",
            "Subject": "Authenticated aggregate metrics only",
            "Creator": "build_bran_information_matched_fm_figure_v2.py",
        },
        "png": {"Title": title, "Software": "BRAN fixed-probe benchmark figure builder"},
    }
    for suffix, kwargs in (
        ("svg", {"format": "svg"}),
        ("pdf", {"format": "pdf"}),
        ("png", {"format": "png", "dpi": 300}),
    ):
        path = output / f"{stem}.{suffix}"
        figure.savefig(
            path,
            facecolor=WHITE,
            edgecolor=WHITE,
            metadata=metadata_by_suffix[suffix],
            **kwargs,
        )
        path.chmod(0o600)


def _write_manifest(
    output: Path,
    payload: Mapping[str, Any],
    receipt_hashes: Mapping[str, str],
) -> None:
    artifact_records = []
    for name in OUTPUT_FILES:
        if name == "manifest.json":
            continue
        kind = "absolute_macro_auroc" if name.startswith("macro_auroc") else "paired_difference"
        artifact_records.append(
            {
                "name": name,
                "kind": kind,
                "format": Path(name).suffix.removeprefix("."),
                "sha256": _file_sha256(output / name),
            }
        )
    manifest = {
        "schema": "bran-information-matched-fm-figure-manifest-v2",
        "status": "verified",
        "aggregate_schema": "bran-information-matched-fm-aggregate-v2",
        "endpoint_count": len(payload["endpoint_names"]),
        "endpoint_names_sha256": bench.canonical_sha256(list(payload["endpoint_names"])),
        "arm_order_descending_macro_auroc": list(payload["arm_order"]),
        "paired_reference_arm": bench.BRAN_ARMS[0],
        "baseline_auroc": 0.5,
        "probability_average_control_included": False,
        "ci95": {
            "absolute": "bootstrap 95% bounds from macro.arms[*].ci95",
            "paired": "true paired bootstrap 95% bounds from macro.paired_differences[*].ci95",
        },
        "caption_claims": [
            "26 recorded conditions",
            "fixed C=1 logistic probe",
            "five-fold reused development splits",
            "upstream supervision is mismatched across arms",
            ".50 is the chance-level AUROC reference",
            "no probability-average control",
        ],
        "protocol_sha256": receipt_hashes["protocol_sha256"],
        "aggregate_sha256": receipt_hashes["aggregate_sha256"],
        "audit_sha256": receipt_hashes["audit_sha256"],
        "artifacts": artifact_records,
    }
    path = output / "manifest.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True, separators=(",", ":"), allow_nan=False)
        handle.flush()
    path.chmod(0o600)


def build_verified(aggregate: dict, receipt: dict, output: Path) -> Path:
    """Render verified figures from a completed, hash-checked aggregate.

    Parameters
    ----------
    aggregate:
        The ``bran-information-matched-fm-aggregate-v2`` dictionary. It is
        validated by :func:`bran_information_matched_fm_v2.validate_result`
        through this module's aggregate checks.
    receipt:
        The runner's audit record with ``protocol_sha256``,
        ``aggregate_sha256`` and ``audit_sha256``. The aggregate digest must
        equal the canonical digest of ``aggregate``. The audit digest is
        passed through without opening the audit files.
    output:
        A new directory path. Existing files or directories are rejected.

    Returns
    -------
    pathlib.Path
        The newly created output directory.
    """

    endpoint_names = _validate_aggregate(aggregate)
    receipt_hashes = _validate_receipt(aggregate, receipt, endpoint_names)
    payload = _payload_from_results(aggregate["results"], endpoint_names)

    output = Path(output)
    _require(not output.exists(), "figure_output_must_be_new")
    _require(output.parent.exists() and output.parent.is_dir(), "figure_output_parent_invalid")
    output.mkdir(mode=0o700)
    _require(output.is_dir() and not output.is_symlink(), "figure_output_directory_invalid")

    # rc_context limits all rendering choices to this builder and avoids
    # inheriting a caller's style or color cycle.  No randomness is used.
    rc = {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.unicode_minus": True,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": WHITE,
    }
    with matplotlib.rc_context(rc):
        absolute_figure = _absolute_figure(payload)
        paired_figure = _paired_figure(payload)
        try:
            _save_figure_variants(
                absolute_figure,
                output,
                "macro_auroc",
                "BRAN fixed-probe benchmark — macro AUROC",
            )
            _save_figure_variants(
                paired_figure,
                output,
                "paired_difference",
                "Paired macro-AUROC differences vs BRAN combined",
            )
        finally:
            plt.close(absolute_figure)
            plt.close(paired_figure)
    _write_manifest(output, payload, receipt_hashes)
    return output


__all__ = ["build_verified"]
