"""Build the H5 report from a completed and separately audited H5 run.

Only the H5 protocol, aggregate, completion and progress files, the audit
record passed in by the caller and the code files named by the protocol are
opened. This module does no source selection, inference, checkpoint loading,
fitting, calibration or resampling. It writes no rows, identifiers,
predictions, vectors or bootstrap draws.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import numpy as np

import bran_hirid_r7_h5 as study


ROOT = Path(__file__).resolve().parent
REPORT_SCHEMA = "bran-hirid-r7-v5-h5-report-v1"
TABLE_SCHEMA = "bran-hirid-r7-v5-h5-aggregate-table-v1"
COMPLETED_SCHEMA = "bran-hirid-r7-v5-h5-report-completed-v1"
RESULTS_FILENAME = "RESULTS.md"
TABLE_FILENAME = "aggregate_table.json"
FIGURE_SVG = "h5_native_hb_transport.svg"
FIGURE_PNG = "h5_native_hb_transport.png"
FIGURE_PDF = "h5_native_hb_transport.pdf"
DEFAULT_OUTPUT = ROOT / "BRAN_HIRID_R7_H5_REPORT_2026-09-25"
OUTPUT_FILES = (RESULTS_FILENAME, TABLE_FILENAME, FIGURE_SVG, FIGURE_PNG, FIGURE_PDF)
ATTEMPT_FILES = frozenset(("protocol.json", "aggregate.json", "completed.json", "progress.json"))
RECEIPT_KEYS = frozenset((
    "status", "protocol_sha256", "aggregate_sha256",
    "independent_source_inference_replay", "patient_level_output_emitted",
))
REPORT_FLAGS = {
    "patient_level_output_emitted": False,
    "new_model_fitted": False,
    "calibrated_measurement_intervals": False,
    "untouched_external_validation": False,
}
SCOPE_ORDER = ("overall", "low_hb")
SCOPE_LABELS = {
    "overall": "Overall H3 scoring admissions (primary)",
    "low_hb": "Observed Hb <12 g/dL (secondary research stratum)",
}
ARM_LABELS = {
    "R7": "R7 native",
    "V5": "V5 native",
    "training_median": "Fixed AI-READI training median",
}
ARM_COLORS = {"R7": "#087F8C", "V5": "#6C7A80", "training_median": "#A0A0A0"}
METRIC_ORDER = (
    "native_mae", "native_signed_bias", "native_rmse", "paired_native_minus_median_mae",
)
METRIC_LABELS = {
    "native_mae": "native MAE",
    "native_signed_bias": "native signed bias",
    "native_rmse": "native RMSE",
    "paired_native_minus_median_mae": "native minus fixed-median MAE",
}


class BuildError(ValueError):
    """Raised when an audited run output or report file fails a check."""


def _require(condition: bool, message: str = "bran_hirid_r7_h5_report_contract_failed") -> None:
    if not condition:
        raise BuildError(message)


def _sha256(path: Path) -> str:
    _require(path.is_file() and not path.is_symlink(), "invalid_hash_target")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha_string(value: Any, message: str = "invalid_sha256") -> None:
    _require(isinstance(value, str) and len(value) == 64
             and all(char in "0123456789abcdef" for char in value), message)


def _json_no_constants(path: Path) -> Any:
    _require(path.is_file() and not path.is_symlink(), "missing_json_artifact")
    _require(path.stat().st_size < 5_000_000, "json_artifact_too_large")

    def reject_constant(value: str) -> None:
        raise BuildError(f"nonfinite_json_{value}")

    try:
        return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BuildError("invalid_json_artifact") from exc


def _safe_attempt_dir(path: Path) -> Path:
    _require(path.exists() and path.is_dir() and not path.is_symlink(), "invalid_attempt_directory")
    return path.resolve()


def _safe_code_name(name: Any) -> str:
    _require(isinstance(name, str) and name and not Path(name).is_absolute(), "invalid_producer_code_name")
    relative = Path(name)
    _require(relative.name == name and name not in {".", ".."} and ".." not in relative.parts,
             "invalid_producer_code_name")
    return name


def _safe_pins(protocol_sha256: Any, aggregate_sha256: Any) -> tuple[str, str]:
    _sha_string(protocol_sha256, "invalid_expected_protocol_sha256")
    _sha_string(aggregate_sha256, "invalid_expected_aggregate_sha256")
    return str(protocol_sha256), str(aggregate_sha256)


def _authenticate_receipt(receipt_path: Path, protocol_sha256: str,
                          aggregate_sha256: str) -> tuple[dict[str, Any], str]:
    receipt = _json_no_constants(receipt_path)
    _require(isinstance(receipt, Mapping) and set(receipt) == RECEIPT_KEYS, "audit_receipt_keys_mismatch")
    _require(receipt["status"] == "aggregate_terminal_authenticated",
             "audit_receipt_not_terminal_authenticated")
    _require(receipt["protocol_sha256"] == protocol_sha256
             and receipt["aggregate_sha256"] == aggregate_sha256,
             "audit_receipt_pin_mismatch")
    _require(receipt["independent_source_inference_replay"] is True,
             "independent_source_inference_replay_missing")
    _require(receipt["patient_level_output_emitted"] is False,
             "unsafe_audit_receipt")
    return dict(receipt), _sha256(receipt_path)


def _producer_code_hashes(protocol: Mapping[str, Any]) -> dict[str, str]:
    binding = protocol.get("binding")
    _require(isinstance(binding, Mapping), "missing_h5_binding")
    _require(binding.get("patient_level_output_emitted") is False, "unsafe_h5_binding")
    code = binding.get("code_sha256")
    _require(isinstance(code, Mapping) and bool(code), "missing_producer_code_binding")
    current: dict[str, str] = {}
    for name, digest in sorted(code.items()):
        safe_name = _safe_code_name(name)
        _sha_string(digest, "invalid_producer_code_hash")
        path = ROOT / safe_name
        current[safe_name] = _sha256(path)
        _require(current[safe_name] == digest, "producer_code_hash_mismatch")
    return current


def _authenticate_attempt(attempt_dir: Path, receipt_path: Path, expected_protocol_sha256: str,
                          expected_aggregate_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    attempt = _safe_attempt_dir(attempt_dir)
    _require({entry.name for entry in attempt.iterdir()} == ATTEMPT_FILES, "attempt_artifact_set_mismatch")
    _require(all(entry.is_file() and not entry.is_symlink() and entry.stat().st_nlink == 1
                 for entry in attempt.iterdir()), "invalid_attempt_artifact")

    protocol_path = attempt / "protocol.json"
    aggregate_path = attempt / "aggregate.json"
    completed_path = attempt / "completed.json"
    progress_path = attempt / "progress.json"
    protocol = _json_no_constants(protocol_path)
    aggregate = _json_no_constants(aggregate_path)
    completed = _json_no_constants(completed_path)
    progress = _json_no_constants(progress_path)
    protocol_sha256 = _sha256(protocol_path)
    aggregate_sha256 = _sha256(aggregate_path)
    _require(protocol_sha256 == expected_protocol_sha256, "protocol_pin_mismatch")
    _require(aggregate_sha256 == expected_aggregate_sha256, "aggregate_pin_mismatch")

    _require(isinstance(protocol, Mapping)
             and set(protocol) == {"schema", "binding", "source",
                                   "frozen_before_source_selection_and_inference",
                                   "patient_level_output_emitted"}
             and protocol["schema"] == "bran-hirid-r7-h5-protocol-v1"
             and protocol["frozen_before_source_selection_and_inference"] is True
             and protocol["patient_level_output_emitted"] is False,
             "invalid_h5_protocol")
    producer_code = _producer_code_hashes(protocol)

    expected_completed = {
        "status": "authenticated_completed",
        "protocol_sha256": protocol_sha256,
        "aggregate_sha256": aggregate_sha256,
        "patient_level_output_emitted": False,
    }
    _require(completed == expected_completed, "completed_terminal_mismatch")
    _require(isinstance(progress, Mapping)
             and set(progress) == {"phase", "partitions_completed", "partitions_total",
                                   "elapsed_seconds", "patient_level_output_emitted"}
             and progress["phase"] == "completed"
             and type(progress["partitions_completed"]) is int
             and type(progress["partitions_total"]) is int
             and progress["partitions_completed"] == progress["partitions_total"] == 0
             and type(progress["elapsed_seconds"]) in (int, float)
             and not isinstance(progress["elapsed_seconds"], bool)
             and progress["elapsed_seconds"] >= 0
             and progress["patient_level_output_emitted"] is False,
             "progress_terminal_mismatch")

    _require(isinstance(aggregate, Mapping)
             and set(aggregate) == {"schema", "protocol_sha256", "report",
                                    "checkpoint_replay_equal", "aggregate_replay_equal",
                                    "historical_v5_replay_equal", "encoder_updated",
                                    "external_model_selection", "patient_level_output_emitted"}
             and aggregate["schema"] == "bran-hirid-r7-h5-aggregate-v1"
             and aggregate["protocol_sha256"] == protocol_sha256
             and aggregate["checkpoint_replay_equal"] is True
             and aggregate["aggregate_replay_equal"] is True
             and aggregate["historical_v5_replay_equal"] is True
             and aggregate["encoder_updated"] is False
             and aggregate["external_model_selection"] is False
             and aggregate["patient_level_output_emitted"] is False,
             "invalid_h5_aggregate_wrapper")
    try:
        study.validate_result(aggregate["report"])
    except Exception as exc:
        raise BuildError("h5_aggregate_validation_failed") from exc

    receipt, receipt_sha256 = _authenticate_receipt(receipt_path, protocol_sha256, aggregate_sha256)
    provenance = {
        "attempt": attempt.name,
        "protocol_sha256": protocol_sha256,
        "aggregate_sha256": aggregate_sha256,
        "audit_receipt_sha256": receipt_sha256,
        "producer_code_sha256": producer_code,
    }
    return dict(aggregate), provenance


def _fmt(value: float) -> str:
    return f"{float(value):.6f}"


def _fmt_ci(interval: list[float]) -> str:
    return f"[{_fmt(interval[0])}, {_fmt(interval[1])}]"


def _metric_row(scope: str, arm: str, metric: str, cell: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "scope": scope,
        "scope_role": "primary" if scope == "overall" else "secondary",
        "kind": "absolute_metric",
        "arm": arm,
        "metric": metric,
        "estimate": cell["estimate"],
        "ci95_low": cell["ci95"][0],
        "ci95_high": cell["ci95"][1],
    }


def _table_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for scope in SCOPE_ORDER:
        r7_group = report["R7"][scope]
        v5_group = report["V5"][scope]
        pair_group = report["paired_r7_minus_v5"][scope]
        status = r7_group["status"]
        rows.append({
            "scope": scope,
            "scope_role": "primary" if scope == "overall" else "secondary",
            "kind": "status",
            "status": status,
        })
        if status == "released":
            for arm, group in (("R7", r7_group), ("V5", v5_group)):
                for metric in METRIC_ORDER:
                    rows.append(_metric_row(scope, arm, metric, group["metrics"][metric]))
            reference = r7_group["metrics"]["training_median_mae"]
            rows.append(_metric_row(scope, "training_median", "mae", reference))
        if pair_group["status"] == "released":
            cell = pair_group["metrics"][study.PAIR_METRIC]
            rows.append({
                "scope": scope,
                "scope_role": "primary" if scope == "overall" else "secondary",
                "kind": "paired_contrast",
                "contrast": "R7_minus_V5",
                "metric": "native_mae",
                "estimate": cell["estimate"],
                "ci95_low": cell["ci95"][0],
                "ci95_high": cell["ci95"][1],
            })
        else:
            rows.append({
                "scope": scope,
                "scope_role": "primary" if scope == "overall" else "secondary",
                "kind": "paired_contrast_status",
                "contrast": "R7_minus_V5",
                "status": pair_group["status"],
            })
    return rows


def _table_document(aggregate: Mapping[str, Any], provenance: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": TABLE_SCHEMA,
        "version": 1,
        "provenance": dict(provenance),
        "rows": _table_rows(aggregate["report"]),
    }


def _scope_text(report: Mapping[str, Any], scope: str) -> list[str]:
    r7_group = report["R7"][scope]
    v5_group = report["V5"][scope]
    pair_group = report["paired_r7_minus_v5"][scope]
    lines = [f"### {SCOPE_LABELS[scope]}", ""]
    if r7_group["status"] != "released":
        lines.extend([
            f"Status: `{r7_group['status']}`. Absolute MAE metrics and the paired contrast remain unavailable under the fixed H2 support/complement gate.",
            "",
        ])
        return lines
    lines.extend([
        "Absolute fixed-fit metrics (g/dL; lower MAE is better):",
        "",
        "| Arm | MAE [95% CI] | Signed bias [95% CI] | RMSE [95% CI] | Native - fixed median MAE [95% CI] |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm, group in (("R7", r7_group), ("V5", v5_group)):
        metrics = group["metrics"]
        lines.append(
            f"| {ARM_LABELS[arm]} | {_fmt(metrics['native_mae']['estimate'])} {_fmt_ci(metrics['native_mae']['ci95'])} | "
            f"{_fmt(metrics['native_signed_bias']['estimate'])} {_fmt_ci(metrics['native_signed_bias']['ci95'])} | "
            f"{_fmt(metrics['native_rmse']['estimate'])} {_fmt_ci(metrics['native_rmse']['ci95'])} | "
            f"{_fmt(metrics['paired_native_minus_median_mae']['estimate'])} {_fmt_ci(metrics['paired_native_minus_median_mae']['ci95'])} |"
        )
    reference = r7_group["metrics"]["training_median_mae"]
    lines.append(
        f"| {ARM_LABELS['training_median']} | {_fmt(reference['estimate'])} {_fmt_ci(reference['ci95'])} | - | - | - |"
    )
    lines.extend(["", "Paired native R7 - V5 contrast (same admissions and same full-denominator draws):", ""])
    if pair_group["status"] == "released":
        cell = pair_group["metrics"][study.PAIR_METRIC]
        lines.append(f"- R7 - V5 MAE: **{_fmt(cell['estimate'])} {_fmt_ci(cell['ci95'])}**.")
    else:
        lines.append(f"- Paired contrast: `{pair_group['status']}`; unavailable.")
    lines.append("")
    return lines


def _report_text(aggregate: Mapping[str, Any], provenance: Mapping[str, Any]) -> str:
    report = aggregate["report"]
    lines = [
        "# BRAN HiRID H5 R7 versus V5 Results v1",
        "",
        "Aggregate-only presentation of one prespecified native-readout comparison on the exact H3 HiRID admissions.",
        "",
        "## Scope and interpretation",
        "",
        "This is a reused external-admissions, cross-sectional direct-transport comparison. The R7 and historical V5 readouts are frozen and are evaluated on the same H3 denominator; no HiRID fitting, model selection, offset, calibration, or readout refit was performed.",
        "",
        "The primary estimand is paired native hemoglobin MAE for all H3 scoring admissions. The observed Hb <12 g/dL stratum is secondary and descriptive; it is a research stratum, not a universal clinical anemia definition.",
        "",
        "All CBC and retinal inputs are absent, age is explicitly unknown, and only the seven preceding non-CBC physiology fields enter the fixed adapter: potassium, sodium, chloride, creatinine, total bilirubin, albumin, and glucose.",
        "",
        "No result establishes untouched external validation, clinical assay replacement, treatment benefit, or calibrated measurement intervals. Any model comparison is limited to this fixed native-Hb task and reused admission-level cohort; it does not establish general superiority or a new subtype.",
        "",
        "## Authentication",
        "",
        f"Audited attempt: `{provenance['attempt']}`.",
        f"Protocol SHA-256: `{provenance['protocol_sha256']}`.",
        f"Aggregate SHA-256: `{provenance['aggregate_sha256']}`.",
        f"Independent audit receipt SHA-256: `{provenance['audit_receipt_sha256']}`.",
        "Independent source/inference replay was required and authenticated before report construction.",
        "",
        "## Fixed analysis",
        "",
        "The original H2 fixed-fit admission bootstrap is reused exactly: 1,000 full-denominator draws, seed 92331, and at least 900 valid draws. H2 complementary suppression is retained. Paired R7 - V5 intervals are computed from paired draw-level MAE differences; they are not obtained by subtracting separate interval bounds.",
        "",
    ]
    for scope in SCOPE_ORDER:
        lines.extend(_scope_text(report, scope))
    lines.extend([
        "## Limitations",
        "",
        "The result is reused-source external evaluation, not untouched external validation or independent person-level validation. Fixed-fit admission bootstrap intervals omit prior model-selection, checkpoint, and repeat-person uncertainty. The low-Hb stratum is descriptive and does not establish anemia diagnosis, blood-draw replacement, or clinical utility.",
        "",
        "No patient rows, identifiers, times, predictions, vectors, or bootstrap draws are included in this report.",
        "",
        f"See [`{TABLE_FILENAME}`]({TABLE_FILENAME}) for the flat aggregate table and authentication provenance.",
        "",
    ])
    return "\n".join(lines)


def _horizontal_interval(ax: Any, index: int, low: float, high: float, color: str) -> None:
    # A percentile interval may not contain the plug-in point. Drawing the
    # segment directly avoids matplotlib's nonnegative xerr check.
    ax.hlines(index, low, high, color=color, linewidth=1.5, zorder=4)
    ax.vlines((low, high), index - 0.07, index + 0.07, color=color, linewidth=1.5, zorder=4)


def _panel(ax: Any, scope: str, report: Mapping[str, Any]) -> None:
    r7_group = report["R7"][scope]
    v5_group = report["V5"][scope]
    pair_group = report["paired_r7_minus_v5"][scope]
    ax.set_title(SCOPE_LABELS[scope], loc="left", fontsize=11, fontweight="bold")
    if r7_group["status"] != "released":
        ax.text(.5, .5, f"{r7_group['status'].replace('_', ' ')}\nno numeric release",
                ha="center", va="center", transform=ax.transAxes, color="#51636B")
        ax.set_xlim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        return
    cells = [
        ("R7", r7_group["metrics"]["native_mae"]),
        ("V5", v5_group["metrics"]["native_mae"]),
        ("training_median", r7_group["metrics"]["training_median_mae"]),
    ]
    y = np.arange(len(cells))
    for index, (arm, cell) in enumerate(cells):
        value = float(cell["estimate"])
        low, high = cell["ci95"]
        ax.barh(index, value, height=.52, facecolor="white", edgecolor=ARM_COLORS[arm], linewidth=2.0)
        _horizontal_interval(ax, index, low, high, ARM_COLORS[arm])
        ax.text(max(high, value) + .01, index, _fmt(value), va="center", fontsize=8, color="#263B43")
    figure_labels = {"R7": "R7 native", "V5": "V5 native", "training_median": "Fixed training median"}
    ax.set_yticks(y, [figure_labels[arm] for arm, _ in cells])
    ax.invert_yaxis()
    highs = [float(cell["ci95"][1]) for _, cell in cells]
    right = max(max(highs) * 1.25, .5)
    ax.set_xlim(left=0.0, right=right)
    ax.set_xlabel("Absolute MAE (g/dL), lower is better")
    ax.grid(axis="x", color="#DDE5E7", linewidth=.7)
    ax.set_axisbelow(True)
    if pair_group["status"] == "released":
        pair = pair_group["metrics"][study.PAIR_METRIC]
        text = f"Paired R7 - V5: {_fmt(pair['estimate'])} {_fmt_ci(pair['ci95'])}"
    else:
        text = f"Paired R7 - V5: {pair_group['status']}"
    ax.text(0.0, -0.28, text, transform=ax.transAxes, fontsize=8, color="#51636B")


def _render_figure(report: Mapping[str, Any], svg_path: Path, png_path: Path, pdf_path: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="bran-h5-mpl-") as mpl_dir:
        prior = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = mpl_dir
        try:
            import matplotlib

            matplotlib.use("Agg")
            matplotlib.rcParams["svg.fonttype"] = "none"
            matplotlib.rcParams["pdf.fonttype"] = 42
            import matplotlib.pyplot as plt

            plt.rcParams.update({
                "font.family": "DejaVu Sans",
                "font.size": 9,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "svg.hashsalt": "bran-hirid-r7-v5-h5",
            })
            fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), squeeze=False)
            _panel(axes[0, 0], "overall", report)
            _panel(axes[0, 1], "low_hb", report)
            fig.suptitle("HiRID H5: native R7 versus historical V5 hemoglobin error",
                         x=.055, ha="left", fontsize=15, fontweight="bold")
            fig.text(.055, .91, "Exact H3 admissions • fixed readouts • absolute 95% CIs",
                     color="#51636B")
            fig.text(.055, .02, "Reused external admissions; no fit or calibration; all CBC/retina absent; age unknown; fixed full-denominator bootstrap.",
                     fontsize=8, color="#51636B")
            fig.subplots_adjust(left=.08, right=.98, top=.78, bottom=.27, wspace=.35)
            fig.savefig(svg_path, format="svg", facecolor="white", metadata={"Date": None})
            fig.savefig(png_path, format="png", dpi=180, facecolor="white")
            fig.savefig(pdf_path, format="pdf", facecolor="white", metadata={"CreationDate": None})
            plt.close(fig)
        finally:
            if prior is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = prior


def _builder_code_hashes() -> dict[str, str]:
    return {name: _sha256(ROOT / name) for name in (
        "build_bran_hirid_r7_h5_report.py", "test_build_bran_hirid_r7_h5_report.py",
    )}


def _expected_manifest(provenance: Mapping[str, Any], files_sha256: Mapping[str, str],
                       builder_code_sha256: Mapping[str, str]) -> dict[str, Any]:
    return {
        "schema": REPORT_SCHEMA,
        "version": 1,
        "provenance": dict(provenance),
        "files_sha256": dict(files_sha256),
        "builder_code_sha256": dict(builder_code_sha256),
        **REPORT_FLAGS,
    }


def _verify_output(output_dir: Path, attempt_dir: Path, receipt_path: Path,
                   protocol_sha256: str, aggregate_sha256: str) -> dict[str, Any]:
    output = output_dir.resolve()
    _require(output.is_dir() and not output.is_symlink(), "invalid_report_directory")
    expected_names = set(OUTPUT_FILES) | {"manifest.json", "completed.json"}
    _require({entry.name for entry in output.iterdir()} == expected_names, "report_artifact_set_mismatch")
    aggregate, provenance = _authenticate_attempt(
        attempt_dir, receipt_path, protocol_sha256, aggregate_sha256,
    )
    table = _table_document(aggregate, provenance)
    report_text = _report_text(aggregate, provenance)
    manifest = _json_no_constants(output / "manifest.json")
    completed = _json_no_constants(output / "completed.json")
    file_hashes = {name: _sha256(output / name) for name in OUTPUT_FILES}
    builder_hashes = _builder_code_hashes()
    expected_manifest = _expected_manifest(provenance, file_hashes, builder_hashes)
    _require(manifest == expected_manifest, "report_manifest_mismatch")
    expected_completed = {
        "schema": COMPLETED_SCHEMA,
        "status": "report_completed",
        "manifest_sha256": _sha256(output / "manifest.json"),
        "files_sha256": file_hashes,
        "patient_level_output_emitted": False,
    }
    _require(completed == expected_completed, "report_completed_mismatch")
    _require(_json_no_constants(output / TABLE_FILENAME) == table, "aggregate_table_reconstruction_mismatch")
    _require((output / RESULTS_FILENAME).read_text(encoding="utf-8") == report_text,
             "report_narrative_reconstruction_mismatch")
    return {
        "schema": REPORT_SCHEMA,
        "status": "verified",
        "output_dir": str(output),
        "manifest_sha256": _sha256(output / "manifest.json"),
        "aggregate_sha256": aggregate_sha256,
        "patient_level_output_emitted": False,
    }


def build(attempt_dir: Path | str, output_dir: Path | str, audit_receipt_path: Path | str,
          protocol_sha256: str, aggregate_sha256: str) -> dict[str, Any]:
    """Check a completed H5 run and create a new report directory."""
    attempt = _safe_attempt_dir(Path(attempt_dir))
    receipt = Path(audit_receipt_path)
    protocol_pin, aggregate_pin = _safe_pins(protocol_sha256, aggregate_sha256)
    output = Path(output_dir)
    output_resolved = output.resolve()
    _require(output_resolved != attempt and attempt not in output_resolved.parents, "output_inside_attempt")
    _require(not output.exists() and not output.is_symlink(), "refuse_overwrite")
    aggregate, provenance = _authenticate_attempt(attempt, receipt, protocol_pin, aggregate_pin)
    table = _table_document(aggregate, provenance)
    narrative = _report_text(aggregate, provenance)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(mode=0o750, exist_ok=False)
    try:
        (output / RESULTS_FILENAME).write_text(narrative, encoding="utf-8")
        (output / TABLE_FILENAME).write_text(
            json.dumps(table, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        _render_figure(aggregate["report"], output / FIGURE_SVG, output / FIGURE_PNG, output / FIGURE_PDF)
        files_sha256 = {name: _sha256(output / name) for name in OUTPUT_FILES}
        manifest = _expected_manifest(provenance, files_sha256, _builder_code_hashes())
        (output / "manifest.json").write_text(
            json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        completed = {
            "schema": COMPLETED_SCHEMA,
            "status": "report_completed",
            "manifest_sha256": _sha256(output / "manifest.json"),
            "files_sha256": files_sha256,
            "patient_level_output_emitted": False,
        }
        (output / "completed.json").write_text(
            json.dumps(completed, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        return _verify_output(output, attempt, receipt, protocol_pin, aggregate_pin)
    except Exception as exc:
        (output / "failure.json").write_text(json.dumps({
            "status": "report_failure",
            "exception_class": type(exc).__name__,
            "patient_level_output_emitted": False,
        }, sort_keys=True) + "\n", encoding="utf-8")
        raise


def verify(output_dir: Path | str, attempt_dir: Path | str, audit_receipt_path: Path | str,
           protocol_sha256: str, aggregate_sha256: str) -> dict[str, Any]:
    """Check the completed run again and rebuild the saved table and text."""
    protocol_pin, aggregate_pin = _safe_pins(protocol_sha256, aggregate_sha256)
    return _verify_output(
        Path(output_dir), _safe_attempt_dir(Path(attempt_dir)), Path(audit_receipt_path),
        protocol_pin, aggregate_pin,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify an audited H5 aggregate report")
    parser.add_argument("--attempt-dir", type=Path, required=True)
    parser.add_argument("--audit-receipt", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--aggregate-sha256", required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = (verify(args.output_dir, args.attempt_dir, args.audit_receipt,
                         args.protocol_sha256, args.aggregate_sha256)
                  if args.verify else
                  build(args.attempt_dir, args.output_dir, args.audit_receipt,
                        args.protocol_sha256, args.aggregate_sha256))
    except Exception:
        print(json.dumps({"status": "closed_failure", "patient_level_output_emitted": False}, sort_keys=True))
        return 1
    print(json.dumps({**result, "status": "verified" if args.verify else "completed",
                      "patient_level_output_emitted": False}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
