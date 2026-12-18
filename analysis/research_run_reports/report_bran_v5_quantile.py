"""Aggregate-only report export for a completed Q1 V5 quantile evaluation."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import bran_v5_quantile_evaluation as evaluation
import run_bran_v5_quantile as runner
from bran_clinical_semantics_v1 import CBC_FIELDS


_ERROR = "v5_quantile_report_failed"
_FILES = ("protocol.json", "aggregate.json", "manifest.json", "completed.json")
_HEX = frozenset("0123456789abcdef")
_UNITS = {"hct": "%", "hemoglobin": "g/dL", "mch": "pg", "mchc": "g/dL", "mcv": "fL",
          "plt": "10^9/L", "rbc": "10^12/L", "rdw": "%", "wbc": "10^9/L"}


def _fail() -> None:
    raise ValueError(_ERROR)


def _sha(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        _fail()
    raise AssertionError("unreachable")


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            _fail()
        result[key] = value
    return result


def _json(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_pairs)
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        _fail()
    if type(result) is not dict:
        _fail()
    return result


def _regular(path: Path) -> None:
    try:
        if path.is_symlink() or not path.is_file():
            _fail()
    except OSError:
        _fail()


def _hex(value: Any) -> bool:
    return type(value) is str and len(value) == 64 and set(value) <= _HEX


def _canonical_hash(value: Any) -> str:
    try:
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()
    except (TypeError, ValueError):
        _fail()
    raise AssertionError("unreachable")


def authenticate(attempt_path: str | Path) -> tuple[dict[str, Any], dict[str, str]]:
    """Validate the completed evaluation attempt and its recorded hashes."""

    attempt = Path(attempt_path)
    try:
        failure = attempt / "failure.json"
        if attempt.is_symlink() or not attempt.is_dir() or failure.exists() or failure.is_symlink():
            _fail()
    except OSError:
        _fail()
    paths = {name: attempt / name for name in _FILES}
    for path in paths.values():
        _regular(path)
    protocol, aggregate = _json(paths["protocol.json"]), _json(paths["aggregate.json"])
    manifest, completed = _json(paths["manifest.json"]), _json(paths["completed.json"])
    protocol_sha, aggregate_sha, manifest_sha = (_sha(paths["protocol.json"]), _sha(paths["aggregate.json"]),
                                                  _sha(paths["manifest.json"]))
    expected_protocol = {"schema", "stage", "status", "parameters", "source_binding", "code_sha256",
                         "dependency", "patient_level_output_emitted"}
    if (set(protocol) != expected_protocol or protocol["schema"] != "bran-v5-quantile-protocol-v1"
            or protocol["stage"] != "evaluate" or protocol["status"] != "frozen_before_execution"
            or protocol["parameters"] != runner.PARAMETERS or protocol["patient_level_output_emitted"] is not False
            or type(protocol["source_binding"]) is not dict or not protocol["source_binding"]
            or type(protocol["dependency"]) is not dict or set(protocol["dependency"]) != {"protocol_sha256", "aggregate_sha256"}
            or not all(_hex(protocol["dependency"][key]) for key in protocol["dependency"])
            or type(protocol["code_sha256"]) is not dict or set(protocol["code_sha256"]) != set(runner.CODE)):
        _fail()
    root = Path(__file__).resolve().parent
    for name in runner.CODE:
        try:
            local = root / name
            if (not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts or local.is_symlink()
                    or not local.is_file() or not _hex(protocol["code_sha256"][name])
                    or protocol["code_sha256"][name] != _sha(local)):
                _fail()
        except (OSError, KeyError):
            _fail()
    if (set(aggregate) != {"schema", "status", "protocol_sha256", "result", "patient_level_output_emitted",
                           "candidate_promoted", "full_aggregate_replayed_exactly", "checkpoint_replay_exact", "elapsed_seconds"}
            or aggregate["schema"] != "bran-v5-quantile-evaluation-aggregate-v1" or aggregate["status"] != "completed"
            or aggregate["protocol_sha256"] != protocol_sha or aggregate["patient_level_output_emitted"] is not False
            or aggregate["candidate_promoted"] is not False or aggregate["full_aggregate_replayed_exactly"] is not True
            or aggregate["checkpoint_replay_exact"] is not True or type(aggregate["elapsed_seconds"]) not in (int, float)
            or not math.isfinite(aggregate["elapsed_seconds"]) or aggregate["elapsed_seconds"] < 0):
        _fail()
    if (set(manifest) != {"protocol_sha256", "aggregate_sha256", "patient_level_output_emitted"}
            or manifest["protocol_sha256"] != protocol_sha or manifest["aggregate_sha256"] != aggregate_sha
            or manifest["patient_level_output_emitted"] is not False):
        _fail()
    if (set(completed) != {"status", "protocol_sha256", "aggregate_sha256", "manifest_sha256",
                           "patient_level_output_emitted", "candidate_promoted", "scientific_goal_achieved"}
            or completed["status"] != "authenticated_completed" or completed["protocol_sha256"] != protocol_sha
            or completed["aggregate_sha256"] != aggregate_sha or completed["manifest_sha256"] != manifest_sha
            or completed["patient_level_output_emitted"] is not False or completed["candidate_promoted"] is not False
            or completed["scientific_goal_achieved"] is not False):
        _fail()
    try:
        evaluation.validate_result(aggregate["result"])
    except Exception:
        _fail()
    return aggregate, {"protocol_sha256": protocol_sha, "aggregate_sha256": aggregate_sha,
                       "source_manifest_sha256": manifest_sha,
                       "recorded_source_binding_sha256": _canonical_hash(protocol["source_binding"]),
                       "recorded_fit_dependency_sha256": _canonical_hash(protocol["dependency"])}


def _projection(result: dict[str, Any], pins: dict[str, str]) -> dict[str, Any]:
    """Deep-copy the validated field and primary reports."""

    return {"schema": "bran-v5-quantile-editable-data-v1", "provenance": dict(pins),
            "primary": copy.deepcopy(result["primary"]), "fields": copy.deepcopy(result["fields"]),
            "bootstrap_draws": result["bootstrap_draws"], "bootstrap_seed": result["bootstrap_seed"],
            "minimum_valid_draws": result["minimum_valid_draws"], "interval_level": result["interval_level"],
            "result_flags": {key: result[key] for key in evaluation.FLAGS}}


def _metric(value: dict[str, Any]) -> str:
    if value["status"] != "supported":
        return value["status"]
    return f"{value['estimate']:.3f} [{value['ci95'][0]:.3f}, {value['ci95'][1]:.3f}]"


def _primary(primary: dict[str, Any]) -> str:
    if primary["status"] != "supported":
        return "Unsupported because one or more required whole-context/field cells did not meet the fixed rule."
    statement = "eligible for the limited distribution-quality statement" if primary["eligible_limited_distribution_improvement"] else "not eligible for a distribution-quality improvement statement"
    return f"Q1 minus native standardized interval score: {_metric(primary)}; {statement}."


def _absolute_row(arms: dict[str, dict[str, Any]], name: str) -> str:
    return f"| {name} | {_metric(arms['native']['mae'])} | {_metric(arms['native']['bias'])} | {_metric(arms['native']['rmse'])} | {_metric(arms['native']['interval_score'])} | {_metric(arms['native']['mean_width'])} | {_metric(arms['native']['coverage'])} | {_metric(arms['quantile']['mae'])} | {_metric(arms['quantile']['bias'])} | {_metric(arms['quantile']['rmse'])} | {_metric(arms['quantile']['interval_score'])} | {_metric(arms['quantile']['mean_width'])} | {_metric(arms['quantile']['coverage'])} |"


def _difference_row(difference: dict[str, dict[str, Any]], name: str) -> str:
    return f"| {name} | {_metric(difference['mae'])} | {_metric(difference['bias'])} | {_metric(difference['rmse'])} | {_metric(difference['interval_score'])} | {_metric(difference['mean_width'])} | {_metric(difference['coverage'])} |"


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# V5 Q1 supervised conditional-quantile attachment",
        "",
        "Q1 keeps the same frozen V5 M state and native CBC point head, then attaches a separately supervised noncrossing conditional-quantile decoder. Calibration is fit separately within the existing fold halves. This is a fixed-fit reused-development evaluation, not external validation or a transport guarantee.",
        "",
        "No encoder or native head was changed or promoted. This report makes no clinical-use, blood-draw replacement, or calibrated-abstention claim.",
        "",
        "## Primary distribution-quality contrast",
        "",
        _primary(payload["primary"]),
        "",
        "The primary averages all 18 required field/context cells across the two whole-CBC contexts in frozen-IQR standardized interval-score units. It is unavailable rather than averaged over a favorable subset.",
    ]
    for pattern in evaluation.PATTERNS:
        lines.extend(["", f"## {pattern}", "", "### Overall all-nine assay metrics", "",
                      "All values use original assay units except coverage. Brackets are absolute fixed-fit 95% CIs from the paired within-fold participant bootstrap.", "",
                      "| Assay (unit) | Native MAE | Native bias | Native RMSE | Native interval score | Native width | Native coverage | Q1 MAE | Q1 bias | Q1 RMSE | Q1 interval score | Q1 width | Q1 coverage |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for field in CBC_FIELDS:
            group = payload["fields"][pattern][field]["overall"]
            if group["status"] != "supported":
                lines.append(f"| {field} ({_UNITS[field]}) | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} |")
            else:
                lines.append(_absolute_row(group["arms"], f"{field} ({_UNITS[field]})"))
        lines.extend(["", "### Q1 minus native paired differences", "",
                      "| Assay (unit) | Δ MAE | Δ bias | Δ RMSE | Δ interval score | Δ width | Δ coverage |", "|---|---:|---:|---:|---:|---:|---:|"])
        for field in CBC_FIELDS:
            group = payload["fields"][pattern][field]["overall"]
            if group["status"] != "supported":
                lines.append(f"| {field} ({_UNITS[field]}) | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} | {group['status']} |")
            else:
                lines.append(_difference_row(group["quantile_minus_native"], f"{field} ({_UNITS[field]})"))
        low = payload["fields"][pattern]["hemoglobin"]["low_hb_research_stratum"]
        lines.extend(["", "### Hb <12 g/dL research stratum", ""])
        if low["status"] != "supported":
            lines.append("Withheld under the predeclared low-Hb/complement support rule.")
        else:
            lines.extend(["| Method | MAE | Bias | RMSE | Interval score | Mean width | Coverage |", "|---|---:|---:|---:|---:|---:|---:|"])
            for method, label in (("native", "Native"), ("quantile", "Q1 quantile")):
                arm = low["arms"][method]
                lines.append(f"| {label} | {_metric(arm['mae'])} | {_metric(arm['bias'])} | {_metric(arm['rmse'])} | {_metric(arm['interval_score'])} | {_metric(arm['mean_width'])} | {_metric(arm['coverage'])} |")
            lines.extend(["", "Paired Q1-minus-native low-Hb differences:", "",
                          "| Δ MAE | Δ bias | Δ RMSE | Δ interval score | Δ width | Δ coverage |",
                          "|---:|---:|---:|---:|---:|---:|",
                          _difference_row(low["quantile_minus_native"], "Q1 minus native").replace("| Q1 minus native | ", "|", 1)])
    lines.extend(["", "## Provenance", "", f"- Protocol SHA-256: `{payload['provenance']['protocol_sha256']}`",
                  f"- Aggregate SHA-256: `{payload['provenance']['aggregate_sha256']}`",
                  f"- Recorded source-binding SHA-256: `{payload['provenance']['recorded_source_binding_sha256']}`",
                  "- The editable JSON is an exact deep copy of validator-approved closed field and primary aggregates; it contains no rows, predictions, states, calibration scores, quantiles, thresholds, or bootstrap draws."])
    return "\n".join(lines) + "\n"


def export(attempt_path: str | Path, output_dir: str | Path) -> dict[str, str]:
    """Check a completed evaluation and write a new report directory with aggregates only."""

    aggregate, pins = authenticate(attempt_path)
    output = Path(output_dir)
    try:
        if output.exists() or output.is_symlink():
            _fail()
        output.mkdir(parents=False)
    except OSError:
        _fail()
    payload = _projection(aggregate["result"], pins)
    try:
        (output / "editable-data.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (output / "report.md").write_text(_markdown(payload), encoding="utf-8")
        manifest = {"schema": "bran-v5-quantile-report-manifest-v1", **pins,
                    "exporter_sha256": _sha(Path(__file__).resolve()),
                    "output_sha256": {name: _sha(output / name) for name in ("report.md", "editable-data.json")},
                    "aggregate_only": True, "research_only_not_clinical_use": True}
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except OSError:
        _fail()
    return {"report": str(output / "report.md"), "editable_data": str(output / "editable-data.json"),
            "manifest": str(output / "manifest.json")}
