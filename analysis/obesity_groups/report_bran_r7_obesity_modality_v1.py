"""Clinical report writer for the R7 obesity modality analysis.

The loader requires a separate audit record of the saved files before opening
the aggregate. It imports only the result kernel after those checks and never
imports source loaders, model runners or inference code.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_MODALITY_2026-10-22"
AUDIT_RECEIPT = WORK / "saved_audit_receipt.json"
OUTPUT = ROOT / "BRAN_R7_OBESITY_MODALITY_REPORT_V1_2026-10-22"
RECEIPT_SCHEMA = "bran-r7-obesity-modality-saved-audit-receipt-v1"
CHECKPOINT = "1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e"
ANALYSIS_SCHEMA = "bran-r7-obesity-modality-v1"
FALSE_FLAGS = {
    "patient_rows_values_identifiers_states_or_assignments_emitted": False,
    "bootstrap_draws_emitted": False,
    "encoder_fitted_or_changed": False,
    "historical_failed_gate_changed": False,
    "independent_external_replication": False,
    "novel_subtype_or_clinical_utility_claimed": False,
}
ROUTE_LABELS = {
    "blood": "Blood plus age",
    "retinal": "Retina plus age",
    "combined": "Blood plus retina plus age",
}
ARM_LABELS = {
    "blood": "Blood plus age target versus the other groups",
    "retinal": "Retina plus age target versus the other groups",
    "combined": "Blood plus retina plus age target versus the other groups",
    "combined_minus_blood": "Combined minus blood adjusted contrast",
    "combined_minus_retinal": "Combined minus retinal adjusted contrast",
}


class ReportError(ValueError):
    """Raised when the saved audit binding or validated aggregate fails."""


def _kernel():
    """Load the schema validator only after the saved audit record is checked."""
    return importlib.import_module("bran_r7_obesity_modality_v1")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ReportError("saved_input_must_be_a_regular_unlinked_file")
    if path.stat().st_size > 20_000_000:
        raise ReportError("saved_input_exceeds_size_limit")

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ReportError("duplicate_json_key")
            result[key] = value
        return result

    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=unique_pairs,
            parse_constant=lambda _value: (_ for _ in ()).throw(
                ReportError("nonfinite_json_constant")),
        )
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ReportError("saved_json_could_not_be_read") from error
    if type(value) is not dict:
        raise ReportError("saved_json_root_must_be_object")
    return value


def _canonical_sha(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _hash_bindings(value: Any, prefix: str = "") -> dict[str, str]:
    result = {}
    if isinstance(value, dict):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if (str(key).lower().endswith("sha256") and isinstance(item, str)
                    and len(item) == 64 and all(ch in "0123456789abcdef" for ch in item)):
                result[name] = item
            else:
                result.update(_hash_bindings(item, name))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            result.update(_hash_bindings(item, f"{prefix}[{index}]"))
    return result


def load_audited_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, str]]:
    """Open only the exact protocol and aggregate pinned by a saved audit."""
    receipt = _read_json(AUDIT_RECEIPT)
    expected_keys = {"schema", "status", "protocol_path", "aggregate_path",
                     "protocol_sha256", "aggregate_sha256"}
    if set(receipt) != expected_keys or receipt.get("schema") != RECEIPT_SCHEMA:
        raise ReportError("saved_audit_receipt_schema_mismatch")
    if receipt.get("status") != "saved_audit_passed_without_patient_or_model_access":
        raise ReportError("saved_only_audit_not_passed")

    try:
        protocol_path = Path(receipt["protocol_path"])
        aggregate_path = Path(receipt["aggregate_path"])
    except (TypeError, ValueError) as error:
        raise ReportError("saved_audit_receipt_path_invalid") from error
    if (not protocol_path.is_absolute() or not aggregate_path.is_absolute()
            or protocol_path.name != "protocol.json" or aggregate_path.name != "aggregate.json"
            or protocol_path.parent != aggregate_path.parent
            or protocol_path.parent.parent != ROOT
            or not protocol_path.parent.name.startswith("BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT")):
        raise ReportError("saved_audit_receipt_path_mismatch")
    if protocol_path.resolve() != protocol_path or aggregate_path.resolve() != aggregate_path:
        raise ReportError("saved_audit_receipt_path_not_canonical")
    for key, path in (("protocol_path", protocol_path), ("aggregate_path", aggregate_path)):
        if receipt[key] != str(path):
            raise ReportError("saved_audit_receipt_path_mismatch")
    protocol_sha = sha256(protocol_path)
    aggregate_sha = sha256(aggregate_path)
    if receipt["protocol_sha256"] != protocol_sha or receipt["aggregate_sha256"] != aggregate_sha:
        raise ReportError("saved_audit_receipt_hash_mismatch")

    protocol = _read_json(protocol_path)
    aggregate = _read_json(aggregate_path)
    if protocol.get("checkpoint_sha256") != CHECKPOINT:
        raise ReportError("protocol_checkpoint_mismatch")
    if protocol.get("contract_sha256") != sha256(WORK / "CONTRACT.txt"):
        raise ReportError("protocol_contract_hash_mismatch")
    if protocol.get("status") != "frozen_before_new_projection_inference_or_clustering":
        raise ReportError("protocol_status_mismatch")
    if aggregate.get("protocol_sha256") != protocol_sha:
        raise ReportError("aggregate_protocol_binding_mismatch")
    _verify_analysis_code(protocol)
    kernel_module = _kernel()
    _validate_aggregate_envelope(aggregate, protocol_sha, kernel_module)
    return receipt, protocol, aggregate, {
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": aggregate_sha,
        "saved_audit_receipt_sha256": sha256(AUDIT_RECEIPT),
        "contract_sha256": sha256(WORK / "CONTRACT.txt"),
        "source_binding_sha256": _canonical_sha(protocol.get("source_binding", {})),
        "source_audit_sha256": _canonical_sha(protocol.get("source_audit", {})),
        "source_hash_bindings": {
            **_hash_bindings(protocol.get("source_binding", {}), "source_binding"),
            **_hash_bindings(protocol.get("source_audit", {}), "source_audit"),
        },
        "reporting_code_sha256": sha256(Path(__file__).resolve()),
    }


def _verify_analysis_code(protocol: dict[str, Any]) -> None:
    code_hashes = protocol.get("code_sha256")
    if not isinstance(code_hashes, dict) or not code_hashes:
        raise ReportError("protocol_code_hash_map_missing")
    for relative, expected in code_hashes.items():
        if (not isinstance(relative, str) or not isinstance(expected, str)
                or len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected)):
            raise ReportError("protocol_code_hash_entry_invalid")
        candidate = Path(relative)
        if candidate.is_absolute() or ".." in candidate.parts:
            raise ReportError("protocol_code_path_invalid")
        path = ROOT / candidate
        if path.is_symlink() or not path.is_file():
            raise ReportError("protocol_code_path_not_regular")
        try:
            path.resolve(strict=True).relative_to(ROOT)
        except (OSError, ValueError) as error:
            raise ReportError("protocol_code_path_outside_workspace") from error
        if sha256(path) != expected:
            raise ReportError("protocol_code_hash_mismatch")


def _validate_aggregate_envelope(aggregate: dict[str, Any], protocol_sha: str, kernel_module) -> None:
    """Validate the runner envelope and delegate result schemas to the result kernel."""
    expected = {
        "schema", "status", "protocol_sha256", "source_support", "result",
        "independent_source_projection_equal", "independent_checkpoint_routes_equal",
        "independent_fixed_analysis_equal", *FALSE_FLAGS,
    }
    if set(aggregate) != expected:
        raise ReportError("aggregate_envelope_keys_mismatch")
    if (aggregate["schema"] != ANALYSIS_SCHEMA + "-aggregate"
            or aggregate["status"] != "completed_exploratory_analysis"
            or aggregate["protocol_sha256"] != protocol_sha
            or aggregate["independent_source_projection_equal"] is not True
            or type(aggregate["independent_checkpoint_routes_equal"]) is not bool
            or aggregate["independent_checkpoint_routes_equal"] is not aggregate["independent_fixed_analysis_equal"]
            or any(aggregate[key] is not expected_value for key, expected_value in FALSE_FLAGS.items())):
        raise ReportError("aggregate_envelope_value_mismatch")
    support = aggregate["source_support"]
    if not isinstance(support, dict) or support.get("status") not in {"supported", "unsupported"}:
        raise ReportError("aggregate_source_support_invalid")
    if support["status"] == "supported":
        result = aggregate["result"]
        if not isinstance(result, dict) or set(result) != {"structure", "clinical"}:
            raise ReportError("aggregate_result_shape_mismatch")
        if not kernel_module.validate_structure_summary(result["structure"]):
            raise ReportError("structure_result_validator_rejected_input")
        if not kernel_module.validate_analysis_report(result["clinical"]):
            raise ReportError("clinical_result_validator_rejected_input")
    elif aggregate["result"] != {"status": "unsupported", "reason": "date_linked_source_support"}:
        raise ReportError("unsupported_source_result_mismatch")


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "not estimated"
    return f"{float(value):.{digits}f}"


def _fmt_p(value: Any) -> str:
    if value is None:
        return "not estimated"
    return f"{float(value):.3g}"


def _interval(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if value is None:
        return "not estimated"
    return f"{_fmt(value[0])} to {_fmt(value[1])}"


def _supported_mean(profile: dict[str, Any], field: str) -> float | None:
    cell = profile.get(field, {})
    if cell.get("status") != "reported":
        return None
    value = cell.get("mean")
    return float(value) if type(value) in (float, int) and math.isfinite(float(value)) else None


def _profile_for_role(structure: dict[str, Any], clinical: dict[str, Any],
                      route: str, role: str) -> dict[str, Any]:
    if role == "characterization":
        return structure["routes"][route]["profiles"]
    return clinical.get("profiles", {}).get(route, {"status": "unsupported", "groups": {}})


def _target_mean_pattern(structure: dict[str, Any], clinical: dict[str, Any], role: str) -> str:
    role_profiles = "characterization" if role == "characterization fold" else "evaluation"
    profiles = _profile_for_role(structure, clinical, "combined", role_profiles)
    if profiles.get("status") != "supported":
        return f"The combined route has no releasable {role} group means, so the BMI and glucose pattern cannot be assessed."
    target = structure.get("target_combined_label")
    if target not in (0, 1, 2):
        return f"No R7-H group was selected, so the {role} BMI and glucose pattern cannot be assessed."
    means = profiles["groups"]
    bmi = {g: _supported_mean(means[str(g)], "bmi") for g in range(3)}
    glucose = {g: _supported_mean(means[str(g)], "raw_cgm") for g in range(3)}
    others = [g for g in range(3) if g != target]
    if any(bmi[g] is None or glucose[g] is None for g in range(3)):
        return f"At least one combined-route {role} BMI or glucose mean is suppressed, so the pattern cannot be assessed from released means."
    not_highest_bmi = bmi[target] < max(bmi[g] for g in others)
    lowest_bmi = all(bmi[target] < bmi[g] for g in others)
    higher_glucose = all(glucose[target] > glucose[g] for g in others)
    if not_highest_bmi and higher_glucose:
        bmi_detail = ("It also had the lowest mean BMI." if lowest_bmi
                      else "Its mean BMI was below at least one other group, but was not the lowest.")
        return (f"In {role}, R7-H had the highest combined-route mean glucose "
                f"({_fmt(glucose[target])} mg/dL) and a mean BMI of {_fmt(bmi[target])}, "
                f"which was not the highest. {bmi_detail} These descriptive group means do not establish a subtype.")
    if higher_glucose:
        return (f"In {role}, R7-H had the highest combined-route mean glucose "
                f"({_fmt(glucose[target])} mg/dL), but also had the highest mean BMI. "
                "The requested higher-glucose without highest-BMI pattern was not present.")
    return f"In {role}, released combined-route means did not show R7-H as the highest-glucose group without the highest BMI."


def _route_status_lines(structure: dict[str, Any]) -> list[str]:
    lines = ["Route support and partition stability are separate checks."]
    for route in ("blood", "retinal", "combined"):
        item = structure["routes"][route]
        support = item["support"]
        row_ok = support["cohort_row_support"]
        group_ok = support["all_groups_at_least_20"]
        stability = item["stability"]
        stability_status = stability.get("status", "not available")
        if stability_status in ("stable", "stability_gate_failed"):
            char_ari = stability.get("characterization_ari")
            eval_ari = stability.get("evaluation_ari")
            char_median = char_ari.get("q500") if isinstance(char_ari, dict) else None
            eval_median = eval_ari.get("q500") if isinstance(eval_ari, dict) else None
            stability_status += (
                f" with {stability['successful_bootstraps']} successful refits, "
                f"characterization ARI median {_fmt(char_median, 3)} "
                f"and evaluation ARI median {_fmt(eval_median, 3)}")
        lines.append(
            f"{ROUTE_LABELS[route]} has route status {item['status']}. Row support passes by role "
            f"discovery {row_ok['discovery']}, characterization {row_ok['characterization']}, "
            f"evaluation {row_ok['evaluation']}. All groups meet the minimum of 20 by role "
            f"discovery {group_ok['discovery']}, characterization {group_ok['characterization']}, "
            f"evaluation {group_ok['evaluation']}. Stability status is {stability_status}."
        )
    return lines


def _estimate_rows(clinical: dict[str, Any], structure: dict[str, Any] | None) -> list[dict[str, str]]:
    route_stability = {}
    route_status = {}
    if structure is not None:
        for route in ("blood", "retinal", "combined"):
            route_stability[route] = structure["routes"][route]["stability"]["status"]
            route_status[route] = structure["routes"][route]["status"]
    estimates = clinical.get("estimates", {}) if clinical.get("status") == "supported" else {}
    route_keys = {"combined_minus_blood": ("combined", "blood"),
                  "combined_minus_retinal": ("combined", "retinal")}
    rows = []
    for key in ("blood", "retinal", "combined", "combined_minus_blood", "combined_minus_retinal"):
        record = estimates.get(key)
        status = record["status"] if record else "unsupported"
        component = route_keys.get(key)
        stability = (" / ".join(route_stability.get(route, "not available") for route in component)
                     if component else route_stability.get(key, "not available"))
        route_state = (" / ".join(route_status.get(route, "not available") for route in component)
                       if component else route_status.get(key, "not available"))
        rows.append({
            "test": key,
            "clinical_question": ARM_LABELS[key],
            "status": status,
            "estimate_mg_dl": "" if not record or record["estimate"] is None else _fmt(record["estimate"], 4),
            "marginal_95_ci_low": "" if not record or record["ci95"] is None else _fmt(record["ci95"][0], 4),
            "marginal_95_ci_high": "" if not record or record["ci95"] is None else _fmt(record["ci95"][1], 4),
            "bonferroni_99_ci_low": "" if not record or record["ci99"] is None else _fmt(record["ci99"][0], 4),
            "bonferroni_99_ci_high": "" if not record or record["ci99"] is None else _fmt(record["ci99"][1], 4),
            "bootstrap_tail_p": "" if not record else _fmt_p(record["bootstrap_tail_p"]),
            "holm_adjusted_p": "" if not record else _fmt_p(record["holm_p"]),
            "route_status": route_state,
            "partition_stability": stability,
            "interval_note": "conditional on fixed encoder, groups, alignment, target, and context",
        })
    return rows


def _group_mean_rows(structure: dict[str, Any] | None,
                     clinical: dict[str, Any] | None) -> list[dict[str, str]]:
    rows = []
    if structure is None:
        return rows
    for role in ("characterization", "evaluation"):
        for route in ("blood", "retinal", "combined"):
            route_item = structure["routes"][route]
            profiles = _profile_for_role(structure, clinical or {}, route, role)
            crosswalk = route_item["combined_label_to_route_label"]
            for ref_group in range(3):
                native = None if crosswalk is None else crosswalk[str(ref_group)]
                profile = (profiles["groups"].get(str(ref_group), {})
                           if profiles.get("status") == "supported" else {})
                is_target = native is not None and native == route_item["target_label"]
                for field in ("raw_cgm", "bmi", "hba1c", "age"):
                    cell = profile.get(field, {})
                    reported = cell.get("status") == "reported"
                    rows.append({
                        "role": role,
                        "route": route,
                        "route_definition": ROUTE_LABELS[route],
                        "combined_reference_group": str(ref_group),
                        "route_native_group": "" if native is None else str(native),
                        "target_r7_h": ("not assigned" if native is None or route_item["target_label"] is None
                                        else "yes" if is_target else "no"),
                        "measure": field,
                        "unit": {"raw_cgm": "mg/dL", "bmi": "kg/m^2", "hba1c": "%", "age": "years"}[field],
                        "status": cell.get("status", "unsupported"),
                        "mean": _fmt(cell["mean"], 4) if reported else "",
                    })
    return rows


def _tsv(rows: list[dict[str, str]], columns: tuple[str, ...]) -> str:
    def clean(value: Any) -> str:
        return str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return "\t".join(columns) + "\n" + "".join(
        "\t".join(clean(row[column]) for column in columns) + "\n" for row in rows)


def render_report(protocol: dict[str, Any], aggregate: dict[str, Any]) -> tuple[str, str, str]:
    """Render the report text, estimates and released group means."""
    source_support = aggregate["source_support"]
    lines = ["R7 obesity modality comparison", "", "Clinical reading", ""]
    structure = None
    if source_support.get("status") != "supported":
        lines.extend([
            "The date-linked source eligibility gate was not supported. No route clustering or clinical estimate is available.",
            "The report preserves this as an unsupported source result and does not interpret it as a null effect.",
        ])
        clinical = {"status": "unsupported"}
    else:
        result = aggregate["result"]
        structure = result["structure"]
        clinical = result["clinical"]
        lines.extend([
            "This is a developmental R7 follow-up in previously exposed AI-READI data. It is not an untouched replication of the earlier whole-trace grouping result.",
            "The outcome is mean glucose from the authenticated date-linked ten-day CGM window. R7-H is a new analysis label selected as the combined-route group with the highest raw characterization-fold mean. It is not the historical G2 identity and is not a validated subtype.",
            "The three matched routes use blood plus age, retina plus age, and blood plus retina plus age. BMI is excluded from all encoded states and enters only as familiar adjustment context and a reported profile measure.",
            "The adjusted target-versus-rest estimates condition on age, BMI, HbA1c, their discovery-standardized squared terms when retained, and the fraction of observed eligible blood fields. They describe conditional associations in the held-out evaluation fold, not causal effects or future risk.",
            "The direct combined-minus-blood estimate tests whether retinal information changes adjusted separation relative to blood plus age. A positive interval above zero would support a positive increment in this developmental analysis. A difference between arm-specific significance results is not evidence of an increment.",
            "Intervals condition on the fitted encoder, clustering, label alignment, selected target, and context. They omit encoder, representation, clustering, alignment, target-selection, and context-fitting uncertainty.",
            "All three route contrasts and both direct differences belong to one five-test family. The analysis reports marginal 95 percent intervals, Bonferroni 99 percent intervals, bootstrap-tail p values, and Holm-adjusted p values. Unsupported positions remain visible and are not assigned a zero estimate.",
            "The analysis uses fixed K of 3, discovery folds 0 through 2 for partitions, fold 3 for characterization and target selection, and fold 4 for evaluation. Group support and partition stability are reported separately.",
            "The selected target, K, and grouping rules are not changed in response to evaluation outcomes.",
            "No AUROC is used for this clinical question. Group means are descriptive and are released only when disclosure thresholds are met.",
            "",
            _target_mean_pattern(structure, clinical, "characterization fold"),
            _target_mean_pattern(structure, clinical, "evaluation fold"),
            "",
        ])
        lines.extend(_route_status_lines(structure))
        lines.append("")
        if clinical.get("status") != "supported":
            lines.append(
                f"The held-out clinical analysis status is {clinical.get('status', 'unsupported')}. No route or increment estimate is available. This is an unsupported analysis, not evidence of no association."
            )
        else:
            route_est = clinical["estimates"]
            for key, short in (("blood", "Blood plus age"), ("retinal", "Retina plus age"),
                               ("combined", "Blood plus retina plus age")):
                record = route_est[key]
                if record["status"] == "reported":
                    lines.append(
                        f"{short} adjusted target-versus-rest difference was {_fmt(record['estimate'])} mg/dL. "
                        f"The marginal 95 percent interval was {_interval(record, 'ci95')} and the Bonferroni "
                        f"99 percent interval was {_interval(record, 'ci99')}. Holm-adjusted p was {_fmt_p(record['holm_p'])}."
                    )
                else:
                    lines.append(f"{short} adjusted target-versus-rest difference was unsupported. No estimate or interval is reported.")
            for key, short in (("combined_minus_blood", "Combined minus blood"),
                               ("combined_minus_retinal", "Combined minus retina")):
                record = route_est[key]
                if record["status"] != "reported":
                    lines.append(f"The {short.lower()} contrast was unsupported. No estimate or interval is reported.")
                    continue
                sign = ("positive" if record["ci99"][0] > 0 else
                        "negative" if record["ci99"][1] < 0 else
                        "not separated from zero by the 99 percent interval")
                lines.append(
                    f"The {short.lower()} contrast was {_fmt(record['estimate'])} mg/dL with a marginal 95 percent "
                    f"interval of {_interval(record, 'ci95')} and a Bonferroni 99 percent interval of "
                    f"{_interval(record, 'ci99')}. The 99 percent interval was {sign}. "
                    f"Holm-adjusted p was {_fmt_p(record['holm_p'])}."
                )
            if route_est["combined_minus_blood"]["status"] == "reported" and route_est["combined_minus_blood"]["ci99"][0] > 0:
                lines.append("For the primary retinal increment, the combined-route adjusted contrast exceeded the blood-route contrast with a 99 percent interval above zero. This is conditional developmental evidence and does not establish a biological subtype or clinical utility.")
            else:
                lines.append("The primary retinal increment was not established by a 99 percent interval above zero.")
            lines.append("The kernel classifies these associations as exploratory fixed-partition results and does not make a stable-subtype claim.")

    lines.extend([
        "",
        "Interpretation limits",
        "",
        "The same AI-READI source and retained R7 frame have prior development and analysis exposure. Fold 4 was excluded from encoder fitting, but this analysis is not an independent external replication. The date-linked ten-day glucose endpoint differs from the older cached whole-trace grouping target, so the result is a follow-up of the question rather than a replication of the old G2 grouping.",
        "Earlier CGM variability tests and older grouping results remain unchanged by this follow-up.",
        "The group label is a fixed analysis target. It does not identify a novel or validated biological subtype. An unstable but structurally supported route may still have a conditional association, which remains exploratory. Support failure, instability, and a null estimate are distinct outcomes.",
        "",
    ])

    estimate_rows = _estimate_rows(clinical, structure)
    estimates_tsv = _tsv(estimate_rows, (
        "test", "clinical_question", "status", "estimate_mg_dl",
        "marginal_95_ci_low", "marginal_95_ci_high", "bonferroni_99_ci_low",
        "bonferroni_99_ci_high", "bootstrap_tail_p", "holm_adjusted_p",
        "route_status", "partition_stability", "interval_note"))
    group_rows = _group_mean_rows(structure, clinical)
    group_means_tsv = _tsv(group_rows, (
        "role", "route", "route_definition", "combined_reference_group",
        "route_native_group", "target_r7_h", "measure", "unit", "status", "mean"))
    return "\n".join(lines).rstrip() + "\n", estimates_tsv, group_means_tsv


def write_report() -> dict[str, Any]:
    _receipt, protocol, aggregate, bindings = load_audited_inputs()
    if OUTPUT.exists() or OUTPUT.is_symlink():
        raise ReportError("report_output_exists_refusing_overwrite")
    prose, estimates, means = render_report(protocol, aggregate)
    OUTPUT.mkdir(mode=0o700)
    artifacts = {
        "clinical_reading.txt": prose.encode("utf-8"),
        "estimates.tsv": estimates.encode("utf-8"),
        "group_means.tsv": means.encode("utf-8"),
    }
    output_hashes = {}
    for name, payload in artifacts.items():
        fd = os.open(OUTPUT / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        output_hashes[name] = hashlib.sha256(payload).hexdigest()
    report_manifest = {
        "schema": "bran-r7-obesity-modality-report-manifest-v1",
        "audit_receipt_sha256": bindings["saved_audit_receipt_sha256"],
        "protocol_path": str(_receipt["protocol_path"]),
        "aggregate_path": str(_receipt["aggregate_path"]),
        "protocol_sha256": bindings["protocol_sha256"],
        "aggregate_sha256": bindings["aggregate_sha256"],
        "contract_sha256": bindings["contract_sha256"],
        "source_binding_sha256": bindings["source_binding_sha256"],
        "source_audit_sha256": bindings["source_audit_sha256"],
        "source_hash_bindings": bindings["source_hash_bindings"],
        "reporting_code_sha256": bindings["reporting_code_sha256"],
        "analysis_code_sha256": protocol["code_sha256"],
        "output_sha256": output_hashes,
        "checkpoint_sha256": protocol["checkpoint_sha256"],
        "status": aggregate["status"],
    }
    manifest_payload = (json.dumps(report_manifest, sort_keys=True, indent=2,
                                   allow_nan=False) + "\n").encode("utf-8")
    fd = os.open(OUTPUT / "manifest.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(manifest_payload)
        stream.flush()
        os.fsync(stream.fileno())
    return {"status": "report_written", "output_dir": str(OUTPUT),
            "protocol_sha256": bindings["protocol_sha256"],
            "aggregate_sha256": bindings["aggregate_sha256"],
            "manifest_sha256": hashlib.sha256(manifest_payload).hexdigest(),
            "output_sha256": output_hashes}


def main() -> int:
    parser = argparse.ArgumentParser(description="Write the audited R7 obesity clinical reading and TSV summaries")
    parser.add_argument("--write", action="store_true", required=True)
    parser.parse_args()
    try:
        result = write_report()
    except ReportError as error:
        result = {"status": "report_not_written", "reason": str(error)}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "report_written" else 1


if __name__ == "__main__":
    raise SystemExit(main())
