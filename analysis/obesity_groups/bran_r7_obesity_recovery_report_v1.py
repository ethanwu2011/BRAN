"""Formatting of the aggregate R7-H recovery report."""
from __future__ import annotations

import math
from typing import Any, Mapping

import bran_r7_obesity_recovery_v1 as kernel


ARMS = ("G", "G_eye", "raw", "raw_eye", "state", "state_eye")
CONTRASTS = ("raw", "G", "state")
PROVENANCE_KEYS = (
    "model_name", "implementation", "fixed_target", "checkpoint_sha256",
    "protocol_sha256", "aggregate_sha256", "contract_sha256",
    "parent_protocol_sha256", "parent_aggregate_sha256", "prior_stability",
    "exposure",
)
HASH_KEYS = {
    "checkpoint_sha256", "protocol_sha256", "aggregate_sha256",
    "contract_sha256", "parent_protocol_sha256", "parent_aggregate_sha256",
}
FIXED_PROVENANCE_VALUES = {
    "model_name": "BRAN",
    "implementation": "R7",
    "fixed_target": "existing_combined_R7_H",
    "prior_stability": "stability_gate_failed",
    "exposure": "reused_development",
}
ARM_COLUMNS = (
    "arm", "status", "evaluation_membership_status",
    "characterization_call_rate_status", "logloss_mean",
    "logloss_ci95_low", "logloss_ci95_high", "brier_mean",
    "brier_ci95_low", "brier_ci95_high",
    "skill_vs_discovery_prevalence_constant", "evaluation_call_rate",
    "characterization_call_rate", "specificity", "sensitivity",
    "precision", "jaccard",
)
CONTRAST_COLUMNS = (
    "contrast", "status", "role", "mean_logloss_reduction", "ci95_low",
    "ci95_high", "ci_bonferroni_low", "ci_bonferroni_high",
    "p_bootstrap", "p_holm", "n_success",
)
CELL_METRICS = ("specificity", "sensitivity", "precision", "jaccard")
MISSING = "Not estimated"


def render_report(validated_kernel_report: Mapping[str, Any],
                  provenance_safe: Mapping[str, str]) -> dict[str, str]:
    """Render three aggregate-only strings without I/O or result selection."""
    if not isinstance(validated_kernel_report, dict):
        raise TypeError("validated_kernel_report_must_be_dict")
    kernel.validate_report(validated_kernel_report)
    metadata = _validate_provenance(provenance_safe)
    return {
        "clinical_reading.txt": _clinical_reading(validated_kernel_report, metadata),
        "arm_metrics.tsv": _arm_table(validated_kernel_report),
        "eye_increments.tsv": _contrast_table(validated_kernel_report),
    }


def _validate_provenance(provenance: Mapping[str, str]) -> dict[str, str]:
    if not isinstance(provenance, Mapping):
        raise TypeError("provenance_safe_must_be_mapping")
    if set(provenance) - set(PROVENANCE_KEYS):
        raise ValueError("provenance_safe_contains_unapproved_key")
    cleaned = {}
    for key, value in provenance.items():
        if not isinstance(value, str) or not value or any(c in value for c in "\r\n\t"):
            raise ValueError("provenance_safe_values_must_be_single_line_strings")
        if key in FIXED_PROVENANCE_VALUES and value != FIXED_PROVENANCE_VALUES[key]:
            raise ValueError("provenance_safe_fixed_value_mismatch")
        if key in HASH_KEYS and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("provenance_safe_hash_invalid")
        cleaned[key] = value
    return cleaned


def _clinical_reading(report: Mapping[str, Any], metadata: Mapping[str, str]) -> str:
    lines = [
        "Recovery of the fixed combined R7-H obesity group",
        "",
        "This analysis evaluates recovery of the existing combined R7-H membership defined with blood and retinal information. It measures membership recovery, not clinical-outcome prediction. No AUROC is produced.",
        "",
        "The six prespecified arms are retained in full. G uses age, BMI, glucose, and HbA1c with fixed quadratic terms and observation flags. raw uses all eligible clinical fields and age. state uses the full-clinical-only R7 state with the G inputs. Each eye arm adds the separate retinal-only state to its matching baseline arm.",
        "",
        "The primary retinal increment is raw minus raw_eye log loss. The G and state increments are secondary. A positive baseline-minus-eye log-loss difference favors adding retinal information. Log loss in bits per person and Brier error are lower when recovery is better. The constant-prevalence skill is a supporting summary.",
        "",
        "The target retains glucose and HbA1c from its original blood inputs. This is construct overlap and does not establish a glycemia-independent target or independent retinal clinical utility. The original partition stability gate failed, and fold 4 has prior development exposure. This analysis is not new confirmation or independent external validation.",
        "",
        "Intervals are conditional on the fixed target, encoder, grouping, readout, and characterization threshold. They exclude uncertainty from fitting, selection, and prior development. These results do not establish that both modalities are necessary, a new subtype, biological synergy, or clinical utility. Weak recovery or a suppressed membership summary does not establish biological absence.",
        "",
        "All six arms and all three prespecified contrasts appear in the tables. Missing, suppressed, or unsupported numeric values are labeled Not estimated.",
        "",
        "Analysis status is " + report["status"] + ".",
    ]
    if report["status"] == "unsupported":
        lines.extend(("", "The prespecified analysis is unsupported. No arm or retinal increment is estimated."))
    if metadata:
        lines.extend(("", "Verified safe provenance metadata"))
        for key in PROVENANCE_KEYS:
            if key in metadata:
                lines.append(key + "=" + metadata[key])
    return "\n".join(lines) + "\n"


def _arm_table(report: Mapping[str, Any]) -> str:
    rows = ["\t".join(ARM_COLUMNS)]
    for arm in ARMS:
        item = report["arms"][arm]
        if item["status"] != "supported":
            values = [arm, "unsupported", "unsupported", "unsupported"] + [MISSING] * 13
        else:
            loss = item["logloss_bits_per_person"]
            brier = item["brier"]
            cells = item["cell_metrics"]
            cell_status = cells["status"]
            values = [
                arm,
                "supported",
                cell_status,
                item["characterization_call_rate_status"],
                _number(loss["mean"]),
                _number(loss["ci95"][0]),
                _number(loss["ci95"][1]),
                _number(brier["mean"]),
                _number(brier["ci95"][0]),
                _number(brier["ci95"][1]),
                _optional_number(item["skill_vs_discovery_prevalence_constant"]),
                _optional_number(item["evaluation_call_rate"]),
                _optional_number(item["characterization_call_rate"]),
            ]
            values.extend(_optional_number(cells[name]) for name in CELL_METRICS)
        rows.append("\t".join(values))
    return "\n".join(rows) + "\n"


def _contrast_table(report: Mapping[str, Any]) -> str:
    rows = ["\t".join(CONTRAST_COLUMNS)]
    for name in CONTRASTS:
        item = report["eye_increment_contrasts"][name]
        role = "primary" if name == "raw" else "secondary"
        if item["status"] != "supported":
            values = [name, "unsupported", role] + [MISSING] * 7 + [str(item["n_success"])]
        else:
            ci = item["ci95"]
            bonf = item["ci_bonferroni"]
            values = [
                name,
                "supported",
                role,
                _number(item["mean_logloss_reduction"]),
                _number(ci[0]),
                _number(ci[1]),
                _number(bonf[0]),
                _number(bonf[1]),
                _pvalue(item["p_bootstrap"]),
                _pvalue(item["p_holm"]),
                str(item["n_success"]),
            ]
        rows.append("\t".join(values))
    return "\n".join(rows) + "\n"


def _number(value: float) -> str:
    return f"{float(value):.4f}"


def _optional_number(value: Any) -> str:
    return MISSING if value is None else _number(value)


def _pvalue(value: Any) -> str:
    return MISSING if value is None else f"{float(value):.4g}"
