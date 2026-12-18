"""Report writer for the corrected R7-H recovery run. Reads saved files only.

The writer reads a completed aggregate, its audit record and the pinned code.
It does not import the analysis runner or any source or model code.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

import bran_r7_obesity_saved_bytes_v2 as saved_bytes
import bran_r7_obesity_recovery_v1 as kernel
import bran_r7_obesity_recovery_report_v1 as formatter
import bran_r7_obesity_recovery_report_check_v1 as checker


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_RECOVERY_2026-10-22"
RUN = ROOT / "BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1"
RECEIPT = WORK / "saved_audit_receipt_v2.json"
CONTRACT = WORK / "CONTRACT_V1.txt"
ADDENDUM = WORK / "SUPPRESSION_AUTHENTICATION_ADDENDUM_V1.txt"
ADMISSION = WORK / "ADMISSION_V5.json"
OUT = ROOT / "BRAN_R7_OBESITY_RECOVERY_REPORT_V3_2026-10-22"
SCHEMA = "bran-r7-obesity-recovery-report-bundle-v3"
RUN_SCHEMA = "bran-r7-obesity-recovery-v2"
ADMISSION_CODE_NAMES = {
    "run_bran_r7_obesity_recovery_v2.py",
    "test_run_bran_r7_obesity_recovery_v2.py",
    "bran_r7_obesity_fixed_target_v2.py",
    "test_bran_r7_obesity_fixed_target_v2.py",
    "bran_r7_obesity_saved_bytes_v2.py",
    "test_bran_r7_obesity_saved_bytes_v2.py",
    "bran_r7_obesity_recovery_routes_v1.py",
    "test_bran_r7_obesity_recovery_routes_v1.py",
    "bran_r7_obesity_recovery_v1.py",
    "test_bran_r7_obesity_recovery_v1.py",
    "BRAN_R7_OBESITY_RECOVERY_2026-10-22/CONTRACT_V1.txt",
    "BRAN_R7_OBESITY_RECOVERY_2026-10-22/SUPPRESSION_AUTHENTICATION_ADDENDUM_V1.txt",
}
ENVIRONMENT_PIN_NAME = "BRAN_R7_OBESITY_MODALITY_2026-10-22/ENVIRONMENT_PIN_V1.json"
CHECKPOINT_SHA256 = "1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e"
PARENT_PINS = {
    "attempt4_protocol": "5fe68d168dfbb9347af416d83ebb9a54f23c896b6a3ad2b42219dc05092ce6ef",
    "attempt4_aggregate": "9ef991ed6420026f35198887e5242f474b6655d740fd2d875604216e4878cd78",
    "attempt4_membership": "85787e145d4191c507c994418554b3569d0e73fbc4d6f84643e2d31ee50d8a30",
    "parent_acceptance": "d554a700cc388bc47ae3f2b3139af472052e836c97c4b5a376ae6fa18bea674a",
    "failed_attempt4_protocol": "0c8be2d6d23693315ef161442f931e46374ad9c096fee0c605543beefb6619d4",
    "failed_attempt4_failure": "6a822316bad170a9b9d51ae8be78e1c5767393c9d4e38b0c5bd7221255591fa8",
}
TECHNICAL_CORRECTION = {
    "addendum_sha256": "e8406fb2c142e875037116e749c7ca77fdcc7bff15b4d50e2976fdadf7789181",
    "failed_attempt4_protocol_sha256": "0c8be2d6d23693315ef161442f931e46374ad9c096fee0c605543beefb6619d4",
    "failed_attempt4_failure_sha256": "6a822316bad170a9b9d51ae8be78e1c5767393c9d4e38b0c5bd7221255591fa8",
    "historical_suppressed_fraction_policy": "preserve_null_and_mark_not_verifiable",
}
FLAGS = {
    "patient_rows_values_identifiers_states_assignments_scores_or_probabilities_emitted": False,
    "bootstrap_draws_emitted": False,
    "evaluation_cgm_used_for_recovery": False,
    "new_split_or_encoder_fitted": False,
    "original_failed_stability_gate_changed": False,
    "clinical_outcome_or_utility_claimed": False,
    "independent_external_replication": False,
}
RECEIPT_KEYS = {"status", "protocol_sha256", "aggregate_sha256", *FLAGS}
RUN_FILES = {"protocol.json", "progress.json", "aggregate.json", "completed.json"}
OUTPUT_NAMES = {
    "clinical_reading.txt", "arm_metrics.tsv", "eye_increments.tsv",
    "target_authentication.txt",
}
TARGET_RECEIPT_KEYS = {
    "status", "target_label_read_from_sealed_structure",
    "historical_assignment_digest_available",
    "historical_person_assignment_identity_verified",
    "combined_support_matches", "characterization_profiles_match",
    "characterization_fraction_check", "all_eligible_evaluation_fraction_check",
    "independent_reconstruction_equal",
}
FRACTION_CHECKS = {
    "exact_available_fractions_match",
    "not_verifiable_historically_suppressed",
}


class ReportError(ValueError):
    """Report verification failure with no data in its message."""


def _require(ok: bool) -> None:
    if not ok:
        raise ReportError("saved_recovery_report_contract_failed") from None


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    try:
        return saved_bytes.sha(path)
    except ValueError:
        raise ReportError("saved_recovery_report_contract_failed") from None


def _canonical_sha(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode("utf-8")
    return _sha_bytes(raw)


def _valid_sha(value: Any) -> bool:
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        raw = saved_bytes._double_read(path)
    except ValueError:
        raise ReportError("saved_recovery_report_contract_failed") from None
    _require(0 < len(raw) < 20_000_000)

    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result)
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=pairs,
                       parse_constant=lambda _value: _require(False))
    _require(type(value) is dict and saved_bytes._finite_tree(value))
    return value, raw


def _validate_receipt(receipt: Any, protocol_sha: str, aggregate_sha: str) -> bool:
    _require(type(receipt) is dict and set(receipt) == RECEIPT_KEYS)
    _require(receipt["status"] == "saved_audit_passed_without_patient_or_model_access"
             and receipt["protocol_sha256"] == protocol_sha
             and receipt["aggregate_sha256"] == aggregate_sha)
    _require(all(type(receipt[key]) is bool and receipt[key] is expected
                 for key, expected in FLAGS.items()))
    return True


def _validate_target_receipt(value: Any, *, allow_exact_available: bool = False) -> dict[str, Any]:
    _require(type(value) is dict and set(value) == TARGET_RECEIPT_KEYS
             and value["status"] == "deterministic_reconstruction_matches_available_sealed_aggregates"
             and value["target_label_read_from_sealed_structure"] is True
             and value["historical_assignment_digest_available"] is False
             and value["historical_person_assignment_identity_verified"] is False
             and value["combined_support_matches"] is True
             and value["characterization_profiles_match"] is True
             and value["independent_reconstruction_equal"] is True
             and type(value["characterization_fraction_check"]) is str
             and value["characterization_fraction_check"] in FRACTION_CHECKS
             and type(value["all_eligible_evaluation_fraction_check"]) is str
             and value["all_eligible_evaluation_fraction_check"] in FRACTION_CHECKS)
    if not allow_exact_available:
        _require(value["characterization_fraction_check"] ==
                 "not_verifiable_historically_suppressed"
                 and value["all_eligible_evaluation_fraction_check"] ==
                 "not_verifiable_historically_suppressed")
    for key in ("target_label_read_from_sealed_structure", "historical_assignment_digest_available",
                "historical_person_assignment_identity_verified", "combined_support_matches",
                "characterization_profiles_match", "independent_reconstruction_equal"):
        _require(type(value[key]) is bool)
    return dict(value)


def _validate_source_support(value: Any) -> bool:
    role_names = {
        "discovery_at_least_80", "validation_at_least_40",
        "replication_at_least_40", "each_discovery_inner_fold_at_least_10",
    }
    _require(type(value) is dict and set(value) == {"cohort", "status", "role_flags"}
             and value["cohort"] == "original_recorded_obesity"
             and value["status"] == "supported"
             and type(value["role_flags"]) is dict
             and set(value["role_flags"]) == role_names
             and all(type(flag) is bool and flag is True
                     for flag in value["role_flags"].values()))
    return True


def _target_authentication_text(value: Mapping[str, Any], *,
                               allow_exact_available: bool = False) -> str:
    target = _validate_target_receipt(dict(value), allow_exact_available=allow_exact_available)
    lines = [
        "Fixed target authentication",
        "",
        "The reconstruction matched the available sealed aggregates.",
        "The target label came from the sealed structure.",
        "Combined group support and characterization profiles matched the available sealed values.",
        "Characterization fraction check status is " + target["characterization_fraction_check"] + ".",
        _fraction_sentence("Characterization", target["characterization_fraction_check"]),
        "All eligible evaluation fraction check status is " + target["all_eligible_evaluation_fraction_check"] + ".",
        _fraction_sentence("All eligible evaluation", target["all_eligible_evaluation_fraction_check"]),
        "The independent in memory reconstruction matched exactly.",
        "Historical per person assignment identity is not established. Original assignments and their digest were not saved.",
    ]
    return "\n".join(lines) + "\n"


def _fraction_sentence(label: str, status: str) -> str:
    if status == "exact_available_fractions_match":
        return label + " fractions matched the available sealed values exactly."
    return (label + " fractions are not verifiable because historical values were suppressed. "
            "No historical values were reconstructed or treated as equal.")


def _validate_protocol(protocol: Mapping[str, Any], protocol_sha: str,
                       aggregate: Mapping[str, Any], contract_sha: str,
                       admission_sha: str, addendum_sha: str) -> dict[str, str]:
    _require(set(protocol) == {
        "schema", "status", "contract_sha256", "suppression_addendum_sha256",
        "admission_sha256", "code_sha256",
        "parent_sha256", "source_binding", "r7_receipt", "r7_source_binding",
        "checkpoint_manifest", "checkpoint_sha256", "roles", "route_names",
        "eligibility", "blood_slots", "feature_slots", "feature_blocks", "fixed_target",
        "target_selection", "target_reconstruction_order", "target_reconstruction_validation",
        "readout", "bootstrap", "threads", "shared_lock", "runtime", "technical_correction", *FLAGS}
        and protocol.get("schema") == RUN_SCHEMA + "-protocol"
        and protocol.get("status") == "frozen_before_new_source_projection_or_recovery_readout"
        and protocol.get("contract_sha256") == contract_sha
        and protocol.get("suppression_addendum_sha256") == addendum_sha
        and protocol.get("admission_sha256") == admission_sha
        and protocol.get("checkpoint_sha256") == CHECKPOINT_SHA256
        and protocol.get("parent_sha256") == PARENT_PINS
        and protocol.get("technical_correction") == TECHNICAL_CORRECTION
        and protocol.get("technical_correction", {}).get("addendum_sha256") == addendum_sha)
    _require(protocol.get("route_names") == ["blood", "retinal", "combined", "clinical43"])
    _require(protocol.get("fixed_target") ==
             "sealed_attempt4_combined_label_reconstructed_once_by_original_umap8_and_kmeans"
             and protocol.get("target_selection") == "sealed_attempt4_characterization_label"
             and protocol.get("target_reconstruction_order") == [
                 "fit_discovery_scaler_and_umap8_on_combined_state192",
                 "transform_characterization_state192", "transform_evaluation_state192",
                 "fit_original_kmeans_k3_on_stored_discovery_reduced",
                 "predict_stored_discovery_reduced", "predict_characterization_reduced",
                 "predict_evaluation_reduced",
             ]
             and protocol.get("target_reconstruction_validation") == [
                 "sealed_combined_support_exact",
                 "sealed_characterization_profiles_exact",
                 "available_sealed_fraction_vectors_exact_or_historically_suppressed_unverifiable",
                 "independent_second_reconstruction_exact",
                 "historical_person_assignment_identity_not_verifiable",
             ])
    _require(protocol.get("eligibility") == {
        "definition": "original_recorded_obesity_and_all_three_original_routes_available_and_exact_age_and_observed_positive_bmi_and_hba1c",
        "all_43_clinical_fields_route": True,
        "complete_glucose_required": False,
        "evaluation_cgm_required": False,
        "discovery_folds": [0, 1, 2], "characterization_fold": 3,
        "evaluation_fold": 4,
    })
    _require(protocol.get("roles") == {"discovery": [0, 1, 2],
                                        "characterization": [3], "evaluation": [4]})
    _require(protocol.get("blood_slots") == [i for i in range(38)
                                               if i not in (8, 9, 20, 35, 36)])
    _require(protocol.get("feature_slots") == {"glucose": 15, "hba1c": 16, "bmi": 38}
             and protocol.get("feature_blocks") == {"glycemic_context": 4, "raw_clinical": 44,
                                                     "clinical_state": 192, "retinal_state": 192})
    _require(protocol.get("bootstrap") == {
        "draws": 1000, "seed": 106222, "evaluation_role": 4,
        "minimum_joint_valid_draws": 900,
        "draw_unit": "participant_paired_across_six_arms",
        "retinal_increments": ["raw_minus_raw_eye", "G_minus_G_eye", "state_minus_state_eye"],
        "family_size": 3, "interval_levels": [0.95, 0.9833333333333333],
        "p_values": "finite_two_sided_bootstrap_tail_with_Holm_correction",
    })
    _require(protocol.get("readout") == {
        "arms": ["G", "G_eye", "raw", "raw_eye", "state", "state_eye"],
        "estimator": "logistic_regression_l2", "C": 1.0, "solver": "lbfgs",
        "max_iter": 2000, "tolerance": 1e-8, "class_weight": None,
        "random_state": 106222, "preprocessing_fit_roles": [0, 1, 2],
        "threshold_role": 3, "threshold_quantile": "one_minus_fold3_H_prevalence",
        "threshold_ties": "include_all_ties",
        "probability_clip": [1e-12, 0.999999999999],
    })
    _require(type(protocol.get("code_sha256")) is dict and protocol["code_sha256"]
             and ADMISSION_CODE_NAMES <= set(protocol["code_sha256"])
             and type(protocol.get("runtime")) is dict
             and set(protocol["runtime"]) == {"numpy", "scipy", "scikit-learn", "umap-learn", "torch"}
             and all(type(value) is str and value for value in protocol["runtime"].values())
             and protocol.get("threads") == 2
             and type(protocol.get("shared_lock")) is str
             and Path(protocol["shared_lock"]).is_absolute()
             and type(protocol.get("source_binding")) is dict
             and type(protocol.get("r7_receipt")) is dict
             and type(protocol.get("r7_source_binding")) is dict
             and type(protocol.get("checkpoint_manifest")) is dict
             and all(protocol.get(key) is expected for key, expected in FLAGS.items()))
    for name, digest in protocol["code_sha256"].items():
        rel = Path(name)
        _require(type(name) is str and bool(name) and not rel.is_absolute()
                 and ".." not in rel.parts
                 and (rel.suffix in {".py", ".txt"} or name == ENVIRONMENT_PIN_NAME)
                 and _valid_sha(digest))
    _require(set(aggregate) == {
        "schema", "status", "protocol_sha256", "source_support", "result",
        "independent_source_projection_equal", "independent_checkpoint_routes_equal",
        "independent_fixed_target_equal", "independent_readout_equal", *FLAGS}
        and aggregate.get("schema") == RUN_SCHEMA + "-aggregate"
        and aggregate.get("status") == "completed"
        and aggregate.get("protocol_sha256") == protocol_sha
        and aggregate.get("independent_source_projection_equal") is True
        and aggregate.get("independent_checkpoint_routes_equal") is True
        and aggregate.get("independent_fixed_target_equal") is True
        and aggregate.get("independent_readout_equal") is True
        and all(type(aggregate.get(key)) is bool and aggregate[key] is expected
                for key, expected in FLAGS.items()))
    _validate_source_support(aggregate["source_support"])
    result = aggregate.get("result")
    _require(type(result) is dict and set(result) == {"fixed_target_reconstruction", "recovery"})
    target = _validate_target_receipt(result["fixed_target_reconstruction"])
    _require(kernel.validate_report(result["recovery"]))
    _require(type(protocol["r7_receipt"]) is dict
             and type(protocol["r7_source_binding"]) is dict)
    return dict(protocol["code_sha256"])


def _validate_admission(admission: Any, code_sha: Mapping[str, str],
                        contract_sha: str, addendum_sha: str) -> None:
    _require(type(admission) is dict and set(admission) == {
        "schema", "status", "main_review", "independent_review", "synthetic_tests",
        "code_sha256", "contract_sha256", "addendum_sha256", "parent_sha256",
        "technical_correction"}
        and admission["schema"] == "bran-r7-obesity-recovery-admission-v5"
        and admission["status"] == "main_and_independent_reviewed_suppression_correction"
        and admission["main_review"] == admission["independent_review"] == "GO"
        and type(admission["synthetic_tests"]) is int and admission["synthetic_tests"] >= 10
        and admission["contract_sha256"] == contract_sha
        and admission["addendum_sha256"] == addendum_sha
        and admission["parent_sha256"] == PARENT_PINS
        and admission["technical_correction"] == TECHNICAL_CORRECTION
        and admission["technical_correction"].get("addendum_sha256") == addendum_sha
        and type(admission["code_sha256"]) is dict
        and set(admission["code_sha256"]) == ADMISSION_CODE_NAMES)
    for name, digest in admission["code_sha256"].items():
        _require(_valid_sha(digest) and code_sha.get(name) == digest)


def _validate_closed_saved_run(run_dir: Path, receipt_path: Path,
                               root: Path = ROOT) -> dict[str, Any]:
    _require(run_dir.resolve().parent == root.resolve() and not run_dir.is_symlink()
             and run_dir.is_dir())
    _require(receipt_path.resolve() == (root / "BRAN_R7_OBESITY_RECOVERY_2026-10-22"
                                        / "saved_audit_receipt_v2.json").resolve())
    _require({entry.name for entry in run_dir.iterdir()} == RUN_FILES)
    for entry in run_dir.iterdir():
        _require(entry.is_file() and not entry.is_symlink() and entry.stat().st_nlink == 1)
    protocol, protocol_raw = _read_json(run_dir / "protocol.json")
    aggregate, aggregate_raw = _read_json(run_dir / "aggregate.json")
    completed, completed_raw = _read_json(run_dir / "completed.json")
    progress, progress_raw = _read_json(run_dir / "progress.json")
    receipt, receipt_raw = _read_json(receipt_path)
    protocol_sha = _sha_bytes(protocol_raw)
    aggregate_sha = _sha_bytes(aggregate_raw)
    _validate_receipt(receipt, protocol_sha, aggregate_sha)
    contract_sha = _sha_file(root / CONTRACT.relative_to(ROOT))
    addendum_sha = _sha_file(root / ADDENDUM.relative_to(ROOT))
    _require(contract_sha == protocol.get("contract_sha256")
             and addendum_sha == TECHNICAL_CORRECTION["addendum_sha256"])
    admission_path = root / ADMISSION.relative_to(ROOT)
    admission, _admission_raw = _read_json(admission_path)
    admission_sha = _sha_file(admission_path)
    code_sha = _validate_protocol(protocol, protocol_sha, aggregate, contract_sha,
                                  admission_sha, addendum_sha)
    _validate_admission(admission, code_sha, contract_sha, addendum_sha)
    for name, expected in code_sha.items():
        code_path = (root / name).resolve()
        _require(code_path.is_relative_to(root.resolve())
                 and code_path.is_file() and not (root / name).is_symlink()
                 and _sha_file(code_path) == expected)
    _require(set(completed) == {"schema", "status", "protocol_sha256",
                                "aggregate_sha256", "elapsed_seconds", *FLAGS}
             and completed.get("schema") == RUN_SCHEMA + "-completed"
             and completed.get("status") == "completed"
             and completed.get("protocol_sha256") == protocol_sha
             and completed.get("aggregate_sha256") == aggregate_sha
             and type(completed.get("elapsed_seconds")) in (int, float)
             and math.isfinite(float(completed["elapsed_seconds"]))
             and all(type(completed.get(key)) is bool and completed[key] is expected
                     for key, expected in FLAGS.items()))
    _require(set(progress) == {"schema", "phase", "status", "pid", *FLAGS}
             and progress.get("schema") == RUN_SCHEMA + "-progress"
             and progress.get("phase") == "completed"
             and type(progress.get("pid")) is int and progress["pid"] > 0
             and progress.get("status") == "completed"
             and all(type(progress.get(key)) is bool and progress[key] is expected
                     for key, expected in FLAGS.items()))
    return {
        "protocol": protocol,
        "aggregate": aggregate,
        "receipt": receipt,
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": aggregate_sha,
        "contract_sha256": contract_sha,
        "admission_sha256": admission_sha,
        "addendum_sha256": addendum_sha,
        "source_receipt_sha256": _canonical_sha(protocol["r7_receipt"]),
        "source_binding_sha256": _canonical_sha(protocol["r7_source_binding"]),
        "audit_receipt_sha256": _sha_bytes(receipt_raw),
        "completed_sha256": _sha_bytes(completed_raw),
        "progress_sha256": _sha_bytes(progress_raw),
        "code_sha256": code_sha,
    }


def _safe_provenance(saved: Mapping[str, Any]) -> dict[str, str]:
    protocol = saved["protocol"]
    parents = protocol["parent_sha256"]
    return {
        "model_name": "BRAN", "implementation": "R7",
        "fixed_target": "existing_combined_R7_H",
        "checkpoint_sha256": protocol["checkpoint_sha256"],
        "protocol_sha256": saved["protocol_sha256"],
        "aggregate_sha256": saved["aggregate_sha256"],
        "contract_sha256": saved["contract_sha256"],
        "parent_protocol_sha256": parents["attempt4_protocol"],
        "parent_aggregate_sha256": parents["attempt4_aggregate"],
        "prior_stability": "stability_gate_failed", "exposure": "reused_development",
    }


def _reporting_code_pins() -> dict[str, str]:
    paths = {
        "report_bran_r7_obesity_recovery_v3.py": Path(__file__).resolve(),
        "bran_r7_obesity_recovery_v1.py": Path(kernel.__file__).resolve(),
        "bran_r7_obesity_recovery_report_v1.py": Path(formatter.__file__).resolve(),
        "bran_r7_obesity_recovery_report_check_v1.py": Path(checker.__file__).resolve(),
    }
    return {name: _sha_file(path) for name, path in paths.items()}


def build_bundle(saved: Mapping[str, Any]) -> dict[str, str]:
    """Build report strings and a content-bound manifest from validated inputs."""
    _require(type(saved) is dict and set(saved) == {
        "protocol", "aggregate", "receipt", "protocol_sha256", "aggregate_sha256",
        "contract_sha256", "admission_sha256", "addendum_sha256",
        "source_receipt_sha256", "source_binding_sha256", "audit_receipt_sha256",
        "completed_sha256", "progress_sha256", "code_sha256"})
    for name in ("protocol_sha256", "aggregate_sha256", "contract_sha256",
                 "admission_sha256", "addendum_sha256", "source_receipt_sha256",
                 "source_binding_sha256", "audit_receipt_sha256",
                 "completed_sha256", "progress_sha256"):
        _require(_valid_sha(saved[name]))
    _require(saved["addendum_sha256"] == TECHNICAL_CORRECTION["addendum_sha256"])
    _validate_receipt(saved["receipt"], saved["protocol_sha256"], saved["aggregate_sha256"])
    protocol = saved["protocol"]
    aggregate = saved["aggregate"]
    _require(aggregate.get("protocol_sha256") == saved["protocol_sha256"]
             and protocol.get("parent_sha256") == PARENT_PINS
             and protocol.get("contract_sha256") == saved["contract_sha256"]
             and protocol.get("technical_correction") == TECHNICAL_CORRECTION
             and protocol.get("code_sha256") == saved["code_sha256"]
             and saved["source_receipt_sha256"] == _canonical_sha(protocol["r7_receipt"])
             and saved["source_binding_sha256"] == _canonical_sha(protocol["r7_source_binding"]))
    target = _validate_target_receipt(aggregate["result"]["fixed_target_reconstruction"])
    report = aggregate["result"]["recovery"]
    _require(kernel.validate_report(report))
    provenance = _safe_provenance(saved)
    contents = formatter.render_report(report, provenance)
    _require(set(contents) == OUTPUT_NAMES - {"target_authentication.txt"}
             and all(type(value) is str for value in contents.values()))
    checks = checker.verify_contents(report, provenance, contents)
    _require(type(checks) is dict and checks and all(type(value) is bool and value for value in checks.values()))
    contents["target_authentication.txt"] = _target_authentication_text(target)
    manifest = {
        "schema": SCHEMA,
        "status": "verified_saved_aggregate_report",
        "audit_receipt_sha256": saved["audit_receipt_sha256"],
        "completed_sha256": saved["completed_sha256"],
        "progress_sha256": saved["progress_sha256"],
        "protocol_sha256": saved["protocol_sha256"],
        "aggregate_sha256": saved["aggregate_sha256"],
        "contract_sha256": saved["contract_sha256"],
        "admission_sha256": saved["admission_sha256"],
        "addendum_sha256": saved["addendum_sha256"],
        "source_receipt_sha256": saved["source_receipt_sha256"],
        "source_binding_sha256": saved["source_binding_sha256"],
        "technical_correction": TECHNICAL_CORRECTION,
        "target_reconstruction": target,
        "parent_sha256": protocol["parent_sha256"],
        "code_sha256": saved["code_sha256"],
        "reporting_code_sha256": _reporting_code_pins(),
        "provenance": provenance,
        "output_sha256": {name: _sha_bytes(value.encode("utf-8"))
                           for name, value in contents.items()},
        "independent_checker": checks,
    }
    contents["manifest.json"] = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    return contents


def verify_bundle(saved: Mapping[str, Any], contents: Mapping[str, str]) -> bool:
    """Verify all report strings, the target run record and the manifest bindings."""
    _require(type(contents) is dict and set(contents) == OUTPUT_NAMES | {"manifest.json"}
             and all(type(value) is str for value in contents.values()))
    protocol = saved["protocol"]
    _require(saved["addendum_sha256"] == TECHNICAL_CORRECTION["addendum_sha256"]
             and protocol.get("technical_correction") == TECHNICAL_CORRECTION
             and protocol.get("suppression_addendum_sha256") == saved["addendum_sha256"]
             and protocol.get("code_sha256") == saved["code_sha256"]
             and saved["source_receipt_sha256"] == _canonical_sha(protocol["r7_receipt"])
             and saved["source_binding_sha256"] == _canonical_sha(protocol["r7_source_binding"])
             and all(_valid_sha(saved[name]) for name in (
                 "protocol_sha256", "aggregate_sha256", "contract_sha256",
                 "admission_sha256", "addendum_sha256", "source_receipt_sha256",
                 "source_binding_sha256", "audit_receipt_sha256", "completed_sha256",
                 "progress_sha256")))
    target = _validate_target_receipt(saved["aggregate"]["result"]["fixed_target_reconstruction"])
    _require(contents["target_authentication.txt"] == _target_authentication_text(target))
    provenance = _safe_provenance(saved)
    report = saved["aggregate"]["result"]["recovery"]
    numeric_contents = {name: contents[name] for name in OUTPUT_NAMES
                        if name != "target_authentication.txt"}
    checks = checker.verify_contents(report, provenance, numeric_contents)
    _require(checks and all(checks.values()))
    manifest = json.loads(contents["manifest.json"])
    _require(type(manifest) is dict and manifest.get("schema") == SCHEMA
             and manifest.get("status") == "verified_saved_aggregate_report"
             and manifest.get("protocol_sha256") == saved["protocol_sha256"]
             and manifest.get("aggregate_sha256") == saved["aggregate_sha256"]
             and manifest.get("contract_sha256") == saved["contract_sha256"]
             and manifest.get("admission_sha256") == saved["admission_sha256"]
             and manifest.get("addendum_sha256") == saved["addendum_sha256"]
             and manifest.get("source_receipt_sha256") == saved["source_receipt_sha256"]
             and manifest.get("source_binding_sha256") == saved["source_binding_sha256"]
             and manifest.get("technical_correction") == TECHNICAL_CORRECTION
             and manifest.get("target_reconstruction") == target
             and manifest.get("audit_receipt_sha256") == saved["audit_receipt_sha256"]
             and manifest.get("completed_sha256") == saved["completed_sha256"]
             and manifest.get("progress_sha256") == saved["progress_sha256"]
             and manifest.get("parent_sha256") == protocol["parent_sha256"]
             and manifest.get("code_sha256") == saved["code_sha256"]
             and manifest.get("reporting_code_sha256") == _reporting_code_pins()
             and manifest.get("provenance") == provenance
             and manifest.get("output_sha256") == {
                 name: _sha_bytes(contents[name].encode("utf-8")) for name in OUTPUT_NAMES}
             and manifest.get("independent_checker") == checks)
    return True


def _write_exclusive(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def write_saved_report(run_dir: Path = RUN, receipt_path: Path = RECEIPT,
                       output_dir: Path = OUT, root: Path = ROOT) -> dict[str, Any]:
    """Render an already audited run into a fresh exclusive report directory."""
    saved = _validate_closed_saved_run(run_dir, receipt_path, root)
    contents = build_bundle(saved)
    _require(verify_bundle(saved, contents))
    _require(output_dir.resolve().parent == root.resolve() and not output_dir.exists()
             and not output_dir.is_symlink())
    output_dir.mkdir(mode=0o700)
    for name, text in contents.items():
        _write_exclusive(output_dir / name, text.encode("utf-8"))
    reloaded = {name: (output_dir / name).read_text(encoding="utf-8") for name in contents}
    _require(verify_bundle(saved, reloaded))
    return {
        "status": "saved_report_written",
        "manifest_sha256": _sha_file(output_dir / "manifest.json"),
        "protocol_sha256": saved["protocol_sha256"],
        "aggregate_sha256": saved["aggregate_sha256"],
        "outputs": {name: _sha_file(output_dir / name) for name in sorted(contents)},
    }


def main() -> int:
    try:
        result = write_saved_report()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except BaseException:
        print(json.dumps({"status": "closed_report_failure"}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
