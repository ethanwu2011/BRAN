"""Runner for recovering the completed combined R7-H group, version 2."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import stat
import sys
import time
import traceback
from types import SimpleNamespace
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import run_bran_r7_obesity_modality_v1 as base


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_RECOVERY_2026-10-22"
CONTRACT = WORK / "CONTRACT_V1.txt"
ADDENDUM = WORK / "SUPPRESSION_AUTHENTICATION_ADDENDUM_V1.txt"
ADMISSION = WORK / "ADMISSION_V5.json"
OUT = ROOT / "BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1"
LOCK = base.LOCK
PARENT_DIR = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT4"
PARENT_WORK = ROOT / "BRAN_R7_OBESITY_ADJUSTED_REPAIR_2026-10-22"
PARENT_ACCEPTANCE = PARENT_WORK / "FINAL_REPORT_ACCEPTANCE_V1.json"
FAILED_ATTEMPT_DIR = ROOT / "BRAN_R7_OBESITY_RECOVERY_V1_ATTEMPT4"
PARENT_PROTOCOL_SHA256 = "5fe68d168dfbb9347af416d83ebb9a54f23c896b6a3ad2b42219dc05092ce6ef"
PARENT_AGGREGATE_SHA256 = "9ef991ed6420026f35198887e5242f474b6655d740fd2d875604216e4878cd78"
PARENT_MEMBERSHIP_SHA256 = "85787e145d4191c507c994418554b3569d0e73fbc4d6f84643e2d31ee50d8a30"
PARENT_ACCEPTANCE_SHA256 = "d554a700cc388bc47ae3f2b3139af472052e836c97c4b5a376ae6fa18bea674a"
ADDENDUM_SHA256 = "e8406fb2c142e875037116e749c7ca77fdcc7bff15b4d50e2976fdadf7789181"
FAILED_ATTEMPT4_PROTOCOL_SHA256 = "0c8be2d6d23693315ef161442f931e46374ad9c096fee0c605543beefb6619d4"
FAILED_ATTEMPT4_FAILURE_SHA256 = "6a822316bad170a9b9d51ae8be78e1c5767393c9d4e38b0c5bd7221255591fa8"
CHECKPOINT_SHA256 = "1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e"
SCHEMA = "bran-r7-obesity-recovery-v2"
ERROR = "bran_r7_obesity_recovery_contract_failed"
GLUCOSE_SLOT = 15
HBA1C_SLOT = 16
BMI_SLOT = 38
OWNED = (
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
)
FLAGS = {
    "patient_rows_values_identifiers_states_assignments_scores_or_probabilities_emitted": False,
    "bootstrap_draws_emitted": False,
    "evaluation_cgm_used_for_recovery": False,
    "new_split_or_encoder_fitted": False,
    "original_failed_stability_gate_changed": False,
    "clinical_outcome_or_utility_claimed": False,
    "independent_external_replication": False,
}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


import bran_r7_obesity_saved_bytes_v2 as saved_bytes

sha = saved_bytes.sha
read = saved_bytes.read


def hash_codes(names):
    return {name: sha(ROOT / name) for name in sorted(set(names))}


def write_new(path, value):
    require(path.parent == OUT and OUT.is_dir() and not OUT.is_symlink()
            and not path.exists() and not path.is_symlink())
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode() + b"\n"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def progress(phase, status="running"):
    write_new(OUT / "progress.next.json", {
        "schema": SCHEMA + "-progress", "phase": phase,
        "status": status, "pid": os.getpid(), **FLAGS})
    os.replace(OUT / "progress.next.json", OUT / "progress.json")


def parent_pins():
    paths = {
        "attempt4_protocol": PARENT_DIR / "protocol.json",
        "attempt4_aggregate": PARENT_DIR / "aggregate.json",
        "attempt4_membership": PARENT_DIR / "membership.json",
        "parent_acceptance": PARENT_ACCEPTANCE,
        "failed_attempt4_protocol": FAILED_ATTEMPT_DIR / "protocol.json",
        "failed_attempt4_failure": FAILED_ATTEMPT_DIR / "failure.json",
    }
    result = {name: sha(path) for name, path in paths.items()}
    require(result == {
        "attempt4_protocol": PARENT_PROTOCOL_SHA256,
        "attempt4_aggregate": PARENT_AGGREGATE_SHA256,
        "attempt4_membership": PARENT_MEMBERSHIP_SHA256,
        "parent_acceptance": PARENT_ACCEPTANCE_SHA256,
        "failed_attempt4_protocol": FAILED_ATTEMPT4_PROTOCOL_SHA256,
        "failed_attempt4_failure": FAILED_ATTEMPT4_FAILURE_SHA256,
    })
    require({path.name for path in FAILED_ATTEMPT_DIR.iterdir()} ==
            {"protocol.json", "failure.json", "progress.json"})
    prior_protocol = read(FAILED_ATTEMPT_DIR / "protocol.json")
    prior_failure = read(FAILED_ATTEMPT_DIR / "failure.json")
    prior_progress = read(FAILED_ATTEMPT_DIR / "progress.json")
    require(prior_protocol.get("schema") == "bran-r7-obesity-recovery-v1-protocol"
            and prior_protocol.get("status") ==
                "frozen_before_new_source_projection_or_recovery_readout"
            and set(prior_failure) == {
                "schema", "status", "phase", "error_class", "code_only_frames",
                "exception_text_emitted", *FLAGS}
            and prior_failure.get("schema") == "bran-r7-obesity-recovery-v1-failure"
            and prior_failure.get("status") == "closed_technical_failure"
            and prior_failure.get("phase") ==
                "fixed_target_reconstruction_and_recovery_readout"
            and prior_failure.get("exception_text_emitted") is False
            and all(prior_failure.get(key) is expected for key, expected in FLAGS.items())
            and set(prior_progress) == {"schema", "phase", "status", "pid", *FLAGS}
            and prior_progress.get("schema") == "bran-r7-obesity-recovery-v1-progress"
            and prior_progress.get("phase") ==
                "fixed_target_reconstruction_and_recovery_readout"
            and prior_progress.get("status") == "failed"
            and all(prior_progress.get(key) is expected for key, expected in FLAGS.items()))
    return result


def parent_protocol():
    protocol = read(PARENT_DIR / "protocol.json")
    aggregate = read(PARENT_DIR / "aggregate.json")
    membership = read(PARENT_DIR / "membership.json")
    structure = read(PARENT_DIR / "structure.json")
    extension = read(PARENT_DIR / "extension_completed.json")
    require(type(protocol.get("code_sha256")) is dict
            and hash_codes(protocol["code_sha256"]) == protocol["code_sha256"]
            and aggregate.get("protocol_sha256") == PARENT_PROTOCOL_SHA256
            and aggregate.get("result", {}).get("structure") == structure
            and membership.get("protocol_sha256") == PARENT_PROTOCOL_SHA256
            and membership.get("aggregate_sha256") == PARENT_AGGREGATE_SHA256
            and membership.get("membership", {}).get("heldout_outcomes_used") is False
            and extension.get("protocol_sha256") == PARENT_PROTOCOL_SHA256
            and extension.get("aggregate_sha256") == PARENT_AGGREGATE_SHA256
            and extension.get("membership_sha256") == PARENT_MEMBERSHIP_SHA256)
    return protocol


def guard_admission():
    require(sha(CONTRACT) == "af9ea16d6657667d43028797336859a25d7c2fd33d46b1bca3567ec924e4fe2f")
    require(sha(ADDENDUM) == ADDENDUM_SHA256)
    pins = parent_pins()
    parent_protocol()
    admission = read(ADMISSION)
    correction = _technical_correction()
    require(set(admission) == {
        "schema", "status", "main_review", "independent_review", "synthetic_tests",
        "code_sha256", "contract_sha256", "addendum_sha256", "parent_sha256",
        "technical_correction"}
        and admission["schema"] == "bran-r7-obesity-recovery-admission-v5"
        and admission["status"] == "main_and_independent_reviewed_suppression_correction"
        and admission["main_review"] == admission["independent_review"] == "GO"
        and type(admission["synthetic_tests"]) is int and admission["synthetic_tests"] >= 10
        and admission["code_sha256"] == hash_codes(OWNED)
        and admission["contract_sha256"] == sha(CONTRACT)
        and admission["addendum_sha256"] == sha(ADDENDUM)
        and admission["technical_correction"] == correction
        and admission["parent_sha256"] == pins)
    return admission, pins


def dependencies():
    admission, _ = guard_admission()
    import run_bran_r7_obesity_modality_v1_attempt3 as attempt3
    old, source, order, _old_routes, _old_kernel, names = attempt3.dependencies()
    import bran_r7_obesity_recovery_routes_v1 as routes
    import bran_r7_obesity_fixed_target_v2 as fixed
    import bran_r7_obesity_recovery_v1 as recovery
    parent_names = set(parent_protocol().get("code_sha256", {}))
    closure = tuple(sorted(set(names) | parent_names | set(OWNED)))
    return old, source, order, routes, fixed, recovery, closure, admission


def _technical_correction():
    return {
        "addendum_sha256": ADDENDUM_SHA256,
        "failed_attempt4_protocol_sha256": FAILED_ATTEMPT4_PROTOCOL_SHA256,
        "failed_attempt4_failure_sha256": FAILED_ATTEMPT4_FAILURE_SHA256,
        "historical_suppressed_fraction_policy": "preserve_null_and_mark_not_verifiable",
    }


def _same_array(left, right):
    return np.array_equal(np.asarray(left), np.asarray(right), equal_nan=True)


def recovery_equal(left, right):
    try:
        a = left.original_routes
        b = right.original_routes
        for name in ("blood", "retinal", "combined"):
            if not (_same_array(getattr(a, f"{name}_state192"),
                                getattr(b, f"{name}_state192"))
                    and _same_array(getattr(a, f"{name}_available"),
                                    getattr(b, f"{name}_available"))):
                return False
        fa, fb = a.original_frame, b.original_frame
        for name in ("state192", "both_available", "clinical_values", "clinical_observed",
                     "age_value", "age_lower", "age_upper", "age_kind",
                     "retinal_present", "original_folds"):
            if not _same_array(getattr(fa, name), getattr(fb, name)):
                return False
        return (_same_array(left.clinical_state192, right.clinical_state192)
                and _same_array(left.clinical_available, right.clinical_available)
                and a.fold == b.fold
                and a.frame_binding_sha256 == b.frame_binding_sha256
                and a.checkpoint_sha256 == b.checkpoint_sha256)
    except Exception:
        return False


def characterization_outcome(projection, eligible):
    """Extract fold-3 raw CGM only for old-profile verification."""
    ids, folds, _groups, source_eligible, metrics = projection
    n = len(ids)
    require(len(eligible) == n and np.asarray(folds).shape == (n,)
            and np.asarray(source_eligible).shape == (n,)
            and set(metrics) == set(np.flatnonzero(source_eligible)))
    y = np.full(n, np.nan, dtype=np.float64)
    for index in np.flatnonzero((np.asarray(folds) == 3) & eligible):
        if index not in metrics:
            continue
        window = metrics[index][1]
        value = float(window.mean_glucose_mg_dl)
        require(math.isfinite(value) and value > 0)
        y[index] = value
    return y


def feature_blocks(paired, recovered):
    """Build exactly the four fixed blocks without the combined state."""
    frame = recovered.original_routes.original_frame
    n = len(frame.original_folds)
    eligible_slots = tuple(paired.eligible_indices)
    require(len(eligible_slots) == 43 and all(slot in eligible_slots for slot in
            (GLUCOSE_SLOT, HBA1C_SLOT, BMI_SLOT)))
    age = np.where(frame.age_kind == 0, frame.age_value, np.nan).astype(np.float64)
    c = np.asarray(paired.c, dtype=np.float64)
    cm = np.asarray(paired.cm, dtype=bool)
    bmi = np.where(cm[:, BMI_SLOT], c[:, BMI_SLOT], np.nan)
    glucose = np.where(cm[:, GLUCOSE_SLOT], c[:, GLUCOSE_SLOT], np.nan)
    hba1c = np.where(cm[:, HBA1C_SLOT], c[:, HBA1C_SLOT], np.nan)
    g = np.column_stack((age, bmi, glucose, hba1c))
    raw = np.column_stack((frame.clinical_values, age))
    clinical_state = np.asarray(recovered.clinical_state192, dtype=np.float64)
    retinal_state = np.asarray(recovered.original_routes.retinal_state192,
                                dtype=np.float64)
    require(g.shape == (n, 4) and raw.shape == (n, 44)
            and clinical_state.shape == retinal_state.shape == (n, 192))
    require(np.isfinite(clinical_state[recovered.clinical_available]).all()
            and np.isfinite(retinal_state[
                recovered.original_routes.retinal_available]).all())
    return {"glycemic_context": g, "raw_clinical": raw,
            "clinical_state": clinical_state, "retinal_state": retinal_state}


def _same_private_target(left, right):
    return (left.target_label == right.target_label
            and _same_array(left._labels, right._labels)
            and _same_array(left._eligible, right._eligible)
            and _same_array(left._folds, right._folds)
            and left.characterization_summary == right.characterization_summary
            and left.characterization_fraction_status == right.characterization_fraction_status
            and left.evaluation_fraction_status == right.evaluation_fraction_status
            and left.evaluation_group_fractions == right.evaluation_group_fractions)


def reconstruct_and_analyze(paired, first_routes, second_routes, folds, eligible,
                           context, char_y, sealed_structure, sealed_membership,
                           fixed_helper, kernel, checkpoint_sha256=CHECKPOINT_SHA256):
    """Validate the target reconstruction, then replay the fixed six-arm readout."""
    require(recovery_equal(first_routes, second_routes)
            and first_routes.original_routes.checkpoint_sha256 == checkpoint_sha256)
    combined = first_routes.original_routes.combined_state192
    # Only the original combined route defines H. It is never sent to the readout.
    target_a = fixed_helper.reconstruct(
        combined, folds, eligible, np.asarray(context)[:, :3], char_y,
        sealed_structure, sealed_membership)
    target_b = fixed_helper.reconstruct(
        second_routes.original_routes.combined_state192, folds, eligible,
        np.asarray(context)[:, :3], char_y, sealed_structure, sealed_membership)
    require(_same_private_target(target_a, target_b))
    blocks_a = feature_blocks(paired, first_routes)
    blocks_b = feature_blocks(paired, second_routes)
    require(all(_same_array(blocks_a[key], blocks_b[key]) for key in blocks_a))
    labels = np.full(len(target_a._labels), np.nan, dtype=np.float64)
    labels[target_a._eligible] = (
        target_a._labels[target_a._eligible] == target_a.target_label).astype(np.float64)
    fitted_a = kernel.fit(blocks_a, labels, folds, eligible)
    report_a = kernel.evaluate(fitted_a)
    replay_labels = np.full(len(target_b._labels), np.nan, dtype=np.float64)
    replay_labels[target_b._eligible] = (
        target_b._labels[target_b._eligible] == target_b.target_label).astype(np.float64)
    require(_same_array(labels, replay_labels))
    fitted_b = kernel.fit(blocks_b, replay_labels, folds, eligible)
    report_b = kernel.evaluate(fitted_b)
    require(kernel.validate_report(report_a) and report_a == report_b)
    require(set(report_a) == {
        "schema", "status", "estimand", "arms", "eye_increment_contrasts",
        "bootstrap", "support", "limitations"})
    safe = {
        "fixed_target_reconstruction": {
            "status": "deterministic_reconstruction_matches_available_sealed_aggregates",
            "target_label_read_from_sealed_structure": True,
            "historical_assignment_digest_available": False,
            "historical_person_assignment_identity_verified": False,
            "combined_support_matches": True,
            "characterization_profiles_match": True,
            "characterization_fraction_check": target_a.characterization_fraction_status,
            "all_eligible_evaluation_fraction_check": target_a.evaluation_fraction_status,
            "independent_reconstruction_equal": True,
        },
        "recovery": report_a,
    }
    return safe


def make_protocol(pre, context, source, names, admission, pins):
    import run_bran_r7_obesity_modality_v1_attempt3 as attempt3
    protocol = {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_new_source_projection_or_recovery_readout",
        "contract_sha256": sha(CONTRACT),
        "suppression_addendum_sha256": sha(ADDENDUM),
        "admission_sha256": sha(ADMISSION),
        "code_sha256": hash_codes(names),
        "parent_sha256": pins,
        "source_binding": source.context_binding(context),
        "r7_receipt": pre["r7_receipt"],
        "r7_source_binding": pre["r7_binding"],
        "checkpoint_manifest": pre["checkpoint_manifest"],
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "roles": {"discovery": [0, 1, 2], "characterization": [3], "evaluation": [4]},
        "route_names": ["blood", "retinal", "combined", "clinical43"],
        "eligibility": {
            "definition": "original_recorded_obesity_and_all_three_original_routes_available_and_exact_age_and_observed_positive_bmi_and_hba1c",
            "all_43_clinical_fields_route": True,
            "complete_glucose_required": False,
            "evaluation_cgm_required": False,
            "discovery_folds": [0, 1, 2],
            "characterization_fold": 3,
            "evaluation_fold": 4,
        },
        "blood_slots": [i for i in range(38) if i not in (8, 9, 20, 35, 36)],
        "feature_slots": {"glucose": GLUCOSE_SLOT, "hba1c": HBA1C_SLOT, "bmi": BMI_SLOT},
        "feature_blocks": {"glycemic_context": 4, "raw_clinical": 44,
                            "clinical_state": 192, "retinal_state": 192},
        "fixed_target": "sealed_attempt4_combined_label_reconstructed_once_by_original_umap8_and_kmeans",
        "target_selection": "sealed_attempt4_characterization_label",
        "target_reconstruction_order": [
            "fit_discovery_scaler_and_umap8_on_combined_state192",
            "transform_characterization_state192",
            "transform_evaluation_state192",
            "fit_original_kmeans_k3_on_stored_discovery_reduced",
            "predict_stored_discovery_reduced",
            "predict_characterization_reduced",
            "predict_evaluation_reduced",
        ],
        "target_reconstruction_validation": [
            "sealed_combined_support_exact",
            "sealed_characterization_profiles_exact",
            "available_sealed_fraction_vectors_exact_or_historically_suppressed_unverifiable",
            "independent_second_reconstruction_exact",
            "historical_person_assignment_identity_not_verifiable",
        ],
        "technical_correction": _technical_correction(),
        "readout": {
            "arms": ["G", "G_eye", "raw", "raw_eye", "state", "state_eye"],
            "estimator": "logistic_regression_l2",
            "C": 1.0, "solver": "lbfgs", "max_iter": 2000,
            "tolerance": 1e-8, "class_weight": None,
            "random_state": 106222,
            "preprocessing_fit_roles": [0, 1, 2],
            "threshold_role": 3, "threshold_quantile": "one_minus_fold3_H_prevalence",
            "threshold_ties": "include_all_ties",
            "probability_clip": [1e-12, 0.999999999999],
        },
        "bootstrap": {
            "draws": 1000, "seed": 106222,
            "evaluation_role": 4, "minimum_joint_valid_draws": 900,
            "draw_unit": "participant_paired_across_six_arms",
            "retinal_increments": ["raw_minus_raw_eye", "G_minus_G_eye",
                                   "state_minus_state_eye"],
            "family_size": 3, "interval_levels": [0.95, 0.9833333333333333],
            "p_values": "finite_two_sided_bootstrap_tail_with_Holm_correction",
        },
        "threads": 2,
        "shared_lock": str(LOCK),
        "runtime": {name: importlib.metadata.version(name)
                    for name in ("numpy", "scipy", "scikit-learn", "umap-learn", "torch")},
        **FLAGS,
    }
    require(protocol["checkpoint_manifest"] == pre["checkpoint_manifest"]
            and protocol["checkpoint_sha256"] == CHECKPOINT_SHA256)
    return protocol


def run_locked():
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    started = time.monotonic()
    phase = "authentication"
    try:
        progress(phase)
        old, source, order, routes, fixed, kernel, names, admission = dependencies()
        pins = parent_pins()
        pre = old.preflight()
        require(pre["checkpoint_manifest"]["folds"][4]["checkpoint_sha256"] == CHECKPOINT_SHA256)
        source_context = source.source_context()
        protocol = make_protocol(pre, source_context, source, names, admission, pins)
        write_new(OUT / "protocol.json", protocol)
        protocol_pin = sha(OUT / "protocol.json")
        phase = "independent_source_projection"
        progress(phase)
        first = source.project(source_context, positional=False)
        second = source.project(source_context, positional=True)
        require(source.private_equal(first, second))
        support = source.support(first)
        require(support == pre["source_aggregate"]["date_linked_source_support"])
        require(support["obesity"]["status"] == "supported")
        if support["obesity"]["status"] == "supported":
            phase = "authenticated_fold4_recovery_inference"
            progress(phase)
            bound = old.load_bound_sources()
            require(bound.receipt() == pre["r7_binding"])
            captured_a = order.capture(bound, pre["r7_binding"], first[0], first[1])
            captured_b = order.capture(bound, pre["r7_binding"], second[0], second[1])
            require(captured_a.order._source_binding == captured_b.order._source_binding
                    == pre["r7_binding"])
            recovery_binding = {"source_binding": pre["r7_binding"],
                                "checkpoint_manifest": pre["checkpoint_manifest"]}
            first_routes = routes.infer(bound, recovery_binding, pre["r7_binding"],
                                        first[1], lambda *_: None)
            second_routes = routes.infer(bound, recovery_binding, pre["r7_binding"],
                                         second[1], lambda *_: None)
            route_equal = recovery_equal(first_routes, second_routes)
            require(route_equal and first_routes.original_routes.fold == 4
                    and first_routes.original_routes.checkpoint_sha256 == CHECKPOINT_SHA256
                    and np.array_equal(first_routes.original_routes.original_frame.original_folds,
                                       first[1]))
            matched = (first_routes.original_routes.blood_available
                       & first_routes.original_routes.retinal_available
                       & first_routes.original_routes.combined_available)
            eligible, clinical_context = base.make_context(
                first_routes.original_routes.original_frame, bound.paired,
                first[2]["obesity"], matched, routes.BLOOD)
            char_y = characterization_outcome(first, eligible)
            sealed_structure = read(PARENT_DIR / "structure.json")
            sealed_membership = read(PARENT_DIR / "membership.json")["membership"]
            phase = "fixed_target_reconstruction_and_recovery_readout"
            progress(phase)
            safe_result = reconstruct_and_analyze(
                bound.paired, first_routes, second_routes, first[1], eligible,
                clinical_context, char_y, sealed_structure, sealed_membership,
                fixed, kernel)
            target_equal = safe_result["fixed_target_reconstruction"][
                "independent_reconstruction_equal"] is True
            analysis_equal = True
            del bound, captured_a, captured_b, first_routes, second_routes, char_y
        phase = "post_analysis_binding"
        progress(phase)
        require(protocol["code_sha256"] == hash_codes(names)
                and protocol["parent_sha256"] == parent_pins()
                and protocol["contract_sha256"] == sha(CONTRACT)
                and protocol["admission_sha256"] == sha(ADMISSION)
                and source.context_equal(source_context, source.source_context()))
        aggregate = {
            "schema": SCHEMA + "-aggregate", "status": "completed",
            "protocol_sha256": protocol_pin,
            "source_support": support["obesity"],
            "result": safe_result,
            "independent_source_projection_equal": True,
            "independent_checkpoint_routes_equal": route_equal,
            "independent_fixed_target_equal": target_equal,
            "independent_readout_equal": analysis_equal,
            **FLAGS,
        }
        expected_fraction_statuses = _fraction_statuses_from_sealed(
            sealed_structure, sealed_membership)
        validate_aggregate(aggregate, protocol_pin, kernel,
                           expected_fraction_statuses)
        write_new(OUT / "aggregate.json", aggregate)
        write_new(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed",
            "protocol_sha256": protocol_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"),
            "elapsed_seconds": float(time.monotonic() - started), **FLAGS})
        progress("completed", "completed")
        return {"status": "completed_pending_saved_audit", **FLAGS}
    except BaseException as error:
        frames = [{"file": Path(item.filename).name, "line": item.lineno}
                  for item in traceback.extract_tb(error.__traceback__)
                  if Path(item.filename).parent == ROOT]
        stage_code = getattr(error, "stage", "unspecified")
        if stage_code not in {
                "input_validation", "sealed_binding", "representation_fit",
                "characterization_transform", "evaluation_transform", "kmeans_fit",
                "prediction", "support_authentication",
                "characterization_profile_authentication",
                "characterization_fraction_authentication",
                "evaluation_fraction_authentication"}:
            stage_code = "unspecified"
        write_new(OUT / "failure.json", {
            "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
            "phase": phase, "stage_code": stage_code,
            "error_class": type(error).__name__ if type(error).__name__ in {
                "ValueError", "TypeError", "KeyError", "FileNotFoundError", "OSError",
                "RuntimeError", "MemoryError", "ImportError", "AssertionError",
                "PermissionError", "IndexError", "AttributeError"} else "other",
            "code_only_frames": frames[-12:], "exception_text_emitted": False, **FLAGS})
        progress(phase, "failed")
        return {"status": "closed_technical_failure", "phase": phase, **FLAGS}


def _fraction_vector_status(value):
    require(type(value) is dict and set(value) == {"0", "1", "2"})
    values = [value[key] for key in ("0", "1", "2")]
    if all(item is None for item in values):
        return "not_verifiable_historically_suppressed"
    require(all(type(item) in (int, float) and math.isfinite(item) for item in values))
    return "exact_available_fractions_match"


def _fraction_statuses_from_sealed(structure, membership):
    char = structure.get("membership", {}).get("group_fractions", {}).get("combined")
    evaluation = membership.get("membership", {}).get("group_fractions", {}).get("combined")
    return _fraction_vector_status(char), _fraction_vector_status(evaluation)


def _fraction_statuses_from_parent():
    structure = read(PARENT_DIR / "structure.json")
    membership = read(PARENT_DIR / "membership.json").get("membership")
    return _fraction_statuses_from_sealed(structure, membership)


def validate_aggregate(value, protocol_pin, kernel, expected_fraction_statuses):
    require(type(expected_fraction_statuses) is tuple
            and expected_fraction_statuses == (
                "not_verifiable_historically_suppressed",
                "not_verifiable_historically_suppressed"))
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "source_support", "result",
        "independent_source_projection_equal", "independent_checkpoint_routes_equal",
        "independent_fixed_target_equal", "independent_readout_equal", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "completed"
        and value["protocol_sha256"] == protocol_pin
        and value["independent_source_projection_equal"] is True
        and value["independent_checkpoint_routes_equal"] is True
        and value["independent_fixed_target_equal"] is True
        and value["independent_readout_equal"] is True
        and all(value[key] is expected for key, expected in FLAGS.items()))
    require(_validate_source_support(value["source_support"]))
    require(type(value["result"]) is dict and set(value["result"]) == {
        "fixed_target_reconstruction", "recovery"})
    target = value["result"]["fixed_target_reconstruction"]
    require(type(target) is dict and set(target) == {
        "status", "target_label_read_from_sealed_structure",
        "historical_assignment_digest_available",
        "historical_person_assignment_identity_verified", "combined_support_matches",
        "characterization_profiles_match", "characterization_fraction_check",
        "all_eligible_evaluation_fraction_check", "independent_reconstruction_equal"}
        and target["status"] == "deterministic_reconstruction_matches_available_sealed_aggregates"
        and target["historical_assignment_digest_available"] is False
        and target["historical_person_assignment_identity_verified"] is False
        and all(target[key] is True for key in (
            "target_label_read_from_sealed_structure", "combined_support_matches",
            "characterization_profiles_match", "independent_reconstruction_equal"))
        and (target["characterization_fraction_check"],
             target["all_eligible_evaluation_fraction_check"]) == expected_fraction_statuses)
    require(kernel.validate_report(value["result"]["recovery"]))
    return True


def _validate_source_support(value):
    expected_flags = {
        "discovery_at_least_80", "validation_at_least_40",
        "replication_at_least_40", "each_discovery_inner_fold_at_least_10",
    }
    return (type(value) is dict and set(value) == {"cohort", "status", "role_flags"}
            and value["cohort"] == "original_recorded_obesity"
            and value["status"] == "supported"
            and type(value["role_flags"]) is dict
            and set(value["role_flags"]) == expected_flags
            and all(value["role_flags"][key] is True for key in expected_flags))


def validate_saved_report(report):
    """Use the aggregate validator of the readout kernel for saved reports."""
    import bran_r7_obesity_recovery_v1 as kernel
    return kernel.validate_report(report)


def audit_saved():
    """Check saved files and code only, without importing source or model adapters."""
    require(OUT.is_dir() and not OUT.is_symlink())
    expected = {"protocol.json", "progress.json", "aggregate.json", "completed.json"}
    require({path.name for path in OUT.iterdir()} == expected)
    for path in OUT.iterdir():
        require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    protocol = read(OUT / "protocol.json")
    aggregate = read(OUT / "aggregate.json")
    completed = read(OUT / "completed.json")
    current_admission, pins = guard_admission()
    sealed_parent = parent_protocol()
    protocol_pin = sha(OUT / "protocol.json")
    expected_code = dict(sealed_parent["code_sha256"])
    expected_code.update(hash_codes(OWNED))
    require(set(protocol) == {
                "schema", "status", "contract_sha256", "suppression_addendum_sha256",
                "admission_sha256",
                "code_sha256", "parent_sha256", "source_binding", "r7_receipt",
                "r7_source_binding", "checkpoint_manifest", "checkpoint_sha256",
                "roles", "route_names", "eligibility", "blood_slots", "feature_slots",
                "feature_blocks", "fixed_target", "target_selection",
                "target_reconstruction_order", "target_reconstruction_validation",
                "technical_correction", "readout", "bootstrap", "threads",
                "shared_lock", "runtime", *FLAGS}
            and protocol["code_sha256"] == expected_code
            and protocol["schema"] == SCHEMA + "-protocol"
            and protocol["status"] == "frozen_before_new_source_projection_or_recovery_readout"
            and protocol["contract_sha256"] == sha(CONTRACT)
            and protocol["suppression_addendum_sha256"] == sha(ADDENDUM)
            and protocol["admission_sha256"] == sha(ADMISSION)
            and protocol["parent_sha256"] == pins
            and protocol["source_binding"] == sealed_parent["source_binding"]
            and protocol["r7_receipt"] == sealed_parent["r7_receipt"]
            and protocol["checkpoint_sha256"] == CHECKPOINT_SHA256
            and protocol["r7_source_binding"] == sealed_parent["r7_source_binding"]
            and protocol["checkpoint_manifest"] == sealed_parent["checkpoint_manifest"]
            and protocol["roles"] == {"discovery": [0, 1, 2],
                                      "characterization": [3], "evaluation": [4]}
            and protocol["route_names"] == ["blood", "retinal", "combined", "clinical43"]
            and protocol["eligibility"] == {
                "definition": "original_recorded_obesity_and_all_three_original_routes_available_and_exact_age_and_observed_positive_bmi_and_hba1c",
                "all_43_clinical_fields_route": True,
                "complete_glucose_required": False,
                "evaluation_cgm_required": False,
                "discovery_folds": [0, 1, 2],
                "characterization_fold": 3,
                "evaluation_fold": 4,
            }
            and protocol["target_reconstruction_order"] == [
                "fit_discovery_scaler_and_umap8_on_combined_state192",
                "transform_characterization_state192",
                "transform_evaluation_state192",
                "fit_original_kmeans_k3_on_stored_discovery_reduced",
                "predict_stored_discovery_reduced",
                "predict_characterization_reduced",
                "predict_evaluation_reduced",
            ]
            and protocol["target_reconstruction_validation"] == [
                "sealed_combined_support_exact",
                "sealed_characterization_profiles_exact",
                "available_sealed_fraction_vectors_exact_or_historically_suppressed_unverifiable",
                "independent_second_reconstruction_exact",
                "historical_person_assignment_identity_not_verifiable",
            ]
            and protocol["technical_correction"] == _technical_correction()
            and protocol["fixed_target"] ==
                "sealed_attempt4_combined_label_reconstructed_once_by_original_umap8_and_kmeans"
            and protocol["target_selection"] == "sealed_attempt4_characterization_label"
            and protocol["blood_slots"] == [i for i in range(38)
                                             if i not in (8, 9, 20, 35, 36)]
            and protocol["feature_slots"] == {"glucose": 15, "hba1c": 16, "bmi": 38}
            and protocol["feature_blocks"] == {"glycemic_context": 4, "raw_clinical": 44,
                                                "clinical_state": 192, "retinal_state": 192}
            and protocol["bootstrap"]["draws"] == 1000
            and protocol["bootstrap"]["seed"] == 106222
            and protocol["threads"] == 2
            and protocol["shared_lock"] == str(LOCK)
            and protocol["readout"] == {
                "arms": ["G", "G_eye", "raw", "raw_eye", "state", "state_eye"],
                "estimator": "logistic_regression_l2", "C": 1.0, "solver": "lbfgs",
                "max_iter": 2000, "tolerance": 1e-8, "class_weight": None,
                "random_state": 106222, "preprocessing_fit_roles": [0, 1, 2],
                "threshold_role": 3,
                "threshold_quantile": "one_minus_fold3_H_prevalence",
                "threshold_ties": "include_all_ties",
                "probability_clip": [1e-12, 0.999999999999],
            }
            and protocol["bootstrap"] == {
                "draws": 1000, "seed": 106222, "evaluation_role": 4,
                "minimum_joint_valid_draws": 900,
                "draw_unit": "participant_paired_across_six_arms",
                "retinal_increments": ["raw_minus_raw_eye", "G_minus_G_eye",
                                       "state_minus_state_eye"],
                "family_size": 3,
                "interval_levels": [0.95, 0.9833333333333333],
                "p_values": "finite_two_sided_bootstrap_tail_with_Holm_correction",
            }
            and protocol["runtime"] == {name: importlib.metadata.version(name)
                                        for name in ("numpy", "scipy", "scikit-learn",
                                                     "umap-learn", "torch")}
            and all(protocol[key] is expected for key, expected in FLAGS.items()))
    require(current_admission["code_sha256"] == hash_codes(OWNED))
    require(set(aggregate) == {
                "schema", "status", "protocol_sha256", "source_support", "result",
                "independent_source_projection_equal", "independent_checkpoint_routes_equal",
                "independent_fixed_target_equal", "independent_readout_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "completed"
            and aggregate["protocol_sha256"] == protocol_pin
            and aggregate["independent_source_projection_equal"] is True
            and aggregate["independent_checkpoint_routes_equal"] is True
            and aggregate["independent_fixed_target_equal"] is True
            and aggregate["independent_readout_equal"] is True
            and all(aggregate[key] is expected for key, expected in FLAGS.items()))
    require(set(aggregate["result"]) == {"fixed_target_reconstruction", "recovery"}
            and _validate_source_support(aggregate["source_support"]))
    import bran_r7_obesity_recovery_v1 as kernel
    require(validate_aggregate(aggregate, protocol_pin, kernel,
                               _fraction_statuses_from_parent()))
    require(set(completed) == {"schema", "status", "protocol_sha256",
            "aggregate_sha256", "elapsed_seconds", *FLAGS}
            and completed["schema"] == SCHEMA + "-completed"
            and completed["status"] == "completed"
            and completed["protocol_sha256"] == protocol_pin
            and completed["aggregate_sha256"] == sha(OUT / "aggregate.json")
            and math.isfinite(completed["elapsed_seconds"])
            and all(completed[key] is expected for key, expected in FLAGS.items()))
    progress_value = read(OUT / "progress.json")
    require(set(progress_value) == {"schema", "phase", "status", "pid", *FLAGS}
            and progress_value["schema"] == SCHEMA + "-progress"
            and progress_value["phase"] == "completed"
            and progress_value["status"] == "completed"
            and type(progress_value["pid"]) is int
            and all(progress_value[key] is expected for key, expected in FLAGS.items()))
    return {"status": "saved_audit_passed_without_patient_or_model_access",
            "protocol_sha256": protocol_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args()
    result = {"status": "closed_preflight_failure", **FLAGS}
    try:
        with base.quiet(), threadpool_limits(limits=2), LOCK.open("a") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                result = {"status": "busy_no_source_or_effect_executed", **FLAGS}
            else:
                result = run_locked() if args.run_after_main_review else audit_saved()
    except BaseException:
        result = {"status": "closed_outer_failure", **FLAGS}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] in {
        "completed_pending_saved_audit",
        "saved_audit_passed_without_patient_or_model_access"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
