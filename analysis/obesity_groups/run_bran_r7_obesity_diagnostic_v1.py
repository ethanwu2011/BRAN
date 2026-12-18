"""Runner for the R7 obesity recovery and fixed-geometry diagnostics.

The only saved results are the aggregate, protocol, progress and completion
records, or a failure record with no data. Private captures and fitted objects never
leave this process.
"""
from __future__ import annotations

import argparse
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

import run_bran_r7_obesity_recovery_v2 as recovery


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_DIAGNOSTICS_2026-10-22"
CONTRACT = WORK / "CONTRACT_V1.txt"
ADMISSION = WORK / "ADMISSION_V1.json"
OUT = ROOT / "BRAN_R7_OBESITY_DIAGNOSTIC_V1_ATTEMPT1"
LOCK = recovery.LOCK
PARENT_RECOVERY_DIR = recovery.OUT
PARENT_REPORT_DIR = ROOT / "BRAN_R7_OBESITY_RECOVERY_REPORT_V3_2026-10-22"
PARENT_WORK = recovery.WORK
SCHEMA = "bran-r7-obesity-diagnostic-v1"
ERROR = "bran_r7_obesity_diagnostic_contract_failed"
CONTRACT_SHA256 = "9471b69d032ef34e71116c8521cbd3dcd9279c1675c6057654fce213bf5a0eb5"
RECOVERY_PROTOCOL_SHA256 = "4bd8325339e31df37b0f9af1603a6ea20b127a0c5a79ae9b8243aa11117417e7"
RECOVERY_AGGREGATE_SHA256 = "baa2987e750e660789d82bbeb1c214385b01ebe602e8d5d62c226166f198495b"
RECOVERY_AUDIT_SHA256 = "7ff312348e303734a6d7f34f27f26840fc8b1c00dfe0cd12936e1b096791880b"
REPORT_MANIFEST_SHA256 = "7c32baf777970b9d7b783946a17bab3e74d064edc66370609a5e16f728a9fac0"
PARENT_MODALITY_PROTOCOL_SHA256 = "5fe68d168dfbb9347af416d83ebb9a54f23c896b6a3ad2b42219dc05092ce6ef"
PARENT_MODALITY_AGGREGATE_SHA256 = "9ef991ed6420026f35198887e5242f474b6655d740fd2d875604216e4878cd78"
PARENT_MEMBERSHIP_SHA256 = "85787e145d4191c507c994418554b3569d0e73fbc4d6f84643e2d31ee50d8a30"
PARENT_ACCEPTANCE_SHA256 = "d554a700cc388bc47ae3f2b3139af472052e836c97c4b5a376ae6fa18bea674a"
FINAL_REPORT_ACCEPTANCE_SHA256 = "bb2aeb182a5274c5a1ff7be2eb909cbc8902bbc603abe26a5a30f5da2a4834c2"
CHECKPOINT_SHA256 = "1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e"
OWNED = (
    "run_bran_r7_obesity_diagnostic_v1.py",
    "test_run_bran_r7_obesity_diagnostic_v1.py",
    "BRAN_R7_OBESITY_DIAGNOSTICS_2026-10-22/CONTRACT_V1.txt",
    "bran_r7_obesity_uncertainty_diagnostic_v1.py",
    "test_bran_r7_obesity_uncertainty_diagnostic_v1.py",
    "bran_r7_obesity_geometry_diagnostic_v1.py",
    "test_bran_r7_obesity_geometry_diagnostic_v1.py",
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
PARENT_FLAGS = dict(FLAGS)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


from bran_r7_obesity_saved_bytes_v2 import read, sha


def hash_codes(names):
    return {name: sha(ROOT / name) for name in sorted(set(names))}


def _parent_pins():
    paths = {
        "recovery_protocol": PARENT_RECOVERY_DIR / "protocol.json",
        "recovery_aggregate": PARENT_RECOVERY_DIR / "aggregate.json",
        "recovery_saved_audit": PARENT_WORK / "saved_audit_receipt_v2.json",
        "recovery_report_manifest": PARENT_REPORT_DIR / "manifest.json",
        "final_report_acceptance": PARENT_WORK / "FINAL_REPORT_ACCEPTANCE_V1.json",
        "modality_protocol": recovery.PARENT_DIR / "protocol.json",
        "modality_aggregate": recovery.PARENT_DIR / "aggregate.json",
        "modality_membership": recovery.PARENT_DIR / "membership.json",
        "modality_acceptance": recovery.PARENT_ACCEPTANCE,
    }
    result = {key: sha(path) for key, path in paths.items()}
    require(result == {
        "recovery_protocol": RECOVERY_PROTOCOL_SHA256,
        "recovery_aggregate": RECOVERY_AGGREGATE_SHA256,
        "recovery_saved_audit": RECOVERY_AUDIT_SHA256,
        "recovery_report_manifest": REPORT_MANIFEST_SHA256,
        "final_report_acceptance": FINAL_REPORT_ACCEPTANCE_SHA256,
        "modality_protocol": PARENT_MODALITY_PROTOCOL_SHA256,
        "modality_aggregate": PARENT_MODALITY_AGGREGATE_SHA256,
        "modality_membership": PARENT_MEMBERSHIP_SHA256,
        "modality_acceptance": PARENT_ACCEPTANCE_SHA256,
    })
    receipt = read(PARENT_WORK / "saved_audit_receipt_v2.json")
    require(type(receipt) is dict and receipt.get("status") ==
            "saved_audit_passed_without_patient_or_model_access"
            and receipt.get("protocol_sha256") == RECOVERY_PROTOCOL_SHA256
            and receipt.get("aggregate_sha256") == RECOVERY_AGGREGATE_SHA256
            and set(receipt) == {"status", "protocol_sha256",
                                 "aggregate_sha256", *PARENT_FLAGS}
            and all(receipt.get(key) is value for key, value in PARENT_FLAGS.items()))
    final_acceptance = read(PARENT_WORK / "FINAL_REPORT_ACCEPTANCE_V1.json")
    require(type(final_acceptance) is dict
            and final_acceptance.get("schema") ==
                "bran-r7-obesity-recovery-final-report-acceptance-v1"
            and final_acceptance.get("status") == "audited_report_accepted")
    protocol = read(PARENT_RECOVERY_DIR / "protocol.json")
    aggregate = read(PARENT_RECOVERY_DIR / "aggregate.json")
    require(protocol.get("schema") == "bran-r7-obesity-recovery-v2-protocol"
            and protocol.get("status") == "frozen_before_new_source_projection_or_recovery_readout"
            and aggregate.get("schema") == "bran-r7-obesity-recovery-v2-aggregate"
            and aggregate.get("status") == "completed"
            and aggregate.get("protocol_sha256") == RECOVERY_PROTOCOL_SHA256
            and type(protocol.get("code_sha256")) is dict
            and hash_codes(protocol["code_sha256"]) == protocol["code_sha256"])
    report = aggregate.get("result", {}).get("recovery")
    require(type(report) is dict and report.get("schema") ==
            "bran-r7-obesity-membership-recovery-v1")
    recovery.parent_protocol()
    return result, protocol, aggregate, report


def _expected_code_map(parent_protocol):
    expected = dict(parent_protocol["code_sha256"])
    expected.update(hash_codes(OWNED))
    return expected


def guard_admission():
    require(sha(CONTRACT) == CONTRACT_SHA256)
    pins, parent_protocol, parent_aggregate, parent_report = _parent_pins()
    admission = read(ADMISSION)
    expected_code = _expected_code_map(parent_protocol)
    require(type(admission) is dict and set(admission) == {
        "schema", "status", "main_review", "independent_review", "synthetic_tests",
        "code_sha256", "contract_sha256", "parent_sha256"}
        and admission["schema"] == "bran-r7-obesity-diagnostic-admission-v1"
        and admission["status"] == "main_and_independent_reviewed"
        and admission["main_review"] == admission["independent_review"] == "GO"
        and type(admission["synthetic_tests"]) is int and admission["synthetic_tests"] >= 8
        and admission["code_sha256"] == expected_code
        and admission["contract_sha256"] == CONTRACT_SHA256
        and admission["parent_sha256"] == pins)
    return admission, pins, parent_protocol, parent_aggregate, parent_report


def write_new(path, value):
    require(path.parent == OUT and OUT.is_dir() and not OUT.is_symlink()
            and not path.exists() and not path.is_symlink())
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def progress(phase, status="running"):
    write_new(OUT / "progress.next.json", {
        "schema": SCHEMA + "-progress", "phase": phase,
        "status": status, "pid": os.getpid(), **FLAGS})
    os.replace(OUT / "progress.next.json", OUT / "progress.json")


def make_protocol(pre, source_context, source, admission, pins, parent_protocol):
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_new_source_projection_or_diagnostic",
        "contract_sha256": sha(CONTRACT),
        "admission_sha256": sha(ADMISSION),
        "code_sha256": _expected_code_map(parent_protocol),
        "parent_sha256": pins,
        "recovery_protocol_sha256": RECOVERY_PROTOCOL_SHA256,
        "recovery_aggregate_sha256": RECOVERY_AGGREGATE_SHA256,
        "recovery_report_manifest_sha256": REPORT_MANIFEST_SHA256,
        "source_binding": source.context_binding(source_context),
        "r7_receipt": pre["r7_receipt"],
        "r7_source_binding": pre["r7_binding"],
        "checkpoint_manifest": pre["checkpoint_manifest"],
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "roles": {"discovery": [0, 1, 2], "characterization": [3], "evaluation": [4]},
        "target": "sealed_attempt4_combined_label_reconstructed_with_original_umap8_and_kmeans",
        "recovery_replay": "exact_six_arm_report_equality_required_before_diagnostics",
        "uncertainty_diagnostic": {
            "contrasts": ["raw", "G", "state"], "top_k": 20,
            "brier_bootstrap_replicates": 1000, "brier_bootstrap_seed": 106222,
            "between_class_variance_bands": [0.25, 0.50],
        },
        "geometry_diagnostic": {
            "space": "original_combined_scaler_and_umap8_fixed",
            "k": 3, "bootstrap_resamples": 20, "bootstrap_seed": 97601,
            "minimum_successful_refits": 18,
            "refit": "kmeans_only_on_bootstrap_rows_of_fixed_discovery_embedding",
            "original_full_pipeline_bootstrap_rerun": False,
        },
        "numerical_threads": 2,
        "shared_lock": str(LOCK),
        "runtime": {name: importlib.metadata.version(name)
                    for name in ("numpy", "scipy", "scikit-learn", "umap-learn", "torch")},
        **FLAGS,
    }


def validate_preflight_binding(pre, parent_protocol):
    require(pre["checkpoint_manifest"]["folds"][4]["checkpoint_sha256"] == CHECKPOINT_SHA256
            and pre["r7_receipt"] == parent_protocol["r7_receipt"]
            and pre["r7_binding"] == parent_protocol["r7_source_binding"]
            and pre["checkpoint_manifest"] == parent_protocol["checkpoint_manifest"])
    return True


def validate_initial_source_binding(source, source_context, parent_protocol):
    binding = source.context_binding(source_context)
    require(binding == parent_protocol["source_binding"])
    return binding


def _same_capture(a, b):
    ga, gb = a._geometry, b._geometry
    return (recovery._same_private_target(a._target, b._target)
            and all(np.array_equal(getattr(ga, key), getattr(gb, key), equal_nan=True)
                    for key in ("_discovery_reduced", "_characterization_reduced",
                                "_evaluation_reduced", "_characterization_labels",
                                "_evaluation_labels")))


def capture_target_pair(combined_a, combined_b, folds, eligible, context, char_y,
                        structure, membership, *, capture_fixed_geometry,
                        reconstruct_fn, fit_representation, transform, fit_kmeans):
    """Capture two exact target replays using the original three context fields."""
    context_values = np.asarray(context, dtype=np.float64)
    fold_values = np.asarray(folds)
    require(context_values.ndim == 2 and context_values.shape[1] == 4
            and fold_values.ndim == 1 and len(context_values) == len(fold_values))
    target_context = context_values[:, :3]
    kwargs = {
        "reconstruct_fn": reconstruct_fn,
        "fit_representation": fit_representation,
        "transform": transform,
        "fit_kmeans": fit_kmeans,
    }
    first = capture_fixed_geometry(
        combined_a, folds, eligible, target_context, char_y,
        structure, membership, **kwargs)
    second = capture_fixed_geometry(
        combined_b, folds, eligible, target_context, char_y,
        structure, membership, **kwargs)
    require(_same_capture(first, second))
    return first, second


def validate_uncertainty_parent_binding(summary, sealed_report, sealed_structure):
    """Bind the saved uncertainty aggregate to the completed report and role size."""
    roles = sealed_structure["routes"]["combined"]["support"]["cohort_rows"]
    evaluation_n = roles["evaluation"]
    require(type(evaluation_n) is int and evaluation_n >= 40
            and summary["evaluation_n"] == evaluation_n
            and summary["bootstrap"]["jointly_valid_draws"] ==
                sealed_report["bootstrap"]["jointly_valid_draws"])
    for name in ("raw", "G", "state"):
        item = summary["contrasts"][name]
        sealed = sealed_report["eye_increment_contrasts"][name]
        require(item["logloss_difference_mean"] == sealed["mean_logloss_reduction"]
                and item["existing_logloss_ci95"] == sealed["ci95"])
    return True


def validate_saved_aggregate_bindings(aggregate, sealed_report, sealed_structure,
                                     protocol_pin, uncertainty, geometry):
    """Composition used by the saved-file audit and synthetic fixtures."""
    _validate_aggregate(aggregate, protocol_pin, uncertainty, geometry)
    require(aggregate["saved_full_pipeline_stability"] ==
            _saved_full_pipeline_stability(sealed_structure))
    require(validate_uncertainty_parent_binding(
        aggregate["uncertainty"], sealed_report, sealed_structure))
    return True


def _saved_full_pipeline_stability(structure):
    value = structure["routes"]["combined"]["stability"]
    expected = {"status", "successful_bootstraps", "required_successful_bootstraps",
                "characterization_ari", "evaluation_ari", "median_minimum", "q025_minimum"}
    require(type(value) is dict and set(value) == expected
            and value["status"] == "stability_gate_failed"
            and type(value["successful_bootstraps"]) is int
            and type(value["required_successful_bootstraps"]) is int
            and value["required_successful_bootstraps"] == 18
            and value["median_minimum"] == 0.75 and value["q025_minimum"] == 0.50)
    for name in ("characterization_ari", "evaluation_ari"):
        ari = value[name]
        if ari is not None:
            require(type(ari) is dict and set(ari) == {"q025", "q500", "q975"}
                    and all(type(item) in (int, float) and math.isfinite(item)
                            and -1 <= item <= 1 for item in ari.values()))
    return dict(value)


def _validate_aggregate(value, protocol_sha, uncertainty, geometry):
    required = {"schema", "status", "protocol_sha256", "parent_recovery_report_exact",
                "independent_source_projection_equal", "independent_checkpoint_routes_equal",
                "independent_target_equal", "independent_diagnostics_equal", "uncertainty",
                "geometry", "saved_full_pipeline_stability", *FLAGS}
    require(type(value) is dict and set(value) == required
            and value["schema"] == SCHEMA + "-aggregate" and value["status"] == "completed"
            and value["protocol_sha256"] == protocol_sha
            and all(value[key] is True for key in (
                "parent_recovery_report_exact", "independent_source_projection_equal",
                "independent_checkpoint_routes_equal", "independent_target_equal",
                "independent_diagnostics_equal"))
            and all(value[key] is expected for key, expected in FLAGS.items()))
    require(uncertainty.validate_summary(value["uncertainty"])
            and geometry.validate_summary(value["geometry"]))
    stability = value["saved_full_pipeline_stability"]
    require(type(stability) is dict and set(stability) == {
        "status", "successful_bootstraps", "required_successful_bootstraps",
        "characterization_ari", "evaluation_ari", "median_minimum", "q025_minimum"}
        and stability["status"] == "stability_gate_failed"
        and type(stability["successful_bootstraps"]) is int
        and 0 <= stability["successful_bootstraps"] <= 20
        and type(stability["required_successful_bootstraps"]) is int
        and stability["required_successful_bootstraps"] == 18
        and stability["median_minimum"] == 0.75 and stability["q025_minimum"] == 0.50)
    for role in ("characterization_ari", "evaluation_ari"):
        quantiles = stability[role]
        require(quantiles is None or type(quantiles) is dict
                and set(quantiles) == {"q025", "q500", "q975"}
                and all(type(number) in (int, float) and math.isfinite(number)
                        and -1 <= number <= 1 for number in quantiles.values())
                and quantiles["q025"] <= quantiles["q500"] <= quantiles["q975"])
    return True


def analyze_replayed_pair(fitted_a, report_a, fitted_b, report_b, sealed_report,
                          kernel, cap_a, cap_b, uncertainty, geometry,
                          summarize_uncertainty, summarize_geometry):
    """Run no diagnostic until the full completed report replays exactly."""
    require(kernel.validate_report(report_a) and kernel.validate_report(report_b)
            and report_a == report_b == sealed_report)
    require(_same_capture(cap_a, cap_b))
    uncertainty_a = summarize_uncertainty(fitted_a, report_a, kernel)
    uncertainty_b = summarize_uncertainty(fitted_b, report_b, kernel)
    geometry_a = summarize_geometry(cap_a)
    geometry_b = summarize_geometry(cap_b)
    require(uncertainty.validate_summary(uncertainty_a)
            and geometry.validate_summary(geometry_a)
            and uncertainty_a == uncertainty_b and geometry_a == geometry_b)
    return uncertainty_a, geometry_a


def run_locked():
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    started = time.monotonic()
    phase = "authentication"
    try:
        progress(phase)
        admission, pins, parent_protocol, parent_aggregate, parent_report = guard_admission()
        old, source, order, _old_routes, _old_fixed, _old_kernel, _closure, _old_admission = recovery.dependencies()
        fixed = __import__("bran_r7_obesity_fixed_target_v2")
        routes = __import__("bran_r7_obesity_recovery_routes_v1")
        kernel = __import__("bran_r7_obesity_recovery_v1")
        uncertainty = __import__("bran_r7_obesity_uncertainty_diagnostic_v1")
        geometry = __import__("bran_r7_obesity_geometry_diagnostic_v1")
        from bran_r7_obesity_uncertainty_diagnostic_v1 import summarize as summarize_uncertainty
        from bran_r7_obesity_geometry_diagnostic_v1 import capture_fixed_geometry, summarize_geometry
        import bran_subgroup_methods_kernel_v1 as frozen
        import bran_umap_kmeans_kernel_v1 as umap_kernel
        # The source check returns names bound by the existing source and adapter closure.
        protocol_code = dict(parent_protocol["code_sha256"])
        protocol_code.update(hash_codes(OWNED))
        require(protocol_code == admission["code_sha256"])
        pre = old.preflight()
        validate_preflight_binding(pre, parent_protocol)
        source_context = source.source_context()
        validate_initial_source_binding(source, source_context, parent_protocol)
        protocol = make_protocol(pre, source_context, source, admission, pins, parent_protocol)
        require(protocol["code_sha256"] == protocol_code)
        write_new(OUT / "protocol.json", protocol)
        protocol_pin = sha(OUT / "protocol.json")

        phase = "independent_source_projection"
        progress(phase)
        first = source.project(source_context, positional=False)
        second = source.project(source_context, positional=True)
        require(source.private_equal(first, second))
        support = source.support(first)
        require(support == pre["source_aggregate"]["date_linked_source_support"]
                and support["obesity"]["status"] == "supported")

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
        route_a = routes.infer(bound, recovery_binding, pre["r7_binding"], first[1], lambda *_: None)
        route_b = routes.infer(bound, recovery_binding, pre["r7_binding"], second[1], lambda *_: None)
        require(recovery.recovery_equal(route_a, route_b)
                and route_a.original_routes.fold == 4
                and route_a.original_routes.checkpoint_sha256 == CHECKPOINT_SHA256
                and np.array_equal(route_a.original_routes.original_frame.original_folds, first[1]))

        frame = route_a.original_routes.original_frame
        matched = (route_a.original_routes.blood_available
                   & route_a.original_routes.retinal_available
                   & route_a.original_routes.combined_available)
        eligible, clinical_context = recovery.base.make_context(
            frame, bound.paired, first[2]["obesity"], matched, routes.BLOOD)
        char_y = recovery.characterization_outcome(first, eligible)
        structure = read(recovery.PARENT_DIR / "structure.json")
        membership = read(recovery.PARENT_DIR / "membership.json")["membership"]
        combined = route_a.original_routes.combined_state192

        phase = "fixed_target_reconstruction_and_recovery_replay"
        progress(phase)
        cap_a, cap_b = capture_target_pair(
            combined, route_b.original_routes.combined_state192, first[1], eligible,
            clinical_context, char_y, structure, membership,
            capture_fixed_geometry=capture_fixed_geometry,
            reconstruct_fn=fixed.reconstruct,
            fit_representation=frozen._fit_representation,
            transform=frozen._transform, fit_kmeans=umap_kernel._fit_kmeans)
        blocks_a = recovery.feature_blocks(bound.paired, route_a)
        blocks_b = recovery.feature_blocks(bound.paired, route_b)
        require(all(np.array_equal(blocks_a[key], blocks_b[key], equal_nan=True)
                    for key in blocks_a))
        y = np.full(len(eligible), np.nan, dtype=np.float64)
        y[eligible] = (cap_a._target._labels[eligible] == cap_a._target.target_label).astype(float)
        y_b = np.full(len(eligible), np.nan, dtype=np.float64)
        y_b[eligible] = (cap_b._target._labels[eligible] == cap_b._target.target_label).astype(float)
        require(np.array_equal(y, y_b, equal_nan=True))
        fitted_a = kernel.fit(blocks_a, y, first[1], eligible)
        report_a = kernel.evaluate(fitted_a)
        fitted_b = kernel.fit(blocks_b, y_b, first[1], eligible)
        report_b = kernel.evaluate(fitted_b)
        require(kernel.validate_report(report_a) and report_a == report_b
                and report_a == parent_report)

        # New diagnostics begin only after exact replay of the entire completed report.
        uncertainty_result, geometry_a = analyze_replayed_pair(
            fitted_a, report_a, fitted_b, report_b, parent_report, kernel,
            cap_a, cap_b, uncertainty, geometry,
            summarize_uncertainty, summarize_geometry)
        validate_uncertainty_parent_binding(uncertainty_result, parent_report, structure)
        safe_stability = _saved_full_pipeline_stability(structure)
        current_admission, current_pins, current_parent_protocol, _, current_report = guard_admission()
        require(current_admission == admission and current_pins == pins
                and current_parent_protocol == parent_protocol
                and current_report == parent_report
                and source.context_equal(source_context, source.source_context())
                and protocol["code_sha256"] == _expected_code_map(current_parent_protocol)
                and protocol["parent_sha256"] == _parent_pins()[0]
                and sha(OUT / "protocol.json") == protocol_pin
                and protocol["contract_sha256"] == sha(CONTRACT)
                and protocol["admission_sha256"] == sha(ADMISSION))
        aggregate = {
            "schema": SCHEMA + "-aggregate", "status": "completed",
            "protocol_sha256": protocol_pin,
            "parent_recovery_report_exact": True,
            "independent_source_projection_equal": True,
            "independent_checkpoint_routes_equal": True,
            "independent_target_equal": True,
            "independent_diagnostics_equal": True,
            "uncertainty": uncertainty_result,
            "geometry": geometry_a,
            "saved_full_pipeline_stability": safe_stability,
            **FLAGS,
        }
        _validate_aggregate(aggregate, protocol_pin, uncertainty, geometry)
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
        write_new(OUT / "failure.json", {
            "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
            "phase": phase, "error_class": type(error).__name__ if type(error).__name__ in {
                "ValueError", "TypeError", "KeyError", "FileNotFoundError", "OSError",
                "RuntimeError", "MemoryError", "ImportError", "AssertionError",
                "PermissionError", "IndexError", "AttributeError"} else "other",
            "code_only_frames": frames[-12:], "exception_text_emitted": False, **FLAGS})
        progress(phase, "failed")
        return {"status": "closed_technical_failure", "phase": phase, **FLAGS}


def audit_saved():
    """Checks saved files only. Does not resolve source or model adapters."""
    require(OUT.is_dir() and not OUT.is_symlink()
            and {p.name for p in OUT.iterdir()} ==
                {"protocol.json", "progress.json", "aggregate.json", "completed.json"})
    for path in OUT.iterdir():
        require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    admission, pins, parent_protocol, _parent_aggregate, _parent_report = guard_admission()
    protocol = read(OUT / "protocol.json")
    aggregate = read(OUT / "aggregate.json")
    completed = read(OUT / "completed.json")
    progress_value = read(OUT / "progress.json")
    import bran_r7_obesity_uncertainty_diagnostic_v1 as uncertainty
    import bran_r7_obesity_geometry_diagnostic_v1 as geometry
    expected_code = _expected_code_map(parent_protocol)
    protocol_pin = sha(OUT / "protocol.json")
    require(type(protocol) is dict and set(protocol) == {
        "schema", "status", "contract_sha256", "admission_sha256", "code_sha256",
        "parent_sha256", "recovery_protocol_sha256", "recovery_aggregate_sha256",
        "recovery_report_manifest_sha256", "source_binding", "r7_receipt",
        "r7_source_binding", "checkpoint_manifest", "checkpoint_sha256", "roles",
        "target", "recovery_replay", "uncertainty_diagnostic", "geometry_diagnostic",
        "numerical_threads", "shared_lock", "runtime", *FLAGS}
        and protocol["schema"] == SCHEMA + "-protocol"
        and protocol["status"] == "frozen_before_new_source_projection_or_diagnostic"
        and protocol["contract_sha256"] == CONTRACT_SHA256
        and protocol["admission_sha256"] == sha(ADMISSION)
        and protocol["code_sha256"] == expected_code
        and protocol["parent_sha256"] == pins
        and protocol["recovery_protocol_sha256"] == RECOVERY_PROTOCOL_SHA256
        and protocol["recovery_aggregate_sha256"] == RECOVERY_AGGREGATE_SHA256
        and protocol["recovery_report_manifest_sha256"] == REPORT_MANIFEST_SHA256
        and protocol["source_binding"] == parent_protocol["source_binding"]
        and protocol["r7_receipt"] == parent_protocol["r7_receipt"]
        and protocol["r7_source_binding"] == parent_protocol["r7_source_binding"]
        and protocol["checkpoint_manifest"] == parent_protocol["checkpoint_manifest"]
        and protocol["checkpoint_sha256"] == CHECKPOINT_SHA256
        and protocol["roles"] == {"discovery": [0, 1, 2], "characterization": [3],
                                   "evaluation": [4]}
        and protocol["target"] == "sealed_attempt4_combined_label_reconstructed_with_original_umap8_and_kmeans"
        and protocol["recovery_replay"] == "exact_six_arm_report_equality_required_before_diagnostics"
        and protocol["numerical_threads"] == 2 and protocol["shared_lock"] == str(LOCK)
        and protocol["runtime"] == {name: importlib.metadata.version(name)
                                     for name in ("numpy", "scipy", "scikit-learn",
                                                  "umap-learn", "torch")}
        and all(protocol[key] is expected for key, expected in FLAGS.items()))
    require(set(protocol["uncertainty_diagnostic"]) == {
        "contrasts", "top_k", "brier_bootstrap_replicates", "brier_bootstrap_seed",
        "between_class_variance_bands"}
        and protocol["uncertainty_diagnostic"] == {
            "contrasts": ["raw", "G", "state"], "top_k": 20,
            "brier_bootstrap_replicates": 1000, "brier_bootstrap_seed": 106222,
            "between_class_variance_bands": [0.25, 0.50]})
    require(protocol["geometry_diagnostic"] == {
        "space": "original_combined_scaler_and_umap8_fixed", "k": 3,
        "bootstrap_resamples": 20, "bootstrap_seed": 97601,
        "minimum_successful_refits": 18,
        "refit": "kmeans_only_on_bootstrap_rows_of_fixed_discovery_embedding",
        "original_full_pipeline_bootstrap_rerun": False})
    sealed_structure = read(recovery.PARENT_DIR / "structure.json")
    _, _, _, sealed_report = _parent_pins()
    validate_saved_aggregate_bindings(aggregate, sealed_report, sealed_structure,
                                      protocol_pin, uncertainty, geometry)
    require(set(completed) == {"schema", "status", "protocol_sha256",
            "aggregate_sha256", "elapsed_seconds", *FLAGS}
            and completed["schema"] == SCHEMA + "-completed"
            and completed["status"] == "completed"
            and completed["protocol_sha256"] == protocol_pin
            and completed["aggregate_sha256"] == sha(OUT / "aggregate.json")
            and type(completed["elapsed_seconds"]) in (int, float)
            and math.isfinite(completed["elapsed_seconds"])
            and all(completed[key] is expected for key, expected in FLAGS.items()))
    require(set(progress_value) == {"schema", "phase", "status", "pid", *FLAGS}
            and progress_value["schema"] == SCHEMA + "-progress"
            and progress_value["phase"] == "completed"
            and progress_value["status"] == "completed"
            and type(progress_value["pid"]) is int
            and all(progress_value[key] is expected for key, expected in FLAGS.items()))
    return {"status": "saved_audit_passed_without_patient_or_model_access",
            "protocol_sha256": protocol_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}


def main(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args(argv)
    result = {"status": "closed_preflight_failure", **FLAGS}
    try:
        with recovery.base.quiet(), threadpool_limits(limits=2), LOCK.open("a") as lock:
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
        "completed_pending_saved_audit", "saved_audit_passed_without_patient_or_model_access"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
