"""Runner for the F6 retinal glycemic analysis.

Real-data work runs only with the ``--run-after-main-review`` flag. Synthetic
unit tests cover only the preparation and run-record helpers.
"""

from __future__ import annotations

import argparse
from dataclasses import fields
import fcntl
import json
import os
from pathlib import Path
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

import bran_cgm_routes_f6 as routes
import bran_cgm_date_linked_f6 as date_linked
import bran_glycemic_context_f6 as context_kernel
import bran_retinal_glycemic_discordance_f6 as analysis
import bran_fixed_frame_order_d42 as frame_order
import run_bran_cgm_date_linked_f6 as source
import run_bran_r7_fixed_state_p1 as fixed_r7
import run_bran_robust_clinical_r7 as r7
from audit_bran_robust_clinical_r7_v2 import authenticate as authenticate_r7
from bran_multisource_binding_v3 import load_bound_sources
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RETINAL_GLYCEMIC_DISCORDANCE_F6_ATTEMPT1"
SCHEMA = "bran-retinal-glycemic-discordance-f6-run-v1"
ERROR = "bran_retinal_glycemic_discordance_f6_runner_failed"
PLAN = "BRAN_FIGURE6_GLYCEMIC_DISCORDANCE_2026-10-05/PLAN.txt"
SOURCE_CONTRACT = "BRAN_FIGURE6_GLYCEMIC_DISCORDANCE_2026-10-05/SOURCE_CONTRACT.txt"
PHASES = ("authentication", "protocol", "first_projection", "independent_projection",
          "state_inference", "readout_fit", "analysis_replay", "post_authentication",
          "aggregate", "completed")
FLAGS = {
    "patient_values_states_predictions_or_draws_emitted": False,
    "new_encoder_or_cluster_fit": False,
    "prior_gate_changed_or_claimed_passed": False,
    "causal_or_retinal_mechanism_claim": False,
}
CODE = tuple(sorted({
    "run_bran_retinal_glycemic_discordance_f6.py",
    "test_run_bran_retinal_glycemic_discordance_f6.py",
    "test_bran_glycemic_context_f6.py",
    "test_bran_retinal_glycemic_discordance_f6.py",
    "bran_cgm_routes_f6.py", "test_bran_cgm_routes_f6.py",
    "bran_cgm_fixed_r7_d31.py", "bran_fixed_frame_order_d42.py",
    "bran_glycemic_context_f6.py", "bran_retinal_glycemic_discordance_f6.py",
    "bran_cgm_date_linked_f6.py", "run_bran_cgm_date_linked_f6.py",
    "test_bran_cgm_date_linked_f6.py", "test_run_bran_cgm_date_linked_f6.py",
    "bran_cgm_variability_effect_d32.py", "bran_cgm_added_value_kernel_v1.py",
    "bran_platelet_course_d12.py", "bran_platelet_course_d14.py",
    "bran_clinical_semantics_v1.py", "bran_r7_fixed_state_p1.py",
    "bran_v5_state_routes.py", "bran_multisource_binding_v3.py",
    "bran_multisource_reference_predictions_v2.py",
    "bran_multisource_reference_roles_v2.py", "bran_multisource_batches_v2.py",
    "bran_multisource_outcomes_v2.py", "run_bran_r7_fixed_state_p1.py",
    "run_bran_robust_clinical_r7.py", "audit_bran_robust_clinical_r7_v2.py",
    "run_bran_multisource_retinal_features_v2.py",
    "bran_cgm_effect_assembly_d32.py", "bran_cgm_visit_window_d30.py",
    "bran_cgm_clinical_ready_d22.py", "patient_atlas_raw_audit.py",
    "bran_other_disease_panel_experiment_v1.py", "bran_disease_structure_experiment_v1.py",
    PLAN, SOURCE_CONTRACT,
}))
CODE = tuple(sorted(set(CODE) | set(source.CODE)))
PARENT_FILES = {"source_protocol": source.OUT / "protocol.json",
                "source_aggregate": source.OUT / "aggregate.json",
                "source_completed": source.OUT / "completed.json",
                "r7_protocol": r7.paths("fit", 1)[0] / "protocol.json",
                "r7_aggregate": r7.paths("fit", 1)[0] / "aggregate.json",
                "r7_completed": r7.paths("fit", 1)[0] / "completed.json"}
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "RuntimeError",
                           "OSError", "MemoryError", "PermissionError", "ImportError",
                           "FileNotFoundError", "AssertionError", "UnicodeError",
                           "OverflowError", "IndexError"})
CONTEXT_REASONS = frozenset({"role_support", "hba1c_knots", "mean_knots",
                             "source_support", "matched_support"})


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _hex(value):
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _hash_map(paths):
    require(all(path.is_file() and not path.is_symlink()
                and path.stat().st_nlink == 1 for path in paths.values()))
    return {name: sha(path) for name, path in paths.items()}


def code_hashes():
    return {name: sha(ROOT / name) for name in CODE}


def write_new(path, value):
    require(type(value) is dict and path.parent == OUT and OUT.is_dir()
            and not OUT.is_symlink() and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_size < 8_000_000)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def progress(phase, status="running"):
    require(phase in PHASES and status in {"running", "completed", "failed"})
    temporary = OUT / "progress.next.json"
    write_new(temporary, {"schema": SCHEMA + "-progress", "phase": phase,
                          "status": status, **FLAGS})
    os.replace(temporary, OUT / "progress.json")


def preflight():
    """Check the date-linked source and the exact R7 fold-four hash."""
    source_audit = source.audit_receipts()
    require(source_audit.get("status") == "receipt_audit_passed_without_source_projection")
    source_aggregate = source.read(source.OUT / "aggregate.json")
    source.validate_aggregate(source_aggregate, source_audit["protocol_sha256"])
    r7_protocol, _r7_aggregate, components, r7_receipt = authenticate_r7("fit", 1)
    binding = r7_protocol["source_binding"]
    manifest = fixed_r7.checkpoint_manifest(components, "R", binding)
    fixed_r7.validate_checkpoint_manifest(manifest, "R", binding)
    checkpoint = r7.paths("fit", 1)[1] / "fold4_R.pt"
    require(checkpoint.is_file() and not checkpoint.is_symlink()
            and checkpoint.stat().st_nlink == 1
            and sha(checkpoint) == manifest["folds"][4]["checkpoint_sha256"])
    parents = _hash_map(PARENT_FILES)
    require(parents["source_protocol"] == source_audit["protocol_sha256"]
            and parents["source_aggregate"] == source_audit["aggregate_sha256"]
            and parents["r7_protocol"] == r7_receipt["protocol_sha256"]
            and parents["r7_aggregate"] == r7_receipt["aggregate_sha256"]
            and parents["r7_completed"] == r7_receipt["terminal_sha256"])
    return {"source_audit": source_audit, "source_aggregate": source_aggregate,
            "r7_receipt": r7_receipt, "r7_binding": binding,
            "checkpoint_manifest": manifest, "checkpoint_path": checkpoint,
            "parent_sha256": parents, "code_sha256": code_hashes()}


def protocol(pre, source_context):
    frozen, groups, metadata = source_context
    require(type(groups) is dict and set(groups) == {"obesity", "t2d"})
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_state_inference_or_readout_fit",
        "plan_sha256": sha(ROOT / PLAN),
        "source_contract_sha256": sha(ROOT / SOURCE_CONTRACT),
        "source_contract": date_linked.CONTRACT,
        "source_audit": pre["source_audit"],
        "source_support": pre["source_aggregate"]["date_linked_source_support"],
        "r7_receipt": pre["r7_receipt"], "parent_sha256": pre["parent_sha256"],
        "code_sha256": pre["code_sha256"], "r7_source_binding": pre["r7_binding"],
        "r7_checkpoint_manifest": pre["checkpoint_manifest"],
        "source_context_binding": source.context_binding(source_context),
        "metadata_sha256": metadata,
        "populations": ["recorded_obesity", "recorded_t2d"],
        "roles": "original_discovery_0_1_2_scale_3_test_4",
        "context": "typed_age_hba1c_spline_cgm_mean_spline_bmi_availability",
        "endpoint": "date_linked_CV_percentage_points",
        "readouts": {"alpha": analysis.ALPHA, "state_dimensions": routes.STATE_DIM,
                      "discovery_folds": [0, 1, 2], "scale_fold": 3,
                      "test_fold": 4, "bootstrap_draws": analysis.DRAW_COUNT,
                      "minimum_valid_draws": analysis.MIN_VALID},
        "independent_source_projections": True,
        "model_and_analysis_replay_planned": any(
            pre["source_aggregate"]["date_linked_source_support"][name]["status"]
            == "supported" for name in ("obesity", "t2d")),
        "shared_lock": True, "threads": 2, **FLAGS,
    }


def _same_array(left, right):
    return (type(left) is np.ndarray and type(right) is np.ndarray
            and left.shape == right.shape and left.dtype == right.dtype
            and np.array_equal(left, right, equal_nan=True))


def _same_dataclass(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is np.ndarray:
        return _same_array(left, right)
    if hasattr(left, "__dataclass_fields__"):
        return all(_same_dataclass(getattr(left, item.name), getattr(right, item.name))
                   for item in fields(left))
    if type(left) is dict:
        return (set(left) == set(right)
                and all(_same_dataclass(left[key], right[key]) for key in left))
    if type(left) in (tuple, list):
        return (len(left) == len(right)
                and all(_same_dataclass(a, b) for a, b in zip(left, right)))
    return left == right


def _population_arrays(projection, route_frame, bound, group_name):
    ids, outer, groups, source_eligible, metrics = projection
    n = len(ids)
    paired = bound.paired
    raw_frame = route_frame.both_frame
    require(type(ids) is tuple and type(outer) is np.ndarray and outer.shape == (n,)
            and type(source_eligible) is np.ndarray and source_eligible.dtype == bool
            and source_eligible.shape == (n,) and type(metrics) is dict
            and set(metrics) == set(np.flatnonzero(source_eligible).tolist())
            and group_name in groups and groups[group_name].shape == (n,))
    require(np.array_equal(raw_frame.original_folds, outer)
            and len(paired.names) == paired.c.shape[1]
            and paired.names.count("vit_bmi_vsorres") == 1)
    raw_index = paired.names.index("vit_bmi_vsorres")
    require(raw_index in paired.eligible_indices)
    bmi_slot = paired.eligible_indices.index(raw_index)
    bmi = np.asarray(raw_frame.clinical_values[:, bmi_slot], dtype=np.float64).copy()
    bmi_observed = raw_frame.clinical_observed[:, bmi_slot].copy()
    bmi[~bmi_observed] = np.nan
    hba1c = np.full(n, np.nan, np.float64)
    cgm_mean = np.full(n, np.nan, np.float64)
    cv_points = np.full(n, np.nan, np.float64)
    for index, (selected, window) in metrics.items():
        require(type(index) is int and 0 <= index < n
                and type(selected) is date_linked.PrivateDateLinkedHbA1cDay
                and type(window) is date_linked.DateLinkedCGMWindow)
        hba1c[index] = selected.value_percent
        cgm_mean[index] = window.mean_glucose_mg_dl
        cv_points[index] = 100.0 * window.cv_fraction
    eligible = (source_eligible & groups[group_name] & bmi_observed
                & np.isfinite(bmi) & (bmi > 0)
                & route_frame.clinical_available & route_frame.retinal_available
                & raw_frame.both_available)
    require(np.isfinite(hba1c[eligible]).all() and np.isfinite(cgm_mean[eligible]).all()
            and np.isfinite(cv_points[eligible]).all())
    return {"eligible": eligible, "bmi": bmi, "hba1c": hba1c,
            "cgm_mean": cgm_mean, "cv_points": cv_points,
            "group": groups[group_name].copy(), "source_eligible": source_eligible.copy()}


def _coverage_summary(name, outer, group, source_eligible, matched_eligible):
    """Expose support flags only, with complementary suppression inherited from source."""
    source_summary = source._cohort_support(name, outer, group, source_eligible)
    matched_summary = source._cohort_support(name, outer, group, matched_eligible)
    return {
        "source_support": source_summary,
        "matched_support": matched_summary,
        "source_admitted": source_summary["status"] == "supported",
        "matched_admitted": matched_summary["status"] == "supported",
        "context_status": "not_evaluated",
        "context_reason": "source_support" if source_summary["status"] != "supported"
        else "matched_support" if matched_summary["status"] != "supported" else None,
    }


def _coverage_admits_readout(summary):
    require(type(summary) is dict and type(summary.get("source_admitted")) is bool
            and type(summary.get("matched_admitted")) is bool)
    return summary["source_admitted"] and summary["matched_admitted"]


def _prepare_population(name, frame, clinical_state, combined_state, raw_values,
                        raw_observed, eligible, hba1c, cgm_mean, bmi,
                        clinical_available, combined_available, binding, cv_points):
    clinical_context = context_kernel.build(frame, hba1c, cgm_mean, bmi, eligible)
    if clinical_context.status == "supported":
        analysis_eligible = eligible
        design = clinical_context.matrix
    else:
        # Preserve unsupported context as unsupported. Never fit against a
        # placeholder or a fallback design when the fixed context has no support.
        analysis_eligible = np.zeros_like(eligible, dtype=bool)
        design = _zero_context(len(frame.original_folds))
    discovery = np.full(len(frame.original_folds), np.nan, np.float64)
    discovery_mask = analysis_eligible & (frame.original_folds <= 2)
    discovery[discovery_mask] = cv_points[discovery_mask]
    prepared = analysis.prepare_population(
        name, clinical_state, combined_state, raw_values, raw_observed, design,
        frame.original_folds, analysis_eligible, discovery, clinical_available,
        combined_available, binding, binding)
    return clinical_context, analysis_eligible, discovery, prepared


def _population_pass(projection, route_frame, bound, binding):
    arrays = {name: _population_arrays(projection, route_frame, bound, group)
              for name, group in (("recorded_obesity", "obesity"),
                                  ("recorded_t2d", "t2d"))}
    frame = route_frame.both_frame
    results = {}
    source_support = source.support(projection)
    for name, values in arrays.items():
        group_name = "obesity" if name == "recorded_obesity" else "t2d"
        coverage = _coverage_summary(
            group_name, frame.original_folds, values["group"],
            values["source_eligible"], values["eligible"])
        require(coverage["source_support"] == source_support[group_name])
        if not _coverage_admits_readout(coverage):
            report = analysis._closed_report(name, "role_support")
            all_nan = np.full(len(frame.original_folds), np.nan, np.float64)
            results[name] = (values, None, None, all_nan, report, coverage)
            continue
        clinical_context, analysis_eligible, _discovery, prepared = _prepare_population(
            name, frame, route_frame.clinical_state192, frame.state192,
            frame.clinical_values, frame.clinical_observed, values["eligible"],
            values["hba1c"], values["cgm_mean"], values["bmi"],
            route_frame.clinical_available, frame.both_available,
            route_frame.frame_binding_sha256, values["cv_points"])
        fold4 = np.full(len(frame.original_folds), np.nan, np.float64)
        if prepared.status == "supported":
            test = prepared.test_index
            require(np.array_equal(test, np.flatnonzero(analysis_eligible
                                                        & (frame.original_folds == 4))))
            fold4[test] = values["cv_points"][test]
        report = analysis.analyze_population(prepared, fold4)
        analysis.validate_report(report)
        coverage["context_status"] = clinical_context.status
        coverage["context_reason"] = clinical_context.reason
        results[name] = (values, clinical_context, prepared, fold4, report, coverage)
    return results


def _zero_context(n):
    """Shape-only design for a context with no eligible rows. It is never used as a fallback fit."""
    return np.zeros((n, 1), dtype=np.float64)


def _private_pass_equal(first, second):
    try:
        for name in analysis.POPULATIONS:
            a, b = first[name], second[name]
            context_equal = ((a[1] is None and b[1] is None)
                             or (a[1] is not None and b[1] is not None
                                 and _same_dataclass(a[1], b[1])))
            prepared_equal = ((a[2] is None and b[2] is None)
                              or (a[2] is not None and b[2] is not None
                                  and analysis.private_equal(a[2], b[2])))
            if not (context_equal and prepared_equal
                    and np.array_equal(a[3], b[3], equal_nan=True)
                    and a[4] == b[4] and a[5] == b[5]):
                return False
            for key in a[0]:
                av, bv = a[0][key], b[0][key]
                if type(av) is np.ndarray and not _same_array(av, bv):
                    return False
        return True
    except (TypeError, ValueError, KeyError, AttributeError):
        return False


def _state_pass(bound, binding, projection, callback):
    ids, outer, _groups, _eligible, _metrics = projection
    order = frame_order.capture(bound, binding, ids, outer)
    route_frame = routes.infer(bound, {"source_binding": binding,
                                       "checkpoint_manifest": callback["manifest"]},
                               binding, outer, callback["progress"])
    require(route_frame.fold == 4 and route_frame.frame_binding_sha256
            == routes._frame_binding(callback["manifest"]["folds"][4])[0]
            and route_frame.checkpoint_sha256
            == callback["manifest"]["folds"][4]["checkpoint_sha256"])
    return order, route_frame


def _post_authentication(pre, original_context, frozen_pin):
    require(_hash_map(PARENT_FILES) == pre["parent_sha256"]
            and code_hashes() == pre["code_sha256"]
            and sha(ROOT / PLAN) == read(OUT / "protocol.json")["plan_sha256"]
            and sha(ROOT / SOURCE_CONTRACT)
                == read(OUT / "protocol.json")["source_contract_sha256"]
            and sha(OUT / "protocol.json") == frozen_pin)
    checkpoint = pre["checkpoint_path"]
    require(checkpoint.is_file() and not checkpoint.is_symlink()
            and checkpoint.stat().st_nlink == 1
            and sha(checkpoint) == pre["checkpoint_manifest"]["folds"][4]["checkpoint_sha256"]
            and source.context_equal(original_context, source.source_context())
            and load_bound_sources().receipt() == pre["r7_binding"])


def _aggregate(frozen_pin, reports, state_replayed, analysis_replayed, coverage):
    family = analysis.combine_family(reports["recorded_obesity"], reports["recorded_t2d"])
    analysis.validate_family(family)
    value = {"schema": SCHEMA + "-aggregate", "status": "completed_exploratory_analysis",
             "protocol_sha256": frozen_pin, "clinical_family": family,
             "matched_coverage": coverage,
             "independent_source_replay": True,
             "independent_fixed_state_replay": state_replayed,
             "independent_model_and_analysis_replay": analysis_replayed,
             "sources_code_and_checkpoint_reauthenticated": True, **FLAGS}
    validate_aggregate(value, frozen_pin)
    return value


def validate_aggregate(value, frozen_pin):
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "clinical_family", "matched_coverage",
        "independent_source_replay", "independent_fixed_state_replay",
        "independent_model_and_analysis_replay",
        "sources_code_and_checkpoint_reauthenticated", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["protocol_sha256"] == frozen_pin
        and value["independent_source_replay"] is True
        and type(value["independent_fixed_state_replay"]) is bool
        and type(value["independent_model_and_analysis_replay"]) is bool
        and value["sources_code_and_checkpoint_reauthenticated"] is True
        and all(type(value[key]) is type(expected) and value[key] == expected
                for key, expected in FLAGS.items()))
    analysis.validate_family(value["clinical_family"])
    coverage = value["matched_coverage"]
    require(type(coverage) is dict and set(coverage) == set(analysis.POPULATIONS))
    source_flags = {}
    matched_flags = {}
    for population, cohort in zip(analysis.POPULATIONS, ("obesity", "t2d")):
        item = coverage[population]
        require(type(item) is dict and set(item) == {
            "source_support", "matched_support", "source_admitted", "matched_admitted",
            "context_status", "context_reason"})
        source_flags[cohort] = item["source_support"]
        if item["matched_support"] is not None:
            matched_flags[cohort] = item["matched_support"]
        require(item["source_admitted"] is (item["source_support"]["status"] == "supported")
                and item["matched_admitted"] is
                    (item["matched_support"] is not None and
                     item["matched_support"]["status"] == "supported")
                and item["context_status"] in {"not_evaluated", "supported", "unsupported"}
                and (item["context_reason"] is None or
                     item["context_reason"] in CONTEXT_REASONS))
    source.validate_support(source_flags)
    if len(matched_flags) == len(analysis.POPULATIONS):
        source.validate_support(matched_flags)
    require(value["independent_fixed_state_replay"] is any(
        row["status"] == "supported" for row in source_flags.values())
        and (not value["independent_model_and_analysis_replay"]
             or value["independent_fixed_state_replay"]))
    require(value["status"] == "completed_exploratory_analysis")


def _failure(phase, error):
    require(OUT.is_dir() and not (OUT / "completed.json").exists()
            and not (OUT / "failure.json").exists())
    frames = []
    for item in traceback.extract_tb(error.__traceback__):
        path = Path(item.filename)
        if path.parent == ROOT and path.name in CODE:
            entry = {"file": path.name, "line": item.lineno}
            if entry not in frames:
                frames.append(entry)
    write_new(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_failure",
        "phase": phase if phase in PHASES else "authentication",
        "error": ERROR, "error_class": (type(error).__name__
                                            if type(error).__name__ in ERROR_CLASSES
                                            else "other"),
        "code_only_frames": frames[:8], "exception_text_emitted": False, **FLAGS})
    progress(phase if phase in PHASES else "authentication", "failed")


def _run_locked():
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    state = {"phase": "authentication"}
    try:
        progress("authentication")
        pre = preflight()
        original_context = source.source_context()
        state["phase"] = "protocol"
        frozen = protocol(pre, original_context)
        write_new(OUT / "protocol.json", frozen)
        frozen_pin = sha(OUT / "protocol.json")
        progress("protocol")
        state["phase"] = "first_projection"
        progress("first_projection")
        first = source.project(original_context, positional=False)
        first_support = source.support(first)
        require(first_support == pre["source_aggregate"]["date_linked_source_support"])
        state["phase"] = "independent_projection"
        progress("independent_projection")
        second = source.project(original_context, positional=True)
        second_support = source.support(second)
        require(source.private_equal(first, second) and first_support == second_support
                and second_support == pre["source_aggregate"]["date_linked_source_support"])
        require(source.validate_support(first_support) is None)
        source_has_supported_population = any(
            first_support[name]["status"] == "supported"
            for name in ("obesity", "t2d"))
        state_replayed = False
        analysis_replayed = False
        if source_has_supported_population:
            state["phase"] = "state_inference"
            progress("state_inference")
            bound_first = load_bound_sources()
            order_first, route_first = _state_pass(
                bound_first, pre["r7_binding"], first,
                {"manifest": pre["checkpoint_manifest"], "progress": lambda *_: None})
            require(order_first.order._source_binding == pre["r7_binding"])
            state["phase"] = "readout_fit"
            progress("readout_fit")
            first_results = _population_pass(first, route_first, bound_first,
                                             pre["r7_binding"])
            # The next source binding can carry large unpaired tensors. Retain
            # only the compact private route and readout artifacts for replay.
            del bound_first
            bound_second = load_bound_sources()
            order_second, route_second = _state_pass(
                bound_second, pre["r7_binding"], second,
                {"manifest": pre["checkpoint_manifest"], "progress": lambda *_: None})
            state["phase"] = "analysis_replay"
            progress("analysis_replay")
            second_results = _population_pass(second, route_second, bound_second,
                                              pre["r7_binding"])
            require(frame_order.private_equal(order_first, order_second)
                    and _same_dataclass(route_first, route_second)
                    and _private_pass_equal(first_results, second_results))
            reports = {name: item[4] for name, item in first_results.items()}
            replay_reports = {name: item[4] for name, item in second_results.items()}
            coverage = {name: item[5] for name, item in first_results.items()}
            replay_coverage = {name: item[5] for name, item in second_results.items()}
            state_replayed = True
            analysis_replayed = any(
                item[2] is not None and item[2].status == "supported"
                for item in first_results.values())
            del bound_second
        else:
            reports = {name: analysis._closed_report(name, "role_support")
                       for name in analysis.POPULATIONS}
            replay_reports = {name: analysis._closed_report(name, "role_support")
                              for name in analysis.POPULATIONS}
            coverage = {name: {"source_support": first_support[
                "obesity" if name == "recorded_obesity" else "t2d"],
                "matched_support": None,
                "source_admitted": False, "matched_admitted": False,
                "context_status": "not_evaluated",
                "context_reason": "source_support"}
                for name in analysis.POPULATIONS}
            replay_coverage = coverage
        require(coverage == replay_coverage)
        first_family = analysis.combine_family(
            reports["recorded_obesity"], reports["recorded_t2d"])
        replay_family = analysis.combine_family(
            replay_reports["recorded_obesity"], replay_reports["recorded_t2d"])
        require(first_family == replay_family)
        state["phase"] = "post_authentication"
        progress("post_authentication")
        _post_authentication(pre, original_context, frozen_pin)
        state["phase"] = "aggregate"
        progress("aggregate")
        value = _aggregate(frozen_pin, reports, state_replayed,
                           analysis_replayed, coverage)
        write_new(OUT / "aggregate.json", value)
        state["phase"] = "completed"
        progress("completed", "completed")
        write_new(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "authenticated_completed",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
        return {"status": "completed_pending_independent_receipt_audit", **FLAGS}
    except BaseException as error:
        try:
            _failure(state["phase"], error)
        except BaseException:
            pass
        return {"status": "closed_failure", "phase": state["phase"], **FLAGS}


def run():
    try:
        require(not OUT.exists() and not OUT.is_symlink())
        with quiet():
            with LOCK.open("a+b") as stream:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                with threadpool_limits(limits=2):
                    return _run_locked()
    except BaseException:
        return {"status": "closed_failure_without_output", **FLAGS}


def _validate_protocol_receipt(frozen, source_protocol, source_audit,
                               source_aggregate, r7_receipt, r7_binding,
                               checkpoint_manifest, parent_sha256, code_sha256):
    expected_keys = {
        "schema", "status", "plan_sha256", "source_contract_sha256",
        "source_contract", "source_audit", "source_support", "r7_receipt",
        "parent_sha256", "code_sha256", "r7_source_binding",
        "r7_checkpoint_manifest", "source_context_binding", "metadata_sha256",
        "populations", "roles", "context", "endpoint", "readouts",
        "independent_source_projections", "model_and_analysis_replay_planned",
        "shared_lock", "threads", *FLAGS}
    require(type(frozen) is dict and set(frozen) == expected_keys
            and frozen["schema"] == SCHEMA + "-protocol"
            and frozen["status"] == "frozen_before_state_inference_or_readout_fit"
            and frozen["plan_sha256"] == sha(ROOT / PLAN)
            and frozen["source_contract_sha256"] == sha(ROOT / SOURCE_CONTRACT)
            and frozen["source_contract"] == date_linked.CONTRACT
            and frozen["source_audit"] == source_audit
            and source_audit.get("status") ==
                "receipt_audit_passed_without_source_projection"
            and frozen["source_support"] == source_aggregate["date_linked_source_support"]
            and frozen["r7_receipt"] == r7_receipt
            and frozen["parent_sha256"] == parent_sha256
            and frozen["code_sha256"] == code_sha256
            and frozen["r7_source_binding"] == r7_binding
            and frozen["r7_checkpoint_manifest"] == checkpoint_manifest
            and frozen["source_context_binding"] == source_protocol["context_binding"]
            and frozen["metadata_sha256"] == source_protocol["context_binding"]
                ["release_metadata_sha256"]
            and frozen["populations"] == ["recorded_obesity", "recorded_t2d"]
            and frozen["roles"] == "original_discovery_0_1_2_scale_3_test_4"
            and frozen["context"] ==
                "typed_age_hba1c_spline_cgm_mean_spline_bmi_availability"
            and frozen["endpoint"] == "date_linked_CV_percentage_points"
            and frozen["readouts"] == {
                "alpha": analysis.ALPHA, "state_dimensions": routes.STATE_DIM,
                "discovery_folds": [0, 1, 2], "scale_fold": 3, "test_fold": 4,
                "bootstrap_draws": analysis.DRAW_COUNT,
                "minimum_valid_draws": analysis.MIN_VALID}
            and frozen["independent_source_projections"] is True
            and frozen["model_and_analysis_replay_planned"] is any(
                source_aggregate["date_linked_source_support"][name]["status"]
                == "supported" for name in ("obesity", "t2d"))
            and frozen["shared_lock"] is True and frozen["threads"] == 2
            and all(type(frozen[key]) is type(expected) and frozen[key] == expected
                    for key, expected in FLAGS.items()))
    source.validate_support(frozen["source_support"])
    require(set(code_sha256) == set(CODE)
            and all(_hex(value) for value in code_sha256.values())
            and set(parent_sha256) == set(PARENT_FILES)
            and all(_hex(value) for value in parent_sha256.values())
            and parent_sha256["source_protocol"] == source_audit["protocol_sha256"]
            and parent_sha256["source_aggregate"] == source_audit["aggregate_sha256"]
            and parent_sha256["r7_protocol"] == r7_receipt["protocol_sha256"]
            and parent_sha256["r7_aggregate"] == r7_receipt["aggregate_sha256"]
            and parent_sha256["r7_completed"] == r7_receipt["terminal_sha256"])
    return True


def audit_receipts():
    """Check only the immutable protocol, aggregate and completion records."""
    require(OUT.is_dir() and not OUT.is_symlink()
            and {p.name for p in OUT.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    frozen = read(OUT / "protocol.json")
    source_audit = source.audit_receipts()
    source_protocol = source.read(source.OUT / "protocol.json")
    source_aggregate = source.read(source.OUT / "aggregate.json")
    source.validate_aggregate(source_aggregate, source_audit["protocol_sha256"])
    require(frozen["source_audit"] == source_audit
            and frozen["source_support"] ==
                source_aggregate["date_linked_source_support"]
            and frozen["source_context_binding"] == source_protocol["context_binding"]
            and frozen["metadata_sha256"] == source_protocol["context_binding"]
                ["release_metadata_sha256"])
    r7_protocol, _r7_aggregate, components, r7_receipt = authenticate_r7("fit", 1)
    r7_binding = r7_protocol["source_binding"]
    expected_manifest = fixed_r7.checkpoint_manifest(components, "R", r7_binding)
    fixed_r7.validate_checkpoint_manifest(expected_manifest, "R", r7_binding)
    _validate_protocol_receipt(
        frozen, source_protocol, source_audit, source_aggregate, r7_receipt,
        r7_binding, expected_manifest, _hash_map(PARENT_FILES), code_hashes())
    fixed_r7.validate_checkpoint_manifest(frozen["r7_checkpoint_manifest"], "R",
                                           frozen["r7_source_binding"])
    checkpoint = r7.paths("fit", 1)[1] / "fold4_R.pt"
    require(checkpoint.is_file() and not checkpoint.is_symlink()
            and checkpoint.stat().st_nlink == 1
            and sha(checkpoint) == frozen["r7_checkpoint_manifest"]["folds"][4]["checkpoint_sha256"])
    frozen_pin = sha(OUT / "protocol.json")
    validate_aggregate(read(OUT / "aggregate.json"), frozen_pin)
    require(read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed",
        "status": "completed", **FLAGS}
        and read(OUT / "completed.json") == {
            "schema": SCHEMA + "-completed", "status": "authenticated_completed",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    return {"status": "receipt_audit_passed_without_source_or_effect_run",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args()
    if args.run_after_main_review:
        result = run()
    else:
        try:
            with quiet():
                result = audit_receipts()
        except BaseException:
            result = {"status": "closed_receipt_audit_failure", **FLAGS}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] in {
        "completed_pending_independent_receipt_audit",
        "receipt_audit_passed_without_source_or_effect_run"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
