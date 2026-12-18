"""Runner for the D62 effect modification analysis of the fixed D50 fatigue score.

This runner never calls the D50 analyze_question function, never refits an
E-cycle score and writes no participant-level data.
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
import traceback

import numpy as np

import run_bran_nhanes_fatigue_d50_attempt2 as d50
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_FATIGUE_CONTEXT_D62_ATTEMPT1"
AUDIT = ROOT / "BRAN_FATIGUE_CONTEXT_D62_ATTEMPT1_AUDIT"
DESIGN = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-05" / "D62_FATIGUE_CONTEXT_DESIGN.txt"
ERROR = "bran_fatigue_context_d62_runner_failed"
SCHEMA = "bran-fatigue-context-d62-result-v1"
PHASES = (
    "authentication", "source_projection", "source_qualification",
    "budget_preflight", "fixed_score_and_context", "post_authentication",
    "completed",
)
CODE = (
    "BRAN_CLINICAL_DISCOVERY_2026-10-05/D62_FATIGUE_CONTEXT_DESIGN.txt",
    "run_bran_fatigue_context_d62.py",
    "test_run_bran_fatigue_context_d62.py",
    "bran_fatigue_context_d62.py",
    "test_bran_fatigue_context_d62.py",
)
D50_PREPROCESSING_CODE = (
    "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_nhanes_fatigue_source_d50.py",
    "bran_nhanes_fatigue_state_d50.py",
    "bran_knhanes_input_kernel_v1.py",
    "bran_joint_lab_task_contract_v1.py",
    "bran_nhanes_joint_labs_v1.py",
    "bran_nhanes_fatigue_effect_d50.py",
)
MAX_D_DOMAIN = 25_000
MAX_E_DOMAIN = 25_000
MAX_E_ROSTER = 50_000
CONTEXT_SEED = 105062
FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "fatigue_scores_or_predictions_exported": False,
    "state_coordinates_exported": False,
    "bootstrap_draws_exported": False,
    "new_fatigue_endpoint_claimed": False,
    "phenotype_validation_claimed": False,
    "causal_effect_claimed": False,
    "clinical_admission": False,
}


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _is_sha(value):
    return type(value) is str and len(value) == 64 and all(
        char in "0123456789abcdef" for char in value)


def code_hashes():
    return {name: sha(ROOT / name) for name in CODE}


def d50_preprocessing_hashes():
    require(set(D50_PREPROCESSING_CODE).issubset(set(d50.CODE)))
    return {name: sha(ROOT / name) for name in D50_PREPROCESSING_CODE}


def runtime_versions():
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "sklearn": importlib.metadata.version("scikit-learn"),
        "torch": importlib.metadata.version("torch"),
    }


def _progress(state, phase):
    require(phase in PHASES)
    state["phase"] = phase
    write_json(OUT / "progress.next.json", {
        "phase": phase, "pid": os.getpid(),
        "patient_level_output_emitted": False,
    })
    os.replace(OUT / "progress.next.json", OUT / "progress.json")


def _d50_original():
    receipt = d50.authenticate_receipts()
    aggregate = d50._read_json(d50.OUT / "aggregate.json")
    d50._validate_result(aggregate)
    require(receipt["status"] == "authenticated_completed"
            and receipt["aggregate_sha256"] == sha(d50.OUT / "aggregate.json")
            and aggregate["status"] == "completed"
            and aggregate["source_qualification"]["status"] ==
                "supported_source_only"
            and aggregate["effect"]["status"] == "supported")
    pins = {name: sha(d50.OUT / name) for name in (
        "protocol.json", "progress.json", "aggregate.json", "completed.json")}
    return receipt, aggregate, pins


def _within_compute_budget(source):
    require(type(source.cycle) is np.ndarray
            and source.cycle.ndim == 1
            and source.cycle.dtype.kind in "iu"
            and np.isin(source.cycle, (0, 1)).all()
            and type(source.domain) is np.ndarray
            and source.domain.dtype == np.dtype(bool)
            and source.domain.shape == source.cycle.shape
            and type(source.roster_keys) is tuple)
    d = int(np.count_nonzero(source.domain & (source.cycle == 0)))
    e = int(np.count_nonzero(source.domain & (source.cycle == 1)))
    return (d <= MAX_D_DOMAIN and e <= MAX_E_DOMAIN
            and len(source.roster_keys) <= MAX_E_ROSTER)


def _prepared_pass(source, r7, fold, checkpoint_path):
    """Rebuild only the fixed D50 score fitted on cycle D and the E nuisance rows."""
    import bran_nhanes_fatigue_effect_d50 as effect
    import bran_nhanes_fatigue_state_d50 as state_api

    model, transform = r7.load_checkpoint(
        checkpoint_path, fold["checkpoint_sha256"], fold["binding"])
    state = state_api.infer(d50._arrays(source), model, transform,
                            fold["binding"]["transform_sha256"])
    frame, raw_values, raw_observed, fraction = d50._effect_inputs(source, state)
    prepared = effect.prepare_question(
        frame, source.companion, source.hemoglobin, source.bmi,
        source.age_bound, source.age_censored, source.sex, fraction,
        source.weights, source.cycle, source.domain, raw_values,
        raw_observed, source.discovery_target)
    require(type(prepared) is effect.PrivatePreparedQuestion)
    n_effect = len(prepared.effect_index) if prepared.effect_index is not None else -1
    require(prepared.status == "supported" and prepared.reason is None
            and prepared.original_size == len(source.cycle)
            and type(prepared.effect_index) is np.ndarray
            and prepared.effect_index.dtype.kind in "iu"
            and prepared.effect_index.shape == (n_effect,)
            and np.array_equal(prepared.effect_index,
                               np.flatnonzero(source.domain & (source.cycle == 1)))
            and type(prepared.effect_weights) is np.ndarray
            and prepared.effect_weights.dtype == np.dtype(np.float64)
            and prepared.effect_weights.shape == (n_effect,)
            and np.isfinite(prepared.effect_weights).all()
            and (prepared.effect_weights > 0).all()
            and np.array_equal(source.weights[prepared.effect_index],
                               prepared.effect_weights)
            and type(prepared.effect_score) is np.ndarray
            and prepared.effect_score.dtype == np.dtype(np.float64)
            and prepared.effect_score.shape == (n_effect,)
            and np.isfinite(prepared.effect_score).all()
            and type(prepared.effect_nuisance) is np.ndarray
            and prepared.effect_nuisance.dtype == np.dtype(np.float64)
            and prepared.effect_nuisance.ndim == 2
            and prepared.effect_nuisance.shape[0] == n_effect
            and prepared.effect_nuisance.shape[1] >= 1
            and np.isfinite(prepared.effect_nuisance).all()
            and type(prepared.effect_predictions) is np.ndarray
            and prepared.effect_predictions.dtype == np.dtype(np.float64)
            and prepared.effect_predictions.shape == (n_effect, 3)
            and np.isfinite(prepared.effect_predictions).all()
            and type(prepared.support_floor20) is tuple
            and len(prepared.support_floor20) == 2
            and all(type(count) is int and count >= 200 and count % 20 == 0
                    for count in prepared.support_floor20)
            and type(prepared.score_scale) is float
            and math.isfinite(prepared.score_scale)
            and prepared.score_scale > 0)
    outside = np.ones(len(source.cycle), dtype=bool)
    outside[prepared.effect_index] = False
    require(type(source.cycle_e_target) is np.ndarray
            and source.cycle_e_target.dtype == np.dtype(np.float64)
            and source.cycle_e_target.shape == source.cycle.shape
            and np.isnan(source.cycle_e_target[outside]).all()
            and np.isfinite(source.cycle_e_target[prepared.effect_index]).all()
            and np.isin(source.cycle_e_target[prepared.effect_index],
                            (0., 1., 2., 3.)).all())
    return state, prepared


def _context_pass(source, prepared, context_api):
    """Use exactly the original E effect rows and fixed recorded context."""
    from bran_nhanes_joint_labs_v1 import FIELDS

    require(context_api.SEED == CONTEXT_SEED
            and context_api.DRAW_COUNT == 1000
            and context_api.MIN_VALID == 900
            and context_api.MIN_ROLE_SUPPORT == 200)
    index = prepared.effect_index
    hemoglobin_column = FIELDS.index("hemoglobin")
    require(source.field_names == tuple(FIELDS)
            and type(source.values) is np.ndarray
            and source.values.dtype == np.dtype(np.float64)
            and source.values.shape == (len(source.cycle), len(FIELDS))
            and type(source.observed) is np.ndarray
            and source.observed.dtype == np.dtype(bool)
            and source.observed.shape == source.values.shape
            and source.observed[index, hemoglobin_column].all()
            and np.array_equal(
                source.values[index, hemoglobin_column],
                source.hemoglobin[index])
            and type(source.companion) is np.ndarray
            and source.companion.dtype == np.dtype(np.float64)
            and source.companion.shape == source.cycle.shape
            and np.isfinite(source.companion[index]).all()
            and np.isin(source.companion[index], np.arange(25)).all())
    subgroup = np.asarray(
        (source.hemoglobin[index] >= 13.0)
        & (source.companion[index] <= 4.0), dtype=bool)
    report = context_api.analyze_context(
        prepared.effect_score, source.cycle_e_target[index],
        prepared.effect_nuisance, subgroup, prepared.effect_weights,
        source.design_index[index], source.roster_weights,
        source.roster_stratum, source.roster_psu)
    context_api.validate_report(report)
    return report


def _closed_result(source_support, context_report, status=None):
    if status is None:
        status = ("completed" if context_report is not None else
                  "unsupported_source_support")
    return {
        "schema": SCHEMA, "status": status,
        "source_qualification": source_support,
        "context_effect": context_report,
        **FLAGS,
    }


def _validate_result(report):
    import bran_nhanes_fatigue_source_d50_v2 as source_api
    import bran_fatigue_context_d62 as context_api

    require(type(report) is dict and set(report) == {
        "schema", "status", "source_qualification", "context_effect", *FLAGS}
        and report["schema"] == SCHEMA
        and report["status"] in (
            "completed", "unsupported_source_support", "budget_exceeded")
        and all(type(report[flag]) is bool and report[flag] is False
                for flag in FLAGS))
    source_api.validate_aggregate(report["source_qualification"])
    if report["status"] == "completed":
        require(report["source_qualification"]["status"] ==
                    "supported_source_only"
                and type(report["context_effect"]) is dict)
        context_api.validate_aggregate(report["context_effect"])
    elif report["status"] == "unsupported_source_support":
        require(report["source_qualification"]["status"] !=
                    "supported_source_only"
                and report["context_effect"] is None)
    else:
        require(report["source_qualification"]["status"] ==
                    "supported_source_only"
                and report["context_effect"] is None)


def _protocol(d50_receipt, d50_pins, source_binding, fold):
    return {
        "schema": "bran-fatigue-context-d62-protocol-v1",
        "status": "frozen_before_projection",
        "parameters": {
            "source_projection_passes": 2,
            "fixed_score_replays": 2,
            "context_effect_replays": 2,
            "threads": 2,
            "hemoglobin_threshold_g_dL": 13.0,
            "companion_threshold_other_eight_DPQ": 4,
            "maximum_D_domain": MAX_D_DOMAIN,
            "maximum_E_domain": MAX_E_DOMAIN,
            "maximum_E_roster": MAX_E_ROSTER,
            "bootstrap_seed": CONTEXT_SEED,
            "bootstrap_draws": 1000,
            "bootstrap_min_joint_valid": 900,
            "uncertainty_scope": "conditional_on_frozen_D50_score_excludes_encoder_readout_and_discovery_fit_uncertainty",
            "interval_type": "simultaneous_max_standardized_deviation_not_fully_studentized_bootstrap_t",
            "patient_level_output_emitted": False,
        },
        "design_sha256": sha(DESIGN),
        "d50_receipt": d50_receipt,
        "d50_receipt_file_sha256": d50_pins,
        "source_binding": source_binding,
        "r7_fold4_checkpoint_sha256": fold["checkpoint_sha256"],
        "d50_preprocessing_code_sha256": d50_preprocessing_hashes(),
        "code_sha256": code_hashes(),
        "runtime_versions": runtime_versions(),
        "patient_level_output_emitted": False,
    }


def _validate_protocol(value):
    require(type(value) is dict and set(value) == {
        "schema", "status", "parameters", "design_sha256", "d50_receipt",
        "d50_receipt_file_sha256", "source_binding",
        "r7_fold4_checkpoint_sha256", "d50_preprocessing_code_sha256",
        "code_sha256", "runtime_versions", "patient_level_output_emitted"}
        and value["schema"] == "bran-fatigue-context-d62-protocol-v1"
        and value["status"] == "frozen_before_projection"
        and value["parameters"] == {
            "source_projection_passes": 2,
            "fixed_score_replays": 2,
            "context_effect_replays": 2,
            "threads": 2,
            "hemoglobin_threshold_g_dL": 13.0,
            "companion_threshold_other_eight_DPQ": 4,
            "maximum_D_domain": MAX_D_DOMAIN,
            "maximum_E_domain": MAX_E_DOMAIN,
            "maximum_E_roster": MAX_E_ROSTER,
            "bootstrap_seed": CONTEXT_SEED,
            "bootstrap_draws": 1000,
            "bootstrap_min_joint_valid": 900,
            "uncertainty_scope": "conditional_on_frozen_D50_score_excludes_encoder_readout_and_discovery_fit_uncertainty",
            "interval_type": "simultaneous_max_standardized_deviation_not_fully_studentized_bootstrap_t",
            "patient_level_output_emitted": False,
        }
        and value["patient_level_output_emitted"] is False
        and _is_sha(value["design_sha256"])
        and value["design_sha256"] == sha(DESIGN)
        and value["code_sha256"] == code_hashes()
        and value["d50_preprocessing_code_sha256"] ==
            d50_preprocessing_hashes()
        and value["runtime_versions"] == runtime_versions()
        and _is_sha(value["r7_fold4_checkpoint_sha256"])
        and type(value["d50_receipt_file_sha256"]) is dict
        and set(value["d50_receipt_file_sha256"]) == {
            "protocol.json", "progress.json", "aggregate.json", "completed.json"}
        and all(_is_sha(pin) for pin in
                value["d50_receipt_file_sha256"].values())
        and type(value["d50_receipt"]) is dict
        and value["d50_receipt"].get("status") == "authenticated_completed"
        and value["d50_receipt"]["protocol_sha256"] ==
            value["d50_receipt_file_sha256"]["protocol.json"]
        and value["d50_receipt"]["aggregate_sha256"] ==
            value["d50_receipt_file_sha256"]["aggregate.json"]
        and value["d50_receipt"].get("r7_checkpoint_sha256") ==
            value["r7_fold4_checkpoint_sha256"]
        and type(value["source_binding"]) is dict
        and value["source_binding"].get("source_sha256") ==
            value["d50_receipt"].get("source_sha256"))


def authenticate_receipts():
    require(OUT.is_dir() and not OUT.is_symlink()
            and {item.name for item in OUT.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json",
                "completed.json"})
    require(all(item.is_file() and not item.is_symlink()
                and item.stat().st_nlink == 1 for item in OUT.iterdir()))
    protocol = d50._read_json(OUT / "protocol.json")
    _validate_protocol(protocol)
    d50_receipt, _, pins = _d50_original()
    _, _, source_binding, _ = d50._source_metadata()
    require(d50_receipt == protocol["d50_receipt"]
            and pins == protocol["d50_receipt_file_sha256"]
            and source_binding == protocol["source_binding"])
    aggregate = d50._read_json(OUT / "aggregate.json")
    _validate_result(aggregate)
    progress = d50._read_json(OUT / "progress.json", 20_000)
    require(progress == {"phase": "completed", "pid": progress.get("pid"),
                         "patient_level_output_emitted": False}
            and type(progress["pid"]) is int and progress["pid"] > 0)
    completed = d50._read_json(OUT / "completed.json", 20_000)
    require(type(completed) is dict and set(completed) == {
        "status", "protocol_sha256", "aggregate_sha256",
        "patient_level_output_emitted"}
        and completed["status"] == "authenticated_completed"
        and completed["protocol_sha256"] == sha(OUT / "protocol.json")
        and completed["aggregate_sha256"] == sha(OUT / "aggregate.json")
        and completed["patient_level_output_emitted"] is False)
    return {"status": "authenticated_completed",
            "protocol_sha256": completed["protocol_sha256"],
            "aggregate_sha256": completed["aggregate_sha256"],
            "d50_aggregate_sha256": d50_receipt["aggregate_sha256"],
            "patient_level_output_emitted": False}


def audit_and_record():
    receipt = authenticate_receipts()
    if AUDIT.exists() or AUDIT.is_symlink():
        require(AUDIT.is_dir() and not AUDIT.is_symlink()
                and {item.name for item in AUDIT.iterdir()} == {"audit.json"})
        require(d50._read_json(AUDIT / "audit.json", 20_000) == receipt)
    else:
        AUDIT.mkdir(mode=0o700)
        write_json(AUDIT / "audit.json", receipt)
    return receipt


def run(state):
    import bran_nhanes_fatigue_effect_d50 as effect
    import bran_nhanes_fatigue_source_d50_v2 as source_api
    import bran_nhanes_fatigue_state_d50 as state_api
    import bran_fatigue_context_d62 as context_api

    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    state["out_created"] = True
    _progress(state, "authentication")
    d50_receipt, d50_aggregate, d50_pins = _d50_original()
    _, metadata, source_binding, _ = d50._source_metadata()
    _, r7, _, _, fold, checkpoint_path = d50._r7_binding()
    require(source_binding["source_sha256"] == d50_receipt["source_sha256"]
            and fold["checkpoint_sha256"] == d50_receipt["r7_checkpoint_sha256"])
    protocol = _protocol(d50_receipt, d50_pins, source_binding, fold)
    _validate_protocol(protocol)
    write_json(OUT / "protocol.json", protocol)
    protocol_pin = sha(OUT / "protocol.json")

    _progress(state, "source_projection")
    first = source_api.project(metadata, positional=False)
    second = source_api.project(metadata, positional=True)
    require(source_api.private_equal(first, second))
    support_a = source_api.aggregate_support(first)
    support_b = source_api.aggregate_support(second)
    source_api.validate_aggregate(support_a)
    require(support_a == support_b
            and support_a == d50_aggregate["source_qualification"])
    _progress(state, "source_qualification")
    if support_a["status"] != "supported_source_only":
        result = _closed_result(support_a, None)
    else:
        _progress(state, "budget_preflight")
        within_a = _within_compute_budget(first)
        within_b = _within_compute_budget(second)
        require(within_a == within_b)
        if not within_a:
            result = _closed_result(support_a, None, "budget_exceeded")
        else:
            _progress(state, "fixed_score_and_context")
            state_a, prepared_a = _prepared_pass(first, r7, fold, checkpoint_path)
            state_b, prepared_b = _prepared_pass(second, r7, fold, checkpoint_path)
            require(state_api.private_equal(state_a, state_b)
                    and effect.private_equal(prepared_a, prepared_b)
                    and prepared_a.support_floor20 == tuple(
                        d50_aggregate["effect"]["support_floor20"])
                    and prepared_a.score_scale ==
                        d50_aggregate["effect"]["score_scale_target_points"])
            report_a = _context_pass(first, prepared_a, context_api)
            report_b = _context_pass(second, prepared_b, context_api)
            require(report_a == report_b)
            result = _closed_result(support_a, report_a)
    _validate_result(result)

    _progress(state, "post_authentication")
    require(code_hashes() == protocol["code_sha256"]
            and sha(OUT / "protocol.json") == protocol_pin)
    post_receipt, post_aggregate, post_pins = _d50_original()
    require(post_receipt == d50_receipt and post_pins == d50_pins
            and post_aggregate == d50_aggregate)
    post_source, post_metadata, post_binding, _ = d50._source_metadata()
    require(post_binding == source_binding
            and post_source.metadata_binding(post_metadata) == source_binding)
    post_r7 = d50._r7_binding()
    require(post_r7[4] == fold and post_r7[5] == checkpoint_path)
    write_json(OUT / "aggregate.json", result)
    _progress(state, "completed")
    write_json(OUT / "completed.json", {
        "status": "authenticated_completed",
        "protocol_sha256": protocol_pin,
        "aggregate_sha256": sha(OUT / "aggregate.json"),
        "patient_level_output_emitted": False,
    })


def main(argv=None):
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run-after-main-review", action="store_true")
    action.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    if args.audit_receipts:
        try:
            with quiet():
                with LOCK.open("a+b") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    receipt = audit_and_record()
            print(json.dumps(receipt, sort_keys=True))
            return 0
        except Exception:
            print(json.dumps({"status": "not_authenticated",
                              "patient_level_output_emitted": False},
                             sort_keys=True))
            return 1

    state = {"phase": "authentication", "out_created": False,
             "job_started": False, "lock_busy": False}
    ok = False
    try:
        with quiet():
            with LOCK.open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    state["lock_busy"] = True
                    raise
                state["job_started"] = True
                import torch
                torch.set_num_threads(2)
                try:
                    from threadpoolctl import threadpool_limits
                    threadpool_limits(limits=2)
                except ImportError:
                    pass
                run(state)
                ok = True
    except Exception as exc:
        if (state["job_started"] and state["out_created"] and OUT.is_dir()
                and not (OUT / "completed.json").exists()):
            try:
                allowed = {(ROOT / name).resolve(): name for name in CODE}
                allowed.update({(ROOT / name).resolve(): name for name in d50.CODE})
                frames = [
                    {"file": allowed[Path(frame.filename).resolve()],
                     "line": frame.lineno, "function": frame.name}
                    for frame in traceback.extract_tb(exc.__traceback__)
                    if Path(frame.filename).resolve() in allowed
                ][-12:]
                safe_class = (type(exc).__name__ if type(exc).__name__ in {
                    "ValueError", "TypeError", "OSError", "RuntimeError",
                    "AssertionError", "ImportError", "MemoryError"}
                              else "Exception")
                write_json(OUT / "failure.json", {
                    "status": "technical_failure",
                    "phase": state["phase"] if state["phase"] in PHASES else
                        "authentication",
                    "code": "D62_RUNNER_FAILED",
                    "exception_class": safe_class,
                    "code_frames": frames,
                    "patient_level_output_emitted": False,
                })
            except Exception:
                pass
    status = ("completed" if ok else "lock_busy" if state["lock_busy"]
              else "not_started" if not state["job_started"] else
              "not_completed")
    print(json.dumps({"status": status,
                      "phase": state["phase"] if state["job_started"] else None,
                      "patient_level_output_emitted": False}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
