"""Runner for the D60 evaluation of the original D50 fatigue score in NHANES cycle F.

The fit on cycle D is replayed, the fixed fit is applied to F without any F
target, and only aggregates are saved.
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
OUT = ROOT / "BRAN_FATIGUE_REPLICATION_D60_ATTEMPT1"
AUDIT = ROOT / "BRAN_FATIGUE_REPLICATION_D60_ATTEMPT1_AUDIT"
SOURCE_DIR = ROOT / "private_artifacts" / "nhanes_f_d60_source_attempt2"
ACQUISITION = SOURCE_DIR / "acquisition_receipt.json"
DESIGN = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-05" / "D60_FATIGUE_REPLICATION_DESIGN.txt"
PUBLIC_CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-05" / "D60_NHANES_F_PUBLIC_CONTRACT.txt"
EXPOSURE_AUDIT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-05" / "D60_ENCODER_EXPOSURE_RECEIPT_AUDIT.txt"
ERROR = "bran_fatigue_replication_d60_runner_failed"
SCHEMA = "bran-fatigue-replication-d60-result-v1"
PHASES = (
    "authentication", "source_projection", "source_qualification",
    "budget_preflight", "frozen_score_and_F_effects",
    "post_authentication", "completed",
)
CODE = (
    "BRAN_CLINICAL_DISCOVERY_2026-10-05/D60_FATIGUE_REPLICATION_DESIGN.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-05/D60_NHANES_F_PUBLIC_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-05/D60_ENCODER_EXPOSURE_RECEIPT_AUDIT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-05/D62_FATIGUE_CONTEXT_DESIGN.txt",
    "run_bran_fatigue_replication_d60.py",
    "test_run_bran_fatigue_replication_d60.py",
    "bran_nhanes_fatigue_source_d60.py",
    "test_bran_nhanes_fatigue_source_d60.py",
    "bran_fatigue_transport_d60.py",
    "test_bran_fatigue_transport_d60.py",
    "bran_fatigue_replication_d60.py",
    "test_bran_fatigue_replication_d60.py",
    "bran_fatigue_context_d62.py",
    "test_bran_fatigue_context_d62.py",
    "bran_nhanes_header_extension_v1.py",
    "acquire_bran_nhanes_f_d60.py",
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
MAX_F_DOMAIN = 25_000
MAX_F_ROSTER = 50_000
REPLAY_RTOL = 1e-10
REPLAY_ATOL = 1e-12
FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "fatigue_scores_or_predictions_exported": False,
    "state_coordinates_exported": False,
    "bootstrap_draws_exported": False,
    "F_score_refit_or_recalibrated": False,
    "new_fatigue_endpoint_claimed": False,
    "encoder_unseen_validation_claimed": False,
    "causal_effect_claimed": False,
    "clinical_utility_claimed": False,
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
        "pandas": importlib.metadata.version("pandas"),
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


def _f_metadata():
    """Check the downloaded files and their headers without reading rows."""
    import acquire_bran_nhanes_f_d60 as acquisition_api
    import bran_nhanes_fatigue_source_d60 as source_api

    require(SOURCE_DIR.is_dir() and not SOURCE_DIR.is_symlink()
            and {item.name for item in SOURCE_DIR.iterdir()} ==
                set(acquisition_api.NAMES) | {"acquisition_receipt.json"})
    receipt = d50._read_json(ACQUISITION, 20_000)
    require(set(receipt) == {"schema", "cycle", "files",
                             "patient_content_emitted",
                             "clinical_analysis_performed"}
            and receipt["schema"] == "bran-d60-public-source-acquisition-v1"
            and receipt["cycle"] == "F_2009_2010"
            and receipt["patient_content_emitted"] is False
            and receipt["clinical_analysis_performed"] is False
            and type(receipt["files"]) is dict
            and set(receipt["files"]) == set(acquisition_api.NAMES)
            and acquisition_api.BASE ==
                "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles/"
            and acquisition_api.MAX_BYTES == 50_000_000)
    paths = {}
    for kind in source_api.KINDS:
        name = kind.upper() + "_F.XPT"
        key = kind + "_f"
        entry = receipt["files"][name]
        path = SOURCE_DIR / name
        require(type(entry) is dict and set(entry) == {"url", "bytes", "sha256"}
                and entry["url"] == acquisition_api.BASE + name
                and type(entry["bytes"]) is int
                and 640 <= entry["bytes"] <= acquisition_api.MAX_BYTES
                and _is_sha(entry["sha256"])
                and path.is_file() and not path.is_symlink()
                and path.stat().st_nlink == 1
                and path.stat().st_size == entry["bytes"]
                and sha(path) == entry["sha256"])
        paths[key] = path
    metadata = source_api.source_metadata(paths)
    binding = source_api.metadata_binding(metadata)
    require(binding["source_sha256"] == {
        kind + "_f": receipt["files"][kind.upper() + "_F.XPT"]["sha256"]
        for kind in source_api.KINDS})
    return source_api, metadata, binding, sha(ACQUISITION)


def _within_compute_budget(original, future):
    require(type(original.cycle) is np.ndarray
            and original.cycle.ndim == 1
            and original.cycle.dtype.kind in "iu"
            and np.isin(original.cycle, (0, 1)).all()
            and type(original.domain) is np.ndarray
            and original.domain.dtype == np.dtype(bool)
            and original.domain.shape == original.cycle.shape
            and type(future.domain) is np.ndarray
            and future.domain.dtype == np.dtype(bool)
            and future.domain.ndim == 1
            and type(future.roster_keys) is tuple)
    d = int(np.count_nonzero(original.domain & (original.cycle == 0)))
    e = int(np.count_nonzero(original.domain & (original.cycle == 1)))
    f = int(np.count_nonzero(future.domain))
    return (d <= MAX_D_DOMAIN and e <= MAX_E_DOMAIN
            and f <= MAX_F_DOMAIN and len(future.roster_keys) <= MAX_F_ROSTER)


def _close_to_original(original, portable):
    require(type(original) is np.ndarray and type(portable) is np.ndarray
            and original.shape == portable.shape
            and original.dtype == portable.dtype == np.dtype(np.float64)
            and np.isfinite(original).all() and np.isfinite(portable).all()
            and np.allclose(original, portable,
                            rtol=REPLAY_RTOL, atol=REPLAY_ATOL))


def _private_pass(original, future, r7, fold, checkpoint_path):
    """Replay D50 on E, apply the fixed D-only fit to F, then test F."""
    import bran_fatigue_transport_d60 as transport
    import bran_fatigue_replication_d60 as replication
    import bran_nhanes_fatigue_effect_d50 as original_effect
    import bran_nhanes_fatigue_state_d50 as state_api
    from bran_nhanes_joint_labs_v1 import FIELDS

    require(replication.SEED == 105060 and replication.DRAW_COUNT == 1000
            and replication.MIN_VALID == 900 and replication.MIN_SUPPORT == 200
            and transport.ALPHA == 100.0
            and original.field_names == future.field_names == tuple(FIELDS)
            and future.cycle_label == "F" and future.source_release_code == 6)
    model, transform = r7.load_checkpoint(
        checkpoint_path, fold["checkpoint_sha256"], fold["binding"])
    state_de = state_api.infer(d50._arrays(original), model, transform,
                                fold["binding"]["transform_sha256"])
    state_f = state_api.infer(d50._arrays(future), model, transform,
                               fold["binding"]["transform_sha256"])
    frame_de, raw_de, observed_de, fraction_de = d50._effect_inputs(
        original, state_de)
    frame_f, raw_f, observed_f, fraction_f = d50._effect_inputs(
        future, state_f)
    require(raw_de.shape[1] == raw_f.shape[1] == 43
            and np.array_equal(fraction_de,
                               observed_de.mean(axis=1, dtype=np.float64))
            and np.array_equal(fraction_f,
                               observed_f.mean(axis=1, dtype=np.float64)))
    prepared = original_effect.prepare_question(
        frame_de, original.companion, original.hemoglobin, original.bmi,
        original.age_bound, original.age_censored, original.sex, fraction_de,
        original.weights, original.cycle, original.domain, raw_de,
        observed_de, original.discovery_target)
    require(type(prepared) is original_effect.PrivatePreparedQuestion
            and prepared.status == "supported" and prepared.reason is None)
    discovery = original.domain & (original.cycle == 0)
    selected = np.flatnonzero(original.domain)
    effect_local = np.flatnonzero(original.cycle[selected] == 1)
    require(np.array_equal(selected[effect_local], prepared.effect_index)
            and type(prepared.effect_score) is np.ndarray
            and type(prepared.effect_nuisance) is np.ndarray)
    fit = transport.fit_original_D_recipe(
        original.companion[discovery], original.hemoglobin[discovery],
        original.bmi[discovery], original.age_bound[discovery],
        original.age_censored[discovery], original.sex[discovery],
        fraction_de[discovery], original.weights[discovery],
        state_de.state192[discovery], original.discovery_target[discovery])
    transport.validate_fit(fit)
    projected_de = transport.apply_frozen(
        fit, original.companion[selected], original.hemoglobin[selected],
        original.bmi[selected], original.age_bound[selected],
        original.age_censored[selected], original.sex[selected],
        fraction_de[selected], state_de.state192[selected])
    transport.validate_projection(projected_de, len(selected))
    require(math.isclose(fit.score_scale, prepared.score_scale,
                         rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL))
    _close_to_original(prepared.effect_predictions[:, 0],
                       projected_de.context_prediction[effect_local])
    _close_to_original(prepared.effect_predictions[:, 1],
                       projected_de.augmented_prediction[effect_local])
    _close_to_original(prepared.effect_score,
                       projected_de.score[effect_local])
    _close_to_original(prepared.effect_nuisance,
                       projected_de.nuisance[effect_local])

    f_index = np.flatnonzero(future.domain)
    require(len(f_index) >= 200 and type(future.target) is np.ndarray
            and type(frame_f.available) is np.ndarray
            and frame_f.available.dtype == np.dtype(bool)
            and frame_f.available.shape == future.domain.shape
            and frame_f.available[future.domain].all()
            and type(frame_f.state192) is np.ndarray
            and frame_f.state192.shape == (len(future.domain), 192)
            and np.isfinite(frame_f.state192[future.domain]).all()
            and future.target.dtype == np.dtype(np.float64)
            and future.target.shape == future.domain.shape
            and np.isnan(future.target[~future.domain]).all()
            and np.isfinite(future.target[f_index]).all()
            and np.isin(future.target[f_index], (0., 1., 2., 3.)).all()
            and np.array_equal(future.roster_weights[future.design_index[f_index]],
                               future.weights[f_index]))
    projected_f = transport.apply_frozen(
        fit, future.companion[f_index], future.hemoglobin[f_index],
        future.bmi[f_index], future.age_bound[f_index],
        future.age_censored[f_index], future.sex[f_index],
        fraction_f[f_index], state_f.state192[f_index])
    transport.validate_projection(projected_f, len(f_index))
    score = projected_f.score
    nuisance = projected_f.nuisance
    target = future.target[f_index]
    weights = future.weights[f_index]
    design_index = future.design_index[f_index]
    primary = replication.analyze_frozen_score(
        score, target, nuisance, weights, design_index,
        future.roster_weights, future.roster_stratum, future.roster_psu)
    replication.validate_aggregate(primary)
    subgroup = np.asarray(
        (future.hemoglobin[f_index] >= 13.0)
        & (future.companion[f_index] <= 4.0), dtype=bool)
    secondary = replication.analyze_d62_context_f(
        score, target, nuisance, subgroup, weights, design_index,
        future.roster_weights, future.roster_stratum, future.roster_psu)
    replication.validate_d62_context_f(secondary)
    return state_de, state_f, prepared, fit, projected_de, projected_f, primary, secondary


def _closed_result(d50_support, f_support, primary, secondary, status=None):
    if status is None:
        status = "completed" if primary is not None and secondary is not None else "unsupported_source_support"
    return {
        "schema": SCHEMA, "status": status,
        "d50_source_qualification": d50_support,
        "f_source_qualification": f_support,
        "primary_f_effect": primary,
        "fixed_context_f_effect": secondary,
        **FLAGS,
    }


def _validate_result(report):
    import bran_nhanes_fatigue_source_d50_v2 as original_api
    import bran_nhanes_fatigue_source_d60 as future_api
    import bran_fatigue_replication_d60 as replication

    require(type(report) is dict and set(report) == {
        "schema", "status", "d50_source_qualification",
        "f_source_qualification", "primary_f_effect", "fixed_context_f_effect",
        *FLAGS}
        and report["schema"] == SCHEMA
        and report["status"] in (
            "completed", "unsupported_source_support", "budget_exceeded")
        and all(type(report[flag]) is bool and report[flag] is False
                for flag in FLAGS))
    original_api.validate_aggregate(report["d50_source_qualification"])
    future_api.validate_aggregate(report["f_source_qualification"])
    if report["status"] == "completed":
        require(report["d50_source_qualification"]["status"] ==
                    "supported_source_only"
                and report["f_source_qualification"]["status"] ==
                    "supported_source_only"
                and type(report["primary_f_effect"]) is dict
                and type(report["fixed_context_f_effect"]) is dict)
        replication.validate_aggregate(report["primary_f_effect"])
        replication.validate_d62_context_f(report["fixed_context_f_effect"])
    else:
        require(report["primary_f_effect"] is None
                and report["fixed_context_f_effect"] is None)
        if report["status"] == "unsupported_source_support":
            require(report["f_source_qualification"]["status"] !=
                    "supported_source_only")
        else:
            require(report["f_source_qualification"]["status"] ==
                    "supported_source_only")


def _protocol(d50_receipt, d50_pins, original_binding, future_binding,
              acquisition_pin, fold):
    return {
        "schema": "bran-fatigue-replication-d60-protocol-v1",
        "status": "frozen_before_projection",
        "parameters": {
            "source_projection_passes_per_source": 2,
            "fixed_score_replays": 2,
            "F_effect_replays": 2,
            "threads": 2,
            "maximum_D_domain": MAX_D_DOMAIN,
            "maximum_E_domain": MAX_E_DOMAIN,
            "maximum_F_domain": MAX_F_DOMAIN,
            "maximum_F_roster": MAX_F_ROSTER,
            "replay_rtol": REPLAY_RTOL,
            "replay_atol": REPLAY_ATOL,
            "primary_bootstrap_seed": 105060,
            "context_bootstrap_seed": 105062,
            "bootstrap_draws_each": 1000,
            "bootstrap_min_valid_each": 900,
            "age_input": "source_age_bound_and_topcode_censoring",
            "readout_observed_fraction": "observed_of_43_admitted_canonical_slots",
            "clinical_images_used": False,
            "patient_level_output_emitted": False,
        },
        "design_sha256": sha(DESIGN),
        "public_contract_sha256": sha(PUBLIC_CONTRACT),
        "exposure_audit_sha256": sha(EXPOSURE_AUDIT),
        "acquisition_receipt_sha256": acquisition_pin,
        "d50_receipt": d50_receipt,
        "d50_receipt_file_sha256": d50_pins,
        "original_source_binding": original_binding,
        "future_source_binding": future_binding,
        "r7_fold4_checkpoint_sha256": fold["checkpoint_sha256"],
        "d50_preprocessing_code_sha256": d50_preprocessing_hashes(),
        "code_sha256": code_hashes(),
        "runtime_versions": runtime_versions(),
        "patient_level_output_emitted": False,
    }


def _validate_protocol(value):
    require(type(value) is dict and set(value) == {
        "schema", "status", "parameters", "design_sha256",
        "public_contract_sha256", "exposure_audit_sha256",
        "acquisition_receipt_sha256", "d50_receipt",
        "d50_receipt_file_sha256", "original_source_binding",
        "future_source_binding", "r7_fold4_checkpoint_sha256",
        "d50_preprocessing_code_sha256", "code_sha256", "runtime_versions",
        "patient_level_output_emitted"}
        and value["schema"] == "bran-fatigue-replication-d60-protocol-v1"
        and value["status"] == "frozen_before_projection"
        and value["parameters"] == _protocol_parameters()
        and value["patient_level_output_emitted"] is False
        and value["design_sha256"] == sha(DESIGN)
        and value["public_contract_sha256"] == sha(PUBLIC_CONTRACT)
        and value["exposure_audit_sha256"] == sha(EXPOSURE_AUDIT)
        and _is_sha(value["acquisition_receipt_sha256"])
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
        and type(value["original_source_binding"]) is dict
        and value["original_source_binding"].get("source_sha256") ==
            value["d50_receipt"].get("source_sha256")
        and type(value["future_source_binding"]) is dict
        and value["future_source_binding"].get("schema") ==
            "bran-nhanes-fatigue-source-d60-v1-binding"
        and value["future_source_binding"].get("cycle") == "F"
        and value["future_source_binding"].get("release_code") == 6)


def _protocol_parameters():
    return {
        "source_projection_passes_per_source": 2,
        "fixed_score_replays": 2,
        "F_effect_replays": 2,
        "threads": 2,
        "maximum_D_domain": MAX_D_DOMAIN,
        "maximum_E_domain": MAX_E_DOMAIN,
        "maximum_F_domain": MAX_F_DOMAIN,
        "maximum_F_roster": MAX_F_ROSTER,
        "replay_rtol": REPLAY_RTOL,
        "replay_atol": REPLAY_ATOL,
        "primary_bootstrap_seed": 105060,
        "context_bootstrap_seed": 105062,
        "bootstrap_draws_each": 1000,
        "bootstrap_min_valid_each": 900,
        "age_input": "source_age_bound_and_topcode_censoring",
        "readout_observed_fraction": "observed_of_43_admitted_canonical_slots",
        "clinical_images_used": False,
        "patient_level_output_emitted": False,
    }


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
    _, _, original_binding, _ = d50._source_metadata()
    _, _, future_binding, acquisition_pin = _f_metadata()
    require(d50_receipt == protocol["d50_receipt"]
            and pins == protocol["d50_receipt_file_sha256"]
            and original_binding == protocol["original_source_binding"]
            and future_binding == protocol["future_source_binding"]
            and acquisition_pin == protocol["acquisition_receipt_sha256"])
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
            "F_acquisition_receipt_sha256": acquisition_pin,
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
    import bran_nhanes_fatigue_source_d50_v2 as original_api
    import bran_nhanes_fatigue_source_d60 as future_api
    import bran_nhanes_fatigue_state_d50 as state_api
    import bran_nhanes_fatigue_effect_d50 as original_effect
    import bran_fatigue_transport_d60 as transport

    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    state["out_created"] = True
    _progress(state, "authentication")
    d50_receipt, d50_aggregate, d50_pins = _d50_original()
    _, original_metadata, original_binding, _ = d50._source_metadata()
    _, future_metadata, future_binding, acquisition_pin = _f_metadata()
    _, r7, _, _, fold, checkpoint_path = d50._r7_binding()
    require(original_binding["source_sha256"] == d50_receipt["source_sha256"]
            and fold["checkpoint_sha256"] == d50_receipt["r7_checkpoint_sha256"])
    protocol = _protocol(d50_receipt, d50_pins, original_binding,
                         future_binding, acquisition_pin, fold)
    _validate_protocol(protocol)
    write_json(OUT / "protocol.json", protocol)
    protocol_pin = sha(OUT / "protocol.json")

    _progress(state, "source_projection")
    original_a = original_api.project(original_metadata, positional=False)
    future_a = future_api.project(future_metadata, positional=False)
    original_b = original_api.project(original_metadata, positional=True)
    future_b = future_api.project(future_metadata, positional=True)
    require(original_api.private_equal(original_a, original_b)
            and future_api.private_equal(future_a, future_b))
    original_support_a = original_api.aggregate_support(original_a)
    original_support_b = original_api.aggregate_support(original_b)
    future_support_a = future_api.aggregate_support(future_a)
    future_support_b = future_api.aggregate_support(future_b)
    original_api.validate_aggregate(original_support_a)
    future_api.validate_aggregate(future_support_a)
    require(original_support_a == original_support_b ==
                d50_aggregate["source_qualification"]
            and future_support_a == future_support_b)
    _progress(state, "source_qualification")
    if future_support_a["status"] != "supported_source_only":
        result = _closed_result(original_support_a, future_support_a, None, None)
    else:
        _progress(state, "budget_preflight")
        within_a = _within_compute_budget(original_a, future_a)
        within_b = _within_compute_budget(original_b, future_b)
        require(within_a == within_b)
        if not within_a:
            result = _closed_result(original_support_a, future_support_a,
                                    None, None, "budget_exceeded")
        else:
            _progress(state, "frozen_score_and_F_effects")
            pass_a = _private_pass(original_a, future_a, r7, fold, checkpoint_path)
            pass_b = _private_pass(original_b, future_b, r7, fold, checkpoint_path)
            require(state_api.private_equal(pass_a[0], pass_b[0])
                    and state_api.private_equal(pass_a[1], pass_b[1])
                    and original_effect.private_equal(pass_a[2], pass_b[2])
                    and transport.private_equal(pass_a[3], pass_b[3])
                    and transport.projection_equal(pass_a[4], pass_b[4])
                    and transport.projection_equal(pass_a[5], pass_b[5])
                    and pass_a[2].support_floor20 == tuple(
                        d50_aggregate["effect"]["support_floor20"])
                    and math.isclose(pass_a[2].score_scale,
                        d50_aggregate["effect"]["score_scale_target_points"],
                        rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL)
                    and pass_a[6] == pass_b[6]
                    and pass_a[7] == pass_b[7])
            result = _closed_result(original_support_a, future_support_a,
                                    pass_a[6], pass_a[7])
    _validate_result(result)

    _progress(state, "post_authentication")
    require(code_hashes() == protocol["code_sha256"]
            and sha(OUT / "protocol.json") == protocol_pin)
    post_receipt, post_aggregate, post_pins = _d50_original()
    require(post_receipt == d50_receipt and post_pins == d50_pins
            and post_aggregate == d50_aggregate)
    post_original, post_original_metadata, post_original_binding, _ = d50._source_metadata()
    post_future, post_future_metadata, post_future_binding, post_acquisition = _f_metadata()
    require(post_original_binding == original_binding
            and post_original.metadata_binding(post_original_metadata) ==
                original_binding
            and post_future_binding == future_binding
            and post_future.metadata_binding(post_future_metadata) ==
                future_binding
            and post_acquisition == acquisition_pin
            and d50._r7_binding()[4] == fold)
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
                    "code": "D60_RUNNER_FAILED",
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
