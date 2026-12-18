"""Runner for the D64 CRP-adjusted characterization of the fixed D50 fatigue score."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import traceback

import numpy as np

import bran_fatigue_crp_source_d64 as crp_source
import run_bran_nhanes_fatigue_d50_attempt2 as d50
import run_bran_fatigue_replication_d60 as d60
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_FATIGUE_CRP_D64_ATTEMPT1"
AUDIT = ROOT / "BRAN_FATIGUE_CRP_D64_ATTEMPT1_AUDIT"
SOURCE_DIR = ROOT / "private_artifacts" / "nhanes_crp_d64_source_attempt2"
ACQUISITION = SOURCE_DIR / "acquisition_receipt.json"
DESIGN = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06" / "D64_FATIGUE_CRP_DESIGN.txt"
PUBLIC_REVIEW = (ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06"
                 / "INDEPENDENT_BIOMARKER_CONTRACT_REVIEW.txt")
SCHEMA = "bran-fatigue-crp-d64-result-v1"
ERROR = "bran_fatigue_crp_d64_runner_failed"
PHASES = (
    "authentication", "source_projection", "source_qualification",
    "budget_preflight", "frozen_score_and_crp_effects",
    "post_authentication", "completed",
)
CODE = tuple(sorted(set(d50.CODE) | set(d60.CODE) | {
    "bran_fatigue_crp_source_d64.py", "test_bran_fatigue_crp_source_d64.py",
    "acquire_bran_crp_d64.py", "test_acquire_bran_crp_d64.py",
    "bran_fatigue_crp_d64.py", "test_bran_fatigue_crp_d64.py",
    "run_bran_fatigue_crp_d64.py", "test_run_bran_fatigue_crp_d64.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D64_FATIGUE_CRP_DESIGN.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/INDEPENDENT_BIOMARKER_CONTRACT_REVIEW.txt",
}))
MAX_DOMAIN = 25_000
MAX_ROSTER = 50_000
REPLAY_RTOL = d60.REPLAY_RTOL
REPLAY_ATOL = d60.REPLAY_ATOL
FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "fatigue_scores_or_predictions_exported": False,
    "state_coordinates_exported": False,
    "bootstrap_draws_exported": False,
    "CRP_fed_to_encoder_or_score": False,
    "E_or_F_score_refit": False,
    "causal_claim": False,
}


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def code_hashes():
    return {name: sha(ROOT / name) for name in CODE}


def _progress(state, phase):
    require(phase in PHASES)
    state["phase"] = phase
    write_json(OUT / "progress.next.json", {
        "schema": SCHEMA + "-progress", "phase": phase,
        "status": "completed" if phase == "completed" else "running",
        "patient_level_output_emitted": False,
    })
    os.replace(OUT / "progress.next.json", OUT / "progress.json")


def _parent_receipts():
    d50_receipt, d50_aggregate, d50_pins = d60._d50_original()
    d60_receipt = d60.authenticate_receipts()
    require(d60_receipt["status"] == "authenticated_completed")
    d60_pins = {name: sha(d60.OUT / name) for name in (
        "protocol.json", "progress.json", "aggregate.json", "completed.json")}
    require(d60_pins["protocol.json"] == d60_receipt["protocol_sha256"]
            and d60_pins["aggregate.json"] == d60_receipt["aggregate_sha256"])
    return d50_receipt, d50_aggregate, d50_pins, d60_receipt, d60_pins


def _crp_metadata():
    """Check the downloaded files and their headers before reading any CRP rows."""
    import acquire_bran_crp_d64 as acquisition_api

    require(acquisition_api.SOURCES == {
        "CRP_" + cycle + ".xpt": crp_source.URLS[cycle]
        for cycle in crp_source.CYCLES}
        and acquisition_api.MAX_BYTES == 5_000_000)
    require(SOURCE_DIR.is_dir() and not SOURCE_DIR.is_symlink()
            and {path.name for path in SOURCE_DIR.iterdir()} == {
                *("CRP_" + c + ".xpt" for c in crp_source.CYCLES),
                "acquisition_receipt.json"})
    receipt = d50._read_json(ACQUISITION, 20_000)
    require(type(receipt) is dict and set(receipt) == {
        "schema", "files", "patient_content_emitted", "clinical_analysis_performed"}
        and receipt["schema"] == "bran-d64-public-source-acquisition-v1"
        and receipt["patient_content_emitted"] is False
        and receipt["clinical_analysis_performed"] is False
        and type(receipt["files"]) is dict
        and set(receipt["files"]) == {
            "CRP_" + c + ".xpt" for c in crp_source.CYCLES})
    paths = {}
    for cycle in crp_source.CYCLES:
        name = "CRP_" + cycle + ".xpt"
        entry = receipt["files"][name]
        path = SOURCE_DIR / name
        require(type(entry) is dict and set(entry) == {"url", "bytes", "sha256"}
                and entry["url"] == crp_source.URLS[cycle]
                and type(entry["bytes"]) is int
                and 640 <= entry["bytes"] <= acquisition_api.MAX_BYTES
                and d60._is_sha(entry["sha256"])
                and path.is_file() and not path.is_symlink()
                and path.stat().st_nlink == 1
                and path.stat().st_size == entry["bytes"]
                and sha(path) == entry["sha256"])
        paths[cycle] = path
    metadata = crp_source.source_metadata(paths)
    binding = crp_source.metadata_binding(metadata)
    require(binding["source_sha256"] == {
        cycle: receipt["files"]["CRP_" + cycle + ".xpt"]["sha256"]
        for cycle in crp_source.CYCLES})
    return metadata, binding, sha(ACQUISITION)


def _within_budget(original, future):
    require(type(original.domain) is np.ndarray and original.domain.dtype == np.dtype(bool)
            and type(original.cycle) is np.ndarray
            and original.cycle.shape == original.domain.shape
            and np.isin(original.cycle, (0, 1)).all()
            and type(future.domain) is np.ndarray
            and future.domain.dtype == np.dtype(bool)
            and type(original.roster_keys) is tuple
            and type(future.roster_keys) is tuple)
    d = np.count_nonzero(original.domain & (original.cycle == 0))
    e = np.count_nonzero(original.domain & (original.cycle == 1))
    f = np.count_nonzero(future.domain)
    return (d <= MAX_DOMAIN and e <= MAX_DOMAIN and f <= MAX_DOMAIN
            and len(original.roster_keys) <= MAX_ROSTER
            and len(future.roster_keys) <= MAX_ROSTER)


def _source_support(original, future, crp):
    values_de, observed_de = crp_source.align(crp, original.person_keys)
    values_f, observed_f = crp_source.align(crp, future.person_keys)
    result = {}
    for cycle, domain, obs in (
        ("D", original.domain & (original.cycle == 0), observed_de),
        ("E", original.domain & (original.cycle == 1), observed_de),
        ("F", future.domain, observed_f),
    ):
        n = int(np.count_nonzero(domain & obs))
        missing = int(np.count_nonzero(domain & ~obs))
        result[cycle] = {
            "at_least_200": n >= 200,
            "observed_floor20": None if 0 < missing < 20 else (n // 20) * 20,
        }
    _validate_support(result)
    return result


def _validate_support(value):
    require(type(value) is dict and set(value) == set(crp_source.CYCLES))
    for cycle in crp_source.CYCLES:
        row = value[cycle]
        require(type(row) is dict and set(row) == {
            "at_least_200", "observed_floor20"}
            and type(row["at_least_200"]) is bool
            and (row["observed_floor20"] is None
                 or (type(row["observed_floor20"]) is int
                     and row["observed_floor20"] >= 0
                     and row["observed_floor20"] % 20 == 0)))


def _score_pass(original, future, crp, r7, fold, checkpoint_path,
                support, future_source_supported):
    """Rebuild the D-only fit and replay E before any new outcome fit."""
    import bran_fatigue_transport_d60 as transport
    import bran_nhanes_fatigue_state_d50 as state_api
    import bran_nhanes_fatigue_effect_d50 as original_effect
    import bran_fatigue_crp_d64 as effect
    from bran_nhanes_joint_labs_v1 import FIELDS
    from bran_knhanes_input_kernel_v1 import CANONICAL_INDEX

    require(original.field_names == future.field_names == tuple(FIELDS)
            and "crp_hs" not in original.field_names
            and "crp_hs" not in future.field_names)
    model, transform = r7.load_checkpoint(
        checkpoint_path, fold["checkpoint_sha256"], fold["binding"])
    state_de = state_api.infer(d50._arrays(original), model, transform,
                               fold["binding"]["transform_sha256"])
    state_f = state_api.infer(d50._arrays(future), model, transform,
                              fold["binding"]["transform_sha256"])
    crp_index = CANONICAL_INDEX["crp_hs"]
    require(not state_de.clinical_mask[:, crp_index].any()
            and not state_f.clinical_mask[:, crp_index].any())
    frame_de, raw_de, observed_de, fraction_de = d50._effect_inputs(original, state_de)
    frame_f, raw_f, observed_f, fraction_f = d50._effect_inputs(future, state_f)
    require(raw_de.shape[1] == raw_f.shape[1] == 43
            and np.array_equal(fraction_de, observed_de.mean(axis=1))
            and np.array_equal(fraction_f, observed_f.mean(axis=1)))
    prepared = original_effect.prepare_question(
        frame_de, original.companion, original.hemoglobin, original.bmi,
        original.age_bound, original.age_censored, original.sex, fraction_de,
        original.weights, original.cycle, original.domain, raw_de,
        observed_de, original.discovery_target)
    require(type(prepared) is original_effect.PrivatePreparedQuestion
            and prepared.status == "supported" and prepared.reason is None)
    discovery = original.domain & (original.cycle == 0)
    selected = np.flatnonzero(original.domain)
    e_local = np.flatnonzero(original.cycle[selected] == 1)
    require(np.array_equal(selected[e_local], prepared.effect_index))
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
    d60._close_to_original(prepared.effect_predictions[:, 0],
                           projected_de.context_prediction[e_local])
    d60._close_to_original(prepared.effect_predictions[:, 1],
                           projected_de.augmented_prediction[e_local])
    d60._close_to_original(prepared.effect_score, projected_de.score[e_local])
    d60._close_to_original(prepared.effect_nuisance,
                           projected_de.nuisance[e_local])
    require(math.isclose(fit.score_scale, prepared.score_scale,
                         rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL))
    f_index = np.flatnonzero(future.domain)
    require(frame_de.available[original.domain].all()
            and frame_f.available[future.domain].all()
            and np.isfinite(frame_de.state192[original.domain]).all()
            and np.isfinite(frame_f.state192[future.domain]).all()
            and np.isnan(future.target[~future.domain]).all())
    projected_f = None
    if len(f_index):
        projected_f = transport.apply_frozen(
            fit, future.companion[f_index], future.hemoglobin[f_index],
            future.bmi[f_index], future.age_bound[f_index],
            future.age_censored[f_index], future.sex[f_index],
            fraction_f[f_index], state_f.state192[f_index])
        transport.validate_projection(projected_f, len(f_index))

    crp_de, crp_observed_de = crp_source.align(crp, original.person_keys)
    crp_f, crp_observed_f = crp_source.align(crp, future.person_keys)
    d_local = np.flatnonzero(original.cycle[selected] == 0)
    d_local = d_local[crp_observed_de[selected[d_local]]]
    result = {"E": None, "F": None}
    crp_fit = None
    if support["D"]["at_least_200"]:
        crp_fit = effect.fit_crp_adjustment(
            projected_de.nuisance[d_local], crp_de[selected[d_local]],
            original.weights[selected[d_local]])
        effect.validate_fit(crp_fit)
        if support["E"]["at_least_200"]:
            e_valid = e_local[crp_observed_de[selected[e_local]]]
            rows = selected[e_valid]
            require(len(rows) >= 200 and np.isfinite(original.target[rows]).all()
                    and np.array_equal(original.roster_weights[original.design_index[rows]],
                                       original.weights[rows]))
            result["E"] = effect.analyze_cycle(
                crp_fit, "E_2007_2008", projected_de.score[e_valid], original.target[rows],
                projected_de.nuisance[e_valid], crp_de[rows], original.weights[rows],
                original.design_index[rows], original.roster_weights,
                original.roster_stratum, original.roster_psu)
            effect.validate_aggregate(result["E"])
        if future_source_supported and support["F"]["at_least_200"]:
            require(projected_f is not None)
            f_valid = np.flatnonzero(crp_observed_f[f_index])
            rows = f_index[f_valid]
            require(len(rows) >= 200 and np.isfinite(future.target[rows]).all()
                    and np.array_equal(future.roster_weights[future.design_index[rows]],
                                       future.weights[rows]))
            result["F"] = effect.analyze_cycle(
                crp_fit, "F_2009_2010", projected_f.score[f_valid], future.target[rows],
                projected_f.nuisance[f_valid], crp_f[rows], future.weights[rows],
                future.design_index[rows], future.roster_weights,
                future.roster_stratum, future.roster_psu)
            effect.validate_aggregate(result["F"])
    return (state_de, state_f, prepared, fit, projected_de, projected_f,
            crp_fit, result)


def _closed_result(d50_support, f_support, crp_support, cycles, status):
    attempted = any(value is not None for value in cycles.values())
    supported = any(type(value) is dict and value.get("status") == "supported"
                    for value in cycles.values())
    return {
        "schema": SCHEMA, "status": status,
        "d50_source_qualification": d50_support,
        "f_source_qualification": f_support,
        "crp_source_support": crp_support,
        "cycle_effects": cycles,
        "original_score_replay": attempted,
        "matched_base_and_augmented_rows": supported,
        **FLAGS,
    }


def _validate_result(value):
    import bran_nhanes_fatigue_source_d50_v2 as original_api
    import bran_nhanes_fatigue_source_d60 as future_api
    import bran_fatigue_crp_d64 as effect

    require(type(value) is dict and set(value) == {
        "schema", "status", "d50_source_qualification", "f_source_qualification",
        "crp_source_support", "cycle_effects", "original_score_replay",
        "matched_base_and_augmented_rows", *FLAGS}
        and value["schema"] == SCHEMA
        and value["status"] in {"completed", "partially_supported",
                                "unsupported_source_support", "budget_exceeded"}
        and all(type(value[key]) is bool and value[key] is False for key in FLAGS)
        and type(value["original_score_replay"]) is bool
        and type(value["matched_base_and_augmented_rows"]) is bool)
    original_api.validate_aggregate(value["d50_source_qualification"])
    future_api.validate_aggregate(value["f_source_qualification"])
    _validate_support(value["crp_source_support"])
    cycles = value["cycle_effects"]
    require(type(cycles) is dict and set(cycles) == {"E", "F"})
    for cycle in ("E", "F"):
        if cycles[cycle] is not None:
            effect.validate_aggregate(cycles[cycle])
            require(value["crp_source_support"]["D"]["at_least_200"]
                    and value["crp_source_support"][cycle]["at_least_200"])
            if cycle == "F":
                require(value["f_source_qualification"]["status"] ==
                        "supported_source_only")
    if value["status"] == "budget_exceeded":
        require(all(item is None for item in cycles.values())
                and value["original_score_replay"] is False)
    elif value["status"] == "unsupported_source_support":
        require(all(item is None for item in cycles.values())
                and value["original_score_replay"] is False)
    else:
        require(any(item is not None for item in cycles.values())
                and value["original_score_replay"] is True
                and value["matched_base_and_augmented_rows"] is
                    any(type(item) is dict and item.get("status") == "supported"
                        for item in cycles.values())
                and value["status"] == (
                    "completed" if all(cycles[c] is not None for c in ("E", "F"))
                    else "partially_supported"))


def _protocol(d50_receipt, d50_pins, d60_receipt, d60_pins,
              original_binding, future_binding, crp_binding, acquisition_pin, fold):
    return {
        "schema": SCHEMA + "-protocol", "status": "frozen_before_projection",
        "parameters": {
            "cycles": ["D", "E", "F"], "source_passes": 2,
            "score_and_effect_passes": 2, "threads": 2,
            "maximum_domain_per_cycle": MAX_DOMAIN,
            "maximum_roster_per_cycle": MAX_ROSTER,
            "replay_rtol": REPLAY_RTOL, "replay_atol": REPLAY_ATOL,
            "CRP_lower_reportable_limit_mg_dl": 0.02,
            "CRP_predictor": "log_max_CRP_0_02_plus_at_or_below_indicator",
            "CRP_in_state_input": False,
            "patient_level_output_emitted": False,
        },
        "d50_receipt": d50_receipt, "d50_receipt_sha256": d50_pins,
        "d60_receipt": d60_receipt, "d60_receipt_sha256": d60_pins,
        "original_source_binding": original_binding,
        "future_source_binding": future_binding,
        "crp_source_binding": crp_binding,
        "crp_acquisition_receipt_sha256": acquisition_pin,
        "r7_checkpoint_sha256": fold["checkpoint_sha256"],
        "code_sha256": code_hashes(),
        "runtime_versions": d60.runtime_versions(),
        **FLAGS,
    }


def _validate_protocol(value):
    require(type(value) is dict and set(value) == {
        "schema", "status", "parameters", "d50_receipt", "d50_receipt_sha256",
        "d60_receipt", "d60_receipt_sha256", "original_source_binding",
        "future_source_binding", "crp_source_binding",
        "crp_acquisition_receipt_sha256", "r7_checkpoint_sha256",
        "code_sha256", "runtime_versions", *FLAGS}
        and value["schema"] == SCHEMA + "-protocol"
        and value["status"] == "frozen_before_projection"
        and value["code_sha256"] == code_hashes()
        and value["runtime_versions"] == d60.runtime_versions()
        and value["parameters"] == _protocol_parameters()
        and value["crp_source_binding"]["schema"] == crp_source.SCHEMA + "-binding"
        and value["crp_source_binding"]["source_urls"] == crp_source.URLS
        and d60._is_sha(value["crp_acquisition_receipt_sha256"])
        and d60._is_sha(value["r7_checkpoint_sha256"])
        and all(type(value[key]) is bool and value[key] is False for key in FLAGS))


def _protocol_parameters():
    return {
        "cycles": ["D", "E", "F"], "source_passes": 2,
        "score_and_effect_passes": 2, "threads": 2,
        "maximum_domain_per_cycle": MAX_DOMAIN,
        "maximum_roster_per_cycle": MAX_ROSTER,
        "replay_rtol": REPLAY_RTOL, "replay_atol": REPLAY_ATOL,
        "CRP_lower_reportable_limit_mg_dl": 0.02,
        "CRP_predictor": "log_max_CRP_0_02_plus_at_or_below_indicator",
        "CRP_in_state_input": False,
        "patient_level_output_emitted": False,
    }


def authenticate_receipts():
    require(OUT.is_dir() and not OUT.is_symlink()
            and {item.name for item in OUT.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json"}
            and all(item.is_file() and not item.is_symlink()
                    and item.stat().st_nlink == 1 for item in OUT.iterdir()))
    protocol = d50._read_json(OUT / "protocol.json")
    _validate_protocol(protocol)
    d50_receipt, _, d50_pins, d60_receipt, d60_pins = _parent_receipts()
    _, _, original_binding, _ = d50._source_metadata()
    _, _, future_binding, _ = d60._f_metadata()
    _, crp_binding, acquisition_pin = _crp_metadata()
    require(protocol["d50_receipt"] == d50_receipt
            and protocol["d50_receipt_sha256"] == d50_pins
            and protocol["d60_receipt"] == d60_receipt
            and protocol["d60_receipt_sha256"] == d60_pins
            and protocol["original_source_binding"] == original_binding
            and protocol["future_source_binding"] == future_binding
            and protocol["crp_source_binding"] == crp_binding
            and protocol["crp_acquisition_receipt_sha256"] == acquisition_pin
            and protocol["r7_checkpoint_sha256"] == d50._r7_binding()[4]["checkpoint_sha256"])
    aggregate = d50._read_json(OUT / "aggregate.json")
    _validate_result(aggregate)
    progress = d50._read_json(OUT / "progress.json", 20_000)
    require(progress == {"schema": SCHEMA + "-progress", "phase": "completed",
                         "status": "completed", "patient_level_output_emitted": False})
    completed = d50._read_json(OUT / "completed.json", 20_000)
    require(completed == {
        "status": "authenticated_completed",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "aggregate_sha256": sha(OUT / "aggregate.json"),
        "patient_level_output_emitted": False})
    return {"status": "authenticated_completed",
            "protocol_sha256": completed["protocol_sha256"],
            "aggregate_sha256": completed["aggregate_sha256"],
            "patient_level_output_emitted": False}


def audit_and_record():
    value = authenticate_receipts()
    if AUDIT.exists() or AUDIT.is_symlink():
        require(AUDIT.is_dir() and not AUDIT.is_symlink()
                and {path.name for path in AUDIT.iterdir()} == {"audit.json"}
                and d50._read_json(AUDIT / "audit.json", 20_000) == value)
    else:
        AUDIT.mkdir(mode=0o700)
        write_json(AUDIT / "audit.json", value)
    return value


def run(state):
    import bran_nhanes_fatigue_source_d50_v2 as original_api
    import bran_nhanes_fatigue_source_d60 as future_api
    import bran_nhanes_fatigue_state_d50 as state_api
    import bran_nhanes_fatigue_effect_d50 as original_effect
    import bran_fatigue_transport_d60 as transport
    import bran_fatigue_crp_d64 as effect

    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    state["out_created"] = True
    _progress(state, "authentication")
    d50_receipt, d50_aggregate, d50_pins, d60_receipt, d60_pins = _parent_receipts()
    _, original_meta, original_binding, _ = d50._source_metadata()
    _, future_meta, future_binding, _ = d60._f_metadata()
    crp_meta, crp_binding, acquisition_pin = _crp_metadata()
    _, r7, _, _, fold, checkpoint_path = d50._r7_binding()
    require(original_binding["source_sha256"] == d50_receipt["source_sha256"]
            and fold["checkpoint_sha256"] == d50_receipt["r7_checkpoint_sha256"])
    protocol = _protocol(d50_receipt, d50_pins, d60_receipt, d60_pins,
                         original_binding, future_binding, crp_binding,
                         acquisition_pin, fold)
    _validate_protocol(protocol)
    write_json(OUT / "protocol.json", protocol)
    protocol_pin = sha(OUT / "protocol.json")

    _progress(state, "source_projection")
    originals = (original_api.project(original_meta, False),
                 original_api.project(original_meta, True))
    futures = (future_api.project(future_meta, False),
               future_api.project(future_meta, True))
    crps = (crp_source.project(crp_meta, False),
            crp_source.project(crp_meta, True))
    require(original_api.private_equal(*originals)
            and future_api.private_equal(*futures)
            and crp_source.private_equal(*crps))
    original_support = tuple(original_api.aggregate_support(item) for item in originals)
    future_support = tuple(future_api.aggregate_support(item) for item in futures)
    crp_support = tuple(_source_support(a, b, c)
                        for a, b, c in zip(originals, futures, crps))
    require(original_support[0] == original_support[1] ==
                d50_aggregate["source_qualification"]
            and future_support[0] == future_support[1]
            and crp_support[0] == crp_support[1])
    _progress(state, "source_qualification")
    empty = {"E": None, "F": None}
    if (not crp_support[0]["D"]["at_least_200"]
            or not any(crp_support[0][cycle]["at_least_200"]
                       and (cycle == "E" or future_support[0]["status"] ==
                            "supported_source_only")
                       for cycle in ("E", "F"))):
        result = _closed_result(original_support[0], future_support[0],
                                crp_support[0], empty, "unsupported_source_support")
    else:
        _progress(state, "budget_preflight")
        budget = tuple(_within_budget(a, b) for a, b in zip(originals, futures))
        require(budget[0] == budget[1])
        if not budget[0]:
            result = _closed_result(original_support[0], future_support[0],
                                    crp_support[0], empty, "budget_exceeded")
        else:
            _progress(state, "frozen_score_and_crp_effects")
            passes = tuple(_score_pass(a, b, c, r7, fold, checkpoint_path,
                                       crp_support[0], future_support[0]["status"] ==
                                       "supported_source_only")
                           for a, b, c in zip(originals, futures, crps))
            a, b = passes
            require(state_api.private_equal(a[0], b[0])
                    and state_api.private_equal(a[1], b[1])
                    and original_effect.private_equal(a[2], b[2])
                    and transport.private_equal(a[3], b[3])
                    and transport.projection_equal(a[4], b[4])
                    and ((a[5] is None and b[5] is None)
                         or transport.projection_equal(a[5], b[5]))
                    and effect.private_equal(a[6], b[6])
                    and a[7] == b[7]
                    and a[2].support_floor20 == tuple(
                        d50_aggregate["effect"]["support_floor20"])
                    and math.isclose(a[2].score_scale,
                        d50_aggregate["effect"]["score_scale_target_points"],
                        rel_tol=REPLAY_RTOL, abs_tol=REPLAY_ATOL))
            status = ("completed" if all(a[7][cycle] is not None
                                         for cycle in ("E", "F"))
                      else "partially_supported")
            result = _closed_result(original_support[0], future_support[0],
                                    crp_support[0], a[7], status)
    _validate_result(result)
    _progress(state, "post_authentication")
    require(code_hashes() == protocol["code_sha256"]
            and sha(OUT / "protocol.json") == protocol_pin
            and _parent_receipts() == (d50_receipt, d50_aggregate, d50_pins,
                                       d60_receipt, d60_pins)
            and d50._source_metadata()[2] == original_binding
            and d60._f_metadata()[2] == future_binding
            and _crp_metadata()[1:] == (crp_binding, acquisition_pin)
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
                              "patient_level_output_emitted": False}, sort_keys=True))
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
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=2):
                    run(state)
                ok = True
    except Exception as error:
        if (state["job_started"] and state["out_created"] and OUT.is_dir()
                and not (OUT / "completed.json").exists()):
            try:
                allowed = {(ROOT / name).resolve(): name for name in CODE}
                frames = [{"file": allowed[Path(frame.filename).resolve()],
                           "line": frame.lineno, "function": frame.name}
                          for frame in traceback.extract_tb(error.__traceback__)
                          if Path(frame.filename).resolve() in allowed][-12:]
                safe_class = (type(error).__name__ if type(error).__name__ in {
                    "ValueError", "TypeError", "OSError", "RuntimeError",
                    "AssertionError", "ImportError", "MemoryError",
                    "KeyError", "IndexError", "OverflowError"} else "Exception")
                write_json(OUT / "failure.json", {
                    "status": "technical_failure",
                    "phase": state["phase"] if state["phase"] in PHASES
                             else "authentication",
                    "code": "D64_RUNNER_FAILED",
                    "exception_class": safe_class,
                    "code_frames": frames,
                    "patient_level_output_emitted": False,
                })
            except Exception:
                pass
    status = ("completed" if ok else "lock_busy" if state["lock_busy"]
              else "not_started" if not state["job_started"] else "not_completed")
    print(json.dumps({"status": status,
                      "phase": state["phase"] if state["job_started"] else None,
                      "patient_level_output_emitted": False}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
