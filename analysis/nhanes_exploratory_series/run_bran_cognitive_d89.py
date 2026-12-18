"""Runner for the D89 association analysis of the objective symbol-coding score."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields, is_dataclass
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import bran_cognitive_effect_d89 as effect
import bran_fatigue_grip_d80_attempt2_adapter as raw_adapter
import bran_fatigue_grip_scores_d80 as scores_api
import run_bran_cognitive_source_d89 as source
import run_bran_fatigue_grip_d80_attempt2 as d80
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_COGNITIVE_D89_ATTEMPT1"
AUDIT = ROOT / "BRAN_COGNITIVE_D89_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "d947ce3ea8a2a63708ce7af4ad18b329e07bb2472fdf91c09cab89a74dbdf0ef"
CLINICAL_EXECUTION_ADMITTED = True
SOURCE_PINS = {
    "protocol.json": "ed3a9567ade5134a22003119a51b6699764cba03359b58643cf938093c6685a8",
    "aggregate.json": "1d7361a132928109fe7497ad040b15340547b1320bb6557f6b1eb3f022e5da4e",
    "completed.json": "74432ccf43521d2b92ae9a21792d351195ce91e3e01a8ddf5c057bdf1c24c716",
    "audit.json": "e3f211e1448bfb8df53f0712f2ad14db93825ea1a330f11ea84da5d486e58ec1",
}
SCHEMA = "bran-cognitive-d89-v1"
ERROR = "bran_cognitive_d89_failed"
MAX_D = MAX_GH = 25_000
PARAMETERS = {
    "fold": 4, "discovery": "original_D_only_D50", "ridge_alpha": 100,
    "domain_max_D_and_combined_GH": 25_000,
    "profiles": ["bran", "raw"], "cycles": ["G", "H"],
    "family_comparisons": 4, "interval_percent": 98.75,
    "private_passes": 2, "threads": 2,
}
CODE = tuple(sorted({
    "run_bran_cognitive_d89.py", "test_run_bran_cognitive_d89.py",
    "bran_cognitive_effect_d89.py", "test_bran_cognitive_effect_d89.py",
    "run_bran_cognitive_source_d89.py", "test_run_bran_cognitive_source_d89.py",
    "bran_cognitive_source_d89.py", "test_bran_cognitive_source_d89.py",
    "acquire_bran_cognition_d89.py", "test_acquire_bran_cognition_d89.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_fatigue_grip_source_d79.py",
    "bran_fatigue_grip_scores_d80.py", "test_bran_fatigue_grip_scores_d80.py",
    "bran_fatigue_grip_effect_d80.py", "test_bran_fatigue_grip_effect_d80.py",
    "bran_grip_lean_joint_effect_d87.py", "test_bran_grip_lean_joint_effect_d87.py",
    "run_bran_fatigue_grip_d80_attempt2.py",
    "bran_fatigue_grip_d80_attempt2_adapter.py",
    "bran_nhanes_fatigue_state_d50.py", "bran_nhanes_fatigue_effect_d50.py",
    "bran_nhanes_joint_labs_v1.py", "run_bran_multisource_retinal_features_v2.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_EFFECT_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_OFFICIAL_MAPPING.txt",
}))
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "G_or_H_cognitive_outcome_used_for_score_fit": False,
         "encoder_or_checkpoint_refitted": False,
         "completed_prior_study_rerun": False,
         "clinical_causality_claimed": False,
         "previously_exposed_population": True}
PHASES = ("authentication", "first_source_state_profile_effect",
          "between_pass_authentication", "second_source_state_profile_effect",
          "private_replay", "post_authentication", "aggregate", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _read(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 8_000_000)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=unique,
                           parse_constant=lambda _value: require(False))
    require(type(result) is dict)
    return result


def _write(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = ROOT / name
        _regular(path)
        result[name] = sha(path)
    return result


def _source_receipt() -> dict:
    require(set(SOURCE_PINS) == {"protocol.json", "aggregate.json", "completed.json", "audit.json"}
            and all(_hex(value) for value in SOURCE_PINS.values()))
    require(source.OUT.is_dir() and not source.OUT.is_symlink()
            and {part.name for part in source.OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"}
            and source.AUDIT.is_dir() and not source.AUDIT.is_symlink()
            and {part.name for part in source.AUDIT.iterdir()} == {"audit.json"})
    for name, expected in SOURCE_PINS.items():
        path = (source.AUDIT if name == "audit.json" else source.OUT) / name
        _regular(path)
        require(sha(path) == expected)
    protocol = _read(source.OUT / "protocol.json")
    aggregate = _read(source.OUT / "aggregate.json")
    completed = _read(source.OUT / "completed.json")
    audit = _read(source.AUDIT / "audit.json")
    source._validate_protocol(protocol)
    parents = source._parent_receipts()
    acquired = source._acquisition_receipt()
    require(protocol["parent_receipt_sha256"] == parents["pins"]
            and protocol["acquisition_receipt_sha256"] == acquired["pins"]
            and protocol["source_files"] == source._specs(parents, acquired)
            and protocol["code_sha256"] == source._code_hashes()
            and aggregate == {"schema": source.SCHEMA + "-aggregate",
                              "status": "source_qualification_completed",
                              "protocol_sha256": SOURCE_PINS["protocol.json"],
                              "combined_source_support": True,
                              "exact_private_replay_equal": True, **source.FLAGS}
            and completed == {"schema": source.SCHEMA + "-completed",
                              "status": "completed_pending_receipt_audit",
                              "protocol_sha256": SOURCE_PINS["protocol.json"],
                              "aggregate_sha256": SOURCE_PINS["aggregate.json"],
                              "progress_sha256": sha(source.OUT / "progress.json"),
                              **source.FLAGS}
            and audit == {"schema": source.SCHEMA + "-audit",
                          "status": "saved_byte_audit_passed",
                          "protocol_sha256": SOURCE_PINS["protocol.json"],
                          "aggregate_sha256": SOURCE_PINS["aggregate.json"],
                          "progress_sha256": sha(source.OUT / "progress.json"),
                          "completed_sha256": SOURCE_PINS["completed.json"],
                          "raw_source_bytes_rehashed": False, **source.FLAGS}
            and _read(source.OUT / "progress.json") == {
                "schema": source.SCHEMA + "-progress", "phase": "completed", **source.FLAGS})
    return {"pins": dict(SOURCE_PINS), "protocol": protocol}


def _d50_saved_receipt() -> dict:
    require(d80.D50_OUT.is_dir() and not d80.D50_OUT.is_symlink()
            and {item.name for item in d80.D50_OUT.iterdir()} == set(d80.D50_RESULT_NAMES))
    psha = sha(d80.D50_OUT / "protocol.json")
    asha = sha(d80.D50_OUT / "aggregate.json")
    require(psha == d80.D50_PROTOCOL_SHA256 and asha == d80.D50_AGGREGATE_SHA256)
    protocol = _read(d80.D50_OUT / "protocol.json")
    aggregate = _read(d80.D50_OUT / "aggregate.json")
    completed = _read(d80.D50_OUT / "completed.json")
    require(protocol["parameters"]["fold"] == 4 and protocol["r7_fold4"]["fold"] == 4
            and protocol["r7_fold4"]["binding"]["role"] == "R"
            and aggregate["source_qualification"]["status"] == "supported_source_only"
            and aggregate["effect"]["status"] == "supported"
            and completed["status"] == "authenticated_completed"
            and completed["protocol_sha256"] == psha
            and completed["aggregate_sha256"] == asha)
    return {"pins": {name: sha(d80.D50_OUT / name) for name in d80.D50_RESULT_NAMES},
            "protocol": protocol}


def _auth(*, expected: dict | None = None) -> tuple[dict, dict]:
    require(CLINICAL_EXECUTION_ADMITTED is True
            and CONTRACT.is_file() and not CONTRACT.is_symlink()
            and sha(CONTRACT) == CONTRACT_SHA256)
    saved_source = _source_receipt()
    source_auth, source_deps = source._authenticate()
    require(source._protocol(source_auth) == saved_source["protocol"])
    d50 = d80._load_d50_receipt()
    (_runner50, source_api50, metadata50, source_binding50, legacy_binding50,
     _receipt50, protocol50, _aggregate50, pins50, _p1, r7, _terminal,
     _fit_receipt, fold, checkpoint) = d50
    saved50 = _d50_saved_receipt()
    require(pins50 == saved50["pins"] and protocol50 == saved50["protocol"])
    record = {"contract_sha256": CONTRACT_SHA256,
              "source_receipt_sha256": saved_source["pins"],
              "source_protocol_sha256": SOURCE_PINS["protocol.json"],
              "source_binding": source_auth,
              "d50_receipt_sha256": pins50,
              "d50_source_binding": source_binding50,
              "d50_legacy_binding": legacy_binding50,
              "d50_code_sha256": protocol50["code_sha256"],
              "r7_fold4": {"fold": 4, "checkpoint_sha256": fold["checkpoint_sha256"],
                            "binding": fold["binding"]},
              "code_sha256": _code_hashes()}
    if expected is not None:
        require(record == expected)
    live = {"source_auth": source_auth, "source_deps": source_deps,
            "d50_source_api": source_api50, "d50_metadata": metadata50,
            "r7": r7, "fold": fold, "checkpoint": checkpoint}
    return record, live


def _protocol(record: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_effect",
            "contract_sha256": CONTRACT_SHA256,
            "source_receipt_sha256": record["source_receipt_sha256"],
            "source_protocol_sha256": record["source_protocol_sha256"],
            "source_binding": record["source_binding"],
            "d50_receipt_sha256": record["d50_receipt_sha256"],
            "d50_source_binding": record["d50_source_binding"],
            "d50_legacy_binding": record["d50_legacy_binding"],
            "d50_code_sha256": record["d50_code_sha256"],
            "r7_fold4": record["r7_fold4"],
            "parameters": dict(PARAMETERS), "code_sha256": record["code_sha256"], **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "contract_sha256", "source_receipt_sha256",
        "source_protocol_sha256", "source_binding", "d50_receipt_sha256",
        "d50_source_binding", "d50_legacy_binding", "d50_code_sha256",
        "r7_fold4", "parameters", "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_effect"
            and value["contract_sha256"] == CONTRACT_SHA256
            and value["source_receipt_sha256"] == SOURCE_PINS
            and value["source_protocol_sha256"] == SOURCE_PINS["protocol.json"]
            and type(value["source_binding"]) is dict
            and value["d50_receipt_sha256"]["protocol.json"] == d80.D50_PROTOCOL_SHA256
            and value["d50_receipt_sha256"]["aggregate.json"] == d80.D50_AGGREGATE_SHA256
            and value["r7_fold4"]["fold"] == 4
            and value["r7_fold4"]["binding"]["role"] == "R"
            and _hex(value["r7_fold4"]["checkpoint_sha256"])
            and value["parameters"] == PARAMETERS
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and all(value[name] is expected for name, expected in FLAGS.items()))


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    source_private: object
    source_frame: object
    d50_private: object
    d_state: object
    gh_state: object
    score_preparation: object | None
    effect_inputs: dict
    analysis: object
    source_report: dict

    def __repr__(self):
        return "<D89 private clinical pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _effect_data(private, score, scored_rows: np.ndarray) -> dict:
    n = len(private.seqn)
    scored_rows = np.asarray(scored_rows, dtype=np.int64)
    require(scored_rows.ndim == 1 and np.all((scored_rows >= 0) & (scored_rows < n))
            and np.all(np.diff(scored_rows) > 0)
            and private.eligible[scored_rows].all())
    width = score.nuisance.shape[1] if score is not None else 1
    bran = np.full(n, np.nan, dtype=np.float64)
    raw = np.full(n, np.nan, dtype=np.float64)
    nuisance = np.full((n, width), np.nan, dtype=np.float64)
    if score is not None:
        expected = np.arange(score.discovery_index.size,
                             score.discovery_index.size + len(scored_rows))
        require(np.array_equal(score.heldout_index, expected))
        bran[scored_rows] = score.bran_score[score.heldout_index]
        raw[scored_rows] = score.raw_score[score.heldout_index]
        nuisance[scored_rows] = score.nuisance[score.heldout_index]
    else:
        require(len(scored_rows) == 0)
        nuisance[:, 0] = 1.0
    eligible = np.asarray(private.eligible, dtype=bool)
    target = np.asarray(private.target)
    require(eligible.shape == target.shape == (n,)
            and np.isfinite(target[eligible]).all()
            and np.isin(target[eligible], (0, 1, 2, 3)).all())
    dpq040 = np.full(n, -1, dtype=np.int8)
    dpq040[eligible] = target[eligible].astype(np.int8)
    result = {
        "seqn": np.asarray(private.seqn, dtype=np.int64),
        "cycle": np.asarray(private.cycle_index, dtype=np.int8),
        "eligible": eligible,
        "dsst_correct": np.asarray(private.dsst, dtype=np.float64),
        "dpq040": dpq040,
        "original_nuisance": nuisance,
        "age_years": np.asarray(private.age_years, dtype=np.float64),
        "education": np.asarray(private.education, dtype=np.int8),
        "language": np.asarray(private.language_code, dtype=np.int8),
        "race": np.asarray(private.race, dtype=np.int8),
        "pir": np.asarray(private.pir, dtype=np.int8),
        "bran_score": bran, "raw_score": raw,
        "weights": np.asarray(private.source_weight, dtype=np.float64),
        "design_index": np.asarray(private.design_index, dtype=np.int64),
        "roster_seqn": np.asarray(private.roster_seqn, dtype=np.int64),
        "roster_weight": np.asarray(private.roster_weight, dtype=np.float64),
        "roster_cycle": np.asarray(private.roster_cycle, dtype=np.int8),
        "roster_stratum": np.asarray(private.roster_stratum, dtype=np.int64),
        "roster_psu": np.asarray(private.roster_psu, dtype=np.int64),
        "source_supported": True,
    }
    require(set(result) == effect.INPUT_KEYS)
    return result


def _prepare_scores_or_none(*args):
    try:
        return scores_api.prepare_grip_scores(*args)
    except scores_api.ScoreScaleUnavailable:
        return None


def _private_pass(live: dict, *, positional: bool = False) -> PrivatePass:
    import bran_nhanes_fatigue_state_d50 as state_api
    from bran_nhanes_joint_labs_v1 import FIELDS

    report, private, frame = source._project(live["source_auth"], live["source_deps"])
    live["source_deps"][1].validate_report(report)
    require(report["combined_support"] is True)
    d50_source = live["d50_source_api"].project(live["d50_metadata"], positional=positional)
    require(tuple(d50_source.field_names) == tuple(FIELDS)
            and d50_source.values.shape == d50_source.observed.shape
            and d50_source.values.shape[1] == len(FIELDS)
            and len(d50_source.domain) == len(d50_source.person_keys)
            and len(set(d50_source.person_keys)) == len(d50_source.person_keys))
    d_idx = np.flatnonzero(d50_source.domain & (d50_source.cycle == 0))
    gh_idx = np.flatnonzero(private.eligible)
    require(0 < len(d_idx) <= MAX_D and 0 < len(gh_idx) <= MAX_GH)
    admitted = raw_adapter.admitted_indices()
    require(type(admitted) is tuple and len(admitted) == 43)
    model, transform = live["r7"].load_checkpoint(
        live["checkpoint"], live["fold"]["checkpoint_sha256"],
        live["fold"]["binding"])
    transform_sha = live["fold"]["binding"]["transform_sha256"]
    d_state = state_api.infer(d80._encoder_arrays(
        d50_source.field_names, d50_source.values[d_idx], d50_source.observed[d_idx],
        d50_source.age_value[d_idx], d50_source.age_lower[d_idx],
        d50_source.age_upper[d_idx], d50_source.age_kind[d_idx]),
        model, transform, transform_sha)
    gh_state = state_api.infer(d80._encoder_arrays(
        d50_source.field_names, private.values21[gh_idx], private.observed21[gh_idx],
        private.age_value[gh_idx], private.age_lower[gh_idx],
        private.age_upper[gh_idx], private.age_kind[gh_idx]),
        model, transform, transform_sha)
    require(len(d_state.available) == len(d_idx) and len(gh_state.available) == len(gh_idx))
    gh_local = np.flatnonzero(gh_state.available)
    scored_rows = gh_idx[gh_local]
    score = None
    if bool(d_state.available.all()) and len(scored_rows):
        d_raw = d_state.raw_clinical[:, admitted]
        d_mask = d_state.clinical_mask[:, admitted]
        gh_raw = gh_state.raw_clinical[gh_local][:, admitted]
        gh_mask = gh_state.clinical_mask[gh_local][:, admitted]
        raw_values = np.concatenate((d_raw, gh_raw)).astype(np.float64)
        raw_observed = np.concatenate((d_mask, gh_mask)).astype(bool)
        observed_fraction = raw_observed.mean(axis=1).astype(np.float64)
        hb_index = FIELDS.index("hemoglobin")
        gh_hb = private.values21[scored_rows, hb_index]
        gh_hb = np.where(private.observed21[scored_rows, hb_index], gh_hb, np.nan)
        female_code = np.where(private.female[scored_rows] == 1, 2, 1).astype(np.int8)
        companion = np.concatenate((d50_source.companion[d_idx],
                                    private.companion[scored_rows])).astype(np.float64)
        hemoglobin = np.concatenate((d50_source.hemoglobin[d_idx], gh_hb)).astype(np.float64)
        bmi = np.concatenate((d50_source.bmi[d_idx],
                              private.bmi_kg_m2[scored_rows])).astype(np.float64)
        age = np.concatenate((d50_source.age_bound[d_idx],
                              private.age_years[scored_rows])).astype(np.float64)
        censored = np.concatenate((d50_source.age_censored[d_idx],
                                   np.zeros(len(scored_rows), dtype=bool)))
        sex = np.concatenate((d50_source.sex[d_idx], female_code)).astype(np.int8)
        weights = np.concatenate((d50_source.weights[d_idx],
                                  private.source_weight[scored_rows])).astype(np.float64)
        states = np.concatenate((d_state.state192, gh_state.state192[gh_local]))
        m = len(d_idx) + len(scored_rows)
        discovery = np.zeros(m, dtype=bool)
        discovery[:len(d_idx)] = True
        target = np.full(m, np.nan, dtype=np.float64)
        target[:len(d_idx)] = d50_source.discovery_target[d_idx]
        frame_scores = SimpleNamespace(state192=states, available=np.ones(m, dtype=bool))
        score = _prepare_scores_or_none(
            frame_scores, companion, hemoglobin, bmi, age, censored, sex,
            observed_fraction, weights, discovery, ~discovery,
            raw_values, raw_observed, target)
    if score is None:
        scored_rows = np.empty(0, dtype=np.int64)
    inputs = _effect_data(private, score, scored_rows)
    analysis = effect.analyze_family(inputs)
    effect.validate_report(analysis.aggregate)
    return PrivatePass(private, frame, d50_source, d_state, gh_state,
                       score, inputs, analysis, report)


def _exact(left, right) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is np.ndarray:
        return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()
    if is_dataclass(left):
        return all(_exact(getattr(left, field.name), getattr(right, field.name))
                   for field in fields(left))
    if type(left) is dict:
        return left.keys() == right.keys() and all(_exact(left[key], right[key]) for key in left)
    if type(left) in (tuple, list):
        return len(left) == len(right) and all(_exact(a, b) for a, b in zip(left, right))
    if type(left) is SimpleNamespace:
        return _exact(vars(left), vars(right))
    return bool(left == right)


def _private_equal(left: PrivatePass, right: PrivatePass, live: dict) -> bool:
    import bran_nhanes_fatigue_state_d50 as state_api
    require(type(left) is type(right) is PrivatePass)
    adapter = live["source_deps"][1]
    return bool(adapter.private_equal(left.source_private, right.source_private)
                and source._frame_equal(left.source_frame, right.source_frame)
                and _exact(left.source_private, right.source_private)
                and _exact(left.source_frame, right.source_frame)
                and live["d50_source_api"].private_equal(left.d50_private, right.d50_private)
                and _exact(left.d50_private, right.d50_private)
                and state_api.private_equal(left.d_state, right.d_state)
                and state_api.private_equal(left.gh_state, right.gh_state)
                and _exact(left.d_state, right.d_state)
                and _exact(left.gh_state, right.gh_state)
                and ((left.score_preparation is None and right.score_preparation is None)
                     or (left.score_preparation is not None and right.score_preparation is not None
                         and scores_api.private_equal(left.score_preparation,
                                                      right.score_preparation)))
                and _exact(left.effect_inputs, right.effect_inputs)
                and effect.same_private_analysis(left.analysis, right.analysis)
                and left.source_report == right.source_report)


def _safe_code_trace(error: BaseException) -> list[dict[str, object]]:
    result = []
    allowed = {Path(name).name for name in CODE}
    trace = error.__traceback__
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in allowed:
            result.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    return result[-8:]


def _failure(folder: Path, phase: str, error: BaseException, audit: bool = False) -> None:
    terminal = folder / ("audit.json" if audit else "completed.json")
    if folder.is_dir() and not terminal.exists() and not (folder / "failure.json").exists():
        trace = _safe_code_trace(error)
        name = type(error).__name__
        _write(folder / "failure.json", {
            "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
            "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "error_class": name if name in ERROR_CLASSES else "other",
            "code_site": trace[-1] if trace else None,
            "safe_code_trace": trace, **FLAGS})


def run_after_main_review() -> dict:
    require(CLINICAL_EXECUTION_ADMITTED is True)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        record, live = _auth()
        protocol = _protocol(record)
        _validate_protocol(protocol)
        _write(OUT / "protocol.json", protocol)
        protocol_sha = sha(OUT / "protocol.json")
        phase = "first_source_state_profile_effect"
        _progress(phase)
        first = _private_pass(live)
        phase = "between_pass_authentication"
        _progress(phase)
        _auth(expected=record)
        require(sha(OUT / "protocol.json") == protocol_sha)
        phase = "second_source_state_profile_effect"
        _progress(phase)
        second = _private_pass(live, positional=True)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second, live))
        phase = "post_authentication"
        _progress(phase)
        _auth(expected=record)
        require(sha(OUT / "protocol.json") == protocol_sha)
        aggregate = {"schema": SCHEMA + "-aggregate", "status": "completed_pending_receipt_audit",
                     "protocol_sha256": protocol_sha,
                     "analysis": first.analysis.aggregate,
                     "exact_private_replay_equal": True, **FLAGS}
        effect.validate_report(aggregate["analysis"])
        phase = "aggregate"
        _progress(phase)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": sha(OUT / "aggregate.json"),
            "progress_sha256": sha(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def audit_receipts() -> dict:
    require(CLINICAL_EXECUTION_ADMITTED is True)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        require(OUT.is_dir() and not OUT.is_symlink()
                and {part.name for part in OUT.iterdir()} == {
                    "protocol.json", "aggregate.json", "progress.json", "completed.json"})
        require(CONTRACT.is_file() and not CONTRACT.is_symlink()
                and sha(CONTRACT) == CONTRACT_SHA256)
        saved_source = _source_receipt()
        saved50 = _d50_saved_receipt()
        protocol = _read(OUT / "protocol.json")
        _validate_protocol(protocol)
        require(protocol["source_receipt_sha256"] == saved_source["pins"]
                and protocol["source_protocol_sha256"] == SOURCE_PINS["protocol.json"]
                and protocol["source_binding"] == {
                    "contract_sha256": source.CONTRACT_SHA256,
                    "parent_receipt_sha256": saved_source["protocol"]["parent_receipt_sha256"],
                    "acquisition_receipt_sha256": saved_source["protocol"]["acquisition_receipt_sha256"],
                    "source_files": saved_source["protocol"]["source_files"],
                    "header_numeric_checks": saved_source["protocol"]["header_numeric_checks"],
                    "code_sha256": saved_source["protocol"]["code_sha256"]}
                and protocol["d50_receipt_sha256"] == saved50["pins"]
                and protocol["d50_source_binding"] == saved50["protocol"]["source_binding"]
                and protocol["d50_legacy_binding"] == saved50["protocol"]["legacy_binding"]
                and protocol["d50_code_sha256"] == saved50["protocol"]["code_sha256"]
                and protocol["r7_fold4"]["checkpoint_sha256"] ==
                    saved50["protocol"]["r7_fold4"]["checkpoint_sha256"]
                and protocol["r7_fold4"]["binding"] ==
                    saved50["protocol"]["r7_fold4"]["binding"]
                and protocol["code_sha256"] == _code_hashes())
        psha = sha(OUT / "protocol.json")
        aggregate = _read(OUT / "aggregate.json")
        require(type(aggregate) is dict and set(aggregate) == {
            "schema", "status", "protocol_sha256", "analysis", "exact_private_replay_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "completed_pending_receipt_audit"
            and aggregate["protocol_sha256"] == psha
            and aggregate["exact_private_replay_equal"] is True
            and all(aggregate[name] is expected for name, expected in FLAGS.items()))
        effect.validate_report(aggregate["analysis"])
        require(_read(OUT / "progress.json") == {
            "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
        completed = _read(OUT / "completed.json")
        require(completed == {"schema": SCHEMA + "-completed",
                              "status": "completed_pending_receipt_audit",
                              "protocol_sha256": psha,
                              "aggregate_sha256": sha(OUT / "aggregate.json"),
                              "progress_sha256": sha(OUT / "progress.json"), **FLAGS})
        result = {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
                  "protocol_sha256": psha,
                  "aggregate_sha256": sha(OUT / "aggregate.json"),
                  "progress_sha256": sha(OUT / "progress.json"),
                  "completed_sha256": sha(OUT / "completed.json"),
                  "source_receipt_sha256": dict(SOURCE_PINS),
                  "raw_source_bytes_rehashed": False, **FLAGS}
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(AUDIT, "authentication", error, audit=True)
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-after-main-review", action="store_true")
    mode.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    with quiet():
        try:
            with LOCK.open("a+b") as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with threadpool_limits(limits=2):
                    if args.audit_receipts:
                        audit_receipts()
                        status = "saved_byte_audit_passed"
                    else:
                        torch.set_num_threads(2)
                        run_after_main_review()
                        status = "completed_pending_receipt_audit"
                    ok = True
        except Exception:
            status = "closed_receipt_audit_failure" if args.audit_receipts else "closed_technical_failure"
    print(json.dumps({"status": status, **FLAGS}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
