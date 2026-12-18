"""Runner for the D103 task-balance analysis trained in cycle G. Run with --run-after-main-review, or check saved outputs with --audit-receipts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import bran_cognitive_domain_source_d99 as adapter
import bran_fatigue_grip_d80_attempt2_adapter as raw_adapter
import bran_task_balance_effect_d103 as effect
import bran_task_balance_state_d103 as attachment
import run_bran_nhanes_fatigue_d50_attempt2 as d50_manifest
import run_bran_cognitive_domain_source_d99 as source
import run_bran_cognitive_domain_d99 as prior
import run_bran_fatigue_grip_d80_attempt2 as d80
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_TASK_BALANCE_D103_ATTEMPT1"
AUDIT = ROOT / "BRAN_TASK_BALANCE_D103_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D103_FULL_STATE_TASK_BALANCE_CONTRACT.txt"
CONTRACT_SHA256 = "a1dcaa6cb23ea0a3f3895f2cbfd209957c8d2d598668fa16656ae69b8741e302"
SOURCE_CONTRACT_SHA256 = prior.SOURCE_CONTRACT_SHA256
CLINICAL_EXECUTION_ADMITTED = True
SOURCE_PINS = dict(prior.SOURCE_PINS)
SCHEMA = "bran-task-balance-d103-v1"
ERROR = "bran_task_balance_d103_failed"
MAX_GH = 25_000
PARAMETERS = {
    "fold": 4, "attachment_cycle": "G", "evaluation_cycle": "H",
    "ridge_alpha": 100, "domain_max_combined_GH": 25_000,
    "profiles": ["bran_full_state", "raw43_matched"],
    "family_comparisons": 2, "interval_percent": 97.5,
    "estimand": "G_standardized_Dsst_minus_delayed_recall_H_slopes",
    "private_passes": 2, "threads": 2,
}
CODE = tuple(sorted({
    "run_bran_task_balance_d103.py", "test_run_bran_task_balance_d103.py",
    "bran_task_balance_state_d103.py", "test_bran_task_balance_state_d103.py",
    "bran_task_balance_effect_d103.py", "test_bran_task_balance_effect_d103.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D103_FULL_STATE_TASK_BALANCE_CONTRACT.txt",
} | set(prior.CODE) | set(source.CODE) | set(d50_manifest.CODE)))
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "H_cognitive_outcome_used_for_score_fit": False,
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
    require(type(SOURCE_PINS) is dict
            and set(SOURCE_PINS) == {"protocol.json", "aggregate.json",
                                     "completed.json", "audit.json"}
            and all(_hex(value) for value in SOURCE_PINS.values()))
    require(source.verify_saved_audit()["status"] == "saved_byte_audit_passed")
    paths = {"protocol.json": source.OUT / "protocol.json",
             "aggregate.json": source.OUT / "aggregate.json",
             "completed.json": source.OUT / "completed.json",
             "audit.json": source.AUDIT / "audit.json"}
    require(all(sha(path) == SOURCE_PINS[name] for name, path in paths.items()))
    protocol = _read(paths["protocol.json"])
    aggregate = _read(paths["aggregate.json"])
    source._validate_protocol(protocol)
    require(aggregate["schema"] == source.SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == SOURCE_PINS["protocol.json"]
            and aggregate["combined_source_support"] is True
            and aggregate["exact_private_replay_equal"] is True)
    auth = {key: value for key, value in protocol.items()
            if key not in {"schema", "status", "support_policy", *source.FLAGS}}
    require(source._protocol(auth) == protocol)
    return {"pins": dict(SOURCE_PINS), "protocol": protocol, "auth": auth}


def _d50_saved_receipt() -> dict:
    require(d80.D50_OUT.is_dir() and not d80.D50_OUT.is_symlink()
            and {item.name for item in d80.D50_OUT.iterdir()} == set(d80.D50_RESULT_NAMES))
    psha = sha(d80.D50_OUT / "protocol.json")
    asha = sha(d80.D50_OUT / "aggregate.json")
    require(psha == d80.D50_PROTOCOL_SHA256 and asha == d80.D50_AGGREGATE_SHA256)
    protocol = _read(d80.D50_OUT / "protocol.json")
    aggregate = _read(d80.D50_OUT / "aggregate.json")
    completed = _read(d80.D50_OUT / "completed.json")
    manifest = protocol.get("code_sha256")
    require(type(manifest) is dict and set(manifest) == set(d50_manifest.CODE))
    for name in d50_manifest.CODE:
        relative = Path(name)
        require(type(name) is str and name != ""
                and not relative.is_absolute()
                and relative.as_posix() == name
                and all(part not in ("", ".", "..") for part in relative.parts)
                and _hex(manifest[name]))
        path = ROOT / relative
        _regular(path)
        require(path.resolve().is_relative_to(ROOT.resolve())
                and sha(path) == manifest[name])
    require(protocol["parameters"]["fold"] == 4 and protocol["r7_fold4"]["fold"] == 4
            and protocol["r7_fold4"]["binding"]["role"] == "R"
            and aggregate["source_qualification"]["status"] == "supported_source_only"
            and aggregate["effect"]["status"] == "supported"
            and completed["status"] == "authenticated_completed"
            and completed["protocol_sha256"] == psha
            and completed["aggregate_sha256"] == asha)
    return {"pins": {name: sha(d80.D50_OUT / name) for name in d80.D50_RESULT_NAMES},
            "protocol": protocol}


def _r7_model_only(saved_protocol: dict):
    """Check only the original R7 run record and the fold-four checkpoint."""
    p1, r7, terminal, fit_receipt, fold, checkpoint = d50_manifest._r7_binding()
    require(terminal == saved_protocol["r7_terminal"]
            and fit_receipt == saved_protocol["r7_fit_receipt"]
            and fold["fold"] == saved_protocol["r7_fold4"]["fold"] == 4
            and fold["checkpoint_sha256"] ==
                saved_protocol["r7_fold4"]["checkpoint_sha256"]
            and fold["binding"] == saved_protocol["r7_fold4"]["binding"]
            and fold["binding"]["transform_sha256"] ==
                saved_protocol["r7_fold4"]["transform_sha256"]
            and checkpoint.is_file() and not checkpoint.is_symlink()
            and checkpoint.stat().st_nlink == 1
            and checkpoint.stat().st_mode & 0o777 == 0o600
            and sha(checkpoint) == fold["checkpoint_sha256"])
    return r7, fold, checkpoint


def _auth(*, expected: dict | None = None) -> tuple[dict, dict]:
    require(CLINICAL_EXECUTION_ADMITTED is True
            and CONTRACT.is_file() and not CONTRACT.is_symlink()
            and sha(CONTRACT) == CONTRACT_SHA256)
    saved_source = _source_receipt()
    source_auth, source_deps = source._authenticate()
    require(source._protocol(source_auth) == saved_source["protocol"])
    saved50 = _d50_saved_receipt()
    protocol50, pins50 = saved50["protocol"], saved50["pins"]
    r7, fold, checkpoint = _r7_model_only(protocol50)
    record = {"contract_sha256": CONTRACT_SHA256,
              "source_receipt_sha256": saved_source["pins"],
              "source_protocol_sha256": SOURCE_PINS["protocol.json"],
              "source_binding": source_auth,
              "d50_receipt_sha256": pins50,
              "d50_source_binding": protocol50["source_binding"],
              "d50_legacy_binding": protocol50["legacy_binding"],
              "d50_code_sha256": protocol50["code_sha256"],
              "r7_fold4": {"fold": 4, "checkpoint_sha256": fold["checkpoint_sha256"],
                            "binding": fold["binding"]},
              "code_sha256": _code_hashes()}
    if expected is not None:
        require(record == expected)
    live = {"source_auth": source_auth, "source_deps": source_deps,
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
    source_pass: object
    source_private: object
    source_frame: object
    gh_state: object
    attachment_result: object | None
    g_inputs: object | None
    h_inputs: object | None
    effect_inputs: dict
    analysis: object
    source_report: dict

    def __repr__(self):
        return "<D103 private clinical pass withheld>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _raw43(state_result, transform) -> tuple[np.ndarray, np.ndarray]:
    import bran_nhanes_fatigue_state_d50 as state_api
    admitted = raw_adapter.admitted_indices()
    require(type(admitted) is tuple and len(admitted) == 43)
    raw = np.asarray(state_result.raw_clinical)
    mask = np.asarray(state_result.clinical_mask)
    require(raw.dtype == np.dtype(np.float64)
            and mask.dtype == np.dtype(bool)
            and raw.shape == mask.shape
            and raw.ndim == 2 and raw.shape[1] == 59)
    transformed, transformed_mask = transform.clinical(raw, mask)
    transformed = state_api._array(transformed)
    transformed_mask = state_api._array(transformed_mask)
    require(transformed.shape == raw.shape
            and transformed_mask.shape == mask.shape
            and transformed_mask.dtype == np.dtype(bool)
            and np.array_equal(transformed_mask, mask)
            and np.isfinite(transformed[transformed_mask]).all())
    selected = np.asarray(transformed[:, admitted], dtype=np.float64).copy()
    observed = np.asarray(mask[:, admitted], dtype=bool).copy()
    selected[~observed] = 0.0
    require(np.isfinite(selected).all())
    return selected, observed


def _attachment_inputs(private, gh_state, raw_values: np.ndarray,
                       raw_observed: np.ndarray, gh_idx: np.ndarray,
                       local: np.ndarray, *, discovery: bool):
    base = private.base
    selected = gh_idx[local]
    fields = {
        "values21": base.values21[selected],
        "observed21": base.observed21[selected],
        "age_years": base.age_years[selected],
        "female": base.female[selected],
        "race": base.race[selected],
        "education": base.education[selected],
        "language": base.language_code[selected],
        "pir": base.pir[selected],
        "dpq_items": base.dpq_items[selected],
        "bmi_kg_m2": base.bmi_kg_m2[selected],
        "eligible": np.ones(len(selected), dtype=bool),
        "source_weight": base.source_weight[selected],
    }
    if discovery:
        fields["dsst"] = base.dsst[selected]
        fields["delayed_recall"] = private.delayed_recall[selected]
    return attachment.prepare_input_arrays(
        fields, np.asarray(gh_state.state192[local], dtype=np.float64),
        np.asarray(raw_values[local], dtype=np.float64),
        np.asarray(raw_observed[local], dtype=bool))


def _effect_data(private, gh_idx: np.ndarray, state_result,
                 attachment_result) -> dict:
    require(type(private) is adapter.PrivateCognitiveDomainD99)
    n = len(private.base.seqn)
    fields = adapter._effect_arrays(private)
    bran = np.full(n, np.nan, dtype=np.float64)
    raw = np.full(n, np.nan, dtype=np.float64)
    available = np.zeros(n, dtype=bool)
    available[gh_idx] = np.asarray(state_result.available, dtype=bool)
    # These neutral finite values are never used for inference when the
    # attachment flag is false. They keep the exact in-memory replay well defined.
    g_mean = recall_mean = 0.0
    g_sd = recall_sd = 1.0
    attached = attachment_result is not None
    if attached:
        local_cycle = private.base.cycle_index[gh_idx]
        g_local = np.flatnonzero(local_cycle == 1)
        h_local = np.flatnonzero(local_cycle == 2)
        bran[gh_idx[g_local]] = attachment_result.g_scores.bran_score
        raw[gh_idx[g_local]] = attachment_result.g_scores.raw_score
        bran[gh_idx[h_local]] = attachment_result.h_scores.bran_score
        raw[gh_idx[h_local]] = attachment_result.h_scores.raw_score
        g_mean, recall_mean = map(float, attachment_result.fit.task_mean)
        g_sd, recall_sd = map(float, attachment_result.fit.task_scale)
    hb_slot = attachment.HEMOGLOBIN_INDEX
    hemoglobin = private.base.values21[:, hb_slot].copy()
    hemoglobin[~private.base.observed21[:, hb_slot]] = np.nan
    additions = {
        "source_supported": bool(private.combined_support),
        "hemoglobin": hemoglobin,
        "bmi": private.base.bmi_kg_m2,
        "dpq9": private.base.dpq_items,
        "observation_flags21": private.base.observed21,
        "bran_score": bran, "raw_score": raw,
        "state_available": available,
        "g_attachment_available": attached,
        "g_dsst_mean": g_mean, "g_dsst_sd": g_sd,
        "g_recall_mean": recall_mean, "g_recall_sd": recall_sd,
    }
    require(set(effect.INPUT_KEYS) <= set(fields) | set(additions))
    result = {
        key: (np.array(additions[key], copy=True) if isinstance(additions[key], np.ndarray)
              else additions[key]) if key in additions else np.array(fields[key], copy=True)
        for key in effect.INPUT_KEYS
    }
    require(set(result) == effect.INPUT_KEYS
            and np.array_equal(result["eligible"], private.joint_eligible)
            and np.array_equal(result["state_available"][gh_idx],
                               state_result.available))
    return result


def _private_pass(live: dict) -> PrivatePass:
    import bran_nhanes_fatigue_state_d50 as state_api
    from bran_nhanes_joint_labs_v1 import FIELDS

    projected = source._project(live["source_auth"], live["source_deps"])
    report, private, frame = projected.report, projected.projection, projected.frame
    adapter.validate_report(report)
    require(report["combined_support"] is True)
    base = private.base
    gh_idx = np.flatnonzero(private.joint_eligible)
    require(0 < len(gh_idx) <= MAX_GH)
    cycle = base.cycle_index[gh_idx]
    g_local = np.flatnonzero(cycle == 1)
    h_local = np.flatnonzero(cycle == 2)
    require(len(g_local) > 0 and len(h_local) > 0
            and len(g_local) + len(h_local) == len(gh_idx))
    model, transform = live["r7"].load_checkpoint(
        live["checkpoint"], live["fold"]["checkpoint_sha256"],
        live["fold"]["binding"])
    gh_state = state_api.infer(d80._encoder_arrays(
        FIELDS, base.values21[gh_idx], base.observed21[gh_idx],
        base.age_value[gh_idx], base.age_lower[gh_idx],
        base.age_upper[gh_idx], base.age_kind[gh_idx]),
        model, transform, live["fold"]["binding"]["transform_sha256"])
    require(len(gh_state.available) == len(gh_idx))
    raw_values, raw_observed = _raw43(gh_state, transform)
    g_inputs = h_inputs = attachment_result = None
    if bool(gh_state.available.all()):
        g_inputs = _attachment_inputs(private, gh_state, raw_values, raw_observed,
                                      gh_idx, g_local, discovery=True)
        h_inputs = _attachment_inputs(private, gh_state, raw_values, raw_observed,
                                      gh_idx, h_local, discovery=False)
        try:
            attachment_result = attachment.fit_and_score(g_inputs, h_inputs)
        except attachment.AttachmentUnavailable:
            attachment_result = None
    inputs = _effect_data(private, gh_idx, gh_state, attachment_result)
    analysis = effect.analyze_family(inputs)
    effect.validate_report(analysis.aggregate)
    return PrivatePass(projected, private, frame, gh_state, attachment_result,
                       g_inputs, h_inputs, inputs, analysis, report)


def _exact(left, right) -> bool:
    if type(left) is not type(right):
        return False
    if type(left) is np.ndarray:
        return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()
    if is_dataclass(left):
        return all(_exact(getattr(left, field.name), getattr(right, field.name))
                   for field in fields(left))
    if isinstance(left, Mapping):
        return (isinstance(right, Mapping) and tuple(left) == tuple(right)
                and all(_exact(left[key], right[key]) for key in left))
    if type(left) in (tuple, list):
        return len(left) == len(right) and all(_exact(a, b) for a, b in zip(left, right))
    if type(left) is SimpleNamespace:
        return _exact(vars(left), vars(right))
    return bool(left == right)


def _private_equal(left: PrivatePass, right: PrivatePass) -> bool:
    import bran_nhanes_fatigue_state_d50 as state_api
    require(type(left) is type(right) is PrivatePass)
    attachments_equal = ((left.attachment_result is None
                          and right.attachment_result is None)
                         or (left.attachment_result is not None
                             and right.attachment_result is not None
                             and attachment.private_equal(left.attachment_result,
                                                          right.attachment_result)))
    return bool(source._private_equal(left.source_pass, right.source_pass)
                and adapter.private_equal(left.source_private, right.source_private)
                and state_api.private_equal(left.gh_state, right.gh_state)
                and _exact(left.gh_state, right.gh_state)
                and attachments_equal
                and _exact(left.g_inputs, right.g_inputs)
                and _exact(left.h_inputs, right.h_inputs)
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
        second = _private_pass(live)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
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


def _saved_audit_expected() -> dict:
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
                and protocol["source_binding"] == saved_source["auth"]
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
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
                  "protocol_sha256": psha,
                  "aggregate_sha256": sha(OUT / "aggregate.json"),
                  "progress_sha256": sha(OUT / "progress.json"),
                  "completed_sha256": sha(OUT / "completed.json"),
                  "source_receipt_sha256": dict(SOURCE_PINS),
                  "raw_source_bytes_rehashed": False, **FLAGS}


def verify_saved_audit() -> dict:
    require(AUDIT.is_dir() and not AUDIT.is_symlink()
            and {part.name for part in AUDIT.iterdir()} == {"audit.json"})
    require(_read(AUDIT / "audit.json") == _saved_audit_expected())
    return {"status": "saved_byte_audit_passed", **FLAGS}


def audit_receipts() -> dict:
    require(CLINICAL_EXECUTION_ADMITTED is True)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = _saved_audit_expected()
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
