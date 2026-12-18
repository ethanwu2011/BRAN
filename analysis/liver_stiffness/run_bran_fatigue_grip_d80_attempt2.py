"""D80 analysis of the fatigue profile against measured grip strength (attempt 2).

Nothing runs on import. Run with --run-after-main-review, or check saved
outputs with --audit-receipts. Source projection, fold-four inference, score
reconstruction and effect estimation all run under the heavy-job lock with
library output silenced.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, fields
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

import bran_fatigue_grip_effect_d80 as effect
import bran_fatigue_grip_scores_d80 as scores_api
import bran_fatigue_grip_d80_attempt2_adapter as raw_adapter


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_FATIGUE_GRIP_D80_ATTEMPT2"
ATTEMPT1 = ROOT / "BRAN_FATIGUE_GRIP_D80_ATTEMPT1"
LOCK = Path("/private/tmp/bran_retinal_extraction_v1.lock")
DESIGN = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06" / "D80_EFFECT_CONTRACT.txt"
D79_OUT = ROOT / "BRAN_FATIGUE_GRIP_SOURCE_D79_ATTEMPT1"
D79_AUDIT = ROOT / "BRAN_FATIGUE_GRIP_SOURCE_D79_AUDIT" / "audit.json"
D50_OUT = ROOT / "BRAN_NHANES_FATIGUE_D50_ATTEMPT2"
SCHEMA = "bran-fatigue-grip-d80-runner-v2"
ERROR = "bran_fatigue_grip_d80_attempt2_runner_failed"
ATTEMPT1_RUNNER_SHA256 = "7c55ecbc5d653373b812a91367df57751062b18ef28f648feadb7fdfa2234019"
ATTEMPT1_TEST_SHA256 = "a16d688730158471b6dab612098dea8528f1fafd1ce8b82837905c6304c92126"
ATTEMPT1_PROTOCOL_SHA256 = "655a205c86386c874110110366acfc8122345f59b3b0d92d61cbb3405e65d281"
ATTEMPT1_PROGRESS_SHA256 = "3b7c6aa7c60c46699bda15294fe317cd4c1238563fe8333f6153dce89f11039e"
ATTEMPT1_FAILURE_SHA256 = "02ae08232e0a9949cd5d70a0556cf5948a3835db7c6a2a82d3b8f189060789cd"
D50_PROTOCOL_SHA256 = "3a38ff13aacc71585573ac9756659ad4515cf802e8e4f669241556992da73c8a"
D50_AGGREGATE_SHA256 = "200d720d44f05479b278a45ccf5c955bdb4a0792509e25b2441ba517a29b2b59"
REPLAY_RTOL = 1e-10
REPLAY_ATOL = 1e-12
MAX_D = 25_000
MAX_G = 25_000
MAX_H = 25_000
MAX_GH = 25_000
PHASES = ("authentication", "protocol", "first_projection", "second_projection",
          "private_replay", "post_authentication", "aggregate", "completed")
FLAGS = {
    "patient_rows_or_identifiers_emitted": False,
    "scores_predictions_or_states_emitted": False,
    "bootstrap_draws_emitted": False,
    "encoder_retrained": False,
    "original_D_readout_reconstruction_required": True,
    "G_or_H_readout_fit": False,
    "G_or_H_outcome_used_for_score_fit": False,
    "clinical_causality_claimed": False,
    "untouched_external_validation_claimed": False,
}
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "RuntimeError",
                           "OSError", "MemoryError", "PermissionError",
                           "FileNotFoundError", "UnicodeError", "IndexError",
                           "OverflowError", "AssertionError", "AttributeError"})
CODE = (
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D80_EFFECT_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D80_ATTEMPT1_TECHNICAL_CAUSE.txt",
    "run_bran_fatigue_grip_d80.py",
    "test_run_bran_fatigue_grip_d80.py",
    "run_bran_fatigue_grip_d80_attempt2.py",
    "bran_fatigue_grip_d80_attempt2_adapter.py",
    "test_run_bran_fatigue_grip_d80_attempt2.py",
    "bran_fatigue_grip_scores_d80.py",
    "test_bran_fatigue_grip_scores_d80.py",
    "bran_fatigue_grip_effect_d80.py",
    "test_bran_fatigue_grip_effect_d80.py",
    "bran_nhanes_fatigue_state_d50.py",
    "bran_joint_lab_cache_v1.py",
    "bran_joint_lab_task_contract_v1.py",
    "bran_knhanes_input_kernel_v1.py",
    "bran_multisource_age_v2.py",
    "bran_multisource_batches_v2.py",
    "bran_r7_fixed_state_p1.py",
    "bran_robust_clinical_r7.py",
    "bran_v5_state_routes.py",
    "bran_platelet_course_d12.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_survey.py",
    "run_bran_multisource_retinal_features_v2.py",
)
D50_CODE_NAMES = (
    "run_bran_nhanes_fatigue_d50_attempt2.py",
    "bran_nhanes_fatigue_effect_d50.py",
    "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_nhanes_fatigue_state_d50.py",
)
D79_RESULT_NAMES = ("protocol.json", "aggregate.json", "progress.json", "completed.json")
D50_RESULT_NAMES = ("protocol.json", "progress.json", "aggregate.json", "completed.json")


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, limit: int = 5_000_000) -> dict:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_mode & 0o777 in (0o600, 0o644)
            and path.stat().st_size <= limit)

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    with path.open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=unique_pairs,
                           parse_constant=lambda _value: require(False))
    require(type(result) is dict)
    return result


def _write(out: Path, name: str, value: dict) -> None:
    require(name in {"protocol.json", "progress.next.json", "aggregate.json",
                     "completed.json", "failure.json", "audit.json",
                     "audit_failure.json"}
            and out.is_dir() and not out.is_symlink())
    path = out / name
    require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False,
                  separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _progress(out: Path, phase: str, status: str = "running") -> None:
    require(phase in PHASES and status in {"running", "completed", "failed"})
    _write(out, "progress.next.json", {
        "schema": SCHEMA + "-progress", "phase": phase, "status": status, **FLAGS})
    os.replace(out / "progress.next.json", out / "progress.json")


@contextmanager
def _quiet_fds():
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        with open(os.devnull, "w", encoding="utf-8") as sink:
            old_out, old_err = sys.stdout, sys.stderr
            sys.stdout = sys.stderr = sink
            try:
                yield
            finally:
                sys.stdout, sys.stderr = old_out, old_err
    finally:
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        os.close(devnull)


def _code_sites(error: BaseException) -> list[dict]:
    sites, seen = [], set()
    current = error
    for _ in range(8):
        if current is None:
            break
        tb = current.__traceback__
        frames = []
        while tb is not None:
            file = Path(tb.tb_frame.f_code.co_filename)
            if file.name in {Path(name).name for name in CODE} and file.parent == ROOT:
                frames.append({"file": file.name, "line": int(tb.tb_lineno)})
            tb = tb.tb_next
        for item in frames[-2:]:
            key = item["file"], item["line"]
            if key not in seen:
                seen.add(key)
                sites.append(item)
        current = current.__cause__ or current.__context__
    return sites[-8:]


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = ROOT / name
        require(path.is_file() and not path.is_symlink())
        result[name] = _sha(path)
    return result


def _runtime_versions() -> dict[str, str]:
    return {
        "python": sys.version.split()[0], "numpy": np.__version__,
        "scipy": importlib.metadata.version("scipy"),
        "sklearn": importlib.metadata.version("scikit-learn"),
        "torch": importlib.metadata.version("torch"),
        "pandas": importlib.metadata.version("pandas"),
    }


def _attempt1_failure_binding() -> dict[str, str]:
    require(ATTEMPT1.is_dir() and not ATTEMPT1.is_symlink()
            and {item.name for item in ATTEMPT1.iterdir()} == {
                "protocol.json", "progress.json", "failure.json"}
            and _sha(ROOT / "run_bran_fatigue_grip_d80.py") ==
                ATTEMPT1_RUNNER_SHA256
            and _sha(ROOT / "test_run_bran_fatigue_grip_d80.py") ==
                ATTEMPT1_TEST_SHA256)
    pins = {name: _sha(ATTEMPT1 / name) for name in (
        "protocol.json", "progress.json", "failure.json")}
    require(pins == {
        "protocol.json": ATTEMPT1_PROTOCOL_SHA256,
        "progress.json": ATTEMPT1_PROGRESS_SHA256,
        "failure.json": ATTEMPT1_FAILURE_SHA256,
    })
    protocol = _read_json(ATTEMPT1 / "protocol.json")
    progress = _read_json(ATTEMPT1 / "progress.json", 20_000)
    failure = _read_json(ATTEMPT1 / "failure.json", 20_000)
    old_code = protocol.get("code_sha256")
    require(type(old_code) is dict and set(old_code).issubset(set(CODE))
            and all(_sha(ROOT / name) == digest
                    for name, digest in old_code.items())
            and old_code.get("run_bran_fatigue_grip_d80.py") ==
                ATTEMPT1_RUNNER_SHA256
            and old_code.get("test_run_bran_fatigue_grip_d80.py") ==
                ATTEMPT1_TEST_SHA256
            and protocol.get("schema") == "bran-fatigue-grip-d80-runner-v1-protocol"
            and progress.get("status") == "failed"
            and progress.get("phase") == "first_projection"
            and failure.get("status") == "closed_technical_failure"
            and failure.get("error_class") == "IndexError"
            and failure.get("phase") == "first_projection"
            and {"file": "run_bran_fatigue_grip_d80.py", "line": 515}
                in failure.get("code_sites", []))
    return pins


def _load_d79_receipt():
    """Check the hashes of the completed D79 run and audit records without reading sources."""
    import run_bran_fatigue_grip_source_d79 as d79

    adapter = d79._dependencies(ROOT)[2]
    protocol, aggregate, progress, completed = d79._validate_saved_terminal(
        D79_OUT, adapter)
    audit = _read_json(D79_AUDIT, 20_000)
    protocol_sha = _sha(D79_OUT / "protocol.json")
    aggregate_sha = _sha(D79_OUT / "aggregate.json")
    completed_sha = _sha(D79_OUT / "completed.json")
    require(audit == {
        "schema": d79.SCHEMA,
        "status": "saved_receipt_audit_passed",
        "protocol_sha256": protocol_sha,
        "aggregate_sha256": aggregate_sha,
        "completed_sha256": completed_sha,
        "source_bytes_rehashed": False,
        "fresh_source_authentication_performed": False,
        "patient_level_output_emitted": False,
    })
    require(aggregate["source_support"]["combined_support"] is True
            and aggregate["status"] == "supported_source_only"
            and completed["status"] == "completed")
    return d79, adapter, protocol, aggregate, audit, {
        name: _sha(D79_OUT / name) for name in D79_RESULT_NAMES
    }, _sha(D79_AUDIT)


def _load_d50_receipt():
    """Check only the completed D50 metadata, the fixed source hashes and the checkpoint."""
    import run_bran_nhanes_fatigue_d50_attempt2 as d50

    receipt = d50.authenticate_receipts()
    protocol = d50._read_json(D50_OUT / "protocol.json")
    aggregate = d50._read_json(D50_OUT / "aggregate.json")
    d50._validate_result(aggregate)
    pins = {name: _sha(D50_OUT / name) for name in D50_RESULT_NAMES}
    require(receipt["status"] == "authenticated_completed"
            and receipt["protocol_sha256"] == D50_PROTOCOL_SHA256
            and receipt["aggregate_sha256"] == D50_AGGREGATE_SHA256
            and pins["protocol.json"] == D50_PROTOCOL_SHA256
            and pins["aggregate.json"] == D50_AGGREGATE_SHA256
            and protocol["parameters"]["fold"] == 4
            and protocol["r7_fold4"]["fold"] == 4
            and protocol["r7_fold4"]["binding"]["role"] == "R"
            and aggregate["source_qualification"]["status"] ==
                "supported_source_only"
            and aggregate["effect"]["status"] == "supported")
    source_api, metadata, source_binding, legacy_binding = d50._source_metadata()
    p1, r7, terminal, fit_receipt, fold, checkpoint_path = d50._r7_binding()
    require(source_binding == protocol["source_binding"]
            and fold["fold"] == protocol["r7_fold4"]["fold"]
            and fold["checkpoint_sha256"] == protocol["r7_fold4"]["checkpoint_sha256"]
            and fold["binding"] == protocol["r7_fold4"]["binding"]
            and fold["binding"]["transform_sha256"] ==
                protocol["r7_fold4"]["transform_sha256"]
            and terminal == protocol["r7_terminal"]
            and fit_receipt == protocol["r7_fit_receipt"]
            and checkpoint_path.is_file() and not checkpoint_path.is_symlink()
            and checkpoint_path.stat().st_nlink == 1
            and checkpoint_path.stat().st_mode & 0o777 == 0o600
            and _sha(checkpoint_path) == fold["checkpoint_sha256"])
    return d50, source_api, metadata, source_binding, legacy_binding, receipt, protocol, aggregate, pins, p1, r7, terminal, fit_receipt, fold, checkpoint_path


def _preflight():
    attempt1 = _attempt1_failure_binding()
    d79 = _load_d79_receipt()
    d50 = _load_d50_receipt()
    d79_runner, adapter, protocol, aggregate, audit, pins, audit_pin = d79
    d50_runner, source_api, metadata, source_binding, legacy_binding, receipt, protocol50, aggregate50, pins50, p1, r7, terminal, fit_receipt, fold, checkpoint = d50
    deps = d79_runner._dependencies(ROOT)
    d79_binding = d79_runner._authenticate(
        ROOT, initial_specs=protocol["source_files"],
        expected_code=protocol["code_sha256"])
    require(d79_binding["source_files"] == protocol["source_files"]
            and d79_binding["code_sha256"] == protocol["code_sha256"]
            and d79_binding["parent_protocol_sha256"] ==
                protocol["parents"]["f6x_attempt2_protocol_sha256"]
            and d79_binding["parent_aggregate_sha256"] ==
                protocol["parents"]["f6x_attempt2_aggregate_sha256"])
    params = {
        "D_score_fit": "original_D50_D_only_alpha100_three_Ridge_readouts",
        "heldout_groups": ["NHANES_2011_2012_G", "NHANES_2013_2014_H"],
        "fold": 4,
        "threads": 2,
        "private_passes": 2,
        "domain_max_D_and_combined_GH": 25_000,
        "replay_rtol": REPLAY_RTOL,
        "replay_atol": REPLAY_ATOL,
        "effect_family_size": 4,
        "effect_interval_percent": 98.75,
    }
    return {
        "attempt1_failure_sha256": attempt1,
        "d79_runner": d79_runner, "d79_adapter": adapter,
        "d79_dependencies": deps, "d79_protocol": protocol,
        "d79_aggregate": aggregate, "d79_audit": audit,
        "d79_binding": d79_binding, "d79_receipt_hashes": pins,
        "d79_audit_sha256": audit_pin,
        "d50_runner": d50_runner, "d50_source_api": source_api,
        "d50_metadata": metadata, "d50_source_binding": source_binding,
        "d50_legacy_binding": legacy_binding, "d50_receipt": receipt,
        "d50_protocol": protocol50, "d50_aggregate": aggregate50,
        "d50_receipt_hashes": pins50, "p1": p1, "r7": r7,
        "r7_terminal": terminal, "r7_fit_receipt": fit_receipt,
        "fold": fold, "checkpoint_path": checkpoint,
        "parameters": params,
        "code_sha256": _code_hashes(), "runtime_versions": _runtime_versions(),
    }


def _protocol(binding):
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_private_projection",
        "design_sha256": _sha(DESIGN),
        "attempt1_failure_sha256": dict(binding["attempt1_failure_sha256"]),
        "parameters": dict(binding["parameters"]),
        "code_sha256": dict(binding["code_sha256"]),
        "runtime_versions": dict(binding["runtime_versions"]),
        "d79_receipt_sha256": dict(binding["d79_receipt_hashes"]),
        "d79_audit_sha256": binding["d79_audit_sha256"],
        "d79_source_files": dict(binding["d79_protocol"]["source_files"]),
        "d79_code_sha256": dict(binding["d79_protocol"]["code_sha256"]),
        "d79_parents": dict(binding["d79_protocol"]["parents"]),
        "d50_receipt_sha256": dict(binding["d50_receipt_hashes"]),
        "d50_protocol_sha256": binding["d50_receipt"]["protocol_sha256"],
        "d50_aggregate_sha256": binding["d50_receipt"]["aggregate_sha256"],
        "d50_source_binding": dict(binding["d50_source_binding"]),
        "d50_legacy_binding": dict(binding["d50_legacy_binding"]),
        "d50_code_sha256": dict(binding["d50_protocol"]["code_sha256"]),
        "r7_fold4": {"fold": 4,
                      "checkpoint_sha256": binding["fold"]["checkpoint_sha256"],
                      "binding": dict(binding["fold"]["binding"])},
        "patient_level_output_emitted": False,
        **FLAGS,
    }


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD80Pass:
    d79_private: object
    gh_frame: object
    d50_private: object
    d_state: object | None
    gh_state: object | None
    score_preparation: object | None
    effect_inputs: dict
    report: dict

    def __repr__(self):
        return "<PrivateD80Pass withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _encoder_arrays(field_names, values, observed, age_value, age_lower,
                    age_upper, age_kind):
    return {
        "field_names": tuple(field_names),
        "values": np.asarray(values, dtype=np.float64),
        "observed": np.asarray(observed, dtype=bool),
        "age_value": np.asarray(age_value, dtype=np.float64),
        "age_lower": np.asarray(age_lower, dtype=np.float64),
        "age_upper": np.asarray(age_upper, dtype=np.float64),
        "age_kind": np.asarray(age_kind, dtype=np.int64),
    }


def _effect_data(private, frame, score_obj, scored_rows, source_supported):
    n = len(private.seqn)
    scored_rows = np.asarray(scored_rows, dtype=np.int64)
    require(scored_rows.ndim == 1 and np.all((scored_rows >= 0) & (scored_rows < n))
            and np.all(np.diff(scored_rows) > 0)
            and np.all(private.eligible[scored_rows]))
    if score_obj is not None:
        require(len(score_obj.heldout_index) == len(scored_rows)
                and np.array_equal(score_obj.heldout_index,
                                   np.arange(score_obj.discovery_index.size,
                                             score_obj.discovery_index.size + len(scored_rows))))
    else:
        require(len(scored_rows) == 0)
    bran = np.full(n, np.nan, dtype=np.float64)
    raw = np.full(n, np.nan, dtype=np.float64)
    nuisance_width = (score_obj.nuisance.shape[1] if score_obj is not None else 1)
    nuisance = np.full((n, nuisance_width), np.nan, dtype=np.float64)
    if score_obj is not None:
        bran[scored_rows] = score_obj.bran_score[score_obj.heldout_index]
        raw[scored_rows] = score_obj.raw_score[score_obj.heldout_index]
        nuisance[scored_rows] = score_obj.nuisance[score_obj.heldout_index]
    if nuisance_width == 1:
        nuisance[:, 0] = 1.0
    inputs = {
        "cycle": np.asarray(private.cycle_index, dtype=np.int8),
        "eligible": np.asarray(private.eligible, dtype=bool),
        "grip_kg": np.asarray(private.grip_kg, dtype=np.float64),
        "dpq040": np.asarray(private.target, dtype=np.float64),
        "original_nuisance": nuisance,
        "height_cm": np.asarray(private.height_cm, dtype=np.float64),
        "age_years": np.asarray(frame.age_years, dtype=np.float64),
        "female": np.asarray(frame.female, dtype=np.float64),
        "bran_score": bran,
        "raw_score": raw,
        "weights": np.asarray(private.source_weight, dtype=np.float64),
        "design_index": np.asarray(private.design_index, dtype=np.int64),
        "roster_cycle": np.asarray(private.roster_cycle, dtype=np.int8),
        "roster_stratum": np.asarray(private.roster_stratum, dtype=np.int64),
        "roster_psu": np.asarray(private.roster_psu, dtype=np.int64),
        "source_supported": bool(source_supported),
    }
    return inputs


def _validate_gh_alignment(private, frame):
    from bran_nhanes_joint_labs_v1 import FIELDS

    n = len(private.seqn)
    assigned = private.design_index >= 0
    require(frame.name == "nhanes_2011_2014_d79"
            and len(frame.seqn) == n
            and np.array_equal(private.seqn, frame.seqn)
            and np.array_equal(private.cycle_index, frame.cycle_index)
            and np.array_equal(private.design_index, frame.design_index)
            and np.array_equal(private.source_weight, frame.weight, equal_nan=True)
            and np.array_equal(private.roster_stratum, frame.design_stratum)
            and np.array_equal(private.roster_psu, frame.design_psu)
            and len(private.roster_seqn) == len(private.roster_cycle)
            and len(private.roster_weight) == len(private.roster_cycle)
            and np.array_equal(private.roster_cycle[private.design_index[assigned]],
                               private.cycle_index[assigned])
            and np.array_equal(private.roster_seqn[private.design_index[assigned]],
                               private.seqn[assigned])
            and np.array_equal(private.roster_weight[private.design_index[assigned]],
                               private.source_weight[assigned])
            and frame.values21.shape == frame.observed21.shape == (n, len(FIELDS))
            and frame.observed21.dtype == np.dtype(bool)
            and len(set(zip(private.cycle_index.tolist(),
                            private.seqn.tolist()))) == n)


def _prepare_scores_or_none(*args):
    try:
        return scores_api.prepare_grip_scores(*args)
    except scores_api.ScoreScaleUnavailable:
        return None


def _private_pass(binding, positional: bool = False) -> PrivateD80Pass:
    import bran_nhanes_fatigue_state_d50 as state_api

    admitted_indices = raw_adapter.admitted_indices()

    d79_runner = binding["d79_runner"]
    d79_report, d79_private, gh_frame = d79_runner._project_pass(
        binding["d79_binding"]["source_files"], binding["d79_dependencies"])
    binding["d79_adapter"].validate_report(d79_report)
    _validate_gh_alignment(d79_private, gh_frame)

    d50_source = binding["d50_source_api"].project(
        binding["d50_metadata"], positional=positional)
    from bran_nhanes_joint_labs_v1 import FIELDS
    require(tuple(d50_source.field_names) == tuple(FIELDS)
            and d50_source.values.shape == d50_source.observed.shape
            and d50_source.values.shape[1] == len(FIELDS))

    d_idx = np.flatnonzero(d50_source.domain & (d50_source.cycle == 0))
    gh_idx = np.flatnonzero(d79_private.eligible)
    require(0 < len(d_idx) <= MAX_D and len(gh_idx) <= MAX_GH
            and len(d50_source.domain) == len(d50_source.person_keys)
            and len(set(d50_source.person_keys)) == len(d50_source.person_keys)
            and len(admitted_indices) == 43)
    cycle_counts = {cycle: int(np.count_nonzero(
        d79_private.eligible & (d79_private.cycle_index == cycle)))
        for cycle in (1, 2)}
    require(cycle_counts[1] <= MAX_G and cycle_counts[2] <= MAX_H)

    model, transform = binding["r7"].load_checkpoint(
        binding["checkpoint_path"], binding["fold"]["checkpoint_sha256"],
        binding["fold"]["binding"])
    transform_sha = binding["fold"]["binding"]["transform_sha256"]
    d_state = state_api.infer(_encoder_arrays(
        d50_source.field_names, d50_source.values[d_idx],
        d50_source.observed[d_idx], d50_source.age_value[d_idx],
        d50_source.age_lower[d_idx], d50_source.age_upper[d_idx],
        d50_source.age_kind[d_idx]), model, transform, transform_sha)
    require(len(d_state.available) == len(d_idx))

    gh_state = state_api.infer(_encoder_arrays(
        d50_source.field_names, gh_frame.values21[gh_idx],
        gh_frame.observed21[gh_idx], gh_frame.age_value[gh_idx],
        gh_frame.age_lower[gh_idx], gh_frame.age_upper[gh_idx],
        gh_frame.age_kind[gh_idx]), model, transform, transform_sha)
    require(len(gh_state.available) == len(gh_idx))
    gh_score_idx = gh_idx[gh_state.available]
    score_preparation = None
    if bool(d_state.available.all()) and len(gh_score_idx) > 0:
        d_raw = d_state.raw_clinical[:, admitted_indices]
        d_mask = d_state.clinical_mask[:, admitted_indices]
        gh_local = np.flatnonzero(gh_state.available)
        gh_raw = gh_state.raw_clinical[gh_local][:, admitted_indices]
        gh_mask = gh_state.clinical_mask[gh_local][:, admitted_indices]
        raw_values = np.concatenate((d_raw, gh_raw), axis=0).astype(np.float64)
        raw_observed = np.concatenate((d_mask, gh_mask), axis=0).astype(bool)
        fraction = raw_observed.mean(axis=1).astype(np.float64)
        # G/H response categories never enter this score-preparation call.
        female_code = np.where(gh_frame.female[gh_score_idx] == 1, 2, 1).astype(np.int8)
        comp = np.concatenate((d50_source.companion[d_idx],
                               d79_private.companion[gh_score_idx])).astype(np.float64)
        # G/H hemoglobin is obtained from the same D2R physiological frame.
        hemoglobin_col = FIELDS.index("hemoglobin")
        gh_hb = gh_frame.values21[gh_score_idx, hemoglobin_col]
        gh_hb = np.where(gh_frame.observed21[gh_score_idx, hemoglobin_col],
                         gh_hb, np.nan)
        hb = np.concatenate((d50_source.hemoglobin[d_idx], gh_hb)).astype(np.float64)
        bmi = np.concatenate((d50_source.bmi[d_idx],
                              d79_private.bmi_kg_m2[gh_score_idx])).astype(np.float64)
        age = np.concatenate((d50_source.age_bound[d_idx],
                              gh_frame.age_years[gh_score_idx])).astype(np.float64)
        censored = np.concatenate((d50_source.age_censored[d_idx],
                                   np.zeros(len(gh_score_idx), dtype=bool)))
        sex = np.concatenate((d50_source.sex[d_idx], female_code)).astype(np.int8)
        weight = np.concatenate((d50_source.weights[d_idx],
                                 d79_private.source_weight[gh_score_idx])).astype(np.float64)
        state_values = np.concatenate((d_state.state192,
                                       gh_state.state192[gh_local]), axis=0)
        m = len(d_idx) + len(gh_score_idx)
        discovery = np.zeros(m, dtype=bool)
        discovery[:len(d_idx)] = True
        heldout = ~discovery
        discovery_target = np.full(m, np.nan, dtype=np.float64)
        discovery_target[:len(d_idx)] = d50_source.discovery_target[d_idx]
        score_preparation = _prepare_scores_or_none(
            type("Frame", (), {"state192": state_values,
                               "available": np.ones(m, dtype=bool)})(),
            comp, hb, bmi, age, censored, sex, fraction, weight, discovery,
            heldout, raw_values, raw_observed, discovery_target)
        if score_preparation is not None:
            require(len(score_preparation.heldout_index) == len(gh_score_idx))

    scored_rows = gh_score_idx if score_preparation is not None else np.empty(0, np.int64)
    effect_inputs = _effect_data(
        d79_private, gh_frame, score_preparation, scored_rows,
        d79_report["combined_support"] is True)
    report = effect.analyze_family(**effect_inputs)
    effect.validate_report(report)
    return PrivateD80Pass(d79_private, gh_frame, d50_source, d_state,
                          gh_state, score_preparation, effect_inputs, report)


def _array_equal(left, right):
    return (type(left) is type(right) is np.ndarray
            and left.dtype == right.dtype and left.shape == right.shape
            and np.array_equal(left, right, equal_nan=True))


def private_equal(left, right, d79_adapter, d50_source_api,
                  state_api) -> bool:
    if type(left) is not PrivateD80Pass or type(right) is not PrivateD80Pass:
        return False
    try:
        if not d79_adapter.private_equal(left.d79_private, right.d79_private):
            return False
        if not _frame_equal(left.gh_frame, right.gh_frame):
            return False
        if not d50_source_api.private_equal(left.d50_private, right.d50_private):
            return False
        if not state_api.private_equal(left.d_state, right.d_state):
            return False
        if not state_api.private_equal(left.gh_state, right.gh_state):
            return False
        if (left.score_preparation is None) != (right.score_preparation is None):
            return False
        if (left.score_preparation is not None and not scores_api.private_equal(
                left.score_preparation, right.score_preparation)):
            return False
        if set(left.effect_inputs) != set(right.effect_inputs):
            return False
        for key in left.effect_inputs:
            a, b = left.effect_inputs[key], right.effect_inputs[key]
            if isinstance(a, np.ndarray):
                if not _array_equal(a, b):
                    return False
            elif a != b:
                return False
        return left.report == right.report
    except Exception:
        return False


def _frame_equal(left, right):
    from dataclasses import is_dataclass

    if type(left) is not type(right) or not is_dataclass(left):
        return False
    for field in fields(left):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if isinstance(a, np.ndarray):
            if not _array_equal(a, b):
                return False
        elif a != b:
            return False
    return True


def _result(report, protocol_sha, readouts_reconstructed):
    require(type(readouts_reconstructed) is bool)
    return {"schema": SCHEMA + "-aggregate", "status": "completed",
            "protocol_sha256": protocol_sha, "effects": report,
            "independent_private_reconstruction": True,
            "original_D_readouts_reconstructed": readouts_reconstructed,
            "D79_source_supported": True, **FLAGS}


def _validate_protocol(value):
    require(type(value) is dict and value.get("schema") == SCHEMA + "-protocol"
            and value.get("status") == "frozen_before_private_projection"
            and value.get("design_sha256") == _sha(DESIGN)
            and value.get("attempt1_failure_sha256") ==
                _attempt1_failure_binding()
            and value.get("code_sha256") == _code_hashes()
            and value.get("runtime_versions") == _runtime_versions()
            and value.get("parameters") == {
                "D_score_fit": "original_D50_D_only_alpha100_three_Ridge_readouts",
                "heldout_groups": ["NHANES_2011_2012_G", "NHANES_2013_2014_H"],
                "fold": 4, "threads": 2, "private_passes": 2,
                "domain_max_D_and_combined_GH": 25_000,
                "replay_rtol": REPLAY_RTOL, "replay_atol": REPLAY_ATOL,
                "effect_family_size": 4, "effect_interval_percent": 98.75}
            and value.get("patient_level_output_emitted") is False
            and all(value.get(key) is item for key, item in FLAGS.items()))


def _validate_aggregate(value, protocol_sha):
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "effects",
        "independent_private_reconstruction", "original_D_readouts_reconstructed",
        "D79_source_supported", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "completed"
        and value["protocol_sha256"] == protocol_sha
        and value["independent_private_reconstruction"] is True
        and type(value["original_D_readouts_reconstructed"]) is bool
        and value["D79_source_supported"] is True
        and all(value[key] is item for key, item in FLAGS.items()))
    effect.validate_report(value["effects"])
    if not value["original_D_readouts_reconstructed"]:
        require(all(item["status"] == "unsupported"
                    for item in value["effects"]["effects"].values()))


def _verify_d79_current(binding):
    runner = binding["d79_runner"]
    current = runner._authenticate(
        ROOT, initial_specs=binding["d79_protocol"]["source_files"],
        expected_code=binding["d79_protocol"]["code_sha256"])
    require(current == binding["d79_binding"])


def _verify_d50_current(binding):
    d50 = binding["d50_runner"]
    receipt = d50.authenticate_receipts()
    protocol = d50._read_json(D50_OUT / "protocol.json")
    pins = {name: _sha(D50_OUT / name) for name in D50_RESULT_NAMES}
    require(receipt == binding["d50_receipt"]
            and pins == binding["d50_receipt_hashes"]
            and protocol["source_binding"] == binding["d50_source_binding"]
            and d50.code_hashes() == binding["d50_protocol"]["code_sha256"])


def _audit_parent_receipts(protocol):
    require(protocol["attempt1_failure_sha256"] == _attempt1_failure_binding())
    require({name: _sha(D79_OUT / name) for name in D79_RESULT_NAMES}
            == protocol["d79_receipt_sha256"]
            and _sha(D79_AUDIT) == protocol["d79_audit_sha256"]
            and {name: _sha(D50_OUT / name) for name in D50_RESULT_NAMES}
            == protocol["d50_receipt_sha256"])
    d79_protocol = _read_json(D79_OUT / "protocol.json")
    d79_aggregate = _read_json(D79_OUT / "aggregate.json")
    d79_audit = _read_json(D79_AUDIT, 20_000)
    require(d79_protocol["code_sha256"] == protocol["d79_code_sha256"]
            and d79_protocol["source_files"] == protocol["d79_source_files"]
            and d79_protocol["parents"] == protocol["d79_parents"]
            and d79_aggregate["source_support"]["combined_support"] is True
            and d79_audit["status"] == "saved_receipt_audit_passed")
    d50_protocol = _read_json(D50_OUT / "protocol.json")
    require(d50_protocol["code_sha256"] == protocol["d50_code_sha256"]
            and d50_protocol["source_binding"] == protocol["d50_source_binding"]
            and d50_protocol["r7_fold4"]["fold"] == 4
            and d50_protocol["r7_fold4"]["binding"] == protocol["r7_fold4"]["binding"])


def authenticate_receipts(*, out: Path = OUT) -> dict:
    out = Path(out)
    names = {item.name for item in out.iterdir()} if out.is_dir() else set()
    require(out.is_dir() and not out.is_symlink()
            and out.stat().st_mode & 0o777 == 0o700
            and names in ({"protocol.json", "progress.json", "aggregate.json",
                           "completed.json"},
                          {"protocol.json", "progress.json", "aggregate.json",
                           "completed.json", "audit.json"}))
    protocol = _read_json(out / "protocol.json")
    _validate_protocol(protocol)
    _audit_parent_receipts(protocol)
    protocol_sha, aggregate_sha = _sha(out / "protocol.json"), _sha(out / "aggregate.json")
    aggregate = _read_json(out / "aggregate.json")
    _validate_aggregate(aggregate, protocol_sha)
    progress = _read_json(out / "progress.json", 20_000)
    completed = _read_json(out / "completed.json", 20_000)
    require(progress == {"schema": SCHEMA + "-progress", "phase": "completed",
                         "status": "completed", **FLAGS}
            and completed == {"schema": SCHEMA + "-completed",
                              "status": "completed_pending_receipt_audit",
                              "protocol_sha256": protocol_sha,
                              "aggregate_sha256": aggregate_sha, **FLAGS})
    receipt = {"schema": SCHEMA + "-audit", "status": "authenticated_completed",
               "protocol_sha256": protocol_sha, "aggregate_sha256": aggregate_sha,
               "D79_source_reloaded": False, "D50_source_reloaded": False,
               "patient_level_output_emitted": False, **FLAGS}
    if "audit.json" in names:
        require(_read_json(out / "audit.json", 20_000) == receipt)
    return receipt


def audit_receipts(*, out: Path = OUT) -> dict:
    out = Path(out)
    receipt = authenticate_receipts(out=out)
    path = out / "audit.json"
    if path.exists() or path.is_symlink():
        require(_read_json(path, 20_000) == receipt)
    else:
        _write(out, "audit.json", receipt)
    return {"status": "receipt_audit_passed", **FLAGS}


def _failure(out, phase, error):
    if not out.exists() or (out / "completed.json").exists():
        return
    safe_class = type(error).__name__
    if safe_class not in ERROR_CLASSES:
        safe_class = "other"
    _write(out, "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
        "phase": phase, "error_code": ERROR, "error_class": safe_class,
        "code_sites": _code_sites(error), "exception_payload_emitted": False, **FLAGS})
    _progress(out, phase, "failed")


def _unsupported_report(private):
    n = len(private.seqn)
    empty = np.full(n, np.nan, dtype=np.float64)
    nuisance = np.full((n, 1), np.nan, dtype=np.float64)
    nuisance[:, 0] = 1.0
    return effect.analyze_family(
        np.asarray(private.cycle_index, dtype=np.int8),
        np.asarray(private.eligible, dtype=bool),
        np.asarray(private.grip_kg, dtype=np.float64),
        np.asarray(private.target, dtype=np.float64), nuisance,
        np.asarray(private.height_cm, dtype=np.float64), empty,
        empty, empty, empty, np.asarray(private.source_weight, dtype=np.float64),
        np.asarray(private.design_index, dtype=np.int64),
        np.asarray(private.roster_cycle, dtype=np.int8),
        np.asarray(private.roster_stratum, dtype=np.int64),
        np.asarray(private.roster_psu, dtype=np.int64), False)


def _replay_equal(first, second, binding):
    import bran_nhanes_fatigue_state_d50 as state_api

    return private_equal(first, second, binding["d79_adapter"],
                         binding["d50_source_api"], state_api)


def run(*, out: Path = OUT, preflight=None, private_pass=None,
        reauthenticate=None) -> dict:
    """Run two independent passes of source projection, states, scores and effects."""
    out = Path(out)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "lock_busy", **FLAGS}
        phase = "authentication"
        created = False
        try:
            with _quiet_fds(), threadpool_limits(limits=2):
                binding = (preflight or _preflight)()
                require(not out.exists() and not out.is_symlink())
                out.mkdir(mode=0o700)
                created = True
                frozen = _protocol(binding)
                _validate_protocol(frozen)
                _write(out, "protocol.json", frozen)
                protocol_sha = _sha(out / "protocol.json")
                phase = "protocol"
                _progress(out, phase)
                phase = "first_projection"
                _progress(out, phase)
                first = (private_pass or _private_pass)(binding, False)
                phase = "second_projection"
                _progress(out, phase)
                _verify_d79_current(binding)
                _verify_d50_current(binding)
                second = (private_pass or _private_pass)(binding, True)
                phase = "private_replay"
                _progress(out, phase)
                require(_replay_equal(first, second, binding)
                        and first.report == second.report)
                effect.validate_report(first.report)
                phase = "post_authentication"
                _progress(out, phase)
                (reauthenticate or _reauthenticate)(binding)
                require(_code_hashes() == frozen["code_sha256"]
                        and _sha(out / "protocol.json") == protocol_sha
                        and _sha(DESIGN) == frozen["design_sha256"])
                aggregate = _result(first.report, protocol_sha,
                                    first.score_preparation is not None)
                _validate_aggregate(aggregate, protocol_sha)
                _write(out, "aggregate.json", aggregate)
                phase = "aggregate"
                _progress(out, phase)
                phase = "completed"
                _progress(out, phase, "completed")
                _write(out, "completed.json", {
                    "schema": SCHEMA + "-completed",
                    "status": "completed_pending_receipt_audit",
                    "protocol_sha256": protocol_sha,
                    "aggregate_sha256": _sha(out / "aggregate.json"), **FLAGS})
                return {"status": "completed_pending_receipt_audit", **FLAGS}
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            if created:
                try:
                    _failure(out, phase, error)
                except Exception:
                    pass
                if (out / "completed.json").is_file():
                    return {"status": "completed_pending_receipt_audit", **FLAGS}
            return {"status": "closed_technical_failure", "phase": phase, **FLAGS}
    finally:
        os.close(fd)


def _reauthenticate(binding):
    require(binding["attempt1_failure_sha256"] == _attempt1_failure_binding())
    _verify_d79_current(binding)
    _verify_d50_current(binding)


def audit_receipts_locked(*, out: Path = OUT) -> dict:
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "lock_busy", **FLAGS}
        with _quiet_fds(), threadpool_limits(limits=2):
            out = Path(out)
            try:
                return audit_receipts(out=out)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as error:
                if out.is_dir() and not (out / "completed.json").exists():
                    try:
                        if not (out / "failure.json").exists():
                            _write(out, "audit_failure.json", {
                                "schema": SCHEMA + "-audit-failure",
                                "status": "closed_receipt_audit_failure",
                                "phase": "receipt_audit", "error_code": ERROR,
                                "error_class": (type(error).__name__
                                                if type(error).__name__ in ERROR_CLASSES
                                                else "other"),
                                "code_sites": _code_sites(error),
                                "exception_payload_emitted": False, **FLAGS})
                    except Exception:
                        pass
                return {"status": "closed_receipt_audit_failure", **FLAGS}
    finally:
        os.close(fd)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    if args.run_after_main_review:
        result = run()
    elif args.audit_receipts:
        result = audit_receipts_locked()
    else:
        result = {"status": "inert_requires_explicit_mode", **FLAGS}
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
