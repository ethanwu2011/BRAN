"""Runner for the D81 association of the fixed D50 fatigue scores with DXA appendicular lean mass.

Importing the module runs nothing.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import bran_fatigue_grip_d80_attempt2_adapter as raw_adapter
import bran_fatigue_grip_scores_d80 as scores_api
import bran_fatigue_lean_effect_d81 as effect
import run_bran_fatigue_grip_d80_attempt2 as d80


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_FATIGUE_LEAN_D81_ATTEMPT1"
AUDIT = ROOT / "BRAN_FATIGUE_LEAN_D81_ATTEMPT1_AUDIT"
SOURCE_OUT = ROOT / "BRAN_FATIGUE_LEAN_SOURCE_D81_ATTEMPT1"
SOURCE_AUDIT = ROOT / "BRAN_FATIGUE_LEAN_SOURCE_D81_ATTEMPT1_AUDIT" / "audit.json"
SOURCE_PROTOCOL_SHA256 = "1239998ad2f65954a2671bdf8e381131eeb78f86df2d1bf991b744a85d65900a"
SOURCE_AGGREGATE_SHA256 = "b6f60f2a0ff3923d6f1673d91510a65846fa80a6b5d9dc47b9e06aaefa1da29b"
SOURCE_AUDIT_SHA256 = "7c88c4a259e55ce9c7b30931fd8c5a94c406d9e3cf551fd364b4eb9ad89bdd00"
D50_OUT = d80.D50_OUT
DESIGN = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06" / "D81_EFFECT_CONTRACT.txt"
LOCK = Path("/private/tmp/bran_retinal_extraction_v1.lock")
SCHEMA = "bran-fatigue-lean-d81-runner-v1"
ERROR = "bran_fatigue_lean_d81_runner_failed"
MAX_D = MAX_GH = 25_000
REPLAY_RTOL = 1e-10
REPLAY_ATOL = 1e-12
PARAMETERS = {"fold": 4, "threads": 2, "private_passes": 2,
              "D_score_fit": "original_D50_D_only_alpha100_three_Ridge_readouts",
              "outcome": "appendicular_lean_soft_tissue_kg",
              "domain_max_D_and_combined_GH": 25_000,
              "effect_family_size": 4, "effect_interval_percent": 98.75,
              "replay_rtol": REPLAY_RTOL, "replay_atol": REPLAY_ATOL}
FLAGS = {
    "patient_content_emitted": False,
    "private_cache_written": False,
    "G_or_H_target_used_for_score_fit": False,
    "lean_outcome_used_as_predictor": False,
    "original_D_readout_reconstruction_required": True,
    "encoder_retrained": False,
    "clinical_causality_claimed": False,
}
PHASES = ("authentication", "protocol", "first_projection", "second_projection",
          "private_replay", "post_authentication", "aggregate", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "RuntimeError",
                           "OSError", "MemoryError", "PermissionError",
                           "FileNotFoundError", "UnicodeError", "IndexError",
                           "OverflowError", "AssertionError", "AttributeError"})
CODE = (
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D81_EFFECT_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D81_SOURCE_CONTRACT.txt",
    "run_bran_fatigue_lean_d81.py", "test_run_bran_fatigue_lean_d81.py",
    "run_bran_fatigue_lean_source_d81.py", "bran_fatigue_lean_source_d81.py",
    "test_run_bran_fatigue_lean_source_d81.py", "test_bran_fatigue_lean_source_d81.py",
    "bran_fatigue_lean_effect_d81.py", "test_bran_fatigue_lean_effect_d81.py",
    "bran_fatigue_grip_effect_d80.py", "test_bran_fatigue_grip_effect_d80.py",
    "run_bran_fatigue_grip_d80_attempt2.py",
    "bran_fatigue_grip_d80_attempt2_adapter.py", "bran_fatigue_grip_scores_d80.py",
    "test_bran_fatigue_grip_scores_d80.py",
    "bran_nhanes_fatigue_state_d50.py", "bran_nhanes_fatigue_effect_d50.py",
)
SOURCE_RESULTS = ("protocol.json", "progress.json", "aggregate.json", "completed.json")
D50_RESULTS = ("protocol.json", "progress.json", "aggregate.json", "completed.json")


def require(ok):
    if not bool(ok):
        raise ValueError(ERROR) from None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path, limit=5_000_000):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_mode & 0o777 in (0o600, 0o644)
            and path.stat().st_size <= limit)
    def pairs(items):
        value = {}
        for key, item in items:
            require(key not in value)
            value[key] = item
        return value
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=pairs,
                          parse_constant=lambda _: require(False))
    require(type(value) is dict)
    return value


def write(out, name, value):
    require(name in {"protocol.json", "progress.next.json", "aggregate.json",
                     "completed.json", "failure.json", "audit.json", "audit_failure.json"}
            and out.is_dir() and not out.is_symlink())
    path = out / name
    require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def progress(out, phase, status="running"):
    require(phase in PHASES and status in {"running", "completed", "failed"})
    write(out, "progress.next.json", {"schema": SCHEMA, "phase": phase,
                                      "status": status, **FLAGS})
    os.replace(out / "progress.next.json", out / "progress.json")


@contextmanager
def quiet():
    sink_fd = os.open(os.devnull, os.O_WRONLY)
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        os.dup2(sink_fd, 1)
        os.dup2(sink_fd, 2)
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
        os.close(sink_fd)


def code_sites(error):
    sites = []
    tb = error.__traceback__
    names = {Path(name).name for name in CODE}
    while tb is not None:
        path = Path(tb.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in names:
            sites.append({"file": path.name, "line": int(tb.tb_lineno)})
        tb = tb.tb_next
    return sites[-6:]


def code_hashes():
    result = {}
    for name in CODE:
        path = ROOT / name
        require(path.is_file() and not path.is_symlink())
        result[name] = sha(path)
    return result


def runtime_versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "sklearn": importlib.metadata.version("scikit-learn"),
            "torch": importlib.metadata.version("torch"),
            "pandas": importlib.metadata.version("pandas")}


def source_receipt():
    import run_bran_fatigue_lean_source_d81 as source
    import bran_fatigue_lean_source_d81 as adapter
    protocol, aggregate = source.saved_terminal(SOURCE_OUT, adapter)
    audit = read(SOURCE_AUDIT, 20_000)
    pins = {name: sha(SOURCE_OUT / name) for name in SOURCE_RESULTS}
    audit_sha = sha(SOURCE_AUDIT)
    require(pins["protocol.json"] == SOURCE_PROTOCOL_SHA256
            and pins["aggregate.json"] == SOURCE_AGGREGATE_SHA256
            and audit_sha == SOURCE_AUDIT_SHA256
            and audit == {"schema": source.SCHEMA,
                      "status": "saved_receipt_audit_passed",
                      "protocol_sha256": pins["protocol.json"],
                      "aggregate_sha256": pins["aggregate.json"],
                      "completed_sha256": pins["completed.json"],
                      "source_bytes_rehashed": False, **source.FLAGS}
            and aggregate["status"] == "supported_source_only"
            and aggregate["source_support"]["combined_support"] is True)
    return source, adapter, protocol, aggregate, pins, audit_sha


def preflight():
    source, adapter, source_protocol, source_aggregate, source_pins, audit_pin = source_receipt()
    bound = source.binding(expected=source_protocol["binding"])
    d50 = d80._load_d50_receipt()
    (d50_runner, source_api, metadata, source_binding, legacy_binding,
     receipt, protocol50, aggregate50, pins50, p1, r7, terminal,
     fit_receipt, fold, checkpoint) = d50
    require(sha(DESIGN) == code_hashes()[str(DESIGN.relative_to(ROOT))])
    return {"source_runner": source, "source_adapter": adapter,
            "source_protocol": source_protocol, "source_aggregate": source_aggregate,
            "source_binding": bound, "source_pins": source_pins,
            "source_audit_sha256": audit_pin, "source_deps": source.dependencies(),
            "d50_runner": d50_runner, "d50_source_api": source_api,
            "d50_metadata": metadata, "d50_source_binding": source_binding,
            "d50_legacy_binding": legacy_binding, "d50_receipt": receipt,
            "d50_protocol": protocol50, "d50_pins": pins50,
            "r7": r7, "fold": fold, "checkpoint_path": checkpoint,
            "code_sha256": code_hashes(), "runtime_versions": runtime_versions()}


def protocol(binding):
    return {"schema": SCHEMA + "-protocol",
            "status": "frozen_before_private_projection",
            "design_sha256": sha(DESIGN),
            "parameters": dict(PARAMETERS),
            "source_receipt_sha256": dict(binding["source_pins"]),
            "source_audit_sha256": binding["source_audit_sha256"],
            "source_binding": binding["source_binding"],
            "d50_receipt_sha256": dict(binding["d50_pins"]),
            "d50_protocol_sha256": binding["d50_receipt"]["protocol_sha256"],
            "d50_aggregate_sha256": binding["d50_receipt"]["aggregate_sha256"],
            "d50_source_binding": binding["d50_source_binding"],
            "d50_legacy_binding": binding["d50_legacy_binding"],
            "d50_code_sha256": binding["d50_protocol"]["code_sha256"],
            "r7_fold4": {"fold": 4,
                          "checkpoint_sha256": binding["fold"]["checkpoint_sha256"],
                          "binding": binding["fold"]["binding"]},
            "code_sha256": dict(binding["code_sha256"]),
            "runtime_versions": dict(binding["runtime_versions"]), **FLAGS}


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    source_pass: object
    d50_private: object
    d_state: object
    gh_state: object
    score_preparation: object | None
    effect_inputs: dict
    report: dict

    def __repr__(self):
        return "<D81 private clinical pass withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def aligned(lean, frame):
    n = len(lean.seqn)
    assigned = lean.design_index >= 0
    require(n == len(frame.seqn) and frame.name == "nhanes_2011_2014_d79"
            and np.array_equal(lean.seqn, frame.seqn)
            and np.array_equal(lean.cycle_index, frame.cycle_index)
            and np.array_equal(lean.design_index, frame.design_index)
            and np.array_equal(lean.source_weight, frame.weight, equal_nan=True)
            and np.array_equal(lean.roster_stratum, frame.design_stratum)
            and np.array_equal(lean.roster_psu, frame.design_psu)
            and len(lean.roster_seqn) == len(lean.roster_cycle)
            and len(lean.roster_weight) == len(lean.roster_cycle)
            and np.array_equal(lean.roster_cycle[lean.design_index[assigned]],
                               lean.cycle_index[assigned])
            and np.array_equal(lean.roster_seqn[lean.design_index[assigned]],
                               lean.seqn[assigned])
            and np.array_equal(lean.roster_weight[lean.design_index[assigned]],
                               lean.source_weight[assigned])
            and len(set(zip(lean.cycle_index.tolist(), lean.seqn.tolist()))) == n)


def effect_data(lean, score, scored_rows):
    n = len(lean.seqn)
    scored_rows = np.asarray(scored_rows, dtype=np.int64)
    require(scored_rows.ndim == 1 and np.all((scored_rows >= 0) & (scored_rows < n))
            and np.all(np.diff(scored_rows) > 0)
            and np.all(lean.eligible[scored_rows]))
    width = score.nuisance.shape[1] if score is not None else 1
    bran, raw = np.full(n, np.nan), np.full(n, np.nan)
    nuisance = np.full((n, width), np.nan)
    if score is not None:
        expected = np.arange(score.discovery_index.size,
                             score.discovery_index.size + len(scored_rows))
        require(np.array_equal(score.heldout_index, expected))
        bran[scored_rows] = score.bran_score[score.heldout_index]
        raw[scored_rows] = score.raw_score[score.heldout_index]
        nuisance[scored_rows] = score.nuisance[score.heldout_index]
    else:
        require(len(scored_rows) == 0)
    if width == 1:
        nuisance[:, 0] = 1.0
    return {"cycle": np.asarray(lean.cycle_index, dtype=np.int8),
            "eligible": np.asarray(lean.eligible, dtype=bool),
            "alm_kg": np.asarray(lean.alm_kg, dtype=np.float64),
            "dpq040": np.asarray(lean.target, dtype=np.float64),
            "original_nuisance": nuisance,
            "height_cm": np.asarray(lean.height_cm, dtype=np.float64),
            "age_years": np.asarray(lean.age_years, dtype=np.float64),
            "female": np.asarray(lean.female, dtype=np.float64),
            "bran_score": bran, "raw_score": raw,
            "weights": np.asarray(lean.source_weight, dtype=np.float64),
            "design_index": np.asarray(lean.design_index, dtype=np.int64),
            "roster_cycle": np.asarray(lean.roster_cycle, dtype=np.int8),
            "roster_stratum": np.asarray(lean.roster_stratum, dtype=np.int64),
            "roster_psu": np.asarray(lean.roster_psu, dtype=np.int64),
            "source_supported": True}


def prepare_scores_or_none(*args):
    try:
        return scores_api.prepare_grip_scores(*args)
    except scores_api.ScoreScaleUnavailable:
        return None


def private_pass(binding, positional=False):
    import bran_nhanes_fatigue_state_d50 as state_api
    from bran_nhanes_joint_labs_v1 import FIELDS
    source = binding["source_runner"]
    source_report, projection = source.project(binding["source_binding"],
                                               binding["source_deps"])
    binding["source_adapter"].validate_report(source_report)
    require(source_report["combined_support"] is True)
    lean, frame = projection.lean, projection.frame
    aligned(lean, frame)
    d50_source = binding["d50_source_api"].project(binding["d50_metadata"],
                                                    positional=positional)
    require(tuple(d50_source.field_names) == tuple(FIELDS)
            and d50_source.values.shape == d50_source.observed.shape
            and d50_source.values.shape[1] == len(FIELDS))
    d_idx = np.flatnonzero(d50_source.domain & (d50_source.cycle == 0))
    gh_idx = np.flatnonzero(lean.eligible)
    require(0 < len(d_idx) <= MAX_D and 0 < len(gh_idx) <= MAX_GH
            and len(d50_source.domain) == len(d50_source.person_keys)
            and len(set(d50_source.person_keys)) == len(d50_source.person_keys)
            and np.count_nonzero(lean.eligible & (lean.cycle_index == 1)) <= MAX_GH
            and np.count_nonzero(lean.eligible & (lean.cycle_index == 2)) <= MAX_GH)
    admitted = raw_adapter.admitted_indices()
    require(type(admitted) is tuple and len(admitted) == 43)
    model, transform = binding["r7"].load_checkpoint(
        binding["checkpoint_path"], binding["fold"]["checkpoint_sha256"],
        binding["fold"]["binding"])
    transform_sha = binding["fold"]["binding"]["transform_sha256"]
    d_state = state_api.infer(d80._encoder_arrays(
        d50_source.field_names, d50_source.values[d_idx], d50_source.observed[d_idx],
        d50_source.age_value[d_idx], d50_source.age_lower[d_idx],
        d50_source.age_upper[d_idx], d50_source.age_kind[d_idx]),
        model, transform, transform_sha)
    gh_state = state_api.infer(d80._encoder_arrays(
        d50_source.field_names, frame.values21[gh_idx], frame.observed21[gh_idx],
        frame.age_value[gh_idx], frame.age_lower[gh_idx], frame.age_upper[gh_idx],
        frame.age_kind[gh_idx]), model, transform, transform_sha)
    require(len(d_state.available) == len(d_idx) and
            len(gh_state.available) == len(gh_idx))
    gh_local = np.flatnonzero(gh_state.available)
    gh_score_idx = gh_idx[gh_local]
    score = None
    if bool(d_state.available.all()) and len(gh_score_idx):
        d_raw = d_state.raw_clinical[:, admitted]
        d_mask = d_state.clinical_mask[:, admitted]
        gh_raw = gh_state.raw_clinical[gh_local][:, admitted]
        gh_mask = gh_state.clinical_mask[gh_local][:, admitted]
        raw_values = np.concatenate((d_raw, gh_raw)).astype(np.float64)
        raw_observed = np.concatenate((d_mask, gh_mask)).astype(bool)
        fraction = raw_observed.mean(axis=1).astype(np.float64)
        hemoglobin_col = FIELDS.index("hemoglobin")
        gh_hb = frame.values21[gh_score_idx, hemoglobin_col]
        gh_hb = np.where(frame.observed21[gh_score_idx, hemoglobin_col], gh_hb, np.nan)
        female_code = np.where(lean.female[gh_score_idx] == 1, 2, 1).astype(np.int8)
        comp = np.concatenate((d50_source.companion[d_idx],
                               lean.companion[gh_score_idx])).astype(np.float64)
        hb = np.concatenate((d50_source.hemoglobin[d_idx], gh_hb)).astype(np.float64)
        bmi = np.concatenate((d50_source.bmi[d_idx],
                              lean.bmi_kg_m2[gh_score_idx])).astype(np.float64)
        age = np.concatenate((d50_source.age_bound[d_idx],
                              lean.age_years[gh_score_idx])).astype(np.float64)
        censored = np.concatenate((d50_source.age_censored[d_idx],
                                   np.zeros(len(gh_score_idx), dtype=bool)))
        sex = np.concatenate((d50_source.sex[d_idx], female_code)).astype(np.int8)
        weight = np.concatenate((d50_source.weights[d_idx],
                                 lean.source_weight[gh_score_idx])).astype(np.float64)
        states = np.concatenate((d_state.state192, gh_state.state192[gh_local]))
        m = len(d_idx) + len(gh_score_idx)
        discovery = np.zeros(m, bool)
        discovery[:len(d_idx)] = True
        target = np.full(m, np.nan)
        target[:len(d_idx)] = d50_source.discovery_target[d_idx]
        frame_scores = type("Frame", (), {"state192": states,
                                           "available": np.ones(m, bool)})()
        score = prepare_scores_or_none(
            frame_scores, comp, hb, bmi, age, censored, sex, fraction, weight,
            discovery, ~discovery, raw_values, raw_observed, target)
    scored_rows = gh_score_idx if score is not None else np.empty(0, np.int64)
    inputs = effect_data(lean, score, scored_rows)
    report = effect.analyze_family(**inputs)
    effect.validate_report(report)
    return PrivatePass(projection, d50_source, d_state, gh_state, score, inputs, report)


def array_equal(a, b):
    return (type(a) is type(b) is np.ndarray and a.dtype == b.dtype
            and a.shape == b.shape and a.tobytes(order="C") == b.tobytes(order="C"))


def exact_private(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is np.ndarray:
        return array_equal(a, b)
    if is_dataclass(a):
        return all(exact_private(getattr(a, field.name), getattr(b, field.name))
                   for field in fields(a))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(exact_private(a[key], b[key]) for key in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(exact_private(x, y) for x, y in zip(a, b))
    if type(a) is SimpleNamespace:
        return exact_private(vars(a), vars(b))
    return bool(a == b)


def private_equal(a, b, binding):
    import bran_nhanes_fatigue_state_d50 as state_api
    if type(a) is not PrivatePass or type(b) is not PrivatePass:
        return False
    try:
        if not binding["source_runner"].private_equal(a.source_pass, b.source_pass,
                                                       binding["source_deps"]):
            return False
        if not exact_private(a.source_pass, b.source_pass):
            return False
        if not binding["d50_source_api"].private_equal(a.d50_private, b.d50_private):
            return False
        if not exact_private(a.d50_private, b.d50_private):
            return False
        if not state_api.private_equal(a.d_state, b.d_state):
            return False
        if not state_api.private_equal(a.gh_state, b.gh_state):
            return False
        if not exact_private(a.d_state, b.d_state) or not exact_private(
                a.gh_state, b.gh_state):
            return False
        if (a.score_preparation is None) != (b.score_preparation is None):
            return False
        if a.score_preparation is not None and not scores_api.private_equal(
                a.score_preparation, b.score_preparation):
            return False
        if set(a.effect_inputs) != set(b.effect_inputs):
            return False
        for key in a.effect_inputs:
            left, right = a.effect_inputs[key], b.effect_inputs[key]
            if isinstance(left, np.ndarray):
                if not array_equal(left, right):
                    return False
            elif left != right:
                return False
        return a.report == b.report
    except Exception:
        return False


def verify_current(binding):
    source_receipt()
    require(binding["source_runner"].binding(expected=binding["source_binding"])
            == binding["source_binding"])
    require({name: sha(SOURCE_OUT / name) for name in SOURCE_RESULTS}
            == binding["source_pins"]
            and sha(SOURCE_AUDIT) == binding["source_audit_sha256"])
    require(d80._load_d50_receipt()[5] == binding["d50_receipt"])
    require({name: sha(D50_OUT / name) for name in D50_RESULTS} == binding["d50_pins"])
    require(sha(binding["checkpoint_path"]) == binding["fold"]["checkpoint_sha256"])
    require(code_hashes() == binding["code_sha256"])


def validate_protocol(value):
    require(type(value) is dict and set(value) == {
        "schema", "status", "design_sha256", "parameters",
        "source_receipt_sha256", "source_audit_sha256", "source_binding",
        "d50_receipt_sha256", "d50_protocol_sha256", "d50_aggregate_sha256",
        "d50_source_binding", "d50_legacy_binding", "d50_code_sha256",
        "r7_fold4", "code_sha256", "runtime_versions", *FLAGS}
            and value.get("schema") == SCHEMA + "-protocol"
            and value.get("status") == "frozen_before_private_projection"
            and value.get("design_sha256") == sha(DESIGN)
            and value.get("parameters") == PARAMETERS
            and type(value.get("source_receipt_sha256")) is dict
            and set(value["source_receipt_sha256"]) == set(SOURCE_RESULTS)
            and value["source_receipt_sha256"]["protocol.json"] == SOURCE_PROTOCOL_SHA256
            and value["source_receipt_sha256"]["aggregate.json"] == SOURCE_AGGREGATE_SHA256
            and value.get("source_audit_sha256") == SOURCE_AUDIT_SHA256
            and type(value.get("source_binding")) is dict
            and value.get("d50_protocol_sha256") == d80.D50_PROTOCOL_SHA256
            and value.get("d50_aggregate_sha256") == d80.D50_AGGREGATE_SHA256
            and type(value.get("d50_receipt_sha256")) is dict
            and set(value["d50_receipt_sha256"]) == set(D50_RESULTS)
            and value["d50_receipt_sha256"]["protocol.json"] == d80.D50_PROTOCOL_SHA256
            and value["d50_receipt_sha256"]["aggregate.json"] == d80.D50_AGGREGATE_SHA256
            and type(value.get("d50_source_binding")) is dict
            and type(value.get("d50_legacy_binding")) is dict
            and type(value.get("d50_code_sha256")) is dict
            and type(value.get("r7_fold4")) is dict
            and set(value["r7_fold4"]) == {"fold", "checkpoint_sha256", "binding"}
            and value["r7_fold4"]["fold"] == 4
            and type(value["r7_fold4"]["binding"]) is dict
            and value.get("code_sha256") == code_hashes()
            and value.get("runtime_versions") == runtime_versions()
            and all(value.get(key) is item for key, item in FLAGS.items()))


def validate_aggregate(value, protocol_sha):
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "effects",
        "independent_private_reconstruction", "D81_source_supported",
        "D_readouts_available", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "completed"
        and value["protocol_sha256"] == protocol_sha
        and value["independent_private_reconstruction"] is True
        and value["D81_source_supported"] is True
        and type(value["D_readouts_available"]) is bool
        and all(value[key] is item for key, item in FLAGS.items()))
    effect.validate_report(value["effects"])
    if not value["D_readouts_available"]:
        require(all(item["status"] == "unsupported"
                    for item in value["effects"]["effects"].values()))


def failure(out, phase, error):
    if not out.is_dir() or (out / "completed.json").exists():
        return
    safe_class = type(error).__name__
    if safe_class not in ERROR_CLASSES:
        safe_class = "other"
    write(out, "failure.json", {"schema": SCHEMA + "-failure",
        "status": "closed_technical_failure", "phase": phase,
        "error_code": ERROR, "error_class": safe_class,
        "code_sites": code_sites(error), "exception_payload_emitted": False, **FLAGS})
    progress(out, phase, "failed")


def run(*, out=OUT, preflight_fn=None, private_pass_fn=None, verify_fn=None):
    out = Path(out)
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "lock_busy", **FLAGS}
        phase, created = "authentication", False
        try:
            require(not out.exists() and not out.is_symlink())
            out.mkdir(mode=0o700)
            created = True
            with quiet(), threadpool_limits(limits=2):
                binding = (preflight_fn or preflight)()
                frozen = protocol(binding)
                validate_protocol(frozen)
                write(out, "protocol.json", frozen)
                psha = sha(out / "protocol.json")
                phase = "protocol"
                progress(out, phase)
                (verify_fn or verify_current)(binding)
                phase = "first_projection"
                progress(out, phase)
                first = (private_pass_fn or private_pass)(binding, False)
                phase = "second_projection"
                progress(out, phase)
                (verify_fn or verify_current)(binding)
                second = (private_pass_fn or private_pass)(binding, True)
                phase = "private_replay"
                progress(out, phase)
                require(private_equal(first, second, binding))
                effect.validate_report(first.report)
                phase = "post_authentication"
                progress(out, phase)
                (verify_fn or verify_current)(binding)
                require(sha(out / "protocol.json") == psha
                        and sha(DESIGN) == frozen["design_sha256"]
                        and code_hashes() == frozen["code_sha256"])
                aggregate = {"schema": SCHEMA + "-aggregate", "status": "completed",
                             "protocol_sha256": psha, "effects": first.report,
                             "independent_private_reconstruction": True,
                             "D81_source_supported": True,
                             "D_readouts_available": first.score_preparation is not None,
                             **FLAGS}
                validate_aggregate(aggregate, psha)
                write(out, "aggregate.json", aggregate)
                phase = "aggregate"
                progress(out, phase)
                phase = "completed"
                progress(out, phase, "completed")
                write(out, "completed.json", {"schema": SCHEMA + "-completed",
                    "status": "completed_pending_receipt_audit",
                    "protocol_sha256": psha,
                    "aggregate_sha256": sha(out / "aggregate.json"), **FLAGS})
                return {"status": "completed_pending_receipt_audit", **FLAGS}
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            if created:
                try:
                    failure(out, phase, error)
                except Exception:
                    pass
                if (out / "completed.json").is_file():
                    return {"status": "completed_pending_receipt_audit", **FLAGS}
            return {"status": "closed_technical_failure", "phase": phase, **FLAGS}
    finally:
        os.close(fd)


def audit_receipts(*, out=OUT, audit_dir=AUDIT):
    out, audit_dir = Path(out), Path(audit_dir)
    require(out.is_dir() and not out.is_symlink() and
            out.stat().st_mode & 0o777 == 0o700 and
            {p.name for p in out.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    frozen = read(out / "protocol.json")
    validate_protocol(frozen)
    source, adapter, source_protocol, source_aggregate, source_pins, audit_pin = source_receipt()
    require(frozen["source_receipt_sha256"] == source_pins
            and frozen["source_audit_sha256"] == audit_pin
            and frozen["source_binding"] == source_protocol["binding"])
    d50_pins = {name: sha(D50_OUT / name) for name in D50_RESULTS}
    d50_protocol = read(D50_OUT / "protocol.json")
    d50_aggregate = read(D50_OUT / "aggregate.json")
    d50_completed = read(D50_OUT / "completed.json", 20_000)
    require(frozen["d50_receipt_sha256"] == d50_pins
            and frozen["d50_protocol_sha256"] == d80.D50_PROTOCOL_SHA256
            and frozen["d50_aggregate_sha256"] == d80.D50_AGGREGATE_SHA256
            and d50_pins["protocol.json"] == d80.D50_PROTOCOL_SHA256
            and d50_pins["aggregate.json"] == d80.D50_AGGREGATE_SHA256
            and d50_completed["status"] == "authenticated_completed"
            and d50_completed["protocol_sha256"] == d50_pins["protocol.json"]
            and d50_completed["aggregate_sha256"] == d50_pins["aggregate.json"]
            and d50_aggregate["effect"]["status"] == "supported"
            and frozen["d50_source_binding"] == d50_protocol["source_binding"]
            and frozen["d50_legacy_binding"] == d50_protocol["legacy_binding"]
            and frozen["d50_code_sha256"] == d50_protocol["code_sha256"]
            and frozen["r7_fold4"]["fold"] == 4
            and frozen["r7_fold4"]["checkpoint_sha256"] ==
                d50_protocol["r7_fold4"]["checkpoint_sha256"]
            and frozen["r7_fold4"]["binding"] ==
                d50_protocol["r7_fold4"]["binding"])
    psha, asha = sha(out / "protocol.json"), sha(out / "aggregate.json")
    aggregate = read(out / "aggregate.json")
    validate_aggregate(aggregate, psha)
    require(read(out / "progress.json", 20_000) == {
        "schema": SCHEMA, "phase": "completed", "status": "completed", **FLAGS})
    require(read(out / "completed.json", 20_000) == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
        "protocol_sha256": psha, "aggregate_sha256": asha, **FLAGS})
    value = {"schema": SCHEMA + "-audit", "status": "saved_receipt_audit_passed",
             "protocol_sha256": psha, "aggregate_sha256": asha,
             "completed_sha256": sha(out / "completed.json"),
             "source_bytes_rehashed": False, "patient_content_emitted": False}
    if audit_dir.exists():
        require(audit_dir.is_dir() and not audit_dir.is_symlink()
                and audit_dir.stat().st_mode & 0o777 == 0o700
                and {p.name for p in audit_dir.iterdir()} == {"audit.json"}
                and read(audit_dir / "audit.json", 20_000) == value)
    else:
        require(not audit_dir.is_symlink())
        audit_dir.mkdir(mode=0o700)
        write(audit_dir, "audit.json", value)
    return {"status": "saved_receipt_audit_passed", **FLAGS}


def audit_receipts_locked(*, out=OUT, audit_dir=AUDIT):
    fd = os.open(LOCK, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status": "lock_busy", **FLAGS}
        with quiet(), threadpool_limits(limits=2):
            try:
                return audit_receipts(out=out, audit_dir=audit_dir)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as error:
                audit_dir = Path(audit_dir)
                try:
                    if not audit_dir.exists() and not audit_dir.is_symlink():
                        audit_dir.mkdir(mode=0o700)
                    if (audit_dir.is_dir() and not audit_dir.is_symlink()
                            and not (audit_dir / "audit.json").exists()
                            and not (audit_dir / "audit_failure.json").exists()):
                        safe_class = type(error).__name__
                        if safe_class not in ERROR_CLASSES:
                            safe_class = "other"
                        write(audit_dir, "audit_failure.json", {
                            "schema": SCHEMA + "-audit-failure",
                            "status": "closed_receipt_audit_failure",
                            "error_code": ERROR, "error_class": safe_class,
                            "code_sites": code_sites(error),
                            "exception_payload_emitted": False,
                            "source_bytes_rehashed": False,
                            "patient_content_emitted": False})
                except Exception:
                    pass
                return {"status": "closed_receipt_audit_failure", **FLAGS}
    finally:
        os.close(fd)


def main(argv=None):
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
