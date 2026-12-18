"""Runner for the D119 recorded-hearing analysis of the fixed profiles, with two independently reloaded passes."""

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat

import numpy as np
from threadpoolctl import threadpool_limits

import bran_pair1_dependency_d107_attempt2 as dependency
import bran_recorded_hearing_state_d119 as state
import bran_recorded_hearing_effect_d119 as effect
import run_bran_recorded_hearing_source_d119_v3 as source
from run_bran_fatigue_grip_source_d79 import _locked_quiet


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RECORDED_HEARING_D119_ATTEMPT1"
AUDIT = ROOT / "BRAN_RECORDED_HEARING_D119_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D119_RECORDED_HEARING_CONTRACT.txt"
CONTRACT_SHA256 = "5cb0872810582d49438ed77cd49ef0a3ebc71b81a8b048cf97d1c9bf5eed6ea1"
CLINICAL_EXECUTION_ADMITTED = True
SOURCE_PINS = {
    "protocol.json": "581cea1c2555f7a52d4a44b2510db9c645bb6a7423fb3cf23c0c6bb203854830",
    "aggregate.json": "22543475fce11c4073c4b1897d1ccf1cf240a587df8c49cc5be60819156a6073",
    "completed.json": "e4d3248662ba1419c7a86dee7ad499367caa89c948907b55364ed7711fd44996",
    "audit.json": "a953f96f0e7241737edc1d30e0c1a8997d5f2f43e0b3dc1769e549666eeb45d6",
}
SCHEMA = "bran-recorded-hearing-d119-clinical-v1"
ERROR = "bran_recorded_hearing_d119_failed"
FLAGS = {
    "patient_content_emitted": False,
    "new_axis_fitted": False,
    "historical_effects_rerun": False,
    "hearing_source_tables_reopened": False,
    "frozen_R7_fold": 0,
    "previously_exposed_source": True,
}
PHASES = (
    "authentication", "first_pair", "first_cache_state_effect",
    "between_authentication", "second_pair", "second_cache_state_effect",
    "private_replay", "final_authentication", "completed",
)
OWN_CODE = (
    "run_bran_recorded_hearing_d119.py", "test_run_bran_recorded_hearing_d119.py",
    "bran_recorded_hearing_state_d119.py", "test_bran_recorded_hearing_state_d119.py",
    "bran_recorded_hearing_effect_d119.py", "tests/test_bran_recorded_hearing_effect_d119.py",
    "bran_ogtt_state_d96.py", "bran_bronchodilator_state_d93.py",
    "bran_fatigue_grip_effect_d80.py", "bran_grip_lean_joint_effect_d87.py",
    "run_bran_fatigue_grip_source_d79.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D119_PREACCESS_IMPLEMENTATION_CLARIFICATIONS.txt",
)


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hash(path):
    path = Path(path)
    info = os.lstat(path)
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _hex(value):
    return type(value) is str and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _read(path):
    _hash(path)
    require(path.stat().st_size <= 16_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    value = json.loads(path.read_text(), object_pairs_hook=unique,
                       parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path, value):
    require(not path.exists() and not path.is_symlink()
            and path.parent.is_dir() and not path.parent.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def code_hashes(pair_binding):
    parent = dependency.safe_receipt(pair_binding)["code_sha256"]
    require(type(parent) is dict and all(_hex(pin) for pin in parent.values()))
    source_names = {
        path.resolve().relative_to(ROOT.resolve()).as_posix()
        for path in source.CODE_PATHS.values()
    }
    names = set(parent) | set(dependency.CODE) | source_names | set(OWN_CODE)
    result = {}
    for name in sorted(names):
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts
                and (ROOT / path).resolve().is_relative_to(ROOT.resolve()))
        result[name] = _hash(ROOT / path)
        require(name not in parent or result[name] == parent[name])
    return result


def saved_binding():
    """Check saved metadata and file hashes without decoding participant data."""
    require(CLINICAL_EXECUTION_ADMITTED is True
            and _hash(CONTRACT) == CONTRACT_SHA256
            and set(SOURCE_PINS) == {"protocol.json", "aggregate.json",
                                     "completed.json", "audit.json"}
            and all(_hex(pin) for pin in SOURCE_PINS.values()))
    receipt = source.authenticate_saved(require_audit=True)
    paths = {name: source.OUT / name for name in
             ("protocol.json", "aggregate.json", "completed.json")}
    paths["audit.json"] = source.AUDIT / "audit.json"
    require(all(_hash(paths[name]) == pin for name, pin in SOURCE_PINS.items())
            and receipt["combined_source_support"] is True)
    pair_binding = dependency.authenticate_metadata()
    return {
        "contract_sha256": CONTRACT_SHA256,
        "source_receipt_sha256": dict(SOURCE_PINS),
        "source_protocol": source._read(source.OUT / "protocol.json"),
        "source_cache_sha256": _hash(source.CACHE),
        "pair_receipt": dependency.safe_receipt(pair_binding),
        "code_sha256": code_hashes(pair_binding),
        "cycle": "G", "age_range": [40, 69], "threads": 2,
        "private_passes": 2, "primary_family_size": 2,
        "primary_interval_percent": 97.5,
    }


def _progress(phase):
    require(phase in PHASES)
    _write(OUT / "progress.next.json", {
        "schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(OUT / "progress.next.json", OUT / "progress.json")


def _effect_inputs(arrays, scored):
    support = np.asarray(arrays["combined_support"])
    require(support.dtype.kind == "b" and support.shape in ((), (1,)))
    extras = {
        "source_supported": np.asarray(bool(support.item()), dtype=bool),
        "bran_score": np.array(scored.bran_score, copy=True),
        "raw_score": np.array(scored.raw_score, copy=True),
        "age_spline4": np.array(scored.age_spline4, copy=True),
        "common_profile_state_available": (
            np.asarray(scored.state_available, dtype=bool)
            & np.isfinite(scored.bran_score) & np.isfinite(scored.raw_score)),
    }
    require(set(effect.INPUT_KEYS) <= set(arrays) | set(extras))
    return {key: np.array(extras[key] if key in extras else arrays[key], copy=True)
            for key in effect.INPUT_KEYS}

def _model_snapshot(fixed):
    from bran_multisource_batches_v2 import transform_hash
    return (
        {name: value.detach().cpu().clone()
         for name, value in fixed.model.state_dict().items()},
        transform_hash(fixed.transform),
        bool(fixed.model.training),
    )


def _model_unchanged(fixed, snapshot):
    import torch
    from bran_multisource_batches_v2 import transform_hash
    before, transform_pin, training = snapshot
    after = fixed.model.state_dict()
    require(before.keys() == after.keys()
            and all(torch.equal(before[name], after[name].detach().cpu())
                    for name in before)
            and transform_hash(fixed.transform) == transform_pin
            and bool(fixed.model.training) == training)


@dataclass(frozen=True, repr=False)
class PrivatePass:
    pair: object
    arrays: dict
    scored: object
    analysis: object

    def __repr__(self):
        return "<PrivateD119ClinicalPass withheld>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def private_pass(binding, prefix):
    require(prefix in ("first", "second"))
    _progress(prefix + "_pair")
    parent = dependency.authenticate_metadata()
    require(dependency.safe_receipt(parent) == binding["pair_receipt"])
    fixed = dependency.prepare(parent)
    receipt = dependency.safe_receipt(fixed)
    require(all(receipt.get(key) == value
                for key, value in binding["pair_receipt"].items()))
    snapshot = _model_snapshot(fixed)
    _progress(prefix + "_cache_state_effect")
    arrays = source.load_private_cache()
    require(isinstance(arrays, Mapping) and arrays and all(
        type(value) is np.ndarray and value.dtype.kind in "biufU"
        for value in arrays.values()))
    arrays = dict(arrays)
    original_eligible = np.array(arrays["eligible"], copy=True)
    scored = state.infer_and_score(
        arrays, fixed.fixed_pair, fixed.model, fixed.transform,
        binding["pair_receipt"]["transform_sha256"])
    require(np.array_equal(original_eligible, arrays["eligible"]))
    analysis = effect.analyze_family(_effect_inputs(arrays, scored))
    require(effect.validate_report(analysis.aggregate))
    require(dependency.pair_digest(fixed.fixed_pair) == fixed.pair_digest)
    _model_unchanged(fixed, snapshot)
    return PrivatePass(fixed, arrays, scored, analysis)


def exact_private(left, right):
    require(type(left) is PrivatePass and type(right) is PrivatePass)
    return (
        dependency.same_private(left.pair, right.pair)
        and left.arrays.keys() == right.arrays.keys()
        and all(left.arrays[key].dtype == right.arrays[key].dtype
                and left.arrays[key].shape == right.arrays[key].shape
                and np.array_equal(left.arrays[key], right.arrays[key],
                                   equal_nan=left.arrays[key].dtype.kind == "f")
                for key in left.arrays)
        and state.private_equal(left.scored, right.scored)
        and effect.same_private_analysis(left.analysis, right.analysis)
        and left.analysis.aggregate == right.analysis.aggregate
    )


def _failure(phase, error):
    if not OUT.is_dir() or any((OUT / name).exists()
                               for name in ("completed.json", "failure.json")):
        return
    allowed = ({str((ROOT / name).resolve())
                for name in set(OWN_CODE) | set(dependency.CODE)}
               | {str(path.resolve()) for path in source.CODE_PATHS.values()})
    classes = {"ValueError", "TypeError", "KeyError", "IndexError", "RuntimeError",
               "OSError", "FileNotFoundError", "AssertionError", "AttributeError",
               "OverflowError", "FloatingPointError", "ImportError"}
    chain, seen = [], set()
    current = error
    while current is not None and id(current) not in seen and len(chain) < 4:
        seen.add(id(current))
        trace, frames = current.__traceback__, []
        while trace is not None:
            filename = str(Path(trace.tb_frame.f_code.co_filename).resolve())
            if filename in allowed:
                frames.append({"module": str(Path(filename).relative_to(ROOT)),
                               "line": int(trace.tb_lineno)})
            trace = trace.tb_next
        chain.append({"exception_class": type(current).__name__
                      if type(current).__name__ in classes else "OtherException",
                      "code_sites": frames[-12:]})
        current = current.__cause__ or current.__context__
    _write(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
        "phase": phase if phase in PHASES else "authentication",
        "exception_chain": chain, "exception_text_emitted": False, **FLAGS})


def run():
    if CLINICAL_EXECUTION_ADMITTED is not True:
        return {"status": "clinical_execution_disabled", **FLAGS}
    phase, created = "authentication", False
    try:
        with _locked_quiet(), threadpool_limits(limits=2):
            require(not OUT.exists() and not OUT.is_symlink()
                    and not AUDIT.exists() and not AUDIT.is_symlink())
            OUT.mkdir(mode=0o700)
            created = True
            binding = saved_binding()
            _write(OUT / "protocol.json", {
                "schema": SCHEMA + "-protocol", "status": "frozen_before_clinical_passes",
                "binding": binding,
                "question": "recorded_initial_higher_minus_speech_threshold_pattern",
                "source_domain_retained_after_state_inference": True,
                "components_descriptive_points_only": True, **FLAGS})
            pin = _hash(OUT / "protocol.json")
            phase = "first_pair"
            first = private_pass(binding, "first")
            phase = "between_authentication"
            _progress(phase)
            require(saved_binding() == binding and _hash(OUT / "protocol.json") == pin)
            phase = "second_pair"
            second = private_pass(binding, "second")
            phase = "private_replay"
            _progress(phase)
            require(exact_private(first, second))
            phase = "final_authentication"
            _progress(phase)
            require(saved_binding() == binding and _hash(OUT / "protocol.json") == pin)
            _write(OUT / "aggregate.json", {
                "schema": SCHEMA + "-aggregate", "status": "completed_fixed_family",
                "protocol_sha256": pin, "effect": first.analysis.aggregate,
                "pair_parameters_sha256": first.pair.pair_digest,
                "two_full_private_passes_equal": True, **FLAGS})
            _progress("completed")
            _write(OUT / "completed.json", {
                "schema": SCHEMA + "-completed", "status": "completed_pending_saved_audit",
                "protocol_sha256": pin, "aggregate_sha256": _hash(OUT / "aggregate.json"),
                "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_saved_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if not created and type(error) is ValueError and error.args == ("d79_lock_held",):
            return {"status": "busy_no_execution", **FLAGS}
        if created:
            _failure(phase, error)
        return {"status": "closed_technical_failure", **FLAGS}


def authenticate_saved(require_audit=True):
    require(type(require_audit) is bool and OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()}
            == {"protocol.json", "aggregate.json", "completed.json", "progress.json"})
    protocol, aggregate, completed, progress = (
        _read(OUT / name) for name in
        ("protocol.json", "aggregate.json", "completed.json", "progress.json"))
    pins = {name: _hash(OUT / name) for name in
            ("protocol.json", "aggregate.json", "completed.json", "progress.json")}
    require(protocol.get("schema") == SCHEMA + "-protocol"
            and protocol.get("status") == "frozen_before_clinical_passes"
            and protocol.get("binding") == saved_binding()
            and protocol.get("source_domain_retained_after_state_inference") is True
            and protocol.get("components_descriptive_points_only") is True
            and aggregate.get("schema") == SCHEMA + "-aggregate"
            and aggregate.get("status") == "completed_fixed_family"
            and aggregate.get("protocol_sha256") == pins["protocol.json"]
            and aggregate.get("two_full_private_passes_equal") is True
            and _hex(aggregate.get("pair_parameters_sha256"))
            and effect.validate_report(aggregate.get("effect"))
            and completed.get("schema") == SCHEMA + "-completed"
            and completed.get("status") == "completed_pending_saved_audit"
            and completed.get("protocol_sha256") == pins["protocol.json"]
            and completed.get("aggregate_sha256") == pins["aggregate.json"]
            and completed.get("progress_sha256") == pins["progress.json"]
            and progress.get("phase") == "completed"
            and progress.get("schema") == SCHEMA + "-progress"
            and all(record.get(key) == value for record in
                    (protocol, aggregate, completed, progress) for key, value in FLAGS.items()))
    if require_audit:
        require(AUDIT.is_dir() and not AUDIT.is_symlink()
                and {path.name for path in AUDIT.iterdir()} == {"audit.json"})
        audit = _read(AUDIT / "audit.json")
        require(audit.get("schema") == SCHEMA + "-audit"
                and audit.get("status") == "saved_audit_passed"
                and audit.get("receipt_hashes") == pins
                and audit.get("source_or_model_loaded") is False
                and audit.get("private_cache_decoded") is False)
        pins["audit.json"] = _hash(AUDIT / "audit.json")
    return {"status": "saved_clinical_receipt_authenticated",
            "protocol": protocol, "aggregate": aggregate, "completed": completed,
            "receipt_hashes": pins, "source_or_model_loaded": False,
            "private_cache_decoded": False}


def audit_saved():
    try:
        with _locked_quiet():
            require(not AUDIT.exists() and not AUDIT.is_symlink())
            receipt = authenticate_saved(require_audit=False)
            AUDIT.mkdir(mode=0o700)
            _write(AUDIT / "audit.json", {
                "schema": SCHEMA + "-audit", "status": "saved_audit_passed",
                "receipt_hashes": receipt["receipt_hashes"],
                "source_or_model_loaded": False, "private_cache_decoded": False})
        return {"status": "saved_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return {"status": "closed_saved_audit_failure", **FLAGS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args()
    result = run() if args.run else audit_saved()
    print(json.dumps(result, sort_keys=True))
    return int(result["status"] in ("closed_technical_failure", "closed_saved_audit_failure"))


if __name__ == "__main__":
    raise SystemExit(main())
