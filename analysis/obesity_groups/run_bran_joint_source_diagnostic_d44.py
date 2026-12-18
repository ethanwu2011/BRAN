"""Runner for the source-only D44 attribution of D40 joint support."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

import bran_joint_source_diagnostic_d44 as d44
import run_bran_cgm_observed_source_d40 as d40_source
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_JOINT_SOURCE_DIAGNOSTIC_D44_ATTEMPT1"
SCHEMA = "bran-joint-source-diagnostic-d44-v1"
ERROR = "bran_joint_source_diagnostic_d44_runner_failed"
CODE = tuple(sorted(set(d40_source.CODE) | {
    "bran_joint_source_diagnostic_d44.py",
    "test_bran_joint_source_diagnostic_d44.py",
    "run_bran_joint_source_diagnostic_d44.py",
    "test_run_bran_joint_source_diagnostic_d44.py",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D44_JOINT_SOURCE_DIAGNOSTIC_DESIGN.txt",
}))
PHASES = (
    "authentication", "protocol", "first_projection", "independent_projection",
    "context_recheck", "post_authentication", "aggregate", "completed",
)
ERROR_CLASSES = frozenset({
    "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
    "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError", "UnicodeError", "OverflowError", "IndexError",
})
FLAGS = {
    "patient_content_serialized": False,
    "identifiers_dates_values_metrics_or_person_predicates_emitted": False,
    "exact_counts_or_small_cells_emitted": False,
    "target_distributions_computed": False,
    "clinical_effect_computed": False,
    "models_fitted": 0,
    "historical_D13_D17_gates_changed_or_claimed_passed": False,
    "D40_joint_support_changed_or_claimed_passed": False,
    "diagnostic_only_date_selected_hba1c_used_for_admission": False,
}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def _hash_map(paths: dict[str, Path]) -> dict[str, str]:
    require(type(paths) is dict and all(
        path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
        for path in paths.values()))
    return {name: sha(path) for name, path in paths.items()}


def parent_paths() -> dict[str, Path]:
    paths = dict(d40_source._receipt_paths())
    for name in ("protocol", "progress", "aggregate", "completed"):
        paths["d40_" + name] = d40_source.OUT / (name + ".json")
    require(len(paths) == len(set(paths)))
    return paths


def code_hashes() -> dict[str, str]:
    return {name: sha(ROOT / name) for name in CODE}


def read(path: Path) -> dict:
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


def write_new(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent == OUT and OUT.is_dir()
            and not OUT.is_symlink() and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def progress(phase: str, status: str = "running") -> None:
    require(phase in PHASES and status in {"running", "completed", "failed"})
    temporary = OUT / "progress.next.json"
    write_new(temporary, {"schema": SCHEMA + "-progress", "phase": phase,
                          "status": status, **FLAGS})
    os.replace(temporary, OUT / "progress.json")


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePreflight:
    d40_audit: dict
    d40_support: dict
    parent_sha256: dict[str, str]
    code_sha256: dict[str, str]

    def __repr__(self) -> str:
        return "<PrivateD44Preflight withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def preflight() -> PrivatePreflight:
    """Check the completed D40 run and its parent runs once before source projection."""
    audit = d40_source.audit_receipts()
    require(audit.get("status") == "receipt_audit_passed_without_source_projection")
    parent = read(d40_source.OUT / "protocol.json")
    frozen_pin = sha(d40_source.OUT / "protocol.json")
    aggregate = read(d40_source.OUT / "aggregate.json")
    d40_source.validate_aggregate(aggregate, frozen_pin)
    support = aggregate["observed_source_support"]
    d40_source.validate_support(support)
    require(support["status"] == "unsupported"
            and audit["protocol_sha256"] == frozen_pin
            and audit["aggregate_sha256"] == sha(d40_source.OUT / "aggregate.json")
            and parent["cohort"] == "original_recorded_t2d_history")
    return PrivatePreflight(audit, support, _hash_map(parent_paths()), code_hashes())


def context_binding(context) -> dict:
    (frozen, _history, _ids, _outer, _memberships, _paths, components), clinical = context
    require(type(frozen) is dict and type(components) is dict and type(clinical) is dict)
    return {
        "d17_component_bindings": components,
        "d17_fold_hashes": frozen["fold_hashes"],
        "d17_canonical_population": frozen["canonical_population"],
        "clinical_source_sha256": clinical,
    }


def _parent_context_binding() -> dict:
    parent = read(d40_source.OUT / "protocol.json")
    return {name: parent[name] for name in (
        "d17_component_bindings", "d17_fold_hashes",
        "d17_canonical_population", "clinical_source_sha256")}


def protocol(pre: PrivatePreflight, context) -> dict:
    require(type(pre) is PrivatePreflight
            and context_binding(context) == _parent_context_binding())
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_private_predicate_projection",
        "definition": "independent_predicate_attribution_only_no_D40_rescue",
        "cohort": "original_recorded_t2d_history",
        "roles": "original_discovery_0_1_2_validation_3_replication_4",
        "d40_receipt": pre.d40_audit,
        "d40_joint_support": pre.d40_support,
        "parent_sha256": pre.parent_sha256,
        "code_sha256": pre.code_sha256,
        "context_binding": context_binding(context),
        "source_contract": d40_source.d40.CONTRACT,
        "predicate_names": list(d44.STAGES),
        "support_floors": {"discovery": 80, "validation": 40,
                           "replication": 40, "each_discovery_fold": 10},
        "named_and_positional_full_clinical_projection": True,
        "independent_private_predicate_replay": True,
        "shared_lock": True,
        "threads": 2,
        **FLAGS,
    }


def project(context, positional: bool):
    """Classify each original cohort person with independent source branches."""
    (frozen, history, ids, outer, memberships, paths, _components), _clinical = context
    require(type(ids) is tuple and type(outer) is np.ndarray
            and type(memberships) is dict and "t2d_history" in memberships
            and len(paths) == len(ids) == len(outer)
            and type(positional) is bool)
    upstream = history["upstream"]
    participants, visits, hba1c, _days = d40_source._clinical_projection(
        upstream, ids, positional)
    directory = (Path(upstream["data_roots"]["dataset_root"])
                 / d40_source.source.d17.d17.SOURCE_RELATIVE)
    group = np.asarray(memberships["t2d_history"], dtype=bool)
    require(group.shape == (len(ids),))
    diagnostics = []
    for index, person in enumerate(ids):
        if not group[index]:
            diagnostics.append(None)
            continue
        path = paths[index]
        trace_text = None
        expected = directory / person / (person + "_DEX.json")
        require(expected.resolve().is_relative_to(directory.resolve()))
        if path is not None:
            require(path == expected and path.is_file() and not path.is_symlink()
                    and path.resolve().is_relative_to(directory.resolve()))
            if path.stat().st_size <= d40_source.d40.d13.SOURCE_MAX_FILE_BYTES:
                try:
                    trace_text = path.read_text(encoding="utf-8")
                except UnicodeError:
                    trace_text = ""
            else:
                trace_text = ""
        elif expected.exists():
            require(expected.is_file() and not expected.is_symlink())
            trace_text = ""
        diagnostics.append(d44.diagnose_person(
            person, participants[person], visits[person], hba1c[person], trace_text,
            global_visit_ids_unique=True))
    return tuple(diagnostics)


def private_equal(first, second) -> bool:
    try:
        return (type(first) is tuple and type(second) is tuple
                and len(first) == len(second)
                and all((a is None and b is None)
                        or (a is not None and b is not None and d44.private_equal(a, b))
                        for a, b in zip(first, second)))
    except (TypeError, ValueError, AttributeError):
        return False


def support(diagnostics, context) -> dict:
    (_frozen, _history, ids, outer, memberships, _paths, _components), _clinical = context
    require(type(diagnostics) is tuple and len(diagnostics) == len(ids))
    result = d44.aggregate_support(diagnostics, memberships, outer)
    d44.validate_report(result)
    return result


def validate_aggregate(value: dict, frozen_pin: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "qualification",
        "independent_private_predicate_replay",
        "source_context_receipts_and_code_rechecked", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "completed_diagnostic_only"
        and value["protocol_sha256"] == frozen_pin
        and value["independent_private_predicate_replay"] is True
        and value["source_context_receipts_and_code_rechecked"] is True
        and all(type(value[key]) is type(expected) and value[key] == expected
                for key, expected in FLAGS.items()))
    d44.validate_report(value["qualification"])


def aggregate(report: dict, frozen_pin: str) -> dict:
    d44.validate_report(report)
    result = {
        "schema": SCHEMA + "-aggregate", "status": "completed_diagnostic_only",
        "protocol_sha256": frozen_pin, "qualification": report,
        "independent_private_predicate_replay": True,
        "source_context_receipts_and_code_rechecked": True,
        **FLAGS,
    }
    validate_aggregate(result, frozen_pin)
    return result


def postflight(pre: PrivatePreflight, original_context, frozen_pin: str) -> None:
    require(_hash_map(parent_paths()) == pre.parent_sha256
            and code_hashes() == pre.code_sha256
            and d40_source.context_equal(original_context, d40_source.source_context())
            and context_binding(original_context) == _parent_context_binding()
            and sha(OUT / "protocol.json") == frozen_pin)


def _failure(phase: str, error: BaseException) -> None:
    require(OUT.is_dir() and not (OUT / "completed.json").exists()
            and not (OUT / "failure.json").exists())
    safe_phase = phase if phase in PHASES else "authentication"
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent == ROOT and path.name in {Path(name).name for name in CODE}:
            item = {"file": path.name, "line": frame.lineno}
            if item not in frames:
                frames.append(item)
    write_new(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_failure",
        "phase": safe_phase, "error": ERROR,
        "error_class": type(error).__name__ if type(error).__name__ in ERROR_CLASSES else "other",
        "code_only_frames": frames[:8], "exception_text_emitted": False, **FLAGS,
    })
    progress(safe_phase, "failed")


def _run_locked() -> dict:
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    state = {"phase": "authentication"}
    try:
        progress("authentication")
        pre = preflight()
        original_context = d40_source.source_context()
        state["phase"] = "protocol"
        frozen = protocol(pre, original_context)
        write_new(OUT / "protocol.json", frozen)
        frozen_pin = sha(OUT / "protocol.json")
        progress("protocol")
        state["phase"] = "first_projection"
        progress("first_projection")
        first = project(original_context, False)
        first_report = support(first, original_context)
        state["phase"] = "independent_projection"
        progress("independent_projection")
        second = project(original_context, True)
        second_report = support(second, original_context)
        require(private_equal(first, second) and first_report == second_report)
        state["phase"] = "context_recheck"
        progress("context_recheck")
        state["phase"] = "post_authentication"
        progress("post_authentication")
        postflight(pre, original_context, frozen_pin)
        state["phase"] = "aggregate"
        progress("aggregate")
        value = aggregate(first_report, frozen_pin)
        write_new(OUT / "aggregate.json", value)
        state["phase"] = "completed"
        progress("completed", "completed")
        write_new(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "authenticated_completed",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS,
        })
        return {"status": "completed_pending_independent_receipt_audit", **FLAGS}
    except BaseException as error:
        try:
            _failure(state["phase"], error)
        except BaseException:
            pass
        return {"status": "closed_failure", "phase": state["phase"], **FLAGS}


def run() -> dict:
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


def audit_receipts() -> dict:
    """Check the saved run records without source projection or a new source scan."""
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    frozen = read(OUT / "protocol.json")
    require(set(frozen) == {
        "schema", "status", "definition", "cohort", "roles", "d40_receipt",
        "d40_joint_support", "parent_sha256", "code_sha256", "context_binding",
        "source_contract", "predicate_names", "support_floors",
        "named_and_positional_full_clinical_projection",
        "independent_private_predicate_replay", "shared_lock", "threads", *FLAGS}
        and frozen["schema"] == SCHEMA + "-protocol"
        and frozen["status"] == "frozen_before_private_predicate_projection"
        and frozen["definition"] == "independent_predicate_attribution_only_no_D40_rescue"
        and frozen["cohort"] == "original_recorded_t2d_history"
        and frozen["roles"] == "original_discovery_0_1_2_validation_3_replication_4"
        and frozen["source_contract"] == d40_source.d40.CONTRACT
        and frozen["predicate_names"] == list(d44.STAGES)
        and frozen["support_floors"] == {"discovery": 80, "validation": 40,
                                         "replication": 40, "each_discovery_fold": 10}
        and frozen["named_and_positional_full_clinical_projection"] is True
        and frozen["independent_private_predicate_replay"] is True
        and frozen["shared_lock"] is True and frozen["threads"] == 2
        and type(frozen["parent_sha256"]) is dict
        and set(frozen["parent_sha256"]) == set(parent_paths())
        and all(_hex(value) for value in frozen["parent_sha256"].values())
        and frozen["parent_sha256"] == _hash_map(parent_paths())
        and type(frozen["code_sha256"]) is dict
        and set(frozen["code_sha256"]) == set(CODE)
        and all(_hex(value) for value in frozen["code_sha256"].values())
        and frozen["code_sha256"] == code_hashes()
        and frozen["context_binding"] == _parent_context_binding()
        and all(type(frozen[key]) is type(expected) and frozen[key] == expected
                for key, expected in FLAGS.items()))
    parent_audit = d40_source.audit_receipts()
    require(frozen["d40_receipt"] == parent_audit
            and parent_audit["status"] == "receipt_audit_passed_without_source_projection")
    parent_aggregate = read(d40_source.OUT / "aggregate.json")
    d40_source.validate_aggregate(parent_aggregate, frozen["parent_sha256"]["d40_protocol"])
    require(frozen["d40_joint_support"] == parent_aggregate["observed_source_support"]
            and frozen["d40_joint_support"]["status"] == "unsupported")
    frozen_pin = sha(OUT / "protocol.json")
    value = read(OUT / "aggregate.json")
    validate_aggregate(value, frozen_pin)
    require(read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed",
        "status": "completed", **FLAGS}
        and read(OUT / "completed.json") == {
            "schema": SCHEMA + "-completed", "status": "authenticated_completed",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
    return {"status": "receipt_audit_passed_without_source_projection",
            "protocol_sha256": frozen_pin,
            "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS}


def main() -> int:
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
        "receipt_audit_passed_without_source_projection"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
