"""D17 CGM source check against the current AI-READI Dexcom G6 files.

The D13 run ended with a recorded failure during its first source pass. This runner
checks the saved D13 records without requiring the current CGM files to match the D13
raw snapshot hash, records hashes of the current files in its own protocol, and then
repeats the D13 support check on them. --freeze writes the protocol, --run scans the CGM
files twice and requires both passes to agree, and --audit-receipts rechecks the saved
outputs without reading the CGM files. Outputs hold support flags only.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import traceback
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import bran_cgm_orthogonal_diagnostic_d13 as diagnostic
import bran_cgm_snapshot_d17 as d17
import run_bran_cgm_binding_diagnostic_d15 as d15
import run_bran_cgm_orthogonal_diagnostic_d13 as d13
import bran_phenotype_whitelist_diagnostic_v1 as upstream
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
PROTOCOL_PATH = ROOT / "BRAN_CGM_SNAPSHOT_D17_PROTOCOL_V1.json"
OUT = ROOT / "BRAN_CGM_SNAPSHOT_D17_ATTEMPT1"
SCHEMA = d17.SCHEMA
UPSTREAM_PROTOCOL_SHA256 = d13.UPSTREAM_PROTOCOL_SHA256
UPSTREAM_SUCCESS_SHA256 = d13.UPSTREAM_SUCCESS_SHA256
HISTORY_PROTOCOL_SHA256 = d15.D13_PROTOCOL_SHA256
HISTORY_FAILURE_SHA256 = d15.D13_FAILURE_SHA256
CODE_FILES = (
    "bran_cgm_target_io_v1.py",
    "bran_cgm_contract_stages_v1.py",
    "bran_cgm_orthogonal_diagnostic_d13.py",
    "run_bran_cgm_orthogonal_diagnostic_d13.py",
    "bran_cgm_binding_diagnostic_d15.py",
    "run_bran_cgm_binding_diagnostic_d15.py",
    "bran_independent_phenotype_preflight_v1.py",
    "test_bran_cgm_orthogonal_diagnostic_d13.py",
    "test_run_bran_cgm_orthogonal_diagnostic_d13.py",
    "test_bran_cgm_binding_diagnostic_d15.py",
    "test_run_bran_cgm_binding_diagnostic_d15.py",
    "bran_independent_phenotype_preflight_io_v1.py",
    "bran_phenotype_whitelist_diagnostic_v1.py",
    "bran_cgm_added_value_kernel_v1.py",
    "bran_fixed_subgroup_experiment_v1.py",
    "bran_other_disease_panel_experiment_v1.py",
    "run_bran_multisource_retinal_features_v2.py",
    "bran_cgm_snapshot_d17.py",
    "run_bran_cgm_snapshot_d17.py",
    "test_bran_cgm_snapshot_d17.py",
    "test_run_bran_cgm_snapshot_d17.py",
)
PHASES = ("history", "protocol", "first_projection", "independent_projection",
          "post_authentication", "aggregate", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "RuntimeError",
                           "OSError", "MemoryError", "PermissionError", "ImportError",
                           "FileNotFoundError", "AssertionError"})


def require(condition: bool) -> None:
    if not condition:
        raise ValueError("bran_cgm_snapshot_d17_runner_failed") from None


def _safe_error_class(error: BaseException) -> str:
    kind = type(error).__name__
    return kind if kind in ERROR_CLASSES else "other"


def _sha(path: Path) -> str:
    return d13._sha(path)


def _write(path: Path, value: dict) -> None:
    require(type(value) is dict and not path.exists() and not path.is_symlink())
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict)
    return value


def _code_hashes(root: Path) -> dict[str, str]:
    result = {}
    for name in CODE_FILES:
        path = root / name
        require(path.parent == root and not path.is_symlink())
        result[name] = _sha(path)
    return result


def _history(root: Path) -> dict:
    """Check the saved D13 protocol and failure records and the upstream run.

    The D13 raw CGM snapshot hash is checked for format only, not against current files.
    """
    d13_dir = root / d13.OUT.name
    d13_protocol_path = d13_dir / "protocol.json"
    d13_failure_path = d13_dir / "failure.json"
    require(_sha(d13_protocol_path) == HISTORY_PROTOCOL_SHA256)
    require(_sha(d13_failure_path) == HISTORY_FAILURE_SHA256)
    old_d13 = _read(d13_protocol_path)
    old_failure = _read(d13_failure_path)
    require(old_d13.get("schema") == d13.PROTOCOL_SCHEMA
            and old_d13.get("status") == "frozen_before_source_projection")
    require(old_failure.get("schema") == d13.SCHEMA + "-failure"
            and old_failure.get("status") == "closed_failure"
            and old_failure.get("phase") == "first_projection")
    require(old_d13.get("code_sha256") == d13._code_hashes(root))
    require(d13._sha(root / upstream.PROTOCOL) == UPSTREAM_PROTOCOL_SHA256)
    require(d13._sha(root / upstream.PATHS["success"]) == UPSTREAM_SUCCESS_SHA256)
    upstream_protocol = upstream.validate_protocol(root)
    audit = upstream.audit(root)
    require(audit["status"] == "authenticated_success"
            and audit["artifact_sha256"] == UPSTREAM_SUCCESS_SHA256)
    require(old_d13.get("cgm_manifest_sha256") == upstream_protocol["manifest_hashes"]["cgm"]
            and old_d13.get("measurement_sha256") == upstream_protocol["measurement_sha256"]
            and old_d13.get("source_hashes") == upstream_protocol["authentication"]["canonical_source_hashes"]
            and old_d13.get("support_receipt_sha256") == upstream_protocol["authentication"]["support_receipt_sha256"]
            and old_d13.get("outer_fold_sha256") == upstream_protocol["authentication"]["outer_fold_sha256"]
            and old_d13.get("inner_fold_sha256") == upstream_protocol["authentication"]["inner_fold_sha256"])
    require(d17.raw.valid_sha(old_d13.get("raw_cgm_joint_snapshot_sha256")))
    return {
        "old_d13": old_d13,
        "upstream": upstream_protocol,
        "d13_protocol_sha256": HISTORY_PROTOCOL_SHA256,
        "d13_failure_sha256": HISTORY_FAILURE_SHA256,
        "upstream_protocol_sha256": UPSTREAM_PROTOCOL_SHA256,
        "upstream_success_sha256": UPSTREAM_SUCCESS_SHA256,
    }


def _context(root: Path, protocol: dict):
    ids, outer, memberships = d13._context(root, protocol)
    require(type(ids) is tuple and len(ids) == len(set(ids)))
    return ids, outer, memberships


def _frozen(root: Path) -> tuple[dict, dict]:
    history = _history(root)
    value = _read(PROTOCOL_PATH)
    ids, _outer, _members = _context(root, history["upstream"])
    _paths, components = d17._component_snapshot(history["upstream"], ids)
    expected = d17.make_protocol(history, ids, components, _code_hashes(root))
    require(value == expected)
    return value, history


def _validate_protocol_without_raw_scan(root: Path) -> tuple[dict, dict]:
    """Check the saved D17 protocol without opening the CGM files."""
    history = _history(root)
    value = _read(PROTOCOL_PATH)
    d17._validate_components(value.get("component_bindings"))
    expected = d17.make_protocol(history, (), value["component_bindings"], _code_hashes(root))
    require(value == expected)
    return value, history


def _validate_aggregate(value: dict, protocol: dict, protocol_sha: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "support_flags",
        "current_component_bindings", "two_pass_equality", "source_rechecked", *d17.FLAGS,
    })
    require(value["schema"] == SCHEMA + "-aggregate"
            and value["status"] == "completed_source_qualification_only"
            and value["protocol_sha256"] == protocol_sha)
    diagnostic.validate_report(value["support_flags"])
    require(value["current_component_bindings"] == protocol["component_bindings"]
            and value["two_pass_equality"] is True and value["source_rechecked"] is True)
    require(all(value[key] == expected and type(value[key]) is type(expected)
                for key, expected in d17.FLAGS.items()))


def audit_receipts(root: Path = ROOT) -> dict:
    """Check the saved D17 outputs and their hashes without rescanning the CGM files."""
    root = Path(root)
    require(root == ROOT and PROTOCOL_PATH.is_file() and not PROTOCOL_PATH.is_symlink())
    protocol, _history_value = _validate_protocol_without_raw_scan(root)
    if not OUT.exists():
        return {"status": "frozen_not_run", "protocol_sha256": _sha(PROTOCOL_PATH), **d17.FLAGS}
    require(OUT.is_dir() and not OUT.is_symlink())
    allowed = {"protocol.json", "aggregate.json", "completed.json", "failure.json", "progress.json"}
    require({item.name for item in OUT.iterdir()} <= allowed)
    require((OUT / "protocol.json").is_file()
            and _read(OUT / "protocol.json") == protocol)
    success = (OUT / "completed.json").exists()
    failure = (OUT / "failure.json").exists()
    require(not (success and failure))
    progress_path = OUT / "progress.json"
    if progress_path.exists():
        progress = _read(progress_path)
        require(set(progress) == {"schema", "status", "phase"}
                and progress["schema"] == SCHEMA + "-progress"
                and progress["status"] in {"running", "completed", "failed"}
                and progress["phase"] in PHASES)
    else:
        progress = None
    protocol_sha = _sha(OUT / "protocol.json")
    if success:
        require(not failure and progress == {"schema": SCHEMA + "-progress",
                                             "status": "completed", "phase": "completed"})
        aggregate = _read(OUT / "aggregate.json")
        _validate_aggregate(aggregate, protocol, protocol_sha)
        completed = _read(OUT / "completed.json")
        require(set(completed) == {"schema", "status", "protocol_sha256", "aggregate_sha256", *d17.FLAGS}
                and completed["schema"] == SCHEMA + "-completed"
                and completed["status"] == "completed_source_qualification_only"
                and completed["protocol_sha256"] == protocol_sha
                and completed["aggregate_sha256"] == _sha(OUT / "aggregate.json")
                and all(completed[key] == expected and type(completed[key]) is type(expected)
                        for key, expected in d17.FLAGS.items()))
        return {"status": "authenticated_completed", "protocol_sha256": protocol_sha, **d17.FLAGS}
    if failure:
        require(not success and progress is not None and progress["status"] == "failed")
        failed = _read(OUT / "failure.json")
        require(set(failed) == {"schema", "status", "phase", "error_class", "code_only_frames",
                                "exception_text_emitted", *d17.FLAGS}
                and failed["schema"] == SCHEMA + "-failure"
                and failed["status"] == "closed_failure"
                and failed["phase"] in PHASES
                and failed["error_class"] in ERROR_CLASSES | {"other"}
                and failed["exception_text_emitted"] is False
                and type(failed["code_only_frames"]) is list
                and len(failed["code_only_frames"]) <= 8
                and all(set(frame) == {"file", "line"}
                        and frame["file"] in CODE_FILES
                        and type(frame["line"]) is int and frame["line"] > 0
                        for frame in failed["code_only_frames"])
                and all(failed[key] == expected and type(failed[key]) is type(expected)
                        for key, expected in d17.FLAGS.items()))
        return {"status": "authenticated_closed_failure", "phase": failed["phase"], **d17.FLAGS}
    require(progress is None or progress["status"] == "running")
    return {"status": "in_progress", "phase": progress["phase"] if progress else "protocol", **d17.FLAGS}


def freeze(root: Path = ROOT) -> dict:
    root = Path(root)
    require(root == ROOT and not PROTOCOL_PATH.exists() and not PROTOCOL_PATH.is_symlink()
            and not OUT.exists() and not OUT.is_symlink())
    try:
        with quiet():
            with LOCK.open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **d17.FLAGS}
                with threadpool_limits(limits=2):
                    return _freeze_locked(root)
    except BaseException as error:
        return {"status": "blocked_without_disclosure", "error_class": _safe_error_class(error),
                "contents_emitted": False, **d17.FLAGS}


def _freeze_locked(root: Path) -> dict:
    require(not PROTOCOL_PATH.exists() and not PROTOCOL_PATH.is_symlink()
            and not OUT.exists() and not OUT.is_symlink())
    history = _history(root)
    ids, _outer, _members = _context(root, history["upstream"])
    _paths, components = d17._component_snapshot(history["upstream"], ids)
    protocol = d17.make_protocol(history, ids, components, _code_hashes(root))
    _write(PROTOCOL_PATH, protocol)
    return {"status": "frozen_for_main_review", "protocol_sha256": _sha(PROTOCOL_PATH), **d17.FLAGS}


def _project(root: Path, protocol: dict, upstream_protocol: dict, replay: bool):
    ids, outer, memberships = _context(root, upstream_protocol)
    paths, components = d17._component_snapshot(upstream_protocol, ids)
    require(components == protocol["component_bindings"])
    directory = Path(upstream_protocol["data_roots"]["dataset_root"]) / d17.SOURCE_RELATIVE
    masks = np.zeros((len(ids), len(diagnostic.STAGES)), dtype=bool)
    for index, path in enumerate(paths):
        if path is None:
            continue
        expected = directory / ids[index] / (ids[index] + "_DEX.json")
        require(path == expected and path.resolve().is_relative_to(directory.resolve()))
        masks[index, :] = d13._scan_file(path, ids[index], replay)
    report = diagnostic.support_report(masks, memberships, outer)
    _paths_after, after = d17._component_snapshot(upstream_protocol, ids)
    require(after == components)
    return report, (ids, outer, memberships, masks), components


def _roles_equal(first, second) -> bool:
    ids_a, folds_a, members_a, masks_a = first
    ids_b, folds_b, members_b, masks_b = second
    return (ids_a == ids_b and np.array_equal(folds_a, folds_b)
            and set(members_a) == set(members_b)
            and all(np.array_equal(members_a[key], members_b[key]) for key in members_a)
            and np.array_equal(masks_a, masks_b))


def _progress(out: Path, phase: str, status: str = "running") -> None:
    require(phase in PHASES and status in {"running", "completed", "failed"})
    temporary = out / "progress.tmp"
    value = {"schema": SCHEMA + "-progress", "status": status, "phase": phase}
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, out / "progress.json")


def _failure(out: Path, phase: str, error: BaseException) -> None:
    if (out / "completed.json").exists() or (out / "failure.json").exists():
        return
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent == ROOT and path.name in CODE_FILES:
            frames.append({"file": path.name, "line": frame.lineno})
    kind = type(error).__name__
    _write(out / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_failure",
        "phase": phase if phase in PHASES else "protocol",
        "error_class": kind if kind in ERROR_CLASSES else "other",
        "code_only_frames": frames[:8], "exception_text_emitted": False,
        **d17.FLAGS,
    })
    _progress(out, phase if phase in PHASES else "protocol", "failed")


def _execute_lifecycle(out: Path, protocol: dict, project, reauthenticate):
    """Run the two projections, compare them and write the outputs.

    project and reauthenticate are passed in so that tests can supply synthetic data.
    """
    require(not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    phase = "protocol"
    try:
        _write(out / "protocol.json", protocol)
        _progress(out, phase)
        protocol_sha = _sha(out / "protocol.json")
        phase = "first_projection"
        _progress(out, phase)
        first, roles_a, bind_a = project(False)
        diagnostic.validate_report(first)
        phase = "independent_projection"
        _progress(out, phase)
        second, roles_b, bind_b = project(True)
        diagnostic.validate_report(second)
        require(first == second and bind_a == bind_b and _roles_equal(roles_a, roles_b))
        phase = "post_authentication"
        _progress(out, phase)
        reauthenticate(roles_a, bind_a)
        phase = "aggregate"
        _progress(out, phase)
        aggregate = {
            "schema": SCHEMA + "-aggregate", "status": "completed_source_qualification_only",
            "protocol_sha256": protocol_sha, "support_flags": first,
            "current_component_bindings": bind_a,
            "two_pass_equality": True, "source_rechecked": True,
            **d17.FLAGS,
        }
        _write(out / "aggregate.json", aggregate)
        phase = "completed"
        _write(out / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_source_qualification_only",
            "protocol_sha256": protocol_sha, "aggregate_sha256": _sha(out / "aggregate.json"),
            **d17.FLAGS,
        })
        _progress(out, phase, "completed")
        return {"status": "completed_source_qualification_only", **d17.FLAGS}
    except BaseException as error:
        try:
            _failure(out, phase, error)
        except BaseException:
            pass
        return {"status": "closed_failure", "phase": phase, **d17.FLAGS}


def _run_locked(root: Path) -> dict:
    require(root == ROOT and not OUT.exists() and not OUT.is_symlink())
    protocol, history = _frozen(root)

    def project(replay: bool):
        return _project(root, protocol, history["upstream"], replay)

    def reauthenticate(roles, components):
        updated_protocol, updated_history = _frozen(root)
        require(updated_protocol == protocol and updated_history == history)
        ids = roles[0]
        _paths, current = d17._component_snapshot(history["upstream"], ids)
        require(current == components and _code_hashes(root) == protocol["code_sha256"])

    return _execute_lifecycle(OUT, protocol, project, reauthenticate)


def run(root: Path = ROOT) -> dict:
    try:
        with quiet():
            with LOCK.open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **d17.FLAGS}
                with threadpool_limits(limits=2):
                    return _run_locked(Path(root))
    except BaseException:
        return {"status": "closed_failure_or_busy", **d17.FLAGS}


def main() -> int:
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--run", action="store_true")
    action.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args()
    if args.freeze:
        result = freeze()
    elif args.audit_receipts:
        try:
            with quiet():
                result = audit_receipts()
        except BaseException as error:
            result = {"status": "receipt_audit_failed", "error_class": _safe_error_class(error),
                      "contents_emitted": False, **d17.FLAGS}
    else:
        result = run()
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("status") in {"frozen_for_main_review", "completed_source_qualification_only",
                                          "authenticated_completed", "authenticated_closed_failure",
                                          "frozen_not_run", "in_progress"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
