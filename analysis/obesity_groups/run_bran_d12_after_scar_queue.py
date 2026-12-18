"""Sequencer that waits for the D12 SCAR case-source run, then runs the D12 cardiovascular and platelet jobs."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_bran_cardiovascular_d12 as cardiovascular
import run_bran_platelet_course_d12 as platelet
import run_bran_scar_case_source_d12 as scar
from run_bran_multisource_retinal_features_v2 import LOCK, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_D12_AFTER_SCAR_QUEUE_ATTEMPT1"
PARENT_PROTOCOL_SHA256 = "f3c705848aaf4bd02da67fd5dff5880800c66dd84783c390ef2926df2b84aca8"
DEADLINE_UTC = datetime(2026, 10, 1, 5, 30, tzinfo=timezone.utc)
SLEEP_SECONDS = 20
SCAR_FLAGS = scar.FLAGS.copy()
CV_FLAGS = cardiovascular.FLAGS.copy()
PLATE_FLAGS = platelet.FLAGS.copy()
CODE_NAMES = tuple(sorted(set((*scar.CODE, *cardiovascular.CODE, *platelet.CODE,
                               scar.SPEC.relative_to(ROOT).as_posix(),
                               "run_bran_d12_after_scar_queue.py",
                               "test_run_bran_d12_after_scar_queue.py"))))
THREAD_ENV = {name: "2" for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError("bran_d12_after_scar_queue_contract_failed") from None


def read_json(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink()
            and path.stat().st_nlink == 1 and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict)
    return value


def sha_if_file(path: Path) -> str | None:
    return sha(path) if path.is_file() and not path.is_symlink() else None


def _code_hashes() -> dict[str, str]:
    return {name: sha(ROOT / name) for name in CODE_NAMES}


def bind_code() -> dict:
    return {
        "schema": "bran-d12-after-scar-finite-queue-v1",
        "parent_protocol_sha256": PARENT_PROTOCOL_SHA256,
        "target_order": ["cardiovascular", "platelet"],
        "deadline_utc": DEADLINE_UTC.isoformat().replace("+00:00", "Z"),
        "sleep_seconds_max": SLEEP_SECONDS,
        "child_numerical_threads": 2,
        "code_sha256": _code_hashes(),
        "patient_level_output_emitted": False,
        "small_cells_emitted": False,
        "clinical_success_claim": False,
    }


def check_code(protocol: dict) -> None:
    require(sha_if_file(scar.OUT / "protocol.json") == PARENT_PROTOCOL_SHA256)
    require(protocol == bind_code())
    require(read_json(OUT / "protocol.json") == protocol)


def _parent_protocol_ok() -> dict:
    path = scar.OUT / "protocol.json"
    require(sha_if_file(path) == PARENT_PROTOCOL_SHA256)
    protocol = read_json(path)
    binding = protocol.get("binding")
    require(type(binding) is dict and binding.get("spec_sha256") == sha(scar.SPEC)
            and binding.get("code_sha256") == {
                name: sha(ROOT / name) for name in scar.CODE}
            and protocol == scar._protocol(binding))
    require(protocol.get("schema") == "bran-scar-case-source-d12-protocol-v1"
            and protocol.get("status") == "frozen_before_case_source_rows"
            and set(protocol) == {"schema", "status", "binding", "index", "selection",
                                 "roles", "state", "admitted_category_threshold",
                                 "state_inference_gate", "categories", *SCAR_FLAGS})
    return protocol


def _parent_failure_receipt(path: Path, protocol: dict) -> bool:
    receipt = read_json(path)
    status = receipt.get("status")
    if status == "closed_role_coverage_failure":
        require(receipt == {"status": status, **SCAR_FLAGS})
        return True
    if status == "technical_failure":
        require(receipt == {"status": status,
                            "error": scar.ERROR,
                            "phase": receipt.get("phase"), **SCAR_FLAGS}
                and receipt["phase"] in scar.PHASES)
        return True
    return False


def parent_terminal() -> str | None:
    """Return success or failure only from the saved, protocol-bound records."""
    if not scar.OUT.is_dir() or scar.OUT.is_symlink():
        return None
    protocol_path = scar.OUT / "protocol.json"
    if not protocol_path.exists():
        return None
    protocol = _parent_protocol_ok()
    names = {item.name for item in scar.OUT.iterdir()}
    require(names <= {"protocol.json", "aggregate.json", "progress.json",
                      "completed.json", "audit.json", "audit_failure.json",
                      "failure.json", "progress.next.json"})

    # An explicit audit failure is terminal and outranks any apparent success.
    audit_failure = scar.OUT / "audit_failure.json"
    if audit_failure.exists():
        require(_parent_failure_receipt(audit_failure, protocol))
        return "parent_audit_failed"

    failure = scar.OUT / "failure.json"
    if failure.exists():
        require(_parent_failure_receipt(failure, protocol))
        return "parent_run_failed"

    required = {"protocol.json", "aggregate.json", "progress.json",
                "completed.json", "audit.json"}
    if not required <= names:
        return None
    require(names == required)
    aggregate_path = scar.OUT / "aggregate.json"
    completed = read_json(scar.OUT / "completed.json")
    aggregate = read_json(aggregate_path)
    progress = read_json(scar.OUT / "progress.json")
    audit = read_json(scar.OUT / "audit.json")
    inferred = aggregate.get("fresh_state_inferred_for_supported_categories")
    require(type(inferred) is bool and aggregate == scar._aggregate(
        aggregate.get("support"), inferred, PARENT_PROTOCOL_SHA256))
    require(completed == {"status": "completed_case_source_and_fresh_state_only",
        "protocol_sha256": PARENT_PROTOCOL_SHA256,
        "aggregate_sha256": sha(aggregate_path), **SCAR_FLAGS})
    require(progress == {"phase": "completed", **SCAR_FLAGS})
    require(audit == {"status": "independent_case_source_replay_passed",
        "protocol_sha256": PARENT_PROTOCOL_SHA256,
        "aggregate_sha256": sha(aggregate_path), **SCAR_FLAGS})
    return "parent_audit_passed"


def lock_is_free() -> bool:
    try:
        with LOCK.open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)
        return True
    except BlockingIOError:
        return False


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _remaining(deadline: datetime) -> float:
    return max(0.0, (deadline - utc_now()).total_seconds())


def _pause(deadline: datetime) -> bool:
    remaining = _remaining(deadline)
    if remaining <= 0:
        return False
    time.sleep(min(float(SLEEP_SECONDS), remaining))
    return True


def wait_for_parent_and_lock(deadline: datetime) -> str:
    while _remaining(deadline) > 0:
        state = parent_terminal()
        if state is not None and lock_is_free():
            return state
        if not _pause(deadline):
            break
    return "deadline_before_parent_and_lock"


def wait_for_lock(deadline: datetime) -> bool:
    while _remaining(deadline) > 0:
        if lock_is_free():
            return True
        if not _pause(deadline):
            break
    return False


def child(script: str, arguments: tuple[str, ...], protocol: dict) -> int:
    check_code(protocol)
    result = subprocess.run([sys.executable, str(ROOT / script), *arguments],
        cwd=ROOT, env={**os.environ, **THREAD_ENV}, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=False)
    return int(result.returncode)


def _frozen_binding_ok(path: Path, protocol: dict, code_names: tuple[str, ...]) -> bool:
    saved = read_json(path)
    bound = saved.get("code_sha256")
    require(type(bound) is dict and set(bound) == set(code_names)
            and all(bound[name] == protocol["code_sha256"][name] for name in code_names))
    require(all(sha(ROOT / name) == bound[name] for name in code_names))
    return True


def _cv_receipts(stage: str, queue_protocol: dict) -> dict:
    out = cardiovascular.OUT
    require(out.is_dir() and not out.is_symlink())
    names = {path.name for path in out.iterdir()}
    expected_names = {"protocol.json", "frozen_code", "aggregate.json", "completed.json"}
    if stage == "audit":
        expected_names |= {"audit_receipt.json"}
    require(names == expected_names)
    frozen = read_json(out / "protocol.json")
    require(frozen.get("schema") == "bran-cardiovascular-d12-protocol-v1"
            and frozen.get("status") ==
                "frozen_before_retinal_route_inference_and_effect_fitting")
    _frozen_binding_ok(out / "protocol.json", queue_protocol, tuple(cardiovascular.CODE))
    binding = frozen.get("binding")
    require(type(binding) is dict and frozen == cardiovascular.protocol(binding)
            and binding.get("d11", {}).get("protocol_sha256") ==
                cardiovascular.D11_PROTOCOL_SHA256
            and binding.get("d11", {}).get("aggregate_sha256") ==
                cardiovascular.D11_AGGREGATE_SHA256)
    cardiovascular.verify_code(frozen)
    aggregate = read_json(out / "aggregate.json")
    cardiovascular.validate_aggregate(aggregate)
    aggregate_hash = sha(out / "aggregate.json")
    protocol_hash = sha(out / "protocol.json")
    expected_status = ("completed_pending_independent_replay" if stage == "run"
                       else "completed_pending_independent_replay")
    require(read_json(out / "completed.json") == {
        "status": expected_status, "protocol_sha256": protocol_hash,
        "aggregate_sha256": aggregate_hash, **CV_FLAGS})
    result = {"protocol_sha256": protocol_hash,
              "aggregate_sha256": aggregate_hash,
              "completed_sha256": sha(out / "completed.json")}
    if stage == "audit":
        receipt = read_json(out / "audit_receipt.json")
        require(receipt == {
            "status": "independent_full_source_state_readout_bootstrap_replay_passed",
            "protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
            "completed_sha256": result["completed_sha256"],
            "source_rows_reread": True, "r7_checkpoints_reloaded": True,
            "effects_refitted": True, **CV_FLAGS})
        result["audit_sha256"] = sha(out / "audit_receipt.json")
    return result


def _plate_receipts(stage: str, queue_protocol: dict) -> dict:
    out = platelet.OUT
    require(out.is_dir() and not out.is_symlink())
    names = {path.name for path in out.iterdir()}
    expected_names = {"protocol.json", "aggregate.json", "pending.json", "progress.json"}
    if stage == "audit":
        expected_names |= {"audit.json", "completed.json"}
    require(names == expected_names)
    frozen = read_json(out / "protocol.json")
    require(frozen.get("schema") == "bran-platelet-course-d12-protocol-v1"
            and frozen.get("status") ==
                "frozen_before_source_rows_state_replay_and_effect")
    binding = frozen.get("binding")
    require(type(binding) is dict and frozen == platelet.protocol(binding)
            and binding.get("d11", {}).get("protocol_sha256") == platelet.D11_PROTOCOL_PIN
            and binding.get("d11", {}).get("aggregate_sha256") == platelet.D11_AGGREGATE_PIN
            and binding.get("code_sha256") == {
        name: queue_protocol["code_sha256"][name] for name in platelet.CODE})
    require(all(sha(ROOT / name) == digest for name, digest in binding["code_sha256"].items()))
    aggregate = read_json(out / "aggregate.json")
    platelet._validate_aggregate(aggregate, out / "protocol.json")
    protocol_hash = sha(out / "protocol.json")
    aggregate_hash = sha(out / "aggregate.json")
    require(read_json(out / "pending.json") == {
        "status": "pending_independent_replay", "protocol_sha256": protocol_hash,
        "aggregate_sha256": aggregate_hash, **PLATE_FLAGS})
    expected_phase = "pending_independent_replay" if stage == "run" else "completed"
    require(read_json(out / "progress.json") == {"phase": expected_phase, **PLATE_FLAGS})
    result = {"protocol_sha256": protocol_hash,
              "aggregate_sha256": aggregate_hash}
    if stage == "audit":
        audit_hash = sha(out / "audit.json")
        require(read_json(out / "audit.json") == {
            "status": "independent_source_state_readout_bootstrap_replay_passed",
            "protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
            **PLATE_FLAGS})
        completed_hash = sha(out / "completed.json")
        require(read_json(out / "completed.json") == {
            "status": "authenticated_completed", "protocol_sha256": protocol_hash,
            "aggregate_sha256": aggregate_hash, "audit_sha256": audit_hash,
            **PLATE_FLAGS})
        result.update({"audit_sha256": audit_hash, "completed_sha256": completed_hash})
    return result


def _target_config(name: str):
    if name == "cardiovascular":
        return (cardiovascular.OUT, "run_bran_cardiovascular_d12.py",
                ("--execute-approved",), "--audit", _cv_receipts)
    if name == "platelet":
        return (platelet.OUT, "run_bran_platelet_course_d12.py",
                tuple(), "--audit", _plate_receipts)
    raise ValueError("unknown_target") from None


def _record(statuses: dict, path: Path, name: str, value: dict) -> None:
    require(name not in statuses)
    statuses[name] = value
    save_json(path, statuses)


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".next")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _wait_before_stage(deadline: datetime, protocol: dict) -> bool:
    while _remaining(deadline) > 0:
        check_code(protocol)
        if lock_is_free():
            return True
        if not _pause(deadline):
            return False
    return False


def run_target(name: str, protocol: dict, statuses: dict, status_path: Path,
               deadline: datetime) -> None:
    out, script, run_args, audit_arg, validate = _target_config(name)
    run_name, audit_name = f"{name}_run", f"{name}_audit"
    if out.exists() or out.is_symlink():
        _record(statuses, status_path, run_name,
                {"status": "preexisting_target_not_restarted", "exit_code": None})
        _record(statuses, status_path, audit_name,
                {"status": "skipped_preexisting_target", "exit_code": None})
        return
    if not _wait_before_stage(deadline, protocol):
        _record(statuses, status_path, run_name,
                {"status": "deadline_or_lock_before_run", "exit_code": None})
        _record(statuses, status_path, audit_name,
                {"status": "skipped_run_not_successful", "exit_code": None})
        return
    try:
        code = child(script, run_args, protocol)
        receipts = validate("run", protocol) if code == 0 else None
        run_ok = code == 0 and receipts is not None
        _record(statuses, status_path, run_name, {
            "status": "run_receipts_validated" if run_ok else
                      "run_failed_or_receipts_invalid",
            "exit_code": code, **(receipts or {})})
    except Exception:
        run_ok = False
        _record(statuses, status_path, run_name,
                {"status": "run_launcher_or_receipt_failure", "exit_code": None})
    if not run_ok:
        _record(statuses, status_path, audit_name,
                {"status": "skipped_run_not_successful", "exit_code": None})
        return
    if not _wait_before_stage(deadline, protocol):
        _record(statuses, status_path, audit_name,
                {"status": "deadline_or_lock_before_audit", "exit_code": None})
        return
    try:
        code = child(script, (audit_arg,), protocol)
        receipts = validate("audit", protocol) if code == 0 else None
        audit_ok = code == 0 and receipts is not None
        _record(statuses, status_path, audit_name, {
            "status": "audit_receipts_validated" if audit_ok else
                      "audit_failed_or_receipts_invalid",
            "exit_code": code, **(receipts or {})})
    except Exception:
        _record(statuses, status_path, audit_name,
                {"status": "audit_launcher_or_receipt_failure", "exit_code": None})


def run_queue() -> None:
    require(not OUT.exists() and not OUT.is_symlink())
    protocol = bind_code()
    OUT.mkdir(mode=0o700)
    save_json(OUT / "protocol.json", protocol)
    statuses: dict[str, dict] = {}
    status_path = OUT / "statuses.json"
    deadline = DEADLINE_UTC
    parent_state = wait_for_parent_and_lock(deadline)
    if parent_state == "deadline_before_parent_and_lock":
        _record(statuses, status_path, "parent",
                {"status": parent_state, "exit_code": None})
        for name in ("cardiovascular", "platelet"):
            _record(statuses, status_path, f"{name}_run",
                    {"status": "not_started_parent_terminal_missing", "exit_code": None})
            _record(statuses, status_path, f"{name}_audit",
                    {"status": "skipped_run_not_started", "exit_code": None})
    else:
        _record(statuses, status_path, "parent",
                {"status": parent_state, "exit_code": None})
        if parent_state in {"parent_audit_passed", "parent_run_failed", "parent_audit_failed"}:
            for name in ("cardiovascular", "platelet"):
                try:
                    check_code(protocol)
                    run_target(name, protocol, statuses, status_path, deadline)
                except Exception:
                    run_name, audit_name = f"{name}_run", f"{name}_audit"
                    if run_name not in statuses:
                        _record(statuses, status_path, run_name,
                                {"status": "closed_code_or_queue_failure", "exit_code": None})
                    if audit_name not in statuses:
                        _record(statuses, status_path, audit_name,
                                {"status": "skipped_after_launcher_failure", "exit_code": None})
                    # Do not terminate the independent next job after a first-job failure.
                    continue
    save_json(OUT / "completed.json", {
        "status": "finite_queue_closed",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "statuses_sha256": sha(status_path),
        "patient_level_output_emitted": False,
        "small_cells_emitted": False,
        "clinical_success_claim": False})


def main() -> int:
    try:
        run_queue()
        print(json.dumps({"status": "finite_queue_closed",
                          "patient_level_output_emitted": False,
                          "clinical_success_claim": False}))
        return 0
    except BaseException:
        if OUT.is_dir() and not OUT.is_symlink() and not (OUT / "completed.json").exists():
            try:
                failure = OUT / "failure.json"
                if not failure.exists() and not failure.is_symlink():
                    fd = os.open(failure, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "w", encoding="utf-8") as handle:
                        json.dump({"status": "closed_launcher_failure",
                                   "patient_level_output_emitted": False,
                                   "small_cells_emitted": False,
                                   "clinical_success_claim": False}, handle, sort_keys=True)
                        handle.write("\n")
            except BaseException:
                pass
        print(json.dumps({"status": "finite_queue_not_started_or_closed_failure",
                          "patient_level_output_emitted": False,
                          "clinical_success_claim": False}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
