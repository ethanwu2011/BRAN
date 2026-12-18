"""Sequencer that runs the D13 mental-health source diagnostic and then the D13 renal follow-through."""

from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import run_bran_d12_after_scar_queue as d12_queue
import run_bran_mental_health_source_diagnostic_d13 as mental
import run_bran_renal_continuation_d13 as renal
from run_bran_multisource_retinal_features_v2 import LOCK, sha


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_D13_FOLLOWTHROUGH_QUEUE_ATTEMPT1"
D12_QUEUE_OUT = ROOT / "BRAN_D12_AFTER_SCAR_QUEUE_ATTEMPT1"
D12_QUEUE_PROTOCOL_SHA256 = "359cb53e79a23c7e56d2d59efe0efda0b3ee4433c13be978c1968408c07597cc"
D12_SCAR_PROTOCOL_SHA256 = "f3c705848aaf4bd02da67fd5dff5880800c66dd84783c390ef2926df2b84aca8"
DEADLINE_UTC = datetime(2026, 10, 1, 5, 30, tzinfo=timezone.utc)
SLEEP_SECONDS = 20
MENTAL_FLAGS = mental.FLAGS.copy()
RENAL_FLAGS = renal.FLAGS.copy()
CODE_NAMES = tuple(sorted(set((*mental.CODE_FILES, *renal.CODE,
    renal.SPEC.relative_to(ROOT).as_posix(), "run_bran_d13_followthrough_queue.py",
    "test_run_bran_d13_followthrough_queue.py"))))
THREAD_ENV = {name: "2" for name in (
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def require(ok: bool) -> None:
    if not ok:
        raise ValueError("bran_d13_followthrough_queue_contract_failed") from None


def read_json(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink()
            and path.stat().st_nlink == 1 and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict)
    return value


def sha_if_file(path: Path) -> str | None:
    return sha(path) if path.is_file() and not path.is_symlink() else None


def valid_sha(value) -> bool:
    return type(value) is str and SHA_RE.fullmatch(value) is not None


def code_hashes() -> dict[str, str]:
    return {name: sha(ROOT / name) for name in CODE_NAMES}


def bind_code() -> dict:
    return {
        "schema": "bran-d13-followthrough-finite-queue-v1",
        "d12_queue_protocol_sha256": D12_QUEUE_PROTOCOL_SHA256,
        "d12_scar_protocol_sha256": D12_SCAR_PROTOCOL_SHA256,
        "target_order": ["mental_health_source_diagnostic", "renal_continuation"],
        "deadline_utc": DEADLINE_UTC.isoformat().replace("+00:00", "Z"),
        "sleep_seconds_max": SLEEP_SECONDS,
        "child_numerical_threads": 2,
        "code_sha256": code_hashes(),
        "patient_level_output_emitted": False,
        "raw_source_read_by_queue": False,
        "clinical_success_claim": False,
    }


def check_code(protocol: dict) -> None:
    require(protocol == bind_code())
    require(read_json(OUT / "protocol.json") == protocol)
    require(sha_if_file(D12_QUEUE_OUT / "protocol.json") == D12_QUEUE_PROTOCOL_SHA256)


def d12_queue_closed() -> bool:
    if not D12_QUEUE_OUT.exists():
        return False
    require(D12_QUEUE_OUT.is_dir() and not D12_QUEUE_OUT.is_symlink())
    names = {item.name for item in D12_QUEUE_OUT.iterdir()}
    if "failure.json" in names:
        raise ValueError("prior_d12_queue_closed_failure") from None
    allowed_names = {"protocol.json", "protocol.json.next", "statuses.json",
                     "statuses.json.next", "completed.json", "completed.json.next"}
    require(names <= allowed_names)
    protocol_path = D12_QUEUE_OUT / "protocol.json"
    if not protocol_path.exists():
        return False
    require(sha(protocol_path) == D12_QUEUE_PROTOCOL_SHA256)
    protocol = read_json(protocol_path)
    require(protocol.get("schema") == "bran-d12-after-scar-finite-queue-v1"
            and protocol.get("parent_protocol_sha256") == D12_SCAR_PROTOCOL_SHA256
            and protocol.get("target_order") == ["cardiovascular", "platelet"]
            and protocol.get("patient_level_output_emitted") is False
            and protocol.get("small_cells_emitted") is False
            and protocol.get("clinical_success_claim") is False
            and set(protocol) == {"schema", "parent_protocol_sha256", "target_order",
                "deadline_utc", "sleep_seconds_max", "child_numerical_threads",
                "code_sha256", "patient_level_output_emitted", "small_cells_emitted",
                "clinical_success_claim"}
            and type(protocol["code_sha256"]) is dict
            and all(valid_sha(value) for value in protocol["code_sha256"].values()))
    require(all((ROOT / name).is_file() and not (ROOT / name).is_symlink()
                and sha(ROOT / name) == digest
                for name, digest in protocol["code_sha256"].items()))
    expected_names = {"protocol.json", "statuses.json", "completed.json"}
    if names != expected_names:
        return False
    statuses_path = D12_QUEUE_OUT / "statuses.json"
    completed_path = D12_QUEUE_OUT / "completed.json"
    statuses = read_json(statuses_path)
    require(set(statuses) == {"parent", "cardiovascular_run", "cardiovascular_audit",
                              "platelet_run", "platelet_audit"})
    allowed_fields = {"status", "exit_code", "protocol_sha256", "aggregate_sha256",
                      "completed_sha256", "audit_sha256"}
    for item in statuses.values():
        require(type(item) is dict and {"status", "exit_code"} <= set(item)
                and set(item) <= allowed_fields
                and type(item["status"]) is str
                and (item["exit_code"] is None or type(item["exit_code"]) is int)
                and all(valid_sha(value) for key, value in item.items()
                        if key.endswith("_sha256")))
    require(statuses["parent"] == {"status": "parent_audit_passed", "exit_code": None})
    allowed_statuses = {
        "parent_audit_passed", "parent_run_failed", "parent_audit_failed",
        "run_receipts_validated", "run_failed_or_receipts_invalid",
        "preexisting_target_not_restarted", "deadline_or_lock_before_run",
        "closed_code_or_queue_failure", "run_launcher_or_receipt_failure",
        "audit_receipts_validated", "skipped_preexisting_target",
        "skipped_run_not_successful", "deadline_or_lock_before_audit",
        "skipped_after_launcher_failure", "audit_launcher_or_receipt_failure",
        "audit_failed_or_receipts_invalid"}
    require(all(item["status"] in allowed_statuses for item in statuses.values()))
    completed = read_json(completed_path)
    require(completed == {"status": "finite_queue_closed",
        "protocol_sha256": D12_QUEUE_PROTOCOL_SHA256,
        "statuses_sha256": sha(statuses_path),
        "patient_level_output_emitted": False,
        "small_cells_emitted": False,
        "clinical_success_claim": False})
    return True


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


def remaining(deadline: datetime) -> float:
    return max(0.0, (deadline - utc_now()).total_seconds())


def pause(deadline: datetime) -> bool:
    seconds = remaining(deadline)
    if seconds <= 0:
        return False
    time.sleep(min(float(SLEEP_SECONDS), seconds))
    return True


def wait_for_d12_and_lock(deadline: datetime) -> bool:
    while remaining(deadline) > 0:
        if d12_queue_closed() and lock_is_free():
            return True
        if not pause(deadline):
            break
    return False


def wait_for_lock(deadline: datetime, protocol: dict) -> bool:
    while remaining(deadline) > 0:
        check_code(protocol)
        if lock_is_free():
            return True
        if not pause(deadline):
            break
    return False


def child(script: str, arguments: tuple[str, ...], protocol: dict) -> int:
    check_code(protocol)
    result = subprocess.run([sys.executable, str(ROOT / script), *arguments],
        cwd=ROOT, env={**os.environ, **THREAD_ENV}, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, check=False)
    return int(result.returncode)


def _mental_source_binding_ok(binding: dict, frozen: dict, protocol: dict) -> None:
    expected = {"source_protocol_sha256", "dataset_description_sha256", "source_sha256",
        "source_relative_paths", "fold_hashes", "cd0_receipt_sha256",
        "mapping_receipt_sha256", "public_mapping_sha256", "spec_sha256",
        "code_sha256", "dependency_code_sha256", "original_cd0_code_sha256",
        "original_cd0_failure_sha256", "attempt1_failure_sha256"}
    require(set(binding) == expected)
    for key in ("source_protocol_sha256", "dataset_description_sha256",
                "cd0_receipt_sha256", "mapping_receipt_sha256", "spec_sha256",
                "original_cd0_code_sha256", "original_cd0_failure_sha256",
                "attempt1_failure_sha256"):
        require(valid_sha(binding[key]))
    for key in ("source_sha256", "fold_hashes", "public_mapping_sha256",
                "code_sha256", "dependency_code_sha256"):
        require(type(binding[key]) is dict and binding[key]
                and all(type(name) is str and valid_sha(value)
                        for name, value in binding[key].items()))
    require(binding["source_relative_paths"] == {
        "participants": "participants.tsv",
        "visits": "clinical_data/visit_occurrence.csv",
        "observation": "clinical_data/observation.csv"})
    for group in ("code_sha256", "dependency_code_sha256"):
        for name, value in binding[group].items():
            if name in protocol["code_sha256"]:
                require(protocol["code_sha256"][name] == value)
    require(frozen["source_binding"] == binding)


def mental_receipts(stage: str, queue_protocol: dict) -> dict:
    out = mental.OUT
    require(out.is_dir() and not out.is_symlink())
    names = {item.name for item in out.iterdir()}
    if stage == "success":
        require(names == {"protocol.json", "aggregate.json", "replay.json", "completed.json"})
    elif stage == "failure":
        require(names == {"protocol.json", "failure.json"})
    else:
        raise ValueError("unknown_mental_receipt_stage") from None
    frozen = read_json(out / "protocol.json")
    require(frozen.get("schema") == mental.PROTOCOL_SCHEMA
            and frozen.get("status") == "frozen_before_observation_projection"
            and frozen.get("code_sha256") == {
                name: queue_protocol["code_sha256"][name] for name in mental.CODE_FILES})
    _mental_source_binding_ok(frozen.get("source_binding"), frozen, queue_protocol)
    protocol_hash = sha(out / "protocol.json")
    aggregate_path = out / "aggregate.json"
    if stage == "failure":
        failure = read_json(out / "failure.json")
        require(failure.get("schema") == mental.SCHEMA + "-failure"
                and failure.get("status") == "closed_failure"
                and failure.get("phase") in {"protocol", "canonical_context",
                    "source_projection", "independent_reprojection", "post_authentication"}
                and failure.get("exception_contents_emitted") is False
                and all(failure.get(key) is value for key, value in MENTAL_FLAGS.items())
                and set(failure) == {"schema", "status", "phase",
                    "exception_contents_emitted", *MENTAL_FLAGS})
        return {"protocol_sha256": protocol_hash}
    aggregate = read_json(aggregate_path)
    require(type(aggregate) is dict
            and set(aggregate) == {"schema", "protocol_sha256", "diagnostics",
                "source_hashes_rechecked", "code_hashes_rechecked",
                "independent_projection_replay_passed", *MENTAL_FLAGS}
            and aggregate["schema"] == mental.SCHEMA
            and aggregate["protocol_sha256"] == protocol_hash
            and aggregate["source_hashes_rechecked"] is True
            and aggregate["code_hashes_rechecked"] is True
            and aggregate["independent_projection_replay_passed"] is True
            and type(aggregate["diagnostics"]) is dict
            and set(aggregate["diagnostics"]) == {"cesd10", "paid5"}
            and all(aggregate[key] is value for key, value in MENTAL_FLAGS.items()))
    for name in ("cesd10", "paid5"):
        mental.diagnostic.validate_report(aggregate["diagnostics"][name], name)
    aggregate_hash = sha(aggregate_path)
    replay = read_json(out / "replay.json")
    require(replay == {"schema": mental.SCHEMA + "-replay",
        "protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
        "independent_projection_replay_passed": True, **MENTAL_FLAGS})
    completed = read_json(out / "completed.json")
    require(completed == {"status": "completed_diagnostic_only",
        "protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
        **MENTAL_FLAGS})
    return {"protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
            "completed_sha256": sha(out / "completed.json"),
            "replay_sha256": sha(out / "replay.json")}


def _renal_binding_ok(binding: dict, frozen: dict, protocol: dict) -> None:
    expected = {"dcp1_protocol_sha256", "dcp1_aggregate_sha256", "dcp1_replay_sha256",
        "t6_protocol_sha256", "t6_aggregate_sha256", "t6_replay_sha256",
        "t2_protocol_sha256", "t2_aggregate_sha256", "t2_replay_sha256",
        "s4_state_sha256", "t2_readouts_sha256", "t5_trajectories_sha256",
        "t6_predictions_sha256"}
    require(type(binding) is dict and set(binding) == expected
            and all(valid_sha(value) for value in binding.values())
            and frozen == renal.protocol(binding)
            and frozen["spec_sha256"] == sha(renal.SPEC)
            and frozen["code_sha256"] == {
                name: protocol["code_sha256"][name] for name in renal.CODE}
            and all(sha(ROOT / name) == digest
                    for name, digest in frozen["code_sha256"].items()))


def renal_receipts(stage: str, queue_protocol: dict) -> dict:
    out = renal.OUT
    require(out.is_dir() and not out.is_symlink())
    names = {item.name for item in out.iterdir()}
    base_names = {"protocol.json", "aggregate.json", "progress.json", "completed.json"}
    if stage == "run_failure":
        require({"protocol.json", "progress.json", "failure.json"} <= names
                and names <= {"protocol.json", "progress.json", "aggregate.json", "failure.json"})
    else:
        expected_names = base_names if stage in {"run", "audit_success"} \
            else base_names | {"audit_failure.json"}
        if stage == "audit_success":
            require(renal.REPLAY.is_file() and not renal.REPLAY.is_symlink())
        require(names == expected_names)
    frozen = read_json(out / "protocol.json")
    _renal_binding_ok(frozen.get("binding"), frozen, queue_protocol)
    protocol_hash = sha(out / "protocol.json")
    if stage == "run_failure":
        if (out / "aggregate.json").exists():
            aggregate = read_json(out / "aggregate.json")
            renal.validate_aggregate(aggregate, protocol_hash)
        progress = read_json(out / "progress.json")
        require(type(progress) is dict and progress.get("phase") in renal.PHASES
                and type(progress.get("pid")) is int
                and all(progress.get(key) is value for key, value in RENAL_FLAGS.items())
                and set(progress) == {"phase", "pid", *RENAL_FLAGS})
        failure = read_json(out / "failure.json")
        require(failure.get("status") == "technical_failure"
                and failure.get("phase") in renal.PHASES
                and type(failure.get("code_sites")) is list
                and all(type(site) is dict and set(site) == {"module", "line"}
                        and type(site["module"]) is str and type(site["line"]) is int
                        for site in failure["code_sites"])
                and all(failure.get(key) is value for key, value in RENAL_FLAGS.items())
                and set(failure) == {"status", "phase", "code_sites", *RENAL_FLAGS})
        return {"protocol_sha256": protocol_hash,
                "aggregate_sha256": sha(out / "aggregate.json")
                    if (out / "aggregate.json").is_file() else None}
    aggregate = read_json(out / "aggregate.json")
    renal.validate_aggregate(aggregate, protocol_hash)
    aggregate_hash = sha(out / "aggregate.json")
    completed = read_json(out / "completed.json")
    require(completed == {"status": "completed_pending_independent_replay",
        "protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
        **RENAL_FLAGS})
    progress = read_json(out / "progress.json")
    require(type(progress) is dict and progress.get("phase") == "completed"
            and type(progress.get("pid")) is int
            and all(progress.get(key) is value for key, value in RENAL_FLAGS.items())
            and set(progress) == {"phase", "pid", *RENAL_FLAGS})
    result = {"protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
              "completed_sha256": sha(out / "completed.json")}
    if stage == "audit_failure":
        failure = read_json(out / "audit_failure.json")
        require(failure.get("status") == "technical_failure"
                and failure.get("phase") == "independent_replay"
                and type(failure.get("code_sites")) is list
                and all(type(site) is dict and set(site) == {"module", "line"}
                        and type(site["module"]) is str and type(site["line"]) is int
                        for site in failure["code_sites"])
                and all(failure.get(key) is value for key, value in RENAL_FLAGS.items())
                and set(failure) == {"status", "phase", "code_sites", *RENAL_FLAGS})
        return result
    if stage == "audit_success":
        replay = read_json(renal.REPLAY)
        require(replay == {"status": "independent_cached_source_readout_bootstrap_replay_passed",
            "protocol_sha256": protocol_hash, "aggregate_sha256": aggregate_hash,
            **RENAL_FLAGS})
        result["replay_sha256"] = sha(renal.REPLAY)
    return result


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".next")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def record(statuses: dict, path: Path, name: str, value: dict) -> None:
    require(name not in statuses)
    statuses[name] = value
    save_json(path, statuses)


def _run_child_stage(name: str, script: str, args: tuple[str, ...], protocol: dict,
                     deadline: datetime, statuses: dict, status_path: Path,
                     validator, validator_stage: str,
                     failure_stage: str | None = None,
                     failure_path: Path | None = None) -> bool:
    if not wait_for_lock(deadline, protocol):
        record(statuses, status_path, name,
               {"status": "deadline_or_lock_before_stage", "exit_code": None})
        return False
    try:
        exit_code = child(script, args, protocol)
        if exit_code == 0:
            receipts = validator(validator_stage, protocol)
        elif failure_stage is not None and failure_path is not None and failure_path.exists():
            receipts = validator(failure_stage, protocol)
        else:
            receipts = None
        ok = exit_code == 0 and receipts is not None
        record(statuses, status_path, name, {
            "status": "authenticated_terminal" if ok else
                      "authenticated_closed_failure" if receipts is not None else
                      "child_failed_or_receipt_invalid",
            "exit_code": exit_code, **(receipts or {})})
        return ok
    except Exception:
        record(statuses, status_path, name,
               {"status": "launcher_or_receipt_failure", "exit_code": None})
        return False


def run_mental(protocol: dict, statuses: dict, status_path: Path, deadline: datetime) -> None:
    run_name = "mental_health_source_diagnostic_run"
    if mental.OUT.exists() or mental.OUT.is_symlink():
        record(statuses, status_path, run_name,
               {"status": "preexisting_output_not_restarted", "exit_code": None})
        return
    _run_child_stage(run_name, "run_bran_mental_health_source_diagnostic_d13.py",
        ("--run-source-after-main-review",), protocol, deadline, statuses, status_path,
        mental_receipts, "success", "failure", mental.OUT / "failure.json")


def run_renal(protocol: dict, statuses: dict, status_path: Path, deadline: datetime) -> None:
    run_name, audit_name = "renal_continuation_run", "renal_continuation_audit"
    if renal.OUT.exists() or renal.OUT.is_symlink() or renal.REPLAY.exists() \
            or renal.REPLAY.is_symlink():
        record(statuses, status_path, run_name,
               {"status": "preexisting_output_not_restarted", "exit_code": None})
        record(statuses, status_path, audit_name,
               {"status": "skipped_preexisting_output", "exit_code": None})
        return
    run_ok = _run_child_stage(run_name, "run_bran_renal_continuation_d13.py",
        ("--run",), protocol, deadline, statuses, status_path, renal_receipts, "run",
        "run_failure", renal.OUT / "failure.json")
    if not run_ok:
        record(statuses, status_path, audit_name,
               {"status": "skipped_run_not_successful", "exit_code": None})
        return
    _run_child_stage(audit_name, "run_bran_renal_continuation_d13.py",
        ("--audit",), protocol, deadline, statuses, status_path,
        renal_receipts, "audit_success", "audit_failure", renal.OUT / "audit_failure.json")


def run_queue() -> None:
    require(not OUT.exists() and not OUT.is_symlink())
    protocol = bind_code()
    OUT.mkdir(mode=0o700)
    save_json(OUT / "protocol.json", protocol)
    statuses: dict[str, dict] = {}
    status_path = OUT / "statuses.json"
    deadline = DEADLINE_UTC
    if not wait_for_d12_and_lock(deadline):
        record(statuses, status_path, "d12_queue",
               {"status": "deadline_before_d12_terminal_and_free_lock", "exit_code": None})
        record(statuses, status_path, "mental_health_source_diagnostic_run",
               {"status": "not_started_d12_queue_not_closed", "exit_code": None})
        record(statuses, status_path, "renal_continuation_run",
               {"status": "not_started_d12_queue_not_closed", "exit_code": None})
        record(statuses, status_path, "renal_continuation_audit",
               {"status": "skipped_run_not_started", "exit_code": None})
    else:
        record(statuses, status_path, "d12_queue",
               {"status": "authenticated_closed", "exit_code": None,
                "protocol_sha256": D12_QUEUE_PROTOCOL_SHA256})
        check_code(protocol)
        run_mental(protocol, statuses, status_path, deadline)
        check_code(protocol)
        run_renal(protocol, statuses, status_path, deadline)
    save_json(OUT / "completed.json", {
        "status": "finite_followthrough_queue_closed",
        "protocol_sha256": sha(OUT / "protocol.json"),
        "statuses_sha256": sha(status_path),
        "patient_level_output_emitted": False,
        "raw_source_read_by_queue": False,
        "clinical_success_claim": False})


def main() -> int:
    try:
        run_queue()
        print(json.dumps({"status": "finite_followthrough_queue_closed",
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
                            "raw_source_read_by_queue": False,
                            "clinical_success_claim": False}, handle, sort_keys=True)
                        handle.write("\n")
            except BaseException:
                pass
        print(json.dumps({"status": "finite_followthrough_queue_not_started_or_closed_failure",
                          "patient_level_output_emitted": False,
                          "clinical_success_claim": False}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
