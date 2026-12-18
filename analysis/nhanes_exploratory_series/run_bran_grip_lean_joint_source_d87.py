"""Source check for D87 in people with both grip and lean-mass data.

The only raw projection is the existing D81 project interface. The completed D79
and D81 runners and audits are never called. No state or effect is loaded.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import run_bran_fatigue_grip_source_d79 as d79
import run_bran_fatigue_lean_source_d81 as d81


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_GRIP_LEAN_JOINT_SOURCE_D87_ATTEMPT1"
AUDIT = ROOT / "BRAN_GRIP_LEAN_JOINT_SOURCE_D87_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D87_JOINT_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "e3cc100f230a3f32cf9688ec5b34a8363d296ea28fc1409f684ad9c6cec368de"
SOURCE_EXECUTION_ADMITTED = True
SCHEMA = "bran-grip-lean-joint-source-d87-v1"
ERROR = "bran_grip_lean_joint_source_d87_failed"
D81_PINS = {
    "protocol.json": "1239998ad2f65954a2671bdf8e381131eeb78f86df2d1bf991b744a85d65900a",
    "aggregate.json": "b6f60f2a0ff3923d6f1673d91510a65846fa80a6b5d9dc47b9e06aaefa1da29b",
    "completed.json": "1f4bb0d2f1c7ec7ca1f95818b08342d484a372e000fa2789555b672b3820e4ef",
    "audit.json": "7c88c4a259e55ce9c7b30931fd8c5a94c406d9e3cf551fd364b4eb9ad89bdd00",
}
D79_PINS = {
    "protocol.json": "3225668b2e442185743b496fa85096c104f878a6341b7e55472b2a3ef24e1b8f",
    "aggregate.json": "3dd715b7e40f5bed9bf34773e2c64bfeb9ddef86941c4546b72455db6c535147",
    "completed.json": "e9980237d7f6806438832e30497eec60ae193c9e19a9a21a1edae7dca4244692",
    "audit.json": "877c8516438b3805704b86d537605ec255847924304439ee6ecf3884c26f962f",
}
CODE = (
    "run_bran_grip_lean_joint_source_d87.py",
    "test_run_bran_grip_lean_joint_source_d87.py",
    "bran_grip_lean_joint_source_d87.py",
    "test_bran_grip_lean_joint_source_d87.py",
)
FLAGS = {
    "patient_content_emitted": False,
    "private_cache_written": False,
    "model_or_checkpoint_loaded": False,
    "score_fitted": False,
    "clinical_effect_estimated": False,
    "prior_study_rerun_or_audited": False,
}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError"})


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
        value = {}
        for key, item in pairs:
            require(key not in value)
            value[key] = item
        return value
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
        result[name] = d81.sha(path)
    return result


def _parent_receipts() -> dict:
    import bran_fatigue_grip_source_d79 as grip
    import bran_fatigue_lean_source_d81 as lean
    require(d81.OUT.is_dir() and not d81.OUT.is_symlink()
            and {path.name for path in d81.OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"})
    d81_audit = d81.OUT.with_name(d81.OUT.name + "_AUDIT")
    require(d81_audit.is_dir() and not d81_audit.is_symlink()
            and {path.name for path in d81_audit.iterdir()} == {"audit.json"})
    require(d79.ROOT.joinpath(d79.OUT_NAME).is_dir())
    for name, expected in D81_PINS.items():
        path = (d81_audit if name == "audit.json" else d81.OUT) / name
        _regular(path)
        require(d81.sha(path) == expected)
    for name, expected in D79_PINS.items():
        path = (d81.PARENT_AUDIT if name == "audit.json" else d81.PARENT_OUT / name)
        _regular(path)
        require(d81.sha(path) == expected)
    p81, a81, t81, u81 = (_read(d81_audit / "audit.json") if name == "audit.json"
                          else _read(d81.OUT / name)
                          for name in ("protocol.json", "aggregate.json", "completed.json", "audit.json"))
    d81.validate_protocol(p81)
    d81.validate_aggregate(a81, D81_PINS["protocol.json"], lean)
    require(a81["source_support"]["combined_support"] is True
            and p81["binding"]["code_sha256"] == d81.code_hashes()
            and p81["binding"]["parent_receipts"] == {
                **d81.PINS, "audit.json": d81.AUDIT_SHA}
            and t81 == {"schema": d81.SCHEMA, "status": "completed",
                        "protocol_sha256": D81_PINS["protocol.json"],
                        "aggregate_sha256": D81_PINS["aggregate.json"], **d81.FLAGS}
            and u81 == {"schema": d81.SCHEMA, "status": "saved_receipt_audit_passed",
                        "protocol_sha256": D81_PINS["protocol.json"],
                        "aggregate_sha256": D81_PINS["aggregate.json"],
                        "completed_sha256": D81_PINS["completed.json"],
                        "source_bytes_rehashed": False, **d81.FLAGS})
    p79 = _read(d81.PARENT_OUT / "protocol.json")
    a79 = _read(d81.PARENT_OUT / "aggregate.json")
    u79 = _read(d81.PARENT_AUDIT)
    d79._validate_saved_terminal(d81.PARENT_OUT, grip)
    require(p79["code_sha256"] == d79._code_hashes()
            and a79["source_support"]["combined_support"] is True
            and u79["status"] == "saved_receipt_audit_passed"
            and u79["protocol_sha256"] == D79_PINS["protocol.json"]
            and u79["aggregate_sha256"] == D79_PINS["aggregate.json"]
            and u79["completed_sha256"] == D79_PINS["completed.json"])
    return {"d81": dict(D81_PINS), "d79": dict(D79_PINS),
            "source_binding": p81["binding"]}


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True
            and CONTRACT.is_file() and not CONTRACT.is_symlink()
            and d81.sha(CONTRACT) == CONTRACT_SHA256)
    parents = _parent_receipts()
    deps = d81.dependencies()
    binding = d81.binding(expected=parents["source_binding"])
    checks = d81.headers(binding, deps)
    require(checks == {name: True for name in d81.PATHS})
    result = {"contract_sha256": CONTRACT_SHA256,
              "parent_receipt_sha256": {"d81": dict(D81_PINS), "d79": dict(D79_PINS)},
              "source_binding": binding, "header_numeric_checks": checks,
              "code_sha256": _code_hashes()}
    if expected is not None:
        require(result == expected)
    return result, deps


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_joint_projection",
            "contract_sha256": CONTRACT_SHA256,
            "parent_receipt_sha256": auth["parent_receipt_sha256"],
            "source_binding": auth["source_binding"],
            "header_numeric_checks": auth["header_numeric_checks"],
            "code_sha256": auth["code_sha256"],
            "support_policy": "one_combined_boolean_only", **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "contract_sha256", "parent_receipt_sha256",
        "source_binding", "header_numeric_checks", "code_sha256",
        "support_policy", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_joint_projection"
            and value["contract_sha256"] == CONTRACT_SHA256
            and value["parent_receipt_sha256"] == {"d81": D81_PINS, "d79": D79_PINS}
            and type(value["source_binding"]) is dict
            and value["header_numeric_checks"] == {name: True for name in d81.PATHS}
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(v) for v in value["code_sha256"].values())
            and value["support_policy"] == "one_combined_boolean_only"
            and all(value[name] is expected for name, expected in FLAGS.items()))


def _project(bound: dict, deps: tuple, adapter):
    legacy_report, private = d81.project(bound, deps)
    deps[1].validate_report(legacy_report)
    joint_report, joint = adapter.build(private)
    adapter.validate_report(joint_report)
    require(type(joint_report["combined_support"]) is bool)
    return legacy_report, private, joint_report, joint


def _safe_code_trace(error: BaseException) -> list[dict[str, object]]:
    result = []
    trace = error.__traceback__
    allowed = set(CODE) | set(d81.CODE) | {
        "run_bran_fatigue_lean_source_d81.py", "run_bran_fatigue_grip_source_d79.py"}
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
    require(SOURCE_EXECUTION_ADMITTED is True)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        auth, deps = _authenticate()
        import bran_grip_lean_joint_source_d87 as adapter
        protocol = _protocol(auth)
        _validate_protocol(protocol)
        _write(OUT / "protocol.json", protocol)
        protocol_sha = d81.sha(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth["source_binding"], deps, adapter)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(d81.sha(OUT / "protocol.json") == protocol_sha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth["source_binding"], deps, adapter)
        phase = "private_replay"
        _progress(phase)
        require(first[0] == second[0]
                and d81.private_equal(first[1], second[1], deps)
                and first[2] == second[2]
                and adapter.private_equal(first[3], second[3]))
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(d81.sha(OUT / "protocol.json") == protocol_sha)
        aggregate = {"schema": SCHEMA + "-aggregate",
                     "status": "source_qualification_completed",
                     "protocol_sha256": protocol_sha,
                     "combined_source_support": first[2]["combined_support"],
                     "exact_private_replay_equal": True, **FLAGS}
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": d81.sha(OUT / "aggregate.json"),
            "progress_sha256": d81.sha(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def audit_receipts() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        require(OUT.is_dir() and not OUT.is_symlink()
                and {part.name for part in OUT.iterdir()} == {
                    "protocol.json", "aggregate.json", "progress.json", "completed.json"})
        parents = _parent_receipts()
        require(CONTRACT.is_file() and not CONTRACT.is_symlink()
                and d81.sha(CONTRACT) == CONTRACT_SHA256)
        protocol = _read(OUT / "protocol.json")
        _validate_protocol(protocol)
        require(protocol["source_binding"] == parents["source_binding"]
                and protocol["code_sha256"] == _code_hashes())
        psha = d81.sha(OUT / "protocol.json")
        aggregate = _read(OUT / "aggregate.json")
        require(type(aggregate) is dict and set(aggregate) == {
            "schema", "status", "protocol_sha256", "combined_source_support",
            "exact_private_replay_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == psha
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True
            and all(aggregate[name] is expected for name, expected in FLAGS.items()))
        require(_read(OUT / "progress.json") == {
            "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
        completed = _read(OUT / "completed.json")
        require(completed == {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": psha,
            "aggregate_sha256": d81.sha(OUT / "aggregate.json"),
            "progress_sha256": d81.sha(OUT / "progress.json"), **FLAGS})
        result = {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
                  "protocol_sha256": psha,
                  "aggregate_sha256": d81.sha(OUT / "aggregate.json"),
                  "progress_sha256": d81.sha(OUT / "progress.json"),
                  "completed_sha256": d81.sha(OUT / "completed.json"),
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
    try:
        with d79._locked_quiet():
            if args.audit_receipts:
                audit_receipts()
                status = "saved_byte_audit_passed"
            else:
                run_after_main_review()
                status = "completed_pending_receipt_audit"
            ok = True
    except Exception:
        status = "closed_receipt_audit_failure" if args.audit_receipts else "closed_technical_failure"
    print(json.dumps({"status": status, **FLAGS}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
