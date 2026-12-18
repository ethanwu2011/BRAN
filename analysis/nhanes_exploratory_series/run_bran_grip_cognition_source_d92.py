"""Source checks for D92, joining grip and cognitive data in the same people."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import bran_grip_cognition_source_d92 as adapter
import run_bran_cognitive_source_d89 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_GRIP_COGNITION_SOURCE_D92_ATTEMPT1"
AUDIT = ROOT / "BRAN_GRIP_COGNITION_SOURCE_D92_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D92_GRIP_COGNITION_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "06b2da9364912ac393941d71765f1836bbb3038b0e99863553b3a3b58a4c369e"
SOURCE_EXECUTION_ADMITTED = True
D89_PINS = {
    "protocol.json": "ed3a9567ade5134a22003119a51b6699764cba03359b58643cf938093c6685a8",
    "aggregate.json": "1d7361a132928109fe7497ad040b15340547b1320bb6557f6b1eb3f022e5da4e",
    "completed.json": "74432ccf43521d2b92ae9a21792d351195ce91e3e01a8ddf5c057bdf1c24c716",
    "audit.json": "e3f211e1448bfb8df53f0712f2ad14db93825ea1a330f11ea84da5d486e58ec1",
}
MGX_KEYS = ("mgx_g", "mgx_h")
SCHEMA = "bran-grip-cognition-source-d92-v1"
ERROR = "bran_grip_cognition_source_d92_failed"
CODE = tuple(sorted({
    "run_bran_grip_cognition_source_d92.py", "test_run_bran_grip_cognition_source_d92.py",
    "bran_grip_cognition_source_d92.py", "test_bran_grip_cognition_source_d92.py",
    "run_bran_cognitive_source_d89.py", "test_run_bran_cognitive_source_d89.py",
    "bran_cognitive_source_d89.py", "test_bran_cognitive_source_d89.py",
    "acquire_bran_cognition_d89.py", "test_acquire_bran_cognition_d89.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_fatigue_grip_source_d79.py",
    "bran_nhanes_source_reader_v1.py", "run_bran_multisource_retinal_features_v2.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D92_GRIP_COGNITION_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D92_GRIP_COGNITION_EFFECT_CONTRACT.txt",
}))
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "model_or_checkpoint_loaded": False, "profile_or_effect_fitted": False,
         "d79_eligibility_used": False, "completed_prior_study_rerun_or_audited": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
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
        result[name] = parent.parent._sha(path)
    return result


def _d89_receipt() -> dict:
    require(parent.OUT.is_dir() and not parent.OUT.is_symlink()
            and {path.name for path in parent.OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"}
            and parent.AUDIT.is_dir() and not parent.AUDIT.is_symlink()
            and {path.name for path in parent.AUDIT.iterdir()} == {"audit.json"})
    for name, expected in D89_PINS.items():
        path = (parent.AUDIT if name == "audit.json" else parent.OUT) / name
        _regular(path)
        require(parent.parent._sha(path) == expected)
    protocol = _read(parent.OUT / "protocol.json")
    aggregate = _read(parent.OUT / "aggregate.json")
    completed = _read(parent.OUT / "completed.json")
    audit = _read(parent.AUDIT / "audit.json")
    parent._validate_protocol(protocol)
    parents = parent._parent_receipts()
    acquired = parent._acquisition_receipt()
    require(protocol["parent_receipt_sha256"] == parents["pins"]
            and protocol["acquisition_receipt_sha256"] == acquired["pins"]
            and protocol["source_files"] == parent._specs(parents, acquired)
            and protocol["code_sha256"] == parent._code_hashes()
            and aggregate == {"schema": parent.SCHEMA + "-aggregate",
                              "status": "source_qualification_completed",
                              "protocol_sha256": D89_PINS["protocol.json"],
                              "combined_source_support": True,
                              "exact_private_replay_equal": True, **parent.FLAGS}
            and completed == {"schema": parent.SCHEMA + "-completed",
                              "status": "completed_pending_receipt_audit",
                              "protocol_sha256": D89_PINS["protocol.json"],
                              "aggregate_sha256": D89_PINS["aggregate.json"],
                              "progress_sha256": parent.parent._sha(parent.OUT / "progress.json"),
                              **parent.FLAGS}
            and audit == {"schema": parent.SCHEMA + "-audit",
                          "status": "saved_byte_audit_passed",
                          "protocol_sha256": D89_PINS["protocol.json"],
                          "aggregate_sha256": D89_PINS["aggregate.json"],
                          "progress_sha256": parent.parent._sha(parent.OUT / "progress.json"),
                          "completed_sha256": D89_PINS["completed.json"],
                          "raw_source_bytes_rehashed": False, **parent.FLAGS}
            and _read(parent.OUT / "progress.json") == {
                "schema": parent.SCHEMA + "-progress", "phase": "completed", **parent.FLAGS})
    return {"pins": dict(D89_PINS), "protocol": protocol,
            "parent_receipts": parents}


def _mgx_specs(saved_d89: dict) -> dict:
    require(saved_d89["protocol"]["parent_receipt_sha256"] == parent.PARENT_PINS
            and saved_d89["parent_receipts"]["pins"] == parent.PARENT_PINS)
    old_out = ROOT / parent.parent.OUT_NAME
    old_protocol = old_out / "protocol.json"
    _regular(old_protocol)
    require(parent.parent._sha(old_protocol) == parent.PARENT_PINS["protocol.json"])
    saved = _read(old_protocol)
    specs = saved["source_files"]
    require(set(specs) == set(parent.OLD_KEYS) | set(MGX_KEYS))
    result = {key: specs[key] for key in MGX_KEYS}
    for value in result.values():
        require(type(value) is dict and set(value) == {"path", "sha256", "lineage"}
                and type(value["path"]) is str and _hex(value["sha256"])
                and value["lineage"] == "f6x_public")
    return result


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True and CONTRACT.is_file()
            and not CONTRACT.is_symlink() and parent.parent._sha(CONTRACT) == CONTRACT_SHA256)
    saved = _d89_receipt()
    d89_auth, deps = parent._authenticate()
    require(parent._protocol(d89_auth) == saved["protocol"])
    mgx = _mgx_specs(saved)
    for key in MGX_KEYS:
        parent.parent._verify_one_source(mgx, key)
        parent.parent._header_numeric(Path(mgx[key]["path"]), tuple(adapter.COLUMNS),
                                      deps[0][3], deps[0][4])
        parent.parent._verify_one_source(mgx, key)
    result = {"contract_sha256": CONTRACT_SHA256,
              "d89_receipt_sha256": saved["pins"],
              "d89_source_binding": d89_auth,
              "mgx_source_files": mgx,
              "mgx_header_numeric_checks": {key: True for key in MGX_KEYS},
              "code_sha256": _code_hashes()}
    if expected is not None:
        require(result == expected)
    return result, deps


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    d89_report: dict
    d89_private: object
    frame: object
    joint_report: dict
    joint_private: object

    def __repr__(self):
        return "<D92 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict, deps: tuple) -> PrivatePass:
    d89_report, cognitive, frame = parent._project(auth["d89_source_binding"], deps)
    deps[1].validate_report(d89_report)
    require(d89_report["combined_support"] is True)
    specs = auth["mgx_source_files"]
    rows = {}
    for letter in ("G", "H"):
        key = "mgx_" + letter.lower()
        parent.parent._verify_one_source(specs, key)
        rows[letter] = deps[0][1]._read_corrected_table(
            Path(specs[key]["path"]), tuple(adapter.COLUMNS), positional=False)
        parent.parent._verify_one_source(specs, key)
    report, joint = adapter.build(cognitive, rows)
    adapter.validate_report(report)
    return PrivatePass(d89_report, cognitive, frame, report, joint)


def _private_equal(first: PrivatePass, second: PrivatePass, deps: tuple) -> bool:
    require(type(first) is type(second) is PrivatePass)
    return bool(first.d89_report == second.d89_report
                and deps[1].private_equal(first.d89_private, second.d89_private)
                and parent._frame_equal(first.frame, second.frame)
                and first.joint_report == second.joint_report
                and adapter.private_equal(first.joint_private, second.joint_private))


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_joint_projection",
            "contract_sha256": CONTRACT_SHA256,
            "d89_receipt_sha256": auth["d89_receipt_sha256"],
            "d89_source_binding": auth["d89_source_binding"],
            "mgx_source_files": auth["mgx_source_files"],
            "mgx_header_numeric_checks": auth["mgx_header_numeric_checks"],
            "code_sha256": auth["code_sha256"],
            "support_policy": "one_combined_boolean_only", **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "contract_sha256", "d89_receipt_sha256",
        "d89_source_binding", "mgx_source_files", "mgx_header_numeric_checks",
        "code_sha256", "support_policy", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_joint_projection"
            and value["contract_sha256"] == CONTRACT_SHA256
            and value["d89_receipt_sha256"] == D89_PINS
            and type(value["d89_source_binding"]) is dict
            and type(value["mgx_source_files"]) is dict
            and set(value["mgx_source_files"]) == set(MGX_KEYS)
            and value["mgx_header_numeric_checks"] == {key: True for key in MGX_KEYS}
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and value["support_policy"] == "one_combined_boolean_only"
            and all(value[name] is expected for name, expected in FLAGS.items()))


def _safe_trace(error: BaseException) -> list[dict]:
    allowed = {Path(name).name for name in CODE}
    result = []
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
        trace = _safe_trace(error)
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
        protocol = _protocol(auth)
        _validate_protocol(protocol)
        _write(OUT / "protocol.json", protocol)
        psha = parent.parent._sha(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth, deps)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent.parent._sha(OUT / "protocol.json") == psha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth, deps)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second, deps))
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent.parent._sha(OUT / "protocol.json") == psha)
        aggregate = {"schema": SCHEMA + "-aggregate",
                     "status": "source_qualification_completed",
                     "protocol_sha256": psha,
                     "combined_source_support": first.joint_report["combined_support"],
                     "exact_private_replay_equal": True, **FLAGS}
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": psha,
            "aggregate_sha256": parent.parent._sha(OUT / "aggregate.json"),
            "progress_sha256": parent.parent._sha(OUT / "progress.json"), **FLAGS})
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
        require(CONTRACT.is_file() and not CONTRACT.is_symlink()
                and parent.parent._sha(CONTRACT) == CONTRACT_SHA256)
        saved = _d89_receipt()
        mgx = _mgx_specs(saved)
        protocol = _read(OUT / "protocol.json")
        _validate_protocol(protocol)
        require(protocol["d89_receipt_sha256"] == saved["pins"]
                and protocol["d89_source_binding"] == {
                    "contract_sha256": parent.CONTRACT_SHA256,
                    "parent_receipt_sha256": saved["protocol"]["parent_receipt_sha256"],
                    "acquisition_receipt_sha256": saved["protocol"]["acquisition_receipt_sha256"],
                    "source_files": saved["protocol"]["source_files"],
                    "header_numeric_checks": saved["protocol"]["header_numeric_checks"],
                    "code_sha256": saved["protocol"]["code_sha256"]}
                and protocol["mgx_source_files"] == mgx
                and protocol["code_sha256"] == _code_hashes())
        psha = parent.parent._sha(OUT / "protocol.json")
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
        require(completed == {"schema": SCHEMA + "-completed",
                              "status": "completed_pending_receipt_audit",
                              "protocol_sha256": psha,
                              "aggregate_sha256": parent.parent._sha(OUT / "aggregate.json"),
                              "progress_sha256": parent.parent._sha(OUT / "progress.json"), **FLAGS})
        result = {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
                  "protocol_sha256": psha,
                  "aggregate_sha256": parent.parent._sha(OUT / "aggregate.json"),
                  "progress_sha256": parent.parent._sha(OUT / "progress.json"),
                  "completed_sha256": parent.parent._sha(OUT / "completed.json"),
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
        with parent.parent._locked_quiet():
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
