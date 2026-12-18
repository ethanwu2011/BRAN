"""D89 DSST source qualification over fixed NHANES G and H files. Run with --run-after-main-review, or check saved outputs with --audit-receipts."""

from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
import json
import os
from pathlib import Path

import numpy as np

import acquire_bran_cognition_d89 as acquisition
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_COGNITIVE_SOURCE_D89_ATTEMPT1"
AUDIT = ROOT / "BRAN_COGNITIVE_SOURCE_D89_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "eb07e05b439a0de4585468ebd17eb0e893a20e0e37b2f8a200d352f06a303d02"
SOURCE_EXECUTION_ADMITTED = True
ACQUISITION_PINS = {
    "acquisition_receipt.json": "85956c2f8e4f225dae6bb33e8b46ddeeef076185d0694f22e00afb393a279255",
    "completed.json": "558e167dc766dedfa0da6568508977d21e3d711cdcb703b7c0ccea7f5c323dfc",
}
ACQUISITION_CODE_SHA256 = "8403c422be92ba7572c474e40eecc5f824991d402ab691c339c8e6ac781253fc"
CFQ_PINS = {
    "CFQ_G.xpt": "086c0c5a1bcfe965671ec0ff1cd607d6924ce4ddee82610d21eea69bfbf353e7",
    "CFQ_H.xpt": "f1120a0fb956bfb327dbd02a8a2ad2a37054fac38acd2a23ab5b4aca1eb3dabd",
}
PARENT_PINS = {
    "protocol.json": "3225668b2e442185743b496fa85096c104f878a6341b7e55472b2a3ef24e1b8f",
    "aggregate.json": "3dd715b7e40f5bed9bf34773e2c64bfeb9ddef86941c4546b72455db6c535147",
    "completed.json": "e9980237d7f6806438832e30497eec60ae193c9e19a9a21a1edae7dca4244692",
    "audit.json": "877c8516438b3805704b86d537605ec255847924304439ee6ecf3884c26f962f",
}
OLD_KEYS = tuple(f"{kind}_{cycle}" for cycle in ("g", "h")
                 for kind in ("demo", "cbc", "biopro", "smq", "dpq", "bmx"))
SCHEMA = "bran-cognitive-source-d89-v1"
ERROR = "bran_cognitive_source_d89_failed"
CODE = (
    "run_bran_cognitive_source_d89.py", "test_run_bran_cognitive_source_d89.py",
    "bran_cognitive_source_d89.py", "test_bran_cognitive_source_d89.py",
    "acquire_bran_cognition_d89.py", "test_acquire_bran_cognition_d89.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_fatigue_grip_source_d79.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D89_COGNITIVE_OFFICIAL_MAPPING.txt",
)
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "grip_or_dxa_source_read": False, "model_or_checkpoint_loaded": False,
         "clinical_effect_estimated": False, "prior_study_rerun_or_audited": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError"})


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
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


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
        result[name] = parent._sha(path)
    return result


def _parent_receipts() -> dict:
    import bran_fatigue_grip_source_d79 as old_adapter

    old_out = ROOT / parent.OUT_NAME
    old_audit = ROOT / parent.AUDIT_NAME
    require(old_out.is_dir() and not old_out.is_symlink()
            and old_audit.is_dir() and not old_audit.is_symlink()
            and {path.name for path in old_audit.iterdir()} == {"audit.json"})
    for name, expected in PARENT_PINS.items():
        path = (old_audit if name == "audit.json" else old_out) / name
        _regular(path)
        require(parent._sha(path) == expected)
    protocol, aggregate, _, completed = parent._validate_saved_terminal(old_out, old_adapter)
    audit = _read(old_audit / "audit.json")
    require(protocol["code_sha256"] == parent._code_hashes()
            and aggregate["source_support"]["combined_support"] is True
            and audit["status"] == "saved_receipt_audit_passed"
            and audit["protocol_sha256"] == PARENT_PINS["protocol.json"]
            and audit["aggregate_sha256"] == PARENT_PINS["aggregate.json"]
            and audit["completed_sha256"] == PARENT_PINS["completed.json"]
            and completed["status"] == "completed")
    specs = protocol["source_files"]
    require(set(specs) == set(OLD_KEYS) | {"mgx_g", "mgx_h"})
    return {"pins": dict(PARENT_PINS), "source_specs": {key: specs[key] for key in OLD_KEYS}}


def _acquisition_receipt() -> dict:
    require(set(ACQUISITION_PINS) == {"acquisition_receipt.json", "completed.json"}
            and all(_hex(value) for value in ACQUISITION_PINS.values()))
    _regular(acquisition.MAPPING)
    require(acquisition.sha(acquisition.MAPPING) == acquisition.MAPPING_SHA256)
    folder = acquisition.OUT
    require(folder.is_dir() and not folder.is_symlink()
            and {path.name for path in folder.iterdir()} == {
                "CFQ_G.xpt", "CFQ_H.xpt", "acquisition_receipt.json", "completed.json"})
    for name, digest in ACQUISITION_PINS.items():
        path = folder / name
        _regular(path)
        require(acquisition.sha(path) == digest)
    receipt = _read(folder / "acquisition_receipt.json")
    completed = _read(folder / "completed.json")
    require(set(receipt) == {"schema", "files", "mapping_sha256",
                            "source_contract_sha256", "acquisition_code_sha256",
                            "patient_content_emitted", "xport_rows_parsed",
                            "clinical_analysis_performed"}
            and receipt["schema"] == acquisition.SCHEMA + "-receipt"
            and receipt["mapping_sha256"] == acquisition.MAPPING_SHA256
            and receipt["source_contract_sha256"] == CONTRACT_SHA256
            and receipt["acquisition_code_sha256"] == ACQUISITION_CODE_SHA256
            and acquisition.sha(ROOT / "acquire_bran_cognition_d89.py") == ACQUISITION_CODE_SHA256
            and receipt["patient_content_emitted"] is False
            and receipt["xport_rows_parsed"] is False
            and receipt["clinical_analysis_performed"] is False
            and type(receipt["files"]) is dict
            and set(receipt["files"]) == {name for name, _ in acquisition.SOURCES})
    for name, url in acquisition.SOURCES:
        item = receipt["files"][name]
        require(type(item) is dict and set(item) == {"url", "bytes", "sha256"}
                and item["url"] == url and type(item["bytes"]) is int
                and acquisition.MIN_BYTES <= item["bytes"] <= acquisition.MAX_BYTES
                and item["bytes"] % 80 == 0 and item["sha256"] == CFQ_PINS[name])
    require(completed == {
        "schema": acquisition.SCHEMA + "-completed",
        "status": "acquired_pending_source_qualification",
        "receipt_sha256": ACQUISITION_PINS["acquisition_receipt.json"],
        "file_count": 2, "patient_content_emitted": False,
        "xport_rows_parsed": False, "clinical_analysis_performed": False})
    return {"pins": dict(ACQUISITION_PINS), "files": receipt["files"]}


def _specs(parents: dict, acquired: dict) -> dict:
    result = dict(parents["source_specs"])
    for name, _url in acquisition.SOURCES:
        key = "cfq_" + name[-5].lower()
        require(key not in result)
        result[key] = {"path": str(acquisition.OUT / name),
                       "sha256": acquired["files"][name]["sha256"],
                       "lineage": "d89_official_acquisition"}
    require(set(result) == set(OLD_KEYS) | {"cfq_g", "cfq_h"})
    return result


def _source_hashes(specs: dict) -> None:
    for spec in specs.values():
        require(type(spec) is dict and set(spec) == {"path", "sha256", "lineage"}
                and _hex(spec["sha256"]))
        path = Path(spec["path"])
        _regular(path)
        require(parent._sha(path) == spec["sha256"])


def _columns(deps, adapter) -> dict[str, tuple[str, ...]]:
    N = deps[0]
    result = {}
    for cycle in ("g", "h"):
        result.update({
            "demo_" + cycle: tuple(N.DEMO_COLUMNS),
            "cbc_" + cycle: tuple(N.CBC_COLUMNS),
            "biopro_" + cycle: tuple(N.BIOPRO_COLUMNS),
            "smq_" + cycle: tuple(N.SMQ_COLUMNS),
            "dpq_" + cycle: tuple(adapter.COLUMNS["dpq"]),
            "bmx_" + cycle: tuple(adapter.COLUMNS["bmx"]),
            "cfq_" + cycle: tuple(adapter.COLUMNS["cfq"]),
        })
    return result


def _headers(specs: dict, deps, adapter) -> dict:
    columns = _columns(deps, adapter)
    require(set(columns) == set(specs))
    for key, names in columns.items():
        parent._header_numeric(Path(specs[key]["path"]), names, deps[3], deps[4])
    return {key: True for key in sorted(columns)}


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True and CONTRACT.is_file()
            and not CONTRACT.is_symlink() and parent._sha(CONTRACT) == CONTRACT_SHA256)
    parents = _parent_receipts()
    acquired = _acquisition_receipt()
    deps = parent._dependencies(ROOT)
    import bran_cognitive_source_d89 as adapter
    specs = _specs(parents, acquired)
    _source_hashes(specs)
    headers = _headers(specs, deps, adapter)
    result = {"contract_sha256": CONTRACT_SHA256,
              "parent_receipt_sha256": parents["pins"],
              "acquisition_receipt_sha256": acquired["pins"],
              "source_files": specs, "header_numeric_checks": headers,
              "code_sha256": _code_hashes()}
    if expected is not None:
        require(result == expected)
    return result, (deps, adapter)


def _project(bound: dict, deps: tuple) -> tuple[dict, object, object]:
    N, fatigue, _old_adapter, _reader, _types = deps[0]
    adapter = deps[1]
    specs = bound["source_files"]
    columns = _columns(deps[0], adapter)
    cycle_builds = {}
    roster_seqn_parts = {}
    dpq, cfq, bmx, demos = {}, {}, {}, {}
    for letter in ("G", "H"):
        suffix = letter.lower()
        def read(key):
            parent._verify_one_source(specs, key)
            rows = fatigue._read_corrected_table(
                Path(specs[key]["path"]), columns[key], positional=False)
            parent._verify_one_source(specs, key)
            return rows
        demo = read("demo_" + suffix)
        cbc = read("cbc_" + suffix)
        biopro = read("biopro_" + suffix)
        smq = read("smq_" + suffix)
        cycle_builds[letter] = N.build_cycle_0918(letter, demo, cbc, biopro, smq, n_cycles=2)
        roster_seqn_parts[letter] = np.asarray([
            int(N.nhanes_numeric_key(row["SEQN"])) for row in demo
            if (weight := N._finite(row["WTMEC2YR"])) is not None and weight > 0
        ], dtype=np.int64)
        require(len(roster_seqn_parts[letter]) == len(cycle_builds[letter].design_weight))
        demos[letter] = [{"SEQN": row["SEQN"]} for row in demo]
        demo_keys = {N.nhanes_numeric_key(row["SEQN"]) for row in demo}
        for kind, target in (("dpq", dpq), ("cfq", cfq), ("bmx", bmx)):
            target[letter] = read(kind + "_" + suffix)
            require(all(N.nhanes_numeric_key(row["SEQN"]) in demo_keys
                        for row in target[letter]))
    builds = (cycle_builds["G"], cycle_builds["H"])
    frame = parent._pack_gh(builds, N)
    roster_cycle = parent._roster_cycle_gh(builds, N)
    roster_seqn = np.concatenate((roster_seqn_parts["G"], roster_seqn_parts["H"]))
    roster_weight = np.concatenate([build.design_weight for build in builds])
    report, private = adapter.build(frame, roster_cycle, dpq, cfq, bmx, demos,
                                    roster_seqn=roster_seqn, roster_weight=roster_weight)
    adapter.validate_report(report)
    return report, private, frame


def _frame_equal(left, right) -> bool:
    if type(left) is not type(right) or not is_dataclass(left):
        return False
    for field in fields(left):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if type(a) is np.ndarray and type(b) is np.ndarray:
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                return False
        elif a != b:
            return False
    return True


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_projection",
            "contract_sha256": CONTRACT_SHA256,
            "parent_receipt_sha256": auth["parent_receipt_sha256"],
            "acquisition_receipt_sha256": auth["acquisition_receipt_sha256"],
            "source_files": auth["source_files"],
            "header_numeric_checks": auth["header_numeric_checks"],
            "code_sha256": auth["code_sha256"], **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "contract_sha256", "parent_receipt_sha256",
        "acquisition_receipt_sha256", "source_files", "header_numeric_checks",
        "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_projection"
            and value["contract_sha256"] == CONTRACT_SHA256
            and value["parent_receipt_sha256"] == PARENT_PINS
            and value["acquisition_receipt_sha256"] == ACQUISITION_PINS
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(OLD_KEYS) | {"cfq_g", "cfq_h"}
            and value["header_numeric_checks"] == {key: True for key in sorted(value["source_files"])}
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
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
        protocol_sha = parent._sha(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth, deps)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent._sha(OUT / "protocol.json") == protocol_sha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth, deps)
        phase = "private_replay"
        _progress(phase)
        require(first[0] == second[0] and deps[1].private_equal(first[1], second[1])
                and _frame_equal(first[2], second[2]))
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent._sha(OUT / "protocol.json") == protocol_sha)
        aggregate = {"schema": SCHEMA + "-aggregate",
                     "status": "source_qualification_completed",
                     "protocol_sha256": protocol_sha,
                     "combined_source_support": first[0]["combined_support"],
                     "exact_private_replay_equal": True, **FLAGS}
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
            "progress_sha256": parent._sha(OUT / "progress.json"), **FLAGS})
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
                and {item.name for item in OUT.iterdir()} == {
                    "protocol.json", "aggregate.json", "progress.json", "completed.json"})
        require(CONTRACT.is_file() and not CONTRACT.is_symlink()
                and parent._sha(CONTRACT) == CONTRACT_SHA256)
        parents = _parent_receipts()
        acquired = _acquisition_receipt()
        protocol = _read(OUT / "protocol.json")
        _validate_protocol(protocol)
        require(protocol["parent_receipt_sha256"] == parents["pins"]
                and protocol["acquisition_receipt_sha256"] == acquired["pins"]
                and protocol["source_files"] == _specs(parents, acquired)
                and protocol["code_sha256"] == _code_hashes())
        psha = parent._sha(OUT / "protocol.json")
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
            "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
            "progress_sha256": parent._sha(OUT / "progress.json"), **FLAGS})
        result = {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
                  "protocol_sha256": psha,
                  "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
                  "progress_sha256": parent._sha(OUT / "progress.json"),
                  "completed_sha256": parent._sha(OUT / "completed.json"),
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
        with parent._locked_quiet():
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
