"""D93 source check for bronchodilator spirometry in NHANES 2009 to 2012 (cycles F and G).

Checks by hash the downloaded SPX files, the BMX and MCQ files and the DEMO, CBC,
BIOPRO and SMQ files used by D2R, then projects the tables twice with
bran_bronchodilator_source_d93 and requires both passes to match. It saves support
flags only and loads no model.

    python run_bran_bronchodilator_source_d93.py --run-after-main-review
    python run_bran_bronchodilator_source_d93.py --audit-receipts
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import acquire_bran_bronchodilator_d93 as acquisition
import bran_bronchodilator_source_d93 as adapter
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_BRONCHODILATOR_SOURCE_D93_ATTEMPT1"
AUDIT = ROOT / "BRAN_BRONCHODILATOR_SOURCE_D93_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D93_BRONCHODILATOR_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "973e207930ea435edd93a3e8a7229daa744771400d4fd74fce7498b0e189b93e"
SOURCE_EXECUTION_ADMITTED = True
ACQUISITION_PINS = {
    "acquisition_receipt.json": "cef6f62cccf207c80003d6ff47fef7c2d1a2e83a9ef0bacae6b9188ef03dd713",
    "completed.json": "3ddaa981c6574ea459cb169ffc935ca7843e46d7fc2fefbf3ad993225c56a415",
}
SPX_PINS = {
    "SPX_F.xpt": "99477440c27a4b4423a47bf42632a14fca3281545e42937fc42e0523f0abbcfb",
    "SPX_G.xpt": "58177b07ad94a2c005b0c9494cddb82fc94ec8f5c6c13a91b83da035f20770d9",
}
ACQUISITION_CODE_SHA256 = "c5baa4c09b3fef69ff0fa352e53cb7cdc7f2e4fd6c722db3d959d10fdaa13d5a"
D2R_DIR = ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis"
D2R_OUT = D2R_DIR / "EXECUTE_ATTEMPT3"
ACQ_DIR = ROOT / "private_artifacts/nhanes_bronchodilator_d93_source_attempt1"
ACQ_CODE = ROOT / "acquire_bran_bronchodilator_d93.py"
CYCLES = {"F": "2009-2010", "G": "2011-2012"}
KINDS = ("DEMO", "CBC", "BIOPRO", "SMQ", "BMX", "MCQ", "SPX")
OLD_KINDS = frozenset(("DEMO", "CBC", "BIOPRO", "SMQ"))
NEW_KINDS = frozenset(("BMX", "MCQ"))
SCHEMA = "bran-bronchodilator-source-d93-v1"
ERROR = "bran_bronchodilator_source_d93_failed"
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "model_or_checkpoint_loaded": False, "effect_or_profile_fitted": False,
         "old_study_rerun_or_audited": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})
CODE = tuple(sorted({
    "run_bran_bronchodilator_source_d93.py", "test_run_bran_bronchodilator_source_d93.py",
    "bran_bronchodilator_source_d93.py", "test_bran_bronchodilator_source_d93.py",
    "acquire_bran_bronchodilator_d93.py", "test_acquire_bran_bronchodilator_d93.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D93_BRONCHODILATOR_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D93_BRONCHODILATOR_EFFECT_CONTRACT.txt",
}))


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


def _d2r_receipt() -> dict:
    protocol_path, aggregate_path = D2R_OUT / "protocol.json", D2R_OUT / "aggregate.json"
    for path, expected in ((protocol_path, parent.D2R_PROTOCOL_SHA256),
                           (aggregate_path, parent.D2R_AGGREGATE_SHA256)):
        _regular(path)
        require(parent._sha(path) == expected)
    protocol = _read(protocol_path)
    require(protocol["schema"] == "bran-d2r-retina-taught-axis-v1-protocol"
            and protocol["status"] == "frozen_before_any_computation"
            and protocol["mode"] == "execute")
    aggregate = _read(aggregate_path)
    require(aggregate["schema"] == "bran-d2r-retina-taught-axis-v1-aggregate"
            and aggregate["mode"] == "execute"
            and aggregate["protocol_sha256"] == parent.D2R_PROTOCOL_SHA256)
    code = protocol["code_sha256"]
    require(type(code) is dict and len(code) > 0)
    for name, digest in code.items():
        require(type(name) is str and _hex(digest))
        if name.startswith("project/"):
            suffix = name[len("project/"):]
            require(suffix and "/" not in suffix and suffix not in (".", ".."))
            path = ROOT / suffix
        else:
            require("/" not in name and name not in (".", ".."))
            path = D2R_DIR / name
        _regular(path)
        require(parent._sha(path) == digest)
    receipt = protocol["authentication_receipt"]
    require(type(receipt) is dict and type(receipt["source_files"]) is dict)
    original = receipt["source_files"]
    specs = {}
    for letter, cycle in CYCLES.items():
        for kind in OLD_KINDS:
            key = kind.lower() + "_" + letter.lower()
            value = original[key]
            expected_path = Path(f"$BRAN_DATA_HOME/nhanes-uv/raw/{cycle}/{kind}_{letter}.xpt")
            require(type(value) is dict and set(value) == {"path", "sha256"}
                    and value["path"] == str(expected_path) and _hex(value["sha256"]))
            specs[key] = {"path": value["path"], "sha256": value["sha256"],
                          "lineage": "d2r_attempt3"}
    return {"pins": {"protocol.json": parent.D2R_PROTOCOL_SHA256,
                     "aggregate.json": parent.D2R_AGGREGATE_SHA256},
            "source_specs": specs}


def _acquisition_receipt() -> dict:
    require(type(ACQUISITION_PINS) is dict
            and set(ACQUISITION_PINS) == {"acquisition_receipt.json", "completed.json"}
            and all(_hex(digest) for digest in ACQUISITION_PINS.values()))
    require(ACQ_DIR.is_dir() and not ACQ_DIR.is_symlink()
            and {path.name for path in ACQ_DIR.iterdir()} == {
                "SPX_F.xpt", "SPX_G.xpt", "acquisition_receipt.json", "completed.json"})
    for name, digest in ACQUISITION_PINS.items():
        path = ACQ_DIR / name
        _regular(path)
        require(parent._sha(path) == digest)
    receipt = _read(ACQ_DIR / "acquisition_receipt.json")
    completed = _read(ACQ_DIR / "completed.json")
    _regular(ACQ_CODE)
    require(set(receipt) == {"schema", "files", "source_contract_sha256",
                             "acquisition_code_sha256", "patient_content_emitted",
                             "xport_rows_parsed", "clinical_analysis_performed"}
            and receipt["schema"] == acquisition.SCHEMA + "-receipt"
            and receipt["source_contract_sha256"] == CONTRACT_SHA256
            and receipt["acquisition_code_sha256"] == ACQUISITION_CODE_SHA256
            and parent._sha(ACQ_CODE) == ACQUISITION_CODE_SHA256
            and receipt["patient_content_emitted"] is False
            and receipt["xport_rows_parsed"] is False
            and receipt["clinical_analysis_performed"] is False
            and type(receipt["files"]) is dict
            and set(receipt["files"]) == {"SPX_F.xpt", "SPX_G.xpt"})
    for letter in CYCLES:
        name = f"SPX_{letter}.xpt"
        item = receipt["files"][name]
        require(type(item) is dict and set(item) == {"url", "final_url", "bytes", "sha256"}
                and item["url"] == dict(acquisition.SOURCES)[name]
                and acquisition._approved_https_url(item["final_url"])
                and type(item["bytes"]) is int
                and acquisition.MIN_BYTES <= item["bytes"] <= acquisition.MAX_BYTES
                and item["bytes"] % 80 == 0 and item["sha256"] == SPX_PINS[name])
    require(completed == {
        "schema": acquisition.SCHEMA + "-completed",
        "status": "acquired_pending_source_qualification",
        "receipt_sha256": ACQUISITION_PINS["acquisition_receipt.json"],
        "file_count": 2, "patient_content_emitted": False,
        "xport_rows_parsed": False, "clinical_analysis_performed": False})
    return {"pins": dict(ACQUISITION_PINS), "files": receipt["files"]}


def _specs(saved_d2r: dict, acquired: dict, *, live_new: bool) -> dict:
    specs = dict(saved_d2r["source_specs"])
    for letter, cycle in CYCLES.items():
        for kind in NEW_KINDS:
            key = kind.lower() + "_" + letter.lower()
            path = Path(f"$BRAN_DATA_HOME/nhanes-uv/raw/{cycle}/{kind}_{letter}.xpt")
            if live_new:
                _regular(path)
                digest = parent._sha(path)
            else:
                digest = None
            specs[key] = {"path": str(path), "sha256": digest, "lineage": "d93_local_new_projection"}
        key = "spx_" + letter.lower()
        name = f"SPX_{letter}.xpt"
        specs[key] = {"path": str(ACQ_DIR / name),
                      "sha256": acquired["files"][name]["sha256"],
                      "lineage": "d93_official_acquisition"}
    require(set(specs) == {kind.lower() + "_" + letter.lower()
                           for kind in KINDS for letter in CYCLES})
    return specs


def _header(path: Path, columns: tuple[str, ...], types: dict, reader_cls, header_types) -> None:
    with reader_cls(path) as reader:
        observed = header_types(reader)
    require(all(observed.get(name) == types[name] for name in columns))


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True and CONTRACT.is_file()
            and not CONTRACT.is_symlink() and parent._sha(CONTRACT) == CONTRACT_SHA256)
    saved_d2r = _d2r_receipt()
    acquired = _acquisition_receipt()
    deps = parent._dependencies(ROOT)
    specs = _specs(saved_d2r, acquired, live_new=True)
    columns = adapter.COLUMNS
    types = adapter.COLUMN_TYPES
    require(set(columns) == set(KINDS) and set(types) == set(KINDS))
    for letter in CYCLES:
        for kind in KINDS:
            key = kind.lower() + "_" + letter.lower()
            require(type(specs[key]) is dict and set(specs[key]) == {"path", "sha256", "lineage"}
                    and _hex(specs[key]["sha256"])
                    and tuple(types[kind]) == tuple(columns[kind])
                    and set(types[kind].values()) <= {"numeric", "char"})
            parent._verify_one_source(specs, key)
            _header(Path(specs[key]["path"]), tuple(columns[kind]), types[kind], deps[3], deps[4])
            parent._verify_one_source(specs, key)
    auth = {"contract_sha256": CONTRACT_SHA256,
            "d2r_receipt_sha256": saved_d2r["pins"],
            "acquisition_receipt_sha256": acquired["pins"],
            "source_files": specs,
            "header_type_checks": {key: True for key in sorted(specs)},
            "code_sha256": _code_hashes()}
    if expected is not None:
        require(auth == expected)
    return auth, deps


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object

    def __repr__(self):
        return "<D93 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict, deps: tuple) -> PrivatePass:
    specs = auth["source_files"]
    rows = {kind: {} for kind in KINDS}
    reader = deps[1]
    for letter in CYCLES:
        for kind in KINDS:
            key = kind.lower() + "_" + letter.lower()
            parent._verify_one_source(specs, key)
            rows[kind][letter] = reader._read_corrected_table(
                Path(specs[key]["path"]), tuple(adapter.COLUMNS[kind]), positional=False)
            parent._verify_one_source(specs, key)
    report, private = adapter.build(*(rows[kind] for kind in KINDS))
    adapter.validate_report(report)
    return PrivatePass(report, private)


def _private_equal(first: PrivatePass, second: PrivatePass) -> bool:
    require(type(first) is type(second) is PrivatePass)
    return bool(first.report == second.report
                and adapter.private_equal(first.projection, second.projection))


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only", **auth, **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "contract_sha256", "d2r_receipt_sha256",
        "acquisition_receipt_sha256", "source_files", "header_type_checks",
        "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["contract_sha256"] == CONTRACT_SHA256
            and value["d2r_receipt_sha256"] == {
                "protocol.json": parent.D2R_PROTOCOL_SHA256,
                "aggregate.json": parent.D2R_AGGREGATE_SHA256}
            and type(value["acquisition_receipt_sha256"]) is dict
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == {
                kind.lower() + "_" + letter.lower() for kind in KINDS for letter in CYCLES}
            and value["header_type_checks"] == {key: True for key in sorted(value["source_files"])}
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
        psha = parent._sha(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth, deps)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent._sha(OUT / "protocol.json") == psha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth, deps)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(parent._sha(OUT / "protocol.json") == psha)
        aggregate = {"schema": SCHEMA + "-aggregate",
                     "status": "source_qualification_completed",
                     "protocol_sha256": psha,
                     "combined_source_support": first.report["combined_support"],
                     "exact_private_replay_equal": True, **FLAGS}
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": psha,
            "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
            "progress_sha256": parent._sha(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _saved_audit_expected() -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json"})
    require(CONTRACT.is_file() and not CONTRACT.is_symlink()
            and parent._sha(CONTRACT) == CONTRACT_SHA256)
    d2r = _d2r_receipt()
    acquired = _acquisition_receipt()
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["d2r_receipt_sha256"] == d2r["pins"]
            and protocol["acquisition_receipt_sha256"] == acquired["pins"]
            and protocol["code_sha256"] == _code_hashes())
    expected_specs = _specs(d2r, acquired, live_new=False)
    for key, item in expected_specs.items():
        observed = protocol["source_files"][key]
        require(type(observed) is dict and set(observed) == {"path", "sha256", "lineage"}
                and observed["path"] == item["path"]
                and observed["lineage"] == item["lineage"]
                and _hex(observed["sha256"])
                and (item["sha256"] is None or observed["sha256"] == item["sha256"]))
    psha = parent._sha(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256",
                               "combined_source_support", "exact_private_replay_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == psha
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
        "protocol_sha256": psha,
        "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
        "progress_sha256": parent._sha(OUT / "progress.json"), **FLAGS})
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": psha,
            "aggregate_sha256": parent._sha(OUT / "aggregate.json"),
            "progress_sha256": parent._sha(OUT / "progress.json"),
            "completed_sha256": parent._sha(OUT / "completed.json"),
            "raw_source_bytes_rehashed": False, **FLAGS}


def verify_saved_audit() -> dict:
    """Check that the saved audit matches the saved source outputs. Writes nothing."""
    require(AUDIT.is_dir() and not AUDIT.is_symlink()
            and {path.name for path in AUDIT.iterdir()} == {"audit.json"})
    require(_read(AUDIT / "audit.json") == _saved_audit_expected())
    return {"status": "saved_byte_audit_passed", **FLAGS}


def audit_receipts() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = _saved_audit_expected()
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
