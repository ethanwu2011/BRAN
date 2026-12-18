"""Source checks for D113. No clinical model is loaded here."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
from types import MappingProxyType

import numpy as np

import acquire_bran_renal_context_d113 as acquisition
import bran_renal_context_source_d113 as adapter
import run_bran_cystatin_source_d95 as d95run


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RENAL_CONTEXT_SOURCE_D113_ATTEMPT1"
AUDIT = ROOT / "BRAN_RENAL_CONTEXT_SOURCE_D113_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D113_SOURCE_AND_EFFECT_CONTRACT.txt"
SCHEMA = "bran-renal-context-source-d113-run-v1"
ERROR = "bran_renal_context_source_d113_failed"
SOURCE_EXECUTION_ADMITTED = True
# Hashes of the D113 source specification and of the four official NHANES files.
CONTRACT_SHA256 = "170f8a0736d2bfb2f41c48251c4a22d826516fcb08b5a138fee007380992af8f"
SOURCE_BINDINGS = {
    "dxx_a": {
        "path": str(ROOT / "private_artifacts/nhanes_renal_context_d113_source_attempt1/DXX.xpt"),
        "url": "https://wwwn.cdc.gov/nchs/data/nhanes/public/1999/datafiles/dxx.xpt",
        "sha256": "9567c94c4a2efd3bb67817f051bec4e778c648c9a2dd222a894fe0ca78598d37",
    },
    "dxx_b": {
        "path": str(ROOT / "private_artifacts/nhanes_renal_context_d113_source_attempt1/DXX_B.xpt"),
        "url": "https://wwwn.cdc.gov/nchs/data/nhanes/public/2001/datafiles/dxx_b.xpt",
        "sha256": "6eeb2dabff1fc4a33df2dfe2b46e86eb6f0986319f238f1cb8066e7d695852f6",
    },
    "urine_a": {
        "path": str(ROOT / "private_artifacts/nhanes_renal_context_d113_source_attempt1/LAB16.xpt"),
        "url": "https://wwwn.cdc.gov/nchs/data/nhanes/public/1999/datafiles/lab16.xpt",
        "sha256": "93e47660c2c647d368549b1ff940eee4aa12015906395cfa432721fc4c00feea",
    },
    "urine_b": {
        "path": str(ROOT / "private_artifacts/nhanes_renal_context_d113_source_attempt1/L16_B.xpt"),
        "url": "https://wwwn.cdc.gov/nchs/data/nhanes/public/2001/datafiles/l16_b.xpt",
        "sha256": "730e2cf809f940ef7240187006bc11542996692305ce1ae27cc6471f1369167e",
    },
}
ACQ_DIR = ROOT / "private_artifacts/nhanes_renal_context_d113_source_attempt1"
ACQ_PINS = {
    "acquisition_receipt.json": "0c46b89a35aaaf7fd5cdeabce2d005addb4d7a606c66f2a85cfc0113c363905c",
    "completed.json": "5aa3baae7955708a2f0f19c6005f0d27fd5bd120ea667ebabecc476a85d1c6b0",
}
ACQ_SCHEMA = acquisition.SCHEMA
OLD_SOURCE_PINS = {
    "protocol.json": "ed40c270d4507ed2c3bfa79f233eb6d72e9819a5b86801cb9f3d2a38d9dc80e6",
    "aggregate.json": "cbb8d9de618cdc7696bb2e4d4f7ac17246a085ff8b1c1987bbeac8602ddcb893",
    "completed.json": "7c77edac50c988cfb66c924c0f0be2c06d547d906127a6390803feae8940331a",
    "audit.json": "d10801b0435dc018599f26cded9bf9de733c1d8f89c9c0bb0c55dd56bfffd70f",
}
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "model_or_checkpoint_loaded": False, "effect_or_profile_fitted": False,
         "old_study_rerun_or_audited": False, "raw_source_bytes_rehashed_during_saved_audit": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
CODE = tuple(sorted({
    "run_bran_renal_context_source_d113.py", "test_run_bran_renal_context_source_d113.py",
    "bran_renal_context_source_d113.py", "test_bran_renal_context_source_d113.py",
    "run_bran_cystatin_source_d95.py", "bran_cystatin_source_d95.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py", "bran_nhanes_joint_labs_v1.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_nhanes_fatigue_source_d50_v2.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D113_SCIENTIFIC_INTENT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D113_RENAL_PHENOTYPE_PUBLIC_REVIEW.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D113_SOURCE_AND_EFFECT_CONTRACT.txt",
    "acquire_bran_renal_context_d113.py", "test_acquire_bran_renal_context_d113.py",
}))
NEW_KEYS = ("dxx_a", "dxx_b", "urine_a", "urine_b")
SOURCE_URLS = {
    "dxx_a": "https://wwwn.cdc.gov/nchs/data/nhanes/public/1999/datafiles/dxx.xpt",
    "dxx_b": "https://wwwn.cdc.gov/nchs/data/nhanes/public/2001/datafiles/dxx_b.xpt",
    "urine_a": "https://wwwn.cdc.gov/nchs/data/nhanes/public/1999/datafiles/lab16.xpt",
    "urine_b": "https://wwwn.cdc.gov/nchs/data/nhanes/public/2001/datafiles/l16_b.xpt",
}
SOURCE_FILENAMES = {"dxx_a": "DXX.xpt", "dxx_b": "DXX_B.xpt",
                    "urine_a": "LAB16.xpt", "urine_b": "L16_B.xpt"}
ALLOWED_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
    "PermissionError", "RuntimeError", "MemoryError", "FileNotFoundError",
    "UnicodeError", "AssertionError", "ImportError", "IndexError",
    "OverflowError", "AttributeError"})


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _hash(path: Path) -> str:
    _regular(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _code_hashes() -> dict[str, str]:
    return {name: _hash(ROOT / name) for name in CODE}


def _acquisition_receipt(*, live_source: bool) -> dict:
    require(acquisition.OUT == ACQ_DIR and acquisition.CONTRACT_SHA256 == CONTRACT_SHA256
            and tuple(acquisition.SOURCE_FILES) == tuple(
                (key, SOURCE_FILENAMES[key], SOURCE_URLS[key]) for key in NEW_KEYS))
    require(type(ACQ_PINS) is dict and set(ACQ_PINS) == {
        "acquisition_receipt.json", "completed.json"}
        and all(_hex(value) for value in ACQ_PINS.values()))
    require(ACQ_DIR.is_dir() and not ACQ_DIR.is_symlink())
    if live_source:
        require({path.name for path in ACQ_DIR.iterdir()} == {
            *SOURCE_FILENAMES.values(), *ACQ_PINS})
    for name, digest in ACQ_PINS.items():
        require(_hash(ACQ_DIR / name) == digest)
    receipt = _read(ACQ_DIR / "acquisition_receipt.json")
    terminal = _read(ACQ_DIR / "completed.json")
    require(type(receipt) is dict and set(receipt) == {
        "schema", "status", "source_contract_sha256", "acquisition_code_sha256",
        "test_code_sha256", "files", "patient_content_emitted", "xport_rows_parsed",
        "clinical_analysis_performed"}
        and receipt["schema"] == ACQ_SCHEMA + "-receipt"
        and receipt["status"] == "acquired_pending_source_qualification"
        and receipt["source_contract_sha256"] == CONTRACT_SHA256
        and receipt["acquisition_code_sha256"] == _hash(ROOT / "acquire_bran_renal_context_d113.py")
        and receipt["test_code_sha256"] == _hash(ROOT / "test_acquire_bran_renal_context_d113.py")
        and receipt["patient_content_emitted"] is False
        and receipt["xport_rows_parsed"] is False
        and receipt["clinical_analysis_performed"] is False
        and type(receipt["files"]) is dict and set(receipt["files"]) == set(NEW_KEYS))
    for key in NEW_KEYS:
        item = receipt["files"][key]
        require(type(item) is dict and set(item) == {
            "filename", "requested_url", "final_url", "bytes", "sha256"}
            and item["filename"] == SOURCE_FILENAMES[key]
            and item["requested_url"] == SOURCE_URLS[key]
            and acquisition._approved_https_url(item["final_url"])
            and type(item["bytes"]) is int
            and acquisition.MIN_BYTES <= item["bytes"] <= acquisition.MAX_BYTES
            and item["bytes"] % 80 == 0 and _hex(item["sha256"]))
        if live_source:
            path = ACQ_DIR / item["filename"]
            _regular(path)
            require(path.stat().st_size == item["bytes"] and _hash(path) == item["sha256"])
    require(type(terminal) is dict and set(terminal) == {
        "schema", "status", "receipt_sha256", "file_count", "source_contract_sha256",
        "acquisition_code_sha256", "test_code_sha256", "patient_content_emitted",
        "xport_rows_parsed", "clinical_analysis_performed"}
        and terminal["schema"] == ACQ_SCHEMA + "-completed"
        and terminal["status"] == "acquired_pending_source_qualification"
        and terminal["receipt_sha256"] == ACQ_PINS["acquisition_receipt.json"]
        and terminal["file_count"] == 4
        and terminal["source_contract_sha256"] == CONTRACT_SHA256
        and terminal["acquisition_code_sha256"] == receipt["acquisition_code_sha256"]
        and terminal["test_code_sha256"] == receipt["test_code_sha256"]
        and terminal["patient_content_emitted"] is False
        and terminal["xport_rows_parsed"] is False
        and terminal["clinical_analysis_performed"] is False)
    return receipt


def _new_specs(acquired: dict) -> dict:
    require(type(SOURCE_BINDINGS) is dict and set(SOURCE_BINDINGS) == set(NEW_KEYS))
    result = {}
    for key in NEW_KEYS:
        item = SOURCE_BINDINGS[key]
        saved = acquired["files"][key]
        require(type(item) is dict and set(item) == {"path", "url", "sha256"}
                and type(item["path"]) is str and type(item["url"]) is str
                and item["url"] == SOURCE_URLS[key]
                and item["url"] == saved["requested_url"]
                and item["sha256"] == saved["sha256"] and _hex(item["sha256"]))
        path = Path(item["path"])
        require(path == ACQ_DIR / saved["filename"])
        result[key] = {"path": str(path), "sha256": item["sha256"],
                       "source_url": item["url"], "final_url": saved["final_url"],
                       "lineage": "d113_frozen_official_file"}
    require(len({v["path"] for v in result.values()}) == 4
            and len({v["source_url"] for v in result.values()}) == 4)
    return result


def _d95_saved_source() -> tuple[dict, dict]:
    require(d95run.verify_saved_audit()["status"] == "saved_byte_audit_passed")
    for name, digest in OLD_SOURCE_PINS.items():
        path = (d95run.AUDIT if name == "audit.json" else d95run.OUT) / name
        require(_hash(path) == digest)
    protocol = _read(d95run.OUT / "protocol.json")
    aggregate = _read(d95run.OUT / "aggregate.json")
    d95run._validate_protocol(protocol)
    require(aggregate["combined_source_support"] is True
            and aggregate["protocol_sha256"] == _hash(d95run.OUT / "protocol.json"))
    return protocol, aggregate


def _auth(*, live_source: bool, expected: dict | None = None) -> tuple[dict, tuple | None]:
    require((not live_source or SOURCE_EXECUTION_ADMITTED is True)
            and _hex(CONTRACT_SHA256) and _hash(CONTRACT) == CONTRACT_SHA256)
    old, _ = _d95_saved_source()
    require(type(adapter.SOURCE_COLUMNS) is MappingProxyType or
            isinstance(adapter.SOURCE_COLUMNS, dict))
    require(_hex(adapter.SOURCE_SCHEMA_SHA256))
    specs = dict(old["source_files"])
    require(set(specs) == set(d95run.adapter.ALL_KEYS))
    acquired = _acquisition_receipt(live_source=live_source)
    specs.update(_new_specs(acquired))
    require(set(specs) == set(adapter.SOURCE_COLUMNS))
    deps = None
    if live_source:
        deps = d95run.parent._dependencies(ROOT)
        for key in sorted(specs):
            item = specs[key]
            require(type(item) is dict and _hex(item["sha256"]))
            d95run.parent._verify_one_source(specs, key)
            d95run._header(Path(item["path"]), tuple(adapter.SOURCE_COLUMNS[key]),
                           deps[3], deps[4])
            d95run.parent._verify_one_source(specs, key)
    auth = {"contract_sha256": CONTRACT_SHA256,
            "source_schema_sha256": adapter.SOURCE_SCHEMA_SHA256,
            "d95_source_protocol_sha256": _hash(d95run.OUT / "protocol.json"),
            "d95_source_aggregate_sha256": _hash(d95run.OUT / "aggregate.json"),
            "d95_source_audit_sha256": _hash(d95run.AUDIT / "audit.json"),
            "acquisition_receipt_sha256": dict(ACQ_PINS),
            "source_files": specs,
            "header_numeric_checks": {key: True for key in sorted(specs)},
            "code_sha256": _code_hashes()}
    if expected is not None:
        require(auth == expected)
    return auth, deps


def _number(value: object) -> float:
    if value is None:
        return math.nan
    require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Real))
    number = float(value)
    require(not math.isinf(number))
    return number


def _private_fields(tables: dict) -> MappingProxyType:
    fields = {}
    for key in sorted(adapter.SOURCE_COLUMNS):
        columns = tuple(adapter.SOURCE_COLUMNS[key])
        arrays = {}
        for column in columns:
            values = np.asarray([_number(row[column]) for row in tables[key]], dtype=np.float64)
            arrays[column] = np.frombuffer(np.ascontiguousarray(values).tobytes(),
                                           dtype=np.float64)
        fields[key] = MappingProxyType(arrays)
    return MappingProxyType(fields)


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object
    source_fields: MappingProxyType

    def __repr__(self):
        return "<D113 private source pass withheld>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict, deps: tuple) -> PrivatePass:
    specs = auth["source_files"]
    tables = {}
    for key in sorted(adapter.SOURCE_COLUMNS):
        d95run.parent._verify_one_source(specs, key)
        tables[key] = deps[1]._read_corrected_table(
            Path(specs[key]["path"]), tuple(adapter.SOURCE_COLUMNS[key]), positional=False)
        d95run.parent._verify_one_source(specs, key)
    report, private = adapter.project_tables(tables)
    adapter.validate_aggregate(report)
    return PrivatePass(report, private, _private_fields(tables))


def _private_equal(first: PrivatePass, second: PrivatePass) -> bool:
    if type(first) is not PrivatePass or type(second) is not PrivatePass:
        return False
    if first.report != second.report or not adapter.private_equal(first.projection, second.projection):
        return False
    if set(first.source_fields) != set(second.source_fields):
        return False
    for key in first.source_fields:
        if set(first.source_fields[key]) != set(second.source_fields[key]):
            return False
        for column in first.source_fields[key]:
            a, b = first.source_fields[key][column], second.source_fields[key][column]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                return False
    return True


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only", **auth, **FLAGS}


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _safe_trace(error: BaseException) -> list[dict]:
    permitted = {Path(name).name for name in CODE}
    result = []
    seen = set()
    current = error
    while current is not None and id(current) not in seen and len(seen) < 6:
        seen.add(id(current))
        trace = current.__traceback__
        while trace is not None:
            path = Path(trace.tb_frame.f_code.co_filename)
            if path.parent == ROOT and path.name in permitted:
                name = type(current).__name__
                result.append({"module": path.name, "line": int(trace.tb_lineno),
                               "error_class": name if name in ALLOWED_CLASSES else "other"})
            trace = trace.tb_next
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return result[-12:]


def _failure(folder: Path, phase: str, error: BaseException, *, audit=False) -> None:
    terminal = folder / ("audit.json" if audit else "completed.json")
    if folder.is_dir() and not folder.is_symlink() and not terminal.exists() and not (folder / "failure.json").exists():
        try:
            trace = _safe_trace(error)
            _write(folder / "failure.json", {
                "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
                "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
                "phase": phase if phase in PHASES else "authentication",
                "error_class": type(error).__name__ if type(error).__name__ in ALLOWED_CLASSES else "other",
                "code_site": trace[-1] if trace else None,
                "safe_code_trace": trace, **FLAGS})
        except Exception:
            pass


def run_after_main_review() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True and _hex(CONTRACT_SHA256)
            and type(SOURCE_BINDINGS) is dict)
    require(not OUT.exists() and not OUT.is_symlink()
            and not AUDIT.exists() and not AUDIT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        auth, deps = _auth(live_source=True)
        _write(OUT / "protocol.json", _protocol(auth))
        protocol_pin = _hash(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth, deps)
        phase = "between_pass_authentication"
        _progress(phase)
        _auth(live_source=True, expected=auth)
        require(_hash(OUT / "protocol.json") == protocol_pin)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth, deps)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
        phase = "post_authentication"
        _progress(phase)
        _auth(live_source=True, expected=auth)
        require(_hash(OUT / "protocol.json") == protocol_pin)
        _write(OUT / "aggregate.json", {
            "schema": SCHEMA + "-aggregate", "status": "source_qualification_completed",
            "protocol_sha256": protocol_pin,
            "combined_source_support": first.report["combined_support"],
            "exact_private_replay_equal": True, **FLAGS})
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": protocol_pin,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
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
    auth, _ = _auth(live_source=False)
    protocol = _read(OUT / "protocol.json")
    require(protocol == _protocol(auth))
    pin = _hash(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256",
            "combined_source_support", "exact_private_replay_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == pin
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
        "protocol_sha256": pin,
        "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "progress_sha256": _hash(OUT / "progress.json"), **FLAGS})
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": pin,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "completed_sha256": _hash(OUT / "completed.json"), **FLAGS}


def verify_saved_audit() -> dict:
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
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    try:
        with d95run.parent._locked_quiet():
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
