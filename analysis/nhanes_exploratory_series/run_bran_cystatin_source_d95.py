"""Source checks for the D95 cystatin C analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from numbers import Real
import os
from pathlib import Path
import sys
from types import MappingProxyType

import numpy as np

import acquire_bran_cystatin_d95 as acquisition
import bran_cystatin_source_d95 as adapter
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_CYSTATIN_SOURCE_D95_ATTEMPT1"
AUDIT = ROOT / "BRAN_CYSTATIN_SOURCE_D95_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D95_CYSTATIN_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "d9734885b96896a7b7ad3b206dc947eebeb2d38d56d2b16f7f9761e6ff811cd9"
SOURCE_EXECUTION_ADMITTED = True
DR99_DIR = ROOT / "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904"
DR99_OUT = DR99_DIR / "EXECUTE_ATTEMPT1"
DR99_PINS = {
    "protocol.json": "38451c041b4b96e3277f291eee60456c2da48929144c068b737af750fa0e50b2",
    "aggregate.json": "38b98230529ed0094edd6fbdfb51f2a691c9ff56febc82288ce140f0eaf7660b",
}
ACQ_DIR = ROOT / "private_artifacts/nhanes_cystatin_d95_source_attempt1"
ACQ_PINS = {
    "acquisition_receipt.json": "1a05a8e2e033fe1ba379b0e13f7574a5ab0e415a126832df53f6fe6cb34c2252",
    "completed.json": "eb5d8314905d1552905c40143f111cd55aa1c98b4e4881fd19d2b70f0d94103c",
}
SSCYST_PINS = {
    "SSCYST_A.xpt": "22b810ae675deffee36fa957bdbf076872d1b18ebc151582e573e40c4ff72cbe",
    "SSCYST_B.xpt": "abc9763522323abb2d12243baa521c952931707abde0601bd9a5fb276f0136d1",
}
ACQ_CODE_SHA256 = "95839240788ade79666d3ba4609a56be286a6c663d2c992fbde37de962efa456"
SCHEMA = "bran-cystatin-source-d95-run-v1"
ERROR = "bran_cystatin_source_d95_failed"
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
    "run_bran_cystatin_source_d95.py", "test_run_bran_cystatin_source_d95.py",
    "bran_cystatin_source_d95.py", "test_bran_cystatin_source_d95.py",
    "acquire_bran_cystatin_d95.py", "test_acquire_bran_cystatin_d95.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py", "bran_nhanes_joint_labs_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D95_CYSTATIN_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D95_CYSTATIN_EFFECT_CONTRACT.txt",
}))
PREFIXES = {
    "d2r": ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis",
    "f6x": ROOT / "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion",
    "knm": ROOT / "BRAN_OVERNIGHT_2026-10-01/knhanes_modalities",
    "project": ROOT,
}
SOURCE_NAMES = {
    "A": {"demo": "DEMO", "cbc": "LAB25", "biopro": "LAB18", "smq": "SMQ",
          "bmx": "BMX", "sscyst": "SSCYST_A"},
    "B": {"demo": "DEMO_B", "cbc": "L25_B", "biopro": "L40_B", "smq": "SMQ_B",
          "bmx": "BMX_B", "sscyst": "SSCYST_B"},
}
YEARS = {"A": "1999-2000", "B": "2001-2002"}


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


def _saved_code_path(name: str) -> Path:
    require(type(name) is str and len(name) > 0 and "\\" not in name
            and not name.startswith("/") and "//" not in name)
    head, sep, rest = name.partition("/")
    if sep and head in PREFIXES:
        root, relative = PREFIXES[head], rest
    else:
        root, relative = DR99_DIR, name
    parts = relative.split("/")
    require(parts and all(part not in ("", ".", "..") for part in parts)
            and not root.is_symlink())
    cursor = root
    for part in parts:
        cursor = cursor / part
        require(not cursor.is_symlink())
    require(cursor.resolve().is_relative_to(root.resolve()))
    return cursor


def _dr99_registry():
    if str(DR99_DIR) not in sys.path:
        sys.path.insert(0, str(DR99_DIR))
    import dr99_protocol as registry
    require(Path(registry.__file__).resolve() == DR99_DIR / "dr99_protocol.py")
    for letter in adapter.CYCLES:
        for kind in ("demo", "cbc", "biopro", "smq"):
            old_kind = "bio" if kind == "biopro" else kind
            key = kind + "_" + letter.lower()
            require(tuple(adapter.COLUMNS[key]) == tuple(registry.file_columns(old_kind, letter)))
    return registry


def _dr99_receipt() -> dict:
    protocol_path, aggregate_path = DR99_OUT / "protocol.json", DR99_OUT / "aggregate.json"
    for path, digest in ((protocol_path, DR99_PINS["protocol.json"]),
                         (aggregate_path, DR99_PINS["aggregate.json"])):
        _regular(path)
        require(parent._sha(path) == digest)
    protocol = _read(protocol_path)
    aggregate = _read(aggregate_path)
    require(protocol["schema"] == "bran-dr99-death-replication-9904-v1-protocol"
            and protocol["status"] == "frozen_before_any_computation"
            and protocol["mode"] == "execute"
            and aggregate["schema"] == "bran-dr99-death-replication-9904-v1-aggregate"
            and aggregate["status"] == "completed"
            and aggregate["mode"] == "execute"
            and aggregate["protocol_sha256"] == DR99_PINS["protocol.json"])
    code = protocol["code_sha256"]
    require(type(code) is dict and len(code) > 0)
    for name, digest in code.items():
        require(_hex(digest))
        path = _saved_code_path(name)
        _regular(path)
        require(parent._sha(path) == digest)
    registry = _dr99_registry()
    receipt = protocol["authentication_receipt"]
    require(type(receipt) is dict and type(receipt["nhanes_1999_2004_files"]) is dict)
    original = receipt["nhanes_1999_2004_files"]
    specs = {}
    for letter in adapter.CYCLES:
        for kind in ("demo", "cbc", "biopro", "smq"):
            old_kind = "bio" if kind == "biopro" else kind
            old_key = old_kind + "_" + letter.lower()
            key = kind + "_" + letter.lower()
            item = original[old_key]
            require(type(item) is dict and set(item) == {"path", "sha256", "source_url"}
                    and item["path"] == str(registry.file_path(old_kind, letter))
                    and item["source_url"] == registry.file_url(old_kind, letter)
                    and _hex(item["sha256"]))
            specs[key] = {"path": item["path"], "sha256": item["sha256"],
                          "lineage": "dr99_attempt1"}
    return {"pins": dict(DR99_PINS), "source_specs": specs}


def _acquisition_receipt() -> dict:
    require(ACQ_DIR.is_dir() and not ACQ_DIR.is_symlink()
            and {path.name for path in ACQ_DIR.iterdir()} == {
                "SSCYST_A.xpt", "SSCYST_B.xpt", "acquisition_receipt.json", "completed.json"})
    for name, digest in ACQ_PINS.items():
        path = ACQ_DIR / name
        _regular(path)
        require(parent._sha(path) == digest)
    receipt = _read(ACQ_DIR / "acquisition_receipt.json")
    completed = _read(ACQ_DIR / "completed.json")
    code_path = ROOT / "acquire_bran_cystatin_d95.py"
    _regular(code_path)
    require(set(receipt) == {"schema", "files", "source_contract_sha256",
                             "acquisition_code_sha256", "patient_content_emitted",
                             "xport_rows_parsed", "clinical_analysis_performed"}
            and receipt["schema"] == acquisition.SCHEMA + "-receipt"
            and receipt["source_contract_sha256"] == CONTRACT_SHA256
            and receipt["acquisition_code_sha256"] == ACQ_CODE_SHA256
            and parent._sha(code_path) == ACQ_CODE_SHA256
            and receipt["patient_content_emitted"] is False
            and receipt["xport_rows_parsed"] is False
            and receipt["clinical_analysis_performed"] is False
            and type(receipt["files"]) is dict
            and set(receipt["files"]) == set(SSCYST_PINS))
    for name, url in acquisition.SOURCES:
        item = receipt["files"][name]
        require(type(item) is dict and set(item) == {"url", "final_url", "bytes", "sha256"}
                and item["url"] == url and item["final_url"] == url
                and acquisition._approved_https_url(item["final_url"])
                and type(item["bytes"]) is int
                and acquisition.MIN_BYTES <= item["bytes"] <= acquisition.MAX_BYTES
                and item["bytes"] % 80 == 0 and item["sha256"] == SSCYST_PINS[name])
    require(completed == {"schema": acquisition.SCHEMA + "-completed",
                          "status": "acquired_pending_source_qualification",
                          "receipt_sha256": ACQ_PINS["acquisition_receipt.json"],
                          "file_count": 2, "patient_content_emitted": False,
                          "xport_rows_parsed": False, "clinical_analysis_performed": False})
    return {"pins": dict(ACQ_PINS), "files": receipt["files"]}


def _specs(dr99: dict, acquired: dict, *, live_new: bool) -> dict:
    specs = dict(dr99["source_specs"])
    for letter in adapter.CYCLES:
        suffix = letter.lower()
        bmx_path = Path(f"$BRAN_DATA_HOME/nhanes-uv/raw/{YEARS[letter]}/{SOURCE_NAMES[letter]['bmx']}.xpt")
        if live_new:
            _regular(bmx_path)
            bmx_digest = parent._sha(bmx_path)
        else:
            bmx_digest = None
        specs["bmx_" + suffix] = {"path": str(bmx_path), "sha256": bmx_digest,
                                 "lineage": "d95_local_new_projection"}
        name = SOURCE_NAMES[letter]["sscyst"] + ".xpt"
        specs["sscyst_" + suffix] = {"path": str(ACQ_DIR / name),
                                    "sha256": acquired["files"][name]["sha256"],
                                    "lineage": "d95_official_acquisition"}
    require(set(specs) == set(adapter.ALL_KEYS))
    return specs


def _header(path: Path, columns: tuple[str, ...], reader_cls, header_types) -> None:
    with reader_cls(path) as reader:
        types = header_types(reader)
    require(all(types.get(name) == "numeric" for name in columns))


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True and CONTRACT.is_file()
            and not CONTRACT.is_symlink() and parent._sha(CONTRACT) == CONTRACT_SHA256)
    dr99 = _dr99_receipt()
    acquired = _acquisition_receipt()
    deps = parent._dependencies(ROOT)
    specs = _specs(dr99, acquired, live_new=True)
    for key in adapter.ALL_KEYS:
        item = specs[key]
        require(type(item) is dict and set(item) == {"path", "sha256", "lineage"}
                and _hex(item["sha256"]))
        parent._verify_one_source(specs, key)
        _header(Path(item["path"]), tuple(adapter.COLUMNS[key]), deps[3], deps[4])
        parent._verify_one_source(specs, key)
    auth = {"contract_sha256": CONTRACT_SHA256,
            "dr99_receipt_sha256": dr99["pins"],
            "acquisition_receipt_sha256": acquired["pins"],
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
    for key in adapter.ALL_KEYS:
        rows = tables[key]
        cols = tuple(adapter.COLUMNS[key])
        arrays = {}
        for column in cols:
            values = np.asarray([_number(row[column]) for row in rows], dtype=np.float64)
            arrays[column] = np.frombuffer(np.ascontiguousarray(values).tobytes(), dtype=np.float64)
        fields[key] = MappingProxyType(arrays)
    return MappingProxyType(fields)


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object
    source_fields: MappingProxyType

    def __repr__(self):
        return "<D95 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict, deps: tuple) -> PrivatePass:
    specs = auth["source_files"]
    tables = {}
    reader = deps[1]
    for key in adapter.ALL_KEYS:
        parent._verify_one_source(specs, key)
        tables[key] = reader._read_corrected_table(
            Path(specs[key]["path"]), tuple(adapter.COLUMNS[key]), positional=False)
        parent._verify_one_source(specs, key)
    report, private = adapter.project_tables(tables)
    adapter.validate_aggregate(report)
    for cycle in (0, 1):
        require(int(np.count_nonzero(private.cycle == cycle)) <= 25_000)
    return PrivatePass(report, private, _private_fields(tables))


def _private_equal(first: PrivatePass, second: PrivatePass) -> bool:
    require(type(first) is type(second) is PrivatePass)
    if first.report != second.report or not adapter.private_equal(first.projection, second.projection):
        return False
    if set(first.source_fields) != set(second.source_fields) or set(first.source_fields) != set(adapter.ALL_KEYS):
        return False
    for key in adapter.ALL_KEYS:
        left, right = first.source_fields[key], second.source_fields[key]
        if set(left) != set(right) or set(left) != set(adapter.COLUMNS[key]):
            return False
        for column in adapter.COLUMNS[key]:
            a, b = left[column], right[column]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                return False
    return True


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only", **auth, **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "contract_sha256", "dr99_receipt_sha256",
        "acquisition_receipt_sha256", "source_files", "header_numeric_checks",
        "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["contract_sha256"] == CONTRACT_SHA256
            and value["dr99_receipt_sha256"] == DR99_PINS
            and value["acquisition_receipt_sha256"] == ACQ_PINS
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(adapter.ALL_KEYS)
            and value["header_numeric_checks"] == {
                key: True for key in sorted(adapter.ALL_KEYS)}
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
    dr99 = _dr99_receipt()
    acquired = _acquisition_receipt()
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["dr99_receipt_sha256"] == dr99["pins"]
            and protocol["acquisition_receipt_sha256"] == acquired["pins"]
            and protocol["code_sha256"] == _code_hashes())
    expected_specs = _specs(dr99, acquired, live_new=False)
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
