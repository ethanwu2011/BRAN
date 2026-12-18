"""Source checks for the D101 OGTT analysis in NHANES H."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from numbers import Real
import os
from pathlib import Path
from types import MappingProxyType

import numpy as np

import bran_ogtt_h_source_d101 as adapter
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_OGTT_H_SOURCE_D101_ATTEMPT1"
AUDIT = ROOT / "BRAN_OGTT_H_SOURCE_D101_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_SOURCE_CONTRACT.txt"
EFFECT_CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_EFFECT_CONTRACT.txt"
UNIT_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_H_INPUT_UNIT_RECEIPT.txt"
PUBLIC_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_PUBLIC_READINESS.txt"
CONTRACT_SHA256 = "31865ca19fd5ddf5945766ec451e00df4f58261a0b6807746473b31aca2a8c1c"
EFFECT_CONTRACT_SHA256 = "d9c5c3f4cef60d0dc7a41e308d7b939e34ae39258d24376af3816166e4779840"
UNIT_NOTE_SHA256 = "63738481dcfdc1c83c1204d2a3d741ea1fb4d45581c7c46c298a70d04d4bcb1a"
PUBLIC_NOTE_SHA256 = "eedba65b7cd817915f034f10144201fd52680941ee8dce9f13187a1432f56979"
SOURCE_EXECUTION_ADMITTED = True
ACQ_PINS = {
    "acquisition_receipt.json": "0b18a58ba4f9519400974cf2a3e0d0483bb883e345e5bf67672d1eda155e019d",
    "completed.json": "0f9941fe2860f82523c434618f4b9fd65cf3b5c5e22090ca9ef77a4b6153f357",
}
ACQUIRED_PINS = {
    "OGTT_H.xpt": "0fcd192aa5b8ee47239764b18ee9df5ac94e666f317085a1685ad5cb0a907b00",
    "GLU_H.xpt": "8aa3a41a8135eea6ad761bf7711ec18b29698d76aca3ae8fe487ef89ec9631da",
}
ACQ_CODE_SHA256 = "f79b9418d73c71b4f062412db87c6367152eb44e12bc05f93b17ca39a10fdca4"
ACQ_TEST_SHA256 = "463ae6558dad39cf9203dd72660a3154755aba0c9be227e94c8646ae515293f6"
ACQ_DIR = ROOT / "private_artifacts/nhanes_ogtt_h_d101_source_attempt2"
ACQ_CODE = ROOT / "acquire_bran_ogtt_h_d101_attempt2.py"
ACQ_TEST = ROOT / "test_acquire_bran_ogtt_h_d101_attempt2.py"
ACQ_SCHEMA = "bran-ogtt-h-d101-public-source-acquisition-v1"
D2R_DIR = ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis"
D2R_OUT = D2R_DIR / "EXECUTE_ATTEMPT3"
SCHEMA = "bran-ogtt-h-source-d101-run-v1"
ERROR = "bran_ogtt_h_source_d101_failed"
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "model_or_checkpoint_loaded": False, "effect_or_profile_fitted": False,
         "old_study_rerun_or_audited": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})
OLD_KEYS = ("demo_h", "cbc_h", "biopro_h", "smq_h")
LOCAL_KEYS = ("ghb_h", "bmx_h")
ACQUIRED_KEYS = ("ogtt_h", "glu_h")
SOURCE_URLS = {kind + "_h":
               f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/{kind.upper()}_H.xpt"
               for kind in ("ogtt", "glu", "ghb", "bmx")}
CODE = tuple(sorted({
    "run_bran_ogtt_h_source_d101.py", "test_run_bran_ogtt_h_source_d101.py",
    "bran_ogtt_h_source_d101.py", "test_bran_ogtt_h_source_d101.py",
    "acquire_bran_ogtt_h_d101_attempt2.py", "test_acquire_bran_ogtt_h_d101_attempt2.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py", "bran_nhanes_joint_labs_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_EFFECT_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_H_INPUT_UNIT_RECEIPT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_PUBLIC_READINESS.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_RENEWED_EXECUTION_ADMISSION_2026-10-08.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_ACQUISITION_TECHNICAL_RETRY_2026-10-08.txt",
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


def _saved_code_path(name: str) -> Path:
    require(type(name) is str and name and "\\" not in name and not name.startswith("/"))
    if name.startswith("project/"):
        root, relative = ROOT, name[len("project/"):]
    else:
        root, relative = D2R_DIR, name
    parts = relative.split("/")
    require(parts and all(part not in ("", ".", "..") for part in parts)
            and not root.is_symlink())
    cursor = root
    for part in parts:
        cursor = cursor / part
        require(not cursor.is_symlink())
    require(cursor.resolve().is_relative_to(root.resolve()))
    return cursor


def _d2r_receipt() -> dict:
    pins = {"protocol.json": parent.D2R_PROTOCOL_SHA256,
            "aggregate.json": parent.D2R_AGGREGATE_SHA256}
    for name, digest in pins.items():
        path = D2R_OUT / name
        _regular(path)
        require(parent._sha(path) == digest)
    protocol, aggregate = _read(D2R_OUT / "protocol.json"), _read(D2R_OUT / "aggregate.json")
    require(protocol["schema"] == "bran-d2r-retina-taught-axis-v1-protocol"
            and protocol["status"] == "frozen_before_any_computation"
            and protocol["mode"] == "execute"
            and aggregate["schema"] == "bran-d2r-retina-taught-axis-v1-aggregate"
            and aggregate["status"] == "completed" and aggregate["mode"] == "execute"
            and aggregate["protocol_sha256"] == pins["protocol.json"])
    code = protocol["code_sha256"]
    require(type(code) is dict and len(code) > 0)
    for name, digest in code.items():
        require(_hex(digest))
        path = _saved_code_path(name)
        _regular(path)
        require(parent._sha(path) == digest)
    saved = protocol["authentication_receipt"]["source_files"]
    require(type(saved) is dict)
    specs = {}
    for kind in ("demo", "cbc", "biopro", "smq"):
        key = kind + "_h"
        item = saved[key]
        path = f"$BRAN_DATA_HOME/nhanes-uv/raw/2013-2014/{kind.upper()}_H.xpt"
        require(type(item) is dict and set(item) == {"path", "sha256"}
                and item["path"] == path and _hex(item["sha256"]))
        specs[key] = {"path": path, "sha256": item["sha256"],
                      "lineage": "d2r_attempt3"}
    return {"pins": pins, "source_specs": specs}


def _acquisition_receipt() -> dict:
    require(type(ACQ_PINS) is dict and set(ACQ_PINS) == {
        "acquisition_receipt.json", "completed.json"}
        and all(_hex(v) for v in ACQ_PINS.values())
        and type(ACQUIRED_PINS) is dict and set(ACQUIRED_PINS) == {
            "OGTT_H.xpt", "GLU_H.xpt"}
        and all(_hex(v) for v in ACQUIRED_PINS.values())
        and _hex(ACQ_CODE_SHA256) and _hex(ACQ_TEST_SHA256))
    require(ACQ_DIR.is_dir() and not ACQ_DIR.is_symlink()
            and {path.name for path in ACQ_DIR.iterdir()} == {
                "OGTT_H.xpt", "GLU_H.xpt", "acquisition_receipt.json", "completed.json"})
    for name, digest in ACQ_PINS.items():
        path = ACQ_DIR / name
        _regular(path)
        require(parent._sha(path) == digest)
    for path, digest in ((ACQ_CODE, ACQ_CODE_SHA256), (ACQ_TEST, ACQ_TEST_SHA256)):
        _regular(path)
        require(parent._sha(path) == digest)
    receipt = _read(ACQ_DIR / "acquisition_receipt.json")
    completed = _read(ACQ_DIR / "completed.json")
    require(set(receipt) == {"schema", "files", "source_contract_sha256",
                             "public_readiness_sha256", "H_input_unit_receipt_sha256",
                             "acquisition_code_sha256", "acquisition_test_sha256",
                             "xport_header_validated", "patient_content_emitted",
                             "xport_rows_parsed", "clinical_analysis_performed"}
            and receipt["schema"] == ACQ_SCHEMA + "-receipt"
            and receipt["source_contract_sha256"] == CONTRACT_SHA256
            and receipt["public_readiness_sha256"] == PUBLIC_NOTE_SHA256
            and receipt["H_input_unit_receipt_sha256"] == UNIT_NOTE_SHA256
            and receipt["acquisition_code_sha256"] == ACQ_CODE_SHA256
            and receipt["acquisition_test_sha256"] == ACQ_TEST_SHA256
            and receipt["xport_header_validated"] is True
            and receipt["patient_content_emitted"] is False
            and receipt["xport_rows_parsed"] is False
            and receipt["clinical_analysis_performed"] is False
            and type(receipt["files"]) is dict
            and set(receipt["files"]) == set(ACQUIRED_PINS))
    for name, digest in ACQUIRED_PINS.items():
        key = name[:-4].lower()
        item = receipt["files"][name]
        require(type(item) is dict and set(item) == {"url", "final_url", "bytes", "sha256"}
                and item["url"] == SOURCE_URLS[key]
                and item["final_url"] == SOURCE_URLS[key]
                and type(item["bytes"]) is int and 640 <= item["bytes"] <= 20_000_000
                and item["bytes"] % 80 == 0 and item["sha256"] == digest)
    require(completed == {"schema": ACQ_SCHEMA + "-completed",
                          "status": "acquired_pending_source_qualification",
                          "receipt_sha256": ACQ_PINS["acquisition_receipt.json"],
                          "file_count": 2, "patient_content_emitted": False,
                          "xport_rows_parsed": False, "clinical_analysis_performed": False})
    return {"pins": dict(ACQ_PINS), "files": receipt["files"]}


def _specs(d2r: dict, acquired: dict, *, live_local: bool) -> dict:
    specs = dict(d2r["source_specs"])
    for key in LOCAL_KEYS:
        kind = key[:-2]
        path = Path(f"$BRAN_DATA_HOME/nhanes-uv/raw/2013-2014/{kind.upper()}_H.xpt")
        if live_local:
            _regular(path)
        specs[key] = {"path": str(path),
                      "sha256": parent._sha(path) if live_local else None,
                      "lineage": "d101_local_new_projection",
                      "source_url": SOURCE_URLS[key]}
    for key in ACQUIRED_KEYS:
        name = key[:-2].upper() + "_H.xpt"
        specs[key] = {"path": str(ACQ_DIR / name),
                      "sha256": acquired["files"][name]["sha256"],
                      "lineage": "d101_official_acquisition",
                      "source_url": SOURCE_URLS[key]}
    require(set(specs) == set(adapter.ALL_KEYS))
    return specs


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True)
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256),
                         (UNIT_NOTE, UNIT_NOTE_SHA256), (PUBLIC_NOTE, PUBLIC_NOTE_SHA256)):
        _regular(path)
        require(parent._sha(path) == digest)
    d2r, acquired = _d2r_receipt(), _acquisition_receipt()
    deps = parent._dependencies(ROOT)
    require(adapter.CYCLES == ("H",) and adapter.CYCLE_RELEASE == {"H": 8}
            and adapter.CYCLE_INDEX == {"H": 2}
            and adapter.COLUMNS["demo_h"] == tuple(deps[0].DEMO_COLUMNS) + ("RIDEXPRG",)
            and adapter.COLUMNS["cbc_h"] == tuple(deps[0].CBC_COLUMNS)
            and adapter.COLUMNS["biopro_h"] == tuple(deps[0].BIOPRO_COLUMNS)
            and adapter.COLUMNS["smq_h"] == tuple(deps[0].SMQ_COLUMNS))
    specs = _specs(d2r, acquired, live_local=True)
    for key in adapter.ALL_KEYS:
        parent._verify_one_source(specs, key)
        parent._header_numeric(Path(specs[key]["path"]), tuple(adapter.COLUMNS[key]),
                               deps[3], deps[4])
        parent._verify_one_source(specs, key)
    auth = {"source_contract_sha256": CONTRACT_SHA256,
            "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
            "unit_receipt_sha256": UNIT_NOTE_SHA256,
            "unit_binding_sha256": adapter.H_UNIT_BINDING_SHA256,
            "source_schema_sha256": adapter.SOURCE_SCHEMA_SHA256,
            "d2r_receipt_sha256": d2r["pins"],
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
        arrays = {}
        for column in adapter.COLUMNS[key]:
            values = np.asarray([_number(row[column]) for row in tables[key]], dtype=np.float64)
            arrays[column] = np.frombuffer(np.ascontiguousarray(values).tobytes(), dtype=np.float64)
        fields[key] = MappingProxyType(arrays)
    return MappingProxyType(fields)


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object
    source_fields: MappingProxyType

    def __repr__(self):
        return "<D101 private source pass withheld>"

    def __reduce_ex__(self, _protocol):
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
    adapter.validate_report(report)
    require(len(private.seqn) <= 25_000)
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
    require(type(ACQ_PINS) is dict and set(ACQ_PINS) == {
        "acquisition_receipt.json", "completed.json"}
        and all(_hex(v) for v in ACQ_PINS.values())
        and type(ACQUIRED_PINS) is dict and set(ACQUIRED_PINS) == {
            "OGTT_H.xpt", "GLU_H.xpt"}
        and all(_hex(v) for v in ACQUIRED_PINS.values())
        and _hex(ACQ_CODE_SHA256) and _hex(ACQ_TEST_SHA256))
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "source_contract_sha256",
        "effect_contract_sha256", "unit_receipt_sha256", "unit_binding_sha256",
        "source_schema_sha256", "d2r_receipt_sha256", "acquisition_receipt_sha256",
        "source_files", "header_numeric_checks", "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256
            and value["unit_receipt_sha256"] == UNIT_NOTE_SHA256
            and value["unit_binding_sha256"] == adapter.H_UNIT_BINDING_SHA256
            and value["source_schema_sha256"] == adapter.SOURCE_SCHEMA_SHA256
            and value["d2r_receipt_sha256"] == {
                "protocol.json": parent.D2R_PROTOCOL_SHA256,
                "aggregate.json": parent.D2R_AGGREGATE_SHA256}
            and value["acquisition_receipt_sha256"] == ACQ_PINS
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(adapter.ALL_KEYS)
            and value["header_numeric_checks"] == {
                key: True for key in sorted(adapter.ALL_KEYS)}
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and all(value[name] is expected for name, expected in FLAGS.items()))
    for key in adapter.ALL_KEYS:
        item = value["source_files"][key]
        if key in OLD_KEYS:
            require(type(item) is dict and set(item) == {"path", "sha256", "lineage"}
                    and item["lineage"] == "d2r_attempt3")
        else:
            require(type(item) is dict and set(item) == {
                "path", "sha256", "lineage", "source_url"}
                and item["source_url"] == SOURCE_URLS[key]
                and item["lineage"] == ("d101_official_acquisition" if key in ACQUIRED_KEYS
                                        else "d101_local_new_projection"))
        require(type(item["path"]) is str and item["path"] and _hex(item["sha256"]))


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


def _failure(folder: Path, phase: str, error: BaseException, *, audit=False) -> None:
    terminal = folder / ("audit.json" if audit else "completed.json")
    if folder.is_dir() and not terminal.exists() and not (folder / "failure.json").exists():
        trace = _safe_trace(error)
        name = type(error).__name__
        _write(folder / "failure.json", {
            "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
            "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "error_class": name if name in ERROR_CLASSES else "other",
            "code_site": trace[-1] if trace else None, "safe_code_trace": trace, **FLAGS})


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
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256),
                         (UNIT_NOTE, UNIT_NOTE_SHA256), (PUBLIC_NOTE, PUBLIC_NOTE_SHA256)):
        _regular(path)
        require(parent._sha(path) == digest)
    d2r, acquired = _d2r_receipt(), _acquisition_receipt()
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["d2r_receipt_sha256"] == d2r["pins"]
            and protocol["acquisition_receipt_sha256"] == acquired["pins"]
            and protocol["code_sha256"] == _code_hashes())
    specs = _specs(d2r, acquired, live_local=False)
    for key, item in specs.items():
        observed = protocol["source_files"][key]
        expected_keys = ({"path", "sha256", "lineage"} if key in OLD_KEYS else
                         {"path", "sha256", "lineage", "source_url"})
        require(type(observed) is dict and set(observed) == expected_keys
                and observed["path"] == item["path"]
                and observed["lineage"] == item["lineage"]
                and _hex(observed["sha256"])
                and (item["sha256"] is None or observed["sha256"] == item["sha256"])
                and (key in OLD_KEYS or observed["source_url"] == item["source_url"]))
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
    status, ok = "closed_technical_failure", False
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
