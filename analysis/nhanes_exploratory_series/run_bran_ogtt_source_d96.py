"""D96 source check for the OGTT in NHANES 2009 to 2012 (cycles F and G).

Checks by hash the downloaded OGTT and GLU files, the local GHB and BMX files and the
DEMO, CBC, BIOPRO and SMQ files used by D2R, then projects the tables twice with
bran_ogtt_source_d96 and requires both passes to match. It saves support flags only,
writes no private cache and loads no model.

    python run_bran_ogtt_source_d96.py --run-after-main-review
    python run_bran_ogtt_source_d96.py --audit-receipts
"""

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

import bran_ogtt_source_d96 as adapter
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1"
AUDIT = ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D96_OGTT_SOURCE_CONTRACT.txt"
CONTRACT_SHA256 = "ca3241acae18340e90cdaa7a289255e236b66c9eabbaea65c2acd57bd64b7e39"
EFFECT_CONTRACT_SHA256 = "2121126e48a6a04f1b74e33998c2ef1161060356038f6455785e218a481f090f"
SOURCE_EXECUTION_ADMITTED = True
D2R_DIR = ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis"
D2R_OUT = D2R_DIR / "EXECUTE_ATTEMPT3"
ACQ_DIR = ROOT / "private_artifacts/nhanes_ogtt_d96_source_attempt1"
ACQ_CODE = ROOT / "acquire_bran_ogtt_d96.py"
ACQ_SCHEMA = "bran-ogtt-d96-public-source-acquisition-v1"
ACQ_PINS = {
    "acquisition_receipt.json": "03a3de6b152663be525299198bd0e280d9fef57db465c9f64fe076ecca8781e3",
    "completed.json": "dc5aeff1d37602d5c06c9da02765969df86af1bedd272d875deb4120404c7547",
}
ACQUIRED_PINS = {
    "OGTT_F.xpt": "56af15639c8f9dce2ef8c7d86faddfad8015ada2eb74710fbd38a25883ce453f",
    "GLU_F.xpt": "5d9ceb7c8311f0d1eea90f93aecc30615a462cf95c4c52046336a350fcd4f5c1",
    "OGTT_G.xpt": "7c776285171c8a3ea77fdde69e996aafbc976ee098276d9c6aec27374bb2f62c",
    "GLU_G.xpt": "e9c3816dbdfc21cd53a23d63c3610d2550662ee41a21df0a5b72c4a16cd1a8fd",
}
ACQ_CODE_SHA256 = "464242298bf538e53d77dfc8e8bc83cdc2aace8930e13d254d75c87d0ea4f5cb"
SCHEMA = "bran-ogtt-source-d96-run-v1"
ERROR = "bran_ogtt_source_d96_failed"
FLAGS = {"patient_content_emitted": False, "private_cache_written": False,
         "model_or_checkpoint_loaded": False, "effect_or_profile_fitted": False,
         "old_study_rerun_or_audited": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})
CYCLES = {"F": ("2009-2010", 2009), "G": ("2011-2012", 2011)}
OLD_KINDS = ("demo", "cbc", "biopro", "smq")
NEW_KINDS = ("ogtt", "glu", "ghb", "bmx")
ACQUIRED_KINDS = frozenset({"ogtt", "glu"})
SOURCE_URLS = {
    f"{kind}_{letter.lower()}":
    f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{kind.upper()}_{letter}.xpt"
    for letter, (_folder, year) in CYCLES.items() for kind in NEW_KINDS
}
CODE = tuple(sorted({
    "run_bran_ogtt_source_d96.py", "test_run_bran_ogtt_source_d96.py",
    "bran_ogtt_source_d96.py", "test_bran_ogtt_source_d96.py",
    "acquire_bran_ogtt_d96.py", "test_acquire_bran_ogtt_d96.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py", "bran_nhanes_joint_labs_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D96_OGTT_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D96_OGTT_EFFECT_CONTRACT.txt",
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
        result[name] = parent._sha(path)
    return result


def _saved_code_path(name: str) -> Path:
    require(type(name) is str and len(name) > 0 and "\\" not in name
            and not name.startswith("/") and "//" not in name)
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
    protocol_path, aggregate_path = D2R_OUT / "protocol.json", D2R_OUT / "aggregate.json"
    pins = {"protocol.json": parent.D2R_PROTOCOL_SHA256,
            "aggregate.json": parent.D2R_AGGREGATE_SHA256}
    for path, digest in ((protocol_path, pins["protocol.json"]),
                         (aggregate_path, pins["aggregate.json"])):
        _regular(path)
        require(parent._sha(path) == digest)
    protocol, aggregate = _read(protocol_path), _read(aggregate_path)
    require(protocol["schema"] == "bran-d2r-retina-taught-axis-v1-protocol"
            and protocol["status"] == "frozen_before_any_computation"
            and protocol["mode"] == "execute"
            and aggregate["schema"] == "bran-d2r-retina-taught-axis-v1-aggregate"
            and aggregate["status"] == "completed"
            and aggregate["mode"] == "execute"
            and aggregate["protocol_sha256"] == pins["protocol.json"])
    code = protocol["code_sha256"]
    require(type(code) is dict and len(code) > 0)
    for name, digest in code.items():
        require(_hex(digest))
        path = _saved_code_path(name)
        _regular(path)
        require(parent._sha(path) == digest)
    old = protocol["authentication_receipt"]["source_files"]
    require(type(old) is dict)
    specs = {}
    for letter, (folder, _year) in CYCLES.items():
        for kind in OLD_KINDS:
            key = f"{kind}_{letter.lower()}"
            item = old[key]
            expected_path = f"$BRAN_DATA_HOME/nhanes-uv/raw/{folder}/{kind.upper()}_{letter}.xpt"
            require(type(item) is dict and set(item) == {"path", "sha256"}
                    and item["path"] == expected_path and _hex(item["sha256"]))
            specs[key] = {"path": item["path"], "sha256": item["sha256"],
                          "lineage": "d2r_attempt3"}
    return {"pins": pins, "source_specs": specs}


def _acquisition_receipt() -> dict:
    require(type(ACQ_PINS) is dict and set(ACQ_PINS) == {
        "acquisition_receipt.json", "completed.json"}
        and all(_hex(value) for value in ACQ_PINS.values())
        and type(ACQUIRED_PINS) is dict and set(ACQUIRED_PINS) == {
            "OGTT_F.xpt", "GLU_F.xpt", "OGTT_G.xpt", "GLU_G.xpt"}
        and all(_hex(value) for value in ACQUIRED_PINS.values())
        and _hex(ACQ_CODE_SHA256))
    require(ACQ_DIR.is_dir() and not ACQ_DIR.is_symlink()
            and {path.name for path in ACQ_DIR.iterdir()} == {
                *ACQUIRED_PINS, "acquisition_receipt.json", "completed.json"})
    for name, digest in ACQ_PINS.items():
        path = ACQ_DIR / name
        _regular(path)
        require(parent._sha(path) == digest)
    receipt, completed = _read(ACQ_DIR / "acquisition_receipt.json"), _read(ACQ_DIR / "completed.json")
    _regular(ACQ_CODE)
    require(parent._sha(ACQ_CODE) == ACQ_CODE_SHA256
            and set(receipt) == {"schema", "files", "source_contract_sha256",
                                 "acquisition_code_sha256", "patient_content_emitted",
                                 "xport_rows_parsed", "clinical_analysis_performed"}
            and receipt["schema"] == ACQ_SCHEMA + "-receipt"
            and receipt["source_contract_sha256"] == CONTRACT_SHA256
            and receipt["acquisition_code_sha256"] == ACQ_CODE_SHA256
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
                          "file_count": 4, "patient_content_emitted": False,
                          "xport_rows_parsed": False, "clinical_analysis_performed": False})
    return {"pins": dict(ACQ_PINS), "files": receipt["files"]}


def _specs(d2r: dict, acquired: dict, *, live_new: bool) -> dict:
    specs = dict(d2r["source_specs"])
    for letter, (folder, _year) in CYCLES.items():
        for kind in NEW_KINDS:
            key = f"{kind}_{letter.lower()}"
            name = f"{kind.upper()}_{letter}.xpt"
            if kind in ACQUIRED_KINDS:
                path = ACQ_DIR / name
                digest = acquired["files"][name]["sha256"]
                lineage = "d96_official_acquisition"
            else:
                path = Path(f"$BRAN_DATA_HOME/nhanes-uv/raw/{folder}/{name}")
                if live_new:
                    _regular(path)
                digest = parent._sha(path) if live_new else None
                lineage = "d96_local_new_projection"
            specs[key] = {"path": str(path), "sha256": digest, "lineage": lineage,
                          "source_url": SOURCE_URLS[key]}
    require(set(specs) == set(adapter.ALL_KEYS))
    return specs


def _header(path: Path, columns: tuple[str, ...], reader_cls, header_types) -> None:
    with reader_cls(path) as reader:
        types = header_types(reader)
    require(all(types.get(name) == "numeric" for name in columns))


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True and CONTRACT.is_file()
            and not CONTRACT.is_symlink() and parent._sha(CONTRACT) == CONTRACT_SHA256)
    effect_contract = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D96_OGTT_EFFECT_CONTRACT.txt"
    _regular(effect_contract)
    require(parent._sha(effect_contract) == EFFECT_CONTRACT_SHA256)
    d2r, acquired = _d2r_receipt(), _acquisition_receipt()
    deps = parent._dependencies(ROOT)
    original = deps[0]
    for letter in CYCLES:
        key = "demo_" + letter.lower()
        require(tuple(adapter.COLUMNS[key]) == tuple(original.DEMO_COLUMNS) + ("RIDEXPRG",))
        for kind, columns in (("cbc", original.CBC_COLUMNS),
                              ("biopro", original.BIOPRO_COLUMNS),
                              ("smq", original.SMQ_COLUMNS)):
            require(tuple(adapter.COLUMNS[f"{kind}_{letter.lower()}"]) == tuple(columns))
    specs = _specs(d2r, acquired, live_new=True)
    for key in adapter.ALL_KEYS:
        item = specs[key]
        require(type(item) is dict and set(item) == (
            {"path", "sha256", "lineage"} if key in adapter.OLD_KEYS else
            {"path", "sha256", "lineage", "source_url"})
            and _hex(item["sha256"]))
        parent._verify_one_source(specs, key)
        _header(Path(item["path"]), tuple(adapter.COLUMNS[key]), deps[3], deps[4])
        parent._verify_one_source(specs, key)
    auth = {"source_contract_sha256": CONTRACT_SHA256,
            "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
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
        rows = tables[key]
        arrays = {}
        for column in adapter.COLUMNS[key]:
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
        return "<D96 private source pass withheld>"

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
    require(type(ACQ_PINS) is dict and set(ACQ_PINS) == {
        "acquisition_receipt.json", "completed.json"}
        and all(_hex(digest) for digest in ACQ_PINS.values())
        and type(ACQUIRED_PINS) is dict and set(ACQUIRED_PINS) == {
            "OGTT_F.xpt", "GLU_F.xpt", "OGTT_G.xpt", "GLU_G.xpt"}
        and all(_hex(digest) for digest in ACQUIRED_PINS.values())
        and _hex(ACQ_CODE_SHA256))
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "source_contract_sha256",
        "effect_contract_sha256", "d2r_receipt_sha256",
        "acquisition_receipt_sha256", "source_files", "header_numeric_checks",
        "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256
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
        if key in adapter.OLD_KEYS:
            require(type(item) is dict and set(item) == {"path", "sha256", "lineage"}
                    and item["lineage"] == "d2r_attempt3")
        else:
            require(type(item) is dict and set(item) == {
                "path", "sha256", "lineage", "source_url"}
                and item["source_url"] == SOURCE_URLS[key]
                and item["lineage"] == ("d96_official_acquisition"
                                        if key.rsplit("_", 1)[0] in ACQUIRED_KINDS
                                        else "d96_local_new_projection"))
        require(type(item["path"]) is str and len(item["path"]) > 0
                and _hex(item["sha256"]))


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
    effect_contract = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D96_OGTT_EFFECT_CONTRACT.txt"
    _regular(effect_contract)
    require(parent._sha(effect_contract) == EFFECT_CONTRACT_SHA256)
    d2r, acquired = _d2r_receipt(), _acquisition_receipt()
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["d2r_receipt_sha256"] == d2r["pins"]
            and protocol["acquisition_receipt_sha256"] == acquired["pins"]
            and protocol["code_sha256"] == _code_hashes())
    expected_specs = _specs(d2r, acquired, live_new=False)
    for key, item in expected_specs.items():
        observed = protocol["source_files"][key]
        expected_keys = ({"path", "sha256", "lineage"} if key in adapter.OLD_KEYS else
                         {"path", "sha256", "lineage", "source_url"})
        require(type(observed) is dict and set(observed) == expected_keys
                and observed["path"] == item["path"]
                and observed["lineage"] == item["lineage"]
                and _hex(observed["sha256"])
                and (item["sha256"] is None or observed["sha256"] == item["sha256"])
                and (key in adapter.OLD_KEYS or observed["source_url"] == item["source_url"]))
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
