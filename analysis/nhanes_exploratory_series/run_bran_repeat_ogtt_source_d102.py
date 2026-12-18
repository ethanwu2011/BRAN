"""Source checks for the D102 NHANES III repeat-OGTT analysis."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import hashlib
import io
import json
import math
from numbers import Real
import os
from pathlib import Path
from types import MappingProxyType
import zipfile

import numpy as np

import acquire_bran_repeat_ogtt_d102_attempt2 as acquisition
import bran_repeat_ogtt_source_d102_v2 as adapter
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_REPEAT_OGTT_SOURCE_D102_ATTEMPT1"
AUDIT = ROOT / "BRAN_REPEAT_OGTT_SOURCE_D102_ATTEMPT1_AUDIT"
SOURCE_EXECUTION_ADMITTED = True
ACQ_PINS = {
    "acquisition_receipt.json": "45fea365e63439b098754109cb8119519123f5ff94c194e7f1d76fe4707f6aeb",
    "completed.json": "416e437c28d5ce4c06fbfaaa6dc93d18005ce4bb301295988818b31cf85ecf7f",
}
DAT_PINS = {
    "lab.dat": "b87ae166c02e4907b08b7a52a1c01122b4173ec2970b891b624f43cedc038e48",
    "exam.dat": "b2eba81d3c4f921a4fafe6847818e27813eab4a3494bcc26f90a6fe3fcc71fec",
    "adult.dat": "32a93a474cbd3bd0dd2ddc82153c47cf0b9f81eda025e255dd251bb5620a3adf",
    "labse.dat": "29f9fc2c63d3191fae86dea8429092cf202a9cf60ba7046b9513440f8841c2fe",
}
ACQ_CODE_SHA256 = "07ba6dab8f89392f0211cff1dc0cb90a50126ef91735bf1c52642af7ef3274dc"
ACQ_TEST_SHA256 = "3275e148be84233597830c818b67ed190b569d91c33ebdddb6a22a029cd8ff87"
CONTRACT = acquisition.CONTRACT
EFFECT_CONTRACT = acquisition.EFFECT_CONTRACT
ADDENDUM = acquisition.ADDENDUM
CONTRACT_SHA256 = acquisition.CONTRACT_SHA256
EFFECT_CONTRACT_SHA256 = acquisition.EFFECT_CONTRACT_SHA256
ADDENDUM_SHA256 = acquisition.ADDENDUM_SHA256
LAYOUT_PINS = dict(acquisition.LAYOUT_PINS)
SCHEMA = "bran-repeat-ogtt-source-d102-run-v1"
ERROR = "bran_repeat_ogtt_source_d102_failed"
FLAGS = {"patient_content_emitted": False, "model_or_checkpoint_loaded": False,
         "effect_or_profile_fitted": False, "old_study_rerun_or_audited": False,
         "public_rows_or_identifiers_emitted": False}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication",
          "private_cache", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})
CODE = tuple(sorted({
    "run_bran_repeat_ogtt_source_d102.py", "test_run_bran_repeat_ogtt_source_d102.py",
    "bran_repeat_ogtt_source_d102.py", "test_bran_repeat_ogtt_source_d102.py",
    "bran_repeat_ogtt_source_d102_v2.py", "test_bran_repeat_ogtt_source_d102_v2.py",
    "acquire_bran_repeat_ogtt_d102.py", "test_acquire_bran_repeat_ogtt_d102.py",
    "acquire_bran_repeat_ogtt_d102_attempt2.py",
    "test_acquire_bran_repeat_ogtt_d102_attempt2.py",
    "bran_nhanes_joint_labs_v1.py", "run_bran_fatigue_grip_source_d79.py",
    "run_bran_multisource_retinal_features_v2.py",
    "bran_clinical_semantics_v1.py", "bran_clinical_chemistry_semantics_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D102_REPEAT_OGTT_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D102_REPEAT_OGTT_EFFECT_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D102_RECORD_FRAMING_TECHNICAL_ADDENDUM_2026-10-08.txt",
    *{str(path.relative_to(ROOT)) for path in
      (acquisition.LAYOUT_DIR / name for name in LAYOUT_PINS)},
}))
PRIVATE_ARRAY_FIELDS = tuple(
    item.name for item in fields(adapter.PrivateRepeatOgttSourceD102)
    if item.type == "np.ndarray"
)


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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
        result[name] = _sha(path)
    return result


def _acquisition_receipt() -> dict:
    require(type(ACQ_PINS) is dict and set(ACQ_PINS) == {
        "acquisition_receipt.json", "completed.json"}
        and all(_hex(value) for value in ACQ_PINS.values())
        and type(DAT_PINS) is dict and set(DAT_PINS) == {
            item[0] for item in acquisition.SOURCES}
        and all(_hex(value) for value in DAT_PINS.values())
        and _hex(ACQ_CODE_SHA256) and _hex(ACQ_TEST_SHA256))
    directory = acquisition.OUT
    require(directory.is_dir() and not directory.is_symlink()
            and directory.stat().st_mode & 0o777 == 0o700)
    require({path.name for path in directory.iterdir()} == {
        *(name for name, _url, _width in acquisition.SOURCES),
        "acquisition_receipt.json", "completed.json"})
    for name, digest in ACQ_PINS.items():
        path = directory / name
        _regular(path)
        require(path.stat().st_mode & 0o777 == 0o600 and _sha(path) == digest)
    for path, digest in ((ROOT / "acquire_bran_repeat_ogtt_d102_attempt2.py", ACQ_CODE_SHA256),
                         (ROOT / "test_acquire_bran_repeat_ogtt_d102_attempt2.py", ACQ_TEST_SHA256)):
        _regular(path)
        require(_sha(path) == digest)
    receipt = _read(directory / "acquisition_receipt.json")
    completed = _read(directory / "completed.json")
    require(set(receipt) == {"schema", "files", "status", "format_boundary",
                             "source_contract_sha256", "effect_contract_sha256",
                             "framing_addendum_sha256",
                             "layout_sha256", "acquisition_code_sha256",
                             "acquisition_test_sha256", "lock_runner_sha256",
                             "lock_core_sha256", "attempt1_acquisition_code_sha256",
                             "attempt1_acquisition_test_sha256", *acquisition.FLAGS}
            and receipt["schema"] == acquisition.SCHEMA + "-receipt"
            and receipt["status"] == "acquired_pending_source_qualification"
            and receipt["format_boundary"] == "ascii_bounded_physical_width_no_numeric_parse"
            and receipt["source_contract_sha256"] == CONTRACT_SHA256
            and receipt["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256
            and receipt["framing_addendum_sha256"] == ADDENDUM_SHA256
            and receipt["layout_sha256"] == LAYOUT_PINS
            and receipt["attempt1_acquisition_code_sha256"] == acquisition.BASE_CODE_SHA256
            and receipt["attempt1_acquisition_test_sha256"] == acquisition.BASE_TEST_SHA256
            and receipt["acquisition_code_sha256"] == ACQ_CODE_SHA256
            and receipt["acquisition_test_sha256"] == ACQ_TEST_SHA256
            and receipt["lock_runner_sha256"] == acquisition.LOCK_RUNNER_SHA256
            and receipt["lock_core_sha256"] == acquisition.LOCK_CORE_SHA256
            and all(receipt[key] is value for key, value in acquisition.FLAGS.items())
            and type(receipt["files"]) is dict
            and set(receipt["files"]) == set(DAT_PINS))
    for path, key in (
        (ROOT / "acquire_bran_repeat_ogtt_d102.py", "attempt1_acquisition_code_sha256"),
        (ROOT / "test_acquire_bran_repeat_ogtt_d102.py", "attempt1_acquisition_test_sha256"),
        (acquisition.base.LOCK_RUNNER, "lock_runner_sha256"),
        (acquisition.base.LOCK_CORE, "lock_core_sha256"),
    ):
        _regular(path)
        require(_sha(path) == receipt[key])
    specs = {}
    for name, url, width in acquisition.SOURCES:
        item = receipt["files"][name]
        require(type(item) is dict and set(item) == {
            "url", "final_url", "bytes", "sha256", "content_width_min",
            "content_width_max", "ascii_width_range_validated"}
            and item["url"] == url and item["final_url"] == url
            and type(item["bytes"]) is int
            and acquisition.MIN_WIDTH[name] <= item["bytes"] <= acquisition.MAX_BYTES_PER_FILE
            and item["sha256"] == DAT_PINS[name]
            and item["content_width_min"] == acquisition.MIN_WIDTH[name]
            and item["content_width_max"] == width
            and item["ascii_width_range_validated"] is True)
        specs[name[:-4]] = {"path": str(directory / name), "sha256": DAT_PINS[name],
                            "bytes": item["bytes"], "url": url,
                            "layout_sha256": LAYOUT_PINS[name[:-4] + ".sas"]}
    require(completed == {"schema": acquisition.SCHEMA + "-completed",
                          "status": "acquired_pending_source_qualification",
                          "receipt_sha256": ACQ_PINS["acquisition_receipt.json"],
                          "file_count": 4, **acquisition.FLAGS})
    return {"pins": dict(ACQ_PINS), "specs": specs}


def _verify_source(specs: dict, kind: str) -> None:
    require(kind in adapter.TABLES)
    item = specs[kind]
    path = Path(item["path"])
    _regular(path)
    require(path.stat().st_mode & 0o777 == 0o600
            and path.stat().st_size == item["bytes"] and _sha(path) == item["sha256"])


def _authenticate(*, expected: dict | None = None) -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256),
                         (ADDENDUM, ADDENDUM_SHA256)):
        _regular(path)
        require(_sha(path) == digest)
    for name, digest in LAYOUT_PINS.items():
        path = acquisition.LAYOUT_DIR / name
        _regular(path)
        require(_sha(path) == digest)
    require(dict(adapter.LAYOUT_SHA256) == {
        key[:-4]: digest for key, digest in LAYOUT_PINS.items()}
        and dict(adapter.RECORD_MIN_WIDTH) == {
            name[:-4]: acquisition.MIN_WIDTH[name] for name, _url, _width in acquisition.SOURCES}
        and dict(adapter.RECORD_MAX_WIDTH) == {
            name[:-4]: width for name, _url, width in acquisition.SOURCES}
        and adapter.MAX_FILE_BYTES == acquisition.MAX_BYTES_PER_FILE
        and adapter.TABLES == tuple(name[:-4] for name, _url, _width in acquisition.SOURCES))
    acquired = _acquisition_receipt()
    for kind in adapter.TABLES:
        _verify_source(acquired["specs"], kind)
    auth = {"source_contract_sha256": CONTRACT_SHA256,
            "effect_contract_sha256": EFFECT_CONTRACT_SHA256,
            "framing_addendum_sha256": ADDENDUM_SHA256,
            "source_schema_sha256": adapter.SOURCE_SCHEMA_SHA256,
            "parent_source_schema_sha256": adapter._v1.SOURCE_SCHEMA_SHA256,
            "unit_binding_sha256": adapter.UNIT_BINDING_SHA256,
            "layout_sha256": dict(LAYOUT_PINS),
            "acquisition_receipt_sha256": acquired["pins"],
            "source_files": acquired["specs"],
            "code_sha256": _code_hashes()}
    if expected is not None:
        require(auth == expected)
    return auth


def _number(value: object) -> float:
    if value is None:
        return math.nan
    require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)))
    number = float(value)
    require(math.isfinite(number))
    return number


def _source_arrays(tables: dict) -> MappingProxyType:
    result = {}
    for kind in adapter.TABLES:
        cols = {}
        for name in adapter.TABLE_COLUMNS[kind]:
            values = np.asarray([_number(row[name]) for row in tables[kind]], np.float64)
            cols[name] = np.frombuffer(values.tobytes(order="C"), dtype=np.float64)
        result[kind] = MappingProxyType(cols)
    return MappingProxyType(result)


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: adapter.PrivateRepeatOgttSourceD102
    source_arrays: MappingProxyType

    def __repr__(self):
        return "<D102 private source pass withheld>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict) -> PrivatePass:
    specs = auth["source_files"]
    tables = {}
    for kind in adapter.TABLES:
        _verify_source(specs, kind)
        tables[kind] = adapter.read_fixed_width(specs[kind]["path"], kind)
        _verify_source(specs, kind)
    report, private = adapter.project_sources(tables)
    adapter.validate_report(report)
    return PrivatePass(report, private, _source_arrays(tables))


def _private_equal(first: PrivatePass, second: PrivatePass) -> bool:
    require(type(first) is type(second) is PrivatePass)
    if first.report != second.report or not adapter.private_equal(first.projection, second.projection):
        return False
    if set(first.source_arrays) != set(second.source_arrays) or set(first.source_arrays) != set(adapter.TABLES):
        return False
    for kind in adapter.TABLES:
        left, right = first.source_arrays[kind], second.source_arrays[kind]
        if set(left) != set(right) or set(left) != set(adapter.TABLE_COLUMNS[kind]):
            return False
        for name in adapter.TABLE_COLUMNS[kind]:
            a, b = left[name], right[name]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                return False
    return True


def _cache_arrays(value: PrivatePass) -> dict[str, np.ndarray]:
    require(type(value) is PrivatePass)
    private = value.projection
    arrays = {}
    for name in PRIVATE_ARRAY_FIELDS:
        array = getattr(private, name)
        require(type(array) is np.ndarray and array.dtype.kind != "O")
        arrays["private_" + name] = array
    keys = private.person_keys
    require(type(keys) is tuple and all(type(key) is str and key.isdecimal() for key in keys))
    arrays["private_person_keys"] = np.asarray(keys, dtype=f"<U{max((len(key) for key in keys), default=1)}")
    for kind in adapter.TABLES:
        for name in adapter.TABLE_COLUMNS[kind]:
            arrays[f"source_{kind}_{name}"] = value.source_arrays[kind][name]
    require(set(arrays) == _cache_keys())
    return arrays


def _cache_keys() -> set[str]:
    return ({"private_person_keys"}
            | {"private_" + name for name in PRIVATE_ARRAY_FIELDS}
            | {f"source_{kind}_{name}" for kind in adapter.TABLES
               for name in adapter.TABLE_COLUMNS[kind]})


def _write_cache(value: PrivatePass, auth: dict) -> dict:
    arrays = _cache_arrays(value)
    path = OUT / "private_cache.npz"
    require(not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        np.savez(stream, **{key: arrays[key] for key in sorted(arrays)})
        stream.flush()
        os.fsync(stream.fileno())
    manifest = {"schema": SCHEMA + "-private-cache-manifest",
                "binding": auth,
                "source_report": value.report,
                "cache_sha256": _sha(path),
                "arrays": {key: {"dtype": arrays[key].dtype.str,
                                 "shape": list(arrays[key].shape),
                                 "sha256": hashlib.sha256(arrays[key].tobytes(order="C")).hexdigest()}
                           for key in sorted(arrays)}}
    _write(OUT / "private_cache_manifest.json", manifest)
    return {"cache_sha256": manifest["cache_sha256"],
            "cache_manifest_sha256": _sha(OUT / "private_cache_manifest.json")}


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only", **auth, **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(ACQ_PINS) is dict and set(ACQ_PINS) == {
        "acquisition_receipt.json", "completed.json"}
        and all(_hex(v) for v in ACQ_PINS.values())
        and type(DAT_PINS) is dict and set(DAT_PINS) == {
            item[0] for item in acquisition.SOURCES}
        and all(_hex(v) for v in DAT_PINS.values())
        and _hex(ACQ_CODE_SHA256) and _hex(ACQ_TEST_SHA256))
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "source_contract_sha256",
        "effect_contract_sha256", "framing_addendum_sha256",
        "source_schema_sha256", "parent_source_schema_sha256", "unit_binding_sha256",
        "layout_sha256", "acquisition_receipt_sha256", "source_files", "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["effect_contract_sha256"] == EFFECT_CONTRACT_SHA256
            and value["framing_addendum_sha256"] == ADDENDUM_SHA256
            and value["source_schema_sha256"] == adapter.SOURCE_SCHEMA_SHA256
            and value["parent_source_schema_sha256"] == adapter._v1.SOURCE_SCHEMA_SHA256
            and value["unit_binding_sha256"] == adapter.UNIT_BINDING_SHA256
            and value["layout_sha256"] == LAYOUT_PINS
            and value["acquisition_receipt_sha256"] == ACQ_PINS
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(adapter.TABLES)
            and type(value["code_sha256"]) is dict
            and set(value["code_sha256"]) == set(CODE)
            and all(_hex(v) for v in value["code_sha256"].values())
            and all(value[name] is expected for name, expected in FLAGS.items()))
    for name, url, width in acquisition.SOURCES:
        item = value["source_files"][name[:-4]]
        require(type(item) is dict and set(item) == {
            "path", "sha256", "bytes", "url", "layout_sha256"}
            and item["path"] == str(acquisition.OUT / name)
            and item["sha256"] == DAT_PINS[name]
            and type(item["bytes"]) is int
            and acquisition.MIN_WIDTH[name] <= item["bytes"] <= acquisition.MAX_BYTES_PER_FILE
            and item["url"] == url
            and item["layout_sha256"] == LAYOUT_PINS[name[:-4] + ".sas"])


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
            "code_site": trace[-1] if trace else None,
            "safe_code_trace": trace, **FLAGS})


def run_after_main_review() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        auth = _authenticate()
        protocol = _protocol(auth)
        _validate_protocol(protocol)
        _write(OUT / "protocol.json", protocol)
        psha = _sha(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_sha(OUT / "protocol.json") == psha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_sha(OUT / "protocol.json") == psha)
        phase = "private_cache"
        _progress(phase)
        cache = _write_cache(first, auth)
        aggregate = {"schema": SCHEMA + "-aggregate",
                     "status": "source_qualification_completed",
                     "protocol_sha256": psha,
                     "combined_source_support": first.report["combined_support"],
                     "exact_private_replay_equal": True, **cache, **FLAGS}
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": psha,
            "aggregate_sha256": _sha(OUT / "aggregate.json"),
            "progress_sha256": _sha(OUT / "progress.json"), **FLAGS})
        return {"status": "completed_pending_receipt_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _saved_audit_expected() -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json",
                "private_cache.npz", "private_cache_manifest.json"})
    for path, digest in ((CONTRACT, CONTRACT_SHA256),
                         (EFFECT_CONTRACT, EFFECT_CONTRACT_SHA256),
                         (ADDENDUM, ADDENDUM_SHA256)):
        _regular(path)
        require(_sha(path) == digest)
    for name, digest in LAYOUT_PINS.items():
        path = acquisition.LAYOUT_DIR / name
        _regular(path)
        require(_sha(path) == digest)
    acquired = _acquisition_receipt()
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["acquisition_receipt_sha256"] == acquired["pins"]
            and protocol["source_files"] == acquired["specs"]
            and protocol["code_sha256"] == _code_hashes())
    psha = _sha(OUT / "protocol.json")
    manifest_path = OUT / "private_cache_manifest.json"
    cache_path = OUT / "private_cache.npz"
    _regular(manifest_path)
    _regular(cache_path)
    require(manifest_path.stat().st_mode & 0o777 == 0o600
            and cache_path.stat().st_mode & 0o777 == 0o600)
    manifest = _read(manifest_path)
    require(set(manifest) == {"schema", "binding", "source_report", "cache_sha256", "arrays"}
            and manifest["schema"] == SCHEMA + "-private-cache-manifest"
            and manifest["binding"] == {key: protocol[key] for key in (
                "source_contract_sha256", "effect_contract_sha256", "framing_addendum_sha256",
                "source_schema_sha256", "parent_source_schema_sha256",
                "unit_binding_sha256", "layout_sha256", "acquisition_receipt_sha256",
                "source_files", "code_sha256")}
            and type(manifest["arrays"]) is dict
            and set(manifest["arrays"]) == _cache_keys()
            and manifest["cache_sha256"] == _sha(cache_path))
    adapter.validate_report(manifest["source_report"])
    for item in manifest["arrays"].values():
        require(type(item) is dict and set(item) == {"dtype", "shape", "sha256"}
                and type(item["dtype"]) is str and item["dtype"]
                and type(item["shape"]) is list
                and all(type(v) is int and v >= 0 for v in item["shape"])
                and _hex(item["sha256"]))
    with zipfile.ZipFile(cache_path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == {
            key + ".npy" for key in _cache_keys()}
            and all(not info.is_dir() and info.file_size <= 512 * 1024 * 1024
                    for info in archive.infolist())
            and sum(info.file_size for info in archive.infolist()) <= 2 * 1024 * 1024 * 1024)
    with np.load(cache_path, allow_pickle=False) as arrays:
        require(set(arrays.files) == _cache_keys())
        for key in sorted(_cache_keys()):
            value = arrays[key]
            item = manifest["arrays"][key]
            require(value.dtype.kind != "O"
                    and value.dtype.str == item["dtype"]
                    and list(value.shape) == item["shape"]
                    and hashlib.sha256(value.tobytes(order="C")).hexdigest()
                    == item["sha256"])
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256",
                               "combined_source_support", "exact_private_replay_equal",
                               "cache_sha256", "cache_manifest_sha256", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == psha
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["combined_source_support"] is manifest["source_report"]["combined_support"]
            and aggregate["exact_private_replay_equal"] is True
            and aggregate["cache_sha256"] == manifest["cache_sha256"]
            and aggregate["cache_manifest_sha256"] == _sha(manifest_path)
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    require(_read(OUT / "progress.json") == {
        "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    require(_read(OUT / "completed.json") == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
        "protocol_sha256": psha,
        "aggregate_sha256": _sha(OUT / "aggregate.json"),
        "progress_sha256": _sha(OUT / "progress.json"), **FLAGS})
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": psha,
            "aggregate_sha256": _sha(OUT / "aggregate.json"),
            "completed_sha256": _sha(OUT / "completed.json"),
            "cache_sha256": manifest["cache_sha256"],
            "cache_manifest_sha256": _sha(manifest_path),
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
