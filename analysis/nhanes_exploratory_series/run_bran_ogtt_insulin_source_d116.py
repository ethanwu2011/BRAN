"""Source checks for the D116 OGTT and insulin analysis in NHANES G and H."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from types import MappingProxyType

import numpy as np

import acquire_bran_ogtt_insulin_d116 as acquisition
import bran_ogtt_insulin_source_d116 as adapter
import run_bran_fatigue_grip_source_d79 as parent


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_OGTT_INSULIN_SOURCE_D116_ATTEMPT1"
AUDIT = ROOT / "BRAN_OGTT_INSULIN_SOURCE_D116_ATTEMPT1_AUDIT"
CACHE = OUT / "private_cache.npz"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_INSULIN_OGTT_CONTRACT.txt"
READINESS = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_OGTT_INSULIN_CODE_READINESS_2026-10-20.txt"
REVIEW = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_SCIENTIFIC_REVIEW.txt"
CONTRACT_SHA256 = "a1d9d706568f862633dfcb391f7d11b80d10b42538adbc7842c4df969a78850d"
SOURCE_EXECUTION_ADMITTED = True
SCHEMA = "bran-ogtt-insulin-source-d116-run-v1"
ERROR = "bran_ogtt_insulin_source_d116_failed"
FLAGS = {
    "patient_content_emitted": False,
    "private_cache_written": False,
    "model_or_checkpoint_loaded": False,
    "clinical_analysis_performed": False,
    "prior_study_rerun_or_audited": False,
}
FINAL_FLAGS = {**FLAGS, "private_cache_written": True}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "post_authentication", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})

G_SOURCE_PINS = {
    "protocol.json": "0ada1966e06301736ba4e5665a00c342a10cd4de37d2c20bf581fd2628a17527",
    "aggregate.json": "20ee31027c6e3238e106eb6b1a55f64403b056dbc3f1e926f61396c4c336800b",
    "completed.json": "f5315b829fb920ffe0c58e406ab4c207c6da23f580ae595c51d65db5faf0f34b",
    "audit.json": "e263c2bfe6ff43ea16e8d8e883f04adb046929caaaab551bd7121364879c21c3",
}
H_SOURCE_PINS = {
    "protocol.json": "a7b3d4cbe4ed1e117376f0e694295fbefa78ba7260e3da20502851bfc9e2a54b",
    "aggregate.json": "91e80047b6b9bf4511f6b9685f93503f8df6763e7df5298d5fe25157bf8a32c5",
    "completed.json": "39e8ca6fbf1046d984fae9e4e7c5d70672cad52cb612559e67e6741d8174f3b2",
    "audit.json": "c69da4ca7730e37bd8e628f7ec08331bc54f507c21eed3d359d1eff1749827af",
}
SOURCE_RUNS = {
    "G": (ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1",
          ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1_AUDIT", G_SOURCE_PINS,
          "bran-ogtt-source-d96-run-v1"),
    "H": (ROOT / "BRAN_OGTT_H_SOURCE_D101_ATTEMPT1",
          ROOT / "BRAN_OGTT_H_SOURCE_D101_ATTEMPT1_AUDIT", H_SOURCE_PINS,
          "bran-ogtt-h-source-d101-run-v1"),
}
G_PARENT_RUNNER = ROOT / "run_bran_ogtt_d96.py"
H_PARENT_RUNNER = ROOT / "run_bran_ogtt_h_d101.py"
NEW_SOURCE_URLS = {
    "ins_h": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/INS_H.xpt",
    "fastqx_g": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/FASTQX_G.xpt",
    "fastqx_h": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/FASTQX_H.xpt",
}
INHERITED_KEYS = {
    "G": ("demo_g", "cbc_g", "biopro_g", "smq_g", "ogtt_g", "glu_g", "ghb_g", "bmx_g"),
    "H": ("demo_h", "cbc_h", "biopro_h", "smq_h", "ogtt_h", "glu_h", "ghb_h", "bmx_h"),
}
CODE = tuple(sorted({
    "run_bran_ogtt_insulin_source_d116.py",
    "test_run_bran_ogtt_insulin_source_d116.py",
    "bran_ogtt_insulin_source_d116.py",
    "test_bran_ogtt_insulin_source_d116.py",
    "acquire_bran_ogtt_insulin_d116.py",
    "test_acquire_bran_ogtt_insulin_d116.py",
    "run_bran_ogtt_d96.py", "run_bran_ogtt_h_d101.py",
    "run_bran_ogtt_source_d96.py", "run_bran_ogtt_h_source_d101.py",
    "bran_ogtt_source_d96.py", "test_bran_ogtt_source_d96.py",
    "test_run_bran_ogtt_source_d96.py", "acquire_bran_ogtt_d96.py",
    "test_acquire_bran_ogtt_d96.py",
    "bran_ogtt_h_source_d101.py", "test_bran_ogtt_h_source_d101.py",
    "test_run_bran_ogtt_h_source_d101.py", "acquire_bran_ogtt_h_d101_attempt2.py",
    "test_acquire_bran_ogtt_h_d101_attempt2.py",
    "run_bran_fatigue_grip_source_d79.py", "bran_nhanes_fatigue_source_d50_v2.py",
    "bran_fatigue_grip_effect_d80.py", "bran_grip_lean_joint_effect_d87.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py", "bran_nhanes_joint_labs_v1.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_INSULIN_OGTT_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_OGTT_INSULIN_CODE_READINESS_2026-10-20.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D116_SCIENTIFIC_REVIEW.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D96_OGTT_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_SOURCE_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_EFFECT_CONTRACT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_H_INPUT_UNIT_RECEIPT.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_OGTT_H_PUBLIC_READINESS.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_RENEWED_EXECUTION_ADMISSION_2026-10-08.txt",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D101_ACQUISITION_TECHNICAL_RETRY_2026-10-08.txt",
}))


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _regular(path: Path) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _hash(path: Path) -> str:
    _regular(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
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

    with Path(path).open(encoding="utf-8") as stream:
        result = json.load(stream, object_pairs_hook=unique,
                           parse_constant=lambda _value: require(False))
    require(type(result) is dict)
    return result


def _write(path: Path, value: dict) -> None:
    path = Path(path)
    require(type(value) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _code_hashes() -> dict[str, str]:
    return {name: _hash(ROOT / name) for name in CODE}


def _source_pins_from_runner(path: Path) -> dict:
    """Read only a literal SOURCE_PINS assignment from a parent runner."""
    _regular(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
    assignments = [node for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "SOURCE_PINS"
                           for target in node.targets)]
    require(len(assignments) == 1)
    value = ast.literal_eval(assignments[0].value)
    require(type(value) is dict and set(value) == {
        "protocol.json", "aggregate.json", "completed.json", "audit.json"}
        and all(_hex(digest) for digest in value.values()))
    return value


def _validate_parent_source(letter: str) -> dict:
    """Bind the earlier cycle run record without reopening its sources."""
    require(letter in SOURCE_RUNS)
    out, audit_dir, pins, prefix = SOURCE_RUNS[letter]
    runner = G_PARENT_RUNNER if letter == "G" else H_PARENT_RUNNER
    require(_source_pins_from_runner(runner) == pins)
    require(out.is_dir() and not out.is_symlink() and audit_dir.is_dir()
            and not audit_dir.is_symlink())
    expected_names = {"protocol.json", "aggregate.json", "completed.json", "progress.json"}
    require({path.name for path in out.iterdir()} == expected_names)
    require({path.name for path in audit_dir.iterdir()} == {"audit.json"})
    paths = {"protocol.json": out / "protocol.json",
             "aggregate.json": out / "aggregate.json",
             "completed.json": out / "completed.json",
             "audit.json": audit_dir / "audit.json"}
    require(all(_hash(paths[name]) == pins[name] for name in pins))
    protocol = _read(paths["protocol.json"])
    aggregate = _read(paths["aggregate.json"])
    completed = _read(paths["completed.json"])
    progress = _read(out / "progress.json")
    audit = _read(paths["audit.json"])
    code = protocol.get("code_sha256")
    require(type(code) is dict and len(code) > 0
            and all(_hex(digest) for digest in code.values()))
    for name, digest in code.items():
        require(type(name) is str and not name.startswith("/") and ".." not in name.split("/"))
        candidate = ROOT / name
        _regular(candidate)
        require(_hash(candidate) == digest)
    require(protocol.get("schema") == prefix + "-protocol"
            and protocol.get("status") == "frozen_before_source_projection"
            and protocol.get("source_contract_sha256") is not None
            and type(protocol.get("source_files")) is dict
            and type(protocol.get("header_numeric_checks")) is dict
            and type(protocol.get("acquisition_receipt_sha256")) is dict)
    flags = {
        "patient_content_emitted": False,
        "private_cache_written": False,
        "model_or_checkpoint_loaded": False,
        "effect_or_profile_fitted": False,
        "old_study_rerun_or_audited": False,
    }
    require(all(protocol.get(key) is value for key, value in flags.items())
            and protocol["header_numeric_checks"] == {
                key: True for key in sorted(protocol["source_files"])}
            and type(protocol["source_files"]) is dict)
    require(aggregate == {
        "schema": prefix + "-aggregate", "status": "source_qualification_completed",
        "protocol_sha256": pins["protocol.json"], "combined_source_support": True,
        "exact_private_replay_equal": True, **flags,
    })
    require(progress == {"schema": prefix + "-progress", "phase": "completed", **flags})
    require(completed == {
        "schema": prefix + "-completed", "status": "completed_pending_receipt_audit",
        "protocol_sha256": pins["protocol.json"],
        "aggregate_sha256": pins["aggregate.json"],
        "progress_sha256": _hash(out / "progress.json"), **flags,
    })
    require(audit == {
        "schema": prefix + "-audit", "status": "saved_byte_audit_passed",
        "protocol_sha256": pins["protocol.json"],
        "aggregate_sha256": pins["aggregate.json"],
        "progress_sha256": _hash(out / "progress.json"),
        "completed_sha256": pins["completed.json"], "raw_source_bytes_rehashed": False,
        **flags,
    })
    cycle_keys = INHERITED_KEYS[letter]
    require(cycle_keys and set(cycle_keys) <= set(protocol["source_files"]))
    source_files = {}
    for key in cycle_keys:
        item = protocol["source_files"][key]
        require(type(item) is dict and set(item) in (
            {"path", "sha256", "lineage"},
            {"path", "sha256", "lineage", "source_url"},
        ) and type(item.get("path")) is str and _hex(item.get("sha256")))
        source_files[key] = dict(item)
    if letter == "G":
        require(set(source_files) == {
            "demo_g", "cbc_g", "biopro_g", "smq_g", "ogtt_g", "glu_g", "ghb_g", "bmx_g"})
    else:
        require(set(source_files) == {
            "demo_h", "cbc_h", "biopro_h", "smq_h", "ogtt_h", "glu_h", "ghb_h", "bmx_h"})
    return {"pins": dict(pins), "source_files": source_files,
            "source_code_sha256": code, "audit": audit}


def _new_acquisition_receipt(*, live_sources: bool) -> dict:
    folder = acquisition.OUT
    require(folder.is_dir() and not folder.is_symlink())
    require({path.name for path in folder.iterdir()} == {
        "INS_H.xpt", "FASTQX_G.xpt", "FASTQX_H.xpt",
        "acquisition_receipt.json", "completed.json"})
    receipt_path, completed_path = folder / "acquisition_receipt.json", folder / "completed.json"
    receipt, completed = _read(receipt_path), _read(completed_path)
    require(_hex(CONTRACT_SHA256) and set(receipt) == {
                "schema", "files", "source_contract_sha256", "acquisition_code_sha256",
                "acquisition_test_sha256", "xport_header_validated", *acquisition.FLAGS}
            and receipt == {
                "schema": acquisition.SCHEMA + "-receipt",
                "files": receipt.get("files"),
                "source_contract_sha256": CONTRACT_SHA256,
                "acquisition_code_sha256": _hash(ROOT / "acquire_bran_ogtt_insulin_d116.py"),
                "acquisition_test_sha256": _hash(ROOT / "test_acquire_bran_ogtt_insulin_d116.py"),
                "xport_header_validated": True,
                **acquisition.FLAGS,
            })
    require(type(receipt["files"]) is dict
            and set(receipt["files"]) == {"INS_H.xpt", "FASTQX_G.xpt", "FASTQX_H.xpt"}
            and completed == {
                "schema": acquisition.SCHEMA + "-completed",
                "status": "acquired_pending_source_qualification",
                "receipt_sha256": _hash(receipt_path), "file_count": 3,
                **acquisition.FLAGS,
            })
    key_by_name = {"INS_H.xpt": "ins_h", "FASTQX_G.xpt": "fastqx_g",
                   "FASTQX_H.xpt": "fastqx_h"}
    file_specs = {}
    for name, key in key_by_name.items():
        entry = receipt["files"][name]
        expected_url = NEW_SOURCE_URLS[key]
        require(type(entry) is dict and set(entry) == {"url", "final_url", "bytes", "sha256"}
                and entry["url"] == expected_url and entry["final_url"] == expected_url
                and type(entry["bytes"]) is int and acquisition.MIN_BYTES <= entry["bytes"]
                <= acquisition.MAX_BYTES and entry["bytes"] % 80 == 0
                and _hex(entry["sha256"]))
        source_path = folder / name
        if live_sources:
            _regular(source_path)
            require(source_path.stat().st_size == entry["bytes"]
                    and _hash(source_path) == entry["sha256"])
        file_specs[key] = {"path": str(source_path), "sha256": entry["sha256"],
                           "lineage": "d116_official_acquisition",
                           "source_url": expected_url}
    return {"pins": {"acquisition_receipt.json": _hash(receipt_path),
                      "completed.json": _hash(completed_path)},
            "files": receipt["files"], "source_specs": file_specs}


def _source_specs(parents: dict, acquired: dict) -> dict:
    specs = {}
    specs.update(parents["G"]["source_files"])
    specs.update(parents["H"]["source_files"])
    specs.update(acquired["source_specs"])
    require(set(specs) == set(adapter.ALL_KEYS))
    require(specs["glu_g"]["path"] == parents["G"]["source_files"]["glu_g"]["path"]
            and specs["glu_g"]["sha256"] == parents["G"]["source_files"]["glu_g"]["sha256"])
    return specs


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True and _hex(CONTRACT_SHA256))
    for path in (CONTRACT, READINESS, REVIEW):
        _regular(path)
    require(_hash(CONTRACT) == CONTRACT_SHA256)
    parents = {letter: _validate_parent_source(letter) for letter in ("G", "H")}
    acquired = _new_acquisition_receipt(live_sources=True)
    deps = parent._dependencies(ROOT)
    original = deps[0]
    require(tuple(adapter.COLUMNS["demo_g"]) == tuple(original.DEMO_COLUMNS) + ("RIDEXPRG",)
            and tuple(adapter.COLUMNS["demo_h"]) == tuple(original.DEMO_COLUMNS) + ("RIDEXPRG",))
    for key, columns in (("cbc_g", original.CBC_COLUMNS), ("cbc_h", original.CBC_COLUMNS),
                         ("biopro_g", original.BIOPRO_COLUMNS), ("biopro_h", original.BIOPRO_COLUMNS),
                         ("smq_g", original.SMQ_COLUMNS), ("smq_h", original.SMQ_COLUMNS)):
        require(tuple(adapter.COLUMNS[key]) == tuple(columns))
    g_old_glu = tuple(adapter.COLUMNS["glu_g"][:2])
    require(g_old_glu == ("SEQN", "LBXGLU")
            and tuple(adapter.COLUMNS["glu_g"]) == ("SEQN", "LBXGLU", "LBXIN")
            and tuple(adapter.COLUMNS["ins_h"]) == ("SEQN", "LBXIN")
            and tuple(adapter.COLUMNS["fastqx_g"]) == tuple(adapter.COLUMNS["fastqx_h"])
            == ("SEQN", "PHDSESN"))
    specs = _source_specs(parents, acquired)
    for key in adapter.ALL_KEYS:
        item = specs[key]
        require(type(item) is dict and set(item) == {
            "path", "sha256", "lineage", "source_url"} if key in NEW_SOURCE_URLS else
            type(item) is dict and set(item) in (
                {"path", "sha256", "lineage"},
                {"path", "sha256", "lineage", "source_url"},
            ))
        require(_hex(item.get("sha256")))
        parent._verify_one_source(specs, key)
        parent._header_numeric(Path(item["path"]), tuple(adapter.COLUMNS[key]), deps[3], deps[4])
        parent._verify_one_source(specs, key)
    auth = {
        "source_contract_sha256": CONTRACT_SHA256,
        "source_schema_sha256": adapter.SOURCE_SCHEMA_SHA256,
        "g_source_schema_sha256": adapter.g_source.SOURCE_SCHEMA_SHA256,
        "h_source_schema_sha256": adapter.h_source.SOURCE_SCHEMA_SHA256,
        "h_unit_binding_sha256": adapter.h_source.H_UNIT_BINDING_SHA256,
        "parent_receipt_sha256": {letter: parents[letter]["pins"] for letter in ("G", "H")},
        "parent_source_code_sha256": {
            letter: parents[letter]["source_code_sha256"] for letter in ("G", "H")},
        "acquisition_receipt_sha256": acquired["pins"],
        "source_files": specs,
        "header_numeric_checks": {key: True for key in sorted(adapter.ALL_KEYS)},
        "code_sha256": _code_hashes(),
    }
    if expected is not None:
        require(auth == expected)
    return auth, deps


def _number(value: object) -> float:
    if value is None:
        return math.nan
    require(not isinstance(value, (bool, np.bool_)) and isinstance(value, (int, float, np.number)))
    result = float(value)
    require(not math.isinf(result))
    return result


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object

    def __repr__(self):
        return "<D116 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _project_tables(tables: dict) -> PrivatePass:
    require(type(tables) is dict and set(tables) == set(adapter.ALL_KEYS))
    report, private = adapter.project_tables(tables)
    adapter.validate_report(report)
    adapter.validate_private(private)
    return PrivatePass(report, private)


def _project(auth: dict, deps: tuple) -> PrivatePass:
    specs = auth["source_files"]
    tables = {}
    for key in adapter.ALL_KEYS:
        parent._verify_one_source(specs, key)
        tables[key] = deps[1]._read_corrected_table(
            Path(specs[key]["path"]), tuple(adapter.COLUMNS[key]), positional=False)
        parent._verify_one_source(specs, key)
    return _project_tables(tables)


def _private_equal(left: PrivatePass, right: PrivatePass) -> bool:
    require(type(left) is type(right) is PrivatePass)
    return (left.report == right.report
            and adapter.private_equal(left.projection, right.projection))


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only", **auth, **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "source_contract_sha256",
        "source_schema_sha256", "g_source_schema_sha256", "h_source_schema_sha256",
        "h_unit_binding_sha256", "parent_receipt_sha256", "parent_source_code_sha256",
        "acquisition_receipt_sha256", "source_files", "header_numeric_checks",
        "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and _hex(CONTRACT_SHA256)
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["source_schema_sha256"] == adapter.SOURCE_SCHEMA_SHA256
            and value["g_source_schema_sha256"] == adapter.g_source.SOURCE_SCHEMA_SHA256
            and value["h_source_schema_sha256"] == adapter.h_source.SOURCE_SCHEMA_SHA256
            and value["h_unit_binding_sha256"] == adapter.h_source.H_UNIT_BINDING_SHA256
            and value["parent_receipt_sha256"] == {
                "G": G_SOURCE_PINS, "H": H_SOURCE_PINS}
            and type(value["parent_source_code_sha256"]) is dict
            and set(value["parent_source_code_sha256"]) == {"G", "H"}
            and type(value["acquisition_receipt_sha256"]) is dict
            and set(value["acquisition_receipt_sha256"]) == {
                "acquisition_receipt.json", "completed.json"}
            and all(_hex(digest) for digest in value["acquisition_receipt_sha256"].values())
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(adapter.ALL_KEYS)
            and value["header_numeric_checks"] == {
                key: True for key in sorted(adapter.ALL_KEYS)}
            and type(value["code_sha256"]) is dict and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and all(value[key] is expected for key, expected in FLAGS.items()))
    for letter in ("G", "H"):
        require(type(value["parent_source_code_sha256"][letter]) is dict)
        require(all(_hex(digest) for digest in value["parent_source_code_sha256"][letter].values()))
    for key, item in value["source_files"].items():
        require(type(item) is dict and type(item.get("path")) is str
                and _hex(item.get("sha256")) and type(item.get("lineage")) is str)
        if key in NEW_SOURCE_URLS:
            require(set(item) == {"path", "sha256", "lineage", "source_url"}
                    and item["source_url"] == NEW_SOURCE_URLS[key]
                    and item["lineage"] == "d116_official_acquisition")
        else:
            require(set(item) in ({"path", "sha256", "lineage"},
                                  {"path", "sha256", "lineage", "source_url"}))


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    terminal_flags = FINAL_FLAGS if phase == "completed" else FLAGS
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **terminal_flags})
    os.replace(pending, OUT / "progress.json")


def _write_cache(private: object) -> str:
    arrays = adapter.cache_arrays(private)
    require(all(isinstance(array, np.ndarray) and array.dtype.kind in "biufUS"
                for array in arrays.values()) and not CACHE.exists() and not CACHE.is_symlink())
    descriptor = os.open(CACHE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        np.savez_compressed(stream, **dict(arrays))
        stream.flush()
        os.fsync(stream.fileno())
    require(stat.S_IMODE(CACHE.stat().st_mode) == 0o600)
    return _hash(CACHE)


def _safe_trace(error: BaseException) -> list[dict]:
    names = {Path(name).name for name in CODE}
    trace, result = error.__traceback__, []
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in names:
            result.append({"module": path.name, "line": int(trace.tb_lineno)})
        trace = trace.tb_next
    return result[-8:]


def _failure(folder: Path, phase: str, error: BaseException, *, audit=False) -> None:
    terminal_name = "audit.json" if audit else "completed.json"
    if folder.is_dir() and not (folder / terminal_name).exists() and not (folder / "failure.json").exists():
        trace = _safe_trace(error)
        category = type(error).__name__
        try:
            written = folder / CACHE.name
            failure_flags = {**FLAGS,
                             "private_cache_written": bool(written.is_file()
                                                            and not written.is_symlink())}
            _write(folder / "failure.json", {
                "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
                "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
                "phase": phase if phase in PHASES else "authentication",
                "error_class": category if category in ERROR_CLASSES else "other",
                "code_site": trace[-1] if trace else None,
                "safe_code_trace": trace, **failure_flags,
            })
        except Exception:
            pass


def _saved_expected() -> dict:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "progress.json", "completed.json",
                "private_cache.npz"})
    require(_hex(CONTRACT_SHA256) and _hash(CONTRACT) == CONTRACT_SHA256)
    parents = {letter: _validate_parent_source(letter) for letter in ("G", "H")}
    acquired = _new_acquisition_receipt(live_sources=False)
    protocol = _read(OUT / "protocol.json")
    _validate_protocol(protocol)
    require(protocol["parent_receipt_sha256"] == {
        "G": parents["G"]["pins"], "H": parents["H"]["pins"]}
        and protocol["parent_source_code_sha256"] == {
            letter: parents[letter]["source_code_sha256"] for letter in ("G", "H")}
        and protocol["acquisition_receipt_sha256"] == acquired["pins"]
        and protocol["code_sha256"] == _code_hashes())
    expected_specs = _source_specs(parents, acquired)
    for key, item in expected_specs.items():
        observed = protocol["source_files"][key]
        require(set(observed) == set(item) and observed == item)
    psha = _hash(OUT / "protocol.json")
    aggregate = _read(OUT / "aggregate.json")
    require(set(aggregate) == {"schema", "status", "protocol_sha256",
                               "combined_source_support", "exact_private_replay_equal", *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == psha
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True
            and all(aggregate[key] is value for key, value in FINAL_FLAGS.items()))
    progress = _read(OUT / "progress.json")
    require(progress == {"schema": SCHEMA + "-progress", "phase": "completed", **FINAL_FLAGS})
    cache_sha = _hash(CACHE)
    require(stat.S_IMODE(CACHE.stat().st_mode) == 0o600)
    completed = _read(OUT / "completed.json")
    require(completed == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
        "protocol_sha256": psha,
        "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "progress_sha256": _hash(OUT / "progress.json"),
        "private_cache_sha256": cache_sha, **FINAL_FLAGS,
    })
    return {
        "schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
        "protocol_sha256": psha, "aggregate_sha256": _hash(OUT / "aggregate.json"),
        "progress_sha256": _hash(OUT / "progress.json"),
        "completed_sha256": _hash(OUT / "completed.json"),
        "private_cache_sha256": cache_sha, "raw_source_bytes_rehashed": False,
        **FINAL_FLAGS,
    }


def authenticate_saved(*, require_audit: bool = True) -> dict:
    """Check the saved run records and cache file hashes without opening sources or cache arrays."""
    expected = _saved_expected()
    audit = None
    if require_audit:
        require(AUDIT.is_dir() and not AUDIT.is_symlink()
                and {path.name for path in AUDIT.iterdir()} == {"audit.json"})
        audit = _read(AUDIT / "audit.json")
        require(audit == expected)
    return {"protocol": _read(OUT / "protocol.json"),
            "aggregate": _read(OUT / "aggregate.json"),
            "completed": _read(OUT / "completed.json"), "audit": audit}


def audit_saved() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True and not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = _saved_expected()
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_byte_audit_passed", **FINAL_FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(AUDIT, "authentication", error, audit=True)
        raise ValueError(ERROR) from None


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
        protocol_sha = _hash(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth, deps)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_hash(OUT / "protocol.json") == protocol_sha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth, deps)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
        cache_sha = _write_cache(first.projection)
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_hash(OUT / "protocol.json") == protocol_sha
                and _hash(CACHE) == cache_sha)
        aggregate = {
            "schema": SCHEMA + "-aggregate", "status": "source_qualification_completed",
            "protocol_sha256": protocol_sha,
            "combined_source_support": first.report["combined_support"],
            "exact_private_replay_equal": True, **FINAL_FLAGS,
        }
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        completed = {
            "schema": SCHEMA + "-completed", "status": "completed_pending_receipt_audit",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _hash(OUT / "aggregate.json"),
            "progress_sha256": _hash(OUT / "progress.json"),
            "private_cache_sha256": cache_sha,
            **FINAL_FLAGS,
        }
        _write(OUT / "completed.json", completed)
        return {"status": "completed_pending_receipt_audit", **FINAL_FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-after-main-review", action="store_true")
    modes.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args(argv)
    status = "closed_technical_failure"
    ok = False
    try:
        with parent._locked_quiet():
            if args.audit_saved:
                audit_saved()
                status = "saved_byte_audit_passed"
            else:
                run_after_main_review()
                status = "completed_pending_receipt_audit"
            ok = True
    except Exception:
        status = "closed_receipt_audit_failure" if args.audit_saved else "closed_technical_failure"
    output_flags = FINAL_FLAGS if status in {
        "saved_byte_audit_passed", "completed_pending_receipt_audit"} else FLAGS
    print(json.dumps({"status": status, **output_flags}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
