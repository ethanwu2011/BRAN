"""Source checks for the D107 measured lower-extremity records.

No historical execution backend, mortality source, encoder or clinical effect
is called here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import fcntl
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import stat
import struct
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

import bran_lower_extremity_source_d107 as source
import bran_nhanes_source_reader_v1 as xport
from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader
from audit_bran_nhanes_subtype_headers_v1 import _header_types
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
DR99_DIR = ROOT / "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904"
DR99_OUT = DR99_DIR / "EXECUTE_ATTEMPT1"
D2R_DIR = ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis"
F6X_DIR = ROOT / "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion"
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D107_SOURCE_AND_EFFECT_CONTRACT.txt"
OUT = ROOT / "BRAN_LOWER_EXTREMITY_SOURCE_D107_ATTEMPT1"
AUDIT = ROOT / "BRAN_LOWER_EXTREMITY_SOURCE_D107_ATTEMPT1_AUDIT"
PRIVATE = ROOT / "private_artifacts/bran_lower_extremity_source_d107_attempt1"
CACHE = PRIVATE / "lower_extremity_source.npz"
SCHEMA = "bran-lower-extremity-source-d107-v1"
ERROR = "bran_lower_extremity_source_d107_invalid"
SOURCE_EXECUTION_ADMITTED = True
CONTRACT_SHA256 = "793d74fc3701d2a80f37ad2d5802d760e4464afd70f9d8705b8b394ee73b1ed3"
DR99_PINS = {
    "protocol.json": "38451c041b4b96e3277f291eee60456c2da48929144c068b737af750fa0e50b2",
    "aggregate.json": "38b98230529ed0094edd6fbdfb51f2a691c9ff56febc82288ce140f0eaf7660b",
}
ACQUISITION_RECEIPT_PINS = {
    "acquisition_receipt.json": "958aca2ecd0d41d5a1075980152894205e46748b500ffd613a2150d8e05c1d0d",
    "completed.json": "ef769b1e20f781e1c8bfbfcd22768da915e28d93d5c2040be56f279aca5d5c16",
}
ACQUISITION_HELPER_BINDING = {
    "code_path": "acquire_bran_lower_extremity_d107_attempt2.py",
    "code_sha256": "924476c7c550741a09acc356d2f5206707555a4948006de7271c2badc85cb6bc",
    "test_path": "test_acquire_bran_lower_extremity_d107_attempt2.py",
    "test_sha256": "d22cb6238d106c769236a2f06e0190878e065239a64eba288154cb50a6a70fb1",
    "base_code_path": "acquire_bran_lower_extremity_d107.py",
    "base_code_sha256": "23aecd0f2a5f04d7c8698c27dd2ac678d236d49bcaea23e5f88592c906bf07da",
    "base_test_path": "test_acquire_bran_lower_extremity_d107.py",
    "base_test_sha256": "0950b5260a0746464e3312575bdb483387312db1ad0161e842a82959e59dfa98",
}
NEW_STEMS = {
    "A": {"pn": "LEXPN", "abi": "LEXABPI", "ghb": "LAB10", "bmx": "BMX"},
    "B": {"pn": "LEXPN_B", "abi": "LEXAB_B", "ghb": "L10_B", "bmx": "BMX_B"},
    "C": {"pn": "LEXPN_C", "abi": "LEXAB_C", "ghb": "L10_C", "bmx": "BMX_C"},
}
ACQ_DIR = ROOT / "private_artifacts/nhanes_lower_extremity_d107_source_attempt2"
MAX_ACQUISITION_BYTES = 100 * 1024 * 1024
ACQUISITION_PLAN = {
    f"{kind}_{cycle.lower()}": {
        "url": (f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/"
                f"{source.protocol.CYCLES_9904[cycle][1]}/DataFiles/{stem}.xpt"),
        "existing_path": str(source.protocol.NHANES_RAW /
                             source.protocol.CYCLES_9904[cycle][0] / f"{stem}.xpt"),
        "private_path": str(ACQ_DIR / f"{stem}.xpt"),
        "max_bytes": MAX_ACQUISITION_BYTES,
        "redirect_policy": "reject_unapproved_final_https_host_or_path",
        "pending_policy": "exact_pending_file_cleanup_without_overwrite",
    }
    for cycle, stems in NEW_STEMS.items() for kind, stem in stems.items()
}
NEW_SOURCE_SHA256 = {
    "pn_a": "b54514854aaec2521e4045075d4665938ab64fb108466d483114e5d06f739343",
    "abi_a": "509fb7ab6b4962ae33fcf2240e3766fd1376f11b4b069c86c2c313c805986a1e",
    "ghb_a": "af0f1ef9c342f085e9b699115f92745f70e9cee1a0142fbc968d806d7656a553",
    "bmx_a": "6b9bc4d998c0004fc42b213cc7f5bf347df937707f46d6d25fab926723a60500",
    "pn_b": "915607913a3352a75bad956880ad2d44c600b89879db1076cb47b006c43c8cb0",
    "abi_b": "0a01918cfc4f5cd2853a168c665dbb2c56604e3f16c490048b696f611d091543",
    "ghb_b": "39ce5bbda8caed4246c89687b7e0f2853c8311274e301821593d631308108fd3",
    "bmx_b": "55715d4387960f88e48a2adf44da0b270a83290b1edf7c8e4ecc0eb2c29c59cf",
    "pn_c": "5e4bda1df4ba6c0483f8f5eec0c88d4a7430e5b5b293109b748d2caaa94e898b",
    "abi_c": "c591eb6e811e3188f5aed2d31d9fa99a0ca9935ced4bced55d22c43b973e82fc",
    "ghb_c": "423d73cdd3d37e07b6bbd506bd3d2f39ce5700eebd495fc59e57337a07e122b3",
    "bmx_c": "b3d3e431b5964ea8b5807035044322fcf32f3878d814d4a844204e51c793f090",
}
NEW_SOURCE_BINDINGS = {
    key: {
        "path": plan["private_path"] if key.split("_", 1)[0] in ("pn", "abi")
                else plan["existing_path"],
        "sha256": NEW_SOURCE_SHA256[key], "source_url": plan["url"],
        "lineage": ("reviewed_official_acquisition"
                    if key.split("_", 1)[0] in ("pn", "abi")
                    else "reviewed_local_existing"),
    }
    for key, plan in ACQUISITION_PLAN.items()
}
FLAGS = {
    "patient_content_emitted": False,
    "role_counts_or_small_cells_emitted": False,
    "mortality_source_opened": False,
    "historical_backend_invoked": False,
    "model_or_effect_performed": False,
}
PHASES = ("authentication", "protocol", "first_projection", "between_authentication",
          "second_projection", "private_replay", "private_cache", "post_authentication",
          "aggregate", "completed", "receipt_audit")
CODE = (
    "run_bran_lower_extremity_source_d107.py", "test_run_bran_lower_extremity_source_d107.py",
    "bran_lower_extremity_source_d107.py", "test_bran_lower_extremity_source_d107.py",
    "bran_lower_extremity_semantics_d107.py", "test_bran_lower_extremity_semantics_d107.py",
    "bran_nhanes_source_reader_v1.py", "bran_nhanes_header_extension_v1.py",
    "bran_six_source_schema_preflight_v1.py",
    "audit_bran_nhanes_subtype_headers_v1.py", "run_bran_multisource_retinal_features_v2.py",
    "bran_clinical_semantics_v1.py", "bran_clinical_chemistry_semantics_v1.py",
    "bran_nhanes_chemistry_binding_v1.py", "bran_nhanes_joint_labs_v1.py",
    "bran_nhanes_chemistry_observation_v2.py", "bran_clinical_snapshot_v1.py",
    "bran_multisource_age_v2.py", "bran_nhanes_v5_subtype_bridge_v1.py",
    "acquire_bran_lower_extremity_d107.py",
    "test_acquire_bran_lower_extremity_d107.py",
    "acquire_bran_lower_extremity_d107_attempt2.py",
    "test_acquire_bran_lower_extremity_d107_attempt2.py",
    "BRAN_CLINICAL_DISCOVERY_2026-10-06/D107_SOURCE_AND_EFFECT_CONTRACT.txt",
    "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/dr99_paths.py",
    "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/dr99_protocol.py",
    "BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/dr99_nhanes.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_nhanes.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_kernel.py",
    "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/d2r_survey.py",
    "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_kernel.py",
    "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_paths.py",
    "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_protocol.py",
)
OLD_KINDS = ("demo", "cbc", "bio", "smq")
NEW_KINDS = ("pn", "abi", "ghb", "bmx")
ALL_KEYS = tuple(f"{kind}_{cycle.lower()}" for cycle in source.CYCLES for kind in source.KINDS)
PRIVATE_ARRAY_NAMES = frozenset({
    "seqn", "cycle", "values21", "observed21", "age_value", "age_lower",
    "age_upper", "age_kind", "age_eligible", "female", "race", "education",
    "pir", "smoking", "pregnant", "weight", "design_index", "hba1c_percent",
    "bmi_kg_m2", "creatinine_mg_dl", "left_foot_status", "right_foot_status",
    "left_foot_count", "right_foot_count", "left_amputation_status",
    "right_amputation_status", "left_amputation_code", "right_amputation_code",
    "left_abi_status", "right_abi_status", "left_abi", "right_abi",
    "insensate_total", "eligible", "roster_seqn", "roster_cycle",
    "roster_weight", "roster_stratum", "roster_psu",
})
PRIVATE_CACHE_NAMES = PRIVATE_ARRAY_NAMES | {
    "source_projection_sha256", "roster_binding_sha256"}
PRIVATE_FLOAT_NAMES = frozenset({
    "values21", "age_value", "age_lower", "age_upper", "pregnant",
    "weight", "hba1c_percent", "bmi_kg_m2", "creatinine_mg_dl",
    "left_foot_count", "right_foot_count", "left_amputation_code",
    "right_amputation_code", "left_abi", "right_abi", "insensate_total",
    "roster_weight"})
PRIVATE_INT64_NAMES = frozenset({
    "seqn", "age_kind", "design_index", "roster_seqn",
    "roster_stratum", "roster_psu"})
PRIVATE_INT8_NAMES = frozenset({
    "cycle", "female", "race", "education", "pir", "smoking",
    "roster_cycle"})
PRIVATE_BOOL_NAMES = frozenset({"observed21", "age_eligible", "eligible"})
PRIVATE_STATUS_NAMES = frozenset({
    "left_foot_status", "right_foot_status", "left_amputation_status",
    "right_amputation_status", "left_abi_status", "right_abi_status"})
PRIVATE_ROSTER_NAMES = frozenset({
    "roster_seqn", "roster_cycle", "roster_weight", "roster_stratum",
    "roster_psu"})
PN_ZERO_COLUMNS = frozenset({"LEALPN", "LEARPN"})
PANDAS_XPORT_ZERO_ARTIFACT = float.fromhex("0x1.0000000000000p-260")


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _regular(path: Path, *, private: bool = False) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    if private:
        require(stat.S_IMODE(path.stat().st_mode) == 0o600)


def _directory(path: Path) -> None:
    require(path.is_dir() and not path.is_symlink()
            and stat.S_IMODE(path.stat().st_mode) == 0o700)


def _json(path: Path, *, private: bool = False) -> dict:
    _regular(path, private=private)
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
    require(path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    pending = path.with_name(path.name + ".pending")
    require(not pending.exists() and not pending.is_symlink())
    descriptor = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(pending, path)
    finally:
        if pending.exists():
            pending.unlink()


def _progress(phase: str) -> None:
    require(phase in PHASES)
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


def _parent_code_path(name: str) -> Path:
    require(type(name) is str and name and not name.startswith("/") and "\\" not in name)
    prefix, separator, remainder = name.partition("/")
    roots = {"d2r": D2R_DIR, "f6x": F6X_DIR, "project": ROOT}
    base, relative = (roots[prefix], remainder) if separator and prefix in roots else (DR99_DIR, name)
    parts = relative.split("/")
    require(parts and all(part not in ("", ".", "..") for part in parts))
    path = base
    for part in parts:
        path = path / part
        require(not path.is_symlink())
    require(path.resolve().is_relative_to(base.resolve()))
    return path


def _dr99_receipt() -> dict:
    for name, digest in DR99_PINS.items():
        path = DR99_OUT / name
        _regular(path)
        require(_sha(path) == digest)
    protocol, aggregate = (_json(DR99_OUT / "protocol.json"),
                           _json(DR99_OUT / "aggregate.json"))
    require(protocol["schema"] == source.protocol.SCHEMA + "-protocol"
            and protocol["status"] == "frozen_before_any_computation"
            and protocol["mode"] == "execute"
            and aggregate["schema"] == source.protocol.SCHEMA + "-aggregate"
            and aggregate["mode"] == "execute"
            and aggregate["protocol_sha256"] == DR99_PINS["protocol.json"])
    manifest = protocol["code_sha256"]
    require(type(manifest) is dict and len(manifest) > 0)
    relevant = (
        "dr99_paths.py", "dr99_protocol.py", "dr99_nhanes.py",
        "d2r/d2r_nhanes.py", "d2r/d2r_kernel.py", "d2r/d2r_survey.py",
        "f6x/f6x_kernel.py", "f6x/f6x_paths.py", "f6x/f6x_protocol.py",
        "project/bran_nhanes_source_reader_v1.py",
        "project/bran_clinical_semantics_v1.py",
        "project/bran_clinical_chemistry_semantics_v1.py",
        "project/bran_nhanes_chemistry_binding_v1.py",
        "project/bran_nhanes_joint_labs_v1.py",
        "project/bran_nhanes_chemistry_observation_v2.py",
        "project/bran_clinical_snapshot_v1.py",
        "project/bran_multisource_age_v2.py",
        "project/bran_nhanes_v5_subtype_bridge_v1.py",
    )
    for name in relevant:
        require(name in manifest and _hex(manifest[name]))
        path = _parent_code_path(name)
        _regular(path)
        require(_sha(path) == manifest[name])
    old = protocol["authentication_receipt"]["nhanes_1999_2004_files"]
    require(type(old) is dict)
    specs = {}
    for cycle in source.CYCLES:
        for kind in OLD_KINDS:
            key = f"{kind}_{cycle.lower()}"
            item = old[key]
            require(type(item) is dict and set(item) == {"path", "sha256", "source_url"}
                    and item["path"] == str(source.protocol.file_path(kind, cycle))
                    and item["source_url"] == source.protocol.file_url(kind, cycle)
                    and _hex(item["sha256"]))
            specs[key] = {**item, "lineage": "dr99_execute_attempt1"}
    return {"parent_receipt_sha256": dict(DR99_PINS), "old_source_specs": specs,
            "parent_code_sha256": {name: manifest[name] for name in relevant}}


def _new_specs() -> dict:
    require(type(NEW_SOURCE_BINDINGS) is dict
            and set(NEW_SOURCE_BINDINGS) == set(ACQUISITION_PLAN))
    specs = {}
    acquired = False
    for key, plan in ACQUISITION_PLAN.items():
        item = NEW_SOURCE_BINDINGS[key]
        require(type(item) is dict and set(item) == {"path", "sha256", "source_url", "lineage"}
                and item["path"] in (plan["existing_path"], plan["private_path"])
                and item["source_url"] == plan["url"] and _hex(item["sha256"]))
        expected_lineage = ("reviewed_local_existing" if item["path"] == plan["existing_path"]
                            else "reviewed_official_acquisition")
        require(item["lineage"] == expected_lineage)
        acquired |= expected_lineage == "reviewed_official_acquisition"
        specs[key] = dict(item)
    if acquired:
        require(type(ACQUISITION_RECEIPT_PINS) is dict
                and set(ACQUISITION_RECEIPT_PINS) == {"acquisition_receipt.json", "completed.json"}
                and all(_hex(item) for item in ACQUISITION_RECEIPT_PINS.values())
                and type(ACQUISITION_HELPER_BINDING) is dict
                and set(ACQUISITION_HELPER_BINDING) == {
                    "code_path", "code_sha256", "test_path", "test_sha256",
                    "base_code_path", "base_code_sha256", "base_test_path",
                    "base_test_sha256"})
        for path_key, hash_key in (("code_path", "code_sha256"),
                                   ("test_path", "test_sha256"),
                                   ("base_code_path", "base_code_sha256"),
                                   ("base_test_path", "base_test_sha256")):
            name = ACQUISITION_HELPER_BINDING[path_key]
            require(type(name) is str and name.endswith(".py")
                    and Path(name).name == name and _hex(ACQUISITION_HELPER_BINDING[hash_key]))
            path = ROOT / name
            _regular(path)
            require(_sha(path) == ACQUISITION_HELPER_BINDING[hash_key])
        _directory(ACQ_DIR)
        expected = {Path(item["path"]).name for item in specs.values()
                    if item["lineage"] == "reviewed_official_acquisition"}
        require({path.name for path in ACQ_DIR.iterdir()} ==
                expected | set(ACQUISITION_RECEIPT_PINS))
        for name, digest in ACQUISITION_RECEIPT_PINS.items():
            path = ACQ_DIR / name
            _regular(path, private=True)
            require(_sha(path) == digest)
        receipt = _json(ACQ_DIR / "acquisition_receipt.json", private=True)
        completed = _json(ACQ_DIR / "completed.json", private=True)
        require(set(receipt) == {"source_contract_sha256", "acquisition_code_sha256",
                                 "files", "new_source_bindings"}
                and completed == {"receipt_sha256": ACQUISITION_RECEIPT_PINS["acquisition_receipt.json"]}
                and receipt["new_source_bindings"] == specs
                and set(receipt["files"]) == expected
                and receipt["source_contract_sha256"] == CONTRACT_SHA256
                and receipt["acquisition_code_sha256"] ==
                    ACQUISITION_HELPER_BINDING["code_sha256"])
        for key, item in specs.items():
            if item["lineage"] == "reviewed_official_acquisition":
                name = Path(item["path"]).name
                require(type(receipt["files"][name]) is dict
                        and set(receipt["files"][name]) == {
                            "sha256", "url", "final_url", "bytes"}
                        and type(receipt["files"][name]["bytes"]) is int
                        and 640 <= receipt["files"][name]["bytes"] <= MAX_ACQUISITION_BYTES
                        and receipt["files"][name]["sha256"] == item["sha256"]
                        and receipt["files"][name]["url"] == item["source_url"]
                        and receipt["files"][name]["final_url"] == item["source_url"])
    else:
        require(ACQUISITION_RECEIPT_PINS is None and ACQUISITION_HELPER_BINDING is None)
    return specs


def _columns(key: str) -> tuple[str, ...]:
    kind, cycle = key.rsplit("_", 1)
    cycle = cycle.upper()
    require(cycle in source.CYCLES and kind in source.KINDS)
    return (tuple(source.protocol.file_columns(kind, cycle)) if kind in OLD_KINDS
            else tuple(source.NEW_COLUMNS[kind]))


def _header_numeric(path: Path, columns: tuple[str, ...]) -> None:
    with HeaderOnlyXportReader(path) as reader:
        types = _header_types(reader)
    require(all(types.get(column) == "numeric" for column in columns))


def _source_auth(specs: dict) -> dict:
    require(type(specs) is dict and set(specs) == set(ALL_KEYS))
    result = {}
    for key in ALL_KEYS:
        item = specs[key]
        path = Path(item["path"])
        _regular(path)
        before = path.stat()
        digest = _sha(path)
        require(digest == item["sha256"])
        _header_numeric(path, _columns(key))
        after = path.stat()
        require((before.st_size, before.st_mtime_ns, before.st_ino) ==
                (after.st_size, after.st_mtime_ns, after.st_ino))
        result[key] = {"sha256": digest, "numeric_header": True,
                       "size": before.st_size, "mtime_ns": before.st_mtime_ns}
    return result


def _authenticate(*, expected: dict | None = None) -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True)
    _regular(CONTRACT)
    require(_sha(CONTRACT) == CONTRACT_SHA256)
    old, new = _dr99_receipt(), _new_specs()
    specs = {**old["old_source_specs"], **new}
    require(set(specs) == set(ALL_KEYS))
    result = {"source_contract_sha256": CONTRACT_SHA256,
              "dr99_receipt_sha256": old["parent_receipt_sha256"],
              "dr99_code_sha256": old["parent_code_sha256"],
              "source_files": specs,
              "source_authentication": _source_auth(specs),
              "acquisition_receipt_sha256": ACQUISITION_RECEIPT_PINS,
              "acquisition_helper_binding": ACQUISITION_HELPER_BINDING,
              "code_sha256": _code_hashes()}
    if expected is not None:
        require(result == expected)
    return result


def _number_bytes(value: object) -> bytes:
    if value is None:
        return b"N"
    require(not isinstance(value, (bool, np.bool_)) and isinstance(value, Real))
    number = float(value)
    require(not math.isinf(number))
    return b"F" + struct.pack(">d", number)


def _raw_pn_zero_columns(path: Path, columns: tuple[str, ...]):
    """Inspect only the PN numeric bytes to tell zero from missing."""
    selected = PN_ZERO_COLUMNS.intersection(columns)
    require(selected)
    with HeaderOnlyXportReader(path) as header, path.open("rb") as raw:
        require(type(header.record_start) is int and header.record_start >= 0
                and type(header.record_length) is int and header.record_length > 0)
        offsets = {}
        for field in header.fields:
            name = field["name"]
            if isinstance(name, bytes):
                name = name.decode("ascii")
            if name not in selected:
                continue
            offset, width = field["npos"], field["field_length"]
            require(field["ntype"] == "numeric" and type(offset) is int
                    and type(width) is int and 2 <= width <= 8
                    and 0 <= offset <= header.record_length - width)
            offsets[name] = (offset, width)
        require(set(offsets) == selected)
        for row_index in range(source.MAX_ROWS_PER_TABLE):
            found = set()
            for name, (offset, width) in offsets.items():
                raw.seek(header.record_start + row_index * header.record_length + offset)
                encoded = raw.read(width)
                require(len(encoded) == width)
                if encoded in (b"\x00" * width, b"\x80" + b"\x00" * (width - 1)):
                    found.add(name)
            yield frozenset(found)


def _projected_rows(path: Path, columns: tuple[str, ...], digest: hashlib._Hash):
    rows = xport.iter_xport_projection(path, columns, max_rows=source.MAX_ROWS_PER_TABLE)
    zero_columns = (_raw_pn_zero_columns(path, columns)
                    if PN_ZERO_COLUMNS.intersection(columns) else None)
    try:
        for row in rows:
            require(type(row) is dict and set(row) == set(columns))
            # The replay digest binds the unmodified pandas projection.
            for column in columns:
                digest.update(_number_bytes(row[column]))
            digest.update(b"\n")
            if zero_columns is not None:
                for column in next(zero_columns):
                    value = float(row[column])
                    require(value in (0.0, PANDAS_XPORT_ZERO_ARTIFACT,
                                      -PANDAS_XPORT_ZERO_ARTIFACT))
                    row[column] = 0.0
            yield row
    finally:
        rows.close()
        if zero_columns is not None and hasattr(zero_columns, "close"):
            zero_columns.close()


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    projection: source.PrivateD107Source = field(repr=False)
    arrays: dict[str, np.ndarray] = field(repr=False)
    source_projection_sha256: dict[str, str] = field(repr=False)

    def __repr__(self):
        return "<PrivateD107SourcePass redacted>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict) -> PrivatePass:
    require(type(auth) is dict and set(auth["source_files"]) == set(ALL_KEYS))
    tables = {}
    digests = {}
    for cycle in source.CYCLES:
        tables[cycle] = {}
        for kind in source.KINDS:
            key = f"{kind}_{cycle.lower()}"
            digest = hashlib.sha256()
            path = Path(auth["source_files"][key]["path"])
            tables[cycle][kind] = list(_projected_rows(path, _columns(key), digest))
            digests[key] = digest.hexdigest()
    projected = source.build_source(tables)
    source.validate_source(projected)
    arrays = dict(source.to_private_arrays(projected))
    require(set(arrays) == PRIVATE_ARRAY_NAMES)
    return PrivatePass(projected, arrays, digests)


def _private_equal(left: PrivatePass, right: PrivatePass) -> bool:
    require(type(left) is PrivatePass and type(right) is PrivatePass)
    if (left.source_projection_sha256 != right.source_projection_sha256
            or not source.private_equal(left.projection, right.projection)
            or set(left.arrays) != set(right.arrays)):
        return False
    return all(left.arrays[name].dtype == right.arrays[name].dtype
               and left.arrays[name].shape == right.arrays[name].shape
               and left.arrays[name].tobytes() == right.arrays[name].tobytes()
               for name in left.arrays)


def _cache(first: PrivatePass) -> tuple[str, str]:
    require(not PRIVATE.exists() and not PRIVATE.is_symlink())
    source.validate_source(first.projection)
    PRIVATE.mkdir(mode=0o700)
    os.chmod(PRIVATE, 0o700)
    arrays = dict(first.arrays)
    require(set(arrays) == PRIVATE_ARRAY_NAMES
            and all(type(value) is np.ndarray and not value.dtype.hasobject
                    for value in arrays.values()))
    design_index = arrays["design_index"]
    roster_size = len(arrays["roster_seqn"])
    selected = design_index >= 0
    require(roster_size > 0 and len(arrays["seqn"]) > 0
            and np.all(design_index >= -1) and np.all(design_index < roster_size)
            and np.array_equal(arrays["roster_seqn"][design_index[selected]],
                               arrays["seqn"][selected])
            and np.array_equal(arrays["roster_cycle"][design_index[selected]],
                               arrays["cycle"][selected])
            and np.array_equal(arrays["roster_weight"][design_index[selected]],
                               arrays["weight"][selected]))
    arrays["source_projection_sha256"] = np.asarray(
        [first.source_projection_sha256[key] for key in ALL_KEYS], dtype="U64")
    arrays["roster_binding_sha256"] = np.asarray(
        [first.projection.roster_binding_sha256], dtype="U64")
    descriptor = os.open(CACHE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    manifest = {name: {"dtype": value.dtype.str, "shape": list(value.shape),
                       "sha256": hashlib.sha256(value.tobytes()).hexdigest()}
                for name, value in arrays.items()}
    _write(PRIVATE / "manifest.json", {"schema": SCHEMA + "-private-manifest",
                                       "arrays": manifest, "cache_sha256": _sha(CACHE)})
    with np.load(CACHE, allow_pickle=False) as archive:
        require(set(archive.files) == set(arrays))
        for name, original in arrays.items():
            saved = archive[name]
            require(saved.dtype == original.dtype and saved.shape == original.shape
                    and saved.tobytes() == original.tobytes())
    return _sha(CACHE), _sha(PRIVATE / "manifest.json")


def _validate_aggregate(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "combined_source_support", "protocol_sha256",
        "private_cache_sha256", "private_manifest_sha256", "independent_replay_exact",
        "post_authentication_passed", *FLAGS}
        and value["schema"] == SCHEMA + "-aggregate"
        and value["status"] == "source_qualification_only"
        and type(value["combined_source_support"]) is bool
        and all(_hex(value[name]) for name in (
            "protocol_sha256", "private_cache_sha256", "private_manifest_sha256"))
        and value["independent_replay_exact"] is True
        and value["post_authentication_passed"] is True
        and all(value[name] is False for name in FLAGS))


def _safe_site(error: BaseException) -> list[dict]:
    permitted = {Path(name).name for name in CODE}
    frames = traceback.extract_tb(error.__traceback__)
    return [{"file": Path(frame.filename).name, "line": frame.lineno}
            for frame in frames if Path(frame.filename).name in permitted][-8:]


def _failure(folder: Path, phase: str, error: BaseException) -> None:
    if not folder.is_dir() or (folder / "completed.json").exists() or (folder / "audit.json").exists():
        return
    name = type(error).__name__
    if name not in {"ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
                    "FileNotFoundError", "PermissionError", "MemoryError", "AssertionError"}:
        name = "Exception"
    path = folder / "failure.json"
    if not path.exists():
        _write(path, {"schema": SCHEMA + "-failure", "status": "closed_technical_failure",
                      "phase": phase if phase in PHASES else "authentication",
                      "exception_class": name, "safe_code_trace": _safe_site(error), **FLAGS})


def _run_locked() -> dict:
    require(SOURCE_EXECUTION_ADMITTED and not OUT.exists() and not OUT.is_symlink()
            and not AUDIT.exists() and not AUDIT.is_symlink()
            and not PRIVATE.exists() and not PRIVATE.is_symlink())
    OUT.mkdir(mode=0o700)
    os.chmod(OUT, 0o700)
    phase = "authentication"
    try:
        auth = _authenticate()
        phase = "protocol"
        protocol = {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
                    **auth, "source_passes": 2, "source_row_cap_per_file": 25_000,
                    "source_support_rule": "eligible200_zero40_positive40_design_df20",
                    "shared_lock": True, "threads": 2, **FLAGS}
        _write(OUT / "protocol.json", protocol)
        protocol_sha = _sha(OUT / "protocol.json")
        _progress(phase)
        phase = "first_projection"
        _progress(phase)
        first = _project(auth)
        phase = "between_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
        phase = "private_cache"
        _progress(phase)
        cache_sha, manifest_sha = _cache(first)
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_sha(OUT / "protocol.json") == protocol_sha)
        phase = "aggregate"
        _progress(phase)
        aggregate = {"schema": SCHEMA + "-aggregate", "status": "source_qualification_only",
                     "combined_source_support": first.projection.combined_support,
                     "protocol_sha256": protocol_sha, "private_cache_sha256": cache_sha,
                     "private_manifest_sha256": manifest_sha, "independent_replay_exact": True,
                     "post_authentication_passed": True, **FLAGS}
        _validate_aggregate(aggregate)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {"schema": SCHEMA + "-completed",
                                              "status": "completed_pending_saved_byte_audit",
                                              "protocol_sha256": protocol_sha,
                                              "aggregate_sha256": _sha(OUT / "aggregate.json"),
                                              "private_cache_sha256": cache_sha,
                                              "private_manifest_sha256": manifest_sha, **FLAGS})
        return {"status": "completed_pending_saved_byte_audit", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        terminal = OUT / "completed.json"
        if terminal.exists() and not terminal.is_symlink():
            try:
                _saved_audit_expected()
                return {"status": "completed_pending_saved_byte_audit", **FLAGS}
            except Exception:
                os.replace(terminal, OUT / "rejected_completed.json")
        _failure(OUT, phase, error)
        return {"status": "closed_technical_failure", **FLAGS}


def _saved_audit_expected() -> dict:
    """Read the saved run records and cache bytes only, never XPORT or projected arrays."""
    _directory(OUT)
    _directory(PRIVATE)
    require({entry.name for entry in OUT.iterdir()} == {
        "protocol.json", "progress.json", "aggregate.json", "completed.json"}
        and {entry.name for entry in PRIVATE.iterdir()} == {
            "lower_extremity_source.npz", "manifest.json"})
    protocol = _json(OUT / "protocol.json", private=True)
    aggregate = _json(OUT / "aggregate.json", private=True)
    completed = _json(OUT / "completed.json", private=True)
    progress = _json(OUT / "progress.json", private=True)
    manifest = _json(PRIVATE / "manifest.json", private=True)
    _regular(CACHE, private=True)
    _validate_aggregate(aggregate)
    old = _dr99_receipt()
    new = _new_specs()
    specs = {**old["old_source_specs"], **new}
    require(protocol == {
        "schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
        "source_contract_sha256": CONTRACT_SHA256,
        "dr99_receipt_sha256": old["parent_receipt_sha256"],
        "dr99_code_sha256": old["parent_code_sha256"],
        "source_files": specs,
        "source_authentication": protocol["source_authentication"],
        "acquisition_receipt_sha256": ACQUISITION_RECEIPT_PINS,
        "acquisition_helper_binding": ACQUISITION_HELPER_BINDING,
        "code_sha256": _code_hashes(), "source_passes": 2,
        "source_row_cap_per_file": 25_000,
        "source_support_rule": "eligible200_zero40_positive40_design_df20",
        "shared_lock": True, "threads": 2, **FLAGS}
        and _sha(CONTRACT) == CONTRACT_SHA256
        and type(protocol["source_authentication"]) is dict
        and set(protocol["source_authentication"]) == set(ALL_KEYS)
        and aggregate["protocol_sha256"] == _sha(OUT / "protocol.json")
        and aggregate["private_cache_sha256"] == _sha(CACHE)
        and aggregate["private_manifest_sha256"] == _sha(PRIVATE / "manifest.json")
        and manifest["schema"] == SCHEMA + "-private-manifest"
        and manifest["cache_sha256"] == aggregate["private_cache_sha256"]
        and progress == {"schema": SCHEMA + "-progress", "phase": "completed", **FLAGS}
        and completed == {"schema": SCHEMA + "-completed",
                          "status": "completed_pending_saved_byte_audit",
                          "protocol_sha256": aggregate["protocol_sha256"],
                          "aggregate_sha256": _sha(OUT / "aggregate.json"),
                          "private_cache_sha256": aggregate["private_cache_sha256"],
                          "private_manifest_sha256": aggregate["private_manifest_sha256"], **FLAGS})
    for key in ALL_KEYS:
        entry = protocol["source_authentication"][key]
        require(type(entry) is dict and set(entry) == {"sha256", "numeric_header", "size", "mtime_ns"}
                and entry["sha256"] == specs[key]["sha256"]
                and entry["numeric_header"] is True
                and type(entry["size"]) is int and entry["size"] > 0
                and type(entry["mtime_ns"]) is int and entry["mtime_ns"] > 0)
    require(type(manifest["arrays"]) is dict
            and set(manifest["arrays"]) == PRIVATE_CACHE_NAMES)
    entries = manifest["arrays"]
    clinical_shape = entries["seqn"]["shape"]
    roster_shape = entries["roster_seqn"]["shape"]
    require(type(clinical_shape) is list and len(clinical_shape) == 1
            and type(clinical_shape[0]) is int and clinical_shape[0] > 0
            and type(roster_shape) is list and len(roster_shape) == 1
            and type(roster_shape[0]) is int and roster_shape[0] > 0)
    for name, entry in entries.items():
        require(type(entry) is dict and set(entry) == {"dtype", "shape", "sha256"}
                and type(entry["dtype"]) is str and type(entry["shape"]) is list
                and _hex(entry["sha256"]))
        if name in PRIVATE_FLOAT_NAMES:
            dtype = np.dtype("float64")
        elif name in PRIVATE_INT64_NAMES:
            dtype = np.dtype("int64")
        elif name in PRIVATE_INT8_NAMES:
            dtype = np.dtype("int8")
        elif name in PRIVATE_BOOL_NAMES:
            dtype = np.dtype("bool")
        elif name in PRIVATE_STATUS_NAMES:
            dtype = np.dtype("U16")
        else:
            require(name in {"source_projection_sha256", "roster_binding_sha256"})
            dtype = np.dtype("U64")
        require(entry["dtype"] == dtype.str)
        if name in {"source_projection_sha256", "roster_binding_sha256"}:
            expected_shape = [len(ALL_KEYS)] if name == "source_projection_sha256" else [1]
        elif name in {"values21", "observed21"}:
            expected_shape = [clinical_shape[0], 21]
        elif name in PRIVATE_ROSTER_NAMES:
            expected_shape = roster_shape
        else:
            expected_shape = clinical_shape
        require(entry["shape"] == expected_shape)
    return {"schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": aggregate["protocol_sha256"],
            "aggregate_sha256": _sha(OUT / "aggregate.json"),
            "private_cache_sha256": aggregate["private_cache_sha256"],
            "private_manifest_sha256": aggregate["private_manifest_sha256"], **FLAGS}


def audit_receipts() -> dict:
    require((OUT / "completed.json").is_file()
            and not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    os.chmod(AUDIT, 0o700)
    try:
        value = _saved_audit_expected()
        _write(AUDIT / "audit.json", value)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        terminal = AUDIT / "audit.json"
        if terminal.exists() and not terminal.is_symlink():
            try:
                require(_json(terminal, private=True) == _saved_audit_expected())
                return {"status": "saved_byte_audit_passed", **FLAGS}
            except Exception:
                os.replace(terminal, AUDIT / "rejected_audit.json")
        _failure(AUDIT, "receipt_audit", error)
        return {"status": "closed_receipt_audit_failure", **FLAGS}


def run(*, audit_only: bool = False) -> dict:
    try:
        with quiet(), threadpool_limits(limits=2):
            with LOCK.open("a+b") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                return audit_receipts() if audit_only else _run_locked()
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return {"status": "closed_technical_failure", **FLAGS}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-after-main-review", action="store_true")
    parser.add_argument("--audit-receipts", action="store_true")
    args = parser.parse_args(argv)
    outcome = (run(audit_only=True) if args.audit_receipts else run()
               if args.run_after_main_review else
               {"status": "disabled_pending_main_review", **FLAGS})
    print(json.dumps(outcome, sort_keys=True))
    return 0 if outcome["status"] in {"disabled_pending_main_review",
                                      "completed_pending_saved_byte_audit",
                                      "saved_byte_audit_passed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
