"""D119 diagnostic that reads each XPORT record once and compares two decoded views to find zero words.

This module does not check source support or run a clinical analysis. It runs
only when DIAGNOSTIC_EXECUTION_ADMITTED is True and ``--diagnose`` is given.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
from types import MappingProxyType

import numpy as np

import bran_recorded_hearing_source_d119_v2 as adapter
import bran_xport_zero_word_decoder_d119_v1 as decoder


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D119_XPORT_ZERO_WORD_DIAGNOSTIC_CONTRACT_PROPOSAL.txt"
CONTRACT_SHA256 = "a031f0b5822a4e98099fea3519422c90a8917abb0291c7177deb3d5351f0df62"
ATTEMPT2 = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT2"
ATTEMPT2_AUDIT = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT2_AUDIT"
ATTEMPT2_PROTOCOL = ATTEMPT2 / "protocol.json"
ATTEMPT2_PROGRESS = ATTEMPT2 / "progress.json"
ATTEMPT2_FAILURE = ATTEMPT2 / "failure.json"
ATTEMPT2_PROTOCOL_SHA256 = "aaaf80245475ab98e7e3115b8d8345d45e38bb5a9ad888bef4ae744ec0ee1905"
ATTEMPT2_PROGRESS_SHA256 = "0db5026bc3db42746189f018a0a4f445584195667c558a5c1c551e8100da5781"
ATTEMPT2_FAILURE_SHA256 = "b169612311c76040058f81f4a778713bc664ba22d731242f05288176ed671e4f"
ATTEMPT2_RUNNER_SHA256 = "68162c92b8314e6ff49a8a037c5dc88a54e3d3780aa5877dabed97756c6cf19d"
ATTEMPT2_ADAPTER_SHA256 = "9e026b26372865fbc486cfa31dd6113ea88dc93cc6aaf2b51a60fcc3667d3f59"
ATTEMPT1 = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT1"
ATTEMPT1_PROTOCOL_SHA256 = "c5e1c934efaa8aa97900af354c13fe667c1d826677440aeff181c0a8021eaedc"
ATTEMPT1_PROGRESS_SHA256 = "56a566a736c4584a2467db344663586d0416dd7bf738179db2a49aaafe7e1205"
ATTEMPT1_FAILURE_SHA256 = "f066e664a9edba516c33bf7b51966f39caf61800baeeffc22205be28dd40f735"
PANDAS_XPORT_SHA256 = "1dba412c99ce5533800f687a11ccdaba893e3a4ed775b63236efbfb4c5f664ce"
SOURCE_COMMITMENTS = {
    "demo_g": "eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d",
    "cbc_g": "f5fd08c8f7564d73429579620f3dab4aec48cfdb0a908e450c0ea849d80589c0",
    "biopro_g": "8c3a0b1bea79ff79c5600ad6a76c4206a7d689479f94ae81da6360058eda5d05",
    "smq_g": "69f2375f036a815082b1e97110e79c505b91e0985c61696f8eaacf94828115dc",
    "ghb_g": "8ff7cc95461fdfd47d2c9640b944a2bcd45926a3c0e64c98a09a4cef6c0f88d7",
    "bmx_g": "4814bfc3047ed400b9d43d285f8c3ea7c940ac6489404a9b699579715d158ec3",
    "bpx_g": "1dd66110f41465d601cd54f1e3c6010baafb9375f09fbcaa3aef2536876146fd",
    "aux_g": "2cf7e37639b01c41991850ea77abecc99419fe442170c99b6fd3e62609fcbf9c",
    "auq_g": "2a26913d64c0dba6437cfc18819ec869858072b59f51b2e1516652e5e6262d47",
}
ACQUISITION_PINS = {
    "acquisition_receipt.json": "bb70ab209f17c5049015dd9d9eee508f77959d3fbf7ea23afe59a2430982a800",
    "completed.json": "8f31784f2a5b4b8c4030abfb9888a1c64125896b1c7369e98558724d20d04dd3",
}
ACQ_DIR = ROOT / "private_artifacts/nhanes_hearing_d119_source_attempt1"
ACQ_SOURCE_URLS = {
    "aux_g": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/AUX_G.xpt",
    "auq_g": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/AUQ_G.xpt",
    "bpx_g": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.xpt",
}
OLD_PATHS = {
    "demo_g": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/DEMO_G.xpt",
    "cbc_g": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/CBC_G.xpt",
    "biopro_g": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/BIOPRO_G.xpt",
    "smq_g": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/SMQ_G.xpt",
    "ghb_g": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/GHB_G.xpt",
    "bmx_g": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/BMX_G.xpt",
}
OLD_LINEAGE = {
    **{key: "d89_d2r_snapshot" for key in ("demo_g", "cbc_g", "biopro_g", "smq_g")},
    "ghb_g": "d96_local_snapshot",
    "bmx_g": "d96_local_snapshot",
}
OLD_SOURCE_URLS = {
    key: f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/{key.split('_')[0].upper()}_G.xpt"
    for key in OLD_PATHS
}
SOURCE_KEYS = tuple(adapter.TABLE_KEYS)
PARSED_KEYS = ("demo_g", "cbc_g", "biopro_g", "smq_g", "aux_g")
SOURCE_COLUMNS = MappingProxyType({
    key: ("SEQN", *adapter.AUXU_INITIAL_FIELDS) if key == "aux_g"
    else tuple(adapter.COLUMNS[key])
    for key in PARSED_KEYS
})
OUT = ROOT / "BRAN_RECORDED_HEARING_XPORT_DIAGNOSTIC_D119_ATTEMPT1"
SCHEMA = "bran-recorded-hearing-xport-diagnostic-d119-v1"
ERROR = "bran_recorded_hearing_xport_diagnostic_d119_failed"
DIAGNOSTIC_EXECUTION_ADMITTED = True
MAX_ROWS = int(adapter.MAX_ROWS_PER_TABLE)
FLAGS = {
    "patient_content_emitted": False,
    "model_loaded": False,
    "profile_or_state_inference_performed": False,
    "clinical_effects_performed": False,
    "source_support_computed": False,
    "counts_disclosed": False,
    "raw_words_disclosed": False,
    "identifiers_disclosed": False,
}
PHASES = ("authentication", "source_hash_before", "single_projection",
          "paired_checks", "input_invariance", "source_hash_after", "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _regular(path: Path) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 8_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write_json(path: Path, value: dict) -> None:
    require(type(value) is dict and path.parent.is_dir() and not path.exists()
            and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _same_number(left: float, right: float) -> bool:
    left, right = float(left), float(right)
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    return struct.pack(">d", left) == struct.pack(">d", right)


@dataclass(frozen=True, slots=True, repr=False)
class PairedTable:
    columns: tuple[str, ...]
    original_rows: tuple[dict, ...]
    corrected_rows: tuple[dict, ...]
    raw_words: tuple[dict[str, bytes], ...]

    def __repr__(self):
        return "<D119 paired source projection withheld>"

    __str__ = __repr__

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _field_layout(fields: object, record_length: int,
                  requested_columns: tuple[str, ...]) -> tuple[dict[str, tuple[int, int]], ...]:
    require(type(fields) in (list, tuple) and type(requested_columns) is tuple
            and len(requested_columns) == len(set(requested_columns))
            and requested_columns)
    layout = []
    names = []
    expected_offset = 0
    for field in fields:
        require(type(field) is dict and set(field) >= {
            "name", "ntype", "field_length", "npos"})
        raw_name = field["name"]
        require(type(raw_name) is bytes)
        name = raw_name.decode("ascii").strip()
        width = field["field_length"]
        offset = field["npos"]
        require(type(width) is int and width > 0 and type(offset) is int
                and offset == expected_offset)
        layout.append((name, offset, width, field["ntype"]))
        names.append(name)
        expected_offset += width
    require(len(names) == len(set(names)) and expected_offset == record_length)
    lookup = {name: (start, width, ntype) for name, start, width, ntype in layout}
    require(set(requested_columns) <= set(lookup))
    selected = []
    for name in requested_columns:
        start, width, ntype = lookup[name]
        require(ntype == "numeric" and 2 <= width <= 8)
        selected.append({"name": name, "offset": start, "width": width})
    return tuple(selected)


def _pandas_value(raw: bytes, width: int, parser, missing_function) -> float:
    require(type(raw) is bytes and len(raw) == width and 2 <= width <= 8)
    input_vector = np.frombuffer(raw, dtype=f"S{width}", count=1)
    padded = parser._handle_truncated_float_vec(input_vector, width)
    require(padded.shape == (1,) and padded.dtype.itemsize == 8)
    missing = np.asarray(missing_function(padded), dtype=bool)
    parsed = np.asarray(parser._parse_float_vec(padded), dtype=np.float64)
    require(missing.shape == parsed.shape == (1,))
    if bool(missing[0]):
        require(math.isnan(float(parsed[0])) or math.isfinite(float(parsed[0])))
        return math.nan
    return float(parsed[0])


def _read_projection(stream, fields: object, record_length: int, nobs: int,
                     requested_columns: tuple[str, ...], parser,
                     missing_function, *, max_rows: int = MAX_ROWS) -> PairedTable:
    """Read each synthetic or live observation record once and pair both views."""
    require(type(record_length) is int and record_length > 0
            and type(nobs) is int and 0 <= nobs <= max_rows)
    selected = _field_layout(fields, record_length, requested_columns)
    original_rows = []
    corrected_rows = []
    raw_rows = []
    for _row_index in range(nobs):
        raw_record = stream.read(record_length)
        require(type(raw_record) is bytes and len(raw_record) == record_length)
        original = {}
        corrected = {}
        raw_words = {}
        for item in selected:
            name = item["name"]
            start = item["offset"]
            width = item["width"]
            raw = raw_record[start:start + width]
            require(len(raw) == width)
            parsed = _pandas_value(raw, width, parser, missing_function)
            original[name] = parsed
            corrected[name] = decoder.correct_zero_word_only(raw, parsed)
            raw_words[name] = raw
        original_rows.append(original)
        corrected_rows.append(corrected)
        raw_rows.append(raw_words)
    return PairedTable(tuple(requested_columns), tuple(original_rows),
                       tuple(corrected_rows), tuple(raw_rows))


def _expected_source_metadata(acquisition_files: dict) -> dict[str, dict[str, str]]:
    result = {}
    for key in SOURCE_KEYS:
        if key in OLD_PATHS:
            result[key] = {
                "path": OLD_PATHS[key],
                "sha256": SOURCE_COMMITMENTS[key],
                "lineage": OLD_LINEAGE[key],
                "source_url": OLD_SOURCE_URLS[key],
            }
        else:
            filename = f"{key[:-2].upper()}_G.xpt"
            result[key] = {
                "path": str(ACQ_DIR / filename),
                "sha256": SOURCE_COMMITMENTS[key],
                "lineage": "d119_official_acquisition",
                "source_url": ACQ_SOURCE_URLS[key],
            }
            receipt_file = acquisition_files.get(filename)
            require(type(receipt_file) is dict
                    and receipt_file.get("sha256") == SOURCE_COMMITMENTS[key]
                    and receipt_file.get("url") == ACQ_SOURCE_URLS[key]
                    and receipt_file.get("final_url") == ACQ_SOURCE_URLS[key])
    return result


def _validate_acquisition_metadata(protocol: dict) -> dict:
    require(ACQ_DIR.is_dir() and not ACQ_DIR.is_symlink()
            and {path.name for path in ACQ_DIR.iterdir()} == {
                "AUX_G.xpt", "AUQ_G.xpt", "BPX_G.xpt",
                "acquisition_receipt.json", "completed.json"})
    for name, digest in ACQUISITION_PINS.items():
        path = ACQ_DIR / name
        _regular(path)
        require(path.stat().st_mode & 0o777 == 0o600 and _sha(path) == digest)
    receipt = _read_json(ACQ_DIR / "acquisition_receipt.json")
    completed = _read_json(ACQ_DIR / "completed.json")
    code_pin = protocol["code_sha256"].get("acquire_bran_recorded_hearing_d119.py")
    require(receipt == {
        "schema": "bran-recorded-hearing-d119-public-acquisition-v1-receipt",
        "files": receipt.get("files"),
        "source_contract_sha256": adapter.CONTRACT_SHA256,
        "hearing_fields_note_sha256": adapter.HEARING_FIELDS_NOTE_SHA256,
        "pressure_fields_note_sha256": adapter.PRESSURE_FIELDS_NOTE_SHA256,
        "acquisition_code_sha256": code_pin,
        "patient_content_emitted": False,
        "xport_rows_parsed": False,
        "clinical_analysis_performed": False,
    })
    require(type(receipt["files"]) is dict
            and set(receipt["files"]) == {"AUX_G.xpt", "AUQ_G.xpt", "BPX_G.xpt"})
    for name, key in (("AUX_G.xpt", "aux_g"), ("AUQ_G.xpt", "auq_g"),
                      ("BPX_G.xpt", "bpx_g")):
        item = receipt["files"][name]
        require(type(item) is dict and set(item) == {"url", "final_url", "bytes", "sha256"}
                and item["url"] == ACQ_SOURCE_URLS[key]
                and item["final_url"] == ACQ_SOURCE_URLS[key]
                and type(item["bytes"]) is int and 640 <= item["bytes"] <= 20_000_000
                and item["bytes"] % 80 == 0
                and item["sha256"] == SOURCE_COMMITMENTS[key])
        path = ACQ_DIR / name
        _regular(path)
        require(path.stat().st_mode & 0o777 == 0o600
                and path.stat().st_size == item["bytes"])
    receipt_sha = _sha(ACQ_DIR / "acquisition_receipt.json")
    require(completed == {
        "schema": "bran-recorded-hearing-d119-public-acquisition-v1-completed",
        "status": "acquired_pending_source_qualification",
        "receipt_sha256": receipt_sha,
        "file_count": 3,
        "patient_content_emitted": False,
        "xport_rows_parsed": False,
        "clinical_analysis_performed": False,
    })
    require(protocol["acquisition_receipt_sha256"] == ACQUISITION_PINS
            and receipt_sha == ACQUISITION_PINS["acquisition_receipt.json"])
    return receipt


def _d2r_code_paths() -> dict[str, Path]:
    d2r_dir = ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis"
    project_names = (
        "bran_clinical_chemistry_semantics_v1.py",
        "bran_clinical_semantics_v1.py",
        "bran_clinical_snapshot_v1.py",
        "bran_nhanes_chemistry_binding_v1.py",
        "bran_nhanes_chemistry_observation_v2.py",
        "bran_nhanes_header_extension_v1.py",
        "bran_nhanes_joint_labs_v1.py",
        "bran_nhanes_source_reader_v1.py",
        "bran_nhanes_v5_subtype_bridge_v1.py",
        "bran_six_source_schema_preflight_v1.py",
    )
    result = {"d2r_nhanes.py": d2r_dir / "d2r_nhanes.py",
              "d2r_kernel.py": d2r_dir / "d2r_kernel.py"}
    result.update({f"project/{name}": ROOT / name for name in project_names})
    return result


def _diagnostic_code_paths() -> dict[str, Path]:
    names = (
        "bran_xport_zero_word_decoder_d119_v1.py",
        "run_bran_recorded_hearing_xport_diagnostic_d119.py",
        "bran_recorded_hearing_source_d119_v2.py",
        "run_bran_recorded_hearing_source_d119_v2.py",
        "run_bran_fatigue_grip_source_d79.py",
        "run_bran_multisource_retinal_features_v2.py",
        "tests/test_bran_recorded_hearing_xport_diagnostic_d119.py",
        "tests/test_bran_xport_zero_word_decoder_d119_independent.py",
    )
    return {name: ROOT / name for name in names}


def _code_bindings(protocol: dict) -> dict[str, str]:
    source_code = protocol.get("code_sha256")
    d2r_code = protocol.get("d2r_receipt_sha256", {}).get("code_sha256")
    require(type(source_code) is dict and type(d2r_code) is dict)
    expected_d2r_paths = _d2r_code_paths()
    require(set(d2r_code) == set(expected_d2r_paths))
    result = {}
    for name, path in _diagnostic_code_paths().items():
        _regular(path)
        digest = _sha(path)
        if name == "run_bran_recorded_hearing_source_d119_v2.py":
            require(digest == ATTEMPT2_RUNNER_SHA256
                    and source_code.get(name) == ATTEMPT2_RUNNER_SHA256)
        elif name == "bran_recorded_hearing_source_d119_v2.py":
            require(digest == ATTEMPT2_ADAPTER_SHA256
                    and source_code.get(name) == ATTEMPT2_ADAPTER_SHA256)
        result[name] = digest
    for name, path in expected_d2r_paths.items():
        _regular(path)
        digest = _sha(path)
        require(d2r_code.get(name) == digest)
        result[f"d2r/{name}"] = digest
    for name in ("run_bran_fatigue_grip_source_d79.py",
                 "run_bran_multisource_retinal_features_v2.py"):
        require(source_code.get(name) == result[name])
    return result


def _metadata_binding() -> tuple[dict, object]:
    require(_sha(CONTRACT) == CONTRACT_SHA256)
    require(_attempt2_terminal_exclusive(ATTEMPT2, ATTEMPT2_AUDIT))
    for path, digest in ((ATTEMPT2_FAILURE, ATTEMPT2_FAILURE_SHA256),
                         (ATTEMPT2_PROTOCOL, ATTEMPT2_PROTOCOL_SHA256),
                         (ATTEMPT2_PROGRESS, ATTEMPT2_PROGRESS_SHA256)):
        _regular(path)
        require(_sha(path) == digest)
    failure = _read_json(ATTEMPT2_FAILURE)
    progress = _read_json(ATTEMPT2_PROGRESS)
    protocol = _read_json(ATTEMPT2_PROTOCOL)
    require(failure.get("schema") == "bran-recorded-hearing-source-d119-run-v2-failure"
            and failure.get("status") == "closed_technical_failure"
            and failure.get("phase") == "first_projection"
            and failure.get("error_class") == "ValueError"
            and failure.get("patient_content_emitted") is False
            and failure.get("model_or_checkpoint_loaded") is False
            and failure.get("state_or_profile_inference_performed") is False
            and failure.get("clinical_effects_performed") is False
            and progress.get("schema") == "bran-recorded-hearing-source-d119-run-v2-progress"
            and progress.get("phase") == "first_projection")
    require(protocol.get("schema") == "bran-recorded-hearing-source-d119-run-v2-protocol"
            and protocol.get("status") == "frozen_before_source_projection"
            and protocol.get("source_contract_sha256") == adapter.CONTRACT_SHA256
            and protocol.get("parser_binding") == {
                "pandas_version": "3.0.3", "pandas_xport_sha256": PANDAS_XPORT_SHA256}
            and protocol.get("acquisition_receipt_sha256") == ACQUISITION_PINS
            and protocol.get("original_attempt_binding", {}).get("protocol_sha256")
                == ATTEMPT1_PROTOCOL_SHA256
            and protocol.get("original_attempt_binding", {}).get("progress_sha256")
                == ATTEMPT1_PROGRESS_SHA256
            and protocol.get("original_attempt_binding", {}).get("failure_sha256")
                == ATTEMPT1_FAILURE_SHA256)
    sources = protocol.get("source_files")
    require(type(sources) is dict and set(sources) == set(SOURCE_KEYS))
    acquisition = _validate_acquisition_metadata(protocol)
    expected_sources = _expected_source_metadata(acquisition["files"])
    require(sources == expected_sources
            and protocol.get("original_attempt_binding", {}).get("source_files") == sources
            and protocol.get("original_attempt_binding", {}).get("acquisition_receipt_sha256")
                == ACQUISITION_PINS)
    require(protocol.get("d2r_receipt_sha256", {}).get("protocol.json")
                == "d728769bf78b53b542ba32d4929817992f0a4ccf3a2e640121b9f444853ebcfe"
            and protocol.get("d2r_receipt_sha256", {}).get("aggregate.json")
                == "aad5fd29c523460868ab39bff7aa7ffbce33d6e1391be9e0d8ddcdfa205bc8b4")
    d2r_out = ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis/EXECUTE_ATTEMPT3"
    require(_sha(d2r_out / "protocol.json")
                == protocol["d2r_receipt_sha256"]["protocol.json"]
            and _sha(d2r_out / "aggregate.json")
                == protocol["d2r_receipt_sha256"]["aggregate.json"])
    code_hashes = _code_bindings(protocol)
    from pandas.io.sas import sas_xport
    import pandas as pd
    parser_path = Path(sas_xport.__file__).resolve()
    _regular(parser_path)
    require(pd.__version__ == "3.0.3" and _sha(parser_path) == PANDAS_XPORT_SHA256)
    binding = {
        "schema": SCHEMA + "-metadata-binding",
        "contract_sha256": CONTRACT_SHA256,
        "attempt2_receipt_sha256": {
            "failure.json": ATTEMPT2_FAILURE_SHA256,
            "protocol.json": ATTEMPT2_PROTOCOL_SHA256,
            "progress.json": ATTEMPT2_PROGRESS_SHA256,
        },
        "attempt1_receipt_sha256": {
            "failure.json": ATTEMPT1_FAILURE_SHA256,
            "protocol.json": ATTEMPT1_PROTOCOL_SHA256,
            "progress.json": ATTEMPT1_PROGRESS_SHA256,
        },
        "acquisition_receipt_sha256": dict(ACQUISITION_PINS),
        "source_files": sources,
        "parser_binding": {"pandas_version": pd.__version__,
                            "pandas_xport_sha256": PANDAS_XPORT_SHA256},
        "diagnostic_code_sha256": code_hashes,
        "source_columns": {key: list(SOURCE_COLUMNS[key]) for key in PARSED_KEYS},
        "attempt2_code_sha256": {
            "runner": ATTEMPT2_RUNNER_SHA256, "adapter": ATTEMPT2_ADAPTER_SHA256},
    }
    return binding, sas_xport


def _attempt2_terminal_exclusive(folder: Path, audit_folder: Path) -> bool:
    folder = Path(folder)
    audit_folder = Path(audit_folder)
    return (folder.is_dir() and not folder.is_symlink()
            and {path.name for path in folder.iterdir()} == {
                "failure.json", "progress.json", "protocol.json"}
            and not audit_folder.exists()
            and not (folder / "aggregate.json").exists()
            and not (folder / "completed.json").exists()
            and not (folder / "private_carrier.npz").exists())


def _source_hashes_match(before: dict, after: dict, expected: dict) -> bool:
    return (type(before) is dict and type(after) is dict and type(expected) is dict
            and set(before) == set(SOURCE_KEYS) and set(after) == set(SOURCE_KEYS)
            and set(expected) == set(SOURCE_KEYS) and before == after == expected)


def _source_hashes(binding: dict) -> dict[str, str]:
    result = {}
    for key in SOURCE_KEYS:
        item = binding["source_files"][key]
        path = Path(item["path"])
        _regular(path)
        result[key] = _sha(path)
    return result


def _open_table(path: Path, columns: tuple[str, ...], parser) -> PairedTable:
    from pandas.io.sas.sas_xport import XportReader

    reader = XportReader(path)
    try:
        require(reader.record_length > 0 and reader.nobs <= MAX_ROWS
                and reader.filepath_or_buffer.tell() == reader.record_start)
        fields = reader.fields
        stream = reader.filepath_or_buffer
        table = _read_projection(stream, fields, reader.record_length, reader.nobs,
                                 columns, parser, reader._missing_double)
        require(len(table.original_rows) == len(table.corrected_rows)
                and len(table.original_rows) == len(table.raw_words))
        return table
    finally:
        reader.close()


def _projection_agrees(table: PairedTable) -> bool:
    if (type(table) is not PairedTable or type(table.columns) is not tuple
            or len(table.columns) != len(set(table.columns))
            or len(table.original_rows) != len(table.corrected_rows)
            or len(table.original_rows) != len(table.raw_words)):
        return False
    for original, corrected, words in zip(
            table.original_rows, table.corrected_rows, table.raw_words, strict=True):
        if (type(original) is not dict or type(corrected) is not dict
                or type(words) is not dict
                or tuple(original) != table.columns
                or tuple(corrected) != table.columns
                or tuple(words) != table.columns
                or set(original) != set(table.columns)
                or set(corrected) != set(table.columns)
                or set(words) != set(table.columns)):
            return False
        for name in table.columns:
            before = original[name]
            after = corrected[name]
            raw = words[name]
            if decoder.is_literal_zero_word(raw):
                if struct.pack(">d", float(after)) != bytes(8):
                    return False
            elif not _same_number(before, after):
                return False
    return True


def _gate_failure_attribution(tables: dict[str, PairedTable]) -> bool:
    if type(tables) is not dict or not set(PARSED_KEYS) <= set(tables):
        return False
    families = {"demo": False, "aux": False}
    try:
        checks = (("demo_g", "RIDAGEYR", "demo"),
                  *(("aux_g", name, "aux") for name in adapter.AUXU_INITIAL_FIELDS))
        for table_key, field_name, family in checks:
            table = tables[table_key]
            if (field_name not in table.columns
                    or len(table.original_rows) != len(table.corrected_rows)
                    or len(table.original_rows) != len(table.raw_words)):
                return False
            for original, corrected, words in zip(
                    table.original_rows, table.corrected_rows, table.raw_words, strict=True):
                parsed = float(original[field_name])
                raw = words[field_name]
                exact = decoder.exact_ibm_value(raw)
                if exact is None:
                    if not math.isnan(parsed):
                        return False
                    continue
                if not math.isfinite(parsed):
                    return False
                literal_zero = decoder.is_literal_zero_word(raw)
                if literal_zero:
                    corrected_value = float(corrected[field_name])
                    if (exact != 0 or not math.isfinite(corrected_value)
                            or struct.pack(">d", corrected_value) != bytes(8)):
                        return False
                exact_integer = exact.denominator == 1
                parsed_integer = parsed.is_integer()
                if literal_zero:
                    if parsed_integer and parsed != 0:
                        return False
                    if not parsed_integer:
                        families[family] = True
                    continue
                if exact_integer:
                    if not parsed_integer or int(parsed) != exact.numerator:
                        return False
                elif parsed_integer:
                    return False
                if not parsed_integer:
                    return False
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return False
    return bool(families["demo"] and families["aux"])


@dataclass(frozen=True, slots=True, repr=False)
class InputSignature:
    seqn: np.ndarray
    values21: np.ndarray
    observed21: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    age_eligible: np.ndarray
    covariates: tuple[np.ndarray, ...]

    def __repr__(self):
        return "<D119 inherited physiological input signature withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _array_equal_nan(left, right) -> bool:
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.dtype.kind != right.dtype.kind:
        return False
    if left.dtype.kind in "iub":
        return np.array_equal(left, right)
    if left.dtype.kind != "f":
        return False
    for a, b in zip(left.flat, right.flat, strict=True):
        if math.isnan(float(a)) or math.isnan(float(b)):
            if not (math.isnan(float(a)) and math.isnan(float(b))):
                return False
        elif struct.pack(">d", float(a)) != struct.pack(">d", float(b)):
            return False
    return True


def _same_input_signature(left: InputSignature, right: InputSignature) -> bool:
    if type(left) is not InputSignature or type(right) is not InputSignature:
        return False
    if not _array_equal_nan(left.seqn, right.seqn):
        return False
    for name in ("values21", "observed21", "age_value", "age_lower", "age_upper",
                 "age_kind", "age_eligible"):
        if not _array_equal_nan(getattr(left, name), getattr(right, name)):
            return False
    return (len(left.covariates) == len(right.covariates)
            and all(_array_equal_nan(a, b) for a, b in
                    zip(left.covariates, right.covariates, strict=True)))


def _rows(tables: dict[str, PairedTable], interpretation: str) -> dict[str, tuple[dict, ...]]:
    require(interpretation in ("original", "corrected"))
    index = 0 if interpretation == "original" else 1
    result = {}
    for name in ("demo_g", "cbc_g", "biopro_g", "smq_g"):
        table = tables[name]
        result[name] = table.original_rows if index == 0 else table.corrected_rows
    return result


def _adult_domain_rows(tables: dict[str, PairedTable]) -> tuple[dict[str, tuple[dict, ...]], set[int]]:
    """Validate full selected projections, then filter both views to corrected-age adults."""
    required = ("demo_g", "cbc_g", "biopro_g", "smq_g")
    require(type(tables) is dict and set(required) <= set(tables))
    rows_by_view = {view: _rows(tables, view) for view in ("original", "corrected")}
    for name in required:
        table = tables[name]
        require(type(table) is PairedTable and table.columns == SOURCE_COLUMNS[name]
                and len(table.original_rows) == len(table.corrected_rows)
                and len(table.original_rows) == len(table.raw_words))
        for original, corrected, words in zip(
                table.original_rows, table.corrected_rows, table.raw_words, strict=True):
            require(type(original) is dict and type(corrected) is dict and type(words) is dict
                    and tuple(original) == table.columns
                    and tuple(corrected) == table.columns
                    and tuple(words) == table.columns
                    and set(original) == set(corrected) == set(words) == set(table.columns))
            original_key = adapter.nhanes_numeric_key(original["SEQN"])
            corrected_key = adapter.nhanes_numeric_key(corrected["SEQN"])
            require(original_key == corrected_key)
    demo_table = tables["demo_g"]
    demo_keys: set[int] = set()
    adult_keys: set[int] = set()
    for corrected in demo_table.corrected_rows:
        seqn = int(adapter.nhanes_numeric_key(corrected["SEQN"]))
        require(seqn not in demo_keys)
        demo_keys.add(seqn)
        age = float(corrected["RIDAGEYR"])
        if math.isfinite(age) and age.is_integer() and 40 <= age <= 69:
            adult_keys.add(seqn)
    require(bool(demo_keys) and bool(adult_keys))
    filtered: dict[str, tuple[dict, ...]] = {}
    for name in required:
        table = tables[name]
        original_keys = [int(adapter.nhanes_numeric_key(row["SEQN"]))
                         for row in table.original_rows]
        corrected_keys = [int(adapter.nhanes_numeric_key(row["SEQN"]))
                          for row in table.corrected_rows]
        require(len(corrected_keys) == len(set(corrected_keys))
                and set(corrected_keys) <= demo_keys and original_keys == corrected_keys)
        for view in ("original", "corrected"):
            selected = tuple(row for row in rows_by_view[view][name]
                             if int(adapter.nhanes_numeric_key(row["SEQN"])) in adult_keys)
            filtered[name + ("_corrected" if view == "corrected" else "")] = selected
        require([int(adapter.nhanes_numeric_key(row["SEQN"])) for row in filtered[name]]
                == [int(adapter.nhanes_numeric_key(row["SEQN"]))
                    for row in filtered[name + "_corrected"]])
    return filtered, adult_keys


def _input_signature(tables: dict[str, PairedTable], interpretation: str) -> InputSignature:
    d2r = adapter._load_d2r()
    filtered, adult_keys = _adult_domain_rows(tables)
    require(interpretation in ("original", "corrected"))
    suffix = "_corrected" if interpretation == "corrected" else ""
    rows = {name: filtered[name + suffix]
            for name in ("demo_g", "cbc_g", "biopro_g", "smq_g")}
    build = d2r.build_cycle_0918(
        "G", rows["demo_g"], rows["cbc_g"], rows["biopro_g"], rows["smq_g"], n_cycles=1)
    seqn = np.asarray(build.seqn, dtype=np.int64)
    indices = np.arange(len(seqn), dtype=np.int64)
    require(len(indices) > 0 and set(int(value) for value in seqn) <= adult_keys)
    age = build.age
    covariates = build.covariates
    return InputSignature(
        seqn[indices], np.asarray(build.values21, dtype=np.float64)[indices],
        np.asarray(build.observed21, dtype=bool)[indices],
        np.asarray(age[0], dtype=np.float64)[indices],
        np.asarray(age[1], dtype=np.float64)[indices],
        np.asarray(age[2], dtype=np.float64)[indices],
        np.asarray(age[3], dtype=np.int64)[indices],
        np.asarray(age[4], dtype=bool)[indices],
        tuple(np.asarray(covariates[name])[indices] for name in
              ("female", "race", "education", "pir", "smoking")),
    )


def _physiology_invariance(tables: dict[str, PairedTable]) -> tuple[bool, bool]:
    try:
        original = _input_signature(tables, "original")
        corrected = _input_signature(tables, "corrected")
        if len(original.seqn) == 0 or len(corrected.seqn) == 0:
            return False, False
        return True, _same_input_signature(original, corrected)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return False, False


def _analyze(tables: dict[str, PairedTable], source_hashes_unchanged: bool) -> dict:
    paired = (type(tables) is dict and set(tables) == set(PARSED_KEYS)
              and all(type(tables[key]) is PairedTable
                      and tables[key].columns == SOURCE_COLUMNS[key]
                      and _projection_agrees(tables[key]) for key in PARSED_KEYS))
    attribution = bool(paired and source_hashes_unchanged
                       and _gate_failure_attribution(tables))
    established, unchanged = _physiology_invariance(tables)
    return {
        "zero_word_failure_attribution": attribution,
        "physiology_input_invariance_established": established,
        "physiology_inputs_unchanged": bool(unchanged),
        "source_hashes_unchanged": bool(source_hashes_unchanged),
        "paired_projection_agreement_outside_literal_zero_words": bool(paired),
    }


def _protocol(binding: dict) -> dict:
    return {
        "schema": SCHEMA + "-protocol",
        "status": "frozen_before_source_projection",
        "scope": "paired_parser_diagnostic_only",
        "attempt2_binding": binding,
        "gate_fields": {
            "demo_g": ["RIDAGEYR"],
            "aux_g": list(adapter.AUXU_INITIAL_FIELDS),
        },
        "source_parse_columns": {key: list(SOURCE_COLUMNS[key]) for key in PARSED_KEYS},
        "hash_only_source_keys": [key for key in SOURCE_KEYS if key not in PARSED_KEYS],
        "one_projection_pass": True,
        "installed_parser_is_original_view": True,
        "zero_only_corrected_view": True,
        "exact_ibm_reference_for_gate_fields": True,
        "physiology_domain": "corrected_reported_age_40_through_69",
        "model_or_effect_analysis": False,
        **FLAGS,
    }


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "scope", "attempt2_binding", "gate_fields",
        "source_parse_columns", "hash_only_source_keys", "one_projection_pass",
        "installed_parser_is_original_view", "zero_only_corrected_view",
        "exact_ibm_reference_for_gate_fields", "physiology_domain",
        "model_or_effect_analysis", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["scope"] == "paired_parser_diagnostic_only"
            and value["gate_fields"] == {
                "demo_g": ["RIDAGEYR"],
                "aux_g": list(adapter.AUXU_INITIAL_FIELDS)}
            and value["source_parse_columns"] == {
                key: list(SOURCE_COLUMNS[key]) for key in PARSED_KEYS}
            and value["hash_only_source_keys"] == [
                key for key in SOURCE_KEYS if key not in PARSED_KEYS]
            and value["one_projection_pass"] is True
            and value["installed_parser_is_original_view"] is True
            and value["zero_only_corrected_view"] is True
            and value["exact_ibm_reference_for_gate_fields"] is True
            and value["physiology_domain"] == "corrected_reported_age_40_through_69"
            and value["model_or_effect_analysis"] is False
            and all(value[key] is expected for key, expected in FLAGS.items()))


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    require(not pending.exists() and not pending.is_symlink())
    _write_json(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    current = OUT / "progress.json"
    if current.exists() or current.is_symlink():
        _regular(current)
    os.replace(pending, current)


def _write_completed_exclusive(protocol_sha: str, completed: dict) -> None:
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == {"protocol.json", "progress.json"}
            and all(not path.is_symlink() for path in OUT.iterdir()))
    protocol_path = OUT / "protocol.json"
    progress_path = OUT / "progress.json"
    _regular(protocol_path)
    _regular(progress_path)
    require(_sha(protocol_path) == protocol_sha
            and _read_json(progress_path) == {
                "schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    _write_json(OUT / "completed.json", completed)
    require({path.name for path in OUT.iterdir()} == {
        "protocol.json", "progress.json", "completed.json"}
        and all(not path.is_symlink() for path in OUT.iterdir()))
    _regular(OUT / "completed.json")
    require(OUT.stat().st_mode & 0o777 == 0o700
            and all(path.stat().st_mode & 0o777 == 0o600 for path in OUT.iterdir()))


def _safe_trace(error: BaseException) -> list[dict]:
    allowed = {}
    for name, path in _diagnostic_code_paths().items():
        try:
            resolved = path.resolve()
        except OSError:
            continue
        allowed[resolved] = name
    for name, path in _d2r_code_paths().items():
        try:
            allowed[path.resolve()] = f"d2r/{name}"
        except OSError:
            continue
    result = []
    seen = set()
    current = error
    depth = 0
    while current is not None and id(current) not in seen and depth < 8:
        seen.add(id(current))
        trace = current.__traceback__
        while trace is not None and len(result) < 16:
            path = Path(trace.tb_frame.f_code.co_filename).resolve()
            module = allowed.get(path)
            if module is not None:
                result.append({"module": module, "line": int(trace.tb_lineno),
                               "exception_depth": depth})
            trace = trace.tb_next
        if len(result) >= 16:
            break
        current = current.__cause__ if current.__cause__ is not None else current.__context__
        depth += 1
    return result


def _failure(error: BaseException, phase: str) -> None:
    if not OUT.is_dir() or OUT.is_symlink() or (OUT / "completed.json").exists():
        return
    path = OUT / "failure.json"
    if path.exists() or path.is_symlink():
        return
    category = type(error).__name__
    trace = _safe_trace(error)
    _write_json(path, {
        "schema": SCHEMA + "-failure",
        "status": "closed_technical_failure",
        "phase": phase if phase in PHASES else "authentication",
        "error_class": category if category in ERROR_CLASSES else "other",
        "code_site": trace[-1] if trace else None,
        "safe_code_trace": trace,
        **FLAGS,
    })


def _completed(protocol: dict, protocol_sha: str, result: dict) -> dict:
    expected_result_keys = {
        "zero_word_failure_attribution", "physiology_input_invariance_established",
        "physiology_inputs_unchanged", "source_hashes_unchanged",
        "paired_projection_agreement_outside_literal_zero_words",
    }
    require(type(result) is dict and set(result) == expected_result_keys
            and all(type(value) is bool for value in result.values()))
    return {
        "schema": SCHEMA + "-completed",
        "status": "diagnostic_completed_pending_review",
        "protocol_sha256": protocol_sha,
        "attempt2_receipt_sha256": dict(
            protocol["attempt2_binding"]["attempt2_receipt_sha256"]),
        "attempt1_receipt_sha256": dict(
            protocol["attempt2_binding"]["attempt1_receipt_sha256"]),
        "acquisition_receipt_sha256": dict(
            protocol["attempt2_binding"]["acquisition_receipt_sha256"]),
        **result,
        **FLAGS,
    }


def _run_after_main_review_locked() -> dict:
    require(DIAGNOSTIC_EXECUTION_ADMITTED is True and not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    OUT.chmod(0o700)
    require(OUT.stat().st_mode & 0o777 == 0o700)
    phase = "authentication"
    try:
        _progress(phase)
        binding, parser = _metadata_binding()
        protocol = _protocol(binding)
        _validate_protocol(protocol)
        _write_json(OUT / "protocol.json", protocol)
        protocol_sha = _sha(OUT / "protocol.json")

        phase = "source_hash_before"
        _progress(phase)
        before = _source_hashes(binding)
        expected = {key: SOURCE_COMMITMENTS[key] for key in SOURCE_KEYS}
        require(before == expected)

        phase = "single_projection"
        _progress(phase)
        tables = {}
        for key in PARSED_KEYS:
            item = binding["source_files"][key]
            tables[key] = _open_table(Path(item["path"]), SOURCE_COLUMNS[key], parser)

        phase = "paired_checks"
        _progress(phase)
        for key in PARSED_KEYS:
            require(_projection_agrees(tables[key]))

        phase = "input_invariance"
        _progress(phase)
        result = _analyze(tables, source_hashes_unchanged=True)

        phase = "source_hash_after"
        _progress(phase)
        after = _source_hashes(binding)
        require(_source_hashes_match(before, after, expected))
        binding_after, _parser_after = _metadata_binding()
        require(binding_after == binding)
        require(result["source_hashes_unchanged"] is True)
        completed = _completed(protocol, protocol_sha, result)

        phase = "completed"
        _progress(phase)
        _write_completed_exclusive(protocol_sha, completed)
        return {key: value for key, value in completed.items()
                if key not in ("schema", "protocol_sha256", "attempt1_receipt_sha256",
                               "attempt2_receipt_sha256", "acquisition_receipt_sha256")}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(error, phase)
        raise ValueError(ERROR) from None


def _shared_quiet_lock():
    from run_bran_fatigue_grip_source_d79 import _locked_quiet
    return _locked_quiet()


def run_after_main_review() -> dict:
    require(DIAGNOSTIC_EXECUTION_ADMITTED is True)
    with _shared_quiet_lock():
        return _run_after_main_review_locked()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose", action="store_true",
                        help="run only after separate local admission")
    args = parser.parse_args(argv)
    if not args.diagnose or DIAGNOSTIC_EXECUTION_ADMITTED is not True:
        print(json.dumps({"status": "not_admitted", **FLAGS}, sort_keys=True,
                         allow_nan=False))
        return 2
    try:
        result = run_after_main_review()
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if isinstance(error, ValueError) and error.args == ("d79_lock_held",):
            print(json.dumps({"status": "busy_no_execution", **FLAGS}, sort_keys=True,
                             allow_nan=False))
            return 2
        print(json.dumps({"status": "failed", "error_code": ERROR, **FLAGS},
                         sort_keys=True, allow_nan=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())



