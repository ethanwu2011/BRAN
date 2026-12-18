"""Second D119 source run for recorded hearing thresholds in NHANES 2011 to 2012 (cycle G).

The first run (BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT1) stopped with a ValueError in
its first projection. This run checks the saved records and code hashes of that run and
uses bran_recorded_hearing_source_d119_v2, which treats a non-integer age as unknown
instead of raising an error. Otherwise it matches the first runner. Run with
--qualify-after-main-review, or with --audit-saved to recheck the saved outputs.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from types import MappingProxyType

import numpy as np

import bran_recorded_hearing_source_d119_v2 as adapter


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT2"
AUDIT = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT2_AUDIT"
CACHE = OUT / "private_carrier.npz"
ORIGINAL_FAILURE = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT1/failure.json"
ORIGINAL_PROTOCOL = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT1/protocol.json"
ORIGINAL_PROGRESS = ROOT / "BRAN_RECORDED_HEARING_SOURCE_D119_ATTEMPT1/progress.json"
ORIGINAL_FAILURE_SHA256 = "f066e664a9edba516c33bf7b51966f39caf61800baeeffc22205be28dd40f735"
ORIGINAL_PROTOCOL_SHA256 = "c5e1c934efaa8aa97900af354c13fe667c1d826677440aeff181c0a8021eaedc"
ORIGINAL_PROGRESS_SHA256 = "56a566a736c4584a2467db344663586d0416dd7bf738179db2a49aaafe7e1205"
ORIGINAL_CODE_SHA256 = {
    "bran_recorded_hearing_source_d119.py":
        "a4afb2cd0e46d5fe5bc995702f8cbb901eaef0ad7260676b449708cc60185f38",
    "run_bran_recorded_hearing_source_d119.py":
        "3deb0136bda50f66f4332f30033fa18873a2b108ba1279815c6d172f6e360ee6",
}
CONTRACT = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D119_RECORDED_HEARING_CONTRACT.txt"
HEARING_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/HEARING_G_RECORDED_THRESHOLD_FIELDS_2026-10-20.txt"
PRESSURE_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/BPX_G_RECORDED_PRESSURE_FIELDS_2026-10-20.txt"
CLARIFICATION_NOTE = ROOT / "BRAN_CLINICAL_DISCOVERY_2026-10-06/D119_PREACCESS_IMPLEMENTATION_CLARIFICATIONS.txt"
CONTRACT_SHA256 = "5cb0872810582d49438ed77cd49ef0a3ebc71b81a8b048cf97d1c9bf5eed6ea1"
HEARING_NOTE_SHA256 = "5825abd4d6c185b02702b4b2879d6f8a2cbeb7ac3b91875cd0e877a6a1d14f90"
PRESSURE_NOTE_SHA256 = "d6ff344fac2135d09aa37ba9d3ef758e3ecacb923d7a10cbd4ab01d974d75f33"
CLARIFICATION_NOTE_SHA256 = "78cf214e10adb7a93c47122210f45c5a2187b4204b3ec874274df076cf0a9a13"
SOURCE_EXECUTION_ADMITTED = True
ACQ_DIR = ROOT / "private_artifacts/nhanes_hearing_d119_source_attempt1"
ACQ_CODE = ROOT / "acquire_bran_recorded_hearing_d119.py"
ACQ_SCHEMA = "bran-recorded-hearing-d119-public-acquisition-v1"
ACQ_SOURCE_URLS = {
    "aux_g": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/AUX_G.xpt",
    "auq_g": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/AUQ_G.xpt",
    "bpx_g": "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/BPX_G.xpt",
}
D2R_DIR = ROOT / "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis"
D2R_OUT = D2R_DIR / "EXECUTE_ATTEMPT3"
D2R_PROTOCOL_SHA256 = "d728769bf78b53b542ba32d4929817992f0a4ccf3a2e640121b9f444853ebcfe"
D2R_AGGREGATE_SHA256 = "aad5fd29c523460868ab39bff7aa7ffbce33d6e1391be9e0d8ddcdfa205bc8b4"
D89_DIR = ROOT / "BRAN_COGNITIVE_SOURCE_D89_ATTEMPT1"
D89_AUDIT_DIR = ROOT / "BRAN_COGNITIVE_SOURCE_D89_ATTEMPT1_AUDIT"
D96_DIR = ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1"
D96_AUDIT_DIR = ROOT / "BRAN_OGTT_SOURCE_D96_ATTEMPT1_AUDIT"
PRIOR_RECEIPT_PINS = {
    "d89_protocol": "ed3a9567ade5134a22003119a51b6699764cba03359b58643cf938093c6685a8",
    "d89_aggregate": "1d7361a132928109fe7497ad040b15340547b1320bb6557f6b1eb3f022e5da4e",
    "d89_completed": "74432ccf43521d2b92ae9a21792d351195ce91e3e01a8ddf5c057bdf1c24c716",
    "d89_audit": "e3f211e1448bfb8df53f0712f2ad14db93825ea1a330f11ea84da5d486e58ec1",
    "d96_protocol": "0ada1966e06301736ba4e5665a00c342a10cd4de37d2c20bf581fd2628a17527",
    "d96_aggregate": "20ee31027c6e3238e106eb6b1a55f64403b056dbc3f1e926f61396c4c336800b",
    "d96_completed": "f5315b829fb920ffe0c58e406ab4c207c6da23f580ae595c51d65db5faf0f34b",
    "d96_audit": "e263c2bfe6ff43ea16e8d8e883f04adb046929caaaab551bd7121364879c21c3",
}
OLD_SOURCE_SPECS = {
    "demo_g": {"path": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/DEMO_G.xpt",
               "sha256": "eaf0525d1952626885af3e935415a1f66ad62c18698080e7354789c125af252d",
               "lineage": "d89_d2r_snapshot"},
    "cbc_g": {"path": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/CBC_G.xpt",
              "sha256": "f5fd08c8f7564d73429579620f3dab4aec48cfdb0a908e450c0ea849d80589c0",
              "lineage": "d89_d2r_snapshot"},
    "biopro_g": {"path": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/BIOPRO_G.xpt",
                  "sha256": "8c3a0b1bea79ff79c5600ad6a76c4206a7d689479f94ae81da6360058eda5d05",
                  "lineage": "d89_d2r_snapshot"},
    "smq_g": {"path": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/SMQ_G.xpt",
              "sha256": "69f2375f036a815082b1e97110e79c505b91e0985c61696f8eaacf94828115dc",
              "lineage": "d89_d2r_snapshot"},
    "ghb_g": {"path": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/GHB_G.xpt",
               "sha256": "8ff7cc95461fdfd47d2c9640b944a2bcd45926a3c0e64c98a09a4cef6c0f88d7",
               "lineage": "d96_local_snapshot"},
    "bmx_g": {"path": "$BRAN_DATA_HOME/nhanes-uv/raw/2011-2012/BMX_G.xpt",
               "sha256": "4814bfc3047ed400b9d43d285f8c3ea7c940ac6489404a9b699579715d158ec3",
               "lineage": "d96_local_snapshot"},
}
OLD_SOURCE_URLS = {
    key: f"https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles/{key.split('_')[0].upper()}_G.xpt"
    for key in OLD_SOURCE_SPECS
}
SOURCE_SCHEMA = adapter.SCHEMA
SOURCE_SCHEMA_SHA256 = adapter.SOURCE_SCHEMA_SHA256
SCHEMA = "bran-recorded-hearing-source-d119-run-v2"
ERROR = "bran_recorded_hearing_source_d119_failed"
FLAGS = {
    "patient_content_emitted": False,
    "model_or_checkpoint_loaded": False,
    "state_or_profile_inference_performed": False,
    "clinical_effects_performed": False,
    "old_study_rerun_or_audited": False,
}
PHASES = ("authentication", "first_projection", "between_pass_authentication",
          "second_projection", "private_replay", "cache_write", "post_authentication",
          "completed")
ERROR_CLASSES = frozenset({"ValueError", "TypeError", "KeyError", "OSError",
                           "PermissionError", "RuntimeError", "MemoryError",
                           "FileNotFoundError", "UnicodeError", "AssertionError",
                           "ImportError", "IndexError", "OverflowError", "AttributeError"})
MIN_BYTES = 640
MAX_BYTES = 20_000_000


_PROJECT_CLOSURE = (
    "bran_clinical_chemistry_semantics_v1.py",
    "bran_clinical_semantics_v1.py",
    "bran_clinical_snapshot_v1.py",
    "bran_nhanes_chemistry_binding_v1.py",
    "bran_nhanes_chemistry_observation_v2.py",
    "bran_nhanes_joint_labs_v1.py",
    "bran_nhanes_source_reader_v1.py",
    "bran_nhanes_v5_subtype_bridge_v1.py",
    "bran_nhanes_header_extension_v1.py",
    "bran_six_source_schema_preflight_v1.py",
)
_ROOT_CODE = (
    "acquire_bran_recorded_hearing_d119.py",
    "audit_bran_nhanes_subtype_headers_v1.py",
    "bran_clinical_chemistry_semantics_v1.py",
    "bran_clinical_semantics_v1.py",
    "bran_clinical_snapshot_v1.py",
    "bran_nhanes_chemistry_binding_v1.py",
    "bran_nhanes_chemistry_observation_v2.py",
    "bran_nhanes_header_extension_v1.py",
    "bran_nhanes_joint_labs_v1.py",
    "bran_nhanes_source_reader_v1.py",
    "bran_nhanes_v5_subtype_bridge_v1.py",
    "bran_recorded_hearing_source_d119.py",
    "bran_recorded_hearing_source_d119_v2.py",
    "bran_six_source_schema_preflight_v1.py",
    "run_bran_multisource_retinal_features_v2.py",
    "run_bran_fatigue_grip_source_d79.py",
    "run_bran_recorded_hearing_source_d119.py",
    "run_bran_recorded_hearing_source_d119_v2.py",
    "tests/test_acquire_bran_recorded_hearing_d119.py",
    "tests/test_bran_recorded_hearing_source_d119.py",
    "tests/test_run_bran_recorded_hearing_source_d119.py",
    "tests/test_bran_recorded_hearing_source_d119_v2.py",
    "tests/test_run_bran_recorded_hearing_source_d119_v2.py",
)
CODE_PATHS = {name: ROOT / name for name in _ROOT_CODE}
CODE_PATHS["d2r/d2r_nhanes.py"] = D2R_DIR / "d2r_nhanes.py"
CODE_PATHS["d2r/d2r_kernel.py"] = D2R_DIR / "d2r_kernel.py"
for _name in _PROJECT_CLOSURE:
    CODE_PATHS[f"d2r-project/{_name}"] = ROOT / _name
CODE = tuple(sorted(CODE_PATHS))
_CACHE_EFFECT_KEYS = (
    "seqn", "cycle", "values21", "observed21", "age_value", "age_lower", "age_upper",
    "age_kind", "age_eligible", "age_years", "age_spline4", "female", "race",
    "education", "pir", "smoking", "observed_fraction19", "hba1c_percent",
    "hba1c_observed", "bmi_kg_m2", "bmi_observed", "mean_systolic_mmhg",
    "systolic_observed", "noise_categories", "noise_missing", "noise_row_present",
    "speech_band_mean_dbhl", "higher_band_mean_dbhl", "higher_minus_speech_dbhl",
    "hearing_domain", "eligible", "weight", "design_index", "roster_seqn",
    "roster_cycle", "roster_weight", "roster_stratum", "roster_psu", "combined_support",
)
CACHE_KEYS = frozenset((*_CACHE_EFFECT_KEYS, "auxu_initial", "auxr_retest", "auaexsts",
                        "field_names", "source_schema_sha256", "source_contract_sha256"))


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _regular(path: Path) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _sha(path: Path) -> str:
    import hashlib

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


def _saved_code_path(name: str) -> Path:
    require(type(name) is str and name in CODE_PATHS)
    path = CODE_PATHS[name]
    require(not path.is_symlink() and path.resolve().is_relative_to(ROOT.resolve()))
    return path


def _code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        path = _saved_code_path(name)
        _regular(path)
        result[name] = _sha(path)
    return result


def _original_attempt_binding() -> dict:
    folder = ORIGINAL_FAILURE.parent
    require(folder.is_dir() and not folder.is_symlink()
            and {path.name for path in folder.iterdir()} == {
                "failure.json", "progress.json", "protocol.json"}
            and not (folder / CACHE.name).exists())
    for path in (ORIGINAL_FAILURE, ORIGINAL_PROTOCOL, ORIGINAL_PROGRESS):
        _regular(path)
    require(_sha(ORIGINAL_FAILURE) == ORIGINAL_FAILURE_SHA256
            and _sha(ORIGINAL_PROTOCOL) == ORIGINAL_PROTOCOL_SHA256
            and _sha(ORIGINAL_PROGRESS) == ORIGINAL_PROGRESS_SHA256)
    failure = _read(ORIGINAL_FAILURE)
    require(failure.get("schema") == "bran-recorded-hearing-source-d119-run-v1-failure"
            and failure.get("status") == "closed_technical_failure"
            and failure.get("phase") == "first_projection"
            and failure.get("error_class") == "ValueError"
            and failure.get("patient_content_emitted") is False
            and failure.get("model_or_checkpoint_loaded") is False
            and failure.get("state_or_profile_inference_performed") is False
            and failure.get("clinical_effects_performed") is False)
    protocol = _read(ORIGINAL_PROTOCOL)
    source_files = protocol.get("source_files")
    acquisition_pins = protocol.get("acquisition_receipt_sha256")
    require(protocol.get("schema") == "bran-recorded-hearing-source-d119-run-v1-protocol"
            and protocol.get("status") == "frozen_before_source_projection"
            and protocol.get("source_contract_sha256") == CONTRACT_SHA256
            and type(source_files) is dict and set(source_files) == set(adapter.TABLE_KEYS)
            and type(acquisition_pins) is dict
            and set(acquisition_pins) == {"acquisition_receipt.json", "completed.json"}
            and all(_hex(value) for value in acquisition_pins.values()))
    for name, digest in ORIGINAL_CODE_SHA256.items():
        path = ROOT / name
        _regular(path)
        require(_sha(path) == digest)
    return {
        "failure_sha256": ORIGINAL_FAILURE_SHA256,
        "protocol_sha256": ORIGINAL_PROTOCOL_SHA256,
        "progress_sha256": ORIGINAL_PROGRESS_SHA256,
        "code_sha256": dict(ORIGINAL_CODE_SHA256),
        "source_files": source_files,
        "acquisition_receipt_sha256": acquisition_pins,
    }


def _doc_hashes() -> dict[str, str]:
    expected = ((CONTRACT, CONTRACT_SHA256), (HEARING_NOTE, HEARING_NOTE_SHA256),
                (PRESSURE_NOTE, PRESSURE_NOTE_SHA256),
                (CLARIFICATION_NOTE, CLARIFICATION_NOTE_SHA256))
    result = {}
    for path, digest in expected:
        _regular(path)
        require(_sha(path) == digest)
        if path != CONTRACT:
            result[path.relative_to(ROOT).as_posix()] = digest
    return result


def _source_urls() -> dict[str, str]:
    return {**OLD_SOURCE_URLS, **ACQ_SOURCE_URLS}


def _validate_d96_source_metadata(source_files: object) -> None:
    expected_keys = {"demo_g", "cbc_g", "biopro_g", "smq_g", "ghb_g", "bmx_g"}
    receipt_keys = {f"{component}_{cycle}" for cycle in ("f", "g")
                    for component in ("demo", "cbc", "biopro", "smq", "ghb",
                                      "bmx", "glu", "ogtt")}
    require(type(source_files) is dict and set(source_files) == receipt_keys)
    for key in sorted(expected_keys):
        expected_lineage = ("d2r_attempt3" if key in {
            "demo_g", "cbc_g", "biopro_g", "smq_g"}
            else "d96_local_new_projection")
        expected_fields = {"path", "sha256", "lineage"}
        if expected_lineage == "d96_local_new_projection":
            expected_fields.add("source_url")
        item = source_files[key]
        require(type(item) is dict and set(item) == expected_fields
                and item.get("path") == OLD_SOURCE_SPECS[key]["path"]
                and item.get("sha256") == OLD_SOURCE_SPECS[key]["sha256"]
                and item.get("lineage") == expected_lineage
                and (expected_lineage != "d96_local_new_projection"
                     or item.get("source_url") == OLD_SOURCE_URLS[key]))


def _expected_source_files(acquisition: dict) -> dict[str, dict[str, str]]:
    result = {}
    for key, item in OLD_SOURCE_SPECS.items():
        result[key] = {**item, "source_url": OLD_SOURCE_URLS[key]}
    for key, item in (("aux_g", "AUX_G.xpt"), ("auq_g", "AUQ_G.xpt"),
                      ("bpx_g", "BPX_G.xpt")):
        file_item = acquisition["files"][item]
        result[key] = {"path": str(ACQ_DIR / item), "sha256": file_item["sha256"],
                       "lineage": "d119_official_acquisition",
                       "source_url": ACQ_SOURCE_URLS[key]}
    require(set(result) == set(adapter.TABLE_KEYS))
    return result


def _acquisition_receipt(*, verify_files: bool) -> dict:
    expected_names = {"AUX_G.xpt", "AUQ_G.xpt", "BPX_G.xpt",
                      "acquisition_receipt.json", "completed.json"}
    require(ACQ_DIR.is_dir() and not ACQ_DIR.is_symlink()
            and {path.name for path in ACQ_DIR.iterdir()} == expected_names)
    for name in ("acquisition_receipt.json", "completed.json"):
        path = ACQ_DIR / name
        _regular(path)
        require(path.stat().st_mode & 0o777 == 0o600)
    _regular(ACQ_CODE)
    acquisition_code_sha = _sha(ACQ_CODE)
    receipt_path = ACQ_DIR / "acquisition_receipt.json"
    completed_path = ACQ_DIR / "completed.json"
    receipt = _read(receipt_path)
    completed = _read(completed_path)
    require(set(receipt) == {
        "schema", "files", "source_contract_sha256", "hearing_fields_note_sha256",
        "pressure_fields_note_sha256", "acquisition_code_sha256", "patient_content_emitted",
        "xport_rows_parsed", "clinical_analysis_performed"}
        and receipt["schema"] == ACQ_SCHEMA + "-receipt"
        and receipt["source_contract_sha256"] == CONTRACT_SHA256
        and receipt["hearing_fields_note_sha256"] == HEARING_NOTE_SHA256
        and receipt["pressure_fields_note_sha256"] == PRESSURE_NOTE_SHA256
        and receipt["acquisition_code_sha256"] == acquisition_code_sha
        and receipt["patient_content_emitted"] is False
        and receipt["xport_rows_parsed"] is False
        and receipt["clinical_analysis_performed"] is False
        and type(receipt["files"]) is dict and set(receipt["files"]) == {
            "AUX_G.xpt", "AUQ_G.xpt", "BPX_G.xpt"})
    for name in ("AUX_G.xpt", "AUQ_G.xpt", "BPX_G.xpt"):
        expected_url = ACQ_SOURCE_URLS[name[:-4].lower()]
        item = receipt["files"][name]
        require(type(item) is dict and set(item) == {"url", "final_url", "bytes", "sha256"}
                and item["url"] == expected_url and item["final_url"] == expected_url
                and type(item["bytes"]) is int and MIN_BYTES <= item["bytes"] <= MAX_BYTES
                and item["bytes"] % 80 == 0 and _hex(item["sha256"]))
        path = ACQ_DIR / name
        _regular(path)
        require(path.stat().st_mode & 0o777 == 0o600
                and path.stat().st_size == item["bytes"])
        if verify_files:
            require(_sha(path) == item["sha256"])
    receipt_sha = _sha(receipt_path)
    require(completed == {
        "schema": ACQ_SCHEMA + "-completed", "status": "acquired_pending_source_qualification",
        "receipt_sha256": receipt_sha, "file_count": 3, "patient_content_emitted": False,
        "xport_rows_parsed": False, "clinical_analysis_performed": False})
    return {"pins": {"acquisition_receipt.json": receipt_sha,
                     "completed.json": _sha(completed_path)},
            "files": receipt["files"], "receipt": receipt}


def _prior_source_receipts() -> dict:
    paths = {
        "d89_protocol": D89_DIR / "protocol.json",
        "d89_aggregate": D89_DIR / "aggregate.json",
        "d89_completed": D89_DIR / "completed.json",
        "d89_audit": D89_AUDIT_DIR / "audit.json",
        "d96_protocol": D96_DIR / "protocol.json",
        "d96_aggregate": D96_DIR / "aggregate.json",
        "d96_completed": D96_DIR / "completed.json",
        "d96_audit": D96_AUDIT_DIR / "audit.json",
    }
    for name, path in paths.items():
        _regular(path)
        require(_sha(path) == PRIOR_RECEIPT_PINS[name])
    d89_protocol, d89_aggregate = _read(paths["d89_protocol"]), _read(paths["d89_aggregate"])
    d89_completed, d89_audit = _read(paths["d89_completed"]), _read(paths["d89_audit"])
    d96_protocol, d96_aggregate = _read(paths["d96_protocol"]), _read(paths["d96_aggregate"])
    d96_completed, d96_audit = _read(paths["d96_completed"]), _read(paths["d96_audit"])
    require(d89_protocol.get("schema") == "bran-cognitive-source-d89-v1-protocol"
            and d89_protocol.get("status") == "frozen_before_projection"
            and d89_aggregate.get("schema") == "bran-cognitive-source-d89-v1-aggregate"
            and d89_aggregate.get("status") == "source_qualification_completed"
            and d89_aggregate.get("exact_private_replay_equal") is True
            and d89_completed.get("protocol_sha256") == PRIOR_RECEIPT_PINS["d89_protocol"]
            and d89_completed.get("aggregate_sha256") == PRIOR_RECEIPT_PINS["d89_aggregate"]
            and d89_completed.get("status") == "completed_pending_receipt_audit"
            and d89_audit.get("status") == "saved_byte_audit_passed"
            and d89_audit.get("raw_source_bytes_rehashed") is False)
    require(d96_protocol.get("schema") == "bran-ogtt-source-d96-run-v1-protocol"
            and d96_protocol.get("status") == "frozen_before_source_projection"
            and d96_aggregate.get("schema") == "bran-ogtt-source-d96-run-v1-aggregate"
            and d96_aggregate.get("status") == "source_qualification_completed"
            and d96_aggregate.get("combined_source_support") is True
            and d96_aggregate.get("exact_private_replay_equal") is True
            and d96_completed.get("protocol_sha256") == PRIOR_RECEIPT_PINS["d96_protocol"]
            and d96_completed.get("aggregate_sha256") == PRIOR_RECEIPT_PINS["d96_aggregate"]
            and d96_completed.get("status") == "completed_pending_receipt_audit"
            and d96_audit.get("status") == "saved_byte_audit_passed"
            and d96_audit.get("raw_source_bytes_rehashed") is False)
    d89_files = d89_protocol.get("source_files")
    d96_files = d96_protocol.get("source_files")
    require(type(d89_files) is dict and type(d96_files) is dict)
    for key in ("demo_g", "cbc_g", "biopro_g", "smq_g"):
        item = d89_files.get(key)
        require(type(item) is dict and item.get("path") == OLD_SOURCE_SPECS[key]["path"]
                and item.get("sha256") == OLD_SOURCE_SPECS[key]["sha256"]
                and item.get("lineage") == "f6x_d2r")
    _validate_d96_source_metadata(d96_files)
    return dict(PRIOR_RECEIPT_PINS)


def _d2r_receipt() -> dict:
    protocol_path = D2R_OUT / "protocol.json"
    aggregate_path = D2R_OUT / "aggregate.json"
    _regular(protocol_path)
    _regular(aggregate_path)
    require(_sha(protocol_path) == D2R_PROTOCOL_SHA256
            and _sha(aggregate_path) == D2R_AGGREGATE_SHA256)
    protocol, aggregate = _read(protocol_path), _read(aggregate_path)
    require(protocol.get("schema") == "bran-d2r-retina-taught-axis-v1-protocol"
            and protocol.get("status") == "frozen_before_any_computation"
            and protocol.get("mode") == "execute"
            and aggregate.get("schema") == "bran-d2r-retina-taught-axis-v1-aggregate"
            and aggregate.get("status") == "completed"
            and aggregate.get("mode") == "execute")
    auth = protocol.get("authentication_receipt")
    sources = auth.get("source_files") if type(auth) is dict else None
    require(type(sources) is dict)
    for key in ("demo_g", "cbc_g", "biopro_g", "smq_g"):
        item = sources.get(key)
        require(type(item) is dict and item.get("path") == OLD_SOURCE_SPECS[key]["path"]
                and item.get("sha256") == OLD_SOURCE_SPECS[key]["sha256"])
    code = protocol.get("code_sha256")
    require(type(code) is dict)
    binding_names = {"d2r_nhanes.py": D2R_DIR / "d2r_nhanes.py",
                     "d2r_kernel.py": D2R_DIR / "d2r_kernel.py"}
    binding_names.update({f"project/{name}": ROOT / name for name in _PROJECT_CLOSURE})
    bindings = {}
    for key, path in binding_names.items():
        expected = code.get(key)
        _regular(path)
        require(_hex(expected) and _sha(path) == expected)
        bindings[key] = expected
    return {"protocol.json": D2R_PROTOCOL_SHA256,
            "aggregate.json": D2R_AGGREGATE_SHA256,
            "code_sha256": bindings}


def _source_specs(acquisition: dict) -> dict:
    specs = _expected_source_files(acquisition)
    require(set(specs) == set(adapter.TABLE_KEYS))
    for key, item in specs.items():
        require(type(item) is dict and set(item) == {
            "path", "sha256", "lineage", "source_url"}
            and type(item["path"]) is str and _hex(item["sha256"])
            and item["source_url"] == _source_urls()[key])
    return specs


def _dependencies():
    import pandas as pd
    from pandas.io.sas import sas_xport

    sys_path = str(D2R_DIR)
    if sys_path in sys.path:
        sys.path.remove(sys_path)
    sys.path.insert(0, sys_path)
    from audit_bran_nhanes_subtype_headers_v1 import _header_types
    from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader
    import bran_nhanes_source_reader_v1 as reader

    return (pd.__version__, Path(sas_xport.__file__), reader,
            HeaderOnlyXportReader, _header_types)


def _header_numeric(path: Path, columns: tuple[str, ...], reader_cls, header_types) -> None:
    try:
        with reader_cls(path) as reader:
            types = header_types(reader)
        require(all(types.get(name) == "numeric" for name in columns))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _verify_source(specs: dict, key: str) -> None:
    item = specs[key]
    path = Path(item["path"])
    _regular(path)
    require(_sha(path) == item["sha256"])


def _authenticate(*, expected: dict | None = None) -> tuple[dict, tuple]:
    require(SOURCE_EXECUTION_ADMITTED is True)
    original_attempt = _original_attempt_binding()
    doc_hashes = _doc_hashes()
    prior_pins = _prior_source_receipts()
    d2r_pins = _d2r_receipt()
    acquisition = _acquisition_receipt(verify_files=True)
    specs = _source_specs(acquisition)
    require(acquisition["pins"] == original_attempt["acquisition_receipt_sha256"]
            and specs == original_attempt["source_files"])
    dependencies = _dependencies()
    version, parser_path, reader, header_reader, header_types = dependencies
    require(version == "3.0.3")
    _regular(parser_path)
    parser_sha = _sha(parser_path)
    for key in adapter.TABLE_KEYS:
        item = specs[key]
        _verify_source(specs, key)
        _header_numeric(Path(item["path"]), tuple(adapter.COLUMNS[key]),
                        header_reader, header_types)
        _verify_source(specs, key)
    code_hashes = _code_hashes()
    auth = {
        "original_attempt_binding": original_attempt,
        "source_contract_sha256": CONTRACT_SHA256,
        "field_notes_sha256": doc_hashes,
        "prior_receipt_sha256": prior_pins,
        "d2r_receipt_sha256": d2r_pins,
        "acquisition_receipt_sha256": acquisition["pins"],
        "source_files": specs,
        "header_numeric_checks": {key: True for key in sorted(specs)},
        "parser_binding": {"pandas_version": version, "pandas_xport_sha256": parser_sha},
        "source_schema_sha256": SOURCE_SCHEMA_SHA256,
        "code_sha256": code_hashes,
    }
    if expected is not None:
        require(auth == expected)
    return auth, (reader, header_reader, header_types)


def _protocol(auth: dict) -> dict:
    return {"schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
            "support_policy": "one_combined_boolean_only",
            "cache_schema": "numeric_or_unicode_npz_allow_pickle_false",
            **auth, **FLAGS}


def _validate_protocol(value: dict) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "support_policy", "cache_schema", "original_attempt_binding",
        "source_contract_sha256",
        "field_notes_sha256", "prior_receipt_sha256", "d2r_receipt_sha256",
        "acquisition_receipt_sha256", "source_files", "header_numeric_checks",
        "parser_binding", "source_schema_sha256", "code_sha256", *FLAGS})
    require(value["schema"] == SCHEMA + "-protocol"
            and value["status"] == "frozen_before_source_projection"
            and value["support_policy"] == "one_combined_boolean_only"
            and value["cache_schema"] == "numeric_or_unicode_npz_allow_pickle_false"
            and type(value["original_attempt_binding"]) is dict
            and set(value["original_attempt_binding"]) == {
                "failure_sha256", "protocol_sha256", "progress_sha256", "code_sha256",
                "source_files", "acquisition_receipt_sha256"}
            and value["original_attempt_binding"]["failure_sha256"] == ORIGINAL_FAILURE_SHA256
            and value["original_attempt_binding"]["protocol_sha256"] == ORIGINAL_PROTOCOL_SHA256
            and value["original_attempt_binding"]["progress_sha256"] == ORIGINAL_PROGRESS_SHA256
            and value["original_attempt_binding"]["code_sha256"] == ORIGINAL_CODE_SHA256
            and value["original_attempt_binding"]["source_files"] == value["source_files"]
            and value["original_attempt_binding"]["acquisition_receipt_sha256"]
                == value["acquisition_receipt_sha256"]
            and value["source_contract_sha256"] == CONTRACT_SHA256
            and value["field_notes_sha256"] == {
                HEARING_NOTE.relative_to(ROOT).as_posix(): HEARING_NOTE_SHA256,
                PRESSURE_NOTE.relative_to(ROOT).as_posix(): PRESSURE_NOTE_SHA256,
                CLARIFICATION_NOTE.relative_to(ROOT).as_posix(): CLARIFICATION_NOTE_SHA256}
            and value["prior_receipt_sha256"] == PRIOR_RECEIPT_PINS
            and value["d2r_receipt_sha256"]["protocol.json"] == D2R_PROTOCOL_SHA256
            and value["d2r_receipt_sha256"]["aggregate.json"] == D2R_AGGREGATE_SHA256
            and type(value["acquisition_receipt_sha256"]) is dict
            and set(value["acquisition_receipt_sha256"]) == {
                "acquisition_receipt.json", "completed.json"}
            and all(_hex(digest) for digest in value["acquisition_receipt_sha256"].values())
            and type(value["source_files"]) is dict
            and set(value["source_files"]) == set(adapter.TABLE_KEYS)
            and value["header_numeric_checks"] == {
                key: True for key in sorted(adapter.TABLE_KEYS)}
            and type(value["parser_binding"]) is dict
            and set(value["parser_binding"]) == {"pandas_version", "pandas_xport_sha256"}
            and value["parser_binding"]["pandas_version"] == "3.0.3"
            and _hex(value["parser_binding"]["pandas_xport_sha256"])
            and value["source_schema_sha256"] == SOURCE_SCHEMA_SHA256
            and type(value["code_sha256"]) is dict and set(value["code_sha256"]) == set(CODE)
            and all(_hex(digest) for digest in value["code_sha256"].values())
            and all(value[key] is expected for key, expected in FLAGS.items()))
    for key, item in value["source_files"].items():
        expected_lineage = (OLD_SOURCE_SPECS[key]["lineage"] if key in OLD_SOURCE_SPECS
                            else "d119_official_acquisition")
        require(type(item) is dict and set(item) == {
            "path", "sha256", "lineage", "source_url"}
            and item["path"] == (OLD_SOURCE_SPECS[key]["path"] if key in OLD_SOURCE_SPECS
                                 else str(ACQ_DIR / f"{key[:-2].upper()}_G.xpt"))
            and item["sha256"] == (OLD_SOURCE_SPECS[key]["sha256"] if key in OLD_SOURCE_SPECS
                                   else item["sha256"])
            and _hex(item["sha256"]) and item["lineage"] == expected_lineage
            and item["source_url"] == _source_urls()[key])
    require(type(value["d2r_receipt_sha256"]) is dict
            and set(value["d2r_receipt_sha256"]) == {
                "protocol.json", "aggregate.json", "code_sha256"}
            and type(value["d2r_receipt_sha256"]["code_sha256"]) is dict)


def _safe_trace(error: BaseException) -> list[dict]:
    allowed = {}
    for name in CODE:
        path = _saved_code_path(name).resolve()
        previous = allowed.get(path)
        if previous is None or (name.count("/"), len(name), name) < (
                previous.count("/"), len(previous), previous):
            allowed[path] = name
    result = []
    seen = set()
    current = error
    exception_depth = 0
    while current is not None and id(current) not in seen and exception_depth < 8:
        seen.add(id(current))
        trace = current.__traceback__
        while trace is not None and len(result) < 16:
            path = Path(trace.tb_frame.f_code.co_filename).resolve()
            module = allowed.get(path)
            if module is not None:
                result.append({"module": module, "line": int(trace.tb_lineno),
                               "exception_depth": exception_depth})
            trace = trace.tb_next
        if len(result) >= 16:
            break
        current = current.__cause__ if current.__cause__ is not None else current.__context__
        exception_depth += 1
    return result


def _failure(folder: Path, phase: str, error: BaseException, *, audit: bool = False) -> None:
    terminal = folder / ("audit.json" if audit else "completed.json")
    failure = folder / "failure.json"
    if folder.is_dir() and not terminal.exists() and not failure.exists():
        category = type(error).__name__
        trace = _safe_trace(error)
        _write(failure, {
            "schema": SCHEMA + ("-audit-failure" if audit else "-failure"),
            "status": "closed_receipt_audit_failure" if audit else "closed_technical_failure",
            "phase": phase if phase in PHASES else "authentication",
            "error_class": category if category in ERROR_CLASSES else "other",
            "code_site": trace[-1] if trace else None, "safe_code_trace": trace, **FLAGS})


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir() and not OUT.is_symlink())
    pending = OUT / "progress.next.json"
    if pending.exists() or pending.is_symlink():
        raise ValueError(ERROR) from None
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    current = OUT / "progress.json"
    if current.exists() or current.is_symlink():
        _regular(current)
    os.replace(pending, current)


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePass:
    report: dict
    projection: object

    def __repr__(self):
        return "<D119 private source pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def _project(auth: dict, dependencies: tuple) -> PrivatePass:
    reader, _header_reader, _header_types = dependencies
    specs = auth["source_files"]
    tables = {}
    for key in adapter.TABLE_KEYS:
        _verify_source(specs, key)
        rows = list(reader.iter_xport_projection(
            Path(specs[key]["path"]), tuple(adapter.COLUMNS[key]),
            max_rows=adapter.MAX_ROWS_PER_TABLE))
        _verify_source(specs, key)
        tables[key] = rows
    report, private = adapter.project_tables(tables)
    adapter.validate_report(report)
    adapter.validate_private(private)
    return PrivatePass(report, private)


def _private_equal(left: PrivatePass, right: PrivatePass) -> bool:
    return (type(left) is PrivatePass and type(right) is PrivatePass
            and left.report == right.report
            and adapter.private_equal(left.projection, right.projection))


def _cache_arrays(private: object) -> dict[str, np.ndarray]:
    adapter.validate_private(private)
    result = {key: np.asarray(value) for key, value in adapter.effect_arrays(private).items()}
    result.update({
        "auxu_initial": np.asarray(private.auxu_initial),
        "auxr_retest": np.asarray(private.auxr_retest),
        "auaexsts": np.asarray(private.auaexsts),
        "field_names": np.asarray(adapter.FIELDS, dtype=np.str_),
        "source_schema_sha256": np.asarray(SOURCE_SCHEMA_SHA256, dtype=np.str_),
        "source_contract_sha256": np.asarray(CONTRACT_SHA256, dtype=np.str_),
    })
    require(set(result) == set(CACHE_KEYS))
    for key, value in result.items():
        require(isinstance(value, np.ndarray) and value.dtype.kind in "biufSU")
    return result


def _write_cache(private: object) -> str:
    arrays = _cache_arrays(private)
    require(CACHE.parent == OUT and OUT.is_dir() and not CACHE.exists() and not CACHE.is_symlink())
    descriptor = os.open(CACHE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    _regular(CACHE)
    require(CACHE.stat().st_mode & 0o777 == 0o600)
    return _sha(CACHE)


def run_after_main_review() -> dict:
    require(SOURCE_EXECUTION_ADMITTED is True and not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = "authentication"
    try:
        _progress(phase)
        auth, dependencies = _authenticate()
        protocol = _protocol(auth)
        _validate_protocol(protocol)
        _write(OUT / "protocol.json", protocol)
        protocol_sha = _sha(OUT / "protocol.json")
        phase = "first_projection"
        _progress(phase)
        first = _project(auth, dependencies)
        phase = "between_pass_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_sha(OUT / "protocol.json") == protocol_sha)
        phase = "second_projection"
        _progress(phase)
        second = _project(auth, dependencies)
        phase = "private_replay"
        _progress(phase)
        require(_private_equal(first, second))
        phase = "cache_write"
        _progress(phase)
        cache_sha = _write_cache(first.projection)
        phase = "post_authentication"
        _progress(phase)
        _authenticate(expected=auth)
        require(_sha(OUT / "protocol.json") == protocol_sha
                and _sha(CACHE) == cache_sha)
        report = first.report
        adapter.validate_report(report)
        aggregate = {
            "schema": SCHEMA + "-aggregate",
            "status": "source_qualification_completed",
            "protocol_sha256": protocol_sha,
            "combined_source_support": report["combined_support"],
            "exact_private_replay_equal": True,
            "private_cache_sha256": cache_sha,
            "private_cache_written": True,
            **FLAGS,
        }
        require(type(aggregate["combined_source_support"]) is bool)
        _write(OUT / "aggregate.json", aggregate)
        phase = "completed"
        _progress(phase)
        _write(OUT / "completed.json", {
            "schema": SCHEMA + "-completed", "status": "completed_pending_saved_audit",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _sha(OUT / "aggregate.json"),
            "progress_sha256": _sha(OUT / "progress.json"),
            "private_cache_sha256": cache_sha, "private_cache_written": True, **FLAGS})
        return {"status": "completed_pending_saved_audit",
                "combined_source_support": aggregate["combined_source_support"],
                "private_cache_written": True, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(OUT, phase, error)
        raise ValueError(ERROR) from None


def _source_receipt_bindings() -> dict:
    original_attempt = _original_attempt_binding()
    prior = _prior_source_receipts()
    d2r = _d2r_receipt()
    acquisition = _acquisition_receipt(verify_files=False)
    specs = _source_specs(acquisition)
    require(acquisition["pins"] == original_attempt["acquisition_receipt_sha256"]
            and specs == original_attempt["source_files"])
    return {"original_attempt_binding": original_attempt,
            "prior_receipt_sha256": prior, "d2r_receipt_sha256": d2r,
            "acquisition_receipt_sha256": acquisition["pins"],
            "source_files": specs}


def _saved_audit_expected() -> dict:
    expected_members = {"protocol.json", "aggregate.json", "progress.json",
                        "completed.json", CACHE.name}
    require(OUT.is_dir() and not OUT.is_symlink()
            and {path.name for path in OUT.iterdir()} == expected_members)
    docs = _doc_hashes()
    protocol_path, aggregate_path = OUT / "protocol.json", OUT / "aggregate.json"
    progress_path, completed_path = OUT / "progress.json", OUT / "completed.json"
    for path in (protocol_path, aggregate_path, progress_path, completed_path, CACHE):
        _regular(path)
    protocol = _read(protocol_path)
    _validate_protocol(protocol)
    bindings = _source_receipt_bindings()
    require(protocol["original_attempt_binding"] == bindings["original_attempt_binding"]
        and protocol["field_notes_sha256"] == {
        HEARING_NOTE.relative_to(ROOT).as_posix(): HEARING_NOTE_SHA256,
        PRESSURE_NOTE.relative_to(ROOT).as_posix(): PRESSURE_NOTE_SHA256,
        CLARIFICATION_NOTE.relative_to(ROOT).as_posix(): CLARIFICATION_NOTE_SHA256}
        and protocol["prior_receipt_sha256"] == bindings["prior_receipt_sha256"]
        and protocol["d2r_receipt_sha256"] == bindings["d2r_receipt_sha256"]
        and protocol["acquisition_receipt_sha256"] == bindings["acquisition_receipt_sha256"]
        and protocol["source_files"] == bindings["source_files"]
        and protocol["code_sha256"] == _code_hashes())
    protocol_sha = _sha(protocol_path)
    aggregate = _read(aggregate_path)
    cache_sha = _sha(CACHE)
    require(CACHE.stat().st_mode & 0o777 == 0o600
            and set(aggregate) == {
                "schema", "status", "protocol_sha256", "combined_source_support",
                "exact_private_replay_equal", "private_cache_sha256", "private_cache_written",
                *FLAGS}
            and aggregate["schema"] == SCHEMA + "-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["protocol_sha256"] == protocol_sha
            and type(aggregate["combined_source_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True
            and aggregate["private_cache_sha256"] == cache_sha
            and aggregate["private_cache_written"] is True
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    progress = _read(progress_path)
    require(progress == {"schema": SCHEMA + "-progress", "phase": "completed", **FLAGS})
    completed = _read(completed_path)
    require(completed == {
        "schema": SCHEMA + "-completed", "status": "completed_pending_saved_audit",
        "protocol_sha256": protocol_sha, "aggregate_sha256": _sha(aggregate_path),
        "progress_sha256": _sha(progress_path), "private_cache_sha256": cache_sha,
        "private_cache_written": True, **FLAGS})
    return {
        "schema": SCHEMA + "-audit", "status": "saved_byte_audit_passed",
        "protocol_sha256": protocol_sha, "aggregate_sha256": _sha(aggregate_path),
        "progress_sha256": _sha(progress_path), "completed_sha256": _sha(completed_path),
        "private_cache_sha256": cache_sha,
        "receipt_hashes": {**bindings["prior_receipt_sha256"],
                           **{f"acquisition_{key}": value for key, value
                              in bindings["acquisition_receipt_sha256"].items()},
                           "d2r_protocol.json": bindings["d2r_receipt_sha256"]["protocol.json"],
                           "d2r_aggregate.json": bindings["d2r_receipt_sha256"]["aggregate.json"]},
        "combined_source_support": aggregate["combined_source_support"],
        "raw_source_bytes_rehashed": False,
        "cache_decoded": False,
        "private_cache_written": True,
        **FLAGS,
    }


def audit_saved() -> dict:
    require(not AUDIT.exists() and not AUDIT.is_symlink())
    AUDIT.mkdir(mode=0o700)
    try:
        result = _saved_audit_expected()
        _write(AUDIT / "audit.json", result)
        return {"status": "saved_byte_audit_passed",
                "combined_source_support": result["combined_source_support"],
                "private_cache_written": True, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(AUDIT, "authentication", error, audit=True)
        raise ValueError(ERROR) from None


def authenticate_saved(*, require_audit: bool = True) -> dict:
    """Check the saved outputs and the cache hash.

    The cache is not decoded and the sources are not read again.
    """
    try:
        result = _saved_audit_expected()
        if require_audit:
            require(AUDIT.is_dir() and not AUDIT.is_symlink()
                    and {path.name for path in AUDIT.iterdir()} == {"audit.json"})
            audit_path = AUDIT / "audit.json"
            _regular(audit_path)
            require(_read(audit_path) == result)
        return {
            "status": "saved_byte_audit_passed" if require_audit else "source_qualification_completed",
            "protocol_sha256": result["protocol_sha256"],
            "aggregate_sha256": result["aggregate_sha256"],
            "completed_sha256": result["completed_sha256"],
            "private_cache_sha256": result["private_cache_sha256"],
            "receipt_hashes": result["receipt_hashes"],
            "combined_source_support": result["combined_source_support"],
            "raw_source_bytes_rehashed": False, "cache_decoded": False,
            "private_cache_written": True, **FLAGS,
        }
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def load_private_cache() -> MappingProxyType:
    """Load the cached arrays after checking the saved audit.

    Only numeric, Boolean and string arrays are accepted.
    """
    try:
        authenticate_saved(require_audit=True)
        loaded = {}
        with np.load(CACHE, allow_pickle=False) as archive:
            require(set(archive.files) == set(CACHE_KEYS))
            for key in CACHE_KEYS:
                array = np.array(archive[key], copy=True)
                require(array.dtype.kind in "biufSU")
                array.setflags(write=False)
                loaded[key] = array
        require(loaded["source_schema_sha256"].item() == SOURCE_SCHEMA_SHA256
                and loaded["source_contract_sha256"].item() == CONTRACT_SHA256)
        return MappingProxyType(loaded)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


@contextmanager
def _locked_quiet():
    import run_bran_fatigue_grip_source_d79 as shared

    with shared._locked_quiet():
        yield


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--qualify-after-main-review", action="store_true")
    modes.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args(argv)
    if not args.qualify_after_main_review and not args.audit_saved:
        print(json.dumps({"status": "not_started", "combined_source_support": False,
                          "private_cache_written": False, **FLAGS}, sort_keys=True))
        return 0
    execution_started = False
    try:
        with _locked_quiet():
            execution_started = True
            result = (audit_saved() if args.audit_saved else run_after_main_review())
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if (not execution_started and type(error) is ValueError
                and str(error) == "d79_lock_held"):
            print(json.dumps({"status": "busy_no_execution",
                              "combined_source_support": False,
                              "private_cache_written": False, **FLAGS}, sort_keys=True))
            return 0
        print(json.dumps({"status": "closed_technical_failure",
                          "combined_source_support": False,
                          "private_cache_written": False, **FLAGS}, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
