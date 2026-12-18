"""Post hoc Holm correction across the 48 estimates of the eight-hour result window."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CONTRACT_ROOT = Path("BRAN_CLINICAL_DISCOVERY_2026-10-06")
MULTIPLICITY_CONTRACT_REL = CONTRACT_ROOT / "EIGHT_HOUR_MULTIPLICITY_SENSITIVITY_CONTRACT_2026-10-08.txt"
MULTIPLICITY_CONTRACT_SHA256 = "f136c03ab1709e1dfdb0b2c0f8938bd207ec14b6ca52912eeccdfc595f43a2de"
OUT = ROOT / "EIGHT_HOUR_MULTIPLICITY_SENSITIVITY_2026-10-08_V1"
SCHEMA = "bran-eight-hour-multiplicity-sensitivity-table-v1"
MANIFEST_SCHEMA = "bran-eight-hour-multiplicity-sensitivity-manifest-v1"
ERROR = "bran_window_multiplicity_invalid"
FAMILY_SIZE = 48
STUDY_ORDER = ("D81", "D82", "D83", "D86", "D87", "D89",
               "D92", "D93", "D95", "D96", "D97", "D99")
STUDY_RANK = {study: rank for rank, study in enumerate(STUDY_ORDER)}

CONTRACT_PINS = {
    "D81_SOURCE_CONTRACT.txt": "a58786c2e76e467864f8e50cd3d828744e9d603380d644e4de5540c953932fa8",
    "D81_EFFECT_CONTRACT.txt": "67060bde000483680d56f3516d0ab8869bed86d63cd74307e6fd8db89a5bf23d",
    "D82_SOURCE_CONTRACT.txt": "c5bb788f3c25c3c73721562fd16944e05a321fa92ff589aca614458167e4a940",
    "D82_EFFECT_CONTRACT.txt": "2d32812c78524cf0ab1a13185f42dd1e0cd30e94df096b2f8ccf2026793975ee",
    "D83_CLINICAL_INTENT.txt": "9d3d7e5f61626e6a877db109de0918a0c0b838ff24917a6af5146d533a36b9e0",
    "D83_ECG_HEADER_PROVENANCE_CONTRACT.txt": "3c113182bae20e4fdce02a056be4c7a557db7a827ef870c3382ccc6159513bc9",
    "D86_REPEATED_ASSESSMENT_SOURCE_CONTRACT.txt": "18a9100a9d5f374afa5d10864e8a5236fd3430fdb3a4fb95462296cf9538b9c7",
    "D86_CLINICAL_EFFECT_CONTRACT.txt": "554d0d2f3163718512bdb68af2f5feac4843605f2465aa938913e503d2f4d649",
    "D87_JOINT_SOURCE_CONTRACT.txt": "e3cc100f230a3f32cf9688ec5b34a8363d296ea28fc1409f684ad9c6cec368de",
    "D87_EFFECT_CONTRACT.txt": "fbd092e931f85d4d388c72269ca15e90b792e0c3cb8a344d9407dccb1a74092e",
    "D89_COGNITIVE_SOURCE_CONTRACT.txt": "eb07e05b439a0de4585468ebd17eb0e893a20e0e37b2f8a200d352f06a303d02",
    "D89_COGNITIVE_EFFECT_CONTRACT.txt": "d947ce3ea8a2a63708ce7af4ad18b329e07bb2472fdf91c09cab89a74dbdf0ef",
    "D92_GRIP_COGNITION_SOURCE_CONTRACT.txt": "06b2da9364912ac393941d71765f1836bbb3038b0e99863553b3a3b58a4c369e",
    "D92_GRIP_COGNITION_EFFECT_CONTRACT.txt": "03d7ffd65e86be10bd20813711381a5e9a23674b66645be93052e601b6907a15",
    "D93_BRONCHODILATOR_SOURCE_CONTRACT.txt": "973e207930ea435edd93a3e8a7229daa744771400d4fd74fce7498b0e189b93e",
    "D93_BRONCHODILATOR_EFFECT_CONTRACT.txt": "0a3115b945eba12733ed69a54a2cd6d17736576422d261c6f07d3a86d32f33e0",
    "D95_CYSTATIN_SOURCE_CONTRACT.txt": "d9734885b96896a7b7ad3b206dc947eebeb2d38d56d2b16f7f9761e6ff811cd9",
    "D95_CYSTATIN_EFFECT_CONTRACT.txt": "ee6d29401f3a24be77bcf39aaa76bb52fdc3d0e2621a95402cbbf9704247a244",
    "D96_OGTT_SOURCE_CONTRACT.txt": "ca3241acae18340e90cdaa7a289255e236b66c9eabbaea65c2acd57bd64b7e39",
    "D96_OGTT_EFFECT_CONTRACT.txt": "2121126e48a6a04f1b74e33998c2ef1161060356038f6455785e218a481f090f",
    "D97_FIRST_MORNING_SOURCE_CONTRACT.txt": "95dbedffb3114b2675d0a3df57f9a4396100ab5eef60c60ba04dd4f199c4906c",
    "D97_FIRST_MORNING_EFFECT_CONTRACT.txt": "dba9df7e7de1e4e1c5a8eadaa234b05d99b6efa5bce7bbabeb6f3f8747b38f4e",
    "D99_COGNITIVE_DOMAIN_SOURCE_CONTRACT.txt": "03e7ffd24433594709e9a1f0f802e78e730aa353343506362cca12b6c8388c5c",
    "D99_COGNITIVE_DOMAIN_EFFECT_CONTRACT.txt": "0ec6c3f9ad4bc7097ed948d2561f1741ed5e7c1aff1640db54ab62743bfa9bff",
}

INPUT_BINDINGS = {
    "D81": {
        "report_rel": "BRAN_FATIGUE_LEAN_D81_REPORT_V2",
        "table_sha256": "11bb6c95e8e12ba23c056a004263afd75d6e6338f3b506fcefd72f6cb1d62690",
        "manifest_sha256": "ca05b0a154c90114ac6fb76e14e7be46e8366940bd29dde70b034b560d002da8",
        "table_schema": None, "row_list_key": None, "row_key_field": "comparison",
        "cell_field": None, "keys": ("G_bran", "G_raw", "H_bran", "H_raw"),
        "interval_percent": 98.75, "method": "full-roster survey Taylor",
        "p_mode": "reported",
    },
    "D83": {
        "report_rel": "BRAN_RETINAL_QT_D83_REPORT_V1",
        "table_sha256": "69401605aa42c0a3f0ad4375e72d6a2cee1a693ff13321a83921486130d799ef",
        "manifest_sha256": "40bd0ce027eabd9c2015396bb44e17b2bd839d30315ecd10c64e46dfbfe1feb5",
        "table_schema": "bran-retinal-qt-d83-report-table-v1",
        "row_list_key": "rows", "row_key_field": "branch", "cell_field": None,
        "keys": ("bran", "raw"), "interval_percent": 97.5,
        "method": "matched participant bootstrap percentile",
        "p_mode": "unavailable",
    },
    "D86": {
        "report_rel": "BRAN_REPEATED_ASSESSMENT_D86_REPORT_V1",
        "table_sha256": "03d778ed94c26530d7f38731b803a489042c581e806007eadb7acbeeeb1a521d",
        "manifest_sha256": "84656acfac780b153a860032af1d2dc14de348b17c164cf771cc6c08e5ea0729",
        "table_schema": "bran-repeated-assessment-d86-report-table-v1",
        "row_list_key": "rows", "row_key_field": "branch", "cell_field": None,
        "keys": ("bran", "raw"), "interval_percent": 97.5,
        "method": "matched participant bootstrap percentile",
        "p_mode": "unavailable",
    },
    "D87": {
        "report_rel": "BRAN_GRIP_LEAN_JOINT_D87_REPORT_V2",
        "table_sha256": "9c88b0c9e7cc28548619c3454e74292620fadb7301b8e1d961433b7f70fbfc33",
        "manifest_sha256": "a5668a45187d71efb986a80e7ba295748ebea3b04dd138591ac81f3f7c55e75f",
        "table_schema": "bran-grip-lean-joint-d87-report-table-v2",
        "row_list_key": "family_rows", "row_key_field": "key", "cell_field": "cell",
        "keys": ("G_bran_adjusted", "G_bran_change", "G_raw_adjusted", "G_raw_change",
                 "H_bran_adjusted", "H_bran_change", "H_raw_adjusted", "H_raw_change"),
        "interval_percent": 99.375, "method": "full-roster survey Taylor",
        "p_mode": "reported",
    },
    "D89": {
        "report_rel": "BRAN_COGNITIVE_D89_REPORT_V2",
        "table_sha256": "b32c8504ef3b7d83ca292c599ff87db11b9da4a02f8bdda77b25e13640a62071",
        "manifest_sha256": "5d2eb295ee02649036e64cf8aa76c25747b716a7c2d3945868406009727df918",
        "table_schema": "bran-cognitive-d89-report-table-v1",
        "row_list_key": "rows", "row_key_field": "key", "cell_field": "cell",
        "keys": ("G_bran", "G_raw", "H_bran", "H_raw"),
        "interval_percent": 98.75, "method": "full-roster survey Taylor",
        "p_mode": "reported",
    },
    "D92": {
        "report_rel": "BRAN_GRIP_COGNITION_D92_REPORT_V1",
        "table_sha256": "79b218d72f9568cc506a92622c8bdbf765d4b9e7023c54a93978d0a6ea3e5cb6",
        "manifest_sha256": "fcdee3aee6a4bbbbd6c4aa443aa17214496828542dc1212570de2f35a292177b",
        "table_schema": "bran-grip-cognition-d92-report-table-v1",
        "row_list_key": "family_rows", "row_key_field": "key", "cell_field": "cell",
        "keys": ("G_bran_adjusted", "G_bran_change", "G_raw_adjusted", "G_raw_change",
                 "H_bran_adjusted", "H_bran_change", "H_raw_adjusted", "H_raw_change"),
        "interval_percent": 99.375, "method": "full-roster survey Taylor",
        "p_mode": "reported",
    },
    "D95": {
        "report_rel": "BRAN_CYSTATIN_D95_REPORT_V1",
        "table_sha256": "8e38c8a0f30f1f19140a42997d2179bf4c1cc5dc71e3298429170480c54b2edb",
        "manifest_sha256": "b95054fda4a02c01c9eec7ecfd76adbb314d0d2c935c8f8d6448c22fcb6800d4",
        "table_schema": "bran-cystatin-d95-report-table-v1",
        "row_list_key": "profile_rows", "row_key_field": "key", "cell_field": "cell",
        "keys": ("bran", "raw"), "interval_percent": 97.5,
        "method": "full-roster survey Taylor", "p_mode": "reported",
    },
    "D96": {
        "report_rel": "BRAN_OGTT_D96_REPORT_V1",
        "table_sha256": "aea5a9df1cfc930c628313fff71721bb87573392c9196b5b88b08ca654ab0538",
        "manifest_sha256": "254eea2b45968c7acd01c6ca75d90c0f9847f986400da57daac3537fa4432480",
        "table_schema": "bran-ogtt-d96-report-table-v1",
        "row_list_key": "profile_rows", "row_key_field": "key", "cell_field": "cell",
        "keys": ("f_bran", "f_raw", "g_bran", "g_raw"),
        "interval_percent": 98.75, "method": "cycle-specific full-roster survey Taylor",
        "p_mode": "reported",
    },
    "D97": {
        "report_rel": "BRAN_FIRST_MORNING_D97_REPORT_V1",
        "table_sha256": "bef289678a4320f4052c88a585463f776bc2c0a8f84ad698514a9404fc452c36",
        "manifest_sha256": "0e1245a417278f0b3f02bcea78be5f35116bfd5e64268a2fd2beb51ba4b2b168",
        "table_schema": "bran-first-morning-d97-report-table-v1",
        "row_list_key": "profile_rows", "row_key_field": "key", "cell_field": "cell",
        "keys": ("bran", "raw"), "interval_percent": 97.5,
        "method": "full-roster survey Taylor", "p_mode": "reported",
    },
}

# Table and manifest path and hashes of the completed D99 report, added after
# that report passed its clinical audit.
D99_INPUT_BINDING: dict | None = {
    "report_rel": "BRAN_COGNITIVE_DOMAIN_D99_REPORT_V1",
    "table_sha256": "12f0aeaa2f91472b79b79cda3708709044405280ff5bff07d785693d21b568f5",
    "manifest_sha256": "acb60ea427b4fd91645b141513e6e062cc4f2ffe01734f0bc137ed5a4bca2e26",
    "table_schema": "bran-cognitive-domain-d99-report-table-v1",
    "row_list_key": "contrast_rows", "row_key_field": "key",
    "cell_field": "cell", "keys": ("G_bran", "G_raw", "H_bran", "H_raw"),
}
D99_SLOT_KEYS = ("G_bran", "G_raw", "H_bran", "H_raw")
D99_METHOD = "full-roster survey Taylor"
D99_INTERVAL_PERCENT = 98.75

SOURCE_FAILED_SLOTS = {
    "D82": ("MIMIC_IV_bran", "MIMIC_IV_raw", "eICU_bran", "eICU_raw"),
    "D93": ("F_bran", "F_raw", "G_bran", "G_raw"),
}
EXCLUSIONS = [
    {"study": "D85", "slot_count": 2, "status": "proposal_only_outside_numeric_family",
     "reason": "No admitted numerical effect contract and no effects were fitted"},
    {"study": "D84", "slot_count": 0, "status": "readiness_only_not_estimated"},
    {"study": "D88", "slot_count": 0, "status": "readiness_only_not_estimated"},
    {"study": "D90", "slot_count": 0, "status": "readiness_only_not_estimated"},
    {"study": "D91", "slot_count": 0, "status": "readiness_only_not_estimated"},
    {"study": "D94", "slot_count": 0, "status": "readiness_only_not_estimated"},
    {"study": "D98", "slot_count": 0, "status": "readiness_only_not_estimated"},
    {"study": "D80_and_earlier", "slot_count": 0, "status": "outside_eight_hour_window"},
]


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _is_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _safe_regular_file(path: Path, mode: int | None = None) -> None:
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    if mode is not None:
        require(path.stat().st_mode & 0o777 == mode)


def _private_report_dir(path: Path) -> None:
    path = Path(path)
    require(path.is_dir() and not path.is_symlink()
            and path.stat().st_mode & 0o777 == 0o700)


def _read_json(path: Path, *, file_mode: int | None = 0o600) -> object:
    _safe_regular_file(path, file_mode)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    json.dumps(value, sort_keys=True, allow_nan=False)
    return value


def _safe_copy(value: object) -> object:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _contract_bindings(root: Path, pins: dict[str, str] = CONTRACT_PINS) -> dict[str, str]:
    require(type(pins) is dict and all(
        type(name) is str and _is_hex(digest) for name, digest in pins.items()))
    result = {}
    paths = {**pins, MULTIPLICITY_CONTRACT_REL.name: MULTIPLICITY_CONTRACT_SHA256}
    for name, expected in sorted(paths.items()):
        if name == MULTIPLICITY_CONTRACT_REL.name:
            relative = MULTIPLICITY_CONTRACT_REL
        else:
            relative = CONTRACT_ROOT / name
        path = Path(root) / relative
        _safe_regular_file(path)
        require(sha(path) == expected)
        result[str(relative)] = expected
    return result


def _resolve_report_path(root: Path, relative: str) -> Path:
    rel = Path(relative)
    require(not rel.is_absolute() and all(part not in {"", ".", ".."} for part in rel.parts))
    path = Path(root) / rel
    require(path.resolve(strict=True).is_relative_to(Path(root).resolve(strict=True)))
    cursor = Path(root)
    for part in rel.parts:
        cursor = cursor / part
        require(not cursor.is_symlink())
    return path


def _load_table_manifest(root: Path, binding: dict) -> tuple[object, dict, dict]:
    require(type(binding) is dict and set(binding) >= {
        "report_rel", "table_sha256", "manifest_sha256"}
            and _is_hex(binding["table_sha256"])
            and _is_hex(binding["manifest_sha256"]))
    directory = _resolve_report_path(root, binding["report_rel"])
    _private_report_dir(directory)
    table_path = directory / "table.json"
    manifest_path = directory / "manifest.json"
    _safe_regular_file(table_path, 0o600)
    _safe_regular_file(manifest_path, 0o600)
    require(sha(table_path) == binding["table_sha256"]
            and sha(manifest_path) == binding["manifest_sha256"])
    table = _read_json(table_path)
    manifest = _read_json(manifest_path)
    require(type(manifest) is dict and type(manifest.get("files")) is dict
            and manifest["files"].get("table.json") == binding["table_sha256"]
            and manifest.get("patient_level_content") is False)
    if binding.get("table_schema") is not None:
        require(type(table) is dict and table.get("schema") == binding["table_schema"])
    else:
        require(type(table) is list)
    record = {
        "report_rel": binding["report_rel"],
        "table_sha256": binding["table_sha256"],
        "manifest_sha256": binding["manifest_sha256"],
    }
    return table, manifest, record


def load_approved_inputs(*, root: Path = ROOT,
                         table_bindings: dict = INPUT_BINDINGS,
                         contract_pins: dict[str, str] = CONTRACT_PINS) -> dict:
    require(tuple(table_bindings) == tuple(study for study in STUDY_ORDER
                                           if study in INPUT_BINDINGS))
    contract_bindings = _contract_bindings(Path(root), contract_pins)
    inputs = {}
    table_receipts = {}
    for study in table_bindings:
        table, manifest, receipt = _load_table_manifest(Path(root), table_bindings[study])
        _validate_input_table(study, table, table_bindings[study])
        inputs[study] = {"table": table, "manifest": manifest,
                         "binding": table_bindings[study]}
        table_receipts[study] = receipt
    for study in ("D82", "D93"):
        inputs[study] = None
        table_receipts[study] = None
    if D99_INPUT_BINDING is None:
        inputs["D99"] = None
        table_receipts["D99"] = None
    else:
        binding = _configure_d99_binding(D99_INPUT_BINDING)
        table, manifest, receipt = _load_table_manifest(Path(root), binding)
        _validate_input_table("D99", table, binding)
        inputs["D99"] = {"table": table, "manifest": manifest,
                         "binding": binding}
        table_receipts["D99"] = receipt
    return {"inputs": inputs, "table_bindings": table_receipts,
            "contract_bindings": contract_bindings}


def _configure_d99_binding(binding: dict) -> dict:
    required = {"report_rel", "table_sha256", "manifest_sha256", "table_schema",
                "row_list_key", "row_key_field", "cell_field", "keys"}
    require(type(binding) is dict and set(binding) == required
            and _is_hex(binding["table_sha256"])
            and _is_hex(binding["manifest_sha256"])
            and type(binding["table_schema"]) is str
            and type(binding["row_list_key"]) is str
            and type(binding["row_key_field"]) is str
            and (binding["cell_field"] is None or type(binding["cell_field"]) is str)
            and type(binding["keys"]) in (tuple, list)
            and tuple(binding["keys"]) == D99_SLOT_KEYS)
    return {**binding, "interval_percent": D99_INTERVAL_PERCENT,
            "method": D99_METHOD, "p_mode": "d99"}


def _analysis_meta(table: dict, study: str, binding: dict) -> None:
    interval = binding["interval_percent"]
    if study in {"D83", "D86"}:
        analysis = table.get("analysis")
        require(type(analysis) is dict
                and analysis.get("family_comparisons") == len(binding["keys"])
                and analysis.get("interval_percent") == interval
                and analysis.get("p_values_reported") is False)
    elif study in {"D87", "D89", "D92"}:
        analysis = table.get("analysis")
        require(type(analysis) is dict
                and analysis.get("family_size") == len(binding["keys"])
                and analysis.get("interval_percent") == interval)
    elif study in {"D95", "D96", "D97"}:
        require(table.get("family_size") == len(binding["keys"])
                and table.get("interval_percent") == interval)
    elif study == "D99":
        require(table.get("family_size") == len(binding["keys"])
                and table.get("interval_percent") == interval)
        analysis = table.get("analysis")
        if type(analysis) is dict:
            require(analysis.get("family_size") == len(binding["keys"])
                    and analysis.get("interval_percent") == interval)


def _input_rows(study: str, table: object, binding: dict) -> list[dict]:
    if study == "D81":
        require(type(table) is list)
        rows = table
    else:
        require(type(table) is dict)
        _analysis_meta(table, study, binding)
        rows = table.get(binding["row_list_key"])
    require(type(rows) is list and all(type(row) is dict for row in rows)
            and len(rows) == len(binding["keys"]))
    keys = [row.get(binding["row_key_field"]) for row in rows]
    require(all(type(key) is str for key in keys)
            and len(set(keys)) == len(keys)
            and tuple(keys) == tuple(binding["keys"]))
    return rows


def _validate_input_table(study: str, table: object, binding: dict) -> None:
    require(study in INPUT_BINDINGS or study == "D99")
    if study == "D81":
        require(type(table) is list)
    else:
        require(type(table) is dict)
        if binding.get("table_schema") is not None:
            require(table.get("schema") == binding["table_schema"])
    rows = _input_rows(study, table, binding)
    for row in rows:
        cell = _cell_for_row(row, binding)
        require(type(cell.get("status")) is str and cell["status"])
        if binding["p_mode"] == "unavailable":
            require("p_unadjusted" not in cell and "p_holm" not in cell)
        elif binding["p_mode"] == "d99":
            if cell["status"] in {"unsupported", "source_unsupported", "pending"}:
                if "p_unadjusted" in cell:
                    require(cell["p_unadjusted"] in (None, 1, 1.0))
            else:
                require(cell["status"] == "supported"
                        and "p_unadjusted" in cell
                        and _is_number(cell["p_unadjusted"])
                        and 0.0 <= float(cell["p_unadjusted"]) <= 1.0)
        else:
            require("p_unadjusted" in cell
                    and _is_number(cell["p_unadjusted"])
                    and 0.0 <= float(cell["p_unadjusted"]) <= 1.0)
            if "p_holm" in cell:
                require(_is_number(cell["p_holm"])
                        and 0.0 <= float(cell["p_holm"]) <= 1.0)
    json.dumps(table, sort_keys=True, allow_nan=False)


def _cell_for_row(row: dict, binding: dict) -> dict:
    field = binding["cell_field"]
    cell = row if field is None else row.get(field)
    require(type(cell) is dict)
    return cell


def _probability(value: object) -> float:
    require(_is_number(value) and 0.0 <= float(value) <= 1.0)
    return float(value)


def _estimated_slot(study: str, key: str, row: dict, binding: dict,
                    *, index: int) -> dict:
    cell = _cell_for_row(row, binding)
    status = cell.get("status")
    require(type(status) is str and status)
    p_field_present = "p_unadjusted" in cell
    if binding["p_mode"] == "unavailable":
        require(not p_field_present)
        p = None
        p_status = "p_value_unavailable"
        p_input = 1.0
    elif binding["p_mode"] == "d99" and status in {"unsupported", "source_unsupported"}:
        p = None
        p_status = "d99_unsupported_cell"
        p_input = 1.0
    elif binding["p_mode"] == "d99" and status == "pending":
        p = None
        p_status = "pending"
        p_input = 1.0
    else:
        require(p_field_present)
        p = _probability(cell["p_unadjusted"])
        p_status = "numeric_unadjusted_p"
        p_input = p
    original_holm = None
    if "p_holm" in cell and not (binding["p_mode"] == "d99"
                                  and status in {"unsupported", "source_unsupported", "pending"}):
        original_holm = _probability(cell["p_holm"])
    elif binding["p_mode"] != "unavailable":
        require(binding["p_mode"] == "d99"
                and status in {"unsupported", "source_unsupported", "pending"})
    return {
        "slot_id": f"{study}:{key}",
        "study": study,
        "cell_key": key,
        "study_order": STUDY_RANK[study],
        "status": status,
        "original_uncertainty_method": binding["method"],
        "original_interval_percent": binding["interval_percent"],
        "original_row": _safe_copy(row),
        "reported_unadjusted_p": p,
        "original_within_question_holm_p": original_holm,
        "multiplicity_input_p": p_input,
        "multiplicity_input_status": p_status,
        "cross_window_holm_adjusted_p": None,
    }


def _placeholder_slot(study: str, key: str, *, index: int,
                      status: str, method: str, interval_percent: float,
                      input_status: str) -> dict:
    require(status in {"source_support_failed", "pending"}
            and input_status in {"source_support_failed", "pending"})
    return {
        "slot_id": f"{study}:{key}",
        "study": study,
        "cell_key": key,
        "study_order": STUDY_RANK[study],
        "status": status,
        "original_uncertainty_method": method,
        "original_interval_percent": interval_percent,
        "original_row": None,
        "reported_unadjusted_p": None,
        "original_within_question_holm_p": None,
        "multiplicity_input_p": 1.0,
        "multiplicity_input_status": input_status,
        "cross_window_holm_adjusted_p": None,
    }


def _holm_sort_key(slot: dict) -> tuple:
    study = slot.get("study")
    key = slot.get("cell_key")
    require(study in STUDY_RANK and type(key) is str and key)
    return (STUDY_RANK[study], key)


def holm_stepdown(slots: list[dict]) -> dict[str, float]:
    require(type(slots) is list and len(slots) == FAMILY_SIZE)
    ids = [slot.get("slot_id") for slot in slots]
    require(all(type(slot_id) is str and slot_id for slot_id in ids)
            and len(ids) == len(set(ids)))
    require(all(_is_number(slot.get("multiplicity_input_p"))
                and 0.0 <= float(slot["multiplicity_input_p"]) <= 1.0
                for slot in slots))
    ordered = sorted(slots, key=lambda slot: (
        float(slot["multiplicity_input_p"]), *_holm_sort_key(slot)))
    result = {}
    running = 0.0
    for rank, slot in enumerate(ordered):
        candidate = min(1.0, (FAMILY_SIZE - rank) * float(slot["multiplicity_input_p"]))
        running = max(running, candidate)
        result[slot["slot_id"]] = running
    return result


def build_table(loaded: dict) -> dict:
    require(type(loaded) is dict and set(loaded) == {
        "inputs", "table_bindings", "contract_bindings"})
    require(type(loaded["inputs"]) is dict and type(loaded["table_bindings"]) is dict)
    require(set(loaded["inputs"]) == set(STUDY_ORDER)
            and set(loaded["table_bindings"]) == set(STUDY_ORDER))
    slots = []
    for study in STUDY_ORDER:
        doc = loaded["inputs"][study]
        if study in SOURCE_FAILED_SLOTS:
            require(doc is None and loaded["table_bindings"][study] is None)
            interval = 98.75
            slots.extend(_placeholder_slot(
                study, key, index=index, status="source_support_failed",
                method="participant bootstrap" if study == "D82"
                else "full-roster survey Taylor",
                interval_percent=interval, input_status="source_support_failed")
                for index, key in enumerate(SOURCE_FAILED_SLOTS[study]))
            continue
        if study == "D99" and doc is None:
            require(loaded["table_bindings"][study] is None)
            slots.extend(_placeholder_slot(
                study, key, index=index, status="pending",
                method=D99_METHOD, interval_percent=D99_INTERVAL_PERCENT,
                input_status="pending")
                for index, key in enumerate(D99_SLOT_KEYS))
            continue
        require(type(doc) is dict and type(doc.get("binding")) is dict)
        binding = doc["binding"]
        rows = _input_rows(study, doc["table"], binding)
        row_by_key = {row[binding["row_key_field"]]: row for row in rows}
        for index, key in enumerate(binding["keys"]):
            slots.append(_estimated_slot(study, key, row_by_key[key], binding,
                                         index=index))
    require(len(slots) == FAMILY_SIZE)
    expected_ids = {f"{study}:{key}" for study in STUDY_ORDER for key in
                    _expected_keys(study)}
    require({slot["slot_id"] for slot in slots} == expected_ids)
    adjusted = holm_stepdown(slots)
    for slot in slots:
        if slot["reported_unadjusted_p"] is not None:
            slot["cross_window_holm_adjusted_p"] = adjusted[slot["slot_id"]]
    table = {
        "schema": SCHEMA,
        "status": "posthoc_sensitivity",
        "family_size": FAMILY_SIZE,
        "method": "Holm step-down across all 48 fixed slots",
        "tie_break": "numeric input P then fixed study order then cell key",
        "study_order": list(STUDY_ORDER),
        "slots": slots,
        "input_bindings": loaded["table_bindings"],
        "contract_bindings": loaded["contract_bindings"],
        "exclusions": _safe_copy(EXCLUSIONS),
        "d99_terminal_binding_present": loaded["table_bindings"]["D99"] is not None,
        "flags": {
            "patient_level_content_emitted": False,
            "original_results_changed": False,
            "new_confidence_intervals_constructed": False,
            "confirmatory_familywise_claim": False,
            "descriptive_coefficients_counted_as_inferential": False,
        },
    }
    validate_table(table)
    return table


def _expected_keys(study: str) -> tuple[str, ...]:
    if study in SOURCE_FAILED_SLOTS:
        return SOURCE_FAILED_SLOTS[study]
    if study == "D99":
        return D99_SLOT_KEYS
    return tuple(INPUT_BINDINGS[study]["keys"])


def validate_table(table: dict) -> None:
    require(type(table) is dict and set(table) == {
        "schema", "status", "family_size", "method", "tie_break",
        "study_order", "slots", "input_bindings", "contract_bindings",
        "exclusions", "d99_terminal_binding_present", "flags"})
    require(table["schema"] == SCHEMA and table["status"] == "posthoc_sensitivity"
            and table["family_size"] == FAMILY_SIZE
            and table["method"] == "Holm step-down across all 48 fixed slots"
            and table["tie_break"] == "numeric input P then fixed study order then cell key"
            and table["study_order"] == list(STUDY_ORDER)
            and type(table["slots"]) is list and len(table["slots"]) == FAMILY_SIZE
            and type(table["input_bindings"]) is dict
            and set(table["input_bindings"]) == set(STUDY_ORDER)
            and type(table["contract_bindings"]) is dict
            and all(_is_hex(value) for value in table["contract_bindings"].values())
            and type(table["exclusions"]) is list
            and table["exclusions"] == EXCLUSIONS
            and type(table["d99_terminal_binding_present"]) is bool
            and table["flags"] == {
                "patient_level_content_emitted": False,
                "original_results_changed": False,
                "new_confidence_intervals_constructed": False,
                "confirmatory_familywise_claim": False,
                "descriptive_coefficients_counted_as_inferential": False,
            })
    expected_contracts = _expected_contract_hashes()
    require(table["contract_bindings"] == expected_contracts)
    expected_input_bindings = {
        study: {
            "report_rel": binding["report_rel"],
            "table_sha256": binding["table_sha256"],
            "manifest_sha256": binding["manifest_sha256"],
        }
        for study, binding in INPUT_BINDINGS.items()
    }
    expected_input_bindings["D82"] = None
    expected_input_bindings["D93"] = None
    if D99_INPUT_BINDING is None:
        expected_input_bindings["D99"] = None
    else:
        pinned_d99 = _configure_d99_binding(D99_INPUT_BINDING)
        expected_d99_receipt = {
            "report_rel": pinned_d99["report_rel"],
            "table_sha256": pinned_d99["table_sha256"],
            "manifest_sha256": pinned_d99["manifest_sha256"],
        }
        d99_receipt = table["input_bindings"]["D99"]
        require(type(d99_receipt) is dict and set(d99_receipt) == {
            "report_rel", "table_sha256", "manifest_sha256"}
                and type(d99_receipt["report_rel"]) is str
                and _is_hex(d99_receipt["table_sha256"])
                and _is_hex(d99_receipt["manifest_sha256"])
                and d99_receipt == expected_d99_receipt)
        expected_input_bindings["D99"] = expected_d99_receipt
    require(table["input_bindings"] == expected_input_bindings
            and table["d99_terminal_binding_present"] is (table["input_bindings"]["D99"] is not None))
    ids = []
    counts = {study: 0 for study in STUDY_ORDER}
    for slot in table["slots"]:
        require(type(slot) is dict and set(slot) == {
            "slot_id", "study", "cell_key", "study_order", "status",
            "original_uncertainty_method", "original_interval_percent",
            "original_row", "reported_unadjusted_p",
            "original_within_question_holm_p", "multiplicity_input_p",
            "multiplicity_input_status", "cross_window_holm_adjusted_p"})
        study, key = slot["study"], slot["cell_key"]
        require(study in STUDY_RANK and type(key) is str and key
                and slot["study_order"] == STUDY_RANK[study]
                and slot["slot_id"] == f"{study}:{key}"
                and type(slot["status"]) is str and slot["status"]
                and type(slot["original_uncertainty_method"]) is str
                and _is_number(slot["original_interval_percent"])
                and _is_number(slot["multiplicity_input_p"])
                and 0.0 <= float(slot["multiplicity_input_p"]) <= 1.0
                and slot["multiplicity_input_status"] in {
                    "numeric_unadjusted_p", "p_value_unavailable",
                    "source_support_failed", "pending", "d99_unsupported_cell"})
        ids.append(slot["slot_id"])
        counts[study] += 1
        if slot["multiplicity_input_status"] == "numeric_unadjusted_p":
            require(_is_number(slot["reported_unadjusted_p"])
                    and float(slot["reported_unadjusted_p"]) == float(slot["multiplicity_input_p"])
                    and _is_number(slot["cross_window_holm_adjusted_p"])
                    and 0.0 <= float(slot["cross_window_holm_adjusted_p"]) <= 1.0)
        else:
            require(slot["reported_unadjusted_p"] is None
                    and slot["cross_window_holm_adjusted_p"] is None
                    and slot["multiplicity_input_p"] == 1.0)
        if slot["original_within_question_holm_p"] is not None:
            require(_is_number(slot["original_within_question_holm_p"])
                    and 0.0 <= float(slot["original_within_question_holm_p"]) <= 1.0)
        if slot["status"] == "source_support_failed":
            require(slot["original_row"] is None
                    and slot["multiplicity_input_status"] == slot["status"]
                    and slot["original_within_question_holm_p"] is None)
        elif slot["status"] == "pending" and slot["study"] == "D99":
            require(slot["multiplicity_input_status"] == "pending"
                    and slot["original_within_question_holm_p"] is None
                    and (slot["original_row"] is None or type(slot["original_row"]) is dict))
        else:
            require(type(slot["original_row"]) is dict)
        json.dumps(slot, sort_keys=True, allow_nan=False)
    expected_ids = [f"{study}:{key}" for study in STUDY_ORDER
                    for key in _expected_keys(study)]
    require(tuple(ids) == tuple(expected_ids)
            and len(set(ids)) == FAMILY_SIZE and counts == {
        "D81": 4, "D82": 4, "D83": 2, "D86": 2, "D87": 8, "D89": 4,
        "D92": 8, "D93": 4, "D95": 2, "D96": 4, "D97": 2, "D99": 4,
    })
    adjusted = holm_stepdown(table["slots"])
    for slot in table["slots"]:
        if slot["reported_unadjusted_p"] is not None:
            require(math.isclose(slot["cross_window_holm_adjusted_p"],
                                 adjusted[slot["slot_id"]], rel_tol=1e-12, abs_tol=1e-15))
    json.dumps(table, sort_keys=True, allow_nan=False)


def _format_p(value: float | None) -> str:
    return "Not reported" if value is None else format(float(value), ".8g")


def _expected_contract_hashes() -> dict[str, str]:
    result = {str(CONTRACT_ROOT / name): digest
              for name, digest in sorted(CONTRACT_PINS.items())}
    result[str(MULTIPLICITY_CONTRACT_REL)] = MULTIPLICITY_CONTRACT_SHA256
    return result


def report_text(table: dict) -> str:
    validate_table(table)
    lines = [
        "Post hoc multiplicity sensitivity across the eight-hour result window",
        "",
        "This aggregate-only sensitivity applies the Holm step-down procedure to the fixed forty-eight inferential slots from D81, D82, D83, D86, D87, D89, D92, D93, D95, D96, D97 and D99. It is not a correction for the complete historical search and does not make adaptive exploration confirmatory.",
        "",
        "Each original cell, effect, interval, within-question adjusted P value and uncertainty method remains unchanged in the JSON table. Only an authenticated numeric unadjusted P value receives a cross-window adjusted P value. Ties use the fixed study order followed by cell key.",
        "",
        "In the input schemas, a supported status means the estimate was estimable. It does not mean its confidence interval excludes zero or that the result is statistically significant.",
        "",
        "D83 and D86 have bootstrap intervals but no reported unadjusted P values. Their four slots enter this stress test with adjustment input one. They have no observed P value and no reported cross-window adjusted P value.",
        "",
        "D82 and D93 failed their combined source support requirements before effects. Their eight declared slots enter with adjustment input one and remain source unsupported. No effects, observed P values or adjusted P values are reported for them.",
        "",
        ("D99 remains pending because its independently accepted terminal report binding is not yet supplied. Its four slots enter with adjustment input one and no effect or P value is reported."
         if not table["d99_terminal_binding_present"] else
         "D99 uses only its configured, independently accepted terminal report table and manifest. Its four fixed contrasts remain in the family, including unsupported cells. An unsupported or pending D99 contract placeholder is not presented as an observed P value."),
        "",
        "Study | Slot key | Status | Original uncertainty method | Original unadjusted P | Original within-question Holm P | Cross-window Holm P | Adjustment input status",
    ]
    for slot in table["slots"]:
        lines.append(
            f"{slot['study']} | {slot['cell_key']} | {slot['status']} | "
            f"{slot['original_uncertainty_method']} | "
            f"{_format_p(slot['reported_unadjusted_p'])} | "
            f"{_format_p(slot['original_within_question_holm_p'])} | "
            f"{_format_p(slot['cross_window_holm_adjusted_p'])} | "
            f"{slot['multiplicity_input_status']}"
        )
    lines.extend([
        "",
        "D85 remains proposal only and is outside the numerical family because it has no admitted effect contract. D84, D88, D90, D91, D94 and D98 are readiness only and were not estimated. D80 and earlier work predates this window. Their exclusion does not imply protection from broader selection history.",
        "",
        "Holm adjustment accommodates dependence among tests, but this post hoc family does not control the complete exploratory program. A cross-window adjusted value below 0.05 is a sensitivity descriptor, not evidence of clinical importance, replication, novelty, subtype, causal mechanism or BRAN superiority. No confidence intervals were reconstructed and no original result was changed.",
        "",
        "Only approved disclosure-safe report tables, their manifests and the fixed contracts were used. No participant records, states, scores, predictions, model checkpoints or bootstrap draws were read. The forty-eight count describes inferential slots, not people.",
        "",
    ])
    return "\n".join(lines)


def _write_text(path: Path, content: str) -> None:
    require(type(content) is str and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def _write_json(path: Path, value: object) -> None:
    _write_text(path, json.dumps(value, indent=2, sort_keys=True,
                                 allow_nan=False) + "\n")


def write_bundle(table: dict, out: Path, *, main_accepted: bool = False) -> None:
    require(main_accepted is True)
    validate_table(table)
    out = Path(out)
    require(not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    out.chmod(0o700)
    _write_json(out / "table.json", table)
    _write_text(out / "report.txt", report_text(table))
    for path in out.iterdir():
        _safe_regular_file(path)
        path.chmod(0o600)
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "table_sha256": sha(out / "table.json"),
        "report_sha256": sha(out / "report.txt"),
        "report_code_sha256": sha(Path(__file__)),
        "contract_bindings": table["contract_bindings"],
        "input_bindings": table["input_bindings"],
        "patient_level_content": False,
        "files": {path.name: sha(path) for path in sorted(out.iterdir())},
    }
    _write_json(out / "manifest.json", manifest)


def make_report(*, main_accepted: bool = False, out: Path = OUT) -> dict:
    require(main_accepted is True and Path(out) == OUT
            and not Path(out).exists() and not Path(out).is_symlink())
    loaded = load_approved_inputs()
    first = build_table(loaded)
    second = build_table(loaded)
    first_bytes = json.dumps(first, sort_keys=True, allow_nan=False).encode("utf-8")
    second_bytes = json.dumps(second, sort_keys=True, allow_nan=False).encode("utf-8")
    require(first == second and first_bytes == second_bytes)
    write_bundle(first, out, main_accepted=True)
    return {"status": "aggregate_sensitivity_created", "output": str(out),
            "family_size": FAMILY_SIZE, "second_calculation_equal": True}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-main-acceptance", action="store_true")
    args = parser.parse_args(argv)
    if not args.after_main_acceptance:
        result = {"status": "inert_requires_main_acceptance",
                  "patient_level_content": False}
    else:
        result = make_report(main_accepted=True)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
