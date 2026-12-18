"""Support-check runner for the KNHANES D4 arthritis-function analysis.

The runner checks the metadata and the hashes of the three original ALL tables,
reconciles each SAS header before calling ``read``, and writes only support
aggregates. It writes no rows, identifiers, measurements, vectors, counts by
class, role or year, or private cache.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping

import numpy as np
from pandas.io.sas.sas7bdat import SAS7BDATReader

import audit_knhanes_metadata_v1 as metadata
import bran_knhanes_phase9_source as boundary
from bran_community_function_d4 import (
    DISEASES,
    ENDPOINTS,
    GUIDE_SHA256,
    METADATA_SHA256,
    REQUIRED_COLUMNS,
    TEXT_COLUMNS,
    YEARS,
    CommunityFunctionPrepared,
    prepare,
    support_summary,
    survey_design_adequacy,
    validate,
)
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
SOURCE = Path("$BRAN_DATA_HOME/Downloads/KNHANES")
META = ROOT / "BRAN_KNHANES_METADATA_V1/metadata.json"
GUIDE = ROOT / "public_documentation/knhanes/KNHANES_5th_2010-2012_raw_data_user_guide.pdf"
ERROR = "bran_community_function_d4_runner_failed"

FLAGS = {
    "patient_level_output_emitted": False,
    "small_cells_emitted": False,
    "raw_rows_written": False,
    "private_cache_written": False,
    "vectors_emitted": False,
    "model_fitted": False,
    "model_scored": False,
    "outcome_associations": False,
}
CODE = (
    "run_bran_community_function_d4.py",
    "bran_community_function_d4.py",
    "BRAN_COMMUNITY_FUNCTION_D4_DESIGN.md",
    "test_bran_community_function_d4.py",
    "test_run_bran_community_function_d4.py",
    "run_bran_community_function_d4_attempt1.sh",
)
DEPENDENCY_CODE = (
    "bran_knhanes_phase5_labs_v1.py",
    "bran_clinical_chemistry_semantics_v1.py",
    "bran_clinical_semantics_v1.py",
    "audit_knhanes_metadata_v1.py",
    "organize_knhanes_downloads_v1.py",
    "bran_knhanes_phase9_source.py",
    "run_bran_multisource_retinal_features_v2.py",
)
ALL_CODE = (*CODE, *DEPENDENCY_CODE)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR)


def _safe_source_path(relative: object) -> Path:
    require(isinstance(relative, str))
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts)
    path = SOURCE / rel
    require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(SOURCE.resolve()))
    return path


def _header_types(columns: list[Mapping[str, Any]]) -> dict[str, str]:
    return {key: value["type"] for key, value in boundary._header_lookup(columns).items()}


def _check_table_metadata(table: Mapping[str, Any]) -> None:
    require(
        set(table)
        == {"year", "module", "member", "source_file", "source_sha256", "schema_sha256", "columns"}
    )
    require(table["year"] in YEARS and table["module"] == "all" and table["member"] is None)
    require(
        isinstance(table["source_file"], str)
        and len(table["source_sha256"]) == 64
        and len(table["schema_sha256"]) == 64
        and isinstance(table["columns"], list)
    )
    types = _header_types(table["columns"])
    require(len({name.casefold() for name in REQUIRED_COLUMNS}) == len(REQUIRED_COLUMNS))
    for name in REQUIRED_COLUMNS:
        require(name.casefold() in types)
        require(types[name.casefold()] == ("text" if name in TEXT_COLUMNS else "numeric"))


def _select_tables(obj: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    require(isinstance(obj, Mapping) and obj.get("patient_rows_decoded") is False)
    tables: list[Mapping[str, Any]] = []
    for year in YEARS:
        matches = [
            table
            for table in obj.get("tables", [])
            if isinstance(table, Mapping)
            and table.get("year") == year
            and table.get("module") == "all"
            and table.get("member") is None
        ]
        require(len(matches) == 1)
        table = matches[0]
        _check_table_metadata(table)
        path = _safe_source_path(table["source_file"])
        require(sha(path) == table["source_sha256"])
        tables.append(table)
    require(len(tables) == 3)
    return tuple(tables)


def authenticate() -> tuple[Mapping[str, Any], ...]:
    """Check only public metadata and source file hashes, never SAS rows."""

    require(sha(META) == METADATA_SHA256 and sha(GUIDE) == GUIDE_SHA256)
    obj = json.loads(META.read_text(encoding="utf-8"))
    require(obj.get("schema") == "bran-knhanes-metadata-v1")
    require(obj.get("status") == "completed_metadata_only")
    for key in (
        "patient_rows_decoded",
        "data_merged",
        "model_fitted",
        "model_scored",
        "source_qualified_for_evaluation",
        "units_confirmed",
        "permission_confirmed",
    ):
        require(obj.get(key) is False)
    return _select_tables(obj)


def protocol(tables: tuple[Mapping[str, Any], ...]) -> dict[str, Any]:
    return {
        "schema": "bran-community-function-d4-protocol-v1",
        "status": "frozen_before_patient_rows",
        "years": list(YEARS),
        "source_scope": "exact_three_original_all_tables_no_eye_or_cross_source_linkage",
        "required_columns": list(REQUIRED_COLUMNS),
        "diagnosis": {
            "oa": "DM2_dg==1_with_OA_K_scale_0_to_4_and_OA_H_scale_0_to_3",
            "ra": "DM3_dg==1_without_radiographic_requirement",
            "zero_or_8_not_member": True,
            "missing_or_other_not_negative": True,
        },
        "endpoints": list(ENDPOINTS),
        "endpoint_codes": "1_no_limitation_2_or_3_limitation_8_9_nan_or_other_unavailable",
        "age": "reported_integer_50_to_79_code_80_excluded",
        "physiology": "at_least_one_of_fixed_thirteen_labs;glucose_requires_HE_fst>=8",
        "survey_weight": "wt_itvex/3",
        "survey_frame": "complete_context_reference_before_disease_function_lab_eligibility_not_all_national_participants",
        "survey_adequacy": "all_years_and_each_year_kstrata_require_two_distinct_psus_in_reference_frame",
        "role_rule": "sha256(BRAN-D4-20260925|year|PSU)_first_8_bytes_unsigned_big_endian_mod_10000;0_5999_discovery;6000_7999_characterization;8000_9999_test",
        "support_gate": "design_adequate,total>=400,discovery>=200,each_role_each_class>=20",
        "metadata_sha256": METADATA_SHA256,
        "guide_sha256": GUIDE_SHA256,
        "sources": [
            {
                key: table[key]
                for key in ("year", "module", "source_file", "source_sha256", "schema_sha256")
            }
            for table in tables
        ],
        "code_sha256": {name: sha(ROOT / name) for name in CODE},
        "dependency_code_sha256": {name: sha(ROOT / name) for name in DEPENDENCY_CODE},
        "privacy": FLAGS,
    }


def _table_for(tables: tuple[Mapping[str, Any], ...], year: int) -> Mapping[str, Any]:
    matches = [table for table in tables if table["year"] == year]
    require(len(matches) == 1)
    return matches[0]


def _read_table(
    table: Mapping[str, Any],
    reader_factory: Callable[..., Any] = SAS7BDATReader,
) -> Mapping[str, np.ndarray]:
    """Reconcile the exact header before the first row is read."""

    path = _safe_source_path(table["source_file"])
    require(sha(path) == table["source_sha256"])
    headers = boundary._header_lookup(table["columns"])
    with path.open("rb") as stream:
        require(metadata.read_metadata(stream, reader_factory) == table["columns"])
    with path.open("rb") as stream:
        reader = reader_factory(stream, convert_header_text=False, blank_missing=False)
        try:
            require(getattr(reader, "_current_row_in_file_index", None) == 0)
            frame = reader.read()
        finally:
            reader.close()
    columns = dict(boundary._frame_columns(frame, list(REQUIRED_COLUMNS), headers))
    require(np.all(columns["year"] == table["year"]))
    require(sha(path) == table["source_sha256"])
    return columns


def concatenate(values: tuple[Mapping[str, np.ndarray], ...]) -> dict[str, np.ndarray]:
    require(values)
    return {
        name: np.concatenate([np.asarray(value[name]) for value in values])
        for name in REQUIRED_COLUMNS
    }


def _expected_manifest(protocol_pin: str, aggregate_path: Path) -> dict[str, Any]:
    return {"protocol_sha256": protocol_pin, "aggregate_sha256": sha(aggregate_path), **FLAGS}


def _validate_design(design: Mapping[str, Any]) -> None:
    require(isinstance(design, Mapping) and set(design) == {"adequate", "reason"})
    require(type(design["adequate"]) is bool)
    require(
        design["reason"]
        in {"adequate", "no_reference_frame", "missing_year_in_reference_frame", "less_than_two_psus_in_year_stratum"}
    )
    require(design["adequate"] is (design["reason"] == "adequate"))


def validate_aggregate(aggregate: Mapping[str, Any], protocol_pin: str) -> None:
    require(
        isinstance(aggregate, Mapping)
        and set(aggregate) == {"schema", "status", "protocol_sha256", "survey_design", "support", *FLAGS}
    )
    require(
        aggregate["schema"] == "bran-community-function-d4-aggregate-v1"
        and aggregate["status"] == "completed"
        and aggregate["protocol_sha256"] == protocol_pin
    )
    require(all(aggregate[key] is value for key, value in FLAGS.items()))
    _validate_design(aggregate["survey_design"])
    require(isinstance(aggregate["support"], Mapping))
    require(set(aggregate["support"]) == set(DISEASES))
    for cells in aggregate["support"].values():
        require(isinstance(cells, Mapping) and set(cells) == set(ENDPOINTS))
        for cell in cells.values():
            require(isinstance(cell, Mapping) and set(cell) == {"support", "eligible_n_rounded_down_to_20"})
            count = cell["eligible_n_rounded_down_to_20"]
            require(
                (cell["support"] == "insufficient_suppressed" and count is None)
                or (
                    cell["support"] == "qualified"
                    and type(count) is int
                    and count >= 400
                    and count % 20 == 0
                )
            )
            if aggregate["survey_design"]["adequate"] is False:
                require(cell["support"] == "insufficient_suppressed" and count is None)


def _attempt_path(attempt: int) -> Path:
    require(type(attempt) is int and 1 <= attempt <= 99)
    path = ROOT / f"BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT{attempt}"
    require(not path.exists() and not path.is_symlink())
    return path


def _existing_attempt_path(attempt: int) -> Path:
    require(type(attempt) is int and 1 <= attempt <= 99)
    path = ROOT / f"BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT{attempt}"
    require(path.is_dir() and not path.is_symlink())
    return path


def _read_json(path: Path) -> Mapping[str, Any]:
    require(path.is_file() and not path.is_symlink())
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, Mapping))
    return value


def _validate_frozen_code(protocol_value: Mapping[str, Any], frozen: Path) -> dict[str, str]:
    require(frozen.is_dir() and not frozen.is_symlink())
    code = protocol_value.get("code_sha256")
    dependencies = protocol_value.get("dependency_code_sha256")
    require(isinstance(code, Mapping) and isinstance(dependencies, Mapping))
    expected = {**code, **dependencies}
    require(set(code).isdisjoint(dependencies))
    require(
        all(
            isinstance(name, str)
            and name == Path(name).name
            and isinstance(digest, str)
            and len(digest) == 64
            for name, digest in expected.items()
        )
    )
    require({entry.name for entry in frozen.iterdir()} == set(expected))
    observed: dict[str, str] = {}
    for name, digest in expected.items():
        path = frozen / name
        require(path.is_file() and not path.is_symlink())
        observed[name] = sha(path)
        require(observed[name] == digest)
    return observed


def _validate_terminal_equality(
    protocol_pin: str,
    aggregate_path: Path,
    manifest: Mapping[str, Any],
    completed: Mapping[str, Any],
) -> None:
    expected_manifest = _expected_manifest(protocol_pin, aggregate_path)
    require(dict(manifest) == expected_manifest)
    require(
        dict(completed)
        == {
            "status": "authenticated",
            "source_postauthenticated": True,
            "code_postauthenticated": True,
            **expected_manifest,
        }
    )


def audit_attempt(attempt: int) -> Mapping[str, Any]:
    """Check a completed run without reading any SAS rows."""

    out = _existing_attempt_path(attempt)
    require(not (out / "audit_receipt.json").exists())
    require((out / "completed.json").is_file() and not (out / "failure.json").exists())
    require(
        {entry.name for entry in out.iterdir()}
        == {"protocol.json", "aggregate.json", "manifest.json", "completed.json", "frozen_code"}
    )
    saved_protocol = _read_json(out / "protocol.json")
    current_protocol = protocol(authenticate())
    require(dict(saved_protocol) == current_protocol)
    protocol_pin = sha(out / "protocol.json")
    frozen_hashes = _validate_frozen_code(saved_protocol, out / "frozen_code")
    aggregate = _read_json(out / "aggregate.json")
    validate_aggregate(aggregate, protocol_pin)
    manifest = _read_json(out / "manifest.json")
    completed = _read_json(out / "completed.json")
    _validate_terminal_equality(protocol_pin, out / "aggregate.json", manifest, completed)
    receipt = {
        "schema": "bran-community-function-d4-audit-receipt-v1",
        "status": "audit_passed",
        "attempt": attempt,
        "protocol_sha256": protocol_pin,
        "metadata_sha256": current_protocol["metadata_sha256"],
        "guide_sha256": current_protocol["guide_sha256"],
        "source_sha256": {
            str(source["year"]): source["source_sha256"] for source in current_protocol["sources"]
        },
        "code_sha256": current_protocol["code_sha256"],
        "dependency_code_sha256": current_protocol["dependency_code_sha256"],
        "frozen_code_sha256": frozen_hashes,
        "aggregate_sha256": sha(out / "aggregate.json"),
        "manifest_sha256": sha(out / "manifest.json"),
        "completed_sha256": sha(out / "completed.json"),
        "aggregate_validated": True,
        "terminal": "completed.json",
        "privacy": FLAGS,
    }
    write_json(out / "audit_receipt.json", receipt)
    return receipt


def execute(attempt: int, state: dict[str, Any]) -> None:
    out = _attempt_path(attempt)
    out.mkdir(mode=0o700)
    state["owned"] = out
    tables = authenticate()
    frozen_protocol = protocol(tables)
    write_json(out / "protocol.json", frozen_protocol)
    protocol_pin = sha(out / "protocol.json")
    frozen = out / "frozen_code"
    frozen.mkdir(mode=0o700)
    for group in ("code_sha256", "dependency_code_sha256"):
        for name, digest in frozen_protocol[group].items():
            shutil.copyfile(ROOT / name, frozen / name)
            require(sha(frozen / name) == digest)

    state["phase"] = "headers_authenticated_before_body"
    yearly: list[Mapping[str, np.ndarray]] = []
    for year in YEARS:
        yearly.append(_read_table(_table_for(tables, year)))
    columns = concatenate(tuple(yearly))
    del yearly
    prepared = prepare(columns)
    validate(prepared)
    del columns

    state["phase"] = "support_only_aggregate"
    design = survey_design_adequacy(prepared)
    support = support_summary(prepared, design)
    aggregate = {
        "schema": "bran-community-function-d4-aggregate-v1",
        "status": "completed",
        "protocol_sha256": protocol_pin,
        "survey_design": design,
        "support": support,
        **FLAGS,
    }
    validate_aggregate(aggregate, protocol_pin)
    write_json(out / "aggregate.json", aggregate)
    manifest = _expected_manifest(protocol_pin, out / "aggregate.json")
    write_json(out / "manifest.json", manifest)

    state["phase"] = "post_authentication"
    require(protocol(authenticate()) == frozen_protocol)
    require(sha(out / "protocol.json") == protocol_pin)
    require(not (out / "failure.json").exists())
    write_json(
        out / "completed.json",
        {
            "status": "authenticated",
            "source_postauthenticated": True,
            "code_postauthenticated": True,
            **manifest,
        },
    )
    state["owned"] = None
    state["phase"] = "completed"


def _safe_site(exc: BaseException) -> dict[str, object] | None:
    site = None
    traceback = exc.__traceback__
    while traceback:
        path = Path(traceback.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in ALL_CODE:
            site = {"module": path.name, "line": traceback.tb_lineno}
        traceback = traceback.tb_next
    return site


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", type=int, required=True)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)
    state: dict[str, Any] = {"owned": None, "phase": "authentication", "audit_only": args.audit_only}
    ok = False
    audit = False
    with quiet():
        try:
            with LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit_only:
                    audit_attempt(args.attempt)
                    state["phase"] = "audit_passed"
                    audit = True
                else:
                    execute(args.attempt, state)
                ok = True
        except Exception as exc:
            owned = state["owned"]
            if not state["audit_only"] and owned is not None and not (owned / "completed.json").exists() and not (owned / "failure.json").exists():
                write_json(
                    owned / "failure.json",
                    {
                        "status": "technical_failure",
                        "phase": state["phase"],
                        "code_site": _safe_site(exc),
                        **FLAGS,
                    },
                )
    status = "audit_passed" if audit and ok else "completed" if ok else "not_completed"
    print(json.dumps({"status": status, "phase": state["phase"], **FLAGS}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
