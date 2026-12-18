"""C2 support preflight for the KNHANES blood pressure and retina question (rules in C1).

The runner records public metadata, headers, source hashes and the C1 domain
protocol before any local SAS rows are opened. It reports support counts only
and writes no rows, IDs, small cell counts, model outputs, bootstrap draws or
cache files. The metadata audit does not run this module.
"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
from pathlib import Path
import shutil
from typing import Any, Callable, Mapping

import numpy as np
from pandas.io.sas.sas7bdat import SAS7BDATReader

import audit_knhanes_metadata_v1 as metadata
import bran_knhanes_phase9_source as boundary
from bran_community_bp_contract_c1 import (
    CommunityBPInputs,
    prepare_community_bp_contract,
    validate_all_eye_linkage,
)
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
SOURCE = Path("$BRAN_DATA_HOME/Downloads/KNHANES")
META = ROOT / "BRAN_KNHANES_METADATA_V1/metadata.json"
META_SHA = "21ab3dcb68e69d96a92867e95102c40ce887bf8c9b4ba8f34a7c4abaf002cd22"
GUIDE = ROOT / "public_documentation/knhanes/KNHANES_5th_2010-2012_raw_data_user_guide.pdf"
GUIDE_SHA = "28bdeba4014a12229821aa5e9d9970d18fdd1afb3a5d4139fba22c457ef50617"
YEARS = (2010, 2011, 2012)

COMMON = ("ID", "ID_fam", "year", "age", "sex")
ALL_REQUIRED = (
    *COMMON,
    "HE_prg",
    "wt_itvex",
    "psu",
    "kstrata",
    "HE_sbp1",
    "HE_dbp1",
    "HE_sbp2",
    "HE_dbp2",
    "HE_sbp3",
    "HE_dbp3",
    "HE_sbp",
    "HE_dbp",
    "DI1_lt",
    "DI1_dg",
    "DI1_pr",
    "DI1_pt",
    "DI1_2",
    "HE_HPdg",
    "HE_HPdr",
    "DE1_lt",
    "DE1_dg",
    "DE1_pr",
    "DE1_pt",
    "DE1_3",
    "DE1_31",
    "DE1_32",
    "HE_DMdg",
    "HE_DMdr",
    "HE_glu",
    "HE_fst",
    "HE_ht",
    "HE_wt",
    "HE_BMI",
)
CORRECTED_BP = ("HE_sbp_tr", "HE_dbp_tr")
EYE_REQUIRED = (
    *COMMON,
    "E_DRP_R",
    "E_DRP_L",
    "E_AMR_RT",
    "E_AMR_LT",
    "E_NMFP_RC",
    "E_NMFP_LC",
)

TEXT_FIELDS = {"ID", "ID_fam", "psu"}
ENDPOINTS = ("any_retinal_abnormality", "retinopathy_or_similar")
DOMAINS = ("hypertension_domain", "eligible_adult_reference")
FLAGS = {
    "patient_level_output_emitted": False,
    "small_cells_emitted": False,
    "private_cache_written": False,
    "raw_rows_written": False,
    "predictions_emitted": False,
    "bootstrap_draws_emitted": False,
    "model_scored": False,
    "model_fitted": False,
}
CODE = (
    Path(__file__).name,
    "bran_community_bp_contract_c1.py",
    "BRAN_COMMUNITY_BP_CONTRACT_C1.md",
    "test_bran_community_bp_contract_c1.py",
    "test_run_bran_community_bp_preflight_c2.py",
    "BRAN_COMMUNITY_BP_PREFLIGHT_C2_DESIGN.md",
)
DEPENDENCY_CODE = (
    # Code hashed with the run. It covers the metadata reader, the exact-header
    # reader and the shared lock, hash and JSON helpers imported above.
    "audit_knhanes_metadata_v1.py",
    "bran_knhanes_phase9_source.py",
    "run_bran_multisource_retinal_features_v2.py",
)
ALL_CODE = (*CODE, *DEPENDENCY_CODE)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError("bran_community_bp_preflight_c2_failed")


def _safe_source_path(relative: object) -> Path:
    require(isinstance(relative, str))
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts)
    path = SOURCE / rel
    require(
        path.is_file()
        and not path.is_symlink()
        and path.resolve().is_relative_to(SOURCE.resolve())
    )
    return path


def _header_types(columns: list[Mapping[str, Any]]) -> dict[str, str]:
    headers = boundary._header_lookup(columns)
    return {key: value["type"] for key, value in headers.items()}


def _required_fields(table: Mapping[str, Any]) -> tuple[str, ...]:
    if table["module"] == "all":
        return ALL_REQUIRED + (CORRECTED_BP if table["year"] == 2010 else ())
    return EYE_REQUIRED


def _check_table_metadata(table: Mapping[str, Any]) -> None:
    require(
        set(table)
        == {
            "year",
            "module",
            "member",
            "source_file",
            "source_sha256",
            "schema_sha256",
            "columns",
        }
    )
    require(table["year"] in YEARS and table["module"] in {"all", "eye"})
    require(table["member"] is None)
    require(len(table["source_sha256"]) == 64 and len(table["schema_sha256"]) == 64)
    types = _header_types(table["columns"])
    required = _required_fields(table)
    require(len({name.casefold() for name in required}) == len(required))
    for name in required:
        require(name.casefold() in types)
        expected = "text" if name in TEXT_FIELDS else "numeric"
        require(types[name.casefold()] == expected)
    # Corrected values are never used for 2011 and 2012. If a metadata version
    # carries them they must still be numeric, and they are set to NaN below so
    # the year rule always holds.
    if table["module"] == "all" and table["year"] != 2010:
        for name in CORRECTED_BP:
            if name.casefold() in types:
                require(types[name.casefold()] == "numeric")


def _select_tables(obj: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    require(isinstance(obj, Mapping) and obj.get("patient_rows_decoded") is False)
    tables: list[Mapping[str, Any]] = []
    for year in YEARS:
        for module in ("all", "eye"):
            matches = [
                table
                for table in obj.get("tables", [])
                if isinstance(table, Mapping)
                and table.get("year") == year
                and table.get("module") == module
                and table.get("member") is None
            ]
            require(len(matches) == 1)
            table = matches[0]
            _check_table_metadata(table)
            path = _safe_source_path(table["source_file"])
            require(sha(path) == table["source_sha256"])
            tables.append(table)
    require(len(tables) == 6)
    return tuple(tables)


def authenticate() -> tuple[Mapping[str, Any], ...]:
    """Check the hashes of the metadata and of the six original local source files."""

    require(sha(META) == META_SHA and sha(GUIDE) == GUIDE_SHA)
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
        "schema": "bran-community-bp-preflight-c2-protocol-v1",
        "status": "frozen_before_patient_rows",
        "years": list(YEARS),
        "domains": list(DOMAINS),
        "endpoints": list(ENDPOINTS),
        "minimum_each_class": 20,
        "count_rounding": "floor_to_20",
        "survey_weight": "wt_itvex/3",
        "survey_frame": "complete_context_linked_adult_reference_before_hypertension_or_eye_outcome_subsetting_not_all_national_participants",
        "survey_adequacy": "complete_context_linked_adult_reference_each_year_kstrata_requires_two_distinct_psus",
        "age": "reported_40_to_79",
        "primary_domain": "HE_HPdg==1 OR HE_HPdr==1",
        "reference_domain": "eligible_adult_frame_only_descriptive_support_context",
        "primary_endpoint": "E_AMR_RT/LT_any_retinal_abnormality_not_hypertensive_retinopathy",
        "secondary_endpoint": "E_DRP_R/L_retinopathy_or_similar_not_universal_diabetic_retinopathy",
        "corrected_bp": {
            "2010": "HE_sbp_tr/HE_dbp_tr_required",
            "2011": "HE_sbp_tr/HE_dbp_tr_not_used_nan_if_absent",
            "2012": "HE_sbp_tr/HE_dbp_tr_not_used_nan_if_absent",
        },
        "metadata_sha256": META_SHA,
        "guide_sha256": GUIDE_SHA,
        "sources": [
            {
                key: table[key]
                for key in (
                    "year",
                    "module",
                    "source_file",
                    "source_sha256",
                    "schema_sha256",
                )
            }
            for table in tables
        ],
        "code_sha256": {name: sha(ROOT / name) for name in CODE},
        "dependency_code_sha256": {
            name: sha(ROOT / name) for name in DEPENDENCY_CODE
        },
        "privacy": FLAGS,
    }


def _table_for(
    tables: tuple[Mapping[str, Any], ...], year: int, module: str
) -> Mapping[str, Any]:
    matches = [table for table in tables if table["year"] == year and table["module"] == module]
    require(len(matches) == 1)
    return matches[0]


def _read_table(
    table: Mapping[str, Any],
    reader_factory: Callable[..., Any] = SAS7BDATReader,
) -> Mapping[str, np.ndarray]:
    """Read one hash-checked table after its headers match the metadata exactly."""

    path = _safe_source_path(table["source_file"])
    require(sha(path) == table["source_sha256"])
    headers = boundary._header_lookup(table["columns"])
    required = _required_fields(table)
    with path.open("rb") as stream:
        require(metadata.read_metadata(stream, reader_factory) == table["columns"])
    with path.open("rb") as stream:
        reader = reader_factory(stream, convert_header_text=False, blank_missing=False)
        try:
            require(getattr(reader, "_current_row_in_file_index", None) == 0)
            frame = reader.read()
        finally:
            reader.close()
    columns = dict(boundary._frame_columns(frame, list(required), headers))
    require(np.all(columns["year"] == table["year"]))
    if table["module"] == "all" and table["year"] != 2010:
        n = columns["year"].shape[0]
        columns["HE_sbp_tr"] = np.full(n, np.nan, dtype=np.float64)
        columns["HE_dbp_tr"] = np.full(n, np.nan, dtype=np.float64)
    return columns


def _aligned_numeric(
    all_columns: Mapping[str, np.ndarray], name: str, positions: np.ndarray
) -> np.ndarray:
    output = np.full(positions.shape[0], np.nan, dtype=np.float64)
    good = positions >= 0
    source = np.asarray(all_columns[name], dtype=np.float64)
    output[good] = source[positions[good]]
    return output


def _aligned_text(
    all_columns: Mapping[str, np.ndarray], name: str, positions: np.ndarray
) -> np.ndarray:
    source = np.asarray(all_columns[name])
    output = np.empty(positions.shape[0], dtype=source.dtype)
    output[:] = ""
    good = positions >= 0
    output[good] = source[positions[good]]
    return output


def align_inputs(
    all_columns: Mapping[str, np.ndarray], eye_columns: Mapping[str, np.ndarray]
) -> CommunityBPInputs:
    """Exact ALL to EYE alignment. Failed links stay masked and never count as negatives."""

    linkage = validate_all_eye_linkage(
        all_id=all_columns["ID"],
        all_year=all_columns["year"],
        all_age=all_columns["age"],
        all_sex=all_columns["sex"],
        all_id_fam=all_columns["ID_fam"],
        eye_id=eye_columns["ID"],
        eye_year=eye_columns["year"],
        eye_age=eye_columns["age"],
        eye_sex=eye_columns["sex"],
        eye_id_fam=eye_columns["ID_fam"],
    )
    positions = linkage.all_index_for_eye
    n = positions.shape[0]
    numeric = {
        name: _aligned_numeric(all_columns, name, positions)
        for name in (
            "HE_prg",
            "wt_itvex",
            "kstrata",
            "HE_sbp1",
            "HE_dbp1",
            "HE_sbp2",
            "HE_dbp2",
            "HE_sbp3",
            "HE_dbp3",
            "HE_sbp",
            "HE_dbp",
            "HE_sbp_tr",
            "HE_dbp_tr",
            "DI1_lt",
            "DI1_dg",
            "DI1_pr",
            "DI1_pt",
            "DI1_2",
            "HE_HPdg",
            "HE_HPdr",
            "DE1_lt",
            "DE1_dg",
            "DE1_pr",
            "DE1_pt",
            "DE1_3",
            "DE1_31",
            "DE1_32",
            "HE_DMdg",
            "HE_DMdr",
            "HE_glu",
            "HE_fst",
            "HE_ht",
            "HE_wt",
            "HE_BMI",
        )
    }
    numeric.update(
        {
            name: np.asarray(eye_columns[name], dtype=np.float64).copy()
            for name in (
                "E_AMR_RT",
                "E_AMR_LT",
                "E_DRP_R",
                "E_DRP_L",
                "E_NMFP_RC",
                "E_NMFP_LC",
            )
        }
    )
    return CommunityBPInputs(
        linked_valid=linkage.linked.copy(),
        year=np.asarray(eye_columns["year"], dtype=np.float64).copy(),
        age=np.asarray(eye_columns["age"], dtype=np.float64).copy(),
        sex=np.asarray(eye_columns["sex"], dtype=np.float64).copy(),
        pregnancy=numeric["HE_prg"],
        wt_itvex=numeric["wt_itvex"],
        psu=_aligned_text(all_columns, "psu", positions),
        kstrata=numeric["kstrata"],
        he_sbp1=numeric["HE_sbp1"],
        he_dbp1=numeric["HE_dbp1"],
        he_sbp2=numeric["HE_sbp2"],
        he_dbp2=numeric["HE_dbp2"],
        he_sbp3=numeric["HE_sbp3"],
        he_dbp3=numeric["HE_dbp3"],
        he_sbp=numeric["HE_sbp"],
        he_dbp=numeric["HE_dbp"],
        he_sbp_tr=numeric["HE_sbp_tr"],
        he_dbp_tr=numeric["HE_dbp_tr"],
        di1_lt=numeric["DI1_lt"],
        di1_dg=numeric["DI1_dg"],
        di1_pr=numeric["DI1_pr"],
        di1_pt=numeric["DI1_pt"],
        di1_2=numeric["DI1_2"],
        he_hp_dg=numeric["HE_HPdg"],
        he_hp_dr=numeric["HE_HPdr"],
        de1_lt=numeric["DE1_lt"],
        de1_dg=numeric["DE1_dg"],
        de1_pr=numeric["DE1_pr"],
        de1_pt=numeric["DE1_pt"],
        de1_3=numeric["DE1_3"],
        de1_31=numeric["DE1_31"],
        de1_32=numeric["DE1_32"],
        he_dm_dg=numeric["HE_DMdg"],
        he_dm_dr=numeric["HE_DMdr"],
        he_glu=numeric["HE_glu"],
        he_fst=numeric["HE_fst"],
        he_ht=numeric["HE_ht"],
        he_wt=numeric["HE_wt"],
        he_bmi=numeric["HE_BMI"],
        e_amr_rt=numeric["E_AMR_RT"],
        e_amr_lt=numeric["E_AMR_LT"],
        e_drp_r=numeric["E_DRP_R"],
        e_drp_l=numeric["E_DRP_L"],
        e_nmfp_rc=numeric["E_NMFP_RC"],
        e_nmfp_lc=numeric["E_NMFP_LC"],
    )


def concatenate_inputs(values: tuple[CommunityBPInputs, ...]) -> CommunityBPInputs:
    require(values)
    return CommunityBPInputs(
        **{
            field.name: np.concatenate([getattr(value, field.name) for value in values])
            for field in dataclasses.fields(CommunityBPInputs)
        }
    )


def _psu_text(value: object) -> str | None:
    if isinstance(value, (bytes, np.bytes_)):
        try:
            text = bytes(value).decode("utf-8")
        except UnicodeDecodeError:
            return None
    elif isinstance(value, (str, np.str_)):
        text = str(value)
    else:
        return None
    text = text.strip()
    return text or None


def survey_design_adequacy(
    year: np.ndarray,
    kstrata: np.ndarray,
    psu: np.ndarray,
    full_adult_frame: np.ndarray,
) -> dict[str, object]:
    """Return a boolean and a reason for the linked complete-context adult frame.

    PSU multiplicity is evaluated before any hypertension, disease, eye or
    outcome subsetting. It describes this frame only, not all national
    participants.
    """

    require(
        all(
            type(value) is np.ndarray and value.ndim == 1
            for value in (year, kstrata, psu, full_adult_frame)
        )
    )
    n = year.shape[0]
    require(kstrata.shape[0] == n and psu.shape[0] == n and full_adult_frame.shape[0] == n)
    groups: dict[tuple[int, int], set[str]] = {}
    for index in np.flatnonzero(full_adult_frame):
        if (
            not np.isfinite(year[index])
            or year[index] != np.floor(year[index])
            or int(year[index]) not in YEARS
            or not np.isfinite(kstrata[index])
            or kstrata[index] != np.floor(kstrata[index])
            or kstrata[index] <= 0
        ):
            continue
        text = _psu_text(psu[index])
        if text is None:
            continue
        key = (int(year[index]), int(kstrata[index]))
        groups.setdefault(key, set()).add(text)
    if not groups:
        return {"adequate": False, "reason": "no_design_valid_adult_frame"}
    if {year_key for year_key, _ in groups} != set(YEARS):
        return {"adequate": False, "reason": "missing_year_in_design_frame"}
    if any(len(psus) < 2 for psus in groups.values()):
        return {"adequate": False, "reason": "less_than_two_psus_in_year_stratum"}
    return {"adequate": True, "reason": "adequate"}


def release_cell(
    target: np.ndarray,
    use: np.ndarray,
    *,
    survey_adequate: bool,
) -> dict[str, object]:
    require(
        type(target) is np.ndarray
        and type(use) is np.ndarray
        and target.ndim == 1
        and use.ndim == 1
        and target.shape == use.shape
        and use.dtype.kind == "b"
        and target.dtype.kind in "fiu"
    )
    valid = use & np.isfinite(target)
    require(np.isin(target[valid], [0.0, 1.0]).all())
    supported = bool(
        survey_adequate
        and np.count_nonzero(target[valid] == 1) >= 20
        and np.count_nonzero(target[valid] == 0) >= 20
    )
    return {
        "support": "qualified" if supported else "insufficient_suppressed",
        "eligible_n_rounded_down_to_20": int(valid.sum() // 20 * 20) if supported else None,
    }


def support_summary(
    contract: Any,
    survey_adequate: bool,
) -> dict[str, dict[str, dict[str, object]]]:
    targets = {
        "any_retinal_abnormality": contract.amr_target,
        "retinopathy_or_similar": contract.drp_target,
    }
    valid = {
        "any_retinal_abnormality": contract.amr_valid,
        "retinopathy_or_similar": contract.drp_valid,
    }
    domain_masks = {
        "hypertension_domain": contract.eligible_adult_frame & contract.hypertension_domain,
        "eligible_adult_reference": contract.eligible_adult_frame,
    }
    return {
        domain: {
            endpoint: release_cell(
                targets[endpoint],
                domain_mask & valid[endpoint],
                survey_adequate=survey_adequate,
            )
            for endpoint in ENDPOINTS
        }
        for domain, domain_mask in domain_masks.items()
    }


def validate_aggregate(aggregate: Mapping[str, Any], protocol_pin: str) -> None:
    require(
        set(aggregate)
        == {"schema", "status", "protocol_sha256", "survey_design", "support", *FLAGS}
    )
    require(
        aggregate["schema"] == "bran-community-bp-preflight-c2-aggregate-v1"
        and aggregate["status"] == "completed"
        and aggregate["protocol_sha256"] == protocol_pin
    )
    require(
        all(aggregate[key] is value for key, value in FLAGS.items())
        and set(aggregate["support"]) == set(DOMAINS)
    )
    design = aggregate["survey_design"]
    require(
        isinstance(design, Mapping)
        and set(design) == {"adequate", "reason"}
        and type(design["adequate"]) is bool
        and design["reason"]
        in {
            "adequate",
            "no_design_valid_adult_frame",
            "missing_year_in_design_frame",
            "less_than_two_psus_in_year_stratum",
        }
    )
    # A failed design check may not coexist with a qualified cell, and the
    # reason must agree with the boolean.
    require(design["adequate"] is (design["reason"] == "adequate"))
    for cells in aggregate["support"].values():
        require(set(cells) == set(ENDPOINTS))
        for cell in cells.values():
            require(set(cell) == {"support", "eligible_n_rounded_down_to_20"})
            n = cell["eligible_n_rounded_down_to_20"]
            require(
                (
                    cell["support"] == "insufficient_suppressed"
                    and n is None
                )
                or (
                    cell["support"] == "qualified"
                    and type(n) is int
                    and n >= 40
                    and n % 20 == 0
                )
            )
            if design["adequate"] is False:
                require(
                    cell["support"] == "insufficient_suppressed"
                    and n is None
                )


def _attempt_path(attempt: int) -> Path:
    require(type(attempt) is int and 1 <= attempt <= 99)
    path = ROOT / f"BRAN_COMMUNITY_BP_PREFLIGHT_C2_ATTEMPT{attempt}"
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
    actual = {entry.name for entry in frozen.iterdir()}
    require(actual == set(expected))
    observed: dict[str, str] = {}
    for name, digest in expected.items():
        path = frozen / name
        require(path.is_file() and not path.is_symlink())
        observed[name] = sha(path)
        require(observed[name] == digest)
    return observed


def _expected_manifest(protocol_pin: str, aggregate_path: Path) -> dict[str, Any]:
    return {
        "protocol_sha256": protocol_pin,
        "aggregate_sha256": sha(aggregate_path),
        **FLAGS,
    }


def _validate_terminal_equality(
    protocol_pin: str,
    aggregate_path: Path,
    manifest: Mapping[str, Any],
    completed: Mapping[str, Any],
) -> None:
    expected_manifest = _expected_manifest(protocol_pin, aggregate_path)
    require(dict(manifest) == expected_manifest)
    expected_completed = {
        "status": "authenticated",
        "source_postauthenticated": True,
        "code_postauthenticated": True,
        **expected_manifest,
    }
    require(dict(completed) == expected_completed)


def audit_attempt(attempt: int) -> Mapping[str, Any]:
    """Audit a completed attempt without opening any SAS reader or source rows."""

    out = _attempt_path(attempt)
    completed_path = out / "completed.json"
    failure_path = out / "failure.json"
    require(completed_path.exists() ^ failure_path.exists())
    # Only a completed run can be audited. A failed run is never marked as an
    # audited success.
    require(completed_path.is_file() and not failure_path.exists())
    require(not (out / "audit_receipt.json").exists())
    require(
        {entry.name for entry in out.iterdir()}
        == {"protocol.json", "aggregate.json", "manifest.json", "completed.json", "frozen_code"}
    )

    protocol_path = out / "protocol.json"
    aggregate_path = out / "aggregate.json"
    manifest_path = out / "manifest.json"
    saved_protocol = _read_json(protocol_path)
    current_protocol = protocol(authenticate())
    require(dict(saved_protocol) == current_protocol)
    protocol_pin = sha(protocol_path)
    frozen_hashes = _validate_frozen_code(saved_protocol, out / "frozen_code")

    aggregate = _read_json(aggregate_path)
    validate_aggregate(aggregate, protocol_pin)
    manifest = _read_json(manifest_path)
    completed = _read_json(completed_path)
    _validate_terminal_equality(protocol_pin, aggregate_path, manifest, completed)

    source_hashes = {
        f"{source['year']}_{source['module']}": source["source_sha256"]
        for source in current_protocol["sources"]
    }
    receipt = {
        "schema": "bran-community-bp-preflight-c2-audit-receipt-v1",
        "status": "audit_passed",
        "attempt": attempt,
        "protocol_sha256": protocol_pin,
        "metadata_sha256": current_protocol["metadata_sha256"],
        "guide_sha256": current_protocol["guide_sha256"],
        "source_sha256": source_hashes,
        "code_sha256": current_protocol["code_sha256"],
        "dependency_code_sha256": current_protocol["dependency_code_sha256"],
        "frozen_code_sha256": frozen_hashes,
        "aggregate_sha256": sha(aggregate_path),
        "manifest_sha256": sha(manifest_path),
        "completed_sha256": sha(completed_path),
        "aggregate_validated": True,
        "terminal": "completed.json",
        "privacy": FLAGS,
    }
    write_json(out / "audit_receipt.json", receipt)
    return receipt


def execute(attempt: int, state: dict[str, Any]) -> None:
    require(type(attempt) is int and 1 <= attempt <= 99)
    tables = authenticate()
    frozen_protocol = protocol(tables)
    out = ROOT / f"BRAN_COMMUNITY_BP_PREFLIGHT_C2_ATTEMPT{attempt}"
    require(not out.exists() and not out.is_symlink())
    out.mkdir()
    state["owned"] = out
    write_json(out / "protocol.json", frozen_protocol)
    protocol_pin = sha(out / "protocol.json")
    frozen = out / "frozen_code"
    frozen.mkdir()
    for key in ("code_sha256", "dependency_code_sha256"):
        for name, digest in frozen_protocol[key].items():
            shutil.copyfile(ROOT / name, frozen / name)
            require(sha(frozen / name) == digest)

    state["phase"] = "private_source_read_and_exact_join"
    yearly: list[CommunityBPInputs] = []
    for year in YEARS:
        all_columns = _read_table(_table_for(tables, year, "all"))
        eye_columns = _read_table(_table_for(tables, year, "eye"))
        yearly.append(align_inputs(all_columns, eye_columns))
        del all_columns, eye_columns
    inputs = concatenate_inputs(tuple(yearly))
    del yearly
    contract = prepare_community_bp_contract(inputs)

    state["phase"] = "support_only_aggregate"
    design = survey_design_adequacy(
        inputs.year, inputs.kstrata, inputs.psu, contract.eligible_adult_frame
    )
    support = support_summary(contract, bool(design["adequate"]))
    aggregate = {
        "schema": "bran-community-bp-preflight-c2-aggregate-v1",
        "status": "completed",
        "protocol_sha256": protocol_pin,
        "survey_design": design,
        "support": support,
        **FLAGS,
    }
    validate_aggregate(aggregate, protocol_pin)
    write_json(out / "aggregate.json", aggregate)
    manifest = {
        "protocol_sha256": protocol_pin,
        "aggregate_sha256": sha(out / "aggregate.json"),
        **FLAGS,
    }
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


def safe_site(exc: BaseException) -> dict[str, object] | None:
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
    state: dict[str, Any] = {"owned": None, "phase": "authentication"}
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
            if owned is not None and not (owned / "completed.json").exists():
                write_json(
                    owned / "failure.json",
                    {
                        "status": "technical_failure",
                        "phase": state["phase"],
                        "code_site": safe_site(exc),
                        **FLAGS,
                    },
                )
    status = "audit_passed" if audit and ok else "completed" if ok else "not_completed"
    print(json.dumps({"status": status, "phase": state["phase"], **FLAGS}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
