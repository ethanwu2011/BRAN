"""D13 diagnostic that splits the CGM file check into separate stages.

The original check, cgm_presence in bran_independent_phenotype_preflight_io_v1, returns
one Boolean per file. diagnose reports the stages separately (JSON shape, participant
identity, schema and cadence, glucose reading validity, duplicate consistency and
ten-day coverage) and requires the original Boolean to equal the AND of the six stage
flags. support_report turns the flags into support flags per cohort, stage and fold
role, without counts.
"""

from __future__ import annotations

import io
import json
from typing import Any

import numpy as np

import bran_independent_phenotype_preflight_io_v1 as old
from bran_cgm_added_value_kernel_v1 import _support_flags


STAGES = (
    "json_shape",
    "identity",
    "schema_cadence",
    "egv_validity",
    "duplicate_consistency",
    "first_ten_day_coverage",
    "original_all_conditions",
)
FLAGS = (
    "discovery_at_least_80",
    "validation_at_least_40",
    "replication_at_least_40",
    "each_discovery_inner_fold_at_least_10",
)
SCHEMA = "bran-cgm-orthogonal-source-diagnostic-d13-v1"
SOURCE_LAYOUT = old.PARAMETERS["cgm_layout"]
SOURCE_MAX_FILE_BYTES = old.PARAMETERS["cgm_max_file_bytes"]
ORIGINAL_WINDOW_DAYS = old.PARAMETERS["cgm_window_days"]
ORIGINAL_MINIMUM_SLOTS = old.PARAMETERS["cgm_minimum_occupied_slots"]
ORIGINAL_SLOT_SECONDS = old.PARAMETERS["cgm_slot_seconds"]


class CGMOrthogonalError(ValueError):
    """Error raised by this module. The message is a fixed string."""


def require(condition: bool) -> None:
    if not condition:
        raise CGMOrthogonalError("cgm_orthogonal_contract_failed") from None


def _shape(obj: Any) -> bool:
    if type(obj) is not dict or type(obj.get("header")) is not dict:
        return False
    body = obj.get("body")
    records = body.get("cgm") if type(body) is dict else None
    return type(records) is list and 0 < len(records) <= 50000


def _schema_cadence(header: dict[str, Any]) -> bool:
    try:
        schema = header["schema_id"]
        acquisition = header["acquisition_rate"]
        window = acquisition["time_window"]
        return bool(
            schema["namespace"] == "omh"
            and schema["name"] == "blood-glucose"
            and type(schema["version"]) in (int, float)
            and schema["version"] == 3
            and type(acquisition["number_of_times"]) in (int, float)
            and acquisition["number_of_times"] == 1
            and type(window["value"]) in (int, float)
            and window["value"] == 5
            and window["unit"] == "min"
        )
    except (KeyError, TypeError, AttributeError):
        return False


def _egv_flags(records: list[Any]) -> tuple[bool, bool, bool]:
    readings: dict[Any, float] = {}
    conflict = False
    try:
        for record in records:
            if not (type(record) is dict and type(record["event_type"]) is str):
                return False, False, False
            if record["event_type"] != "EGV":
                continue
            interval = record["effective_time_frame"]["time_interval"]
            timestamp = old._time(interval["start_date_time"])
            if timestamp != old._time(interval["end_date_time"]):
                return False, False, False
            glucose = record["blood_glucose"]
            value = old._number(glucose["value"])
            if not (glucose["unit"] == "mg/dL" and value is not None and value > 0):
                return False, False, False
            if timestamp in readings and readings[timestamp] != value:
                conflict = True
            else:
                readings[timestamp] = value
        if not readings:
            return False, False, False
        start = min(readings)
        slots = {
            int((timestamp - start).total_seconds() // ORIGINAL_SLOT_SECONDS)
            for timestamp in readings
            if 0 <= (timestamp - start).total_seconds() < ORIGINAL_WINDOW_DAYS * 86400
        }
        return True, not conflict, len(slots) >= ORIGINAL_MINIMUM_SLOTS
    except (old.PhenotypePreflightError, ValueError, TypeError, KeyError, OverflowError, RecursionError, AttributeError):
        return False, False, False


def diagnose(handle: Any, expected_id: str) -> tuple[bool, ...]:
    """Return one Boolean per stage in STAGES for one CGM file."""
    raw = handle.read()
    require(type(raw) is str and type(expected_id) is str)
    flags = [False] * len(STAGES)
    try:
        obj = json.loads(raw, object_pairs_hook=old._unique_object, parse_constant=lambda _: None)
        if _shape(obj):
            flags[0] = True
            header = obj["header"]
            if header.get("patient_id") == "AIREADI-" + expected_id:
                flags[1] = True
                flags[2] = _schema_cadence(header)
                flags[3], flags[4], flags[5] = _egv_flags(obj["body"]["cgm"])
    except (old.PhenotypePreflightError, ValueError, TypeError, KeyError, OverflowError, RecursionError):
        pass
    original = old.cgm_presence(io.StringIO(raw), expected_id)
    flags[6] = original
    require(original is all(flags[:6]))
    return tuple(flags)


def support_report(
    masks: np.ndarray,
    memberships: dict[str, np.ndarray],
    outer: np.ndarray,
) -> dict[str, Any]:
    """Turn per-file stage flags into support flags per cohort, stage and fold role."""
    require(type(masks) is np.ndarray and masks.dtype == np.dtype(bool) and masks.ndim == 2)
    n = masks.shape[0]
    require(masks.shape == (n, len(STAGES)))
    require(type(outer) is np.ndarray and outer.shape == (n,) and outer.dtype.kind in "iu")
    require(set(outer.tolist()) == set(range(5)))
    require(type(memberships) is dict and set(memberships) == set(old.COHORTS))
    require(all(type(value) is np.ndarray and value.shape == (n,) and value.dtype == np.dtype(bool) for value in memberships.values()))
    require(not np.any(masks[:, 1:] & ~masks[:, [0]]))
    require(not np.any(masks[:, 3:6] & ~masks[:, [1]]))
    require(not np.any(masks[:, 4:6] & ~masks[:, [3]]))
    require(np.array_equal(masks[:, 6], np.all(masks[:, :6], axis=1)))
    report = {
        "schema": SCHEMA,
        "status": "count_free_source_diagnostic_only",
        "models_fitted": 0,
        "target_values_computed": False,
        "patient_content_serialized": False,
        "clinical_endpoint_admitted": False,
        "support": {
            cohort: {
                stage: _support_flags(memberships[cohort] & masks[:, column], outer)
                for column, stage in enumerate(STAGES)
            }
            for cohort in old.COHORTS
        },
    }
    validate_report(report)
    return report


def validate_report(report: dict[str, Any]) -> None:
    require(type(report) is dict and set(report) == {
        "schema", "status", "models_fitted", "target_values_computed",
        "patient_content_serialized", "clinical_endpoint_admitted", "support",
    })
    require(report["schema"] == SCHEMA and report["status"] == "count_free_source_diagnostic_only")
    require(type(report["models_fitted"]) is int and report["models_fitted"] == 0)
    require(all(report[key] is False for key in (
        "target_values_computed", "patient_content_serialized", "clinical_endpoint_admitted",
    )))
    support = report["support"]
    require(type(support) is dict and set(support) == set(old.COHORTS))
    for cohort in old.COHORTS:
        stage_support = support[cohort]
        require(type(stage_support) is dict and set(stage_support) == set(STAGES))
        for stage in STAGES:
            flags = stage_support[stage]
            require(type(flags) is dict and set(flags) == set(FLAGS))
            require(all(type(flags[key]) is bool for key in FLAGS))
        for flag in FLAGS:
            if stage_support["original_all_conditions"][flag]:
                require(all(stage_support[stage][flag] for stage in STAGES[:-1]))
