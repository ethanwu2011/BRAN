"""Source-only attribution of support for the D40 observed CGM rules (D44).

No source paths, outcomes, clinical values or exact counts leave this module.
This report does not change the original D13 and D17 declared-rate failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
import io
import json
import math
from typing import Iterable, Mapping

import numpy as np

import bran_cgm_clinical_ready_d22 as d22
import bran_cgm_observed_visit_d40 as d40
import bran_cgm_orthogonal_diagnostic_d13 as d13
import bran_cgm_visit_window_d30 as d30


SCHEMA = "bran-joint-source-diagnostic-d44-v1"
ERROR = "bran_joint_source_diagnostic_d44_contract_failed"
STAGES = (
    "participant_unique", "study_date_strict", "visit_exact_one",
    "visit_id_nonzero", "visit_id_global_unique", "canonical_visit",
    "hba1c_source_present", "hba1c_value_finite_positive_all",
    "hba1c_unit_percent_all", "hba1c_measurement_date_strict_all",
    "hba1c_visit_date_equal_all", "hba1c_strict_date_candidate_present",
    "hba1c_link_direct_all", "hba1c_link_date_only_all",
    "hba1c_link_compatible_all", "hba1c_signature_all_rows_consistent",
    "hba1c_signature_date_candidates_consistent", "hba1c_d30_admission",
    "hba1c_qualified_without_cgm", "cgm_source_present",
    "cgm_json_header_shape", "cgm_header_identity", "cgm_schema_identity",
    "cgm_egv_point_validity", "cgm_duplicate_consistency",
    "cgm_visit_window_coverage", "cgm_d40_qualification",
    "cgm_qualified_without_hba1c", "joint_hba1c_cgm_qualified",
)
ROLE_FLAGS = (
    "discovery_at_least_80", "validation_at_least_40",
    "replication_at_least_40", "each_discovery_inner_fold_at_least_10",
)
_REQUIRED_HBA1C = (
    "person_id", "measurement_source_value", "value_as_number",
    "measurement_date", "visit_occurrence_id", "unit_source_value",
    "unit_concept_id",
)
_OPTIONAL_SIGNATURE = (
    "measurement_concept_id", "measurement_datetime", "measurement_time",
)


class JointSourceDiagnosticD44Error(ValueError):
    """Source check failure with no data in its message."""


def _fail() -> None:
    raise JointSourceDiagnosticD44Error(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePersonDiagnostic:
    evaluated: tuple[bool, ...]
    passed: tuple[bool, ...]

    def __repr__(self) -> str:
        return "<PrivatePersonDiagnostic withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _valid_private(value: object) -> bool:
    return (type(value) is PrivatePersonDiagnostic
            and type(value.evaluated) is tuple and type(value.passed) is tuple
            and len(value.evaluated) == len(STAGES)
            and len(value.passed) == len(STAGES)
            and all(type(flag) is bool for flag in value.evaluated + value.passed)
            and all(not passed or evaluated for evaluated, passed
                    in zip(value.evaluated, value.passed)))


def private_equal(left: object, right: object) -> bool:
    """Compare only complete private Boolean masks for independent replay."""
    return (_valid_private(left) and _valid_private(right)
            and left.evaluated == right.evaluated and left.passed == right.passed)


def _rows(value: Iterable[Mapping[str, str]], required: tuple[str, ...]) -> tuple:
    try:
        rows = tuple(value)
        if any(not isinstance(row, Mapping)
               or any(key not in row or type(row[key]) is not str for key in required)
               for row in rows):
            _fail()
        return rows
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def _valid_day(value: str) -> bool:
    try:
        d30._day(value)
        return True
    except Exception:
        return False


def _signature(row: Mapping[str, str]) -> tuple[str, ...] | None:
    if any(type(row.get(key, "")) is not str for key in _OPTIONAL_SIGNATURE):
        return None
    return (tuple(row[key] for key in _REQUIRED_HBA1C)
            + tuple(row.get(key, "") for key in _OPTIONAL_SIGNATURE))


def _positive(value: str) -> bool:
    try:
        numeric = float(value)
        return math.isfinite(numeric) and numeric > 0
    except (ValueError, OverflowError):
        return False


def _cgm_components(text: str, person_id: str) -> tuple[bool, bool, bool, bool,
                                                          bool, dict | None]:
    """Return shape, identity, schema, EGV, duplicate and validated points."""
    try:
        if len(text.encode("utf-8")) > d13.SOURCE_MAX_FILE_BYTES:
            return False, False, False, False, False, None
        root = json.load(io.StringIO(text), object_pairs_hook=d13.old._unique_object,
                         parse_constant=lambda _value: None)
        if not d13._shape(root):
            return False, False, False, False, False, None
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return False, False, False, False, False, None
    header = root["header"]
    identity = header.get("patient_id") == "AIREADI-" + person_id
    schema = header.get("schema_id")
    schema_ok = (type(schema) is dict and schema.get("namespace") == "omh"
                 and schema.get("name") == "blood-glucose"
                 and type(schema.get("version")) in (int, float)
                 and schema["version"] == 3)
    if not (identity and schema_ok):
        return True, identity, schema_ok, False, False, None
    readings = {}
    has_egv = False
    conflict = False
    try:
        for record in root["body"]["cgm"]:
            if type(record) is not dict or type(record.get("event_type")) is not str:
                return True, identity, schema_ok, False, False, None
            if record["event_type"] != "EGV":
                continue
            has_egv = True
            interval = record["effective_time_frame"]["time_interval"]
            timestamp = d13.old._time(interval["start_date_time"])
            end = d13.old._time(interval["end_date_time"])
            glucose = record["blood_glucose"]
            value = d13.old._number(glucose["value"])
            if timestamp != end or glucose["unit"] != "mg/dL" or value is None or value <= 0:
                return True, identity, schema_ok, False, False, None
            if timestamp in readings and readings[timestamp] != value:
                conflict = True
            readings[timestamp] = value
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return True, identity, schema_ok, False, False, None
    if not has_egv:
        return True, identity, schema_ok, False, False, None
    if conflict:
        return True, identity, schema_ok, True, False, None
    try:
        verified = d40._validated_points(text, person_id)
    except d40.CGMObservedVisitD40Error:
        return True, identity, schema_ok, False, False, None
    if verified != readings:
        _fail()
    return True, identity, schema_ok, True, True, readings


def diagnose_person(
    expected_person_id: str,
    participant_rows: Iterable[Mapping[str, str]],
    visit_rows: Iterable[Mapping[str, str]],
    hba1c_rows: Iterable[Mapping[str, str]],
    trace_text: str | None,
    *,
    global_visit_ids_unique: bool,
) -> PrivatePersonDiagnostic:
    """Classify one original person without source IO or clinical summaries."""
    if (not d40._person_id(expected_person_id)
            or type(global_visit_ids_unique) is not bool
            or trace_text is not None and type(trace_text) is not str):
        _fail()
    participants = _rows(participant_rows, ("person_id", "study_visit_date"))
    visits = _rows(visit_rows, ("person_id", "visit_occurrence_id", "visit_start_date"))
    measurements = _rows(hba1c_rows, _REQUIRED_HBA1C)
    evaluated = {stage: False for stage in STAGES}
    passed = {stage: False for stage in STAGES}

    def mark(stage: str, condition: bool) -> None:
        evaluated[stage] = True
        passed[stage] = bool(condition)

    owned = [row for row in participants if row["person_id"] == expected_person_id]
    mark("participant_unique", len(owned) == 1)
    day_text = owned[0]["study_visit_date"] if len(owned) == 1 else None
    if day_text is not None:
        mark("study_date_strict", _valid_day(day_text))
    date_ok = passed["study_date_strict"]
    matched = [row for row in visits
               if date_ok and row["person_id"] == expected_person_id
               and row["visit_start_date"] == day_text]
    if date_ok:
        mark("visit_exact_one", len(matched) == 1)
    if passed["visit_exact_one"]:
        visit_id = matched[0]["visit_occurrence_id"]
        mark("visit_id_nonzero", visit_id not in {"", "0"}
             and visit_id.strip() == visit_id)
    mark("visit_id_global_unique", global_visit_ids_unique)
    mark("canonical_visit", all(passed[key] for key in (
        "participant_unique", "study_date_strict", "visit_exact_one",
        "visit_id_nonzero", "visit_id_global_unique")))
    canonical = None
    if passed["canonical_visit"]:
        try:
            canonical = d40.select_canonical_visit(participants, visits, expected_person_id)
        except d40.CGMObservedVisitD40Error:
            _fail()

    candidates = [row for row in measurements
                  if row["person_id"] == expected_person_id
                  and d30._hba1c_source(row["measurement_source_value"])]
    mark("hba1c_source_present", bool(candidates))
    if candidates:
        mark("hba1c_value_finite_positive_all",
             all(_positive(row["value_as_number"]) for row in candidates))
        mark("hba1c_unit_percent_all",
             all(row["unit_source_value"] == "%"
                 and row["unit_concept_id"] in {"", "0", "8554"}
                 for row in candidates))
        strict = [_valid_day(row["measurement_date"]) for row in candidates]
        mark("hba1c_measurement_date_strict_all", all(strict))
        signatures = [_signature(row) for row in candidates]
        mark("hba1c_signature_all_rows_consistent",
             all(signature is not None for signature in signatures)
             and len(set(signatures)) == 1)
        if date_ok:
            mark("hba1c_visit_date_equal_all",
                 all(valid and row["measurement_date"] == day_text
                     for row, valid in zip(candidates, strict)))
            date_candidates = [row for row, valid in zip(candidates, strict)
                               if valid and row["measurement_date"] == day_text]
            mark("hba1c_strict_date_candidate_present", bool(date_candidates))
            if date_candidates:
                selected_signatures = [_signature(row) for row in date_candidates]
                mark("hba1c_signature_date_candidates_consistent",
                     all(signature is not None for signature in selected_signatures)
                     and len(set(selected_signatures)) == 1)
        if canonical is not None:
            visit_id = canonical.canonical_visit_id
            mark("hba1c_link_direct_all",
                 all(row["visit_occurrence_id"] == visit_id for row in candidates))
            mark("hba1c_link_date_only_all",
                 all(row["visit_occurrence_id"] in {"", "0"} for row in candidates))
            mark("hba1c_link_compatible_all",
                 all(row["visit_occurrence_id"] in {"", "0", visit_id}
                     for row in candidates))
            try:
                admitted = d40.admit_visit_hba1c(measurements, canonical)
                mark("hba1c_d30_admission", admitted is not None)
            except d40.CGMObservedVisitD40Error:
                mark("hba1c_d30_admission", False)
    if canonical is not None and not evaluated["hba1c_d30_admission"]:
        mark("hba1c_d30_admission", False)
    mark("hba1c_qualified_without_cgm",
         passed["canonical_visit"] and passed["hba1c_d30_admission"])

    mark("cgm_source_present", trace_text is not None)
    if trace_text is not None:
        shape, identity, schema, egv, duplicate, points = _cgm_components(
            trace_text, expected_person_id)
        mark("cgm_json_header_shape", shape)
        if shape:
            mark("cgm_header_identity", identity)
            mark("cgm_schema_identity", schema)
        if shape and identity and schema:
            mark("cgm_egv_point_validity", egv)
            if egv:
                mark("cgm_duplicate_consistency", duplicate)
        if points is not None and canonical is not None:
            start = datetime.combine(canonical.study_visit_date + timedelta(days=1),
                                     time.min, tzinfo=timezone.utc)
            end = start + timedelta(seconds=d22.WINDOW_SECONDS)
            slots = {int((timestamp - start).total_seconds() // d22.SLOT_SECONDS)
                     for timestamp in points if start <= timestamp < end}
            mark("cgm_visit_window_coverage",
                 len(slots) >= d22.MINIMUM_OCCUPIED_SLOTS)
    if canonical is not None:
        mark("cgm_d40_qualification", all(passed[key] for key in (
            "cgm_source_present", "cgm_json_header_shape", "cgm_header_identity",
            "cgm_schema_identity", "cgm_egv_point_validity",
            "cgm_duplicate_consistency", "cgm_visit_window_coverage")))
    mark("cgm_qualified_without_hba1c",
         passed["canonical_visit"] and passed["cgm_d40_qualification"])
    mark("joint_hba1c_cgm_qualified",
         passed["hba1c_qualified_without_cgm"]
         and passed["cgm_qualified_without_hba1c"])
    result = PrivatePersonDiagnostic(tuple(evaluated.values()), tuple(passed.values()))
    if not _valid_private(result):
        _fail()
    return result


def _role_support(target: np.ndarray, cohort: np.ndarray,
                  outer: np.ndarray) -> dict[str, bool | None]:
    roles = (("discovery_at_least_80", np.isin(outer, (0, 1, 2)), 80),
             ("validation_at_least_40", outer == 3, 40),
             ("replication_at_least_40", outer == 4, 40))
    result = {}
    for name, role, floor in roles:
        complement = int(np.sum(cohort & role & ~target))
        result[name] = (None if 0 < complement < 20
                        else bool(np.sum(cohort & role & target) >= floor))
    suppressed = any(0 < int(np.sum(cohort & (outer == fold) & ~target)) < 20
                     for fold in (0, 1, 2))
    result[ROLE_FLAGS[3]] = (None if suppressed else bool(all(
        np.sum(cohort & (outer == fold) & target) >= 10 for fold in (0, 1, 2))))
    return result


def aggregate_support(diagnostics: Iterable[PrivatePersonDiagnostic | None],
                      memberships: Mapping[str, object], outer: object) -> dict:
    """Return only suppressed original-role support for both Boolean masks."""
    try:
        rows = tuple(diagnostics)
        if not isinstance(memberships, Mapping) or "t2d_history" not in memberships:
            _fail()
        cohort = np.asarray(memberships["t2d_history"])
        folds = np.asarray(outer)
        if (cohort.shape != (len(rows),) or cohort.dtype != np.dtype(bool)
                or folds.shape != (len(rows),)
                or folds.dtype.kind not in "iu"
                or not np.isin(folds, (0, 1, 2, 3, 4)).all()
                or any((_valid_private(row) if selected else row is None) is False
                       for row, selected in zip(rows, cohort))):
            _fail()
        stages = {}
        for index, name in enumerate(STAGES):
            evaluated = np.asarray([bool(row.evaluated[index]) if row is not None else False
                                    for row in rows], dtype=bool)
            passed = np.asarray([bool(row.passed[index]) if row is not None else False
                                 for row in rows], dtype=bool)
            stages[name] = {
                "evaluated": _role_support(evaluated, cohort, folds),
                "passed": _role_support(passed, cohort, folds),
            }
        result = {
            "schema": SCHEMA + "-aggregate",
            "status": "completed_source_diagnostic_only",
            "cohort": "original_recorded_t2d_history",
            "stages": stages,
            "suppressed_flags_have_null_value": True,
            "models_fitted": False,
            "clinical_effect_computed": False,
            "target_distributions_computed": False,
            "patient_content_serialized": False,
            "exact_counts_or_small_cells_emitted": False,
            "original_D13_D17_acquisition_rate_gate_passed": False,
        }
        validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def validate_report(value: object) -> None:
    """Validate the aggregate schema without private data."""
    if (type(value) is not dict or set(value) != {
            "schema", "status", "cohort", "stages",
            "suppressed_flags_have_null_value", "models_fitted",
            "clinical_effect_computed", "target_distributions_computed",
            "patient_content_serialized", "exact_counts_or_small_cells_emitted",
            "original_D13_D17_acquisition_rate_gate_passed",
    } or value["schema"] != SCHEMA + "-aggregate"
            or value["status"] != "completed_source_diagnostic_only"
            or value["cohort"] != "original_recorded_t2d_history"
            or any(value[key] is not expected for key, expected in {
                "suppressed_flags_have_null_value": True,
                "models_fitted": False, "clinical_effect_computed": False,
                "target_distributions_computed": False,
                "patient_content_serialized": False,
                "exact_counts_or_small_cells_emitted": False,
                "original_D13_D17_acquisition_rate_gate_passed": False,
            }.items())
            or type(value["stages"]) is not dict
            or set(value["stages"]) != set(STAGES)):
        _fail()
    for item in value["stages"].values():
        if type(item) is not dict or set(item) != {"evaluated", "passed"}:
            _fail()
        for mask in item.values():
            if (type(mask) is not dict or set(mask) != set(ROLE_FLAGS)
                    or any(flag is not None and type(flag) is not bool
                           for flag in mask.values())):
                _fail()


__all__ = ["SCHEMA", "STAGES", "ROLE_FLAGS", "PrivatePersonDiagnostic",
           "diagnose_person", "private_equal", "aggregate_support", "validate_report"]
