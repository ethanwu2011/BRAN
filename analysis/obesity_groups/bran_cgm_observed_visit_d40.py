"""CGM visit source definition based on observed timestamps (D40), separate from D13.

D40 does not change or bypass the original declared acquisition-rate check. Its
visit-calendar window is an analytic convention, not proof of sensor wear.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
import io
import json
import math
from statistics import fmean, pstdev
from typing import Iterable, Mapping

import bran_cgm_clinical_ready_d22 as d22
import bran_cgm_orthogonal_diagnostic_d13 as d13
import bran_cgm_visit_window_d30 as d30


SCHEMA = "bran-cgm-observed-visit-d40-v1"
PROVENANCE = SCHEMA
ERROR = "bran_cgm_observed_visit_d40_contract_failed"
CONTRACT = {
    "source_gate": "separate_D40_observed_timestamps_not_D13_all_conditions",
    "metric_provenance": PROVENANCE,
    "original_D13_D17_acquisition_rate_gate_changed_or_passed": False,
    "header_schema": "omh_blood-glucose_numeric_version_3",
    "header_identity": "AIREADI_dash_canonical_person_id",
    "acquisition_rate_required_or_invented": False,
    "point_parser": "original_D13_explicit_offset_UTC_positive_finite_mg_per_dL",
    "whole_trace_EGV_and_duplicate_validation": True,
    "window_start": "UTC_midnight_after_recorded_canonical_visit_date",
    "window_end": "ten_days_later_exclusive",
    "slot_seconds": d22.SLOT_SECONDS,
    "nominal_slots": d22.WINDOW_SECONDS // d22.SLOT_SECONDS,
    "minimum_occupied_slots": d22.MINIMUM_OCCUPIED_SLOTS,
    "summary": "equal_weight_occupied_slot_mean_population_sd_cv",
    "canonical_visit": "one_recorded_participant_date_and_one_matching_nonzero_unique_visit_row",
    "hba1c": "D30_admission_only_after_D40_visit_identity_proof",
    "source_files_opened": False,
    "source_support_or_clinical_effect_computed": False,
}
_VISIT_PROOF = object()


class CGMObservedVisitD40Error(ValueError):
    """D40 source validation failure with no data in its message."""


@dataclass(frozen=True, slots=True, repr=False)
class LocalCanonicalVisit:
    person_id: str
    study_visit_date: date
    canonical_visit_id: str
    _proof: tuple[object, str, date, str] = field(repr=False, compare=False)

    def __repr__(self) -> str:
        return "<LocalCanonicalVisit withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _fail() -> None:
    raise CGMObservedVisitD40Error(ERROR) from None


def _person_id(value: object) -> bool:
    return (type(value) is str and value.isascii() and value.isdecimal()
            and (value == "0" or not value.startswith("0")))


def _row(row: object, required: tuple[str, ...]) -> bool:
    return (isinstance(row, Mapping)
            and all(key in row and type(row[key]) is str for key in required))


def _visit(identity: LocalCanonicalVisit) -> None:
    if (type(identity) is not LocalCanonicalVisit
            or not _person_id(identity.person_id)
            or type(identity.study_visit_date) is not date
            or type(identity.canonical_visit_id) is not str
            or identity.canonical_visit_id in {"", "0"}
            or identity.canonical_visit_id.strip() != identity.canonical_visit_id
            or type(identity._proof) is not tuple or len(identity._proof) != 4
            or identity._proof[0] is not _VISIT_PROOF
            or identity._proof[1:] != (identity.person_id, identity.study_visit_date,
                                       identity.canonical_visit_id)):
        _fail()


def select_canonical_visit(
    participant_rows: Iterable[Mapping[str, str]],
    visit_rows: Iterable[Mapping[str, str]],
    expected_person_id: str,
) -> LocalCanonicalVisit:
    """Check for one recorded date and one matching nonzero visit record."""
    if not _person_id(expected_person_id):
        _fail()
    try:
        date_text = None
        participant_count = 0
        for row in participant_rows:
            if not _row(row, ("person_id", "study_visit_date")):
                _fail()
            if row["person_id"] == expected_person_id:
                participant_count += 1
                if participant_count > 1:
                    _fail()
                date_text = row["study_visit_date"]
        if participant_count != 1:
            _fail()
        day = d30._day(date_text)
        owners: dict[str, tuple[str, str]] = {}
        candidate_id = None
        candidate_count = 0
        for row in visit_rows:
            if not _row(row, ("person_id", "visit_occurrence_id", "visit_start_date")):
                _fail()
            person = row["person_id"]
            visit_id = row["visit_occurrence_id"]
            visit_day = row["visit_start_date"]
            if visit_id not in {"", "0"}:
                if visit_id in owners:
                    _fail()
                owners[visit_id] = (person, visit_day)
            if person == expected_person_id and visit_day == date_text:
                candidate_count += 1
                if (candidate_count > 1 or visit_id in {"", "0"}
                        or not visit_id or visit_id.strip() != visit_id):
                    _fail()
                candidate_id = visit_id
        if candidate_count != 1 or candidate_id is None:
            _fail()
        if owners[candidate_id] != (expected_person_id, date_text):
            _fail()
        proof = (_VISIT_PROOF, expected_person_id, day, candidate_id)
        return LocalCanonicalVisit(expected_person_id, day, candidate_id, proof)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def _validated_points(text: str, expected_person_id: str) -> dict[datetime, float]:
    if type(text) is not str or not _person_id(expected_person_id):
        _fail()
    try:
        if len(text.encode("utf-8")) > d13.SOURCE_MAX_FILE_BYTES:
            _fail()
        root = json.load(io.StringIO(text), object_pairs_hook=d13.old._unique_object,
                         parse_constant=lambda _value: None)
        if not d13._shape(root):
            _fail()
        header = root["header"]
        schema = header["schema_id"]
        if (type(schema) is not dict
                or header.get("patient_id") != "AIREADI-" + expected_person_id
                or schema.get("namespace") != "omh"
                or schema.get("name") != "blood-glucose"
                or type(schema.get("version")) not in (int, float)
                or schema["version"] != 3):
            _fail()
        readings: dict[datetime, float] = {}
        for record in root["body"]["cgm"]:
            if type(record) is not dict or type(record.get("event_type")) is not str:
                _fail()
            if record["event_type"] != "EGV":
                continue
            interval = record["effective_time_frame"]["time_interval"]
            timestamp = d13.old._time(interval["start_date_time"])
            end = d13.old._time(interval["end_date_time"])
            glucose = record["blood_glucose"]
            value = d13.old._number(glucose["value"])
            if timestamp != end or glucose["unit"] != "mg/dL" or value is None or value <= 0:
                _fail()
            if timestamp in readings and readings[timestamp] != value:
                _fail()
            readings[timestamp] = value
        if not readings:
            _fail()
        return readings
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def characterize_observed_visit(trace_text: str,
                                identity: LocalCanonicalVisit) -> d30.LocalVisitCGM:
    """Return a D30 metric type under the separate D40 source rules only."""
    _visit(identity)
    try:
        start = datetime.combine(identity.study_visit_date + timedelta(days=1),
                                 time.min, tzinfo=timezone.utc)
        end = start + timedelta(seconds=d22.WINDOW_SECONDS)
        readings = _validated_points(trace_text, identity.person_id)
        slot_values: dict[int, list[float]] = {}
        before = after = False
        for timestamp, value in readings.items():
            if timestamp < start:
                before = True
            elif timestamp >= end:
                after = True
            else:
                index = int((timestamp - start).total_seconds() // d22.SLOT_SECONDS)
                slot_values.setdefault(index, []).append(value)
        if len(slot_values) < d22.MINIMUM_OCCUPIED_SLOTS:
            _fail()
        occupied_means = [fmean(slot_values[index]) for index in sorted(slot_values)]
        mean = fmean(occupied_means)
        sd = pstdev(occupied_means)
        cv = sd / mean
        if mean <= 0 or not all(math.isfinite(value) for value in (mean, sd, cv)):
            _fail()
        return d30.LocalVisitCGM(start, end, mean, sd, cv,
                                 len(slot_values), before, after)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def admit_visit_hba1c(rows: Iterable[Mapping[str, str]],
                      identity: LocalCanonicalVisit) -> d30.LocalVisitHbA1c | None:
    """Call the unchanged D30 HbA1c date check after the D40 visit check."""
    _visit(identity)
    try:
        return d30.admit_visit_hba1c(
            rows, expected_person_id=identity.person_id,
            study_visit_date=identity.study_visit_date.isoformat(),
            unique_canonical_visit=True,
            index_visit_id=identity.canonical_visit_id,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


__all__ = ["LocalCanonicalVisit", "select_canonical_visit",
           "characterize_observed_visit", "admit_visit_hba1c", "CONTRACT",
           "SCHEMA", "PROVENANCE", "ERROR"]
