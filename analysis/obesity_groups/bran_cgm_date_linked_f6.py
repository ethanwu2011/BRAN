"""Source rules for same-day HbA1c and CGM after the study date, for the F6 glycemic analysis.

This is a date-level definition. It does not require a unique OMOP encounter,
align specimen clock times or infer sensor insertion or wear start.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, InvalidOperation
import math
from statistics import fmean, pstdev
from typing import Iterable, Mapping

import bran_cgm_clinical_ready_d22 as d22
from patient_atlas_raw_audit import ANALYTE_PREFIXES, canonical_analyte_name


SCHEMA = "bran-cgm-date-linked-f6-v1"
ERROR = "bran_cgm_date_linked_f6_contract_failed"
CONTRACT = {
    "source_gate": "separate_same_calendar_day_date_linked_definition",
    "study_date_field": "participants.study_visit_date_in_person_study_site_date",
    "date_deidentification": "dataset_deIdentDates_false_NoDeIdentification",
    "canonical_visit_cardinality_required": False,
    "same_day_visit_rows_required_for_unlinked_hba1c": False,
    "nonempty_hba1c_visit_link": "must_be_globally_unique_and_owned_by_same_person_on_study_date",
    "hba1c_source": "unchanged_D30_canonical_selector",
    "hba1c_date": "strict_measurement_date_equals_study_visit_date",
    "hba1c_duplicate_rule": "unique_required_plus_optional_signature_after_date_filter",
    "hba1c_clock_time_alignment_claimed": False,
    "cgm_point_parser": "D40_explicit_offset_UTC_positive_finite_mg_per_dL_schema_3",
    "cgm_acquisition_rate_required_or_invented": False,
    "cgm_window_start": "UTC_midnight_after_study_visit_date",
    "cgm_window_end": "ten_days_after_start_exclusive",
    "cgm_slot_seconds": d22.SLOT_SECONDS,
    "cgm_nominal_slots": d22.WINDOW_SECONDS // d22.SLOT_SECONDS,
    "cgm_minimum_occupied_slots": d22.MINIMUM_OCCUPIED_SLOTS,
    "sensor_insertion_or_wear_start_inferred": False,
    "source_files_opened": False,
    "source_support_or_effect_computed": False,
}

_DAY_PROOF = object()
_REQUIRED_PARTICIPANT = ("person_id", "study_visit_date")
_REQUIRED_VISIT = ("person_id", "visit_occurrence_id", "visit_start_date")
_REQUIRED_HBA1C = (
    "person_id", "measurement_source_value", "value_as_number",
    "measurement_date", "visit_occurrence_id", "unit_source_value",
    "unit_concept_id",
)
_OPTIONAL_SIGNATURE = (
    "measurement_concept_id", "measurement_datetime", "measurement_time",
)
_ALLOWED_UNIT_CONCEPTS = {"", "0", "8554"}


class CGMDateLinkedF6Error(ValueError):
    """Source validation failure with no data in its message."""


def _fail() -> None:
    raise CGMDateLinkedF6Error(ERROR) from None


def _person_id(value: object) -> bool:
    return (type(value) is str and value.isascii() and value.isdecimal()
            and (value == "0" or not value.startswith("0")))


def _strict_day(value: object) -> date | None:
    if type(value) is not str or len(value) != 10:
        return None
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return None
    return parsed if parsed.isoformat() == value else None


def _hba1c_source(value: object) -> bool:
    return (type(value) is str and value.startswith(ANALYTE_PREFIXES)
            and canonical_analyte_name(value) == "hba1c")


def _validated_points(trace_text: str, person_id: str) -> dict[datetime, float]:
    """Delegate whole-trace validation to the unchanged D40 parser."""
    import bran_cgm_observed_visit_d40 as d40

    return d40._validated_points(trace_text, person_id)


def _row(row: object, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> bool:
    return (isinstance(row, Mapping)
            and all(key in row and type(row[key]) is str for key in required)
            and all(type(row.get(key, "")) is str for key in optional))


def _valid_nonzero_visit_id(value: object) -> bool:
    if (type(value) is not str or not value or value != value.strip()
            or value in {"0", "0.0"}):
        return False
    try:
        numeric = Decimal(value)
    except InvalidOperation:
        return True
    return numeric.is_finite() and numeric > 0


@dataclass(frozen=True, slots=True, repr=False)
class PrivateDateLinkedHbA1cDay:
    """Date-level HbA1c selection with source identity withheld from repr."""

    person_id: str
    study_visit_date: date
    measurement_date: date
    value_percent: float
    unit_source_value: str
    unit_concept_id: str
    recorded_visit_id: str
    date_join_with_unlinked_visit_id: bool
    recorded_measurement_datetime: str
    recorded_measurement_time: str
    same_day_visit_ids: tuple[str, ...]
    _proof: tuple[object, ...] = field(repr=False, compare=False)

    def __repr__(self) -> str:
        return "<PrivateDateLinkedHbA1cDay withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class DateLinkedCGMWindow:
    """Private observed-point summary for the fixed date-based CGM window."""

    window_start_utc: datetime
    window_end_exclusive_utc: datetime
    mean_glucose_mg_dl: float
    sd_glucose_mg_dl: float
    cv_fraction: float
    occupied_slots: int
    has_pre_window_points: bool
    has_post_window_points: bool

    def __repr__(self) -> str:
        return "<DateLinkedCGMWindow withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _validate_selection(value: object) -> PrivateDateLinkedHbA1cDay:
    if type(value) is not PrivateDateLinkedHbA1cDay:
        _fail()
    if (not _person_id(value.person_id)
            or type(value.study_visit_date) is not date
            or type(value.measurement_date) is not date
            or value.measurement_date != value.study_visit_date
            or type(value.value_percent) is not float
            or not math.isfinite(value.value_percent) or value.value_percent <= 0
            or value.unit_source_value != "%"
            or value.unit_concept_id not in _ALLOWED_UNIT_CONCEPTS
            or type(value.recorded_visit_id) is not str
            or type(value.date_join_with_unlinked_visit_id) is not bool
            or type(value.recorded_measurement_datetime) is not str
            or type(value.recorded_measurement_time) is not str
            or type(value.same_day_visit_ids) is not tuple
            or any(not _valid_nonzero_visit_id(item) for item in value.same_day_visit_ids)
            or type(value._proof) is not tuple or len(value._proof) != 12
            or value._proof[0] is not _DAY_PROOF
            or value._proof[1:] != (
                value.person_id, value.study_visit_date, value.measurement_date,
                value.value_percent, value.unit_source_value, value.unit_concept_id,
                value.recorded_visit_id, value.date_join_with_unlinked_visit_id,
                value.recorded_measurement_datetime, value.recorded_measurement_time,
                value.same_day_visit_ids,
            )):
        _fail()
    return value


def select_day(
    participant_rows: Iterable[Mapping[str, str]],
    visit_rows: Iterable[Mapping[str, str]],
    hba1c_rows: Iterable[Mapping[str, str]],
    expected_person_id: str,
) -> PrivateDateLinkedHbA1cDay | None:
    """Select one distinct valid HbA1c signature on the recorded study date.

    Other well-formed HbA1c measurement dates are ignored before duplicate
    comparison. A malformed date on a same-person canonical HbA1c candidate
    stops selection instead of letting another row stand in for it.
    A blank or zero HbA1c visit key uses the documented date-level route and
    does not require an OMOP visit row. Any nonempty key must resolve to a
    unique visit row owned by the same person on the same recorded day.
    """
    try:
        if not _person_id(expected_person_id):
            return None

        owned_participants = []
        for row in participant_rows:
            if not _row(row, _REQUIRED_PARTICIPANT):
                return None
            if row["person_id"] == expected_person_id:
                owned_participants.append(row)
        if len(owned_participants) != 1:
            return None
        study_day = _strict_day(owned_participants[0]["study_visit_date"])
        if study_day is None:
            return None
        study_day_text = study_day.isoformat()

        visit_owners: dict[str, tuple[str, str]] = {}
        same_day_visit_ids: set[str] = set()
        for row in visit_rows:
            if not _row(row, _REQUIRED_VISIT):
                return None
            person = row["person_id"]
            visit_id = row["visit_occurrence_id"]
            visit_day = row["visit_start_date"]
            if visit_id in {"", "0"}:
                continue
            if not _valid_nonzero_visit_id(visit_id) or visit_id in visit_owners:
                return None
            visit_owners[visit_id] = (person, visit_day)
            if person == expected_person_id and visit_day == study_day_text:
                same_day_visit_ids.add(visit_id)

        same_day_candidates: list[Mapping[str, str]] = []
        for row in hba1c_rows:
            if not _row(row, _REQUIRED_HBA1C, _OPTIONAL_SIGNATURE):
                return None
            if (row["person_id"] != expected_person_id
                    or not _hba1c_source(row["measurement_source_value"])):
                continue
            measurement_day = _strict_day(row["measurement_date"])
            if measurement_day is None:
                return None
            if measurement_day != study_day:
                continue
            same_day_candidates.append(row)

        if not same_day_candidates:
            return None

        def signature(row: Mapping[str, str]) -> tuple[str, ...]:
            return (tuple(row[key] for key in _REQUIRED_HBA1C)
                    + tuple(row.get(key, "") for key in _OPTIONAL_SIGNATURE))

        signatures = {signature(row) for row in same_day_candidates}
        if len(signatures) != 1:
            return None
        selected = same_day_candidates[0]
        try:
            value = float(selected["value_as_number"])
        except (TypeError, ValueError, OverflowError):
            return None
        if (not math.isfinite(value) or value <= 0
                or selected["unit_source_value"] != "%"
                or selected["unit_concept_id"] not in _ALLOWED_UNIT_CONCEPTS):
            return None

        recorded_id = selected["visit_occurrence_id"]
        date_only = recorded_id in {"", "0"}
        if not date_only:
            if (not _valid_nonzero_visit_id(recorded_id)
                    or visit_owners.get(recorded_id) != (expected_person_id, study_day_text)):
                return None

        date_time = selected.get("measurement_datetime", "")
        measurement_time = selected.get("measurement_time", "")
        same_day_ids = tuple(sorted(same_day_visit_ids))
        result = PrivateDateLinkedHbA1cDay(
            person_id=expected_person_id,
            study_visit_date=study_day,
            measurement_date=study_day,
            value_percent=value,
            unit_source_value=selected["unit_source_value"],
            unit_concept_id=selected["unit_concept_id"],
            recorded_visit_id=recorded_id,
            date_join_with_unlinked_visit_id=date_only,
            recorded_measurement_datetime=date_time,
            recorded_measurement_time=measurement_time,
            same_day_visit_ids=same_day_ids,
            _proof=(
                _DAY_PROOF, expected_person_id, study_day, study_day, value,
                selected["unit_source_value"], selected["unit_concept_id"],
                recorded_id, date_only, date_time, measurement_time, same_day_ids,
            ),
        )
        return _validate_selection(result)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return None


def characterize(
    trace_text: str,
    selection: PrivateDateLinkedHbA1cDay,
) -> DateLinkedCGMWindow:
    """Summarize observed EGV points in the fixed post-study-date window."""
    selected = _validate_selection(selection)
    try:
        start = datetime.combine(
            selected.study_visit_date + timedelta(days=1),
            time.min,
            tzinfo=timezone.utc,
        )
        end = start + timedelta(seconds=d22.WINDOW_SECONDS)
        readings = _validated_points(trace_text, selected.person_id)
        slot_values: dict[int, list[float]] = {}
        before = after = False
        for timestamp, value in readings.items():
            if timestamp < start:
                before = True
            elif timestamp >= end:
                after = True
            else:
                slot = int((timestamp - start).total_seconds() // d22.SLOT_SECONDS)
                slot_values.setdefault(slot, []).append(value)
        if len(slot_values) < d22.MINIMUM_OCCUPIED_SLOTS:
            _fail()
        occupied_means = [fmean(slot_values[index]) for index in sorted(slot_values)]
        mean = fmean(occupied_means)
        sd = pstdev(occupied_means)
        cv = sd / mean
        if mean <= 0 or not all(math.isfinite(item) for item in (mean, sd, cv)):
            _fail()
        return DateLinkedCGMWindow(start, end, mean, sd, cv, len(slot_values), before, after)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()


def private_equal(left: object, right: object) -> bool:
    """Compare private selections or metrics without releasing their contents."""
    try:
        if left is None or right is None:
            return left is right
        if (type(left) is PrivateDateLinkedHbA1cDay
                and type(right) is PrivateDateLinkedHbA1cDay):
            return _validate_selection(left) == _validate_selection(right)
        return (type(left) is DateLinkedCGMWindow
                and type(right) is DateLinkedCGMWindow
                and left == right)
    except (TypeError, ValueError, AttributeError):
        return False


__all__ = [
    "CONTRACT", "SCHEMA", "ERROR", "CGMDateLinkedF6Error",
    "PrivateDateLinkedHbA1cDay", "DateLinkedCGMWindow", "select_day",
    "characterize", "private_equal",
]
