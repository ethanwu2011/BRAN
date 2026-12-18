"""Visit-calendar CGM characterization and HbA1c date matching (D30).

The calendar window is an analytic convention. It does not prove that the
selected readings came from the study sensor or a complete wear episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
from statistics import fmean, pstdev
from typing import Iterable, Mapping

import bran_cgm_clinical_ready_d22 as d22
import bran_cgm_reader_d27 as d27
from patient_atlas_raw_audit import ANALYTE_PREFIXES, canonical_analyte_name


SCHEMA = "bran-cgm-visit-window-d30-v1"
ERROR = "bran_cgm_visit_window_d30_contract_failed"
CONTRACT = {
    "source_gate": "unchanged_D13_whole_trace_via_D27",
    "window_start": "UTC_midnight_after_reported_study_visit_calendar_date",
    "window_end": "ten_days_after_window_start_exclusive",
    "window_role": "analytic_date_convention_not_source_proven_study_wear",
    "slot_seconds": d22.SLOT_SECONDS,
    "nominal_slots": d22.WINDOW_SECONDS // d22.SLOT_SECONDS,
    "minimum_occupied_slots": d22.MINIMUM_OCCUPIED_SLOTS,
    "slot_rule": "identical_timestamp_duplicates_collapse_then_distinct_timestamp_values_mean",
    "summary_rule": "equal_weight_occupied_slot_mean_population_sd_and_cv",
    "all_ten_days_individually_complete_required": False,
    "hba1c_selector": "original_registry_canonical_hba1c_only",
    "hba1c_unit": "reported_percent_string_and_concept_blank_zero_or_8554",
    "hba1c_date": "reported_measurement_date_equals_study_visit_date",
    "hba1c_visit": "unique_canonical_visit_and_nonzero_recorded_visit_id_must_match",
    "clock_time_alignment_claimed": False,
    "source_files_opened": False,
    "support_or_effect_computed": False,
}


class CGMVisitWindowD30Error(ValueError):
    """Timing validation failure with no data in its message."""


@dataclass(frozen=True, slots=True, repr=False)
class LocalVisitCGM:
    window_start_utc: datetime
    window_end_exclusive_utc: datetime
    mean_glucose_mg_dl: float
    sd_glucose_mg_dl: float
    cv_fraction: float
    occupied_slots: int
    has_pre_window_points: bool
    has_post_window_points: bool

    def __repr__(self) -> str:
        return "<LocalVisitCGM withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class LocalVisitHbA1c:
    value_percent: float
    reported_measurement_date: date
    study_visit_date: date
    unit_source_value: str
    unit_concept_id: str
    recorded_visit_id: str
    date_join_with_unlinked_visit_id: bool
    recorded_measurement_datetime: str
    recorded_measurement_time: str

    def __repr__(self) -> str:
        return "<LocalVisitHbA1c withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _fail() -> None:
    raise CGMVisitWindowD30Error(ERROR) from None


def _day(value: str) -> date:
    if type(value) is not str or len(value) != 10:
        _fail()
    try:
        result = date.fromisoformat(value)
        if result.isoformat() != value:
            _fail()
        return result
    except ValueError:
        _fail()


def _hba1c_source(value: str) -> bool:
    return (type(value) is str and value.startswith(ANALYTE_PREFIXES)
            and canonical_analyte_name(value) == "hba1c")


def characterize_visit_window(
    trace_text: str,
    expected_person_id: str,
    study_visit_date: str,
    *,
    d17_status: str,
) -> LocalVisitCGM:
    """Characterize fixed visit-calendar slots after the original whole-trace check.

    The runner must verify the D17 run record and source binding itself.
    Passing a status string to this function does not verify anything.
    """
    if d17_status != "authenticated_completed":
        _fail()
    try:
        day = _day(study_visit_date)
        start = datetime.combine(day + timedelta(days=1), time.min, tzinfo=timezone.utc)
        end = start + timedelta(seconds=d22.WINDOW_SECONDS)
        points = d27.extract_validated_points(trace_text, expected_person_id)
        readings: dict[datetime, float] = {}
        for timestamp, value in points:
            previous = readings.get(timestamp)
            if previous is not None and previous != value:
                _fail()
            readings[timestamp] = value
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
        return LocalVisitCGM(start, end, mean, sd, cv, len(slot_values), before, after)
    except Exception:
        _fail()


def admit_visit_hba1c(
    rows: Iterable[Mapping[str, str]],
    *,
    expected_person_id: str,
    study_visit_date: str,
    unique_canonical_visit: bool,
    index_visit_id: str | None,
) -> LocalVisitHbA1c | None:
    """Accept date-matched original-unit HbA1c after the caller's unique-visit check.

    Blank and zero row visit IDs provide no direct OMOP visit link. They remain
    eligible only through the reported date and caller-verified unique visit.
    """
    if (type(expected_person_id) is not str or not expected_person_id
            or unique_canonical_visit is not True
            or (index_visit_id is not None and type(index_visit_id) is not str)):
        _fail()
    try:
        day = _day(study_visit_date)
        required = (
            "person_id", "measurement_source_value", "value_as_number",
            "measurement_date", "visit_occurrence_id", "unit_source_value",
            "unit_concept_id",
        )
        optional_duplicate_fields = (
            "measurement_concept_id", "measurement_datetime", "measurement_time",
        )
        signatures: set[tuple[str, ...]] = set()
        selected: Mapping[str, str] | None = None
        for row in rows:
            if not isinstance(row, Mapping) or any(key not in row or type(row[key]) is not str for key in required):
                _fail()
            if row["person_id"] != expected_person_id or not _hba1c_source(row["measurement_source_value"]):
                continue
            if any(type(row.get(key, "")) is not str for key in optional_duplicate_fields):
                _fail()
            signature = (tuple(row[key] for key in required)
                         + tuple(row.get(key, "") for key in optional_duplicate_fields))
            signatures.add(signature)
            if selected is None:
                selected = row
        if len(signatures) > 1:
            _fail()
        if selected is None:
            return None
        value = float(selected["value_as_number"])
        if not math.isfinite(value) or value <= 0:
            _fail()
        if (selected["unit_source_value"] != "%"
                or selected["unit_concept_id"] not in {"", "0", "8554"}
                or _day(selected["measurement_date"]) != day):
            _fail()
        recorded_id = selected["visit_occurrence_id"]
        missing_link = recorded_id in {"", "0"}
        if not missing_link and (index_visit_id in {None, "", "0"} or recorded_id != index_visit_id):
            _fail()
        return LocalVisitHbA1c(
            value_percent=value,
            reported_measurement_date=day,
            study_visit_date=day,
            unit_source_value=selected["unit_source_value"],
            unit_concept_id=selected["unit_concept_id"],
            recorded_visit_id=recorded_id,
            date_join_with_unlinked_visit_id=missing_link,
            recorded_measurement_datetime=selected.get("measurement_datetime", ""),
            recorded_measurement_time=selected.get("measurement_time", ""),
        )
    except Exception:
        _fail()
