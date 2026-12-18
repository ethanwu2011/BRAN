"""Summaries of a CGM trace that already passed the source checks (D22).

This module takes timestamped EGV points from an upstream reader. It does not
read files, check sources, align HbA1c or fit a clinical model.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import math
from statistics import fmean, pstdev
from typing import Iterable


SCHEMA = "bran-cgm-clinical-ready-d22-v1"
CONTRACT = {
    "input": "validated_EGV_timestamp_and_mg_dl_pairs",
    "requires_original_d13_gate": True,
    "window": "first_10_days_from_earliest_valid_EGV_timestamp",
    "window_end": "exclusive",
    "slot_seconds": 300,
    "minimum_occupied_slots": 2016,
    "maximum_input_points": 50000,
    "duplicate_timestamp_rule": "identical_values_only_then_collapse",
    "within_slot_rule": "arithmetic_mean_of_distinct_timestamp_values",
    "across_slot_rule": "equal_weight_over_occupied_slots_only",
    "mean": "arithmetic_mean_mg_dl_over_occupied_slot_means",
    "standard_deviation": "population_sd_ddof_0_over_occupied_slot_means",
    "coefficient_of_variation": "population_sd_divided_by_same_slot_mean",
    "auc_or_time_weighting": False,
    "hba1c_or_visit_alignment_assumed": False,
    "clinical_effect_or_model_fit": False,
}
WINDOW_SECONDS = 10 * 24 * 60 * 60
SLOT_SECONDS = 300
MINIMUM_OCCUPIED_SLOTS = 2016
MAXIMUM_INPUT_POINTS = 50000


class CGMClinicalReadyError(ValueError):
    """CGM metric validation error with no data in its message."""


@dataclass(frozen=True, slots=True, repr=False)
class LocalCGMMetrics:
    """In-memory patient-level summaries. Do not serialize or log this value."""

    mean_glucose_mg_dl: float
    sd_glucose_mg_dl: float
    cv_fraction: float

    def __repr__(self) -> str:
        return "<LocalCGMMetrics withheld>"


def _fail() -> None:
    raise CGMClinicalReadyError("cgm_clinical_ready_contract_failed") from None


def derive_metrics(
    points: Iterable[tuple[datetime, float]],
    *,
    original_gate_passed: bool,
) -> LocalCGMMetrics:
    """Derive mean and CV from the same occupied slots in the original window.

    `points` must come from a local reader that has already applied the
    unchanged D13 parser. The original_gate_passed argument keeps this adapter
    from replacing or relaxing that check.
    """
    if original_gate_passed is not True:
        _fail()
    try:
        rows = list(points)
    except Exception:
        _fail()
    if not rows or len(rows) > MAXIMUM_INPUT_POINTS:
        _fail()

    readings: dict[datetime, float] = {}
    try:
        for row in rows:
            if type(row) not in (tuple, list) or len(row) != 2:
                _fail()
            timestamp, raw_value = row
            if type(timestamp) is not datetime or timestamp.tzinfo is None or timestamp.utcoffset() is None:
                _fail()
            if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)):
                _fail()
            value = float(raw_value)
            if not math.isfinite(value) or value <= 0:
                _fail()
            utc_timestamp = timestamp.astimezone(timezone.utc)
            previous = readings.get(utc_timestamp)
            if previous is not None and previous != value:
                _fail()
            readings[utc_timestamp] = value
    except Exception:
        _fail()

    start = min(readings)
    slot_values: dict[int, list[float]] = {}
    for timestamp, value in readings.items():
        elapsed = (timestamp - start).total_seconds()
        if 0 <= elapsed < WINDOW_SECONDS:
            slot = int(elapsed // SLOT_SECONDS)
            slot_values.setdefault(slot, []).append(value)
    if len(slot_values) < MINIMUM_OCCUPIED_SLOTS:
        _fail()

    try:
        occupied_means = [fmean(slot_values[index]) for index in sorted(slot_values)]
        mean_value = fmean(occupied_means)
        sd_value = pstdev(occupied_means)
        cv_value = sd_value / mean_value
    except Exception:
        _fail()
    if not all(math.isfinite(value) for value in (mean_value, sd_value, cv_value)) or mean_value <= 0:
        _fail()
    return LocalCGMMetrics(mean_value, sd_value, cv_value)
