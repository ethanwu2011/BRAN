"""D11 platelet course from the L09 daily timeline. No source I/O.

The returned object is patient-level and must remain private. This module does
not read sources, infer a BRAN state, fit a readout or release aggregates.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import bran_platelet_trajectory_l09 as l09


ERROR = "bran_platelet_course_d11_contract_failed"
BASELINE_LOW = 150.0
NORMAL_COUNT = 150.0
RELAPSE_LOW = 100.0
FULL_DAY7_MINUTES = 10080.0
PRIMARY_EARLY_DAYS = (2, 3)
PRIMARY_LATE_DAYS = (5, 6)
COURSES = frozenset({
    "outside_low_baseline", "confirmed_relapse", "sustained_observed_normalization",
    "persistent_observed_low", "censored_before_day7", "insufficient_measurement",
    "other_measured_course",
})


def _fail() -> None:
    raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PlateletCourse:
    status: str
    primary_observed: bool
    early_mean: float | None
    late_mean: float | None
    early_change_from_baseline: float | None
    late_change_from_baseline: float | None
    late_minus_early: float | None
    first_normalization_day: int | None
    first_relapse_day: int | None
    observed_day_count: int
    qualified_draw_count: int

    def __repr__(self) -> str:
        return "<PrivatePlateletCourseD11>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _valid_timeline(timeline: object) -> l09.PlateletTimeline:
    if type(timeline) is not l09.PlateletTimeline or len(timeline.days) != 6:
        _fail()
    if not math.isfinite(timeline.baseline) or timeline.baseline <= 0:
        _fail()
    if not 0 <= timeline.baseline_specimen_minutes <= timeline.baseline_available_minutes <= 1440:
        _fail()
    if not math.isfinite(timeline.episode_end_minutes) or timeline.episode_end_minutes <= 1440:
        _fail()
    for day_number, day in enumerate(timeline.days, 2):
        if type(day) is not l09.ObservedDay or day.day_number != day_number:
            _fail()
        if day.status not in ("observed", "unobserved", "conflict_only", "ended_before_day"):
            _fail()
        if day.status == "observed":
            if day.count < 1 or any(value is None or not math.isfinite(value) or value <= 0
                                  for value in (day.first, day.last, day.minimum, day.maximum)):
                _fail()
            if not day.minimum <= day.first <= day.maximum or not day.minimum <= day.last <= day.maximum:
                _fail()
        elif day.count != 0 or any(value is not None for value in
                                    (day.first, day.last, day.minimum, day.maximum)):
            _fail()
    return timeline


def _pair_starts(days: tuple[l09.ObservedDay, ...], *, high: bool) -> list[int]:
    found = []
    for j in range(5):
        left, right = days[j], days[j + 1]
        if left.status != "observed" or right.status != "observed":
            continue
        qualified = (left.minimum >= NORMAL_COUNT and right.minimum >= NORMAL_COUNT) if high else (
            left.maximum < RELAPSE_LOW and right.maximum < RELAPSE_LOW)
        if qualified:
            found.append(j + 2)
    return found


def derive(timeline: l09.PlateletTimeline) -> PlateletCourse:
    """Return fixed continuous course and conservative observed categories."""
    item = _valid_timeline(timeline)
    days = item.days
    observed = sum(day.status == "observed" for day in days)
    draws = sum(day.count for day in days)
    if item.baseline >= BASELINE_LOW:
        return PlateletCourse("outside_low_baseline", False, None, None, None, None,
                              None, None, None, observed, draws)

    def mean_last(numbers: tuple[int, int]) -> float | None:
        pair = [days[number - 2] for number in numbers]
        if any(day.status != "observed" for day in pair):
            return None
        return float((pair[0].last + pair[1].last) / 2.0)

    early = mean_last(PRIMARY_EARLY_DAYS)
    late = mean_last(PRIMARY_LATE_DAYS)
    normal_pairs = _pair_starts(days, high=True)
    low_pairs = _pair_starts(days, high=False)
    recovery_start = normal_pairs[0] if normal_pairs else None
    relapse_start = None
    if recovery_start is not None:
        recovery_end = recovery_start + 1
        relapse_start = next((day for day in low_pairs if day > recovery_end), None)

    if relapse_start is not None:
        status = "confirmed_relapse"
    else:
        sustained = False
        for start in normal_pairs:
            end = start + 1
            later = days[end - 1:]
            if (end <= 5 and item.episode_end_minutes >= FULL_DAY7_MINUTES
                    and len(later) >= 2 and all(day.status == "observed"
                                                and day.minimum >= NORMAL_COUNT for day in later)):
                sustained = True
                break
        if sustained:
            status = "sustained_observed_normalization"
        elif (item.episode_end_minutes >= FULL_DAY7_MINUTES
              and all(day.status == "observed" and day.maximum < NORMAL_COUNT for day in days)):
            status = "persistent_observed_low"
        elif item.episode_end_minutes < FULL_DAY7_MINUTES:
            status = "censored_before_day7"
        elif any(day.status != "observed" for day in days):
            status = "insufficient_measurement"
        else:
            status = "other_measured_course"
    return PlateletCourse(status, early is not None and late is not None,
        early, late, None if early is None else early-item.baseline,
        None if late is None else late-item.baseline,
        None if early is None or late is None else late-early,
        recovery_start, relapse_start, observed, draws)


__all__ = ["ERROR", "BASELINE_LOW", "NORMAL_COUNT", "RELAPSE_LOW", "COURSES",
           "PlateletCourse", "derive"]
