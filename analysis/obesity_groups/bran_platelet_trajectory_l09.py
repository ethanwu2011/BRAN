"""Daily timeline of observed platelet counts (L09), with no clinical threshold or outcome.

Inputs are already source-linked original-unit platelet measurements in 10^3/uL.
The caller handles source checks, person linkage, episode end and treatment
context. A day with no qualifying result remains unobserved, never normal.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real


ERROR = "bran_platelet_trajectory_l09_contract_failed"
LANDMARK_MINUTES = 1440.0
DAY_MINUTES = 1440.0
LAST_MINUTES = 10080.0
DAY_NUMBERS = (2, 3, 4, 5, 6, 7)
_CONFLICT = object()


def _fail() -> None:
    raise ValueError(ERROR) from None


def _number(value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        _fail()
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        _fail()
    if not math.isfinite(result) or (positive and result <= 0):
        _fail()
    return result


def _observation(raw: object) -> tuple[float, float, float]:
    if not isinstance(raw, tuple) or len(raw) != 3:
        _fail()
    value, specimen, available = (_number(raw[0], positive=True),
        _number(raw[1]), _number(raw[2]))
    if specimen < 0 or available < specimen:
        _fail()
    return value, specimen, available


@dataclass(frozen=True, slots=True, repr=False)
class ObservedDay:
    day_number: int
    status: str
    full_day_time: bool
    count: int
    conflicting_stamps: int
    first: float | None
    last: float | None
    minimum: float | None
    maximum: float | None
    last_specimen_minutes: float | None

    def __repr__(self) -> str:
        return "<ObservedPlateletDay>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PlateletTimeline:
    baseline: float
    baseline_specimen_minutes: float
    baseline_available_minutes: float
    episode_end_minutes: float
    days: tuple[ObservedDay, ...]
    adjacent_last_changes: tuple[float | None, ...]

    def __repr__(self) -> str:
        return "<PrivatePlateletTimeline>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def summarize(baseline: tuple[object, object, object], episode_end_minutes: object,
              later_events: object) -> PlateletTimeline:
    """Summarize days 2 to 7 and only genuinely adjacent measured-day changes.

    Each day is (previous day end, day end]. A result must be available no later
    than that day's end and the documented episode end. Conflicting values at an
    identical specimen time permanently invalidate only that timestamp.
    """
    base, base_time, base_available = _observation(baseline)
    if not 0 <= base_time <= base_available <= LANDMARK_MINUTES:
        _fail()
    end = _number(episode_end_minutes)
    if end <= LANDMARK_MINUTES:
        _fail()
    try:
        iterator = iter(later_events)
    except Exception:
        _fail()
    buckets: dict[int, dict[float, float | object]] = {day: {} for day in DAY_NUMBERS}
    try:
        for raw in iterator:
            value, specimen, available = _observation(raw)
            if not LANDMARK_MINUTES < specimen <= LAST_MINUTES:
                continue
            day = math.ceil(specimen / DAY_MINUTES)
            if day not in buckets:
                continue
            upper = day * DAY_MINUTES
            if available > min(upper, end) or specimen > end:
                continue
            bucket = buckets[day]
            prior = bucket.get(specimen)
            if prior is _CONFLICT:
                continue
            if prior is None:
                bucket[specimen] = value
            elif prior != value:
                bucket[specimen] = _CONFLICT
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        _fail()
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            try:
                close()
            except (MemoryError, KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                _fail()
    days = []
    for day in DAY_NUMBERS:
        lower, upper = (day - 1) * DAY_MINUTES, day * DAY_MINUTES
        bucket = buckets[day]
        conflict_count = sum(value is _CONFLICT for value in bucket.values())
        valid = sorted((stamp, value) for stamp, value in bucket.items() if value is not _CONFLICT)
        if end <= lower:
            days.append(ObservedDay(day, "ended_before_day", False, 0, 0,
                None, None, None, None, None))
        elif not valid:
            status = "conflict_only" if conflict_count else "unobserved"
            days.append(ObservedDay(day, status, end >= upper, 0, conflict_count,
                None, None, None, None, None))
        else:
            days.append(ObservedDay(day, "observed", end >= upper, len(valid), conflict_count,
                valid[0][1], valid[-1][1], min(value for _, value in valid),
                max(value for _, value in valid), valid[-1][0]))
    changes = []
    prior = base
    for item in days:
        changes.append(None if item.last is None or prior is None else item.last - prior)
        prior = item.last
    return PlateletTimeline(base, base_time, base_available, end, tuple(days), tuple(changes))


__all__ = ["ERROR", "LANDMARK_MINUTES", "DAY_NUMBERS", "ObservedDay",
    "PlateletTimeline", "summarize"]
