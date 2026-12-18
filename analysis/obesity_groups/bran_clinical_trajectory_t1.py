"""Check kernel for a bounded serial clinical trajectory (T1).

The kernel takes verified, unit-normalized observations. It does not read
source files, infer diagnoses, derive model outcomes or serialize anything.  The public result is an immutable description of the
observed trajectory in two fixed post-landmark windows:

* ``early``: ``(1440, 4320]`` minutes
* ``late``: ``(4320, 10080]`` minutes

Values are keyed by specimen time.  Equal values at an equal specimen time are
deduplicated. A conflicting value permanently suppresses that specimen time.
Availability is checked before an event can enter a window, so a late result
cannot leak into an earlier observation window.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
from numbers import Real
from types import MappingProxyType


ERROR = "bran_clinical_trajectory_t1_contract_failed"
LANDMARK_MINUTES = 1440.0
SUPPORTED_FIELDS = ("creatinine", "sodium", "potassium")
FIELDS = SUPPORTED_FIELDS

EARLY_WINDOW = ("early", LANDMARK_MINUTES, 4320.0)
LATE_WINDOW = ("late", 4320.0, 10080.0)
WINDOWS = (EARLY_WINDOW, LATE_WINDOW)

CODE_INVALID_EPISODE = "trajectory_t1_invalid_episode_end"
CODE_INVALID_BASELINE = "trajectory_t1_invalid_baseline"
CODE_INVALID_EVENT = "trajectory_t1_invalid_event"
CODE_INVALID_FIELD = "trajectory_t1_unsupported_field"
CODE_INVALID_VALUE = "trajectory_t1_invalid_value"
CODE_INVALID_TIME = "trajectory_t1_invalid_time"
CODE_FINISHED = "trajectory_t1_accumulator_finished"

_CONFLICT = object()


def _fail(code: str) -> None:
    raise ValueError(code) from None


def _real_float(value: object, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        _fail(code)
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        _fail(code)
    if not math.isfinite(result):
        _fail(code)
    return result


def _field(value: object) -> str:
    if type(value) is not str or value not in SUPPORTED_FIELDS:
        _fail(CODE_INVALID_FIELD)
    return value


def _positive_value(field: object, value: object) -> tuple[str, float]:
    name = _field(field)
    numeric = _real_float(value, CODE_INVALID_VALUE)
    if numeric <= 0.0:
        _fail(CODE_INVALID_VALUE)
    return name, numeric


def _time(value: object) -> float:
    return _real_float(value, CODE_INVALID_TIME)


def _validate_event_times(specimen: float, available: float) -> None:
    if specimen < 0.0 or available < specimen:
        _fail(CODE_INVALID_TIME)


@dataclass(frozen=True, slots=True, repr=False)
class BaselineObservation:
    """One verified first-day value and its source timing."""

    field: str
    value: float
    specimen_minutes: float
    available_minutes: float

    def __post_init__(self) -> None:
        name, value = _positive_value(self.field, self.value)
        specimen = _time(self.specimen_minutes)
        available = _time(self.available_minutes)
        if specimen < 0.0 or available < specimen or available > LANDMARK_MINUTES:
            _fail(CODE_INVALID_BASELINE)
        object.__setattr__(self, "field", name)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "specimen_minutes", specimen)
        object.__setattr__(self, "available_minutes", available)

    def __repr__(self) -> str:
        return "<BaselineObservation>"


@dataclass(frozen=True, slots=True, repr=False)
class TrajectoryEvent:
    """One later unit-normalized event before the window checks."""

    field: str
    value: float
    specimen_minutes: float
    available_minutes: float

    def __post_init__(self) -> None:
        name, value = _positive_value(self.field, self.value)
        specimen = _time(self.specimen_minutes)
        available = _time(self.available_minutes)
        _validate_event_times(specimen, available)
        object.__setattr__(self, "field", name)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "specimen_minutes", specimen)
        object.__setattr__(self, "available_minutes", available)

    def __repr__(self) -> str:
        return "<TrajectoryEvent>"


@dataclass(frozen=True, slots=True, repr=False)
class FieldWindowSummary:
    """Time-ordered and range summaries for one field in one window."""

    observed_count: int
    first: float | None
    first_specimen_minutes: float | None
    last: float | None
    last_specimen_minutes: float | None
    minimum: float | None
    min_specimen_minutes: float | None
    maximum: float | None
    max_specimen_minutes: float | None
    change_of_max_from_baseline: float | None
    change_of_min_from_baseline: float | None
    change_of_last_from_baseline: float | None

    def __post_init__(self) -> None:
        if type(self.observed_count) is not int or self.observed_count < 0:
            _fail(ERROR)
        value_pairs = (
            (self.first, self.first_specimen_minutes),
            (self.last, self.last_specimen_minutes),
            (self.minimum, self.min_specimen_minutes),
            (self.maximum, self.max_specimen_minutes),
        )
        changes = (
            self.change_of_max_from_baseline,
            self.change_of_min_from_baseline,
            self.change_of_last_from_baseline,
        )
        if self.observed_count == 0:
            if any(value is not None or stamp is not None for value, stamp in value_pairs):
                _fail(ERROR)
            if any(change is not None for change in changes):
                _fail(ERROR)
            return
        if any(value is None or stamp is None for value, stamp in value_pairs):
            _fail(ERROR)
        for value, stamp in value_pairs:
            _real_float(value, ERROR)
            _real_float(stamp, ERROR)
        for change in changes:
            if change is not None:
                _real_float(change, ERROR)

    def __repr__(self) -> str:
        return "<FieldWindowSummary>"

    @property
    def first_value(self) -> float | None:
        return self.first

    @property
    def last_value(self) -> float | None:
        return self.last

    @property
    def min_value(self) -> float | None:
        return self.minimum

    @property
    def max_value(self) -> float | None:
        return self.maximum

    @property
    def min(self) -> float | None:
        """Alias for the minimum observed value."""
        return self.minimum

    @property
    def max(self) -> float | None:
        """Alias for the maximum observed value."""
        return self.maximum


@dataclass(frozen=True, slots=True, repr=False)
class WindowSummary:
    """Check results and field summaries for one fixed time window."""

    name: str
    lower_minutes: float
    upper_minutes: float
    window_observation_end: float
    full_window_observed_time: bool
    eligible: bool
    ineligibility_reason: str | None
    fields: Mapping[str, FieldWindowSummary]

    def __post_init__(self) -> None:
        if type(self.name) is not str or self.name not in {"early", "late"}:
            _fail(ERROR)
        _real_float(self.lower_minutes, ERROR)
        _real_float(self.upper_minutes, ERROR)
        _real_float(self.window_observation_end, ERROR)
        if type(self.full_window_observed_time) is not bool or type(self.eligible) is not bool:
            _fail(ERROR)
        if self.eligible and self.ineligibility_reason is not None:
            _fail(ERROR)
        if not self.eligible and type(self.ineligibility_reason) is not str:
            _fail(ERROR)
        if not isinstance(self.fields, Mapping) or set(self.fields) != set(SUPPORTED_FIELDS):
            _fail(ERROR)
        if any(type(value) is not FieldWindowSummary for value in self.fields.values()):
            _fail(ERROR)
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))

    def __repr__(self) -> str:
        return "<WindowSummary>"

    def field(self, name: str) -> FieldWindowSummary:
        _field(name)
        return self.fields[name]


@dataclass(frozen=True, slots=True, repr=False)
class TrajectoryQualification:
    """Scope check. This kernel derives no diagnosis or model outcome."""

    clinical_diagnoses_derived: bool = False
    model_outcomes_derived: bool = False

    def __post_init__(self) -> None:
        if type(self.clinical_diagnoses_derived) is not bool:
            _fail(ERROR)
        if type(self.model_outcomes_derived) is not bool:
            _fail(ERROR)
        if self.clinical_diagnoses_derived or self.model_outcomes_derived:
            _fail(ERROR)

    def __repr__(self) -> str:
        return "<TrajectoryQualification>"


@dataclass(frozen=True, slots=True, repr=False)
class TrajectoryResult:
    """Immutable trajectory result with no clinical or model label."""

    end_minutes: float
    landmark_minutes: float
    windows: Mapping[str, WindowSummary]
    qualification: TrajectoryQualification

    def __post_init__(self) -> None:
        end = _real_float(self.end_minutes, ERROR)
        landmark = _real_float(self.landmark_minutes, ERROR)
        if end <= landmark or landmark != LANDMARK_MINUTES:
            _fail(ERROR)
        if not isinstance(self.windows, Mapping) or set(self.windows) != {"early", "late"}:
            _fail(ERROR)
        if any(type(value) is not WindowSummary for value in self.windows.values()):
            _fail(ERROR)
        if type(self.qualification) is not TrajectoryQualification:
            _fail(ERROR)
        object.__setattr__(self, "end_minutes", end)
        object.__setattr__(self, "landmark_minutes", landmark)
        object.__setattr__(self, "windows", MappingProxyType(dict(self.windows)))

    def __repr__(self) -> str:
        return "<TrajectoryResult>"

    @property
    def early(self) -> WindowSummary:
        return self.windows["early"]

    @property
    def late(self) -> WindowSummary:
        return self.windows["late"]


def _baseline_observations(
    baseline: Mapping[str, tuple[object, object, object]],
) -> dict[str, BaselineObservation]:
    if not isinstance(baseline, Mapping):
        _fail(CODE_INVALID_BASELINE)
    result: dict[str, BaselineObservation] = {}
    try:
        items = baseline.items()
        for field, raw in items:
            _field(field)
            if isinstance(raw, BaselineObservation):
                if raw.field != field:
                    _fail(CODE_INVALID_BASELINE)
                result[field] = raw
                continue
            if not isinstance(raw, tuple) or len(raw) != 3:
                _fail(CODE_INVALID_BASELINE)
            result[field] = BaselineObservation(field, raw[0], raw[1], raw[2])
    except ValueError as exc:
        if str(exc) in {
            CODE_INVALID_BASELINE,
            CODE_INVALID_FIELD,
            CODE_INVALID_VALUE,
            CODE_INVALID_TIME,
        }:
            _fail(CODE_INVALID_BASELINE)
        _fail(CODE_INVALID_BASELINE)
    except Exception:
        _fail(CODE_INVALID_BASELINE)
    return result


def _coerce_event(raw: object) -> TrajectoryEvent:
    if isinstance(raw, TrajectoryEvent):
        return raw
    if isinstance(raw, tuple) and len(raw) == 4:
        try:
            return TrajectoryEvent(raw[0], raw[1], raw[2], raw[3])
        except ValueError:
            _fail(CODE_INVALID_EVENT)
    _fail(CODE_INVALID_EVENT)


class TrajectoryAccumulator:
    """In-memory accumulator for one hospital admission episode."""

    def __init__(
        self,
        end_minutes: object,
        baseline: Mapping[str, tuple[object, object, object]],
    ) -> None:
        end = _real_float(end_minutes, CODE_INVALID_EPISODE)
        if end <= LANDMARK_MINUTES:
            _fail(CODE_INVALID_EPISODE)
        self._end_minutes = end
        self._baseline = _baseline_observations(baseline)
        self._events: dict[str, dict[str, dict[float, float | object]]] = {
            name: {field: {} for field in SUPPORTED_FIELDS}
            for name, _lower, _upper in WINDOWS
        }
        self._finished_result: TrajectoryResult | None = None

    def __repr__(self) -> str:
        return "<TrajectoryAccumulator private>"

    @staticmethod
    def _window_for_specimen(specimen: float) -> tuple[str, float, float] | None:
        for name, lower, upper in WINDOWS:
            if lower < specimen <= upper:
                return name, lower, upper
        return None

    def add_event(self, event: TrajectoryEvent | tuple[object, object, object, object]) -> bool:
        """Add an event and return whether it passed the timing and availability checks.

        Events outside the two fixed windows, after documented episode end, or
        whose availability exceeds the relevant window end are ignored.  They
        are not treated as negative clinical events.
        """
        if self._finished_result is not None:
            _fail(CODE_FINISHED)
        item = _coerce_event(event)
        window = self._window_for_specimen(item.specimen_minutes)
        if window is None:
            return False
        name, _lower, upper = window
        observation_end = min(self._end_minutes, upper)
        if item.specimen_minutes > observation_end or item.available_minutes > observation_end:
            return False
        bucket = self._events[name][item.field]
        prior = bucket.get(item.specimen_minutes)
        if prior is _CONFLICT:
            return True
        if prior is None:
            bucket[item.specimen_minutes] = item.value
        elif prior != item.value:
            bucket[item.specimen_minutes] = _CONFLICT
        return True

    add = add_event

    @staticmethod
    def _empty_field_summary() -> FieldWindowSummary:
        return FieldWindowSummary(0, None, None, None, None, None, None, None, None, None, None, None)

    def _field_summary(self, field: str, window_name: str) -> FieldWindowSummary:
        eligible_values = [
            (stamp, value)
            for stamp, value in self._events[window_name][field].items()
            if value is not _CONFLICT
        ]
        if not eligible_values:
            return self._empty_field_summary()
        ordered = sorted(eligible_values, key=lambda pair: pair[0])
        first_stamp, first_value = ordered[0]
        last_stamp, last_value = ordered[-1]
        min_stamp, min_value = min(ordered, key=lambda pair: (pair[1], pair[0]))
        max_stamp, max_value = min(ordered, key=lambda pair: (-pair[1], pair[0]))
        baseline = self._baseline.get(field)
        baseline_value = None if baseline is None else baseline.value
        return FieldWindowSummary(
            len(ordered),
            first_value,
            first_stamp,
            last_value,
            last_stamp,
            min_value,
            min_stamp,
            max_value,
            max_stamp,
            None if baseline_value is None else max_value - baseline_value,
            None if baseline_value is None else min_value - baseline_value,
            None if baseline_value is None else last_value - baseline_value,
        )

    def _window_summary(self, name: str, lower: float, upper: float) -> WindowSummary:
        observation_end = min(self._end_minutes, upper)
        eligible = self._end_minutes > lower
        reason = None if eligible else "episode_end_before_window_start"
        fields = {
            field: self._field_summary(field, name) if eligible else self._empty_field_summary()
            for field in SUPPORTED_FIELDS
        }
        return WindowSummary(
            name,
            lower,
            upper,
            observation_end,
            self._end_minutes >= upper,
            eligible,
            reason,
            fields,
        )

    def finish(self) -> TrajectoryResult:
        """Finalize and return the immutable result."""
        if self._finished_result is not None:
            return self._finished_result
        windows = {
            name: self._window_summary(name, lower, upper)
            for name, lower, upper in WINDOWS
        }
        result = TrajectoryResult(
            self._end_minutes,
            LANDMARK_MINUTES,
            windows,
            TrajectoryQualification(),
        )
        self._finished_result = result
        return result


def qualify_trajectory(
    end_minutes: object,
    baseline: Mapping[str, tuple[object, object, object]],
    later_events: Iterable[TrajectoryEvent | tuple[object, object, object, object]],
) -> TrajectoryResult:
    """Check an episode from synthetic or in-memory observations only."""
    accumulator = TrajectoryAccumulator(end_minutes, baseline)
    try:
        iterator = iter(later_events)
    except Exception:
        _fail(CODE_INVALID_EVENT)
    try:
        for event in iterator:
            accumulator.add_event(event)
    except ValueError as exc:
        if str(exc) in {
            CODE_FINISHED,
            CODE_INVALID_EVENT,
            CODE_INVALID_FIELD,
            CODE_INVALID_VALUE,
            CODE_INVALID_TIME,
        }:
            _fail(CODE_INVALID_EVENT)
        _fail(CODE_INVALID_EVENT)
    except Exception:
        _fail(CODE_INVALID_EVENT)
    return accumulator.finish()


__all__ = [
    "ERROR",
    "LANDMARK_MINUTES",
    "SUPPORTED_FIELDS",
    "FIELDS",
    "EARLY_WINDOW",
    "LATE_WINDOW",
    "WINDOWS",
    "CODE_INVALID_EPISODE",
    "CODE_INVALID_BASELINE",
    "CODE_INVALID_EVENT",
    "CODE_INVALID_FIELD",
    "CODE_INVALID_VALUE",
    "CODE_INVALID_TIME",
    "CODE_FINISHED",
    "BaselineObservation",
    "TrajectoryEvent",
    "FieldWindowSummary",
    "WindowSummary",
    "TrajectoryQualification",
    "TrajectoryResult",
    "TrajectoryAccumulator",
    "qualify_trajectory",
]
