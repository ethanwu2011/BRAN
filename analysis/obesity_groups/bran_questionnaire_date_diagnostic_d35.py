"""Date-format diagnostic for the D19 recorded visit rows (D35). No source I/O.

Returned objects hold no date or source string. The caller handles the source
checks, output suppression, replay and the final run records.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, time
import re

import numpy as np

import bran_mental_health_visit_d19 as d19


ERROR = "bran_questionnaire_date_diagnostic_d35_invalid"
SCHEMA = "bran-questionnaire-date-diagnostic-d35-v1"
DAY_DATETIME_SHAPE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}[T ][0-9]{2}:[0-9]{2}")
FLAGS = {
    "patient_level_output_emitted": False,
    "identifiers_dates_or_raw_strings_emitted": False,
    "exact_counts_or_small_cells_emitted": False,
    "questionnaire_answers_read": False,
    "d19_date_gate_changed": False,
    "models_fitted": 0,
}
REASONS = (
    "recorded_visit_row",
    "d19_valid_all_rows",
    "blank_observation_day_any",
    "strict_iso_day_all_rows",
    "datetime_shaped_day_any",
    "datetime_shaped_midnight_any",
    "plausible_wrong_type_any",
    "empty_observation_datetime_any",
    "parsed_observation_datetime_any",
    "invalid_nonempty_observation_datetime_any",
    "matching_calendar_days_any",
    "mismatching_calendar_days_any",
    "aware_observation_day_any",
    "naive_observation_day_any",
    "aware_observation_datetime_any",
    "naive_observation_datetime_any",
)


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class DateFlags:
    strict_iso_day: bool
    blank_observation_day: bool
    datetime_shaped_day: bool
    datetime_shaped_midnight: bool
    datetime_shaped_aware: bool
    datetime_shaped_naive: bool
    empty_observation_datetime: bool
    parsed_observation_datetime: bool
    invalid_nonempty_observation_datetime: bool
    observation_datetime_aware: bool
    observation_datetime_naive: bool
    matching_calendar_days: bool
    mismatching_calendar_days: bool
    plausible_wrong_type: bool
    d19_accepted: bool

    def __repr__(self):
        return "<PrivateD35DateFlags>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateDiagnostic:
    row_flags: tuple[tuple[str, DateFlags], ...]
    person_masks: tuple[tuple[str, tuple[np.ndarray, ...]], ...]

    def __repr__(self):
        return "<PrivateD35DateDiagnostic>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _strict_day(raw: str) -> date | None:
    try:
        parsed = date.fromisoformat(raw)
        return parsed if parsed.isoformat() == raw else None
    except (TypeError, ValueError, OverflowError):
        return None


def _datetime(raw: str) -> datetime | None:
    try:
        return datetime.fromisoformat(raw)
    except (TypeError, ValueError, OverflowError):
        return None


def classify_row(raw: Mapping[str, object]) -> DateFlags:
    """Return only orthogonal booleans, including unchanged D19 acceptance."""
    try:
        row = d19._row(raw)
        day_text = row["observation_date"]
        stamp_text = row["observation_datetime"]
        strict = _strict_day(day_text)
        shaped = None
        if DAY_DATETIME_SHAPE.match(day_text):
            candidate = _datetime(day_text)
            component = _strict_day(day_text[:10])
            if candidate is not None and component is not None \
                    and candidate.date() == component:
                shaped = candidate
        stamp = None if stamp_text == "" else _datetime(stamp_text)
        comparable_day = strict if strict is not None else \
            (shaped.date() if shaped is not None else None)
        match = comparable_day is not None and stamp is not None \
            and comparable_day == stamp.date()
        mismatch = comparable_day is not None and stamp is not None \
            and comparable_day != stamp.date()
        plausible = strict is None and shaped is not None and (stamp_text == "" or match)
        accepted = d19._date_valid(row)
        require(accepted == (strict is not None and
                (stamp_text == "" or stamp is not None and match)))
        return DateFlags(
            strict_iso_day=strict is not None,
            blank_observation_day=day_text == "",
            datetime_shaped_day=shaped is not None,
            datetime_shaped_midnight=shaped is not None and shaped.timetz().replace(tzinfo=None) == time.min,
            datetime_shaped_aware=shaped is not None and shaped.tzinfo is not None
                and shaped.utcoffset() is not None,
            datetime_shaped_naive=shaped is not None and
                (shaped.tzinfo is None or shaped.utcoffset() is None),
            empty_observation_datetime=stamp_text == "",
            parsed_observation_datetime=stamp is not None,
            invalid_nonempty_observation_datetime=stamp_text != "" and stamp is None,
            observation_datetime_aware=stamp is not None and stamp.tzinfo is not None
                and stamp.utcoffset() is not None,
            observation_datetime_naive=stamp is not None and
                (stamp.tzinfo is None or stamp.utcoffset() is None),
            matching_calendar_days=match,
            mismatching_calendar_days=mismatch,
            plausible_wrong_type=plausible,
            d19_accepted=accepted)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _mark(state: dict[str, bool], item: DateFlags) -> None:
    state["recorded_visit_row"] = True
    state["d19_valid_all_rows"] &= item.d19_accepted
    state["strict_iso_day_all_rows"] &= item.strict_iso_day
    for reason, flag in (
        ("blank_observation_day_any", item.blank_observation_day),
        ("datetime_shaped_day_any", item.datetime_shaped_day),
        ("datetime_shaped_midnight_any", item.datetime_shaped_midnight),
        ("plausible_wrong_type_any", item.plausible_wrong_type),
        ("empty_observation_datetime_any", item.empty_observation_datetime),
        ("parsed_observation_datetime_any", item.parsed_observation_datetime),
        ("invalid_nonempty_observation_datetime_any", item.invalid_nonempty_observation_datetime),
        ("matching_calendar_days_any", item.matching_calendar_days),
        ("mismatching_calendar_days_any", item.mismatching_calendar_days),
        ("aware_observation_day_any", item.datetime_shaped_aware),
        ("naive_observation_day_any", item.datetime_shaped_naive),
        ("aware_observation_datetime_any", item.observation_datetime_aware),
        ("naive_observation_datetime_any", item.observation_datetime_naive),
    ):
        state[reason] |= flag


def classify(rows: Iterable[Mapping[str, object]], canonical_visits, population_ids,
             folds) -> tuple[dict, PrivateDiagnostic]:
    """Aggregate only threshold booleans over original persons and folds."""
    try:
        by_person, _owner = d19._index(canonical_visits, population_ids, folds)
        require(isinstance(rows, Iterable) and not isinstance(rows, (str, bytes, bytearray)))
        position = {person: index for index, person in enumerate(population_ids)}
        states = {name: {person: {reason: reason in
                                  ("d19_valid_all_rows", "strict_iso_day_all_rows")
                                  for reason in REASONS}
                         for person in by_person} for name in d19.INSTRUMENTS}
        row_flags = []
        for raw in rows:
            row = d19._row(raw)
            person = row["person_id"]
            visit = row["visit_occurrence_id"]
            if person not in by_person or visit != by_person[person][1]:
                continue
            for instrument in d19.INSTRUMENTS:
                if not d19._relevant(instrument, row):
                    continue
                flags = classify_row(row)
                row_flags.append((instrument, flags))
                _mark(states[instrument][person], flags)
        reports = {}
        private_masks = []
        n = len(population_ids)
        for instrument in d19.INSTRUMENTS:
            masks = {reason: np.zeros(n, dtype=bool) for reason in REASONS}
            for person, state in states[instrument].items():
                if not state["recorded_visit_row"]:
                    continue
                index = position[person]
                for reason in REASONS:
                    masks[reason][index] = state[reason]
            reports[instrument] = {reason: d19._support(mask, folds)
                                   for reason, mask in masks.items()}
            for mask in masks.values():
                mask.setflags(write=False)
            private_masks.append((instrument, tuple(masks[reason] for reason in REASONS)))
        report = {"schema": SCHEMA, "instruments": reports,
                  "wrong_type_assumption_possible": True,
                  "wrong_type_not_established_without_source_diagnostic": True,
                  **FLAGS}
        validate_report(report)
        return report, PrivateDiagnostic(tuple(row_flags), tuple(private_masks))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def private_equal(left: PrivateDiagnostic, right: PrivateDiagnostic) -> bool:
    require(type(left) is PrivateDiagnostic and type(right) is PrivateDiagnostic)
    if left.row_flags != right.row_flags:
        return False
    if tuple(name for name, _ in left.person_masks) != \
            tuple(name for name, _ in right.person_masks):
        return False
    return all(np.array_equal(a, b) for (_, x), (_, y) in
               zip(left.person_masks, right.person_masks) for a, b in zip(x, y))


def validate_report(report: object) -> None:
    require(type(report) is dict and set(report) == {
        "schema", "instruments", "wrong_type_assumption_possible",
        "wrong_type_not_established_without_source_diagnostic", *FLAGS}
        and report["schema"] == SCHEMA
        and report["wrong_type_assumption_possible"] is True
        and report["wrong_type_not_established_without_source_diagnostic"] is True
        and all(type(report.get(key)) is type(value) and report[key] == value
                for key, value in FLAGS.items()))
    instruments = report["instruments"]
    require(type(instruments) is dict and set(instruments) == set(d19.INSTRUMENTS))
    for part in instruments.values():
        require(type(part) is dict and set(part) == set(REASONS))
        for support in part.values():
            require(type(support) is dict and set(support) == {
                "overall_at_least_100", "every_original_fold_at_least_20"}
                and all(type(value) is bool for value in support.values()))


__all__ = ["DateFlags", "PrivateDiagnostic", "classify_row", "classify",
           "private_equal", "validate_report", "ERROR", "SCHEMA"]
