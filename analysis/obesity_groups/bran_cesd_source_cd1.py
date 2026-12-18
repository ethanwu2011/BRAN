"""Source adapter for the recorded CES-D-10 score (CD1).

This module accepts only a caller-qualified tuple of person, observation date
and visit occurrence identifier plus an iterable of fixed Observation-column
mappings.  It returns a private read-only array result.  A true value in
``observed`` means that all ten scored items and the stored total were present
and agreed.  It does not mean a completed examination or a depression
diagnosis.

The answer concepts are the public AI-READI scored concepts.  In particular,
the public source mapping has already placed the positive-mood items ces5 and
ces8 in reverse scored answer order.  This adapter therefore never reverses
those fields again and never falls back to numeric item values, labels or
aliases.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
import math

import numpy as np


ERROR = "cesd_source_contract_failed"
TOTAL_CONCEPT = "1761347"
TOTAL_SOURCE = "cestl"
ANSWER_TO_SCORE = {
    "2005200141": 0,
    "2005200142": 1,
    "2005200143": 2,
    "2005200144": 3,
}
ITEMS = (
    "ces1",
    "ces2",
    "ces3",
    "ces4",
    "ces5",
    "ces6",
    "ces7",
    "ces8",
    "ces9",
    "ces10",
)
ITEM_CONCEPTS = {
    "ces1": "1761605",
    "ces2": "1761791",
    "ces3": "1761895",
    "ces4": "1761503",
    "ces5": "1761675",
    "ces6": "1761739",
    "ces7": "1761695",
    "ces8": "1761700",
    "ces9": "1761319",
    "ces10": "1761073",
}

# The fixed projection read by the parser. The caller must project its OMOP
# Observation rows into these exact keys.
OBSERVATION_COLUMNS = (
    "person_id",
    "observation_concept_id",
    "observation_source_value",
    "value_as_number",
    "value_as_concept_id",
    "observation_date",
    "observation_datetime",
    "visit_occurrence_id",
    "unit_concept_id",
    "unit_source_value",
)
MAX_ROWS = 10_000_000


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _iso_day(value: object) -> str:
    _require(type(value) is str)
    parsed = date.fromisoformat(value)
    _require(parsed.isoformat() == value)
    return value


def _nonempty_text(value: object) -> str:
    _require(type(value) is str and bool(value.strip()))
    return value


def _source_prefix(value: str) -> str:
    prefix, _separator, _suffix = value.partition(",")
    return prefix.strip()


def _finite_integer(value: object, minimum: int, maximum: int) -> int:
    _require(type(value) is not bool)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(ERROR) from None
    _require(math.isfinite(number) and number.is_integer())
    integer = int(number)
    _require(minimum <= integer <= maximum)
    return integer


def _blank(value: object) -> bool:
    return value == ""


def _unit_is_no_unit(row: Mapping[str, object]) -> bool:
    return row["unit_concept_id"].strip() in {"", "0"} and row["unit_source_value"] == ""


def _datetime_matches_day(value: str, day: str) -> bool:
    if value == "":
        return True
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return parsed.date().isoformat() == day


def _validate_row_shape(row: object) -> Mapping[str, object]:
    _require(isinstance(row, Mapping))
    _require(set(row) == set(OBSERVATION_COLUMNS) and len(row) == len(OBSERVATION_COLUMNS))
    for key in (
        "person_id",
        "observation_concept_id",
        "observation_source_value",
        "value_as_concept_id",
        "observation_date",
        "observation_datetime",
        "visit_occurrence_id",
        "unit_concept_id",
        "unit_source_value",
    ):
        _require(type(row[key]) is str)
    _require(type(row["value_as_number"]) in {str, int, float})
    _require(type(row["value_as_number"]) is not bool)
    return row


@dataclass(frozen=True, repr=False, slots=True)
class PrivateCESDSource:
    """Read-only local arrays for a caller-owned canonical visit order."""

    scores: np.ndarray
    items: np.ndarray
    observed: np.ndarray

    def __repr__(self) -> str:
        return "<PrivateCESDSource>"

    def __reduce__(self, protocol: object = None):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol: object):
        raise TypeError(ERROR)


def _canonical_index(canonical_visits: tuple[tuple[str, str, str], ...]):
    _require(type(canonical_visits) is tuple and bool(canonical_visits))
    lookup: dict[tuple[str, str, str], int] = {}
    by_person: dict[str, list[int]] = {}
    visit_owner: dict[str, tuple[str, str, str]] = {}
    for index, item in enumerate(canonical_visits):
        _require(type(item) is tuple and len(item) == 3)
        person = _nonempty_text(item[0])
        day = _iso_day(item[1])
        visit = _nonempty_text(item[2])
        key = (person, day, visit)
        _require(key not in lookup)
        _require(visit not in visit_owner or visit_owner[visit] == key)
        lookup[key] = index
        by_person.setdefault(person, []).append(index)
        visit_owner[visit] = key
    return lookup, by_person


def _make_result(scores: np.ndarray, items: np.ndarray, observed: np.ndarray) -> PrivateCESDSource:
    for array in (scores, items, observed):
        array.setflags(write=False)
    return PrivateCESDSource(scores=scores, items=items, observed=observed)


def parse(rows: Iterable[Mapping[str, object]], canonical_visits: tuple[tuple[str, str, str], ...]) -> PrivateCESDSource:
    """Parse projected Observation rows for the supplied canonical visit order.

    Rows whose source and concept are unrelated to the CES-D items are
    ignored after schema validation.  A row that identifies an item or
    total by either its exact source prefix or its exact question concept must
    match the other identifier and the canonical date and visit.  Such a
    mismatch makes that canonical person and visit unsupported.  Identical
    normalized duplicates collapse, while conflicting duplicates make the
    canonical person and visit unsupported.
    """
    try:
        lookup, by_person = _canonical_index(canonical_visits)
        n = len(canonical_visits)
        scores = np.full(n, np.nan, dtype=float)
        items = np.full((n, len(ITEMS)), np.nan, dtype=float)
        observed = np.zeros(n, dtype=bool)
        seen: dict[tuple[int, str], int] = {}
        invalid: set[int] = set()
        present: dict[int, set[str]] = {index: set() for index in range(n)}

        _require(isinstance(rows, Iterable) and not isinstance(rows, (str, bytes, bytearray)))
        for number, raw_row in enumerate(rows, start=1):
            _require(number <= MAX_ROWS)
            row = _validate_row_shape(raw_row)
            source_prefix = _source_prefix(row["observation_source_value"])
            concept = row["observation_concept_id"].strip()
            source_kind = source_prefix if source_prefix in ITEMS or source_prefix == TOTAL_SOURCE else None
            concept_kind = next((name for name, value in ITEM_CONCEPTS.items() if value == concept), None)
            concept_is_total = concept == TOTAL_CONCEPT
            relevant = source_kind is not None or concept_kind is not None or concept_is_total
            if not relevant:
                continue

            person = row["person_id"]
            key = (person, row["observation_date"], row["visit_occurrence_id"])
            index = lookup.get(key)
            if index is None:
                # A relevant row from a canonical person but a different date
                # or visit cannot be assigned safely to another visit.
                invalid.update(by_person.get(person, ()))
                continue

            expected_kind = source_kind if source_kind is not None else concept_kind
            identifiers_match = (
                expected_kind is not None
                and ((expected_kind == TOTAL_SOURCE and concept_is_total)
                     or (expected_kind in ITEMS and concept == ITEM_CONCEPTS[expected_kind]))
                and source_kind == expected_kind
                and ((concept_kind is None) or concept_kind == expected_kind)
            )
            if not identifiers_match:
                invalid.add(index)
                continue
            if not _datetime_matches_day(row["observation_datetime"], row["observation_date"]):
                invalid.add(index)
                continue
            if not _unit_is_no_unit(row):
                invalid.add(index)
                continue

            if expected_kind in ITEMS:
                answer = row["value_as_concept_id"].strip()
                if answer not in ANSWER_TO_SCORE:
                    invalid.add(index)
                    continue
                value = ANSWER_TO_SCORE[answer]
                # Numeric item values are redundant checks only.  They never
                # supply the score and must agree when present.
                if not _blank(row["value_as_number"]):
                    try:
                        if _finite_integer(row["value_as_number"], 0, 3) != value:
                            invalid.add(index)
                            continue
                    except ValueError:
                        invalid.add(index)
                        continue
                item_key = (index, expected_kind)
                present[index].add(expected_kind)
                previous = seen.get(item_key)
                if previous is not None and previous != value:
                    invalid.add(index)
                else:
                    seen[item_key] = value
            else:
                if row["value_as_concept_id"].strip() not in {"", "0"}:
                    invalid.add(index)
                    continue
                try:
                    value = _finite_integer(row["value_as_number"], 0, 30)
                except ValueError:
                    invalid.add(index)
                    continue
                total_key = (index, TOTAL_SOURCE)
                present[index].add(TOTAL_SOURCE)
                previous = seen.get(total_key)
                if previous is not None and previous != value:
                    invalid.add(index)
                else:
                    seen[total_key] = value

        for index in range(n):
            if index in invalid or len(present[index]) != len(ITEMS) + 1:
                continue
            values = np.asarray([seen[(index, field)] for field in ITEMS], dtype=float)
            total = seen[(index, TOTAL_SOURCE)]
            if total != int(values.sum()):
                continue
            items[index] = values
            scores[index] = float(total)
            observed[index] = True
        return _make_result(scores, items, observed)
    except Exception:
        raise ValueError(ERROR) from None


__all__ = [
    "ANSWER_TO_SCORE",
    "ERROR",
    "ITEMS",
    "ITEM_CONCEPTS",
    "OBSERVATION_COLUMNS",
    "PrivateCESDSource",
    "TOTAL_CONCEPT",
    "TOTAL_SOURCE",
    "parse",
]
