"""Source adapter for complete-item PAID-5 diabetes distress scores (D11).

The adapter accepts only the caller's verified canonical person, day and visit
tuples plus the fixed OMOP Observation projection. It produces private
read-only arrays for local support checks. A score is the sum of five exact
scored answer concepts from zero through twenty. It is not a depression
diagnosis or verified survey-completion record.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
import math

import numpy as np


ERROR = "paid5_source_d11_contract_failed"
ITEMS = ("paid_scrd", "paid_dpr", "paid_wr", "paid_eng", "paid_cml")
ITEM_CONCEPTS = {
    "paid_scrd": "2005200044",
    "paid_dpr": "2005200045",
    "paid_wr": "2005200046",
    "paid_eng": "2005200047",
    "paid_cml": "2005200048",
}
ANSWER_TO_SCORE = {
    "2005200213": 0,
    "2005200214": 1,
    "2005200215": 2,
    "2005200216": 3,
    "2005200217": 4,
}
TOTAL_SOURCE = "paidscore"
TOTAL_CONCEPT = "2005200049"
NO_RESPONSE_SOURCE = "paid_nd"
NO_RESPONSE_CONCEPT = "915709"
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
OUTER_FOLDS = (0, 1, 2, 3, 4)


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _day(value: object) -> str:
    _require(type(value) is str)
    parsed = date.fromisoformat(value)
    _require(parsed.isoformat() == value)
    return value


def _text(value: object) -> str:
    _require(type(value) is str and bool(value.strip()))
    return value


def _source_prefix(value: str) -> str:
    prefix, _separator, _suffix = value.partition(",")
    return prefix.strip()


def _integer(value: object, minimum: int, maximum: int) -> int:
    _require(type(value) is not bool)
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(ERROR) from None
    _require(math.isfinite(number) and number.is_integer())
    integer = int(number)
    _require(minimum <= integer <= maximum)
    return integer


def _datetime_matches_day(value: str, day: str) -> bool:
    if value == "":
        return True
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return parsed.date().isoformat() == day


def _no_unit(row: Mapping[str, object]) -> bool:
    return row["unit_concept_id"].strip() in {"", "0"} and row["unit_source_value"] == ""


def _row(raw: object) -> Mapping[str, object]:
    _require(isinstance(raw, Mapping))
    _require(set(raw) == set(OBSERVATION_COLUMNS) and len(raw) == len(OBSERVATION_COLUMNS))
    for key in (
        "person_id", "observation_concept_id", "observation_source_value",
        "value_as_concept_id", "observation_date", "observation_datetime",
        "visit_occurrence_id", "unit_concept_id", "unit_source_value",
    ):
        _require(type(raw[key]) is str)
    _require(type(raw["value_as_number"]) in {str, int, float}
             and type(raw["value_as_number"]) is not bool)
    return raw


def _index_visits(canonical_visits: tuple[tuple[str, str, str], ...]):
    _require(type(canonical_visits) is tuple and bool(canonical_visits))
    lookup: dict[tuple[str, str, str], int] = {}
    by_person: dict[str, list[int]] = {}
    visit_owner: dict[str, int] = {}
    for index, item in enumerate(canonical_visits):
        _require(type(item) is tuple and len(item) == 3)
        person = _text(item[0])
        day = _day(item[1])
        visit = _text(item[2])
        key = (person, day, visit)
        _require(key not in lookup)
        _require(visit not in visit_owner)
        lookup[key] = index
        by_person.setdefault(person, []).append(index)
        visit_owner[visit] = index
    return lookup, by_person, visit_owner


@dataclass(frozen=True, repr=False, slots=True)
class PrivatePAID5Source:
    """Read-only arrays in the caller's canonical visit order."""

    scores: np.ndarray
    items: np.ndarray
    observed: np.ndarray

    def __repr__(self) -> str:
        return "<PrivatePAID5Source>"

    def __reduce__(self, protocol: object = None):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol: object):
        raise TypeError(ERROR)


def parse(rows: Iterable[Mapping[str, object]],
          canonical_visits: tuple[tuple[str, str, str], ...]) -> PrivatePAID5Source:
    """Parse five exact items at each verified canonical visit.

    All five scored answer concepts are required. The calculated total may be
    absent. If present, it must be an exact paidscore observation equal to the
    item sum. A represented paid_nd no-response marker contradicts item
    completion. Missing paid_nd does not establish survey completion.
    """
    try:
        lookup, by_person, visit_owner = _index_visits(canonical_visits)
        n = len(canonical_visits)
        scores = np.full(n, np.nan, dtype=np.float64)
        items = np.full((n, len(ITEMS)), np.nan, dtype=np.float64)
        observed = np.zeros(n, dtype=np.bool_)
        item_index = {name: index for index, name in enumerate(ITEMS)}
        concept_item = {concept: name for name, concept in ITEM_CONCEPTS.items()}
        seen: dict[tuple[int, str], int] = {}
        present: dict[int, set[str]] = {index: set() for index in range(n)}
        invalid: set[int] = set()

        _require(isinstance(rows, Iterable) and not isinstance(rows, (str, bytes, bytearray)))
        for number, raw in enumerate(rows, start=1):
            _require(number <= MAX_ROWS)
            row = _row(raw)
            source = _source_prefix(row["observation_source_value"])
            concept = row["observation_concept_id"].strip()
            source_item = source if source in item_index else None
            concept_item_name = concept_item.get(concept)
            source_total = source == TOTAL_SOURCE
            concept_total = concept == TOTAL_CONCEPT
            source_no_response = source == NO_RESPONSE_SOURCE
            relevant = (source_item is not None or concept_item_name is not None
                        or source_total or concept_total or source_no_response)
            if not relevant:
                continue

            person = row["person_id"]
            row_day = row["observation_date"]
            row_visit = row["visit_occurrence_id"]
            index = lookup.get((person, row_day, row_visit))
            if index is None:
                # A visit identifier known to another canonical person is a
                # cross-person link conflict, not an unrelated older visit.
                owner = visit_owner.get(row_visit)
                if owner is not None and canonical_visits[owner][0] != person:
                    invalid.add(owner)
                    invalid.update(by_person.get(person, ()))
                    continue
                # A questionnaire on another date and another visit is outside
                # this index source check. If either half of the canonical
                # visit key matches, the other half is contradictory.
                for candidate in by_person.get(person, ()):
                    canonical_day = canonical_visits[candidate][1]
                    canonical_visit = canonical_visits[candidate][2]
                    if row_day == canonical_day or row_visit == canonical_visit:
                        invalid.add(candidate)
                continue
            if not _datetime_matches_day(row["observation_datetime"], row["observation_date"]):
                invalid.add(index)
                continue
            if not _no_unit(row):
                invalid.add(index)
                continue

            if source_no_response:
                if concept != NO_RESPONSE_CONCEPT:
                    invalid.add(index)
                    continue
                invalid.add(index)
                continue

            if source_item is not None or concept_item_name is not None:
                expected = source_item if source_item is not None else concept_item_name
                if (source_item != expected or concept_item_name != expected
                        or concept != ITEM_CONCEPTS[expected]):
                    invalid.add(index)
                    continue
                answer = row["value_as_concept_id"].strip()
                if answer not in ANSWER_TO_SCORE:
                    invalid.add(index)
                    continue
                value = ANSWER_TO_SCORE[answer]
                if row["value_as_number"] != "":
                    try:
                        if _integer(row["value_as_number"], 0, 4) != value:
                            invalid.add(index)
                            continue
                    except ValueError:
                        invalid.add(index)
                        continue
                present[index].add(expected)
                key = (index, expected)
                previous = seen.get(key)
                if previous is not None and previous != value:
                    invalid.add(index)
                else:
                    seen[key] = value
                continue

            if source_total or concept_total:
                if not (source_total and concept_total):
                    invalid.add(index)
                    continue
                if row["value_as_concept_id"].strip() not in {"", "0"}:
                    invalid.add(index)
                    continue
                try:
                    value = _integer(row["value_as_number"], 0, 20)
                except ValueError:
                    invalid.add(index)
                    continue
                present[index].add(TOTAL_SOURCE)
                key = (index, TOTAL_SOURCE)
                previous = seen.get(key)
                if previous is not None and previous != value:
                    invalid.add(index)
                else:
                    seen[key] = value

        for index in range(n):
            if index in invalid or not set(ITEMS) <= present[index]:
                continue
            values = np.asarray([seen[(index, item)] for item in ITEMS], dtype=np.float64)
            total = int(values.sum())
            if TOTAL_SOURCE in present[index] and seen[(index, TOTAL_SOURCE)] != total:
                continue
            items[index] = values
            scores[index] = float(total)
            observed[index] = True

        for array in (scores, items, observed):
            array.setflags(write=False)
        return PrivatePAID5Source(scores=scores, items=items, observed=observed)
    except Exception:
        raise ValueError(ERROR) from None


def support_report(observed: np.ndarray, folds: np.ndarray) -> dict[str, object]:
    """Return only fixed Boolean support flags for the original outer folds."""
    _require(type(observed) is np.ndarray and observed.dtype == np.dtype(bool) and observed.ndim == 1)
    _require(type(folds) is np.ndarray and folds.dtype == np.dtype(np.int64)
             and folds.shape == observed.shape and set(folds.tolist()) == set(OUTER_FOLDS))
    overall = bool(observed.sum() >= 100)
    each_fold = bool(all(int(np.sum(observed & (folds == fold))) >= 20 for fold in OUTER_FOLDS))
    result = {
        "schema": "bran-paid5-source-d11-support-v1",
        "overall_at_least_100": overall,
        "every_outer_fold_at_least_20": each_fold,
        "source_support_qualified": overall and each_fold,
        "source_only": True,
        "retinal_eligibility_applied": False,
        "cesd_eligibility_applied": False,
        "survey_completion_verified": False,
        "depression_diagnosis_assessed": False,
        "patient_level_output_emitted": False,
        "exact_counts_released": False,
        "item_values_released": False,
        "score_values_released": False,
    }
    validate_support_report(result)
    return result


def validate_support_report(value: object) -> None:
    keys = {
        "schema", "overall_at_least_100", "every_outer_fold_at_least_20",
        "source_support_qualified", "source_only", "retinal_eligibility_applied",
        "cesd_eligibility_applied", "survey_completion_verified",
        "depression_diagnosis_assessed", "patient_level_output_emitted",
        "exact_counts_released", "item_values_released", "score_values_released",
    }
    _require(type(value) is dict and set(value) == keys)
    _require(value["schema"] == "bran-paid5-source-d11-support-v1")
    for key in ("overall_at_least_100", "every_outer_fold_at_least_20", "source_support_qualified"):
        _require(type(value[key]) is bool)
    _require(value["source_support_qualified"] == (
        value["overall_at_least_100"] and value["every_outer_fold_at_least_20"]))
    _require(value["source_only"] is True)
    _require(all(value[key] is False for key in (
        "retinal_eligibility_applied", "cesd_eligibility_applied",
        "survey_completion_verified", "depression_diagnosis_assessed",
        "patient_level_output_emitted", "exact_counts_released",
        "item_values_released", "score_values_released")))


__all__ = [
    "ANSWER_TO_SCORE", "ERROR", "ITEMS", "ITEM_CONCEPTS", "NO_RESPONSE_CONCEPT",
    "NO_RESPONSE_SOURCE", "OBSERVATION_COLUMNS", "OUTER_FOLDS", "PrivatePAID5Source",
    "TOTAL_CONCEPT", "TOTAL_SOURCE", "parse", "support_report", "validate_support_report",
]
