"""CES-D-10 score calculated from complete items, with an optional stored total (CD3).

A score does not show a completed questionnaire or a diagnosis. The adapter
accepts only the original CD1 projected Observation schema and canonical visit
order. Patient-level arrays stay private in the caller's local process.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

import bran_cesd_source_cd1 as original


ERROR = "cesd_calculated_cd3_source_contract_failed"
SCHEMA = "bran-cesd-calculated-cd3-source-support-v1"
MINIMUM_TOTAL = 100
MINIMUM_FOLD = 20


def require(value: bool) -> None:
    if not value:
        raise ValueError(ERROR) from None


def parse(
    rows: Iterable[Mapping[str, object]],
    canonical_visits: tuple[tuple[str, str, str], ...],
) -> original.PrivateCESDSource:
    """Return a private complete-item score in the original CD1 interface.

    All ten item rows must qualify. A stored total may be absent. If any row
    identifies the total by its source or concept, it must have the original
    documented representation and agree with the calculated score.
    """
    try:
        lookup, by_person = original._canonical_index(canonical_visits)
        n = len(canonical_visits)
        scores = np.full(n, np.nan, dtype=float)
        items = np.full((n, len(original.ITEMS)), np.nan, dtype=float)
        observed = np.zeros(n, dtype=bool)
        seen: dict[tuple[int, str], int] = {}
        invalid: set[int] = set()
        present: dict[int, set[str]] = {index: set() for index in range(n)}
        concept_to_item = {concept: name for name, concept in original.ITEM_CONCEPTS.items()}

        require(isinstance(rows, Iterable) and not isinstance(rows, (str, bytes, bytearray)))
        for number, raw_row in enumerate(rows, start=1):
            require(number <= original.MAX_ROWS)
            row = original._validate_row_shape(raw_row)
            source_prefix = original._source_prefix(row["observation_source_value"])
            concept = row["observation_concept_id"].strip()
            source_kind = (source_prefix if source_prefix in original.ITEMS
                           or source_prefix == original.TOTAL_SOURCE else None)
            concept_kind = concept_to_item.get(concept)
            concept_is_total = concept == original.TOTAL_CONCEPT
            if source_kind is None and concept_kind is None and not concept_is_total:
                continue

            person = row["person_id"]
            index = lookup.get((person, row["observation_date"], row["visit_occurrence_id"]))
            if index is None:
                invalid.update(by_person.get(person, ()))
                continue
            expected = source_kind if source_kind is not None else concept_kind
            identifiers_match = (
                expected is not None
                and ((expected == original.TOTAL_SOURCE and concept_is_total)
                     or (expected in original.ITEMS and concept == original.ITEM_CONCEPTS[expected]))
                and source_kind == expected
                and (concept_kind is None or concept_kind == expected)
            )
            if (not identifiers_match
                    or not original._datetime_matches_day(row["observation_datetime"],
                                                          row["observation_date"])
                    or not original._unit_is_no_unit(row)):
                invalid.add(index)
                continue

            if expected in original.ITEMS:
                answer = row["value_as_concept_id"].strip()
                if answer not in original.ANSWER_TO_SCORE:
                    invalid.add(index)
                    continue
                value = original.ANSWER_TO_SCORE[answer]
                if not original._blank(row["value_as_number"]):
                    try:
                        numeric = original._finite_integer(row["value_as_number"], 0, 3)
                    except ValueError:
                        invalid.add(index)
                        continue
                    if numeric != value:
                        invalid.add(index)
                        continue
            else:
                if row["value_as_concept_id"].strip() not in {"", "0"}:
                    invalid.add(index)
                    continue
                try:
                    value = original._finite_integer(row["value_as_number"], 0, 30)
                except ValueError:
                    invalid.add(index)
                    continue

            key = (index, expected)
            present[index].add(expected)
            previous = seen.get(key)
            if previous is not None and previous != value:
                invalid.add(index)
            else:
                seen[key] = value

        for index in range(n):
            if index in invalid or not set(original.ITEMS) <= present[index]:
                continue
            values = np.asarray([seen[(index, name)] for name in original.ITEMS], dtype=float)
            calculated = int(values.sum())
            if (original.TOTAL_SOURCE in present[index]
                    and seen[(index, original.TOTAL_SOURCE)] != calculated):
                continue
            items[index] = values
            scores[index] = float(calculated)
            observed[index] = True
        return original._make_result(scores, items, observed)
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def support_report(observed: np.ndarray, folds: np.ndarray) -> dict[str, object]:
    """Return only fixed source support Booleans, never values or counts."""
    require(type(observed) is np.ndarray and observed.ndim == 1
            and observed.dtype == np.dtype(bool))
    require(type(folds) is np.ndarray and folds.shape == observed.shape
            and folds.dtype.kind in "iu" and set(folds.tolist()) == set(range(5)))
    result = {
        "schema": SCHEMA,
        "overall_at_least_100": bool(np.count_nonzero(observed) >= MINIMUM_TOTAL),
        "every_outer_fold_at_least_20": bool(all(
            np.count_nonzero(observed & (folds == fold)) >= MINIMUM_FOLD
            for fold in range(5))),
        "source_only": True,
        "retinal_eligibility_applied": False,
    }
    validate_support_report(result)
    return result


def validate_support_report(report: object) -> None:
    require(type(report) is dict and set(report) == {
        "schema", "overall_at_least_100", "every_outer_fold_at_least_20",
        "source_only", "retinal_eligibility_applied"})
    require(report["schema"] == SCHEMA)
    require(all(type(report[key]) is bool for key in (
        "overall_at_least_100", "every_outer_fold_at_least_20",
        "source_only", "retinal_eligibility_applied")))
    require(report["source_only"] is True and report["retinal_eligibility_applied"] is False)
    require(not report["every_outer_fold_at_least_20"] or report["overall_at_least_100"])


__all__ = ("ERROR", "SCHEMA", "parse", "support_report", "validate_support_report")
