"""Threshold-only classification of the fixed questionnaire visit keys (D15). No source I/O."""
from __future__ import annotations

from datetime import date
from collections.abc import Iterable, Mapping

import numpy as np

import bran_cesd_source_cd1 as cesd
import bran_paid5_source_d11 as paid
import bran_mental_health_source_diagnostic_d13 as d13


ERROR = "bran_mental_health_linkage_d15_contract_failed"
SCHEMA = "bran-mental-health-linkage-d15-v1"
INSTRUMENTS = ("cesd10", "paid5")
METADATA_COLUMNS = (
    "person_id", "observation_concept_id", "observation_source_value",
    "observation_date", "observation_datetime", "visit_occurrence_id",
)
CATEGORIES = (
    "relevant_canonical_person_row",
    "exact_composite_key",
    "canonical_date_other_visit",
    "canonical_visit_other_date",
    "other_date_other_visit",
    "crossperson_visit_owner",
    "exact_key_datetime_day_conflict",
)
MIN_CATEGORY = 20
MIN_OVERALL = 100
MIN_FOLD = 20


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _day(value: object) -> str:
    require(type(value) is str)
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ValueError(ERROR) from None
    require(parsed.isoformat() == value)
    return value


def _validated_index(canonical_visits, population_ids, folds):
    require(type(population_ids) is tuple and bool(population_ids)
            and all(type(pid) is str and bool(pid) for pid in population_ids)
            and len(set(population_ids)) == len(population_ids))
    require(type(folds) is np.ndarray and folds.shape == (len(population_ids),)
            and folds.dtype.kind in "iu" and set(folds.tolist()) == set(range(5)))
    require(type(canonical_visits) is tuple)
    population = set(population_ids)
    by_person = {}
    visit_owner = {}
    for item in canonical_visits:
        require(type(item) is tuple and len(item) == 3)
        person, raw_day, visit = item
        require(type(person) is str and person in population and person not in by_person
                and type(visit) is str and bool(visit))
        day = _day(raw_day)
        require(visit not in visit_owner)
        by_person[person] = (day, visit)
        visit_owner[visit] = person
    return population, by_person, visit_owner


def _row(value: object):
    require(isinstance(value, Mapping) and set(value) == set(METADATA_COLUMNS))
    require(all(type(value[name]) is str for name in METADATA_COLUMNS))
    return value


def _threshold(mask: set[str], population: set[str]) -> bool | None:
    require(mask <= population)
    complement = len(population) - len(mask)
    return None if 0 < complement < MIN_CATEGORY else len(mask) >= MIN_CATEGORY


def _exact_support(mask: set[str], ids: tuple[str, ...], folds: np.ndarray) -> dict[str, bool]:
    require(mask <= set(ids))
    return {
        "overall_at_least_100": len(mask) >= MIN_OVERALL,
        "every_outer_fold_at_least_20": all(
            sum(person in mask for person, fold in zip(ids, folds) if fold == k) >= MIN_FOLD
            for k in range(5)),
    }


def classify(rows: Iterable[Mapping[str, object]], canonical_visits,
             population_ids, folds) -> dict:
    """Classify key relations without receiving item answers, totals, or scores."""
    population, by_person, visit_owner = _validated_index(
        canonical_visits, population_ids, folds)
    require(isinstance(rows, Iterable) and not isinstance(rows, (str, bytes, bytearray)))
    seen = {name: {category: set() for category in CATEGORIES} for name in INSTRUMENTS}
    for raw in rows:
        row = _row(raw)
        for name in INSTRUMENTS:
            if not d13._relevant(name, row):
                continue
            person = row["person_id"]
            day = row["observation_date"]
            visit = row["visit_occurrence_id"]
            owner = visit_owner.get(visit)
            if owner is not None and owner != person:
                seen[name]["crossperson_visit_owner"].add(owner)
            if person not in population:
                continue
            seen[name]["relevant_canonical_person_row"].add(person)
            key = by_person.get(person)
            if key is None:
                continue
            canonical_day, canonical_visit = key
            if day == canonical_day and visit == canonical_visit:
                seen[name]["exact_composite_key"].add(person)
                matches_day = (cesd._datetime_matches_day(row["observation_datetime"], day)
                               if name == "cesd10" else
                               paid._datetime_matches_day(row["observation_datetime"], day))
                if not matches_day:
                    seen[name]["exact_key_datetime_day_conflict"].add(person)
            elif day == canonical_day:
                seen[name]["canonical_date_other_visit"].add(person)
            elif visit == canonical_visit:
                seen[name]["canonical_visit_other_date"].add(person)
            else:
                seen[name]["other_date_other_visit"].add(person)
    indexed = set(by_person)
    report = {
        "schema": SCHEMA,
        "canonical_index": {
            "present_at_least_20": _threshold(indexed, population),
            "missing_or_ambiguous_at_least_20": _threshold(population-indexed, population),
        },
        "instruments": {
            name: {
                "categories_at_least_20": {
                    category: _threshold(seen[name][category], population)
                    for category in CATEGORIES},
                "exact_key_support": _exact_support(
                    seen[name]["exact_composite_key"], population_ids, folds),
            } for name in INSTRUMENTS},
        "category_sets_overlap": True,
        "source_metadata_only": True,
        "answers_or_scores_read": False,
        "exact_counts_emitted": False,
        "identifiers_or_dates_emitted": False,
        "relinked_visits_created": False,
    }
    validate_report(report)
    return report


def validate_report(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "canonical_index", "instruments", "category_sets_overlap",
        "source_metadata_only", "answers_or_scores_read", "exact_counts_emitted",
        "identifiers_or_dates_emitted", "relinked_visits_created",
    } and value["schema"] == SCHEMA)
    require(type(value["canonical_index"]) is dict
            and set(value["canonical_index"]) == {
                "present_at_least_20", "missing_or_ambiguous_at_least_20"})
    for result in value["canonical_index"].values():
        require(result is None or type(result) is bool)
    require(type(value["instruments"]) is dict
            and set(value["instruments"]) == set(INSTRUMENTS))
    for instrument in INSTRUMENTS:
        part = value["instruments"][instrument]
        require(type(part) is dict and set(part) == {
            "categories_at_least_20", "exact_key_support"})
        categories = part["categories_at_least_20"]
        require(type(categories) is dict and set(categories) == set(CATEGORIES)
                and all(result is None or type(result) is bool
                        for result in categories.values()))
        support = part["exact_key_support"]
        require(type(support) is dict and set(support) == {
            "overall_at_least_100", "every_outer_fold_at_least_20"}
            and all(type(result) is bool for result in support.values())
            and (not support["every_outer_fold_at_least_20"]
                 or support["overall_at_least_100"]))
    for key, expected in (
        ("category_sets_overlap", True), ("source_metadata_only", True),
        ("answers_or_scores_read", False), ("exact_counts_emitted", False),
        ("identifiers_or_dates_emitted", False), ("relinked_visits_created", False),
    ):
        require(value[key] is expected)


__all__ = ["ERROR", "SCHEMA", "INSTRUMENTS", "METADATA_COLUMNS",
           "CATEGORIES", "MIN_CATEGORY", "MIN_OVERALL", "MIN_FOLD",
           "classify", "validate_report"]
