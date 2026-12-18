"""Outcome-blind, threshold-only stage diagnostics for the mental-health readers (D13).

The functions take verified canonical visits and an Observation projection. They
keep only in-memory visit states and return fixed support Booleans. They do not
establish questionnaire completion, diagnosis or cohort eligibility.

The stages describe row linkage and parser checks in order. A positive
stage means its fixed minimum support is met overall and within every original
fold. The unique-index stage counts canonical people with an indexed visit.
Relevant-row support asks whether a recognized instrument row belongs to a
canonical person. Exact-visit support asks whether any such row matches the
person, date, and visit tuple. Coherent-row support checks the fixed source and
concept pairing, day-level timestamp, and no-unit representation. Complete
itemset support uses the original parser after removing only optional total
rows. Stored-total agreement is true when the total is absent or when a present
total agrees. Original-parser support calls the original parser unchanged.
Visit-local support changes only the specified unrelated-visit exclusion and
retains partial-key and cross-person conflicts.

These stages cannot identify a questionnaire diagnosis, prove survey
completion, establish symptom severity, or explain missing records outside the
projected source. Thresholds localize only whether support clears the existing
technical floor. A difference between stages is diagnostic and does not justify
a repaired cohort or outcome model.

The runner rebuilds the fixed disease-stratified fold assignment through the
verified upstream context, which reads labels. The projection
itself receives only canonical IDs, folds, visits, and source observations.
Here outcome-blind means that the diagnostic inspects no new outcome
relationships and makes no outcome-selected choices, not that upstream fold
reconstruction reads no labels.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import numpy as np

import bran_cesd_calculated_cd3 as cesd
import bran_cesd_source_cd1 as cesd_source
import bran_paid5_source_d11 as paid

ERROR = "mental_health_source_diagnostic_d13_contract_failed"
SCHEMA = "bran-mental-health-source-diagnostic-d13-v1"
MINIMUM_TOTAL = 100
MINIMUM_FOLD = 20
FOLDS = (0, 1, 2, 3, 4)
STAGES = (
    "canonical_unique_index_visit",
    "relevant_canonical_person_row",
    "exact_canonical_visit_row",
    "coherent_identifier_time_unit_rows",
    "complete_valid_itemset",
    "stored_total_agreement",
    "original_parser_observed",
    "visit_local_parser_observed",
)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _relevant(instrument: str, row: Mapping[str, object]) -> bool:
    if instrument == "cesd10":
        source = cesd_source._source_prefix(row["observation_source_value"])
        concept = row["observation_concept_id"].strip()
        return (source in cesd_source.ITEMS or source == cesd_source.TOTAL_SOURCE
                or concept in set(cesd_source.ITEM_CONCEPTS.values())
                or concept == cesd_source.TOTAL_CONCEPT)
    if instrument == "paid5":
        source = paid._source_prefix(row["observation_source_value"])
        concept = row["observation_concept_id"].strip()
        return (source in paid.ITEMS or source in {paid.TOTAL_SOURCE, paid.NO_RESPONSE_SOURCE}
                or concept in set(paid.ITEM_CONCEPTS.values())
                or concept in {paid.TOTAL_CONCEPT, paid.NO_RESPONSE_CONCEPT})
    raise ValueError(ERROR) from None


def _supports(mask: np.ndarray, folds: np.ndarray) -> dict[str, bool]:
    return {
        "overall_at_least_100": bool(np.count_nonzero(mask) >= MINIMUM_TOTAL),
        "every_outer_fold_at_least_20": bool(all(
            np.count_nonzero(mask & (folds == fold)) >= MINIMUM_FOLD for fold in FOLDS)),
    }


def _basic_row_coherent(instrument: str, row: Mapping[str, object]) -> bool:
    source_prefix = (cesd_source._source_prefix if instrument == "cesd10"
                     else paid._source_prefix)(row["observation_source_value"])
    concept = row["observation_concept_id"].strip()
    if instrument == "cesd10":
        concept_item = {value: key for key, value in cesd_source.ITEM_CONCEPTS.items()}
        source_item = source_prefix if source_prefix in cesd_source.ITEMS else None
        concept_name = concept_item.get(concept)
        is_total = source_prefix == cesd_source.TOTAL_SOURCE or concept == cesd_source.TOTAL_CONCEPT
        match = (source_item is not None and concept_name == source_item
                 and concept == cesd_source.ITEM_CONCEPTS[source_item]) or (
                     source_prefix == cesd_source.TOTAL_SOURCE
                     and concept == cesd_source.TOTAL_CONCEPT)
        day_ok = cesd_source._datetime_matches_day(row["observation_datetime"], row["observation_date"])
        unit_ok = cesd_source._unit_is_no_unit(row)
        return bool(match and day_ok and unit_ok and (not is_total or True))
    concept_item = {value: key for key, value in paid.ITEM_CONCEPTS.items()}
    source_item = source_prefix if source_prefix in paid.ITEMS else None
    concept_name = concept_item.get(concept)
    is_total = source_prefix == paid.TOTAL_SOURCE or concept == paid.TOTAL_CONCEPT
    no_response = source_prefix == paid.NO_RESPONSE_SOURCE or concept == paid.NO_RESPONSE_CONCEPT
    match = ((source_item is not None and concept_name == source_item
              and concept == paid.ITEM_CONCEPTS[source_item])
             or (source_prefix == paid.TOTAL_SOURCE and concept == paid.TOTAL_CONCEPT)
             or (source_prefix == paid.NO_RESPONSE_SOURCE and concept == paid.NO_RESPONSE_CONCEPT))
    day_ok = paid._datetime_matches_day(row["observation_datetime"], row["observation_date"])
    unit_ok = paid._no_unit(row)
    return bool(match and day_ok and unit_ok and (not is_total or True))


def _remove_totals(instrument: str, rows: list[dict[str, object]]) -> list[dict[str, object]]:
    if instrument == "cesd10":
        return [row for row in rows if not (
            cesd_source._source_prefix(row["observation_source_value"]) == cesd_source.TOTAL_SOURCE
            or row["observation_concept_id"].strip() == cesd_source.TOTAL_CONCEPT)]
    return [row for row in rows if not (
        paid._source_prefix(row["observation_source_value"]) == paid.TOTAL_SOURCE
        or row["observation_concept_id"].strip() == paid.TOTAL_CONCEPT)]


def _is_total(instrument: str, row: Mapping[str, object]) -> bool:
    if instrument == "cesd10":
        return (cesd_source._source_prefix(row["observation_source_value"]) == cesd_source.TOTAL_SOURCE
                or row["observation_concept_id"].strip() == cesd_source.TOTAL_CONCEPT)
    return (paid._source_prefix(row["observation_source_value"]) == paid.TOTAL_SOURCE
            or row["observation_concept_id"].strip() == paid.TOTAL_CONCEPT)


def project(instrument: str, rows: Iterable[Mapping[str, object]],
            canonical_visits: tuple[tuple[str, str, str], ...],
            population_ids: tuple[str, ...], folds: np.ndarray) -> dict[str, object]:
    """Compute threshold-only stages from one already projected source pass."""
    require(instrument in {"cesd10", "paid5"})
    require(type(canonical_visits) is tuple)
    require(type(population_ids) is tuple and bool(population_ids)
            and len(set(population_ids)) == len(population_ids))
    require(type(folds) is np.ndarray and folds.shape == (len(population_ids),)
            and folds.dtype.kind in "iu" and set(folds.tolist()) == set(FOLDS))
    require(set(item[0] for item in canonical_visits) <= set(population_ids))
    visit_persons = [item[0] for item in canonical_visits]
    require(len(set(visit_persons)) == len(visit_persons))
    pop_index = {person: i for i, person in enumerate(population_ids)}
    frozen_rows = tuple(rows)

    def validated_rows():
        for raw in frozen_rows:
            if instrument == "cesd10":
                yield dict(cesd_source._validate_row_shape(raw))
            else:
                yield dict(paid._row(raw))

    parser = cesd.parse if instrument == "cesd10" else paid.parse
    index = {(person, day, visit): i for i, (person, day, visit) in enumerate(canonical_visits)}
    person_indices = {person: i for i, person in enumerate(visit_persons)}
    n = len(population_ids)
    relevant = np.zeros(n, dtype=bool)
    exact = np.zeros(n, dtype=bool)
    coherent = np.zeros(n, dtype=bool)
    exact_seen = np.zeros(n, dtype=bool)
    exact_rows: list[list[dict[str, object]]] = [[] for _ in population_ids]
    visit_owner = {visit: person for person, _day, visit in canonical_visits}
    crossperson_conflicts: set[str] = set()

    for row in validated_rows():
        if not _relevant(instrument, row):
            continue
        person = row["person_id"]
        owner = visit_owner.get(row["visit_occurrence_id"])
        if owner is not None and owner != person:
            crossperson_conflicts.add(owner)
        visit_i = person_indices.get(person)
        i = pop_index.get(person)
        if i is None:
            continue
        relevant[i] = True
        key = (person, row["observation_date"], row["visit_occurrence_id"])
        exact_i = index.get(key)
        if exact_i is not None:
            exact[i] = True
            exact_rows[i].append(row)
            row_ok = _basic_row_coherent(instrument, row)
            coherent[i] = (coherent[i] and row_ok) if exact_seen[i] else row_ok
            exact_seen[i] = True
            continue

    def visit_local_rows():
        for row in validated_rows():
            if not _relevant(instrument, row):
                yield row
                continue
            visit_i = person_indices.get(row["person_id"])
            if visit_i is None:
                yield row
                continue
            owner = visit_owner.get(row["visit_occurrence_id"])
            ignore = (owner is None
                      and row["observation_date"] != canonical_visits[visit_i][1]
                      and row["visit_occurrence_id"] != canonical_visits[visit_i][2])
            if not ignore:
                yield row

    if canonical_visits:
        full_indexed = parser(validated_rows(), canonical_visits).observed
        local_indexed = parser(visit_local_rows(), canonical_visits).observed
    else:
        full_indexed = np.zeros(0, dtype=bool)
        local_indexed = np.zeros(0, dtype=bool)
    full = np.zeros(n, dtype=bool)
    visit_local = np.zeros(n, dtype=bool)
    for j, person in enumerate(visit_persons):
        full[pop_index[person]] = full_indexed[j]
        visit_local[pop_index[person]] = local_indexed[j]
    for person in crossperson_conflicts:
        visit_local[pop_index[person]] = False
    exact_only = [row for group in exact_rows for row in group]
    no_totals = _remove_totals(instrument, exact_only)
    if canonical_visits:
        items_indexed = parser(no_totals, canonical_visits).observed
        exact_indexed = parser(exact_only, canonical_visits).observed
    else:
        items_indexed = np.zeros(0, dtype=bool)
        exact_indexed = np.zeros(0, dtype=bool)
    itemset = np.zeros(n, dtype=bool)
    exact_total_check = np.zeros(n, dtype=bool)
    for j, person in enumerate(visit_persons):
        itemset[pop_index[person]] = items_indexed[j]
        exact_total_check[pop_index[person]] = exact_indexed[j]

    # A complete valid item set must exist at the exact visit even if the
    # optional stored total is absent or inconsistent. For inconsistent totals,
    # parsing the item-only projection recovers this stage without rescoring.
    total_ok = np.zeros(n, dtype=bool)
    for i in range(n):
        if not itemset[i]:
            continue
        total_rows = [row for row in exact_rows[i] if _is_total(instrument, row)]
        if not total_rows:
            total_ok[i] = True
        else:
            total_ok[i] = bool(exact_total_check[i])

    original_observed = full.copy()
    visit_local_observed = visit_local.copy()
    # Align indexed records with original full-population folds in the runner.
    stage_masks = {
        "canonical_unique_index_visit": np.asarray(
            [person in person_indices for person in population_ids], dtype=bool),
        "relevant_canonical_person_row": relevant,
        "exact_canonical_visit_row": exact,
        "coherent_identifier_time_unit_rows": coherent,
        "complete_valid_itemset": itemset,
        "stored_total_agreement": total_ok,
        "original_parser_observed": original_observed,
        "visit_local_parser_observed": visit_local_observed,
    }
    report = {name: _supports(mask, folds) for name, mask in stage_masks.items()}
    difference = original_observed != visit_local_observed
    difference_support = _supports(difference, folds)
    difference_support["overall_at_least_20"] = bool(np.count_nonzero(difference) >= 20)
    report["original_vs_visit_local_difference"] = difference_support
    return {
        "schema": SCHEMA,
        "instrument": instrument,
        "stages": report,
        "diagnostic_only": True,
        "no_outcomes_or_models": True,
        "exact_counts_emitted": False,
        "row_values_emitted": False,
        "identifiers_emitted": False,
        "scores_emitted": False,
        "small_cells_emitted": False,
        "repaired_cohort_created": False,
    }


def validate_report(value: object, instrument: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "instrument", "stages", "diagnostic_only", "no_outcomes_or_models",
        "exact_counts_emitted", "row_values_emitted", "identifiers_emitted", "scores_emitted",
        "small_cells_emitted", "repaired_cohort_created"})
    require(value["schema"] == SCHEMA and value["instrument"] == instrument)
    require(type(value["stages"]) is dict and set(value["stages"]) == {
        *STAGES, "original_vs_visit_local_difference"})
    for stage in value["stages"].values():
        expected = {"overall_at_least_100", "every_outer_fold_at_least_20"}
        if stage is value["stages"]["original_vs_visit_local_difference"]:
            expected.add("overall_at_least_20")
        require(type(stage) is dict and set(stage) == expected
                and all(type(v) is bool for v in stage.values()))
    require(value["diagnostic_only"] is True and value["no_outcomes_or_models"] is True
            and value["exact_counts_emitted"] is False and value["row_values_emitted"] is False
            and value["identifiers_emitted"] is False and value["scores_emitted"] is False
            and value["small_cells_emitted"] is False and value["repaired_cohort_created"] is False)
