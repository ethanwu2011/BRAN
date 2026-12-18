"""Metadata-only eligibility check for questionnaires keyed to recorded visits."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date, datetime

import numpy as np

import bran_cesd_source_cd1 as cesd
import bran_mental_health_source_diagnostic_d13 as d13
import bran_paid5_source_d11 as paid

ERROR = "bran_mental_health_visit_d19_contract_failed"
SCHEMA = "bran-mental-health-visit-d19-v1"
INSTRUMENTS = ("cesd10", "paid5")
METADATA_COLUMNS = (
    "person_id", "observation_concept_id", "observation_source_value",
    "observation_date", "observation_datetime", "visit_occurrence_id",
)
MIN_OVERALL = 100
MIN_FOLD = 20
FOLDS = (0, 1, 2, 3, 4)
ITEMS = {"cesd10": cesd.ITEMS, "paid5": paid.ITEMS}
ITEM_CONCEPTS = {"cesd10": cesd.ITEM_CONCEPTS, "paid5": paid.ITEM_CONCEPTS}
TOTALS = {
    "cesd10": (cesd.TOTAL_SOURCE, cesd.TOTAL_CONCEPT),
    "paid5": (paid.TOTAL_SOURCE, paid.TOTAL_CONCEPT),
}
NO_RESPONSES = {"paid5": (paid.NO_RESPONSE_SOURCE, paid.NO_RESPONSE_CONCEPT)}
STAGES = (
    "recorded_visit_row",
    "valid_internal_dates",
    "complete_item_identity",
    "unambiguous_single_form",
    "eligible",
)


def require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _index(canonical_visits, population_ids, folds):
    require(type(population_ids) is tuple and bool(population_ids)
            and len(set(population_ids)) == len(population_ids)
            and all(type(pid) is str and bool(pid) for pid in population_ids))
    require(type(folds) is np.ndarray and folds.shape == (len(population_ids),)
            and folds.dtype.kind in "iu" and set(folds.tolist()) == set(FOLDS))
    require(type(canonical_visits) is tuple)
    pop = set(population_ids)
    by_person = {}
    owner = {}
    for item in canonical_visits:
        require(type(item) is tuple and len(item) == 3)
        person, raw_day, visit = item
        require(type(person) is str and person in pop and person not in by_person)
        require(type(visit) is str and bool(visit) and visit not in owner)
        require(type(raw_day) is str and date.fromisoformat(raw_day).isoformat() == raw_day)
        by_person[person] = (raw_day, visit)
        owner[visit] = person
    return by_person, owner


def _row(raw: object) -> Mapping[str, object]:
    require(isinstance(raw, Mapping) and set(raw) == set(METADATA_COLUMNS))
    require(all(type(raw[key]) is str for key in METADATA_COLUMNS))
    return raw


def _relevant(instrument: str, row: Mapping[str, object]) -> bool:
    return d13._relevant(instrument, row)


def _identity(instrument: str, row: Mapping[str, object]):
    source_fn = cesd._source_prefix if instrument == "cesd10" else paid._source_prefix
    source = source_fn(row["observation_source_value"])
    concept = row["observation_concept_id"].strip()
    concepts = ITEM_CONCEPTS[instrument]
    source_item = source if source in ITEMS[instrument] else None
    concept_item = next((name for name, value in concepts.items() if value == concept), None)
    total_source, total_concept = TOTALS[instrument]
    if instrument in NO_RESPONSES:
        no_source, no_concept = NO_RESPONSES[instrument]
        if source == no_source or concept == no_concept:
            return ("no_response", None, source == no_source and concept == no_concept)
    if source_item is not None or concept_item is not None:
        if source_item == concept_item and source_item is not None:
            return ("item", source_item, True)
        return ("conflict", None, False)
    if source == total_source or concept == total_concept:
        return ("total", None, source == total_source and concept == total_concept)
    return ("conflict", None, False)


def _date_valid(row: Mapping[str, object]) -> bool:
    raw_day = row["observation_date"]
    if type(raw_day) is not str:
        return False
    try:
        if date.fromisoformat(raw_day).isoformat() != raw_day:
            return False
        stamp = row["observation_datetime"]
        if stamp == "":
            return True
        if type(stamp) is not str:
            return False
        parsed = datetime.fromisoformat(stamp)
        return parsed.date().isoformat() == raw_day
    except (TypeError, ValueError, OverflowError):
        return False


def _support(mask: np.ndarray, folds: np.ndarray) -> dict[str, bool]:
    return {
        "overall_at_least_100": bool(np.count_nonzero(mask) >= MIN_OVERALL),
        "every_original_fold_at_least_20": bool(all(
            np.count_nonzero(mask & (folds == fold)) >= MIN_FOLD for fold in FOLDS)),
    }


def _threshold(mask: np.ndarray) -> bool | None:
    n = len(mask)
    count = int(np.count_nonzero(mask))
    complement = n - count
    if 0 < complement < MIN_FOLD:
        return None
    return count >= MIN_FOLD


@dataclass(frozen=True, repr=False, slots=True)
class PrivateEligibility:
    """In-memory masks used only to require exact replay equality."""

    masks: tuple[tuple[str, tuple[np.ndarray, ...]], ...]

    def __repr__(self) -> str:
        return "<PrivateMentalHealthVisitEligibility>"

    def __reduce__(self, protocol: object = None):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol: object):
        raise TypeError(ERROR)


def classify(rows: Iterable[Mapping[str, object]], canonical_visits,
             population_ids, folds) -> tuple[dict, PrivateEligibility]:
    """Check recorded person and visit keys without reading answer columns."""
    by_person, visit_owner = _index(canonical_visits, population_ids, folds)
    require(isinstance(rows, Iterable) and not isinstance(rows, (str, bytes, bytearray)))
    position = {person: i for i, person in enumerate(population_ids)}
    n = len(population_ids)
    records = {name: {person: {"dates": set(), "items": {item: 0 for item in ITEMS[name]},
                               "invalid": False, "valid_dates": True, "rows": 0}
                      for person in by_person} for name in INSTRUMENTS}
    crossperson = {name: set() for name in INSTRUMENTS}

    for raw in rows:
        row = _row(raw)
        for name in INSTRUMENTS:
            if not _relevant(name, row):
                continue
            person = row["person_id"]
            visit = row["visit_occurrence_id"]
            owner = visit_owner.get(visit)
            if owner is not None and owner != person:
                crossperson[name].add(owner)
                if person in records[name]:
                    records[name][person]["invalid"] = True
            if person not in records[name] or visit != by_person[person][1]:
                continue
            state = records[name][person]
            state["rows"] += 1
            day = row["observation_date"]
            if not _date_valid(row):
                state["valid_dates"] = False
                state["invalid"] = True
            else:
                state["dates"].add(day)
            kind, item, exact = _identity(name, row)
            if not exact or kind in {"conflict", "no_response"}:
                state["invalid"] = True
            elif kind == "item":
                state["items"][item] += 1
                if state["items"][item] > 1:
                    state["invalid"] = True
            elif kind == "total":
                state["total_count"] = state.get("total_count", 0) + 1
                if state["total_count"] > 1:
                    state["invalid"] = True

    per_instrument = {}
    private_masks = []
    for name in INSTRUMENTS:
        stage_masks = {stage: np.zeros(n, dtype=bool) for stage in STAGES}
        invalid_mask = np.zeros(n, dtype=bool)
        for person, state in records[name].items():
            idx = position[person]
            has_rows = state["rows"] > 0
            dates_single = len(state["dates"]) == 1 and state["valid_dates"]
            items_complete = all(state["items"].get(item) == 1 for item in ITEMS[name])
            no_duplicate_date = len(state["dates"]) <= 1
            unambiguous = (has_rows and dates_single and items_complete and no_duplicate_date
                           and not state["invalid"] and person not in crossperson[name])
            stage_masks["recorded_visit_row"][idx] = has_rows
            stage_masks["valid_internal_dates"][idx] = has_rows and state["valid_dates"]
            stage_masks["complete_item_identity"][idx] = has_rows and items_complete
            stage_masks["unambiguous_single_form"][idx] = unambiguous
            stage_masks["eligible"][idx] = unambiguous
            invalid_mask[idx] = person in crossperson[name] or (has_rows and not unambiguous)
        per_instrument[name] = {
            "stage_support": {stage: _support(mask, folds)
                              for stage, mask in stage_masks.items()},
            "ambiguous_or_invalid_at_least_20": _threshold(invalid_mask),
        }
        private_masks.append((name, tuple(stage_masks[stage] for stage in STAGES)))

    for _name, masks in private_masks:
        for mask in masks:
            mask.setflags(write=False)
    private = PrivateEligibility(tuple(private_masks))
    report = {
        "schema": SCHEMA,
        "instruments": per_instrument,
        "canonical_population_and_folds_unchanged": True,
        "recorded_person_and_visit_keys_only": True,
        "observation_dates_unchanged": True,
        "same_day_inference": False,
        "target_values_read": False,
        "clinical_score_admitted": False,
        "exact_date_gate_changed": False,
        "exact_counts_emitted": False,
        "small_cells_emitted": False,
        "identifiers_or_dates_emitted": False,
        "patient_level_output_emitted": False,
        "models_fitted": 0,
    }
    validate_report(report)
    return report, private


def private_equal(left: PrivateEligibility, right: PrivateEligibility) -> bool:
    require(type(left) is PrivateEligibility and type(right) is PrivateEligibility)
    if tuple(name for name, _ in left.masks) != tuple(name for name, _ in right.masks):
        return False
    for (left_name, left_masks), (right_name, right_masks) in zip(left.masks, right.masks):
        if left_name != right_name or len(left_masks) != len(right_masks):
            return False
        if any(not np.array_equal(a, b) for a, b in zip(left_masks, right_masks)):
            return False
    return True


def validate_report(value: object) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "instruments", "canonical_population_and_folds_unchanged",
        "recorded_person_and_visit_keys_only", "observation_dates_unchanged",
        "same_day_inference", "target_values_read", "clinical_score_admitted",
        "exact_date_gate_changed", "exact_counts_emitted", "small_cells_emitted",
        "identifiers_or_dates_emitted", "patient_level_output_emitted", "models_fitted",
    } and value["schema"] == SCHEMA
        and type(value["instruments"]) is dict
        and set(value["instruments"]) == set(INSTRUMENTS))
    for name in INSTRUMENTS:
        part = value["instruments"][name]
        require(type(part) is dict and set(part) == {
            "stage_support", "ambiguous_or_invalid_at_least_20"}
            and type(part["stage_support"]) is dict
            and set(part["stage_support"]) == set(STAGES))
        for support in part["stage_support"].values():
            require(type(support) is dict and set(support) == {
                "overall_at_least_100", "every_original_fold_at_least_20"}
                and all(type(flag) is bool for flag in support.values()))
        require(part["ambiguous_or_invalid_at_least_20"] is None
                or type(part["ambiguous_or_invalid_at_least_20"]) is bool)
    fixed = {
        "canonical_population_and_folds_unchanged": True,
        "recorded_person_and_visit_keys_only": True,
        "observation_dates_unchanged": True,
        "same_day_inference": False,
        "target_values_read": False,
        "clinical_score_admitted": False,
        "exact_date_gate_changed": False,
        "exact_counts_emitted": False,
        "small_cells_emitted": False,
        "identifiers_or_dates_emitted": False,
        "patient_level_output_emitted": False,
        "models_fitted": 0,
    }
    require(all(value[key] is expected for key, expected in fixed.items()))


__all__ = ["ERROR", "SCHEMA", "INSTRUMENTS", "METADATA_COLUMNS", "MIN_OVERALL",
           "MIN_FOLD", "STAGES", "PrivateEligibility", "classify", "private_equal",
           "validate_report"]
