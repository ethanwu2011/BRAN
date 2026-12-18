"""Index-visit and recorded-score support checks. No outcome association tests.

Passing the source-format checks does not show a complete clinical examination.
Only public concept and title pairs and the documented export-prefix syntax are
accepted. Unknown source labels never leave this module.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
import math
import re

import numpy as np

from bran_community_function_candidates_v1 import FIELDS as CANDIDATES

ERROR = "community_function_support_contract_failed"
FIELDS = {
    **CANDIDATES,
    "mesopic_final_right": ("2005200486", "OD: Value of final correct letter - Mesopic, right eye", "number"),
    "mesopic_misses_right": ("2005200487", "OD: Number of misses prior to stopping - Mesopic, right eye", "misses"),
    "mesopic_final_left": ("2005200488", "OS: Value of final correct letter - Mesopic, left eye", "number"),
    "mesopic_misses_left": ("2005200489", "OS: Number of misses prior to stopping - Mesopic, left eye", "misses"),
}
TARGETS = tuple(FIELDS)
SUPPORT_KEYS = ("all_at_least_100", "each_outer_fold_at_least_20")
PARAMETERS = {
    "source_label": "exact_public_title_or_documented_variable_prefix_then_exact_public_title",
    "visit_rule": "unique_linked_visit_on_canonical_index_date_and_same_measurement_date",
    "duplicates": "identical_collapse_conflicting_invalidate",
    "unit_rule": "blank_source_unit_and_blank_or_zero_concept",
    "operator_rule": "blank_or_zero_only",
    "minimum_total": 100,
    "minimum_each_outer_fold": 20,
    "complete_examination_validity_established": False,
    "bilateral_diagnostic_cutoff_selected": False,
    "models_fitted": 0,
    "associations_computed": False,
}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _reader(handle, required, delimiter=","):
    reader = csv.DictReader(handle, delimiter=delimiter)
    header = reader.fieldnames
    require(header is not None and len(header) <= 128 and len(header) == len(set(header)))
    require(set(required) <= set(header))
    return reader


def _day(value):
    require(type(value) is str and date.fromisoformat(value).isoformat() == value)
    return value


def index_visits(participants, visits, ids):
    """Private tuples. Do not log or serialize. A missing or ambiguous visit is omitted."""
    try:
        require(type(ids) is tuple and ids and len(set(ids)) == len(ids))
        require(all(type(pid) is str and pid for pid in ids))
        wanted = set(ids)
        days = {}
        for row in _reader(participants, ("person_id", "study_visit_date", "recommended_split"), "\t"):
            require(None not in row)
            if row["recommended_split"] not in {"train", "val"}:
                continue
            pid = row["person_id"]
            require(pid in wanted and pid not in days)
            days[pid] = _day(row["study_visit_date"])
        require(set(days) == wanted)
        matches = {pid: set() for pid in ids}
        seen = {}
        for row in _reader(visits, ("person_id", "visit_occurrence_id", "visit_start_date")):
            require(None not in row)
            pid, visit = row["person_id"], row["visit_occurrence_id"]
            require(type(pid) is str and pid and type(visit) is str and visit)
            signature = (pid, row["visit_start_date"])
            require(visit not in seen or seen[visit] == signature)
            seen[visit] = signature
            if pid in wanted and row["visit_start_date"] == days[pid]:
                matches[pid].add(visit)
        return tuple((pid, days[pid], next(iter(matches[pid]))) for pid in ids if len(matches[pid]) == 1)
    except Exception:
        raise ValueError(ERROR) from None


def label_form(value, expected):
    if value == expected:
        return 1
    if type(value) is str:
        parts = value.strip().split(",", 1)
        if (len(parts) == 2 and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}", parts[0].strip())
                and parts[1].strip() == expected):
            return 2
    return 0


@dataclass(frozen=True, repr=False)
class PrivateSupport:
    values: np.ndarray
    observed: np.ndarray
    exact_label: np.ndarray
    prefixed_label: np.ndarray
    concept_present: np.ndarray

    def __repr__(self):
        return "<PrivateCommunityFunctionSupport>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def parse(handle, indices, ids):
    try:
        require(type(ids) is tuple and ids and len(set(ids)) == len(ids))
        require(type(indices) is tuple)
        lookup = {pid: i for i, pid in enumerate(ids)}
        by_person = {}
        for item in indices:
            require(type(item) is tuple and len(item) == 3)
            pid, day, visit = item
            require(pid in lookup and pid not in by_person and bool(visit))
            by_person[pid] = (lookup[pid], _day(day), visit)
        columns = ("person_id", "measurement_concept_id", "measurement_source_value", "value_as_number",
                   "measurement_date", "measurement_datetime", "visit_occurrence_id", "unit_concept_id",
                   "unit_source_value", "operator_concept_id")
        reader = _reader(handle, columns)
        concepts = {spec[0]: (j, spec) for j, spec in enumerate(FIELDS.values())}
        shape = (len(ids), len(FIELDS))
        present = np.zeros(shape, bool)
        exact = np.zeros(shape, bool)
        prefixed = np.zeros(shape, bool)
        seen, invalid = {}, set()
        for number, row in enumerate(reader, 1):
            require(number <= 10_000_000 and None not in row)
            person, target = by_person.get(row["person_id"]), concepts.get(row["measurement_concept_id"])
            if person is None or target is None:
                continue
            require(all(type(row[k]) is str for k in columns))
            i, day, visit = person
            if row["measurement_date"] != day or row["visit_occurrence_id"] != visit:
                continue
            j, (_, title, kind) = target
            key = (i, j)
            present[key] = True
            form = label_form(row["measurement_source_value"], title)
            exact[key] |= form == 1
            prefixed[key] |= form == 2
            try:
                value = float(row["value_as_number"])
                stamp = row["measurement_datetime"]
                valid = (math.isfinite(value) and form != 0
                         and (not stamp or datetime.fromisoformat(stamp).date().isoformat() == day)
                         and row["unit_concept_id"].strip() in {"", "0"}
                         and row["unit_source_value"].strip() == ""
                         and row["operator_concept_id"].strip() in {"", "0"})
                if kind == "count":
                    valid &= value.is_integer() and 0 <= value <= 10
                if kind == "misses":
                    valid &= value.is_integer() and value >= 0
                signature = (value, stamp)
                if not valid or (key in seen and seen[key] != signature):
                    invalid.add(key)
                else:
                    seen[key] = signature
            except (TypeError, ValueError, OverflowError):
                invalid.add(key)
        values, observed = np.zeros(shape, float), np.zeros(shape, bool)
        for key in seen.keys() - invalid:
            values[key], observed[key] = seen[key][0], True
        arrays = (values, observed, exact, prefixed, present)
        for array in arrays:
            array.setflags(write=False)
        return PrivateSupport(*arrays)
    except Exception:
        raise ValueError(ERROR) from None


def summarize(data, folds, cohorts):
    require(type(data) is PrivateSupport and type(folds) is np.ndarray and folds.ndim == 1
            and folds.dtype.kind in "iu" and set(folds.tolist()) == set(range(5)))
    require(data.values.shape == data.observed.shape == (len(folds), len(FIELDS)))
    require(type(cohorts) is dict and cohorts and all(type(k) is str for k in cohorts))
    require(all(type(m) is np.ndarray and m.dtype == np.dtype(bool) and m.shape == folds.shape for m in cohorts.values()))

    def support(mask):
        return dict(zip(SUPPORT_KEYS, (bool(mask.sum() >= 100),
                    bool(all((mask & (folds == f)).sum() >= 20 for f in range(5))))))

    masks = {name: data.observed[:, j] for j, name in enumerate(TARGETS)}
    masks["mesopic_bilateral_with_companions"] = data.observed[:, [0, 1, 4, 5, 6, 7]].all(1)
    masks["felt_bilateral_recorded"] = data.observed[:, [2, 3]].all(1)
    result = {
        "schema": "bran-community-function-support-v1",
        "parameters": PARAMETERS,
        "format_support_at_least_100": {name: {
            "concept_present": bool(data.concept_present[:, j].sum() >= 100),
            "exact_title": bool(data.exact_label[:, j].sum() >= 100),
            "documented_prefix_exact_title": bool(data.prefixed_label[:, j].sum() >= 100),
            "recorded_score_qualified": bool(data.observed[:, j].sum() >= 100),
        } for j, name in enumerate(TARGETS)},
        "support": {name: {field: support(member & mask) for field, mask in masks.items()}
                    for name, member in cohorts.items()},
        "patient_level_output_emitted": False,
        "counts_or_score_values_emitted": False,
        "study_admitted": False,
    }
    validate(result, tuple(cohorts))
    return result


def validate(result, cohort_names):
    require(type(result) is dict and set(result) == {"schema", "parameters", "format_support_at_least_100",
        "support", "patient_level_output_emitted", "counts_or_score_values_emitted", "study_admitted"})
    require(result["schema"] == "bran-community-function-support-v1" and result["parameters"] == PARAMETERS)
    require(all(result[key] is False for key in ("patient_level_output_emitted", "counts_or_score_values_emitted", "study_admitted")))
    form = result["format_support_at_least_100"]
    require(type(form) is dict and set(form) == set(TARGETS))
    for flags in form.values():
        require(type(flags) is dict and set(flags) == {"concept_present", "exact_title", "documented_prefix_exact_title", "recorded_score_qualified"}
                and all(type(v) is bool for v in flags.values()))
    require(type(result["support"]) is dict and set(result["support"]) == set(cohort_names))
    for panel in result["support"].values():
        require(type(panel) is dict and set(panel) == {*TARGETS, "mesopic_bilateral_with_companions", "felt_bilateral_recorded"})
        for flags in panel.values():
            require(type(flags) is dict and set(flags) == set(SUPPORT_KEYS) and all(type(v) is bool for v in flags.values()))
            require(not flags["each_outer_fold_at_least_20"] or flags["all_at_least_100"])
