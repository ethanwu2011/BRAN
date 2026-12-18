"""Provisional support checks for the photopic MARS contrast target (PC1).

This module opens no source, checks no release and fits no model. The caller
supplies CF1C-style unique index visits and, if available, verified photopic
not-done records. A recorded score does not show that a complete examination
occurred.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import numpy as np

import bran_community_function_support_v1 as prior


ERROR = "bran_photopic_contrast_pc1_contract_failed"
FIELDS = {
    "right_log": ("2005200155", "OD: Log Contrast Sensitivity - Photopic, right eye", "plcsodlog"),
    "left_log": ("2005200156", "OS: Log Contrast Sensitivity - Photopic, left eye", "plcsoslog"),
    "right_final": ("2005200338", "OD: Value of final correct letter - Photopic, right eye", "plcsodfcl"),
    "right_misses": ("2005200339", "OD: Number of misses prior to stopping - Photopic, right eye", "plcsodmiss"),
    "left_final": ("2005200340", "OS: Value of final correct letter - Photopic, left eye", "plcsosfcl"),
    "left_misses": ("2005200341", "OS: Number of misses prior to stopping - Photopic, left eye", "plcsosmiss"),
}
CONCEPTS = {spec[0]: (i, name, spec[1], spec[2]) for i, (name, spec) in enumerate(FIELDS.items())}
ALIASES = tuple(spec[2] for spec in FIELDS.values())
TARGET_ERASURE = (*ALIASES, "plcscmpyn", "plcscmpdat")
COLUMNS = ("person_id", "measurement_concept_id", "measurement_source_value", "value_as_number",
           "measurement_date", "measurement_datetime", "visit_occurrence_id", "unit_concept_id",
           "unit_source_value", "operator_concept_id")
PARAMETERS = {
    "index_visit": prior.PARAMETERS["visit_rule"],
    "source_label": "exact_public_title_or_exact_documented_alias_then_public_title",
    "unit_gate": "blank_source_unit_and_blank_or_zero_concept_pending_release_confirmation",
    "operator_gate": "blank_or_zero",
    "duplicate_rule": "identical_value_and_stamp_collapse_conflict_invalidates_field",
    "not_done_field": "plcscmpyn",
    "not_done_completed_value": "0",
    "not_done_unavailable_value": "999",
    "final_letter_range": [0.04, 1.92],
    "final_letter_grid": 0.04,
    "misses_range": [0, 9],
    "formula": "log_equals_final_minus_0_04_times_misses",
    "formula_absolute_tolerance": 1e-6,
    "zero_score_rule": "excluded_pending_release_semantics",
    "complete_examination_claim": False,
}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, repr=False)
class PrivatePhotopic:
    values: np.ndarray
    observed: np.ndarray
    score_mask: np.ndarray
    status_ok: np.ndarray
    eligible_mask: np.ndarray
    bilateral_mean: np.ndarray

    def __repr__(self):
        return "<PrivatePhotopicContrastPC1>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _label_ok(label, title, alias):
    if label == title:
        return True
    parts = label.strip().split(",", 1)
    return len(parts) == 2 and parts[0].strip() == alias and parts[1].strip() == title


def _status(status_rows, lookup, by_person):
    result = np.zeros(len(lookup), bool)
    if status_rows is None:
        return result
    require(type(status_rows) is tuple)
    seen = {}
    invalid = set()
    for item in status_rows:
        require(type(item) is tuple and len(item) == 5 and all(type(v) is str for v in item))
        pid, day, visit, field, code = item
        require(field == "plcscmpyn")
        if pid not in by_person:
            continue
        i, index_day, index_visit = by_person[pid]
        if day != index_day or visit != index_visit:
            continue
        if code not in {"0", "999"} or (i in seen and seen[i] != code):
            invalid.add(i)
        seen[i] = code
    for i, code in seen.items():
        result[i] = i not in invalid and code == "0"
    return result


def parse(handle, indices, ids, *, status_rows=None):
    """Return private arrays without participant identifiers or source output."""
    try:
        require(type(ids) is tuple and ids and len(set(ids)) == len(ids))
        require(type(indices) is tuple and all(type(x) is str and x for x in ids))
        lookup = {pid: i for i, pid in enumerate(ids)}
        by_person = {}
        for item in indices:
            require(type(item) is tuple and len(item) == 3)
            pid, day, visit = item
            require(pid in lookup and pid not in by_person and type(visit) is str and bool(visit))
            by_person[pid] = (lookup[pid], prior._day(day), visit)
        status_ok = _status(status_rows, lookup, by_person)
        reader = prior._reader(handle, COLUMNS)
        shape = (len(ids), len(FIELDS))
        seen = {}
        invalid = set()
        for number, row in enumerate(reader, 1):
            require(number <= 10_000_000 and None not in row)
            person = by_person.get(row["person_id"])
            field = CONCEPTS.get(row["measurement_concept_id"])
            if person is None or field is None:
                continue
            require(all(type(row[k]) is str for k in COLUMNS))
            i, day, visit = person
            if row["measurement_date"] != day or row["visit_occurrence_id"] != visit:
                continue
            j, name, title, alias = field
            key = (i, j)
            try:
                value = float(row["value_as_number"])
                stamp = row["measurement_datetime"]
                valid = (math.isfinite(value) and _label_ok(row["measurement_source_value"], title, alias)
                         and (not stamp or datetime.fromisoformat(stamp).date().isoformat() == day)
                         and row["unit_concept_id"].strip() in {"", "0"}
                         and row["unit_source_value"].strip() == ""
                         and row["operator_concept_id"].strip() in {"", "0"})
                if name.endswith("_final"):
                    valid &= 0.04 <= value <= 1.92 and np.isclose(value / 0.04,
                        round(value / 0.04), rtol=0, atol=1e-6)
                elif name.endswith("_misses"):
                    valid &= value.is_integer() and 0 <= value <= 9
                signature = (value, stamp)
                if not valid or (key in seen and seen[key] != signature):
                    invalid.add(key)
                else:
                    seen[key] = signature
            except (ValueError, TypeError, OverflowError):
                invalid.add(key)
        values = np.zeros(shape, float)
        observed = np.zeros(shape, bool)
        for key in seen.keys() - invalid:
            values[key], observed[key] = seen[key][0], True
        score_mask = observed.all(axis=1)
        for log, final, misses in ((0, 2, 3), (1, 4, 5)):
            score_mask &= (values[:, log] > 0) & np.isclose(
                values[:, log], values[:, final] - 0.04 * values[:, misses],
                rtol=0, atol=PARAMETERS["formula_absolute_tolerance"])
        eligible = score_mask & status_ok
        mean = np.where(eligible, (values[:, 0] + values[:, 1]) / 2, np.nan)
        for array in (values, observed, score_mask, status_ok, eligible, mean):
            array.setflags(write=False)
        return PrivatePhotopic(values, observed, score_mask, status_ok, eligible, mean)
    except Exception:
        raise ValueError(ERROR) from None


def support_flags(data, folds):
    """Return only the fixed support decisions for the eligible paired target."""
    require(type(data) is PrivatePhotopic and type(folds) is np.ndarray
            and folds.shape == data.eligible_mask.shape and folds.dtype.kind in "iu"
            and set(folds.tolist()) == set(range(5)))
    mask = data.eligible_mask
    return {"overall_at_least_100": bool(mask.sum() >= 100),
            "each_fold_at_least_20": bool(all((mask & (folds == k)).sum() >= 20 for k in range(5))),
            "patient_level_output_emitted": False, "study_admitted": False}


def target_erasure_receipt(registry_names, mapper=None):
    """Probe the fixed raw mapper with public labels, never real rows."""
    import pandas as pd
    if mapper is None:
        from patient_atlas_raw_audit import map_measurement_features as mapper
    require(type(registry_names) is tuple and len(registry_names) == 59
            and len(set(registry_names)) == 59)
    require(set(TARGET_ERASURE).isdisjoint(registry_names))
    labels = [*TARGET_ERASURE]
    for _, title, alias in FIELDS.values():
        labels.extend((title, alias + ", " + title))
    require(mapper(pd.Series(labels, dtype="string"), set(registry_names[:48])).isna().all())
    return {"target_and_companion_aliases": list(TARGET_ERASURE),
            "actual_input_mapper_rejects_synthetic_target_labels": True,
            "frozen_encoder_target_absence_requires_authenticated_registry": True}
