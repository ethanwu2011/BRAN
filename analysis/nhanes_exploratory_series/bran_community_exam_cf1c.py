"""Parse exam fields by public concept ID, with no file or model access.

Public concept IDs and the CF1B schema mapping together identify fields. Exported
text labels are not interpreted. A complete paired triplet gives an internally
consistent recorded contrast score. It does not show that the full examination
was completed.
"""
from dataclasses import dataclass
from datetime import datetime
import math

import numpy as np

import bran_community_function_support_v1 as prior

ALIASES = dict(zip(prior.TARGETS, (
    "mlcsodlog", "mlcsoslog", "mssrffl", "msslffl", "mlcsodfcl",
    "mlcsodmiss", "mlcsosfcl", "mlcsosmiss")))
ERROR = "community_exam_cf1c_contract_failed"
PARAMETERS = {
    "field_identity": "documented_concept_and_cf1b_authenticated_exact_identifier",
    "index_visit": prior.PARAMETERS["visit_rule"],
    "duplicate_rule": "identical_values_and_stamp_collapse_conflicts_invalidate",
    "units": "dimensionless_blank_or_zero_concept_and_blank_source_unit",
    "operator": "blank_or_zero",
    "contrast_formula": "log_cs_equals_final_correct_letter_minus_0_04_times_misses",
    "formula_absolute_tolerance": 1e-6,
    "contrast_zero": "excluded_pending_documented_zero_and_completion_semantics",
    "bilateral_score": "arithmetic_mean_of_two_positive_internally_consistent_scores",
    "foot_clinical_endpoint_admitted": False,
    "complete_examination_claim": False,
    "models_fitted": 0,
}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, repr=False)
class PrivateExam:
    values: np.ndarray
    observed: np.ndarray
    contrast_mask: np.ndarray
    contrast_mean: np.ndarray

    def __repr__(self):
        return "<PrivateCommunityExamCF1C>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def parse(handle, indices, ids):
    try:
        require(type(ids) is tuple and ids and len(set(ids)) == len(ids))
        lookup = {pid: i for i, pid in enumerate(ids)}
        by_person = {}
        for pid, day, visit in indices:
            require(pid in lookup and pid not in by_person and bool(visit))
            by_person[pid] = (lookup[pid], prior._day(day), visit)
        columns = ("person_id", "measurement_concept_id", "measurement_source_value", "value_as_number",
            "measurement_date", "measurement_datetime", "visit_occurrence_id", "unit_concept_id",
            "unit_source_value", "operator_concept_id")
        reader = prior._reader(handle, columns)
        concepts = {spec[0]: (j, name, spec[2]) for j, (name, spec) in enumerate(prior.FIELDS.items())}
        seen, invalid = {}, set()
        for count, row in enumerate(reader, 1):
            require(count <= 10_000_000 and None not in row)
            person, target = by_person.get(row["person_id"]), concepts.get(row["measurement_concept_id"])
            if person is None or target is None:
                continue
            require(all(type(row[k]) is str for k in columns))
            i, day, visit = person
            if row["measurement_date"] != day or row["visit_occurrence_id"] != visit:
                continue
            j, name, kind = target
            key = (i, j)
            try:
                value, stamp = float(row["value_as_number"]), row["measurement_datetime"]
                parts = row["measurement_source_value"].strip().split(",", 1)
                valid = (parts[0].strip() == ALIASES[name] and math.isfinite(value)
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
            except (ValueError, TypeError, OverflowError):
                invalid.add(key)
        values = np.zeros((len(ids), len(prior.FIELDS)), float)
        observed = np.zeros_like(values, bool)
        for key in seen.keys() - invalid:
            values[key], observed[key] = seen[key][0], True
        keep = observed[:, [0, 1, 4, 5, 6, 7]].all(1)
        for log, final, misses in ((0, 4, 5), (1, 6, 7)):
            keep &= (values[:, log] > 0) & (values[:, final] > 0)
            keep &= np.isclose(values[:, log], values[:, final] - .04 * values[:, misses], rtol=0,
                               atol=PARAMETERS["formula_absolute_tolerance"])
        mean = np.where(keep, (values[:, 0] + values[:, 1]) / 2, np.nan)
        for array in (values, observed, keep, mean):
            array.setflags(write=False)
        return PrivateExam(values, observed, keep, mean)
    except Exception:
        raise ValueError(ERROR) from None


def summarize(exam, folds, cohorts):
    require(type(exam) is PrivateExam and type(folds) is np.ndarray and folds.dtype.kind in "iu"
            and folds.ndim == 1 and set(folds.tolist()) == set(range(5)))
    require(exam.observed.shape == (len(folds), len(ALIASES)))
    masks = {name: exam.observed[:, j] for j, name in enumerate(ALIASES)}
    masks["bilateral_positive_contrast_formula_pass"] = exam.contrast_mask
    result = {"schema": "bran-community-exam-cf1c-support-v1", "parameters": PARAMETERS,
        "source_field_support_at_least100": {name: bool(mask.sum() >= 100) for name, mask in masks.items()},
        "cohort_contrast_support": {}, "patient_level_output_emitted": False,
        "counts_or_values_emitted": False, "performance_inspected": False, "study_admitted": False}
    for name, member in cohorts.items():
        require(type(name) is str and type(member) is np.ndarray and member.dtype == np.dtype(bool)
                and member.shape == folds.shape)
        mask = member & exam.contrast_mask
        result["cohort_contrast_support"][name] = {
            "total_at_least100": bool(mask.sum() >= 100),
            "each_fold_at_least20": bool(all((mask & (folds == fold)).sum() >= 20 for fold in range(5)))}
    validate(result, tuple(cohorts))
    return result


def validate(result, cohort_names):
    require(type(result) is dict and set(result) == {"schema", "parameters", "source_field_support_at_least100",
        "cohort_contrast_support", "patient_level_output_emitted", "counts_or_values_emitted", "performance_inspected", "study_admitted"})
    require(result["schema"] == "bran-community-exam-cf1c-support-v1" and result["parameters"] == PARAMETERS)
    require(all(result[k] is False for k in ("patient_level_output_emitted", "counts_or_values_emitted", "performance_inspected", "study_admitted")))
    require(set(result["source_field_support_at_least100"]) == {*ALIASES, "bilateral_positive_contrast_formula_pass"})
    require(all(type(v) is bool for v in result["source_field_support_at_least100"].values()))
    require(set(result["cohort_contrast_support"]) == set(cohort_names))
    for cell in result["cohort_contrast_support"].values():
        require(type(cell) is dict and set(cell) == {"total_at_least100", "each_fold_at_least20"}
                and all(type(v) is bool for v in cell.values()))
        require(not cell["each_fold_at_least20"] or cell["total_at_least100"])
