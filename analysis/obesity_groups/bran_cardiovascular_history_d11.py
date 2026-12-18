"""Source projection for recorded MI and stroke history in AI-READI (D11).

The caller must supply observations from the verified index-visit binary
materializer and the original R7-aligned input frame. This module does no
source I/O, model inference, fitting, patient serialization or effect scoring.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


ERROR = "bran_cardiovascular_history_d11_contract_failed"
HISTORIES = ("mhoccur_mi", "mhoccur_strk")
NAMES = {"mhoccur_mi": "myocardial_inf", "mhoccur_strk": "stroke"}
CONTEXT = ("age", "diabetes", "hba1c", "vit_sysbp_vsorres",
           "hdl_cholesterol", "ldl_cholesterol")
MEASURED_INTERACTION = {"mhoccur_mi": "ldl_cholesterol",
                        "mhoccur_strk": "vit_sysbp_vsorres"}
RAW_WIDTH = 43
MIN_TOTAL = 100
MIN_CLASS_POOLED = 40
MIN_TRAIN_COMPLEMENT = 20
FOLDS = tuple(range(5))
FAMILY = (
    "MI_history_retinal_score_given_conventional_context",
    "stroke_history_retinal_score_given_conventional_context",
    "MI_history_LDL_by_retinal_score_observed_LDL_only",
    "stroke_history_SBP_by_retinal_score_observed_SBP_only",
)


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def readonly(value, dtype=None):
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True, repr=False)
class PrivateHistoryProjection:
    folds: np.ndarray
    source_eligible: np.ndarray
    labels: np.ndarray
    label_observed: np.ndarray
    context: np.ndarray
    context_observed: np.ndarray
    raw_clinical: np.ndarray
    raw_observed: np.ndarray

    def __repr__(self):
        return "<PrivateCardiovascularHistoryProjection>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateRetinalHistoryScores:
    projection: PrivateHistoryProjection
    scores: np.ndarray
    exact_route_available: np.ndarray
    checkpoint_sha256: tuple[str, ...]

    def __repr__(self):
        return "<PrivateHeldOutRetinalHistoryScores>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def qualify(
    participant_ids,
    split_labels,
    folds,
    index_observations,
    ages,
    feature_names,
    clinical_values,
    clinical_observed,
    raw_eligible_indices,
    retinal_observed,
):
    """Align two history responses to one fixed source and fold frame.

    index_observations is the exact mapping keyed by person and source code from
    the pinned index-linked 0/1 materializer. The caller verifies its source
    files, source hashes, recommended splits and R7 frame before this call.
    """
    require(type(participant_ids) is tuple and len(participant_ids) > 0
            and len(participant_ids) == len(set(participant_ids))
            and all(type(value) is str and value for value in participant_ids))
    n = len(participant_ids)
    require(type(split_labels) is tuple and len(split_labels) == n
            and all(value in {"train", "val", "validation"} for value in split_labels))
    roles = np.asarray(folds)
    require(roles.shape == (n,) and roles.dtype.kind in "iu"
            and set(roles.tolist()) == set(FOLDS))
    require(isinstance(index_observations, Mapping))
    for key, value in index_observations.items():
        require(type(key) is tuple and len(key) == 2
                and type(key[0]) is str and type(key[1]) is str)
        if key[1] in HISTORIES:
            require(type(value) is int and value in (0, 1))
    age = np.asarray(ages)
    require(age.shape == (n,) and age.dtype.kind in "fiu"
            and np.isfinite(age).all() and np.all(age >= 0))
    require(type(feature_names) is tuple and len(feature_names) == 59
            and len(set(feature_names)) == 59
            and all(type(name) is str and name for name in feature_names))
    for name in CONTEXT[1:]:
        require(name in feature_names)
    require(all(name in feature_names for name in NAMES.values()))
    require(all(feature_names.index(name) >= 48 for name in (*NAMES.values(), "diabetes")))
    require(all(feature_names.index(name) < 48 for name in CONTEXT[2:]))
    values = np.asarray(clinical_values)
    observed = np.asarray(clinical_observed)
    require(values.shape == (n, 59) and values.dtype.kind in "fiu"
            and observed.shape == (n, 59) and observed.dtype == np.dtype(bool)
            and np.isfinite(values[observed]).all())
    require(type(raw_eligible_indices) is tuple and len(raw_eligible_indices) == RAW_WIDTH
            and len(set(raw_eligible_indices)) == RAW_WIDTH
            and all(type(index) is int and 0 <= index < 48 for index in raw_eligible_indices))
    risk_indices = tuple(feature_names.index(name) for name in CONTEXT[2:])
    require(set(risk_indices) <= set(raw_eligible_indices))
    diabetes_index = feature_names.index("diabetes")
    require(np.isin(values[observed[:, diabetes_index], diabetes_index], (0, 1)).all())
    eye = np.asarray(retinal_observed)
    require(eye.shape == (n,) and eye.dtype == np.dtype(bool))

    labels = np.full((n, 2), -1, dtype=np.int8)
    label_mask = np.zeros((n, 2), dtype=bool)
    for row, person in enumerate(participant_ids):
        for column, source in enumerate(HISTORIES):
            answer = index_observations.get((person, source))
            if answer is None:
                continue
            require(type(answer) is int and answer in (0, 1))
            labels[row, column] = answer
            label_mask[row, column] = True

    context_indices = (diabetes_index, *risk_indices)
    context_observed = np.column_stack((np.ones(n, dtype=bool), observed[:, context_indices]))
    context = np.column_stack((age, np.where(observed[:, context_indices],
                                             values[:, context_indices], np.nan)))
    raw_mask = observed[:, raw_eligible_indices]
    raw = np.where(raw_mask, values[:, raw_eligible_indices], np.nan)
    source_eligible = (eye & observed[:, diabetes_index] & raw_mask.any(axis=1))
    require(np.isin(values[source_eligible, diabetes_index], (0, 1)).all())
    require(np.isfinite(context[context_observed]).all())
    return PrivateHistoryProjection(
        readonly(roles, np.uint8), readonly(source_eligible, bool),
        readonly(labels), readonly(label_mask), readonly(context),
        readonly(context_observed), readonly(raw), readonly(raw_mask))


def bind_heldout_retinal_native_scores(
    projection,
    *,
    route_name,
    endpoint_names,
    native_probabilities_by_fold,
    retinal_available_by_fold,
    checkpoint_sha256,
):
    """Select only assigned-fold retinal native head outputs in private memory.

    The caller must verify each frozen checkpoint and its native 26-head
    inference and replay. The native head had supervised exposure to these
    history labels during development. This adapter prevents cross-fold state
    pooling but cannot convert that exposure into independent validation.
    """
    require(type(projection) is PrivateHistoryProjection and route_name == "retinal")
    require(type(endpoint_names) is tuple and len(endpoint_names) == 26
            and len(set(endpoint_names)) == 26
            and all(name in endpoint_names for name in NAMES.values()))
    require(type(checkpoint_sha256) is tuple and len(checkpoint_sha256) == 5
            and all(type(value) is str and len(value) == 64
                    and all(char in "0123456789abcdef" for char in value)
                    for value in checkpoint_sha256))
    require(isinstance(native_probabilities_by_fold, Mapping)
            and isinstance(retinal_available_by_fold, Mapping)
            and set(native_probabilities_by_fold) == set(FOLDS)
            and set(retinal_available_by_fold) == set(FOLDS))
    n = len(projection.folds)
    scores = np.full((n, 2), np.nan, dtype=np.float64)
    available = np.zeros(n, dtype=bool)
    columns = tuple(endpoint_names.index(NAMES[source]) for source in HISTORIES)
    for fold in FOLDS:
        probabilities = np.asarray(native_probabilities_by_fold[fold])
        visible = np.asarray(retinal_available_by_fold[fold])
        require(probabilities.shape == (n, 26) and probabilities.dtype.kind in "fiu"
                and visible.shape == (n,) and visible.dtype == np.dtype(bool)
                and np.isfinite(probabilities[visible]).all()
                and np.all((probabilities[visible] >= 0) & (probabilities[visible] <= 1)))
        assigned = projection.folds == fold
        eligible = assigned & visible & projection.source_eligible
        scores[eligible] = probabilities[eligible][:, columns]
        available[eligible] = True
    require(np.isfinite(scores[available]).all()
            and np.isnan(scores[~available]).all()
            and not np.any(available & ~projection.source_eligible))
    return PrivateRetinalHistoryScores(projection, readonly(scores),
                                       readonly(available, bool), checkpoint_sha256)


def _flags(projection, eligible, column):
    observed = eligible & projection.label_observed[:, column]
    positive = observed & (projection.labels[:, column] == 1)
    negative = observed & (projection.labels[:, column] == 0)
    result = {
        "overall_at_least_100": bool(np.count_nonzero(observed) >= MIN_TOTAL),
        "pooled_positive_at_least_40": bool(np.count_nonzero(positive) >= MIN_CLASS_POOLED),
        "pooled_negative_at_least_40": bool(np.count_nonzero(negative) >= MIN_CLASS_POOLED),
        "each_training_complement_positive_at_least_20": bool(all(
            np.count_nonzero(positive & (projection.folds != fold)) >= MIN_TRAIN_COMPLEMENT
            for fold in FOLDS)),
        "each_training_complement_negative_at_least_20": bool(all(
            np.count_nonzero(negative & (projection.folds != fold)) >= MIN_TRAIN_COMPLEMENT
            for fold in FOLDS)),
    }
    result["source_feasible"] = all(result[key] for key in (
        "overall_at_least_100", "pooled_positive_at_least_40",
        "pooled_negative_at_least_40"))
    result["crossfit_comparator_feasible"] = (result["source_feasible"]
        and result["each_training_complement_positive_at_least_20"]
        and result["each_training_complement_negative_at_least_20"])
    return result


def summarize_support(projection, route_available=None):
    """Return only fixed Boolean support flags, never rows, categories or small counts."""
    require(type(projection) is PrivateHistoryProjection)
    n = len(projection.folds)
    stage = "source_upper_bound" if route_available is None else "exact_retinal_route"
    eligible = projection.source_eligible
    if route_available is not None:
        route = np.asarray(route_available)
        require(route.shape == (n,) and route.dtype == np.dtype(bool)
                and not np.any(route & ~projection.source_eligible))
        eligible = route
    result = {}
    for column, source in enumerate(HISTORIES):
        measured_index = CONTEXT.index(MEASURED_INTERACTION[source])
        result[source] = {
            "main": _flags(projection, eligible, column),
            "measured_interaction_subset": _flags(
                projection, eligible & projection.context_observed[:, measured_index], column),
        }
    return {"schema": "bran-cardiovascular-history-d11-support-v1",
            "stage": stage, "results": result,
            "counts_or_patient_values_emitted": False}


def validate_support(report):
    require(type(report) is dict and set(report) == {
        "schema", "stage", "results", "counts_or_patient_values_emitted"})
    require(report["schema"] == "bran-cardiovascular-history-d11-support-v1"
            and report["stage"] in {"source_upper_bound", "exact_retinal_route"}
            and report["counts_or_patient_values_emitted"] is False
            and type(report["results"]) is dict
            and set(report["results"]) == set(HISTORIES))
    keys = {"overall_at_least_100", "pooled_positive_at_least_40",
            "pooled_negative_at_least_40",
            "each_training_complement_positive_at_least_20",
            "each_training_complement_negative_at_least_20",
            "source_feasible", "crossfit_comparator_feasible"}
    for source in HISTORIES:
        panels = report["results"][source]
        require(type(panels) is dict and set(panels) == {"main", "measured_interaction_subset"})
        for flags in panels.values():
            require(type(flags) is dict and set(flags) == keys
                    and all(type(value) is bool for value in flags.values())
                    and flags["source_feasible"] is all(flags[key] for key in (
                        "overall_at_least_100", "pooled_positive_at_least_40",
                        "pooled_negative_at_least_40"))
                    and flags["crossfit_comparator_feasible"] is (
                        flags["source_feasible"]
                        and flags["each_training_complement_positive_at_least_20"]
                        and flags["each_training_complement_negative_at_least_20"]))


__all__ = ("PrivateHistoryProjection", "PrivateRetinalHistoryScores", "qualify",
           "bind_heldout_retinal_native_scores", "summarize_support",
           "validate_support", "HISTORIES", "CONTEXT", "FAMILY")
