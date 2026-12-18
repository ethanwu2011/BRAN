"""Fixed combined-target reconstruction, checked against the saved suppressed summaries.

This version keeps the original combined-only reconstruction recipe. It checks
each saved combined fraction vector under the original complementary-suppression
rule, without filling in fractions that were suppressed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


ERROR = "bran_r7_obesity_fixed_target_invalid"
K = 3
STATE_WIDTH = 192
MIN_GROUP = 20
MIN_ROWS = {"discovery": 80, "characterization": 40, "evaluation": 40}
FRACTION_KEYS = ("0", "1", "2")
SUPPRESSED = "not_verifiable_historically_suppressed"
MATCHED = "exact_available_fractions_match"
ERROR_STAGES = frozenset({
    "input_validation", "sealed_binding", "representation_fit",
    "characterization_transform", "evaluation_transform", "kmeans_fit",
    "prediction", "support_authentication", "characterization_profile_authentication",
    "characterization_fraction_authentication", "evaluation_fraction_authentication",
})


class FixedTargetError(ValueError):
    """Failure that carries only a stage code."""

    def __init__(self, stage: str):
        if stage not in ERROR_STAGES:
            stage = "input_validation"
        super().__init__(ERROR)
        self.stage = stage

    def __repr__(self) -> str:
        return "<FixedTargetError>"


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateFixedTarget:
    _labels: np.ndarray
    _eligible: np.ndarray
    _folds: np.ndarray
    target_label: int
    characterization_summary: dict[str, Any]
    characterization_fraction_status: str
    evaluation_fraction_status: str
    evaluation_group_fractions: dict[str, float | None]

    def __repr__(self) -> str:
        return "<PrivateR7FixedCombinedTargetV2>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _readonly(value: Any, dtype: Any = None) -> np.ndarray:
    result = np.array(value, dtype=dtype, copy=True)
    result.setflags(write=False)
    return result


def _mean_cell(values: np.ndarray) -> dict[str, Any]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if len(finite) < MIN_GROUP:
        return {"status": "suppressed_below_20"}
    return {"status": "reported", "mean": float(np.mean(finite))}


def _fractions(labels: np.ndarray, role: np.ndarray) -> dict[str, float | None]:
    counts = [int(np.sum(role & (labels == group))) for group in range(K)]
    denominator = int(np.sum(role))
    if denominator == 0 or any(count < MIN_GROUP for count in counts):
        return {str(group): None for group in range(K)}
    return {str(group): round(count / denominator, 3)
            for group, count in enumerate(counts)}


def _authenticate_fraction_vector(historical: Any,
                                  reconstructed: dict[str, float | None]) -> tuple[str, dict[str, float | None]]:
    require(type(historical) is dict and set(historical) == set(FRACTION_KEYS))
    values = [historical[key] for key in FRACTION_KEYS]
    if all(value is None for value in values):
        return SUPPRESSED, {key: None for key in FRACTION_KEYS}
    require(all(type(value) in (int, float) and np.isfinite(value)
                for value in values))
    normalized = {key: value for key, value in zip(FRACTION_KEYS, values)}
    require(all(reconstructed[key] is not None for key in FRACTION_KEYS)
            and normalized == reconstructed)
    return MATCHED, normalized


def _support(labels: np.ndarray, folds: np.ndarray) -> dict[str, Any]:
    masks = {"discovery": np.isin(folds, (0, 1, 2)),
             "characterization": folds == 3, "evaluation": folds == 4}
    counts = {role: int(mask.sum()) for role, mask in masks.items()}
    return {
        "cohort_rows": {role: (counts[role] if counts[role] >= 20 else None)
                        for role in masks},
        "cohort_row_support": {role: counts[role] >= MIN_ROWS[role]
                               for role in masks},
        "all_groups_at_least_20": {
            role: bool(all(int(np.sum(mask & (labels == group))) >= MIN_GROUP
                           for group in range(K)))
            for role, mask in masks.items()},
    }


def _characterization(labels: np.ndarray, folds: np.ndarray,
                      context: np.ndarray, characterization_y: np.ndarray) -> dict[str, Any]:
    role = folds == 3
    groups: dict[str, Any] = {}
    for group in range(K):
        mask = role & (labels == group)
        n = int(mask.sum())
        groups[str(group)] = {
            "age": _mean_cell(context[mask, 0]),
            "bmi": _mean_cell(context[mask, 1]),
            "hba1c": _mean_cell(context[mask, 2]),
            "raw_cgm": _mean_cell(characterization_y[mask]),
            "support": "supported" if n >= MIN_GROUP else "suppressed_below_20",
        }
    return {
        "support": {"all_groups_at_least_20": bool(all(
            int(np.sum(role & (labels == group))) >= MIN_GROUP
            for group in range(K)))},
        "group_fractions": _fractions(labels, role),
        "profiles": {"status": "supported", "groups": groups},
    }


def _sealed_target(structure: Any, membership: Any) -> tuple[int, Any, Any]:
    require(type(structure) is dict and structure.get("schema") ==
            "bran-r7-obesity-modality-structure-v1")
    require(structure.get("status") == "supported"
            and structure.get("heldout_outcomes_used") is False
            and structure.get("k") == K)
    combined = structure.get("routes", {}).get("combined")
    require(type(combined) is dict and combined.get("status") == "supported")
    target = structure.get("target_combined_label")
    require(type(target) is int and 0 <= target < K
            and combined.get("target_label") == target)
    old_characterization = structure.get("membership")
    require(type(old_characterization) is dict
            and old_characterization.get("role") == "characterization")
    require(type(membership) is dict
            and membership.get("schema") == "bran-r7-obesity-modality-membership-v2"
            and membership.get("status") == "supported"
            and membership.get("heldout_outcomes_used") is False)
    eval_membership = membership.get("membership")
    require(type(eval_membership) is dict and eval_membership.get("role") == "evaluation")
    return target, old_characterization, eval_membership


def reconstruct(combined_state: Any, folds: Any, eligible: Any,
                characterization_context: Any, characterization_y: Any,
                sealed_structure: Any, sealed_membership: Any, *,
                fit_representation: Callable[..., Any] | None = None,
                transform: Callable[..., Any] | None = None,
                fit_kmeans: Callable[..., Any] | None = None) -> PrivateFixedTarget:
    """Rebuild the original combined K=3 partition and check the saved summaries that are available."""
    stage = "input_validation"
    try:
        state = np.asarray(combined_state, dtype=np.float64)
        fold = np.asarray(folds)
        elig = np.asarray(eligible)
        context = np.asarray(characterization_context, dtype=np.float64)
        y = np.asarray(characterization_y, dtype=np.float64)
        require(state.ndim == 2 and state.shape[1] == STATE_WIDTH)
        n = len(state)
        require(fold.shape == (n,) and fold.dtype.kind in "iu"
                and np.isin(fold, (0, 1, 2, 3, 4)).all())
        require(elig.shape == (n,) and elig.dtype == np.dtype(bool)
                and elig.any() and np.isfinite(state[elig]).all())
        require(context.shape == (n, 3) and not np.isinf(context[elig]).any()
                and np.isfinite(context[elig]).all())
        require(y.shape == (n,) and not np.isinf(y).any()
                and np.isfinite(y[~((fold == 3) & elig)]).sum() == 0)
        require((context[elig, 1:] > 0).all())
        stage = "sealed_binding"
        target, old_characterization, old_evaluation = _sealed_target(
            sealed_structure, sealed_membership)

        selected = np.flatnonzero(elig)
        state_e = state[selected]
        fold_e = fold[selected].astype(np.int64, copy=False)
        context_e = context[selected]
        y_e = y[selected]
        discovery = np.isin(fold_e, (0, 1, 2))
        characterization = fold_e == 3
        evaluation = fold_e == 4
        require(discovery.any() and characterization.any() and evaluation.any())
        if fit_representation is None or transform is None or fit_kmeans is None:
            import bran_subgroup_methods_kernel_v1 as frozen
            import bran_umap_kmeans_kernel_v1 as umap_kernel
            fit_representation = fit_representation or frozen._fit_representation
            transform = transform or frozen._transform
            fit_kmeans = fit_kmeans or umap_kernel._fit_kmeans

        stage = "representation_fit"
        scaler, reducer, discovery_reduced = fit_representation(
            state_e[discovery], "umap8_diag_gmm")
        stage = "characterization_transform"
        char_reduced = transform(scaler, reducer, state_e[characterization])
        stage = "evaluation_transform"
        eval_reduced = transform(scaler, reducer, state_e[evaluation])
        stage = "kmeans_fit"
        kmeans = fit_kmeans(discovery_reduced, K)
        stage = "prediction"
        discovery_labels = np.asarray(kmeans.predict(discovery_reduced))
        char_labels = np.asarray(kmeans.predict(char_reduced))
        eval_labels = np.asarray(kmeans.predict(eval_reduced))
        for values, size in ((discovery_labels, int(discovery.sum())),
                             (char_labels, int(characterization.sum())),
                             (eval_labels, int(evaluation.sum()))):
            require(values.shape == (size,) and values.dtype.kind in "iu"
                    and np.isin(values, (0, 1, 2)).all())
        labels_e = np.full(len(selected), -1, dtype=np.int64)
        labels_e[discovery] = discovery_labels
        labels_e[characterization] = char_labels
        labels_e[evaluation] = eval_labels
        require(np.all(labels_e >= 0))

        stage = "characterization_profile_authentication"
        summary = _characterization(labels_e, fold_e, context_e, y_e)
        expected_profiles = sealed_structure["routes"]["combined"].get("profiles")
        require(summary["profiles"] == expected_profiles)
        stage = "support_authentication"
        reconstructed_support = _support(labels_e, fold_e)
        expected_support = sealed_structure["routes"]["combined"].get("support")
        require(reconstructed_support == expected_support
                and reconstructed_support["all_groups_at_least_20"]["characterization"] is True)

        stage = "characterization_fraction_authentication"
        char_status, char_vector = _authenticate_fraction_vector(
            old_characterization.get("group_fractions", {}).get("combined"),
            summary["group_fractions"])
        stage = "evaluation_fraction_authentication"
        eval_status, eval_vector = _authenticate_fraction_vector(
            old_evaluation.get("group_fractions", {}).get("combined"),
            _fractions(labels_e, evaluation))

        # Retain only the historical vector when suppressed. Never return
        # reconstructed numeric fractions for a historically null vector.
        summary = dict(summary)
        summary["group_fractions"] = dict(char_vector)
        full_labels = np.full(n, np.nan, dtype=np.float64)
        full_labels[selected] = labels_e
        return PrivateFixedTarget(
            _labels=_readonly(full_labels), _eligible=_readonly(elig),
            _folds=_readonly(fold, np.int64), target_label=target,
            characterization_summary=summary,
            characterization_fraction_status=char_status,
            evaluation_fraction_status=eval_status,
            evaluation_group_fractions=dict(eval_vector))
    except (KeyboardInterrupt, SystemExit):
        raise
    except FixedTargetError:
        raise
    except Exception:
        raise FixedTargetError(stage) from None
