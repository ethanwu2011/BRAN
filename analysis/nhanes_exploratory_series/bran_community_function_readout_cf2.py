"""Aggregate evaluation of frozen-model features against continuous outcomes.

The caller supplies private feature arrays that already passed the support
checks. This module does not read files, fit representation models or search
hyperparameters, and it returns no predictions or resampling draws.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

try:
    from sklearn.linear_model import Ridge as _SklearnRidge
except ImportError:
    _SklearnRidge = None


ARM_NAMES = (
    "context",
    "context_state",
    "raw_context",
    "context_retina",
    "context_clinical_state",
    "raw_multimodal",
)
CONTRAST_NAMES = (
    "context_minus_context_state",
    "raw_context_minus_context_state",
    "context_clinical_state_minus_context_state",
    "raw_multimodal_minus_context_state",
)
FOLD_IDS = (0, 1, 2, 3, 4)
RIDGE_ALPHA = 1.0
# Fixed before any real-data readout. With 108 prespecified contrasts, the
# smallest two-sided P value from 1,000 draws cannot pass Holm at 0.05.
# Ten thousand draws give enough resolution for the full family.
BOOTSTRAP_DRAWS = 10000
MIN_VALID_BOOTSTRAP = 9000
MIN_TOTAL_N = 100
MIN_TEST_N = 20
MIN_TRAIN_N = 80
SCHEMA = "bran_community_function_readout_cf2"


class ContractError(ValueError):
    """Raised when an input or the output schema is invalid."""


def _fail(code: str) -> None:
    raise ContractError(code)


def _numeric_vector(value: Any, code: str, n: int | None = None) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.ndim != 1:
        _fail(code)
    if value.dtype.kind not in "biuf":
        _fail(code)
    out = value.astype(float, copy=False)
    if n is not None and out.shape[0] != n:
        _fail(code)
    if np.isinf(out).any():
        _fail(code)
    return out


def _feature_matrix(value: Any, code: str, n: int) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.ndim != 2:
        _fail(code)
    if value.dtype.kind not in "biuf":
        _fail(code)
    if value.shape[0] != n or value.shape[1] < 1:
        _fail(code)
    out = value.astype(float, copy=False)
    if np.isinf(out).any():
        _fail(code)
    return out


def _require_boolean(value: Any, code: str) -> None:
    if type(value) is not bool or value is not True:
        _fail(code)


def _finite_scalar(value: Any) -> bool:
    return isinstance(value, (float, int)) and not isinstance(value, bool) and np.isfinite(value)


def _safe_r2(y: np.ndarray, prediction: np.ndarray) -> float:
    residual = y - prediction
    numerator = float(np.sum(residual * residual))
    centered = y - float(np.mean(y))
    denominator = float(np.sum(centered * centered))
    if denominator <= 0.0:
        return 1.0 if numerator <= 0.0 else 0.0
    return float(1.0 - numerator / denominator)


def _metrics(y: np.ndarray, prediction: np.ndarray) -> tuple[float, float, float]:
    error = y - prediction
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error * error)))
    r2 = _safe_r2(y, prediction)
    return mae, rmse, r2


def _ridge_predict(
    training: np.ndarray,
    target: np.ndarray,
    testing: np.ndarray,
) -> np.ndarray:
    """Fit the one fixed sklearn Ridge model."""
    if _SklearnRidge is None:
        _fail("ridge_dependency_unavailable")
    model = _SklearnRidge(alpha=RIDGE_ALPHA, fit_intercept=True)
    model.fit(training, target)
    return np.asarray(model.predict(testing), dtype=float)


def _transform_with_stats(
    matrix: np.ndarray,
    medians: np.ndarray,
    centers: np.ndarray,
    scales: np.ndarray,
) -> np.ndarray:
    present = np.isfinite(matrix)
    filled = np.where(present, matrix, medians[None, :])
    standardized = (filled - centers[None, :]) / scales[None, :]
    missingness = (~present).astype(float)
    return np.concatenate((standardized, missingness), axis=1)


def _median_standardize_with_missing(
    training: np.ndarray,
    testing: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit preprocessing on training rows and apply it to both partitions."""
    if training.ndim != 2 or testing.ndim != 2 or training.shape[1] != testing.shape[1]:
        _fail("feature_partition_shape")
    width = training.shape[1]
    medians = np.zeros(width, dtype=float)
    filled_training = np.empty_like(training, dtype=float)
    for column in range(width):
        present = np.isfinite(training[:, column])
        values = training[present, column]
        medians[column] = float(np.median(values)) if values.size else 0.0
        filled_training[:, column] = np.where(
            present,
            training[:, column],
            medians[column],
        )
    centers = np.mean(filled_training, axis=0)
    scales = np.std(filled_training, axis=0)
    scales = np.where(np.isfinite(scales) & (scales > 0.0), scales, 1.0)
    return (
        _transform_with_stats(training, medians, centers, scales),
        _transform_with_stats(testing, medians, centers, scales),
    )


def _unsupported(reason: str) -> dict[str, Any]:
    return {
        "status": "unsupported",
        "reason": reason,
        "contrasts": {
            name: {"p_value": 1.0, "holm_p_value": 1.0}
            for name in CONTRAST_NAMES
        },
    }


def _bootstrap(
    y: np.ndarray,
    predictions: Mapping[str, np.ndarray],
    outer_folds: np.ndarray,
    eligible: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    fold_indices = [
        np.flatnonzero(eligible & (outer_folds == fold))
        for fold in FOLD_IDS
    ]
    metric_draws = np.full((BOOTSTRAP_DRAWS, len(ARM_NAMES), 3), np.nan, dtype=float)
    contrast_draws = np.full(
        (BOOTSTRAP_DRAWS, len(CONTRAST_NAMES)),
        np.nan,
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    valid = 0
    for draw in range(BOOTSTRAP_DRAWS):
        sampled_parts = [
            rng.choice(indices, size=indices.size, replace=True)
            for indices in fold_indices
        ]
        sampled = np.concatenate(sampled_parts)
        draw_y = y[sampled]
        centered_y = draw_y - float(np.mean(draw_y))
        if float(np.sum(centered_y * centered_y)) <= 0.0:
            continue
        draw_metrics: list[tuple[float, float, float]] = []
        for arm in ARM_NAMES:
            draw_metrics.append(_metrics(draw_y, predictions[arm][sampled]))
        if not all(np.isfinite(metric) for metrics in draw_metrics for metric in metrics):
            continue
        metric_draws[valid, :, :] = np.asarray(draw_metrics, dtype=float)
        arm_mae = {arm: draw_metrics[index][0] for index, arm in enumerate(ARM_NAMES)}
        contrast_draws[valid, 0] = arm_mae["context"] - arm_mae["context_state"]
        contrast_draws[valid, 1] = arm_mae["raw_context"] - arm_mae["context_state"]
        contrast_draws[valid, 2] = (
            arm_mae["context_clinical_state"] - arm_mae["context_state"]
        )
        contrast_draws[valid, 3] = arm_mae["raw_multimodal"] - arm_mae["context_state"]
        valid += 1
    return metric_draws[:valid], contrast_draws[:valid], valid


def _sign_p_value(values: np.ndarray) -> float:
    """Return a finite sample two-sided sign-tail bootstrap P value."""
    if values.size == 0:
        return 1.0
    nonpositive = int(np.count_nonzero(values <= 0.0))
    nonnegative = int(np.count_nonzero(values >= 0.0))
    one_sided = (1.0 + min(nonpositive, nonnegative)) / (values.size + 1.0)
    return float(min(1.0, 2.0 * one_sided))


def _pair_result(
    features: Mapping[int, Mapping[str, np.ndarray]],
    target: np.ndarray,
    cohort: np.ndarray,
    shared_availability: np.ndarray,
    outer_folds: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    eligible = cohort & shared_availability & np.isfinite(target)
    total_n = int(np.count_nonzero(eligible))
    if total_n < MIN_TOTAL_N:
        return _unsupported("minimum_support")

    for fold in FOLD_IDS:
        test_n = int(np.count_nonzero(eligible & (outer_folds == fold)))
        train_n = int(np.count_nonzero(eligible & (outer_folds != fold)))
        if test_n < MIN_TEST_N or train_n < MIN_TRAIN_N:
            return _unsupported("fold_support")
        train_target = target[eligible & (outer_folds != fold)]
        if np.unique(train_target).size < 2:
            return _unsupported("training_target_constant")

    predictions = {
        arm: np.full(target.shape[0], np.nan, dtype=float)
        for arm in ARM_NAMES
    }
    for fold in FOLD_IDS:
        test_mask = eligible & (outer_folds == fold)
        train_mask = eligible & (outer_folds != fold)
        train_rows = np.flatnonzero(train_mask)
        test_rows = np.flatnonzero(test_mask)
        train_target = target[train_rows]
        for arm in ARM_NAMES:
            matrix = features[fold][arm]
            train_design, test_design = _median_standardize_with_missing(
                matrix[train_rows],
                matrix[test_rows],
            )
            try:
                predictions[arm][test_rows] = _ridge_predict(
                    train_design,
                    train_target,
                    test_design,
                )
            except ContractError:
                raise
            except Exception as exc:
                raise ContractError("ridge_fit_failed") from exc

    for arm in ARM_NAMES:
        if not np.isfinite(predictions[arm][eligible]).all():
            _fail("nonfinite_prediction")

    evaluation_y = target[eligible]
    arms_output: dict[str, dict[str, float]] = {}
    point_metrics: dict[str, tuple[float, float, float]] = {}
    for arm in ARM_NAMES:
        point_metrics[arm] = _metrics(evaluation_y, predictions[arm][eligible])

    metric_draws, contrast_draws, valid_draws = _bootstrap(
        target,
        predictions,
        outer_folds,
        eligible,
        seed,
    )
    if valid_draws < MIN_VALID_BOOTSTRAP:
        return _unsupported("bootstrap_valid_below_minimum")

    for index, arm in enumerate(ARM_NAMES):
        mae, rmse, r2 = point_metrics[arm]
        arms_output[arm] = {
            "mae": float(mae),
            "mae_ci_low": float(np.percentile(metric_draws[:, index, 0], 2.5)),
            "mae_ci_high": float(np.percentile(metric_draws[:, index, 0], 97.5)),
            "rmse": float(rmse),
            "rmse_ci_low": float(np.percentile(metric_draws[:, index, 1], 2.5)),
            "rmse_ci_high": float(np.percentile(metric_draws[:, index, 1], 97.5)),
            "r2": float(r2),
            "r2_ci_low": float(np.percentile(metric_draws[:, index, 2], 2.5)),
            "r2_ci_high": float(np.percentile(metric_draws[:, index, 2], 97.5)),
        }

    contrast_point = {
        name: point_metrics[arm_a][0] - point_metrics[arm_b][0]
        for name, arm_a, arm_b in (
            (CONTRAST_NAMES[0], "context", "context_state"),
            (CONTRAST_NAMES[1], "raw_context", "context_state"),
            (CONTRAST_NAMES[2], "context_clinical_state", "context_state"),
            (CONTRAST_NAMES[3], "raw_multimodal", "context_state"),
        )
    }
    contrasts_output: dict[str, dict[str, float]] = {}
    for index, name in enumerate(CONTRAST_NAMES):
        draws = contrast_draws[:, index]
        contrasts_output[name] = {
            "mae_benefit": float(contrast_point[name]),
            "mae_benefit_ci_low": float(np.percentile(draws, 2.5)),
            "mae_benefit_ci_high": float(np.percentile(draws, 97.5)),
            "p_value": _sign_p_value(draws),
            "holm_p_value": 1.0,
        }

    return {
        "status": "supported",
        "support": {
            "minimum_total": MIN_TOTAL_N,
            "each_fold_at_least20": True,
        },
        "bootstrap_valid_draws": valid_draws,
        "arms": arms_output,
        "contrasts": contrasts_output,
    }


def _apply_holm(
    results: dict[str, dict[str, dict[str, Any]]],
    cohort_names: Sequence[str],
    target_names: Sequence[str],
) -> None:
    entries: list[tuple[float, int, str, str, str]] = []
    entry_index = 0
    for cohort_name in cohort_names:
        for target_name in target_names:
            for contrast_name in CONTRAST_NAMES:
                p_value = float(
                    results[cohort_name][target_name]["contrasts"][contrast_name][
                        "p_value"
                    ]
                )
                entries.append(
                    (p_value, entry_index, cohort_name, target_name, contrast_name)
                )
                entry_index += 1
    ordered = sorted(entries, key=lambda item: (item[0], item[1]))
    family_size = len(ordered)
    running = 0.0
    for rank, (p_value, _, cohort_name, target_name, contrast_name) in enumerate(ordered):
        adjusted = min(1.0, p_value * (family_size - rank))
        running = max(running, adjusted)
        results[cohort_name][target_name]["contrasts"][contrast_name][
            "holm_p_value"
        ] = float(running)


def validate_result(result: Mapping[str, Any]) -> None:
    """Reject output that does not match the aggregate schema."""
    top_keys = {
        "schema",
        "arms",
        "ridge_alpha",
        "bootstrap_draws",
        "bootstrap_min_valid",
        "outcome_kind",
        "clustering_used",
        "features_qualified",
        "target_erasure_verified",
        "future_information_excluded",
        "private_arrays_serialized",
        "prespecified_hypothesis_count",
        "results",
    }
    if not isinstance(result, Mapping) or set(result) != top_keys:
        _fail("closed_output_keys")
    if (
        result["schema"] != SCHEMA
        or not isinstance(result["arms"], list)
        or result["arms"] != list(ARM_NAMES)
    ):
        _fail("closed_output_header")
    if result["ridge_alpha"] != RIDGE_ALPHA or result["bootstrap_draws"] != BOOTSTRAP_DRAWS:
        _fail("closed_output_contract")
    if result["bootstrap_min_valid"] != MIN_VALID_BOOTSTRAP:
        _fail("closed_output_contract")
    if result["outcome_kind"] != "recorded_continuous_score":
        _fail("closed_output_contract")
    if result["clustering_used"] is not False or result["private_arrays_serialized"] is not False:
        _fail("closed_output_contract")
    for name in ("features_qualified", "target_erasure_verified", "future_information_excluded"):
        if result[name] is not True:
            _fail("closed_output_contract")
    if type(result["prespecified_hypothesis_count"]) is not int:
        _fail("closed_output_contract")
    cohorts = result["results"]
    if not isinstance(cohorts, Mapping) or not cohorts:
        _fail("closed_output_results")
    expected_hypotheses = 0
    for cohort_name, target_results in cohorts.items():
        if not isinstance(cohort_name, str) or not isinstance(target_results, Mapping) or not target_results:
            _fail("closed_output_results")
        for target_name, pair in target_results.items():
            expected_hypotheses += len(CONTRAST_NAMES)
            if not isinstance(target_name, str) or not isinstance(pair, Mapping):
                _fail("closed_output_results")
            status = pair.get("status")
            if status == "unsupported":
                if set(pair) != {"status", "reason", "contrasts"}:
                    _fail("closed_output_pair_keys")
                if not isinstance(pair["reason"], str) or pair["reason"] not in {
                    "minimum_support",
                    "fold_support",
                    "training_target_constant",
                    "bootstrap_valid_below_minimum",
                    "route_unavailable",
                }:
                    _fail("closed_output_reason")
            elif status == "supported":
                if set(pair) != {
                    "status",
                    "support",
                    "bootstrap_valid_draws",
                    "arms",
                    "contrasts",
                }:
                    _fail("closed_output_pair_keys")
                if not isinstance(pair["support"], Mapping) or set(pair["support"]) != {
                    "minimum_total",
                    "each_fold_at_least20",
                }:
                    _fail("closed_output_support")
                if (
                    type(pair["support"]["minimum_total"]) is not int
                    or pair["support"]["minimum_total"] != MIN_TOTAL_N
                    or pair["support"]["each_fold_at_least20"] is not True
                ):
                    _fail("closed_output_support")
                if (
                    type(pair["bootstrap_valid_draws"]) is not int
                    or pair["bootstrap_valid_draws"] < MIN_VALID_BOOTSTRAP
                    or pair["bootstrap_valid_draws"] > BOOTSTRAP_DRAWS
                ):
                    _fail("closed_output_support")
                if not isinstance(pair["arms"], Mapping) or set(pair["arms"]) != set(ARM_NAMES):
                    _fail("closed_output_arm_keys")
                for arm in ARM_NAMES:
                    arm_metrics = pair["arms"][arm]
                    if not isinstance(arm_metrics, Mapping):
                        _fail("closed_output_metric_keys")
                    if set(arm_metrics) != {
                        "mae",
                        "mae_ci_low",
                        "mae_ci_high",
                        "rmse",
                        "rmse_ci_low",
                        "rmse_ci_high",
                        "r2",
                        "r2_ci_low",
                        "r2_ci_high",
                    }:
                        _fail("closed_output_metric_keys")
                    if not all(_finite_scalar(value) for value in arm_metrics.values()):
                        _fail("closed_output_nonfinite")
                    for metric_name in (
                        "mae",
                        "mae_ci_low",
                        "mae_ci_high",
                        "rmse",
                        "rmse_ci_low",
                        "rmse_ci_high",
                    ):
                        if arm_metrics[metric_name] < 0.0:
                            _fail("closed_output_metric_range")
                    for low_name, high_name in (
                        ("mae_ci_low", "mae_ci_high"),
                        ("rmse_ci_low", "rmse_ci_high"),
                        ("r2_ci_low", "r2_ci_high"),
                    ):
                        if arm_metrics[low_name] > arm_metrics[high_name]:
                            _fail("closed_output_interval")
                    if any(
                        arm_metrics[name] > 1.0
                        for name in ("r2", "r2_ci_low", "r2_ci_high")
                    ):
                        _fail("closed_output_metric_range")
            else:
                _fail("closed_output_status")
            contrasts = pair["contrasts"]
            if not isinstance(contrasts, Mapping) or set(contrasts) != set(CONTRAST_NAMES):
                _fail("closed_output_contrast_keys")
            for contrast_name in CONTRAST_NAMES:
                contrast = contrasts[contrast_name]
                if not isinstance(contrast, Mapping):
                    _fail("closed_output_contrast_keys")
                if status == "unsupported":
                    if set(contrast) != {"p_value", "holm_p_value"}:
                        _fail("closed_output_contrast_keys")
                    if contrast["p_value"] != 1.0 or contrast["holm_p_value"] != 1.0:
                        _fail("closed_output_p_value")
                else:
                    if set(contrast) != {
                        "mae_benefit",
                        "mae_benefit_ci_low",
                        "mae_benefit_ci_high",
                        "p_value",
                        "holm_p_value",
                    }:
                        _fail("closed_output_contrast_keys")
                if not all(_finite_scalar(value) for value in contrast.values()):
                    _fail("closed_output_nonfinite")
                if not 0.0 <= float(contrast["p_value"]) <= 1.0:
                    _fail("closed_output_p_value")
                if not 0.0 <= float(contrast["holm_p_value"]) <= 1.0:
                    _fail("closed_output_p_value")
                if float(contrast["holm_p_value"]) < float(contrast["p_value"]):
                    _fail("closed_output_p_value")
                if status == "supported" and (
                    contrast["mae_benefit_ci_low"] > contrast["mae_benefit_ci_high"]
                ):
                    _fail("closed_output_interval")
    if result["prespecified_hypothesis_count"] != expected_hypotheses:
        _fail("closed_output_hypotheses")


def evaluate_frozen_continuous_outcome(
    features_by_fold: Mapping[int, Mapping[str, np.ndarray | None]],
    targets: Mapping[str, np.ndarray],
    cohorts: Mapping[str, np.ndarray],
    outer_folds: np.ndarray,
    *,
    shared_availability: np.ndarray | None = None,
    context_column_names: Sequence[str] | None = None,
    features_qualified: bool = False,
    target_erasure_verified: bool = False,
    future_information_excluded: bool = False,
    bootstrap_seed: int = 20260930,
    numerical_threads: int = 2,
) -> dict[str, Any]:
    """Evaluate six fixed feature arms on recorded continuous scores.

    Each feature map contains one N-row matrix per arm for every outer fold.
    The caller supplies the shared row-level availability mask. A missing arm
    route is reported as unsupported before shared evaluation.
    """
    _require_boolean(features_qualified, "features_qualified_required")
    _require_boolean(target_erasure_verified, "target_erasure_verified_required")
    _require_boolean(future_information_excluded, "future_information_excluded_required")
    if type(numerical_threads) is not int or numerical_threads < 1:
        _fail("numerical_threads")
    if type(bootstrap_seed) is not int or isinstance(bootstrap_seed, bool):
        _fail("bootstrap_seed")
    if not isinstance(outer_folds, np.ndarray) or outer_folds.ndim != 1:
        _fail("outer_folds")
    if outer_folds.dtype.kind not in "iu" or outer_folds.dtype.kind == "b":
        _fail("outer_folds")
    outer = outer_folds.astype(int, copy=False)
    n = int(outer.shape[0])
    if set(np.unique(outer).tolist()) != set(FOLD_IDS):
        _fail("outer_fold_values")
    if (
        not isinstance(shared_availability, np.ndarray)
        or shared_availability.ndim != 1
        or shared_availability.dtype.kind != "b"
        or shared_availability.shape[0] != n
    ):
        _fail("shared_availability_required")
    shared = shared_availability.astype(bool, copy=False)

    if not isinstance(targets, Mapping) or not targets:
        _fail("targets")
    if not isinstance(cohorts, Mapping) or not cohorts:
        _fail("cohorts")
    target_arrays: dict[str, np.ndarray] = {}
    for name, value in targets.items():
        if not isinstance(name, str) or not name:
            _fail("target_names")
        target_arrays[name] = _numeric_vector(value, "target_vector", n)
    cohort_arrays: dict[str, np.ndarray] = {}
    for name, value in cohorts.items():
        if not isinstance(name, str) or not name:
            _fail("cohort_names")
        if not isinstance(value, np.ndarray) or value.ndim != 1 or value.dtype.kind != "b":
            _fail("cohort_mask")
        if value.shape[0] != n:
            _fail("cohort_mask")
        cohort_arrays[name] = value.astype(bool, copy=False)

    if not isinstance(features_by_fold, Mapping) or set(features_by_fold) != set(FOLD_IDS):
        _fail("feature_fold_keys")
    normalized: dict[int, dict[str, np.ndarray | None]] = {}
    widths: dict[str, int] = {}
    for fold in FOLD_IDS:
        fold_map = features_by_fold[fold]
        if not isinstance(fold_map, Mapping) or set(fold_map) != set(ARM_NAMES):
            _fail("feature_arm_keys")
        normalized[fold] = {}
        for arm in ARM_NAMES:
            value = fold_map[arm]
            if value is None:
                normalized[fold][arm] = None
                continue
            matrix = _feature_matrix(value, "feature_matrix", n)
            width = int(matrix.shape[1])
            if arm in widths and widths[arm] != width:
                _fail("feature_width")
            widths[arm] = width
            normalized[fold][arm] = matrix

    if context_column_names is not None:
        if not isinstance(context_column_names, (tuple, list)) or not all(
            isinstance(name, str) and name for name in context_column_names
        ):
            _fail("context_column_names")
        if "context" in widths and len(context_column_names) != widths["context"]:
            _fail("context_column_names")

    route_available = {
        arm: all(normalized[fold][arm] is not None for fold in FOLD_IDS)
        for arm in ARM_NAMES
    }
    cohort_names = sorted(cohort_arrays)
    target_names = sorted(target_arrays)
    results: dict[str, dict[str, dict[str, Any]]] = {
        cohort_name: {} for cohort_name in cohort_names
    }
    unavailable = not all(route_available.values())
    for cohort_index, cohort_name in enumerate(cohort_names):
        for target_index, target_name in enumerate(target_names):
            if unavailable:
                pair = _unsupported("route_unavailable")
            else:
                available_features = {
                    fold: {
                        arm: normalized[fold][arm]  # type: ignore[assignment]
                        for arm in ARM_NAMES
                    }
                    for fold in FOLD_IDS
                }
                pair = _pair_result(
                    available_features,  # type: ignore[arg-type]
                    target_arrays[target_name],
                    cohort_arrays[cohort_name],
                    shared,
                    outer,
                    int(bootstrap_seed + cohort_index * 1009 + target_index * 9176),
                )
            results[cohort_name][target_name] = pair
    _apply_holm(results, cohort_names, target_names)
    output: dict[str, Any] = {
        "schema": SCHEMA,
        "arms": list(ARM_NAMES),
        "ridge_alpha": RIDGE_ALPHA,
        "bootstrap_draws": BOOTSTRAP_DRAWS,
        "bootstrap_min_valid": MIN_VALID_BOOTSTRAP,
        "outcome_kind": "recorded_continuous_score",
        "clustering_used": False,
        "features_qualified": True,
        "target_erasure_verified": True,
        "future_information_excluded": True,
        "private_arrays_serialized": False,
        "prespecified_hypothesis_count": len(cohort_names)
        * len(target_names)
        * len(CONTRAST_NAMES),
        "results": results,
    }
    validate_result(output)
    return output


evaluate = evaluate_frozen_continuous_outcome


__all__ = [
    "ARM_NAMES",
    "CONTRAST_NAMES",
    "ContractError",
    "evaluate",
    "evaluate_frozen_continuous_outcome",
    "validate_result",
]
