"""Uncertainty diagnostics for the fixed R7-H recovery analysis.

This helper consumes an already fitted in-memory recovery object. It performs
no fitting, file access, source access, serialization, or plotting. Returned
data are aggregate-only and use a fixed schema.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


SCHEMA = "bran-r7-obesity-uncertainty-diagnostic-v1"
CONTRAST_ORDER = ("raw", "G", "state")
EYE_ARMS = {"raw": "raw_eye", "G": "G_eye", "state": "state_eye"}
TOP_K = 20
MIN_CLASS = 20
MIN_N = 40
MIN_DRAWS = 900
BOOTSTRAP_REPLICATES = 1000
BOOTSTRAP_SEED = 106222
VARIANCE_BAND_EDGES = (0.25, 0.50)


class DiagnosticError(ValueError):
    """Raised when an input fails the diagnostic checks."""


def summarize(fitted: Any, validated_recovery_report: Any,
              kernel_module: Any) -> dict[str, Any]:
    """Compute aggregate diagnostics from the caller's existing private Fitted object.

    The supplied report is independently validated and must equal a fresh
    report from the same fitted object before any diagnostic is returned.
    Re-evaluation only predicts with existing fitted models. No model is fit.
    """
    _require(hasattr(kernel_module, "validate_report")
            and kernel_module.validate_report(validated_recovery_report),
            "recovery_report_schema_invalid")
    _require(validated_recovery_report.get("status") == "completed",
             "recovery_report_not_completed")
    try:
        replayed_report = kernel_module.evaluate(fitted)
    except Exception as exc:
        raise DiagnosticError("fixed_recovery_replay_failed") from None
    _require(replayed_report == validated_recovery_report,
             "recovery_report_exact_replay_mismatch")
    _require(getattr(fitted, "_status", None) == "supported",
             "fitted_recovery_unsupported")
    _require(hasattr(fitted, "_models") and set(fitted._models) == set(kernel_module.ARMS),
             "fitted_recovery_models_invalid")

    folds = np.asarray(fitted._folds)
    labels = np.asarray(fitted._y)
    eval_mask = folds == 4
    y = labels[eval_mask].astype(np.int8)
    n = int(len(y))
    _require(n >= MIN_N and int(np.sum(y == 0)) >= MIN_CLASS
             and int(np.sum(y == 1)) >= MIN_CLASS,
             "evaluation_class_support_invalid")
    _require(all(fitted._support["roles"][role]["rows_supported"]
                 and fitted._support["roles"][role]["both_classes_supported"]
                 for role in ("discovery", "characterization", "evaluation")),
             "recovery_role_support_invalid")

    draws = kernel_module._shared_bootstrap_indices(y, seed=BOOTSTRAP_SEED)
    _require(draws.ndim == 2 and draws.shape[1] == n and len(draws) >= MIN_DRAWS
             and len(draws) <= BOOTSTRAP_REPLICATES,
             "joint_bootstrap_support_invalid")
    _require(all(np.any(y[row] == 0) and np.any(y[row] == 1) for row in draws),
             "joint_bootstrap_class_presence_invalid")
    _require(validated_recovery_report["bootstrap"]["jointly_valid_draws"] == len(draws),
             "joint_bootstrap_report_mismatch")

    per_arm_loss: dict[str, np.ndarray] = {}
    per_arm_brier: dict[str, np.ndarray] = {}
    for arm in kernel_module.ARMS:
        _require(arm in fitted._features and arm in fitted._scalers
                 and arm in fitted._thresholds,
                 "fitted_recovery_arm_bindings_invalid")
        try:
            x = kernel_module._transform(fitted._features[arm][eval_mask], fitted._scalers[arm])
            probabilities = np.asarray(fitted._models[arm].predict_proba(x), dtype=float)[:, 1]
        except Exception:
            raise DiagnosticError("fixed_recovery_prediction_replay_failed") from None
        _require(probabilities.shape == (n,) and np.isfinite(probabilities).all()
                 and np.all((probabilities >= 0) & (probabilities <= 1)),
                 "fitted_recovery_probability_invalid")
        loss = -(y * np.log(np.clip(probabilities, 1e-12, 1 - 1e-12))
                 + (1 - y) * np.log(np.clip(1 - probabilities, 1e-12, 1 - 1e-12))) / math.log(2)
        brier = (probabilities - y) ** 2
        _require(np.isfinite(loss).all() and np.isfinite(brier).all(),
                 "fitted_recovery_loss_invalid")
        per_arm_loss[arm] = loss
        per_arm_brier[arm] = brier
        _require(float(np.mean(loss)) == validated_recovery_report["arms"][arm]
                 ["logloss_bits_per_person"]["mean"],
                 "recovery_arm_mean_exact_mismatch")

    deltas = {}
    for base in CONTRAST_ORDER:
        eye = EYE_ARMS[base]
        delta = per_arm_loss[base] - per_arm_loss[eye]
        _require(float(np.mean(delta)) == validated_recovery_report
                 ["eye_increment_contrasts"][base]["mean_logloss_reduction"],
                 "recovery_contrast_mean_exact_mismatch")
        deltas[base] = delta

    contrasts = {}
    brier_draws = {}
    for base in CONTRAST_ORDER:
        delta = deltas[base]
        mean = float(np.mean(delta))
        sd = float(np.std(delta, ddof=1))
        total_abs = float(np.sum(np.abs(delta)))
        centered = delta - mean
        total_centered_sq = float(np.sum(centered ** 2))
        top = _top_indices(delta, TOP_K)
        selected_abs = float(np.sum(np.abs(delta[top])))
        selected_centered_sq = float(np.sum(centered[top] ** 2))
        absolute_share = None if total_abs == 0 else selected_abs / total_abs
        centered_share = None if total_centered_sq == 0 else selected_centered_sq / total_centered_sq
        brier_delta = per_arm_brier[base] - per_arm_brier[EYE_ARMS[base]]
        brier_samples = brier_delta[draws].mean(axis=1)
        brier_draws[base] = brier_samples
        contrasts[base] = {
            "logloss_difference_mean": mean,
            "logloss_difference_sample_sd": sd,
            "logloss_difference_descriptive_se": sd / math.sqrt(n),
            "existing_logloss_ci95": list(validated_recovery_report
                                            ["eye_increment_contrasts"][base]["ci95"]),
            "top20_influence": {
                "top_k": TOP_K,
                "absolute_difference_share": _none_or_float(absolute_share),
                "centered_squared_difference_share": _none_or_float(centered_share),
            },
            "between_class_variance_band": _between_class_variance_band(delta, y),
            "brier_difference_mean": float(np.mean(brier_delta)),
            "brier_difference_ci95": _percentile_ci(brier_samples),
        }

    matrix = [[_correlation(deltas[a], deltas[b]) for b in CONTRAST_ORDER]
              for a in CONTRAST_ORDER]
    result = {
        "schema": SCHEMA,
        "status": "completed",
        "estimand": "conditional_fixed_R7_H_paired_evaluation_diagnostics",
        "evaluation_n": n,
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "minimum_jointly_valid": MIN_DRAWS,
            "jointly_valid_draws": int(len(draws)),
            "seed": BOOTSTRAP_SEED,
            "draw_unit": "evaluation_participant_paired_across_arms",
        },
        "contrasts": contrasts,
        "gain_correlation": {"order": list(CONTRAST_ORDER), "matrix": matrix},
        "limitations": [
            "Diagnostics condition on the fixed target, fitted readouts and characterization thresholds.",
            "The top-20 summary is descriptive and does not authorize trimming or exclusion.",
            "The between-class variance band is descriptive and is not an effect test.",
            "Brier intervals are descriptive and do not replace the log-loss primary family.",
        ],
    }
    validate_summary(result)
    return result


def validate_summary(value: Any) -> bool:
    """Validate the complete public schema of the diagnostic."""
    _require(isinstance(value, dict), "diagnostic_report_not_object")
    _keys(value, {"schema", "status", "estimand", "evaluation_n", "bootstrap",
                  "contrasts", "gain_correlation", "limitations"})
    _require(value["schema"] == SCHEMA and value["status"] == "completed"
             and value["estimand"] == "conditional_fixed_R7_H_paired_evaluation_diagnostics",
             "diagnostic_report_identity_invalid")
    _require(type(value["evaluation_n"]) is int and value["evaluation_n"] >= MIN_N,
             "diagnostic_evaluation_support_invalid")
    bootstrap = value["bootstrap"]
    _keys(bootstrap, {"replicates", "minimum_jointly_valid", "jointly_valid_draws",
                      "seed", "draw_unit"})
    _require(bootstrap == {
        "replicates": BOOTSTRAP_REPLICATES,
        "minimum_jointly_valid": MIN_DRAWS,
        "jointly_valid_draws": bootstrap["jointly_valid_draws"],
        "seed": BOOTSTRAP_SEED,
        "draw_unit": "evaluation_participant_paired_across_arms",
    } and type(bootstrap["jointly_valid_draws"]) is int
        and MIN_DRAWS <= bootstrap["jointly_valid_draws"] <= BOOTSTRAP_REPLICATES,
        "diagnostic_bootstrap_contract_invalid")
    _keys(value["contrasts"], set(CONTRAST_ORDER))
    for base in CONTRAST_ORDER:
        item = value["contrasts"][base]
        _keys(item, {"logloss_difference_mean", "logloss_difference_sample_sd",
                     "logloss_difference_descriptive_se", "existing_logloss_ci95",
                     "top20_influence", "between_class_variance_band",
                     "brier_difference_mean", "brier_difference_ci95"})
        for key in ("logloss_difference_mean", "logloss_difference_sample_sd",
                    "logloss_difference_descriptive_se", "brier_difference_mean"):
            _finite_number(item[key])
        _require(item["logloss_difference_sample_sd"] >= 0
                 and item["logloss_difference_descriptive_se"] >= 0,
                 "diagnostic_dispersion_invalid")
        expected_se = item["logloss_difference_sample_sd"] / math.sqrt(value["evaluation_n"])
        _require(math.isclose(item["logloss_difference_descriptive_se"], expected_se,
                              rel_tol=1e-12, abs_tol=1e-15),
                 "diagnostic_standard_error_mismatch")
        _interval(item["existing_logloss_ci95"])
        _interval(item["brier_difference_ci95"])
        _require(-1 <= item["brier_difference_mean"] <= 1
                 and all(-1 <= x <= 1 for x in item["brier_difference_ci95"]),
                 "diagnostic_brier_difference_out_of_range")
        top = item["top20_influence"]
        _keys(top, {"top_k", "absolute_difference_share", "centered_squared_difference_share"})
        _require(type(top["top_k"]) is int and top["top_k"] == TOP_K,
                 "diagnostic_top_k_invalid")
        for name in ("absolute_difference_share", "centered_squared_difference_share"):
            _unit_or_none(top[name])
        _require(item["between_class_variance_band"] in {
            "below_0_25", "from_0_25_to_below_0_50", "at_least_0_50",
            "undefined_zero_total_variance"}, "diagnostic_variance_band_invalid")
    corr = value["gain_correlation"]
    _keys(corr, {"order", "matrix"})
    _require(corr["order"] == list(CONTRAST_ORDER)
             and isinstance(corr["matrix"], list) and len(corr["matrix"]) == 3,
             "diagnostic_correlation_shape_invalid")
    for row in corr["matrix"]:
        _require(isinstance(row, list) and len(row) == 3, "diagnostic_correlation_shape_invalid")
        for entry in row:
            _correlation_value(entry)
    for i in range(3):
        diag = corr["matrix"][i][i]
        if diag is None:
            _require(all(corr["matrix"][i][j] is None and corr["matrix"][j][i] is None
                         for j in range(3)), "diagnostic_constant_correlation_invalid")
        else:
            _require(abs(diag - 1.0) <= 1e-12, "diagnostic_correlation_diagonal_invalid")
        for j in range(3):
            a, b = corr["matrix"][i][j], corr["matrix"][j][i]
            _require(a is None and b is None or a is not None and b is not None
                     and abs(a-b) <= 1e-12, "diagnostic_correlation_symmetry_invalid")
    _require(isinstance(value["limitations"], list) and value["limitations"] == [
        "Diagnostics condition on the fixed target, fitted readouts and characterization thresholds.",
        "The top-20 summary is descriptive and does not authorize trimming or exclusion.",
        "The between-class variance band is descriptive and is not an effect test.",
        "Brier intervals are descriptive and do not replace the log-loss primary family.",
    ], "diagnostic_limitations_invalid")
    return True


def _top_indices(delta, k):
    _require(len(delta) >= 2 * k, "top20_complement_support_invalid")
    # The value tie-break is deterministic and never uses participant identity.
    return np.lexsort((delta, -np.abs(delta)))[:k]


def _between_class_variance_band(delta, y):
    total = float(np.sum((delta - np.mean(delta)) ** 2))
    if total == 0:
        return "undefined_zero_total_variance"
    overall = float(np.mean(delta))
    between = 0.0
    for klass in (0, 1):
        values = delta[y == klass]
        _require(len(values) >= MIN_CLASS, "class_mixture_support_invalid")
        between += len(values) * (float(np.mean(values)) - overall) ** 2
    share = between / total
    if share < VARIANCE_BAND_EDGES[0]:
        return "below_0_25"
    if share < VARIANCE_BAND_EDGES[1]:
        return "from_0_25_to_below_0_50"
    return "at_least_0_50"


def _correlation(left, right):
    if float(np.std(left)) == 0 or float(np.std(right)) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def _percentile_ci(samples):
    return [float(x) for x in np.quantile(samples, [.025, .975], method="linear")]


def _finite_number(value):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool)
             and math.isfinite(float(value)), "diagnostic_nonfinite_or_nonnumeric_value")
    return float(value)


def _unit_or_none(value):
    if value is not None:
        number = _finite_number(value)
        _require(0 <= number <= 1, "diagnostic_share_out_of_range")


def _interval(value):
    _require(isinstance(value, list) and len(value) == 2, "diagnostic_interval_shape_invalid")
    left, right = (_finite_number(x) for x in value)
    _require(left <= right, "diagnostic_interval_order_invalid")


def _correlation_value(value):
    if value is not None:
        number = _finite_number(value)
        _require(-1 - 1e-12 <= number <= 1 + 1e-12,
                 "diagnostic_correlation_out_of_range")


def _none_or_float(value):
    return None if value is None else float(value)


def _keys(value, expected):
    _require(isinstance(value, dict) and set(value) == set(expected),
             "diagnostic_nested_schema_mismatch")


def _require(condition, message):
    if not bool(condition):
        raise DiagnosticError(message)
