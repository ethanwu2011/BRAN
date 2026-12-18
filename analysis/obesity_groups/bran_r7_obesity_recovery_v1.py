"""Fixed private R7-H membership recovery analysis across six feature arms.

The module is an in-memory kernel. It accepts no outcomes other than fixed
membership labels and performs no file, checkpoint, plotting, or patient-row
I/O. Prepared objects retain private arrays and cannot be serialized.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import warnings
from typing import Any, Mapping

import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.exceptions import ConvergenceWarning
except ImportError:
    LogisticRegression = None
    class ConvergenceWarning(Warning):
        pass


ARMS = ("G", "G_eye", "raw", "raw_eye", "state", "state_eye")
BASE_ARMS = ("raw", "G", "state")
EYE_ARMS = {"raw": "raw_eye", "G": "G_eye", "state": "state_eye"}
BLOCK_SHAPES = {
    "glycemic_context": 4,
    "raw_clinical": 44,
    "clinical_state": 192,
    "retinal_state": 192,
}
MIN_ROWS = {"discovery": 80, "characterization": 40, "evaluation": 40}
MIN_CLASS = 20
BOOTSTRAP_REPLICATES = 1000
MIN_BOOTSTRAP_SUCCESSES = 900
SEED = 106222
COLUMNS = 2000
TOLERANCE = 1e-8
PENALTY_C = 1.0
SCHEMA = "bran-r7-obesity-membership-recovery-v1"


class InputError(ValueError):
    """Raised when an input breaks the fixed analysis rules."""


@dataclass(repr=False, frozen=True)
class Fitted:
    _models: Mapping[str, Any]
    _scalers: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    _thresholds: Mapping[str, float]
    _characterization_call_rates: Mapping[str, Any]
    _features: Mapping[str, np.ndarray]
    _y: np.ndarray
    _folds: np.ndarray
    _status: str
    _support: Mapping[str, Any]

    def __repr__(self) -> str:
        return "<Fitted R7-H membership recovery analysis, private>"

    def __reduce__(self):
        raise TypeError("patient_derived_recovery_state_is_not_serializable")


def fit(feature_blocks: Mapping[str, Any], h_labels: Any, folds: Any,
        eligible: Any) -> Fitted:
    """Fit discovery models and fold-3 prevalence thresholds only.

    `h_labels` are the fixed combined R7-H membership labels. They are not
    clinical outcomes. Evaluation labels are not used to fit preprocessing,
    models, or thresholds.
    """
    if set(feature_blocks) != set(BLOCK_SHAPES):
        raise InputError("feature_blocks_must_match_fixed_schema")
    fold = _as_vector(folds, "folds", integer=True)
    n = len(fold)
    if not np.isin(fold, (0, 1, 2, 3, 4)).all():
        raise InputError("folds_must_be_0_through_4")
    elig = _as_vector(eligible, "eligible", boolean=True)
    if len(elig) != n:
        raise InputError("eligible_length_mismatch")
    labels = np.asarray(h_labels, dtype=float)
    if labels.shape != (n,) or np.isinf(labels).any():
        raise InputError("h_labels_must_be_N_vector_without_infinity")
    if not np.isin(labels[np.isfinite(labels)], (0, 1)).all():
        raise InputError("h_labels_must_be_binary_or_missing")
    if not np.isfinite(labels[elig]).all():
        raise InputError("eligible_h_labels_must_be_finite")
    blocks = {}
    for name, width in BLOCK_SHAPES.items():
        arr = np.asarray(feature_blocks[name], dtype=float)
        if arr.shape != (n, width) or np.isinf(arr[elig]).any():
            raise InputError(f"{name}_shape_or_value_invalid")
        if name in ("clinical_state", "retinal_state") and not np.isfinite(arr[elig]).all():
            raise InputError(f"{name}_must_be_finite_for_eligible_people")
        blocks[name] = arr[elig].copy()
    y = labels[elig].astype(np.int8)
    fe = fold[elig].copy()
    role_masks = {"discovery": np.isin(fe, (0, 1, 2)),
                  "characterization": fe == 3, "evaluation": fe == 4}
    counts = {role: int(mask.sum()) for role, mask in role_masks.items()}
    class_counts = {role: {str(k): int(np.sum(y[mask] == k)) for k in (0, 1)}
                    for role, mask in role_masks.items()}
    support = _support(counts, class_counts)
    if not all(counts[r] >= MIN_ROWS[r] for r in MIN_ROWS) or any(
            class_counts[r][str(k)] < MIN_CLASS for r in MIN_ROWS for k in (0, 1)):
        return Fitted({}, {}, {}, {}, {}, _readonly(y), _readonly(fe),
                      "unsupported_class_or_role_support", support)
    features = _make_features(blocks, np.isin(fe, (0, 1, 2)))
    if LogisticRegression is None:
        raise RuntimeError("fixed_logistic_regression_dependency_unavailable")

    train = role_masks["discovery"]
    char = role_masks["characterization"]
    prevalence = float(np.mean(y[char]))
    if not 0 < prevalence < 1:
        return Fitted({}, {}, {}, {}, features, _readonly(y), _readonly(fe),
                      "unsupported_characterization_prevalence", support)
    models, scalers, thresholds, call_rates = {}, {}, {}, {}
    for arm in ARMS:
        x = features[arm]
        x_scaled, scaler = _fit_transform(x, train)
        model = LogisticRegression(
            penalty="l2", C=PENALTY_C, solver="lbfgs", max_iter=COLUMNS,
            tol=TOLERANCE, class_weight=None, random_state=SEED)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", ConvergenceWarning)
                model.fit(x_scaled[train], y[train])
        except Exception as exc:
            raise RuntimeError(f"fixed_arm_fit_failed_{arm}") from exc
        if any(issubclass(w.category, ConvergenceWarning) for w in caught):
            raise RuntimeError(f"fixed_arm_nonconvergence_{arm}")
        if not bool(np.asarray(model.n_iter_).max() < COLUMNS):
            raise RuntimeError(f"fixed_arm_nonconvergence_{arm}")
        pchar = model.predict_proba(x_scaled[char])[:, 1]
        threshold = _prevalence_threshold(pchar, prevalence)
        char_pred = pchar >= threshold
        char_cells = _cell_metrics(y[char], char_pred)
        models[arm] = model
        scalers[arm] = scaler
        thresholds[arm] = threshold
        call_rates[arm] = {
            "status": char_cells["status"],
            "call_rate": _safe_call_rate(y[char], char_pred),
        }
    return Fitted(models, scalers, thresholds, call_rates, features,
                  _readonly(y), _readonly(fe), "supported", support)


def evaluate(fitted: Fitted) -> dict[str, Any]:
    """Evaluate fold 4 and return an aggregate-only report."""
    if not isinstance(fitted, Fitted):
        raise InputError("fitted_object_required")
    if fitted._status != "supported":
        return _unsupported_report(fitted._status, fitted._support)
    ev = fitted._folds == 4
    y = fitted._y[ev].astype(int)
    if len(y) == 0:
        return _unsupported_report("unsupported_evaluation_support", fitted._support)
    losses: dict[str, np.ndarray] = {}
    briers: dict[str, np.ndarray] = {}
    arm_metrics = {}
    draw_indices = _shared_bootstrap_indices(y, seed=SEED)
    if len(draw_indices) < MIN_BOOTSTRAP_SUCCESSES:
        return _unsupported_bootstrap_report(fitted._support, len(draw_indices))
    for arm in ARMS:
        xscaled = _transform(fitted._features[arm][ev], fitted._scalers[arm])
        p = fitted._models[arm].predict_proba(xscaled)[:, 1]
        pred = p >= fitted._thresholds[arm]
        loss = -(y * np.log(np.clip(p, 1e-12, 1 - 1e-12))
                 + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1 - 1e-12))) / math.log(2)
        brier = (p - y) ** 2
        losses[arm], briers[arm] = loss, brier
        cells = _cell_metrics(y, pred)
        arm_metrics[arm] = {
            "status": "supported",
            "logloss_bits_per_person": _interval_mean(loss, draw_indices),
            "brier": _interval_mean(brier, draw_indices),
            "skill_vs_discovery_prevalence_constant": _constant_skill(
                loss, y, fitted._y[np.isin(fitted._folds, (0, 1, 2))]),
            "evaluation_call_rate": _safe_call_rate(y, pred),
            "characterization_call_rate_status": fitted._characterization_call_rates[arm]["status"],
            "characterization_call_rate": fitted._characterization_call_rates[arm]["call_rate"],
            "cell_metrics": cells,
        }
    contrasts = _paired_contrasts(losses, draw_indices)
    return {
        "schema": SCHEMA,
        "status": "completed",
        "estimand": "fixed_R7_H_membership_recovery_logloss_bits_per_person",
        "arms": arm_metrics,
        "eye_increment_contrasts": contrasts,
        "bootstrap": {"replicates": BOOTSTRAP_REPLICATES,
                      "minimum_successes": MIN_BOOTSTRAP_SUCCESSES,
                      "seed": SEED,
                      "draw_unit": "evaluation_participant_paired_across_arms",
                      "jointly_valid_draws": int(len(draw_indices))},
        "support": fitted._support,
        "limitations": [
            "Membership recovery is not clinical-outcome prediction.",
            "Estimates are conditional on the fixed R7 partitions and characterization threshold.",
            "The analysis does not establish biological synergy or general modality necessity.",
        ],
    }


def analyze(feature_blocks: Mapping[str, Any], h_labels: Any, folds: Any,
            eligible: Any) -> dict[str, Any]:
    return evaluate(fit(feature_blocks, h_labels, folds, eligible))


def validate_report(report: Any) -> bool:
    """Validate the top-level aggregate report schema."""
    if not isinstance(report, dict) or set(report) != {
            "schema", "status", "estimand", "arms", "eye_increment_contrasts",
            "bootstrap", "support", "limitations"}:
        raise InputError("report_schema_mismatch")
    if report["schema"] != SCHEMA or report["status"] not in ("completed", "unsupported"):
        raise InputError("report_identity_mismatch")
    _validate_support(report["support"])
    _require_keys(report["bootstrap"], {"replicates", "minimum_successes", "seed",
                                         "draw_unit", "jointly_valid_draws"})
    if (report["bootstrap"]["replicates"] != BOOTSTRAP_REPLICATES
            or report["bootstrap"]["minimum_successes"] != MIN_BOOTSTRAP_SUCCESSES
            or report["bootstrap"]["seed"] != SEED
            or report["bootstrap"]["draw_unit"] != "evaluation_participant_paired_across_arms"
            or type(report["bootstrap"]["jointly_valid_draws"]) is not int
            or not 0 <= report["bootstrap"]["jointly_valid_draws"] <= BOOTSTRAP_REPLICATES):
        raise InputError("report_bootstrap_contract_mismatch")
    if report["status"] == "completed":
        if (report["estimand"] != "fixed_R7_H_membership_recovery_logloss_bits_per_person"
                or set(report["arms"]) != set(ARMS)
                or set(report["eye_increment_contrasts"]) != set(BASE_ARMS)
                or not MIN_BOOTSTRAP_SUCCESSES <= report["bootstrap"]["jointly_valid_draws"] <= BOOTSTRAP_REPLICATES):
            raise InputError("report_arm_schema_mismatch")
        if not all(flag for role in report["support"]["roles"].values()
                   for flag in role.values()):
            raise InputError("report_completed_support_invalid")
        for arm, item in report["arms"].items():
            _validate_arm(arm, item, report["bootstrap"]["jointly_valid_draws"])
        for base, item in report["eye_increment_contrasts"].items():
            _validate_contrast(base, item, report["bootstrap"]["jointly_valid_draws"])
        if not isinstance(report["limitations"], list) or report["limitations"] != [
                "Membership recovery is not clinical-outcome prediction.",
                "Estimates are conditional on the fixed R7 partitions and characterization threshold.",
                "The analysis does not establish biological synergy or general modality necessity."]:
            raise InputError("report_limitations_mismatch")
    else:
        if report["estimand"] != "fixed_R7_H_membership_recovery_logloss_bits_per_person":
            raise InputError("report_estimand_mismatch")
        if set(report["arms"]) != set(ARMS) or set(report["eye_increment_contrasts"]) != set(BASE_ARMS):
            raise InputError("report_arm_schema_mismatch")
        for item in report["arms"].values():
            _require_keys(item, {"status", "reason"})
            if item["status"] != "unsupported" or not isinstance(item["reason"], str):
                raise InputError("report_unsupported_arm_invalid")
        for item in report["eye_increment_contrasts"].values():
            _require_keys(item, {"status", "n_success", "mean_logloss_reduction", "ci95",
                                 "ci_bonferroni", "p_bootstrap", "p_holm"})
            if (item["status"] != "unsupported" or item["p_bootstrap"] != 1.0
                    or item["p_holm"] != 1.0 or item["mean_logloss_reduction"] is not None
                    or item["ci95"] is not None or item["ci_bonferroni"] is not None
                    or item["n_success"] != report["bootstrap"]["jointly_valid_draws"]):
                raise InputError("report_unsupported_contrast_invalid")
        if report["limitations"] != ["Membership recovery is not clinical-outcome prediction."]:
            raise InputError("report_unsupported_limitations_invalid")
    _finite_tree(report["support"])
    return True


def _validate_arm(arm, item, draws):
    _require_keys(item, {"status", "logloss_bits_per_person", "brier",
                         "skill_vs_discovery_prevalence_constant", "evaluation_call_rate",
                         "characterization_call_rate_status", "characterization_call_rate",
                         "cell_metrics"})
    if item["status"] != "supported":
        raise InputError("report_completed_arm_status_invalid")
    for metric in (item["logloss_bits_per_person"], item["brier"]):
        _require_keys(metric, {"mean", "ci95", "bootstrap_successes"})
        _is_number(metric["mean"])
        _validate_interval(metric["ci95"])
        if type(metric["bootstrap_successes"]) is not int or metric["bootstrap_successes"] != draws:
            raise InputError("report_arm_bootstrap_support_invalid")
    _number_or_none(item["skill_vs_discovery_prevalence_constant"])
    char_status = item["characterization_call_rate_status"]
    if char_status == "suppressed_small_cells":
        if item["characterization_call_rate"] is not None:
            raise InputError("report_suppressed_characterization_call_rate_leak")
    elif char_status == "available":
        _unit(item["characterization_call_rate"])
    else:
        raise InputError("report_characterization_call_rate_status_invalid")
    cells = item["cell_metrics"]
    _require_keys(cells, {"status", "specificity", "sensitivity", "precision", "jaccard"})
    if cells["status"] == "suppressed_small_cells":
        if any(cells[key] is not None for key in ("specificity", "sensitivity", "precision", "jaccard")):
            raise InputError("report_suppressed_cell_metric_leak")
        if item["evaluation_call_rate"] is not None:
            raise InputError("report_suppressed_call_rate_leak")
        _unit_or_none(item["characterization_call_rate"])
    elif cells["status"] == "available":
        for key in ("specificity", "sensitivity", "precision", "jaccard"):
            _unit_or_none(cells[key])
        _unit(item["evaluation_call_rate"])
        _unit_or_none(item["characterization_call_rate"])
    else:
        raise InputError("report_cell_metric_status_invalid")


def _validate_contrast(base, item, draws):
    _require_keys(item, {"status", "n_success", "mean_logloss_reduction", "ci95",
                         "ci_bonferroni", "p_bootstrap", "p_holm"})
    if item["status"] != "supported" or item["n_success"] != draws:
        raise InputError("report_contrast_support_invalid")
    _is_number(item["mean_logloss_reduction"])
    _validate_interval(item["ci95"])
    _validate_interval(item["ci_bonferroni"])
    _unit(item["p_bootstrap"])
    _unit(item["p_holm"])


def _validate_support(support):
    _require_keys(support, {"minimum_rows", "minimum_class_support", "roles"})
    _require_keys(support["minimum_rows"], set(MIN_ROWS))
    if support["minimum_rows"] != MIN_ROWS or support["minimum_class_support"] != MIN_CLASS:
        raise InputError("report_support_thresholds_mismatch")
    _require_keys(support["roles"], set(MIN_ROWS))
    for role in MIN_ROWS:
        _require_keys(support["roles"][role], {"rows_supported", "both_classes_supported"})
        if any(type(value) is not bool for value in support["roles"][role].values()):
            raise InputError("report_support_flags_invalid")


def _validate_interval(value):
    if not isinstance(value, list) or len(value) != 2:
        raise InputError("report_interval_shape_invalid")
    lo, hi = (_is_number(x) for x in value)
    if lo > hi:
        raise InputError("report_interval_order_invalid")


def _require_keys(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise InputError("report_nested_schema_mismatch")


def _is_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise InputError("report_number_invalid")
    return float(value)


def _unit(value):
    numeric = _is_number(value)
    if not 0 <= numeric <= 1:
        raise InputError("report_probability_out_of_range")
    return numeric


def _unit_or_none(value):
    if value is not None:
        _unit(value)


def _number_or_none(value):
    if value is not None:
        _is_number(value)


def _make_features(blocks, train):
    g = blocks["glycemic_context"]
    g_obs = np.isfinite(g).astype(float)
    g_standard = _standardize_primitive(g, train)
    g_sq = g_standard ** 2
    g_design = np.concatenate((g_standard, g_sq, g_obs), axis=1)
    raw = blocks["raw_clinical"]
    raw_obs = np.isfinite(raw).astype(float)
    raw_design = np.concatenate((_standardize_primitive(raw, train), raw_obs), axis=1)
    clinical = blocks["clinical_state"]
    clinical_design = _standardize_primitive(clinical, train)
    retina = blocks["retinal_state"]
    retina_design = _standardize_primitive(retina, train)
    return {
        "G": g_design,
        "G_eye": np.concatenate((g_design, retina_design), axis=1),
        "raw": raw_design,
        "raw_eye": np.concatenate((raw_design, retina_design), axis=1),
        "state": np.concatenate((clinical_design, g_design), axis=1),
        "state_eye": np.concatenate((clinical_design, g_design, retina_design), axis=1),
    }


def _standardize_primitive(x, train):
    medians = np.zeros(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        vals = x[train & np.isfinite(x[:, j]), j]
        medians[j] = float(np.median(vals)) if len(vals) else 0.0
    imputed = np.where(np.isfinite(x), x, medians)
    mean = imputed[train].mean(axis=0)
    scale = imputed[train].std(axis=0)
    scale[scale == 0] = 1.0
    return (imputed - mean) / scale


def _fit_transform(x, train):
    medians = np.zeros(x.shape[1], dtype=float)
    for j in range(x.shape[1]):
        vals = x[train & np.isfinite(x[:, j]), j]
        medians[j] = float(np.median(vals)) if len(vals) else 0.0
    imputed = np.where(np.isfinite(x), x, medians)
    mean = imputed[train].mean(axis=0)
    scale = imputed[train].std(axis=0)
    scale[scale == 0] = 1.0
    return (imputed - mean) / scale, (medians, mean, scale)


def _transform(x, scaler):
    medians, mean, scale = scaler
    return (np.where(np.isfinite(x), x, medians) - mean) / scale


def _paired_contrasts(losses, draws):
    result = {}
    for base, eye in EYE_ARMS.items():
        delta = losses[base] - losses[eye]
        samples = delta[draws].mean(axis=1)
        p = _bootstrap_tail_p(samples)
        result[base] = {
            "status": "supported", "n_success": int(len(samples)),
            "mean_logloss_reduction": float(delta.mean()),
            "ci95": _quantiles(samples, .95, method="linear"),
            "ci_bonferroni": _quantiles(samples, 1 - .05 / 3, method="linear"),
            "p_bootstrap": float(p), "p_holm": None,
        }
    ordered = sorted(((k, v["p_bootstrap"]) for k, v in result.items()), key=lambda item: item[1])
    prev = 0.0
    m = len(BASE_ARMS)
    adjusted: dict[str, float] = {}
    for i, (name, p) in enumerate(ordered):
        prev = max(prev, min(1.0, (m - i) * p))
        adjusted[name] = prev
    for name, item in result.items():
        item["p_holm"] = adjusted.get(name)
    return result


def _interval_mean(x, draws):
    samples = x[draws].mean(axis=1)
    return {"mean": float(np.mean(x)), "ci95": _quantiles(samples, .95, method="linear"),
            "bootstrap_successes": int(np.isfinite(samples).sum())}


def _quantiles(samples, coverage, *, method="linear"):
    alpha = (1 - coverage) / 2
    return [float(v) for v in np.quantile(samples, [alpha, 1 - alpha], method=method)]


def _prevalence_threshold(scores, prevalence):
    return float(np.quantile(scores, 1.0 - prevalence, method="linear"))


def _shared_bootstrap_indices(y, *, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    draws = rng.integers(0, n, size=(BOOTSTRAP_REPLICATES, n))
    valid = np.any(y[draws] == 0, axis=1) & np.any(y[draws] == 1, axis=1)
    return draws[valid]


def _bootstrap_tail_p(samples):
    return min(1.0, (1 + 2 * min(int(np.sum(samples <= 0)), int(np.sum(samples >= 0))))
               / (len(samples) + 1))


def _constant_skill(loss, y, train_y):
    p = float(np.mean(train_y))
    constant = -(y * np.log2(np.clip(p, 1e-15, 1 - 1e-15))
                 + (1-y) * np.log2(np.clip(1-p, 1e-15, 1-1e-15)))
    base = float(np.mean(constant))
    return None if base == 0 else float(1 - np.mean(loss) / base)


def _cell_metrics(y, pred):
    cells = [int(np.sum((y == truth) & (pred == call)))
             for truth, call in ((0, 0), (0, 1), (1, 0), (1, 1))]
    if any(0 < value < MIN_CLASS for value in cells):
        return {"status": "suppressed_small_cells", "specificity": None,
                "sensitivity": None, "precision": None, "jaccard": None}
    tn, fp, fn, tp = cells
    return {"status": "available", "specificity": _ratio(tn, tn + fp),
            "sensitivity": _ratio(tp, tp + fn), "precision": _ratio(tp, tp + fp),
            "jaccard": _ratio(tp, tp + fp + fn)}


def _safe_call_rate(y, pred):
    cells = _cell_metrics(y, pred)
    return None if cells["status"] == "suppressed_small_cells" else float(np.mean(pred))


def _ratio(a, b):
    return None if b == 0 else float(a / b)


def _support(counts, classes):
    # Support booleans only. Exact row and class counts are never released.
    roles = {}
    for role in MIN_ROWS:
        roles[role] = {
            "rows_supported": counts[role] >= MIN_ROWS[role],
            "both_classes_supported": all(classes[role][str(k)] >= MIN_CLASS for k in (0, 1)),
        }
    return {"minimum_rows": dict(MIN_ROWS), "minimum_class_support": MIN_CLASS,
            "roles": roles}


def _unsupported_report(reason, support):
    report = {"schema": SCHEMA, "status": "unsupported",
              "estimand": "fixed_R7_H_membership_recovery_logloss_bits_per_person",
              "arms": {arm: {"status": "unsupported", "reason": reason} for arm in ARMS},
              "eye_increment_contrasts": {arm: {"status": "unsupported", "n_success": 0,
                                                 "mean_logloss_reduction": None, "ci95": None,
                                                 "ci_bonferroni": None, "p_bootstrap": 1.0,
                                                 "p_holm": 1.0} for arm in BASE_ARMS},
              "bootstrap": {"replicates": BOOTSTRAP_REPLICATES,
                            "minimum_successes": MIN_BOOTSTRAP_SUCCESSES, "seed": SEED,
                            "draw_unit": "evaluation_participant_paired_across_arms",
                            "jointly_valid_draws": 0},
              "support": support, "limitations": ["Membership recovery is not clinical-outcome prediction."]}
    return report


def _unsupported_bootstrap_report(support, n_valid):
    report = _unsupported_report("unsupported_joint_bootstrap_support", support)
    report["bootstrap"]["jointly_valid_draws"] = int(n_valid)
    for item in report["eye_increment_contrasts"].values():
        item["n_success"] = int(n_valid)
    return report


def _as_vector(value, name, *, integer=False, boolean=False):
    arr = np.asarray(value)
    if arr.ndim != 1:
        raise InputError(f"{name}_must_be_vector")
    if integer:
        if not np.issubdtype(arr.dtype, np.integer):
            raise InputError(f"{name}_must_be_integer")
    if boolean and arr.dtype != np.bool_:
        raise InputError(f"{name}_must_be_boolean")
    return arr.copy()


def _readonly(arr):
    arr = np.array(arr, copy=True)
    arr.setflags(write=False)
    return arr


def _finite_tree(item):
    if item is None or isinstance(item, (str, bool)):
        return
    if isinstance(item, (int, float)):
        if not math.isfinite(float(item)):
            raise InputError("report_contains_nonfinite_value")
        return
    if isinstance(item, list):
        for value in item:
            _finite_tree(value)
        return
    if isinstance(item, dict):
        for value in item.values():
            _finite_tree(value)
        return
    raise InputError("report_contains_nonaggregate_value")
