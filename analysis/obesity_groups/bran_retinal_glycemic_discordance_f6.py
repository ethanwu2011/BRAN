"""Matched-route CGM variability analysis for the exploratory F6 question."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import math

import numpy as np
from sklearn.linear_model import Ridge

import bran_platelet_course_d12 as d12
import bran_platelet_course_d14 as d14


ERROR = "bran_retinal_glycemic_discordance_f6_contract_failed"
SCHEMA = "bran-retinal-glycemic-discordance-f6-v1"
ALPHA = 100.0
DRAW_COUNT = 1000
MIN_VALID = 900
SEED = 106006
POPULATIONS = ("recorded_obesity", "recorded_t2d")
EFFECT_FAMILY = 2
PAIRED_MSE_FAMILY = 4
REASONS = frozenset(("role_support", "readout_fit", "retinal_update_scale",
                     "score_rank", "residual_df", "primary_fit",
                     "bootstrap_validity", "paired_error_fit",
                     "paired_error_bootstrap_validity"))
FLAGS = {
    "patient_values_states_scores_predictions_or_targets_exported": False,
    "bootstrap_draws_exported": False,
    "source_qualified_by_kernel": False,
    "retinal_mechanism_or_causal_claim": False,
    "new_subtype_or_auc_claim": False,
}


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def _private(value, dtype=None):
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _same(left, right):
    if not (type(left) is type(right) is np.ndarray
            and left.shape == right.shape and left.dtype == right.dtype):
        return False
    try:
        return bool(np.array_equal(left, right, equal_nan=True))
    except TypeError:
        return bool(np.array_equal(left, right))


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePrepared:
    population: str
    status: str
    reason: str | None
    original_size: int
    frame_binding: str
    input_digest: str
    effect_precheck_reason: str | None
    test_index: np.ndarray | None
    context: np.ndarray | None
    clinical_prediction: np.ndarray | None
    combined_prediction: np.ndarray | None
    raw_prediction: np.ndarray | None
    context_prediction: np.ndarray | None
    update_score: np.ndarray | None
    update_scale: float | None

    def __repr__(self):
        return "<PrivateF6Prepared withheld>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right):
    require(type(left) is type(right) is PrivatePrepared)
    return (left.population == right.population
            and left.status == right.status and left.reason == right.reason
            and left.original_size == right.original_size
            and left.frame_binding == right.frame_binding
            and left.input_digest == right.input_digest
            and left.effect_precheck_reason == right.effect_precheck_reason
            and left.update_scale == right.update_scale
            and all((a is None and b is None) or _same(a, b)
                    for a, b in zip((left.test_index, left.context,
                                     left.clinical_prediction,
                                     left.combined_prediction,
                                     left.raw_prediction,
                                     left.context_prediction,
                                     left.update_score),
                                    (right.test_index, right.context,
                                     right.clinical_prediction,
                                     right.combined_prediction,
                                     right.raw_prediction,
                                     right.context_prediction,
                                     right.update_score))))


def _closed_prepared(name, reason, n, binding, digest):
    require(name in POPULATIONS and reason in REASONS)
    return PrivatePrepared(name, "unsupported", reason, n, binding, digest,
                           None,
                           None, None, None, None, None, None, None, None)


def _input_digest(items):
    digest = hashlib.sha256()
    for name, value in items:
        require(type(name) is str and type(value) is np.ndarray
                and value.dtype.kind != "O")
        contiguous = np.ascontiguousarray(value)
        digest.update(name.encode())
        digest.update(contiguous.dtype.str.encode())
        digest.update(repr(contiguous.shape).encode())
        digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _validate_inputs(name, clinical_state, combined_state, raw_values,
                     raw_observed, context, folds, eligible, discovery_cv,
                     clinical_available, combined_available,
                     clinical_binding, combined_binding):
    require(name in POPULATIONS and type(clinical_binding) is str
            and type(combined_binding) is str
            and len(clinical_binding) == 64 and clinical_binding == combined_binding
            and all(ch in "0123456789abcdef" for ch in clinical_binding))
    require(type(clinical_state) is type(combined_state) is np.ndarray
            and clinical_state.dtype == combined_state.dtype == np.float64
            and clinical_state.ndim == combined_state.ndim == 2
            and clinical_state.shape == combined_state.shape
            and clinical_state.shape[1] == 192)
    n = len(clinical_state)
    require(n > 0 and type(raw_values) is type(raw_observed) is np.ndarray
            and raw_values.dtype == np.float64 and raw_observed.dtype == bool
            and raw_values.shape == raw_observed.shape == (n, 43)
            and type(context) is np.ndarray and context.dtype == np.float64
            and context.ndim == 2 and context.shape[0] == n
            and context.shape[1] > 0)
    for item in (folds, eligible, discovery_cv, clinical_available,
                 combined_available):
        require(type(item) is np.ndarray and item.shape == (n,))
    require(folds.dtype.kind in "iu" and np.isin(folds, range(5)).all()
            and eligible.dtype == clinical_available.dtype ==
                combined_available.dtype == bool
            and discovery_cv.dtype == np.float64
            and np.all(~eligible | (clinical_available & combined_available)))
    train = eligible & (folds <= 2)
    require(np.isfinite(discovery_cv[train]).all()
            and (discovery_cv[train] >= 0).all()
            and np.isnan(discovery_cv[~train]).all()
            and np.isfinite(clinical_state[eligible]).all()
            and np.isfinite(combined_state[eligible]).all()
            and np.isfinite(context[eligible]).all()
            and np.isfinite(raw_values[eligible[:, None] & raw_observed]).all())
    return n, train


def _standardize(values, train):
    center = np.mean(values[train], axis=0)
    scale = np.std(values[train], axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    result = (values - center) / scale
    require(np.isfinite(result).all())
    return result


def _raw_features(values, observed, train):
    medians = np.zeros(values.shape[1], np.float64)
    for j in range(values.shape[1]):
        seen = train & observed[:, j]
        if seen.any():
            medians[j] = float(np.median(values[seen, j]))
    filled = np.where(observed, values, medians[None, :])
    require(np.isfinite(filled).all())
    return np.column_stack((_standardize(filled, train),
                            observed.astype(np.float64)))


def prepare_population(name, clinical_state, combined_state, raw_values,
                       raw_observed, context, folds, eligible, discovery_cv,
                       clinical_available, combined_available,
                       clinical_binding, combined_binding):
    """Fit matched readouts on discovery targets and scale without outcomes."""
    n, train = _validate_inputs(
        name, clinical_state, combined_state, raw_values, raw_observed,
        context, folds, eligible, discovery_cv, clinical_available,
        combined_available, clinical_binding, combined_binding)
    digest = _input_digest((
        ("clinical_state", clinical_state), ("combined_state", combined_state),
        ("raw_values", raw_values), ("raw_observed", raw_observed),
        ("context", context), ("folds", folds), ("eligible", eligible),
        ("discovery_cv", discovery_cv),
        ("clinical_available", clinical_available),
        ("combined_available", combined_available)))
    scale = eligible & (folds == 3)
    test = eligible & (folds == 4)
    if (int(train.sum()) < 80 or int(scale.sum()) < 40
            or int(test.sum()) < 40
            or any(int(np.count_nonzero(train & (folds == j))) < 10
                   for j in range(3))):
        return _closed_prepared(name, "role_support", n, clinical_binding,
                                digest)
    selected = eligible
    local_train = train[selected]
    local_scale = scale[selected]
    local_test = test[selected]
    context_scaled = _standardize(context[selected], local_train)
    clinical_scaled = _standardize(clinical_state[selected], local_train)
    combined_scaled = _standardize(combined_state[selected], local_train)
    raw = _raw_features(raw_values[selected], raw_observed[selected],
                        local_train)
    y = discovery_cv[train]
    designs = (
        context_scaled,
        np.column_stack((context_scaled, clinical_scaled)),
        np.column_stack((context_scaled, combined_scaled)),
        np.column_stack((context_scaled, raw)),
    )
    try:
        predictions = []
        for design in designs:
            fit = Ridge(alpha=ALPHA, fit_intercept=True).fit(
                design[local_train], y)
            predictions.append(np.asarray(fit.predict(design), np.float64))
    except (KeyboardInterrupt, SystemExit, MemoryError):
        raise
    except Exception:
        return _closed_prepared(name, "readout_fit", n, clinical_binding,
                                digest)
    require(all(p.shape == (int(selected.sum()),)
                and np.isfinite(p).all() for p in predictions))
    context_pred, clinical_pred, combined_pred, raw_pred = predictions
    update = combined_pred - clinical_pred
    update_scale = float(np.std(update[local_scale]))
    precision = np.finfo(np.float64).eps * max(
        1.0, float(np.max(np.abs(update))))
    effect_reason = None
    if not math.isfinite(update_scale) or update_scale <= precision:
        effect_reason = "retinal_update_scale"
        score = None
        update_scale = None
    else:
        score = update[local_test] / update_scale
    nuisance = np.column_stack((np.ones(int(test.sum())),
                                context_scaled[local_test],
                                clinical_pred[local_test]))
    if effect_reason is None:
        effect_reason = d12._rank_support(nuisance, score)
        require(effect_reason is None or effect_reason in
                ("score_rank", "residual_df"))
    return PrivatePrepared(
        name, "supported", None, n, clinical_binding, digest, effect_reason,
        _private(np.flatnonzero(test), np.int64), _private(nuisance),
        _private(clinical_pred[local_test]),
        _private(combined_pred[local_test]), _private(raw_pred[local_test]),
        _private(context_pred[local_test]),
        None if score is None else _private(score), update_scale)


def _closed_report(name, reason):
    require(name in POPULATIONS and reason in REASONS)
    return {"schema": SCHEMA, "population": name, "status": "unsupported",
            "reason": reason, "effect_family_size": EFFECT_FAMILY,
            "paired_mse_family_size": PAIRED_MSE_FAMILY,
            "retinal_update_scale_cv_points": None,
            "clinical_effect": _effect_record("unsupported", reason),
            "paired_errors": _paired_record("unsupported", reason),
            **FLAGS}


def _effect_record(status, reason, estimate=None, interval=None,
                   valid_draws=None):
    return {"status": status, "reason": reason,
            "cv_points_per_scale_sd": estimate,
            "bonferroni2_ci95_cv_points": interval,
            "valid_bootstrap_draws_floor100": valid_draws}


def _paired_record(status, reason, clinical=None, clinical_ci=None,
                   raw=None, raw_ci=None, valid_draws=None):
    return {"status": status, "reason": reason,
            "clinical_minus_combined_cv_points_squared": clinical,
            "clinical_minus_combined_bonferroni4_ci95": clinical_ci,
            "raw_minus_combined_cv_points_squared": raw,
            "raw_minus_combined_bonferroni4_ci95": raw_ci,
            "valid_bootstrap_draws_floor100": valid_draws}


def _interval(draws, family_size):
    tail = .05 / (2 * family_size)
    return [float(value) for value in np.quantile(
        np.asarray(draws, dtype=np.float64), (tail, 1-tail))]


def _analyze(prepared, fold4_cv, *, draws, min_valid):
    require(type(prepared) is PrivatePrepared
            and type(fold4_cv) is np.ndarray
            and fold4_cv.dtype == np.float64
            and fold4_cv.shape == (prepared.original_size,)
            and type(draws) is int and type(min_valid) is int
            and 0 < min_valid <= draws)
    if prepared.status != "supported":
        require(np.isnan(fold4_cv).all())
        return _closed_report(prepared.population, prepared.reason)
    outside = np.ones(prepared.original_size, bool)
    outside[prepared.test_index] = False
    require(np.isnan(fold4_cv[outside]).all()
            and np.isfinite(fold4_cv[prepared.test_index]).all()
            and (fold4_cv[prepared.test_index] >= 0).all())
    y = fold4_cv[prepared.test_index]
    effect_reason = prepared.effect_precheck_reason
    slope = None
    if effect_reason is None:
        slope = d12._slope(prepared.context, prepared.update_score, y)
        if slope is None:
            effect_reason = "primary_fit"
    error_clinical = (y - prepared.clinical_prediction)**2
    error_combined = (y - prepared.combined_prediction)**2
    error_raw = (y - prepared.raw_prediction)**2
    difference_clinical = error_clinical - error_combined
    difference_raw = error_raw - error_combined
    paired_ok = bool(np.isfinite(difference_clinical).all()
                     and np.isfinite(difference_raw).all())
    clinical_delta = (float(np.mean(difference_clinical))
                      if paired_ok else None)
    raw_delta = float(np.mean(difference_raw)) if paired_ok else None
    paired_ok = bool(paired_ok and math.isfinite(clinical_delta)
                     and math.isfinite(raw_delta))
    rng = np.random.default_rng(SEED)
    slope_draws, clinical_draws, raw_draws = [], [], []
    for _ in range(draws):
        indices = rng.integers(0, len(y), len(y))
        if slope is not None:
            beta = d14._bootstrap_beta(prepared.context[indices],
                                       prepared.update_score[indices],
                                       y[indices])
            if beta is not None:
                slope_draws.append(beta)
        if paired_ok:
            clinical = float(np.mean(difference_clinical[indices]))
            raw = float(np.mean(difference_raw[indices]))
            if math.isfinite(clinical) and math.isfinite(raw):
                clinical_draws.append(clinical)
                raw_draws.append(raw)
    if slope is not None and len(slope_draws) >= min_valid:
        effect = _effect_record(
            "supported", None, float(slope[0]),
            _interval(slope_draws, EFFECT_FAMILY),
            len(slope_draws)//100*100)
    else:
        effect = _effect_record(
            "unsupported", effect_reason or "bootstrap_validity")
    if paired_ok and len(clinical_draws) >= min_valid:
        paired = _paired_record(
            "supported", None, clinical_delta,
            _interval(clinical_draws, PAIRED_MSE_FAMILY), raw_delta,
            _interval(raw_draws, PAIRED_MSE_FAMILY),
            len(clinical_draws)//100*100)
    else:
        paired = _paired_record(
            "unsupported", "paired_error_bootstrap_validity" if paired_ok
            else "paired_error_fit")
    both = effect["status"] == paired["status"] == "supported"
    neither = effect["status"] == paired["status"] == "unsupported"
    report = {
        "schema": SCHEMA, "population": prepared.population,
        "status": "supported" if both else "unsupported" if neither else "partial",
        "reason": None,
        "effect_family_size": EFFECT_FAMILY,
        "paired_mse_family_size": PAIRED_MSE_FAMILY,
        "retinal_update_scale_cv_points": prepared.update_scale,
        "clinical_effect": effect, "paired_errors": paired,
        **FLAGS,
    }
    validate_report(report)
    return report


def analyze_population(prepared, fold4_cv):
    """Read fold-four CV only after every readout and score is fixed."""
    return _analyze(prepared, fold4_cv, draws=DRAW_COUNT,
                    min_valid=MIN_VALID)


def validate_report(report):
    require(type(report) is dict and report.get("schema") == SCHEMA
            and report.get("population") in POPULATIONS
            and report.get("effect_family_size") == EFFECT_FAMILY
            and report.get("paired_mse_family_size") == PAIRED_MSE_FAMILY
            and all(report.get(key) is value for key, value in FLAGS.items()))
    require(set(report) == set(_closed_report(report["population"],
                                              "role_support")))
    effect = report["clinical_effect"]
    paired = report["paired_errors"]
    require(type(effect) is dict and set(effect) == set(_effect_record(
        "unsupported", "role_support"))
        and type(paired) is dict and set(paired) == set(_paired_record(
            "unsupported", "role_support")))
    _validate_component(effect, ("cv_points_per_scale_sd",
                                 "bonferroni2_ci95_cv_points"))
    _validate_component(paired, (
        "clinical_minus_combined_cv_points_squared",
        "clinical_minus_combined_bonferroni4_ci95",
        "raw_minus_combined_cv_points_squared",
        "raw_minus_combined_bonferroni4_ci95"))
    both = effect["status"] == paired["status"] == "supported"
    neither = effect["status"] == paired["status"] == "unsupported"
    expected_status = "supported" if both else "unsupported" if neither else "partial"
    require(report["status"] == expected_status)
    if report["reason"] is not None:
        require(report["status"] == "unsupported"
                and report["reason"] in ("role_support", "readout_fit")
                and effect["reason"] == paired["reason"] == report["reason"]
                and report["retinal_update_scale_cv_points"] is None)
    else:
        scale = report["retinal_update_scale_cv_points"]
        require(scale is None or
                (type(scale) is float and math.isfinite(scale) and scale > 0))
        if effect["status"] == "supported":
            require(scale is not None)
    return True


def _validate_component(item, numerical):
    require(item["status"] in ("supported", "unsupported"))
    if item["status"] == "unsupported":
        require(item["reason"] in REASONS
                and all(item[key] is None for key in numerical)
                and item["valid_bootstrap_draws_floor100"] is None)
        return
    require(item["reason"] is None)
    for key in numerical:
        value = item[key]
        if "ci95" in key:
            require(type(value) is list and len(value) == 2
                    and all(type(number) is float and math.isfinite(number)
                            for number in value)
                    and value[0] <= value[1])
        else:
            require(type(value) is float and math.isfinite(value))
    count = item["valid_bootstrap_draws_floor100"]
    require(type(count) is int and count >= MIN_VALID//100*100
            and count <= DRAW_COUNT and count % 100 == 0)


def combine_family(obesity_report, type2_report):
    validate_report(obesity_report)
    validate_report(type2_report)
    require(obesity_report["population"] == POPULATIONS[0]
            and type2_report["population"] == POPULATIONS[1])
    result = {"schema": "bran-retinal-glycemic-discordance-f6-family-v1",
              "effect_family_size": EFFECT_FAMILY,
              "paired_mse_family_size": PAIRED_MSE_FAMILY,
              "populations": {POPULATIONS[0]: copy.deepcopy(obesity_report),
                              POPULATIONS[1]: copy.deepcopy(type2_report)},
              "source_qualified_by_kernel": False}
    validate_family(result)
    return result


def validate_family(report):
    require(type(report) is dict and set(report) == {
        "schema", "effect_family_size", "paired_mse_family_size",
        "populations", "source_qualified_by_kernel"}
        and report["schema"] ==
            "bran-retinal-glycemic-discordance-f6-family-v1"
        and report["effect_family_size"] == EFFECT_FAMILY
        and report["paired_mse_family_size"] == PAIRED_MSE_FAMILY
        and report["source_qualified_by_kernel"] is False
        and type(report["populations"]) is dict
        and set(report["populations"]) == set(POPULATIONS))
    for name in POPULATIONS:
        item = report["populations"][name]
        validate_report(item)
        require(item["population"] == name)
    return True


__all__ = ["SCHEMA", "ALPHA", "DRAW_COUNT", "MIN_VALID", "SEED",
           "PrivatePrepared", "prepare_population", "analyze_population",
           "private_equal", "validate_report", "combine_family",
           "validate_family"]
