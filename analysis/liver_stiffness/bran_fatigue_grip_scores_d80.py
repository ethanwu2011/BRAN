"""Rebuild the fixed D50 fatigue readouts from cycle D only.

The caller supplies aligned discovery and held-out rows. Only discovery
targets are accepted. All scaling, missing-value fills, Ridge fits, and score
standard deviations are derived from discovery rows. This module reads no
files and does not estimate an association.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

import numpy as np

import bran_nhanes_fatigue_effect_d50 as d50


ERROR = "bran_fatigue_grip_scores_d80_invalid"
SCALE_UNAVAILABLE = "bran_fatigue_grip_scores_d80_scale_unavailable"
SCHEMA = "bran-fatigue-grip-scores-d80-v1"
ARMS = ("context", "context_plus_state", "context_plus_raw")
RAW_WIDTH = 43
STATE_WIDTH = 192
MIN_DISCOVERY = 200


class ScoreScaleUnavailable(ValueError):
    """A fitted original-D score has exactly zero weighted variation."""


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def _private(value, dtype=None):
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _same_array(left, right):
    return (type(left) is np.ndarray and type(right) is np.ndarray
            and left.dtype == right.dtype and left.shape == right.shape
            and left.tobytes(order="C") == right.tobytes(order="C"))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD80GripScores:
    schema: str
    original_size: int
    discovery_index: np.ndarray
    heldout_index: np.ndarray
    context_knots: np.ndarray
    context_active: np.ndarray
    context_mean: np.ndarray
    context_scale: np.ndarray
    state_active: np.ndarray
    state_mean: np.ndarray
    state_scale: np.ndarray
    raw_median: np.ndarray
    raw_active: np.ndarray
    raw_mean: np.ndarray
    raw_scale: np.ndarray
    context_coef: np.ndarray
    context_intercept: float
    bran_coef: np.ndarray
    bran_intercept: float
    raw_coef: np.ndarray
    raw_intercept: float
    nuisance_context_columns: np.ndarray
    bran_score_sd: float
    raw_score_sd: float
    predictions: np.ndarray
    bran_score: np.ndarray
    raw_score: np.ndarray
    nuisance: np.ndarray

    def __repr__(self):
        return "<PrivateD80GripScores withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _validate_inputs(frame, companion, hemoglobin, bmi, age_bound,
                     age_censored, sex, observed_fraction, weights,
                     discovery, heldout, raw_values, raw_observed,
                     discovery_target):
    require(type(discovery) is np.ndarray and discovery.dtype == np.dtype(bool)
            and discovery.ndim == 1)
    n = len(discovery)
    require(n > 0 and type(heldout) is np.ndarray
            and heldout.dtype == np.dtype(bool) and heldout.shape == (n,)
            and not np.any(discovery & heldout)
            and discovery.any() and heldout.any())
    domain = discovery | heldout
    for value in (companion, hemoglobin, bmi, age_bound,
                  observed_fraction, weights, discovery_target):
        require(type(value) is np.ndarray
                and value.dtype == np.dtype(np.float64)
                and value.shape == (n,))
    require(type(age_censored) is np.ndarray
            and age_censored.dtype == np.dtype(bool)
            and age_censored.shape == (n,)
            and type(sex) is np.ndarray and sex.shape == (n,)
            and sex.dtype.kind in "iu")
    require(type(frame.state192) is np.ndarray
            and frame.state192.dtype == np.dtype(np.float64)
            and frame.state192.shape == (n, STATE_WIDTH)
            and type(frame.available) is np.ndarray
            and frame.available.dtype == np.dtype(bool)
            and frame.available.shape == (n,)
            and frame.available[domain].all())
    require(type(raw_values) is np.ndarray
            and raw_values.dtype == np.dtype(np.float64)
            and raw_values.shape == (n, RAW_WIDTH)
            and type(raw_observed) is np.ndarray
            and raw_observed.dtype == np.dtype(bool)
            and raw_observed.shape == raw_values.shape)
    require(np.isfinite(frame.state192[domain]).all()
            and np.isfinite(raw_values[domain[:, None] & raw_observed]).all()
            and np.isfinite(companion[domain]).all()
            and np.isin(companion[domain], np.arange(25)).all()
            and np.isfinite(hemoglobin[domain]).all()
            and (hemoglobin[domain] > 0).all()
            and np.isfinite(bmi[domain]).all() and (bmi[domain] > 0).all()
            and np.isfinite(age_bound[domain]).all()
            and (age_bound[domain] >= 18).all()
            and np.isin(sex[domain], (1, 2)).all()
            and np.isfinite(weights[domain]).all()
            and (weights[domain] > 0).all()
            and np.isfinite(observed_fraction[domain]).all()
            and (observed_fraction[domain] >= 0).all()
            and (observed_fraction[domain] <= 1).all()
            and np.array_equal(observed_fraction[domain],
                               raw_observed[domain].mean(axis=1)))
    require(int(discovery.sum()) >= MIN_DISCOVERY
            and np.isnan(discovery_target[~discovery]).all()
            and np.isfinite(discovery_target[discovery]).all()
            and np.isin(discovery_target[discovery], (0., 1., 2., 3.)).all())
    return n, domain


def prepare_grip_scores(frame, companion, hemoglobin, bmi, age_bound,
                        age_censored, sex, observed_fraction, weights,
                        discovery, heldout, raw_values, raw_observed,
                        discovery_target):
    """Fit the unchanged three D50 readouts on D and project held-out rows.

    `discovery_target` must contain only original D outcomes. This API has no
    held-out outcome argument. The returned scores are not centered, and each
    arm is divided by its own original-D weighted score standard deviation.
    """
    try:
        n, domain = _validate_inputs(
            frame, companion, hemoglobin, bmi, age_bound, age_censored, sex,
            observed_fraction, weights, discovery, heldout, raw_values,
            raw_observed, discovery_target)
        indices = np.flatnonzero(domain)
        local_discovery = discovery[indices]
        local_weights = weights[indices]
        local_target = discovery_target[indices]
        knots_h = np.quantile(hemoglobin[discovery], (.1, .5, .9))
        knots_b = np.quantile(bmi[discovery], (.1, .5, .9))
        require(np.all(np.diff(knots_h) > 0) and np.all(np.diff(knots_b) > 0))
        knots = np.concatenate((knots_h, knots_b)).astype(np.float64)
        context = np.column_stack((
            d50.d12._spline(companion[indices], d50.COMPANION_KNOTS),
            d50.d12._spline(hemoglobin[indices], knots_h),
            d50.d12._spline(bmi[indices], knots_b),
            age_bound[indices], age_censored[indices].astype(np.float64),
            (sex[indices] == 2).astype(np.float64),
            observed_fraction[indices],
        )).astype(np.float64, copy=False)
        scaled_context = d50._weighted_scale(
            local_discovery, context, local_weights)
        scaled_state = d50._weighted_scale(
            local_discovery, frame.state192[indices], local_weights)
        context_prediction = d50._fit_predict(
            scaled_context, local_target, local_weights, local_discovery)
        bran_prediction = d50._fit_predict(
            np.column_stack((scaled_context, scaled_state)), local_target,
            local_weights, local_discovery)

        filled_raw = d50._raw_matrix(raw_values[indices], raw_observed[indices],
                                     local_discovery, local_weights)
        raw_median = np.asarray([
            (d50._weighted_median(raw_values[indices][local_discovery
                                                     & raw_observed[indices, j], j],
                                  local_weights[local_discovery
                                                & raw_observed[indices, j]])
             if np.any(local_discovery & raw_observed[indices, j]) else 0.0)
            for j in range(RAW_WIDTH)
        ], dtype=np.float64)
        scaled_raw = d50._weighted_scale(
            local_discovery, filled_raw, local_weights)
        raw_prediction = d50._fit_predict(
            np.column_stack((scaled_context, scaled_raw)), local_target,
            local_weights, local_discovery)

        bran_difference = bran_prediction - context_prediction
        raw_difference = raw_prediction - context_prediction
        d_weights = local_weights[local_discovery]
        bran_sd = _weighted_sd(bran_difference[local_discovery], d_weights,
                               context_prediction[local_discovery],
                               bran_prediction[local_discovery])
        raw_sd = _weighted_sd(raw_difference[local_discovery], d_weights,
                              context_prediction[local_discovery],
                              raw_prediction[local_discovery])
        nuisance = d50._discovery_nuisance(
            scaled_context, local_discovery, local_weights)

        all_predictions = np.full((n, 3), np.nan, dtype=np.float64)
        all_bran = np.full(n, np.nan, dtype=np.float64)
        all_raw = np.full(n, np.nan, dtype=np.float64)
        all_nuisance = np.full((n, nuisance.shape[1]), np.nan, dtype=np.float64)
        all_predictions[indices] = np.column_stack((
            context_prediction, bran_prediction, raw_prediction))
        all_bran[indices] = bran_difference / bran_sd
        all_raw[indices] = raw_difference / raw_sd
        all_nuisance[indices] = nuisance

        # Save exact D-only scaling and fitted coefficients for audit and replay.
        context_active, context_mean, context_scale = _scale_details(
            context, discovery[indices], weights[indices])
        state_active, state_mean, state_scale = _scale_details(
            frame.state192[indices], local_discovery, local_weights)
        raw_active, raw_mean, raw_scale = _scale_details(
            filled_raw, local_discovery, local_weights)
        context_coef, context_intercept = _ridge_details(
            scaled_context, local_target, local_weights, local_discovery)
        bran_coef, bran_intercept = _ridge_details(
            np.column_stack((scaled_context, scaled_state)), local_target,
            local_weights, local_discovery)
        raw_coef, raw_intercept = _ridge_details(
            np.column_stack((scaled_context, scaled_raw)), local_target,
            local_weights, local_discovery)
        nuisance_columns = _nuisance_columns_from_matrix(
            scaled_context, local_discovery, local_weights)
        result = PrivateD80GripScores(
            SCHEMA, n, _private(np.flatnonzero(discovery), np.int64),
            _private(np.flatnonzero(heldout), np.int64), _private(knots),
            _private(context_active, bool), _private(context_mean),
            _private(context_scale), _private(state_active, bool),
            _private(state_mean), _private(state_scale), _private(raw_median),
            _private(raw_active, bool), _private(raw_mean), _private(raw_scale),
            _private(context_coef), context_intercept, _private(bran_coef),
            bran_intercept, _private(raw_coef), raw_intercept,
            _private(nuisance_columns, np.int64), bran_sd, raw_sd,
            _private(all_predictions), _private(all_bran), _private(all_raw),
            _private(all_nuisance))
        validate_prepared(result)
        return result
    except (KeyboardInterrupt, SystemExit, MemoryError, ScoreScaleUnavailable):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _weighted_sd(values, weights, context_prediction, arm_prediction):
    center = float(np.average(values, weights=weights))
    sd = math.sqrt(float(np.average((values - center) ** 2, weights=weights)))
    prediction_scale = max(1.0, float(np.max(np.abs(context_prediction))),
                           float(np.max(np.abs(arm_prediction))))
    require(math.isfinite(sd) and math.isfinite(prediction_scale))
    if sd <= 8.0 * np.finfo(np.float64).eps * prediction_scale:
        raise ScoreScaleUnavailable(SCALE_UNAVAILABLE) from None
    return sd


def _scale_details(values, discovery, weights):
    active = np.ptp(values[discovery], axis=0) != 0
    kept = values[:, active]
    mean = np.average(kept[discovery], axis=0, weights=weights[discovery])
    variance = np.average((kept[discovery] - mean) ** 2, axis=0,
                          weights=weights[discovery])
    require(np.isfinite(mean).all() and np.isfinite(variance).all()
            and (variance > 0).all())
    return active, mean, np.sqrt(variance)


def _ridge_details(values, target, weights, discovery):
    from sklearn.linear_model import Ridge

    model = Ridge(alpha=d50.ALPHA, fit_intercept=True)
    model.fit(values[discovery], target[discovery],
              sample_weight=weights[discovery] / np.mean(weights[discovery]))
    coef = np.asarray(model.coef_, dtype=np.float64)
    intercept = float(np.asarray(model.intercept_))
    require(coef.shape == (values.shape[1],) and np.isfinite(coef).all()
            and math.isfinite(intercept))
    return coef, intercept


def _nuisance_columns_from_matrix(context, discovery, weights):
    chosen = []
    root = np.sqrt(weights[discovery])
    current = int(np.linalg.matrix_rank(root[:, None]))
    for column in range(context.shape[1]):
        candidate = np.column_stack((
            np.ones(int(discovery.sum()), dtype=np.float64),
            context[discovery][:, chosen + [column]],
        ))
        rank = int(np.linalg.matrix_rank(candidate * root[:, None]))
        if rank > current:
            chosen.append(column)
            current = rank
    require(chosen)
    return np.asarray(chosen, dtype=np.int64)


def validate_prepared(value):
    require(type(value) is PrivateD80GripScores and value.schema == SCHEMA
            and type(value.original_size) is int and value.original_size > 0
            and type(value.discovery_index) is np.ndarray
            and value.discovery_index.dtype == np.dtype(np.int64)
            and type(value.heldout_index) is np.ndarray
            and value.heldout_index.dtype == np.dtype(np.int64)
            and len(value.discovery_index) >= MIN_DISCOVERY
            and len(value.heldout_index) > 0
            and np.all(np.diff(value.discovery_index) > 0)
            and np.all(np.diff(value.heldout_index) > 0)
            and np.intersect1d(value.discovery_index, value.heldout_index).size == 0
            and value.discovery_index[-1] < value.original_size
            and value.heldout_index[-1] < value.original_size)
    for name in ("context_knots", "context_mean", "context_scale",
                 "state_mean", "state_scale", "raw_median", "raw_mean",
                 "raw_scale", "context_coef", "bran_coef", "raw_coef",
                 "predictions", "bran_score", "raw_score", "nuisance"):
        item = getattr(value, name)
        require(type(item) is np.ndarray and item.dtype == np.dtype(np.float64)
                and not item.flags.writeable)
    for name in ("context_active", "state_active", "raw_active"):
        item = getattr(value, name)
        require(type(item) is np.ndarray and item.dtype == np.dtype(bool)
                and not item.flags.writeable)
    require(value.context_knots.shape == (6,)
            and np.isfinite(value.context_knots).all()
            and value.context_active.ndim == value.state_active.ndim
            == value.raw_active.ndim == 1
            and value.context_mean.shape == value.context_scale.shape
            == (int(value.context_active.sum()),)
            and value.state_mean.shape == value.state_scale.shape
            == (int(value.state_active.sum()),)
            and value.raw_median.shape == (RAW_WIDTH,)
            and value.raw_mean.shape == value.raw_scale.shape
            == (int(value.raw_active.sum()),)
            and np.isfinite(value.context_mean).all()
            and np.isfinite(value.context_scale).all()
            and (value.context_scale > 0).all()
            and np.isfinite(value.state_mean).all()
            and np.isfinite(value.state_scale).all()
            and (value.state_scale > 0).all()
            and np.isfinite(value.raw_median).all()
            and np.isfinite(value.raw_mean).all()
            and np.isfinite(value.raw_scale).all()
            and (value.raw_scale > 0).all()
            and np.isfinite(value.context_coef).all()
            and np.isfinite(value.bran_coef).all()
            and np.isfinite(value.raw_coef).all()
            and type(value.context_intercept) is float
            and math.isfinite(value.context_intercept)
            and type(value.bran_intercept) is float
            and math.isfinite(value.bran_intercept)
            and type(value.raw_intercept) is float
            and math.isfinite(value.raw_intercept)
            and type(value.bran_score_sd) is float
            and math.isfinite(value.bran_score_sd) and value.bran_score_sd > 0
            and type(value.raw_score_sd) is float
            and math.isfinite(value.raw_score_sd) and value.raw_score_sd > 0
            and value.predictions.shape == (value.original_size, 3)
            and value.bran_score.shape == value.raw_score.shape
            == (value.original_size,)
            and value.nuisance.ndim == 2
            and value.nuisance.shape[0] == value.original_size
            and value.nuisance.shape[1] > 1
            and np.isfinite(value.predictions[np.r_[value.discovery_index,
                                                    value.heldout_index]]).all()
            and np.isfinite(value.bran_score[np.r_[value.discovery_index,
                                                   value.heldout_index]]).all()
            and np.isfinite(value.raw_score[np.r_[value.discovery_index,
                                                  value.heldout_index]]).all()
            and np.isfinite(value.nuisance[np.r_[value.discovery_index,
                                                 value.heldout_index]]).all()
            and np.isnan(value.predictions[~_membership(value.original_size,
                                                         value.discovery_index,
                                                         value.heldout_index)]).all()
            and np.isnan(value.bran_score[~_membership(value.original_size,
                                                        value.discovery_index,
                                                        value.heldout_index)]).all()
            and np.isnan(value.raw_score[~_membership(value.original_size,
                                                       value.discovery_index,
                                                       value.heldout_index)]).all()
            and np.isnan(value.nuisance[~_membership(value.original_size,
                                                      value.discovery_index,
                                                      value.heldout_index)]).all())
    for item in (getattr(value, field.name) for field in fields(value)):
        if type(item) is np.ndarray:
            require(not item.flags.writeable and type(item.base) is np.ndarray
                    and not item.base.flags.writeable)


def _membership(n, discovery_index, heldout_index):
    mask = np.zeros(n, dtype=bool)
    mask[discovery_index] = True
    mask[heldout_index] = True
    return mask


def private_equal(left, right):
    if type(left) is not PrivateD80GripScores or type(right) is not PrivateD80GripScores:
        return False
    try:
        validate_prepared(left)
        validate_prepared(right)
        return all((_same_array(getattr(left, item.name), getattr(right, item.name))
                    if type(getattr(left, item.name)) is np.ndarray
                    else getattr(left, item.name) == getattr(right, item.name))
                   for item in fields(left))
    except Exception:
        return False
