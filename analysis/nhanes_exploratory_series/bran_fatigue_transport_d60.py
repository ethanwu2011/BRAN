"""Replay of the unchanged D50 discovery readout on later cycles.

This module fits only the original cycle-D recipe. Its immutable private fit
object can then score another cycle without target input, feature selection,
scaling updates, or model fitting in that cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

import numpy as np
from sklearn.linear_model import Ridge

import bran_platelet_course_d12 as d12


ERROR = "bran_fatigue_transport_d60_invalid"
SCHEMA = "bran-fatigue-transport-d60-v1"
ALPHA = 100.0
MIN_DISCOVERY = 200
COMPANION_KNOTS = (0.0, 12.0, 24.0)


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _private(value, dtype=None):
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _same_array(left, right):
    return (type(left) is np.ndarray and type(right) is np.ndarray
            and left.dtype == right.dtype and left.shape == right.shape
            and left.tobytes(order="C") == right.tobytes(order="C"))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD50FrozenReadout:
    schema: str
    context_knots: np.ndarray
    context_active: np.ndarray
    context_mean: np.ndarray
    context_scale: np.ndarray
    state_active: np.ndarray
    state_mean: np.ndarray
    state_scale: np.ndarray
    context_coef: np.ndarray
    context_intercept: float
    augmented_coef: np.ndarray
    augmented_intercept: float
    nuisance_context_columns: np.ndarray
    score_scale: float
    alpha: float

    def __repr__(self):
        return "<PrivateD50FrozenReadout withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD50Projection:
    context_prediction: np.ndarray
    augmented_prediction: np.ndarray
    score: np.ndarray
    nuisance: np.ndarray

    def __repr__(self):
        return "<PrivateD50Projection withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _validate_inputs(companion, hemoglobin, bmi, age_bound, age_censored,
                     sex, observed_fraction, state192, weights=None,
                     discovery_target=None):
    vectors = (companion, hemoglobin, bmi, age_bound, observed_fraction)
    require(all(type(value) is np.ndarray and value.dtype == np.dtype(np.float64)
                and value.ndim == 1 for value in vectors))
    n = len(companion)
    require(n > 0 and all(value.shape == (n,) for value in vectors)
            and type(age_censored) is np.ndarray
            and age_censored.dtype == np.dtype(bool)
            and age_censored.shape == (n,)
            and type(sex) is np.ndarray and sex.shape == (n,)
            and sex.dtype.kind in "iu"
            and type(state192) is np.ndarray
            and state192.dtype == np.dtype(np.float64)
            and state192.shape == (n, 192))
    require(np.isfinite(companion).all()
            and np.isin(companion, np.arange(25)).all()
            and np.isfinite(hemoglobin).all() and (hemoglobin > 0).all()
            and np.isfinite(bmi).all() and (bmi > 0).all()
            and np.isfinite(age_bound).all() and (age_bound >= 18).all()
            and np.isin(sex, (1, 2)).all()
            and np.isfinite(observed_fraction).all()
            and (observed_fraction >= 0).all()
            and (observed_fraction <= 1).all()
            and np.isfinite(state192).all())
    if weights is not None:
        require(type(weights) is np.ndarray
                and weights.dtype == np.dtype(np.float64)
                and weights.shape == (n,) and np.isfinite(weights).all()
                and (weights > 0).all())
    if discovery_target is not None:
        require(type(discovery_target) is np.ndarray
                and discovery_target.dtype == np.dtype(np.float64)
                and discovery_target.shape == (n,)
                and np.isfinite(discovery_target).all()
                and np.isin(discovery_target, (0., 1., 2., 3.)).all())
    return n


def _context(companion, hemoglobin, bmi, age_bound, age_censored,
             sex, observed_fraction, knots):
    return np.column_stack((
        d12._spline(companion, COMPANION_KNOTS),
        d12._spline(hemoglobin, knots[:3]),
        d12._spline(bmi, knots[3:]),
        age_bound,
        age_censored.astype(np.float64),
        (sex == 2).astype(np.float64),
        observed_fraction,
    )).astype(np.float64, copy=False)


def _fit_scale(values, weights):
    require(values.ndim == 2 and np.isfinite(values).all()
            and weights.shape == (len(values),))
    active = np.ptp(values, axis=0) != 0
    require(active.any())
    kept = values[:, active]
    mean = np.average(kept, axis=0, weights=weights)
    variance = np.average((kept - mean) ** 2, axis=0, weights=weights)
    require(np.isfinite(mean).all() and np.isfinite(variance).all()
            and (variance > 0).all())
    scale = np.sqrt(variance)
    scaled = (kept - mean) / scale
    require(np.isfinite(scaled).all())
    return active, mean, scale, scaled


def _scale(values, active, mean, scale):
    require(values.ndim == 2 and values.shape[1] == len(active)
            and np.isfinite(values).all()
            and int(active.sum()) == len(mean) == len(scale))
    scaled = (values[:, active] - mean) / scale
    require(np.isfinite(scaled).all())
    return scaled


def _fit_ridge(values, target, weights):
    fit = Ridge(alpha=ALPHA, fit_intercept=True)
    fit.fit(values, target,
            sample_weight=weights / float(np.mean(weights)))
    coef = np.asarray(fit.coef_, dtype=np.float64)
    intercept = float(np.asarray(fit.intercept_))
    require(coef.ndim == 1 and coef.shape == (values.shape[1],)
            and np.isfinite(coef).all() and math.isfinite(intercept))
    return coef, intercept


def _predict(values, coef, intercept):
    # sklearn LinearModel.predict uses safe_sparse_dot with coef shaped as
    # (n_targets, n_features), so preserve its two-dimensional dot path.
    prediction = np.asarray((values @ coef[:, None]).reshape(-1) + intercept,
                            dtype=np.float64)
    require(prediction.shape == (len(values),) and np.isfinite(prediction).all())
    return prediction


def _nuisance_columns(scaled_context, weights):
    chosen = []
    root = np.sqrt(weights)
    current = int(np.linalg.matrix_rank(root[:, None]))
    for column in range(scaled_context.shape[1]):
        candidate = np.column_stack((
            np.ones(len(scaled_context), dtype=np.float64),
            scaled_context[:, chosen + [column]],
        ))
        rank = int(np.linalg.matrix_rank(candidate * root[:, None]))
        if rank > current:
            chosen.append(column)
            current = rank
    require(chosen)
    return np.asarray(chosen, dtype=np.int64)


def _nuisance(scaled_context, selected):
    return np.column_stack((
        np.ones(len(scaled_context), dtype=np.float64),
        scaled_context[:, selected],
    ))


def fit_original_D_recipe(companion, hemoglobin, bmi, age_bound,
                          age_censored, sex, observed_fraction, weights,
                          state192, discovery_target):
    """Fit the deterministic original D50 Ridge recipe on D rows only.

    The caller must verify and select the original D discovery domain.
    This function has no cycle-E or cycle-F input and cannot use their targets.
    """
    try:
        n = _validate_inputs(companion, hemoglobin, bmi, age_bound,
                             age_censored, sex, observed_fraction, state192,
                             weights, discovery_target)
        require(n >= MIN_DISCOVERY)
        knots = np.concatenate((
            np.quantile(hemoglobin, (.1, .5, .9)),
            np.quantile(bmi, (.1, .5, .9)),
        )).astype(np.float64)
        require(knots.shape == (6,) and np.isfinite(knots).all()
                and np.all(np.diff(knots[:3]) > 0)
                and np.all(np.diff(knots[3:]) > 0))
        context = _context(companion, hemoglobin, bmi, age_bound,
                           age_censored, sex, observed_fraction, knots)
        context_active, context_mean, context_scale, scaled_context = (
            _fit_scale(context, weights))
        state_active, state_mean, state_scale, scaled_state = _fit_scale(
            state192, weights)
        context_coef, context_intercept = _fit_ridge(
            scaled_context, discovery_target, weights)
        augmented_coef, augmented_intercept = _fit_ridge(
            np.column_stack((scaled_context, scaled_state)),
            discovery_target, weights)
        context_d = _predict(scaled_context, context_coef, context_intercept)
        augmented_d = _predict(
            np.column_stack((scaled_context, scaled_state)),
            augmented_coef, augmented_intercept)
        difference = augmented_d - context_d
        center = float(np.average(difference, weights=weights))
        score_scale = math.sqrt(float(np.average(
            (difference - center) ** 2, weights=weights)))
        require(math.isfinite(score_scale) and score_scale > 0)
        nuisance_columns = _nuisance_columns(scaled_context, weights)
        result = PrivateD50FrozenReadout(
            SCHEMA,
            _private(knots, np.float64),
            _private(context_active, bool),
            _private(context_mean, np.float64),
            _private(context_scale, np.float64),
            _private(state_active, bool),
            _private(state_mean, np.float64),
            _private(state_scale, np.float64),
            _private(context_coef, np.float64),
            context_intercept,
            _private(augmented_coef, np.float64),
            augmented_intercept,
            _private(nuisance_columns, np.int64),
            score_scale,
            ALPHA,
        )
        validate_fit(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def apply_frozen(fit, companion, hemoglobin, bmi, age_bound,
                 age_censored, sex, observed_fraction, state192):
    """Apply a D-fitted readout without targets, fitting, or selection."""
    try:
        require(type(fit) is PrivateD50FrozenReadout)
        n = _validate_inputs(companion, hemoglobin, bmi, age_bound,
                             age_censored, sex, observed_fraction, state192)
        validate_fit(fit)
        context = _context(companion, hemoglobin, bmi, age_bound,
                           age_censored, sex, observed_fraction,
                           fit.context_knots)
        scaled_context = _scale(context, fit.context_active,
                                fit.context_mean, fit.context_scale)
        scaled_state = _scale(state192, fit.state_active,
                              fit.state_mean, fit.state_scale)
        augmented = np.column_stack((scaled_context, scaled_state))
        context_prediction = _predict(
            scaled_context, fit.context_coef, fit.context_intercept)
        augmented_prediction = _predict(
            augmented, fit.augmented_coef, fit.augmented_intercept)
        score = (augmented_prediction - context_prediction) / fit.score_scale
        nuisance = _nuisance(scaled_context, fit.nuisance_context_columns)
        result = PrivateD50Projection(
            _private(context_prediction, np.float64),
            _private(augmented_prediction, np.float64),
            _private(score, np.float64),
            _private(nuisance, np.float64),
        )
        validate_projection(result, n)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_fit(value):
    require(type(value) is PrivateD50FrozenReadout
            and value.schema == SCHEMA and value.alpha == ALPHA
            and type(value.context_knots) is np.ndarray
            and value.context_knots.shape == (6,)
            and value.context_knots.dtype == np.dtype(np.float64)
            and np.isfinite(value.context_knots).all()
            and np.all(np.diff(value.context_knots[:3]) > 0)
            and np.all(np.diff(value.context_knots[3:]) > 0)
            and type(value.context_active) is np.ndarray
            and value.context_active.dtype == np.dtype(bool)
            and value.context_active.ndim == 1 and value.context_active.any()
            and type(value.context_mean) is np.ndarray
            and value.context_mean.dtype == np.dtype(np.float64)
            and value.context_mean.shape == (int(value.context_active.sum()),)
            and np.isfinite(value.context_mean).all()
            and type(value.context_scale) is np.ndarray
            and value.context_scale.dtype == np.dtype(np.float64)
            and value.context_scale.shape == value.context_mean.shape
            and np.isfinite(value.context_scale).all()
            and (value.context_scale > 0).all()
            and type(value.state_active) is np.ndarray
            and value.state_active.dtype == np.dtype(bool)
            and value.state_active.shape == (192,) and value.state_active.any()
            and type(value.state_mean) is np.ndarray
            and value.state_mean.dtype == np.dtype(np.float64)
            and value.state_mean.shape == (int(value.state_active.sum()),)
            and np.isfinite(value.state_mean).all()
            and type(value.state_scale) is np.ndarray
            and value.state_scale.dtype == np.dtype(np.float64)
            and value.state_scale.shape == value.state_mean.shape
            and np.isfinite(value.state_scale).all()
            and (value.state_scale > 0).all()
            and type(value.context_coef) is np.ndarray
            and value.context_coef.dtype == np.dtype(np.float64)
            and value.context_coef.shape == value.context_mean.shape
            and np.isfinite(value.context_coef).all()
            and math.isfinite(value.context_intercept)
            and type(value.augmented_coef) is np.ndarray
            and value.augmented_coef.dtype == np.dtype(np.float64)
            and value.augmented_coef.shape == (
                len(value.context_mean) + len(value.state_mean),)
            and np.isfinite(value.augmented_coef).all()
            and math.isfinite(value.augmented_intercept)
            and type(value.nuisance_context_columns) is np.ndarray
            and value.nuisance_context_columns.dtype == np.dtype(np.int64)
            and value.nuisance_context_columns.ndim == 1
            and len(value.nuisance_context_columns) > 0
            and np.all(value.nuisance_context_columns >= 0)
            and np.all(value.nuisance_context_columns < len(value.context_mean))
            and len(np.unique(value.nuisance_context_columns))
            == len(value.nuisance_context_columns)
            and type(value.score_scale) is float
            and math.isfinite(value.score_scale) and value.score_scale > 0)
    for field in fields(value):
        item = getattr(value, field.name)
        if type(item) is np.ndarray:
            require(not item.flags.writeable
                    and type(item.base) is np.ndarray
                    and not item.base.flags.writeable)


def validate_projection(value, n=None):
    require(type(value) is PrivateD50Projection)
    if n is None:
        n = len(value.score)
    require(type(n) is int and n > 0)
    for item in (value.context_prediction, value.augmented_prediction,
                 value.score):
        require(type(item) is np.ndarray and item.dtype == np.dtype(np.float64)
                and item.shape == (n,) and np.isfinite(item).all()
                and not item.flags.writeable)
    require(type(value.nuisance) is np.ndarray
            and value.nuisance.dtype == np.dtype(np.float64)
            and value.nuisance.ndim == 2 and value.nuisance.shape[0] == n
            and value.nuisance.shape[1] >= 2
            and np.isfinite(value.nuisance).all()
            and np.array_equal(value.nuisance[:, 0], np.ones(n))
            and not value.nuisance.flags.writeable)


def private_equal(left, right):
    if type(left) is not PrivateD50FrozenReadout or type(right) is not PrivateD50FrozenReadout:
        return False
    try:
        validate_fit(left)
        validate_fit(right)
        return all(
            (_same_array(getattr(left, field.name), getattr(right, field.name))
             if type(getattr(left, field.name)) is np.ndarray
             else getattr(left, field.name) == getattr(right, field.name))
            for field in fields(left))
    except Exception:
        return False


def projection_equal(left, right):
    if type(left) is not PrivateD50Projection or type(right) is not PrivateD50Projection:
        return False
    try:
        validate_projection(left)
        validate_projection(right)
        return all(_same_array(getattr(left, name), getattr(right, name))
                   for name in ("context_prediction", "augmented_prediction",
                                "score", "nuisance"))
    except Exception:
        return False
