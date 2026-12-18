"""Fixed D112 logistic readouts over already prepared private arrays.

This module does no file, network, model-checkpoint or patient-data I/O.
Profile scores must come from the fixed glucose-erased BRAN and raw profile
routes. The evaluation mapping has no outcome key. This revision of
bran_ogtt_triage_readout_d112.py requires available CBC values to be positive
but allows available chemistry values to be zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from bran_clinical_chemistry_semantics_v1 import CHEMISTRY_FIELDS
from bran_clinical_semantics_v1 import CBC_FIELDS


ERROR = "bran_ogtt_triage_readout_d112_invalid"
SCHEMA = "bran-ogtt-triage-readout-d112-v1"
STRATEGIES = ("context", "bran", "raw_profile", "raw_full")
MIN_CYCLE_ROWS = 200
MIN_CLASS_ROWS = 50
LOGISTIC_C = 1.0
LOGISTIC_TOL = 1e-8
LOGISTIC_MAX_ITER = 2000

# This is the D2R field schema, extended by its two deferred enzyme fields.
# Field order is supplied with each input mapping and resolved by name.
LAB_FIELDS = (
    "hct", "hemoglobin", "mch", "mchc", "mcv", "plt", "rbc", "rdw",
    "wbc", "albumin", "bilirubin_total", "bun", "carbon_dioxide_total",
    "chloride", "creatinine", "glucose", "potassium", "protein_total",
    "sodium", "alt_got", "ast_got",
)
DEFERRED_FIELDS = ("glucose", "alt_got", "ast_got")
AVAILABLE_FIELDS = tuple(name for name in LAB_FIELDS if name not in DEFERRED_FIELDS)
_CBC_FIELD_SET = frozenset(CBC_FIELDS)
_CHEMISTRY_FIELD_SET = frozenset(CHEMISTRY_FIELDS)
LOG_FLOORS = {
    "hct": 1.0, "hemoglobin": 0.5, "mch": 1.0, "mchc": 1.0,
    "mcv": 1.0, "plt": 1.0, "rbc": 0.05, "rdw": 1.0,
    "wbc": 0.1, "albumin": 0.1, "bilirubin_total": 0.05,
    "bun": 0.5, "carbon_dioxide_total": 1.0, "chloride": 1.0,
    "creatinine": 0.05, "glucose": 5.0, "potassium": 0.5,
    "protein_total": 0.5, "sodium": 1.0,
}

CONTEXT_KEYS = frozenset({
    "age_spline4", "female", "race", "education", "pir", "smoking",
    "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2",
    "bran_score", "raw_score", "lab_values21", "lab_observed21",
    "lab_fields",
})
TRAIN_KEYS = CONTEXT_KEYS | frozenset({"cycle", "outcome", "weights"})
EVALUATION_KEYS = CONTEXT_KEYS


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _frozen(array: np.ndarray) -> np.ndarray:
    copied = np.array(array, copy=True, order="C")
    return np.frombuffer(copied.tobytes(), dtype=copied.dtype).reshape(copied.shape)


def _array(value: object, shape: tuple[int, ...], kinds: str) -> np.ndarray:
    _require(type(value) is np.ndarray and value.shape == shape
             and value.dtype.kind in kinds)
    return value


def _field_indices(field_names: object) -> dict[str, int]:
    _require(type(field_names) is tuple and len(field_names) == len(LAB_FIELDS)
             and all(type(name) is str for name in field_names)
             and len(set(field_names)) == len(LAB_FIELDS)
             and set(field_names) == set(LAB_FIELDS))
    return {name: field_names.index(name) for name in LAB_FIELDS}


def _validate_available_lab_values(
    values: np.ndarray, observed: np.ndarray, field_names: tuple[str, ...]
) -> None:
    _require(_CBC_FIELD_SET.isdisjoint(_CHEMISTRY_FIELD_SET)
             and _CBC_FIELD_SET | _CHEMISTRY_FIELD_SET == set(LAB_FIELDS))
    indices = _field_indices(field_names)
    for name in AVAILABLE_FIELDS:
        field_values = values[observed[:, indices[name]], indices[name]]
        _require(np.isfinite(field_values).all())
        if name in _CBC_FIELD_SET:
            _require(np.all(field_values > 0.0))
        else:
            _require(name in _CHEMISTRY_FIELD_SET and np.all(field_values >= 0.0))


def erase_glucose_and_deferred(
    lab_values21: np.ndarray,
    lab_observed21: np.ndarray,
    lab_fields: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return copied values and flags with glucose, ALT, and AST erased.

    Erased values become zero and their flags become false. Callers should use
    this output before computing either fixed profile score.
    """
    try:
        _field_indices(lab_fields)
        _require(type(lab_values21) is np.ndarray and lab_values21.ndim == 2
                 and lab_values21.shape[1] == len(LAB_FIELDS)
                 and lab_values21.dtype.kind in "fiu")
        _require(type(lab_observed21) is np.ndarray
                 and lab_observed21.shape == lab_values21.shape
                 and lab_observed21.dtype == np.dtype(bool)
                 and not np.isinf(lab_values21).any())
        values = np.array(lab_values21, dtype=np.float64, copy=True)
        observed = np.array(lab_observed21, dtype=bool, copy=True)
        ix = _field_indices(lab_fields)
        erased = [ix[name] for name in DEFERRED_FIELDS]
        values[:, erased] = 0.0
        observed[:, erased] = False
        return _frozen(values), _frozen(observed)
    except Exception:
        raise ValueError(ERROR) from None


def _validate_common(arrays: Mapping, *, training: bool) -> int:
    required = TRAIN_KEYS if training else EVALUATION_KEYS
    _require(isinstance(arrays, Mapping) and set(arrays) == required)
    fields = arrays["lab_fields"]
    _field_indices(fields)
    lab_values = arrays["lab_values21"]
    _require(type(lab_values) is np.ndarray and lab_values.ndim == 2
             and lab_values.dtype.kind in "fiu")
    n = len(lab_values)
    _require(n > 0 and lab_values.shape == (n, len(LAB_FIELDS))
             and not np.isinf(lab_values).any())
    observed = _array(arrays["lab_observed21"], (n, len(LAB_FIELDS)), "b")
    for name in ("female", "race", "education", "pir", "smoking"):
        _array(arrays[name], (n,), "iu")
    _array(arrays["age_spline4"], (n, 4), "f")
    for name in (
        "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2",
        "bran_score", "raw_score",
    ):
        _array(arrays[name], (n,), "f")
    for name in (
        "age_spline4", "fasting_glucose_mg_dl", "hba1c_percent",
        "bmi_kg_m2", "bran_score", "raw_score",
    ):
        _require(np.isfinite(arrays[name]).all())
    _require(np.all(arrays["fasting_glucose_mg_dl"] > 0)
             and np.all(arrays["hba1c_percent"] > 0)
             and np.all(arrays["bmi_kg_m2"] > 0))
    _require(np.isin(arrays["female"], (0, 1)).all()
             and np.isin(arrays["race"], (1, 2, 3, 4, 5)).all()
             and np.isin(arrays["education"], (0, 1, 2, 3)).all()
             and np.isin(arrays["pir"], (0, 1, 2, 3)).all()
             and np.isin(arrays["smoking"], (0, 1, 2, 3)).all())
    values, erased_mask = erase_glucose_and_deferred(lab_values, observed, fields)
    _validate_available_lab_values(values, erased_mask, fields)
    if training:
        cycle = arrays["cycle"]
        _require(type(cycle) is np.ndarray and cycle.ndim == 1
                 and cycle.shape == (n,) and cycle.dtype.kind == "U"
                 and np.isin(cycle, ("F", "G")).all())
        outcome = arrays["outcome"]
        _array(outcome, (n,), "biuf")
        _require(np.isfinite(outcome).all()
                 and np.isin(outcome, (0, 1)).all())
        weights = _array(arrays["weights"], (n,), "f")
        _require(np.isfinite(weights).all() and np.all(weights > 0))
    return n


def _equal_cycle_weights(cycle: np.ndarray, weights: np.ndarray) -> np.ndarray:
    n = len(cycle)
    result = np.zeros(n, dtype=np.float64)
    for code in ("F", "G"):
        take = cycle == code
        total = float(weights[take].sum())
        _require(bool(take.any()) and np.isfinite(total) and total > 0)
        result[take] = weights[take] * (n / 2.0) / total
    _require(np.isfinite(result).all() and np.all(result > 0))
    _require(np.isclose(result.mean(), 1.0, rtol=0.0, atol=1e-12))
    return result


def _train_support(train: Mapping) -> dict[str, bool]:
    cycle = train["cycle"]
    outcome = np.asarray(train["outcome"], dtype=np.int8)
    f_ok = int(np.count_nonzero(cycle == "F")) >= MIN_CYCLE_ROWS
    g_ok = int(np.count_nonzero(cycle == "G")) >= MIN_CYCLE_ROWS
    abnormal_ok = int(np.count_nonzero(outcome == 1)) >= MIN_CLASS_ROWS
    normal_ok = int(np.count_nonzero(outcome == 0)) >= MIN_CLASS_ROWS
    return {
        "f_cycle_min_200": bool(f_ok),
        "g_cycle_min_200": bool(g_ok),
        "abnormal_min_50": bool(abnormal_ok),
        "nonabnormal_min_50": bool(normal_ok),
        "supported": bool(f_ok and g_ok and abnormal_ok and normal_ok),
    }


def _context_basis(arrays: Mapping, erased_mask: np.ndarray) -> np.ndarray:
    n = len(erased_mask)
    ix = _field_indices(arrays["lab_fields"])
    available = [ix[name] for name in AVAILABLE_FIELDS]
    observed_fraction18 = erased_mask[:, available].sum(axis=1, dtype=np.float64) / 18.0
    fasting = arrays["fasting_glucose_mg_dl"] / 100.0
    hba1c = arrays["hba1c_percent"]
    bmi = arrays["bmi_kg_m2"] / 5.0
    basis = np.column_stack((
        arrays["age_spline4"],
        arrays["female"],
        *(arrays["race"] == level for level in (1, 2, 4, 5)),
        *(arrays["education"] == level for level in (0, 1, 3)),
        *(arrays["pir"] == level for level in (0, 1, 3)),
        *(arrays["smoking"] == level for level in (1, 2, 3)),
        fasting, fasting ** 2, hba1c, hba1c ** 2,
        bmi, bmi ** 2, observed_fraction18,
    )).astype(np.float64)
    _require(basis.shape == (n, 25) and np.isfinite(basis).all()
             and np.all((observed_fraction18 >= 0)
                        & (observed_fraction18 <= 1)))
    return basis


def _log_labs(arrays: Mapping) -> tuple[np.ndarray, np.ndarray]:
    values, observed = erase_glucose_and_deferred(
        arrays["lab_values21"], arrays["lab_observed21"], arrays["lab_fields"]
    )
    _validate_available_lab_values(values, observed, arrays["lab_fields"])
    indices = _field_indices(arrays["lab_fields"])
    logged = np.full(values.shape, np.nan, dtype=np.float64)
    for name in AVAILABLE_FIELDS:
        j = indices[name]
        take = observed[:, j]
        if take.any():
            logged[take, j] = np.log(np.maximum(values[take, j], LOG_FLOORS[name]))
    _require(np.isfinite(logged[observed]).all())
    return logged, observed


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    _require(values.ndim == 1 and weights.shape == values.shape
             and len(values) > 0 and np.isfinite(values).all()
             and np.isfinite(weights).all() and np.all(weights > 0))
    order = np.argsort(values, kind="mergesort")
    ordered_values = values[order]
    ordered_weights = weights[order]
    half = float(ordered_weights.sum()) / 2.0
    position = int(np.searchsorted(np.cumsum(ordered_weights), half, side="left"))
    return float(ordered_values[min(position, len(ordered_values) - 1)])


def _raw_full_features(
    train: Mapping,
    evaluation: Mapping,
    equal_weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    train_logs, train_observed = _log_labs(train)
    eval_logs, eval_observed = _log_labs(evaluation)
    n_train, n_fields = train_logs.shape
    n_eval = len(eval_logs)
    medians = np.zeros(n_fields, dtype=np.float64)
    for j in range(n_fields):
        take = train_observed[:, j]
        if take.any():
            medians[j] = _weighted_median(train_logs[take, j], equal_weights[take])
    train_values = np.where(train_observed, train_logs, medians[None, :])
    eval_values = np.where(eval_observed, eval_logs, medians[None, :])
    train_features = np.column_stack((train_values, train_observed.astype(np.float64)))
    eval_features = np.column_stack((eval_values, eval_observed.astype(np.float64)))
    _require(train_features.shape == (n_train, 2 * n_fields)
             and eval_features.shape == (n_eval, 2 * n_fields)
             and np.isfinite(train_features).all()
             and np.isfinite(eval_features).all())
    return train_features, eval_features


def _weighted_standardize(
    train: np.ndarray,
    evaluation: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    _require(train.ndim == 2 and evaluation.ndim == 2
             and train.shape[1] == evaluation.shape[1]
             and weights.shape == (len(train),)
             and np.isfinite(train).all() and np.isfinite(evaluation).all())
    # Structural constants are defined from development rows only.
    keep = np.any(train != train[0:1, :], axis=0)
    _require(bool(keep.any()))
    x = train[:, keep]
    z = evaluation[:, keep]
    total = float(weights.sum())
    center = (weights[:, None] * x).sum(axis=0) / total
    variance = (weights[:, None] * np.square(x - center)).sum(axis=0) / total
    _require(np.isfinite(center).all() and np.isfinite(variance).all()
             and np.all(variance > 0))
    scale = np.sqrt(variance)
    train_scaled = (x - center) / scale
    eval_scaled = (z - center) / scale
    _require(np.isfinite(train_scaled).all() and np.isfinite(eval_scaled).all())
    return train_scaled, eval_scaled


@dataclass(frozen=True, slots=True, repr=False)
class PrivateReadouts:
    predictions: Mapping = field(repr=False)
    fit_status: str
    train_support: Mapping

    def __repr__(self) -> str:
        return "<PrivateD112Readouts withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def fit(train: Mapping, evaluation: Mapping) -> PrivateReadouts:
    """Fit four fixed weighted readouts on F/G and score every evaluation row.

    Required train keys are ``cycle``, ``outcome``, ``weights``, the common
    context/profile/laboratory keys, and ``lab_fields``. Evaluation requires
    only the common keys and rejects extra keys, including any outcome.
    Development weights are normalized to mean one after equal F/G weighting.
    """
    try:
        n_train = _validate_common(train, training=True)
        n_eval = _validate_common(evaluation, training=False)
        _require(n_eval > 0 and train["lab_fields"] == evaluation["lab_fields"])
        support = _train_support(train)
        frozen_support = MappingProxyType(dict(support))
        if not support["supported"]:
            status = "unsupported_training_support"
            return PrivateReadouts(MappingProxyType({}), status, frozen_support)

        weights = _equal_cycle_weights(train["cycle"], train["weights"])
        y = np.asarray(train["outcome"], dtype=np.int64)
        train_labs, train_observed = erase_glucose_and_deferred(
            train["lab_values21"], train["lab_observed21"], train["lab_fields"]
        )
        eval_labs, eval_observed = erase_glucose_and_deferred(
            evaluation["lab_values21"], evaluation["lab_observed21"], evaluation["lab_fields"]
        )
        train_context = _context_basis(train, train_observed)
        eval_context = _context_basis(evaluation, eval_observed)
        _require(train_context.shape[0] == n_train and eval_context.shape[0] == n_eval)

        train_features = {
            "context": train_context,
            "bran": np.column_stack((train_context, train["bran_score"])),
            "raw_profile": np.column_stack((train_context, train["raw_score"])),
        }
        eval_features = {
            "context": eval_context,
            "bran": np.column_stack((eval_context, evaluation["bran_score"])),
            "raw_profile": np.column_stack((eval_context, evaluation["raw_score"])),
        }
        # The full-route inputs use the same glucose, ALT and AST-erased arrays
        # that define context missingness.
        train_erased_ix = [_field_indices(train["lab_fields"])[x]
                           for x in DEFERRED_FIELDS]
        eval_erased_ix = [_field_indices(evaluation["lab_fields"])[x]
                          for x in DEFERRED_FIELDS]
        _require(np.all(train_labs[:, train_erased_ix] == 0.0)
                 and not train_observed[:, train_erased_ix].any()
                 and np.all(eval_labs[:, eval_erased_ix] == 0.0)
                 and not eval_observed[:, eval_erased_ix].any())
        train_raw, eval_raw = _raw_full_features(train, evaluation, weights)
        train_features["raw_full"] = np.column_stack((train_context, train_raw))
        eval_features["raw_full"] = np.column_stack((eval_context, eval_raw))

        predictions = {}
        for strategy in STRATEGIES:
            x_train, x_eval = _weighted_standardize(
                train_features[strategy], eval_features[strategy], weights
            )
            model = LogisticRegression(
                C=LOGISTIC_C,
                fit_intercept=True,
                solver="lbfgs",
                tol=LOGISTIC_TOL,
                max_iter=LOGISTIC_MAX_ITER,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                model.fit(x_train, y, sample_weight=weights)
            probabilities = model.predict_proba(x_eval)[:, 1]
            _require(probabilities.shape == (n_eval,)
                     and np.isfinite(probabilities).all()
                     and np.all((probabilities >= 0) & (probabilities <= 1)))
            predictions[strategy] = _frozen(probabilities)
        return PrivateReadouts(
            MappingProxyType(predictions),
            "completed",
            frozen_support,
        )
    except Exception:
        raise ValueError(ERROR) from None
