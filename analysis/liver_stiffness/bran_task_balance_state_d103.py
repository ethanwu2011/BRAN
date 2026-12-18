"""Task-balance attachment learned in cycle G only, for the exploratory D103 question.

The caller supplies hash-checked D99 source fields, fixed R7 state arrays and
the original transformed clinical route. This module does no file access,
model loading, source qualification or outcome estimation. It learns one
deterministic weighted Ridge direction in G and applies that direction
unchanged to G or H. The scoring functions never accept H task outcomes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import math
import numpy as np
from sklearn.linear_model import Ridge
from bran_nhanes_joint_labs_v1 import FIELDS as _LAB_FIELDS


ERROR = "bran-task-balance-state-d103-invalid"
ATTACHMENT_UNAVAILABLE = "bran-task-balance-state-d103-attachment-unavailable"
SCHEMA = "bran-task-balance-state-d103-v1"
ALPHA = 100.0
STATE_WIDTH = 192
RAW_VALUE_WIDTH = 43
RAW_FEATURE_WIDTH = 86
DPQ_WIDTH = 9
OBSERVED_WIDTH = 21

HEMOGLOBIN_INDEX = tuple(_LAB_FIELDS).index("hemoglobin")

FEATURE_KEYS = frozenset({
    "state192", "raw43_values", "raw43_observed", "age_years", "female",
    "race", "education", "language", "pir", "hemoglobin", "bmi", "dpq9",
    "observation_flags21", "eligible", "weights",
})
FIT_KEYS = FEATURE_KEYS | {"dsst_correct", "delayed_recall"}
CONTEXT_WIDTH = 50


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


class AttachmentUnavailable(Exception):
    """Fixed marker, with no data, for a valid G attachment that cannot be estimated."""

    def __init__(self) -> None:
        super().__init__(ATTACHMENT_UNAVAILABLE)


def _readonly(value: object, dtype=None) -> np.ndarray:
    array = np.array(value, dtype=dtype, copy=True, order="C")
    require(array.dtype.kind != "O")
    result = np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)
    result.setflags(write=False)
    return result


def _same(left: object, right: object) -> bool:
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        return (type(left) is np.ndarray and type(right) is np.ndarray
                and left.dtype == right.dtype and left.shape == right.shape
                and left.tobytes(order="C") == right.tobytes(order="C"))
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (isinstance(left, Mapping) and isinstance(right, Mapping)
                and tuple(left) == tuple(right)
                and all(_same(left[key], right[key]) for key in left))
    if isinstance(left, tuple) or isinstance(right, tuple):
        return (isinstance(left, tuple) and isinstance(right, tuple)
                and len(left) == len(right)
                and all(_same(a, b) for a, b in zip(left, right, strict=True)))
    return type(left) is type(right) and left == right


def _vector(value: object, n: int, kind: str) -> np.ndarray:
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in kind)
    return value


def _validate_common(arrays: Mapping, *, outcomes: bool) -> int:
    required = FIT_KEYS if outcomes else FEATURE_KEYS
    require(isinstance(arrays, Mapping) and required <= set(arrays))
    n = len(arrays["weights"])
    require(n > 0)
    state = arrays["state192"]
    raw = arrays["raw43_values"]
    raw_mask = arrays["raw43_observed"]
    flags = arrays["observation_flags21"]
    dpq = arrays["dpq9"]
    require(type(state) is np.ndarray and state.dtype == np.dtype(np.float64)
            and state.shape == (n, STATE_WIDTH))
    require(type(raw) is np.ndarray and raw.dtype == np.dtype(np.float64)
            and raw.shape == (n, RAW_VALUE_WIDTH))
    require(type(raw_mask) is np.ndarray and raw_mask.dtype == np.dtype(bool)
            and raw_mask.shape == raw.shape)
    require(type(flags) is np.ndarray and flags.dtype == np.dtype(bool)
            and flags.shape == (n, OBSERVED_WIDTH))
    require(type(dpq) is np.ndarray and dpq.dtype == np.dtype(np.float64)
            and dpq.shape == (n, DPQ_WIDTH))
    for name in ("age_years", "hemoglobin", "bmi"):
        _vector(arrays[name], n, "f")
    for name in ("female", "race", "education", "language", "pir"):
        _vector(arrays[name], n, "iu")
    _vector(arrays["eligible"], n, "b")
    _vector(arrays["weights"], n, "f")
    require(np.isfinite(state).all() and np.isfinite(raw).all()
            and np.isfinite(dpq).all() and np.isfinite(arrays["age_years"]).all()
            and np.isfinite(arrays["hemoglobin"]).all()
            and np.isfinite(arrays["bmi"]).all()
            and np.isfinite(arrays["weights"]).all()
            and np.all(arrays["weights"] > 0))
    require(np.all(arrays["hemoglobin"] > 0)
            and np.all(arrays["bmi"] > 0))
    require(np.all((arrays["age_years"] >= 60.0) & (arrays["age_years"] <= 79.0))
            and np.isin(arrays["female"], (0, 1)).all()
            and np.isin(arrays["race"], (1, 2, 3, 4, 5)).all()
            and np.isin(arrays["education"], (0, 1, 2, 3)).all()
            and np.isin(arrays["language"], (1, 2, 3)).all()
            and np.isin(arrays["pir"], (0, 1, 2, 3)).all()
            and np.isin(dpq, (0.0, 1.0, 2.0, 3.0)).all())
    require(np.all(arrays["eligible"]))
    if outcomes:
        for name, upper in (("dsst_correct", 133.0), ("delayed_recall", 10.0)):
            _vector(arrays[name], n, "f")
            require(np.isfinite(arrays[name]).all()
                    and np.all((arrays[name] >= 0.0) & (arrays[name] <= upper))
                    and np.all(arrays[name] == np.floor(arrays[name])))
    return n


def _context(arrays: Mapping) -> np.ndarray:
    """Build the fixed 50-column D103 context in declared order."""
    n = len(arrays["weights"])
    age = arrays["age_years"]
    age_c = (age - 70.0) / 10.0
    education = arrays["education"]
    language = arrays["language"]
    race = arrays["race"]
    pir = arrays["pir"]
    return np.column_stack((
        np.ones(n, dtype=np.float64),
        age_c,
        age_c ** 2,
        arrays["female"].astype(np.float64),
        *(education == value for value in (0, 1, 3)),
        *(language == value for value in (2, 3)),
        *(race == value for value in (1, 2, 4, 5)),
        *(pir == value for value in (0, 1, 3)),
        arrays["hemoglobin"] / 10.0,
        (arrays["hemoglobin"] / 10.0) ** 2,
        arrays["bmi"] / 5.0,
        (arrays["bmi"] / 5.0) ** 2,
        arrays["dpq9"],
        arrays["observation_flags21"].astype(np.float64),
    )).astype(np.float64)


def build_context(arrays: Mapping) -> np.ndarray:
    """Validate feature fields and return a copy of the fixed context."""
    try:
        _validate_common(arrays, outcomes=False)
        context = _context(arrays)
        require(context.shape == (len(arrays["weights"]), CONTEXT_WIDTH)
                and np.isfinite(context).all())
        return context
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def prepare_input_arrays(d99_fields: Mapping, state192: np.ndarray,
                         raw43_values: np.ndarray, raw43_observed: np.ndarray,
                         *, eligible: np.ndarray | None = None,
                         weights: np.ndarray | None = None,
                         dsst_correct: np.ndarray | None = None,
                         delayed_recall: np.ndarray | None = None) -> MappingProxyType:
    """Adapt D99 projected fields and fixed states to the D103 mapping.

    The adapter only copies already projected arrays. It does not inspect
    source rows, infer a field, load a model or read either task outcome from
    H. D99 callers should pass its complete DPQ item matrix as ``dpq_items``
    and its BMI and hemoglobin fields without recalibration.
    """
    try:
        require(isinstance(d99_fields, Mapping))
        required = {"values21", "observed21", "age_years", "female", "race",
                    "education", "language", "pir"}
        require(required <= set(d99_fields))
        values = np.asarray(d99_fields["values21"])
        observed = np.asarray(d99_fields["observed21"])
        require(type(values) is np.ndarray and type(observed) is np.ndarray
                and values.dtype == np.dtype(np.float64)
                and observed.dtype == np.dtype(bool)
                and values.ndim == observed.ndim == 2
                and values.shape == observed.shape
                and values.shape[1] == 21)
        n = len(values)
        require(np.isfinite(values[observed]).all()
                and np.isnan(values[~observed]).all())
        dpq = d99_fields.get("dpq9", d99_fields.get("dpq_items"))
        require(type(dpq) is np.ndarray and dpq.dtype == np.dtype(np.float64)
                and dpq.shape == (n, DPQ_WIDTH))
        bmi = d99_fields.get("bmi", d99_fields.get("bmi_kg_m2"))
        require(type(bmi) is np.ndarray and bmi.dtype.kind == "f" and bmi.shape == (n,))
        hemoglobin = values[:, HEMOGLOBIN_INDEX]
        require(observed[:, HEMOGLOBIN_INDEX].all()
                and np.isfinite(hemoglobin).all()
                and np.isfinite(bmi).all())
        if eligible is None:
            eligible = d99_fields.get("eligible", np.ones(n, dtype=bool))
        if weights is None:
            weights = d99_fields.get("weights", d99_fields.get("weight",
                         d99_fields.get("source_weight")))
        require(weights is not None)
        if dsst_correct is None:
            dsst_correct = d99_fields.get("dsst_correct", d99_fields.get("dsst"))
        if delayed_recall is None:
            delayed_recall = d99_fields.get("delayed_recall")
        require(type(state192) is np.ndarray and state192.dtype == np.dtype(np.float64)
                and state192.shape == (n, STATE_WIDTH))
        result = {
            "state192": _readonly(state192, np.float64),
            "raw43_values": _readonly(raw43_values, np.float64),
            "raw43_observed": _readonly(raw43_observed, bool),
            "age_years": _readonly(d99_fields["age_years"], np.float64),
            "female": _readonly(d99_fields["female"]),
            "race": _readonly(d99_fields["race"]),
            "education": _readonly(d99_fields["education"]),
            "language": _readonly(d99_fields["language"]),
            "pir": _readonly(d99_fields["pir"]),
            "hemoglobin": _readonly(hemoglobin, np.float64),
            "bmi": _readonly(bmi, np.float64),
            "dpq9": _readonly(dpq, np.float64),
            "observation_flags21": _readonly(observed, bool),
            "eligible": _readonly(eligible, bool),
            "weights": _readonly(weights, np.float64),
        }
        if dsst_correct is not None:
            result["dsst_correct"] = _readonly(dsst_correct, np.float64)
        if delayed_recall is not None:
            result["delayed_recall"] = _readonly(delayed_recall, np.float64)
        _validate_common(result, outcomes=("dsst_correct" in result
                                           and "delayed_recall" in result))
        return MappingProxyType(result)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _weighted_mean_sd(values: np.ndarray, weights: np.ndarray, *,
                     allow_constant: bool = True,
                     unavailable_on_constant: bool = False
                     ) -> tuple[np.ndarray, np.ndarray]:
    require(type(values) is np.ndarray and values.ndim == 2
            and type(weights) is np.ndarray and weights.ndim == 1
            and values.shape[0] == weights.shape[0]
            and np.isfinite(values).all() and np.isfinite(weights).all()
            and np.all(weights > 0))
    total = float(weights.sum())
    mean = np.asarray(weights @ values / total, dtype=np.float64)
    centered = values - mean
    variance = np.asarray(weights @ (centered * centered) / total, dtype=np.float64)
    require(np.isfinite(mean).all() and np.isfinite(variance).all())
    scale = np.sqrt(np.maximum(variance, 0.0))
    constant = np.all(values == values[0], axis=0)
    if not allow_constant:
        if bool(constant.any()) and unavailable_on_constant:
            raise AttachmentUnavailable from None
        require(not bool(constant.any()))
        require(np.isfinite(scale).all() and np.all(scale > 0))
    mean[constant] = values[0, constant]
    if allow_constant:
        scale[constant] = 1.0
    require(np.isfinite(scale).all() and np.all(scale > 0))
    return mean, scale


def _features(arrays: Mapping, branch: str) -> np.ndarray:
    if branch == "bran":
        result = arrays["state192"]
    elif branch == "raw":
        observed_values = np.where(arrays["raw43_observed"],
                                    arrays["raw43_values"], 0.0)
        result = np.column_stack((observed_values,
                                  arrays["raw43_observed"].astype(np.float64)))
    else:
        raise ValueError(ERROR) from None
    require(result.ndim == 2 and np.isfinite(result).all())
    return np.asarray(result, dtype=np.float64)


def _basis(context: np.ndarray, weights: np.ndarray, *,
           unavailable_on_zero_rank: bool = False
           ) -> tuple[np.ndarray, np.ndarray, int, float]:
    root = np.sqrt(weights)
    norms = np.sqrt(np.sum(weights[:, None] * context * context, axis=0))
    require(np.isfinite(norms).all())
    safe = norms.copy()
    safe[safe == 0.0] = 1.0
    scaled = context / safe
    weighted = scaled * root[:, None]
    u, singular, _ = np.linalg.svd(weighted, full_matrices=False)
    require(len(singular) > 0 and np.isfinite(singular).all())
    largest = float(singular[0]) if len(singular) else 0.0
    threshold = np.finfo(np.float64).eps * max(weighted.shape) * largest
    rank = int(np.count_nonzero(singular > threshold))
    if rank == 0 and unavailable_on_zero_rank:
        raise AttachmentUnavailable from None
    require(rank > 0 and np.isfinite(u[:, :rank]).all())
    return u[:, :rank], _readonly(safe, np.float64), rank, float(threshold)


def _residualize(values: np.ndarray, q: np.ndarray, root: np.ndarray) -> np.ndarray:
    weighted = values * root[:, None]
    result = weighted - q @ (q.T @ weighted)
    require(np.isfinite(result).all())
    return result


@dataclass(frozen=True, slots=True, repr=False)
class PrivateTaskBalanceFitD103:
    schema: str
    bran_feature_mean: np.ndarray
    bran_feature_scale: np.ndarray
    raw_feature_mean: np.ndarray
    raw_feature_scale: np.ndarray
    bran_coefficient: np.ndarray
    raw_coefficient: np.ndarray
    task_mean: np.ndarray
    task_scale: np.ndarray
    context_scale: np.ndarray
    context_rank: int
    bran_score_center: float
    bran_score_scale: float
    raw_score_center: float
    raw_score_scale: float
    g_rows: int

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA and type(self.context_rank) is int
                and self.context_rank > 0 and type(self.g_rows) is int
                and self.g_rows > 0)
        shapes = {
            "bran_feature_mean": (STATE_WIDTH,),
            "bran_feature_scale": (STATE_WIDTH,),
            "bran_coefficient": (STATE_WIDTH,),
            "raw_feature_mean": (RAW_FEATURE_WIDTH,),
            "raw_feature_scale": (RAW_FEATURE_WIDTH,),
            "raw_coefficient": (RAW_FEATURE_WIDTH,),
            "task_mean": (2,), "task_scale": (2,),
            "context_scale": (CONTEXT_WIDTH,),
        }
        for name, shape in shapes.items():
            value = _readonly(getattr(self, name), np.float64)
            require(value.shape == shape and np.isfinite(value).all())
            object.__setattr__(self, name, value)
        require(np.all(self.bran_feature_scale > 0)
                and np.all(self.raw_feature_scale > 0)
                and np.all(self.task_scale > 0)
                and np.all(self.context_scale > 0))
        for name in ("bran_score_center", "bran_score_scale",
                     "raw_score_center", "raw_score_scale"):
            value = float(getattr(self, name))
            require(math.isfinite(value)
                    and (name.endswith("_center") or value > 0))
            object.__setattr__(self, name, value)

    def __repr__(self) -> str:
        return "<PrivateTaskBalanceFitD103 withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateTaskBalanceScoresD103:
    schema: str
    bran_score: np.ndarray
    raw_score: np.ndarray
    available: np.ndarray

    def __post_init__(self) -> None:
        require(self.schema == SCHEMA)
        for name in ("bran_score", "raw_score"):
            value = _readonly(getattr(self, name), np.float64)
            require(value.ndim == 1 and np.isfinite(value).all())
            object.__setattr__(self, name, value)
        available = _readonly(self.available, bool)
        require(available.shape == self.bran_score.shape == self.raw_score.shape)
        object.__setattr__(self, "available", available)

    def __repr__(self) -> str:
        return "<PrivateTaskBalanceScoresD103 withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateTaskBalanceResultD103:
    schema: str
    fit: PrivateTaskBalanceFitD103
    g_scores: PrivateTaskBalanceScoresD103
    h_scores: PrivateTaskBalanceScoresD103

    def __repr__(self) -> str:
        return "<PrivateTaskBalanceResultD103 withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _fit_branch(features: np.ndarray, target: np.ndarray, context: np.ndarray,
                weights: np.ndarray, q: np.ndarray, root: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = _weighted_mean_sd(features, weights)
    standardized = (features - mean) / scale
    residualized = _residualize(standardized, q, root)
    target_residual = _residualize(target[:, None], q, root)[:, 0]
    model = Ridge(alpha=ALPHA, fit_intercept=False, solver="auto")
    model.fit(residualized, target_residual)
    coefficient = np.asarray(model.coef_, dtype=np.float64).reshape(-1)
    require(coefficient.shape == (features.shape[1],) and np.isfinite(coefficient).all())
    return mean, scale, coefficient


def fit(g_arrays: Mapping) -> PrivateTaskBalanceFitD103:
    """Learn both task-balance directions from G only."""
    try:
        n = _validate_common(g_arrays, outcomes=True)
        if "cycle" in g_arrays:
            _vector(g_arrays["cycle"], n, "iu")
            require(np.all(g_arrays["cycle"] == 1))
        weights = np.asarray(g_arrays["weights"], dtype=np.float64)
        weights = weights / float(weights.mean())
        context = _context(g_arrays)
        require(context.shape == (n, CONTEXT_WIDTH))
        q, context_scale, rank, threshold = _basis(
            context, weights, unavailable_on_zero_rank=True)
        root = np.sqrt(weights)
        residual_df = n - rank - 1
        if residual_df < 20:
            raise AttachmentUnavailable from None
        dsst_mean, dsst_scale = _weighted_mean_sd(
            g_arrays["dsst_correct"][:, None], weights, allow_constant=False,
            unavailable_on_constant=True)
        recall_mean, recall_scale = _weighted_mean_sd(
            g_arrays["delayed_recall"][:, None], weights, allow_constant=False,
            unavailable_on_constant=True)
        task_mean = np.array([dsst_mean[0], recall_mean[0]], dtype=np.float64)
        task_scale = np.array([dsst_scale[0], recall_scale[0]], dtype=np.float64)
        z_dsst = ((g_arrays["dsst_correct"] - task_mean[0])
                  / task_scale[0])
        z_recall = ((g_arrays["delayed_recall"] - task_mean[1])
                    / task_scale[1])
        target = z_dsst - z_recall
        require(np.isfinite(target).all())
        target_residual = _residualize(target[:, None], q, root)[:, 0]
        target_norm = float(np.linalg.norm(target_residual))
        target_floor = max(
            threshold,
            1.0e-10 * (float(np.linalg.norm(root * z_dsst))
                       + float(np.linalg.norm(root * z_recall))),
        )
        if not math.isfinite(target_norm) or not target_norm > target_floor:
            raise AttachmentUnavailable from None
        fit_data = {}
        for branch in ("bran", "raw"):
            mean, scale, coefficient = _fit_branch(
                _features(g_arrays, branch), target, context, weights, q, root)
            fit_data[branch] = (mean, scale, coefficient)
        score_stats = {}
        for branch in ("bran", "raw"):
            mean, scale, coefficient = fit_data[branch]
            standardized = (_features(g_arrays, branch) - mean) / scale
            raw_score = standardized @ coefficient
            score_residual = _residualize(raw_score[:, None], q, root)[:, 0]
            score_norm = float(np.linalg.norm(score_residual))
            score_floor = max(
                threshold,
                1.0e-10 * float(np.linalg.norm(root * raw_score)),
            )
            if not math.isfinite(score_norm) or not score_norm > score_floor:
                raise AttachmentUnavailable from None
            score_mean, score_scale = _weighted_mean_sd(
                raw_score[:, None], weights, allow_constant=False,
                unavailable_on_constant=True)
            require(math.isfinite(float(score_scale[0])) and score_scale[0] > 0)
            score_stats[branch] = (float(score_mean[0]), float(score_scale[0]))
        return PrivateTaskBalanceFitD103(
            SCHEMA, fit_data["bran"][0], fit_data["bran"][1],
            fit_data["raw"][0], fit_data["raw"][1],
            fit_data["bran"][2], fit_data["raw"][2], task_mean, task_scale,
            context_scale, rank, score_stats["bran"][0], score_stats["bran"][1],
            score_stats["raw"][0], score_stats["raw"][1], n)
    except AttachmentUnavailable:
        raise
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _score_branch(fit: PrivateTaskBalanceFitD103, arrays: Mapping, branch: str) -> np.ndarray:
    features = _features(arrays, branch)
    if branch == "bran":
        mean, scale, coefficient = fit.bran_feature_mean, fit.bran_feature_scale, fit.bran_coefficient
        center, score_scale = fit.bran_score_center, fit.bran_score_scale
    else:
        mean, scale, coefficient = fit.raw_feature_mean, fit.raw_feature_scale, fit.raw_coefficient
        center, score_scale = fit.raw_score_center, fit.raw_score_scale
    require(features.shape[1] == len(mean))
    result = (((features - mean) / scale) @ coefficient - center) / score_scale
    require(np.isfinite(result).all())
    return result


def apply(fit: PrivateTaskBalanceFitD103, arrays: Mapping) -> PrivateTaskBalanceScoresD103:
    """Apply fixed G-learned directions without reading H outcomes."""
    try:
        require(type(fit) is PrivateTaskBalanceFitD103)
        n = _validate_common(arrays, outcomes=False)
        bran = _score_branch(fit, arrays, "bran")
        raw = _score_branch(fit, arrays, "raw")
        return PrivateTaskBalanceScoresD103(SCHEMA, bran, raw,
                                            np.asarray(arrays["eligible"], dtype=bool))
    except AttachmentUnavailable:
        raise
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def fit_and_score(g_arrays: Mapping, h_arrays: Mapping) -> PrivateTaskBalanceResultD103:
    """Learn and apply the directions in one call for runner tests. Fitting uses G only."""
    try:
        learned = fit(g_arrays)
        g_scores = apply(learned, g_arrays)
        h_scores = apply(learned, h_arrays)
        return PrivateTaskBalanceResultD103(SCHEMA, learned, g_scores, h_scores)
    except AttachmentUnavailable:
        raise
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def private_equal(left: object, right: object) -> bool:
    require(type(left) is type(right))
    if isinstance(left, PrivateTaskBalanceFitD103):
        return all(_same(getattr(left, name), getattr(right, name)) for name in (
            "schema", "bran_feature_mean", "bran_feature_scale", "raw_feature_mean",
            "raw_feature_scale", "bran_coefficient", "raw_coefficient", "task_mean",
            "task_scale", "context_scale", "context_rank", "bran_score_center",
            "bran_score_scale", "raw_score_center", "raw_score_scale", "g_rows"))
    if isinstance(left, PrivateTaskBalanceScoresD103):
        return all(_same(getattr(left, name), getattr(right, name)) for name in (
            "schema", "bran_score", "raw_score", "available"))
    if isinstance(left, PrivateTaskBalanceResultD103):
        return (private_equal(left.fit, right.fit)
                and private_equal(left.g_scores, right.g_scores)
                and private_equal(left.h_scores, right.h_scores))
    raise ValueError(ERROR) from None
