"""D116 interaction directions trained on NHANES G, with survey inference on NHANES H."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_fatigue_grip_effect_d80 as d80


ERROR = "bran_insulin_glucose_effect_d116_invalid"
SCHEMA = "bran-insulin-glucose-d116-effect-v1"
BRANCHES = ("bran", "raw")
FAMILY_SIZE = 2
INTERVAL_PERCENT = 97.5
MIN_N = 200
MIN_RESIDUAL_DF = 20
SCORE_RELATIVE_TOL = 1e-10
RANK_EPSILON = np.finfo(np.float64).eps
REASONS = frozenset({
    "source", "support", "input_unavailable", "design", "unestimable",
    "variance",
})

FAMILY_KEYS = frozenset({
    "state192", "raw43_values", "raw43_observed", "observed21",
    "state_available", "source_supported", "age_years", "female", "race",
    "education", "pir", "smoking", "fasting_glucose_mg_dl",
    "hba1c_percent", "bmi_kg_m2", "ogtt_mg_dl", "fasting_insulin_uU_ml",
    "food_fast_minutes", "challenge_draw_minutes", "cycle", "weights",
    "eligible", "roster_index", "roster_cycle", "roster_weight",
    "roster_stratum", "roster_psu",
})

DIRECTION_KEYS = frozenset({
    "features", "weights", "age_years", "female", "race", "education",
    "pir", "smoking", "fasting_glucose_mg_dl", "hba1c_percent",
    "bmi_kg_m2", "ogtt_mg_dl", "fasting_insulin_uU_ml",
    "food_fast_minutes", "challenge_draw_minutes", "observed21",
})

EFFECT_KEYS = frozenset({
    "status", "reason", "beta_mg_dl_per_insulin_doubling_per_G_modifier_SD",
    "se_mg_dl", "ci97_5_low_mg_dl", "ci97_5_high_mg_dl", "p_unadjusted",
    "p_holm",
})


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _private_array(value: np.ndarray) -> np.ndarray:
    copied = np.ascontiguousarray(np.array(value, copy=True))
    return np.frombuffer(copied.tobytes(), dtype=copied.dtype).reshape(copied.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAttachment:
    """Immutable G-only direction and normalization constants."""

    branch: str
    status: str
    reason: str | None
    feature_count: int
    _feature_mean_bytes: bytes = field(repr=False)
    _feature_scale_bytes: bytes = field(repr=False)
    _coefficient_bytes: bytes = field(repr=False)
    _knots: tuple = field(repr=False)
    _insulin_mean: float = field(repr=False)
    _score_center: float = field(repr=False)
    _score_scale: float = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD116Attachment redacted>"

    __str__ = __repr__

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    """Private exact-fit material with its aggregate."""

    _input_arrays: Mapping = field(repr=False)
    _attachments: Mapping = field(repr=False)
    _scores: Mapping = field(repr=False)
    _trace: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD116Analysis withheld>"

    __str__ = __repr__

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {
        "status": "unsupported",
        "reason": reason,
        "beta_mg_dl_per_insulin_doubling_per_G_modifier_SD": None,
        "se_mg_dl": None,
        "ci97_5_low_mg_dl": None,
        "ci97_5_high_mg_dl": None,
        "p_unadjusted": 1.0,
        "p_holm": 1.0,
    }


def _make_unsupported_attachment(branch: str, reason: str,
                                 feature_count: int = 0) -> PrivateAttachment:
    return PrivateAttachment(
        branch, "unsupported", reason, feature_count, b"", b"", b"", (),
        math.nan, math.nan, math.nan,
    )


def _float_vector(a: Mapping, name: str, n: int) -> np.ndarray:
    value = a[name]
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype == np.dtype(np.float64))
    return value


def _int_vector(a: Mapping, name: str, n: int) -> np.ndarray:
    value = a[name]
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in "iu")
    return value


def _validate_direction(a: Mapping) -> int:
    require(isinstance(a, Mapping) and set(a) == DIRECTION_KEYS)
    features = a["features"]
    require(type(features) is np.ndarray and features.ndim == 2
            and features.dtype == np.dtype(np.float64))
    n, p = features.shape
    require(n > 0 and p > 0)
    require(type(a["observed21"]) is np.ndarray
            and a["observed21"].shape == (n, 21)
            and a["observed21"].dtype.kind == "b")
    weights = _float_vector(a, "weights", n)
    for name in (
        "age_years", "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2",
        "ogtt_mg_dl", "fasting_insulin_uU_ml", "food_fast_minutes",
        "challenge_draw_minutes",
    ):
        _float_vector(a, name, n)
    for name in ("female", "race", "education", "pir", "smoking"):
        _int_vector(a, name, n)
    require(np.isfinite(weights).all() and np.all(weights > 0))
    require(np.isfinite(features).all())
    require(np.all(a["observed21"][:, 17] == 0))
    for name in (
        "age_years", "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2",
        "ogtt_mg_dl", "fasting_insulin_uU_ml", "food_fast_minutes",
        "challenge_draw_minutes",
    ):
        require(np.isfinite(a[name]).all())
    require(np.all((a["female"] == 0) | (a["female"] == 1))
            and np.isin(a["race"], (1, 2, 3, 4, 5)).all()
            and np.isin(a["education"], (0, 1, 2, 3)).all()
            and np.isin(a["pir"], (0, 1, 2, 3)).all()
            and np.isin(a["smoking"], (0, 1, 2, 3)).all())
    require(np.all((a["age_years"] >= 20) & (a["age_years"] <= 79))
            and np.all(a["age_years"] == np.floor(a["age_years"]))
            and np.all(a["fasting_insulin_uU_ml"] >= 1.0)
            and np.all(a["fasting_glucose_mg_dl"] > 0)
            and np.all(a["hba1c_percent"] > 0)
            and np.all(a["bmi_kg_m2"] > 0)
            and np.all(a["ogtt_mg_dl"] > 0)
            and np.all(a["food_fast_minutes"] >= 540)
            and np.all(a["food_fast_minutes"]
                       == np.floor(a["food_fast_minutes"]))
            and np.all((a["challenge_draw_minutes"] >= 105)
                       & (a["challenge_draw_minutes"] <= 135)))
    return n


def _weighted_basis(design: np.ndarray, weight: np.ndarray):
    """Retain the complete outcome-blind weighted column span."""
    require(design.ndim == 2 and design.shape[0] == len(weight)
            and np.isfinite(design).all())
    root = np.sqrt(weight)
    weighted = root[:, None] * design
    column_norm = np.linalg.norm(weighted, axis=0)
    require(np.isfinite(column_norm).all())
    scaled = np.zeros_like(weighted)
    nonzero = column_norm > 0
    scaled[:, nonzero] = weighted[:, nonzero] / column_norm[nonzero]
    try:
        u, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    except np.linalg.LinAlgError:
        return None, 0, root, math.nan
    if (len(singular) == 0 or not np.isfinite(singular).all()
            or singular[0] <= 0):
        return None, 0, root, math.nan
    threshold = RANK_EPSILON * max(scaled.shape) * float(singular[0])
    rank = int(np.count_nonzero(singular > threshold))
    if rank <= 0 or rank > len(singular):
        return None, 0, root, threshold
    q = u[:, :rank]
    if not np.isfinite(q).all():
        return None, 0, root, threshold
    return q, rank, root, threshold


def _weighted_quantile(values: np.ndarray, weight: np.ndarray, probability: float) -> float:
    order = np.argsort(values, kind="stable")
    sorted_weight = weight[order]
    cumulative = np.cumsum(sorted_weight, dtype=np.float64)
    target = float(probability * np.sum(sorted_weight, dtype=np.float64))
    index = int(np.searchsorted(cumulative, target, side="left"))
    index = min(index, len(order) - 1)
    return float(values[order[index]])


def _learn_knots(a: Mapping, weight: np.ndarray) -> tuple[tuple[float, ...], ...] | None:
    insulin = np.log2(a["fasting_insulin_uU_ml"])
    names = (
        insulin, a["fasting_glucose_mg_dl"], a["hba1c_percent"], a["bmi_kg_m2"],
    )
    output = []
    for values in names:
        knots = tuple(_weighted_quantile(values, weight, q) for q in (.1, .5, .9))
        if (not all(math.isfinite(v) for v in knots)
                or not knots[0] < knots[1] < knots[2]):
            return None
        output.append(knots)
    return tuple(output)


def _spline(values: np.ndarray, knots: tuple[float, float, float]) -> np.ndarray:
    k1, k2, k3 = knots
    width = k3 - k1
    upper_width = k3 - k2
    first = (values - k2) / width
    positive1 = np.maximum(values - k1, 0.0)
    positive2 = np.maximum(values - k2, 0.0)
    positive3 = np.maximum(values - k3, 0.0)
    second = (
        positive1 ** 3
        - (width / upper_width) * positive2 ** 3
        + ((k2 - k1) / upper_width) * positive3 ** 3
    ) / (width ** 3)
    return np.column_stack((first, second)).astype(np.float64, copy=False)


def _base_context(a: Mapping) -> np.ndarray:
    age = (a["age_years"] - 50.0) / 10.0
    food_hours = a["food_fast_minutes"] / 60.0
    food_centered = (food_hours - 12.0) / 3.0
    draw_centered = (a["challenge_draw_minutes"] - 120.0) / 15.0
    observed = a["observed21"].astype(np.float64)
    return np.column_stack((
        np.ones(len(age), dtype=np.float64), age, age ** 2,
        a["female"].astype(np.float64),
        *(a["race"] == value for value in (1, 2, 4, 5)),
        *(a["education"] == value for value in (0, 1, 3)),
        *(a["pir"] == value for value in (0, 1, 3)),
        *(a["smoking"] == value for value in (1, 2, 3)),
        food_centered, food_centered ** 2,
        draw_centered, draw_centered ** 2,
        observed,
    )).astype(np.float64)


def _nuisance(a: Mapping, knots: tuple[tuple[float, ...], ...]) -> np.ndarray:
    insulin = np.log2(a["fasting_insulin_uU_ml"])
    lab_values = (
        insulin, a["fasting_glucose_mg_dl"], a["hba1c_percent"], a["bmi_kg_m2"],
    )
    spline_values = [_spline(values, knot) for values, knot in zip(
        lab_values, knots, strict=True)]
    base = _base_context(a)
    pieces = [base, *spline_values]
    insulin_spline = spline_values[0]
    for i_column in range(2):
        for base_column in range(1, base.shape[1]):
            pieces.append((insulin_spline[:, i_column]
                           * base[:, base_column])[:, None])
        for lab_spline in spline_values[1:]:
            for lab_column in range(2):
                pieces.append((insulin_spline[:, i_column]
                               * lab_spline[:, lab_column])[:, None])
    result = np.column_stack(pieces).astype(np.float64, copy=False)
    require(result.shape == (len(base), 144) and np.isfinite(result).all())
    return result


def _feature_stats(features: np.ndarray, weight: np.ndarray):
    total = float(np.sum(weight, dtype=np.float64))
    mean = np.sum(weight[:, None] * features, axis=0, dtype=np.float64) / total
    centered = features - mean
    variance = np.sum(weight[:, None] * centered ** 2,
                       axis=0, dtype=np.float64) / total
    variance = np.maximum(variance, 0.0)
    scale = np.sqrt(variance)
    constant = np.all(features == features[0], axis=0)
    scale[constant] = 0.0
    if (not np.isfinite(mean).all() or not np.isfinite(scale).all()
            or np.any(scale[~constant] <= 0)):
        return None
    standardized = np.zeros_like(features)
    varying = ~constant
    standardized[:, varying] = centered[:, varying] / scale[varying]
    if not np.isfinite(standardized).all():
        return None
    return mean, scale, standardized


def _standardize(features: np.ndarray, mean: np.ndarray,
                 scale: np.ndarray) -> np.ndarray:
    output = np.zeros_like(features, dtype=np.float64)
    varying = scale > 0
    output[:, varying] = (features[:, varying] - mean[varying]) / scale[varying]
    return output


def _ridge_direction(y_residual: np.ndarray, z_residual: np.ndarray,
                     weight_sum: float) -> np.ndarray | None:
    p = z_residual.shape[1]
    gram = z_residual.T @ z_residual / weight_sum
    gram.flat[::p + 1] += 1.0
    rhs = z_residual.T @ y_residual / weight_sum
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        return None
    try:
        lower = np.linalg.cholesky(gram)
        coefficients = np.linalg.solve(lower.T, np.linalg.solve(lower, rhs))
    except np.linalg.LinAlgError:
        return None
    if not np.isfinite(coefficients).all():
        return None
    return coefficients


def _attachment_array(value: bytes) -> np.ndarray:
    return np.frombuffer(value, dtype=np.float64)


def _fit_direction(g_arrays: Mapping, branch: str):
    n = _validate_direction(g_arrays)
    if n < MIN_N:
        return _make_unsupported_attachment(branch, "support"), {}
    features = g_arrays["features"]
    if branch not in BRANCHES:
        raise ValueError(ERROR) from None
    if branch == "bran" and features.shape[1] != 192:
        raise ValueError(ERROR) from None
    if branch == "raw" and features.shape[1] != 86:
        raise ValueError(ERROR) from None
    weight = g_arrays["weights"] / float(np.mean(g_arrays["weights"]))
    feature_stats = _feature_stats(features, weight)
    if feature_stats is None:
        return _make_unsupported_attachment(branch, "unestimable", features.shape[1]), {}
    feature_mean, feature_scale, x = feature_stats
    knots = _learn_knots(g_arrays, weight)
    if knots is None:
        return _make_unsupported_attachment(branch, "unestimable", features.shape[1]), {}
    insulin = np.log2(g_arrays["fasting_insulin_uU_ml"])
    insulin_mean = float(np.sum(weight * insulin) / np.sum(weight))
    nuisance = _nuisance(g_arrays, knots)
    design = np.column_stack((nuisance, x))
    q, rank, root, threshold = _weighted_basis(design, weight)
    if q is None or n - rank < MIN_RESIDUAL_DF:
        return _make_unsupported_attachment(branch, "design", features.shape[1]), {}
    outcome = g_arrays["ogtt_mg_dl"]
    centered_insulin = insulin - insulin_mean
    z = centered_insulin[:, None] * x
    y_weighted = root * outcome
    z_weighted = root[:, None] * z
    y_residual = y_weighted - q @ (q.T @ y_weighted)
    z_residual = z_weighted - q @ (q.T @ z_weighted)
    coefficients = _ridge_direction(y_residual, z_residual, float(np.sum(weight)))
    if coefficients is None:
        return _make_unsupported_attachment(branch, "unestimable", features.shape[1]), {}
    raw_score = x @ coefficients
    score_center = float(np.sum(weight * raw_score) / np.sum(weight))
    centered_score = raw_score - score_center
    score_scale = float(np.sqrt(np.sum(weight * centered_score ** 2) / np.sum(weight)))
    centered_norm = float(np.linalg.norm(root * centered_score))
    uncentered_norm = float(np.linalg.norm(root * raw_score))
    if (not all(math.isfinite(v) for v in (
            score_center, score_scale, centered_norm, uncentered_norm))
            or score_scale <= 0
            or centered_norm <= SCORE_RELATIVE_TOL * max(1.0, uncentered_norm)):
        return _make_unsupported_attachment(branch, "unestimable", features.shape[1]), {}
    attachment = PrivateAttachment(
        branch=branch,
        status="supported",
        reason=None,
        feature_count=features.shape[1],
        _feature_mean_bytes=np.ascontiguousarray(feature_mean, dtype=np.float64).tobytes(),
        _feature_scale_bytes=np.ascontiguousarray(feature_scale, dtype=np.float64).tobytes(),
        _coefficient_bytes=np.ascontiguousarray(coefficients, dtype=np.float64).tobytes(),
        _knots=knots,
        _insulin_mean=insulin_mean,
        _score_center=score_center,
        _score_scale=score_scale,
    )
    trace = {
        "feature_mean": _private_array(feature_mean),
        "feature_scale": _private_array(feature_scale),
        "standardized_features": _private_array(x),
        "knots": knots,
        "insulin_mean": insulin_mean,
        "nuisance_rank": rank,
        "rank_threshold": threshold,
        "ridge_coefficients": _private_array(coefficients),
        "score_center": score_center,
        "score_scale": score_scale,
        "ridge_residual_y": _private_array(y_residual),
        "ridge_residual_z": _private_array(z_residual),
    }
    return attachment, trace


def fit_direction(g_arrays: Mapping, branch: str) -> PrivateAttachment:
    """Learn one immutable G-only attachment for `bran` or `raw` features."""
    if branch not in BRANCHES:
        raise ValueError(ERROR) from None
    attachment, _ = _fit_direction(g_arrays, branch)
    return attachment


def score(attachment: PrivateAttachment,
          feature_arrays: np.ndarray) -> np.ndarray | None:
    """Apply a fixed G attachment to features without accepting outcomes."""
    if not isinstance(attachment, PrivateAttachment):
        raise ValueError(ERROR) from None
    if attachment.status != "supported":
        return None
    require(type(feature_arrays) is np.ndarray
            and feature_arrays.dtype == np.dtype(np.float64)
            and feature_arrays.ndim == 2
            and feature_arrays.shape[1] == attachment.feature_count
            and np.isfinite(feature_arrays).all())
    mean = _attachment_array(attachment._feature_mean_bytes)
    scale = _attachment_array(attachment._feature_scale_bytes)
    coefficients = _attachment_array(attachment._coefficient_bytes)
    require(mean.shape == scale.shape == coefficients.shape == (attachment.feature_count,))
    standardized = _standardize(feature_arrays, mean, scale)
    raw_score = standardized @ coefficients
    result = (raw_score - attachment._score_center) / attachment._score_scale
    require(np.isfinite(result).all())
    return _private_array(result)


def _family_features(a: Mapping, branch: str) -> np.ndarray:
    if branch == "bran":
        return a["state192"]
    values = a["raw43_values"]
    observed = a["raw43_observed"]
    masked = np.where(observed, values, 0.0)
    return np.column_stack((masked, observed.astype(np.float64)))


def _family_direction(a: Mapping, ix: np.ndarray, branch: str) -> dict:
    return {
        "features": _family_features(a, branch)[ix],
        "weights": a["weights"][ix],
        "age_years": a["age_years"][ix],
        "female": a["female"][ix],
        "race": a["race"][ix],
        "education": a["education"][ix],
        "pir": a["pir"][ix],
        "smoking": a["smoking"][ix],
        "fasting_glucose_mg_dl": a["fasting_glucose_mg_dl"][ix],
        "hba1c_percent": a["hba1c_percent"][ix],
        "bmi_kg_m2": a["bmi_kg_m2"][ix],
        "ogtt_mg_dl": a["ogtt_mg_dl"][ix],
        "fasting_insulin_uU_ml": a["fasting_insulin_uU_ml"][ix],
        "food_fast_minutes": a["food_fast_minutes"][ix],
        "challenge_draw_minutes": a["challenge_draw_minutes"][ix],
        "observed21": a["observed21"][ix],
    }


def _validate_family_shapes(a: Mapping) -> int:
    require(isinstance(a, Mapping) and set(a) == FAMILY_KEYS
            and type(a["source_supported"]) is bool)
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1
            and cycle.dtype.kind in "iu" and np.isin(cycle, (1, 2)).all())
    n = len(cycle)
    require(type(a["state192"]) is np.ndarray
            and a["state192"].shape == (n, 192)
            and a["state192"].dtype == np.dtype(np.float64))
    require(type(a["raw43_values"]) is np.ndarray
            and a["raw43_values"].shape == (n, 43)
            and a["raw43_values"].dtype == np.dtype(np.float64))
    for name, shape in (("raw43_observed", (n, 43)), ("observed21", (n, 21))):
        require(type(a[name]) is np.ndarray and a[name].shape == shape
                and a[name].dtype.kind == "b")
    for name in ("state_available", "eligible"):
        require(type(a[name]) is np.ndarray and a[name].shape == (n,)
                and a[name].dtype.kind == "b")
    for name in (
        "age_years", "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2",
        "ogtt_mg_dl", "fasting_insulin_uU_ml", "food_fast_minutes",
        "challenge_draw_minutes", "weights",
    ):
        _float_vector(a, name, n)
    for name in ("female", "race", "education", "pir", "smoking", "roster_index"):
        _int_vector(a, name, n)
    r = len(a["roster_cycle"])
    require(type(a["roster_cycle"]) is np.ndarray
            and a["roster_cycle"].ndim == 1
            and a["roster_cycle"].dtype.kind in "iu")
    for name in ("roster_stratum", "roster_psu"):
        _int_vector(a, name, r)
    require(type(a["roster_weight"]) is np.ndarray
            and a["roster_weight"].shape == (r,)
            and a["roster_weight"].dtype == np.dtype(np.float64))
    return n


def _common_failure(a: Mapping, n: int) -> str | None:
    if not a["source_supported"]:
        return "source"
    if n == 0 or not np.all(a["eligible"]):
        return "support"
    if not np.all(a["state_available"]):
        return "input_unavailable"
    n_g = int(np.count_nonzero(a["cycle"] == 1))
    n_h = int(np.count_nonzero(a["cycle"] == 2))
    if n_g < MIN_N or n_h < MIN_N:
        return "support"
    finite_vectors = (
        "age_years", "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2",
        "ogtt_mg_dl", "fasting_insulin_uU_ml", "food_fast_minutes",
        "challenge_draw_minutes", "weights",
    )
    if (not np.isfinite(a["state192"]).all()
            or not np.isfinite(a["raw43_values"][a["raw43_observed"]]).all()
            or not all(np.isfinite(a[name]).all() for name in finite_vectors)):
        return "input_unavailable"
    if (not np.all(a["observed21"][:, 17] == 0)
            or not np.all(a["weights"] > 0)
            or not np.all(a["fasting_insulin_uU_ml"] >= 1.0)
            or not np.all((a["age_years"] >= 20) & (a["age_years"] <= 79))
            or not np.all(a["age_years"] == np.floor(a["age_years"]))
            or not np.all(a["fasting_glucose_mg_dl"] > 0)
            or not np.all(a["hba1c_percent"] > 0)
            or not np.all(a["bmi_kg_m2"] > 0)
            or not np.all(a["ogtt_mg_dl"] > 0)
            or not np.all(a["food_fast_minutes"] >= 540)
            or not np.all(a["food_fast_minutes"]
                          == np.floor(a["food_fast_minutes"]))
            or not np.all((a["challenge_draw_minutes"] >= 105)
                          & (a["challenge_draw_minutes"] <= 135))
            or not np.all((a["female"] == 0) | (a["female"] == 1))
            or not np.isin(a["race"], (1, 2, 3, 4, 5)).all()
            or not np.isin(a["education"], (0, 1, 2, 3)).all()
            or not np.isin(a["pir"], (0, 1, 2, 3)).all()
            or not np.isin(a["smoking"], (0, 1, 2, 3)).all()):
        return "input_unavailable"
    r = len(a["roster_cycle"])
    if (r == 0 or not np.isin(a["roster_cycle"], (1, 2)).all()
            or not np.all(a["roster_stratum"] > 0)
            or not np.all(a["roster_psu"] > 0)
            or not np.isfinite(a["roster_weight"]).all()
            or not np.all(a["roster_weight"] > 0)
            or np.any(a["roster_index"] < 0)
            or np.any(a["roster_index"] >= r)
            or len(np.unique(a["roster_index"])) != n):
        return "design"
    ri = a["roster_index"]
    if (not np.array_equal(a["roster_cycle"][ri], a["cycle"])
            or not np.array_equal(a["roster_weight"][ri], a["weights"])):
        return "design"
    try:
        d80._qualified_design(1, a["roster_cycle"], a["roster_stratum"],
                              a["roster_psu"])
        d80._qualified_design(2, a["roster_cycle"], a["roster_stratum"],
                              a["roster_psu"])
    except Exception:
        return "design"
    return None


def _h_effect(a: Mapping, h_ix: np.ndarray, branch: str,
              attachment: PrivateAttachment, h_features: np.ndarray,
              design, global_to_local: np.ndarray):
    if attachment.status != "supported":
        return _unsupported(attachment.reason or "unestimable"), {}
    try:
        modifier = score(attachment, h_features)
    except Exception:
        return _unsupported("unestimable"), {}
    if modifier is None:
        return _unsupported("unestimable"), {}
    direction = _family_direction(a, h_ix, branch)
    h_weight = direction["weights"] / float(np.mean(direction["weights"]))
    h_nuisance = _nuisance(direction, attachment._knots)
    x_mean = _attachment_array(attachment._feature_mean_bytes)
    x_scale = _attachment_array(attachment._feature_scale_bytes)
    x = _standardize(h_features, x_mean, x_scale)
    insulin = np.log2(direction["fasting_insulin_uU_ml"])
    centered_insulin = insulin - attachment._insulin_mean
    interaction = centered_insulin * modifier
    base_design = np.column_stack((h_nuisance, x))
    full_design = np.column_stack((base_design, interaction))
    q_base, rank_base, root, _ = _weighted_basis(base_design, h_weight)
    q_full, rank_full, _, _ = _weighted_basis(full_design, h_weight)
    if (q_base is None or q_full is None
            or len(h_ix) - rank_full < MIN_RESIDUAL_DF):
        return _unsupported("design"), {}
    weighted_interaction = root * interaction
    residual_interaction = weighted_interaction - q_base @ (
        q_base.T @ weighted_interaction)
    residual_norm = float(np.linalg.norm(residual_interaction))
    full_interaction_norm = float(np.linalg.norm(weighted_interaction))
    if (not math.isfinite(residual_norm) or not math.isfinite(full_interaction_norm)
            or residual_norm <= SCORE_RELATIVE_TOL * max(1.0, full_interaction_norm)):
        return _unsupported("unestimable"), {}
    outcome = direction["ogtt_mg_dl"]
    weighted_outcome = root * outcome
    residual_outcome = weighted_outcome - q_base @ (q_base.T @ weighted_outcome)
    denominator = float(residual_interaction @ residual_interaction)
    beta = float((residual_interaction @ residual_outcome) / denominator)
    complete_residual = weighted_outcome - q_full @ (q_full.T @ weighted_outcome)
    residual_native = complete_residual / root
    interaction_native = residual_interaction / root
    influence = (h_weight * interaction_native * residual_native / denominator)
    local_index = global_to_local[a["roster_index"][h_ix]]
    if (not np.isfinite(influence).all() or not np.all(local_index >= 0)
            or not math.isfinite(beta)):
        return _unsupported("variance"), {}
    try:
        meat = d80._survey_module().design_meat(influence, local_index, design)
    except Exception:
        return _unsupported("design"), {}
    variance = float(meat[0, 0])
    if not math.isfinite(variance) or variance <= 0:
        return _unsupported("variance"), {}
    se = math.sqrt(variance)
    df = design.df
    critical = float(student_t.ppf(1.0 - (1.0 - INTERVAL_PERCENT / 100.0) / 2.0, df))
    p_value = float(2.0 * student_t.sf(abs(beta / se), df))
    low = beta - critical * se
    high = beta + critical * se
    if not all(math.isfinite(value) for value in (se, critical, p_value, low, high)):
        return _unsupported("variance"), {}
    effect = {
        "status": "supported", "reason": None,
        "beta_mg_dl_per_insulin_doubling_per_G_modifier_SD": float(beta),
        "se_mg_dl": float(se), "ci97_5_low_mg_dl": float(low),
        "ci97_5_high_mg_dl": float(high),
        "p_unadjusted": float(p_value), "p_holm": None,
    }
    trace = {
        "nuisance_rank": rank_base,
        "complete_design_rank": rank_full,
        "design_df": df,
        "interaction_residual_norm": residual_norm,
        "interaction_full_norm": full_interaction_norm,
        "beta": beta,
        "variance": variance,
        "h_features": _private_array(h_features),
        "h_modifier": _private_array(modifier),
        "weighted_interaction_residual": _private_array(residual_interaction),
        "complete_weighted_residual": _private_array(complete_residual),
        "influence": _private_array(influence),
        "design_index": _private_array(local_index),
    }
    return effect, trace


def _holm(effects: dict) -> None:
    ordered = sorted(BRANCHES, key=lambda branch: effects[branch]["p_unadjusted"])
    running = 0.0
    for position, branch in enumerate(ordered):
        candidate = min(1.0, (FAMILY_SIZE - position)
                        * effects[branch]["p_unadjusted"])
        running = max(running, candidate)
        effects[branch]["p_holm"] = float(running)


def _aggregate(effects: dict, counts: dict[str, int | None]) -> dict:
    return {
        "schema": SCHEMA,
        "family_size": FAMILY_SIZE,
        "interval_percent": INTERVAL_PERCENT,
        "eligible_counts": {"G": counts["G"], "H": counts["H"]},
        "effects": {branch: effects[branch] for branch in BRANCHES},
    }


def analyze_family(arrays: Mapping) -> PrivateAnalysis:
    """Fit G directions and H-only interactions on the shared eligible rows."""
    n = _validate_family_shapes(arrays)
    inputs = MappingProxyType({
        key: (_private_array(value) if type(value) is np.ndarray else value)
        for key, value in arrays.items()
    })
    common_reason = _common_failure(arrays, n)
    effects = {branch: _unsupported(common_reason or "source")
               for branch in BRANCHES}
    attachments = {}
    scores = {}
    trace = {}
    counts = {"G": None, "H": None}
    if common_reason is None:
        g_ix = np.flatnonzero(arrays["cycle"] == 1)
        h_ix = np.flatnonzero(arrays["cycle"] == 2)
        counts = {"G": int(len(g_ix)), "H": int(len(h_ix))}
        try:
            h_design, global_to_local = d80._qualified_design(
                2, arrays["roster_cycle"], arrays["roster_stratum"],
                arrays["roster_psu"])
        except Exception:
            common_reason = "design"
            counts = {"G": None, "H": None}
            effects = {branch: _unsupported("design") for branch in BRANCHES}
        if common_reason is None:
            for branch in BRANCHES:
                direction = _family_direction(arrays, g_ix, branch)
                attachment, g_trace = _fit_direction(direction, branch)
                attachments[branch] = attachment
                branch_effect, h_trace = _h_effect(
                    arrays, h_ix, branch, attachment,
                    _family_features(arrays, branch)[h_ix],
                    h_design, global_to_local,
                )
                effects[branch] = branch_effect
                trace[branch] = {"G": g_trace, "H": h_trace}
                if attachment.status == "supported" and branch_effect["status"] == "supported":
                    scores[branch] = {
                        "G": score(attachment, _family_features(arrays, branch)[g_ix]),
                        "H": score(attachment, _family_features(arrays, branch)[h_ix]),
                    }
                else:
                    scores[branch] = {"G": None, "H": None}
    _holm(effects)
    aggregate = _aggregate(effects, counts)
    require(validate_aggregate(aggregate))
    return PrivateAnalysis(
        inputs,
        MappingProxyType(attachments),
        MappingProxyType({branch: MappingProxyType(scores[branch])
                          for branch in scores}),
        MappingProxyType({branch: MappingProxyType(trace[branch])
                          for branch in trace}),
        aggregate,
    )


def validate_aggregate(value: object) -> bool:
    """Validate the aggregate schema."""
    try:
        if not isinstance(value, Mapping) or set(value) != {
                "schema", "family_size", "interval_percent", "eligible_counts",
                "effects"}:
            return False
        if (type(value["schema"]) is not str or value["schema"] != SCHEMA
                or type(value["family_size"]) is not int
                or value["family_size"] != FAMILY_SIZE
                or type(value["interval_percent"]) is not float
                or value["interval_percent"] != INTERVAL_PERCENT):
            return False
        counts = value["eligible_counts"]
        if not isinstance(counts, Mapping) or set(counts) != {"G", "H"}:
            return False
        if (counts["G"] is None) != (counts["H"] is None):
            return False
        if counts["G"] is not None and any(
                type(counts[key]) is not int or counts[key] < MIN_N
                for key in ("G", "H")):
            return False
        effects = value["effects"]
        if not isinstance(effects, Mapping) or tuple(effects.keys()) != BRANCHES:
            return False
        if counts["G"] is None and any(
                effects[branch]["status"] != "unsupported"
                for branch in BRANCHES):
            return False
        for branch in BRANCHES:
            effect = effects[branch]
            if not isinstance(effect, Mapping) or set(effect) != EFFECT_KEYS:
                return False
            if effect["status"] == "unsupported":
                if (type(effect["status"]) is not str
                        or effect["reason"] not in REASONS
                        or type(effect["p_unadjusted"]) is not float
                        or type(effect["p_holm"]) is not float
                        or effect["p_unadjusted"] != 1.0
                        or effect["p_holm"] != 1.0
                        or any(effect[key] is not None for key in (
                            "beta_mg_dl_per_insulin_doubling_per_G_modifier_SD",
                            "se_mg_dl", "ci97_5_low_mg_dl", "ci97_5_high_mg_dl"))):
                    return False
            elif effect["status"] == "supported":
                if (type(effect["status"]) is not str
                        or effect["reason"] is not None):
                    return False
                numeric = tuple(effect[key] for key in (
                    "beta_mg_dl_per_insulin_doubling_per_G_modifier_SD",
                    "se_mg_dl", "ci97_5_low_mg_dl", "ci97_5_high_mg_dl",
                    "p_unadjusted", "p_holm"))
                if (not all(type(x) in (float, int) and math.isfinite(x) for x in numeric)
                        or effect["se_mg_dl"] <= 0
                        or not 0 <= effect["p_unadjusted"] <= 1
                        or not 0 <= effect["p_holm"] <= 1
                        or effect["ci97_5_low_mg_dl"] > effect[
                            "beta_mg_dl_per_insulin_doubling_per_G_modifier_SD"]
                        or effect["beta_mg_dl_per_insulin_doubling_per_G_modifier_SD"] > effect[
                            "ci97_5_high_mg_dl"]):
                    return False
            else:
                return False
        expected = {}
        ordered = sorted(BRANCHES, key=lambda b: effects[b]["p_unadjusted"])
        running = 0.0
        for position, branch in enumerate(ordered):
            running = max(running, min(1.0, (FAMILY_SIZE - position)
                                       * effects[branch]["p_unadjusted"]))
            expected[branch] = running
        return all(math.isclose(effects[branch]["p_holm"], expected[branch],
                                rel_tol=0.0, abs_tol=1e-15)
                   for branch in BRANCHES)
    except Exception:
        return False


def _equal_private(left: object, right: object) -> bool:
    if type(left) is np.ndarray and type(right) is np.ndarray:
        return (left.shape == right.shape and left.dtype == right.dtype
                and left.tobytes(order="C") == right.tobytes(order="C"))
    if isinstance(left, PrivateAttachment) and isinstance(right, PrivateAttachment):
        return all(_equal_private(getattr(left, name), getattr(right, name)) for name in (
            "branch", "status", "reason", "feature_count", "_feature_mean_bytes",
            "_feature_scale_bytes", "_coefficient_bytes", "_knots",
            "_insulin_mean", "_score_center", "_score_scale",
        ))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return (tuple(left.keys()) == tuple(right.keys())
                and all(_equal_private(left[key], right[key]) for key in left))
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(
            _equal_private(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, (float, np.floating)) and isinstance(right, (float, np.floating)):
        return (left == right) or (math.isnan(left) and math.isnan(right))
    return left == right


def exact_private_equal(left: object, right: object) -> bool:
    """Compare exact private replay material without exposing array contents."""
    if not isinstance(left, PrivateAnalysis) or not isinstance(right, PrivateAnalysis):
        return False
    return all(_equal_private(getattr(left, name), getattr(right, name)) for name in (
        "_input_arrays", "_attachments", "_scores", "_trace", "aggregate",
    ))

