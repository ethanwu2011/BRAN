"""D121 liver stiffness analysis. Learns profiles in cycle J and evaluates them with survey methods."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t


ERROR = "bran_liver_stiffness_effect_d121_invalid"
SCHEMA = "bran-liver-stiffness-d121-effect-v1"
BRANCHES = ("bran", "raw")
ENDPOINTS = ("stiffness", "uacr")
EFFECTS = ("bran_stiffness", "raw_stiffness", "bran_uacr", "raw_uacr")
FAMILY_SIZE = 4
INTERVAL_PERCENT = 98.75
MIN_N = 200
MIN_CLASS_N = 50
MIN_RESIDUAL_DF = 20
RANK_EPSILON = np.finfo(np.float64).eps
SCORE_RELATIVE_TOL = 1e-10
REASONS = frozenset({
    "support", "input_unavailable", "design", "unestimable", "variance",
})

INPUT_KEYS = frozenset({
    "age_years", "female", "probe_xl", "bmi", "cap", "stiffness",
    "hba1c", "creatinine", "weight", "cycle", "stratum", "psu",
    "eligible", "renal_eligible", "renal_y", "observed21", "state192",
    "raw86",
})

STIFFNESS_KEYS = frozenset({
    "status", "reason", "n", "df", "log_coefficient", "se_log",
    "ci98_75_low_log", "ci98_75_high_log", "percent_difference",
    "ci98_75_low_percent_difference", "ci98_75_high_percent_difference",
    "p_unadjusted", "p_holm",
})
UACR_KEYS = frozenset({
    "status", "reason", "n", "df", "percentage_points",
    "se_percentage_points", "ci98_75_low_percentage_points",
    "ci98_75_high_percentage_points", "p_unadjusted", "p_holm",
})


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _immutable_array(value: np.ndarray) -> np.ndarray:
    copied = np.ascontiguousarray(np.array(value, copy=True))
    return np.frombuffer(copied.tobytes(), dtype=copied.dtype).reshape(copied.shape)


def _freeze_private(value):
    if type(value) is np.ndarray:
        return _immutable_array(value)
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze_private(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_freeze_private(item) for item in value)
    return value


def _normalized_weights(weight: np.ndarray) -> np.ndarray | None:
    if (weight.ndim != 1 or len(weight) == 0 or not np.isfinite(weight).all()
            or np.any(weight <= 0)):
        return None
    maximum = float(np.max(weight))
    scaled = weight / maximum
    total = float(np.sum(scaled, dtype=np.float64))
    if not math.isfinite(total) or total <= 0:
        return None
    normalized = scaled / total
    if not np.isfinite(normalized).all() or np.any(normalized <= 0):
        return None
    return normalized


def _float_array(arrays: Mapping, name: str, shape: tuple[int, ...]) -> np.ndarray:
    value = arrays[name]
    _require(type(value) is np.ndarray and value.shape == shape
             and value.dtype == np.dtype(np.float64))
    return value


def _int_vector(arrays: Mapping, name: str, n: int) -> np.ndarray:
    value = arrays[name]
    _require(type(value) is np.ndarray and value.shape == (n,)
             and value.dtype.kind in "iu")
    return value


def _bool_vector(arrays: Mapping, name: str, n: int) -> np.ndarray:
    value = arrays[name]
    _require(type(value) is np.ndarray and value.shape == (n,)
             and value.dtype.kind == "b")
    return value


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAttachment:
    """Fixed transformation for one feature branch, fit on cycle J only."""

    branch: str
    status: str
    reason: str | None
    feature_count: int
    _feature_mean: bytes = field(repr=False)
    _feature_scale: bytes = field(repr=False)
    _feature_projection: bytes = field(repr=False)
    _outcome_projection: bytes = field(repr=False)
    _ridge_coefficient: bytes = field(repr=False)
    _score_center: float = field(repr=False)
    _score_scale: float = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD121Attachment redacted>"

    __str__ = __repr__

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    """In-memory exact-fit material together with the aggregate results."""

    _input_arrays: Mapping = field(repr=False)
    _support: Mapping = field(repr=False)
    _attachments: Mapping = field(repr=False)
    _scores: Mapping = field(repr=False)
    _trace: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD121Analysis withheld>"

    __str__ = __repr__

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _float_array_from_bytes(value: bytes, shape: tuple[int, ...]) -> np.ndarray:
    array = np.frombuffer(value, dtype=np.float64)
    _require(array.size == int(np.prod(shape, dtype=np.int64)))
    return array.reshape(shape)


def _unsupported(reason: str, endpoint: str) -> dict:
    _require(reason in REASONS and endpoint in ENDPOINTS)
    base = {
        "status": "unsupported", "reason": reason, "n": None, "df": None,
        "p_unadjusted": 1.0, "p_holm": 1.0,
    }
    if endpoint == "stiffness":
        base.update({
            "log_coefficient": None, "se_log": None,
            "ci98_75_low_log": None, "ci98_75_high_log": None,
            "percent_difference": None,
            "ci98_75_low_percent_difference": None,
            "ci98_75_high_percent_difference": None,
        })
    else:
        base.update({
            "percentage_points": None, "se_percentage_points": None,
            "ci98_75_low_percentage_points": None,
            "ci98_75_high_percentage_points": None,
        })
    return base


def _unsupported_attachment(branch: str, reason: str, feature_count: int) -> PrivateAttachment:
    return PrivateAttachment(
        branch, "unsupported", reason, feature_count, b"", b"", b"", b"", b"",
        math.nan, math.nan,
    )


def _validate_shapes(arrays: Mapping) -> int:
    _require(isinstance(arrays, Mapping) and set(arrays) == INPUT_KEYS)
    cycle = arrays["cycle"]
    _require(type(cycle) is np.ndarray and cycle.ndim == 1
             and cycle.dtype.kind in "iu" and cycle.size > 0
             and np.isin(cycle, (1, 2)).all())
    n = int(cycle.size)
    for name in ("age_years", "bmi", "cap", "stiffness", "hba1c",
                 "creatinine", "weight", "renal_y"):
        _float_array(arrays, name, (n,))
    for name in ("female", "probe_xl"):
        value = arrays[name]
        _require(type(value) is np.ndarray and value.shape == (n,)
                 and value.dtype.kind in "biuf")
    for name in ("stratum", "psu"):
        _int_vector(arrays, name, n)
    for name in ("eligible", "renal_eligible"):
        _bool_vector(arrays, name, n)
    _require(type(arrays["observed21"]) is np.ndarray
             and arrays["observed21"].shape == (n, 21)
             and arrays["observed21"].dtype.kind == "b")
    _require(type(arrays["state192"]) is np.ndarray
             and arrays["state192"].shape == (n, 192)
             and arrays["state192"].dtype == np.dtype(np.float64))
    _require(type(arrays["raw86"]) is np.ndarray
             and arrays["raw86"].shape == (n, 86)
             and arrays["raw86"].dtype == np.dtype(np.float64))
    return n


def _validate_support(support: Mapping) -> tuple[bool, bool]:
    _require(isinstance(support, Mapping) and set(support) == {"primary", "renal"}
             and type(support["primary"]) is bool
             and type(support["renal"]) is bool)
    primary, renal = support["primary"], support["renal"]
    _require(not renal or primary)
    return primary, renal


def _check_source_arrays(arrays: Mapping, support: tuple[bool, bool]) -> str | None:
    cycle = arrays["cycle"]
    eligible = arrays["eligible"]
    renal_eligible = arrays["renal_eligible"]
    primary_supported, renal_supported = support
    if (np.any(renal_eligible & (~eligible | (cycle != 2)))
            or np.any(eligible & ~np.isin(cycle, (1, 2)))
            or np.any(arrays["stratum"] <= 0) or np.any(arrays["psu"] <= 0)):
        return "design"
    l_roster = cycle == 2
    for one_cycle in (1, 2):
        cycle_roster = cycle == one_cycle
        for one_stratum in np.unique(arrays["stratum"][cycle_roster]):
            psus = np.unique(arrays["psu"][cycle_roster
                                            & (arrays["stratum"] == one_stratum)])
            if len(psus) < 2:
                return "design"
    l_strata = np.unique(arrays["stratum"][l_roster])
    l_psu_pairs = np.unique(np.column_stack((arrays["stratum"][l_roster], arrays["psu"][l_roster])), axis=0)
    if len(l_psu_pairs) <= len(l_strata):
        return "design"

    if (np.any(~np.isnan(arrays["state192"][~eligible]))
            or np.any(~np.isnan(arrays["raw86"][~eligible]))):
        return "input_unavailable"
    if (not np.isfinite(arrays["state192"][eligible]).all()
            or not np.isfinite(arrays["raw86"][eligible]).all()):
        return "input_unavailable"
    if (np.any(arrays["observed21"][eligible, 10:12])
            or np.any(arrays["observed21"][eligible, :9].sum(axis=1) < 2)):
        return "input_unavailable"
    raw_values = arrays["raw86"][eligible, :43]
    raw_flags = arrays["raw86"][eligible, 43:]
    if (not np.all((raw_flags == 0.0) | (raw_flags == 1.0))
            or np.any((raw_flags == 0.0) & (raw_values != 0.0))):
        return "input_unavailable"

    for name in ("age_years", "bmi", "cap", "stiffness", "hba1c", "creatinine", "weight"):
        values = arrays[name]
        if not np.isfinite(values[eligible]).all():
            return "input_unavailable"
    for name in ("female", "probe_xl"):
        values = np.asarray(arrays[name], dtype=np.float64)
        if (not np.isfinite(values[eligible]).all()
                or not np.isin(values[eligible], (0.0, 1.0)).all()):
            return "input_unavailable"
    if (np.any((arrays["age_years"][eligible] < 20)
               | (arrays["age_years"][eligible] > 79)
               | (arrays["age_years"][eligible] != np.floor(arrays["age_years"][eligible])))
            or np.any(arrays["bmi"][eligible] <= 0)
            or np.any(arrays["cap"][eligible] <= 0)
            or np.any(arrays["stiffness"][eligible] <= 0)
            or np.any(arrays["hba1c"][eligible] <= 0)
            or np.any(arrays["creatinine"][eligible] <= 0)
            or np.any(arrays["weight"][eligible] <= 0)):
        return "input_unavailable"
    if (renal_eligible.any()
            and (not np.isfinite(arrays["renal_y"][renal_eligible]).all()
                 or not np.isin(arrays["renal_y"][renal_eligible], (0.0, 1.0)).all())):
        return "input_unavailable"

    j_n = int(np.count_nonzero(eligible & (cycle == 1)))
    l_n = int(np.count_nonzero(eligible & (cycle == 2)))
    lr_n = int(np.count_nonzero(renal_eligible & (cycle == 2)))
    if primary_supported and (j_n < MIN_N or l_n < MIN_N):
        raise ValueError(ERROR) from None
    if renal_supported:
        outcome = arrays["renal_y"][renal_eligible]
        if (lr_n < MIN_N or np.count_nonzero(outcome == 0) < MIN_CLASS_N
                or np.count_nonzero(outcome == 1) < MIN_CLASS_N):
            raise ValueError(ERROR) from None
    return None


def _base_nuisance(arrays: Mapping, ix: np.ndarray, endpoint: str) -> np.ndarray:
    age = arrays["age_years"][ix] / 10.0
    bmi = arrays["bmi"][ix] / 5.0
    cap = arrays["cap"][ix] / 50.0
    hba1c = arrays["hba1c"][ix]
    creatinine = np.log(arrays["creatinine"][ix])
    observed = arrays["observed21"][ix]
    valid19 = np.ones(21, dtype=bool)
    valid19[10:12] = False
    observed_fraction = observed[:, valid19].sum(axis=1, dtype=np.float64) / 19.0
    columns = [
        np.ones(len(ix), dtype=np.float64),
        np.asarray(arrays["female"][ix], dtype=np.float64),
        np.asarray(arrays["probe_xl"][ix], dtype=np.float64),
        age, age ** 2, bmi, bmi ** 2, cap, cap ** 2,
        hba1c, hba1c ** 2, creatinine, creatinine ** 2, observed_fraction,
    ]
    if endpoint == "uacr":
        log_stiffness = np.log(arrays["stiffness"][ix])
        columns.extend((log_stiffness, log_stiffness ** 2))
    result = np.column_stack(columns).astype(np.float64, copy=False)
    _require(result.shape[1] == (16 if endpoint == "uacr" else 14)
             and np.isfinite(result).all())
    return result


def _svd_span(design: np.ndarray, weight: np.ndarray):
    if (design.ndim != 2 or design.shape[0] != len(weight)
            or not np.isfinite(design).all() or not np.isfinite(weight).all()
            or np.any(weight <= 0)):
        return None
    root = np.sqrt(weight)
    weighted = root[:, None] * design
    norms = np.linalg.norm(weighted, axis=0)
    if not np.isfinite(norms).all():
        return None
    scaled = np.zeros_like(weighted)
    nonzero = norms > 0
    scaled[:, nonzero] = weighted[:, nonzero] / norms[nonzero]
    try:
        u, singular, vt = np.linalg.svd(scaled, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if (len(singular) == 0 or not np.isfinite(singular).all()
            or singular[0] <= 0):
        return None
    threshold = RANK_EPSILON * max(scaled.shape) * float(singular[0])
    rank = int(np.count_nonzero(singular > threshold))
    if rank <= 0 or not np.isfinite(u[:, :rank]).all():
        return None
    return root, norms, u[:, :rank], singular[:rank], vt[:rank], rank, threshold


def _span_coefficients(span, response: np.ndarray) -> np.ndarray | None:
    root, norms, u, singular, vt, _rank, _threshold = span
    weighted_response = root[:, None] * response if response.ndim == 2 else root * response
    projected = u.T @ weighted_response
    divided = projected / singular.reshape((-1,) + (1,) * (projected.ndim - 1))
    scaled_coefficients = vt.T @ divided
    result = np.zeros_like(scaled_coefficients)
    if result.ndim == 1:
        result[norms > 0] = scaled_coefficients[norms > 0] / norms[norms > 0]
    else:
        result[norms > 0] = scaled_coefficients[norms > 0] / norms[norms > 0, None]
    return result if np.isfinite(result).all() else None


def _feature_statistics(features: np.ndarray, weight: np.ndarray):
    normalized = _normalized_weights(weight)
    if normalized is None:
        return None
    mean = np.sum(normalized[:, None] * features, axis=0, dtype=np.float64)
    centered = features - mean
    variance = np.sum(normalized[:, None] * centered ** 2, axis=0, dtype=np.float64)
    scale = np.sqrt(np.maximum(variance, 0.0))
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
    return mean, scale, standardized, normalized


def _standardize(features: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    result = np.zeros_like(features, dtype=np.float64)
    varying = scale > 0
    result[:, varying] = (features[:, varying] - mean[varying]) / scale[varying]
    return result


def _learn_attachment(arrays: Mapping, j_ix: np.ndarray, branch: str):
    features = arrays["state192"][j_ix] if branch == "bran" else arrays["raw86"][j_ix]
    feature_count = features.shape[1]
    weight = arrays["weight"][j_ix]
    stats = _feature_statistics(features, weight)
    if stats is None:
        return _unsupported_attachment(branch, "unestimable", feature_count), {}
    mean, scale, standardized, normalized_weight = stats
    try:
        nuisance = _base_nuisance(arrays, j_ix, "stiffness")
    except Exception:
        return _unsupported_attachment(branch, "input_unavailable", feature_count), {}
    span = _svd_span(nuisance, normalized_weight)
    if span is None:
        return _unsupported_attachment(branch, "design", feature_count), {}
    root, _norms, q, _singular, _vt, rank, threshold = span
    if len(j_ix) - rank < MIN_RESIDUAL_DF:
        return _unsupported_attachment(branch, "design", feature_count), {}
    feature_projection = _span_coefficients(span, standardized)
    log_stiffness = np.log(arrays["stiffness"][j_ix])
    outcome_projection = _span_coefficients(span, log_stiffness)
    if feature_projection is None or outcome_projection is None:
        return _unsupported_attachment(branch, "unestimable", feature_count), {}
    feature_residual = standardized - nuisance @ feature_projection
    outcome_residual = log_stiffness - nuisance @ outcome_projection
    z_weighted = root[:, None] * feature_residual
    y_weighted = root * outcome_residual
    p = feature_count
    gram = z_weighted.T @ z_weighted
    gram.flat[::p + 1] += 1.0
    rhs = z_weighted.T @ y_weighted
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        return _unsupported_attachment(branch, "unestimable", feature_count), {}
    try:
        coefficient = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return _unsupported_attachment(branch, "unestimable", feature_count), {}
    if not np.isfinite(coefficient).all():
        return _unsupported_attachment(branch, "unestimable", feature_count), {}
    raw_score = feature_residual @ coefficient
    score_center = float(np.sum(normalized_weight * raw_score, dtype=np.float64))
    centered = raw_score - score_center
    score_scale = float(np.sqrt(np.sum(normalized_weight * centered ** 2, dtype=np.float64)))
    rms = float(np.sqrt(np.sum(normalized_weight * raw_score ** 2, dtype=np.float64)))
    if (not all(math.isfinite(x) for x in (score_center, score_scale, rms))
            or score_scale <= SCORE_RELATIVE_TOL * max(1.0, rms)):
        return _unsupported_attachment(branch, "unestimable", feature_count), {}
    attachment = PrivateAttachment(
        branch, "supported", None, feature_count,
        np.ascontiguousarray(mean, dtype=np.float64).tobytes(),
        np.ascontiguousarray(scale, dtype=np.float64).tobytes(),
        np.ascontiguousarray(feature_projection, dtype=np.float64).tobytes(),
        np.ascontiguousarray(outcome_projection, dtype=np.float64).tobytes(),
        np.ascontiguousarray(coefficient, dtype=np.float64).tobytes(),
        score_center, score_scale,
    )
    trace = {
        "feature_mean": _immutable_array(mean),
        "feature_scale": _immutable_array(scale),
        "feature_projection": _immutable_array(feature_projection),
        "outcome_projection": _immutable_array(outcome_projection),
        "ridge_coefficient": _immutable_array(coefficient),
        "standardized_features": _immutable_array(standardized),
        "feature_residual": _immutable_array(feature_residual),
        "outcome_residual": _immutable_array(outcome_residual),
        "ridge_residualized_design_rank": rank,
        "rank_threshold": threshold,
        "score_center": score_center,
        "score_scale": score_scale,
    }
    return attachment, trace


def _score(attachment: PrivateAttachment, arrays: Mapping, ix: np.ndarray) -> np.ndarray | None:
    if attachment.status != "supported":
        return None
    features = arrays["state192"][ix] if attachment.branch == "bran" else arrays["raw86"][ix]
    n = len(ix)
    p = attachment.feature_count
    mean = _float_array_from_bytes(attachment._feature_mean, (p,))
    scale = _float_array_from_bytes(attachment._feature_scale, (p,))
    projection = _float_array_from_bytes(attachment._feature_projection, (14, p))
    coefficient = _float_array_from_bytes(attachment._ridge_coefficient, (p,))
    standardized = _standardize(features, mean, scale)
    try:
        nuisance = _base_nuisance(arrays, ix, "stiffness")
    except Exception:
        return None
    residual = standardized - nuisance @ projection
    raw = residual @ coefficient
    result = (raw - attachment._score_center) / attachment._score_scale
    if not np.isfinite(result).all() or result.shape != (n,):
        return None
    return result


def _full_roster_design(arrays: Mapping):
    ix = np.flatnonzero(arrays["cycle"] == 2)
    if len(ix) == 0:
        return None
    strata = arrays["stratum"][ix]
    psus = arrays["psu"][ix]
    pairs = np.column_stack((strata, psus))
    unique_pairs, pair_inverse = np.unique(pairs, axis=0, return_inverse=True)
    unique_strata = np.unique(strata)
    if any(np.count_nonzero(unique_pairs[:, 0] == h) < 2 for h in unique_strata):
        return None
    df = int(len(unique_pairs) - len(unique_strata))
    if df <= 0:
        return None
    stratum_index = {value: i for i, value in enumerate(unique_strata.tolist())}
    pair_stratum = np.asarray([stratum_index[value] for value in unique_pairs[:, 0]], dtype=np.int64)
    return {
        "roster_ix": ix,
        "unique_pairs": unique_pairs,
        "pair_inverse": pair_inverse,
        "unique_strata": unique_strata,
        "pair_stratum": pair_stratum,
        "df": df,
    }


def _taylor_variance(influence: np.ndarray, domain_ix: np.ndarray,
                     design: Mapping, n_rows: int):
    roster_ix = design["roster_ix"]
    local = np.zeros(len(roster_ix), dtype=np.float64)
    to_local = np.full(n_rows, -1, dtype=np.int64)
    to_local[roster_ix] = np.arange(len(roster_ix), dtype=np.int64)
    local_ix = to_local[domain_ix]
    if np.any(local_ix < 0) or len(local_ix) != len(influence):
        return None
    local[local_ix] = influence
    totals = np.bincount(design["pair_inverse"], weights=local, minlength=len(design["unique_pairs"]))
    variance = 0.0
    cluster_contrib = np.zeros_like(totals)
    for h_index in range(len(design["unique_strata"])):
        members = np.flatnonzero(design["pair_stratum"] == h_index)
        m = len(members)
        if m < 2:
            return None
        centered = totals[members] - float(np.mean(totals[members], dtype=np.float64))
        addition = float(m / (m - 1) * np.sum(centered ** 2, dtype=np.float64))
        if not math.isfinite(addition):
            return None
        variance += addition
        cluster_contrib[members] = centered
    if not math.isfinite(variance) or variance <= 0:
        return None
    return float(variance), local, totals, cluster_contrib


def _evaluate_endpoint(arrays: Mapping, domain: np.ndarray, branch: str,
                       attachment: PrivateAttachment, scores: np.ndarray | None,
                       endpoint: str, design: Mapping):
    if attachment.status != "supported":
        return _unsupported(attachment.reason or "unestimable", endpoint), {}
    if scores is None:
        return _unsupported("unestimable", endpoint), {}
    eligible_ix = np.flatnonzero(domain & (arrays["cycle"] == 2))
    n = len(eligible_ix)
    if n < MIN_N:
        return _unsupported("support", endpoint), {}
    if endpoint == "stiffness":
        outcome = np.log(arrays["stiffness"][eligible_ix])
    else:
        outcome = arrays["renal_y"][eligible_ix]
    if not np.isfinite(outcome).all():
        return _unsupported("input_unavailable", endpoint), {}
    try:
        nuisance = _base_nuisance(arrays, eligible_ix, endpoint)
    except Exception:
        return _unsupported("input_unavailable", endpoint), {}
    weight = _normalized_weights(arrays["weight"][eligible_ix])
    if weight is None:
        return _unsupported("input_unavailable", endpoint), {}
    root = np.sqrt(weight)
    score_domain = scores[eligible_ix]
    base_span = _svd_span(nuisance, weight)
    full_design = np.column_stack((nuisance, score_domain))
    full_span = _svd_span(full_design, weight)
    if base_span is None or full_span is None:
        return _unsupported("design", endpoint), {}
    root_base, _norm_base, q_base, _s_base, _v_base, rank_base, threshold_base = base_span
    root_full, _norm_full, q_full, _s_full, _v_full, rank_full, threshold_full = full_span
    if not np.array_equal(root, root_full) or not np.array_equal(root, root_base):
        return _unsupported("design", endpoint), {}
    if rank_full != rank_base + 1:
        return _unsupported("unestimable", endpoint), {}
    if n - rank_full < MIN_RESIDUAL_DF:
        return _unsupported("design", endpoint), {}
    score_weighted = root * score_domain
    score_residual_weighted = score_weighted - q_base @ (q_base.T @ score_weighted)
    denominator = float(score_residual_weighted @ score_residual_weighted)
    residual_norm = math.sqrt(max(0.0, denominator)) if denominator >= 0 else math.nan
    if (not math.isfinite(denominator) or denominator <= 0
            or not math.isfinite(residual_norm)):
        return _unsupported("unestimable", endpoint), {}
    y_weighted = root * outcome
    y_residual_base = y_weighted - q_base @ (q_base.T @ y_weighted)
    beta = float(score_residual_weighted @ y_residual_base / denominator)
    full_residual_weighted = y_weighted - q_full @ (q_full.T @ y_weighted)
    if not math.isfinite(beta) or not np.isfinite(full_residual_weighted).all():
        return _unsupported("variance", endpoint), {}
    score_native = score_residual_weighted / root
    residual_native = full_residual_weighted / root
    influence = weight * score_native * residual_native / denominator
    variance_result = _taylor_variance(influence, eligible_ix, design, len(arrays["cycle"]))
    if variance_result is None:
        return _unsupported("variance", endpoint), {}
    variance, full_roster_influence, cluster_totals, cluster_centered = variance_result
    se = math.sqrt(variance)
    df = design["df"]
    critical = float(student_t.ppf(1.0 - (1.0 - INTERVAL_PERCENT / 100.0) / 2.0, df))
    p_value = float(2.0 * student_t.sf(abs(beta / se), df))
    low, high = beta - critical * se, beta + critical * se
    if not all(math.isfinite(value) for value in (se, critical, p_value, low, high)):
        return _unsupported("variance", endpoint), {}
    if endpoint == "stiffness":
        try:
            estimate = 100.0 * math.expm1(beta)
            low_percent = 100.0 * math.expm1(low)
            high_percent = 100.0 * math.expm1(high)
        except OverflowError:
            return _unsupported("variance", endpoint), {}
        if not all(math.isfinite(v) for v in (estimate, low_percent, high_percent)):
            return _unsupported("variance", endpoint), {}
        effect = {
            "status": "supported", "reason": None, "n": int(n), "df": int(df),
            "log_coefficient": float(beta), "se_log": float(se),
            "ci98_75_low_log": float(low), "ci98_75_high_log": float(high),
            "percent_difference": float(estimate),
            "ci98_75_low_percent_difference": float(low_percent),
            "ci98_75_high_percent_difference": float(high_percent),
            "p_unadjusted": float(p_value), "p_holm": None,
        }
    else:
        effect = {
            "status": "supported", "reason": None, "n": int(n), "df": int(df),
            "percentage_points": float(100.0 * beta),
            "se_percentage_points": float(100.0 * se),
            "ci98_75_low_percentage_points": float(100.0 * low),
            "ci98_75_high_percentage_points": float(100.0 * high),
            "p_unadjusted": float(p_value), "p_holm": None,
        }
    full_influence = np.zeros(len(arrays["cycle"]), dtype=np.float64)
    full_influence[eligible_ix] = influence
    trace = {
        "nuisance_rank": rank_base,
        "full_design_rank": rank_full,
        "rank_threshold_base": threshold_base,
        "rank_threshold_full": threshold_full,
        "design_df": df,
        "score_residual_norm": residual_norm,
        "coefficient": beta,
        "variance": variance,
        "score": _immutable_array(score_domain),
        "outcome": _immutable_array(outcome),
        "weight": _immutable_array(weight),
        "residual_weighted": _immutable_array(full_residual_weighted),
        "score_residual_weighted": _immutable_array(score_residual_weighted),
        "influence_domain": _immutable_array(influence),
        "influence_full_roster": _immutable_array(full_influence),
        "l_roster_ix": _immutable_array(design["roster_ix"]),
        "cluster_totals": _immutable_array(cluster_totals),
        "cluster_centered": _immutable_array(cluster_centered),
    }
    return effect, trace


def _holm(effects: dict) -> None:
    ordered = sorted(EFFECTS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for position, key in enumerate(ordered):
        running = max(running, min(1.0, (FAMILY_SIZE - position)
                                   * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def _aggregate(effects: Mapping) -> dict:
    return {
        "schema": SCHEMA,
        "family_size": FAMILY_SIZE,
        "interval_percent": INTERVAL_PERCENT,
        "effects": {key: effects[key] for key in EFFECTS},
    }


def analyze(arrays: Mapping, support: Mapping) -> PrivateAnalysis:
    """Learn J-only directions and evaluate the fixed four-position family."""
    n = _validate_shapes(arrays)
    support_values = _validate_support(support)
    copied_inputs = MappingProxyType({
        key: _immutable_array(value) if type(value) is np.ndarray else value
        for key, value in arrays.items()
    })
    copied_support = MappingProxyType({"primary": support_values[0], "renal": support_values[1]})
    failure = _check_source_arrays(arrays, support_values)
    primary_supported, renal_supported = support_values
    effects = {key: _unsupported("support", "stiffness" if key.endswith("stiffness") else "uacr")
               for key in EFFECTS}
    attachments: dict[str, PrivateAttachment] = {}
    scores: dict[str, dict[str, np.ndarray | None]] = {}
    trace: dict[str, object] = {"validation_failure": failure, "n_rows": n}

    if failure is None and not primary_supported:
        failure = "support"
    if failure is None:
        l_design = _full_roster_design(arrays)
        if l_design is None:
            failure = "design"
        else:
            trace["full_l_design"] = {
                "df": l_design["df"],
                "unique_pairs": _immutable_array(l_design["unique_pairs"]),
                "unique_strata": _immutable_array(l_design["unique_strata"]),
            }

    if failure is not None:
        reason = failure if failure in REASONS else "input_unavailable"
        for key in EFFECTS:
            endpoint = "stiffness" if key.endswith("stiffness") else "uacr"
            effects[key] = _unsupported(reason, endpoint)
    else:
        j_ix = np.flatnonzero(arrays["eligible"] & (arrays["cycle"] == 1))
        l_primary_domain = arrays["eligible"] & (arrays["cycle"] == 2)
        l_renal_domain = arrays["renal_eligible"] & (arrays["cycle"] == 2)
        for branch in BRANCHES:
            attachment, fit_trace = _learn_attachment(arrays, j_ix, branch)
            attachments[branch] = attachment
            try:
                score_vector = _score(attachment, arrays, np.flatnonzero(arrays["eligible"]))
            except Exception:
                score_vector = None
            eligible_ix = np.flatnonzero(arrays["eligible"])
            all_scores = np.full(n, np.nan, dtype=np.float64)
            if score_vector is not None and score_vector.shape == (len(eligible_ix),):
                all_scores[eligible_ix] = score_vector
            else:
                score_vector = None
            scores[branch] = {"all": _immutable_array(all_scores)}
            trace[branch] = {"J": fit_trace}
            if attachment.status == "supported" and score_vector is None:
                stiffness_effect = _unsupported("unestimable", "stiffness")
                uacr_effect = _unsupported("unestimable", "uacr")
                stiffness_trace = {}
                uacr_trace = {}
            else:
                stiffness_effect, stiffness_trace = _evaluate_endpoint(
                    arrays, l_primary_domain, branch, attachment, all_scores,
                    "stiffness", l_design,
                )
                if renal_supported:
                    uacr_effect, uacr_trace = _evaluate_endpoint(
                        arrays, l_renal_domain, branch, attachment, all_scores,
                        "uacr", l_design,
                    )
                else:
                    uacr_effect = _unsupported("support", "uacr")
                    uacr_trace = {}
            effects[f"{branch}_stiffness"] = stiffness_effect
            effects[f"{branch}_uacr"] = uacr_effect
            trace[branch]["L_stiffness"] = stiffness_trace
            trace[branch]["L_uacr"] = uacr_trace
            scores[branch]["J"] = _immutable_array(all_scores[j_ix])
            scores[branch]["L_primary"] = _immutable_array(all_scores[np.flatnonzero(l_primary_domain)])
            scores[branch]["L_renal"] = (_immutable_array(all_scores[np.flatnonzero(l_renal_domain)])
                                           if renal_supported else None)

    _holm(effects)
    aggregate = _aggregate(effects)
    _require(validate_aggregate(aggregate))
    return PrivateAnalysis(
        copied_inputs, copied_support, MappingProxyType(attachments),
        MappingProxyType({key: MappingProxyType(value) for key, value in scores.items()}),
        _freeze_private(trace), aggregate,
    )


def validate_aggregate(value: object) -> bool:
    """Validate the four-effect aggregate, including its fixed keys and count floors."""
    try:
        if not isinstance(value, Mapping) or set(value) != {
                "schema", "family_size", "interval_percent", "effects"}:
            return False
        if (type(value["schema"]) is not str or value["schema"] != SCHEMA
                or type(value["family_size"]) is not int
                or value["family_size"] != FAMILY_SIZE
                or type(value["interval_percent"]) is not float
                or value["interval_percent"] != INTERVAL_PERCENT):
            return False
        effects = value["effects"]
        if not isinstance(effects, Mapping) or set(effects) != set(EFFECTS):
            return False
        for key in EFFECTS:
            endpoint = "stiffness" if key.endswith("stiffness") else "uacr"
            effect = effects[key]
            expected_keys = STIFFNESS_KEYS if endpoint == "stiffness" else UACR_KEYS
            if not isinstance(effect, Mapping) or set(effect) != expected_keys:
                return False
            if effect["status"] == "unsupported":
                numerical = [field for field in expected_keys if field not in {
                    "status", "reason", "n", "df", "p_unadjusted", "p_holm"}]
                if (type(effect["status"]) is not str
                        or effect["reason"] not in REASONS
                        or effect["n"] is not None or effect["df"] is not None
                        or type(effect["p_unadjusted"]) is not float
                        or type(effect["p_holm"]) is not float
                        or effect["p_unadjusted"] != 1.0 or effect["p_holm"] != 1.0
                        or any(effect[field] is not None for field in numerical)):
                    return False
            elif effect["status"] == "supported":
                if (type(effect["status"]) is not str or effect["reason"] is not None
                        or type(effect["n"]) is not int or effect["n"] < MIN_N
                        or type(effect["df"]) is not int or effect["df"] <= 0
                        or type(effect["p_unadjusted"]) is not float
                        or type(effect["p_holm"]) is not float
                        or not 0 <= effect["p_unadjusted"] <= 1
                        or not 0 <= effect["p_holm"] <= 1):
                    return False
                if endpoint == "stiffness":
                    values = [effect[name] for name in (
                        "log_coefficient", "se_log", "ci98_75_low_log",
                        "ci98_75_high_log", "percent_difference",
                        "ci98_75_low_percent_difference",
                        "ci98_75_high_percent_difference")]
                    if (not all(type(x) is float and math.isfinite(x) for x in values)
                            or effect["se_log"] <= 0
                            or not effect["ci98_75_low_log"] <= effect["log_coefficient"] <= effect["ci98_75_high_log"]
                            or not effect["ci98_75_low_percent_difference"] <= effect["percent_difference"] <= effect["ci98_75_high_percent_difference"]
                            or not math.isclose(effect["percent_difference"],
                                                100.0 * math.expm1(effect["log_coefficient"]),
                                                rel_tol=1e-12, abs_tol=1e-12)
                            or not math.isclose(effect["ci98_75_low_percent_difference"],
                                                100.0 * math.expm1(effect["ci98_75_low_log"]),
                                                rel_tol=1e-12, abs_tol=1e-12)
                            or not math.isclose(effect["ci98_75_high_percent_difference"],
                                                100.0 * math.expm1(effect["ci98_75_high_log"]),
                                                rel_tol=1e-12, abs_tol=1e-12)):
                        return False
                else:
                    values = [effect[name] for name in (
                        "percentage_points", "se_percentage_points",
                        "ci98_75_low_percentage_points", "ci98_75_high_percentage_points")]
                    if (not all(type(x) is float and math.isfinite(x) for x in values)
                            or effect["se_percentage_points"] <= 0
                            or not effect["ci98_75_low_percentage_points"] <= effect["percentage_points"] <= effect["ci98_75_high_percentage_points"]):
                        return False
            else:
                return False
        expected = {}
        ordered = sorted(EFFECTS, key=lambda name: effects[name]["p_unadjusted"])
        running = 0.0
        for index, key in enumerate(ordered):
            running = max(running, min(1.0, (FAMILY_SIZE - index)
                                       * effects[key]["p_unadjusted"]))
            expected[key] = running
        return all(math.isclose(effects[key]["p_holm"], expected[key],
                                rel_tol=0.0, abs_tol=1e-15)
                   for key in EFFECTS)
    except Exception:
        return False


def _private_equal(left: object, right: object) -> bool:
    if type(left) is np.ndarray and type(right) is np.ndarray:
        return (left.shape == right.shape and left.dtype == right.dtype
                and left.tobytes(order="C") == right.tobytes(order="C"))
    if isinstance(left, PrivateAttachment) and isinstance(right, PrivateAttachment):
        return all(_private_equal(getattr(left, name), getattr(right, name)) for name in (
            "branch", "status", "reason", "feature_count", "_feature_mean",
            "_feature_scale", "_feature_projection", "_outcome_projection",
            "_ridge_coefficient", "_score_center", "_score_scale"))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return (tuple(left.keys()) == tuple(right.keys())
                and all(_private_equal(left[key], right[key]) for key in left))
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        return len(left) == len(right) and all(
            _private_equal(a, b) for a, b in zip(left, right, strict=True))
    if isinstance(left, (float, np.floating)) and isinstance(right, (float, np.floating)):
        return (left == right) or (math.isnan(float(left)) and math.isnan(float(right)))
    return left == right


def exact_private_equal(left: object, right: object) -> bool:
    """Compare in-memory replay material exactly without returning array contents."""
    if not isinstance(left, PrivateAnalysis) or not isinstance(right, PrivateAnalysis):
        return False
    return all(_private_equal(getattr(left, name), getattr(right, name)) for name in (
        "_input_arrays", "_support", "_attachments", "_scores", "_trace", "aggregate"))
