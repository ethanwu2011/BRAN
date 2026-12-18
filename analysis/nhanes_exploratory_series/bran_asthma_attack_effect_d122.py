"""D122 asthma-attack profiles fitted on NHANES F and survey evaluation on NHANES G. No I/O."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

from bran_liver_stiffness_effect_d121 import (
    _feature_statistics, _freeze_private, _immutable_array,
    _normalized_weights, _span_coefficients, _standardize, _svd_span,
    _taylor_variance,
)


ERROR = "bran_asthma_attack_effect_d122_invalid"
SCHEMA = "bran-asthma-attack-d122-effect-v1"
BRANCHES = ("bran", "raw")
CBC_FIELDS = ("hct", "hemoglobin", "mch", "mchc", "mcv", "plt", "rbc", "rdw", "wbc")
EFFECTS = ("bran_attack", "raw_attack")
DESCRIPTIONS = tuple(f"{branch}_{name}" for branch in BRANCHES for name in CBC_FIELDS)
FAMILY_SIZE = 2
INTERVAL_PERCENT = 97.5
MIN_N = 200
MIN_CLASS_N = 50
MIN_DESCRIPTION_N = 100
MIN_RESIDUAL_DF = 20
SCORE_RELATIVE_TOL = 1e-10
REASONS = frozenset({"support", "design", "unestimable", "variance"})
FLOAT_VECTORS = (
    "age_years", "female", "bmi", "height_m", "fev1_l", "fev1_fvc",
    "eosinophils", "current_smoker", "former_smoker", "medication",
    "attack", "weight",
)
INPUT_KEYS = frozenset(FLOAT_VECTORS) | {
    "values21", "observed21", "cycle", "stratum", "psu", "eligible",
    "state192", "raw86",
}
EFFECT_KEYS = frozenset({
    "status", "reason", "n", "df", "percentage_points",
    "se_percentage_points", "ci97_5_low_percentage_points",
    "ci97_5_high_percentage_points", "p_unadjusted", "p_holm",
})
EFFECT_NUMERIC = (
    "percentage_points", "se_percentage_points",
    "ci97_5_low_percentage_points", "ci97_5_high_percentage_points",
)


def _require(condition) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAttachment:
    branch: str
    feature_count: int
    status: str
    reason: str | None
    _parameters: Mapping = field(repr=False)

    def __repr__(self):
        return "<PrivateD122Attachment redacted>"

    __str__ = __repr__

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    _input_arrays: Mapping = field(repr=False)
    _support: Mapping = field(repr=False)
    _attachments: Mapping = field(repr=False)
    _scores: Mapping = field(repr=False)
    _trace: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self):
        return "<PrivateD122Analysis withheld>"

    __str__ = __repr__

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _array(arrays, name, shape, dtype):
    value = arrays[name]
    _require(type(value) is np.ndarray and value.shape == shape
             and value.dtype == np.dtype(dtype))
    return value


def _validate_input(arrays, support):
    _require(isinstance(arrays, Mapping) and set(arrays) == INPUT_KEYS)
    _require(isinstance(support, Mapping) and set(support) == {"primary"}
             and type(support["primary"]) is bool)
    cycle = arrays["cycle"]
    _require(type(cycle) is np.ndarray and cycle.ndim == 1 and len(cycle) > 0)
    n = len(cycle)
    _array(arrays, "cycle", (n,), np.int8)
    _require(np.isin(cycle, (6, 7)).all())
    for name in FLOAT_VECTORS:
        _array(arrays, name, (n,), np.float64)
    for name in ("stratum", "psu"):
        _require(np.all(_array(arrays, name, (n,), np.int64) > 0))
    eligible = _array(arrays, "eligible", (n,), np.bool_)
    observed = _array(arrays, "observed21", (n, 21), np.bool_)
    values = _array(arrays, "values21", (n, 21), np.float64)
    _array(arrays, "state192", (n, 192), np.float64)
    _array(arrays, "raw86", (n, 86), np.float64)
    _require(not observed[:, 9:].any() and np.isnan(values[~observed]).all())
    _require(np.isfinite(values[observed]).all())
    for column in range(9):
        measured = values[observed[:, column], column]
        _require(np.all(measured >= 0) if column == 5 else np.all(measured > 0))
    _require(observed[eligible, 8].all()
             and np.all(observed[eligible, :9].sum(axis=1) >= 2))
    for name in FLOAT_VECTORS:
        _require(np.isfinite(arrays[name][eligible]).all())
    age = arrays["age_years"][eligible]
    _require(np.all((age >= 20) & (age <= 79) & (age == np.floor(age))))
    for name in ("bmi", "height_m", "fev1_l", "fev1_fvc", "weight"):
        _require(np.all(arrays[name][eligible] > 0))
    _require(np.all(arrays["eosinophils"][eligible] >= 0))
    for name in ("female", "current_smoker", "former_smoker", "medication", "attack"):
        _require(np.isin(arrays[name][eligible], (0.0, 1.0)).all())
    _require(np.all(arrays["current_smoker"][eligible]
                    + arrays["former_smoker"][eligible] <= 1))
    meets_support = True
    for one_cycle in (6, 7):
        roster = cycle == one_cycle
        _require(roster.any())
        for stratum in np.unique(arrays["stratum"][roster]):
            _require(len(np.unique(arrays["psu"][roster & (arrays["stratum"] == stratum)])) >= 2)
        outcome = arrays["attack"][eligible & roster]
        meets_support &= (len(outcome) >= MIN_N
                          and np.count_nonzero(outcome == 0) >= MIN_CLASS_N
                          and np.count_nonzero(outcome == 1) >= MIN_CLASS_N)
    _require(support["primary"] == bool(meets_support))
    if support["primary"]:
        for name in ("state192", "raw86"):
            _require(np.isfinite(arrays[name][eligible]).all()
                     and np.isnan(arrays[name][~eligible]).all())
        raw = arrays["raw86"][eligible]
        _require(np.isin(raw[:, 43:], (0.0, 1.0)).all()
                 and np.all(raw[:, :43][raw[:, 43:] == 0] == 0))
    return n


def _nuisance(arrays, ix):
    age = arrays["age_years"][ix] / 10.0
    height = arrays["height_m"][ix]
    bmi = arrays["bmi"][ix] / 5.0
    fev1 = arrays["fev1_l"][ix]
    ratio = arrays["fev1_fvc"][ix]
    eos = np.log1p(arrays["eosinophils"][ix])
    wbc = np.log(arrays["values21"][ix, 8])
    result = np.column_stack((
        np.ones(len(ix)), arrays["female"][ix], age, age**2,
        height, height**2, bmi, bmi**2, fev1, fev1**2, ratio, ratio**2,
        eos, eos**2, wbc, wbc**2, arrays["current_smoker"][ix],
        arrays["former_smoker"][ix], arrays["medication"][ix],
        arrays["observed21"][ix, :9].sum(axis=1) / 9.0,
    )).astype(np.float64)
    _require(result.shape == (len(ix), 20) and np.isfinite(result).all())
    return result


def _unsupported(reason):
    return dict(status="unsupported", reason=reason, n=None, df=None,
                percentage_points=None, se_percentage_points=None,
                ci97_5_low_percentage_points=None, ci97_5_high_percentage_points=None,
                p_unadjusted=1.0, p_holm=1.0)


def _unavailable_attachment(branch, reason):
    return PrivateAttachment(branch, 192 if branch == "bran" else 86,
                             "unsupported", reason, MappingProxyType({}))


def _learn(arrays, ix, branch):
    features = arrays["state192" if branch == "bran" else "raw86"][ix]
    stats = _feature_statistics(features, arrays["weight"][ix])
    if stats is None:
        return _unavailable_attachment(branch, "unestimable"), {}
    mean, scale, standardized, weight = stats
    context = _nuisance(arrays, ix)
    span = _svd_span(context, weight)
    if span is None or len(ix) - span[5] < MIN_RESIDUAL_DF:
        return _unavailable_attachment(branch, "design"), {}
    feature_projection = _span_coefficients(span, standardized)
    outcome_projection = _span_coefficients(span, arrays["attack"][ix])
    if feature_projection is None or outcome_projection is None:
        return _unavailable_attachment(branch, "unestimable"), {}
    root, q = span[0], span[2]
    original_weighted_features = root[:, None] * standardized
    original_weighted_outcome = root * arrays["attack"][ix]
    weighted_features = original_weighted_features - q @ (q.T @ original_weighted_features)
    weighted_outcome = original_weighted_outcome - q @ (q.T @ original_weighted_outcome)
    residual_features = weighted_features / root[:, None]
    residual_outcome = weighted_outcome / root
    gram = weighted_features.T @ weighted_features + np.eye(features.shape[1])
    rhs = weighted_features.T @ weighted_outcome
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        return _unavailable_attachment(branch, "unestimable"), {}
    try:
        coefficient = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return _unavailable_attachment(branch, "unestimable"), {}
    score = residual_features @ coefficient
    center = float(weight @ score)
    scale_score = float(np.sqrt(weight @ ((score - center)**2)))
    rms = float(np.sqrt(weight @ (score**2)))
    if (not np.isfinite(coefficient).all()
            or not all(math.isfinite(v) for v in (center, scale_score, rms))
            or scale_score <= SCORE_RELATIVE_TOL * max(1.0, rms)):
        return _unavailable_attachment(branch, "unestimable"), {}
    parameters = _freeze_private(dict(
        mean=mean, scale=scale, feature_projection=feature_projection,
        outcome_projection=outcome_projection, coefficient=coefficient,
        score_center=center, score_scale=scale_score,
    ))
    trace = dict(weight=weight, context=context, residual_features=residual_features,
                 residual_outcome=residual_outcome, rank=span[5], threshold=span[6],
                 fitted_score=(score - center) / scale_score)
    return PrivateAttachment(branch, features.shape[1], "supported", None, parameters), trace


def _score(attachment, arrays, ix):
    p = attachment._parameters
    features = arrays["state192" if attachment.branch == "bran" else "raw86"][ix]
    residual = (_standardize(features, p["mean"], p["scale"])
                - _nuisance(arrays, ix) @ p["feature_projection"])
    score = (residual @ p["coefficient"] - p["score_center"]) / p["score_scale"]
    return score if np.isfinite(score).all() else None


def _design(arrays):
    ix = np.flatnonzero(arrays["cycle"] == 7)
    strata = arrays["stratum"][ix]
    pairs, inverse = np.unique(np.column_stack((strata, arrays["psu"][ix])),
                               axis=0, return_inverse=True)
    unique_strata = np.unique(strata)
    stratum_map = {v: i for i, v in enumerate(unique_strata.tolist())}
    return dict(roster_ix=ix, unique_pairs=pairs, pair_inverse=inverse,
                unique_strata=unique_strata,
                pair_stratum=np.array([stratum_map[v] for v in pairs[:, 0]], dtype=np.int64),
                df=int(len(pairs) - len(unique_strata)))


def _evaluate(arrays, ix, scores, design):
    context = _nuisance(arrays, ix)
    weight = _normalized_weights(arrays["weight"][ix])
    if weight is None:
        return _unsupported("unestimable"), {}
    score = scores[ix]
    full = np.column_stack((context, score))
    base_span, full_span = _svd_span(context, weight), _svd_span(full, weight)
    if base_span is None or full_span is None:
        return _unsupported("design"), {}
    if full_span[5] != base_span[5] + 1:
        return _unsupported("unestimable"), {}
    if len(ix) - full_span[5] < MIN_RESIDUAL_DF:
        return _unsupported("design"), {}
    root, qb, qf = np.sqrt(weight), base_span[2], full_span[2]
    sw = root * score
    sr = sw - qb @ (qb.T @ sw)
    denominator = float(sr @ sr)
    if not math.isfinite(denominator) or denominator <= 0:
        return _unsupported("unestimable"), {}
    yw = root * arrays["attack"][ix]
    yr = yw - qb @ (qb.T @ yw)
    beta = float(sr @ yr / denominator)
    full_residual = yw - qf @ (qf.T @ yw)
    influence = sr * full_residual / denominator
    variance_parts = _taylor_variance(influence, ix, design, len(arrays["cycle"]))
    if variance_parts is None or not math.isfinite(beta):
        return _unsupported("variance"), {}
    variance, roster_influence, totals, centered = variance_parts
    se = math.sqrt(variance)
    df = design["df"]
    critical = float(student_t.ppf(0.9875, df))
    pvalue = float(2 * student_t.sf(abs(beta / se), df))
    low, high = beta - critical * se, beta + critical * se
    if not all(math.isfinite(v) for v in (se, critical, pvalue, low, high)):
        return _unsupported("variance"), {}
    result = dict(status="supported", reason=None, n=int(len(ix)), df=int(df),
                  percentage_points=float(100 * beta), se_percentage_points=float(100 * se),
                  ci97_5_low_percentage_points=float(100 * low),
                  ci97_5_high_percentage_points=float(100 * high),
                  p_unadjusted=pvalue, p_holm=1.0)
    trace = dict(context=context, score=score, weight=weight,
                 base_rank=base_span[5], full_rank=full_span[5],
                 full_residual_weighted=full_residual,
                 score_residual_weighted=sr, influence=influence,
                 roster_influence=roster_influence, cluster_totals=totals,
                 cluster_centered=centered, coefficient=beta, variance=variance)
    return result, trace


def _describe(arrays, f_ix, scores, branch):
    result = {}
    for column, name in enumerate(CBC_FIELDS):
        item = {"available": False, "correlation": None}
        ix = f_ix[arrays["observed21"][f_ix, column]]
        if len(ix) >= MIN_DESCRIPTION_N and scores is not None:
            weight = _normalized_weights(arrays["weight"][ix])
            if weight is not None:
                x, y = scores[ix], arrays["values21"][ix, column]
                xc, yc = x - weight @ x, y - weight @ y
                vx, vy = float(weight @ (xc**2)), float(weight @ (yc**2))
                if (np.any(x != x[0]) and np.any(y != y[0])
                        and math.isfinite(vx) and math.isfinite(vy) and vx > 0 and vy > 0):
                    correlation = float(weight @ ((xc / math.sqrt(vx)) * (yc / math.sqrt(vy))))
                    if math.isfinite(correlation) and abs(correlation) <= 1 + 1e-12:
                        item = {"available": True, "correlation": float(np.clip(correlation, -1, 1))}
        result[f"{branch}_{name}"] = item
    return result


def _holm(effects):
    running = 0.0
    for position, key in enumerate(sorted(EFFECTS, key=lambda k: effects[k]["p_unadjusted"])):
        running = max(running, min(1.0, (FAMILY_SIZE - position) * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def analyze(arrays: Mapping, support: Mapping) -> PrivateAnalysis:
    """Fit only F attachments and evaluate the fixed G family."""
    n = _validate_input(arrays, support)
    effects = {key: _unsupported("support") for key in EFFECTS}
    descriptions = {key: {"available": False, "correlation": None} for key in DESCRIPTIONS}
    attachments, scores, trace = {}, {}, {}
    if support["primary"]:
        f_ix = np.flatnonzero(arrays["eligible"] & (arrays["cycle"] == 6))
        g_ix = np.flatnonzero(arrays["eligible"] & (arrays["cycle"] == 7))
        design = _design(arrays)
        trace["design"] = design
        for branch in BRANCHES:
            attachment, fit_trace = _learn(arrays, f_ix, branch)
            attachments[branch] = attachment
            trace[branch] = {"F": fit_trace, "G": {}}
            vector = np.full(n, np.nan, dtype=np.float64)
            if attachment.status == "supported":
                f_score = fit_trace["fitted_score"]
                vector[f_ix] = f_score
                descriptions.update(_describe(arrays, f_ix, vector, branch))
                g_score = _score(attachment, arrays, g_ix)
                if g_score is not None:
                    vector[g_ix] = g_score
                    effects[f"{branch}_attack"], trace[branch]["G"] = _evaluate(arrays, g_ix, vector, design)
                else:
                    effects[f"{branch}_attack"] = _unsupported("unestimable")
            else:
                effects[f"{branch}_attack"] = _unsupported(attachment.reason)
            scores[branch] = vector
    _holm(effects)
    aggregate = dict(schema=SCHEMA, family_size=FAMILY_SIZE, interval_percent=INTERVAL_PERCENT,
                     effects=effects, descriptions=descriptions)
    _require(validate_aggregate(aggregate))
    return PrivateAnalysis(_freeze_private(arrays), _freeze_private(support),
                           _freeze_private(attachments), _freeze_private(scores),
                           _freeze_private(trace), aggregate)


def validate_aggregate(value) -> bool:
    """Validate the fixed aggregate schema."""
    try:
        if (not isinstance(value, Mapping) or set(value) != {
                "schema", "family_size", "interval_percent", "effects", "descriptions"}
                or type(value["schema"]) is not str or value["schema"] != SCHEMA
                or type(value["family_size"]) is not int or value["family_size"] != FAMILY_SIZE
                or type(value["interval_percent"]) is not float or value["interval_percent"] != INTERVAL_PERCENT):
            return False
        effects, descriptions = value["effects"], value["descriptions"]
        if (not isinstance(effects, Mapping) or set(effects) != set(EFFECTS)
                or not isinstance(descriptions, Mapping) or set(descriptions) != set(DESCRIPTIONS)):
            return False
        for key in EFFECTS:
            effect = effects[key]
            if not isinstance(effect, Mapping) or set(effect) != EFFECT_KEYS:
                return False
            if type(effect["status"]) is not str:
                return False
            if effect["status"] == "unsupported":
                if (type(effect["reason"]) is not str or effect["reason"] not in REASONS
                        or any(effect[k] is not None for k in (*EFFECT_NUMERIC, "n", "df"))
                        or type(effect["p_unadjusted"]) is not float or effect["p_unadjusted"] != 1.0
                        or type(effect["p_holm"]) is not float or effect["p_holm"] != 1.0):
                    return False
            elif effect["status"] == "supported":
                if (effect["reason"] is not None or type(effect["n"]) is not int or effect["n"] < MIN_N
                        or type(effect["df"]) is not int or effect["df"] <= 0
                        or not all(type(effect[k]) is float and math.isfinite(effect[k])
                                   for k in (*EFFECT_NUMERIC, "p_unadjusted", "p_holm"))
                        or effect["se_percentage_points"] <= 0
                        or not 0 <= effect["p_unadjusted"] <= 1 or not 0 <= effect["p_holm"] <= 1):
                    return False
                beta, se = effect["percentage_points"], effect["se_percentage_points"]
                critical = float(student_t.ppf(0.9875, effect["df"]))
                expected = (beta - critical * se, beta + critical * se,
                            float(2 * student_t.sf(abs(beta / se), effect["df"])))
                actual = (effect["ci97_5_low_percentage_points"], effect["ci97_5_high_percentage_points"],
                          effect["p_unadjusted"])
                if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                           for a, b in zip(actual, expected, strict=True)):
                    return False
            else:
                return False
        copied = {key: dict(effects[key]) for key in EFFECTS}
        _holm(copied)
        if not all(math.isclose(effects[key]["p_holm"], copied[key]["p_holm"],
                                rel_tol=0.0, abs_tol=1e-15) for key in EFFECTS):
            return False
        supported = [effects[key] for key in EFFECTS if effects[key]["status"] == "supported"]
        if len(supported) == 2 and any(supported[0][key] != supported[1][key] for key in ("n", "df")):
            return False
        for item in descriptions.values():
            if (not isinstance(item, Mapping) or set(item) != {"available", "correlation"}
                    or type(item["available"]) is not bool):
                return False
            if item["available"]:
                if (type(item["correlation"]) is not float or not math.isfinite(item["correlation"])
                        or not -1 <= item["correlation"] <= 1):
                    return False
            elif item["correlation"] is not None:
                return False
        return True
    except Exception:
        return False


def _equal(left, right):
    if type(left) is np.ndarray and type(right) is np.ndarray:
        return left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes()
    if type(left) is PrivateAttachment and type(right) is PrivateAttachment:
        return all(_equal(getattr(left, f.name), getattr(right, f.name)) for f in fields(PrivateAttachment))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_equal(left[k], right[k]) for k in left)
    if type(left) is float and type(right) is float:
        return np.float64(left).tobytes() == np.float64(right).tobytes()
    return type(left) is type(right) and left == right


def exact_private_equal(left, right) -> bool:
    if type(left) is not PrivateAnalysis or type(right) is not PrivateAnalysis:
        return False
    return all(_equal(getattr(left, f.name), getattr(right, f.name)) for f in fields(PrivateAnalysis))
