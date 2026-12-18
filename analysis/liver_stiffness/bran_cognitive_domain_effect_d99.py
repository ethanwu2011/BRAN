"""Signed DSST minus delayed-recall profile contrasts with survey inference (D99)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_cognitive_effect_d89 as d89
import bran_fatigue_grip_effect_d80 as d80
import bran_grip_lean_joint_effect_d87 as d87


ERROR = "bran_cognitive_domain_effect_d99_invalid"
SCHEMA = "bran-cognitive-domain-effect-d99-v1"
EFFECT_KEYS = ("G_bran", "G_raw", "H_bran", "H_raw")
INTERVAL_PERCENT = 98.75
MIN_N = 200
MIN_LEVEL = 20
MIN_RESIDUAL_DF = 20
INPUT_KEYS = d89.INPUT_KEYS | {"delayed_recall"}
REASONS = frozenset(("source", "support", "input_unavailable", "design",
                     "outcome_scale", "unestimable", "variance"))
DESCRIPTIVE_KEYS = ("dsst_beta_native", "recall_beta_native",
                    "dsst_beta_standardized", "recall_beta_standardized")


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD99CognitiveDomainEffectAnalysis withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _frozen(value: np.ndarray) -> np.ndarray:
    array = np.array(value, copy=True, order="C")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _vector(value: object, n: int, kind: str) -> None:
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in kind)


def _validate(a: Mapping) -> None:
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1
            and cycle.dtype.kind in "iu" and len(cycle) > 0
            and np.isin(cycle, (1, 2)).all())
    n = len(cycle)
    for key in ("seqn", "dpq040", "education", "language", "race", "pir",
                "design_index"):
        _vector(a[key], n, "iu")
    _vector(a["eligible"], n, "b")
    for key in ("dsst_correct", "delayed_recall", "age_years", "bran_score",
                "raw_score", "weights"):
        _vector(a[key], n, "f")
    nuisance = a["original_nuisance"]
    require(type(nuisance) is np.ndarray and nuisance.dtype == np.dtype(np.float64)
            and nuisance.ndim == 2 and nuisance.shape[0] == n
            and nuisance.shape[1] >= 1)
    support = a["source_supported"]
    require(type(support) is np.ndarray and support.shape == ()
            and support.dtype.kind == "b")
    roster_cycle = a["roster_cycle"]
    require(type(roster_cycle) is np.ndarray and roster_cycle.ndim == 1
            and roster_cycle.dtype.kind in "iu" and len(roster_cycle) > 0
            and np.isin(roster_cycle, (1, 2)).all())
    m = len(roster_cycle)
    for key in ("roster_seqn", "roster_stratum", "roster_psu"):
        _vector(a[key], m, "iu")
    _vector(a["roster_weight"], m, "f")
    require(np.all(a["seqn"] > 0) and np.all(a["roster_seqn"] > 0)
            and np.all(a["roster_stratum"] > 0) and np.all(a["roster_psu"] > 0)
            and np.isfinite(a["roster_weight"]).all()
            and np.all(a["roster_weight"] > 0)
            and len(set(zip(cycle.tolist(), a["seqn"].tolist()))) == n
            and len(set(zip(roster_cycle.tolist(), a["roster_seqn"].tolist()))) == m)
    lookup = {key: i for i, key in enumerate(zip(roster_cycle.tolist(),
                                                  a["roster_seqn"].tolist()))}
    expected = np.asarray([lookup.get(key, -1)
                           for key in zip(cycle.tolist(), a["seqn"].tolist())],
                          dtype=np.int64)
    index = a["design_index"]
    require(np.array_equal(index, expected)
            and np.isfinite(a["weights"]).all()
            and np.all(a["weights"] >= 0)
            and np.array_equal(index >= 0, a["weights"] > 0)
            and not np.any(a["eligible"] & (index < 0)))
    assigned = index >= 0
    require(len(set(index[assigned].tolist())) == int(assigned.sum())
            and np.array_equal(a["roster_seqn"][index[assigned]], a["seqn"][assigned])
            and np.array_equal(roster_cycle[index[assigned]], cycle[assigned])
            and np.array_equal(a["roster_weight"][index[assigned]],
                               a["weights"][assigned]))


def _marginal_scale(y: np.ndarray, weight: np.ndarray):
    if bool(np.all(y == y[0])):
        return None
    total = float(np.sum(weight))
    require(math.isfinite(total) and total > 0)
    mean = float(np.dot(weight, y) / total)
    centered = y - mean
    variance = float(np.dot(weight, centered ** 2) / total)
    if not (math.isfinite(mean) and math.isfinite(variance) and variance > 0):
        return None
    sd = math.sqrt(variance)
    variance_influence = weight * (centered ** 2 - variance) / total
    require(np.isfinite(variance_influence).all())
    return mean, variance, sd, _frozen(variance_influence)


def _component(fit, scale):
    if fit is None:
        return None, None, None
    beta = float(fit["beta"])
    if scale is None:
        return beta, None, None
    sd = scale[2]
    standardized = beta / sd
    influence = fit["influence"] / sd - beta * scale[3] / (2 * sd ** 3)
    if not (math.isfinite(standardized) and np.isfinite(influence).all()):
        return beta, None, None
    return beta, float(standardized), _frozen(influence)


def _unsupported(reason: str, descriptive: Mapping | None = None) -> dict:
    require(reason in REASONS)
    descriptors = {key: None for key in DESCRIPTIVE_KEYS}
    if descriptive is not None:
        require(set(descriptive) == set(DESCRIPTIVE_KEYS))
        descriptors.update(descriptive)
    return {
        "status": "unsupported", "reason": reason,
        "delta_standardized_beta": None, "se_delta": None,
        "ci98_75_low_delta": None, "ci98_75_high_delta": None,
        **descriptors, "p_unadjusted": 1.0, "p_holm": 1.0,
    }


def _supported(delta: float, variance: float, df: int, descriptive: Mapping) -> dict:
    if not (math.isfinite(delta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance", descriptive)
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), df))
    p = float(2 * student_t.sf(abs(delta / se), df))
    low, high = delta - critical * se, delta + critical * se
    if not all(map(math.isfinite, (se, critical, p, low, high))):
        return _unsupported("variance", descriptive)
    return {
        "status": "supported", "reason": None,
        "delta_standardized_beta": float(delta), "se_delta": float(se),
        "ci98_75_low_delta": float(low), "ci98_75_high_delta": float(high),
        **descriptive, "p_unadjusted": p, "p_holm": None,
    }


def _holm_all(effects: dict) -> None:
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i)
                                   * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def _cycle(a: Mapping, code: int, effects: dict):
    require(d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF
            and d87.RELATIVE_TOL == d80.SCORE_RELATIVE_TOL)
    letter = "G" if code == 1 else "H"
    keys = (letter + "_bran", letter + "_raw")
    ix = np.flatnonzero(a["eligible"] & (a["cycle"] == code))
    if len(ix) < MIN_N or any(np.count_nonzero(a["dpq040"][ix] == level) < MIN_LEVEL
                              for level in range(4)):
        for key in keys:
            effects[key] = _unsupported("support")
        return MappingProxyType({"selected": d87._private(ix)})
    numeric = tuple(a[key][ix] for key in (
        "dsst_correct", "delayed_recall", "dpq040", "age_years", "education",
        "language", "race", "pir", "bran_score", "raw_score", "weights"))
    dsst = a["dsst_correct"][ix]
    recall = a["delayed_recall"][ix]
    if (not all(np.isfinite(value).all() for value in numeric)
            or not np.isfinite(a["original_nuisance"][ix]).all()
            or not np.all((dsst >= 0) & (dsst <= 133) & (dsst == np.floor(dsst)))
            or not np.all((recall >= 0) & (recall <= 10)
                          & (recall == np.floor(recall)))
            or not np.all((a["age_years"][ix] >= 60)
                              & (a["age_years"][ix] <= 79)
                              & (a["weights"][ix] > 0))
            or not np.isin(a["dpq040"][ix], (0, 1, 2, 3)).all()
            or not np.isin(a["education"][ix], (0, 1, 2, 3)).all()
            or not np.isin(a["language"][ix], (1, 2, 3)).all()
            or not np.isin(a["race"][ix], (1, 2, 3, 4, 5)).all()
            or not np.isin(a["pir"][ix], (0, 1, 2, 3)).all()
            or not np.array_equal(a["original_nuisance"][ix, 0], np.ones(len(ix)))):
        for key in keys:
            effects[key] = _unsupported("input_unavailable")
        return MappingProxyType({"selected": d87._private(ix)})
    try:
        design, remap = d80._qualified_design(
            code, a["roster_cycle"], a["roster_stratum"], a["roster_psu"])
    except ValueError:
        for key in keys:
            effects[key] = _unsupported("design")
        return MappingProxyType({"selected": d87._private(ix)})
    index = remap[a["design_index"][ix]]
    require(np.all(index >= 0))
    nuisance = d89._nuisance(a, ix)
    require(nuisance.shape[1] == a["original_nuisance"].shape[1] + 16
            and np.isfinite(nuisance).all())
    weight = a["weights"][ix].astype(np.float64)
    normalized = weight / float(weight.mean())
    q, rank, root, threshold = d80._basis(nuisance, normalized)
    scales = {"dsst": _marginal_scale(dsst, weight),
              "recall": _marginal_scale(recall, weight)}
    fits = {}
    contrasts = {}
    influences = {}
    for branch, key in zip(("bran", "raw"), keys, strict=True):
        score = a[branch + "_score"][ix].astype(np.float64)
        dsst_fit = d87._fit_projection(score, dsst, q, rank, root, threshold)
        recall_fit = d87._fit_projection(score, recall, q, rank, root, threshold)
        fits[key] = MappingProxyType({"dsst": dsst_fit, "recall": recall_fit})
        dsst_native, dsst_standardized, dsst_if = _component(dsst_fit, scales["dsst"])
        recall_native, recall_standardized, recall_if = _component(recall_fit,
                                                                   scales["recall"])
        descriptive = {
            "dsst_beta_native": dsst_native, "recall_beta_native": recall_native,
            "dsst_beta_standardized": dsst_standardized,
            "recall_beta_standardized": recall_standardized,
        }
        if scales["dsst"] is None or scales["recall"] is None:
            effects[key] = _unsupported("outcome_scale", descriptive)
        elif dsst_fit is None or recall_fit is None or dsst_if is None or recall_if is None:
            effects[key] = _unsupported("unestimable", descriptive)
        else:
            contrasts[key] = (dsst_standardized - recall_standardized,
                              descriptive)
            influences[key] = _frozen(dsst_if - recall_if)
    covariance = np.full((2, 2), np.nan)
    active = [key for key in keys if key in influences]
    if active:
        active_cov = d80._survey_module().design_meat(
            np.column_stack([influences[key] for key in active]), index, design)
        require(active_cov.shape == (len(active), len(active)))
        for j, first in enumerate(active):
            for k, second in enumerate(active):
                covariance[keys.index(first), keys.index(second)] = active_cov[j, k]
    for key in active:
        delta, descriptive = contrasts[key]
        effects[key] = _supported(delta, float(covariance[keys.index(key),
                                                         keys.index(key)]),
                                  design.df, descriptive)
    return MappingProxyType({
        "selected": d87._private(ix), "design_index": d87._private(index),
        "nuisance": d87._private(nuisance),
        "normalized_weight": d87._private(normalized),
        "native_weight": d87._private(weight),
        "nuisance_rank": rank, "design_df": design.df,
        "scales": MappingProxyType({
            name: (None if value is None else MappingProxyType({
                "mean": value[0], "variance": value[1], "sd": value[2],
                "variance_influence": value[3],
            })) for name, value in scales.items()}),
        "fits": MappingProxyType(fits),
        "contrast_influence": MappingProxyType(influences),
        "covariance": d87._private(covariance),
    })


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Return the four aggregate contrasts and in-memory material for exact replay."""
    _validate(a)
    inputs = MappingProxyType({key: _frozen(value) for key, value in a.items()})
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    traces = {}
    if bool(a["source_supported"][()]):
        for code, letter in ((1, "G"), (2, "H")):
            traces[letter] = _cycle(a, code, effects)
    _holm_all(effects)
    aggregate = {
        "schema": SCHEMA, "status": "completed_fixed_family",
        "outcome": "signed_standardized_dsst_minus_delayed_recall_slope",
        "effect_units": "difference_in_outcome_SD_per_original_D_profile_SD",
        "family_size": len(EFFECT_KEYS),
        "interval_percent": float(INTERVAL_PERCENT),
        "effects": effects, "full_roster_taylor": True,
        "estimated_outcome_scale_influence": True,
        "frozen_D_profile": True, "cross_sectional_only": True,
        "patient_content_emitted": False,
    }
    validate_report(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(traces), aggregate)


def validate_report(result: dict) -> bool:
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "effects", "full_roster_taylor",
        "estimated_outcome_scale_influence", "frozen_D_profile",
        "cross_sectional_only", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "signed_standardized_dsst_minus_delayed_recall_slope"
            and result["effect_units"] == "difference_in_outcome_SD_per_original_D_profile_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(EFFECT_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and all(result[name] is True for name in (
                "full_roster_taylor", "estimated_outcome_scale_influence",
                "frozen_D_profile", "cross_sectional_only"))
            and result["patient_content_emitted"] is False)
    effects = result["effects"]
    require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
    for cell in effects.values():
        require(type(cell) is dict and set(cell) == set(_unsupported("source"))
                and cell["status"] in ("supported", "unsupported"))
        for name in DESCRIPTIVE_KEYS:
            value = cell[name]
            require(value is None or (type(value) is float and math.isfinite(value)))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[name] is None for name in (
                        "delta_standardized_beta", "se_delta",
                        "ci98_75_low_delta", "ci98_75_high_delta"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == cell["p_holm"] == 1.0)
        else:
            beta, se, low, high, p, adjusted = (
                cell[name] for name in (
                    "delta_standardized_beta", "se_delta", "ci98_75_low_delta",
                    "ci98_75_high_delta", "p_unadjusted", "p_holm"))
            require(cell["reason"] is None
                    and all(type(value) is float and math.isfinite(value)
                            for value in (beta, se, low, high, p, adjusted))
                    and all(cell[name] is not None for name in DESCRIPTIVE_KEYS)
                    and se > 0 and low < beta < high
                    and math.isclose(beta - low, high - beta,
                                     rel_tol=1e-12, abs_tol=1e-12)
                    and math.isclose(beta,
                                     cell["dsst_beta_standardized"]
                                     - cell["recall_beta_standardized"],
                                     rel_tol=1e-12, abs_tol=1e-12)
                    and 0 <= p <= adjusted <= 1)
    expected = {key: dict(value) for key, value in effects.items()}
    _holm_all(expected)
    require(all(math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                             rel_tol=1e-12, abs_tol=1e-15) for key in EFFECT_KEYS))
    json.dumps(result, sort_keys=True, allow_nan=False)
    return True


def same_private_analysis(left: PrivateAnalysis, right: PrivateAnalysis) -> bool:
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (d87._same(left.input_arrays, right.input_arrays)
            and d87._same(left.traces, right.traces)
            and d87._same(left.aggregate, right.aggregate))
