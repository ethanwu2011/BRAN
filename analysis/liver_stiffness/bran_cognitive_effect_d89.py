"""D89 symbol-coding (DSST) association with full-roster survey variance."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_fatigue_grip_effect_d80 as d80
import bran_grip_lean_joint_effect_d87 as d87


ERROR = "bran_cognitive_effect_d89_invalid"
SCHEMA = "bran-cognitive-effect-d89-v1"
INPUT_KEYS = frozenset({
    "seqn", "cycle", "eligible", "dsst_correct", "dpq040",
    "original_nuisance", "age_years", "education", "language", "race", "pir",
    "bran_score", "raw_score", "weights", "design_index",
    "roster_seqn", "roster_weight", "roster_cycle", "roster_stratum",
    "roster_psu", "source_supported",
})
EFFECT_KEYS = ("G_bran", "G_raw", "H_bran", "H_raw")
INTERVAL_PERCENT = 98.75
MIN_N = 200
MIN_LEVEL = 20
MIN_RESIDUAL_DF = 20
REASONS = frozenset({"source", "support", "input_unavailable", "design",
                     "unestimable", "variance"})


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self):
        return "<PrivateD89CognitiveEffectAnalysis redacted>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _vector(value, n, kind):
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in kind)


def _validate(a):
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS
            and type(a["source_supported"]) is bool)
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1
            and cycle.dtype.kind in "iu" and len(cycle) > 0
            and np.isin(cycle, (1, 2)).all())
    n = len(cycle)
    for key in ("seqn", "dpq040", "education", "language", "race", "pir",
                "design_index"):
        _vector(a[key], n, "iu")
    _vector(a["eligible"], n, "b")
    for key in ("dsst_correct", "age_years", "bran_score", "raw_score", "weights"):
        _vector(a[key], n, "f")
    nuisance = a["original_nuisance"]
    require(type(nuisance) is np.ndarray and nuisance.dtype == np.dtype(np.float64)
            and nuisance.ndim == 2 and nuisance.shape[0] == n
            and nuisance.shape[1] >= 1)
    roster_cycle = a["roster_cycle"]
    require(type(roster_cycle) is np.ndarray and roster_cycle.ndim == 1
            and roster_cycle.dtype.kind in "iu" and len(roster_cycle) > 0
            and np.isin(roster_cycle, (1, 2)).all())
    m = len(roster_cycle)
    for key in ("roster_seqn", "roster_stratum", "roster_psu"):
        _vector(a[key], m, "iu")
    _vector(a["roster_weight"], m, "f")
    index = a["design_index"]
    assigned = index >= 0
    require(np.all((index >= -1) & (index < m))
            and np.all(a["seqn"] > 0) and np.all(a["roster_seqn"] > 0)
            and np.all(a["roster_stratum"] > 0) and np.all(a["roster_psu"] > 0)
            and np.isfinite(a["roster_weight"]).all()
            and np.all(a["roster_weight"] > 0)
            and np.all(index[a["eligible"]] >= 0)
            and len(np.unique(index[assigned])) == int(assigned.sum())
            and len(set(zip(cycle.tolist(), a["seqn"].tolist()))) == n
            and len(set(zip(roster_cycle.tolist(), a["roster_seqn"].tolist()))) == m)
    require(np.array_equal(a["roster_seqn"][index[assigned]], a["seqn"][assigned])
            and np.array_equal(roster_cycle[index[assigned]], cycle[assigned])
            and np.array_equal(a["roster_weight"][index[assigned]], a["weights"][assigned]))


def _nuisance(a, ix):
    age = a["age_years"][ix]
    return np.column_stack((
        a["original_nuisance"][ix],
        *(a["dpq040"][ix] == value for value in (1, 2, 3)),
        ((age - 60.0) / 10.0) ** 2,
        *(a["education"][ix] == value for value in (0, 1, 3)),
        *(a["language"][ix] == value for value in (2, 3)),
        *(a["race"][ix] == value for value in (1, 2, 4, 5)),
        *(a["pir"][ix] == value for value in (0, 1, 3)),
    )).astype(np.float64)


def _unsupported(reason):
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_correct_matches_per_D_score_sd": None,
            "se_correct_matches": None,
            "ci98_75_low_correct_matches": None,
            "ci98_75_high_correct_matches": None,
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _supported(beta, variance, df):
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    require(math.isfinite(critical) and math.isfinite(p))
    return {"status": "supported", "reason": None,
            "beta_correct_matches_per_D_score_sd": float(beta),
            "se_correct_matches": float(se),
            "ci98_75_low_correct_matches": float(beta - critical * se),
            "ci98_75_high_correct_matches": float(beta + critical * se),
            "p_unadjusted": p, "p_holm": None}


def _holm_all(effects):
    order = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i)
                                   * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def _cycle(a, code, effects):
    require(d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF
            and d87.RELATIVE_TOL == d80.SCORE_RELATIVE_TOL)
    letter = "G" if code == 1 else "H"
    keys = (letter + "_bran", letter + "_raw")
    selected = a["eligible"] & (a["cycle"] == code)
    ix = np.flatnonzero(selected)
    if len(ix) < MIN_N or any(np.count_nonzero(a["dpq040"][ix] == level) < MIN_LEVEL
                              for level in range(4)):
        for key in keys:
            effects[key] = _unsupported("support")
        return None
    numeric = tuple(a[key][ix] for key in (
        "dsst_correct", "dpq040", "age_years", "education", "language",
        "race", "pir", "bran_score", "raw_score", "weights"))
    y = a["dsst_correct"][ix]
    if (not all(np.isfinite(value).all() for value in numeric)
            or not np.isfinite(a["original_nuisance"][ix]).all()
            or not np.all((y >= 0) & (y <= 133) & (y == np.floor(y)))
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
    nuisance = _nuisance(a, ix)
    require(nuisance.shape[1] == a["original_nuisance"].shape[1] + 16
            and np.isfinite(nuisance).all())
    weight = a["weights"][ix].astype(np.float64)
    normalized = weight / float(weight.mean())
    q, rank, root, threshold = d80._basis(nuisance, normalized)
    fits = {}
    for branch, key in zip(("bran", "raw"), keys, strict=True):
        score = a[branch + "_score"][ix].astype(np.float64)
        fits[key] = d87._fit_projection(score, y.astype(np.float64),
                                        q, rank, root, threshold)
    active = [key for key in keys if fits[key] is not None]
    covariance = np.full((2, 2), np.nan)
    if active:
        influences = np.column_stack([fits[key]["influence"] for key in active])
        active_cov = d80._survey_module().design_meat(influences, index, design)
        require(active_cov.shape == (len(active), len(active)))
        for j, first in enumerate(active):
            for k, second in enumerate(active):
                covariance[keys.index(first), keys.index(second)] = active_cov[j, k]
    for j, key in enumerate(keys):
        fitted = fits[key]
        effects[key] = (_supported(fitted["beta"], float(covariance[j, j]), design.df)
                        if fitted is not None else _unsupported("unestimable"))
    return MappingProxyType({
        "selected": d87._private(ix), "design_index": d87._private(index),
        "nuisance": d87._private(nuisance),
        "normalized_weight": d87._private(normalized),
        "nuisance_rank": rank, "design_df": design.df,
        "covariance": d87._private(covariance), "fits": MappingProxyType(fits),
    })


def analyze_family(a) -> PrivateAnalysis:
    """Return the four-cell aggregate and in-memory replay material with identifiers removed."""
    _validate(a)
    inputs = MappingProxyType({key: (d87._private(value) if type(value) is np.ndarray
                                      else value) for key, value in a.items()})
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    traces = {}
    if a["source_supported"]:
        for code, letter in ((1, "G"), (2, "H")):
            trace = _cycle(a, code, effects)
            if trace is not None:
                traces[letter] = trace
    _holm_all(effects)
    aggregate = {"schema": SCHEMA, "status": "completed_fixed_family",
                 "outcome": "dsst_correct_matches", "effect_units":
                 "correct_matches_per_original_D_profile_SD",
                 "family_size": len(EFFECT_KEYS), "interval_percent": INTERVAL_PERCENT,
                 "effects": effects, "full_roster_taylor": True,
                 "frozen_D_profile": True, "cross_sectional_only": True,
                 "patient_content_emitted": False}
    validate_report(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(traces), aggregate)


def validate_report(result):
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "effects", "full_roster_taylor",
        "frozen_D_profile", "cross_sectional_only", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "dsst_correct_matches"
            and result["effect_units"] == "correct_matches_per_original_D_profile_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(EFFECT_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and result["full_roster_taylor"] is True
            and result["frozen_D_profile"] is True
            and result["cross_sectional_only"] is True
            and result["patient_content_emitted"] is False)
    effects = result["effects"]
    require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
    for cell in effects.values():
        require(type(cell) is dict and set(cell) == {
            "status", "reason", "beta_correct_matches_per_D_score_sd",
            "se_correct_matches", "ci98_75_low_correct_matches",
            "ci98_75_high_correct_matches", "p_unadjusted", "p_holm"}
            and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[key] is None for key in (
                        "beta_correct_matches_per_D_score_sd", "se_correct_matches",
                        "ci98_75_low_correct_matches", "ci98_75_high_correct_matches"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == 1.0 and cell["p_holm"] == 1.0)
        else:
            require(cell["reason"] is None)
            beta, se, low, high, p, adjusted = (cell[key] for key in (
                "beta_correct_matches_per_D_score_sd", "se_correct_matches",
                "ci98_75_low_correct_matches", "ci98_75_high_correct_matches",
                "p_unadjusted", "p_holm"))
            require(all(type(value) is float and math.isfinite(value) for value in
                        (beta, se, low, high, p, adjusted)) and se > 0
                    and low < beta < high and 0 <= p <= adjusted <= 1)
    expected = {key: dict(value) for key, value in effects.items()}
    _holm_all(expected)
    require(all(math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                             rel_tol=1e-12, abs_tol=1e-15) for key in EFFECT_KEYS))
    json.dumps(result, sort_keys=True, allow_nan=False)
    return True


def same_private_analysis(left, right):
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (d87._same(left.input_arrays, right.input_arrays)
            and d87._same(left.traces, right.traces)
            and d87._same(left.aggregate, right.aggregate))
