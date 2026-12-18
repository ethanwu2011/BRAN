"""D95 association of the fixed profile scores with cystatin C, with survey inference on the full subsample."""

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


ERROR = "bran_cystatin_effect_d95_invalid"
SCHEMA = "bran-cystatin-effect-d95-v1"
EFFECT_KEYS = ("bran", "raw")
INTERVAL_PERCENT = 97.5
MIN_CYCLE_N = 200
MIN_RESIDUAL_DF = 20
INPUT_KEYS = frozenset({
    "seqn", "cycle", "eligible", "cystatin_mg_l", "age_years", "age_spline4",
    "female", "race", "education", "pir", "smoking", "bmi_kg_m2",
    "creatinine_mg_dl", "albumin_g_dl", "wbc_1000_ul", "observed_fraction19",
    "bran_score", "raw_score", "weights", "design_index", "roster_seqn",
    "roster_weight", "roster_cycle", "roster_stratum", "roster_psu",
    "source_supported",
})
REASONS = frozenset(("source", "support", "input_unavailable", "design",
                     "unestimable", "variance"))


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD95CystatinEffectAnalysis withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _frozen(value: np.ndarray) -> np.ndarray:
    array = np.array(value, copy=True, order="C")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _array(value: object, shape: tuple[int, ...], kind: str) -> np.ndarray:
    require(type(value) is np.ndarray and value.shape == shape
            and value.dtype.kind in kind)
    return value


def _validate(a: Mapping) -> None:
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1
            and cycle.dtype.kind in "iu" and len(cycle) > 0
            and np.isin(cycle, (0, 1)).all())
    n = len(cycle)
    for name in ("seqn", "female", "race", "education", "pir", "smoking",
                 "design_index"):
        _array(a[name], (n,), "iu")
    for name in ("cystatin_mg_l", "age_years", "bmi_kg_m2", "creatinine_mg_dl",
                 "albumin_g_dl", "wbc_1000_ul", "observed_fraction19",
                 "bran_score", "raw_score", "weights"):
        _array(a[name], (n,), "f")
    _array(a["age_spline4"], (n, 4), "f")
    _array(a["eligible"], (n,), "b")
    _array(a["source_supported"], (), "b")
    require(np.all(a["seqn"] > 0)
            and len(set(zip(cycle.tolist(), a["seqn"].tolist()))) == n)
    r = len(a["roster_seqn"])
    require(r > 0)
    for name in ("roster_seqn", "roster_cycle", "roster_stratum", "roster_psu"):
        _array(a[name], (r,), "iu")
    _array(a["roster_weight"], (r,), "f")
    require(np.all(a["roster_seqn"] > 0)
            and np.isin(a["roster_cycle"], (0, 1)).all()
            and np.all(a["roster_stratum"] > 0)
            and np.all(a["roster_psu"] > 0)
            and np.isfinite(a["roster_weight"]).all()
            and np.all(a["roster_weight"] > 0)
            and len(set(zip(a["roster_cycle"].tolist(),
                            a["roster_seqn"].tolist()))) == r
            and bool(np.any(a["roster_cycle"] == 0))
            and bool(np.any(a["roster_cycle"] == 1)))
    lookup = {key: i for i, key in enumerate(zip(a["roster_cycle"].tolist(),
                                                  a["roster_seqn"].tolist()))}
    expected_index = np.asarray([
        lookup.get(key, -1) for key in zip(cycle.tolist(), a["seqn"].tolist())
    ], dtype=np.int64)
    index = a["design_index"]
    require(np.array_equal(index, expected_index)
            and np.isfinite(a["weights"]).all()
            and np.all(a["weights"] >= 0)
            and np.array_equal(index >= 0, a["weights"] > 0)
            and not np.any(a["eligible"] & (index < 0)))
    assigned = index >= 0
    require(len(set(index[assigned].tolist())) == int(assigned.sum())
            and np.array_equal(a["roster_cycle"][index[assigned]], cycle[assigned])
            and np.array_equal(a["roster_seqn"][index[assigned]], a["seqn"][assigned])
            and np.array_equal(a["roster_weight"][index[assigned]], a["weights"][assigned]))


def _design(a: Mapping):
    strata = a["roster_stratum"].astype(np.int64)
    native_psu = a["roster_psu"].astype(np.int64)
    cycle = a["roster_cycle"]
    require(not np.intersect1d(strata[cycle == 0], strata[cycle == 1]).size)
    pairs = list(zip(strata.tolist(), native_psu.tolist()))
    codes = {pair: i + 1 for i, pair in enumerate(sorted(set(pairs)))}
    unique_psu = np.asarray([codes[pair] for pair in pairs], dtype=np.int64)
    return d80._survey_module().make_design(strata, unique_psu)


def _nuisance(a: Mapping, ix: np.ndarray) -> np.ndarray:
    cycle = a["cycle"][ix]
    creatinine_log = np.log(a["creatinine_mg_dl"][ix])
    bmi_scaled = a["bmi_kg_m2"][ix] / 5.0
    return np.column_stack((
        np.ones(len(ix)), cycle == 1, a["age_spline4"][ix], a["female"][ix],
        *(a["race"][ix] == level for level in (1, 2, 4, 5)),
        *(a["education"][ix] == level for level in (0, 1, 3)),
        *(a["pir"][ix] == level for level in (0, 1, 3)),
        *(a["smoking"][ix] == level for level in (1, 2, 3)),
        creatinine_log, creatinine_log ** 2, bmi_scaled, bmi_scaled ** 2,
        a["albumin_g_dl"][ix], np.log1p(a["wbc_1000_ul"][ix]),
        a["observed_fraction19"][ix],
    )).astype(np.float64)


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {
        "status": "unsupported", "reason": reason,
        "beta_log_cystatin_per_original_AI_reference_SD": None,
        "se_log_cystatin": None,
        "ci97_5_low_log_cystatin": None,
        "ci97_5_high_log_cystatin": None,
        "percent_difference": None,
        "ci97_5_low_percent_difference": None,
        "ci97_5_high_percent_difference": None,
        "p_unadjusted": 1.0, "p_holm": 1.0,
    }


def _supported(beta: float, variance: float, df: int) -> dict:
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    low, high = beta - critical * se, beta + critical * se
    try:
        percent, p_low, p_high = (100.0 * math.expm1(value)
                                  for value in (beta, low, high))
    except OverflowError:
        return _unsupported("unestimable")
    if not (all(map(math.isfinite, (se, critical, p, low, high,
                                  percent, p_low, p_high)))
            and p_low < percent < p_high):
        return _unsupported("unestimable")
    return {
        "status": "supported", "reason": None,
        "beta_log_cystatin_per_original_AI_reference_SD": float(beta),
        "se_log_cystatin": float(se),
        "ci97_5_low_log_cystatin": float(low),
        "ci97_5_high_log_cystatin": float(high),
        "percent_difference": float(percent),
        "ci97_5_low_percent_difference": float(p_low),
        "ci97_5_high_percent_difference": float(p_high),
        "p_unadjusted": p, "p_holm": None,
    }


def _holm_all(effects: dict) -> None:
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i)
                                   * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Estimate the two fixed effects without exporting private arrays."""
    _validate(a)
    inputs = MappingProxyType({name: _frozen(value) for name, value in a.items()})
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    trace = {}
    if bool(a["source_supported"][()]):
        ix = np.flatnonzero(a["eligible"])
        if any(np.count_nonzero(a["cycle"][ix] == code) < MIN_CYCLE_N for code in (0, 1)):
            effects = {key: _unsupported("support") for key in EFFECT_KEYS}
        else:
            finite_fields = ("cystatin_mg_l", "age_years", "age_spline4",
                             "bmi_kg_m2", "creatinine_mg_dl", "albumin_g_dl",
                             "wbc_1000_ul", "observed_fraction19", "bran_score",
                             "raw_score", "weights")
            finite = all(np.isfinite(a[name][ix]).all() for name in finite_fields)
            valid = (finite and np.all((a["cystatin_mg_l"][ix] > 0)
                                       & (a["age_years"][ix] >= 60)
                                       & (a["age_years"][ix] <= 79)
                                       & (a["bmi_kg_m2"][ix] > 0)
                                       & (a["creatinine_mg_dl"][ix] > 0)
                                       & (a["albumin_g_dl"][ix] > 0)
                                       & (a["wbc_1000_ul"][ix] >= 0)
                                       & (a["observed_fraction19"][ix] >= 0)
                                       & (a["observed_fraction19"][ix] <= 1)
                                       & (a["weights"][ix] > 0))
                     and np.isin(a["female"][ix], (0, 1)).all()
                     and np.isin(a["race"][ix], (1, 2, 3, 4, 5)).all()
                     and np.isin(a["education"][ix], (0, 1, 2, 3)).all()
                     and np.isin(a["pir"][ix], (0, 1, 2, 3)).all()
                     and np.isin(a["smoking"][ix], (0, 1, 2, 3)).all())
            if not valid:
                effects = {key: _unsupported("input_unavailable") for key in EFFECT_KEYS}
            else:
                try:
                    design = _design(a)
                except ValueError:
                    effects = {key: _unsupported("design") for key in EFFECT_KEYS}
                else:
                    y = np.log(a["cystatin_mg_l"][ix])
                    context = _nuisance(a, ix)
                    normalized = a["weights"][ix] / float(a["weights"][ix].mean())
                    require(context.shape == (len(ix), 27)
                            and np.isfinite(context).all()
                            and np.isfinite(normalized).all()
                            and d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF
                            and d87.RELATIVE_TOL == d80.SCORE_RELATIVE_TOL)
                    q, rank, root, threshold = d80._basis(context, normalized)
                    fits = {key: d87._fit_projection(a[key + "_score"][ix], y,
                                                      q, rank, root, threshold)
                            for key in EFFECT_KEYS}
                    active = [key for key in EFFECT_KEYS if fits[key] is not None]
                    covariance = np.full((2, 2), np.nan)
                    if active:
                        influence = np.column_stack([fits[key]["influence"] for key in active])
                        meat = d80._survey_module().design_meat(
                            influence, a["design_index"][ix], design)
                        require(meat.shape == (len(active), len(active)))
                        for i, first in enumerate(active):
                            for j, second in enumerate(active):
                                covariance[EFFECT_KEYS.index(first), EFFECT_KEYS.index(second)] = meat[i, j]
                    for key in EFFECT_KEYS:
                        fit = fits[key]
                        if fit is None:
                            effects[key] = _unsupported("unestimable")
                        else:
                            position = EFFECT_KEYS.index(key)
                            effects[key] = _supported(fit["beta"],
                                                      float(covariance[position, position]),
                                                      design.df)
                    trace = MappingProxyType({
                        "selected": d87._private(ix),
                        "nuisance": d87._private(context),
                        "normalized_weight": d87._private(normalized),
                        "native_stratum": d87._private(a["roster_stratum"]),
                        "native_psu": d87._private(a["roster_psu"]),
                        "design_df": design.df,
                        "covariance": d87._private(covariance),
                        "fits": MappingProxyType(fits),
                    })
    _holm_all(effects)
    aggregate = {
        "schema": SCHEMA, "status": "completed_fixed_family",
        "outcome": "log_observed_sscypc_mg_l",
        "effect_units": "log_cystatin_per_original_AI_reference_SD",
        "family_size": len(EFFECT_KEYS), "interval_percent": INTERVAL_PERCENT,
        "effects": effects, "full_subsample_roster_taylor": True,
        "native_pooled_strata": True, "frozen_original_profiles": True,
        "cross_sectional_only": True, "patient_content_emitted": False,
    }
    validate_report(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(trace), aggregate)


def validate_report(result: dict) -> bool:
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "effects", "full_subsample_roster_taylor",
        "native_pooled_strata", "frozen_original_profiles",
        "cross_sectional_only", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "log_observed_sscypc_mg_l"
            and result["effect_units"] == "log_cystatin_per_original_AI_reference_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(EFFECT_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and all(result[name] is True for name in (
                "full_subsample_roster_taylor", "native_pooled_strata",
                "frozen_original_profiles", "cross_sectional_only"))
            and result["patient_content_emitted"] is False)
    effects = result["effects"]
    require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
    for cell in effects.values():
        require(type(cell) is dict and set(cell) == set(_unsupported("source"))
                and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[name] is None for name in (
                        "beta_log_cystatin_per_original_AI_reference_SD",
                        "se_log_cystatin", "ci97_5_low_log_cystatin",
                        "ci97_5_high_log_cystatin", "percent_difference",
                        "ci97_5_low_percent_difference",
                        "ci97_5_high_percent_difference"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == cell["p_holm"] == 1.0)
        else:
            require(cell["reason"] is None)
            beta, se, low, high, percent, p_low, p_high, p, adjusted = (
                cell[name] for name in (
                    "beta_log_cystatin_per_original_AI_reference_SD",
                    "se_log_cystatin", "ci97_5_low_log_cystatin",
                    "ci97_5_high_log_cystatin", "percent_difference",
                    "ci97_5_low_percent_difference", "ci97_5_high_percent_difference",
                    "p_unadjusted", "p_holm"))
            require(all(type(value) is float and math.isfinite(value) for value in (
                beta, se, low, high, percent, p_low, p_high, p, adjusted))
                    and se > 0 and low < beta < high and p_low < percent < p_high
                    and 0 <= p <= adjusted <= 1)
            require(all(math.isclose(observed, 100 * math.expm1(original),
                                     rel_tol=1e-12, abs_tol=1e-12)
                        for observed, original in ((percent, beta), (p_low, low),
                                                   (p_high, high))))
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
