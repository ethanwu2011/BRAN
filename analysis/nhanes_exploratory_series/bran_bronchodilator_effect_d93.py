"""D93 survey associations of the fixed D2R axis with bronchodilator response in NHANES F and G."""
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


ERROR = "bran_bronchodilator_effect_d93_invalid"
SCHEMA = "bran-bronchodilator-effect-d93-v1"
INPUT_KEYS = frozenset({
    "seqn", "cycle", "eligible", "state_available", "fev1_change_ml",
    "bran_frozen_output", "raw_frozen_output", "bran_reference_sd",
    "raw_reference_sd", "age_years", "female", "race", "education", "pir",
    "height_cm", "bmi", "baseline_fev1_ml", "baseline_ratio", "eos_absolute",
    "quality_b4", "observed_fraction19", "smoking_category",
    "smoking_days", "smoking_days_status", "cigarettes_per_day",
    "cigarettes_status", "smd650_lower_censor", "smd650_upper_censor",
    "respiratory_categories5", "weights", "design_index", "roster_seqn",
    "roster_weight", "roster_cycle", "roster_stratum", "roster_psu",
    "source_supported",
})
EFFECT_KEYS = ("F_bran", "F_raw", "G_bran", "G_raw")
MIN_N = 200
MIN_RESIDUAL_DF = 20
INTERVAL_PERCENT = 98.75
REASONS = frozenset({"source", "support", "input_unavailable", "design",
                     "unestimable", "variance"})
RESPIRATORY_FIELDS = ("mcq010", "mcq035", "mcq040", "mcq051", "enq100")
NUISANCE_COLUMNS = (
    "intercept", *(f"age_spline_{j}" for j in range(1, 5)), "female",
    *(f"race_{j}" for j in (1, 2, 4, 5)),
    *(f"education_{j}" for j in (0, 1, 3)),
    *(f"pir_{j}" for j in (0, 1, 3)),
    "height_10cm", "bmi_5", "baseline_fev1_1000ml", "baseline_ratio",
    "eos_log1p", *(f"quality_B_{j}" for j in range(4)),
    "observed_fraction19", *(f"smoking_{j}" for j in (1, 2, 3)),
    "smoking_days_30", *(f"smoking_days_status_{j}" for j in (1, 2, 3)),
    "cigarettes_20", *(f"cigarettes_status_{j}" for j in (1, 2, 3)),
    "smd650_lower_censor", "smd650_upper_censor",
    *(f"{field}_{j}" for field in RESPIRATORY_FIELDS for j in (1, 2, 3, 4)),
)


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self):
        return "<PrivateD93BronchodilatorEffectAnalysis redacted>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _vector(value, n, kind):
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in kind)


def _validate(a):
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    supported = a["source_supported"]
    require(type(supported) is np.ndarray and supported.shape == ()
            and supported.dtype == np.dtype(bool))
    for key in ("bran_reference_sd", "raw_reference_sd"):
        require(type(a[key]) is float and math.isfinite(a[key]) and a[key] > 0)
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1
            and cycle.dtype.kind in "iu" and len(cycle) > 0
            and np.isin(cycle, (1, 2)).all())
    n = len(cycle)
    for key in ("seqn", "female", "race", "education", "pir",
                "smoking_category", "smoking_days_status", "cigarettes_status",
                "design_index"):
        _vector(a[key], n, "iu")
    for key in ("eligible", "state_available", "smd650_lower_censor",
                "smd650_upper_censor"):
        _vector(a[key], n, "b")
    for key in ("fev1_change_ml", "bran_frozen_output", "raw_frozen_output",
                "age_years", "height_cm", "bmi", "baseline_fev1_ml",
                "baseline_ratio", "eos_absolute", "observed_fraction19",
                "smoking_days", "cigarettes_per_day", "weights"):
        _vector(a[key], n, "f")
    for key, width, kind in (("quality_b4", 4, "b"),
                             ("respiratory_categories5", 5, "iu")):
        value = a[key]
        require(type(value) is np.ndarray and value.shape == (n, width)
                and value.dtype.kind in kind)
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


def _age_spline(age):
    """Exact D2R natural cubic age basis with fixed 40, 50, 60, 70, 85 knots."""
    x = np.asarray(age, np.float64)
    require(x.ndim == 1 and np.isfinite(x).all())
    knots = np.asarray((40., 50., 60., 70., 85.)) / 10.0
    t, last = x / 10.0, knots[-1]

    def d(k):
        return (np.clip(t - knots[k], 0, None) ** 3
                - np.clip(t - last, 0, None) ** 3) / (last - knots[k])

    return np.column_stack([t - knots[0], *(d(k) - d(3) for k in range(3))])


def _nuisance(a, ix):
    age = a["age_years"][ix]
    respiratory = a["respiratory_categories5"][ix]
    values = np.column_stack((
        np.ones(len(ix)), _age_spline(age), a["female"][ix],
        *(a["race"][ix] == j for j in (1, 2, 4, 5)),
        *(a["education"][ix] == j for j in (0, 1, 3)),
        *(a["pir"][ix] == j for j in (0, 1, 3)),
        a["height_cm"][ix] / 10.0, a["bmi"][ix] / 5.0,
        a["baseline_fev1_ml"][ix] / 1000.0, a["baseline_ratio"][ix],
        np.log1p(a["eos_absolute"][ix]), a["quality_b4"][ix],
        a["observed_fraction19"][ix],
        *(a["smoking_category"][ix] == j for j in (1, 2, 3)),
        a["smoking_days"][ix] / 30.0,
        *(a["smoking_days_status"][ix] == j for j in (1, 2, 3)),
        a["cigarettes_per_day"][ix] / 20.0,
        *(a["cigarettes_status"][ix] == j for j in (1, 2, 3)),
        a["smd650_lower_censor"][ix], a["smd650_upper_censor"][ix],
        *(respiratory[:, field] == code for field in range(5)
          for code in (1, 2, 3, 4)),
    )).astype(np.float64)
    require(values.shape == (len(ix), len(NUISANCE_COLUMNS))
            and len(NUISANCE_COLUMNS) == 59 and np.isfinite(values).all())
    return values


def _input_ready(a, ix):
    numeric = tuple(a[key][ix] for key in (
        "fev1_change_ml", "bran_frozen_output", "raw_frozen_output",
        "age_years", "height_cm", "bmi", "baseline_fev1_ml",
        "baseline_ratio", "eos_absolute", "observed_fraction19",
        "smoking_days", "cigarettes_per_day", "weights"))
    if not all(np.isfinite(value).all() for value in numeric):
        return False
    if not (a["state_available"][ix].all()
            and np.all((a["age_years"][ix] >= 40) & (a["age_years"][ix] <= 79)
                       & (a["age_years"][ix] == np.floor(a["age_years"][ix]))
                       & (a["height_cm"][ix] > 0) & (a["bmi"][ix] > 0)
                       & (a["baseline_fev1_ml"][ix] > 0)
                       & (a["baseline_ratio"][ix] > 0)
                       & (a["eos_absolute"][ix] >= 0)
                       & (a["observed_fraction19"][ix] >= 0)
                       & (a["observed_fraction19"][ix] <= 1)
                       & (a["weights"][ix] > 0))):
        return False
    for key, allowed in (("female", (0, 1)), ("race", (1, 2, 3, 4, 5)),
                         ("education", (0, 1, 2, 3)), ("pir", (0, 1, 2, 3)),
                         ("smoking_category", (0, 1, 2, 3)),
                         ("smoking_days_status", (0, 1, 2, 3)),
                         ("cigarettes_status", (0, 1, 2, 3))):
        if not np.isin(a[key][ix], allowed).all():
            return False
    days_status, cig_status = a["smoking_days_status"][ix], a["cigarettes_status"][ix]
    days, cigarettes = a["smoking_days"][ix], a["cigarettes_per_day"][ix]
    observed_days, observed_cig = days_status == 0, cig_status == 0
    if not (np.all((days[observed_days] >= 0) & (days[observed_days] <= 30)
                   & (days[observed_days] == np.floor(days[observed_days])))
            and np.all((cigarettes[observed_cig] >= 1)
                       & (cigarettes[observed_cig] <= 95)
                       & (cigarettes[observed_cig] == np.floor(cigarettes[observed_cig])))
            and np.all(days[~observed_days] == 0)
            and np.all(cigarettes[~observed_cig] == 0)
            and np.array_equal(a["smd650_lower_censor"][ix],
                               observed_cig & (cigarettes == 1))
            and np.array_equal(a["smd650_upper_censor"][ix],
                               observed_cig & (cigarettes == 95))):
        return False
    respiratory = a["respiratory_categories5"][ix]
    return (np.isin(respiratory, (0, 1, 2, 3, 4)).all()
            and not (respiratory[:, 4] == 2).any())


def _unsupported(reason):
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_ml_per_AI_READI_reference_sd": None, "se_ml": None,
            "ci98_75_low_ml": None, "ci98_75_high_ml": None,
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _supported(beta, variance, df):
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    require(math.isfinite(critical) and math.isfinite(p))
    return {"status": "supported", "reason": None,
            "beta_ml_per_AI_READI_reference_sd": float(beta), "se_ml": float(se),
            "ci98_75_low_ml": float(beta - critical * se),
            "ci98_75_high_ml": float(beta + critical * se),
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
    letter = "F" if code == 1 else "G"
    keys = (letter + "_bran", letter + "_raw")
    ix = np.flatnonzero(a["eligible"] & (a["cycle"] == code))
    if len(ix) < MIN_N:
        for key in keys:
            effects[key] = _unsupported("support")
        return None
    if not _input_ready(a, ix):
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
    weight = a["weights"][ix].astype(np.float64)
    normalized = weight / float(weight.mean())
    q, rank, root, threshold = d80._basis(nuisance, normalized)
    outcome = a["fev1_change_ml"][ix].astype(np.float64)
    scores = {"bran": a["bran_frozen_output"][ix] / a["bran_reference_sd"],
              "raw": a["raw_frozen_output"][ix] / a["raw_reference_sd"]}
    fits = {key: d87._fit_projection(scores[branch], outcome, q, rank, root, threshold)
            for branch, key in zip(("bran", "raw"), keys, strict=True)}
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
        fit = fits[key]
        effects[key] = (_supported(fit["beta"], float(covariance[j, j]), design.df)
                        if fit is not None else _unsupported("unestimable"))
    return MappingProxyType({
        "selected": d87._private(ix), "design_index": d87._private(index),
        "nuisance": d87._private(nuisance),
        "bran_score": d87._private(scores["bran"]),
        "raw_score": d87._private(scores["raw"]),
        "normalized_weight": d87._private(normalized),
        "nuisance_rank": rank, "design_df": design.df,
        "covariance": d87._private(covariance), "fits": MappingProxyType(fits),
    })


def analyze_family(a) -> PrivateAnalysis:
    """Return the four-cell aggregate and private replay data."""
    _validate(a)
    inputs = MappingProxyType({key: (d87._private(value) if type(value) is np.ndarray
                                      else value) for key, value in a.items()})
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    traces = {}
    if bool(a["source_supported"]):
        for code, letter in ((1, "F"), (2, "G")):
            trace = _cycle(a, code, effects)
            if trace is not None:
                traces[letter] = trace
    _holm_all(effects)
    aggregate = {"schema": SCHEMA, "status": "completed_fixed_family",
                 "outcome": "observed_fev1_change_ml",
                 "effect_units": "ml_per_original_AI_READI_reference_SD",
                 "family_size": len(EFFECT_KEYS),
                 "interval_percent": INTERVAL_PERCENT, "effects": effects,
                 "full_roster_taylor": True, "frozen_axis_required": True,
                 "cross_sectional_only": True, "patient_content_emitted": False}
    validate_report(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(traces), aggregate)


def validate_report(result):
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "effects", "full_roster_taylor",
        "frozen_axis_required", "cross_sectional_only", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "observed_fev1_change_ml"
            and result["effect_units"] == "ml_per_original_AI_READI_reference_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(EFFECT_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and result["full_roster_taylor"] is True
            and result["frozen_axis_required"] is True
            and result["cross_sectional_only"] is True
            and result["patient_content_emitted"] is False)
    effects = result["effects"]
    require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
    for cell in effects.values():
        require(type(cell) is dict and set(cell) == {
            "status", "reason", "beta_ml_per_AI_READI_reference_sd", "se_ml",
            "ci98_75_low_ml", "ci98_75_high_ml", "p_unadjusted", "p_holm"}
            and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[key] is None for key in (
                        "beta_ml_per_AI_READI_reference_sd", "se_ml",
                        "ci98_75_low_ml", "ci98_75_high_ml"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == 1.0 and cell["p_holm"] == 1.0)
        else:
            require(cell["reason"] is None)
            beta, se, low, high, p, adjusted = (cell[key] for key in (
                "beta_ml_per_AI_READI_reference_sd", "se_ml",
                "ci98_75_low_ml", "ci98_75_high_ml", "p_unadjusted", "p_holm"))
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
