"""D92 survey effects on the symbol-coding score, conditioned on grip strength in the same people."""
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


ERROR = "bran_grip_cognition_effect_d92_invalid"
SCHEMA = "bran-grip-cognition-effect-d92-v1"
INPUT_KEYS = d89.INPUT_KEYS | frozenset({"grip_kg"})
BASE_KEYS = d87.BASE_KEYS
FAMILY_KEYS = d87.FAMILY_KEYS
INTERVAL_PERCENT = 99.375
FAMILY_SIZE = 8
MIN_N = 200
MIN_LEVEL = 20
MIN_RESIDUAL_DF = 20
REASONS = frozenset({"source", "support", "input_unavailable", "design",
                     "unestimable", "variance", "base_unsupported"})


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self):
        return "<PrivateD92GripCognitionEffectAnalysis redacted>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _validate(a):
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    d89._validate({key: a[key] for key in d89.INPUT_KEYS})
    grip = a["grip_kg"]
    require(type(grip) is np.ndarray and grip.shape == a["cycle"].shape
            and grip.dtype == np.dtype(np.float64))


def _empty_family(reason):
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_correct_matches_per_D_score_sd": None,
            "se_correct_matches": None,
            "ci99_375_low_correct_matches": None,
            "ci99_375_high_correct_matches": None,
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _empty_base(reason):
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_correct_matches_per_D_score_sd": None,
            "se_correct_matches": None}


def _family_supported(beta, variance, df):
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _empty_family("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * FAMILY_SIZE), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    require(math.isfinite(critical) and math.isfinite(p))
    return {"status": "supported", "reason": None,
            "beta_correct_matches_per_D_score_sd": float(beta),
            "se_correct_matches": float(se),
            "ci99_375_low_correct_matches": float(beta - critical * se),
            "ci99_375_high_correct_matches": float(beta + critical * se),
            "p_unadjusted": p, "p_holm": None}


def _base_supported(beta, variance):
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _empty_base("variance")
    return {"status": "supported", "reason": None,
            "beta_correct_matches_per_D_score_sd": float(beta),
            "se_correct_matches": float(math.sqrt(variance))}


def _holm_all(family):
    order = sorted(FAMILY_KEYS, key=lambda key: family[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(order):
        running = max(running, min(1.0, (FAMILY_SIZE - i) * family[key]["p_unadjusted"]))
        family[key]["p_holm"] = float(running)


def _cycle(a, code, family, base):
    require(d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF
            and d87.RELATIVE_TOL == d80.SCORE_RELATIVE_TOL)
    letter = "G" if code == 1 else "H"
    keys = {branch: f"{letter}_{branch}" for branch in ("bran", "raw")}
    selected = a["eligible"] & (a["cycle"] == code)
    ix = np.flatnonzero(selected)
    if len(ix) < MIN_N or any(np.count_nonzero(a["dpq040"][ix] == level) < MIN_LEVEL
                              for level in range(4)):
        for key in keys.values():
            base[key] = _empty_base("support")
            family[key + "_adjusted"] = _empty_family("support")
            family[key + "_change"] = _empty_family("support")
        return None
    y, grip = a["dsst_correct"][ix], a["grip_kg"][ix]
    numeric = tuple(a[key][ix] for key in (
        "dsst_correct", "grip_kg", "dpq040", "age_years", "education",
        "language", "race", "pir", "bran_score", "raw_score", "weights"))
    if (not all(np.isfinite(value).all() for value in numeric)
            or not np.isfinite(a["original_nuisance"][ix]).all()
            or not np.all((y >= 0) & (y <= 133) & (y == np.floor(y))
                              & (grip > 0) & (a["age_years"][ix] >= 60)
                              & (a["age_years"][ix] <= 79)
                              & (a["weights"][ix] > 0))
            or not np.isin(a["dpq040"][ix], (0, 1, 2, 3)).all()
            or not np.isin(a["education"][ix], (0, 1, 2, 3)).all()
            or not np.isin(a["language"][ix], (1, 2, 3)).all()
            or not np.isin(a["race"][ix], (1, 2, 3, 4, 5)).all()
            or not np.isin(a["pir"][ix], (0, 1, 2, 3)).all()
            or not np.array_equal(a["original_nuisance"][ix, 0], np.ones(len(ix)))):
        for key in keys.values():
            base[key] = _empty_base("input_unavailable")
            family[key + "_adjusted"] = _empty_family("input_unavailable")
            family[key + "_change"] = _empty_family("input_unavailable")
        return MappingProxyType({"selected": d87._private(ix)})
    try:
        design, remap = d80._qualified_design(
            code, a["roster_cycle"], a["roster_stratum"], a["roster_psu"])
    except ValueError:
        for key in keys.values():
            base[key] = _empty_base("design")
            family[key + "_adjusted"] = _empty_family("design")
            family[key + "_change"] = _empty_family("design")
        return MappingProxyType({"selected": d87._private(ix)})
    index = remap[a["design_index"][ix]]
    require(np.all(index >= 0))
    context = d89._nuisance(a, ix)
    adjusted_context = np.column_stack((context, grip / 10.0))
    require(context.shape[1] == a["original_nuisance"].shape[1] + 16
            and adjusted_context.shape[1] == context.shape[1] + 1
            and np.isfinite(adjusted_context).all())
    weight = a["weights"][ix].astype(np.float64)
    normalized = weight / float(weight.mean())
    q_base, rank_base, root, threshold_base = d80._basis(context, normalized)
    q_adj, rank_adj, adj_root, threshold_adj = d80._basis(adjusted_context, normalized)
    require(np.array_equal(root, adj_root) and rank_adj >= rank_base)
    weighted_grip = root * (grip / 10.0)
    residual_grip = weighted_grip - q_base @ (q_base.T @ weighted_grip)
    grip_adds_rank = rank_adj > rank_base
    # A redundant grip column leaves the estimable nuisance span unchanged.
    # Reusing its canonical base basis avoids a floating-point false change.
    q_adjusted_fit = q_adj if grip_adds_rank else q_base
    fits = {}
    for branch, key in keys.items():
        score = a[branch + "_score"][ix].astype(np.float64)
        fits[key + "_base"] = d87._fit_projection(
            score, y.astype(np.float64), q_base, rank_base, root, threshold_base)
        fits[key + "_adjusted"] = d87._fit_projection(
            score, y.astype(np.float64), q_adjusted_fit, rank_adj, root, threshold_adj)
    names = (f"{letter}_bran_base", f"{letter}_bran_adjusted",
             f"{letter}_raw_base", f"{letter}_raw_adjusted")
    position = {name: j for j, name in enumerate(names)}
    active = [name for name in names if fits[name] is not None]
    covariance = np.full((4, 4), np.nan, dtype=np.float64)
    if active:
        influences = np.column_stack([fits[name]["influence"] for name in active])
        active_cov = d80._survey_module().design_meat(influences, index, design)
        require(active_cov.shape == (len(active), len(active)))
        for j, first in enumerate(active):
            for k, second in enumerate(active):
                covariance[position[first], position[second]] = active_cov[j, k]
    for branch, key in keys.items():
        bname, aname = key + "_base", key + "_adjusted"
        bfit, afit = fits[bname], fits[aname]
        bi, ai = position[bname], position[aname]
        base[key] = (_base_supported(bfit["beta"], float(covariance[bi, bi]))
                     if bfit is not None else _empty_base("unestimable"))
        family[key + "_adjusted"] = (
            _family_supported(afit["beta"], float(covariance[ai, ai]), design.df)
            if afit is not None else _empty_family("unestimable"))
        if base[key]["status"] != "supported":
            family[key + "_change"] = _empty_family("base_unsupported")
        elif afit is None:
            family[key + "_change"] = _empty_family("unestimable")
        else:
            variance = float(covariance[ai, ai] + covariance[bi, bi]
                             - 2 * covariance[ai, bi])
            family[key + "_change"] = _family_supported(
                afit["beta"] - bfit["beta"], variance, design.df)
    return MappingProxyType({
        "selected": d87._private(ix), "design_index": d87._private(index),
        "base_nuisance": d87._private(context),
        "adjusted_nuisance": d87._private(adjusted_context),
        "normalized_weight": d87._private(normalized),
        "grip_residual": d87._private(residual_grip),
        "grip_adds_rank": grip_adds_rank,
        "base_rank": rank_base, "adjusted_rank": rank_adj,
        "design_df": design.df, "covariance": d87._private(covariance),
        "fits": MappingProxyType(fits),
    })


def analyze_family(a) -> PrivateAnalysis:
    """Return the fixed-family report and private replay material."""
    _validate(a)
    inputs = MappingProxyType({key: (d87._private(value) if type(value) is np.ndarray
                                      else value) for key, value in a.items()})
    family = {key: _empty_family("source") for key in FAMILY_KEYS}
    base = {key: _empty_base("source") for key in BASE_KEYS}
    traces = {}
    if a["source_supported"]:
        for code, letter in ((1, "G"), (2, "H")):
            trace = _cycle(a, code, family, base)
            if trace is not None:
                traces[letter] = trace
    _holm_all(family)
    aggregate = {"schema": SCHEMA, "status": "completed_fixed_family",
                 "outcome": "dsst_correct_matches",
                 "effect_units": "correct_matches_per_original_D_profile_SD",
                 "grip_term": "combined_grip_kg/10",
                 "family_size": FAMILY_SIZE, "interval_percent": INTERVAL_PERCENT,
                 "family": family, "descriptive_base": base,
                 "full_roster_taylor": True, "paired_covariance": True,
                 "frozen_D_profile": True, "cross_sectional_only": True,
                 "patient_content_emitted": False}
    validate_report(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(traces), aggregate)


def validate_report(result):
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "grip_term",
        "family_size", "interval_percent", "family", "descriptive_base",
        "full_roster_taylor", "paired_covariance", "frozen_D_profile",
        "cross_sectional_only", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "dsst_correct_matches"
            and result["effect_units"] == "correct_matches_per_original_D_profile_SD"
            and result["grip_term"] == "combined_grip_kg/10"
            and type(result["family_size"]) is int and result["family_size"] == FAMILY_SIZE
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and all(result[key] is True for key in (
                "full_roster_taylor", "paired_covariance", "frozen_D_profile",
                "cross_sectional_only"))
            and result["patient_content_emitted"] is False)
    family, base = result["family"], result["descriptive_base"]
    require(type(family) is dict and tuple(family) == FAMILY_KEYS
            and type(base) is dict and tuple(base) == BASE_KEYS)
    for cell in family.values():
        require(type(cell) is dict and set(cell) == {
            "status", "reason", "beta_correct_matches_per_D_score_sd",
            "se_correct_matches", "ci99_375_low_correct_matches",
            "ci99_375_high_correct_matches", "p_unadjusted", "p_holm"}
            and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[key] is None for key in (
                        "beta_correct_matches_per_D_score_sd", "se_correct_matches",
                        "ci99_375_low_correct_matches", "ci99_375_high_correct_matches"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == 1.0 and cell["p_holm"] == 1.0)
        else:
            require(cell["reason"] is None)
            beta, se, low, high, p, adjusted = (cell[key] for key in (
                "beta_correct_matches_per_D_score_sd", "se_correct_matches",
                "ci99_375_low_correct_matches", "ci99_375_high_correct_matches",
                "p_unadjusted", "p_holm"))
            require(all(type(value) is float and math.isfinite(value) for value in
                        (beta, se, low, high, p, adjusted)) and se > 0
                    and low < beta < high and 0 <= p <= adjusted <= 1)
    for cell in base.values():
        require(type(cell) is dict and set(cell) == {
            "status", "reason", "beta_correct_matches_per_D_score_sd",
            "se_correct_matches"} and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and cell["beta_correct_matches_per_D_score_sd"] is None
                    and cell["se_correct_matches"] is None)
        else:
            require(cell["reason"] is None
                    and type(cell["beta_correct_matches_per_D_score_sd"]) is float
                    and math.isfinite(cell["beta_correct_matches_per_D_score_sd"])
                    and type(cell["se_correct_matches"]) is float
                    and math.isfinite(cell["se_correct_matches"])
                    and cell["se_correct_matches"] > 0)
    expected = {key: dict(value) for key, value in family.items()}
    _holm_all(expected)
    require(all(math.isclose(family[key]["p_holm"], expected[key]["p_holm"],
                             rel_tol=1e-12, abs_tol=1e-15) for key in FAMILY_KEYS))
    for key in BASE_KEYS:
        initial, adjusted, change = (base[key], family[key + "_adjusted"],
                                     family[key + "_change"])
        if initial["status"] != "supported":
            require(change["status"] == "unsupported")
        if all(cell["status"] == "supported" for cell in (initial, adjusted, change)):
            require(math.isclose(
                change["beta_correct_matches_per_D_score_sd"],
                adjusted["beta_correct_matches_per_D_score_sd"]
                - initial["beta_correct_matches_per_D_score_sd"],
                rel_tol=1e-12, abs_tol=1e-12))
    json.dumps(result, sort_keys=True, allow_nan=False)
    return True


def same_private_analysis(left, right):
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (d87._same(left.input_arrays, right.input_arrays)
            and d87._same(left.traces, right.traces)
            and d87._same(left.aggregate, right.aggregate))
