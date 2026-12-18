"""D87 survey estimators for grip strength and DXA lean mass in the same people."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_fatigue_grip_effect_d80 as d80


ERROR = "bran_grip_lean_joint_effect_d87_invalid"
SCHEMA = "bran-grip-lean-joint-effect-d87-v1"
INPUT_KEYS = frozenset({
    "seqn", "cycle", "eligible", "grip_kg", "alm_kg", "dpq040",
    "original_nuisance", "height_cm", "age_years", "female",
    "bran_score", "raw_score", "weights", "design_index",
    "roster_seqn", "roster_weight", "roster_cycle", "roster_stratum",
    "roster_psu", "source_supported",
})
BASE_KEYS = ("G_bran", "G_raw", "H_bran", "H_raw")
FAMILY_KEYS = tuple(f"{key}_{term}" for key in BASE_KEYS
                    for term in ("adjusted", "change"))
INTERVAL_PERCENT = 99.375
FAMILY_SIZE = 8
MIN_N = 200
MIN_LEVEL = 20
MIN_RESIDUAL_DF = 20
RELATIVE_TOL = 1e-10
REASONS = frozenset({"source", "support", "input_unavailable", "design",
                     "lean_aliased", "unestimable", "variance"})


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def _private(array):
    copy = np.ascontiguousarray(np.array(array, copy=True))
    return np.frombuffer(copy.tobytes(), dtype=copy.dtype).reshape(copy.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self):
        return "<PrivateD87JointEffectAnalysis redacted>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _vector(value, n, kind):
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in kind)


def _validate(a):
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    require(type(a["source_supported"]) is bool)
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1 and cycle.dtype.kind in "iu")
    n = len(cycle)
    require(n > 0 and np.isin(cycle, (1, 2)).all())
    for key in ("seqn", "dpq040", "female", "design_index"):
        _vector(a[key], n, "iu")
    _vector(a["eligible"], n, "b")
    for key in ("grip_kg", "alm_kg", "height_cm", "age_years",
                "bran_score", "raw_score", "weights"):
        _vector(a[key], n, "f")
    nuisance = a["original_nuisance"]
    require(type(nuisance) is np.ndarray and nuisance.dtype == np.dtype(np.float64)
            and nuisance.ndim == 2 and nuisance.shape[0] == n
            and nuisance.shape[1] >= 1)
    roster_cycle = a["roster_cycle"]
    require(type(roster_cycle) is np.ndarray and roster_cycle.ndim == 1
            and roster_cycle.dtype.kind in "iu" and np.isin(roster_cycle, (1, 2)).all())
    m = len(roster_cycle)
    require(m > 0)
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


def _empty_family(reason):
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_kg_per_original_D_score_sd": None, "se_kg": None,
            "ci99_375_low_kg": None, "ci99_375_high_kg": None,
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _empty_base(reason):
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_kg_per_original_D_score_sd": None, "se_kg": None}


def _fit_projection(score, outcome, q, rank, root, threshold):
    n = len(score)
    if n - rank - 1 < MIN_RESIDUAL_DF:
        return None
    weighted_score = root * score
    residual_score = weighted_score - q @ (q.T @ weighted_score)
    residual_norm = float(np.linalg.norm(residual_score))
    if not math.isfinite(residual_norm) or residual_norm <= max(
            threshold, RELATIVE_TOL * float(np.linalg.norm(weighted_score))):
        return None
    weighted_outcome = root * outcome
    residual_outcome = weighted_outcome - q @ (q.T @ weighted_outcome)
    denominator = float(residual_score @ residual_score)
    beta = float((residual_score @ residual_outcome) / denominator)
    weighted_error = residual_outcome - beta * residual_score
    influence = residual_score * weighted_error / denominator
    if not (math.isfinite(beta) and np.isfinite(influence).all() and denominator > 0):
        return None
    return {"beta": beta, "influence": _private(influence),
            "score_residual": _private(residual_score),
            "outcome_residual": _private(residual_outcome),
            "weighted_error": _private(weighted_error),
            "denominator": denominator, "rank": rank}


def _holm_all(family):
    ordered = sorted(FAMILY_KEYS, key=lambda key: family[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (FAMILY_SIZE - i) * family[key]["p_unadjusted"]))
        family[key]["p_holm"] = float(running)


def _family_supported(beta, variance, df):
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _empty_family("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * FAMILY_SIZE), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    require(math.isfinite(critical) and math.isfinite(p))
    return {"status": "supported", "reason": None,
            "beta_kg_per_original_D_score_sd": float(beta), "se_kg": float(se),
            "ci99_375_low_kg": float(beta - critical * se),
            "ci99_375_high_kg": float(beta + critical * se),
            "p_unadjusted": p, "p_holm": None}


def _base_supported(beta, variance):
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _empty_base("variance")
    return {"status": "supported", "reason": None,
            "beta_kg_per_original_D_score_sd": float(beta),
            "se_kg": float(math.sqrt(variance))}


def _cycle_effect(a, code, family, base):
    letter = "G" if code == 1 else "H"
    keys = {branch: f"{letter}_{branch}" for branch in ("bran", "raw")}
    selected = a["eligible"] & (a["cycle"] == code)
    ix = np.flatnonzero(selected)
    if len(ix) < MIN_N or any(np.count_nonzero(a["dpq040"][ix] == level) < MIN_LEVEL
                              for level in range(4)):
        return None
    numeric = tuple(a[key][ix] for key in (
        "grip_kg", "alm_kg", "dpq040", "height_cm", "age_years",
        "female", "bran_score", "raw_score", "weights"))
    if (not all(np.isfinite(value).all() for value in numeric)
            or not np.isfinite(a["original_nuisance"][ix]).all()
            or not np.all((a["grip_kg"][ix] > 0) & (a["alm_kg"][ix] > 0)
                              & (a["height_cm"][ix] > 0)
                              & (a["age_years"][ix] >= 40)
                              & (a["age_years"][ix] <= 59)
                              & (a["weights"][ix] > 0))
            or not np.isin(a["dpq040"][ix], (0, 1, 2, 3)).all()
            or not np.isin(a["female"][ix], (0, 1)).all()
            or not np.array_equal(a["original_nuisance"][ix, 0], np.ones(len(ix)))):
        for key in keys.values():
            base[key] = _empty_base("input_unavailable")
            family[key + "_adjusted"] = _empty_family("input_unavailable")
            family[key + "_change"] = _empty_family("input_unavailable")
        return MappingProxyType({"selected": _private(ix)})
    try:
        design, remap = d80._qualified_design(
            code, a["roster_cycle"], a["roster_stratum"], a["roster_psu"])
    except ValueError:
        for key in keys.values():
            base[key] = _empty_base("design")
            family[key + "_adjusted"] = _empty_family("design")
            family[key + "_change"] = _empty_family("design")
        return MappingProxyType({"selected": _private(ix)})
    index = remap[a["design_index"][ix]]
    require(np.all(index >= 0))
    context = d80._context(a["original_nuisance"][ix], a["dpq040"][ix],
                           a["height_cm"][ix], a["age_years"][ix],
                           a["female"][ix])
    lean = (a["alm_kg"][ix].astype(np.float64) - 20.0) / 5.0
    adjusted_context = np.column_stack((context, lean))
    weight = a["weights"][ix].astype(np.float64)
    normalized = weight / float(weight.mean())
    q_base, rank_base, root, threshold_base = d80._basis(context, normalized)
    q_adj, rank_adj, adj_root, threshold_adj = d80._basis(adjusted_context, normalized)
    require(np.array_equal(root, adj_root) and rank_adj >= rank_base)
    weighted_lean = root * lean
    lean_residual = weighted_lean - q_base @ (q_base.T @ weighted_lean)
    lean_ok = (rank_adj > rank_base and
               float(np.linalg.norm(lean_residual)) > max(
                   threshold_base, RELATIVE_TOL * float(np.linalg.norm(weighted_lean))))
    outcomes = a["grip_kg"][ix].astype(np.float64)
    fits = {}
    for branch, key in keys.items():
        score = a[branch + "_score"][ix].astype(np.float64)
        fits[key + "_base"] = _fit_projection(
            score, outcomes, q_base, rank_base, root, threshold_base)
        fits[key + "_adjusted"] = (_fit_projection(
            score, outcomes, q_adj, rank_adj, root, threshold_adj)
            if lean_ok else None)
    active = [name for name in (f"{letter}_bran_base", f"{letter}_bran_adjusted",
                                f"{letter}_raw_base", f"{letter}_raw_adjusted")
              if fits[name] is not None]
    covariance = np.full((4, 4), np.nan, dtype=np.float64)
    position = {name: j for j, name in enumerate((
        f"{letter}_bran_base", f"{letter}_bran_adjusted",
        f"{letter}_raw_base", f"{letter}_raw_adjusted"))}
    if active:
        influences = np.column_stack([fits[name]["influence"] for name in active])
        active_covariance = d80._survey_module().design_meat(influences, index, design)
        require(active_covariance.shape == (len(active), len(active)))
        for j, first in enumerate(active):
            for k, second in enumerate(active):
                covariance[position[first], position[second]] = active_covariance[j, k]
    for branch, key in keys.items():
        bname, aname = key + "_base", key + "_adjusted"
        bfit, afit = fits[bname], fits[aname]
        bi, ai = position[bname], position[aname]
        base[key] = (_base_supported(bfit["beta"], float(covariance[bi, bi]))
                     if bfit is not None else _empty_base("unestimable"))
        family[key + "_adjusted"] = (
            _family_supported(afit["beta"], float(covariance[ai, ai]), design.df)
            if afit is not None else _empty_family("lean_aliased" if not lean_ok else "unestimable"))
        if bfit is None or afit is None:
            family[key + "_change"] = _empty_family(
                "lean_aliased" if not lean_ok else "unestimable")
        else:
            variance = float(covariance[ai, ai] + covariance[bi, bi]
                             - 2.0 * covariance[ai, bi])
            family[key + "_change"] = _family_supported(
                afit["beta"] - bfit["beta"], variance, design.df)
    trace = {"selected": _private(ix), "design_index": _private(index),
             "base_context": _private(context), "adjusted_context": _private(adjusted_context),
             "normalized_weight": _private(normalized), "lean_residual": _private(lean_residual),
             "lean_estimable": lean_ok, "base_rank": rank_base,
             "adjusted_rank": rank_adj, "design_df": design.df,
             "covariance": _private(covariance), "fits": MappingProxyType(fits)}
    return MappingProxyType(trace)


def analyze_family(a) -> PrivateAnalysis:
    """Return in-memory replay material with identifiers removed and the aggregate results."""
    _validate(a)
    copied = MappingProxyType({key: (_private(value) if type(value) is np.ndarray else value)
                               for key, value in a.items()})
    family = {key: _empty_family("source") for key in FAMILY_KEYS}
    base = {key: _empty_base("source") for key in BASE_KEYS}
    traces = {}
    if a["source_supported"]:
        for code, letter in ((1, "G"), (2, "H")):
            result = _cycle_effect(a, code, family, base)
            if result is None:
                for branch in ("bran", "raw"):
                    key = f"{letter}_{branch}"
                    base[key] = _empty_base("support")
                    family[key + "_adjusted"] = _empty_family("support")
                    family[key + "_change"] = _empty_family("support")
            else:
                traces[letter] = result
    _holm_all(family)
    aggregate = {"schema": SCHEMA, "status": "completed_fixed_family",
                 "estimand": "same_person_conditional_grip_association",
                 "units": "combined_grip_kg_per_original_D_profile_SD",
                 "lean_term": "(appendicular_lean_soft_tissue_kg-20)/5",
                 "interval_percent": INTERVAL_PERCENT, "family_size": FAMILY_SIZE,
                 "family": family, "descriptive_base": base,
                 "full_roster_taylor": True, "paired_covariance": True,
                 "cross_sectional_only": True, "patient_content_emitted": False}
    validate_report(aggregate)
    return PrivateAnalysis(copied, MappingProxyType(traces), aggregate)


def validate_report(result):
    require(type(result) is dict and set(result) == {
        "schema", "status", "estimand", "units", "lean_term", "interval_percent",
        "family_size", "family", "descriptive_base", "full_roster_taylor",
        "paired_covariance", "cross_sectional_only", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["estimand"] == "same_person_conditional_grip_association"
            and result["units"] == "combined_grip_kg_per_original_D_profile_SD"
            and result["lean_term"] == "(appendicular_lean_soft_tissue_kg-20)/5"
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and type(result["family_size"]) is int and result["family_size"] == FAMILY_SIZE
            and all(result[key] is True for key in (
                "full_roster_taylor", "paired_covariance", "cross_sectional_only"))
            and result["patient_content_emitted"] is False)
    family, base = result["family"], result["descriptive_base"]
    require(type(family) is dict and tuple(family) == FAMILY_KEYS
            and type(base) is dict and tuple(base) == BASE_KEYS)
    for cell in family.values():
        require(type(cell) is dict and set(cell) == {
            "status", "reason", "beta_kg_per_original_D_score_sd", "se_kg",
            "ci99_375_low_kg", "ci99_375_high_kg", "p_unadjusted", "p_holm"})
        require(cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[key] is None for key in (
                        "beta_kg_per_original_D_score_sd", "se_kg",
                        "ci99_375_low_kg", "ci99_375_high_kg"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == 1.0 and cell["p_holm"] == 1.0)
        else:
            require(cell["reason"] is None)
            beta, se, low, high, p, holm = (cell[key] for key in (
                "beta_kg_per_original_D_score_sd", "se_kg", "ci99_375_low_kg",
                "ci99_375_high_kg", "p_unadjusted", "p_holm"))
            require(all(type(x) is float and math.isfinite(x) for x in
                        (beta, se, low, high, p, holm)) and se > 0
                    and low < beta < high and 0 <= p <= holm <= 1)
    for cell in base.values():
        require(type(cell) is dict and set(cell) == {
            "status", "reason", "beta_kg_per_original_D_score_sd", "se_kg"})
        require(cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS and
                    cell["beta_kg_per_original_D_score_sd"] is None
                    and cell["se_kg"] is None)
        else:
            require(cell["reason"] is None and
                    type(cell["beta_kg_per_original_D_score_sd"]) is float
                    and math.isfinite(cell["beta_kg_per_original_D_score_sd"])
                    and type(cell["se_kg"]) is float and math.isfinite(cell["se_kg"])
                    and cell["se_kg"] > 0)
    for key in BASE_KEYS:
        initial = base[key]
        adjusted = family[key + "_adjusted"]
        change = family[key + "_change"]
        if all(cell["status"] == "supported" for cell in (initial, adjusted, change)):
            require(math.isclose(
                change["beta_kg_per_original_D_score_sd"],
                adjusted["beta_kg_per_original_D_score_sd"]
                - initial["beta_kg_per_original_D_score_sd"],
                rel_tol=1e-12, abs_tol=1e-12))
    expected = {key: dict(value) for key, value in family.items()}
    _holm_all(expected)
    require(all(math.isclose(family[key]["p_holm"], expected[key]["p_holm"],
                             rel_tol=1e-12, abs_tol=1e-15) for key in FAMILY_KEYS))
    json.dumps(result, sort_keys=True, allow_nan=False)
    return True


def _same(left, right):
    if type(left) is np.ndarray or type(right) is np.ndarray:
        return (type(left) is np.ndarray and type(right) is np.ndarray
                and left.dtype == right.dtype and left.shape == right.shape
                and left.tobytes() == right.tobytes())
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (isinstance(left, Mapping) and isinstance(right, Mapping)
                and set(left) == set(right)
                and all(_same(left[key], right[key]) for key in left))
    return type(left) is type(right) and left == right


def same_private_analysis(left, right):
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (_same(left.input_arrays, right.input_arrays)
            and _same(left.traces, right.traces)
            and _same(left.aggregate, right.aggregate))
