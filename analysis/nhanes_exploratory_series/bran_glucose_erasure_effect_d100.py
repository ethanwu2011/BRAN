"""D100 paired effects of erasing ordinary glucose, on the fixed D96 domain."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_ogtt_effect_d96 as d96
import bran_fatigue_grip_effect_d80 as d80
import bran_grip_lean_joint_effect_d87 as d87


ERROR = "bran_glucose_erasure_effect_d100_invalid"
SCHEMA = "bran-glucose-erasure-effect-d100-v1"
CYCLE_CODES = d96.CYCLE_CODES
EFFECT_KEYS = tuple(
    f"{cycle}_{branch}_{kind}"
    for cycle, _ in CYCLE_CODES
    for branch in ("bran", "raw")
    for kind in ("erased", "change")
)
BASE_KEYS = tuple(f"{cycle}_{branch}" for cycle, _ in CYCLE_CODES
                   for branch in ("bran", "raw"))
INPUT_KEYS = d96.INPUT_KEYS | {"bran_erased_score", "raw_erased_score"}
INTERVAL_PERCENT = 99.375
MIN_CYCLE_N = d96.MIN_CYCLE_N
MIN_RESIDUAL_DF = d96.MIN_RESIDUAL_DF
REASONS = frozenset(("source", "support", "input_unavailable", "baseline",
                     "design", "unestimable", "variance"))


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    baseline_aggregate: dict = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD100GlucoseErasureEffectAnalysis withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _frozen(value: np.ndarray) -> np.ndarray:
    array = np.array(value, copy=True, order="C")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _validate(a: Mapping) -> dict:
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    baseline = {key: a[key] for key in d96.INPUT_KEYS}
    d96._validate(baseline)
    n = len(a["cycle"])
    for name in ("bran_erased_score", "raw_erased_score"):
        value = a[name]
        require(type(value) is np.ndarray and value.shape == (n,)
                and value.dtype.kind == "f")
    return baseline


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "estimate_mg_dl_per_original_AI_reference_SD": None,
            "se_mg_dl": None, "ci99_375_low_mg_dl": None,
            "ci99_375_high_mg_dl": None,
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _supported(beta: float, variance: float, df: int) -> dict:
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    low, high = beta - critical * se, beta + critical * se
    if not all(map(math.isfinite, (se, critical, p, low, high))):
        return _unsupported("variance")
    return {"status": "supported", "reason": None,
            "estimate_mg_dl_per_original_AI_reference_SD": float(beta),
            "se_mg_dl": float(se), "ci99_375_low_mg_dl": float(low),
            "ci99_375_high_mg_dl": float(high),
            "p_unadjusted": p, "p_holm": None}


def _holm_all(effects: dict) -> None:
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i)
                                   * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def _cycle(a: Mapping, baseline: PrivateAnalysis | object, cycle_name: str,
           cycle_code: int, effects: dict, base_slopes: dict):
    keys = tuple(f"{cycle_name}_{branch}_{kind}"
                 for branch in ("bran", "raw")
                 for kind in ("erased", "change"))
    ix = np.flatnonzero(a["eligible"] & (a["cycle"] == cycle_code))
    if len(ix) < MIN_CYCLE_N:
        for key in keys:
            effects[key] = _unsupported("support")
        return MappingProxyType({"selected": d87._private(ix)})
    for branch in ("bran", "raw"):
        original = baseline.aggregate["effects"][f"{cycle_name}_{branch}"]
        base_slopes[f"{cycle_name}_{branch}"] = original[
            "beta_mg_dl_per_original_AI_reference_SD"]
    if any(baseline.aggregate["effects"][f"{cycle_name}_{branch}"]["status"]
           != "supported" for branch in ("bran", "raw")):
        for key in keys:
            effects[key] = _unsupported("baseline")
        return MappingProxyType({"selected": d87._private(ix)})
    if not all(np.isfinite(a[branch + "_erased_score"][ix]).all()
               for branch in ("bran", "raw")):
        for key in keys:
            effects[key] = _unsupported("input_unavailable")
        return MappingProxyType({"selected": d87._private(ix)})
    try:
        design, roster_index, global_to_local = d96._design(a, cycle_code)
    except ValueError:
        for key in keys:
            effects[key] = _unsupported("design")
        return MappingProxyType({"selected": d87._private(ix)})
    local_index = global_to_local[a["design_index"][ix]]
    require(np.all(local_index >= 0))
    context = d96._nuisance(a, ix)
    normalized = a["weights"][ix] / float(a["weights"][ix].mean())
    require(context.shape == (len(ix), 26)
            and np.isfinite(context).all() and np.isfinite(normalized).all()
            and d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF
            and d87.RELATIVE_TOL == d80.SCORE_RELATIVE_TOL)
    q, rank, root, threshold = d80._basis(context, normalized)
    y = a["ogtt_mg_dl"][ix]
    fits = {}
    estimates = {}
    influences = {}
    for branch in ("bran", "raw"):
        base_fit = d87._fit_projection(a[branch + "_score"][ix], y,
                                        q, rank, root, threshold)
        erased_fit = d87._fit_projection(a[branch + "_erased_score"][ix], y,
                                          q, rank, root, threshold)
        fits[branch] = MappingProxyType({"base": base_fit, "erased": erased_fit})
        base_beta = base_slopes[f"{cycle_name}_{branch}"]
        require(base_fit is not None and base_beta is not None
                and math.isclose(base_fit["beta"], base_beta,
                                 rel_tol=0.0, abs_tol=0.0))
        erased_key = f"{cycle_name}_{branch}_erased"
        change_key = f"{cycle_name}_{branch}_change"
        if erased_fit is None:
            effects[erased_key] = _unsupported("unestimable")
            effects[change_key] = _unsupported("unestimable")
        else:
            estimates[erased_key] = float(erased_fit["beta"])
            estimates[change_key] = float(erased_fit["beta"] - base_fit["beta"])
            influences[erased_key] = d87._private(erased_fit["influence"])
            influences[change_key] = d87._private(
                erased_fit["influence"] - base_fit["influence"])
    covariance = np.full((4, 4), np.nan)
    active = [key for key in keys if key in influences]
    if active:
        meat = d80._survey_module().design_meat(
            np.column_stack([influences[key] for key in active]), local_index, design)
        require(meat.shape == (len(active), len(active)))
        for i, first in enumerate(active):
            for j, second in enumerate(active):
                covariance[keys.index(first), keys.index(second)] = meat[i, j]
    for key in active:
        effects[key] = _supported(estimates[key],
                                  float(covariance[keys.index(key), keys.index(key)]),
                                  design.df)
    return MappingProxyType({
        "selected": d87._private(ix),
        "local_design_index": d87._private(local_index),
        "roster_index": d87._private(roster_index),
        "nuisance": d87._private(context),
        "normalized_weight": d87._private(normalized),
        "nuisance_rank": rank, "design_df": design.df,
        "fits": MappingProxyType(fits),
        "estimates": MappingProxyType(estimates),
        "influences": MappingProxyType(influences),
        "covariance": d87._private(covariance),
    })


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Compute the unchanged D96 reference and eight paired ablation cells."""
    baseline_map = _validate(a)
    inputs = MappingProxyType({key: _frozen(value) for key, value in a.items()})
    baseline = d96.analyze_family(baseline_map)
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    base_slopes = {key: None for key in BASE_KEYS}
    traces = {}
    source_supported = bool(a["source_supported"][()])
    both_cycles_supported = all(
        np.count_nonzero(a["eligible"] & (a["cycle"] == code)) >= MIN_CYCLE_N
        for _, code in CYCLE_CODES)
    if source_supported and both_cycles_supported:
        for cycle_name, cycle_code in CYCLE_CODES:
            traces[cycle_name] = _cycle(a, baseline, cycle_name, cycle_code,
                                        effects, base_slopes)
    elif source_supported:
        effects = {key: _unsupported("support") for key in EFFECT_KEYS}
    _holm_all(effects)
    aggregate = {
        "schema": SCHEMA, "status": "completed_fixed_family",
        "outcome": "observed_two_hour_ogtt_glucose_mg_dl",
        "effect_units": "mg_dl_per_original_AI_reference_SD",
        "family_size": len(EFFECT_KEYS), "interval_percent": float(INTERVAL_PERCENT),
        "effects": effects, "original_slopes_descriptive_only": base_slopes,
        "paired_same_domain": True, "full_cycle_roster_taylor": True,
        "original_observation_fraction_preserved": True,
        "original_D96_reference_unchanged": True,
        "frozen_original_profiles": True, "posthoc_sensitivity_only": True,
        "patient_content_emitted": False,
    }
    validate_report(aggregate)
    return PrivateAnalysis(inputs, baseline.aggregate, MappingProxyType(traces), aggregate)


def validate_report(result: dict) -> bool:
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "effects", "original_slopes_descriptive_only",
        "paired_same_domain", "full_cycle_roster_taylor",
        "original_observation_fraction_preserved",
        "original_D96_reference_unchanged", "frozen_original_profiles",
        "posthoc_sensitivity_only", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["outcome"] == "observed_two_hour_ogtt_glucose_mg_dl"
            and result["effect_units"] == "mg_dl_per_original_AI_reference_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(EFFECT_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and all(result[name] is True for name in (
                "paired_same_domain", "full_cycle_roster_taylor",
                "original_observation_fraction_preserved",
                "original_D96_reference_unchanged", "frozen_original_profiles",
                "posthoc_sensitivity_only"))
            and result["patient_content_emitted"] is False)
    base = result["original_slopes_descriptive_only"]
    require(type(base) is dict and set(base) == set(BASE_KEYS))
    for value in base.values():
        require(value is None or (type(value) is float and math.isfinite(value)))
    effects = result["effects"]
    require(type(effects) is dict and set(effects) == set(EFFECT_KEYS))
    for cell in effects.values():
        require(type(cell) is dict and set(cell) == set(_unsupported("source"))
                and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[name] is None for name in (
                        "estimate_mg_dl_per_original_AI_reference_SD", "se_mg_dl",
                        "ci99_375_low_mg_dl", "ci99_375_high_mg_dl"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == cell["p_holm"] == 1.0)
        else:
            beta, se, low, high, p, adjusted = (
                cell[name] for name in (
                    "estimate_mg_dl_per_original_AI_reference_SD", "se_mg_dl",
                    "ci99_375_low_mg_dl", "ci99_375_high_mg_dl",
                    "p_unadjusted", "p_holm"))
            require(cell["reason"] is None
                    and all(type(value) is float and math.isfinite(value)
                            for value in (beta, se, low, high, p, adjusted))
                    and se > 0 and low < beta < high
                    and math.isclose(beta - low, high - beta,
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
            and d87._same(left.baseline_aggregate, right.baseline_aggregate)
            and d87._same(left.traces, right.traces)
            and d87._same(left.aggregate, right.aggregate))
