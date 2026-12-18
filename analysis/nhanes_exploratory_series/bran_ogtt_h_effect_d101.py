"""D101 OGTT association in NHANES H with glucose erased from the inputs, with full-roster survey inference."""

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


ERROR = "bran_ogtt_h_effect_d101_invalid"
SCHEMA = "bran-ogtt-h-effect-d101-v1"
H_CODE = 2
EFFECT_KEYS = ("H_bran_erased", "H_raw_erased")
INPUT_KEYS = d96.INPUT_KEYS
INTERVAL_PERCENT = 97.5
MIN_N = d96.MIN_CYCLE_N
MIN_RESIDUAL_DF = d96.MIN_RESIDUAL_DF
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
        return "<PrivateD101HOGTTEffectAnalysis withheld>"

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
            and np.all(cycle == H_CODE))
    n = len(cycle)
    for name in ("seqn", "female", "race", "education", "pir", "smoking",
                 "design_index"):
        _array(a[name], (n,), "iu")
    for name in ("ogtt_mg_dl", "fasting_glucose_mg_dl", "hba1c_percent",
                 "bmi_kg_m2", "age_years", "observed_fraction19",
                 "bran_score", "raw_score", "weights"):
        _array(a[name], (n,), "f")
    _array(a["age_spline4"], (n, 4), "f")
    _array(a["eligible"], (n,), "b")
    _array(a["source_supported"], (), "b")
    require(np.all(a["seqn"] > 0) and len(np.unique(a["seqn"])) == n)
    r = len(a["roster_seqn"])
    require(r > 0)
    for name in ("roster_seqn", "roster_cycle", "roster_stratum", "roster_psu"):
        _array(a[name], (r,), "iu")
    _array(a["roster_weight"], (r,), "f")
    require(np.all(a["roster_seqn"] > 0)
            and np.all(a["roster_cycle"] == H_CODE)
            and np.all(a["roster_stratum"] > 0)
            and np.all(a["roster_psu"] > 0)
            and np.isfinite(a["roster_weight"]).all()
            and np.all(a["roster_weight"] > 0)
            and len(np.unique(a["roster_seqn"])) == r)
    lookup = {int(key): i for i, key in enumerate(a["roster_seqn"])}
    expected = np.asarray([lookup.get(int(key), -1) for key in a["seqn"]],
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
            and np.array_equal(a["roster_cycle"][index[assigned]], cycle[assigned])
            and np.array_equal(a["roster_weight"][index[assigned]], a["weights"][assigned]))


def _design(a: Mapping):
    strata = a["roster_stratum"].astype(np.int64)
    native_psu = a["roster_psu"].astype(np.int64)
    pairs = list(zip(strata.tolist(), native_psu.tolist()))
    codes = {pair: i + 1 for i, pair in enumerate(sorted(set(pairs)))}
    unique_psu = np.asarray([codes[pair] for pair in pairs], dtype=np.int64)
    return d80._survey_module().make_design(strata, unique_psu)


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            "beta_mg_dl_per_original_AI_reference_SD": None,
            "se_mg_dl": None, "ci97_5_low_mg_dl": None,
            "ci97_5_high_mg_dl": None,
            "p_unadjusted": None, "p_holm": None,
            "adjustment_input_p": 1.0}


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
            "beta_mg_dl_per_original_AI_reference_SD": float(beta),
            "se_mg_dl": float(se), "ci97_5_low_mg_dl": float(low),
            "ci97_5_high_mg_dl": float(high),
            "p_unadjusted": p, "p_holm": None,
            "adjustment_input_p": p}


def _holm_all(effects: dict) -> None:
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["adjustment_input_p"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i)
                                   * effects[key]["adjustment_input_p"]))
        if effects[key]["status"] == "supported":
            effects[key]["p_holm"] = float(running)


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Estimate the two H-only erased-profile slopes without reading sources."""
    _validate(a)
    inputs = MappingProxyType({name: _frozen(value) for name, value in a.items()})
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    trace = {}
    if bool(a["source_supported"][()]):
        ix = np.flatnonzero(a["eligible"])
        if len(ix) < MIN_N:
            effects = {key: _unsupported("support") for key in EFFECT_KEYS}
        else:
            finite_names = ("ogtt_mg_dl", "fasting_glucose_mg_dl", "hba1c_percent",
                            "bmi_kg_m2", "age_years", "age_spline4",
                            "observed_fraction19", "bran_score", "raw_score", "weights")
            finite = all(np.isfinite(a[name][ix]).all() for name in finite_names)
            valid = (finite and np.all((a["ogtt_mg_dl"][ix] > 0)
                                       & (a["fasting_glucose_mg_dl"][ix] > 0)
                                       & (a["hba1c_percent"][ix] > 0)
                                       & (a["bmi_kg_m2"][ix] > 0)
                                       & (a["age_years"][ix] >= 20)
                                       & (a["age_years"][ix] <= 79)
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
                    y = a["ogtt_mg_dl"][ix]
                    context = d96._nuisance(a, ix)
                    normalized = a["weights"][ix] / float(a["weights"][ix].mean())
                    require(context.shape == (len(ix), 26)
                            and np.isfinite(context).all()
                            and np.isfinite(normalized).all()
                            and d87.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF
                            and d87.RELATIVE_TOL == d80.SCORE_RELATIVE_TOL)
                    q, rank, root, threshold = d80._basis(context, normalized)
                    fits = {
                        "H_bran_erased": d87._fit_projection(
                            a["bran_score"][ix], y, q, rank, root, threshold),
                        "H_raw_erased": d87._fit_projection(
                            a["raw_score"][ix], y, q, rank, root, threshold),
                    }
                    active = [key for key in EFFECT_KEYS if fits[key] is not None]
                    covariance = np.full((2, 2), np.nan)
                    if active:
                        influence = np.column_stack([fits[key]["influence"] for key in active])
                        meat = d80._survey_module().design_meat(
                            influence, a["design_index"][ix], design)
                        require(meat.shape == (len(active), len(active)))
                        for i, first in enumerate(active):
                            for j, second in enumerate(active):
                                covariance[EFFECT_KEYS.index(first),
                                           EFFECT_KEYS.index(second)] = meat[i, j]
                    for key in EFFECT_KEYS:
                        fit = fits[key]
                        effects[key] = (_unsupported("unestimable") if fit is None else
                                        _supported(fit["beta"],
                                                   float(covariance[EFFECT_KEYS.index(key),
                                                                    EFFECT_KEYS.index(key)]),
                                                   design.df))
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
        "cycle": "H", "release_code": 8,
        "outcome": "observed_two_hour_ogtt_glucose_mg_dl",
        "effect_units": "mg_dl_per_original_AI_reference_SD",
        "family_size": len(EFFECT_KEYS), "interval_percent": float(INTERVAL_PERCENT),
        "effects": effects, "full_h_roster_taylor": True,
        "frozen_glucose_erased_profiles": True,
        "original_observation_fraction_preserved": True,
        "posthoc_out_of_cycle_corrob": True,
        "patient_content_emitted": False,
    }
    validate_report(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(trace), aggregate)


def validate_report(result: dict) -> bool:
    require(type(result) is dict and set(result) == {
        "schema", "status", "cycle", "release_code", "outcome", "effect_units",
        "family_size", "interval_percent", "effects", "full_h_roster_taylor",
        "frozen_glucose_erased_profiles", "original_observation_fraction_preserved",
        "posthoc_out_of_cycle_corrob", "patient_content_emitted"})
    require(result["schema"] == SCHEMA and result["status"] == "completed_fixed_family"
            and result["cycle"] == "H" and type(result["release_code"]) is int
            and result["release_code"] == 8
            and result["outcome"] == "observed_two_hour_ogtt_glucose_mg_dl"
            and result["effect_units"] == "mg_dl_per_original_AI_reference_SD"
            and type(result["family_size"]) is int
            and result["family_size"] == len(EFFECT_KEYS)
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and all(result[name] is True for name in (
                "full_h_roster_taylor", "frozen_glucose_erased_profiles",
                "original_observation_fraction_preserved",
                "posthoc_out_of_cycle_corrob"))
            and result["patient_content_emitted"] is False)
    effects = result["effects"]
    require(type(effects) is dict and set(effects) == set(EFFECT_KEYS))
    for cell in effects.values():
        require(type(cell) is dict and set(cell) == set(_unsupported("source"))
                and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[name] is None for name in (
                        "beta_mg_dl_per_original_AI_reference_SD", "se_mg_dl",
                        "ci97_5_low_mg_dl", "ci97_5_high_mg_dl",
                        "p_unadjusted", "p_holm"))
                    and cell["adjustment_input_p"] == 1.0)
        else:
            beta, se, low, high, p, adjusted, input_p = (
                cell[name] for name in (
                    "beta_mg_dl_per_original_AI_reference_SD", "se_mg_dl",
                    "ci97_5_low_mg_dl", "ci97_5_high_mg_dl",
                    "p_unadjusted", "p_holm", "adjustment_input_p"))
            require(cell["reason"] is None
                    and all(type(value) is float and math.isfinite(value)
                            for value in (beta, se, low, high, p, adjusted, input_p))
                    and se > 0 and low < beta < high
                    and math.isclose(beta - low, high - beta,
                                     rel_tol=1e-12, abs_tol=1e-12)
                    and p == input_p and 0 <= p <= adjusted <= 1)
    expected = {key: dict(value) for key, value in effects.items()}
    _holm_all(expected)
    require(all(effects[key]["p_holm"] is None if expected[key]["p_holm"] is None
                else math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                                  rel_tol=1e-12, abs_tol=1e-15)
                for key in EFFECT_KEYS))
    json.dumps(result, sort_keys=True, allow_nan=False)
    return True


def same_private_analysis(left: PrivateAnalysis, right: PrivateAnalysis) -> bool:
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (d87._same(left.input_arrays, right.input_arrays)
            and d87._same(left.traces, right.traces)
            and d87._same(left.aggregate, right.aggregate))
