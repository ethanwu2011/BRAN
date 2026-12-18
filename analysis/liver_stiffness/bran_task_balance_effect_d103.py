"""Cycle H association of the task-balance directions learned in cycle G (D103)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
import struct
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_fatigue_grip_effect_d80 as d80
import bran_grip_lean_joint_effect_d87 as d87


ERROR = "bran_task_balance_effect_d103_invalid"
SCHEMA = "bran-task-balance-effect-d103-v1"
INPUT_KEYS = frozenset({
    "cycle", "seqn", "eligible", "dsst_correct", "delayed_recall",
    "age_years", "female", "education", "language", "race", "pir",
    "hemoglobin", "bmi", "dpq9", "observation_flags21",
    "bran_score", "raw_score", "state_available", "weights", "design_index",
    "roster_seqn", "roster_weight", "roster_cycle", "roster_stratum",
    "roster_psu", "source_supported", "g_attachment_available",
    "g_dsst_mean", "g_dsst_sd",
    "g_recall_mean", "g_recall_sd",
})
EFFECT_KEYS = ("H_bran", "H_raw")
INTERVAL_PERCENT = 97.5
MIN_N = 200
MIN_LEVEL = 20
MIN_RESIDUAL_DF = 20
REASONS = frozenset({"source", "support", "input_unavailable", "design",
                     "unestimable", "variance"})
PRIMARY = "beta_G_task_balance_per_G_score_sd"
SE = "se_G_task_balance"
LOW = "ci97_5_low_G_task_balance"
HIGH = "ci97_5_high_G_task_balance"
DESCRIPTIVE = (
    "dsst_matches_per_G_score_sd",
    "recall_words_per_G_score_sd",
    "dsst_G_standardized_per_G_score_sd",
    "recall_G_standardized_per_G_score_sd",
)


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    trace: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD103TaskBalanceEffect redacted>"

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _vector(value: object, n: int, kinds: str) -> None:
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in kinds)


def _validate_input(a: Mapping) -> None:
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS
            and type(a["source_supported"]) is bool
            and type(a["g_attachment_available"]) is bool)
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1
            and cycle.dtype.kind in "iu" and len(cycle) > 0
            and np.isin(cycle, (1, 2)).all())
    n = len(cycle)
    for name in ("seqn", "female", "education", "language", "race", "pir",
                 "design_index"):
        _vector(a[name], n, "iu")
    for name in ("eligible", "state_available"):
        _vector(a[name], n, "b")
    for name in ("dsst_correct", "delayed_recall", "age_years", "hemoglobin",
                 "bmi", "bran_score", "raw_score", "weights"):
        _vector(a[name], n, "f")
    for name, width in (("dpq9", 9), ("observation_flags21", 21)):
        value = a[name]
        require(type(value) is np.ndarray and value.shape == (n, width)
                and value.dtype.kind in "iufb")
    for name in ("g_dsst_mean", "g_dsst_sd", "g_recall_mean", "g_recall_sd"):
        value = a[name]
        require(type(value) is float)
    roster_cycle = a["roster_cycle"]
    require(type(roster_cycle) is np.ndarray and roster_cycle.ndim == 1
            and roster_cycle.dtype.kind in "iu" and len(roster_cycle) > 0
            and np.isin(roster_cycle, (1, 2)).all())
    m = len(roster_cycle)
    for name in ("roster_seqn", "roster_stratum", "roster_psu"):
        _vector(a[name], m, "iu")
    _vector(a["roster_weight"], m, "f")
    index = a["design_index"]
    assigned = index >= 0
    require(np.all((index >= -1) & (index < m))
            and np.all(a["seqn"] > 0) and np.all(a["roster_seqn"] > 0)
            and np.all(a["roster_stratum"] > 0) and np.all(a["roster_psu"] > 0)
            and np.isfinite(a["weights"]).all()
            and np.all(a["weights"] >= 0)
            and np.array_equal(assigned, a["weights"] > 0)
            and np.isfinite(a["roster_weight"]).all()
            and np.all(a["roster_weight"] > 0)
            and np.all(index[a["eligible"]] >= 0)
            and len(np.unique(index[assigned])) == int(assigned.sum())
            and len(set(zip(cycle.tolist(), a["seqn"].tolist()))) == n
            and len(set(zip(roster_cycle.tolist(), a["roster_seqn"].tolist()))) == m)
    require(np.array_equal(a["roster_seqn"][index[assigned]], a["seqn"][assigned])
            and np.array_equal(roster_cycle[index[assigned]], cycle[assigned])
            and np.array_equal(a["roster_weight"][index[assigned]],
                               a["weights"][assigned]))


def _context(a: Mapping, ix: np.ndarray) -> np.ndarray:
    age = (a["age_years"][ix] - 70.0) / 10.0
    hb = a["hemoglobin"][ix] / 10.0
    bmi = a["bmi"][ix] / 5.0
    return np.column_stack((
        np.ones(len(ix)), age, age * age, a["female"][ix],
        *(a["education"][ix] == value for value in (0, 1, 3)),
        *(a["language"][ix] == value for value in (2, 3)),
        *(a["race"][ix] == value for value in (1, 2, 4, 5)),
        *(a["pir"][ix] == value for value in (0, 1, 3)),
        hb, hb * hb, bmi, bmi * bmi,
        a["dpq9"][ix], a["observation_flags21"][ix],
    )).astype(np.float64)


def _unit_columns(context: np.ndarray, weight: np.ndarray) -> np.ndarray:
    root = np.sqrt(weight)
    norm = np.linalg.norm(context * root[:, None], axis=0)
    require(np.isfinite(norm).all())
    scale = np.where(norm > 0, norm, 1.0)
    result = context / scale
    require(np.isfinite(result).all())
    return result


def _component_identity(dsst: float, recall: float, primary: float) -> bool:
    tolerance = 1e-10 * max(1.0, abs(dsst), abs(recall), abs(primary))
    return abs((dsst - recall) - primary) <= tolerance


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            PRIMARY: None, SE: None, LOW: None, HIGH: None,
            "p_unadjusted": 1.0, "p_holm": 1.0,
            "descriptive_components": None}


def _supported(beta: float, variance: float, df: int,
               components: dict) -> dict:
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    require(math.isfinite(critical) and math.isfinite(p))
    return {"status": "supported", "reason": None,
            PRIMARY: float(beta), SE: float(se),
            LOW: float(beta - critical * se),
            HIGH: float(beta + critical * se),
            "p_unadjusted": p, "p_holm": None,
            "descriptive_components": components}


def _holm_all(effects: dict) -> None:
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for position, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - position)
                                   * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def _h_effect(a: Mapping, effects: dict) -> Mapping:
    ix = np.flatnonzero(a["eligible"] & (a["cycle"] == 2))
    if len(ix) < MIN_N or any(np.count_nonzero(a["dpq9"][ix, 3] == level) < MIN_LEVEL
                              for level in range(4)):
        for key in EFFECT_KEYS:
            effects[key] = _unsupported("support")
        return MappingProxyType({"selected": d87._private(ix)})
    numeric = tuple(a[key][ix] for key in (
        "dsst_correct", "delayed_recall", "age_years", "hemoglobin", "bmi",
        "bran_score", "raw_score", "weights"))
    dsst, recall = a["dsst_correct"][ix], a["delayed_recall"][ix]
    dpq, flags = a["dpq9"][ix], a["observation_flags21"][ix]
    if (not np.all(a["state_available"][ix])
            or not all(np.isfinite(value).all() for value in numeric)
            or not np.isfinite(dpq).all() or not np.isfinite(flags).all()
            or not np.all((dsst >= 0) & (dsst <= 133) & (dsst == np.floor(dsst)))
            or not np.all((recall >= 0) & (recall <= 10)
                              & (recall == np.floor(recall)))
            or not np.all((a["age_years"][ix] >= 60)
                              & (a["age_years"][ix] <= 79))
            or not np.all(a["hemoglobin"][ix] > 0)
            or not np.all(a["bmi"][ix] > 0)
            or not np.all(a["weights"][ix] > 0)
            or not np.isin(a["female"][ix], (0, 1)).all()
            or not np.isin(a["education"][ix], (0, 1, 2, 3)).all()
            or not np.isin(a["language"][ix], (1, 2, 3)).all()
            or not np.isin(a["race"][ix], (1, 2, 3, 4, 5)).all()
            or not np.isin(a["pir"][ix], (0, 1, 2, 3)).all()
            or not np.all((dpq >= 0) & (dpq <= 3) & (dpq == np.floor(dpq)))
            or not np.isin(flags, (0, 1)).all()):
        for key in EFFECT_KEYS:
            effects[key] = _unsupported("input_unavailable")
        return MappingProxyType({"selected": d87._private(ix)})
    try:
        design, remap = d80._qualified_design(
            2, a["roster_cycle"], a["roster_stratum"], a["roster_psu"])
    except ValueError:
        for key in EFFECT_KEYS:
            effects[key] = _unsupported("design")
        return MappingProxyType({"selected": d87._private(ix)})
    index = remap[a["design_index"][ix]]
    require(np.all(index >= 0))
    weight = a["weights"][ix].astype(np.float64)
    normalized = weight / float(weight.mean())
    context = _context(a, ix)
    require(context.shape == (len(ix), 50) and np.isfinite(context).all())
    unit_context = _unit_columns(context, normalized)
    q, rank, root, threshold = d80._basis(unit_context, normalized)
    y = ((dsst - a["g_dsst_mean"]) / a["g_dsst_sd"]
         - (recall - a["g_recall_mean"]) / a["g_recall_sd"])
    fits = {}
    for branch, key in zip(("bran", "raw"), EFFECT_KEYS, strict=True):
        score = a[branch + "_score"][ix].astype(np.float64)
        primary = d87._fit_projection(score, y, q, rank, root, threshold)
        dsst_fit = d87._fit_projection(score, dsst, q, rank, root, threshold)
        recall_fit = d87._fit_projection(score, recall, q, rank, root, threshold)
        fits[key] = MappingProxyType({"primary": primary, "dsst": dsst_fit,
                                      "recall": recall_fit})
    active = [key for key in EFFECT_KEYS if fits[key]["primary"] is not None]
    covariance = np.full((len(EFFECT_KEYS), len(EFFECT_KEYS)), np.nan)
    if active:
        influence = np.column_stack([fits[key]["primary"]["influence"] for key in active])
        active_cov = d80._survey_module().design_meat(influence, index, design)
        require(active_cov.shape == (len(active), len(active)))
        for j, first in enumerate(active):
            for k, second in enumerate(active):
                covariance[EFFECT_KEYS.index(first), EFFECT_KEYS.index(second)] = active_cov[j, k]
    for j, key in enumerate(EFFECT_KEYS):
        fitted = fits[key]
        primary, dsst_fit, recall_fit = (fitted[name] for name in
                                         ("primary", "dsst", "recall"))
        if primary is None or dsst_fit is None or recall_fit is None:
            effects[key] = _unsupported("unestimable")
            continue
        components = {
            DESCRIPTIVE[0]: float(dsst_fit["beta"]),
            DESCRIPTIVE[1]: float(recall_fit["beta"]),
            DESCRIPTIVE[2]: float(dsst_fit["beta"] / a["g_dsst_sd"]),
            DESCRIPTIVE[3]: float(recall_fit["beta"] / a["g_recall_sd"]),
        }
        require(_component_identity(components[DESCRIPTIVE[2]],
                                    components[DESCRIPTIVE[3]], primary["beta"]))
        effects[key] = _supported(primary["beta"], float(covariance[j, j]),
                                  design.df, components)
    return MappingProxyType({
        "selected": d87._private(ix), "design_index": d87._private(index),
        "context": d87._private(context),
        "unit_context": d87._private(unit_context),
        "normalized_weight": d87._private(normalized),
        "task_balance": d87._private(y), "nuisance_rank": rank,
        "design_df": design.df, "covariance": d87._private(covariance),
        "fits": MappingProxyType(fits),
    })


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Estimate the two fixed cycle H cells from scores and task scales fixed in cycle G."""
    _validate_input(a)
    inputs = MappingProxyType({key: (d87._private(value) if type(value) is np.ndarray
                                      else value) for key, value in a.items()})
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    trace = MappingProxyType({})
    if a["source_supported"]:
        selected = a["eligible"]
        g_ix = np.flatnonzero(selected & (a["cycle"] == 1))
        g_supported = (len(g_ix) >= MIN_N
                       and all(np.count_nonzero(a["dpq9"][g_ix, 3] == level)
                               >= MIN_LEVEL for level in range(4)))
        dsst, recall = a["dsst_correct"][selected], a["delayed_recall"][selected]
        targets_valid = (np.isfinite(dsst).all() and np.isfinite(recall).all()
                         and np.all((dsst >= 0) & (dsst <= 133)
                                     & (dsst == np.floor(dsst)))
                         and np.all((recall >= 0) & (recall <= 10)
                                     & (recall == np.floor(recall))))
        available = (a["g_attachment_available"] and targets_valid
                     and np.all(a["state_available"][selected])
                     and np.isfinite(a["bran_score"][selected]).all()
                     and np.isfinite(a["raw_score"][selected]).all()
                     and all(math.isfinite(a[name]) for name in (
                         "g_dsst_mean", "g_dsst_sd", "g_recall_mean", "g_recall_sd"))
                     and a["g_dsst_sd"] > 0 and a["g_recall_sd"] > 0)
        if not g_supported:
            effects = {key: _unsupported("support") for key in EFFECT_KEYS}
        elif available:
            trace = _h_effect(a, effects)
        else:
            effects = {key: _unsupported("input_unavailable") for key in EFFECT_KEYS}
    _holm_all(effects)
    aggregate = {
        "schema": SCHEMA, "status": "completed_fixed_family",
        "outcome": "G_standardized_DSST_minus_G_standardized_delayed_recall",
        "effect_units": "G_task_balance_units_per_G_score_SD",
        "family_size": 2, "interval_percent": INTERVAL_PERCENT,
        "effects": effects, "H_only_inference": True,
        "full_roster_taylor": True, "frozen_G_scores_and_task_scales": True,
        "descriptive_components_no_inference": True,
        "no_bran_raw_contrast": True, "patient_content_emitted": False,
    }
    validate_report(aggregate)
    return PrivateAnalysis(inputs, trace, aggregate)


def validate_report(result: dict) -> bool:
    require(type(result) is dict and set(result) == {
        "schema", "status", "outcome", "effect_units", "family_size",
        "interval_percent", "effects", "H_only_inference", "full_roster_taylor",
        "frozen_G_scores_and_task_scales", "descriptive_components_no_inference",
        "no_bran_raw_contrast", "patient_content_emitted"}
            and result["schema"] == SCHEMA
            and result["status"] == "completed_fixed_family"
            and result["outcome"] ==
            "G_standardized_DSST_minus_G_standardized_delayed_recall"
            and result["effect_units"] == "G_task_balance_units_per_G_score_SD"
            and type(result["family_size"]) is int and result["family_size"] == 2
            and type(result["interval_percent"]) is float
            and result["interval_percent"] == INTERVAL_PERCENT
            and result["H_only_inference"] is True
            and result["full_roster_taylor"] is True
            and result["frozen_G_scores_and_task_scales"] is True
            and result["descriptive_components_no_inference"] is True
            and result["no_bran_raw_contrast"] is True
            and result["patient_content_emitted"] is False)
    effects = result["effects"]
    require(type(effects) is dict and set(effects) == set(EFFECT_KEYS))
    for key in EFFECT_KEYS:
        cell = effects[key]
        require(type(cell) is dict and set(cell) == {
            "status", "reason", PRIMARY, SE, LOW, HIGH,
            "p_unadjusted", "p_holm", "descriptive_components"}
                and cell["status"] in ("supported", "unsupported"))
        if cell["status"] == "unsupported":
            require(cell["reason"] in REASONS
                    and all(cell[name] is None for name in
                            (PRIMARY, SE, LOW, HIGH, "descriptive_components"))
                    and type(cell["p_unadjusted"]) is float
                    and type(cell["p_holm"]) is float
                    and cell["p_unadjusted"] == cell["p_holm"] == 1.0)
        else:
            components = cell["descriptive_components"]
            require(cell["reason"] is None and type(components) is dict
                    and set(components) == set(DESCRIPTIVE)
                    and all(type(value) is float and math.isfinite(value)
                            for value in components.values()))
            beta, se, low, high, p, adjusted = (cell[name] for name in
                (PRIMARY, SE, LOW, HIGH, "p_unadjusted", "p_holm"))
            require(all(type(value) is float and math.isfinite(value)
                        for value in (beta, se, low, high, p, adjusted))
                    and se > 0 and low < beta < high and 0 <= p <= adjusted <= 1
                    and _component_identity(components[DESCRIPTIVE[2]],
                                            components[DESCRIPTIVE[3]], beta))
    expected = {key: dict(value) for key, value in effects.items()}
    _holm_all(expected)
    require(all(math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                             rel_tol=1e-12, abs_tol=1e-15) for key in EFFECT_KEYS))
    json.dumps(result, sort_keys=True, allow_nan=False)
    return True


def same_private_analysis(left: PrivateAnalysis, right: PrivateAnalysis) -> bool:
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (_same_private(left.input_arrays, right.input_arrays)
            and _same_private(left.trace, right.trace)
            and _same_private(left.aggregate, right.aggregate))


def _same_private(left: object, right: object) -> bool:
    if type(left) is float or type(right) is float:
        return (type(left) is float and type(right) is float
                and struct.pack("<d", left) == struct.pack("<d", right))
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        return (isinstance(left, Mapping) and isinstance(right, Mapping)
                and set(left) == set(right)
                and all(_same_private(left[key], right[key]) for key in left))
    return d87._same(left, right)
