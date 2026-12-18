"""D107 association of the fixed profiles with the recorded lower-extremity sensory total.

The caller verifies the D107 source object and both fixed profile scores.
This module performs no file access, source projection, state inference, model
fitting, bootstrap, or endpoint selection. Its only public result is a
two-member aggregate. A private preparation is returned for the caller's
independent replay.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from numbers import Real
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_lower_extremity_source_d107 as source_api


ERROR = "bran_lower_extremity_effect_d107_invalid"
SCHEMA = "bran-lower-extremity-effect-d107-v1"
EFFECT_KEYS = ("bran", "raw")
INTERVAL_PERCENT = 97.5
FAMILY_SIZE = 2
MIN_RESIDUAL_DF = 20
MIN_DESIGN_DF = 20
RELATIVE_TOL = 1e-10
SOURCE_ARRAY_KEYS = frozenset({
    "seqn", "cycle", "values21", "observed21", "age_value", "age_kind",
    "female", "smoking", "weight", "design_index", "hba1c_percent",
    "bmi_kg_m2", "creatinine_mg_dl", "left_abi", "right_abi",
    "insensate_total", "eligible", "roster_seqn", "roster_cycle",
    "roster_weight", "roster_stratum", "roster_psu",
})
GLUCOSE_SLOT = 17
REASONS = frozenset({"source", "input_unavailable", "support", "design",
                     "unestimable", "variance"})


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _private(value):
    """Copy an array into an immutable private buffer without exposing it."""
    if isinstance(value, np.ndarray):
        copy = np.array(value, copy=True, order="C")
        return np.frombuffer(copy.tobytes(), dtype=copy.dtype).reshape(copy.shape)
    if isinstance(value, Mapping):
        return MappingProxyType({key: _private(item) for key, item in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_private(item) for item in value)
    return value


def _same(left, right) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, np.ndarray):
        return (left.dtype == right.dtype and left.shape == right.shape
                and left.tobytes() == right.tobytes())
    if isinstance(left, Mapping):
        return (tuple(left) == tuple(right)
                and all(_same(left[key], right[key]) for key in left))
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(left, float) and math.isnan(left):
        return isinstance(right, float) and math.isnan(right)
    return left == right


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    """Private replay material and the fixed-family result."""

    input_arrays: Mapping = field(repr=False)
    preparation: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD107LowerExtremityAnalysis redacted>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR) from None


def _array(value, shape, kinds):
    _require(type(value) is np.ndarray and value.shape == shape
             and value.dtype.kind in kinds)
    return value


def _source_arrays(private_source):
    """Return source arrays and one combined support Boolean."""
    if type(private_source) is source_api.PrivateD107Source:
        source_api.validate_source(private_source)
        arrays = source_api.to_private_arrays(private_source)
        return arrays, bool(private_source.combined_support)
    # A mapping is accepted only for synthetic replay fixtures. A real run
    # passes the source object above.
    _require(isinstance(private_source, Mapping)
             and "source_supported" in private_source)
    supported = private_source["source_supported"]
    _require(type(supported) is bool)
    _require(SOURCE_ARRAY_KEYS.issubset(private_source))
    return private_source, supported


def _validate_source_arrays(a: Mapping):
    _require(isinstance(a, Mapping) and SOURCE_ARRAY_KEYS.issubset(a))
    cycle = a["cycle"]
    _require(type(cycle) is np.ndarray and cycle.ndim == 1
             and cycle.dtype.kind in "iu" and len(cycle) > 0
             and np.isin(cycle, (0, 1, 2)).all())
    n = len(cycle)
    for key in ("seqn", "age_kind", "female", "smoking", "design_index"):
        _array(a[key], (n,), "iu")
    _array(a["values21"], (n, 21), "f")
    _array(a["observed21"], (n, 21), "b")
    for key in ("age_value", "weight", "hba1c_percent", "bmi_kg_m2",
                "creatinine_mg_dl", "left_abi", "right_abi", "insensate_total"):
        _array(a[key], (n,), "f")
    _array(a["eligible"], (n,), "b")
    _require(np.all(a["seqn"] > 0)
             and len(set(zip(cycle.tolist(), a["seqn"].tolist()))) == n)
    # Source validation already sets missing values to NaN. The shape check is
    # repeated here so a synthetic mapping cannot carry masked values.
    _require(np.all(np.isnan(a["values21"][~a["observed21"]])))
    _require(np.all(np.isfinite(a["weight"]))
             and np.all(a["weight"] >= 0)
             and np.array_equal(a["weight"] > 0, a["design_index"] >= 0))
    m = len(a["roster_seqn"])
    _require(m > 0)
    for key in ("roster_seqn", "roster_cycle", "roster_stratum", "roster_psu"):
        _array(a[key], (m,), "iu")
    _array(a["roster_weight"], (m,), "f")
    _require(np.all(a["roster_seqn"] > 0)
             and np.isin(a["roster_cycle"], (0, 1, 2)).all()
             and np.all(a["roster_stratum"] > 0)
             and np.all(a["roster_psu"] > 0)
             and np.all(np.isfinite(a["roster_weight"]))
             and np.all(a["roster_weight"] > 0)
             and len(set(zip(a["roster_cycle"].tolist(),
                             a["roster_seqn"].tolist()))) == m
             and np.all((a["design_index"] >= -1) & (a["design_index"] < m)))
    assigned = a["design_index"] >= 0
    _require(len(np.unique(a["design_index"][assigned])) == int(assigned.sum()))
    _require(np.array_equal(a["roster_seqn"][a["design_index"][assigned]],
                            a["seqn"][assigned])
             and np.array_equal(a["roster_cycle"][a["design_index"][assigned]],
                                cycle[assigned])
             and np.array_equal(a["roster_weight"][a["design_index"][assigned]],
                                a["weight"][assigned]))
    _require(np.all(a["observed21"][:, 10:12] == False))
    return n, m


def _weighted_median(value: np.ndarray, weight: np.ndarray) -> float:
    order = np.argsort(value, kind="stable")
    ordered_value = value[order]
    ordered_weight = weight[order]
    cutoff = 0.5 * float(ordered_weight.sum())
    index = int(np.searchsorted(np.cumsum(ordered_weight), cutoff, side="left"))
    return float(ordered_value[min(index, len(ordered_value) - 1)])


def _weighted_mean_sd(value: np.ndarray, weight: np.ndarray):
    total = float(weight.sum())
    mean = float(np.dot(weight, value) / total)
    variance = float(np.dot(weight, (value - mean) ** 2) / total)
    if not (math.isfinite(mean) and math.isfinite(variance) and variance > 0):
        return None
    return mean, math.sqrt(variance)


def _context(a: Mapping, selected: np.ndarray):
    """Build the fixed nuisance matrix without using the sensory outcome."""
    ix = np.flatnonzero(selected)
    weight = a["weight"][ix].astype(np.float64)
    normalized = weight / float(weight.mean())
    age = a["age_value"][ix].astype(np.float64)
    age_c = (age - 60.0) / 10.0
    age_sq = age_c * age_c
    glucose = a["values21"][ix, GLUCOSE_SLOT].astype(np.float64)
    glucose_observed = a["observed21"][ix, GLUCOSE_SLOT].astype(bool)
    valid_observed = glucose_observed & np.isfinite(glucose) & (glucose >= 0)
    if not np.any(valid_observed):
        return None
    median = _weighted_median(glucose[valid_observed], normalized[valid_observed])
    glucose_filled = np.where(valid_observed, glucose, median)
    raw = np.column_stack((
        np.ones(len(ix), dtype=np.float64), age_c, age_sq,
        a["female"][ix].astype(np.float64),
        a["hba1c_percent"][ix], a["bmi_kg_m2"][ix],
        np.log1p(a["creatinine_mg_dl"][ix]), a["left_abi"][ix],
        a["right_abi"][ix], a["observed21"][ix].sum(axis=1) / 21.0,
        np.log1p(glucose_filled), valid_observed.astype(np.float64),
        *(a["smoking"][ix] == level for level in (1, 2, 3)),
        *(a["cycle"][ix] == level for level in (1, 2)),
    )).astype(np.float64)
    _require(raw.shape == (len(ix), 17) and np.isfinite(raw).all())
    # The intercept is retained.  Continuous columns are weighted-centered
    # and scaled.  Constant categorical columns are also omitted, preserving
    # the same nuisance span without inventing a level.
    continuous = {1, 2, 4, 5, 6, 7, 8, 9, 10}
    columns = [raw[:, 0]]
    for column in range(1, raw.shape[1]):
        current = raw[:, column]
        if column in continuous:
            stats = _weighted_mean_sd(current, normalized)
            if stats is None:
                continue
            mean, sd = stats
            current = (current - mean) / sd
        else:
            centered = current - float(np.dot(normalized, current) / normalized.sum())
            if float(np.dot(normalized, centered * centered)) <= 0:
                continue
        columns.append(current)
    result = np.column_stack(columns).astype(np.float64)
    _require(result.shape[1] >= 1 and np.isfinite(result).all())
    return ix, result, normalized, median


def _basis(context: np.ndarray, normalized: np.ndarray):
    root = np.sqrt(normalized)
    weighted = context * root[:, None]
    u, singular, _ = np.linalg.svd(weighted, full_matrices=False)
    _require(len(singular) > 0 and np.isfinite(singular).all() and singular[0] > 0)
    threshold = np.finfo(np.float64).eps * max(weighted.shape) * singular[0]
    rank = int(np.count_nonzero(singular > threshold))
    _require(rank > 0)
    return u[:, :rank], rank, root, threshold


def _design(a: Mapping):
    """Construct the full positive-weight survey design, retaining zero contributors."""
    cycle = a["roster_cycle"].astype(np.int64)
    native_stratum = a["roster_stratum"].astype(np.int64)
    native_psu = a["roster_psu"].astype(np.int64)
    strata_pairs = list(zip(cycle.tolist(), native_stratum.tolist()))
    psu_triples = list(zip(cycle.tolist(), native_stratum.tolist(), native_psu.tolist()))
    stratum_codes = {key: i + 1 for i, key in enumerate(sorted(set(strata_pairs)))}
    psu_codes = {key: i + 1 for i, key in enumerate(sorted(set(psu_triples)))}
    stratum = np.asarray([stratum_codes[key] for key in strata_pairs], dtype=np.int64)
    psu = np.asarray([psu_codes[key] for key in psu_triples], dtype=np.int64)
    for code in np.unique(stratum):
        _require(len(np.unique(psu[stratum == code])) >= 2)
    df = sum(len(np.unique(psu[stratum == code])) - 1 for code in np.unique(stratum))
    _require(df >= MIN_DESIGN_DF)
    return stratum, psu, int(df)


def _design_meat(contribution: np.ndarray, index: np.ndarray,
                 stratum: np.ndarray, psu: np.ndarray) -> float:
    full = np.zeros(len(stratum), dtype=np.float64)
    np.add.at(full, index, contribution)
    meat = 0.0
    for code in np.unique(stratum):
        rows = stratum == code
        codes = np.unique(psu[rows])
        m = len(codes)
        _require(m >= 2)
        totals = np.asarray([full[rows & (psu == item)].sum() for item in codes])
        centered = totals - float(totals.mean())
        meat += float(m / (m - 1) * np.dot(centered, centered))
    return meat


def _unsupported(reason: str) -> dict:
    _require(reason in REASONS)
    return {
        "status": "unsupported", "reason": reason,
        "beta_insensate_sites_per_original_AI_reference_SD": None,
        "se_insensate_sites": None, "ci97_5_low_insensate_sites": None,
        "ci97_5_high_insensate_sites": None,
        "p_unadjusted": None, "p_holm": None,
    }


def _fit(score: np.ndarray, outcome: np.ndarray, context: np.ndarray,
         normalized: np.ndarray, design_index: np.ndarray,
         stratum: np.ndarray, psu: np.ndarray, design_df: int):
    q, rank, root, threshold = _basis(context, normalized)
    n = len(score)
    if n - rank - 1 < MIN_RESIDUAL_DF:
        return None, "unestimable"
    weighted_score = root * score
    score_residual = weighted_score - q @ (q.T @ weighted_score)
    score_norm = float(np.linalg.norm(score_residual))
    if (not math.isfinite(score_norm)
            or score_norm <= max(threshold, RELATIVE_TOL * float(np.linalg.norm(weighted_score)))):
        return None, "unestimable"
    weighted_outcome = root * outcome
    outcome_residual = weighted_outcome - q @ (q.T @ weighted_outcome)
    denominator = float(np.dot(score_residual, score_residual))
    beta = float(np.dot(score_residual, outcome_residual) / denominator)
    error = (outcome_residual - beta * score_residual) / root
    native_score_residual = score_residual / root
    contribution = normalized * native_score_residual * error
    meat = _design_meat(contribution, design_index, stratum, psu)
    variance = float(meat / (denominator * denominator))
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return None, "variance"
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1.0 - (1.0 - INTERVAL_PERCENT / 100.0) / 2.0,
                                   design_df))
    p = float(2.0 * student_t.sf(abs(beta / se), design_df))
    low = beta - critical * se
    high = beta + critical * se
    if not all(math.isfinite(value) for value in (se, critical, p, low, high)):
        return None, "variance"
    return {
        "beta_insensate_sites_per_original_AI_reference_SD": float(beta),
        "se_insensate_sites": float(se),
        "ci97_5_low_insensate_sites": float(low),
        "ci97_5_high_insensate_sites": float(high),
        "p_unadjusted": float(min(1.0, max(0.0, p))),
        "p_holm": None,
    }, None


def _holm(effects: dict) -> None:
    order = sorted(EFFECT_KEYS, key=lambda key: (
        effects[key]["p_unadjusted"] if effects[key]["status"] == "supported" else 1.0,
        EFFECT_KEYS.index(key)))
    running = 0.0
    for i, key in enumerate(order):
        if effects[key]["status"] != "supported":
            continue
        p = effects[key]["p_unadjusted"]
        running = max(running, min(1.0, (FAMILY_SIZE - i) * p))
        effects[key]["p_holm"] = float(running)


def _aggregate(effects: dict) -> dict:
    report = {
        "schema": SCHEMA, "status": "completed_fixed_family",
        "outcome": "bilateral_insensate_sites_total_0_to_6",
        "effect_units": "insensate_sites_per_original_AI_reference_SD",
        "interval_percent": float(INTERVAL_PERCENT), "family_size": FAMILY_SIZE,
        "effects": effects, "full_roster_taylor": True,
        "frozen_D2R_profiles": True, "cross_sectional_only": True,
        "patient_content_emitted": False,
    }
    validate_report(report)
    return report


def analyze(private_source, bran_score, raw_score,
            bran_reference_sd, raw_reference_sd) -> PrivateAnalysis:
    """Prepare and estimate the two fixed profile slopes.

    ``private_source`` is the verified D107 source object. Synthetic
    callers may provide an equivalent private mapping with a Boolean
    ``source_supported`` field.  Scores are supplied in their original score
    units and divided only by their original reference SD.
    """
    try:
        arrays, source_supported = _source_arrays(private_source)
        n, _ = _validate_source_arrays(arrays)
        _array(bran_score, (n,), "f")
        _array(raw_score, (n,), "f")
        references = {}
        for key, value in (("bran", bran_reference_sd), ("raw", raw_reference_sd)):
            _require(isinstance(value, Real) and not isinstance(value, (bool, np.bool_)))
            numeric = float(value)
            references[key] = numeric if math.isfinite(numeric) and numeric > 0 else None
        scores = {
            "bran": (np.asarray(bran_score, dtype=np.float64) /
                     references["bran"] if references["bran"] is not None else None),
            "raw": (np.asarray(raw_score, dtype=np.float64) /
                    references["raw"] if references["raw"] is not None else None),
        }
        private_inputs = {key: _private(value) for key, value in arrays.items()
                          if key in SOURCE_ARRAY_KEYS}
        private_inputs.update({"bran_score": _private(bran_score),
                               "raw_score": _private(raw_score),
                               "bran_reference_sd": references["bran"],
                               "raw_reference_sd": references["raw"],
                               "source_supported": bool(source_supported)})
        effects = {key: _unsupported("source") for key in EFFECT_KEYS}
        traces = {}
        if source_supported:
            selected = arrays["eligible"].astype(bool)
            ix = np.flatnonzero(selected)
            valid = (len(ix) > 0
                     and np.isfinite(arrays["age_value"][ix]).all()
                     and np.all((arrays["age_value"][ix] >= 40)
                                & (arrays["age_value"][ix] <= 79))
                     and np.isin(arrays["female"][ix], (0, 1)).all()
                     and np.isfinite(arrays["hba1c_percent"][ix]).all()
                     and np.all(arrays["hba1c_percent"][ix] > 0)
                     and np.isfinite(arrays["bmi_kg_m2"][ix]).all()
                     and np.all(arrays["bmi_kg_m2"][ix] > 0)
                     and np.isfinite(arrays["creatinine_mg_dl"][ix]).all()
                     and np.all(arrays["creatinine_mg_dl"][ix] > 0)
                     and np.isfinite(arrays["left_abi"][ix]).all()
                     and np.isfinite(arrays["right_abi"][ix]).all()
                     and np.all(arrays["left_abi"][ix] > 0)
                     and np.all(arrays["right_abi"][ix] > 0)
                     and np.all(~arrays["observed21"][ix, GLUCOSE_SLOT]
                                | (np.isfinite(arrays["values21"][ix, GLUCOSE_SLOT])
                                   & (arrays["values21"][ix, GLUCOSE_SLOT] >= 0)))
                     and np.isin(arrays["smoking"][ix], (0, 1, 2, 3)).all()
                     and np.isfinite(arrays["insensate_total"][ix]).all()
                     and np.all(arrays["insensate_total"][ix] ==
                                np.floor(arrays["insensate_total"][ix]))
                     and np.all((arrays["insensate_total"][ix] >= 0)
                                & (arrays["insensate_total"][ix] <= 6)))
            if not valid:
                effects = {key: _unsupported("input_unavailable") for key in EFFECT_KEYS}
            else:
                try:
                    context_result = _context(arrays, selected)
                except Exception:
                    context_result = None
                if context_result is None:
                    effects = {key: _unsupported("input_unavailable")
                               for key in EFFECT_KEYS}
                else:
                    _, context, normalized, glucose_median = context_result
                    try:
                        stratum, psu, design_df = _design(arrays)
                    except Exception:
                        effects = {key: _unsupported("design")
                                   for key in EFFECT_KEYS}
                    else:
                        outcome = arrays["insensate_total"][ix].astype(np.float64)
                        local_index = arrays["design_index"][ix].astype(np.int64)
                        for key in EFFECT_KEYS:
                            if (scores[key] is None
                                    or not np.isfinite(scores[key][ix]).all()):
                                effects[key] = _unsupported("input_unavailable")
                                continue
                            try:
                                fit, reason = _fit(
                                    scores[key][ix], outcome, context, normalized,
                                    local_index, stratum, psu, design_df)
                            except Exception:
                                fit, reason = None, "unestimable"
                            if fit is None:
                                effects[key] = _unsupported(reason)
                            else:
                                effects[key] = {"status": "supported", "reason": None, **fit}
                        traces = {
                            "selected": _private(ix),
                            "context": _private(context),
                            "normalized_weight": _private(normalized),
                            "glucose_median": float(glucose_median),
                            "design_df": int(design_df),
                        }
        _holm(effects)
        aggregate = _aggregate(effects)
        return PrivateAnalysis(
            MappingProxyType(private_inputs), MappingProxyType(traces), aggregate)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_report(report: dict) -> bool:
    try:
        _require(type(report) is dict and set(report) == {
            "schema", "status", "outcome", "effect_units", "interval_percent",
            "family_size", "effects", "full_roster_taylor", "frozen_D2R_profiles",
            "cross_sectional_only", "patient_content_emitted"})
        _require(report["schema"] == SCHEMA
                 and report["status"] == "completed_fixed_family"
                 and report["outcome"] == "bilateral_insensate_sites_total_0_to_6"
                 and report["effect_units"] == "insensate_sites_per_original_AI_reference_SD"
                 and type(report["interval_percent"]) is float
                 and report["interval_percent"] == INTERVAL_PERCENT
                 and type(report["family_size"]) is int
                 and report["family_size"] == FAMILY_SIZE
                 and report["full_roster_taylor"] is True
                 and report["frozen_D2R_profiles"] is True
                 and report["cross_sectional_only"] is True
                 and report["patient_content_emitted"] is False)
        effects = report["effects"]
        _require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
        fields = {
            "status", "reason", "beta_insensate_sites_per_original_AI_reference_SD",
            "se_insensate_sites", "ci97_5_low_insensate_sites",
            "ci97_5_high_insensate_sites", "p_unadjusted", "p_holm",
        }
        for effect in effects.values():
            _require(type(effect) is dict and set(effect) == fields
                     and effect["status"] in ("supported", "unsupported"))
            if effect["status"] == "unsupported":
                _require(effect["reason"] in REASONS
                         and all(effect[key] is None for key in (
                             "beta_insensate_sites_per_original_AI_reference_SD",
                             "se_insensate_sites", "ci97_5_low_insensate_sites",
                             "ci97_5_high_insensate_sites", "p_unadjusted", "p_holm")))
            else:
                _require(effect["reason"] is None)
                values = tuple(effect[key] for key in (
                    "beta_insensate_sites_per_original_AI_reference_SD",
                    "se_insensate_sites", "ci97_5_low_insensate_sites",
                    "ci97_5_high_insensate_sites", "p_unadjusted", "p_holm"))
                _require(all(type(value) is float and math.isfinite(value)
                             for value in values)
                         and values[1] > 0 and values[2] < values[0] < values[3]
                         and 0 <= values[4] <= values[5] <= 1)
        expected = {key: dict(value) for key, value in effects.items()}
        _holm(expected)
        for key in EFFECT_KEYS:
            if effects[key]["status"] == "supported":
                _require(math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                                      rel_tol=1e-12, abs_tol=1e-15))
        json.dumps(report, sort_keys=True, allow_nan=False)
        return True
    except Exception:
        raise ValueError(ERROR) from None


def private_equal(left: PrivateAnalysis, right: PrivateAnalysis) -> bool:
    _require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (_same(left.input_arrays, right.input_arrays)
            and _same(left.preparation, right.preparation)
            and _same(left.aggregate, right.aggregate))


__all__ = ("EFFECT_KEYS", "FAMILY_SIZE", "INTERVAL_PERCENT", "PrivateAnalysis",
           "SCHEMA", "analyze", "private_equal", "validate_report")
