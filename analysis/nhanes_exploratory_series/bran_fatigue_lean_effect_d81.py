"""D81 association of the fixed fatigue profiles with DXA appendicular lean mass.

The caller verifies the D81 source bridge and supplies the unchanged
original-D standardized fatigue scores and D50 nuisance columns. This module
reads no files, infers no state, fits no score, and selects no outcome.
"""

from __future__ import annotations

import math

import numpy as np

import bran_fatigue_grip_effect_d80 as d80_math


ERROR = "bran_fatigue_lean_effect_d81_invalid"
SCHEMA = "bran-fatigue-lean-effect-d81-v1"
EFFECT_KEYS = ("G_bran", "G_raw", "H_bran", "H_raw")
EFFECT_UNITS = "appendicular_lean_soft_tissue_kg_per_original_D_score_SD"
MIN_N = 200
MIN_LEVEL = 20
MIN_RESIDUAL_DF = 20
INTERVAL_PERCENT = 98.75
FIT_MAP = {
    "beta_kg_per_D_score_sd": "beta_alm_kg_per_D_score_sd",
    "se_kg": "se_alm_kg",
    "ci98_75_low_kg": "ci98_75_low_alm_kg",
    "ci98_75_high_kg": "ci98_75_high_alm_kg",
}
EFFECT_FIELDS = {"status", "reason", *FIT_MAP.values(), "p_unadjusted", "p_holm"}
REASONS = {"source", "input_unavailable", "support", "design", "unestimable"}


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _vector(value, n, kind: str) -> np.ndarray:
    require(type(value) is np.ndarray and value.shape == (n,) and value.dtype.kind in kind)
    return value


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {"status": "unsupported", "reason": reason,
            **{name: None for name in FIT_MAP.values()},
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _fit(score, outcome, context, weight, design_index, design):
    """Reuse D80's outcome-agnostic weighted Taylor fit on DXA kilograms."""
    require(d80_math.MIN_N == MIN_N and
            d80_math.MIN_RESIDUAL_DF == MIN_RESIDUAL_DF and
            d80_math.INTERVAL_PERCENT == INTERVAL_PERCENT and
            len(d80_math.EFFECT_KEYS) == len(EFFECT_KEYS))
    fitted = d80_math._fit(score, outcome, context, weight, design_index, design)
    if fitted is None:
        return None
    require(set(fitted) == {"status", "reason", *FIT_MAP, "p_unadjusted", "p_holm"}
            and fitted["status"] == "supported" and fitted["reason"] is None)
    return {"status": "supported", "reason": None,
            **{new: float(fitted[old]) for old, new in FIT_MAP.items()},
            "p_unadjusted": float(fitted["p_unadjusted"]), "p_holm": None}


def _holm_all(effects: dict) -> None:
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i) *
                                   effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = running


def _report(effects: dict) -> dict:
    return {"schema": SCHEMA, "status": "completed_fixed_family",
            "effect_units": EFFECT_UNITS, "interval_percent": INTERVAL_PERCENT,
            "family_size": len(EFFECT_KEYS), "effects": effects,
            "frozen_exposure_required": True, "survey_full_roster_taylor": True,
            "cross_sectional_only": True, "patient_content_emitted": False}


def analyze_family(cycle, eligible, alm_kg, dpq040, original_nuisance,
                   height_cm, age_years, female, bran_score, raw_score,
                   weights, design_index, roster_cycle, roster_stratum,
                   roster_psu, source_supported):
    """Estimate the four fixed ALM contrasts with full-roster survey variance."""
    try:
        require(type(source_supported) is bool and type(cycle) is np.ndarray and
                cycle.ndim == 1 and cycle.dtype.kind in "iu" and
                np.isin(cycle, (1, 2)).all())
        n = len(cycle)
        _vector(eligible, n, "b")
        for value in (alm_kg, dpq040, height_cm, age_years, female,
                      bran_score, raw_score, weights):
            _vector(value, n, "fiub")
        _vector(design_index, n, "iu")
        require(type(original_nuisance) is np.ndarray and
                original_nuisance.ndim == 2 and original_nuisance.shape[0] == n and
                original_nuisance.shape[1] >= 1 and
                original_nuisance.dtype == np.dtype(np.float64))
        require(type(roster_cycle) is np.ndarray and roster_cycle.ndim == 1 and
                roster_cycle.dtype.kind in "iu" and np.isin(roster_cycle, (1, 2)).all())
        m = len(roster_cycle)
        _vector(roster_stratum, m, "iu")
        _vector(roster_psu, m, "iu")
        require(np.all(roster_stratum > 0) and np.all(roster_psu > 0) and
                np.all((design_index >= -1) & (design_index < m)))
        assigned = design_index >= 0
        require(len(set(design_index[assigned].tolist())) == int(assigned.sum()) and
                np.array_equal(roster_cycle[design_index[assigned]], cycle[assigned]))

        effects = {key: _unsupported("source") for key in EFFECT_KEYS}
        if not source_supported:
            report = _report(effects)
            validate_report(report)
            return report

        for letter, code in (("G", 1), ("H", 2)):
            keys = (letter + "_bran", letter + "_raw")
            selected = eligible & (cycle == code)
            if int(selected.sum()) < MIN_N or any(
                    int(np.count_nonzero(selected & (dpq040 == level))) < MIN_LEVEL
                    for level in range(4)):
                for key in keys:
                    effects[key] = _unsupported("support")
                continue
            ix = np.flatnonzero(selected)
            numeric = (alm_kg, dpq040, height_cm, age_years, female,
                       bran_score, raw_score, weights)
            if (not all(np.isfinite(value[ix]).all() for value in numeric) or
                    not np.isfinite(original_nuisance[ix]).all() or
                    not np.all((alm_kg[ix] > 0) & (height_cm[ix] > 0) &
                               (age_years[ix] >= 40) & (age_years[ix] <= 59) &
                               (weights[ix] > 0) & (design_index[ix] >= 0)) or
                    not np.isin(dpq040[ix], (0, 1, 2, 3)).all() or
                    not np.isin(female[ix], (0, 1)).all() or
                    not np.array_equal(original_nuisance[ix, 0], np.ones(len(ix)))):
                for key in keys:
                    effects[key] = _unsupported("input_unavailable")
                continue
            try:
                design, remap = d80_math._qualified_design(
                    code, roster_cycle, roster_stratum, roster_psu)
            except Exception:
                for key in keys:
                    effects[key] = _unsupported("design")
                continue
            indices = remap[design_index[ix]]
            require(np.all(indices >= 0))
            context = d80_math._context(
                original_nuisance[ix], dpq040[ix], height_cm[ix],
                age_years[ix], female[ix])
            outcome = alm_kg[ix].astype(np.float64)
            weight = weights[ix].astype(np.float64)
            for key, score in zip(keys, (bran_score[ix], raw_score[ix]), strict=True):
                fitted = _fit(score.astype(np.float64), outcome, context,
                              weight, indices, design)
                effects[key] = fitted if fitted is not None else _unsupported("unestimable")

        _holm_all(effects)
        report = _report(effects)
        validate_report(report)
        return report
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_report(report):
    try:
        require(type(report) is dict and set(report) == {
            "schema", "status", "effect_units", "interval_percent", "family_size",
            "effects", "frozen_exposure_required", "survey_full_roster_taylor",
            "cross_sectional_only", "patient_content_emitted"})
        require(report["schema"] == SCHEMA and report["status"] == "completed_fixed_family" and
                report["effect_units"] == EFFECT_UNITS and
                type(report["interval_percent"]) is float and
                report["interval_percent"] == INTERVAL_PERCENT and
                type(report["family_size"]) is int and
                report["family_size"] == len(EFFECT_KEYS) and
                report["frozen_exposure_required"] is True and
                report["survey_full_roster_taylor"] is True and
                report["cross_sectional_only"] is True and
                report["patient_content_emitted"] is False)
        effects = report["effects"]
        require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
        for effect in effects.values():
            require(type(effect) is dict and set(effect) == EFFECT_FIELDS and
                    effect["status"] in ("supported", "unsupported"))
            if effect["status"] == "unsupported":
                require(effect["reason"] in REASONS and
                        all(effect[name] is None for name in FIT_MAP.values()) and
                        type(effect["p_unadjusted"]) is float and
                        effect["p_unadjusted"] == 1.0 and
                        type(effect["p_holm"]) is float and effect["p_holm"] == 1.0)
            else:
                require(effect["reason"] is None)
                beta, se, low, high, p, adjusted = (effect[name] for name in (
                    "beta_alm_kg_per_D_score_sd", "se_alm_kg",
                    "ci98_75_low_alm_kg", "ci98_75_high_alm_kg",
                    "p_unadjusted", "p_holm"))
                require(all(type(value) is float and math.isfinite(value) for value in
                            (beta, se, low, high, p, adjusted)) and se > 0 and
                        low < beta < high and 0 <= p <= adjusted <= 1)
        expected = {key: dict(value) for key, value in effects.items()}
        _holm_all(expected)
        require(all(math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                                 rel_tol=1e-12, abs_tol=1e-15)
                    for key in EFFECT_KEYS))
    except Exception:
        raise ValueError(ERROR) from None
