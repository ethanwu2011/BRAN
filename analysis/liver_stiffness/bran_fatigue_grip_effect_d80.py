"""Four-member association of the fatigue profile with measured grip in NHANES G and H (D80).

The caller checks the D79 source bridge and the fixed D50 exposures. This
module does not read files, infer states, fit scores or choose a cohort.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t as student_t


ERROR = "bran_fatigue_grip_effect_d80_invalid"
SCHEMA = "bran-fatigue-grip-effect-d80-v1"
EFFECT_KEYS = ("G_bran", "G_raw", "H_bran", "H_raw")
MIN_N = 200
MIN_LEVEL = 20
MIN_RESIDUAL_DF = 20
INTERVAL_PERCENT = 98.75
SCORE_RELATIVE_TOL = 1e-10


def _survey_module():
    """Load the existing D2R survey design code by exact path."""
    name = "bran_d80_bound_d2r_survey"
    if name in sys.modules:
        return sys.modules[name]
    path = (Path(__file__).resolve().parent / "BRAN_OVERNIGHT_2026-10-01" /
            "discovery_retina_taught_axis" / "d2r_survey.py")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(ERROR) from None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise ValueError(ERROR) from None
    return module


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _vector(value, n, dtype_kind: str) -> np.ndarray:
    require(type(value) is np.ndarray and value.shape == (n,)
            and value.dtype.kind in dtype_kind)
    return value


def _unsupported(reason: str) -> dict:
    require(reason in {"source", "input_unavailable", "support", "design", "unestimable"})
    return {"status": "unsupported", "reason": reason,
            "beta_kg_per_D_score_sd": None, "se_kg": None,
            "ci98_75_low_kg": None, "ci98_75_high_kg": None,
            "p_unadjusted": 1.0, "p_holm": 1.0}


def _qualified_design(cycle_code: int, roster_cycle, roster_stratum, roster_psu):
    survey = _survey_module()
    rows = roster_cycle == cycle_code
    require(bool(rows.any()))
    # Both code components enter the identity even if the source stratum
    # numbers happen to be repeated in G and H.
    strata_pairs = [(int(cycle_code), int(s)) for s in roster_stratum[rows]]
    psu_triples = [(int(cycle_code), int(s), int(p)) for s, p in
                   zip(roster_stratum[rows], roster_psu[rows], strict=True)]
    strata_codes = {pair: i + 1 for i, pair in enumerate(sorted(set(strata_pairs)))}
    psu_codes = {triple: i + 1 for i, triple in enumerate(sorted(set(psu_triples)))}
    design = survey.make_design(
        np.asarray([strata_codes[pair] for pair in strata_pairs], np.int64),
        np.asarray([psu_codes[triple] for triple in psu_triples], np.int64))
    remap = np.full(len(roster_cycle), -1, np.int64)
    remap[rows] = np.arange(int(rows.sum()))
    return design, remap


def _context(nuisance, fatigue, height, age, female):
    age_center = (age - 60.0) / 10.0
    return np.column_stack((
        nuisance,
        *(np.asarray(fatigue == level, np.float64) for level in (1, 2, 3)),
        (height - 170.0) / 10.0,
        age_center * age_center,
        female * age_center,
    ))


def _basis(context, weight):
    """Outcome-free orthonormal basis for the entire estimable context span."""
    root = np.sqrt(weight)
    weighted = context * root[:, None]
    u, singular, _ = np.linalg.svd(weighted, full_matrices=False)
    require(len(singular) > 0 and np.isfinite(singular).all() and singular[0] > 0)
    threshold = np.finfo(np.float64).eps * max(weighted.shape) * singular[0]
    rank = int(np.count_nonzero(singular > threshold))
    require(rank > 0)
    q = u[:, :rank]
    require(np.isfinite(q).all())
    return q, rank, root, threshold


def _fit(score, grip, context, weight, design_index, design):
    survey = _survey_module()
    n = len(score)
    require(n >= MIN_N and context.shape[0] == n and
            score.shape == grip.shape == weight.shape == design_index.shape == (n,))
    # A constant multiplier on all weights changes neither coefficient nor
    # Taylor variance, and makes the SVD less sensitive to MEC weight scale.
    normalized = weight / float(weight.mean())
    q, rank, root, threshold = _basis(context, normalized)
    residual_df = n - rank - 1
    if residual_df < MIN_RESIDUAL_DF:
        return None
    weighted_score = root * score
    score_residual = weighted_score - q @ (q.T @ weighted_score)
    score_norm = float(np.linalg.norm(score_residual))
    if not math.isfinite(score_norm) or score_norm <= max(
            threshold, SCORE_RELATIVE_TOL * float(np.linalg.norm(weighted_score))):
        return None
    weighted_grip = root * grip
    grip_residual = weighted_grip - q @ (q.T @ weighted_grip)
    denominator = float(score_residual @ score_residual)
    beta = float((score_residual @ grip_residual) / denominator)
    model_residual = (grip_residual - beta * score_residual) / root
    score_native_residual = score_residual / root
    contributions = normalized * score_native_residual * model_residual
    meat = survey.design_meat(contributions, design_index, design)
    variance = float(meat[0, 0] / (denominator * denominator))
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return None
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), design.df))
    tstat = beta / se
    p = float(2 * student_t.sf(abs(tstat), design.df))
    if not all(map(math.isfinite, (se, critical, p))):
        return None
    return {"status": "supported", "reason": None,
            "beta_kg_per_D_score_sd": beta, "se_kg": se,
            "ci98_75_low_kg": beta - critical * se,
            "ci98_75_high_kg": beta + critical * se,
            "p_unadjusted": p, "p_holm": None}


def _holm_all(effects):
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i) *
                                   effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = running


def analyze_family(cycle, eligible, grip_kg, dpq040, original_nuisance,
                   height_cm, age_years, female, bran_score, raw_score,
                   weights, design_index, roster_cycle, roster_stratum,
                   roster_psu, source_supported):
    """Estimate the fixed four-member family with full-roster Taylor variance."""
    try:
        require(type(source_supported) is bool)
        require(type(cycle) is np.ndarray and cycle.ndim == 1 and
                cycle.dtype.kind in "iu")
        n = len(cycle)
        require(np.isin(cycle, (1, 2)).all())
        _vector(eligible, n, "b")
        for value in (grip_kg, dpq040, height_cm, age_years, female,
                      bran_score, raw_score, weights):
            _vector(value, n, "fiub")
        _vector(design_index, n, "iu")
        require(type(original_nuisance) is np.ndarray and
                original_nuisance.shape[0] == n and original_nuisance.ndim == 2 and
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
        require(np.array_equal(roster_cycle[design_index[assigned]], cycle[assigned]))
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
            numeric = (grip_kg, dpq040, height_cm, age_years, female,
                       bran_score, raw_score, weights)
            if (not all(np.isfinite(value[ix]).all() for value in numeric) or
                    not np.isfinite(original_nuisance[ix]).all() or
                    not np.all((grip_kg[ix] > 0) & (height_cm[ix] > 0) &
                               (age_years[ix] >= 40) & (age_years[ix] <= 79) &
                               (weights[ix] > 0) & (design_index[ix] >= 0)) or
                    not np.isin(dpq040[ix], (0, 1, 2, 3)).all() or
                    not np.isin(female[ix], (0, 1)).all() or
                    not np.array_equal(original_nuisance[ix, 0], np.ones(len(ix)))):
                for key in keys:
                    effects[key] = _unsupported("input_unavailable")
                continue
            try:
                design, remap = _qualified_design(
                    code, roster_cycle, roster_stratum, roster_psu)
            except Exception:
                for key in keys:
                    effects[key] = _unsupported("design")
                continue
            indices = remap[design_index[ix]]
            require(np.all(indices >= 0))
            nuisance = _context(
                original_nuisance[ix], dpq040[ix], height_cm[ix],
                age_years[ix], female[ix])
            weight = weights[ix].astype(np.float64)
            outcome = grip_kg[ix].astype(np.float64)
            for key, score in zip(keys, (bran_score[ix], raw_score[ix]), strict=True):
                fit = _fit(score.astype(np.float64), outcome, nuisance,
                           weight, indices, design)
                effects[key] = fit if fit is not None else _unsupported("unestimable")
        _holm_all(effects)
        report = _report(effects)
        validate_report(report)
        return report
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _report(effects):
    return {"schema": SCHEMA, "status": "completed_fixed_family",
            "effect_units": "grip_kg_per_original_D_score_SD",
            "interval_percent": INTERVAL_PERCENT,
            "family_size": len(EFFECT_KEYS),
            "effects": effects,
            "frozen_exposure_required": True,
            "survey_full_roster_taylor": True,
            "cross_sectional_only": True,
            "patient_content_emitted": False}


def validate_report(report):
    try:
        require(type(report) is dict and set(report) == {
            "schema", "status", "effect_units", "interval_percent", "family_size",
            "effects", "frozen_exposure_required", "survey_full_roster_taylor",
            "cross_sectional_only", "patient_content_emitted"})
        require(report["schema"] == SCHEMA and report["status"] == "completed_fixed_family"
                and report["effect_units"] == "grip_kg_per_original_D_score_SD"
                and report["interval_percent"] == INTERVAL_PERCENT
                and report["family_size"] == 4 and
                report["frozen_exposure_required"] is True and
                report["survey_full_roster_taylor"] is True and
                report["cross_sectional_only"] is True and
                report["patient_content_emitted"] is False)
        effects = report["effects"]
        require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
        fields = {"status", "reason", "beta_kg_per_D_score_sd", "se_kg",
                  "ci98_75_low_kg", "ci98_75_high_kg", "p_unadjusted", "p_holm"}
        for effect in effects.values():
            require(type(effect) is dict and set(effect) == fields)
            require(effect["status"] in ("supported", "unsupported"))
            if effect["status"] == "unsupported":
                require(effect["reason"] in {"source", "input_unavailable", "support",
                                              "design", "unestimable"})
                require(all(effect[key] is None for key in (
                    "beta_kg_per_D_score_sd", "se_kg", "ci98_75_low_kg",
                    "ci98_75_high_kg")) and effect["p_unadjusted"] == 1.0
                        and effect["p_holm"] == 1.0)
            else:
                require(effect["reason"] is None)
                beta, se, low, high, p, adj = (effect[key] for key in (
                    "beta_kg_per_D_score_sd", "se_kg", "ci98_75_low_kg",
                    "ci98_75_high_kg", "p_unadjusted", "p_holm"))
                require(all(type(value) is float and math.isfinite(value) for value in
                            (beta, se, low, high, p, adj)) and se > 0 and
                        low < beta < high and 0 <= p <= adj <= 1)
        expected = {key: dict(value) for key, value in effects.items()}
        _holm_all(expected)
        require(all(math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                                 rel_tol=1e-12, abs_tol=1e-15)
                    for key in EFFECT_KEYS))
    except Exception:
        raise ValueError(ERROR) from None
