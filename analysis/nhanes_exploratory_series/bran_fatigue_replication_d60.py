"""Replication kernels for the fixed D50 fatigue score in NHANES cycle F (D60)."""

from __future__ import annotations

import copy
import math

import numpy as np

import bran_fatigue_context_d62 as d62


ERROR = "bran_fatigue_replication_d60_invalid"
SCHEMA = "bran-nhanes-fatigue-replication-d60-v1"
SEED = 105060
DRAW_COUNT = 1000
MIN_VALID = 900
MIN_SUPPORT = 200
MIN_RESIDUAL_DF = 20

REASONS = frozenset((
    "role_support", "design_support", "effect_rank",
    "effect_residual_df", "bootstrap_validity", "bootstrap_scale",
))

FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "scores_or_predictions_exported": False,
    "bootstrap_draws_exported": False,
    "d50_score_refit": False,
    "target_based_selection": False,
    "encoder_retrained": False,
    "fatigue_diagnosis_claimed": False,
    "causal_effect_claimed": False,
    "clinical_utility_claimed": False,
    "independent_replication_claimed": False,
    "encoder_unseen_validation_claimed": False,
}


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _floor20(value):
    return int(value) // 20 * 20


def _base(status, reason):
    return {
        "schema": SCHEMA,
        "status": status,
        "reason": reason,
        "target": "DPQ040_numeric_0_to_3",
        "companion": "other_eight_DPQ_items_0_to_24",
        "effect_cycle": "F_2009_2010",
        "discovery_cycle": "D_2005_2006",
        "primary_estimand": "fixed_D50_score_conditional_WLS_slope",
        "effect_units": "fatigue_response_points_per_D_weighted_score_sd",
        "uncertainty": (
            "1000_full_F_roster_PSU_within_stratum_m_minus_one_draws_"
            "percentile_95_interval"
        ),
        "interpretation": (
            "descriptive_cross_sectional_association_not_diagnosis_"
            "mechanism_or_causal_effect"
        ),
        **FLAGS,
    }


def _validate_arrays(score, target, nuisance, weights, design_index,
                     roster_weights, roster_stratum, roster_psu):
    require(type(score) is np.ndarray and score.dtype == np.dtype(np.float64)
            and score.ndim == 1)
    n = len(score)
    require(n > 0)
    require(type(target) is np.ndarray and target.dtype == np.dtype(np.float64)
            and target.shape == (n,))
    require(type(nuisance) is np.ndarray
            and nuisance.dtype == np.dtype(np.float64)
            and nuisance.ndim == 2 and nuisance.shape[0] == n
            and nuisance.shape[1] >= 1)
    require(type(weights) is np.ndarray and weights.dtype == np.dtype(np.float64)
            and weights.shape == (n,))
    require(type(design_index) is np.ndarray
            and design_index.shape == (n,) and design_index.dtype.kind in "iu")
    require(type(roster_weights) is np.ndarray
            and roster_weights.dtype == np.dtype(np.float64)
            and roster_weights.ndim == 1 and len(roster_weights) > 0)
    for value in (roster_stratum, roster_psu):
        require(type(value) is np.ndarray and value.ndim == 1
                and value.shape == roster_weights.shape
                and value.dtype.kind in "iu")
    require(np.isfinite(score).all() and np.isfinite(target).all()
            and np.isin(target, (0., 1., 2., 3.)).all()
            and np.isfinite(nuisance).all() and np.isfinite(weights).all()
            and (weights > 0).all() and np.isfinite(roster_weights).all()
            and (roster_weights > 0).all())
    require((design_index >= 0).all()
            and (design_index < len(roster_weights)).all()
            and len(np.unique(design_index)) == n
            and np.array_equal(roster_weights[design_index], weights))

    pairs, inverse = np.unique(
        np.column_stack((roster_stratum, roster_psu)),
        axis=0, return_inverse=True)
    blocks = []
    effect_stratum = roster_stratum[design_index]
    effect_psu = roster_psu[design_index]
    for stratum in np.unique(roster_stratum):
        block = np.flatnonzero(pairs[:, 0] == stratum)
        if len(block) < 2:
            return None, None, None, "design_support"
        selected = effect_stratum == stratum
        if len(np.unique(effect_psu[selected])) < 2:
            return None, None, None, "design_support"
        blocks.append(block)
    if n < MIN_SUPPORT:
        return None, None, None, "role_support"
    return blocks, inverse[design_index], len(pairs), None


def _weighted_slope(nuisance, score, target, weights):
    require(nuisance.ndim == 2 and score.shape == target.shape == weights.shape
            == (len(nuisance),) and np.isfinite(nuisance).all()
            and np.isfinite(score).all() and np.isfinite(target).all()
            and np.isfinite(weights).all() and (weights >= 0).all())
    active = weights > 0
    if not active.any():
        return None, "effect_rank"
    root = np.sqrt(weights[active])
    nuisance_weighted = nuisance[active] * root[:, None]
    full = np.column_stack((nuisance[active], score[active])) * root[:, None]
    rank = int(np.linalg.matrix_rank(nuisance_weighted))
    if rank != nuisance.shape[1] or int(np.linalg.matrix_rank(full)) != rank + 1:
        return None, "effect_rank"
    if int(active.sum()) - rank - 1 < MIN_RESIDUAL_DF:
        return None, "effect_residual_df"
    solution = np.linalg.lstsq(full, target[active] * root, rcond=None)[0]
    beta = float(solution[-1])
    return (beta, None) if math.isfinite(beta) else (None, "effect_rank")


def _draw_multiplicity(rng, blocks, pair_count):
    multiplicity = np.zeros(pair_count, dtype=np.float64)
    for block in blocks:
        m = len(block)
        require(m >= 2)
        sampled = rng.choice(block, m - 1, replace=True)
        multiplicity += np.bincount(
            sampled, minlength=pair_count) * (m / (m - 1))
    return multiplicity


def analyze_frozen_score(score, target, nuisance, weights, design_index,
                         roster_weights, roster_stratum, roster_psu):
    """Estimate the fixed D50 score slope in cycle F without fitting the score."""
    try:
        blocks, effect_pair_index, pair_count, reason = _validate_arrays(
            score, target, nuisance, weights, design_index,
            roster_weights, roster_stratum, roster_psu)
        if reason is not None:
            result = _base("unsupported", reason)
            validate_aggregate(result)
            return result
        point, reason = _weighted_slope(nuisance, score, target, weights)
        if reason is not None:
            result = _base("unsupported", reason)
            validate_aggregate(result)
            return result
        rng = np.random.default_rng(SEED)
        slopes = []
        for _ in range(DRAW_COUNT):
            multiplicity = _draw_multiplicity(rng, blocks, pair_count)
            draw_weights = weights * multiplicity[effect_pair_index]
            estimate, _ = _weighted_slope(
                nuisance, score, target, draw_weights)
            if estimate is not None:
                slopes.append(estimate)
        if len(slopes) < MIN_VALID:
            result = _base("unsupported", "bootstrap_validity")
            validate_aggregate(result)
            return result
        interval = np.quantile(np.asarray(slopes, dtype=np.float64), (.025, .975))
        result = {
            **_base("supported", None),
            "support_floor20": _floor20(len(score)),
            "primary_effect_target_points": float(point),
            "primary_bootstrap_ci95_target_points": [
                float(interval[0]), float(interval[1])],
            "valid_bootstrap_draws_floor100": len(slopes) // 100 * 100,
        }
        validate_aggregate(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


def remap_d62_context_f(report):
    """Validate a D62-kernel result computed on F rows and relabel its cycle."""
    try:
        d62.validate_report(report)
        require(report["effect_cycle"] == "E_2007_2008"
                and report["multiplicity_family"]
                == "interaction_and_within_context_slope_in_the_E_cycle")
        result = copy.deepcopy(report)
        result["effect_cycle"] = "F_2009_2010"
        result["multiplicity_family"] = (
            "interaction_and_within_context_slope_in_the_F_cycle")
        validate_d62_context_f(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def analyze_d62_context_f(score, target, nuisance, subgroup, weights,
                          design_index, roster_weights, roster_stratum,
                          roster_psu):
    """Run the unchanged D62 context kernel on F data and validate its F label."""
    original = d62.analyze_context(
        score, target, nuisance, subgroup, weights, design_index,
        roster_weights, roster_stratum, roster_psu)
    return remap_d62_context_f(original)


def validate_aggregate(report):
    base = _base("unsupported", "role_support")
    require(type(report) is dict
            and all(report.get(key) == value
                    and type(report.get(key)) is type(value)
                    for key, value in base.items()
                    if key not in ("status", "reason")))
    if report.get("status") == "unsupported":
        require(set(report) == set(base) and report.get("reason") in REASONS)
        return True
    require(report.get("status") == "supported" and report.get("reason") is None
            and set(report) == set(base) | {
                "support_floor20", "primary_effect_target_points",
                "primary_bootstrap_ci95_target_points",
                "valid_bootstrap_draws_floor100"})
    require(type(report["support_floor20"]) is int
            and report["support_floor20"] >= MIN_SUPPORT
            and report["support_floor20"] % 20 == 0)
    require(type(report["primary_effect_target_points"]) is float
            and math.isfinite(report["primary_effect_target_points"]))
    interval = report["primary_bootstrap_ci95_target_points"]
    require(type(interval) is list and len(interval) == 2
            and all(type(value) is float and math.isfinite(value)
                    for value in interval)
            and interval[0] <= interval[1])
    draws = report["valid_bootstrap_draws_floor100"]
    require(type(draws) is int and draws >= 900 and draws <= 1000)
    return True


def validate_d62_context_f(report):
    """Check that the F wrapper changes only the two cycle-label fields."""
    try:
        require(type(report) is dict
                and report.get("effect_cycle") == "F_2009_2010"
                and report.get("multiplicity_family")
                == "interaction_and_within_context_slope_in_the_F_cycle")
        original = copy.deepcopy(report)
        original["effect_cycle"] = "E_2007_2008"
        original["multiplicity_family"] = (
            "interaction_and_within_context_slope_in_the_E_cycle")
        d62.validate_report(original)
        expected = copy.deepcopy(original)
        expected["effect_cycle"] = "F_2009_2010"
        expected["multiplicity_family"] = (
            "interaction_and_within_context_slope_in_the_F_cycle")
        require(report == expected)
        return True
    except Exception:
        raise ValueError(ERROR) from None


__all__ = [
    "ERROR", "SCHEMA", "SEED", "DRAW_COUNT", "MIN_VALID", "MIN_SUPPORT",
    "analyze_frozen_score", "analyze_d62_context_f", "remap_d62_context_f",
    "validate_aggregate", "validate_d62_context_f",
]
