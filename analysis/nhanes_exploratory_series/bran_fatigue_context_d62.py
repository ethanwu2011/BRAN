"""D62 analysis of context interactions with the fixed D50 fatigue score.

The caller verifies and prepares the fixed D50 score and nuisance matrix.
This module reads no files and returns only aggregate dictionaries.
"""

from __future__ import annotations

import math

import numpy as np


ERROR = "bran_nhanes_fatigue_context_d62_invalid"
SCHEMA = "bran-nhanes-fatigue-context-d62-v1"
SEED = 105062
DRAW_COUNT = 1000
MIN_VALID = 900
MIN_ROLE_SUPPORT = 200
MIN_RESIDUAL_DF = 20
ARMS = ("fixed_score",)
QUANTITIES = ("interaction", "within_context_slope")

FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "scores_or_predictions_exported": False,
    "bootstrap_draws_exported": False,
    "d50_score_refit": False,
    "target_based_selection": False,
    "bmi_restriction_applied": False,
    "fatigue_diagnosis_claimed": False,
    "causal_effect_claimed": False,
    "clinical_utility_claimed": False,
    "independent_replication_claimed": False,
    "encoder_retrained": False,
    "encoder_unseen_validation_claimed": False,
}

REASONS = frozenset((
    "role_support",
    "subgroup_support",
    "design_support",
    "effect_rank",
    "effect_residual_df",
    "bootstrap_validity",
    "bootstrap_scale",
))


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _floor20(value):
    return int(value) // 20 * 20


def _floor100(value):
    return int(value) // 100 * 100


def _base(status, reason):
    return {
        "schema": SCHEMA,
        "status": status,
        "reason": reason,
        "target": "DPQ040_numeric_0_to_3",
        "context_indicator": (
            "recorded_hemoglobin_at_least_13_g_per_dL_and_"
            "other_eight_DPQ_sum_at_most_4"
        ),
        "score_definition": "fixed_D50_score_in_D_weighted_score_SD",
        "effect_cycle": "E_2007_2008",
        "primary_estimand": "score_by_context_interaction",
        "within_context_estimand": "fixed_score_slope_when_context_indicator_true",
        "effect_units": "fatigue_response_points_per_D_weighted_score_SD",
        "uncertainty": (
            "1000_shared_full_roster_PSU_within_stratum_m_minus_one_draws_"
            "with_simultaneous_two_quantity_intervals"
        ),
        "multiplicity_family": (
            "interaction_and_within_context_slope_in_the_E_cycle"
        ),
        "source_scope": "cross_sectional_NHANES_examination_cycle",
        "interpretation": (
            "descriptive_context_stratified_association_not_diagnosis_"
            "mechanism_or_causal_effect"
        ),
        **FLAGS,
    }


def _validate_arrays(score, target, nuisance, subgroup, weights, design_index,
                     roster_weights, roster_stratum, roster_psu):
    require(type(score) is np.ndarray and score.dtype == np.dtype(np.float64)
            and score.ndim == 1)
    n = len(score)
    require(n >= 1)
    require(type(target) is np.ndarray and target.dtype == np.dtype(np.float64)
            and target.shape == (n,))
    require(type(nuisance) is np.ndarray
            and nuisance.dtype == np.dtype(np.float64)
            and nuisance.ndim == 2 and nuisance.shape[0] == n
            and nuisance.shape[1] >= 1)
    require(type(subgroup) is np.ndarray
            and subgroup.dtype == np.dtype(bool)
            and subgroup.shape == (n,))
    require(type(weights) is np.ndarray
            and weights.dtype == np.dtype(np.float64)
            and weights.shape == (n,))
    require(type(design_index) is np.ndarray
            and design_index.shape == (n,)
            and design_index.dtype.kind in "iu")
    require(type(roster_weights) is np.ndarray
            and roster_weights.dtype == np.dtype(np.float64)
            and roster_weights.ndim == 1 and len(roster_weights) > 0)
    for value in (roster_stratum, roster_psu):
        require(type(value) is np.ndarray and value.ndim == 1
                and value.shape == roster_weights.shape
                and value.dtype.kind in "iu")
    require(np.isfinite(score).all() and np.isfinite(target).all()
            and np.isin(target, (0., 1., 2., 3.)).all())
    require(np.isfinite(nuisance).all() and np.isfinite(weights).all()
            and (weights > 0).all())
    require(np.isfinite(roster_weights).all() and (roster_weights > 0).all())
    require((design_index >= 0).all()
            and (design_index < len(roster_weights)).all()
            and len(np.unique(design_index)) == n)
    require(np.array_equal(roster_weights[design_index], weights))
    pairs, inverse = np.unique(
        np.column_stack((roster_stratum, roster_psu)),
        axis=0, return_inverse=True)
    blocks = []
    for stratum in np.unique(roster_stratum):
        block = np.flatnonzero(pairs[:, 0] == stratum)
        if len(block) < 2:
            return None, None, None, "design_support"
        blocks.append(block)
    effect_stratum = roster_stratum[design_index]
    effect_psu = roster_psu[design_index]
    for group in (False, True):
        if int(np.count_nonzero(subgroup == group)) < MIN_ROLE_SUPPORT:
            return None, None, None, "subgroup_support"
        for stratum in np.unique(roster_stratum):
            selected = (subgroup == group) & (effect_stratum == stratum)
            if len(np.unique(effect_psu[selected])) < 2:
                return None, None, None, "design_support"
    return blocks, inverse, len(pairs), None


def _fit_coefficients(nuisance, score, subgroup, target, weights):
    require(nuisance.ndim == 2 and score.shape == subgroup.shape == target.shape
            == weights.shape == (len(nuisance),))
    active = weights > 0
    if not active.any():
        return None, "effect_rank"
    root = np.sqrt(weights[active])
    s = subgroup[active].astype(np.float64)
    base_unweighted = np.column_stack((nuisance[active], s))
    full_unweighted = np.column_stack((base_unweighted,
                                       score[active], score[active] * s))
    base = base_unweighted * root[:, None]
    full = full_unweighted * root[:, None]
    base_rank = int(np.linalg.matrix_rank(base))
    full_rank = int(np.linalg.matrix_rank(full))
    if base_rank != base.shape[1] or full_rank != base_rank + 2:
        return None, "effect_rank"
    if int(active.sum()) - full_rank < MIN_RESIDUAL_DF:
        return None, "effect_residual_df"
    solution = np.linalg.lstsq(full, target[active] * root, rcond=None)[0]
    interaction = float(solution[-1])
    within = float(solution[-2] + solution[-1])
    if not math.isfinite(interaction) or not math.isfinite(within):
        return None, "effect_rank"
    return (interaction, within), None


def _draw_multiplicity(rng, blocks, pair_count):
    multiplicity = np.zeros(pair_count, dtype=np.float64)
    for block in blocks:
        m = len(block)
        require(m >= 2)
        sampled = rng.choice(block, m - 1, replace=True)
        multiplicity += np.bincount(
            sampled, minlength=pair_count
        ) * (m / (m - 1))
    return multiplicity


def analyze_context(score, target, nuisance, subgroup, weights, design_index,
                    roster_weights, roster_stratum, roster_psu):
    """Estimate the fixed D50 score interaction in cycle E.

    The subgroup comes from the source bridge. This kernel
    does not derive or relax its definition and does not refit the score.
    """
    try:
        blocks, inverse, pair_count, input_reason = _validate_arrays(
            score, target, nuisance, subgroup, weights, design_index,
            roster_weights, roster_stratum, roster_psu)
        if input_reason is not None:
            result = _base("unsupported", input_reason)
            validate_report(result)
            return result
        point, reason = _fit_coefficients(
            nuisance, score, subgroup, target, weights)
        if reason is not None:
            result = _base("unsupported", reason)
            validate_report(result)
            return result
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(DRAW_COUNT):
            multiplicity = _draw_multiplicity(rng, blocks, pair_count)
            draw_weights = weights * multiplicity[inverse[design_index]]
            estimate, draw_reason = _fit_coefficients(
                nuisance, score, subgroup, target, draw_weights)
            if draw_reason is None:
                draws.append(estimate)
        if len(draws) < MIN_VALID:
            result = _base("unsupported", "bootstrap_validity")
            validate_report(result)
            return result
        draw_array = np.asarray(draws, dtype=np.float64)
        points = np.asarray(point, dtype=np.float64)
        scale = np.std(draw_array, axis=0, ddof=1)
        if (not np.isfinite(scale).all()) or (scale <= 0).any():
            result = _base("unsupported", "bootstrap_scale")
            validate_report(result)
            return result
        standardized = np.max(np.abs((draw_array - points) / scale), axis=1)
        critical = float(np.quantile(standardized, .95))
        require(math.isfinite(critical) and critical >= 0)
        intervals = {
            name: [
                float(points[index] - critical * scale[index]),
                float(points[index] + critical * scale[index]),
            ]
            for index, name in enumerate(QUANTITIES)
        }
        result = {
            **_base("supported", None),
            "support_floor20": {
                "context_false": _floor20(np.count_nonzero(~subgroup)),
                "context_true": _floor20(np.count_nonzero(subgroup)),
            },
            "primary_interaction": float(point[0]),
            "within_context_slope": float(point[1]),
            "simultaneous_ci95": intervals,
            "simultaneous_critical_value": critical,
            "valid_bootstrap_draws_floor100": _floor100(len(draws)),
        }
        validate_report(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


def analyze(*args, **kwargs):
    return analyze_context(*args, **kwargs)


def analyze_question(*args, **kwargs):
    return analyze_context(*args, **kwargs)


def validate_report(report):
    base = _base("unsupported", "role_support")
    require(type(report) is dict
            and all(report.get(key) == value
                    and type(report.get(key)) is type(value)
                    for key, value in base.items()
                    if key not in ("status", "reason")))
    status = report.get("status")
    reason = report.get("reason")
    if status == "unsupported":
        require(set(report) == set(base) and reason in REASONS)
        return True
    require(status == "supported" and reason is None)
    require(set(report) == set(base) | {
        "support_floor20", "primary_interaction", "within_context_slope",
        "simultaneous_ci95", "simultaneous_critical_value",
        "valid_bootstrap_draws_floor100",
    })
    support = report["support_floor20"]
    require(type(support) is dict and set(support) == {
        "context_false", "context_true"})
    require(all(type(value) is int and value >= MIN_ROLE_SUPPORT
                and value % 20 == 0 for value in support.values()))
    for key in ("primary_interaction", "within_context_slope",
                "simultaneous_critical_value"):
        require(type(report[key]) is float and math.isfinite(report[key]))
    require(report["simultaneous_critical_value"] >= 0)
    intervals = report["simultaneous_ci95"]
    require(type(intervals) is dict and set(intervals) == set(QUANTITIES))
    for value in intervals.values():
        require(type(value) is list and len(value) == 2
                and all(type(item) is float and math.isfinite(item)
                        for item in value)
                and value[0] <= value[1])
    valid = report["valid_bootstrap_draws_floor100"]
    require(type(valid) is int and valid >= _floor100(MIN_VALID)
            and valid <= _floor100(DRAW_COUNT))
    return True


def validate_aggregate(report):
    return validate_report(report)


__all__ = [
    "ERROR", "SCHEMA", "SEED", "DRAW_COUNT", "MIN_VALID",
    "MIN_ROLE_SUPPORT", "MIN_RESIDUAL_DF", "QUANTITIES", "FLAGS",
    "analyze_context", "analyze", "analyze_question", "validate_report",
    "validate_aggregate",
]
