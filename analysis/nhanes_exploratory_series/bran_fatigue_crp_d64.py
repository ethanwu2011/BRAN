"""Outcome-blind CRP adjustment kernels for the fixed BRAN fatigue scores (D64)."""

from __future__ import annotations

from dataclasses import dataclass, fields
import math

import numpy as np


ERROR = "bran_fatigue_crp_d64_invalid"
SCHEMA = "bran-fatigue-crp-d64-v1"
FIT_SCHEMA = "bran-fatigue-crp-d64-fit-v1"
SEED = 106064
DRAW_COUNT = 1000
MIN_VALID = 900
MIN_SUPPORT = 200
MIN_RESIDUAL_DF = 20
CRP_FLOOR = 0.02
TAILS = (0.0125, 0.9875)

REASONS = frozenset((
    "discovery_support", "crp_scale", "nuisance_basis", "role_support",
    "design_support", "effect_rank", "effect_residual_df",
    "bootstrap_validity",
))

FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "scores_or_predictions_exported": False,
    "bootstrap_draws_exported": False,
    "d50_score_refit": False,
    "target_based_selection": False,
    "crp_based_score_selection": False,
    "encoder_retrained": False,
    "causal_effect_claimed": False,
    "mediation_claimed": False,
    "clinical_utility_claimed": False,
    "independent_replication_claimed": False,
}


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _private(value, dtype=None):
    array = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


def _same_array(left, right):
    return (type(left) is np.ndarray and type(right) is np.ndarray
            and left.dtype == right.dtype and left.shape == right.shape
            and left.tobytes(order="C") == right.tobytes(order="C"))


@dataclass(frozen=True, slots=True, repr=False)
class PrivateD64Adjustment:
    schema: str
    status: str
    reason: str | None
    original_columns: np.ndarray | None
    crp_added: np.ndarray | None
    crp_log_mean: float | None
    crp_log_scale: float | None

    def __repr__(self):
        return "<PrivateD64Adjustment withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _fit_result(status, reason=None, original_columns=None, crp_added=None,
                crp_log_mean=None, crp_log_scale=None):
    result = PrivateD64Adjustment(
        FIT_SCHEMA, status, reason,
        None if original_columns is None else _private(original_columns, np.int64),
        None if crp_added is None else _private(crp_added, bool),
        crp_log_mean, crp_log_scale)
    validate_fit(result)
    return result


def _validate_fit_inputs(original_nuisance, crp, weights):
    require(type(original_nuisance) is np.ndarray
            and original_nuisance.dtype == np.dtype(np.float64)
            and original_nuisance.ndim == 2
            and original_nuisance.shape[1] >= 1)
    n = original_nuisance.shape[0]
    require(type(crp) is np.ndarray and crp.dtype == np.dtype(np.float64)
            and crp.shape == (n,)
            and type(weights) is np.ndarray
            and weights.dtype == np.dtype(np.float64)
            and weights.shape == (n,))
    require(np.isfinite(original_nuisance).all()
            and np.isfinite(crp).all() and (crp > 0).all()
            and np.isfinite(weights).all() and (weights > 0).all())
    require(n == 0 or np.array_equal(
        original_nuisance[:, 0], np.ones(n, dtype=np.float64)))
    return n


def _rank(matrix, weights):
    require(matrix.ndim == 2 and matrix.shape[0] == len(weights)
            and np.isfinite(matrix).all())
    return int(np.linalg.matrix_rank(matrix * np.sqrt(weights)[:, None]))


def _select_independent(matrix, weights):
    selected = []
    current = 0
    for column in range(matrix.shape[1]):
        candidate = matrix[:, selected + [column]]
        rank = _rank(candidate, weights)
        if rank > current:
            selected.append(column)
            current = rank
    return np.asarray(selected, dtype=np.int64)


def fit_crp_adjustment(original_nuisance_d, crp_d, weights_d):
    """Fix a CRP transform and an outcome-free nuisance basis on cycle D only."""
    try:
        n = _validate_fit_inputs(original_nuisance_d, crp_d, weights_d)
        if n < MIN_SUPPORT:
            return _fit_result("unsupported", "discovery_support")

        log_raw = np.log(np.maximum(crp_d, CRP_FLOOR))
        mean = float(np.average(log_raw, weights=weights_d))
        variance = float(np.average((log_raw - mean) ** 2,
                                    weights=weights_d))
        scale = math.sqrt(variance) if variance > 0 else 0.0
        if not math.isfinite(mean) or not math.isfinite(scale) or scale <= 0:
            return _fit_result("unsupported", "crp_scale")
        log_z = (log_raw - mean) / scale
        censored = (crp_d <= CRP_FLOOR).astype(np.float64)

        base_columns = _select_independent(original_nuisance_d, weights_d)
        if len(base_columns) == 0 or int(base_columns[0]) != 0:
            return _fit_result("unsupported", "nuisance_basis")
        base = original_nuisance_d[:, base_columns]
        crp_candidates = np.column_stack((log_z, censored))
        chosen = []
        current = _rank(base, weights_d)
        for column in range(crp_candidates.shape[1]):
            candidate = np.column_stack((base, crp_candidates[:, chosen + [column]]))
            rank = _rank(candidate, weights_d)
            if rank > current:
                chosen.append(column)
                current = rank
        # A variable log CRP term can be exactly represented by existing
        # nuisance columns. In that case its span is already retained.
        return _fit_result(
            "supported", None, base_columns,
            np.asarray([index in chosen for index in range(2)], dtype=bool),
            mean, scale)
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_fit(fit):
    require(type(fit) is PrivateD64Adjustment
            and fit.schema == FIT_SCHEMA)
    if fit.status == "unsupported":
        require(fit.reason in ("discovery_support", "crp_scale", "nuisance_basis")
                and fit.original_columns is None and fit.crp_added is None
                and fit.crp_log_mean is None and fit.crp_log_scale is None)
        return True
    require(fit.status == "supported" and fit.reason is None
            and type(fit.original_columns) is np.ndarray
            and fit.original_columns.dtype == np.dtype(np.int64)
            and fit.original_columns.ndim == 1
            and len(fit.original_columns) > 0
            and fit.original_columns[0] == 0
            and np.all(np.diff(fit.original_columns) > 0)
            and type(fit.crp_added) is np.ndarray
            and fit.crp_added.dtype == np.dtype(bool)
            and fit.crp_added.shape == (2,)
            and type(fit.crp_log_mean) is float and math.isfinite(fit.crp_log_mean)
            and type(fit.crp_log_scale) is float
            and math.isfinite(fit.crp_log_scale) and fit.crp_log_scale > 0)
    for value in (fit.original_columns, fit.crp_added):
        require(not value.flags.writeable and type(value.base) is np.ndarray
                and not value.base.flags.writeable)
    return True


def private_equal(left, right):
    if type(left) is not PrivateD64Adjustment or type(right) is not PrivateD64Adjustment:
        return False
    try:
        validate_fit(left)
        validate_fit(right)
        return all(
            (_same_array(getattr(left, item.name), getattr(right, item.name))
             if type(getattr(left, item.name)) is np.ndarray else
             getattr(left, item.name) == getattr(right, item.name))
            for item in fields(left))
    except Exception:
        return False


def align_crp(base_keys, crp_keys, crp_values):
    """Align CRP by unique keys, mapping absent or nonpositive values to NaN."""
    try:
        for keys in (base_keys, crp_keys):
            require(type(keys) is np.ndarray and keys.ndim == 1
                    and keys.dtype.kind in "iuf"
                    and np.isfinite(keys).all()
                    and len(np.unique(keys)) == len(keys))
            if keys.dtype.kind == "f":
                require(np.equal(keys, np.floor(keys)).all())
        require(type(crp_values) is np.ndarray
                and crp_values.dtype == np.dtype(np.float64)
                and crp_values.shape == crp_keys.shape
                and not np.isinf(crp_values).any())
        lookup = {key: value for key, value in zip(crp_keys.tolist(),
                                                   crp_values.tolist())}
        aligned = np.full(len(base_keys), np.nan, dtype=np.float64)
        for index, key in enumerate(base_keys.tolist()):
            value = lookup.get(key, np.nan)
            if math.isfinite(value) and value > 0:
                aligned[index] = value
        return _private(aligned, np.float64)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _cycle_base(status, reason, cycle):
    return {
        "schema": SCHEMA,
        "status": status,
        "reason": reason,
        "effect_cycle": cycle,
        "target": "DPQ040_numeric_0_to_3",
        "score_definition": "unchanged_D50_score_in_D_weighted_score_SD",
        "crp_definition": "log_max_LBXCRP_0.02_plus_lower_limit_indicator",
        "crp_scale_source": "positive_CRP_D_only_weighted_log_moments",
        "primary_family": "augmented_score_slope_E_and_F",
        "secondary_family": "paired_augmented_minus_base_slope_E_and_F",
        "family_interval": "Bonferroni_two_member_97.5_percent_interval",
        "uncertainty": (
            "1000_full_cycle_roster_PSU_within_stratum_m_minus_one_"
            "paired_draws"
        ),
        "interpretation": (
            "concurrent_measured_association_not_mediation_or_causal_"
            "explanation"
        ),
        **FLAGS,
    }


def _crp_terms(crp, fit):
    log_raw = np.log(np.maximum(crp, CRP_FLOOR))
    log_z = (log_raw - fit.crp_log_mean) / fit.crp_log_scale
    censored = (crp <= CRP_FLOOR).astype(np.float64)
    return np.column_stack((log_z, censored))


def _validate_cycle_arrays(fit, cycle, score, target, original_nuisance, crp,
                           weights, design_index, roster_weights,
                           roster_stratum, roster_psu):
    require(cycle in ("E_2007_2008", "F_2009_2010"))
    require(type(score) is np.ndarray and score.dtype == np.dtype(np.float64)
            and score.ndim == 1)
    n = len(score)
    require(n > 0 and type(target) is np.ndarray
            and target.dtype == np.dtype(np.float64) and target.shape == (n,)
            and type(original_nuisance) is np.ndarray
            and original_nuisance.dtype == np.dtype(np.float64)
            and original_nuisance.ndim == 2
            and original_nuisance.shape[0] == n
            and original_nuisance.shape[1] >= 1
            and type(crp) is np.ndarray and crp.dtype == np.dtype(np.float64)
            and crp.shape == (n,)
            and type(weights) is np.ndarray
            and weights.dtype == np.dtype(np.float64) and weights.shape == (n,)
            and type(design_index) is np.ndarray
            and design_index.shape == (n,) and design_index.dtype.kind in "iu")
    require(np.isfinite(score).all() and np.isfinite(target).all()
            and np.isin(target, (0., 1., 2., 3.)).all()
            and np.isfinite(original_nuisance).all()
            and np.array_equal(original_nuisance[:, 0], np.ones(n))
            and np.isfinite(crp).all() and (crp > 0).all()
            and np.isfinite(weights).all() and (weights > 0).all())
    require(type(roster_weights) is np.ndarray
            and roster_weights.dtype == np.dtype(np.float64)
            and roster_weights.ndim == 1 and len(roster_weights) > 0
            and type(roster_stratum) is np.ndarray
            and roster_stratum.dtype.kind in "iu"
            and roster_stratum.shape == roster_weights.shape
            and type(roster_psu) is np.ndarray
            and roster_psu.dtype.kind in "iu"
            and roster_psu.shape == roster_weights.shape
            and np.isfinite(roster_weights).all()
            and (roster_weights > 0).all())
    require((design_index >= 0).all()
            and (design_index < len(roster_weights)).all()
            and len(np.unique(design_index)) == n
            and np.array_equal(roster_weights[design_index], weights))
    if n < MIN_SUPPORT:
        return None, None, None, None, "role_support"

    base = original_nuisance[:, fit.original_columns]
    added = _crp_terms(crp, fit)[:, fit.crp_added]
    augmented = np.column_stack((base, added))
    full_crp = _crp_terms(crp, fit)
    full_original_nuisance = original_nuisance
    full_augmented = np.column_stack((full_original_nuisance, full_crp))

    pairs, inverse = np.unique(
        np.column_stack((roster_stratum, roster_psu)),
        axis=0, return_inverse=True)
    blocks = []
    for stratum in np.unique(roster_stratum):
        block = np.flatnonzero(pairs[:, 0] == stratum)
        if len(block) < 2:
            return None, None, None, None, "design_support"
        blocks.append(block)
    base_rank = int(np.linalg.matrix_rank(base * np.sqrt(weights)[:, None]))
    full_original_rank = int(np.linalg.matrix_rank(
        full_original_nuisance * np.sqrt(weights)[:, None]))
    augmented_rank = int(np.linalg.matrix_rank(
        augmented * np.sqrt(weights)[:, None]))
    full_augmented_rank = int(np.linalg.matrix_rank(
        full_augmented * np.sqrt(weights)[:, None]))
    base_plus_score = int(np.linalg.matrix_rank(
        np.column_stack((base, score)) * np.sqrt(weights)[:, None]))
    augmented_plus_score = int(np.linalg.matrix_rank(
        np.column_stack((augmented, score)) * np.sqrt(weights)[:, None]))
    if (base_rank != base.shape[1] or full_original_rank != base_rank
            or augmented_rank != augmented.shape[1]
            or full_augmented_rank != augmented_rank
            or base_plus_score != base_rank + 1
            or augmented_plus_score != augmented_rank + 1):
        return None, None, None, None, "effect_rank"
    if n - augmented_rank - 1 < MIN_RESIDUAL_DF:
        return None, None, None, None, "effect_residual_df"
    return (base, augmented, blocks, inverse[design_index], None)


def _solve_slope(matrix, score, target, weights):
    root = np.sqrt(weights)
    full = np.column_stack((matrix, score)) * root[:, None]
    nuisance = matrix * root[:, None]
    nuisance_rank = int(np.linalg.matrix_rank(nuisance))
    if nuisance_rank != matrix.shape[1]:
        return None
    if int(np.linalg.matrix_rank(full)) != nuisance_rank + 1:
        return None
    if len(target) - nuisance_rank - 1 < MIN_RESIDUAL_DF:
        return None
    coefficient = np.linalg.lstsq(full, target * root, rcond=None)[0][-1]
    return float(coefficient) if math.isfinite(float(coefficient)) else None


def analyze_cycle(fit, cycle, score, target, original_nuisance, crp, weights,
                  design_index, roster_weights, roster_stratum, roster_psu):
    """Estimate matched base and CRP-adjusted fatigue slopes in one cycle."""
    try:
        validate_fit(fit)
        if fit.status == "unsupported":
            result = _cycle_base("unsupported", fit.reason, cycle)
            validate_aggregate(result)
            return result
        base, augmented, blocks, pair_index, reason = _validate_cycle_arrays(
            fit, cycle, score, target, original_nuisance, crp, weights,
            design_index, roster_weights, roster_stratum, roster_psu)
        if reason is not None:
            result = _cycle_base("unsupported", reason, cycle)
            validate_aggregate(result)
            return result
        base_point = _solve_slope(base, score, target, weights)
        augmented_point = _solve_slope(augmented, score, target, weights)
        if base_point is None or augmented_point is None:
            result = _cycle_base("unsupported", "effect_rank", cycle)
            validate_aggregate(result)
            return result
        delta_point = augmented_point - base_point

        rng = np.random.default_rng(SEED)
        base_draws = []
        augmented_draws = []
        delta_draws = []
        for _ in range(DRAW_COUNT):
            multiplicity = np.zeros(len(np.unique(
                np.column_stack((roster_stratum, roster_psu)), axis=0)),
                dtype=np.float64)
            for block in blocks:
                m = len(block)
                selected = rng.choice(block, m - 1, replace=True)
                multiplicity += np.bincount(
                    selected, minlength=len(multiplicity)) * (m / (m - 1))
            draw_weights = weights * multiplicity[pair_index]
            base_beta = _solve_slope(base, score, target, draw_weights)
            augmented_beta = _solve_slope(
                augmented, score, target, draw_weights)
            if base_beta is None or augmented_beta is None:
                continue
            base_draws.append(base_beta)
            augmented_draws.append(augmented_beta)
            delta_draws.append(augmented_beta - base_beta)
        valid = len(base_draws)
        if valid < MIN_VALID:
            result = _cycle_base("unsupported", "bootstrap_validity", cycle)
            validate_aggregate(result)
            return result
        primary_interval = np.quantile(
            np.asarray(augmented_draws, dtype=np.float64), TAILS)
        secondary_interval = np.quantile(
            np.asarray(delta_draws, dtype=np.float64), TAILS)
        result = {
            **_cycle_base("supported", None, cycle),
            "support_floor20": _floor20(len(score)),
            "base_slope_descriptive": float(base_point),
            "primary_augmented_slope": float(augmented_point),
            "primary_bonferroni_ci97_5": [
                float(primary_interval[0]), float(primary_interval[1])],
            "secondary_paired_change": float(delta_point),
            "secondary_bonferroni_ci97_5": [
                float(secondary_interval[0]), float(secondary_interval[1])],
            "valid_bootstrap_draws_floor100": valid // 100 * 100,
        }
        validate_aggregate(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except ValueError:
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _floor20(value):
    return int(value) // 20 * 20


def validate_aggregate(report):
    require(type(report) is dict
            and report.get("schema") == SCHEMA
            and report.get("effect_cycle") in ("E_2007_2008", "F_2009_2010")
            and report.get("target") == "DPQ040_numeric_0_to_3"
            and report.get("score_definition")
            == "unchanged_D50_score_in_D_weighted_score_SD"
            and report.get("crp_definition")
            == "log_max_LBXCRP_0.02_plus_lower_limit_indicator"
            and report.get("crp_scale_source")
            == "positive_CRP_D_only_weighted_log_moments"
            and report.get("primary_family") == "augmented_score_slope_E_and_F"
            and report.get("secondary_family")
            == "paired_augmented_minus_base_slope_E_and_F"
            and report.get("family_interval")
            == "Bonferroni_two_member_97.5_percent_interval"
            and report.get("uncertainty")
            == "1000_full_cycle_roster_PSU_within_stratum_m_minus_one_paired_draws"
            and report.get("interpretation")
            == "concurrent_measured_association_not_mediation_or_causal_explanation")
    for key, value in FLAGS.items():
        require(report.get(key) is value)
    if report.get("status") == "unsupported":
        require(report.get("reason") in REASONS
                and set(report) == set(_cycle_base(
                    "unsupported", report["reason"], report["effect_cycle"])))
        return True
    require(report.get("status") == "supported" and report.get("reason") is None
            and set(report) == set(_cycle_base(
                "supported", None, report["effect_cycle"])) | {
                    "support_floor20", "base_slope_descriptive",
                    "primary_augmented_slope", "primary_bonferroni_ci97_5",
                    "secondary_paired_change", "secondary_bonferroni_ci97_5",
                    "valid_bootstrap_draws_floor100"})
    require(type(report["support_floor20"]) is int
            and report["support_floor20"] >= MIN_SUPPORT
            and report["support_floor20"] % 20 == 0)
    for key in ("base_slope_descriptive", "primary_augmented_slope",
                "secondary_paired_change"):
        require(type(report[key]) is float and math.isfinite(report[key]))
    for key in ("primary_bonferroni_ci97_5", "secondary_bonferroni_ci97_5"):
        interval = report[key]
        require(type(interval) is list and len(interval) == 2
                and all(type(value) is float and math.isfinite(value)
                        for value in interval)
                and interval[0] <= interval[1])
    draws = report["valid_bootstrap_draws_floor100"]
    require(type(draws) is int and 900 <= draws <= 1000
            and draws % 100 == 0)
    return True


__all__ = [
    "ERROR", "SCHEMA", "FIT_SCHEMA", "SEED", "DRAW_COUNT", "MIN_VALID",
    "MIN_SUPPORT", "CRP_FLOOR", "PrivateD64Adjustment", "fit_crp_adjustment",
    "validate_fit", "private_equal", "align_crp", "analyze_cycle",
    "validate_aggregate",
]
