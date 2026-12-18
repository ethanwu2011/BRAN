"""Fixed-readout and survey-design effect kernel for D50 fatigue.

The caller checks sources and scores the items. This module reads no files
and returns aggregate results only. Its prepared arrays stay in memory, have
an opaque repr and refuse pickling.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from sklearn.linear_model import Ridge

import bran_platelet_course_d12 as d12


ERROR = "bran_nhanes_fatigue_effect_d50_invalid"
SCHEMA = "bran-nhanes-fatigue-effect-d50-v1"
ALPHA = 100.0
SEED = 103050
DRAW_COUNT = 1000
MIN_VALID = 900
COMPANION_KNOTS = (0.0, 12.0, 24.0)
ARMS = ("context", "context_plus_state", "context_plus_raw")
REASONS = frozenset((
    "role_support", "hemoglobin_knots", "bmi_knots", "readout_fit",
    "score_scale", "effect_rank", "effect_residual_df",
    "bootstrap_validity", "raw_readout_fit",
))
FLAGS = {
    "patient_values_or_identifiers_exported": False,
    "state_coordinates_exported": False,
    "readout_coefficients_exported": False,
    "bootstrap_draws_exported": False,
    "encoder_retrained": False,
    "encoder_unseen_validation_claimed": False,
    "fatigue_diagnosis_claimed": False,
    "causal_effect_claimed": False,
    "clinical_admission": False,
}


def require(value):
    if not value:
        raise ValueError(ERROR) from None


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, slots=True, repr=False)
class PrivatePreparedQuestion:
    status: str
    reason: str | None
    original_size: int
    effect_index: np.ndarray | None
    effect_weights: np.ndarray | None
    effect_nuisance: np.ndarray | None
    effect_score: np.ndarray | None
    effect_predictions: np.ndarray | None
    support_floor20: tuple[int, int] | None
    score_scale: float | None

    def __repr__(self):
        return "<PrivateD50PreparedQuestion withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _unsupported(reason, n):
    require(reason in REASONS)
    return PrivatePreparedQuestion(
        "unsupported", reason, n, None, None, None, None, None, None, None)


def _weighted_scale(discovery, values, weights):
    """Keep only exact nonconstant discovery columns and scale with D weights."""
    require(values.ndim == 2 and np.isfinite(values).all())
    active = np.ptp(values[discovery], axis=0) != 0
    kept = values[:, active]
    mean = np.average(kept[discovery], axis=0, weights=weights[discovery])
    variance = np.average((kept[discovery] - mean) ** 2, axis=0,
                          weights=weights[discovery])
    require(np.isfinite(mean).all() and np.isfinite(variance).all()
            and (variance > 0).all())
    scaled = (kept - mean) / np.sqrt(variance)
    require(np.isfinite(scaled).all())
    return scaled


def _rank(matrix):
    require(matrix.ndim == 2 and np.isfinite(matrix).all())
    return int(np.linalg.matrix_rank(matrix))


def _discovery_nuisance(context, discovery, weights):
    """Select the first independent columns in fixed order using D only."""
    root = np.ones((len(context), 1), dtype=np.float64)
    chosen = root
    train_weight = np.sqrt(weights[discovery])
    current = _rank(chosen[discovery] * train_weight[:, None])
    for column in range(context.shape[1]):
        candidate = np.column_stack((chosen, context[:, column]))
        rank = _rank(candidate[discovery] * train_weight[:, None])
        if rank > current:
            chosen, current = candidate, rank
    return chosen


def _fit_predict(x, y, weights, discovery):
    normalized = weights[discovery] / np.mean(weights[discovery])
    model = Ridge(alpha=ALPHA, fit_intercept=True)
    model.fit(x[discovery], y[discovery], sample_weight=normalized)
    prediction = np.asarray(model.predict(x), dtype=np.float64)
    require(prediction.shape == (len(x),) and np.isfinite(prediction).all())
    return prediction


def _weighted_median(values, weights):
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1] / 2,
                                            side="left")]])


def _raw_matrix(raw_values, raw_observed, discovery, weights):
    filled = np.empty_like(raw_values)
    for column in range(raw_values.shape[1]):
        observed = discovery & raw_observed[:, column]
        median = (_weighted_median(raw_values[observed, column],
                                   weights[observed]) if observed.any() else 0.0)
        filled[:, column] = np.where(raw_observed[:, column],
                                     raw_values[:, column], median)
    require(np.isfinite(filled).all())
    return np.column_stack((filled, raw_observed.astype(np.float64)))


def prepare_question(frame, companion, hemoglobin, bmi, age_bound,
                     age_censored, sex, observed_fraction, weights, cycle,
                     domain, raw_values, raw_observed, discovery_target):
    """Fit all readouts and rank choices using cycle D targets only."""
    try:
        n = len(cycle)
        require(type(frame.state192) is np.ndarray
                and frame.state192.shape == (n, 192)
                and type(frame.available) is np.ndarray
                and frame.available.dtype == np.dtype(bool)
                and frame.available.shape == (n,)
                and type(cycle) is np.ndarray and cycle.shape == (n,)
                and cycle.dtype.kind in "iu" and np.isin(cycle, (0, 1)).all())
        for value in (companion, hemoglobin, bmi, age_bound,
                      observed_fraction, weights, discovery_target):
            require(type(value) is np.ndarray and value.dtype == np.float64
                    and value.shape == (n,))
        for value in (age_censored, domain):
            require(type(value) is np.ndarray and value.dtype == np.dtype(bool)
                    and value.shape == (n,))
        require(type(sex) is np.ndarray and sex.shape == (n,)
                and sex.dtype.kind in "iu")
        require(type(raw_values) is np.ndarray
                and raw_values.shape == (n, 43)
                and type(raw_observed) is np.ndarray
                and raw_observed.dtype == np.dtype(bool)
                and raw_observed.shape == raw_values.shape)
        require(frame.available[domain].all()
                and np.isfinite(frame.state192[domain]).all()
                and np.isfinite(raw_values[domain[:, None] & raw_observed]).all()
                and np.isfinite(companion[domain]).all()
                and np.isin(companion[domain], np.arange(25)).all()
                and np.isfinite(hemoglobin[domain]).all()
                and (hemoglobin[domain] > 0).all()
                and np.isfinite(bmi[domain]).all()
                and (bmi[domain] > 0).all()
                and np.isfinite(age_bound[domain]).all()
                and (age_bound[domain] >= 18).all()
                and np.isin(sex[domain], (1, 2)).all()
                and np.isfinite(weights[domain]).all()
                and (weights[domain] > 0).all()
                and np.isfinite(observed_fraction[domain]).all()
                and (observed_fraction[domain] >= 0).all()
                and (observed_fraction[domain] <= 1).all()
                and np.array_equal(observed_fraction[domain],
                                   raw_observed[domain].mean(axis=1)))
        discovery = domain & (cycle == 0)
        effect = domain & (cycle == 1)
        require(np.isnan(discovery_target[~discovery]).all()
                and np.isfinite(discovery_target[discovery]).all()
                and np.isin(discovery_target[discovery], (0., 1., 2., 3.)).all())
        if int(discovery.sum()) < 200 or int(effect.sum()) < 200:
            return _unsupported("role_support", n)
        hknots = np.quantile(hemoglobin[discovery], (.1, .5, .9))
        if not np.all(np.diff(hknots) > 0):
            return _unsupported("hemoglobin_knots", n)
        bknots = np.quantile(bmi[discovery], (.1, .5, .9))
        if not np.all(np.diff(bknots) > 0):
            return _unsupported("bmi_knots", n)
        selected = domain
        context = np.column_stack((
            d12._spline(companion[selected], COMPANION_KNOTS),
            d12._spline(hemoglobin[selected], hknots),
            d12._spline(bmi[selected], bknots),
            age_bound[selected], age_censored[selected].astype(float),
            (sex[selected] == 2).astype(float), observed_fraction[selected],
        ))
        selected_discovery = discovery[selected]
        selected_effect = effect[selected]
        selected_weights = weights[selected]
        scaled_context = _weighted_scale(selected_discovery, context, selected_weights)
        scaled_state = _weighted_scale(selected_discovery,
                                       frame.state192[selected], selected_weights)
        selected_target = discovery_target[selected]
        try:
            context_prediction = _fit_predict(
                scaled_context, selected_target, selected_weights, selected_discovery)
            augmented_prediction = _fit_predict(
                np.column_stack((scaled_context, scaled_state)),
                selected_target, selected_weights, selected_discovery)
            raw = _raw_matrix(raw_values[selected], raw_observed[selected],
                              selected_discovery, selected_weights)
            scaled_raw = _weighted_scale(selected_discovery, raw, selected_weights)
            raw_prediction = _fit_predict(
                np.column_stack((scaled_context, scaled_raw)),
                selected_target, selected_weights, selected_discovery)
        except (KeyboardInterrupt, SystemExit, MemoryError):
            raise
        except Exception:
            return _unsupported("readout_fit", n)
        score = augmented_prediction - context_prediction
        discovery_score = score[selected_discovery]
        discovery_weight = selected_weights[selected_discovery]
        score_center = float(np.average(discovery_score, weights=discovery_weight))
        scale = math.sqrt(float(np.average(
            (discovery_score - score_center) ** 2, weights=discovery_weight)))
        if not math.isfinite(scale) or scale <= 0:
            return _unsupported("score_scale", n)
        score /= scale
        nuisance = _discovery_nuisance(scaled_context, selected_discovery,
                                        selected_weights)
        return PrivatePreparedQuestion(
            "supported", None, n,
            _readonly(np.flatnonzero(effect)),
            _readonly(selected_weights[selected_effect]),
            _readonly(nuisance[selected_effect]),
            _readonly(score[selected_effect]),
            _readonly(np.column_stack((context_prediction[selected_effect],
                                       augmented_prediction[selected_effect],
                                       raw_prediction[selected_effect]))),
            (int(discovery.sum()) // 20 * 20, int(effect.sum()) // 20 * 20),
            float(scale),
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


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
    rank = _rank(nuisance_weighted)
    if rank != nuisance.shape[1] or _rank(full) != rank + 1:
        return None, "effect_rank"
    if int(active.sum()) - rank - 1 < 20:
        return None, "effect_residual_df"
    solution = np.linalg.lstsq(full, target[active] * root, rcond=None)[0]
    beta = float(solution[-1])
    return (beta, None) if math.isfinite(beta) else (None, "effect_rank")


def _survey_design(prepared, design_index, roster_weights,
                   roster_stratum, roster_psu):
    n = prepared.original_size
    require(type(design_index) is np.ndarray and design_index.shape == (n,)
            and design_index.dtype.kind in "iu")
    for value in (roster_stratum, roster_psu):
        require(type(value) is np.ndarray and value.ndim == 1
                and value.dtype.kind in "iu")
    require(type(roster_weights) is np.ndarray
            and roster_weights.dtype == np.float64
            and roster_weights.ndim == 1
            and roster_weights.shape == roster_stratum.shape == roster_psu.shape
            and len(roster_weights) > 0 and np.isfinite(roster_weights).all()
            and (roster_weights > 0).all())
    pairs, inverse = np.unique(
        np.column_stack((roster_stratum, roster_psu)),
        axis=0, return_inverse=True)
    blocks = []
    for stratum in np.unique(roster_stratum):
        block = np.flatnonzero(pairs[:, 0] == stratum)
        require(len(block) >= 2)
        blocks.append(block)
    effect_index = design_index[prepared.effect_index]
    require((effect_index >= 0).all()
            and (effect_index < len(roster_weights)).all()
            and len(np.unique(effect_index)) == len(effect_index)
            and np.array_equal(roster_weights[effect_index],
                               prepared.effect_weights))
    return blocks, inverse[effect_index], len(pairs)


def _base(status, reason):
    return {
        "schema": SCHEMA, "status": status, "reason": reason,
        "target": "DPQ040_numeric_0_to_3",
        "companion": "other_eight_DPQ_items_0_to_24",
        "effect_cycle": "E_2007_2008", "discovery_cycle": "D_2005_2006",
        "effect_units": "fatigue_response_points_per_D_weighted_score_sd",
        "uncertainty": "fixed_fit_complete_roster_PSU_within_stratum_m_minus_one_bootstrap",
        "secondary_kind": "paired_design_weighted_absolute_error",
        **FLAGS,
    }


def analyze_question(prepared, cycle_e_target, design_index, roster_weights,
                     roster_stratum, roster_psu):
    """Refit E conditional WLS within complete-roster PSU bootstrap draws."""
    try:
        require(type(prepared) is PrivatePreparedQuestion
                and type(cycle_e_target) is np.ndarray
                and cycle_e_target.dtype == np.float64
                and cycle_e_target.shape == (prepared.original_size,))
        if prepared.status == "unsupported":
            require(prepared.reason in REASONS
                    and np.isnan(cycle_e_target).all())
            result = _base("unsupported", prepared.reason)
            validate_aggregate(result)
            return result
        require(prepared.status == "supported")
        outside = np.ones(prepared.original_size, dtype=bool)
        outside[prepared.effect_index] = False
        target = cycle_e_target[prepared.effect_index]
        require(np.isnan(cycle_e_target[outside]).all()
                and np.isfinite(target).all()
                and np.isin(target, (0., 1., 2., 3.)).all())
        blocks, pair_index, pair_count = _survey_design(
            prepared, design_index, roster_weights, roster_stratum, roster_psu)
        point, reason = _weighted_slope(
            prepared.effect_nuisance, prepared.effect_score,
            target, prepared.effect_weights)
        if reason is not None:
            result = _base("unsupported", reason)
            validate_aggregate(result)
            return result
        loss = np.abs(prepared.effect_predictions - target[:, None])
        mae = np.average(loss, axis=0, weights=prepared.effect_weights)
        rng = np.random.default_rng(SEED)
        slopes = []
        losses = []
        for _ in range(DRAW_COUNT):
            multiplicity = np.zeros(pair_count, dtype=np.float64)
            for block in blocks:
                m = len(block)
                sampled = rng.choice(block, m - 1, replace=True)
                multiplicity += np.bincount(sampled, minlength=pair_count) * (m / (m - 1))
            replicate_weight = prepared.effect_weights * multiplicity[pair_index]
            beta, _ = _weighted_slope(
                prepared.effect_nuisance, prepared.effect_score,
                target, replicate_weight)
            if beta is None:
                continue
            slopes.append(beta)
            losses.append(np.average(loss, axis=0, weights=replicate_weight))
        if len(slopes) < MIN_VALID:
            result = _base("unsupported", "bootstrap_validity")
            validate_aggregate(result)
            return result
        interval = np.quantile(np.asarray(slopes), (.025, .975))
        errors = np.asarray(losses)
        secondary = {
            name: {
                "weighted_mae_points": float(mae[index]),
                "bootstrap_ci95_points": [float(value) for value in
                                          np.quantile(errors[:, index], (.025, .975))],
            }
            for index, name in enumerate(ARMS)
        }
        result = {
            **_base("supported", None),
            "support_floor20": list(prepared.support_floor20),
            "score_scale_target_points": float(prepared.score_scale),
            "primary_effect_target_points": float(point),
            "primary_bootstrap_ci95_target_points": [float(value) for value in interval],
            "valid_bootstrap_draws_floor100": len(slopes) // 100 * 100,
            "secondary_weighted_mae": secondary,
        }
        validate_aggregate(result)
        return result
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def validate_aggregate(report):
    base = _base("unsupported", "role_support")
    require(type(report) is dict
            and all(report.get(key) == value and type(report.get(key)) is type(value)
                    for key, value in base.items() if key not in ("status", "reason")))
    if report.get("status") == "unsupported":
        require(set(report) == set(base) and report.get("reason") in REASONS)
        return
    require(report.get("status") == "supported" and report.get("reason") is None
            and set(report) == set(base) | {
                "support_floor20", "score_scale_target_points",
                "primary_effect_target_points", "primary_bootstrap_ci95_target_points",
                "valid_bootstrap_draws_floor100", "secondary_weighted_mae"})
    counts = report["support_floor20"]
    require(type(counts) is list and len(counts) == 2
            and all(type(value) is int and value >= 200 and value % 20 == 0
                    for value in counts))
    require(type(report["valid_bootstrap_draws_floor100"]) is int
            and report["valid_bootstrap_draws_floor100"] in (900, 1000))
    for key in ("score_scale_target_points", "primary_effect_target_points"):
        require(type(report[key]) is float and math.isfinite(report[key]))
    require(report["score_scale_target_points"] > 0)
    def interval(value):
        require(type(value) is list and len(value) == 2
                and all(type(item) is float and math.isfinite(item) for item in value)
                and value[0] <= value[1])
    interval(report["primary_bootstrap_ci95_target_points"])
    secondary = report["secondary_weighted_mae"]
    require(type(secondary) is dict and set(secondary) == set(ARMS))
    for item in secondary.values():
        require(type(item) is dict and set(item) == {
            "weighted_mae_points", "bootstrap_ci95_points"}
            and type(item["weighted_mae_points"]) is float
            and math.isfinite(item["weighted_mae_points"])
            and item["weighted_mae_points"] >= 0)
        interval(item["bootstrap_ci95_points"])
        require(item["bootstrap_ci95_points"][0] >= 0)


def private_equal(left, right):
    require(type(left) is PrivatePreparedQuestion
            and type(right) is PrivatePreparedQuestion)
    if any(getattr(left, name) != getattr(right, name) for name in (
        "status", "reason", "original_size", "support_floor20", "score_scale")):
        return False
    for name in ("effect_index", "effect_weights", "effect_nuisance",
                 "effect_score", "effect_predictions"):
        first, second = getattr(left, name), getattr(right, name)
        if first is None or second is None:
            if first is not second:
                return False
        elif (type(first) is not np.ndarray or type(second) is not np.ndarray
              or first.shape != second.shape or first.dtype != second.dtype
              or not np.array_equal(first, second, equal_nan=True)):
            return False
    return True


__all__ = [
    "PrivatePreparedQuestion", "prepare_question", "analyze_question",
    "validate_aggregate", "private_equal", "SCHEMA", "ERROR",
]
