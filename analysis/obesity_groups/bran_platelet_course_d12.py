"""D12 platelet course association kernel. It reads no data.

A runner supplies the patient arrays. Prepared objects hold patient-level
values and are never saved or printed.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge

import bran_multisource_clinical_design_s1 as s1
from bran_joint_lab_cache_v1 import FIELDS


ERROR = "bran_platelet_course_d12_contract_failed"
SCHEMA = "bran-platelet-course-d12-code-only-v1"
DRAW_COUNT = 1000
MIN_VALID = 900
SEED = 2026093013
PLATELET = FIELDS.index("plt")
REASONS = frozenset(("role_support", "baseline_knots", "score_scale",
                     "score_rank", "residual_df", "readout_fit",
                     "primary_fit", "bootstrap_validity"))
FLAGS = {"patient_values_exported": False, "state_exported": False,
         "bootstrap_draws_exported": False, "clinical_effect_established": False}


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def _private_copy(value):
    copied = np.array(value, copy=True)
    copied.setflags(write=False)
    return copied


@dataclass(frozen=True, slots=True, repr=False)
class Prepared:
    status: str
    reason: str | None
    original_size: int
    test_index: np.ndarray | None
    score: np.ndarray | None
    primary: np.ndarray | None
    secondary: np.ndarray | None
    values: np.ndarray | None
    observed: np.ndarray | None
    baseline: np.ndarray | None
    scale: float | None

    def __repr__(self):
        return "<PrivatePlateletD12Prepared>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _unsupported_prepared(reason, n):
    require(reason in REASONS)
    return Prepared("unsupported", reason, n, None, None, None, None,
                    None, None, None, None)


def _closed(reason):
    require(reason in REASONS)
    return {"schema": SCHEMA, "status": "unsupported", "reason": reason, **FLAGS}


def _spline(x, knots):
    k1, k2, k3 = knots
    require(np.isfinite(knots).all() and k1 < k2 < k3)
    h1 = np.maximum(x - k1, 0.0) ** 3
    h2 = np.maximum(x - k2, 0.0) ** 3
    h3 = np.maximum(x - k3, 0.0) ** 3
    nonlinear = (h1 - (k3-k1)/(k3-k2)*h2 + (k2-k1)/(k3-k2)*h3) / (k3-k1)**2
    return np.column_stack((x, nonlinear))


def _column_space(matrix):
    require(matrix.ndim == 2 and np.isfinite(matrix).all())
    norm = np.linalg.norm(matrix, axis=0)
    scaled = np.divide(matrix, norm, out=np.zeros_like(matrix), where=norm > 0)
    u, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    maximum = float(singular[0]) if len(singular) else 0.0
    tolerance = max(scaled.shape) * np.finfo(np.float64).eps * maximum
    rank = int(np.count_nonzero(singular > tolerance))
    return u[:, :rank], rank


def _rank_support(nuisance, score):
    u, rank = _column_space(nuisance)
    _, full_rank = _column_space(np.column_stack((nuisance, score)))
    if full_rank != rank + 1:
        return "score_rank"
    if len(score) - rank - 1 < 20:
        return "residual_df"
    residual = score - u @ (u.T @ score)
    if not np.isfinite(residual).all() or float(residual @ residual) <= 0:
        return "score_rank"
    return None


def _slope(nuisance, score, outcome):
    require(nuisance.ndim == 2 and score.shape == outcome.shape == (len(nuisance),)
            and np.isfinite(outcome).all() and np.isfinite(score).all())
    reason = _rank_support(nuisance, score)
    if reason is not None:
        return None
    u, rank = _column_space(nuisance)
    x = score - u @ (u.T @ score)
    y = outcome - u @ (u.T @ outcome)
    denominator = float(x @ x)
    beta = float(x @ y / denominator)
    residual = y - beta*x
    leverage = np.sum(u*u, axis=1) + x*x/denominator
    if (not np.isfinite(beta) or not np.isfinite(leverage).all()
            or np.any(leverage >= 1 - 1e-12)):
        return None
    hc3 = float(np.sum((x*residual/(1-leverage))**2) / denominator**2)
    if not np.isfinite(hc3) or hc3 <= 0:
        return None
    se = math.sqrt(hc3)
    df = len(score) - rank - 1
    p = float(2*student_t.sf(abs(beta/se), df))
    bound = float(student_t.ppf(.975, df)*se)
    return beta, (beta-bound, beta+bound), p


def prepare(values, observed, age_value, age_lower, age_upper, age_kind,
            state, roles, baseline_specimen, baseline_available,
            complete_primary, role0_target):
    """Fit the role-0 direction and check role-2 score support without outcomes."""
    require(type(values) is np.ndarray and values.dtype == np.float64
            and values.ndim == 2 and values.shape[1] == 21)
    n = len(values)
    require(n > 0 and type(observed) is np.ndarray and observed.dtype == bool
            and observed.shape == values.shape and np.isfinite(values[observed]).all())
    require(type(state) is np.ndarray and state.shape == (n, 192)
            and state.dtype.kind == "f" and np.isfinite(state).all())
    require(type(roles) is np.ndarray and roles.shape == (n,)
            and roles.dtype == np.uint8 and np.isin(roles, (0, 1, 2)).all())
    require(type(complete_primary) is np.ndarray and complete_primary.shape == (n,)
            and complete_primary.dtype == bool)
    for item in (baseline_specimen, baseline_available, role0_target):
        require(type(item) is np.ndarray and item.dtype == np.float64 and item.shape == (n,))
    require(observed[:, PLATELET].all()
            and np.all((values[:, PLATELET] > 0) & (values[:, PLATELET] < 150))
            and np.isfinite(baseline_specimen).all()
            and np.isfinite(baseline_available).all()
            and np.all((baseline_specimen >= 0) & (baseline_specimen <= baseline_available)
                       & (baseline_available <= 1440)))
    train = complete_primary & (roles == 0)
    development = complete_primary & (roles == 1)
    test = complete_primary & (roles == 2)
    require(np.isfinite(role0_target[train]).all()
            and np.isnan(role0_target[~train]).all())
    if (train.sum() < 100 or development.sum() < 40 or test.sum() < 100):
        return _unsupported_prepared("role_support", n)
    knots = np.quantile(values[roles == 0, PLATELET], (.1, .5, .9))
    if not np.all(np.diff(knots) > 0):
        return _unsupported_prepared("baseline_knots", n)
    selected = complete_primary
    local_roles = roles[selected]
    design = s1.build(values[selected], observed[selected], age_value[selected],
        age_lower[selected], age_upper[selected], age_kind[selected], state[selected],
        local_roles, np.zeros(selected.sum(), dtype=np.uint8))
    local_train = local_roles == 0
    local_development = local_roles == 1
    local_test = local_roles == 2
    times = np.column_stack((baseline_specimen[selected], baseline_available[selected]))
    time_mean = np.mean(times[local_train], axis=0)
    time_sd = np.std(times[local_train], axis=0)
    time_sd = np.where(time_sd > 0, time_sd, 1.0)
    time_scaled = (times-time_mean)/time_sd
    raw = np.column_stack((design.raw_scaled, time_scaled))
    augmented = np.column_stack((raw, design.state_scaled))
    y0 = role0_target[selected][local_train]
    try:
        raw_fit = Ridge(alpha=1.0).fit(raw[local_train], y0)
        augmented_fit = Ridge(alpha=1.0).fit(augmented[local_train], y0)
        score = np.asarray(augmented_fit.predict(augmented)-raw_fit.predict(raw), dtype=float)
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return _unsupported_prepared("readout_fit", n)
    if not np.isfinite(score).all():
        return _unsupported_prepared("readout_fit", n)
    sd = float(np.std(score[local_development]))
    precision = np.finfo(np.float64).eps * max(1.0, float(np.max(np.abs(score))))
    if not np.isfinite(sd) or sd <= precision:
        return _unsupported_prepared("score_scale", n)
    score = score[local_test] / sd
    baseline = values[selected, PLATELET][local_test]
    spline = _spline(baseline, knots)
    primary = np.column_stack((np.ones(len(score)), spline,
        design.age_features[local_test], time_scaled[local_test]))
    secondary = np.column_stack((np.ones(len(score)), spline,
        design.raw_scaled[local_test], time_scaled[local_test]))
    reason = _rank_support(primary, score)
    if reason is not None:
        return _unsupported_prepared(reason, n)
    return Prepared("supported", None, n, _private_copy(np.flatnonzero(test)),
        _private_copy(score), _private_copy(primary), _private_copy(secondary),
        _private_copy(values[test]), _private_copy(observed[test]),
        _private_copy(baseline), sd)


def _fingerprint(prepared):
    result = []
    base_design = prepared.primary[:, :3]
    for col in range(21):
        measured = prepared.observed[:, col]
        n = int(measured.sum())
        missing = len(measured)-n
        if n < 20 or 0 < missing < 20:
            result.append(None)
            continue
        score = prepared.score[measured]
        measured_value = prepared.values[measured, col]
        nuisance = base_design[measured]
        projection = None
        if _rank_support(nuisance, score) is None:
            u, _ = _column_space(nuisance)
            residual_score = score-u@(u.T@score)
            residual_value = measured_value-u@(u.T@measured_value)
            projection = float(residual_score@residual_value / (residual_score@residual_score))
        result.append({"observed_fraction": float(np.mean(measured)),
                       "measured_mean": float(np.mean(measured_value)),
                       "baseline_adjusted_field_slope": None if projection is None
                       else projection})
    return result


def _analyze(prepared, target, early_mean, late_mean, *, draws, min_valid):
    require(type(prepared) is Prepared and type(draws) is int and type(min_valid) is int
            and draws > 0 and 0 < min_valid <= draws)
    for item in (target, early_mean, late_mean):
        require(type(item) is np.ndarray and item.dtype == np.float64
                and item.shape == (prepared.original_size,))
    if prepared.status != "supported":
        return _closed(prepared.reason)
    test = prepared.test_index
    outside = np.ones(prepared.original_size, dtype=bool)
    outside[test] = False
    require(all(np.isnan(item[outside]).all() and np.isfinite(item[test]).all()
                for item in (target, early_mean, late_mean)))
    y = target[test]
    early = early_mean[test]
    late = late_mean[test]
    require(np.allclose(y, late-early, rtol=0, atol=1e-8))
    point = _slope(prepared.primary, prepared.score, y)
    if point is None:
        return _closed("primary_fit")
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(draws):
        index = rng.integers(0, len(y), len(y))
        value = _slope(prepared.primary[index], prepared.score[index], y[index])
        if value is not None:
            boot.append(value[0])
    if len(boot) < min_valid:
        return _closed("bootstrap_validity")
    ci = np.quantile(np.asarray(boot), (.025, .975))
    secondary = _slope(prepared.secondary, prepared.score, y)
    report = {"schema": SCHEMA, "status": "supported", "reason": None,
        "test_count_floor20": int(len(y)//20*20),
        "role1_score_sd_platelet_units": float(prepared.scale),
        "early_mean_platelet_units": float(np.mean(early)),
        "late_mean_platelet_units": float(np.mean(late)),
        "primary_effect_platelet_units": float(point[0]),
        "primary_ci95_platelet_units": [float(ci[0]), float(ci[1])],
        "primary_hc3_p_exploratory": float(point[2]),
        "secondary_fullraw_effect_platelet_units": None if secondary is None
            else float(secondary[0]),
        "secondary_fullraw_hc3_ci95_platelet_units": None if secondary is None
            else [float(x) for x in secondary[1]],
        "valid_bootstrap_draws_floor100": int(len(boot)//100*100),
        "fingerprint21": _fingerprint(prepared), **FLAGS}
    validate_report(report)
    return report


def analyze(prepared, target, early_mean, late_mean):
    """Use the role-2 target only after a supported prepared score has been fixed."""
    return _analyze(prepared, target, early_mean, late_mean,
                    draws=DRAW_COUNT, min_valid=MIN_VALID)


def validate_report(report):
    require(type(report) is dict and report.get("schema") == SCHEMA
            and all(report.get(key) is value for key, value in FLAGS.items()))
    if report.get("status") == "unsupported":
        require(set(report) == {"schema", "status", "reason", *FLAGS}
                and report["reason"] in REASONS)
        return
    expected = {"schema", "status", "reason", "test_count_floor20",
        "role1_score_sd_platelet_units", "early_mean_platelet_units",
        "late_mean_platelet_units", "primary_effect_platelet_units",
        "primary_ci95_platelet_units", "primary_hc3_p_exploratory",
        "secondary_fullraw_effect_platelet_units",
        "secondary_fullraw_hc3_ci95_platelet_units",
        "valid_bootstrap_draws_floor100", "fingerprint21", *FLAGS}
    require(set(report) == expected and report["status"] == "supported"
            and report["reason"] is None)
    require(type(report["test_count_floor20"]) is int
            and report["test_count_floor20"] >= 100
            and report["test_count_floor20"] % 20 == 0)
    require(type(report["valid_bootstrap_draws_floor100"]) is int
            and 900 <= report["valid_bootstrap_draws_floor100"] <= 1000
            and report["valid_bootstrap_draws_floor100"] % 100 == 0)
    scalar = ("role1_score_sd_platelet_units", "early_mean_platelet_units",
              "late_mean_platelet_units", "primary_effect_platelet_units")
    require(all(type(report[key]) is float and math.isfinite(report[key]) for key in scalar)
            and report["role1_score_sd_platelet_units"] > 0
            and type(report["primary_hc3_p_exploratory"]) is float
            and 0 <= report["primary_hc3_p_exploratory"] <= 1)
    ci = report["primary_ci95_platelet_units"]
    require(type(ci) is list and len(ci) == 2 and all(type(x) is float
            and math.isfinite(x) for x in ci) and ci[0] <= ci[1])
    secondary = report["secondary_fullraw_effect_platelet_units"]
    secondary_ci = report["secondary_fullraw_hc3_ci95_platelet_units"]
    require((secondary is None and secondary_ci is None)
            or (type(secondary) is float and math.isfinite(secondary)
                and type(secondary_ci) is list and len(secondary_ci) == 2
                and all(type(x) is float and math.isfinite(x) for x in secondary_ci)
                and secondary_ci[0] <= secondary_ci[1]))
    fingerprint = report["fingerprint21"]
    require(type(fingerprint) is list and len(fingerprint) == 21)
    for item in fingerprint:
        if item is None:
            continue
        require(type(item) is dict and set(item) ==
                {"observed_fraction", "measured_mean", "baseline_adjusted_field_slope"})
        require(type(item["observed_fraction"]) is float
                and 0 < item["observed_fraction"] <= 1
                and type(item["measured_mean"]) is float
                and math.isfinite(item["measured_mean"]))
        slope = item["baseline_adjusted_field_slope"]
        require(slope is None or type(slope) is float and math.isfinite(slope))


__all__ = ["ERROR", "SCHEMA", "Prepared", "prepare", "analyze", "validate_report"]
