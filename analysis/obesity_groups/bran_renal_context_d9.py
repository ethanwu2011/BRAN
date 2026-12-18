"""Numerical kernel for the exploratory BRAN D9 renal context analysis.

The caller verifies the source bindings and keeps all arrays local. Baseline
construction is separate from access to the later creatinine outcome.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from bran_mimic_linked_snapshot_contract_v1 import FIELDS


ERROR = "bran_renal_context_d9_contract_failed"
SCHEMA = "bran-renal-context-d9-v1"
MIN_BASELINE_FIT = 80
MIN_ENDPOINT_ALL = 400
MIN_ENDPOINT_FIT = 80
MIN_ENDPOINT_TEST = 40
MIN_VALID_BOOTSTRAPS = 900
SCORE_STEP = 0.25
MIN_RESIDUAL_RATIO = 0.10
MIN_RESIDUAL_SPAN = 0.25
FIELD = {name: FIELDS.index(name) for name in (
    "creatinine", "potassium", "glucose", "sodium", "bun", "carbon_dioxide_total"
)}
BASELINE_KEYS = frozenset({"state", "values", "observed", "age_value",
                           "age_lower", "age_upper", "age_kind", "roles"})


def _require(ok: bool) -> None:
    if not ok:
        raise ValueError(ERROR) from None


def _floor20(n: int) -> int | None:
    return int(n // 20 * 20) if n >= 20 else None


def _checked(baseline: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    _require(type(baseline) is dict and set(baseline) == BASELINE_KEYS)
    a = {key: np.asarray(value) for key, value in baseline.items()}
    n = a["roles"].size
    _require(n > 0 and a["roles"].shape == (n,) and a["roles"].dtype.kind in "iu"
             and np.isin(a["roles"], (0, 1, 2)).all())
    _require(a["state"].shape == (n, 192) and a["state"].dtype.kind == "f"
             and np.isfinite(a["state"]).all())
    _require(a["values"].shape == (n, 21) and a["values"].dtype.kind == "f"
             and a["observed"].shape == (n, 21) and a["observed"].dtype == bool
             and np.isfinite(a["values"][a["observed"]]).all())
    for key in ("age_value", "age_lower", "age_upper", "age_kind"):
        _require(a[key].shape == (n,))
    _require(a["age_kind"].dtype.kind in "iu" and np.isin(a["age_kind"], (0, 1, 2, 3)).all())
    return {key: np.array(value, copy=True) for key, value in a.items()}


def _rcs(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Intercept-free restricted cubic spline with three fixed knots."""
    k1, k2, k3 = knots
    _require(np.isfinite(knots).all() and k1 < k2 < k3)
    h = (np.maximum(x-k1, 0.0)**3
         - np.maximum(x-k2, 0.0)**3 * (k3-k1)/(k3-k2)
         + np.maximum(x-k3, 0.0)**3 * (k2-k1)/(k3-k2))
    return np.column_stack((x, h / ((k3-k1)**2)))


def _age_matrix(a: dict[str, np.ndarray], medians: np.ndarray) -> np.ndarray:
    components = np.column_stack((a["age_value"], a["age_lower"], a["age_upper"]))
    present = np.isfinite(components)
    filled = np.where(present, components, medians[None, :])
    _require(np.isfinite(filled).all() and np.all(filled >= 0))
    return np.column_stack(((filled-medians[None, :])/10.0, (~present).astype(float),
                            (a["age_kind"] == 1).astype(float),
                            (a["age_kind"] == 2).astype(float),
                            (a["age_kind"] == 3).astype(float)))


@dataclass(slots=True, repr=False)
class BaselineModel:
    cr_knots: np.ndarray
    cr_range: np.ndarray
    k_knots: np.ndarray
    potassium_reference: np.ndarray
    state_mean: np.ndarray
    state_scale: np.ndarray
    score_ridge: Ridge
    glucose_median: float
    sodium_median: float
    age_medians: np.ndarray
    count_mean: float
    count_scale: float
    k_center: float
    logcr_center: float
    score_projection: np.ndarray
    raw_medians: np.ndarray
    support: dict[str, Any]

    def __repr__(self) -> str:
        return "<PrivateRenalD9BaselineModel>"


@dataclass(slots=True, repr=False)
class UnsupportedBaseline:
    support: dict[str, str]

    def __repr__(self) -> str:
        return "<PrivateRenalD9UnsupportedBaseline>"


@dataclass(slots=True, repr=False)
class PreparedSource:
    support: dict[str, Any]
    source: str
    baseline: dict[str, np.ndarray]
    eligible: np.ndarray
    score: np.ndarray
    score_residual: np.ndarray
    covariates: np.ndarray
    model: BaselineModel

    def __repr__(self) -> str:
        return "<PrivateRenalD9PreparedSource>"


def _eligible(a: dict[str, np.ndarray], model: BaselineModel | None = None) -> np.ndarray:
    cr = a["values"][:, FIELD["creatinine"]]
    k = a["values"][:, FIELD["potassium"]]
    mask = (a["observed"][:, FIELD["creatinine"]]
            & a["observed"][:, FIELD["potassium"]]
            & np.isfinite(cr) & np.isfinite(k) & (cr > 0) & (k > 0))
    if model is not None:
        mask &= (np.log(np.maximum(cr, 1e-12)) >= model.cr_range[0])
        mask &= (np.log(np.maximum(cr, 1e-12)) <= model.cr_range[1])
    return mask


def _safe_scale(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return mean, scale


def _basis(a: dict[str, np.ndarray], model: BaselineModel) -> np.ndarray:
    n = len(a["roles"])
    cr = a["values"][:, FIELD["creatinine"]]
    k = a["values"][:, FIELD["potassium"]]
    valid = _eligible(a)
    logcr = np.log(np.where(valid, cr, np.exp(model.logcr_center)))
    potassium = np.where(valid, k, model.k_center)
    glucose_obs = a["observed"][:, FIELD["glucose"]]
    sodium_obs = a["observed"][:, FIELD["sodium"]]
    glucose = np.where(glucose_obs, a["values"][:, FIELD["glucose"]], model.glucose_median)
    sodium = np.where(sodium_obs, a["values"][:, FIELD["sodium"]], model.sodium_median)
    age = _age_matrix(a, model.age_medians)
    count = a["observed"].sum(axis=1).astype(float)
    result = np.column_stack((
        np.ones(n), _rcs(logcr, model.cr_knots), _rcs(potassium, model.k_knots),
        (logcr-model.logcr_center)*(potassium-model.k_center),
        (glucose-model.glucose_median)/100.0, (~glucose_obs).astype(float),
        (sodium-model.sodium_median)/10.0, (~sodium_obs).astype(float),
        age,
        (count-model.count_mean)/model.count_scale,
    ))
    _require(np.isfinite(result).all())
    return result


def _orthobasis(x: np.ndarray) -> np.ndarray:
    _require(x.ndim == 2 and np.isfinite(x).all())
    norm = np.linalg.norm(x, axis=0)
    scaled = x / np.where(norm > 0, norm, 1.0)
    u, singular, _ = np.linalg.svd(scaled, full_matrices=False)
    rank = int(np.sum(singular > (singular[0] * 1e-10 if len(singular) else 0)))
    return u[:, :rank]


def _residual(x: np.ndarray, value: np.ndarray) -> tuple[np.ndarray, int]:
    q = _orthobasis(x)
    return value-q@(q.T@value), q.shape[1]


def _raw_design(a: dict[str, np.ndarray], model: BaselineModel) -> np.ndarray:
    filled = np.where(a["observed"], a["values"], model.raw_medians[None, :])
    return np.column_stack((filled, (~a["observed"]).astype(float),
                            _age_matrix(a, model.age_medians)))


def fit_baseline(baseline: dict[str, np.ndarray]) -> BaselineModel | UnsupportedBaseline:
    """Fit only observed baseline chemistry and frozen-model state in MIMIC role 0."""
    a = _checked(baseline)
    fit = (a["roles"] == 0) & _eligible(a)
    if int(fit.sum()) < MIN_BASELINE_FIT:
        return UnsupportedBaseline({"status": "unsupported", "reason": "baseline_fit_support"})
    cr = np.log(a["values"][fit, FIELD["creatinine"]])
    k = a["values"][fit, FIELD["potassium"]]
    crq = np.quantile(cr, [.01, .10, .50, .90, .99])
    kq = np.quantile(k, [.10, .50, .90])
    if not (crq[1] < crq[2] < crq[3] and kq[0] < kq[1] < kq[2]):
        return UnsupportedBaseline({"status": "unsupported", "reason": "baseline_spline_support"})
    ref = np.column_stack((np.ones(len(cr)), _rcs(cr, crq[1:4])))
    ref_coef = np.linalg.lstsq(ref, k, rcond=None)[0]
    target = k - ref @ ref_coef
    state = np.asarray(a["state"], dtype=float)
    state_mean, state_scale = _safe_scale(state[fit])
    ridge = Ridge(alpha=1.0, solver="cholesky").fit(
        (state[fit]-state_mean)/state_scale, target)
    g = a["values"][:, FIELD["glucose"]]
    s = a["values"][:, FIELD["sodium"]]
    go = fit & a["observed"][:, FIELD["glucose"]]
    so = fit & a["observed"][:, FIELD["sodium"]]
    gmed = float(np.median(g[go])) if go.any() else 0.0
    smed = float(np.median(s[so])) if so.any() else 0.0
    age_components = np.column_stack((a["age_value"], a["age_lower"], a["age_upper"]))
    age_medians = np.empty(3)
    for j in range(3):
        present = fit & np.isfinite(age_components[:, j])
        age_medians[j] = float(np.median(age_components[present, j])) if present.any() else 0.0
    count = a["observed"].sum(axis=1).astype(float)
    count_mean = float(count[fit].mean())
    count_scale = float(count[fit].std()) or 1.0
    raw_medians = np.empty(21)
    for j in range(21):
        observed = fit & a["observed"][:, j]
        raw_medians[j] = float(np.median(a["values"][observed, j])) if observed.any() else 0.0
    provisional = BaselineModel(crq[1:4], crq[[0, 4]], kq, ref_coef,
        state_mean, state_scale, ridge, gmed, smed, age_medians,
        count_mean, count_scale, float(k.mean()), float(cr.mean()),
        np.empty(0), raw_medians, {"status": "unsupported", "reason": "not_evaluated"})
    x = _basis(a, provisional)[fit]
    score = ridge.predict((state[fit]-state_mean)/state_scale)
    score_residual, rank = _residual(x, score)
    _require(rank >= 3)
    norm = np.linalg.norm(x, axis=0)
    safe_norm = np.where(norm > 0, norm, 1.0)
    projection = np.linalg.lstsq(x/safe_norm, score, rcond=1e-10)[0]/safe_norm
    provisional.score_projection = projection
    marginal = float(np.var(score))
    residual_var = float(np.var(score_residual))
    span = float(np.quantile(score_residual, .90)-np.quantile(score_residual, .10))
    if marginal <= 0 or residual_var/marginal < MIN_RESIDUAL_RATIO or span < MIN_RESIDUAL_SPAN:
        provisional.support = {"status": "unsupported", "reason": "discovery_score_variation"}
    else:
        provisional.support = {"status": "supported",
            "fit_lower_bound_20": _floor20(int(fit.sum())),
            "residual_variance_ratio": residual_var/marginal,
            "residual_score_p10_p90_span_mEq_L": span}
    return provisional


def inspect_source(model: BaselineModel, baseline: dict[str, np.ndarray],
                   source: str) -> PreparedSource:
    """Outcome-blind support check. Caller must inspect this before target access."""
    _require(type(model) is BaselineModel and source in ("mimic", "eicu"))
    a = _checked(baseline)
    eligible = _eligible(a, model)
    score = model.score_ridge.predict((a["state"]-model.state_mean)/model.state_scale)
    covariates = _basis(a, model)
    residual = score - covariates @ model.score_projection
    test = eligible & (a["roles"] == 2)
    fit = eligible & (a["roles"] == 0)
    reason = None
    if model.support["status"] != "supported":
        reason = model.support["reason"]
    elif int(test.sum()) < MIN_ENDPOINT_TEST or (source == "mimic" and int(fit.sum()) < MIN_BASELINE_FIT):
        reason = "baseline_support"
    if reason is None:
        exact_residual, rank = _residual(covariates[test], score[test])
        marginal = float(np.var(score[test]))
        residual_var = float(np.var(exact_residual))
        span = float(np.quantile(exact_residual, .90)-np.quantile(exact_residual, .10))
        if len(exact_residual)-rank-1 < 20 or residual_var <= 1e-20:
            reason = "score_not_identified"
    if reason is None:
        support = {"status": "supported", "baseline_test_lower_bound_20": _floor20(int(test.sum())),
                   "residual_variance_ratio": residual_var/marginal if marginal > 0 else 0.0,
                   "residual_score_sd_mEq_L": float(np.sqrt(residual_var)),
                   "residual_score_p10_p90_span_mEq_L": span}
    else:
        support = {"status": "unsupported", "reason": reason}
    return PreparedSource(support, source, a, eligible, score, residual,
                          covariates, model)


def _fwl_slope(covariates: np.ndarray, score: np.ndarray,
               y: np.ndarray) -> tuple[float, float, int] | None:
    _require(covariates.ndim == 2 and score.shape == y.shape == (len(covariates),))
    q = _orthobasis(covariates)
    rank = q.shape[1]
    df = len(y)-rank-1
    if df < 20:
        return None
    s = score-q@(q.T@score)
    yy = y-q@(q.T@y)
    denominator = float(s@s)
    if denominator <= 1e-20 or np.linalg.norm(s) <= 1e-10*np.linalg.norm(score):
        return None
    slope = float(s@yy/denominator)
    error = yy-slope*s
    se = float(np.sqrt(float(error@error)/df/denominator))
    return slope, se, df


def _bootstrap(covariates: np.ndarray, score: np.ndarray, y: np.ndarray,
               seed: int, draws: int) -> np.ndarray:
    _require(type(seed) is int and seed >= 0 and type(draws) is int and draws >= 1000)
    rng = np.random.default_rng(seed)
    estimates: list[float] = []
    n = len(y)
    for _ in range(draws):
        ids = rng.integers(0, n, size=n)
        result = _fwl_slope(covariates[ids], score[ids], y[ids])
        if result is not None:
            estimates.append(result[0])
    return np.asarray(estimates, dtype=float)


def _raw_sensitivity(prepared: PreparedSource, mask: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    raw = _raw_design(prepared.baseline, prepared.model)[mask]
    score = prepared.score[mask] / SCORE_STEP
    _require(np.isfinite(raw).all() and np.isfinite(score).all())
    # The full first-day raw snapshot augments the fixed primary nuisance span.
    # Redundant columns remain in the matrix and FWL retains their shared span.
    expanded = np.column_stack((prepared.covariates[mask], raw))
    result = _fwl_slope(expanded, score, y)
    if result is None:
        return {"status": "unsupported_full_raw_sensitivity"}
    return {"status": "descriptive_full_raw", "slope_mg_dL_per_0_25_mEq_L": result[0],
            "nuisance_rank": len(y)-result[2]-1}


def _fingerprint(prepared: PreparedSource, name: str, seed: int) -> dict[str, Any]:
    a = prepared.baseline
    j = FIELD[name]
    eligible_test = prepared.eligible & (a["roles"] == 2)
    observed = eligible_test & a["observed"][:, j]
    absent = eligible_test & ~a["observed"][:, j]
    if int(observed.sum()) < 40:
        return {"status": "unsupported_measurement"}
    c = prepared.covariates[observed]
    s = prepared.score[observed]/SCORE_STEP
    y = a["values"][observed, j]
    fit = _fwl_slope(c, s, y)
    if fit is None:
        return {"status": "unsupported_design"}
    boot = _bootstrap(c, s, y, seed, 1000)
    if len(boot) < MIN_VALID_BOOTSTRAPS:
        return {"status": "unsupported_bootstrap"}
    availability = ({"status": "released", "observed_lower_bound_20": _floor20(int(observed.sum())),
                     "missing_lower_bound_20": _floor20(int(absent.sum()))}
                    if int(absent.sum()) >= 20 else {"status": "suppressed_complement"})
    return {"status": "descriptive", "unit": "mg/dL" if name == "bun" else "mEq/L",
            "mean_observed": float(np.mean(y)), "conditional_slope_per_0_25_mEq_L": fit[0],
            "conditional_slope_ci95": np.quantile(boot, [.025, .975]).tolist(),
            "availability": availability}


def _baseline_context(prepared: PreparedSource) -> dict[str, Any]:
    a = prepared.baseline
    test = prepared.eligible & (a["roles"] == 2)
    cr = a["values"][test, FIELD["creatinine"]]
    k = a["values"][test, FIELD["potassium"]]
    logcr = np.log(cr)
    reference = np.column_stack((np.ones(len(cr)), _rcs(logcr, prepared.model.cr_knots)))
    discordance = k-reference@prepared.model.potassium_reference
    score = prepared.score[test]
    correlation = float(np.corrcoef(discordance, score)[0, 1]) if np.std(discordance) > 0 and np.std(score) > 0 else 0.0
    labs: dict[str, Any] = {}
    for name in ("glucose", "sodium"):
        j = FIELD[name]
        observed = test & a["observed"][:, j]
        missing = test & ~a["observed"][:, j]
        if int(observed.sum()) < 40:
            labs[name] = {"status": "unsupported_measurement"}
        else:
            availability = ({"status": "released", "observed_lower_bound_20": _floor20(int(observed.sum())),
                             "missing_lower_bound_20": _floor20(int(missing.sum()))}
                            if int(missing.sum()) >= 20 else {"status": "suppressed_complement"})
            labs[name] = {"status": "descriptive", "mean_observed": float(np.mean(a["values"][observed, j])),
                          "availability": availability}
    return {"mean_creatinine_mg_dL": float(np.mean(cr)), "mean_potassium_mEq_L": float(np.mean(k)),
            "mean_raw_discordance_mEq_L": float(np.mean(discordance)),
            "score_raw_discordance_correlation": correlation, "context_labs": labs}


def unsupported_report(source: str, reason: str) -> dict[str, Any]:
    _require(source in ("mimic", "eicu") and type(reason) is str and reason)
    result = {"schema": SCHEMA, "source": source, "status": "unsupported",
              "reason": reason, "p": 1.0, "patient_level_output_emitted": False}
    validate_report(result)
    return result


def _followup_summary(prepared: PreparedSource, known: np.ndarray,
                      metadata: dict[str, np.ndarray]) -> dict[str, Any]:
    _require(type(metadata) is dict and set(metadata) == {"end_minutes", "last_specimen_minutes"})
    n = len(prepared.score)
    end = np.asarray(metadata["end_minutes"], dtype=float)
    last = np.asarray(metadata["last_specimen_minutes"], dtype=float)
    _require(end.shape == last.shape == (n,))
    base = prepared.eligible & (prepared.baseline["roles"] == 2)
    score = prepared.score/SCORE_STEP
    present_n = int(np.sum(base & known))
    missing_n = int(np.sum(base & ~known))
    if min(present_n, missing_n) < 20:
        availability_report: dict[str, Any] = {"status": "suppressed_small_complement"}
    else:
        availability = _fwl_slope(prepared.covariates[base], score[base], known[base].astype(float))
        availability_report = ({"status": "descriptive",
            "absolute_probability_slope_per_0_25_mEq_L": availability[0]}
            if availability is not None else {"status": "unsupported"})
    result: dict[str, Any] = {"availability_regression": availability_report}
    observed = base & known & np.isfinite(last)
    if int(observed.sum()) >= 40:
        stamp = _fwl_slope(prepared.covariates[observed], score[observed], last[observed]/60.0)
        result["last_specimen"] = ({"status": "descriptive", "mean_hours": float(np.mean(last[observed])/60.0),
            "hours_slope_per_0_25_mEq_L": stamp[0]} if stamp is not None
            else {"status": "unsupported"})
    else:
        result["last_specimen"] = {"status": "unsupported"}
    end_observed = base & np.isfinite(end)
    if int(end_observed.sum()) >= 40:
        end_fit = _fwl_slope(prepared.covariates[end_observed], score[end_observed], end[end_observed]/60.0)
        result["recorded_end"] = ({"status": "descriptive", "mean_hours": float(np.mean(end[end_observed])/60.0),
            "hours_slope_per_0_25_mEq_L": end_fit[0]} if end_fit is not None
            else {"status": "unsupported"})
    else:
        result["recorded_end"] = {"status": "unsupported"}
    return result


def analyze_source(prepared: PreparedSource, target: np.ndarray, counts: np.ndarray,
                   full_window: np.ndarray, seed: int, draws: int = 1000,
                   followup_metadata: dict[str, np.ndarray] | None = None) -> dict[str, Any]:
    """Run one source-local test after outcome-blind inspection has passed."""
    _require(type(prepared) is PreparedSource)
    if prepared.support["status"] != "supported":
        return unsupported_report(prepared.source, prepared.support["reason"])
    n = len(prepared.score)
    target = np.asarray(target, dtype=float)
    counts = np.asarray(counts, dtype=float)
    full_window = np.asarray(full_window)
    _require(target.shape == counts.shape == full_window.shape == (n,)
             and full_window.dtype == bool and np.isfinite(counts).all() and (counts >= 0).all())
    known = np.isfinite(target) & (counts > 0)
    valid = known & prepared.eligible
    roles = prepared.baseline["roles"]
    fit = valid & (roles == 0)
    test = valid & (roles == 2)
    if (int(valid.sum()) < MIN_ENDPOINT_ALL
            or (prepared.source == "mimic" and int(fit.sum()) < MIN_ENDPOINT_FIT)
            or int(test.sum()) < MIN_ENDPOINT_TEST):
        return unsupported_report(prepared.source, "endpoint_support")
    c = prepared.covariates[test]
    s = prepared.score[test]/SCORE_STEP
    y = target[test]
    primary = _fwl_slope(c, s, y)
    if primary is None:
        return unsupported_report(prepared.source, "test_score_identification")
    estimate, se, df = primary
    boot = _bootstrap(c, s, y, seed, draws)
    if len(boot) < MIN_VALID_BOOTSTRAPS:
        return unsupported_report(prepared.source, "bootstrap_support")
    p = float((1+np.sum(np.abs(boot-estimate) >= abs(estimate)))/(1+len(boot)))
    full = test & known & full_window
    full_sensitivity: dict[str, Any] = {"status": "unsupported_full_window"}
    if int(full.sum()) >= 40:
        full_fit = _fwl_slope(prepared.covariates[full], prepared.score[full]/SCORE_STEP,
                              target[full])
        if full_fit is not None:
            full_sensitivity = {"status": "descriptive", "people_lower_bound_20": _floor20(int(full.sum())),
                "slope_mg_dL_per_0_25_mEq_L": full_fit[0]}
    baseline_test = prepared.eligible & (roles == 2)
    absent = baseline_test & ~known
    availability = ({"status": "released", "observed_lower_bound_20": _floor20(int(test.sum())),
                     "missing_lower_bound_20": _floor20(int(absent.sum())),
                     "mean_followup_test_count": float(np.mean(counts[test]))}
                    if int(absent.sum()) >= 20 else {"status": "suppressed_complement",
                    "mean_followup_test_count": float(np.mean(counts[test]))})
    report = {"schema": SCHEMA, "source": prepared.source, "status": "evaluated",
        "patient_level_output_emitted": False,
        "support": {"known_lower_bound_20": _floor20(int(valid.sum())),
                    "fit_lower_bound_20": _floor20(int(fit.sum())),
                    "test_lower_bound_20": _floor20(int(test.sum()))},
        "baseline_score_support": prepared.support,
        "primary": {"unit": "mg/dL per 0.25 mEq/L score", "estimate": estimate,
                    "standard_error": se, "ci95_fixed_fit": np.quantile(boot, [.025, .975]).tolist(),
                    "p": p, "valid_bootstraps": int(len(boot)), "residual_df": df},
        "p": p, "p_holm": None,
        "raw_input_sensitivity": _raw_sensitivity(prepared, test, y),
        "baseline_context": _baseline_context(prepared),
        "fingerprint": {"bun": _fingerprint(prepared, "bun", seed+101),
                         "carbon_dioxide_total": _fingerprint(prepared, "carbon_dioxide_total", seed+102)},
        "followup_availability": availability,
        "followup_timing": _followup_summary(prepared, known, followup_metadata)
                           if followup_metadata is not None else {"status": "not_supplied"},
        "full_window_sensitivity": full_sensitivity}
    validate_report(report)
    return report


def apply_holm(reports: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    _require(type(reports) is dict and set(reports) == {"mimic", "eicu"})
    reports_list = [reports["mimic"], reports["eicu"]]
    _require([r.get("source") for r in reports_list] == ["mimic", "eicu"])
    p = np.array([r["p"] for r in reports_list], dtype=float)
    _require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
    order = np.argsort(p, kind="stable")
    adjusted = np.ones(2)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order]*np.array([2, 1])))
    for report, value in zip(reports_list, adjusted):
        if report["status"] == "evaluated":
            report["p_holm"] = float(value)
            report["primary"]["p_holm"] = float(value)
    validate_aggregate(reports)
    return reports


def validate_report(report: dict[str, Any]) -> None:
    def number(value: object, low: float | None = None, high: float | None = None) -> None:
        _require(type(value) in (int, float) and np.isfinite(value)
                 and (low is None or value >= low) and (high is None or value <= high))

    def floor_count(value: object, minimum: int = 20) -> None:
        _require(type(value) is int and value >= minimum and value % 20 == 0)

    def interval(value: object) -> None:
        _require(type(value) is list and len(value) == 2)
        number(value[0]); number(value[1]); _require(value[0] <= value[1])

    _require(type(report) is dict and report.get("schema") == SCHEMA
             and report.get("source") in ("mimic", "eicu")
             and report.get("status") in ("evaluated", "unsupported")
             and report.get("patient_level_output_emitted") is False)
    if report["status"] == "unsupported":
        _require(set(report) == {"schema", "source", "status", "reason", "p",
                                 "patient_level_output_emitted"}
                 and report["reason"] in {"baseline_fit_support", "baseline_spline_support",
                   "discovery_score_variation", "baseline_support", "score_not_identified",
                   "endpoint_support", "test_score_identification", "bootstrap_support"}
                 and report["p"] == 1.0)
        return
    _require(set(report) == {"schema", "source", "status", "patient_level_output_emitted",
                             "support", "baseline_score_support", "primary", "p", "p_holm",
                             "raw_input_sensitivity", "baseline_context", "fingerprint", "followup_availability",
                             "followup_timing",
                             "full_window_sensitivity"})
    support = report["support"]
    _require(type(support) is dict and set(support) == {
        "known_lower_bound_20", "fit_lower_bound_20", "test_lower_bound_20"})
    floor_count(support["known_lower_bound_20"], 400)
    floor_count(support["test_lower_bound_20"], 40)
    if report["source"] == "mimic":
        floor_count(support["fit_lower_bound_20"], 80)
    else:
        _require(support["fit_lower_bound_20"] is None or
                 (type(support["fit_lower_bound_20"]) is int and
                  support["fit_lower_bound_20"] >= 20 and
                  support["fit_lower_bound_20"] % 20 == 0))
    baseline = report["baseline_score_support"]
    _require(type(baseline) is dict and set(baseline) == {"status", "baseline_test_lower_bound_20",
              "residual_variance_ratio", "residual_score_sd_mEq_L",
              "residual_score_p10_p90_span_mEq_L"} and baseline["status"] == "supported")
    floor_count(baseline["baseline_test_lower_bound_20"], 40)
    number(baseline["residual_variance_ratio"], 0)
    number(baseline["residual_score_sd_mEq_L"], 0)
    number(baseline["residual_score_p10_p90_span_mEq_L"], 0)
    primary = report["primary"]
    _require(type(primary) is dict and set(primary) in (
        {"unit", "estimate", "standard_error", "ci95_fixed_fit", "p", "valid_bootstraps", "residual_df"},
        {"unit", "estimate", "standard_error", "ci95_fixed_fit", "p", "p_holm", "valid_bootstraps", "residual_df"})
        and primary["unit"] == "mg/dL per 0.25 mEq/L score")
    number(primary["estimate"]); number(primary["standard_error"], 0)
    interval(primary["ci95_fixed_fit"]); number(primary["p"], 0, 1)
    _require(type(primary["valid_bootstraps"]) is int and
             primary["valid_bootstraps"] >= MIN_VALID_BOOTSTRAPS)
    _require(type(primary["residual_df"]) is int and primary["residual_df"] >= 20)
    _require(report["p"] == primary["p"])
    if "p_holm" in primary:
        number(primary["p_holm"], 0, 1)
        _require(report["p_holm"] == primary["p_holm"] and report["p_holm"] >= report["p"])
    else:
        _require(report["p_holm"] is None)
    raw = report["raw_input_sensitivity"]
    _require(type(raw) is dict and raw.get("status") in
             ("unsupported_full_raw_sensitivity", "descriptive_full_raw"))
    if raw["status"] == "descriptive_full_raw":
        _require(set(raw) == {"status", "slope_mg_dL_per_0_25_mEq_L", "nuisance_rank"})
        number(raw["slope_mg_dL_per_0_25_mEq_L"])
        _require(type(raw["nuisance_rank"]) is int and raw["nuisance_rank"] >= 0)
    else:
        _require(set(raw) == {"status"})
    context = report["baseline_context"]
    _require(type(context) is dict and set(context) == {"mean_creatinine_mg_dL",
        "mean_potassium_mEq_L", "mean_raw_discordance_mEq_L",
        "score_raw_discordance_correlation", "context_labs"})
    number(context["mean_creatinine_mg_dL"], 0)
    number(context["mean_potassium_mEq_L"], 0)
    number(context["mean_raw_discordance_mEq_L"])
    number(context["score_raw_discordance_correlation"], -1, 1)
    _require(type(context["context_labs"]) is dict and set(context["context_labs"]) == {"glucose", "sodium"})
    for item in context["context_labs"].values():
        _require(type(item) is dict and item.get("status") in ("unsupported_measurement", "descriptive"))
        if item["status"] == "unsupported_measurement":
            _require(set(item) == {"status"})
            continue
        _require(set(item) == {"status", "mean_observed", "availability"})
        number(item["mean_observed"])
        av = item["availability"]
        _require(type(av) is dict and av.get("status") in ("released", "suppressed_complement"))
        if av["status"] == "released":
            _require(set(av) == {"status", "observed_lower_bound_20", "missing_lower_bound_20"})
            floor_count(av["observed_lower_bound_20"], 40)
            floor_count(av["missing_lower_bound_20"])
        else:
            _require(set(av) == {"status"})
    fingerprints = report["fingerprint"]
    _require(type(fingerprints) is dict and set(fingerprints) == {"bun", "carbon_dioxide_total"})
    for name, item in fingerprints.items():
        _require(type(item) is dict and item.get("status") in
                 ("unsupported_measurement", "unsupported_design", "unsupported_bootstrap", "descriptive"))
        if item["status"] != "descriptive":
            _require(set(item) == {"status"})
            continue
        _require(set(item) == {"status", "unit", "mean_observed",
                 "conditional_slope_per_0_25_mEq_L", "conditional_slope_ci95", "availability"}
                 and item["unit"] == ("mg/dL" if name == "bun" else "mEq/L"))
        number(item["mean_observed"]); number(item["conditional_slope_per_0_25_mEq_L"])
        interval(item["conditional_slope_ci95"])
        av = item["availability"]
        _require(type(av) is dict and av.get("status") in ("released", "suppressed_complement"))
        if av["status"] == "released":
            _require(set(av) == {"status", "observed_lower_bound_20", "missing_lower_bound_20"})
            floor_count(av["observed_lower_bound_20"], 40)
            floor_count(av["missing_lower_bound_20"])
        else:
            _require(set(av) == {"status"})
    availability = report["followup_availability"]
    _require(type(availability) is dict and availability.get("status") in
             ("released", "suppressed_complement"))
    number(availability["mean_followup_test_count"], 0)
    if availability["status"] == "released":
        _require(set(availability) == {"status", "observed_lower_bound_20",
                 "missing_lower_bound_20", "mean_followup_test_count"})
        floor_count(availability["observed_lower_bound_20"], 40)
        floor_count(availability["missing_lower_bound_20"])
    else:
        _require(set(availability) == {"status", "mean_followup_test_count"})
    timing = report["followup_timing"]
    _require(type(timing) is dict)
    if timing.get("status") == "not_supplied":
        _require(set(timing) == {"status"})
    else:
        _require(set(timing) == {"availability_regression", "last_specimen", "recorded_end"})
        for name, item in timing.items():
            allowed = ("descriptive", "unsupported", "suppressed_small_complement") if name == "availability_regression" else ("descriptive", "unsupported")
            _require(type(item) is dict and item.get("status") in allowed)
            if item["status"] in ("unsupported", "suppressed_small_complement"):
                _require(set(item) == {"status"})
            elif name == "availability_regression":
                _require(set(item) == {"status", "absolute_probability_slope_per_0_25_mEq_L"})
                number(item["absolute_probability_slope_per_0_25_mEq_L"])
            else:
                _require(set(item) == {"status", "mean_hours", "hours_slope_per_0_25_mEq_L"})
                number(item["mean_hours"], 0); number(item["hours_slope_per_0_25_mEq_L"])
    full = report["full_window_sensitivity"]
    _require(type(full) is dict and full.get("status") in ("unsupported_full_window", "descriptive"))
    if full["status"] == "descriptive":
        _require(set(full) == {"status", "people_lower_bound_20", "slope_mg_dL_per_0_25_mEq_L"})
        floor_count(full["people_lower_bound_20"], 40)
        number(full["slope_mg_dL_per_0_25_mEq_L"])
    else:
        _require(set(full) == {"status"})


def validate_aggregate(reports: object) -> None:
    _require(type(reports) is dict and set(reports) == {"mimic", "eicu"})
    for name, report in reports.items():
        _require(report.get("source") == name)
        validate_report(report)


__all__ = ["ERROR", "SCHEMA", "BaselineModel", "UnsupportedBaseline", "PreparedSource", "fit_baseline",
           "inspect_source", "analyze_source", "unsupported_report", "apply_holm", "validate_report",
           "validate_aggregate"]
