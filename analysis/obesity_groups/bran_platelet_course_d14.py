"""Post hoc sensitivity analysis of the D12 bootstrap procedure (D14). No source I/O.

D12 requires HC3 for every bootstrap resample even though its percentile
interval uses only the resampled slope. The D12 proposal says 900 valid fits
without expressly defining whether draw-level HC3 is part of validity. D14
interprets a valid percentile draw as an identified, finite FWL slope under
the original rank and residual-df rules. The full-sample primary and secondary
HC3 estimates, score preparation, covariates, targets, seed, draw count, and
privacy schema are otherwise unchanged. This module does not revise the
completed D12 result, which was unsupported, and does not make it pass its
validity check after the fact. Any D14 effect is a separate exploratory
sensitivity analysis.
"""
from __future__ import annotations

import math

import numpy as np

import bran_platelet_course_d12 as d12


ERROR = "bran_platelet_course_d14_contract_failed"
SCHEMA = "bran-platelet-course-d14-code-only-v1"
DRAW_COUNT = d12.DRAW_COUNT
MIN_VALID = d12.MIN_VALID
SEED = d12.SEED
PLATELET = d12.PLATELET
FLAGS = dict(d12.FLAGS)
Prepared = d12.Prepared
prepare = d12.prepare


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def _closed(reason):
    require(reason in d12.REASONS)
    return {"schema": SCHEMA, "status": "unsupported", "reason": reason, **FLAGS}


def _bootstrap_beta(nuisance, score, outcome):
    """Return a percentile-draw slope without computing unused draw HC3."""
    require(type(nuisance) is np.ndarray and nuisance.ndim == 2
            and type(score) is np.ndarray and type(outcome) is np.ndarray
            and score.shape == outcome.shape == (len(nuisance),))
    if not (np.isfinite(nuisance).all() and np.isfinite(score).all()
            and np.isfinite(outcome).all()):
        return None
    if d12._rank_support(nuisance, score) is not None:
        return None
    u, _ = d12._column_space(nuisance)
    x = score - u @ (u.T @ score)
    y = outcome - u @ (u.T @ outcome)
    denominator = float(x @ x)
    if not math.isfinite(denominator) or denominator <= 0:
        return None
    beta = float(x @ y / denominator)
    return beta if math.isfinite(beta) else None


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
    point = d12._slope(prepared.primary, prepared.score, y)
    if point is None:
        return _closed("primary_fit")
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(draws):
        index = rng.integers(0, len(y), len(y))
        beta = _bootstrap_beta(prepared.primary[index], prepared.score[index], y[index])
        if beta is not None:
            boot.append(beta)
    if len(boot) < min_valid:
        return _closed("bootstrap_validity")
    ci = np.quantile(np.asarray(boot), (.025, .975))
    secondary = d12._slope(prepared.secondary, prepared.score, y)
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
        "fingerprint21": d12._fingerprint(prepared), **FLAGS}
    validate_report(report)
    return report


def analyze(prepared, target, early_mean, late_mean):
    """Use role-2 targets only after the unchanged D12 preparation succeeds."""
    return _analyze(prepared, target, early_mean, late_mean,
                    draws=DRAW_COUNT, min_valid=MIN_VALID)


def validate_report(report):
    require(type(report) is dict and report.get("schema") == SCHEMA)
    translated = {**report, "schema": d12.SCHEMA}
    try:
        d12.validate_report(translated)
    except ValueError:
        raise ValueError(ERROR) from None


__all__ = ["ERROR", "SCHEMA", "Prepared", "prepare", "analyze", "validate_report"]
