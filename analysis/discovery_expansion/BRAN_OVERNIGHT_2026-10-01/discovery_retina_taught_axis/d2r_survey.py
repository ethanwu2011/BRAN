"""Design-based survey regression for D2R Stage B. Arrays in and out, no I/O.

Survey-weighted Cox regression uses the Breslow partial likelihood with
optional baseline strata and a Taylor-linearized (Binder 1992, Lin 2000)
sandwich variance built from weighted score residuals summed within masked
variance PSUs, with-replacement PSU variance within strata. This mirrors the
variance rule of the project survey mean estimator
(bran_knhanes_survey_v1.estimate_mean): every stratum needs at least two PSUs,
out-of-domain PSUs stay in the design with zero contribution, and degrees of
freedom are PSUs minus strata.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.stats import t as student_t

ERROR = "d2r_survey_contract_failed"


class SurveyError(ValueError):
    pass


def require(ok: bool, code: str = ERROR) -> None:
    if not ok:
        raise SurveyError(code)


@dataclass(frozen=True, repr=False)
class Design:
    """Full positive-weight survey design (all examined participants)."""
    stratum: np.ndarray  # int64 codes, one per design row
    psu: np.ndarray      # int64 codes, unique across strata
    n_rows: int
    df: int

    def __repr__(self):
        return "<PrivateD2RDesign>"

    def __reduce__(self):
        raise TypeError("d2r_private_design_not_serialisable")


def make_design(stratum, psu) -> Design:
    stratum = np.asarray(stratum)
    psu = np.asarray(psu)
    require(stratum.ndim == 1 and psu.shape == stratum.shape and len(stratum) > 0, "d2r_design_shape")
    require(stratum.dtype.kind in "iu" and psu.dtype.kind in "iu", "d2r_design_codes_not_integer")
    df = 0
    for s in np.unique(stratum):
        m = len(np.unique(psu[stratum == s]))
        require(m >= 2, "d2r_design_singleton_stratum")
        df += m - 1
    # A PSU code may not appear in two strata.
    pairs = np.unique(np.column_stack([stratum, psu]), axis=0)
    require(len(np.unique(pairs[:, 1])) == len(pairs), "d2r_design_psu_crosses_strata")
    require(df > 0, "d2r_design_no_df")
    return Design(stratum.astype(np.int64), psu.astype(np.int64), int(len(stratum)), int(df))


def design_meat(contrib: np.ndarray, design_index: np.ndarray, design: Design) -> np.ndarray:
    """Sum of with-replacement PSU outer products of influence totals."""
    contrib = np.asarray(contrib, dtype=np.float64)
    if contrib.ndim == 1:
        contrib = contrib[:, None]
    design_index = np.asarray(design_index, dtype=np.int64)
    require(len(design_index) == len(contrib) and np.all(design_index >= 0)
            and np.all(design_index < design.n_rows), "d2r_design_index_invalid")
    p = contrib.shape[1]
    full = np.zeros((design.n_rows, p))
    np.add.at(full, design_index, contrib)
    meat = np.zeros((p, p))
    for s in np.unique(design.stratum):
        rows = design.stratum == s
        codes, inverse = np.unique(design.psu[rows], return_inverse=True)
        m = len(codes)
        totals = np.zeros((m, p))
        np.add.at(totals, inverse, full[rows])
        centered = totals - totals.mean(axis=0)
        meat += m / (m - 1) * centered.T @ centered
    return meat


# Weighted Breslow Cox model with baseline strata
def _cox_stratum(time, event, x, w, beta):
    """Return loglik, score, information pieces and influence for one stratum."""
    order = np.argsort(time, kind="stable")
    t = time[order]
    d = event[order]
    xs = x[order]
    ws = w[order]
    eta = xs @ beta
    eta_max = eta.max()
    r = ws * np.exp(eta - eta_max)
    # Reverse cumulative sums give risk-set totals S0 and S1 at every position.
    s0_rev = np.cumsum(r[::-1])[::-1]
    s1_rev = np.cumsum((r[:, None] * xs)[::-1], axis=0)[::-1]
    first = np.searchsorted(t, t, side="left")
    last = np.searchsorted(t, t, side="right") - 1
    s0 = s0_rev[first]
    s1 = s1_rev[first]
    xbar = s1 / s0[:, None]
    dw = d * ws
    loglik = float(np.sum(dw * (eta - eta_max - np.log(s0))))
    score = np.sum(dw[:, None] * (xs - xbar), axis=0)
    # Breslow cumulative hazard style sums over events up to each subject's time.
    h_inc = dw / s0
    g_inc = h_inc[:, None] * xbar
    h_cum = np.cumsum(h_inc)[last]
    g_cum = np.cumsum(g_inc, axis=0)[last]
    e = np.exp(eta - eta_max)
    rh = ws * e * h_cum
    info = (xs * rh[:, None]).T @ xs - (xbar * dw[:, None]).T @ xbar
    # Unweighted Lin-Wei score residual for each subject.
    resid = d[:, None] * (xs - xbar) - e[:, None] * (xs * h_cum[:, None] - g_cum)
    out_resid = np.empty_like(resid)
    out_resid[order] = resid
    return loglik, score, info, out_resid


def _cox_all(time, event, x, w, strata, beta):
    loglik = 0.0
    p = x.shape[1]
    score = np.zeros(p)
    info = np.zeros((p, p))
    resid = np.zeros_like(x)
    for s in np.unique(strata):
        rows = strata == s
        if not np.any(event[rows]):
            continue
        ll, sc, inf, rs = _cox_stratum(time[rows], event[rows], x[rows], w[rows], beta)
        loglik += ll
        score += sc
        info += inf
        resid[rows] = rs
    return loglik, score, info, resid


@dataclass(frozen=True)
class FitResult:
    beta: np.ndarray
    cov: np.ndarray
    df: int
    converged: bool
    iterations: int


def survey_cox(time, event, x, weight, baseline_strata, design_index, design: Design,
               max_iter: int = 60, tol: float = 1e-9) -> FitResult:
    time = np.asarray(time, dtype=np.float64)
    event = np.asarray(event, dtype=bool)
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    strata = np.asarray(baseline_strata)
    n, p = x.shape
    require(time.shape == event.shape == w.shape == strata.shape == (n,), "d2r_cox_shapes")
    require(np.isfinite(time).all() and (time >= 0).all() and np.isfinite(x).all(), "d2r_cox_nonfinite")
    require(np.isfinite(w).all() and (w > 0).all() and event.sum() > p, "d2r_cox_weights_or_events")
    # Rescale weights for numerical stability. Estimates are scale invariant
    # and the sandwich rescales consistently.
    w = w / w.mean()
    beta = np.zeros(p)
    loglik, score, info, _ = _cox_all(time, event, x, w, strata, beta)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        try:
            step = np.linalg.solve(info, score)
        except np.linalg.LinAlgError:
            raise SurveyError("d2r_cox_singular_information") from None
        halving = 0
        while True:
            new_beta = beta + step
            new_ll, new_score, new_info, _ = _cox_all(time, event, x, w, strata, new_beta)
            if np.isfinite(new_ll) and new_ll >= loglik - 1e-12:
                break
            step = step / 2
            halving += 1
            require(halving <= 30, "d2r_cox_step_halving_failed")
        delta = np.max(np.abs(new_beta - beta))
        beta, loglik, score, info = new_beta, new_ll, new_score, new_info
        if delta < tol:
            converged = True
            break
    require(converged, "d2r_cox_not_converged")
    _, _, info, resid = _cox_all(time, event, x, w, strata, beta)
    inv = np.linalg.inv(info)
    meat = design_meat(w[:, None] * resid, design_index, design)
    cov = inv @ meat @ inv
    require(np.isfinite(cov).all(), "d2r_cox_nonfinite_variance")
    return FitResult(beta, cov, design.df, converged, it)


def cox_partial_loglik_bruteforce(time, event, x, weight, beta) -> float:
    """O(n^2) weighted Breslow partial likelihood for testing only."""
    eta = x @ beta
    ll = 0.0
    for i in np.flatnonzero(event):
        risk = time >= time[i]
        ll += weight[i] * (eta[i] - math.log(float(np.sum(weight[risk] * np.exp(eta[risk])))))
    return ll


# Weighted logistic regression
def survey_logistic(y, x, weight, design_index, design: Design, max_iter: int = 100,
                    tol: float = 1e-10) -> FitResult:
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    n, p = x.shape
    require(y.shape == w.shape == (n,) and np.isin(y, (0.0, 1.0)).all(), "d2r_logistic_shapes")
    require(np.isfinite(x).all() and (w > 0).all() and 0 < y.sum() < n, "d2r_logistic_input")
    w = w / w.mean()
    beta = np.zeros(p)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        eta = np.clip(x @ beta, -35, 35)
        mu = 1 / (1 + np.exp(-eta))
        info = (x * (w * mu * (1 - mu))[:, None]).T @ x
        grad = x.T @ (w * (y - mu))
        step = np.linalg.solve(info, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            converged = True
            break
    require(converged, "d2r_logistic_not_converged")
    eta = np.clip(x @ beta, -35, 35)
    mu = 1 / (1 + np.exp(-eta))
    info = (x * (w * mu * (1 - mu))[:, None]).T @ x
    inv = np.linalg.inv(info)
    meat = design_meat((w * (y - mu))[:, None] * x, design_index, design)
    cov = inv @ meat @ inv
    return FitResult(beta, cov, design.df, converged, it)


def ratio_summary(fit: FitResult, column: int) -> dict:
    b = float(fit.beta[column])
    se = math.sqrt(float(fit.cov[column, column]))
    q = float(student_t.ppf(0.975, fit.df))
    tstat = b / se if se > 0 else math.nan
    p = float(2 * student_t.sf(abs(tstat), fit.df)) if np.isfinite(tstat) else math.nan
    return {"ratio": round(math.exp(b), 4), "ci95_low": round(math.exp(b - q * se), 4),
            "ci95_high": round(math.exp(b + q * se), 4), "log_ratio": round(b, 5),
            "se": round(se, 5), "p_value": float(f"{p:.3g}") if np.isfinite(p) else None,
            "design_df": int(fit.df)}


def holm(pvalues: dict) -> dict:
    items = [(k, v) for k, v in pvalues.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    adjusted = {}
    running = 0.0
    for i, (k, v) in enumerate(items):
        running = max(running, min(1.0, (m - i) * v))
        adjusted[k] = float(f"{running:.3g}")
    for k, v in pvalues.items():
        adjusted.setdefault(k, None)
    return adjusted
