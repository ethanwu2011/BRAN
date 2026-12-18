"""Numerical kernel for F6X. It does no file, checkpoint or network I/O.

* Canonical pairs 1 to k with the D2R Stage A arithmetic. ``fit_axis_pairs``
  repeats the operations of ``d2r_kernel.fit_axis`` in the same order, so its
  first pair is bitwise equal to the D2R fit, and then also returns pairs 2
  to k from the same singular value decomposition.
* Cross-fitting, image-swap null and bootstrap stability for every pair at
  once, reusing each partition, permutation and bootstrap draw. The random
  streams are consumed exactly as in ``d2r_kernel`` so pair 1 reproduces D2R.
* Survey-weighted least squares with Taylor linearized design variance, built
  on ``d2r_survey.design_meat``.
"""
from __future__ import annotations

import math

import numpy as np

import f6x_paths  # noqa: F401
import d2r_kernel as K
import d2r_survey as S
from scipy.stats import t as student_t


def require(ok: bool, code: str) -> None:
    if not ok:
        raise K.ContractError(code)


# Canonical pairs
def fit_axis_pairs(x, y, zx, zy, n_pcs: int, n_pairs: int) -> list:
    """Residualize, whiten to ``n_pcs`` PCs and return canonical pairs 1 to ``n_pairs``."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    zx = np.asarray(zx, dtype=np.float64)
    zy = np.asarray(zy, dtype=np.float64)
    n = len(x)
    require(x.ndim == y.ndim == zx.ndim == zy.ndim == 2 and len(y) == len(zx) == len(zy) == n,
            "d2r_axis_shapes_invalid")
    require(type(n_pcs) is int and 1 <= n_pcs <= min(x.shape[1], y.shape[1]), "d2r_n_pcs_invalid")
    require(type(n_pairs) is int and 1 <= n_pairs <= n_pcs, "f6x_n_pairs_invalid")
    require(n > n_pcs + max(zx.shape[1], zy.shape[1]) + 5, "d2r_axis_too_few_rows")
    require(np.isfinite(x).all() and np.isfinite(y).all(), "d2r_axis_nonfinite_input")
    bx = np.linalg.lstsq(zx, x, rcond=None)[0]
    by = np.linalg.lstsq(zy, y, rcond=None)[0]
    rx = x - zx @ bx
    ry = y - zy @ by
    mx = rx.mean(axis=0)
    my = ry.mean(axis=0)
    rx = rx - mx
    ry = ry - my
    wxm, ex = K._whiten(rx, n_pcs)
    wym, ey = K._whiten(ry, n_pcs)
    xw = rx @ wxm
    yw = ry @ wym
    cross = xw.T @ yw / (n - 1)
    u, s, vt = np.linalg.svd(cross)
    fits = []
    for k in range(n_pairs):
        a = u[:, k]
        b = vt[k]
        wx = wxm @ a
        wy = wym @ b
        pivot = int(np.argmax(np.abs(wx)))
        if wx[pivot] < 0:
            wx, wy = -wx, -wy
        require(np.isfinite(wx).all() and np.isfinite(wy).all() and np.isfinite(s[k]), "d2r_axis_nonfinite")
        fits.append(K.AxisFit(bx, by, mx, my, wx, wy, float(s[k]), ex, ey))
    return fits


def crossfit_pairs(x, y, zx, zy, partitions, n_pcs: int, n_pairs: int) -> list:
    """Per pair, the mean over repeats of the size-weighted held-out canonical correlation."""
    values = [[] for _ in range(n_pairs)]
    for labels in partitions:
        num = [0.0] * n_pairs
        den = 0
        for k in np.unique(labels):
            test = labels == k
            train = ~test
            fits = fit_axis_pairs(x[train], y[train], zx[train], zy[train], n_pcs, n_pairs)
            size = int(test.sum())
            for j, fit in enumerate(fits):
                r = K.pearson(K.blood_scores(fit, x[test], zx[test]), K.eye_scores(fit, y[test], zy[test]))
                require(np.isfinite(r), "d2r_crossfit_nonfinite")
                num[j] += r * size
            den += size
        for j in range(n_pairs):
            values[j].append(num[j] / den)
    out = []
    for j in range(n_pairs):
        v = np.asarray(values[j])
        out.append({"coupling": float(v.mean()), "repeat_min": float(v.min()), "repeat_max": float(v.max()),
                    "repeats": int(len(v))})
    return out


def image_swap_null_pairs(x, y, zx, zy, partitions, n_pcs: int, n_pairs: int, strata, permutations: int,
                          seed: int, observed, callback=None) -> list:
    rng = np.random.default_rng(seed)
    null = np.empty((permutations, n_pairs))
    for b in range(permutations):
        perm = K.within_strata_permutation(strata, rng)
        res = crossfit_pairs(x, y[perm], zx, zy[perm], partitions, n_pcs, n_pairs)
        null[b] = [r["coupling"] for r in res]
        if callback is not None and (b + 1) % max(1, permutations // 10) == 0:
            callback(b + 1, permutations)
    movable = int(sum(1 for level in np.unique(strata) if np.sum(strata == level) >= 2))
    out = []
    for j in range(n_pairs):
        col = null[:, j]
        exceed = int(np.sum(col >= observed[j]))
        out.append({"permutations": int(permutations), "p_value": float((1 + exceed) / (permutations + 1)),
                    "null_mean": float(col.mean()), "null_sd": float(col.std(ddof=1)),
                    "null_q50": float(np.quantile(col, 0.50)), "null_q95": float(np.quantile(col, 0.95)),
                    "null_q99": float(np.quantile(col, 0.99)), "swap_strata_with_two_or_more": movable})
    return out


def bootstrap_pairs(x, y, zx, zy, n_pcs: int, n_pairs: int, strata, frozen_scores, frozen_wx, draws: int, seed: int,
                    minimum_valid_fraction: float, callback=None) -> list:
    """D2R bootstrap stability for every pair, pairs matched by rank. Does not raise on too few valid draws."""
    rng = np.random.default_rng(seed)
    score_corr = [[] for _ in range(n_pairs)]
    cosines = [[] for _ in range(n_pairs)]
    rhos = [[] for _ in range(n_pairs)]
    invalid = [0] * n_pairs
    for b in range(draws):
        idx = K.stratified_bootstrap(strata, rng)
        try:
            fits = fit_axis_pairs(x[idx], y[idx], zx[idx], zy[idx], n_pcs, n_pairs)
        except (K.ContractError, np.linalg.LinAlgError):
            for j in range(n_pairs):
                invalid[j] += 1
            continue
        for j, fit in enumerate(fits):
            s = K.blood_scores(fit, x, zx)
            r = K.pearson(s, frozen_scores[j])
            if not np.isfinite(r):
                invalid[j] += 1
                continue
            score_corr[j].append(abs(r))
            cosines[j].append(abs(float(fit.wx @ frozen_wx[j]) /
                                  (np.linalg.norm(fit.wx) * np.linalg.norm(frozen_wx[j]))))
            rhos[j].append(fit.rho)
        if callback is not None and (b + 1) % max(1, draws // 10) == 0:
            callback(b + 1, draws)
    out = []
    for j in range(n_pairs):
        valid = len(score_corr[j])
        item = {"draws": int(draws), "valid_draws": int(valid), "invalid_draws": int(invalid[j]),
                "enough_valid_draws": bool(valid >= minimum_valid_fraction * draws)}
        if valid >= 3:
            sc = np.asarray(score_corr[j])
            co = np.asarray(cosines[j])
            rh = np.asarray(rhos[j])
            item.update({
                "score_correlation_median": float(np.median(sc)),
                "score_correlation_q05": float(np.quantile(sc, 0.05)),
                "score_correlation_q95": float(np.quantile(sc, 0.95)),
                "fraction_score_correlation_at_least_0_80": float(np.mean(sc >= 0.80)),
                "direction_cosine_median": float(np.median(co)),
                "direction_cosine_q05": float(np.quantile(co, 0.05)),
                "insample_canonical_correlation_q05": float(np.quantile(rh, 0.05)),
                "insample_canonical_correlation_q50": float(np.median(rh)),
                "insample_canonical_correlation_q95": float(np.quantile(rh, 0.95)),
            })
        else:
            item["score_correlation_median"] = 0.0
        out.append(item)
    return out


# Survey-weighted least squares
def survey_wls(y, x, weight, design_index, design: S.Design) -> S.FitResult:
    """Weighted least squares with a Taylor linearized (Binder) design variance.

    The influence of person i on the coefficients is (X'WX)^-1 x_i w_i e_i.
    Influence totals are summed within PSUs and their with-replacement variance
    within strata is taken by ``d2r_survey.design_meat``, the D2R rule.
    """
    y = np.asarray(y, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    n, p = x.shape
    require(y.shape == w.shape == (n,), "f6x_wls_shapes")
    require(np.isfinite(y).all() and np.isfinite(x).all() and np.isfinite(w).all() and (w > 0).all(),
            "f6x_wls_nonfinite")
    require(n > p + 10, "f6x_wls_too_few_rows")
    wn = w / w.mean()
    xtwx = (x * wn[:, None]).T @ x
    sv = np.linalg.svd(xtwx, compute_uv=False)
    require(sv[-1] > 1e-10 * sv[0], "f6x_wls_singular_design")
    inv = np.linalg.inv(xtwx)
    beta = inv @ (x.T @ (wn * y))
    resid = y - x @ beta
    meat = S.design_meat((wn * resid)[:, None] * x, design_index, design)
    cov = inv @ meat @ inv
    require(np.isfinite(cov).all() and np.isfinite(beta).all(), "f6x_wls_nonfinite_fit")
    return S.FitResult(beta, cov, design.df, True, 1)


def linear_summary(fit: S.FitResult, column: int, native_scale: float | None = None) -> dict:
    b = float(fit.beta[column])
    se = math.sqrt(float(fit.cov[column, column]))
    q = float(student_t.ppf(0.975, fit.df))
    tstat = b / se if se > 0 else math.nan
    p = float(2 * student_t.sf(abs(tstat), fit.df)) if np.isfinite(tstat) else math.nan
    out = {"estimate": round(b, 5), "ci95_low": round(b - q * se, 5), "ci95_high": round(b + q * se, 5),
           "se": round(se, 6), "p_value": float(f"{p:.3g}") if np.isfinite(p) else None, "design_df": int(fit.df)}
    if native_scale is not None and np.isfinite(native_scale):
        out["estimate_native"] = round(b * native_scale, 4)
        out["ci95_native"] = [round((b - q * se) * native_scale, 4), round((b + q * se) * native_scale, 4)]
    return out


# Small weighted helpers
def weighted_mean_sd(x, w) -> tuple[float, float]:
    """Population-form weighted mean and SD, the knm_kernel.wmean_sd convention."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    keep = (w > 0) & np.isfinite(x)
    require(keep.sum() >= 3, "f6x_weighted_moments_support")
    wk, xk = w[keep], x[keep]
    mu = float(np.sum(wk * xk) / np.sum(wk))
    var = float(np.sum(wk * (xk - mu) ** 2) / np.sum(wk))
    require(var > 0, "f6x_weighted_sd_zero")
    return mu, math.sqrt(var)


def weighted_quantile(x, w, q) -> float:
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    keep = np.isfinite(x) & (w > 0)
    require(keep.sum() >= 3, "f6x_weighted_quantile_support")
    order = np.argsort(x[keep], kind="stable")
    xs = x[keep][order]
    ws = w[keep][order]
    cum = (np.cumsum(ws) - 0.5 * ws) / ws.sum()
    return float(np.interp(q, cum, xs))


def floor20(n) -> int | None:
    return K.floor20(n)
