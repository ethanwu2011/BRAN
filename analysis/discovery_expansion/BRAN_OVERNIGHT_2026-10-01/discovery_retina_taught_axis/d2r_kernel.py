"""Stage A kernel for the retina-taught blood axis (Figure 6 design D2R).

This module does no file, checkpoint or network I/O. Functions take in-memory
arrays and return either fitted objects or aggregate summaries. Fitted objects
refuse pickling and have opaque reprs.

Stage A learns one canonical direction on outer-fold-0 held-out AI-READI pairs.
The blood block is the clinical-only route (19 fields plus typed age), state
slices shared [0, 64) and clinical-associated [128, 192). The eye block is the
retina-only route (typed age), state slices shared [0, 64) and
retinal-associated [64, 128). Both blocks are residualized on a natural cubic
age spline and site (the eye block also on device composition and image
quality covariates), reduced to the top whitened principal components, and the
first canonical pair is taken.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

ERROR = "d2r_kernel_contract_failed"

BLOOD_SLICES = ((0, 64), (128, 192))
EYE_SLICES = ((0, 64), (64, 128))
STATE_WIDTH = 192
BLOCK_WIDTH = 128
BLOOD_FIELDS = (
    "hct", "hemoglobin", "mch", "mchc", "mcv", "plt", "rbc", "rdw", "wbc",
    "albumin", "bilirubin_total", "bun", "carbon_dioxide_total", "chloride",
    "creatinine", "glucose", "potassium", "protein_total", "sodium",
)
DEFERRED_FIELDS = ("alt_got", "ast_got")
# Lower floors for the log transform used only by the raw-input comparator and
# descriptive loadings. Values are original units. They never touch the state.
LOG_FLOORS = {
    "hct": 1.0, "hemoglobin": 0.5, "mch": 1.0, "mchc": 1.0, "mcv": 1.0,
    "plt": 1.0, "rbc": 0.05, "rdw": 1.0, "wbc": 0.1, "albumin": 0.1,
    "bilirubin_total": 0.05, "bun": 0.5, "carbon_dioxide_total": 1.0,
    "chloride": 1.0, "creatinine": 0.05, "glucose": 5.0, "potassium": 0.5,
    "protein_total": 0.5, "sodium": 1.0,
}
AGE_BOUNDARY = (40.0, 85.0)
AGE_INTERIOR = (50.0, 60.0, 70.0)


class ContractError(ValueError):
    """Error raised when a kernel input check fails. The message is a short code."""


def require(ok: bool, code: str = ERROR) -> None:
    if not ok:
        raise ContractError(code)


def block_indices(slices) -> np.ndarray:
    return np.concatenate([np.arange(a, b) for a, b in slices])


BLOOD_INDEX = block_indices(BLOOD_SLICES)
EYE_INDEX = block_indices(EYE_SLICES)


# Natural cubic spline (truncated power form, Hastie, Tibshirani and Friedman
# 2009, equations 5.4 and 5.5). Ages are scaled to decades for conditioning.
def natural_spline_basis(x, boundary=AGE_BOUNDARY, interior=AGE_INTERIOR) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 1 and np.isfinite(x).all(), "d2r_age_spline_input_invalid")
    knots = np.asarray((boundary[0], *interior, boundary[1]), dtype=np.float64) / 10.0
    require(np.all(np.diff(knots) > 0), "d2r_age_spline_knots_invalid")
    t = x / 10.0
    last = knots[-1]

    def d(k):
        return (np.clip(t - knots[k], 0, None) ** 3 - np.clip(t - last, 0, None) ** 3) / (last - knots[k])

    columns = [t - knots[0]]
    big_k = len(knots)
    for k in range(big_k - 2):
        columns.append(d(k) - d(big_k - 2))
    return np.column_stack(columns)


def site_dummies(site_codes, levels) -> np.ndarray:
    site_codes = np.asarray(site_codes)
    require(site_codes.ndim == 1 and len(levels) >= 1 and len(set(levels)) == len(levels),
            "d2r_site_levels_invalid")
    require(np.isin(site_codes, np.asarray(levels)).all(), "d2r_site_code_unknown")
    return np.column_stack([(site_codes == level).astype(np.float64) for level in levels[1:]]) \
        if len(levels) > 1 else np.zeros((len(site_codes), 0))


def nuisance_design(age, site_codes, site_levels, extra=None) -> np.ndarray:
    age = np.asarray(age, dtype=np.float64)
    parts = [np.ones((len(age), 1)), natural_spline_basis(age), site_dummies(site_codes, site_levels)]
    if extra is not None:
        extra = np.asarray(extra, dtype=np.float64)
        require(extra.ndim == 2 and len(extra) == len(age) and np.isfinite(extra).all(),
                "d2r_extra_nuisance_invalid")
        parts.append(extra)
    design = np.column_stack(parts)
    require(np.isfinite(design).all(), "d2r_nuisance_design_nonfinite")
    return design


# Axis fitting
@dataclass(frozen=True, repr=False)
class AxisFit:
    bx: np.ndarray
    by: np.ndarray
    mx: np.ndarray
    my: np.ndarray
    wx: np.ndarray
    wy: np.ndarray
    rho: float
    explained_x: float
    explained_y: float

    def __repr__(self):
        return "<PrivateD2RAxisFit>"

    def __reduce__(self):
        raise TypeError("d2r_private_fit_not_serialisable")


def _whiten(residual: np.ndarray, n_pcs: int):
    """Top principal axes of a centered block scaled to unit variance.

    Uses the symmetric eigendecomposition of the sample covariance, which is
    equivalent to the SVD of the centered block and faster for wide blocks.
    """
    n, p = residual.shape
    require(p >= n_pcs and n > n_pcs, "d2r_too_few_components")
    cov = residual.T @ residual / (n - 1)
    lam_all, vec = np.linalg.eigh(cov)
    order = np.argsort(lam_all)[::-1]
    lam = lam_all[order[:n_pcs]]
    vec = vec[:, order[:n_pcs]]
    require(np.all(np.isfinite(lam)) and lam[-1] > 1e-12 * max(lam[0], 1e-300), "d2r_degenerate_components")
    total = float(np.trace(cov))
    explained = float(np.sum(lam) / total) if total > 0 else math.nan
    return vec / np.sqrt(lam), explained


def fit_axis(x, y, zx, zy, n_pcs: int) -> AxisFit:
    """Residualize, whiten to ``n_pcs`` PCs, return the first canonical pair."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    zx = np.asarray(zx, dtype=np.float64)
    zy = np.asarray(zy, dtype=np.float64)
    n = len(x)
    require(x.ndim == y.ndim == zx.ndim == zy.ndim == 2 and len(y) == len(zx) == len(zy) == n,
            "d2r_axis_shapes_invalid")
    require(type(n_pcs) is int and 1 <= n_pcs <= min(x.shape[1], y.shape[1]), "d2r_n_pcs_invalid")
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
    wxm, ex = _whiten(rx, n_pcs)
    wym, ey = _whiten(ry, n_pcs)
    xw = rx @ wxm
    yw = ry @ wym
    cross = xw.T @ yw / (n - 1)
    u, s, vt = np.linalg.svd(cross)
    a = u[:, 0]
    b = vt[0]
    wx = wxm @ a
    wy = wym @ b
    # Deterministic joint sign (orientation is fixed later by study group).
    pivot = int(np.argmax(np.abs(wx)))
    if wx[pivot] < 0:
        wx, wy = -wx, -wy
    require(np.isfinite(wx).all() and np.isfinite(wy).all() and np.isfinite(s[0]), "d2r_axis_nonfinite")
    return AxisFit(bx, by, mx, my, wx, wy, float(s[0]), ex, ey)


def blood_scores(fit: AxisFit, x, zx) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - np.asarray(zx) @ fit.bx - fit.mx) @ fit.wx


def eye_scores(fit: AxisFit, y, zy) -> np.ndarray:
    return (np.asarray(y, dtype=np.float64) - np.asarray(zy) @ fit.by - fit.my) @ fit.wy


def pearson(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    require(a.shape == b.shape and a.ndim == 1 and len(a) >= 3, "d2r_correlation_shape")
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / den) if den > 0 else math.nan


def spearman(a, b) -> float:
    from scipy.stats import rankdata
    return pearson(rankdata(a), rankdata(b))


# Cross-fitting, image-swap null and bootstrap stability
def stratified_partitions(strata, folds: int, repeats: int, seed: int) -> np.ndarray:
    """Return ``repeats`` x n inner-fold labels balanced within strata."""
    strata = np.asarray(strata)
    rng = np.random.default_rng(seed)
    out = np.empty((repeats, len(strata)), dtype=np.int64)
    for r in range(repeats):
        labels = np.empty(len(strata), dtype=np.int64)
        offset = int(rng.integers(folds))
        for level in np.unique(strata):
            rows = np.flatnonzero(strata == level)
            rows = rows[rng.permutation(len(rows))]
            labels[rows] = (np.arange(len(rows)) + offset) % folds
            offset = (offset + len(rows)) % folds
        out[r] = labels
    require(all(len(np.unique(row)) == folds for row in out), "d2r_partition_degenerate")
    return out


def crossfit_coupling(x, y, zx, zy, partitions, n_pcs: int) -> dict:
    """Mean over repeats of the size-weighted held-out canonical correlation."""
    values = []
    for labels in partitions:
        num = 0.0
        den = 0
        for k in np.unique(labels):
            test = labels == k
            train = ~test
            fit = fit_axis(x[train], y[train], zx[train], zy[train], n_pcs)
            r = pearson(blood_scores(fit, x[test], zx[test]), eye_scores(fit, y[test], zy[test]))
            require(np.isfinite(r), "d2r_crossfit_nonfinite")
            num += r * int(test.sum())
            den += int(test.sum())
        values.append(num / den)
    values = np.asarray(values)
    return {"coupling": float(values.mean()), "repeat_min": float(values.min()),
            "repeat_max": float(values.max()), "repeats": int(len(values))}


def swap_strata(site_codes, age, band_width: float, band_start: float) -> np.ndarray:
    age = np.asarray(age, dtype=np.float64)
    band = np.floor((np.maximum(age, band_start) - band_start) / band_width).astype(np.int64)
    sites = np.asarray(site_codes)
    _, site_index = np.unique(sites, return_inverse=True)
    return site_index * 1000 + band


def within_strata_permutation(strata, rng) -> np.ndarray:
    strata = np.asarray(strata)
    perm = np.arange(len(strata))
    for level in np.unique(strata):
        rows = np.flatnonzero(strata == level)
        if len(rows) >= 2:
            perm[rows] = rows[rng.permutation(len(rows))]
    return perm


def image_swap_null(x, y, zx, zy, partitions, n_pcs, strata, permutations: int, seed: int,
                    observed: float, callback=None) -> dict:
    rng = np.random.default_rng(seed)
    null = np.empty(permutations)
    for b in range(permutations):
        perm = within_strata_permutation(strata, rng)
        null[b] = crossfit_coupling(x, y[perm], zx, zy[perm], partitions, n_pcs)["coupling"]
        if callback is not None and (b + 1) % max(1, permutations // 10) == 0:
            callback(b + 1, permutations)
    exceed = int(np.sum(null >= observed))
    movable = int(sum(1 for level in np.unique(strata) if np.sum(strata == level) >= 2))
    return {
        "permutations": int(permutations),
        "p_value": float((1 + exceed) / (permutations + 1)),
        "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)),
        "null_q50": float(np.quantile(null, 0.50)), "null_q95": float(np.quantile(null, 0.95)),
        "null_q99": float(np.quantile(null, 0.99)),
        "swap_strata_with_two_or_more": movable,
    }


def stratified_bootstrap(strata, rng) -> np.ndarray:
    strata = np.asarray(strata)
    parts = []
    for level in np.unique(strata):
        rows = np.flatnonzero(strata == level)
        parts.append(rows[rng.integers(0, len(rows), len(rows))])
    return np.concatenate(parts)


def bootstrap_stability(x, y, zx, zy, n_pcs, strata, frozen_score, frozen_wx, draws: int, seed: int,
                        minimum_valid_fraction: float, callback=None) -> dict:
    rng = np.random.default_rng(seed)
    score_corr = []
    cosines = []
    rhos = []
    invalid = 0
    for b in range(draws):
        idx = stratified_bootstrap(strata, rng)
        try:
            fit = fit_axis(x[idx], y[idx], zx[idx], zy[idx], n_pcs)
        except (ContractError, np.linalg.LinAlgError):
            invalid += 1
            continue
        s = blood_scores(fit, x, zx)
        r = pearson(s, frozen_score)
        if not np.isfinite(r):
            invalid += 1
            continue
        score_corr.append(abs(r))
        cosines.append(abs(float(fit.wx @ frozen_wx) / (np.linalg.norm(fit.wx) * np.linalg.norm(frozen_wx))))
        rhos.append(fit.rho)
        if callback is not None and (b + 1) % max(1, draws // 10) == 0:
            callback(b + 1, draws)
    valid = len(score_corr)
    require(valid >= minimum_valid_fraction * draws, "d2r_bootstrap_too_many_invalid_draws")
    sc = np.asarray(score_corr)
    co = np.asarray(cosines)
    rh = np.asarray(rhos)
    return {
        "draws": int(draws), "valid_draws": int(valid), "invalid_draws": int(invalid),
        "score_correlation_median": float(np.median(sc)),
        "score_correlation_q05": float(np.quantile(sc, 0.05)),
        "score_correlation_q95": float(np.quantile(sc, 0.95)),
        "fraction_score_correlation_at_least_0_80": float(np.mean(sc >= 0.80)),
        "direction_cosine_median": float(np.median(co)),
        "direction_cosine_q05": float(np.quantile(co, 0.05)),
        "insample_canonical_correlation_q05": float(np.quantile(rh, 0.05)),
        "insample_canonical_correlation_q50": float(np.median(rh)),
        "insample_canonical_correlation_q95": float(np.quantile(rh, 0.95)),
    }


# Fixed axis
@dataclass(frozen=True, repr=False)
class FrozenAxis:
    bx: np.ndarray
    mx: np.ndarray
    wx: np.ndarray
    site_levels: tuple
    site_mean_dummies: np.ndarray
    sign: int
    sha256: str
    reference_sd: float
    reference_q01: float
    reference_q99: float
    reference_iqr: float

    def __repr__(self):
        return "<PrivateD2RFrozenAxis>"

    def __reduce__(self):
        raise TypeError("d2r_private_fit_not_serialisable")


def frozen_design(age, site_mean_dummies) -> np.ndarray:
    """Nuisance design used to apply the fixed axis without a site label."""
    age = np.asarray(age, dtype=np.float64)
    spline = natural_spline_basis(age)
    sites = np.broadcast_to(np.asarray(site_mean_dummies, dtype=np.float64), (len(age), len(site_mean_dummies)))
    return np.column_stack([np.ones((len(age), 1)), spline, sites])


def axis_digest(bx, mx, wx, site_levels, site_mean_dummies, sign, label) -> str:
    h = hashlib.sha256()
    meta = {"label": label, "blood_slices": BLOOD_SLICES, "fields": BLOOD_FIELDS,
            "age_boundary": AGE_BOUNDARY, "age_interior": AGE_INTERIOR,
            "site_levels": [str(s) for s in site_levels], "sign": int(sign)}
    h.update(json.dumps(meta, sort_keys=True).encode())
    for arr in (bx, mx, wx, site_mean_dummies):
        a = np.ascontiguousarray(np.asarray(arr, dtype=np.float64))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def freeze_axis(fit: AxisFit, sign: int, site_levels, site_codes, x, age, label: str) -> FrozenAxis:
    require(sign in (-1, 1), "d2r_orientation_invalid")
    dummies = site_dummies(site_codes, site_levels)
    means = dummies.mean(axis=0) if dummies.shape[1] else np.zeros(0)
    # Blood nuisance design order is [1, spline, site dummies]. The fixed
    # functional keeps those coefficients and replaces site by its mean.
    bx = fit.bx
    require(bx.shape[0] == 1 + natural_spline_basis(np.asarray([50.0])).shape[1] + len(means),
            "d2r_blood_nuisance_layout_changed")
    wx = fit.wx * sign
    digest = axis_digest(bx, fit.mx, wx, site_levels, means, sign, label)
    tmp = FrozenAxis(bx, fit.mx, wx, tuple(site_levels), means, sign, digest, 1.0, 0.0, 0.0, 0.0)
    s = apply_frozen(tmp, x, age)
    q01, q25, q75, q99 = np.quantile(s, (0.01, 0.25, 0.75, 0.99))
    sd = float(np.std(s, ddof=1))
    require(np.isfinite(sd) and sd > 0, "d2r_frozen_score_degenerate")
    return FrozenAxis(bx, fit.mx, wx, tuple(site_levels), means, sign, digest, sd, float(q01), float(q99),
                      float(q75 - q25))


def apply_frozen(axis: FrozenAxis, x, age) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] == len(axis.mx) and np.isfinite(x).all(), "d2r_apply_input_invalid")
    z = frozen_design(age, axis.site_mean_dummies)
    return (x - z @ axis.bx - axis.mx) @ axis.wx


# Raw-input comparator helpers (descriptive and comparator arm only)
def log_labs(values21, observed21, field_order) -> tuple[np.ndarray, np.ndarray]:
    """Return log original-unit values for the 19 blood fields with NaN missing."""
    values21 = np.asarray(values21, dtype=np.float64)
    observed21 = np.asarray(observed21, dtype=bool)
    require(values21.shape == observed21.shape and values21.shape[1] == len(field_order), "d2r_labs_shape")
    cols = [list(field_order).index(f) for f in BLOOD_FIELDS]
    v = values21[:, cols]
    o = observed21[:, cols] & np.isfinite(v)
    floors = np.asarray([LOG_FLOORS[f] for f in BLOOD_FIELDS])
    out = np.full(v.shape, np.nan)
    out[o] = np.log(np.maximum(v, floors[None, :]))[o]
    return out, o


@dataclass(frozen=True, repr=False)
class RawScaler:
    center: np.ndarray
    scale: np.ndarray

    def __repr__(self):
        return "<PrivateD2RRawScaler>"

    def __reduce__(self):
        raise TypeError("d2r_private_fit_not_serialisable")


def fit_raw_scaler(logv, observed) -> RawScaler:
    center = np.zeros(logv.shape[1])
    scale = np.ones(logv.shape[1])
    for j in range(logv.shape[1]):
        v = logv[observed[:, j], j]
        require(len(v) >= 20, "d2r_raw_field_support")
        q25, q50, q75 = np.quantile(v, (0.25, 0.5, 0.75))
        center[j] = q50
        scale[j] = max(q75 - q25, 1e-6)
    return RawScaler(center, scale)


def apply_raw_scaler(scaler: RawScaler, logv, observed) -> np.ndarray:
    z = (np.nan_to_num(logv, nan=0.0) - scaler.center) / scaler.scale
    z[~observed] = 0.0
    return z


def weighted_corr(a, b, w) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    keep = np.isfinite(a) & np.isfinite(b) & (w > 0)
    if keep.sum() < 20:
        return math.nan
    a, b, w = a[keep], b[keep], w[keep] / w[keep].sum()
    ma, mb = float(w @ a), float(w @ b)
    va, vb = float(w @ (a - ma) ** 2), float(w @ (b - mb) ** 2)
    return float(w @ ((a - ma) * (b - mb)) / math.sqrt(va * vb)) if va > 0 and vb > 0 else math.nan


def weighted_sd(a, w) -> float:
    a = np.asarray(a, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    require(a.shape == w.shape and np.isfinite(a).all() and (w > 0).all(), "d2r_weighted_sd_input")
    w = w / w.sum()
    m = float(w @ a)
    return math.sqrt(float(w @ (a - m) ** 2))


def weighted_mean(a, w) -> float:
    w = np.asarray(w, dtype=np.float64)
    return float(np.asarray(a, dtype=np.float64) @ (w / w.sum()))


def field_loadings(score, logv, observed, weights=None) -> dict:
    out = {}
    w = np.ones(len(score)) if weights is None else np.asarray(weights, dtype=np.float64)
    for j, name in enumerate(BLOOD_FIELDS):
        keep = observed[:, j]
        r = weighted_corr(score[keep], logv[keep, j], w[keep]) if keep.sum() >= 20 else math.nan
        out[name] = None if not np.isfinite(r) else round(float(r), 3)
    return out


def spread_summary(axis: FrozenAxis, score, weights) -> dict:
    sd = weighted_sd(score, weights)
    w = np.asarray(weights, dtype=np.float64)
    outside = float(np.sum(w * ((score < axis.reference_q01) | (score > axis.reference_q99))) / np.sum(w))
    return {"sd_ratio_to_aireadi": float(sd / axis.reference_sd),
            "weighted_fraction_outside_aireadi_central_98": outside}


def floor20(n) -> int | None:
    n = int(n)
    return n // 20 * 20 if n >= 20 else None
