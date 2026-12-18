"""Statistical kernel for the KNHANES modality association study.

This module does no file, network or checkpoint I/O. ``evaluate`` takes
in-memory block frames and R7 states from the trained encoder and returns
aggregates. Per-person exposures, states, fitted transforms and bootstrap
draws stay inside the call.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np
from sklearn.covariance import LedoitWolf

import bran_community_retinal_c3 as c3_stats
import knm_protocol as P

LAB_NAMES = P.LAB_FIELDS
_LOG_COLUMNS = np.asarray([f in P.RAW_LOG_FIELDS for f in LAB_NAMES], dtype=bool)
GLUCOSE_COLUMN = LAB_NAMES.index(P.GLUCOSE_FIELD)


class KernelError(ValueError):
    pass


def fail(message: str) -> None:
    raise KernelError(message)


# Small numerical helpers.

def reference_design(age: np.ndarray, female: np.ndarray) -> np.ndarray:
    a = (np.asarray(age, float) - 60.0) / 10.0
    f = np.asarray(female, float)
    return np.column_stack((np.ones_like(a), a, a * a, f, f * a))


def covariates(age, female, year, year_levels) -> np.ndarray:
    base = reference_design(age, female)
    extra = [(np.asarray(year) == lv).astype(float) for lv in year_levels[1:]]
    return np.column_stack([base] + extra) if extra else base


def wls(y: np.ndarray, X: np.ndarray, w: np.ndarray):
    keep = (w > 0) & np.isfinite(y) & np.isfinite(X).all(1)
    if keep.sum() <= X.shape[1] + 2:
        return None
    sw = np.sqrt(w[keep])
    A = X[keep] * sw[:, None]
    b = y[keep] * sw
    coef, _, rank, sv = np.linalg.lstsq(A, b, rcond=None)
    if rank < X.shape[1] or not np.isfinite(coef).all():
        return None
    if sv[-1] <= 1e-10 * sv[0]:
        return None
    return coef


def weighted_r2(y, X, w):
    coef = wls(y, X, w)
    if coef is None:
        return None
    keep = (w > 0) & np.isfinite(y) & np.isfinite(X).all(1)
    yk, wk = y[keep], w[keep]
    resid = yk - X[keep] @ coef
    ybar = np.sum(wk * yk) / np.sum(wk)
    tss = np.sum(wk * (yk - ybar) ** 2)
    if tss <= 0:
        return None
    return float(1.0 - np.sum(wk * resid ** 2) / tss)


def wmean_sd(x, w):
    keep = (w > 0) & np.isfinite(x)
    if keep.sum() < 3:
        return None, None
    wk, xk = w[keep], x[keep]
    mu = float(np.sum(wk * xk) / np.sum(wk))
    var = float(np.sum(wk * (xk - mu) ** 2) / np.sum(wk))
    if not var > 0:
        return mu, None
    return mu, math.sqrt(var)


def _sign_fix(axes: np.ndarray) -> np.ndarray:
    out = axes.copy()
    for j in range(out.shape[0]):
        k = int(np.argmax(np.abs(out[j])))
        if out[j, k] < 0:
            out[j] = -out[j]
    return out


def align_axes(original: np.ndarray, refit: np.ndarray):
    """Match refit axes to original axes by permutation and sign."""
    cos = original @ refit.T
    best, best_perm = -1.0, None
    for perm in permutations(range(refit.shape[0]), original.shape[0]):
        total = sum(abs(cos[i, p]) for i, p in enumerate(perm))
        if total > best:
            best, best_perm = total, perm
    aligned = np.vstack([refit[p] * (1.0 if cos[i, p] >= 0 else -1.0) for i, p in enumerate(best_perm)])
    abs_cos = np.asarray([abs(cos[i, p]) for i, p in enumerate(best_perm)])
    return aligned, abs_cos, tuple(best_perm) == tuple(range(original.shape[0]))


def _top_axes(matrix: np.ndarray, n_axes: int = 3):
    center = matrix.mean(0)
    _, _, vt = np.linalg.svd(matrix - center, full_matrices=False)
    return center, _sign_fix(vt[:n_axes])


# Exposure transforms (outcome blind).

@dataclass(frozen=True, repr=False)
class StateTransform:
    mean: np.ndarray
    scale: np.ndarray
    keep: np.ndarray
    center: np.ndarray
    components: np.ndarray
    ref_coef: np.ndarray
    precision: np.ndarray
    shared_center: np.ndarray
    shared_axes: np.ndarray
    explained: float

    def __repr__(self):
        return '<StateTransform>'

    @property
    def k(self) -> int:
        return int(self.components.shape[0])

    def distance(self, state, age, female):
        z = (state[:, self.keep] - self.mean[self.keep]) / self.scale[self.keep]
        coords = (z - self.center) @ self.components.T
        resid = coords - reference_design(age, female) @ self.ref_coef
        d2 = np.einsum('ij,jk,ik->i', resid, self.precision, resid)
        return 0.5 * np.log(np.maximum(d2, 1e-12))

    def shared(self, state):
        lo, hi = P.SHARED_SLICE
        return (state[:, lo:hi] - self.shared_center) @ self.shared_axes.T


def fit_state_transform(state, age, female, healthy, rows=None, reference_axes=None):
    idx = np.arange(state.shape[0]) if rows is None else np.asarray(rows)
    h = idx[healthy[idx]]
    if h.size < 20:
        fail('state_transform_reference_too_small')
    H = np.asarray(state[h], dtype=np.float64)
    mean = H.mean(0)
    scale = H.std(0)
    keep = scale > 1e-8
    if keep.sum() < 3:
        fail('state_transform_degenerate')
    scale = np.where(keep, scale, 1.0)
    Z = (H[:, keep] - mean[keep]) / scale[keep]
    center = Z.mean(0)
    _, s, vt = np.linalg.svd(Z - center, full_matrices=False)
    var = s ** 2
    ratio = np.cumsum(var) / var.sum()
    k = int(min(P.STATE_TRANSFORM['pca_maximum_components'], len(ratio),
                np.searchsorted(ratio, P.STATE_TRANSFORM['pca_variance_target']) + 1))
    components = vt[:k]
    coords = (Z - center) @ components.T
    D = reference_design(age[h], female[h])
    coef, *_ = np.linalg.lstsq(D, coords, rcond=None)
    resid = coords - D @ coef
    precision = LedoitWolf(assume_centered=True).fit(resid).precision_
    lo, hi = P.SHARED_SLICE
    shared_center, axes = _top_axes(np.asarray(state[idx, lo:hi], dtype=np.float64))
    abs_cos, identity = None, None
    if reference_axes is not None:
        axes, abs_cos, identity = align_axes(reference_axes, axes)
    t = StateTransform(mean, scale, keep, center, components, coef, precision, shared_center, axes,
                       float(ratio[k - 1]))
    return t, abs_cos, identity


def raw_transform_values(labs13: np.ndarray) -> np.ndarray:
    x = np.asarray(labs13, dtype=np.float64).copy()
    x[:, _LOG_COLUMNS] = np.log(np.maximum(x[:, _LOG_COLUMNS], P.RAW_LOG_FLOOR))
    return x


@dataclass(frozen=True, repr=False)
class RawTransform:
    mean: np.ndarray
    scale: np.ndarray
    ref_coef: np.ndarray
    precision: np.ndarray
    pc_center: np.ndarray
    pc_axes: np.ndarray

    def __repr__(self):
        return '<RawTransform>'

    def z(self, labs13):
        x = raw_transform_values(labs13)
        z = (x - self.mean) / self.scale
        return np.where(np.isfinite(z), z, 0.0), np.isfinite(x)

    def distance(self, labs13, age, female):
        z, obs = self.z(labs13)
        resid = (z - reference_design(age, female) @ self.ref_coef) * obs
        d2 = np.einsum('ij,jk,ik->i', resid, self.precision, resid)
        return 0.5 * np.log(np.maximum(d2, 1e-12))

    def pcs(self, labs13):
        z, _ = self.z(labs13)
        return (z - self.pc_center) @ self.pc_axes.T


def fit_raw_transform(labs13, age, female, healthy, rows=None, reference_axes=None):
    idx = np.arange(labs13.shape[0]) if rows is None else np.asarray(rows)
    h = idx[healthy[idx]]
    x = raw_transform_values(labs13)
    H = x[h]
    mean = np.nanmean(H, 0)
    scale = np.nanstd(H, 0)
    if not (np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all()):
        fail('raw_transform_reference_degenerate')
    zh = (H - mean) / scale
    obs = np.isfinite(zh)
    D = reference_design(age[h], female[h])
    coef = np.zeros((D.shape[1], zh.shape[1]))
    for j in range(zh.shape[1]):
        o = obs[:, j]
        if o.sum() <= D.shape[1] + 2:
            fail('raw_transform_reference_column_too_small')
        coef[:, j], *_ = np.linalg.lstsq(D[o], zh[o, j], rcond=None)
    resid = np.where(obs, zh - D @ coef, 0.0)
    precision = LedoitWolf(assume_centered=True).fit(resid).precision_
    zall = (x[idx] - mean) / scale
    zall = np.where(np.isfinite(zall), zall, 0.0)
    pc_center, axes = _top_axes(zall)
    abs_cos, identity = None, None
    if reference_axes is not None:
        axes, abs_cos, identity = align_axes(reference_axes, axes)
    return RawTransform(mean, scale, coef, precision, pc_center, axes), abs_cos, identity


# Survey bootstrap (reuses the C3 resampling plan and replicates its draw).

def survey_plan(year, stratum, psu):
    """Build the C3 Rao-Wu plan over a concatenated design frame."""
    n = len(year)
    shim = SimpleNamespace(design_use=np.ones(n, dtype=bool), psu=np.asarray(psu, dtype='U'),
                           year=np.asarray(year), stratum=np.asarray(stratum, dtype='U'),
                           role=np.zeros(n, dtype=np.int8), weight=np.ones(n))
    try:
        return c3_stats._survey_plan(shim), shim
    except c3_stats.ContractError as exc:
        fail('survey_design_inadequate_' + str(exc))


def draw_counts(plan, rng: np.random.Generator):
    """Same random stream and multipliers as c3_stats._draw_weights.

    Returns integer PSU resample counts per row and the rescaled multipliers.
    """
    n_psu = len(plan.psu_labels)
    counts_by_psu = np.zeros(n_psu, dtype=np.int64)
    mult_by_psu = np.zeros(n_psu, dtype=float)
    for block in plan.blocks:
        m = len(block)
        sampled = rng.choice(block, size=m - 1, replace=True)
        counts = np.bincount(sampled, minlength=n_psu)
        counts_by_psu[block] = counts[block]
        mult_by_psu[block] = counts[block] * (m / (m - 1))
    row = plan.row_psu_index
    return counts_by_psu[row], mult_by_psu[row]


def floor20(n: int) -> dict:
    n = int(n)
    if n < 20:
        return {'n_floor20': 0, 'suppressed_below_20': True}
    return {'n_floor20': n // 20 * 20, 'suppressed_below_20': False}


# Modality data assembly.

@dataclass(frozen=True, repr=False)
class BlockSet:
    parts: tuple            # ((block name, row indices), ...)
    y: np.ndarray
    w: np.ndarray
    age: np.ndarray
    female: np.ndarray
    year: np.ndarray
    height: np.ndarray
    bmi: np.ndarray
    labs13: np.ndarray
    C: np.ndarray

    def __repr__(self):
        return '<BlockSet>'

    @property
    def n(self):
        return int(self.y.shape[0])


def _blockset(frames, modality, block_names, year_effects):
    parts, cols = [], {k: [] for k in ('y', 'w', 'age', 'female', 'year', 'height', 'bmi', 'labs13')}
    for b in block_names:
        f = frames[b]
        value, avail, weight = f.outcomes[modality]
        rows = np.flatnonzero(avail)
        parts.append((b, rows))
        cols['y'].append(value[rows]); cols['w'].append(weight[rows])
        cols['age'].append(f.age[rows]); cols['female'].append(f.female[rows])
        cols['year'].append(f.year[rows]); cols['height'].append(f.height[rows])
        cols['bmi'].append(f.bmi[rows]); cols['labs13'].append(f.labs13[rows])
    c = {k: np.concatenate(v) for k, v in cols.items()}
    levels = sorted(set(int(y) for y in c['year'])) if year_effects else [None]
    C = covariates(c['age'], c['female'], c['year'], levels if year_effects else [None])
    return BlockSet(tuple(parts), c['y'], c['w'], c['age'], c['female'], c['year'], c['height'],
                    c['bmi'], c['labs13'], C)


def _gather(per_block: Mapping[str, np.ndarray], bs: BlockSet):
    return np.concatenate([per_block[b][rows] for b, rows in bs.parts], axis=0)


# One evaluation of every statistic for given multipliers and transforms.

def _beta(y, X, w, col):
    coef = wls(y, X, w)
    return None if coef is None else float(coef[col])


def _r2inc(y, C, extra, w):
    keep = np.isfinite(extra).all(1) if extra.ndim == 2 else np.isfinite(extra)
    w2 = np.where(keep, w, 0.0)
    X = np.column_stack((C, extra))
    a = weighted_r2(y, X, w2)
    b = weighted_r2(y, C, w2)
    return None if a is None or b is None else a - b


def _anthro(bs: BlockSet, disc: BlockSet):
    out = []
    for name in ('height', 'bmi'):
        mu, sd = wmean_sd(getattr(disc, name), disc.w)
        v = getattr(bs, name)
        out.append((v - mu) / sd if sd else np.full_like(v, np.nan))
    return np.column_stack(out)


def modality_statistics(md, ex_d, ex_r, raw_d, raw_r, z_d, z_r, obs_d, obs_r, wd, wr, *, full=True):
    """Return a flat dict of scalar statistics for one modality."""
    d, r = md['disc'], md['rep']
    out: dict[str, float | None] = {}
    _, sdy_d = wmean_sd(d.y, wd)
    _, sdy_r = wmean_sd(r.y, wr)
    if not sdy_d or not sdy_r:
        return out
    cd, cr = d.C.shape[1], r.C.shape[1]
    yd, yr = d.y / sdy_d, r.y / sdy_r
    std_d, std_r = [], []
    if full:
        an_d, an_r = _anthro(d, d), _anthro(r, d)
        gl_d1 = (~obs_d[:, GLUCOSE_COLUMN]).astype(float)
        gl_r1 = (~obs_r[:, GLUCOSE_COLUMN]).astype(float)
    for j, e in enumerate(P.EXPOSURES):
        mu, sd = wmean_sd(ex_d[:, j], wd)
        if not sd:
            std_d.append(np.full(d.n, np.nan)); std_r.append(np.full(r.n, np.nan)); continue
        ed, er = (ex_d[:, j] - mu) / sd, (ex_r[:, j] - mu) / sd
        std_d.append(ed); std_r.append(er)
        out[f'{e}|disc|std'] = _beta(yd, np.column_stack((d.C, ed)), wd, cd)
        out[f'{e}|rep|std'] = _beta(yr, np.column_stack((r.C, er)), wr, cr)
        if out[f'{e}|disc|std'] is not None:
            out[f'{e}|disc|native'] = out[f'{e}|disc|std'] * sdy_d
        if out[f'{e}|rep|std'] is not None:
            out[f'{e}|rep|native'] = out[f'{e}|rep|std'] * sdy_r
        if not full:
            continue
        out[f'{e}|disc|anthro'] = _beta(yd, np.column_stack((d.C, ed, an_d)), wd, cd)
        out[f'{e}|rep|anthro'] = _beta(yr, np.column_stack((r.C, er, an_r)), wr, cr)
        out[f'{e}|disc|labadj'] = _beta(yd, np.column_stack((d.C, ed, z_d, gl_d1)), wd, cd)
        out[f'{e}|rep|labadj'] = _beta(yr, np.column_stack((r.C, er, z_r, gl_r1)), wr, cr)
        out[f'{e}|rep|r2inc'] = _r2inc(yr, r.C, er[:, None], wr)
    if not full:
        return out
    for j, e in enumerate(P.RAW_EXPOSURES):
        mu, sd = wmean_sd(raw_d[:, j], wd)
        if not sd:
            continue
        ed, er = (raw_d[:, j] - mu) / sd, (raw_r[:, j] - mu) / sd
        out[f'{e}|disc|std'] = _beta(yd, np.column_stack((d.C, ed)), wd, cd)
        out[f'{e}|rep|std'] = _beta(yr, np.column_stack((r.C, er)), wr, cr)
        out[f'{e}|rep|r2inc'] = _r2inc(yr, r.C, er[:, None], wr)
    Ed, Er = np.column_stack(std_d), np.column_stack(std_r)
    gl_d = (~obs_d[:, GLUCOSE_COLUMN]).astype(float)[:, None]
    gl_r = (~obs_r[:, GLUCOSE_COLUMN]).astype(float)[:, None]
    for tag, Fd, Fr in (('bran_joint', Ed, Er), ('raw_lab_model', np.column_stack((z_d, gl_d)),
                                                  np.column_stack((z_r, gl_r)))):
        coef = wls(yd, np.column_stack((d.C, Fd)), wd)
        if coef is None:
            continue
        gamma = coef[d.C.shape[1]:]
        out[f'{tag}|disc|r2inc'] = _r2inc(yd, d.C, Fd, wd)
        out[f'{tag}|rep|r2inc'] = _r2inc(yr, r.C, (Fr @ gamma)[:, None], wr)
    a, b = out.get('bran_joint|rep|r2inc'), out.get('raw_lab_model|rep|r2inc')
    if a is not None and b is not None:
        out['bran_joint_minus_raw_lab_model|rep|r2inc'] = a - b
    for j, lab in enumerate(LAB_NAMES):
        od, orr = obs_d[:, j], obs_r[:, j]
        mu, sd = wmean_sd(np.where(od, z_d[:, j], np.nan), wd)
        if not sd:
            continue
        ld = np.where(od, (z_d[:, j] - mu) / sd, np.nan)
        lr = np.where(orr, (z_r[:, j] - mu) / sd, np.nan)
        out[f'lab:{lab}|disc|std'] = _beta(yd, np.column_stack((d.C, ld)), np.where(od, wd, 0.0), cd)
        out[f'lab:{lab}|rep|std'] = _beta(yr, np.column_stack((r.C, lr)), np.where(orr, wr, 0.0), cr)
        out[f'lab:{lab}|rep|r2inc'] = _r2inc(yr, r.C, lr[:, None], wr)
    return out


def partial_correlations(md, ex_d, z_d, obs_d, wd):
    """Point-only discovery partial correlation of each exposure with each lab."""
    d = md['disc']
    result = {}
    for j, e in enumerate(P.EXPOSURES):
        coef = wls(ex_d[:, j], d.C, wd)
        if coef is None:
            continue
        re = ex_d[:, j] - d.C @ coef
        best_lab, best = None, 0.0
        for k, lab in enumerate(LAB_NAMES):
            wk = np.where(obs_d[:, k], wd, 0.0)
            c2 = wls(z_d[:, k], d.C, wk)
            if c2 is None:
                continue
            rl = z_d[:, k] - d.C @ c2
            sw = wk.sum()
            if sw <= 0:
                continue
            ce, cl = re - np.sum(wk * re) / sw, rl - np.sum(wk * rl) / sw
            den = math.sqrt(np.sum(wk * ce * ce) * np.sum(wk * cl * cl))
            if den <= 0:
                continue
            rho = float(np.sum(wk * ce * cl) / den)
            if abs(rho) > abs(best):
                best_lab, best = lab, rho
        result[e] = {'lab_with_largest_absolute_partial_correlation': best_lab,
                     'partial_correlation': round(best, 4)}
    return result


# Evaluation driver.

def _ci(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None, 0
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))], int(v.size)


def _se(values):
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    return (float(np.std(v, ddof=1)) if v.size > 2 else None), int(v.size)


def _p_from(point, se):
    if point is None or se is None or se <= 0:
        return None
    return float(math.erfc(abs(point / se) / math.sqrt(2.0)))


def _r(x, nd=5):
    return None if x is None else round(float(x), nd)


def _p3(x):
    return None if x is None else float(f'{float(x):.3g}')


def holm(pvalues: Mapping[str, float], alpha=0.05):
    keys = sorted(pvalues, key=lambda k: pvalues[k])
    m = len(keys)
    adjusted, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        adjusted[k] = running
    return adjusted


def evaluate(frames: Mapping[str, Any], states: Mapping[str, np.ndarray], *, draws: int,
             minimum_valid: int, seed: int, progress: Callable[[str], None] | None = None,
             only: tuple[str, ...] | None = None) -> dict:
    progress = progress or (lambda message: None)
    included = tuple(only) if only else tuple(P.MODALITIES)
    if not set(included) <= set(P.MODALITIES):
        fail('unknown_modality_requested')
    needed_keys = {P.MODALITIES[m]['transform'] for m in included}
    for name, f in frames.items():
        s = states[name]
        if s.shape != (f.n, P.STATE_DIM) or not np.isfinite(s).all():
            fail(f'state_shape_or_value_invalid_{name}')
    states = {k: np.asarray(v, dtype=np.float64) for k, v in states.items()}

    # Transforms on outcome-blind fit frames.
    transforms, raw_transforms, transform_info = {}, {}, {}
    for key, block in P.TRANSFORM_FRAMES.items():
        if key not in needed_keys:
            continue
        f = frames[block]
        n_healthy = int(f.healthy.sum())
        info = {'fit_block': block, 'fit_frame': floor20(f.n), 'healthy_reference': floor20(n_healthy)}
        if n_healthy < P.HEALTHY_REFERENCE['minimum_reference_people']:
            info['status'] = 'insufficient_reference'
            transform_info[key] = info
            continue
        t, _, _ = fit_state_transform(states[block], f.age, f.female, f.healthy)
        rt, _, _ = fit_raw_transform(f.labs13, f.age, f.female, f.healthy)
        transforms[key], raw_transforms[key] = t, rt
        info.update({'status': 'fitted', 'pca_components': t.k,
                     'pca_variance_explained': _r(t.explained, 4)})
        transform_info[key] = info

    modalities, mod_status = {}, {}
    for m in included:
        spec = P.MODALITIES[m]
        if spec['transform'] not in transforms:
            mod_status[m] = 'insufficient_reference'
            continue
        md = {'spec': spec,
              'disc': _blockset(frames, m, spec['discovery_blocks'], spec['discovery_year_effects']),
              'rep': _blockset(frames, m, spec['replication_blocks'], spec['replication_year_effects'])}
        minimum = P.SUPPORT['minimum_analysis_people_per_block']
        if md['disc'].n < minimum or md['rep'].n < minimum:
            mod_status[m] = 'insufficient_support'
        else:
            mod_status[m] = 'evaluated'
        modalities[m] = md
    progress('transforms_fitted')

    # Union design frame across all blocks for one coherent PSU draw.
    order = list(frames)
    offsets, start = {}, 0
    for b in order:
        offsets[b] = (start, start + frames[b].n); start += frames[b].n
    plan, _ = survey_plan(np.concatenate([frames[b].year for b in order]),
                          np.concatenate([frames[b].stratum for b in order]),
                          np.concatenate([frames[b].psu for b in order]))

    needed = sorted({(md['spec']['transform'], b) for m, md in modalities.items() if mod_status[m] == 'evaluated'
                     for b in md['spec']['discovery_blocks'] + md['spec']['replication_blocks']})

    def exposures_for(tset, rset, mult_by_block):
        per = {}
        for key, b in needed:
            if key in tset:
                t, rt = tset[key], rset[key]
                f = frames[b]
                z, obs = rt.z(f.labs13)
                per[(key, b)] = {
                    'bran': np.column_stack((t.distance(states[b], f.age, f.female), t.shared(states[b]))),
                    'raw': np.column_stack((rt.distance(f.labs13, f.age, f.female), rt.pcs(f.labs13))),
                    'z': z, 'obs': obs}
        return per

    def stats_for(per, mult_by_block, full):
        result = {}
        for m, md in modalities.items():
            if mod_status[m] != 'evaluated':
                continue
            key = md['spec']['transform']
            def g(kind, bs):
                return _gather({b: per[(key, b)][kind] for b, _ in bs.parts}, bs)
            wd = md['disc'].w * _gather(mult_by_block, md['disc'])
            wr = md['rep'].w * _gather(mult_by_block, md['rep'])
            result[m] = modality_statistics(md, g('bran', md['disc']), g('bran', md['rep']),
                                            g('raw', md['disc']), g('raw', md['rep']),
                                            g('z', md['disc']), g('z', md['rep']),
                                            g('obs', md['disc']), g('obs', md['rep']), wd, wr, full=full)
        return result

    ones = {b: np.ones(frames[b].n) for b in order}
    base = exposures_for(transforms, raw_transforms, ones)
    point = stats_for(base, ones, True)
    partial = {}
    outcome_summary = {}
    for m, md in modalities.items():
        if mod_status[m] != 'evaluated':
            continue
        key = md['spec']['transform']
        def g(kind, bs):
            return _gather({b: base[(key, b)][kind] for b, _ in bs.parts}, bs)
        partial[m] = partial_correlations(md, g('bran', md['disc']), g('z', md['disc']), g('obs', md['disc']),
                                          md['disc'].w)
        outcome_summary[m] = {}
        for role in ('disc', 'rep'):
            mu, sd = wmean_sd(md[role].y, md[role].w)
            outcome_summary[m][role] = {'weighted_mean': _r(mu, 4), 'weighted_sd': _r(sd, 4)}
    progress('point_estimates_done')

    rng = np.random.default_rng(seed)
    refit_draws = {m: [] for m in modalities}
    fixed_draws = {m: [] for m in modalities}
    axis_cos = {key: {'bran': [], 'raw': [], 'bran_identity': [], 'raw_identity': []} for key in transforms}
    report_every = max(1, draws // 10)
    for i in range(draws):
        counts, mult = draw_counts(plan, rng)
        mult_by_block = {b: mult[offsets[b][0]:offsets[b][1]] for b in order}
        counts_by_block = {b: counts[offsets[b][0]:offsets[b][1]] for b in order}
        fixed = stats_for(base, mult_by_block, False)
        for m in fixed:
            fixed_draws[m].append(fixed[m])
        refit_t, refit_rt, ok, pending = {}, {}, True, []
        for key, block in P.TRANSFORM_FRAMES.items():
            if key not in transforms:
                continue
            f = frames[block]
            rows = np.repeat(np.arange(f.n), counts_by_block[block])
            try:
                t, cb, ib = fit_state_transform(states[block], f.age, f.female, f.healthy, rows,
                                                reference_axes=transforms[key].shared_axes)
                rt, cr, ir = fit_raw_transform(f.labs13, f.age, f.female, f.healthy, rows,
                                               reference_axes=raw_transforms[key].pc_axes)
            except (KernelError, np.linalg.LinAlgError, ValueError):
                ok = False
                break
            refit_t[key], refit_rt[key] = t, rt
            pending.append((key, cb, ib, cr, ir))
        if ok:
            for key, cb, ib, cr, ir in pending:
                axis_cos[key]['bran'].append(cb); axis_cos[key]['raw'].append(cr)
                axis_cos[key]['bran_identity'].append(ib); axis_cos[key]['raw_identity'].append(ir)
            refit = stats_for(exposures_for(refit_t, refit_rt, mult_by_block), mult_by_block, True)
            for m in refit:
                refit_draws[m].append(refit[m])
        if (i + 1) % report_every == 0:
            progress(f'bootstrap_draw_{i + 1}_of_{draws}')

    # Summaries.
    results, contrasts = {}, {}
    for m in included:
        spec = P.MODALITIES[m]
        if m not in modalities:
            results[m] = {'label': spec['label'], 'unit': spec['unit'], 'status': mod_status[m]}
    for m, md in modalities.items():
        spec = md['spec']
        entry = {'label': spec['label'], 'unit': spec['unit'], 'worse_direction': spec['worse_direction'],
                 'status': mod_status[m],
                 'discovery_blocks': list(spec['discovery_blocks']),
                 'replication_blocks': list(spec['replication_blocks']),
                 'support': {'discovery': floor20(md['disc'].n), 'replication': floor20(md['rep'].n)}}
        if mod_status[m] != 'evaluated':
            results[m] = entry
            continue
        pt, rd, fd = point[m], refit_draws[m], fixed_draws[m]
        def summarize(key, *, fixed=False):
            value = pt.get(key)
            ci, nvalid = _ci([x.get(key) for x in rd])
            se, _ = _se([x.get(key) for x in rd])
            item = {'estimate': _r(value), 'valid_draws': nvalid}
            if nvalid >= minimum_valid and value is not None:
                item.update({'ci95': [_r(ci[0]), _r(ci[1])], 'se': _r(se, 6), 'p': _p3(_p_from(value, se))})
                signs = [np.sign(x[key]) for x in rd if x.get(key) is not None]
                item['sign_stability'] = _r(float(np.mean(np.asarray(signs) == np.sign(value))), 4)
                if fixed:
                    fci, fn = _ci([x.get(key) for x in fd])
                    if fn >= minimum_valid:
                        item['ci95_fixed_transform'] = [_r(fci[0]), _r(fci[1])]
            else:
                item['status'] = 'insufficient_valid_draws'
            return item
        exposures = {}
        for e in P.EXPOSURES:
            exposures[e] = {
                'discovery': {'std': summarize(f'{e}|disc|std', fixed=True),
                              'native': summarize(f'{e}|disc|native')},
                'replication': {'std': summarize(f'{e}|rep|std', fixed=True),
                                'native': summarize(f'{e}|rep|native'),
                                'incremental_r2': summarize(f'{e}|rep|r2inc')},
                'sensitivity_anthropometric': {'discovery': summarize(f'{e}|disc|anthro'),
                                               'replication': summarize(f'{e}|rep|anthro')},
                'sensitivity_raw_lab_adjusted': {'discovery': summarize(f'{e}|disc|labadj'),
                                                 'replication': summarize(f'{e}|rep|labadj')},
                'partial_correlation_with_labs': partial[m].get(e)}
        raw = {e: {'discovery': summarize(f'{e}|disc|std'), 'replication': summarize(f'{e}|rep|std'),
                   'replication_incremental_r2': summarize(f'{e}|rep|r2inc')} for e in P.RAW_EXPOSURES}
        model = {'bran_joint_linear_predictor': {'discovery_in_sample_r2inc': summarize('bran_joint|disc|r2inc'),
                                                 'replication_r2inc': summarize('bran_joint|rep|r2inc')},
                 'raw_lab_outcome_trained_model': {'discovery_in_sample_r2inc': summarize('raw_lab_model|disc|r2inc'),
                                                   'replication_r2inc': summarize('raw_lab_model|rep|r2inc')},
                 'bran_joint_minus_raw_lab_model_replication_r2inc': summarize('bran_joint_minus_raw_lab_model|rep|r2inc')}
        singles = {lab: {'discovery_std': summarize(f'lab:{lab}|disc|std'),
                         'replication_std': summarize(f'lab:{lab}|rep|std'),
                         'replication_r2inc': summarize(f'lab:{lab}|rep|r2inc')} for lab in LAB_NAMES}
        best_lab, best_z = None, -1.0
        for lab, item in singles.items():
            s = item['discovery_std']
            if s.get('se') and s.get('estimate') is not None and abs(s['estimate'] / s['se']) > best_z:
                best_lab, best_z = lab, abs(s['estimate'] / s['se'])
        best = {'lab': best_lab}
        if best_lab is not None:
            best.update(singles[best_lab])
            for e in P.EXPOSURES:
                diffs = [x[f'lab:{best_lab}|rep|r2inc'] - x[f'{e}|rep|r2inc'] for x in rd
                         if x.get(f'lab:{best_lab}|rep|r2inc') is not None and x.get(f'{e}|rep|r2inc') is not None]
                pv = None
                if pt.get(f'lab:{best_lab}|rep|r2inc') is not None and pt.get(f'{e}|rep|r2inc') is not None:
                    pv = pt[f'lab:{best_lab}|rep|r2inc'] - pt[f'{e}|rep|r2inc']
                ci, nvalid = _ci(diffs)
                best[f'best_lab_minus_{e}_replication_r2inc'] = (
                    {'estimate': _r(pv), 'ci95': [_r(ci[0]), _r(ci[1])], 'valid_draws': nvalid}
                    if nvalid >= minimum_valid and pv is not None else
                    {'estimate': _r(pv), 'valid_draws': nvalid, 'status': 'insufficient_valid_draws'})
        entry.update({'outcome_summary': outcome_summary[m], 'exposures': exposures,
                      'raw_lab_comparators': raw, 'linear_predictors': model,
                      'single_labs': singles, 'best_single_lab': best})
        results[m] = entry
        for e in P.EXPOSURES:
            contrasts[(m, e)] = exposures[e]['discovery']['std'].get('p')

    for key, d in axis_cos.items():
        for kind in ('bran', 'raw'):
            mats = [x for x in d[kind] if x is not None]
            if mats:
                arr = np.vstack(mats)
                transform_info[key][f'{kind}_axis_abs_cosine_median'] = [_r(v, 4) for v in np.median(arr, 0)]
                transform_info[key][f'{kind}_axis_abs_cosine_q025'] = [_r(v, 4) for v in np.quantile(arr, 0.025, 0)]
                transform_info[key][f'{kind}_axis_order_identity_fraction'] = _r(float(np.mean(d[kind + '_identity'])), 4)
        transform_info[key]['valid_refits'] = len(d['bran'])

    family = {f'{m}|{e}': (contrasts.get((m, e)) if contrasts.get((m, e)) is not None else 1.0)
              for m in included for e in P.EXPOSURES}
    adjusted = holm(family)
    ranked = []
    for m in included:
        for e in P.EXPOSURES:
            row = {'modality': m, 'exposure': e, 'holm_p_discovery': _p3(adjusted[f'{m}|{e}'])}
            entry = results.get(m)
            if entry is None or entry.get('status') != 'evaluated':
                row.update({'status': entry.get('status') if entry else 'not_evaluated', 'replicated': False})
                ranked.append(row); continue
            ex = entry['exposures'][e]
            dsc, rep = ex['discovery']['std'], ex['replication']['std']
            adj = ex['sensitivity_raw_lab_adjusted']['replication']
            same = (dsc.get('estimate') is not None and rep.get('estimate') is not None
                    and np.sign(dsc['estimate']) == np.sign(rep['estimate']))
            rep_ex0 = rep.get('ci95') is not None and (rep['ci95'][0] > 0 or rep['ci95'][1] < 0)
            replicated = bool(adjusted[f'{m}|{e}'] < 0.05 and same and rep_ex0)
            adj_ex0 = (adj.get('ci95') is not None and rep.get('estimate') is not None
                       and ((adj['ci95'][0] > 0 and rep['estimate'] > 0) or (adj['ci95'][1] < 0 and rep['estimate'] < 0)))
            raw_name = P.RAW_EXPOSURES[P.EXPOSURES.index(e)]
            best = entry['best_single_lab']
            row.update({
                'status': 'evaluated',
                'unit': entry['unit'],
                'discovery_beta_std': dsc.get('estimate'), 'discovery_ci95': dsc.get('ci95'),
                'replication_beta_std': rep.get('estimate'), 'replication_ci95': rep.get('ci95'),
                'replication_beta_native': ex['replication']['native'].get('estimate'),
                'replication_sign_stability': rep.get('sign_stability'),
                'replicated': replicated,
                'higher_exposure_means_worse_outcome': (None if rep.get('estimate') is None else
                    bool(np.sign(rep['estimate']) * entry['worse_direction'] > 0)),
                'survives_thirteen_lab_adjustment': bool(adj_ex0),
                'raw_analog': raw_name,
                'raw_analog_replication_beta_std': entry['raw_lab_comparators'][raw_name]['replication'].get('estimate'),
                'raw_analog_replication_ci95': entry['raw_lab_comparators'][raw_name]['replication'].get('ci95'),
                'best_single_lab': best.get('lab'),
                'best_single_lab_replication_beta_std': (best.get('replication_std') or {}).get('estimate'),
                'best_lab_minus_bran_replication_r2inc': best.get(f'best_lab_minus_{e}_replication_r2inc'),
                'bran_joint_minus_raw_lab_model_replication_r2inc':
                    entry['linear_predictors']['bran_joint_minus_raw_lab_model_replication_r2inc'],
            })
            rz = (abs(rep['estimate'] / rep['se']) if rep.get('se') and rep.get('estimate') is not None else 0.0)
            row['_sort'] = (not replicated, not adj_ex0, -rz)
            ranked.append(row)
    ranked.sort(key=lambda r: r.get('_sort', (True, True, 0.0)))
    for i, row in enumerate(ranked, 1):
        row.pop('_sort', None); row['rank'] = i

    return {'schema': P.AGGREGATE_SCHEMA, 'status': 'completed', 'evaluated_modalities': list(included),
            'requested_draws': draws, 'minimum_valid': minimum_valid, 'seed': seed,
            'transforms': transform_info, 'modalities': results,
            'holm_family_size': len(family), 'ranked_findings': ranked,
            'privacy': dict(P.PRIVACY_FLAGS)}


def validate_aggregate(aggregate: Mapping[str, Any]) -> None:
    """Raise if the aggregate has a key that could hold per-person values."""
    forbidden = {'id', 'id_fam', 'psu', 'state', 'states', 'prediction', 'predictions', 'embedding',
                 'draws_values', 'rows', 'exposure_values'}

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if str(k).casefold() in forbidden:
                    fail(f'aggregate_forbidden_key_{k}')
                if str(k) == 'n_floor20' and (not isinstance(v, int) or v % 20 != 0):
                    fail('aggregate_count_not_floored')
                walk(v, path + [str(k)])
        elif isinstance(x, list):
            if len(x) > 64:
                fail('aggregate_list_too_long_' + '/'.join(path))
            for v in x:
                walk(v, path)
        elif isinstance(x, float):
            if not math.isfinite(x):
                fail('aggregate_non_finite_number')
    walk(aggregate, [])
    if aggregate.get('privacy') != dict(P.PRIVACY_FLAGS):
        fail('aggregate_privacy_flags_mismatch')


__all__ = ['evaluate', 'validate_aggregate', 'fit_state_transform', 'fit_raw_transform', 'draw_counts',
           'survey_plan', 'wls', 'holm', 'align_axes', 'floor20']
