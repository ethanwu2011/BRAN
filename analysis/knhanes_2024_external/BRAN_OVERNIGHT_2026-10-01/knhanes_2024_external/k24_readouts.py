"""Readouts and comparators fitted on KNHANES 2022 to 2023 only, hashed before 2024 decoding.

Every fitted object is hashed (SHA-256 of its pickle bytes, held in memory and
never written). Scoring re-hashes each object afterwards and raises on
any change. Fits are unweighted, as in the earlier KNHANES studies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import pickle
from types import MappingProxyType
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from k24_common import (ENDPOINTS, HB_TASK, LE_ARMS, NONLAB_SLOTS, PATTERNS, PRIMARY_PATTERNS, RAW_SLOTS,
                        TASK_ERASE, CANONICAL_INDEX, Private, adult, canonical, json_sha, readonly, require)
from bran_knhanes_screening_evaluation_v1 import _AUC

TASKS = (HB_TASK,) + tuple(ENDPOINTS)


@dataclass
class FittedArm:
    """A fitted readout with the exact feature recipe it needs at scoring time."""
    kind: str
    estimator: object
    slots: tuple = RAW_SLOTS
    medians: object = None
    hyper: dict = field(default_factory=dict)

    def design(self, ps, values, mask, age, rows):
        if self.kind == 'state':
            return ps.state[rows].astype(np.float64)
        slots = list(self.slots)
        x = values[rows][:, slots]
        m = mask[rows][:, slots]
        a = age[rows][:, None]
        if self.kind == 'raw_gbm':
            return np.c_[np.where(m, x, np.nan), m.astype(np.float64), a]
        require(self.kind == 'raw_linear', 'arm_kind_invalid')
        imputed = np.where(m, x, np.asarray(self.medians)[None, :])
        require(bool(np.isfinite(imputed).all()), 'linear_design_nonfinite')
        return np.c_[imputed, m.astype(np.float64), a]

    def predict(self, ps, values, mask, age, rows, classifier):
        if self.kind == 'constant':
            return np.full(len(rows), float(self.estimator))
        x = self.design(ps, values, mask, age, rows)
        if classifier:
            return np.asarray(self.estimator.predict_proba(x)[:, 1], dtype=np.float64)
        return np.asarray(self.estimator.predict(x), dtype=np.float64)


def object_sha(obj):
    return hashlib.sha256(pickle.dumps(obj, protocol=4)).hexdigest()


def natural_medians(values, mask, rows, slots):
    out = np.zeros(len(slots))
    for j, s in enumerate(slots):
        x = values[rows, s][mask[rows, s]]
        x = x[np.isfinite(x)]
        if x.size:
            out[j] = float(np.median(x))
    return out


def task_rows(cohort, states, task, pattern):
    ps = states.states[TASK_ERASE[task]][pattern]
    if task == HB_TASK:
        return cohort.hb_eligible & ps.available
    y = cohort.labels[task]
    return adult(cohort.age, ENDPOINTS[task][1]) & np.isfinite(y) & ps.available


def target(cohort, task):
    return cohort.hb if task == HB_TASK else cohort.labels[task]


def _logistic(C, max_iter):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, solver='lbfgs', max_iter=max_iter))


def _ridge(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha))


def _gbm(params, classifier, seed):
    cls = HistGradientBoostingClassifier if classifier else HistGradientBoostingRegressor
    return cls(**params, early_stopping=False, random_state=seed)


class FitLog:
    def __init__(self):
        self.logistic_fits = 0
        self.logistic_nonconverged = 0

    def fit(self, estimator, x, y):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            estimator.fit(x, y)
        last = estimator[-1] if hasattr(estimator, 'steps') else estimator
        if isinstance(last, LogisticRegression):
            self.logistic_fits += 1
            if any(issubclass(w.category, ConvergenceWarning) for w in caught) or np.any(last.n_iter_ >= last.max_iter):
                self.logistic_nonconverged += 1
        return estimator


def _auc_unweighted(score, y, rows):
    if int(np.count_nonzero(y[rows] == 1)) < 1 or int(np.count_nonzero(y[rows] == 0)) < 1:
        return float('nan')
    return _AUC(score, y, rows).value(np.ones(len(y)))


@dataclass
class Stack:
    rows: dict
    index: np.ndarray
    pattern: np.ndarray
    y: np.ndarray
    folds: np.ndarray


def stack(cohort, states, task):
    rows = {p: task_rows(cohort, states, task, p) for p in PATTERNS}
    index = np.concatenate([np.flatnonzero(rows[p]) for p in PATTERNS])
    pattern = np.concatenate([np.full(int(rows[p].sum()), k) for k, p in enumerate(PATTERNS)])
    y = target(cohort, task)[index].astype(np.float64)
    return Stack(rows, index, pattern, y, cohort.folds[index])


def stacked_design(arm_template, cohort, states, task, st, *, only=None):
    key = TASK_ERASE[task]
    parts = []
    for k, p in enumerate(PATTERNS):
        if only is not None and p != only:
            continue
        ps = states.states[key][p]
        r = np.flatnonzero(st.rows[p])
        parts.append(arm_template.design(ps, states.values[key][p], states.masks[key][p], cohort.age, r))
    return np.concatenate(parts, axis=0)


def tune(make, x, st, classifier, validation_folds, log, criterion_patterns):
    """Grouped-fold grid search. Returns best index and the mean criterion per grid point."""
    scores = []
    pidx = [PATTERNS.index(p) for p in criterion_patterns]
    for build in make:
        values = []
        for v in validation_folds:
            train = st.folds != v
            est = log.fit(build(), x[train], st.y[train])
            per = []
            for k in pidx:
                val = (st.folds == v) & (st.pattern == k)
                if not val.any():
                    continue
                if classifier:
                    pred = est.predict_proba(x[val])[:, 1]
                    per.append(_auc_unweighted(pred, st.y[val], np.ones(int(val.sum()), bool)))
                else:
                    pred = est.predict(x[val])
                    per.append(float(np.mean(np.abs(pred - st.y[val]))))
            values.append(float(np.nanmean(per)) if per else float('nan'))
        scores.append(float(np.nanmean(values)) if values else float('nan'))
    finite = [s for s in scores if np.isfinite(s)]
    require(bool(finite), 'tuning_no_finite_score')
    best = (int(np.nanargmax(scores)) if classifier else int(np.nanargmin(scores)))
    return best, [float(s) if np.isfinite(s) else None for s in scores]


def screening_train_gate(cohort, states, task, params):
    rows = task_rows(cohort, states, task, 'natural')
    y = cohort.labels[task]
    floor = params['gates']['train_endpoint_min_positive_negative']
    ok = int(np.count_nonzero(y[rows] == 1)) >= floor and int(np.count_nonzero(y[rows] == 0)) >= floor
    minimum = params['tuning']['min_validation_fold_positives_negatives']
    for v in params['tuning']['validation_folds']:
        part = rows & (cohort.folds == v)
        ok = ok and int(np.count_nonzero(y[part] == 1)) >= minimum and int(np.count_nonzero(y[part] == 0)) >= minimum
    return ok


def fit_screening(cohort, states, task, params, log):
    t = params['tuning']
    seed = params['fitting']['gbm_fixed']['random_state']
    st = stack(cohort, states, task)
    vf = tuple(t['validation_folds'])
    state_tpl = FittedArm('state', None)
    xs = stacked_design(state_tpl, cohort, states, task, st)
    key = TASK_ERASE[task]
    nat = np.flatnonzero(st.rows['natural'])
    medians = natural_medians(states.values[key]['natural'], states.masks[key]['natural'], nat, RAW_SLOTS)
    lin_tpl = FittedArm('raw_linear', None, RAW_SLOTS, medians)
    xl = stacked_design(lin_tpl, cohort, states, task, st)
    gb_tpl = FittedArm('raw_gbm', None)
    xg = stacked_design(gb_tpl, cohort, states, task, st)
    out, tuning = {}, {}
    max_iter = t['logistic_max_iter']
    grid_c = t['logistic_C_grid']
    best, scores = tune([lambda c=c: _logistic(c, max_iter) for c in grid_c], xs, st, True, vf, log, PRIMARY_PATTERNS)
    out['bran_state_logistic'] = FittedArm('state', log.fit(_logistic(grid_c[best], max_iter), xs, st.y),
                                           hyper={'C': grid_c[best]})
    tuning['bran_state_logistic'] = {'selected': {'C': grid_c[best]}, 'criterion_by_grid_point': scores}
    best, scores = tune([lambda c=c: _logistic(c, max_iter) for c in grid_c], xl, st, True, vf, log, PRIMARY_PATTERNS)
    out['raw_logistic_masktrained'] = FittedArm('raw_linear', log.fit(_logistic(grid_c[best], max_iter), xl, st.y),
                                                RAW_SLOTS, medians, {'C': grid_c[best]})
    tuning['raw_logistic_masktrained'] = {'selected': {'C': grid_c[best]}, 'criterion_by_grid_point': scores}
    grid = t['gbm_grid']
    best, scores = tune([lambda g=g: _gbm(g, True, seed) for g in grid], xg, st, True, vf, log, PRIMARY_PATTERNS)
    out['raw_gbm_masktrained'] = FittedArm('raw_gbm', log.fit(_gbm(grid[best], True, seed), xg, st.y),
                                           hyper=dict(grid[best]))
    tuning['raw_gbm_masktrained'] = {'selected': dict(grid[best]), 'criterion_by_grid_point': scores}
    natural = st.pattern == PATTERNS.index('natural')
    c_nat = params['fixed_arms']['bran_state_logistic_natural_C']
    out['bran_state_logistic_natural'] = FittedArm('state', log.fit(_logistic(c_nat, max_iter), xs[natural],
                                                                    st.y[natural]), hyper={'C': c_nat})
    nolab = tuple(s for s in NONLAB_SLOTS if s not in {CANONICAL_INDEX[f] for f in TASK_ERASE[task]})
    nolab_medians = natural_medians(states.values[key]['natural'], states.masks[key]['natural'], nat, nolab)
    nolab_tpl = FittedArm('raw_linear', None, nolab, nolab_medians)
    xn = stacked_design(nolab_tpl, cohort, states, task, st, only='natural')
    c_nolab = params['fixed_arms']['raw_logistic_nolab_C']
    out['raw_logistic_nolab'] = FittedArm('raw_linear', log.fit(_logistic(c_nolab, max_iter), xn, st.y[natural]),
                                          nolab, nolab_medians, {'C': c_nolab})
    specific = {}
    for k, p in enumerate(PATTERNS):
        rows = st.pattern == k
        specific[p] = FittedArm('raw_gbm', log.fit(_gbm(grid[best], True, seed), xg[rows], st.y[rows]),
                                hyper=dict(grid[best]))
    out['raw_gbm_pattern_specific'] = specific
    return out, tuning


def fit_hemoglobin(cohort, states, params, log):
    t = params['tuning']
    seed = params['fitting']['gbm_fixed']['random_state']
    task = HB_TASK
    st = stack(cohort, states, task)
    vf = tuple(t['validation_folds'])
    key = TASK_ERASE[task]
    nat = np.flatnonzero(st.rows['natural'])
    medians = natural_medians(states.values[key]['natural'], states.masks[key]['natural'], nat, RAW_SLOTS)
    xs = stacked_design(FittedArm('state', None), cohort, states, task, st)
    xl = stacked_design(FittedArm('raw_linear', None, RAW_SLOTS, medians), cohort, states, task, st)
    xg = stacked_design(FittedArm('raw_gbm', None), cohort, states, task, st)
    out, tuning = {}, {}
    alphas = t['ridge_alpha_grid']
    grid = t['gbm_grid']
    for name, x, kind in (('r7_state_ridge', xs, 'state'), ('raw_ridge', xl, 'raw_linear')):
        best, scores = tune([lambda a=a: _ridge(a) for a in alphas], x, st, False, vf, log, PATTERNS)
        out[name] = FittedArm(kind, log.fit(_ridge(alphas[best]), x, st.y), RAW_SLOTS,
                              medians if kind == 'raw_linear' else None, {'alpha': alphas[best]})
        tuning[name] = {'selected': {'alpha': alphas[best]}, 'criterion_by_grid_point': scores}
    best, scores = tune([lambda g=g: _gbm(g, False, seed) for g in grid], xg, st, False, vf, log, PATTERNS)
    out['raw_gbm'] = FittedArm('raw_gbm', log.fit(_gbm(grid[best], False, seed), xg, st.y), hyper=dict(grid[best]))
    tuning['raw_gbm'] = {'selected': dict(grid[best]), 'criterion_by_grid_point': scores}
    # The state gradient-boosting arm reuses the raw grid point (prespecified, not tuned again).
    out['r7_state_gbm'] = FittedArm('state', log.fit(_gbm(grid[best], False, seed), xs, st.y), hyper=dict(grid[best]))
    tuning['r7_state_gbm'] = {'selected': dict(grid[best]), 'criterion_by_grid_point': None,
                              'note': 'grid point copied from raw_gbm'}
    out['training_median'] = FittedArm('constant', float(np.median(cohort.hb[st.rows['natural']])))
    return out, tuning


def _stratified(rng, y_rows, rows, size):
    pos = rows[y_rows == 1]
    neg = rows[y_rows == 0]
    prevalence = len(pos) / max(1, len(rows))
    n_pos = min(len(pos), max(5, int(round(size * prevalence))))
    n_neg = size - n_pos
    if n_neg > len(neg) or n_pos < 5 or n_neg < 5:
        return None
    pick = np.concatenate([rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)])
    return np.sort(pick)


def fit_label_efficiency(cohort, states, task, params, log):
    """Natural-pattern readouts on stratified 2022 to 2023 subsamples. Returns arms and a selection digest."""
    le = params['label_efficiency']
    key = TASK_ERASE[task]
    ps = states.states[key]['natural']
    values, mask = states.values[key]['natural'], states.masks[key]['natural']
    rows = np.flatnonzero(task_rows(cohort, states, task, 'natural'))
    y = cohort.labels[task]
    sizes = list(le['sizes']) + (['all'] if le['include_all'] else [])
    out, selection = {}, hashlib.sha256()
    for size in sizes:
        out[str(size)] = []
        repeats = 1 if size == 'all' else le['repeats']
        for r in range(repeats):
            if size == 'all':
                pick = rows
            else:
                if size > len(rows):
                    break
                rng = np.random.default_rng([le['seed'], TASKS.index(task), int(size), r])
                pick = _stratified(rng, y[rows], rows, int(size))
                if pick is None:
                    break
            selection.update(np.asarray(pick, dtype=np.int64).tobytes())
            med = natural_medians(values, mask, pick, RAW_SLOTS)
            arms = {}
            st = FittedArm('state', None)
            arms['bran_state_logistic'] = FittedArm('state', log.fit(_logistic(le['logistic_C'], 2000),
                                                                     st.design(ps, values, mask, cohort.age, pick),
                                                                     y[pick]))
            lin = FittedArm('raw_linear', None, RAW_SLOTS, med)
            arms['raw_logistic'] = FittedArm('raw_linear', log.fit(_logistic(le['logistic_C'], 2000),
                                                                    lin.design(ps, values, mask, cohort.age, pick),
                                                                    y[pick]), RAW_SLOTS, med)
            require(tuple(arms) == LE_ARMS, 'label_efficiency_arms')
            out[str(size)].append(arms)
    return out, selection.hexdigest()


@dataclass(frozen=True, repr=False)
class FittedSet(Private):
    arms: object
    label_efficiency: object
    tuning: object
    hashes: object
    lock_sha256: str
    selection_sha256: object
    supported: object
    log: object


def hash_tree(arms):
    out = {}
    for task, by_arm in arms.items():
        out[task] = {}
        for arm, obj in by_arm.items():
            if isinstance(obj, dict):
                out[task][arm] = {p: object_sha(o) for p, o in obj.items()}
            else:
                out[task][arm] = object_sha(obj)
    return out


def hash_label_efficiency(le):
    return {task: {size: [{arm: object_sha(o) for arm, o in rep.items()} for rep in reps]
                   for size, reps in sizes.items()} for task, sizes in le.items()}


def fit_all(cohort, states, params, progress=None):
    log = FitLog()
    arms, tuning, le, selection, supported = {}, {}, {}, {}, {}
    arms[HB_TASK], tuning[HB_TASK] = fit_hemoglobin(cohort, states, params, log)
    supported[HB_TASK] = True
    if progress:
        progress('fit_hemoglobin_done')
    for task in ENDPOINTS:
        if not screening_train_gate(cohort, states, task, params):
            supported[task] = False
            continue
        supported[task] = True
        arms[task], tuning[task] = fit_screening(cohort, states, task, params, log)
        le[task], selection[task] = fit_label_efficiency(cohort, states, task, params, log)
        if progress:
            progress('fit_endpoint_done')
    hashes = {'arms': hash_tree(arms), 'label_efficiency': hash_label_efficiency(le)}
    lock = json_sha(canonical({'hashes': hashes, 'selection': selection}))
    return FittedSet(arms, le, canonical(tuning), canonical(hashes), lock, canonical(selection),
                     canonical(supported), {'logistic_fits': log.logistic_fits,
                                            'logistic_nonconverged': log.logistic_nonconverged})


@dataclass(frozen=True, repr=False)
class Predictions(Private):
    scores: object       # task -> pattern -> arm -> (n,) float64 NaN outside rows
    rows: object         # task -> pattern -> (n,) bool
    label_efficiency: object  # task -> size -> list of arm -> (n,) float32


def score_all(fitted, cohort, states):
    """Score the 2024 cohort once with the locked objects, then verify the lock."""
    scores, rows_out, le_out = {}, {}, {}
    for task, by_arm in fitted.arms.items():
        classifier = task != HB_TASK
        key = TASK_ERASE[task]
        scores[task], rows_out[task] = {}, {}
        for p in PATTERNS:
            ps = states.states[key][p]
            v, m = states.values[key][p], states.masks[key][p]
            if task == HB_TASK:
                rows_mask = cohort.hb_eligible & ps.available
            else:
                rows_mask = adult(cohort.age, ENDPOINTS[task][1]) & ps.available
            r = np.flatnonzero(rows_mask)
            arm_scores = {}
            for arm, obj in by_arm.items():
                pred = np.full(cohort.n, np.nan)
                model = obj[p] if isinstance(obj, dict) else obj
                if len(r):
                    pred[r] = model.predict(ps, v, m, cohort.age, r, classifier)
                arm_scores[arm] = readonly(pred)
            if task == HB_TASK:
                arm_scores['r7_native'] = readonly(np.where(rows_mask, ps.native_hb, np.nan))
            elif task == 'hypertension':
                arm_scores['r7_native_hbp_transfer'] = readonly(np.where(rows_mask, ps.native_hbp, np.nan))
            scores[task][p] = MappingProxyType(arm_scores)
            rows_out[task][p] = readonly(rows_mask)
    for task, sizes in fitted.label_efficiency.items():
        key = TASK_ERASE[task]
        ps = states.states[key]['natural']
        v, m = states.values[key]['natural'], states.masks[key]['natural']
        rows_mask = adult(cohort.age, ENDPOINTS[task][1]) & ps.available
        r = np.flatnonzero(rows_mask)
        le_out[task] = {}
        for size, reps in sizes.items():
            le_out[task][size] = []
            for rep in reps:
                d = {}
                for arm, model in rep.items():
                    pred = np.full(cohort.n, np.nan, dtype=np.float32)
                    if len(r):
                        pred[r] = model.predict(ps, v, m, cohort.age, r, True)
                    d[arm] = readonly(pred)
                le_out[task][size].append(MappingProxyType(d))
    after = {'arms': hash_tree(fitted.arms), 'label_efficiency': hash_label_efficiency(fitted.label_efficiency)}
    require(canonical(after) == fitted.hashes, 'fitted_object_changed_during_scoring')
    return Predictions(MappingProxyType(scores), MappingProxyType(rows_out), MappingProxyType(le_out))
