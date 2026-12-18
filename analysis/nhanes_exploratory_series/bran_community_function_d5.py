"""KNHANES D5 arthritis-function analysis on fixed R7 states.

Returns aggregates only and does no source or checkpoint I/O.
"""
from dataclasses import dataclass
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

FAMILIES = ('osteoarthritis', 'rheumatoid_arthritis')
ENDPOINTS = ('mobility', 'usual_activities', 'pain_discomfort')
ARMS = ('context', 'raw', 'state', 'groups', 'raw_groups', 'state_groups')
CONTRASTS = (('state', 'context'), ('state', 'raw'), ('groups', 'context'),
             ('groups', 'raw_groups'), ('state_groups', 'state'))
FLAGS = {'patient_level_output_emitted': False, 'small_cells_emitted': False,
         'encoder_fitted': False, 'novel_subtypes_established': False,
         'untouched_external_validation': False}
KEYS = {'state', 'labs', 'reference', 'membership', 'target', 'use', 'role',
        'weight', 'year', 'stratum', 'psu', 'age', 'female', 'bmi', 'knee', 'hip'}
ERROR = 'bran_community_function_d5_contract_failed'


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def validate_inputs(d):
    require(type(d) is dict and set(d) == KEYS)
    n = len(d['role'])
    for key, shape in {'state': (n, 192), 'labs': (n, 13), 'membership': (n, 2),
                       'target': (n, 3), 'use': (n, 2, 3)}.items():
        require(type(d[key]) is np.ndarray and d[key].shape == shape)
    for key in KEYS - {'state', 'labs', 'membership', 'target', 'use'}:
        require(type(d[key]) is np.ndarray and d[key].shape == (n,))
    for key in ('reference', 'membership', 'use'):
        require(d[key].dtype == bool)
    for key in ('state', 'labs', 'target', 'weight', 'age', 'female', 'bmi', 'knee', 'hip'):
        require(d[key].dtype.kind == 'f' and not np.isinf(d[key]).any())
    require(d['role'].dtype.kind in 'iu' and d['year'].dtype.kind in 'iu'
            and np.isin(d['role'], (0, 1, 2)).all() and np.isin(d['year'], (2010, 2011, 2012)).all())
    require(d['stratum'].dtype.kind == 'U' and d['psu'].dtype.kind == 'U')
    r = d['reference']; m = d['membership']
    require(not np.any(m & ~r[:, None]))
    require(not np.any(d['use'] & ~m[:, :, None]))
    require(np.isfinite(d['weight'][r]).all() and (d['weight'][r] > 0).all())
    require(np.isfinite(d['age'][r]).all() and np.isfinite(d['bmi'][r]).all())
    require(np.isin(d['female'][r], (0., 1.)).all())
    require(np.isfinite(d['state'][m.any(1)]).all())
    require(np.isfinite(d['labs'][m.any(1)]).any(1).all())
    require(np.isin(d['knee'][m[:, 0]], (0., 1., 2., 3., 4.)).all())
    require(np.isin(d['hip'][m[:, 0]], (0., 1., 2., 3.)).all())
    for j in range(2):
        for e in range(3):
            require(np.isin(d['target'][d['use'][:, j, e], e], (0., 1.)).all())
    # Exact year-PSU tokens come from the source specification.
    mapping = {}
    for i in np.flatnonzero(r):
        key = (int(d['year'][i]), str(d['psu'][i]))
        val = (str(d['stratum'][i]), int(d['role'][i]))
        require(key[1] and val[0] and (key not in mapping or mapping[key] == val))
        mapping[key] = val


def survey_blocks(d):
    """Full reference before disease, missing physiology, endpoint or role subset."""
    reference = np.flatnonzero(d['reference'])
    groups = {}
    for i in reference:
        s = (int(d['year'][i]), str(d['stratum'][i]))
        groups.setdefault(s, {}).setdefault(str(d['psu'][i]), []).append(int(i))
    require(set(d['year'][reference]) == {2010, 2011, 2012})
    require(groups and all(len(v) >= 2 for v in groups.values()))
    return tuple(tuple(np.asarray(v[p], dtype=int) for p in sorted(v)) for _, v in sorted(groups.items()))


def draw_weights(d, blocks, rng):
    w = np.zeros(len(d['weight']), dtype=float)
    for block in blocks:
        m = len(block)
        count = np.bincount(rng.integers(0, m, size=m-1), minlength=m)
        for rows, c in zip(block, count):
            w[rows] = d['weight'][rows] * float(c) * m / (m-1)
    return w


def raw_features(labs, age, fit):
    require(labs.ndim == 2 and labs.shape[1] == 13 and fit.any())
    med = np.zeros(13)
    for j in range(13):
        x = labs[fit, j]; x = x[np.isfinite(x)]
        med[j] = float(np.median(x)) if len(x) else 0.
    return np.column_stack((np.where(np.isfinite(labs), labs, med), np.isfinite(labs), age))


def context(d, family):
    # NaNs outside membership are filler values and are never fitted.
    age, bmi = d['age'], d['bmi']
    fit = d['membership'][:, family] & (d['role'] == 0)
    require(fit.any())
    age_sd = float(np.std(age[fit])); bmi_sd = float(np.std(bmi[fit]))
    age_q = ((age-float(np.mean(age[fit]))) / (age_sd if age_sd > 0 else 1.))**2
    bmi_q = ((bmi-float(np.mean(bmi[fit]))) / (bmi_sd if bmi_sd > 0 else 1.))**2
    cols = [age, d['female'], bmi, age_q, bmi_q]
    cols += [(d['year'] == year).astype(float) for year in (2010, 2011, 2012)]
    cols += [np.isfinite(d['labs']).mean(1)]
    if family == 0:
        cols += [(d['knee'] == k).astype(float) for k in range(5)]
        cols += [(d['hip'] == k).astype(float) for k in range(4)]
    return np.column_stack(cols)


@dataclass(repr=False)
class Stack:
    scaler: object
    pca: object
    mixture: object
    raw_medians: object = None

    def predict(self, x):
        if self.raw_medians is not None:
            x = np.column_stack((np.where(np.isfinite(x[:, :13]), x[:, :13], self.raw_medians),
                                 np.isfinite(x[:, :13]), x[:, 13]))
        return self.mixture.predict(self.pca.transform(self.scaler.transform(x)))


def fit_stack(x, k, seed, *, raw=False):
    medians = None
    if raw:
        medians = np.array([np.median(x[np.isfinite(x[:, j]), j]) if np.isfinite(x[:, j]).any()
                            else 0. for j in range(13)])
        x = np.column_stack((np.where(np.isfinite(x[:, :13]), x[:, :13], medians),
                             np.isfinite(x[:, :13]), x[:, 13]))
    scaler = StandardScaler().fit(x)
    pca = PCA(n_components=min(20, x.shape[1], len(x)-1), whiten=False, svd_solver='full')
    z = pca.fit_transform(scaler.transform(x))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', ConvergenceWarning)
        gmm = GaussianMixture(n_components=k, covariance_type='diag', n_init=10,
            max_iter=500, reg_covar=1e-4, random_state=seed).fit(z)
    require(np.isfinite(z).all())
    return Stack(scaler, pca, gmm, medians), float(gmm.bic(z))


def cluster_draw(discovery, year, psu, rng):
    rows = []
    for y in (2010, 2011, 2012):
        at = discovery[year[discovery] == y]
        if not len(at):
            continue
        labels = sorted(set(psu[at].tolist()))
        for index in rng.integers(0, len(labels), size=len(labels)):
            rows.extend(at[psu[at] == labels[index]].tolist())
    return np.asarray(rows, dtype=int)


def structure(x, mask, role, year, psu, seed, *, bootstraps=50, raw=False):
    """Cluster structure of the states. Takes no outcomes, context or weights."""
    partitions = [np.flatnonzero(mask & (role == j)) for j in range(3)]
    report = {'status': 'insufficient_membership', 'selected_k': None,
              'structure_gate': False, 'bootstrap_converged': None,
              'characterization_ari': None, 'test_ari': None}
    if any(len(rows) < minimum for rows, minimum in zip(partitions, (200, 80, 80))):
        return report, None
    require(not np.isinf(x[mask]).any())
    require((raw and x.shape[1] == 14 and np.isfinite(x[mask, 13]).all())
            or (not raw and np.isfinite(x[mask]).all()))
    fits = []
    for k in range(1, 7):
        model, bic = fit_stack(x[partitions[0]], k, seed+k, raw=raw)
        if not model.mixture.converged_:
            report['status'] = 'scientific_nonconvergence'
            return report, None
        require(np.isfinite(bic)); fits.append((bic, k, model))
    _, k, model = min(fits, key=lambda v: (v[0], v[1]))
    report['selected_k'] = k
    labels = np.full(len(x), -1, dtype=int)
    labels[mask] = model.predict(x[mask])
    if k == 1:
        report['status'] = 'no_subtype_k1'
        return report, None
    if any(np.any(np.bincount(labels[rows], minlength=k) < 20) for rows in partitions):
        report['status'] = 'unsupported_group_support'
        return report, None
    rng = np.random.default_rng(seed)
    ari = []
    for b in range(bootstraps):
        sample = cluster_draw(partitions[0], year, psu, rng)
        stack, _ = fit_stack(x[sample], k, seed+50+b, raw=raw)
        if not stack.mixture.converged_:
            continue
        ari.append([adjusted_rand_score(labels[rows], stack.predict(x[rows])) for rows in partitions[1:]])
    report['bootstrap_converged'] = len(ari)
    if len(ari) < int(np.ceil(.9*bootstraps)):
        report['status'] = 'unsupported_bootstrap_convergence'
        return report, None
    quantiles = np.quantile(ari, (.025, .5, .975), axis=0)
    require(np.isfinite(quantiles).all())
    for j, key in enumerate(('characterization_ari', 'test_ari')):
        report[key] = [float(v) for v in quantiles[:, j]]
    gate = bool((quantiles[0] >= .6).all() and (quantiles[1] >= .8).all())
    report.update(status='supported' if gate else 'unsupported_stability', structure_gate=gate)
    return report, labels if gate else None


def fit_logistic(x, y, w):
    require(np.isfinite(x).all() and np.isin(y, (0., 1.)).all() and len(set(y)) == 2)
    require(np.isfinite(w).all() and (w > 0).all())
    model = LogisticRegression(C=1., solver='lbfgs', max_iter=5000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        model.fit(x, y, sample_weight=w / w.mean())
    require(not any(issubclass(v.category, ConvergenceWarning) for v in caught))
    require(np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all())
    return model


def projections(d, family, use, labels, raw_labels):
    # Family-discovery physiology defines one attachment transform. Function
    # response availability never changes its coordinate convention.
    member = d['membership'][:, family]
    fit = member & (d['role'] == 0)
    base = context(d, family)
    raw = raw_features(d['labs'], d['age'], fit)[:, :-1]
    scaler = StandardScaler().fit(d['state'][fit])
    pca = PCA(n_components=min(20, int(fit.sum())-1, 192), svd_solver='full').fit(scaler.transform(d['state'][fit]))
    z = np.zeros((len(use), pca.n_components_))
    z[member] = pca.transform(scaler.transform(d['state'][member]))
    arms = {'context': base, 'raw': np.column_stack((base, raw)), 'state': np.column_stack((base, z))}
    if labels is not None:
        k = int(labels[d['membership'][:, family]].max()) + 1
        group = np.column_stack([(labels == j).astype(float) for j in range(k)])
        arms['groups'] = np.column_stack((base, group))
        arms['state_groups'] = np.column_stack((base, z, group))
    if raw_labels is not None:
        k = int(raw_labels[d['membership'][:, family]].max()) + 1
        group = np.column_stack([(raw_labels == j).astype(float) for j in range(k)])
        arms['raw_groups'] = np.column_stack((base, group))
    return arms


def support(use, y, role):
    return bool(use.sum() >= 400 and (use & (role == 0)).sum() >= 200 and
                all(np.sum(use & (role == r) & (y == c)) >= 20 for r in range(3) for c in (0., 1.)))


def fit_predictions(d, family, endpoint, labels, raw_labels):
    use = d['use'][:, family, endpoint]; y = d['target'][:, endpoint]
    if not support(use, y, d['role']):
        return None
    fit, cal, test = (use & (d['role'] == j) for j in range(3))
    predictions = {}
    for name, x in projections(d, family, use, labels, raw_labels).items():
        scaler = StandardScaler().fit(x[fit])
        model = fit_logistic(scaler.transform(x[fit]), y[fit], d['weight'][fit])
        logits = model.decision_function(scaler.transform(x[cal]))[:, None]
        platt = fit_logistic(logits, y[cal], d['weight'][cal])
        p = platt.predict_proba(model.decision_function(scaler.transform(x[test]))[:, None])[:, 1]
        require(np.isfinite(p).all())
        predictions[name] = p
    return np.flatnonzero(test), y[test].copy(), predictions


def auc(y, p, w):
    """Weighted AUC with half credit for ties, computed directly in NumPy."""
    positive = w[y == 1].sum(); negative = w[y == 0].sum()
    if positive <= 0 or negative <= 0:
        return None
    order = np.argsort(p, kind='stable'); yy, pp, ww = y[order], p[order], w[order]
    starts = np.r_[0, np.flatnonzero(np.diff(pp) != 0)+1]
    pw = np.add.reduceat(ww * yy, starts); nw = np.add.reduceat(ww * (1-yy), starts)
    value = float(np.sum(pw * (np.cumsum(nw)-nw*.5)) / (positive*negative))
    require(-1e-12 <= value <= 1.+1e-12)
    return float(np.clip(value, 0., 1.))


def metrics(y, p, w):
    a = auc(y, p, w)
    if a is None or w.sum() <= 0:
        return None
    return (a, float(np.average((y-p)**2, weights=w)))


def interval(v):
    require(len(v) > 0 and np.isfinite(v).all())
    return [float(x) for x in np.quantile(v, (.025, .975))]


def holm(p_values):
    p = np.asarray(p_values, dtype=float)
    require(p.shape == (30,) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
    order = np.argsort(p, kind='stable')
    adjusted = np.empty(30)
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(30, 0, -1)))
    return adjusted


def profile(d, family, endpoint, rows, y, predictions, labels, weights, minimum_valid):
    if labels is None:
        return {'status': 'structure_not_supported'}
    g = labels[rows]; k = int(labels[d['membership'][:, family]].max()) + 1
    if any(np.sum((g == j) & (y == c)) < 20 for j in range(k) for c in (0., 1.)):
        return {'status': 'suppressed_support'}
    output = []
    for j in range(k):
        mask = g == j; at = rows[mask]; w = d['weight'][at]
        draws, residuals = [], []
        for replicate in weights:
            v = replicate[at]
            if v.sum() <= 0:
                continue
            draws.append(float(np.average(y[mask], weights=v)))
            residuals.append(float(np.average(y[mask] - predictions['context'][mask], weights=v)))
        if len(draws) < minimum_valid:
            return {'status': 'suppressed_bootstrap'}
        means = {'age': float(np.average(d['age'][at], weights=w)),
                 'bmi': float(np.average(d['bmi'][at], weights=w)),
                 'observed_lab_fraction': float(np.average(np.isfinite(d['labs'][at]).mean(1), weights=w))}
        if family == 0:
            means['knee_grade'] = float(np.average(d['knee'][at], weights=w))
            means['hip_grade'] = float(np.average(d['hip'][at], weights=w))
        output.append({'group_index': j, 'test_n_rounded_down_to_20': int(len(at)//20*20),
                       'frequency': float(np.average(y[mask], weights=w)), 'frequency_ci95': interval(draws),
                       'context_residual': float(np.average(y[mask]-predictions['context'][mask], weights=w)),
                       'context_residual_ci95': interval(residuals), 'means': means})
    return {'status': 'supported_descriptive', 'groups': output}


def endpoint_result(d, family, endpoint, fitted, labels, weights, minimum_valid):
    if fitted is None:
        return {'status': 'unsupported_source_support'}
    rows, y, predictions = fitted
    points = {name: metrics(y, p, d['weight'][rows]) for name, p in predictions.items()}
    draws = {name: [] for name in predictions}
    for w in weights:
        current = {name: metrics(y, p, w[rows]) for name, p in predictions.items()}
        if any(v is None for v in current.values()):
            continue
        for name, value in current.items():
            draws[name].append(value)
    valid = len(next(iter(draws.values())))
    if valid < minimum_valid:
        return {'status': 'unsupported_bootstrap'}
    draws = {name: np.asarray(v) for name, v in draws.items()}
    arms = {name: {'auroc': point[0], 'auroc_ci95': interval(draws[name][:, 0]),
                   'brier': point[1], 'brier_ci95': interval(draws[name][:, 1])} for name, point in points.items()}
    contrasts = {}
    for a, b in CONTRASTS:
        key = a + '_minus_' + b
        if a not in points or b not in points:
            contrasts[key] = {'status': 'unavailable', 'p_for_family': 1., 'p_holm30': 1.}
            continue
        v = draws[a] - draws[b]; point = np.asarray(points[a])-np.asarray(points[b])
        sd = float(np.std(v[:, 0], ddof=1))
        p = 1. if sd == 0 else float(2*norm.sf(abs(float(point[0]))/sd))
        contrasts[key] = {'status': 'evaluated', 'delta_auroc': float(point[0]),
                         'delta_auroc_ci95': interval(v[:, 0]), 'p_for_family': p,
                         'p_holm30': 1., 'delta_brier': float(point[1]), 'delta_brier_ci95': interval(v[:, 1])}
    return {'status': 'evaluated', 'test_n_rounded_down_to_20': int(len(rows)//20*20),
            'valid_draws': valid, 'arms': arms, 'contrasts': contrasts,
            'profile': profile(d, family, endpoint, rows, y, predictions, labels, weights, minimum_valid)}


def evaluate(d, *, draws=1000, minimum_valid=900, structure_bootstraps=50, progress=None):
    """Overrides are for synthetic tests only. The real runner uses the defaults."""
    validate_inputs(d)
    require(type(draws) is int and 1 <= minimum_valid <= draws and structure_bootstraps >= 1)
    blocks = survey_blocks(d)
    rng = np.random.default_rng(98631)
    weights = [draw_weights(d, blocks, rng) for _ in range(draws)]
    families = {}
    for f, family in enumerate(FAMILIES):
        if not any(support(d['use'][:, f, e], d['target'][:, e], d['role']) for e in range(3)):
            reports = {name: {'status': 'family_source_unsupported', 'selected_k': None,
                        'structure_gate': False, 'bootstrap_converged': None,
                        'characterization_ari': None, 'test_ari': None} for name in ('state', 'raw')}
            families[family] = {'structure': reports, 'endpoints': {
                e: {'status': 'unsupported_source_support'} for e in ENDPOINTS}}
            continue
        if progress: progress(family + '_structure')
        mask = d['membership'][:, f]; fit = mask & (d['role'] == 0)
        reports, labels = {}, {}
        raw = np.column_stack((d['labs'], d['age']))
        for name, x in (('state', d['state']), ('raw', raw)):
            reports[name], labels[name] = structure(x, mask, d['role'], d['year'], d['psu'],
                                                    98611+f, bootstraps=structure_bootstraps, raw=name == 'raw')
        if progress: progress(family + '_readouts')
        endpoints = {}
        for e, endpoint in enumerate(ENDPOINTS):
            fitted = fit_predictions(d, f, e, labels['state'], labels['raw'])
            endpoints[endpoint] = endpoint_result(d, f, e, fitted, labels['state'], weights, minimum_valid)
        families[family] = {'structure': reports, 'endpoints': endpoints}
    references, p = [], []
    for family in FAMILIES:
        for endpoint in ENDPOINTS:
            result = families[family]['endpoints'][endpoint]
            for a, b in CONTRASTS:
                c = result.get('contrasts', {}).get(a+'_minus_'+b)
                references.append(c); p.append(c['p_for_family'] if c else 1.)
    for c, adjusted in zip(references, holm(p)):
        if c is not None: c['p_holm30'] = float(adjusted)
    result = {'schema': 'bran-community-function-d5-aggregate', 'families': families,
              'requested_draws': draws, 'minimum_valid': minimum_valid,
              'structure_bootstraps': structure_bootstraps, 'multiplicity_family_size': 30, **FLAGS}
    validate(result)
    return result


def number(x, low=-np.inf, high=np.inf):
    require(type(x) in (int, float) and np.isfinite(x) and low <= x <= high)


def ci(x, low=-np.inf, high=np.inf):
    require(type(x) is list and len(x) == 2)
    for v in x: number(v, low, high)
    require(x[0] <= x[1])


def validate_structure(r, bootstraps):
    require(type(r) is dict and set(r) == {'status', 'selected_k', 'structure_gate', 'bootstrap_converged',
                                         'characterization_ari', 'test_ari'})
    require(r['status'] in ('family_source_unsupported', 'insufficient_membership', 'scientific_nonconvergence', 'no_subtype_k1',
                            'unsupported_group_support', 'unsupported_bootstrap_convergence', 'unsupported_stability', 'supported'))
    require(type(r['structure_gate']) is bool and r['structure_gate'] == (r['status'] == 'supported'))
    k = r['selected_k']; b = r['bootstrap_converged']
    require(k is None or (type(k) is int and 1 <= k <= 6))
    if r['status'] in ('family_source_unsupported', 'insufficient_membership', 'scientific_nonconvergence'):
        require(k is None and b is None)
    elif r['status'] == 'no_subtype_k1':
        require(k == 1 and b is None)
    else: require(k is not None and k >= 2)
    if b is not None: require(type(b) is int and 0 <= b <= bootstraps)
    for key in ('characterization_ari', 'test_ari'):
        q = r[key]
        if r['status'] in ('supported', 'unsupported_stability'):
            require(b is not None and b >= int(np.ceil(.9*bootstraps)))
            require(type(q) is list and len(q) == 3 and q == sorted(q))
            for v in q: number(v, -1, 1)
        else: require(q is None)
    if r['status'] in ('supported', 'unsupported_stability'):
        stable = all(r[key][0] >= .6 and r[key][1] >= .8 for key in ('characterization_ari', 'test_ari'))
        require(stable == r['structure_gate'])
    if r['status'] == 'unsupported_bootstrap_convergence':
        require(b is not None and b < int(np.ceil(.9*bootstraps)))
    if r['status'] == 'unsupported_group_support': require(b is None)


def validate(result):
    require(type(result) is dict and set(result) == {'schema', 'families', 'requested_draws',
        'minimum_valid', 'structure_bootstraps', 'multiplicity_family_size', *FLAGS})
    require(result['schema'] == 'bran-community-function-d5-aggregate')
    require(all(result[k] is v for k, v in FLAGS.items()))
    require(type(result['requested_draws']) is int and type(result['minimum_valid']) is int
            and 1 <= result['minimum_valid'] <= result['requested_draws'])
    require(type(result['structure_bootstraps']) is int and result['structure_bootstraps'] >= 1)
    require(result['multiplicity_family_size'] == 30 and set(result['families']) == set(FAMILIES))
    refs, p = [], []
    for f, family in enumerate(FAMILIES):
        data = result['families'][family]
        require(type(data) is dict and set(data) == {'structure', 'endpoints'})
        require(set(data['structure']) == {'state', 'raw'} and set(data['endpoints']) == set(ENDPOINTS))
        for item in data['structure'].values(): validate_structure(item, result['structure_bootstraps'])
        if any(s['status'] == 'family_source_unsupported' for s in data['structure'].values()):
            require(all(s['status'] == 'family_source_unsupported' for s in data['structure'].values()))
            require(all(e == {'status': 'unsupported_source_support'} for e in data['endpoints'].values()))
        for endpoint in ENDPOINTS:
            e = data['endpoints'][endpoint]
            require(type(e) is dict)
            if e.get('status') in ('unsupported_source_support', 'unsupported_bootstrap'):
                require(set(e) == {'status'}); refs += [None]*5; p += [1.]*5; continue
            require(set(e) == {'status', 'test_n_rounded_down_to_20', 'valid_draws', 'arms', 'contrasts', 'profile'}
                    and e['status'] == 'evaluated')
            n = e['test_n_rounded_down_to_20']; require(type(n) is int and n >= 40 and n % 20 == 0)
            require(type(e['valid_draws']) is int and result['minimum_valid'] <= e['valid_draws'] <= result['requested_draws'])
            names = {'context', 'raw', 'state'}
            if data['structure']['state']['structure_gate']: names |= {'groups', 'state_groups'}
            if data['structure']['raw']['structure_gate']: names.add('raw_groups')
            require(set(e['arms']) == names and set(e['contrasts']) == {a+'_minus_'+b for a, b in CONTRASTS})
            for arm in e['arms'].values():
                require(set(arm) == {'auroc', 'auroc_ci95', 'brier', 'brier_ci95'})
                for metric in ('auroc', 'brier'):
                    number(arm[metric], 0, 1); ci(arm[metric+'_ci95'], 0, 1)
            for a, b in CONTRASTS:
                c = e['contrasts'][a+'_minus_'+b]
                require(type(c) is dict)
                if a not in names or b not in names:
                    require(c == {'status': 'unavailable', 'p_for_family': 1., 'p_holm30': 1.})
                else:
                    require(set(c) == {'status', 'delta_auroc', 'delta_auroc_ci95', 'p_for_family', 'p_holm30', 'delta_brier', 'delta_brier_ci95'}
                            and c['status'] == 'evaluated')
                    for metric in ('auroc', 'brier'):
                        number(c['delta_'+metric], -1, 1); ci(c['delta_'+metric+'_ci95'], -1, 1)
                        require(abs(c['delta_'+metric] - (e['arms'][a][metric]-e['arms'][b][metric])) < 1e-12)
                    number(c['p_for_family'], 0, 1); number(c['p_holm30'], 0, 1)
                refs.append(c); p.append(c['p_for_family'])
            v = e['profile']; require(type(v) is dict)
            if v.get('status') in ('structure_not_supported', 'suppressed_support', 'suppressed_bootstrap'):
                require(set(v) == {'status'})
                require((v['status'] == 'structure_not_supported') == (not data['structure']['state']['structure_gate']))
                continue
            require(set(v) == {'status', 'groups'} and v['status'] == 'supported_descriptive'
                    and data['structure']['state']['structure_gate'])
            require(type(v['groups']) is list and len(v['groups']) == data['structure']['state']['selected_k'])
            require(0 <= n-sum(g['test_n_rounded_down_to_20'] for g in v['groups']) < 20*len(v['groups']))
            for j, g in enumerate(v['groups']):
                require(set(g) == {'group_index', 'test_n_rounded_down_to_20', 'frequency', 'frequency_ci95',
                                   'context_residual', 'context_residual_ci95', 'means'}
                        and type(g['group_index']) is int and g['group_index'] == j)
                require(type(g['test_n_rounded_down_to_20']) is int and g['test_n_rounded_down_to_20'] >= 40
                        and g['test_n_rounded_down_to_20'] % 20 == 0)
                number(g['frequency'], 0, 1); ci(g['frequency_ci95'], 0, 1)
                number(g['context_residual'], -1, 1); ci(g['context_residual_ci95'], -1, 1)
                means = {'age', 'bmi', 'observed_lab_fraction'} | ({'knee_grade', 'hip_grade'} if f == 0 else set())
                require(set(g['means']) == means)
                number(g['means']['age'], 50, 79); number(g['means']['bmi'], 0)
                number(g['means']['observed_lab_fraction'], 0, 1)
                if f == 0:
                    number(g['means']['knee_grade'], 0, 4); number(g['means']['hip_grade'], 0, 3)
    for c, adjusted in zip(refs, holm(p)):
        if c is not None: require(abs(c['p_holm30'] - adjusted) < 1e-12)
