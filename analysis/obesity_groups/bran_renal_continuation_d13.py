"""Numerical kernel on private arrays for the fixed D13 renal course analysis."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from sklearn.linear_model import Ridge

from bran_mimic_linked_snapshot_contract_v1 import FIELDS

ERROR = 'bran_renal_continuation_d13_contract_failed'
SCHEMA = 'bran-renal-continuation-d13-source-v1'
BASE_KEYS = {'state', 'values', 'observed', 'age_value', 'age_lower',
             'age_upper', 'age_kind', 'roles'}
COURSE_KEYS = {'early', 'late', 'early_minutes', 'late_minutes',
               'early_count', 'late_count', 'end_minutes'}
CR = FIELDS.index('creatinine')
GLUCOSE = FIELDS.index('glucose')
SODIUM = FIELDS.index('sodium')
UNSUPPORTED_REASONS = frozenset({
    'paired_fit_support', 'baseline_spline_support', 'fit_design_support',
    'readout_variation', 'paired_source_support', 'conditional_design_support',
    'bootstrap_support'})
P_METHOD = 'two_sided_centered_participant_bootstrap_approximation'


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def floor20(value):
    return int(value // 20 * 20) if value >= 20 else None


def checked(base, course):
    require(type(base) is dict and set(base) == BASE_KEYS
            and type(course) is dict and set(course) == COURSE_KEYS)
    n = len(base['roles'])
    require(n > 0 and base['state'].shape == (n, 192)
            and np.isfinite(base['state']).all()
            and base['values'].shape == base['observed'].shape == (n, 21)
            and base['observed'].dtype == bool
            and np.isfinite(base['values'][base['observed']]).all()
            and base['roles'].shape == (n,)
            and np.isin(base['roles'], (0, 1, 2)).all())
    for name in ('age_value', 'age_lower', 'age_upper', 'age_kind'):
        require(base[name].shape == (n,))
    require(np.isin(base['age_kind'], (0, 1, 2, 3)).all())
    for name in COURSE_KEYS:
        require(course[name].shape == (n,))
    for name in ('early_count', 'late_count'):
        require(course[name].dtype.kind in 'iu' and (course[name] >= 0).all())
    for name in COURSE_KEYS - {'early_count', 'late_count'}:
        require(np.asarray(course[name]).dtype.kind == 'f'
                and not np.isinf(course[name]).any())


def masks(base, course):
    cr = base['values'][:, CR]
    initial = base['observed'][:, CR] & np.isfinite(cr) & (cr > 0)
    early = (initial & (course['early_count'] > 0)
             & np.isfinite(course['early']) & (course['early'] > 0)
             & np.isfinite(course['early_minutes'])
             & (course['early_minutes'] > 1440)
             & (course['early_minutes'] <= 4320)
             & (course['early_minutes'] <= course['end_minutes']))
    pair = (early & (course['late_count'] > 0)
            & np.isfinite(course['late']) & (course['late'] > 0)
            & np.isfinite(course['late_minutes'])
            & (course['late_minutes'] > 4320)
            & (course['late_minutes'] <= 10080)
            & (course['late_minutes'] <= course['end_minutes']))
    return initial, early, pair


def rcs(x, knots):
    k1, k2, k3 = knots
    require(np.isfinite(knots).all() and k1 < k2 < k3)
    h = (np.maximum(x-k1, 0)**3
         - np.maximum(x-k2, 0)**3 * (k3-k1)/(k3-k2)
         + np.maximum(x-k3, 0)**3 * (k2-k1)/(k3-k2))
    return np.column_stack((x, h/((k3-k1)**2)))


def orthobasis(x):
    require(x.ndim == 2 and np.isfinite(x).all())
    norm = np.linalg.norm(x, axis=0)
    u, singular, _ = np.linalg.svd(x/np.where(norm > 0, norm, 1), full_matrices=False)
    tolerance = max(x.shape)*np.finfo(float).eps*(singular[0] if len(singular) else 0)
    rank = int(np.sum(singular > tolerance))
    return u[:, :rank]


def residual(x, y):
    q = orthobasis(x)
    return y-q@(q.T@y), q.shape[1]


@dataclass(slots=True, repr=False)
class Model:
    knots: np.ndarray
    age_fill: np.ndarray
    glucose_fill: float
    sodium_fill: float
    count_mean: float
    count_scale: float
    early_mean: float
    early_time_mean: float
    state_mean: np.ndarray
    state_scale: np.ndarray
    ridge: Ridge
    score_sd: float

    def __repr__(self):
        return '<PrivateD13CourseModel>'

    def __reduce_ex__(self, protocol):
        raise TypeError('private_d13_model_is_not_serializable')


def design(base, course, model):
    n = len(base['roles'])
    cr = base['values'][:, CR]
    logcr = np.log(np.where(base['observed'][:, CR] & (cr > 0), cr,
                            np.exp(model.knots[1])))
    age = np.column_stack((base['age_value'], base['age_lower'], base['age_upper']))
    age_present = np.isfinite(age)
    age = np.where(age_present, age, model.age_fill[None, :])
    require(np.isfinite(age).all() and (age >= 0).all())
    glucose = np.where(base['observed'][:, GLUCOSE], base['values'][:, GLUCOSE], model.glucose_fill)
    sodium = np.where(base['observed'][:, SODIUM], base['values'][:, SODIUM], model.sodium_fill)
    observed_count = base['observed'].sum(axis=1).astype(float)
    early = np.where(np.isfinite(course['early']), course['early'], model.early_mean)
    early_time = np.where(np.isfinite(course['early_minutes']),
                          course['early_minutes'], model.early_time_mean)
    x = np.column_stack((np.ones(n), rcs(logcr, model.knots),
        early-model.early_mean, (early_time-model.early_time_mean)/1440,
        (age-model.age_fill[None, :])/10, (~age_present).astype(float),
        (base['age_kind'] == 1).astype(float),
        (base['age_kind'] == 2).astype(float),
        (base['age_kind'] == 3).astype(float),
        (glucose-model.glucose_fill)/100, (~base['observed'][:, GLUCOSE]).astype(float),
        (sodium-model.sodium_fill)/10, (~base['observed'][:, SODIUM]).astype(float),
        (observed_count-model.count_mean)/model.count_scale))
    require(np.isfinite(x).all())
    return x


def fit_readout(base, course):
    """Fit on MIMIC role 0 paired courses only, without role 2 outcomes."""
    checked(base, course)
    _, _, pair = masks(base, course)
    fit = pair & (base['roles'] == 0)
    if int(fit.sum()) < 80:
        return None, 'paired_fit_support'
    cr = np.log(base['values'][fit, CR])
    knots = np.quantile(cr, (.10, .50, .90))
    if not knots[0] < knots[1] < knots[2]:
        return None, 'baseline_spline_support'
    age = np.column_stack((base['age_value'], base['age_lower'], base['age_upper']))
    age_fill = np.array([np.median(age[fit & np.isfinite(age[:, j]), j])
        if np.any(fit & np.isfinite(age[:, j])) else 0 for j in range(3)])
    fills = []
    for j in (GLUCOSE, SODIUM):
        observed = fit & base['observed'][:, j]
        fills.append(float(np.median(base['values'][observed, j])) if observed.any() else 0.0)
    count = base['observed'].sum(axis=1).astype(float)
    state = base['state'][fit]
    state_mean = state.mean(axis=0)
    state_scale = np.where(state.std(axis=0) > 0, state.std(axis=0), 1)
    model = Model(knots, age_fill, *fills, float(count[fit].mean()),
        float(count[fit].std()) or 1, float(course['early'][fit].mean()),
        float(course['early_minutes'][fit].mean()), state_mean, state_scale,
        Ridge(alpha=1.0, solver='cholesky'), 0.0)
    x = design(base, course, model)[fit]
    y = course['late'][fit]-course['early'][fit]
    y_residual, rank = residual(x, y)
    if len(y)-rank-1 < 20:
        return None, 'fit_design_support'
    model.ridge.fit((state-state_mean)/state_scale, y_residual)
    prediction = model.ridge.predict((state-state_mean)/state_scale)
    model.score_sd = float(np.std(prediction))
    if not math.isfinite(model.score_sd) or model.score_sd <= 0:
        return None, 'readout_variation'
    return model, None


def slope(x, score, y):
    require(x.ndim == 2 and score.shape == y.shape == (len(x),)
            and np.isfinite(x).all() and np.isfinite(score).all()
            and np.isfinite(y).all())
    q = orthobasis(x)
    if orthobasis(np.column_stack((x, score))).shape[1] != q.shape[1]+1:
        return None
    df = len(y)-q.shape[1]-1
    if df < 20:
        return None
    s = score-q@(q.T@score)
    yy = y-q@(q.T@y)
    denom = float(s@s)
    if not math.isfinite(denom) or denom <= 0:
        return None
    return float((s@yy)/denom)


def bootstrap(x, score, y, seed, draws):
    require(type(seed) is int and seed >= 0 and type(draws) is int and draws == 1000)
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(draws):
        ids = rng.integers(0, len(y), len(y))
        value = slope(x[ids], score[ids], y[ids])
        if value is not None:
            result.append(value)
    return np.asarray(result, dtype=float)


def unsupported(source, reason):
    require(source in ('mimic', 'eicu') and type(reason) is str
            and reason in UNSUPPORTED_REASONS)
    return {'schema': SCHEMA, 'source': source, 'status': 'unsupported',
            'reason': reason, 'centered_bootstrap_p_approx': 1.0,
            'patient_level_output_emitted': False}


def _fingerprint(base, mask):
    """Measured first-day description of the paired cohort, not a state phenotype."""
    report = {}
    for j, name in enumerate(FIELDS):
        observed = mask & base['observed'][:, j]
        missing = mask & ~base['observed'][:, j]
        if int(observed.sum()) < 40 or 0 < int(missing.sum()) < 20:
            report[name] = {'status': 'unsupported_measurement'}
        else:
            report[name] = {'status': 'descriptive',
                'mean_observed': float(np.mean(base['values'][observed, j])),
                'observed_lower_bound_20': floor20(int(observed.sum())),
                'missing_lower_bound_20': floor20(int(missing.sum())) if missing.any() else 0}
    return report


def analyze_source(model, base, course, source, seed, draws=1000):
    require(type(model) is Model and source in ('mimic', 'eicu'))
    checked(base, course)
    _, early, pair = masks(base, course)
    fit = pair & (base['roles'] == 0)
    test = pair & (base['roles'] == 2)
    if int(pair.sum()) < 400 or int(test.sum()) < 40 or (source == 'mimic' and int(fit.sum()) < 80):
        return unsupported(source, 'paired_source_support')
    x = design(base, course, model)
    score = model.ridge.predict((base['state']-model.state_mean)/model.state_scale)/model.score_sd
    y = course['late'][test]-course['early'][test]
    estimate = slope(x[test], score[test], y)
    if estimate is None:
        return unsupported(source, 'conditional_design_support')
    draws_array = bootstrap(x[test], score[test], y, seed, draws)
    if len(draws_array) < 900:
        return unsupported(source, 'bootstrap_support')
    centered = draws_array-estimate
    p_approx = float((1+np.sum(np.abs(centered) >= abs(estimate)))/(len(draws_array)+1))
    early_test = early & (base['roles'] == 2)
    late_test = pair & (base['roles'] == 2)
    unavailable = int((early_test & ~pair).sum())
    availability = ({'status': 'descriptive',
        'early_known_lower_bound_20': floor20(int(early_test.sum())),
        'paired_lower_bound_20': floor20(int(late_test.sum())),
        'late_missing_lower_bound_20': floor20(unavailable)}
        if unavailable >= 20 else {'status': 'small_complement_suppressed'})
    full = test & (course['end_minutes'] >= 10080)
    full_slope = slope(x[full], score[full], course['late'][full]-course['early'][full]) if int(full.sum()) >= 40 else None
    gap = course['late_minutes'][test]-course['early_minutes'][test]
    require((gap > 0).all())
    rate = 1440*y/gap
    rate_slope = slope(x[test], score[test], rate)
    result = {'schema': SCHEMA, 'source': source, 'status': 'evaluated',
        'support': {'paired_lower_bound_20': floor20(int(pair.sum())),
                    'fit_lower_bound_20': floor20(int(fit.sum())) if source == 'mimic' else None,
                    'test_lower_bound_20': floor20(int(test.sum()))},
        'observed_transition_mean_mg_dL': float(y.mean()),
        'slope_mg_dL_per_discovery_score_sd': estimate,
        'slope_ci95': np.quantile(draws_array, (.025, .975)).tolist(),
        'centered_bootstrap_p_approx': p_approx,
        'holm_centered_bootstrap_p_approx': None,
        'p_method': P_METHOD, 'valid_bootstraps': int(len(draws_array)),
        'availability': availability,
        'timing': {'early_last_mean_hours': float(np.mean(course['early_minutes'][test])/60),
                   'late_last_mean_hours': float(np.mean(course['late_minutes'][test])/60)},
        'secondary_full_window': ({'status': 'descriptive', 'slope': full_slope}
                                  if full_slope is not None else {'status': 'unsupported'}),
        'secondary_elapsed_rate': ({'status': 'descriptive', 'slope_mg_dL_day': rate_slope}
                                   if rate_slope is not None else {'status': 'unsupported'}),
        'cohort_baseline_fingerprint_21': _fingerprint(base, test),
        'patient_level_output_emitted': False}
    validate_report(result)
    return result


def holm_two(reports):
    require(type(reports) is dict and set(reports) == {'mimic', 'eicu'})
    ordered = sorted(reports, key=lambda source: reports[source]['centered_bootstrap_p_approx'])
    first, second = ordered
    adjusted_first = min(1.0, 2*reports[first]['centered_bootstrap_p_approx'])
    adjusted_second = max(adjusted_first, reports[second]['centered_bootstrap_p_approx'])
    for name, value in ((first, adjusted_first), (second, adjusted_second)):
        if reports[name]['status'] == 'evaluated':
            reports[name]['holm_centered_bootstrap_p_approx'] = float(value)
    validate_aggregate(reports)
    return reports


def validate_report(report):
    require(type(report) is dict and report.get('schema') == SCHEMA
            and report.get('source') in ('mimic', 'eicu')
            and report.get('patient_level_output_emitted') is False)
    if report.get('status') == 'unsupported':
        require(set(report) == {'schema', 'source', 'status', 'reason',
                                'centered_bootstrap_p_approx',
                                'patient_level_output_emitted'}
                and type(report['reason']) is str
                and report['reason'] in UNSUPPORTED_REASONS
                and report['centered_bootstrap_p_approx'] == 1.0)
        return True
    require(report.get('status') == 'evaluated' and set(report) == {
        'schema', 'source', 'status', 'support', 'observed_transition_mean_mg_dL',
        'slope_mg_dL_per_discovery_score_sd', 'slope_ci95',
        'centered_bootstrap_p_approx', 'holm_centered_bootstrap_p_approx',
        'p_method', 'valid_bootstraps', 'availability', 'timing',
        'secondary_full_window', 'secondary_elapsed_rate',
        'cohort_baseline_fingerprint_21', 'patient_level_output_emitted'})
    require(type(report['valid_bootstraps']) is int
            and 900 <= report['valid_bootstraps'] <= 1000
            and report['p_method'] == P_METHOD
            and 0 <= report['centered_bootstrap_p_approx'] <= 1
            and (report['holm_centered_bootstrap_p_approx'] is None
                 or report['centered_bootstrap_p_approx']
                    <= report['holm_centered_bootstrap_p_approx'] <= 1)
            and len(report['slope_ci95']) == 2
            and set(report['cohort_baseline_fingerprint_21']) == set(FIELDS))
    support = report['support']
    require(type(support) is dict and set(support) == {
        'paired_lower_bound_20', 'fit_lower_bound_20', 'test_lower_bound_20'}
        and type(support['paired_lower_bound_20']) is int
        and support['paired_lower_bound_20'] >= 400
        and support['paired_lower_bound_20'] % 20 == 0
        and type(support['test_lower_bound_20']) is int
        and support['test_lower_bound_20'] >= 40
        and support['test_lower_bound_20'] % 20 == 0)
    if report['source'] == 'mimic':
        require(type(support['fit_lower_bound_20']) is int
                and support['fit_lower_bound_20'] >= 80
                and support['fit_lower_bound_20'] % 20 == 0)
    else:
        require(support['fit_lower_bound_20'] is None)
    availability = report['availability']
    require(type(availability) is dict
            and availability.get('status') in ('descriptive', 'small_complement_suppressed'))
    if availability['status'] == 'small_complement_suppressed':
        require(set(availability) == {'status'})
    else:
        require(set(availability) == {'status', 'early_known_lower_bound_20',
                                    'paired_lower_bound_20', 'late_missing_lower_bound_20'})
        for key in ('early_known_lower_bound_20', 'paired_lower_bound_20',
                    'late_missing_lower_bound_20'):
            require(type(availability[key]) is int and availability[key] >= 20
                    and availability[key] % 20 == 0)
    require(type(report['timing']) is dict and set(report['timing']) ==
            {'early_last_mean_hours', 'late_last_mean_hours'})
    require(24 < report['timing']['early_last_mean_hours'] <= 72
            and 72 < report['timing']['late_last_mean_hours'] <= 168)
    for key, value_key in (('secondary_full_window', 'slope'),
                           ('secondary_elapsed_rate', 'slope_mg_dL_day')):
        item = report[key]
        require(type(item) is dict and item.get('status') in ('descriptive', 'unsupported'))
        if item['status'] == 'unsupported':
            require(set(item) == {'status'})
        else:
            require(set(item) == {'status', value_key}
                    and type(item[value_key]) in (int, float)
                    and math.isfinite(item[value_key]))
    for item in report['cohort_baseline_fingerprint_21'].values():
        require(type(item) is dict and item.get('status') in
                ('descriptive', 'unsupported_measurement'))
        if item['status'] == 'unsupported_measurement':
            require(set(item) == {'status'})
        else:
            require(set(item) == {'status', 'mean_observed',
                                  'observed_lower_bound_20', 'missing_lower_bound_20'}
                    and type(item['mean_observed']) in (int, float)
                    and math.isfinite(item['mean_observed'])
                    and type(item['observed_lower_bound_20']) is int
                    and item['observed_lower_bound_20'] >= 40
                    and item['observed_lower_bound_20'] % 20 == 0
                    and type(item['missing_lower_bound_20']) is int
                    and (item['missing_lower_bound_20'] == 0
                         or item['missing_lower_bound_20'] >= 20
                            and item['missing_lower_bound_20'] % 20 == 0))
    for value in (report['observed_transition_mean_mg_dL'],
                  report['slope_mg_dL_per_discovery_score_sd'], *report['slope_ci95'],
                  report['timing']['early_last_mean_hours'], report['timing']['late_last_mean_hours']):
        require(type(value) in (float, int) and math.isfinite(value))
    require(report['slope_ci95'][0] <= report['slope_ci95'][1])
    return True


def validate_aggregate(reports):
    require(type(reports) is dict and set(reports) == {'mimic', 'eicu'})
    for name, report in reports.items():
        validate_report(report)
        require(report['source'] == name)
        if report['status'] == 'evaluated':
            require(type(report['holm_centered_bootstrap_p_approx']) is float)
    return True
