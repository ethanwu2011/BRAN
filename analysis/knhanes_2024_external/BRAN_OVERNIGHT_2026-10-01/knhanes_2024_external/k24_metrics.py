"""Aggregate 2024 metrics. Inputs are private arrays and outputs are fixed-schema summaries.

Survey intervals treat the fitted predictions as fixed. They capture 2024
sampling design uncertainty and not fitting or selection uncertainty.
The secondary calibration metrics use the same bootstrap weight draws as the
AUROC intervals.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import t as student_t

from k24_common import (CALIBRATION_MAX_ITER, CALIBRATION_PROBABILITY_CLIP, CALIBRATION_TOLERANCE, DOMAINS,
                        ENDPOINTS, ENDPOINTS_NOT_MEASURED_2024, HB_ARMS, HB_CONTRASTS, HB_TASK, LE_ARMS,
                        NATIVE_TRANSFER_ARM, PATTERNS, PRIMARY_PATTERNS, SCREEN_ARMS, SCREEN_CONTRASTS, adult,
                        floor_count, require)
from bran_knhanes_screening_evaluation_v1 import _AUC, _bootstrap_weights
from bran_knhanes_survey_v1 import estimate_mae_difference, estimate_mean

ANAEMIA_CUTOFF = {1.0: 13.0, 2.0: 12.0}
HB_BANDS = (-np.inf, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, np.inf)
BAND_NAMES = ('below_11', '11_to_12', '12_to_13', '13_to_14', '14_to_15', '15_to_16', '16_and_above')
CALIBRATION_CHUNK = 200
CALIBRATION_STEP_MAX = 5.0


def suppressed(reason):
    return {'status': 'suppressed', 'reason': reason}


def not_measured_2024():
    """Status record for the endpoints dropped because their labels are absent in 2024."""
    return {e: {'status': 'not_measured_2024', 'label': spec[0], 'fitted_on_2022_2023': False,
                'scored_on_2024': False} for e, spec in ENDPOINTS_NOT_MEASURED_2024.items()}


# Calibration

def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), CALIBRATION_PROBABILITY_CLIP, 1.0 - CALIBRATION_PROBABILITY_CLIP)
    return np.log(p) - np.log1p(-p)


def logistic_recalibration(x, y, w, slope, start=(0.0, 1.0)):
    """Weighted logistic recalibration for every row of ``w`` (weight sets by people).

    With ``slope`` the model is logit P(y = 1) = a + b x. Without it the model is
    logit P(y = 1) = a + x with x as offset, and b stays 1. Returns (rows, 2)
    holding (a, b). A weight set without both outcomes, with a singular
    information matrix or without convergence returns NaN.
    """
    w = np.asarray(w, dtype=np.float64)
    require(w.ndim == 2 and w.shape[1] == len(x) == len(y), 'calibration_shape')
    k = w.shape[0]
    total = w.sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        wn = w / total[:, None]
        share = wn @ y
    ok = np.isfinite(total) & (total > 0.0) & np.isfinite(share) & (share > 0.0) & (share < 1.0)
    a = np.full(k, float(start[0]))
    b = np.full(k, float(start[1]) if slope else 1.0)
    converged = np.zeros(k, dtype=bool)
    active = np.flatnonzero(ok)
    xx = x * x
    for _ in range(CALIBRATION_MAX_ITER):
        if active.size == 0:
            break
        ww = wn[active]
        p = expit(a[active, None] + b[active, None] * x[None, :])
        r = ww * (y[None, :] - p)
        v = ww * (p * (1.0 - p))
        g0 = r.sum(axis=1)
        h00 = v.sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
            if slope:
                g1, h01, h11 = r @ x, v @ x, v @ xx
                det = h00 * h11 - h01 * h01
                da = (h11 * g0 - h01 * g1) / det
                db = (h00 * g1 - h01 * g0) / det
                bad = ~(np.isfinite(da) & np.isfinite(db)) | ~(det > 0.0)
            else:
                da = g0 / h00
                db = np.zeros_like(da)
                bad = ~np.isfinite(da) | ~(h00 > 0.0)
        size = np.where(bad, 0.0, np.maximum(np.abs(da), np.abs(db)))
        scale = np.where(size > CALIBRATION_STEP_MAX, CALIBRATION_STEP_MAX / np.maximum(size, 1e-300), 1.0)
        a[active] += np.where(bad, 0.0, da * scale)
        b[active] += np.where(bad, 0.0, db * scale)
        done = ~bad & (size < CALIBRATION_TOLERANCE)
        converged[active[done]] = True
        ok[active[bad]] = False
        active = active[~(done | bad)]
    good = ok & converged & np.isfinite(a) & np.isfinite(b)
    out = np.full((k, 2), np.nan)
    out[good, 0] = a[good]
    out[good, 1] = b[good]
    return out


def screening_calibration(score, y, dom, weight, boots, minimum):
    """Calibration intercept (offset model) and slope for one screening arm in one cell."""
    idx = np.flatnonzero(dom)
    x = _logit(score[idx])
    yy = np.asarray(y[idx], dtype=np.float64)
    require(bool(np.isfinite(x).all()) and bool(np.isin(yy, (0.0, 1.0)).all()), 'calibration_inputs_invalid')
    out = {}
    for name, slope, column in (('intercept', False, 0), ('slope', True, 1)):
        point = logistic_recalibration(x, yy, weight[idx][None, :], slope)[0]
        start = tuple(point) if bool(np.isfinite(point).all()) else (0.0, 1.0)
        draws = np.concatenate([logistic_recalibration(x, yy, boots[i:i + CALIBRATION_CHUNK][:, idx], slope, start)
                                for i in range(0, len(boots), CALIBRATION_CHUNK)])
        out[name] = interval(point[column], draws[:, column], minimum)
    return out


def _linear_calibration(yc, pc, offset, w):
    """Calibration in the large and least-squares slope for every row of ``w``."""
    with np.errstate(invalid='ignore', divide='ignore'):
        sw = w.sum(axis=1)
        my, mp = (w @ yc) / sw, (w @ pc) / sw
        var = (w @ (pc * pc)) / sw - mp * mp
        cov = (w @ (pc * yc)) / sw - mp * my
        citl = my - mp + offset
        slope = np.where(var > 1e-12, cov / var, np.nan)
    citl = np.where(sw > 0.0, citl, np.nan)
    return citl, slope


def hb_calibration(prediction, hb, dom, weight, boots, minimum):
    """Measured minus predicted mean and slope of measured on predicted hemoglobin for one arm."""
    idx = np.flatnonzero(dom)
    yv, pv, w0 = hb[idx], np.asarray(prediction[idx], dtype=np.float64), weight[idx]
    require(bool(np.isfinite(yv).all()) and bool(np.isfinite(pv).all()), 'calibration_inputs_invalid')
    my0, mp0 = float(np.sum(w0 * yv) / np.sum(w0)), float(np.sum(w0 * pv) / np.sum(w0))
    yc, pc = yv - my0, pv - mp0
    offset = my0 - mp0
    citl0, slope0 = _linear_calibration(yc, pc, offset, w0[None, :])
    parts = [_linear_calibration(yc, pc, offset, boots[i:i + CALIBRATION_CHUNK][:, idx])
             for i in range(0, len(boots), CALIBRATION_CHUNK)]
    citl = np.concatenate([q[0] for q in parts])
    slope = np.concatenate([q[1] for q in parts])
    out = {'calibration_in_the_large_g_dl': interval(citl0[0], citl, minimum)}
    out['slope'] = (suppressed('constant_prediction_slope_undefined') if float(np.ptp(pv)) == 0.0
                    else interval(slope0[0], slope, minimum))
    return out


def bootstrap_matrix(cohort, params):
    b = params['bootstrap']
    rng = np.random.default_rng(b['seed'])
    return np.stack([_bootstrap_weights(cohort.weight, cohort.stratum, cohort.psu, rng) for _ in range(b['draws'])])


def auc_draws(auc, boots):
    """Vectorized equivalent of ``_AUC.value`` for every bootstrap weight row."""
    w = boots[:, auc.order]
    starts = np.flatnonzero(np.r_[True, np.diff(auc.groups) != 0])
    pos = np.add.reduceat(w * auc.label[None, :], starts, axis=1)
    neg = np.add.reduceat(w * (1.0 - auc.label[None, :]), starts, axis=1)
    tp, tn = pos.sum(axis=1), neg.sum(axis=1)
    below = np.cumsum(neg, axis=1) - neg
    with np.errstate(invalid='ignore', divide='ignore'):
        value = np.sum(pos * (below + 0.5 * neg), axis=1) / (tp * tn)
    value[~((tp > 0) & (tn > 0))] = np.nan
    return value


class AUCCell:
    def __init__(self, score, y, domain, weight, boots):
        self.auc = _AUC(score, y, domain)
        self.point = self.auc.value(weight)
        self.draws = auc_draws(self.auc, boots)


def interval(point, draws, minimum):
    usable = draws[np.isfinite(draws)]
    if not np.isfinite(point) or usable.size < minimum:
        return suppressed('insufficient_valid_bootstrap_draws')
    lo, hi = (float(v) for v in np.quantile(usable, (0.025, 0.975)))
    return {'status': 'released', 'point': float(point), 'ci95': [lo, hi],
            'valid_draws_floor': int(usable.size // 10 * 10)}


def survey(value, cohort, domain):
    est = estimate_mean(np.where(domain, value, 0.0), cohort.weight, cohort.stratum, cohort.psu, domain)
    return est


def survey_metric(value, cohort, domain, proportion=False):
    if int(domain.sum()) < 20:
        return suppressed('count_below_20')
    est = survey(value, cohort, domain)
    lo, hi = float(est.ci95[0]), float(est.ci95[1])
    out = {'status': 'released', 'estimate': float(est.mean), 'ci95': [lo, hi]}
    if proportion and (lo < 0.0 or hi > 1.0):
        out['ci95'] = [max(0.0, lo), min(1.0, hi)]
        out['interval_truncated_to_unit'] = True
    return out


def domain_mask(cohort, d):
    return cohort.sex_domain(d)


# Hemoglobin

def hb_common_support(pred, cohort):
    rows = pred.rows[HB_TASK]
    common = cohort.hb_eligible.copy()
    for p in PATTERNS:
        common &= rows[p]
    return common


def _arm_error_block(prediction, cohort, domain):
    err = prediction - cohort.hb
    block = {'mae': survey_metric(np.abs(err), cohort, domain), 'bias': survey_metric(err, cohort, domain)}
    if block['mae']['status'] == 'released':
        block['rmse'] = float(np.sqrt(survey(err ** 2, cohort, domain).mean))
    return block


def hb_contrast(cohort, a, b, domain, margin=None):
    if int(domain.sum()) < 20:
        return suppressed('count_below_20')
    est = estimate_mae_difference(cohort.hb, np.where(domain, a, 0.0), np.where(domain, b, 0.0),
                                  cohort.weight, cohort.stratum, cohort.psu, domain)
    out = {'status': 'released', 'estimate': float(est.mean), 'ci95': [float(est.ci95[0]), float(est.ci95[1])]}
    if margin is not None:
        se = float(np.sqrt(est.variance))
        p = float(student_t.cdf((est.mean - margin) / se, est.degrees_freedom)) if se > 0 else (0.0 if est.mean < margin else 1.0)
        out['one_sided_p_noninferiority'] = p
        out['margin_g_dl'] = margin
        out['decision'] = 'noninferior' if est.ci95[1] < margin else 'not_shown_noninferior'
    return out


def anaemia_block(scores, cohort, domain, boots, params):
    base = domain & cohort.anaemia_domain
    y = cohort.anaemia.astype(np.float64)
    pos, neg = int(np.count_nonzero(base & cohort.anaemia)), int(np.count_nonzero(base & ~cohort.anaemia))
    out = {'anaemic': floor_count(pos), 'not_anaemic': floor_count(neg)}
    if pos < 20 or neg < 20:
        out['status'] = 'suppressed'
        out['reason'] = 'count_below_20'
        return out
    out['status'] = 'released'
    cutoff = np.where(cohort.sex == 1.0, ANAEMIA_CUTOFF[1.0], ANAEMIA_CUTOFF[2.0])
    minimum = params['bootstrap']['minimum_valid']
    arms = {}
    for arm in HB_ARMS:
        pred = scores[arm]
        score = np.where(base, cutoff - pred, 0.0)
        cell = AUCCell(score, y, base, cohort.weight, boots)
        flag = (pred < cutoff).astype(np.float64)
        arms[arm] = {'auroc': interval(cell.point, cell.draws, minimum),
                     'sensitivity': survey_metric(flag, cohort, base & cohort.anaemia, True),
                     'specificity': survey_metric(1.0 - flag, cohort, base & ~cohort.anaemia, True)}
        predicted_pos = base & (pred < cutoff)
        arms[arm]['ppv'] = survey_metric(y, cohort, predicted_pos, True)
        arms[arm]['npv'] = survey_metric(1.0 - y, cohort, base & ~(pred < cutoff), True)
    out['arms'] = arms
    out['score'] = 'sex-specific WHO cutoff minus predicted haemoglobin'
    return out


def hemoglobin(pred, cohort, boots, params):
    common = hb_common_support(pred, cohort)
    margin = params['key_secondaries']['hb']['noninferiority_margin_g_dl']
    denominator = cohort.hb_eligible & cohort.input_eligible
    out = {'support': {d: floor_count(int((common & domain_mask(cohort, d)).sum())) for d in DOMAINS},
           'coverage_retention': (float(cohort.weight[common].sum() / cohort.weight[denominator].sum())
                                  if denominator.any() and int(common.sum()) >= 20 else suppressed('count_below_20')),
           'patterns': {}}
    for p in PATTERNS:
        scores = pred.scores[HB_TASK][p]
        block = {}
        for d in DOMAINS:
            dom = common & domain_mask(cohort, d)
            cell = {'n': floor_count(int(dom.sum()))}
            if int(dom.sum()) < 20:
                cell['status'] = 'suppressed'
                block[d] = cell
                continue
            cell['status'] = 'released'
            cell['arms'] = {arm: _arm_error_block(scores[arm], cohort, dom) for arm in HB_ARMS}
            cell['calibration'] = {arm: hb_calibration(scores[arm], cohort.hb, dom, cohort.weight, boots,
                                                       params['bootstrap']['minimum_valid']) for arm in HB_ARMS}
            low = dom & cohort.anaemia & cohort.anaemia_domain
            cell['anaemic_stratum'] = ({'n': floor_count(int(low.sum())),
                                        'arms': {arm: _arm_error_block(scores[arm], cohort, low) for arm in HB_ARMS}}
                                       if int(low.sum()) >= 20 else {'n': floor_count(int(low.sum())), 'status': 'suppressed'})
            cell['contrasts'] = {}
            for a, b in HB_CONTRASTS:
                key = f'{a}_minus_{b}'
                is_key = (p == params['key_secondaries']['hb']['pattern'] and
                          [a, b] == params['key_secondaries']['hb']['contrast'])
                cell['contrasts'][key] = hb_contrast(cohort, scores[a], scores[b], dom, margin if is_key else None)
            cell['anaemia_detection'] = anaemia_block(scores, cohort, dom, boots, params)
            if p == 'natural':
                bands = {}
                for lo, hi, name in zip(HB_BANDS[:-1], HB_BANDS[1:], BAND_NAMES):
                    band = dom & (cohort.hb >= lo) & (cohort.hb < hi)
                    bands[name] = ({'n': floor_count(int(band.sum())),
                                    'bias': {arm: survey_metric(scores[arm] - cohort.hb, cohort, band) for arm in HB_ARMS}}
                                   if int(band.sum()) >= 20 else {'n': floor_count(int(band.sum())), 'status': 'suppressed'})
                cell['calibration_bias_by_true_band'] = bands
            block[d] = cell
        out['patterns'][p] = block
    return out


# Screening

def screening(pred, cohort, boots, params, supported):
    floor = params['gates']['test_endpoint_min_positive_negative']
    minimum = params['bootstrap']['minimum_valid']
    endpoints, cells, panels = {}, {}, {d: [] for d in DOMAINS}
    for e in ENDPOINTS:
        if not supported.get(e):
            endpoints[e] = {'status': 'suppressed_train_support'}
            continue
        y = cohort.labels[e]
        known = np.isfinite(y)
        rows = pred.rows[e]
        common = known.copy()
        for p in PATTERNS:
            common &= rows[p]
        yy = np.where(known, y, 0.0)
        entry = {'support': {}, 'patterns': {}}
        natural_known = known & adult(cohort.age, ENDPOINTS[e][1])
        for d in DOMAINS:
            dom = common & domain_mask(cohort, d)
            pos, neg = int(np.count_nonzero(dom & (yy == 1))), int(np.count_nonzero(dom & (yy == 0)))
            entry['support'][d] = {'positives': floor_count(pos), 'negatives': floor_count(neg)}
            if pos >= floor and neg >= floor:
                panels[d].append(e)
        if e not in panels['all']:
            endpoints[e] = {'status': 'suppressed_test_support', 'support': entry['support']}
            continue
        entry['status'] = 'released'
        entry['coverage_retention'] = float(cohort.weight[common].sum() / cohort.weight[natural_known].sum())
        cells[e] = {}
        arms = SCREEN_ARMS + ((NATIVE_TRANSFER_ARM,) if e == 'hypertension' else ())
        for p in PATTERNS:
            entry['patterns'][p] = {}
            cells[e][p] = {}
            for d in DOMAINS:
                if e not in panels[d]:
                    entry['patterns'][p][d] = suppressed('count_below_20')
                    continue
                dom = common & domain_mask(cohort, d)
                c = {arm: AUCCell(np.where(dom, pred.scores[e][p][arm], 0.0), yy, dom, cohort.weight, boots)
                     for arm in arms}
                cells[e][p][d] = c
                block = {'arms': {arm: interval(c[arm].point, c[arm].draws, minimum) for arm in arms},
                         'contrasts': {f'{a}_minus_{b}': interval(c[a].point - c[b].point, c[a].draws - c[b].draws, minimum)
                                       for a, b in SCREEN_CONTRASTS},
                         'calibration': {arm: screening_calibration(pred.scores[e][p][arm], yy, dom, cohort.weight,
                                                                    boots, minimum) for arm in arms}}
                if NATIVE_TRANSFER_ARM in arms:
                    block['native_transfer_label'] = ('secondary, high blood pressure native head transferred to '
                                                      'physician hypertension with changed ascertainment')
                entry['patterns'][p][d] = block
        endpoints[e] = entry
    macro = {}
    for d in DOMAINS:
        panel = [e for e in panels[d] if e in cells]
        macro[d] = {'panel': panel}
        if not panel:
            macro[d]['status'] = 'suppressed'
            continue
        per_pattern = {}
        for p in PATTERNS:
            point = {arm: float(np.mean([cells[e][p][d][arm].point for e in panel])) for arm in SCREEN_ARMS}
            draws = {arm: np.mean(np.stack([cells[e][p][d][arm].draws for e in panel]), axis=0) for arm in SCREEN_ARMS}
            per_pattern[p] = (point, draws)
        macro[d]['patterns'] = {p: {'arms': {arm: interval(pt[arm], dr[arm], minimum) for arm in SCREEN_ARMS},
                                    'contrasts': {f'{a}_minus_{b}': interval(pt[a] - pt[b], dr[a] - dr[b], minimum)
                                                  for a, b in SCREEN_CONTRASTS}}
                                for p, (pt, dr) in per_pattern.items()}
        for name, subset in (('primary_three_pattern_average', PRIMARY_PATTERNS), ('five_pattern_average', PATTERNS)):
            pt = {arm: float(np.mean([per_pattern[p][0][arm] for p in subset])) for arm in SCREEN_ARMS}
            dr = {arm: np.mean(np.stack([per_pattern[p][1][arm] for p in subset]), axis=0) for arm in SCREEN_ARMS}
            macro[d][name] = {'patterns': list(subset),
                              'arms': {arm: interval(pt[arm], dr[arm], minimum) for arm in SCREEN_ARMS},
                              'contrasts': {f'{a}_minus_{b}': interval(pt[a] - pt[b], dr[a] - dr[b], minimum)
                                            for a, b in SCREEN_CONTRASTS}}
    primary = {'estimand': params['primary']['estimand'], 'margin': params['primary']['noninferiority_margin'],
               'panel': macro['all'].get('panel', [])}
    result = macro['all'].get('primary_three_pattern_average', {}).get('contrasts', {}).get(
        'bran_state_logistic_minus_raw_gbm_masktrained', suppressed('no_panel'))
    primary['result'] = result
    if result.get('status') == 'released':
        lo = result['ci95'][0]
        primary['decision'] = 'noninferior' if lo > params['primary']['noninferiority_margin'] else 'not_shown_noninferior'
        primary['superiority_descriptive'] = bool(lo > 0)
    else:
        primary['decision'] = 'not_estimable'
    return {'endpoints': endpoints, 'macro': macro, 'primary': primary,
            'not_measured_2024': not_measured_2024()}, cells


# Label efficiency

def label_efficiency(pred, cohort, boots, params, panel):
    le = params['label_efficiency']
    minimum = params['bootstrap']['minimum_valid']
    sizes = [str(s) for s in le['sizes']] + (['all'] if le['include_all'] else [])
    out = {'panel': list(panel), 'sizes': {}}
    yy = {e: np.where(np.isfinite(cohort.labels[e]), cohort.labels[e], 0.0) for e in panel}
    common = {}
    for e in panel:
        c = np.isfinite(cohort.labels[e])
        for p in PATTERNS:
            c &= pred.rows[e][p]
        common[e] = c
    key_draws = None
    for size in sizes:
        expected = 1 if size == 'all' else le['repeats']
        if not panel or any(len(pred.label_efficiency.get(e, {}).get(size, [])) != expected for e in panel):
            out['sizes'][size] = suppressed('incomplete_repeats_for_panel')
            continue
        reps = []
        for r in range(expected):
            point, draws = {}, {}
            for arm in LE_ARMS:
                cs = [AUCCell(np.where(common[e], pred.label_efficiency[e][size][r][arm].astype(np.float64), 0.0),
                              yy[e], common[e], cohort.weight, boots) for e in panel]
                point[arm] = float(np.mean([c.point for c in cs]))
                draws[arm] = np.mean(np.stack([c.draws for c in cs]), axis=0)
            sex_points = {}
            for d in ('men', 'women'):
                sex_panel = [e for e in panel if int(np.count_nonzero(common[e] & domain_mask(cohort, d) & (yy[e] == 1))) >= 20
                             and int(np.count_nonzero(common[e] & domain_mask(cohort, d) & (yy[e] == 0))) >= 20]
                sex_points[d] = {arm: (float(np.mean([_AUC(np.where(common[e] & domain_mask(cohort, d),
                                                                    pred.label_efficiency[e][size][r][arm].astype(np.float64), 0.0),
                                                           yy[e], common[e] & domain_mask(cohort, d)).value(cohort.weight)
                                                      for e in sex_panel])) if sex_panel else None)
                                   for arm in LE_ARMS}
            reps.append((point, draws, sex_points))
        mean_point = {arm: float(np.mean([r[0][arm] for r in reps])) for arm in LE_ARMS}
        mean_draws = {arm: np.mean(np.stack([r[1][arm] for r in reps]), axis=0) for arm in LE_ARMS}
        cell = {'repeats': expected,
                'arms': {arm: interval(mean_point[arm], mean_draws[arm], minimum) for arm in LE_ARMS},
                'repeat_sd': {arm: (float(np.std([r[0][arm] for r in reps], ddof=1)) if expected > 1 else 0.0)
                              for arm in LE_ARMS},
                'contrasts': {f'bran_state_logistic_minus_{b}': interval(mean_point['bran_state_logistic'] - mean_point[b],
                                                                         mean_draws['bran_state_logistic'] - mean_draws[b], minimum)
                              for b in LE_ARMS[1:]},
                'by_sex_point_estimates': {d: {arm: (float(np.mean([r[2][d][arm] for r in reps]))
                                                     if all(r[2][d][arm] is not None for r in reps) else None)
                                               for arm in LE_ARMS} for d in ('men', 'women')}}
        out['sizes'][size] = cell
        if size == str(params['key_secondaries']['label_efficiency']['size']):
            a, b = params['key_secondaries']['label_efficiency']['contrast']
            key_draws = (mean_point[a] - mean_point[b], mean_draws[a] - mean_draws[b])
    return out, key_draws


def holm(pvalues):
    names = sorted(pvalues, key=lambda k: pvalues[k])
    adjusted, running = {}, 0.0
    m = len(names)
    for i, name in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvalues[name]))
        adjusted[name] = running
    return adjusted


def key_secondaries(hb_block, le_key, params):
    out = {'family': params['key_secondaries']['family']}
    hb = hb_block['patterns']['natural'].get('all', {}).get('contrasts', {}).get('r7_state_ridge_minus_raw_gbm')
    out['hb'] = hb if hb is not None else suppressed('not_estimable')
    if le_key is None:
        out['label_efficiency'] = suppressed('not_estimable')
    else:
        point, draws = le_key
        usable = draws[np.isfinite(draws)]
        res = interval(point, draws, params['bootstrap']['minimum_valid'])
        if res['status'] == 'released':
            res['one_sided_p_positive'] = float((1 + np.count_nonzero(usable <= 0)) / (1 + usable.size))
            res['decision'] = 'positive' if res['ci95'][0] > 0 else 'not_shown_positive'
        out['label_efficiency'] = res
    p = {}
    if out['hb'].get('status') == 'released' and 'one_sided_p_noninferiority' in out['hb']:
        p['hb'] = out['hb']['one_sided_p_noninferiority']
    if out['label_efficiency'].get('status') == 'released':
        p['label_efficiency'] = out['label_efficiency']['one_sided_p_positive']
    out['holm_adjusted_p'] = holm(p) if len(p) == 2 else suppressed('family_incomplete')
    out['holm_alpha_one_sided'] = 0.025
    if len(p) == 2:
        out['holm_met'] = {k: bool(v < 0.025) for k, v in out['holm_adjusted_p'].items()}
    return out


def populations(train, test, fitted):
    def counts(c):
        a = (c.age >= 19) & (c.age <= 79)
        return {'positive_weight_participants': floor_count(c.n), 'adults_19_to_79': floor_count(int(a.sum())),
                'hb_target_eligible': {d: floor_count(int((c.hb_eligible & c.sex_domain(d)).sum())) for d in DOMAINS},
                'anaemia_domain': {d: {'anaemic': floor_count(int((c.anaemia_domain & c.anaemia & c.sex_domain(d)).sum())),
                                       'not_anaemic': floor_count(int((c.anaemia_domain & ~c.anaemia & c.sex_domain(d)).sum()))}
                                   for d in DOMAINS},
                'endpoint_labels_known': {e: {'positives': floor_count(int(np.count_nonzero(c.labels[e] == 1))),
                                              'negatives': floor_count(int(np.count_nonzero(c.labels[e] == 0)))}
                                          for e in ENDPOINTS}}
    return {'train_2022_2023': counts(train), 'test_2024': counts(test),
            'train_supported_endpoints': [e for e in ENDPOINTS if fitted.supported.get(e)],
            'endpoints_analysed_2024': list(ENDPOINTS),
            'endpoints_not_measured_2024': sorted(ENDPOINTS_NOT_MEASURED_2024)}
