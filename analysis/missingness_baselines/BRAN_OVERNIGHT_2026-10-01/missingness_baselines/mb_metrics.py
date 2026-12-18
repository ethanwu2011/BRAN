"""Aggregate-only metrics for the missingness baselines. No I/O.

Reported cells come from the project's own metric functions. Bootstrap draws
are returned only in memory for paired drop contrasts and are never saved.

Reused project code (imported unchanged)
  bran_multisource_outcome_metrics_v2   screening(), _cell(), interval(), validate_counts()
  run_bran_overnight_diagnostic_v1      fold_weighted_auc(), _weighted_auc_draws()
  bran_missingness_stress_metrics_v1    safe_coverage()
  bran_source_pattern_metrics_v6        five-pattern estimand logic (mirrored for five arms)
"""
from __future__ import annotations

import math

import numpy as np

import bran_multisource_outcome_metrics_v2 as metrics
import run_bran_overnight_diagnostic_v1 as auc
from bran_missingness_stress_metrics_v1 import safe_coverage

from mb_kernel import ARMS, CONTRASTS, PATTERNS, PRIMARY_CONTRAST, PRIMARY_PATTERNS, REFERENCE_PATTERN

ERROR = 'missingness_baselines_metrics_contract_failed'
NONINFERIORITY_MARGIN = 0.010
REPLAY_TOLERANCE = 1e-9
PERSON_COUNT_KEYS = frozenset(('supported', 'total', 'supported_floor20', 'abstained_floor20'))


class ReplayMismatch(ValueError):
    pass


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _check_predictions(predictions, labels, arms):
    require(set(predictions) == set(arms))
    available = {}
    for arm in arms:
        v = predictions[arm]
        require(type(v) is np.ndarray and v.shape == labels.shape and v.dtype.kind == 'f')
        mask = np.isfinite(v).all(1)
        require(np.all(mask | np.isnan(v).all(1)) and np.all((v[mask] >= 0) & (v[mask] <= 1)))
        available[arm] = mask
    return available


def _endpoint_rows(common, labels, observed, folds, j):
    valid = common & observed[:, j]
    for fold in range(5):
        local = valid & (folds == fold)
        if not np.any(local & (labels[:, j] == 0)) or not np.any(local & (labels[:, j] == 1)):
            valid[folds == fold] = False
    return valid


def stress_summary_arms(predictions, labels, observed, folds, names, counts,
                        arms=ARMS, contrasts=CONTRASTS, patterns=PRIMARY_PATTERNS):
    """bran_source_pattern_metrics_v6.stress_summary generalized from three roles to any arms.

    An endpoint enters only when it passes in all patterns, all arms share each
    pattern's exact eligible rows, and the summary equally averages pattern
    macro AUROCs.  Returns (public_result, private_draws).
    """
    metrics.validate_counts(counts, folds)
    n = len(folds)
    require(labels.shape == observed.shape == (n, 26) and observed.dtype == bool
            and len(names) == len(set(names)) == 26 and np.isfinite(labels[observed]).all()
            and np.isin(labels[observed], [0, 1]).all())
    require(set(predictions) == set(patterns))
    coverage, row_masks = {}, {}
    for pattern in patterns:
        available = _check_predictions(predictions[pattern], labels, arms)
        common = np.logical_and.reduce([available[a] for a in arms])
        coverage[pattern] = {'arms': {k: safe_coverage(v) for k, v in available.items()},
                             'matched': safe_coverage(common)}
        row_masks[pattern] = [_endpoint_rows(common, labels, observed, folds, j) for j in range(26)]
    endpoints = [j for j in range(26) if all(
        np.count_nonzero(row_masks[p][j] & (labels[:, j] == 0)) >= 20 and
        np.count_nonzero(row_masks[p][j] & (labels[:, j] == 1)) >= 20 for p in patterns)]
    if len(endpoints) != 26:
        return ({'status': 'unsupported', 'complete_26_panel': False, 'coverage': coverage,
                 'summary': None, 'patterns': {}, 'endpoint_count': len(endpoints)}, None)
    points = {a: [] for a in arms}; draws = {a: [] for a in arms}
    by_pattern, private = {}, {'patterns': {}, 'summary': None}
    for pattern in patterns:
        pp = {a: [] for a in arms}; dd = {a: [] for a in arms}
        for j in endpoints:
            for arm in arms:
                p, valid = predictions[pattern][arm][:, j], row_masks[pattern][j]
                pp[arm].append(auc.fold_weighted_auc(labels[:, j], p, valid, folds))
                dd[arm].append(auc._weighted_auc_draws(labels[:, j], p, valid, folds, counts))
        m = {a: float(np.mean(pp[a])) for a in arms}
        d = {a: np.mean(dd[a], axis=0) for a in arms}
        by_pattern[pattern] = metrics._cell(m, d, contrasts, 'auroc')
        private['patterns'][pattern] = (m, d)
        for a in arms:
            points[a].append(m[a]); draws[a].append(d[a])
    sm = {a: float(np.mean(points[a])) for a in arms}
    sd = {a: np.mean(draws[a], axis=0) for a in arms}
    summary = metrics._cell(sm, sd, contrasts, 'auroc')
    private['summary'] = (sm, sd)
    return ({'status': summary['status'], 'complete_26_panel': True, 'summary': summary,
             'patterns': by_pattern, 'coverage': coverage, 'endpoint_count': 26}, private)


def profile_private(predictions, labels, observed, folds, names, counts):
    """In-memory macro points and draws with exactly metrics.screening's endpoint rule."""
    metrics.validate_counts(counts, folds)
    available = _check_predictions(predictions, labels, tuple(predictions))
    common = np.logical_and.reduce(list(available.values()))
    points = {k: [] for k in predictions}; draws = {k: [] for k in predictions}
    for j in range(len(names)):
        valid = _endpoint_rows(common, labels, observed, folds, j)
        y = labels[:, j]
        if np.count_nonzero(valid & (y == 0)) < 20 or np.count_nonzero(valid & (y == 1)) < 20:
            return None
        for key, value in predictions.items():
            points[key].append(auc.fold_weighted_auc(y, value[:, j], valid, folds))
            draws[key].append(auc._weighted_auc_draws(y, value[:, j], valid, folds, counts))
    return ({k: float(np.mean(v)) for k, v in points.items()},
            {k: np.mean(v, axis=0) for k, v in draws.items()})


def drops_from_reference(private_profiles, arms=ARMS, comparators=tuple(CONTRASTS.values())):
    """AUROC drop from the existing-observation profile to each pattern, paired by bootstrap."""
    ref = private_profiles.get(REFERENCE_PATTERN)
    out = {}
    for pattern in PATTERNS:
        if pattern == REFERENCE_PATTERN:
            continue
        cur = private_profiles.get(pattern)
        if ref is None or cur is None:
            out[pattern] = {'status': 'unsupported'}
            continue
        (rp, rd), (cp, cd) = ref, cur
        drop_p = {a: rp[a] - cp[a] for a in arms}
        drop_d = {a: rd[a] - cd[a] for a in arms}
        cell = metrics._cell(drop_p, drop_d, {f'drop_{l}_minus_{r}': (l, r) for l, r in comparators},
                             'auroc_drop')
        out[pattern] = cell
    return out


def decide(primary_summary, margin=NONINFERIORITY_MARGIN):
    """Prespecified noninferiority rule on the BRAN minus GBM five-pattern mean."""
    if not primary_summary or primary_summary.get('status') != 'supported':
        return {'status': 'unsupported', 'classification': 'unsupported', 'margin': -margin}
    cell = primary_summary['contrasts'][PRIMARY_CONTRAST]
    lower = cell['ci95'][0]
    if lower > 0:
        label = 'superior'
    elif lower > -margin:
        label = 'noninferior_not_superior'
    else:
        label = 'not_noninferior_adverse'
    return {'status': 'supported', 'classification': label, 'margin': -margin,
            'delta': cell['delta'], 'ci95': list(cell['ci95']), 'rule': (
                'superior if lower bound above 0, noninferior if lower bound above -0.010, '
                'otherwise adverse and reported as such')}


def floor20(value):
    value = int(value)
    if value == 0:
        return 0
    return value // 20 * 20 if value >= 20 else 'fewer_than_20'


def coverage_cell(supported_mask):
    """BRAN-supported rows over all participants, with floor-20 suppression."""
    require(type(supported_mask) is np.ndarray and supported_mask.dtype == np.bool_ and supported_mask.ndim == 1)
    supported = int(supported_mask.sum()); total = len(supported_mask); abstained = total - supported
    cell = dict(safe_coverage(supported_mask))
    cell['supported_floor20'] = floor20(supported)
    cell['abstained_floor20'] = floor20(abstained)
    if cell['status'] == 'released':
        cell['coverage_fraction'] = round(supported / total, 3)
        cell['abstention_fraction'] = round(abstained / total, 3)
    return cell


def _close(a, b, tol):
    return (type(a) in (int, float) and type(b) in (int, float)
            and math.isfinite(a) and math.isfinite(b) and abs(a - b) <= tol)


def _arm_cell_diff(sealed, mine):
    """Return max abs difference between a sealed S arm cell and a recomputed BRAN arm cell."""
    keys = ('auroc',)
    diffs = [abs(sealed[k] - mine[k]) for k in keys]
    diffs += [abs(x - y) for x, y in zip(sealed['ci95'], mine['ci95'])]
    return max(diffs)


def m2_replay(native_result, primary, profiles, names, tol=REPLAY_TOLERANCE, role='S'):
    """Require the recomputed BRAN arm to reproduce every sealed M2 R7 cell.

    native_result is the sealed R7 native evaluation result that the M2 report
    shows. Equality of every pattern macro, the five-pattern summary and each
    endpoint cell shows that the masks, supported rows, endpoint rules and
    bootstrap counts are identical to M2.
    """
    checked, worst, problems = 0, 0.0, 0
    sp = native_result['stress_primary']
    if not (sp.get('complete_26_panel') is True and primary.get('complete_26_panel') is True):
        raise ReplayMismatch('m2_primary_support_differs')
    pairs = [(sp['summary']['arms'][role], primary['summary']['arms']['BRAN'])]
    pairs += [(sp['patterns'][p]['arms'][role], primary['patterns'][p]['arms']['BRAN'])
              for p in PRIMARY_PATTERNS]
    for p in PATTERNS:
        sealed, mine = native_result['stress_profiles'][p], profiles[p]
        if (sealed.get('macro') is None) != (mine.get('macro') is None):
            raise ReplayMismatch('m2_profile_support_differs')
        if sealed.get('macro') is not None:
            if sealed['macro'].get('status') != mine['macro'].get('status'):
                raise ReplayMismatch('m2_profile_status_differs')
            if sealed['macro'].get('status') == 'supported':
                pairs.append((sealed['macro']['arms'][role], mine['macro']['arms']['BRAN']))
        if set(sealed['endpoints']) != set(names) or set(mine['endpoints']) != set(names):
            raise ReplayMismatch('m2_endpoint_names_differ')
        for name in names:
            a, b = sealed['endpoints'][name], mine['endpoints'][name]
            if a.get('status') != b.get('status'):
                raise ReplayMismatch('m2_endpoint_status_differs')
            if a.get('status') == 'supported':
                pairs.append((a['arms'][role], b['arms']['BRAN']))
    for sealed, mine in pairs:
        d = _arm_cell_diff(sealed, mine)
        checked += 1
        worst = max(worst, d)
        problems += int(not d <= tol)
    if problems:
        raise ReplayMismatch('m2_bran_cells_not_reproduced')
    return {'status': 'passed', 'cells_checked': checked, 'max_abs_difference': float(worst),
            'tolerance': tol, 'sealed_role': role}


def assert_disclosure_safe(value, key=None):
    """Recursive check of the aggregate for row-level values and small counts before it is written."""
    if isinstance(value, dict):
        for k, v in value.items():
            require(type(k) is str)
            assert_disclosure_safe(v, k)
    elif isinstance(value, (list, tuple)):
        numeric = [x for x in value if type(x) in (int, float)]
        require(len(numeric) <= 2)
        for item in value:
            assert_disclosure_safe(item, None)
    elif type(value) is int and key in PERSON_COUNT_KEYS:
        require(value == 0 or value >= 20)
    elif type(value) is float:
        require(math.isfinite(value))
    else:
        require(value is None or type(value) in (bool, int, str))
