"""Render report.md from the aggregate. String formatting only, no data access.

Report sentences contain no semicolons, colons or em dashes. Table separator
rows use plain dashes only.
"""
from __future__ import annotations

from mb_kernel import ARMS, COMPARATORS, PATTERNS, PRIMARY_PATTERNS

LABELS = {
    'available': 'Existing observations',
    'no_retina': 'No retinal input',
    'clinical_drop25': '25% of clinical fields withheld',
    'clinical_drop50': '50% of clinical fields withheld',
    'clinical_drop75': '75% of clinical fields withheld',
    'whole_cbc_hidden': 'Whole blood count hidden (descriptive)',
    'whole_cbc_no_retina': 'Whole blood count hidden and no retina (descriptive)',
    'all_clinical_hidden': 'Clinical physiology hidden, typed age kept',
}
ARM_LABELS = {'BRAN': 'BRAN native heads', 'GBM': 'Gradient boosting, native missing values',
              'MICE_LR': 'Chained-equation imputation and tuned logistic',
              'MEDIAN_LR': 'Median imputation, mask indicators and tuned logistic',
              'LATE_FUSION': 'Late fusion of tuned clinical and retinal logistic'}
DECISION_TEXT = {
    'superior': 'The lower bound of the paired interval is above zero, so BRAN is superior to mask-trained gradient boosting on the prespecified five-pattern mean.',
    'noninferior_not_superior': 'The lower bound of the paired interval is above the margin of -0.010 but not above zero, so BRAN is noninferior to mask-trained gradient boosting and superiority is not shown.',
    'not_noninferior_adverse': 'The lower bound of the paired interval is at or below the margin of -0.010, so noninferiority is not shown and this adverse result is reported as such.',
    'unsupported': 'The five-pattern estimand was not supported on the complete 26-condition panel, so no decision is made.',
}


def _f(x, digits=3, sign=False):
    if round(x, digits) == 0:
        x = 0.0  # avoid printing a negative zero
    return (f'{x:+.{digits}f}' if sign else f'{x:.{digits}f}')


def _arm(cell, arm):
    if not cell or cell.get('status') != 'supported':
        return 'unsupported'
    v = cell['arms'][arm]
    return f"{_f(v['auroc'])} [{_f(v['ci95'][0])}, {_f(v['ci95'][1])}]"


def _contrast(cell, name):
    if not cell or cell.get('status') != 'supported':
        return 'unsupported'
    v = cell['contrasts'][name]
    return f"{_f(v['delta'], 3, True)} [{_f(v['ci95'][0], 3, True)}, {_f(v['ci95'][1], 3, True)}]"


def _drop(cell, arm):
    if not cell or cell.get('status') != 'supported':
        return 'unsupported'
    v = cell['arms'][arm]
    return f"{_f(v['auroc_drop'], 3, True)} [{_f(v['ci95'][0], 3, True)}, {_f(v['ci95'][1], 3, True)}]"


def _coverage(cell):
    if cell['status'] == 'released':
        return f"{cell['supported']} of {cell['total']} ({100 * cell['coverage_fraction']:.1f}%)", (
            f"{cell['total'] - cell['supported']} ({100 * cell['abstention_fraction']:.1f}%)")
    sup, abst = cell['supported_floor20'], cell['abstained_floor20']
    sup_text = 'fewer than 20' if sup == 'fewer_than_20' else f'at least {sup}'
    abst_text = 'fewer than 20' if abst == 'fewer_than_20' else ('none' if abst == 0 else f'at least {abst}')
    return f'{sup_text} (exact count withheld)', f'{abst_text} (exact count withheld)'


def _table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
    out += ['| ' + ' | '.join(row) + ' |' for row in rows]
    return out


def render(aggregate, protocol_sha256):
    a = aggregate
    five = a['five_pattern']
    summary = five.get('summary')
    decision = a['primary']
    lines = ['# BRAN against mask-trained missing-data baselines (Figure 5b)', '']
    lines += [
        'This report compares the locked BRAN native heads with four comparators that were fitted locally under the same random field-mask augmentation that BRAN used in training. '
        'Every arm is scored on the exact evaluation masks and supported rows of the earlier R7 missingness stress test. '
        'Scores are macro AUROC over 26 conditions with participant bootstrap intervals from 1,000 paired draws within outer folds. '
        'Secondary intervals are not adjusted for multiplicity. '
        f'The frozen protocol has SHA-256 {protocol_sha256}.', '']
    lines += ['## Primary result', '']
    if summary and summary.get('status') == 'supported':
        d = summary['contrasts']['BRAN_minus_GBM']
        lines += [
            f"The five-pattern mean macro AUROC was {_arm(summary, 'BRAN')} for BRAN and {_arm(summary, 'GBM')} for mask-trained gradient boosting. "
            f"BRAN minus gradient boosting was {_f(d['delta'], 3, True)} with a paired 95% interval of {_f(d['ci95'][0], 3, True)} to {_f(d['ci95'][1], 3, True)}. "
            + DECISION_TEXT[decision['classification']], '']
    else:
        lines += [DECISION_TEXT['unsupported'], '']
    lines += ['## Five-pattern estimand by arm', '']
    rows = [[ARM_LABELS[arm], _arm(summary, arm)] for arm in ARMS]
    lines += _table(['Arm', 'Five-pattern mean AUROC [95% CI]'], rows) + ['']
    rows = [[f'BRAN minus {arm}', _contrast(summary, f'BRAN_minus_{arm}')] for arm in COMPARATORS]
    lines += _table(['Paired contrast', 'Difference [paired 95% CI]'], rows) + ['']
    lines += ['## Pattern cells of the five-pattern estimand', '']
    rows = []
    for p in PRIMARY_PATTERNS:
        cell = five.get('patterns', {}).get(p)
        rows.append([LABELS[p]] + [_arm(cell, arm) for arm in ARMS] + [_contrast(cell, 'BRAN_minus_GBM')])
    lines += _table(['Pattern'] + list(ARMS) + ['BRAN minus GBM'], rows) + ['']
    lines += ['## Per-profile macro AUROC, all eight profiles', '',
              'Each profile is scored separately with its own endpoint support rule. Whole blood count profiles are descriptive routes outside the primary estimand.', '']
    rows = []
    for p in PATTERNS:
        cell = a['profiles'][p]['macro']
        rows.append([LABELS[p]] + [_arm(cell, arm) for arm in ARMS])
    lines += _table(['Profile'] + list(ARMS), rows) + ['']
    rows = []
    for p in PATTERNS:
        cell = a['profiles'][p]['macro']
        rows.append([LABELS[p]] + [_contrast(cell, f'BRAN_minus_{arm}') for arm in COMPARATORS])
    lines += _table(['Profile'] + [f'BRAN minus {arm}' for arm in COMPARATORS], rows) + ['']
    lines += ['## AUROC drop from existing observations', '',
              'A positive drop means lower AUROC under the pattern than with existing observations. The last column is the BRAN drop minus the gradient boosting drop, so a negative value means BRAN lost less.', '']
    rows = []
    for p in PATTERNS:
        if p == 'available':
            continue
        cell = a['drops_from_available'][p]
        extra = 'unsupported'
        if cell.get('status') == 'supported':
            v = cell['contrasts']['drop_BRAN_minus_GBM']
            extra = f"{_f(v['delta'], 3, True)} [{_f(v['ci95'][0], 3, True)}, {_f(v['ci95'][1], 3, True)}]"
        rows.append([LABELS[p]] + [_drop(cell, arm) for arm in ARMS] + [extra])
    lines += _table(['Pattern'] + list(ARMS) + ['BRAN drop minus GBM drop'], rows) + ['']
    lines += ['## Coverage and abstention', '',
              'BRAN abstains when no clinical physiology and no retinal input remain. All comparators are scored only on the rows BRAN supports, so coverage is shared by every arm. Counts below 20 are withheld.', '']
    rows = [[LABELS[p], *_coverage(a['coverage'][p])] for p in PATTERNS]
    lines += _table(['Pattern', 'Supported participants', 'BRAN abstentions'], rows) + ['']
    r = a['m2_replay']
    lines += ['## Replay of the earlier missingness stress test', '']
    if r.get('status') == 'passed':
        lines += [f"The recomputed BRAN arm reproduced {r['cells_checked']} sealed R7 cells from the earlier stress test with a largest absolute difference of {r['max_abs_difference']:.2e}. "
                  'This shows that masks, supported rows, endpoint rules and bootstrap counts match that analysis. '
                  'The same check ran on BRAN alone before any comparator was fitted.', '']
    else:
        lines += ['The replay check against the sealed stress test was not run, because this output comes from synthetic fixtures.', '']
    lines += ['## Methods summary', '',
              'Comparators were fitted on outer-training folds only. Each training participant contributed five copies that follow the five-step BRAN screening route cycle, three with both modalities and one each without retina and without clinical fields. Clinical fields were hidden at random at rates of 25%, 50% or 75%, reported ages were augmented as in BRAN, and copies without any physiology were dropped. '
              'Gradient boosting used native missing values on clinical values, observation flags, typed age and a retinal principal component projection of 64 dimensions with fixed hyperparameters. '
              'Logistic comparators selected the inverse regularization strength from 0.01, 0.1, 1 and 10 by inner-fold AUROC on the canonical inner folds. '
              'Chained-equation imputation used five posterior-sampled imputations, with the strength chosen on the first imputation and probabilities averaged across imputations. '
              'Late fusion averaged a tuned clinical model and a tuned retinal model over the modalities present for each participant.', '']
    lines += ['## Limitations', '',
              'This is reused development data, not external validation. '
              'The BRAN encoder was trained with all outer-training labels, while comparators were refitted per fold, so the comparison is fair in inputs and masks but not in upstream label exposure. '
              'Controlled field dropout differs from natural missingness. '
              'Comparator imputation models saw inner-validation features during tuning, though never their labels.', '']
    text = '\n'.join(lines)
    check_prose(text)
    return text


def check_prose(text):
    """Raise if a line breaks the report punctuation rules.

    No line may contain a semicolon or an em dash. Lines that are not table
    rows may not contain a colon.
    """
    for line in text.splitlines():
        if ';' in line or '\u2014' in line:
            raise ValueError('report_prose_rule_failed')
        if not line.startswith('|') and ':' in line:
            raise ValueError('report_prose_rule_failed')
