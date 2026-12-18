"""Render report.md from the validated aggregate. No patient arrays are used.

Report sentences contain no semicolons, colons or em dashes. Hashes and reason
codes appear only in code spans.
"""
from __future__ import annotations

import re

import ebc_kernel as k
from bran_clinical_semantics_v1 import CBC_FIELDS

FIELD_LABELS = {'hct': 'Haematocrit', 'hemoglobin': 'Haemoglobin', 'mch': 'MCH', 'mchc': 'MCHC',
                'mcv': 'MCV', 'plt': 'Platelets', 'rbc': 'Red cells', 'rdw': 'RDW', 'wbc': 'White cells'}
ARM_LABELS = {
    k.BRAN_I: 'BRAN (i) CBC hidden with retina',
    k.BRAN_II: 'BRAN (ii) CBC hidden without retina',
    k.BRAN_III: 'BRAN (iii) retina and age only',
    k.REF_IV: '(iv) age-only ridge',
    k.MEDIAN: 'Training median',
    k.RIDGE_CLIN: 'Ridge on non-CBC clinical and age',
    k.RIDGE_PCA: 'Ridge on retinal PCA-64 and age',
    k.RIDGE_BOTH: 'Ridge on non-CBC clinical, retinal PCA-64 and age',
    k.RIDGE_AGE_SEX: 'Ridge on age and predicted sex',
    k.RIDGE_CLIN_SEX: 'Ridge on non-CBC clinical, age and predicted sex',
    k.RIDGE_BOTH_SEX: 'Ridge on non-CBC clinical, PCA-64, age and predicted sex',
    k.STACK_II: 'Stack of (ii) and age',
    k.STACK_II_SEX: 'Stack of (ii), age and predicted sex',
}
POP_LABELS = {k.COHORT: 'Complete-CBC cohort', k.RETINA: 'Complete-CBC cohort with retina'}
CONTRAST_LABELS = {
    'i_minus_ii': '(i) minus (ii)',
    'iii_minus_iv': '(iii) minus (iv)',
    'iii_minus_training_median': '(iii) minus training median',
    'iii_minus_ridge_pca64_age': '(iii) minus ridge on PCA-64 and age',
    'ii_minus_ridge_noncbc_age': '(ii) minus ridge on non-CBC clinical and age',
    'i_minus_ridge_noncbc_pca64_age': '(i) minus ridge on non-CBC clinical, PCA-64 and age',
    'i_minus_training_median': '(i) minus training median',
    'ii_minus_training_median': '(ii) minus training median',
    'iii_minus_ridge_age_predsex': '(iii) minus ridge on age and predicted sex',
    'ridge_noncbc_age_predsex_minus_ridge_noncbc_age': 'Ridge with predicted sex minus ridge without',
    'stack_ii_age_predsex_minus_stack_ii_age': 'Stack with predicted sex minus stack without',
    'i_minus_stack_ii_age_predsex': '(i) minus stack of (ii), age and predicted sex',
}
INCREMENT_LABELS = {
    'eye_increment_bran_ii_minus_i': 'Eye increment in BRAN, (ii) MAE minus (i) MAE',
    'sex_increment_ridge_noncbc_age': 'Predicted-sex increment in the non-CBC ridge',
    'recovered_fraction_ridge_sex_over_bran_eye': 'Ridge predicted-sex increment as a fraction of the BRAN eye increment',
    'sex_increment_on_bran_ii_stack': 'Predicted-sex increment on top of BRAN (ii)',
    'recovered_fraction_stack_sex_over_bran_eye': 'Stack predicted-sex increment as a fraction of the BRAN eye increment',
    'residual_eye_increment_stack_ii_age_predsex_minus_i': 'Residual eye increment after predicted sex, stack MAE minus (i) MAE',
    'ridge_eye_increment_noncbc_age_minus_noncbc_pca64_age': 'Eye increment within ridge before predicted sex',
    'ridge_eye_increment_after_predsex': 'Eye increment within ridge after predicted sex',
    'predsex_increment_over_age_only': 'Predicted-sex increment over age only',
    'eye_alone_iii_increment_over_age_plus_predsex': 'Eye-alone (iii) increment over age and predicted sex',
}


def _num(x, digits=3):
    return 'not estimable' if x is None else f'{x:.{digits}f}'


def fmt(cell, digits=3):
    if not isinstance(cell, dict) or cell.get('value') is None:
        return 'not estimable'
    ci = cell.get('ci95')
    if not ci:
        return f'{cell["value"]:.{digits}f} [interval not estimable]'
    return f'{cell["value"]:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]'


def coverage(cell):
    if not isinstance(cell, dict) or cell.get('status') != 'released':
        return 'withheld under the floor of 20'
    return f'{cell["supported"]:,} of {cell["total"]:,}'


def _arm_metric(reg, field, arm, metric='mae', digits=3):
    cell = reg.get(field, {})
    if cell.get('status') != 'supported' or arm not in cell['arms']:
        return 'not available'
    return fmt(cell['arms'][arm].get(metric), digits)


def _contrast(reg, field, name, metric='delta_mae', digits=3):
    cell = reg.get(field, {})
    if cell.get('status') != 'supported' or name not in cell['contrasts']:
        return 'not available'
    return fmt(cell['contrasts'][name].get(metric), digits)


def _table(header, rows):
    lines = ['| ' + ' | '.join(header) + ' |', '| ' + ' | '.join('---' for _ in header) + ' |']
    lines += ['| ' + ' | '.join(row) + ' |' for row in rows]
    return lines


def _detection_section(agg, pop):
    lines = []
    for key, block in agg['hb_detection'][pop].items():
        cutoff = f'{block["cutoff_g_dl"]:g}'
        counts = block['counts']
        if counts.get('status') == 'released':
            count_text = (f'{counts["evaluated"]:,} people were evaluated, {counts["below_cutoff"]:,} below '
                          f'{cutoff} g/dL and {counts["at_or_above_cutoff"]:,} at or above it. The two classes '
                          f'sum to the evaluated total.')
        elif counts.get('status') == 'released_lower_bound_20':
            count_text = (f'At least {counts["evaluated_lower_bound_20"]:,} people were evaluated, at least '
                          f'{counts["below_cutoff_lower_bound_20"]:,} below {cutoff} g/dL and at least '
                          f'{counts["at_or_above_cutoff_lower_bound_20"]:,} at or above it. Counts in this nested '
                          f'population are floored to multiples of 20 so that no small cell can be derived from the '
                          f'exact cohort counts. The exact classes were checked to sum to the evaluated total.')
        else:
            count_text = 'Counts are withheld because a class falls under the floor of 20.'
        lines += ['', f'#### {POP_LABELS[pop]}, haemoglobin below {cutoff} g/dL', '', count_text]
        if block.get('status') != 'admitted':
            lines += ['', f'This context was not admitted (status `{block.get("status")}`). The protocol requires '
                          f'at least {k.DETECTION_MIN_CASES} people in each class and both classes in every fold.']
            continue
        rows = []
        for arm, cell in block['arms'].items():
            row = [ARM_LABELS.get(arm, arm), fmt(cell['auroc'])]
            for spec in k.SPECIFICITY_TARGETS:
                item = cell['training_fold_threshold'].get(f'specificity_target_{spec:.2f}', {})
                if item.get('status') == 'supported':
                    row.append(f'{fmt(item["sensitivity"])} at realised specificity {fmt(item["specificity"])}')
                else:
                    row.append('not estimable')
            for spec in k.SPECIFICITY_TARGETS:
                row.append(fmt(cell['roc_read_sensitivity'].get(f'specificity_target_{spec:.2f}')))
            rows.append(row)
        lines += [''] + _table(['Arm', 'AUROC [95% CI]', 'Sensitivity at the 80% training threshold',
                                'Sensitivity at the 90% training threshold', 'ROC-read sensitivity at 80%',
                                'ROC-read sensitivity at 90%'], rows)
        if block['contrasts']:
            crow = [[CONTRAST_LABELS.get(n, n), fmt(c['delta_auroc'])] for n, c in block['contrasts'].items()]
            lines += [''] + _table(['Paired AUROC contrast', 'Difference [95% CI]'], crow)
    return lines


def render(agg, protocol_sha256, aggregate_sha256, mode):
    reg_c = agg['regression'][k.COHORT]
    reg_r = agg['regression'][k.RETINA]
    units = agg['units']
    lines = ['# BRAN R7 eye and blood completion', '']
    if mode != 'real_r7_aireadi':
        lines += ['This report comes from the synthetic self-test. Every number below describes fabricated '
                  'fixtures and carries no scientific meaning.', '']
    lines += [
        'Every participant in the AI-READI complete-CBC development cohort is scored by the R7 checkpoint of its '
        'own held-out outer fold. The encoder and the native heads are unchanged. Context (i) hides the whole '
        'CBC panel with its observation flags and keeps the retina. Context (ii) hides the whole CBC panel and '
        'the retina. Context (iii) hides all 43 clinical values with their flags and keeps the retina and typed '
        'age. The native model abstains when no physiology is visible, so the age-only reference (iv) is a ridge '
        'model on the typed-age encoding fitted in the outer training folds. Every fold checkpoint was reloaded '
        'and all three contexts were replayed exactly.', '',
        'Intervals come from 1,000 paired participant bootstrap draws within outer folds. They describe fixed '
        'fits and do not include model selection uncertainty. Mean absolute error (MAE) is in original units. '
        'Negative MAE differences favour the left arm.', '',
        '## Populations', '']
    lines += _table(['Population', 'People'], [
        [POP_LABELS[k.COHORT] + ' among paired development people',
         coverage(agg['populations'][k.COHORT]['coverage_of_paired_development_people'])],
        [POP_LABELS[k.RETINA] + ' within the cohort',
         coverage(agg['populations'][k.RETINA]['coverage_within_cbc_cohort'])]])

    lines += ['', '## Figure 4c. Nine fields with the whole CBC hidden', '',
              'MAE [95% CI] in the complete-CBC cohort. All comparators are refit in each outer training fold and '
              'ridge penalties are tuned by inner cross-validation.', '']
    arms_4c = (k.MEDIAN, k.REF_IV, k.RIDGE_CLIN, k.RIDGE_BOTH, k.BRAN_II, k.BRAN_I)
    rows = [[FIELD_LABELS[f], units[f]] + [_arm_metric(reg_c, f, a) for a in arms_4c] for f in CBC_FIELDS]
    lines += _table(['Field', 'Unit'] + [ARM_LABELS[a] for a in arms_4c], rows)
    lines += ['', 'Out-of-sample R2 and MAE skill relative to the training median in the same population.', '']
    rows = []
    for f in CBC_FIELDS:
        row = [FIELD_LABELS[f]]
        for a in (k.RIDGE_CLIN, k.BRAN_II, k.BRAN_I):
            row += [_arm_metric(reg_c, f, a, 'r2'), _arm_metric(reg_c, f, a, 'mae_skill_vs_training_median')]
        rows.append(row)
    lines += _table(['Field', 'Ridge R2', 'Ridge MAE skill', '(ii) R2', '(ii) MAE skill', '(i) R2',
                     '(i) MAE skill'], rows)

    lines += ['', '## Figure 4b. What the eye adds when the panel is hidden', '',
              'Paired differences, (i) minus (ii). Every field is shown, including fields where the retina raises '
              'error.', '']
    rows = [[FIELD_LABELS[f], _contrast(reg_c, f, 'i_minus_ii'), _contrast(reg_c, f, 'i_minus_ii', 'delta_r2'),
             _contrast(reg_r, f, 'i_minus_ii')] for f in CBC_FIELDS]
    low = agg['hb_below_12_stratum']
    for pop in (k.COHORT,):
        cell = low.get(pop, {})
        if cell.get('status') == 'supported':
            rows.append(['Haemoglobin below 12 g/dL', fmt(cell['contrasts'].get('i_minus_ii', {}).get('delta_mae')),
                         'not applicable',
                         fmt(low.get(k.RETINA, {}).get('contrasts', {}).get('i_minus_ii', {}).get('delta_mae'))
                         if low.get(k.RETINA, {}).get('status') == 'supported' else 'withheld'])
        else:
            rows.append(['Haemoglobin below 12 g/dL', 'withheld', 'not applicable', 'withheld'])
    lines += _table(['Field', 'MAE difference in cohort', 'R2 difference in cohort',
                     'MAE difference in cohort with retina'], rows)

    lines += ['', '## Figure 2c. What the eye alone knows beyond age', '',
              'Complete-CBC cohort with retina. Context (iii) sees only retinal features and typed age.', '']
    rows = []
    for f in CBC_FIELDS:
        rows.append([FIELD_LABELS[f], _arm_metric(reg_r, f, k.BRAN_III), _arm_metric(reg_r, f, k.REF_IV),
                     _contrast(reg_r, f, 'iii_minus_iv'), _arm_metric(reg_r, f, k.BRAN_III, 'r2'),
                     _arm_metric(reg_r, f, k.BRAN_III, 'pearson_r'),
                     _arm_metric(reg_r, f, k.BRAN_III, 'mae_skill_vs_training_median'),
                     _arm_metric(reg_r, f, k.RIDGE_PCA)])
    lines += _table(['Field', '(iii) MAE', '(iv) MAE', '(iii) minus (iv) MAE', '(iii) R2', '(iii) Pearson r',
                     '(iii) MAE skill', 'Ridge on PCA-64 and age MAE'], rows)

    lines += ['', '## Figure 4d. Haemoglobin below 12 and below 13 g/dL', '',
              'The score is the negative predicted haemoglobin. AUROC is the participant-weighted mean of outer-fold '
              'AUROCs. Training thresholds are fixed in the outer training folds from the held-out predictions of '
              'non-cases and then applied to the held-out fold. ROC-read sensitivity reads the pooled evaluation ROC '
              'curve and is optimistic. These cutoffs are research strata and not sex-specific anaemia definitions.']
    for pop in (k.COHORT, k.RETINA):
        lines += _detection_section(agg, pop)
    lines += ['', '### Calibration of predicted haemoglobin by true band', '',
              'Mean bias (prediction minus truth) in g/dL. Bands with fewer than 20 people are suppressed.', '']
    cal = agg['hb_calibration_by_true_band'][k.RETINA]
    arms_cal = (k.BRAN_I, k.BRAN_II, k.BRAN_III, k.REF_IV)
    rows = []
    for band, cell in cal.items():
        if band.endswith('_and_above'):
            label = band.replace('_and_above', '') + ' g/dL and above'
        elif band.startswith('below_'):
            label = 'Below ' + band.replace('below_', '') + ' g/dL'
        else:
            label = band.replace('_', ' ') + ' g/dL'
        if cell.get('status') != 'supported':
            rows.append([label] + ['suppressed'] * len(arms_cal))
        else:
            rows.append([label] + [fmt(cell['arms'][a]['mean_bias']) if a in cell['arms'] else 'not available'
                                   for a in arms_cal])
    lines += _table(['True haemoglobin band'] + [ARM_LABELS[a] for a in arms_cal], rows)

    lines += ['', '## Sex as an explanation for the retinal increment', '']
    sex = agg['sex_interpretation']
    if sex['status'] != 'computed':
        lines += [f'PLACEHOLDER. The BRSET sex input could not be bound (reason code `{sex["reason"]}`). No sex '
                  'result is reported and no conclusion about sex is drawn.']
    else:
        d = sex['brset_classifier']
        lines += [f'A logistic classifier was trained on person-mean BRSET retinal features from about '
                  f'{d["people_lower_bound_20"]:,} people and applied unchanged to AI-READI retinal features. Its '
                  f'person-level cross-validated AUROC in BRSET was {d["person_cv_auroc_selected_C"]:.3f}, which '
                  f'includes optimism from choosing the penalty. AI-READI sex is not available here, so the transfer '
                  f'of this classifier to AI-READI is unverified. The mean predicted probability of female sex in '
                  f'AI-READI was {d["aireadi_mean_predicted_female_probability"]:.3f}.', '',
                  'Positive values mean that the named addition lowers MAE. This is reported as understanding and '
                  'is not a pass or fail criterion.', '']
        inc = sex['increments_mae_positive_means_lower_error']
        rows = []
        for key, label in INCREMENT_LABELS.items():
            cell = inc['hemoglobin'][key]
            text = fmt(cell)
            if cell.get('interval_status') == k.RATIO_NOT_ESTIMABLE:
                text = 'not estimable because the eye increment interval is not above zero'
            rows.append([label, text])
        lines += ['Haemoglobin, g/dL', ''] + _table(['Quantity', 'Estimate [95% CI]'], rows)
        rows = [[FIELD_LABELS[f], fmt(inc[f]['eye_increment_bran_ii_minus_i']),
                 fmt(inc[f]['sex_increment_ridge_noncbc_age']), fmt(inc[f]['sex_increment_on_bran_ii_stack']),
                 fmt(inc[f]['residual_eye_increment_stack_ii_age_predsex_minus_i'])] for f in CBC_FIELDS]
        lines += ['', 'All nine fields', ''] + _table(
            ['Field', 'Eye increment in BRAN', 'Predicted-sex increment in ridge', 'Predicted-sex increment on (ii)',
             'Residual eye increment after predicted sex'], rows)

    lines += ['', '## Reconciliation with the sealed U2 aggregate', '']
    rec = agg['u2_reconciliation']
    if rec.get('status') == 'matched':
        lines += [f'The cohort and {rec["compared_numbers"]:,} U2 measurement numbers were reproduced for the '
                  f'training median, the fixed U1 ridge, (i) and (ii). The largest absolute difference was '
                  f'{rec["max_abs_difference"]:.2e} against a tolerance of {rec["tolerance"]:.0e}.']
    else:
        lines += [f'Reconciliation status `{rec.get("status")}`.']

    lines += ['', '## Interpretation limits', '',
              '- The cohort is reused development data and is not an external validation.',
              '- The population is selected for a complete CBC and does not represent natural missingness.',
              '- Intervals cover fixed fits and not model or penalty selection.',
              '- The age-only reference is a fitted ridge model and not the native BRAN head.',
              '- Predicted sex is a proxy from a BRSET classifier and not measured AI-READI sex.',
              '- Haemoglobin cutoffs of 12 and 13 g/dL are research strata and not WHO sex-specific anaemia.',
              '- Missing evidence stays labelled PLACEHOLDER and is never reported as a positive result.',
              '', '## Evidence binding', '',
              f'Protocol SHA-256 `{protocol_sha256}`.', '', f'Aggregate SHA-256 `{aggregate_sha256}`.', '']
    text = '\n'.join(lines)
    check_prose(text)
    return text


def failure_report(phase, code, locations, protocol_sha256=None):
    lines = ['# BRAN R7 eye and blood completion', '', 'Technical failure. The run stopped and no aggregate was written.',
             '', f'Phase `{phase}`.', '', f'Failure code `{code}`.', '']
    if locations:
        lines += ['Own-code locations of the failure.', '']
        lines += [f'- `{name}` line {line}' for name, line in locations]
        lines.append('')
    if protocol_sha256:
        lines += [f'Protocol SHA-256 `{protocol_sha256}`.', '']
    lines += ['This is a technical failure and not a scientific negative result.', '']
    text = '\n'.join(lines)
    check_prose(text)
    return text


def check_prose(text):
    """Reject semicolons, colons and em dashes outside code spans."""
    for line in text.splitlines():
        stripped = re.sub(r'`[^`]*`', '', line)
        if any(ch in stripped for ch in (';', ':', '—')):
            raise k.ContractFailure('report_prose_punctuation_rule')
