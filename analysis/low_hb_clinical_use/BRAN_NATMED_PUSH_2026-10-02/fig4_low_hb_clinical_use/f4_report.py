"""Render report.md from the validated aggregate. No patient arrays are used.

Report sentences contain no semicolons, colons or em dashes. Hashes and reason
codes appear only in code spans.
"""
from __future__ import annotations

import re

import ebc_kernel as ebc
import f4_kernel as f4

TITLE = '# BRAN Figure 4 clinical use, a retinal photograph flagging low haemoglobin'
ARM_LABELS = {
    'eye_plus_remaining': 'Eye plus remaining measurements, blood count hidden',
    'eye_and_age': 'Eye and age only',
    'remaining_no_eye': 'Remaining measurements without the eye',
    'age_only': 'Age only',
    'ridge_remaining_plus_retinal_pca64': 'Ridge on remaining measurements and retinal PCA-64',
    'ridge_retinal_pca64_and_age': 'Ridge on retinal PCA-64 and age',
    'ridge_remaining_no_eye': 'Ridge on remaining measurements without the eye',
    'ridge_age_and_predicted_sex': 'Ridge on age and retina-predicted sex',
}
CONTRAST_LABELS = {
    'eye_plus_remaining_minus_remaining_no_eye': 'Eye plus remaining minus remaining without eye',
    'eye_and_age_minus_age_only': 'Eye and age minus age only',
    'eye_and_age_minus_remaining_no_eye': 'Eye and age minus remaining without eye',
    'eye_plus_remaining_minus_age_only': 'Eye plus remaining minus age only',
    'eye_plus_remaining_minus_ridge_remaining_plus_retinal_pca64': 'Eye plus remaining minus its ridge analogue',
    'eye_and_age_minus_ridge_retinal_pca64_and_age': 'Eye and age minus ridge on retinal PCA-64 and age',
    'remaining_no_eye_minus_ridge_remaining_no_eye': 'Remaining without eye minus its ridge analogue',
    'eye_and_age_minus_ridge_age_and_predicted_sex': 'Eye and age minus age and retina-predicted sex',
    'eye_plus_remaining_minus_ridge_remaining_no_eye': 'Eye plus remaining minus ridge on remaining without eye',
    'ridge_remaining_plus_retinal_pca64_minus_ridge_remaining_no_eye': 'Ridge eye increment over remaining',
    'ridge_retinal_pca64_and_age_minus_age_only': 'Ridge eye increment over age',
}
RULE_LABELS = {'specificity_0.90': 'at 90% specificity', 'sensitivity_0.80': 'at 80% sensitivity',
               'prevalence_matched': 'with the flag rate matched to prevalence'}
SOURCE_LABELS = {'other_folds_held_out_scores': 'other folds', 'own_fold_model_training_scores': 'own fold model'}
CLAIM_LABELS = {'criterion_met': 'met', 'criterion_not_met': 'not met', 'not_estimable': 'not estimable',
                'PLACEHOLDER': 'PLACEHOLDER'}
DCA_SHOWN = ('0.05', '0.10', '0.15', '0.20', '0.30', '0.40', '0.50')
PRIMARY_T = f4.pt_key(f4.PRIMARY_PT)
SECONDARY_T = f4.pt_key(f4.SECONDARY_PT)


def fmt(c, digits=3):
    if not isinstance(c, dict):
        return 'not estimable'
    if c.get('status') == 'suppressed_cell_below_20':
        return 'suppressed'
    if c.get('value') is None:
        return 'not estimable'
    ci = c.get('ci95')
    if not ci:
        return f'{c["value"]:.{digits}f} [no interval]'
    return f'{c["value"]:.{digits}f} [{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]'


def scalar(x, digits=3):
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return f'{x:.{digits}f}'
    return 'not estimable' if x is None else str(x).replace('_', ' ')


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows]
    return out + ['']


def _arm_rows(block, names):
    for name in names:
        arm = block['arms'].get(name)
        if arm is None:
            continue
        if arm.get('status') == 'PLACEHOLDER':
            yield name, None
        else:
            yield name, arm


def _calibration_table(block, arms, model, with_discrimination):
    rows = []
    for name, arm in _arm_rows(block, arms):
        if arm is None:
            rows.append([ARM_LABELS[name], 'PLACEHOLDER'] + [''] * (6 if with_discrimination else 3))
            continue
        m = arm['probability_models'][model]
        cal = [fmt(m['calibration_in_the_large_intercept']), fmt(m['calibration_slope']),
               fmt(m['observed_to_expected_ratio']), fmt(m['brier_score'])]
        if with_discrimination:
            rows.append([ARM_LABELS[name], fmt(arm['auroc']), scalar(arm['held_out_score_between_fold_variance_share']),
                         SOURCE_LABELS[arm['cut_and_risk_map_source']]] + cal)
        else:
            rows.append([ARM_LABELS[name]] + cal)
    header = ['Setting'] + (['AUROC', 'Between-fold share of score variance', 'Cuts and risk map from']
                            if with_discrimination else []) + [
        'Calibration intercept', 'Calibration slope', 'Observed over expected', 'Brier']
    return table(header, rows)


def _claims_section(block):
    claims = block['prespecified_claims']
    lines = [f'### Prespecified claims at risk threshold {PRIMARY_T}, logistic risk map', '']
    rows = []
    for cname, verdict in claims['eye_gain'].items():
        contrast = block['contrasts'][cname]
        delta = ('PLACEHOLDER' if contrast.get('status') == 'PLACEHOLDER' else
                 fmt(contrast['probability_models'][f4.PRIMARY_MODEL]['delta_net_benefit'][PRIMARY_T]))
        rows.append([CONTRAST_LABELS[cname], delta, CLAIM_LABELS[verdict]])
    lines += table(['Primary contrast', f'Paired net benefit difference at {PRIMARY_T}', 'Eye gain criterion'],
                   rows)
    rows = []
    for name, verdict in claims['useful_flag'].items():
        m = block['arms'][name]['probability_models'][f4.PRIMARY_MODEL]
        rows.append([ARM_LABELS[name], fmt(m['net_benefit'][PRIMARY_T]),
                     fmt(m['net_benefit_minus_treat_all'][PRIMARY_T]), CLAIM_LABELS[verdict]])
    lines += table(['Setting', f'Net benefit at {PRIMARY_T}', f'Net benefit minus treat all at {PRIMARY_T}',
                    'Useful flag criterion'], rows)
    return lines


def _operating_tables(block, arms):
    lines = []
    for rule in f4.RULES:
        lines += [f'### Operating point {RULE_LABELS[rule]}, cut set in the training folds', '']
        rows = []
        for name, arm in _arm_rows(block, arms):
            if arm is None:
                rows.append([ARM_LABELS[name], 'PLACEHOLDER', '', '', '', '', '', '', ''])
                continue
            op = arm['operating_points'][rule]
            if 'sensitivity' not in op:
                rows.append([ARM_LABELS[name], f'`{op["status"]}`', '', '', '', '', '', '', ''])
                continue
            rows.append([ARM_LABELS[name], fmt(op['sensitivity']), fmt(op['specificity']), fmt(op['ppv']),
                         fmt(op['npv']), fmt(op['referred_per_1000'], 0), fmt(op['cases_found_per_1000'], 0),
                         fmt(op['missed_cases_per_1000'], 0), 'yes' if op['attainment']['attained'] else 'no'])
        lines += table(['Setting', 'Sensitivity', 'Specificity', 'PPV', 'NPV', 'Referred per 1,000',
                        'Cases found per 1,000', 'Cases missed per 1,000', 'Target attained'], rows)
    return lines


def _net_benefit_tables(block, arms):
    lines = []
    for model, title in ((f4.PRIMARY_MODEL, 'logistic risk map'), (f4.SENSITIVITY_MODEL, 'normal residual risk map')):
        lines += [f'### Net benefit by risk threshold, {title}', '',
                  'Treat none has net benefit 0 at every threshold.', '']
        rows = [['Treat all'] + [fmt(block['treat_all_net_benefit'][t]) for t in DCA_SHOWN]]
        for name, arm in _arm_rows(block, arms):
            if arm is None:
                rows.append([ARM_LABELS[name], 'PLACEHOLDER'] + [''] * (len(DCA_SHOWN) - 1))
                continue
            nb = arm['probability_models'][model]['net_benefit']
            rows.append([ARM_LABELS[name]] + [fmt(nb[t]) for t in DCA_SHOWN])
        lines += table(['Setting'] + [f'Threshold {t}' for t in DCA_SHOWN], rows)
        lines += [f'### Net benefit minus treat all by risk threshold, {title}', '',
                  'A positive value favours flagging with the setting over sending everyone for a blood count.', '']
        rows = []
        for name, arm in _arm_rows(block, arms):
            if arm is None:
                rows.append([ARM_LABELS[name], 'PLACEHOLDER'] + [''] * (len(DCA_SHOWN) - 1))
                continue
            nb = arm['probability_models'][model]['net_benefit_minus_treat_all']
            rows.append([ARM_LABELS[name]] + [fmt(nb[t]) for t in DCA_SHOWN])
        lines += table(['Setting'] + [f'Threshold {t}' for t in DCA_SHOWN], rows)
    return lines


def _contrast_tables(block):
    lines = ['### Paired differences on the probability scale, left minus right', '',
             f'Positive values favour the left setting. Only the logistic map difference at {PRIMARY_T} carries a '
             f'claim. The difference at {SECONDARY_T} is supporting evidence and the normal residual map is a '
             'sensitivity analysis.', '']
    rows = []
    for cname, contrast in block['contrasts'].items():
        role = contrast['role'].replace('_', ' ')
        if contrast.get('status') == 'PLACEHOLDER':
            rows.append([CONTRAST_LABELS[cname], role, 'PLACEHOLDER', '', '', ''])
            continue
        nb = contrast['probability_models'][f4.PRIMARY_MODEL]['delta_net_benefit']
        nb_normal = contrast['probability_models'][f4.SENSITIVITY_MODEL]['delta_net_benefit']
        rows.append([CONTRAST_LABELS[cname], role, fmt(contrast['delta_auroc']), fmt(nb[PRIMARY_T]),
                     fmt(nb[SECONDARY_T]), fmt(nb_normal[PRIMARY_T])])
    lines += table(['Contrast', 'Role', 'AUROC', f'Net benefit at {PRIMARY_T}, primary',
                    f'Net benefit at {SECONDARY_T}, secondary', f'Net benefit at {PRIMARY_T}, normal residual map'],
                   rows)
    for rule in f4.RULES:
        lines += [f'### Paired operating point differences {RULE_LABELS[rule]}, descriptive', '',
                  'Both arms must reach the target before a difference is shown. The sensitivity and specificity '
                  'differences sit side by side so that a gain at unequal operating points stays visible.', '']
        rows = []
        for cname, contrast in block['contrasts'].items():
            role = contrast['role'].replace('_', ' ')
            if contrast.get('status') == 'PLACEHOLDER':
                rows.append([CONTRAST_LABELS[cname], role, 'PLACEHOLDER', '', '', ''])
                continue
            op = contrast['operating_points'][rule]
            if op['status'] != 'supported':
                rows.append([CONTRAST_LABELS[cname], role, f'`{op["status"]}`', '', '', ''])
                continue
            rows.append([CONTRAST_LABELS[cname], role, fmt(op['delta_sensitivity']), fmt(op['delta_specificity']),
                         fmt(op['delta_referred_per_1000'], 0), fmt(op['delta_cases_found_per_1000'], 0)])
        lines += table(['Contrast', 'Role', 'Sensitivity', 'Specificity', 'Referred per 1,000',
                        'Cases found per 1,000'], rows)
    return lines


def _cutoff_section(key, block):
    label = f'Haemoglobin below {block["cutoff_g_dl"]:g} g/dL'
    lines = [f'## {label}', '']
    counts = block['counts']
    if counts.get('status') == 'released_lower_bound_20':
        lines += [f'At least {counts["evaluated_lower_bound_20"]:,} people were evaluated and at least '
                  f'{counts["below_cutoff_lower_bound_20"]:,} were below the cutoff. Counts are floored to '
                  'multiples of 20.', '']
    else:
        lines += ['Counts are withheld because a cell is below 20.', '']
    if block.get('status') != 'admitted':
        lines += [f'PLACEHOLDER. This cutoff was not admitted with status `{block.get("status")}`. '
                  'Admission needs at least 50 people on each side of the cutoff and both classes in every '
                  'outer fold.', '']
        return lines
    lines += [f'Prevalence {fmt(block["prevalence"])}.', '']
    arms = [n for n, _, _ in f4.ARMS]
    lines += _claims_section(block)
    lines += ['### Discrimination and out-of-fold calibration, logistic risk map', '']
    lines += _calibration_table(block, arms, f4.PRIMARY_MODEL, True)
    lines += ['### Out-of-fold calibration, normal residual risk map', '',
              'This map is not fitted to case status, so it is the harder calibration test.', '']
    lines += _calibration_table(block, arms, f4.SENSITIVITY_MODEL, False)
    lines += _operating_tables(block, arms)
    lines += _net_benefit_tables(block, arms)
    lines += _contrast_tables(block)
    return lines


def _sex_paragraph(sex):
    if sex['status'] != 'computed':
        return [f'PLACEHOLDER. The retina-predicted sex comparator is unavailable with reason `{sex["reason"]}`.', '']
    frac = sex.get('aireadi_fraction_predicted_female')
    frac_text = (f'labels a share of {frac:.3f} of the evaluation population female'
                 if isinstance(frac, float) else 'labels a suppressed share of the evaluation population female')
    return [f'The retina-predicted sex comparator uses a BRSET classifier with a person cross-validated AUROC of '
            f'{scalar(sex.get("brset_person_cv_auroc_selected_C"))} in BRSET, a value that includes the optimism of '
            f'choosing its penalty. AI-READI sex is not held, so its accuracy in AI-READI is unknown. In AI-READI it '
            f'{frac_text}, with a mean predicted female probability of '
            f'{scalar(sex.get("aireadi_mean_predicted_female_probability"))}. Beating this comparator therefore '
            'does not rule out sex as the source of the retinal haemoglobin signal. Failing to beat it would mean '
            'that sex could explain that signal.', '']


def _age_paragraph(age):
    alphas = ', '.join(f'{a:g}' for a in age['selected_alpha_by_fold'])
    return ['The age-only setting is reference (iv), a ridge on the fold typed-age encoding. Its selected penalties '
            f'by outer fold were {alphas}. A large penalty leaves the held-out scores dominated by fold-specific '
            'intercepts, so cuts and risk maps taken from other folds would flag or skip whole folds instead of '
            'acting on age. Each fold model was therefore replayed, with a largest difference of '
            f'{age["max_abs_difference_g_dl"]:.1e} g/dL against the imported reference, and its own training-fold '
            'scores set the cuts and risk maps for its held-out fold. Every other arm takes its cuts and risk maps '
            'from the held-out scores of the other four folds. The between-fold share of score variance is shown '
            'for every arm, and every operating point is checked against its target.', '']


def render(agg, protocol_sha256, aggregate_sha256, mode):
    lines = [TITLE, '',
             f'Mode `{mode}`. Protocol SHA-256 `{protocol_sha256}`. Aggregate SHA-256 `{aggregate_sha256}`.', '',
             'Every person in the complete blood count cohort with a visible retinal photograph is scored once '
             'by the model of the outer fold that held them out. The scores, folds and comparators are rebuilt '
             'by importing the sealed eye and blood completion run and are checked against its aggregate before '
             'any new statistic is computed.', '']
    rec = agg['ebc_reconciliation']
    lines += [f'Reconciliation with the sealed run has status `{rec.get("status")}` over '
              f'{rec.get("compared_numbers", 0)} numbers.', '']
    pop = agg['population']
    lines += [f'At least {pop["evaluated_lower_bound_20"]:,} people form the evaluation population.', '']
    lines += ['## Prespecified claim rule', '',
              f'The eye gain claim for each primary contrast rests on one interval, the paired net benefit '
              f'difference at a risk threshold of {PRIMARY_T} under the logistic risk map. A claim is made only when '
              f'that interval lies above zero. The same interval at {SECONDARY_T} is supporting evidence only. Every '
              'other threshold, the normal residual risk map and every operating point difference are descriptive, '
              'because no operating rule is named primary. A flag is called useful only when its net benefit '
              f'interval and its net benefit minus treat all interval both lie above zero at {PRIMARY_T}. '
              'An operating point that misses its target is shown but never contrasted.', '']
    lines += ['## Cutoffs and sex', '',
              'AI-READI participant sex is not held in the bound sources, so the WHO sex-specific cutoffs of '
              '12.0 g/dL for non-pregnant women and 13.0 g/dL for men cannot be applied. Pregnancy, altitude and '
              'smoking adjustments are not applied either. Predicted sex is never used to assign a cutoff.', '',
              'The primary cutoff is haemoglobin below 12 g/dL. Everyone below it is below the WHO cutoff for '
              'either sex, and men between 12.0 and 12.9 g/dL are missed by construction. The report says '
              'haemoglobin below 12 g/dL rather than anaemia.', '',
              'The WHO sex-free fallback is haemoglobin below 11 g/dL, the WHO moderate or severe band, which is '
              'the same for non-pregnant women and men. It is analysed only when the data admit it.', '']
    lines += _sex_paragraph(agg['predicted_sex_reference'])
    lines += ['## Age-only reference', '']
    lines += _age_paragraph(agg['age_only_reference'])
    for key in f4.CUTOFFS:
        lines += _cutoff_section(key, agg['cutoffs'][key])
    lines += ['## Limitations', '']
    lines += [f'- `{item}`' for item in agg['limitations']]
    lines += ['', 'Intervals are 95% percentile intervals from 1,000 paired participant bootstrap draws within '
              'outer folds. They cover the fixed scores, risk maps and cuts, and not the uncertainty of fitting '
              'them. Released values are rounded to three decimals and rates per 1,000 to whole numbers. Cells '
              'under 20 are suppressed, but exact counts of released cells, and possibly the exact size of the '
              'evaluation population, may be derivable from the rounded rates. Never publish that size beside an '
              'exact count of the enclosing cohort.', '']
    text = '\n'.join(lines)
    check_prose(text)
    return text


def failure_report(phase, code, locations, protocol_sha256=None):
    lines = [TITLE, '', 'Technical failure. The run stopped and no result was written.', '',
             f'Phase `{phase}`.', '', f'Failure code `{code}`.', '']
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
            raise ebc.ContractFailure('report_prose_punctuation_rule')
