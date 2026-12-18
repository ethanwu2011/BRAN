"""Render report.md from aggregate.json only."""
from __future__ import annotations

from k24_metrics import BAND_NAMES
from k24_common import (DOMAINS, ENDPOINTS, ENDPOINTS_LOCKED_2022_2023, ENDPOINTS_NOT_MEASURED_2024,
                        GUIDE_DELETION_SECTION, HB_ARMS, HB_CONTRASTS, LE_ARMS, NATIVE_TRANSFER_ARM, PATTERNS,
                        SCREEN_ARMS, SCREEN_CONTRASTS)

DOMAIN_NAME = {'all': 'All adults', 'men': 'Men', 'women': 'Women'}
ENDPOINT_NAME = {'sinusitis': 'sinusitis', 'otitis_media': 'otitis media', 'sleep_apnea': 'sleep apnoea'}
PATTERN_NAME = {'natural': 'Natural missingness', 'drop25': 'Further 25% of fields removed',
                'drop50': 'Further 50% of fields removed', 'drop75': 'Further 75% of fields removed',
                'no_labs': 'All blood chemistry removed'}
WITHHELD = 'withheld'
PLACEHOLDER = 'PLACEHOLDER'


def metric(m, digits=3, signed=False):
    if not isinstance(m, dict) or m.get('status') != 'released':
        return WITHHELD
    point = m.get('point', m.get('estimate'))
    lo, hi = m['ci95']
    f = (lambda v: f'{v:+.{digits}f}') if signed else (lambda v: f'{v:.{digits}f}')
    return f'{f(point)} [{f(lo)}, {f(hi)}]'


def count(c):
    return 'fewer than 20' if c == '<20' else (f'{c:,}' if isinstance(c, int) else str(c))


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] * len(header)) + '|']
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return out


def _names(labels):
    labels = list(labels)
    if len(labels) <= 1:
        return ''.join(labels)
    return ', '.join(labels[:-1]) + ' and ' + labels[-1]


def _reviewed_sentence(s):
    reviewed = s.get('reviewed_absent_endpoint_labels_2024')
    if not reviewed:
        return []
    if s.get('reviewed_absence_exact'):
        return [f'The reviewed absence of {_names(reviewed)} was observed exactly, as the attempt 2 technical '
                'correction requires.', '']
    absent = s.get('absent_endpoint_labels_2024') or []
    return [f'The reviewed absence of {_names(reviewed)} was not observed exactly. The absent endpoint labels were '
            f'{_names(absent) if absent else "none"}, so Stage 0 failed closed.', '']


def _failure(a):
    lines = ['# BRAN KNHANES 2024 locked temporal external test', '',
             f'Status is {a.get("status", "unknown").replace("_", " ")}. No 2024 performance result exists, so every '
             f'Figure 5 cell that depends on KNHANES 2024 stays {PLACEHOLDER}.', '']
    if a.get('status') == 'stage0_schema_mismatch':
        s = a.get('stage0', {})
        lines += ['## Stage 0 header contract', '',
                  f'The 2024 header disagreed with the 2022 and 2023 contract on {s.get("mismatch_count", 0)} attribute '
                  'checks. No 2024 row was decoded and no readout was fitted. Review each listed variable against the '
                  'phase 9 guide before any rerun.', '']
        lines += _reviewed_sentence(s)
        lines += table(['Variable', 'Role', 'Attribute', 'Expected', 'Observed'],
                       [[m['variable'], m['role'], m['attribute'], ' or '.join(str(x) for x in m['expected'])
                         if isinstance(m['expected'], list) else str(m['expected']), str(m['observed'])]
                        for m in s.get('mismatches', [])])
    else:
        lines += [f'The run stopped at stage {a.get("stage", "unknown").replace("_", " ")} with failure code '
                  f'{a.get("failure_code", "unknown")}. The code is an authored identifier and contains no data.', '']
    lines += ['', f'Protocol SHA-256 {a.get("protocol_sha256", PLACEHOLDER)}.', '']
    return '\n'.join(lines) + '\n'


def render(a):
    if a.get('status') != 'completed':
        return _failure(a)
    r = a['results']
    s0 = a['stage0']
    pop = r['populations']
    lines = ['# BRAN KNHANES 2024 locked temporal external test', '']
    mode = a.get('mode')
    if mode != 'execute':
        lines += [f'This report comes from the {mode} mode on fabricated fixtures. It carries no scientific result.', '']
    lines += ['The retained R7 model was applied without any change to adults aged 19 to 79 in the KNHANES 2024 '
              'release. The clinical-only route received the seventeen guide-bound KNHANES measurements with typed age '
              'and no retina. The whole blood count was hidden from every input. Every readout and comparator was '
              'fitted on KNHANES 2022 to 2023 only, its bytes were hashed, and only then were 2024 rows decoded and '
              'scored once. KNHANES 2022 to 2023 was evaluated before, and the 2024 design was informed by those '
              'results. Intervals treat fitted predictions as fixed and reflect the 2024 survey design only.', '']
    absent = s0.get('absent_endpoint_labels_2024') or []
    present = s0.get('required_variables_present_2024', s0['required_variables'])
    if absent:
        lines += ['## Stage 0 header contract', '',
                  f'Of {s0["required_variables"]} required variables, {present} were present in 2024 and matched the '
                  '2022 and 2023 contract on name, type, label, format and length. The endpoint labels '
                  f'{_names(absent)} were absent, which equals the reviewed set of the attempt 2 technical correction. '
                  f'The 2024 header lists {s0["columns_2024"]} columns and '
                  f'{count(s0.get("header_participants_2024"))} participants. Code and unit gates after decoding '
                  f'returned {a["gates"]["value_domain"]["status"]} and {a["gates"]["units"]["status"]}.', '']
    else:
        lines += ['## Stage 0 header contract', '',
                  f'All {s0["required_variables"]} required variables matched the 2022 and 2023 contract on name, type, '
                  f'label, format and length. The 2024 header lists {s0["columns_2024"]} columns and '
                  f'{count(s0.get("header_participants_2024"))} participants. Code and unit gates after decoding returned '
                  f'{a["gates"]["value_domain"]["status"]} and {a["gates"]["units"]["status"]}.', '']
    dropped = r['screening'].get('not_measured_2024') or {}
    # aggregate.json sorts keys, so restore the original endpoint order, which is also guide page order.
    dropped = {e: dropped[e] for e in sorted(dropped, key=lambda e: (
        list(ENDPOINTS_LOCKED_2022_2023).index(e) if e in ENDPOINTS_LOCKED_2022_2023 else len(ENDPOINTS_LOCKED_2022_2023), e))}
    if dropped:
        names = [ENDPOINT_NAME.get(e, e.replace('_', ' ')) for e in dropped]
        pages = [str(ENDPOINTS_NOT_MEASURED_2024[e][3]) for e in dropped if e in ENDPOINTS_NOT_MEASURED_2024]
        lines += ['## Endpoints not measured in 2024', '',
                  f'The KNHANES 2024 ALL table has no physician-diagnosis label column for {_names(names)}. The bound '
                  f'phase 9 guide documents this absence. Footnote 1 on PDF pages {_names(pages)}, which define '
                  f'{_names(v["label"] for v in dropped.values())}, limits these items to 2022 and 2023. Guide section '
                  f'{GUIDE_DELETION_SECTION["section"]} (PDF page {GUIDE_DELETION_SECTION["pdf_page"]}) states that '
                  'they were deleted from the 2024 health questionnaire when the 2019 to 2023 joint survey with the '
                  'Korean otorhinolaryngology society ended. The locked 2022 to 2023 endpoint specification already '
                  'cited these pages, so the absence was documented before attempt 1, and the attempt 1 header read '
                  'triggered this correction. These endpoints were '
                  'dropped from the whole 2024 analysis before any 2024 row was decoded. No readout was fitted for them '
                  'on 2022 to 2023 and no 2024 score exists, so their 2024 cells read not measured in 2024. The '
                  f'screening panel therefore holds at most {len(ENDPOINTS)} of the {len(ENDPOINTS_LOCKED_2022_2023)} '
                  'endpoints locked in the 2022 to 2023 study. The primary macro AUROC and the label-efficiency key '
                  'secondary both average over this smaller panel, so neither is directly comparable with a '
                  'ten-endpoint macro.', '']
        lines += table(['Endpoint', 'Label variable', '2024 status'],
                       [[ENDPOINT_NAME.get(e, e.replace('_', ' ')), v['label'], 'not measured in 2024']
                        for e, v in dropped.items()]) + ['']
    t = pop['test_2024']
    lines += ['## Populations', '',
              f'The 2024 survey design held {count(t["positive_weight_participants"])} people with a positive '
              f'examination weight, of whom {count(t["adults_19_to_79"])} were aged 19 to 79. Counts below 20 are '
              'withheld and other counts are rounded down to a multiple of 10.', '']
    lines += table(['Group', 'Haemoglobin target', 'Anaemic', 'Not anaemic'],
                   [[DOMAIN_NAME[d], count(t['hb_target_eligible'][d]), count(t['anaemia_domain'][d]['anaemic']),
                     count(t['anaemia_domain'][d]['not_anaemic'])] for d in DOMAINS])
    lines += ['']
    lines += _screening(r['screening'])
    lines += _hemoglobin(r['hemoglobin'])
    lines += _label_efficiency(r['label_efficiency'])
    lines += _secondaries(r['key_secondaries'], r['label_efficiency'].get('panel', []))
    lines += ['## Fit lock and provenance', '',
              f'Fitted object lock SHA-256 {a["lock"]["fit_lock_sha256"]}. It was computed before any 2024 row was '
              'decoded and every object hash was unchanged after scoring. The R7 fold 0 checkpoint reloaded to '
              f'identical states. Protocol SHA-256 {a["protocol_sha256"]}. Logistic fits that did not converge '
              f'numbered {a["lock"]["logistic_nonconverged"]} of {a["lock"]["logistic_fits"]}.', '']
    lines += ['## Limits', '',
              '- KNHANES holds no retinal photographs, so this test covers the clinical-only route and cannot show any '
              'fusion benefit.',
              '- Physician diagnoses are self-reported histories, not adjudicated incident disease.',
              '- The hypertension native head transfer has a changed ascertainment and is secondary.',
              '- Intervals omit fitting, tuning and representation uncertainty.',
              '- Unweighted readouts were fitted on a previously evaluated cohort.',
              '- Sinusitis, otitis media and sleep apnoea were not measured in 2024, so the primary macro AUROC and the '
              'label-efficiency key secondary average over a smaller panel than in the 2022 to 2023 study.',
              '- Calibration is secondary and descriptive. Readouts were fitted without survey weights and on pooled '
              'pattern copies, so miscalibration in 2024 can reflect prevalence change, weighting or transport.', '']
    return '\n'.join(lines) + '\n'


def _screening(s):
    p = s['primary']
    lines = ['## Disease detection with missing data', '']
    res = p['result']
    decision = p.get('decision', 'not_estimable').replace('_', ' ')
    lines += [f'The primary estimand is the macro AUROC averaged over natural missingness, a further 50% field removal '
              f'and all blood chemistry removed, for the BRAN state logistic readout minus mask-trained gradient '
              f'boosting. The difference was {metric(res, signed=True)} with a noninferiority margin of '
              f'{p["margin"]:+.3f}. The decision was {decision}. The panel held {len(p["panel"])} endpoints.', '']
    for d in DOMAINS:
        m = s['macro'][d]
        if m.get('status') == 'suppressed' or 'patterns' not in m:
            lines += [f'{DOMAIN_NAME[d]} macro results are withheld because no endpoint passed the count gate.', '']
            continue
        lines += [f'### Macro AUROC, {DOMAIN_NAME[d].lower()}', '',
                  f'Panel of {len(m["panel"])} endpoints.', '']
        rows = [[PATTERN_NAME[pt]] + [metric(m['patterns'][pt]['arms'][arm]) for arm in SCREEN_ARMS] for pt in PATTERNS]
        rows.append(['Average of the three primary patterns'] + [metric(m['primary_three_pattern_average']['arms'][arm])
                                                                  for arm in SCREEN_ARMS])
        rows.append(['Average of all five patterns'] + [metric(m['five_pattern_average']['arms'][arm]) for arm in SCREEN_ARMS])
        lines += table(['Pattern'] + list(SCREEN_ARMS), rows) + ['']
        crow = [[PATTERN_NAME[pt]] + [metric(m['patterns'][pt]['contrasts'][f'{a}_minus_{b}'], signed=True)
                                      for a, b in SCREEN_CONTRASTS] for pt in PATTERNS]
        crow.append(['Average of the three primary patterns'] + [
            metric(m['primary_three_pattern_average']['contrasts'][f'{a}_minus_{b}'], signed=True) for a, b in SCREEN_CONTRASTS])
        lines += table(['Pattern'] + [f'{a} minus {b}' for a, b in SCREEN_CONTRASTS], crow) + ['']
    lines += ['### Every endpoint, pattern and comparator', '',
              'Each endpoint has an AUROC table and two secondary calibration tables. The calibration intercept comes '
              'from a survey-weighted logistic model of the 2024 label with the logit of the predicted probability as '
              'offset, ideal 0. The calibration slope is the coefficient of that logit, ideal 1. Calibration intervals '
              'use the same bootstrap draws as the AUROC intervals.', '']
    for e in ENDPOINTS:
        entry = s['endpoints'][e]
        if entry.get('status') != 'released':
            lines += [f'{e.replace("_", " ").capitalize()} was withheld ({entry.get("status", "").replace("_", " ")}).', '']
            continue
        arms = list(SCREEN_ARMS) + ([NATIVE_TRANSFER_ARM] if e == 'hypertension' else [])
        lines += [f'#### {e.replace("_", " ").capitalize()}', '',
                  f'Erased defining measurements {", ".join(ENDPOINTS[e][2]) or "none beyond the blood count"}. '
                  f'Weighted common-support retention {entry["coverage_retention"]:.3f}.', '']
        rows = []
        for d in DOMAINS:
            for pt in PATTERNS:
                cell = entry['patterns'][pt][d]
                if cell.get('status') == 'suppressed':
                    rows.append([DOMAIN_NAME[d], PATTERN_NAME[pt]] + [WITHHELD] * len(arms))
                else:
                    rows.append([DOMAIN_NAME[d], PATTERN_NAME[pt]] + [metric(cell['arms'][arm]) for arm in arms])
        lines += ['AUROC', ''] + table(['Group', 'Pattern'] + arms, rows) + ['']
        for key, title, signed in (('intercept', 'Calibration intercept, ideal 0', True),
                                   ('slope', 'Calibration slope, ideal 1', False)):
            rows = []
            for d in DOMAINS:
                for pt in PATTERNS:
                    cell = entry['patterns'][pt][d]
                    if cell.get('status') == 'suppressed' or 'calibration' not in cell:
                        rows.append([DOMAIN_NAME[d], PATTERN_NAME[pt]] + [WITHHELD] * len(arms))
                    else:
                        rows.append([DOMAIN_NAME[d], PATTERN_NAME[pt]] +
                                    [metric(cell['calibration'][arm][key], signed=signed) for arm in arms])
            lines += [title, ''] + table(['Group', 'Pattern'] + arms, rows) + ['']
    for e, v in (s.get('not_measured_2024') or {}).items():
        lines += [f'{ENDPOINT_NAME.get(e, e.replace("_", " ")).capitalize()} ({v["label"]}) was not measured in 2024 '
                  'and has no AUROC or calibration cell.', '']
    return lines


def _hemoglobin(h):
    lines = ['## Haemoglobin without a blood count', '',
             'The blood count was hidden from every arm. Errors are survey-weighted in g/dL. Anaemia uses WHO '
             'cutoffs of 13 g/dL in men and 12 g/dL in non-pregnant women, with pregnant women excluded. Secondary '
             'calibration reports the survey-weighted mean of measured minus predicted haemoglobin and the '
             'least-squares slope of measured on predicted haemoglobin, with intervals from the same bootstrap draws '
             'as the AUROC. The training median arm predicts a constant, so its slope is withheld.', '']
    for pt in PATTERNS:
        block = h['patterns'][pt]
        lines += [f'### {PATTERN_NAME[pt]}', '']
        rows = []
        for d in DOMAINS:
            cell = block[d]
            if cell.get('status') != 'released':
                rows.append([DOMAIN_NAME[d], count(cell.get('n'))] + [WITHHELD] * len(HB_ARMS))
                continue
            rows.append([DOMAIN_NAME[d], count(cell['n'])] + [metric(cell['arms'][arm]['mae']) for arm in HB_ARMS])
        lines += ['Mean absolute error', ''] + table(['Group', 'People'] + list(HB_ARMS), rows) + ['']
        rows = []
        for d in DOMAINS:
            cell = block[d]
            if cell.get('status') != 'released':
                continue
            rows.append([DOMAIN_NAME[d]] + [metric(cell['arms'][arm]['bias'], signed=True) for arm in HB_ARMS])
        lines += ['Signed bias, predicted minus measured', ''] + table(['Group'] + list(HB_ARMS), rows) + ['']
        for key, title, signed in (('calibration_in_the_large_g_dl',
                                    'Calibration in the large, measured minus predicted g/dL, ideal 0', True),
                                   ('slope', 'Calibration slope of measured on predicted haemoglobin, ideal 1', False)):
            rows = []
            for d in DOMAINS:
                cell = block[d]
                if cell.get('status') != 'released' or 'calibration' not in cell:
                    continue
                rows.append([DOMAIN_NAME[d]] + [metric(cell['calibration'][arm][key], signed=signed) for arm in HB_ARMS])
            lines += [title, ''] + table(['Group'] + list(HB_ARMS), rows) + ['']
        rows = []
        for d in DOMAINS:
            cell = block[d]
            if cell.get('status') != 'released':
                continue
            rows.append([DOMAIN_NAME[d]] + [metric(cell['contrasts'][f'{a}_minus_{b}'], signed=True) for a, b in HB_CONTRASTS])
        lines += ['Paired error differences', ''] + table(['Group'] + [f'{a} minus {b}' for a, b in HB_CONTRASTS], rows) + ['']
        rows = []
        for d in DOMAINS:
            cell = block[d]
            if cell.get('status') != 'released':
                continue
            low = cell['anaemic_stratum']
            if low.get('status') == 'suppressed':
                rows.append([DOMAIN_NAME[d], count(low['n'])] + [WITHHELD] * len(HB_ARMS))
            else:
                rows.append([DOMAIN_NAME[d], count(low['n'])] + [f'{metric(low["arms"][arm]["mae"])} bias '
                                                                 f'{metric(low["arms"][arm]["bias"], signed=True)}'
                                                                 for arm in HB_ARMS])
        lines += ['Error among people with anaemia', ''] + table(['Group', 'People'] + list(HB_ARMS), rows) + ['']
        rows = []
        for d in DOMAINS:
            cell = block[d]
            if cell.get('status') != 'released':
                continue
            an = cell['anaemia_detection']
            if an.get('status') != 'released':
                rows.append([DOMAIN_NAME[d], count(an['anaemic'])] + [WITHHELD] * len(HB_ARMS))
                continue
            rows.append([DOMAIN_NAME[d], count(an['anaemic'])] + [
                f'AUROC {metric(an["arms"][arm]["auroc"])} sensitivity {metric(an["arms"][arm]["sensitivity"])} '
                f'specificity {metric(an["arms"][arm]["specificity"])}' for arm in HB_ARMS])
        lines += ['WHO anaemia detection', ''] + table(['Group', 'Anaemic'] + list(HB_ARMS), rows) + ['']
        if pt == 'natural':
            rows = []
            for d in DOMAINS:
                cell = block[d]
                if cell.get('status') != 'released':
                    continue
                for band in BAND_NAMES:
                    b = cell['calibration_bias_by_true_band'][band]
                    if b.get('status') == 'suppressed':
                        rows.append([DOMAIN_NAME[d], band.replace('_', ' '), count(b['n'])] + [WITHHELD] * len(HB_ARMS))
                    else:
                        rows.append([DOMAIN_NAME[d], band.replace('_', ' '), count(b['n'])] +
                                    [metric(b['bias'][arm], signed=True) for arm in HB_ARMS])
            lines += ['Bias by measured haemoglobin band', ''] + table(['Group', 'Band g/dL', 'People'] + list(HB_ARMS), rows) + ['']
    return lines


def _label_efficiency(le):
    lines = ['## Label efficiency', '',
             'Fixed logistic probes on the BRAN state and on raw inputs were refitted on stratified subsamples of '
             'KNHANES 2022 to 2023 natural inputs and scored on '
             'the same 2024 people. Intervals cover the 2024 design for the mean over repeats and omit the spread '
             'between subsamples, which is shown separately.', '',
             f'Each AUROC is a macro over the primary panel of {len(le.get("panel", []))} endpoints. Because '
             f'{_names(ENDPOINT_NAME.get(e, e.replace("_", " ")) for e in ENDPOINTS_NOT_MEASURED_2024)} were not '
             f'measured in 2024, this panel holds at most {len(ENDPOINTS)} of the {len(ENDPOINTS_LOCKED_2022_2023)} '
             'locked endpoints. The curve and its key secondary at 250 labels are therefore not directly comparable '
             'with a ten-endpoint label-efficiency macro.', '']
    rows = []
    for size, cell in le['sizes'].items():
        if cell.get('status') == 'suppressed':
            rows.append([size, 0] + [WITHHELD] * (len(LE_ARMS) + 2))
            continue
        rows.append([size, cell['repeats']] + [metric(cell['arms'][arm]) for arm in LE_ARMS] +
                    [f'{cell["repeat_sd"]["bran_state_logistic"]:.3f}'] +
                    [metric(cell['contrasts'][f'bran_state_logistic_minus_{b}'], signed=True) for b in LE_ARMS[1:]])
    lines += table(['Labels', 'Repeats', *LE_ARMS, 'BRAN repeat SD'] + [f'BRAN minus {b}' for b in LE_ARMS[1:]],
                   rows) + ['']
    return lines


def _secondaries(k, panel=()):
    hb = k['hb']
    le = k['label_efficiency']
    holm = k['holm_adjusted_p']
    lines = ['## Key secondaries', '',
             f'Haemoglobin error of the state ridge readout minus raw gradient boosting under natural missingness was '
             f'{metric(hb, signed=True)} g/dL against a margin of +0.05 g/dL, decision '
             f'{hb.get("decision", "not estimable").replace("_", " ")}. The label-efficiency contrast at 250 labels, '
             f'BRAN state logistic minus raw logistic, was {metric(le, signed=True)}, decision '
             f'{le.get("decision", "not estimable").replace("_", " ")}. It averages over the same panel of '
             f'{len(panel)} endpoints as the primary estimand, at most {len(ENDPOINTS)} of the '
             f'{len(ENDPOINTS_LOCKED_2022_2023)} endpoints locked in the 2022 to 2023 study.', '']
    if isinstance(holm, dict) and holm.get('status') != 'suppressed':
        met = k.get('holm_met', {})
        lines += [f'Holm-adjusted one-sided p values were {holm.get("hb", float("nan")):.4f} for haemoglobin and '
                  f'{holm.get("label_efficiency", float("nan")):.4f} for label efficiency, judged at a one-sided 0.025 '
                  f'level. The haemoglobin secondary was {"met" if met.get("hb") else "not met"} and the '
                  f'label-efficiency secondary was {"met" if met.get("label_efficiency") else "not met"}. Neither '
                  'secondary is gated on the primary result.', '']
    else:
        lines += ['The Holm family was incomplete, so no adjusted p value is reported.', '']
    return lines
