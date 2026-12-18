"""Supplementary U1 report built only from the hash-checked U1 aggregate."""
import argparse
import json
from pathlib import Path

from bran_clinical_semantics_v1 import CBC_FIELDS, CANONICAL_UNITS
from bran_v5_completion_utility_metrics_u1 import ARMS, CONTRASTS, validate_aggregate
from run_bran_multisource_retinal_features_v2 import quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
LABELS = {'median': 'Training medians', 'ridge': 'Raw-input Ridge',
          'native_no_retina': 'BRAN without retina', 'observed_cbc': 'Observed CBC reference',
          'native_with_retina': 'BRAN with retina*', 'noncbc_only': 'Non-CBC-only classifier'}
FIELDS = {'hct': 'Hematocrit', 'hemoglobin': 'Hemoglobin', 'mch': 'MCH', 'mchc': 'MCHC',
          'mcv': 'MCV', 'plt': 'Platelets', 'rbc': 'Red cells', 'rdw': 'RDW', 'wbc': 'White cells'}
CONTRAST_LABELS = {'native_minus_median': 'BRAN without retina minus medians',
                   'native_minus_ridge': 'BRAN without retina minus Ridge'}
DISPLAY = ('noncbc_only', 'median', 'ridge', 'native_no_retina', 'observed_cbc', 'native_with_retina')


def number(value, *, signed=False, digits=None):
    digits = (4 if signed else 3) if digits is None else digits
    return f'{value:+.{digits}f}' if signed else f'{value:.{digits}f}'


def estimate(point, bounds, *, signed=False, digits=None):
    return f'{number(point, signed=signed, digits=digits)} [{number(bounds[0], signed=signed, digits=digits)}, {number(bounds[1], signed=signed, digits=digits)}]'


def payload(aggregate, pins):
    validate_aggregate(aggregate, tuple(aggregate['screening_endpoints']))
    macro = aggregate['screening_macro']
    screening = [['CBC value source / classifier', 'Macro AUROC [95% CI]']]
    for arm in DISPLAY:
        cell = macro.get('arms', {}).get(arm)
        screening.append([LABELS[arm], estimate(cell['auroc'], cell['ci95'], digits=4) if cell else 'Unsupported'])
    comparisons = [['Prespecified paired comparison', 'AUROC difference [family 95% interval]']]
    evidence = []
    for key in CONTRASTS:
        cell = macro.get('contrasts', {}).get(key)
        comparisons.append([CONTRAST_LABELS[key],
            estimate(cell['delta_auroc'], cell['interval'], signed=True) if cell else 'Unsupported'])
        evidence.append({'comparison': key, 'supported': cell is not None,
                         'positive_interval': bool(cell and cell['interval'][0] > 0),
                         'negative_interval': bool(cell and cell['interval'][1] < 0)})
    blood = [['Withheld measurement', 'Unit', 'Medians', 'Ridge', 'BRAN\nno retina', 'BRAN\nwith retina*']]
    blood_intervals = []
    for field in CBC_FIELDS:
        cell = aggregate['measurement_completion'][field]['groups']['overall']
        row = [FIELDS[field], CANONICAL_UNITS[field]]
        interval_row = [FIELDS[field], CANONICAL_UNITS[field]]
        for arm in ('median', 'ridge', 'native_no_retina', 'native_with_retina'):
            item = cell.get('arms', {}).get(arm)
            row.append(number(item['mae']) if item else 'Unsupported')
            interval_row.append(estimate(item['mae'], item['ci95']) if item else 'Unsupported')
        blood.append(row); blood_intervals.append(interval_row)
    low = aggregate['measurement_completion']['hemoglobin']['groups']['hb_below_12_research_stratum']
    low_rows = [['Hemoglobin <12 g/dL research stratum', 'MAE, g/dL [95% CI]']]
    for arm in ('median', 'ridge', 'native_no_retina', 'native_with_retina'):
        cell = low.get('arms', {}).get(arm)
        low_rows.append([LABELS[arm], estimate(cell['mae'], cell['ci95']) if cell else 'Unsupported'])
    pages = [
        {'kind': 'screening', 'title': 'Disease detection after CBC completion',
         'subtitle': 'Same observed-CBC classifier, different replacement values', 'rows': screening},
        {'kind': 'contrasts', 'title': 'Completion utility compared with simple imputers',
         'subtitle': 'Paired contrasts control the two prespecified comparisons', 'rows': comparisons},
        {'kind': 'blood', 'title': 'Accuracy of all nine completed CBC measurements',
         'subtitle': 'Whole CBC hidden. Mean absolute error in original units', 'rows': blood},
        {'kind': 'low_hb', 'title': 'Low-hemoglobin measurement error',
         'subtitle': 'Hb <12 g/dL is a research stratum, not a universal anemia definition', 'rows': low_rows}]
    return {'schema': 'bran-u1-publication-handoff-v1', 'source': pins, 'pages': pages,
            'macro': macro, 'measurement_completion': aggregate['measurement_completion'],
            'all_endpoint_results': aggregate['screening_endpoints'],
            'blood_interval_rows': blood_intervals, 'primary_evidence': evidence,
            'cohort_coverage': aggregate['cohort_coverage'],
            'complete_prespecified_25_panel': aggregate['complete_prespecified_25_panel'],
            'patient_level_output_emitted': False, 'encoder_updated': False,
            'limitations': aggregate['limitations']}


def markdown(data):
    lines = ['# V5 completed-CBC utility: U1', '',
        'This study uses the retained V5 checkpoints without changing the encoder or native heads. '
        'It evaluates a selected AI-READI development population with all nine CBC assays originally observed '
        'and at least one non-CBC physiological input. The complete CBC and its observation flags are erased '
        'before model inference. Missing values are estimates, never assay observations.', '',
        'Five fixed outer folds separate readout fitting from evaluation. The downstream StandardScaler '
        'and L2 logistic classifier (C=1, maximum 5,000 iterations) fit genuinely observed CBC values '
        'in the corresponding training partition. At evaluation, the same fitted classifier receives '
        'median, Ridge, native BRAN or truly observed CBC values. A separately fitted non-CBC-only '
        'classifier uses the same population and budget.', '',
        'The primary comparisons use no retinal inputs. The retinal completion context receives additional '
        'information and is secondary. The panel excludes the assay-defined elevated-A1C endpoint, leaving '
        '25 prespecified recorded conditions. This does not change the separate native 26-head benchmark.', '',
        'Uncertainty uses 1,000 matched participant-within-fold bootstrap draws, with at least 900 valid. '
        'Absolute AUROC and MAE intervals are marginal 95% fixed-fit intervals. The two primary macro '
        'differences use Bonferroni percentile intervals targeting joint 95% coverage. Per-condition results '
        'remain exploratory. Intervals do not capture all model-selection uncertainty.', '']
    for page in data['pages']:
        lines += ['## '+page['title'], '', page['subtitle']+'.', '']
        rows = page['rows']
        lines.append('| '+' | '.join(c.replace('\n', ' ') for c in rows[0])+' |')
        lines.append('| '+' | '.join('---' for _ in rows[0])+' |')
        lines += ['| '+' | '.join(c.replace('\n', ' ') for c in row)+' |' for row in rows[1:]]
        lines.append('')
    for row in data['primary_evidence']:
        finding = ('unsupported' if not row['supported'] else
                   'positive adjusted interval' if row['positive_interval'] else
                   'negative adjusted interval' if row['negative_interval'] else 'interval includes zero')
        lines.append(f"- {CONTRAST_LABELS[row['comparison']]}: {finding}.")
    lines += ['', '## Interpretation limits', '',
        'Imputation cannot create independent patient information from the same inputs. This study tests '
        'compatibility with a fixed measurement-based readout and compares it with a classifier designed '
        'for the available non-CBC information. Reused development data and selected complete-CBC support '
        'limit generalization. These findings do not establish performance under natural missingness, '
        'clinical assay equivalence, calibrated individual intervals, blood-draw replacement, or a new '
        'validated disease subtype.', '',
        'The full per-condition results, original-unit bias/RMSE and measurement intervals remain in '
        '`figure_data.json` and the authenticated source aggregate. Unsupported results remain unsupported.', '',
        '## Evidence binding', '',
        f"Protocol SHA-256: `{data['source']['protocol_sha256']}`.", '',
        f"Aggregate SHA-256: `{data['source']['aggregate_sha256']}`.", '']
    return '\n'.join(lines)


def figure(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={'width_ratios': [1.1, 1]})
    macro = data['macro']
    if macro['status'] == 'supported':
        ax = axes[0]
        for i, arm in enumerate(DISPLAY):
            cell = macro['arms'][arm]
            color = '#147F79' if arm.startswith('native') else '#7B8C95'
            ax.barh(i, cell['auroc']-.5, left=.5, facecolor='none', edgecolor=color, linewidth=1.6, height=.55)
            ax.hlines(i, *cell['ci95'], color='#243942', linewidth=1.7)
            ax.vlines(cell['ci95'], i-.12, i+.12, color='#243942', linewidth=1.2)
        low = min(.5, min(v['ci95'][0] for v in macro['arms'].values())-.01)
        high = max(v['ci95'][1] for v in macro['arms'].values())+.015
        ax.set_xlim(low, max(.75, high)); ax.set_yticks(range(6), [LABELS[x] for x in DISPLAY]); ax.invert_yaxis()
        ax.set_xlabel('Macro AUROC [marginal 95% CI]\nDisplayed baseline = 0.50')
        ax = axes[1]
        for i, key in enumerate(CONTRASTS):
            cell = macro['contrasts'][key]
            ax.hlines(i, *cell['interval'], color='#147F79', linewidth=2)
            ax.scatter([cell['delta_auroc']], [i], color='#147F79', s=45, zorder=3)
        ax.axvline(0, color='#768790', linewidth=1)
        ax.set_yticks([0, 1], ['BRAN − medians', 'BRAN − Ridge']); ax.set_ylim(1.5, -.5)
        ax.set_xlabel('Paired AUROC difference\nFamily 95% intervals for two contrasts')
    else:
        for ax in axes:
            ax.text(.5, .5, 'Prespecified 25-condition macro panel\nunsupported under the frozen rules',
                    ha='center', va='center', transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
    for ax in axes:
        for side in ('top', 'right', 'left'): ax.spines[side].set_visible(False)
        ax.grid(axis='x', color='#E8ECEE', linewidth=.6); ax.set_axisbelow(True)
    fig.suptitle('Does completed CBC preserve disease-detection information?', x=.02, ha='left', fontsize=16, fontweight='bold')
    fig.text(.02, .035, 'Whole CBC hidden. Reused development data. 25 recorded conditions. *Retinal completion has additional information.\nThe non-CBC-only classifier fits separately. All other arms substitute CBC values into the same observed-CBC classifier.', fontsize=9, color='#52656E')
    fig.subplots_adjust(left=.19, right=.98, bottom=.25, top=.84, wspace=.64)
    return fig


def build(attempt, out):
    from audit_bran_v5_completion_utility_u1 import authenticate
    if out.exists() or not out.is_relative_to(ROOT): raise ValueError('new_workspace_output_required')
    source, aggregate, pins = authenticate(attempt)
    data = payload(aggregate, pins)
    out.mkdir(parents=True)
    write_json(out/'figure_data.json', data)
    (out/'MANUSCRIPT_ADDENDUM.md').write_text(markdown(data))
    fig = figure(data)
    for suffix in ('svg', 'pdf', 'png'): fig.savefig(out/f'completion_utility.{suffix}', dpi=180, facecolor='white')
    import matplotlib.pyplot as plt
    plt.close(fig)
    write_json(out/'manifest.json', {'source': pins, 'source_directory': str(source.relative_to(ROOT)),
        'generator_sha256': sha(Path(__file__)),
        'outputs': {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()},
        'patient_level_output_emitted': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True); args = parser.parse_args()
    ok = False
    with quiet():
        try: build(args.attempt, args.output.resolve()); ok = True
        except Exception: pass
    print(json.dumps({'status': 'report_created' if ok else 'report_not_created', 'patient_level_output_emitted': False}))
    raise SystemExit(0 if ok else 1)
