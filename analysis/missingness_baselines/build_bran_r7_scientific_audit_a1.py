"""Post hoc R7 evidence map built from aggregate results only. No patient data is loaded and no model is fit."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import run_bran_r7_fixed_state_p1 as p1
from audit_bran_source_pattern_v6 import public_terminal, validate_native
from bran_clinical_semantics_v1 import CBC_FIELDS, CANONICAL_UNITS
from build_bran_v5_modality_atlas import NAMES

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'BRAN_R7_SCIENTIFIC_AUDIT_A1_2026-09-23'
ROUTES = ('both', 'clinical', 'retinal')
CONTEXTS = ('single_target_hidden', 'red_cell_hidden', 'whole_cbc_hidden',
            'single_target_no_retina', 'red_cell_no_retina', 'whole_cbc_no_retina')
NATIVE_SHA = '90da7a28d511141ce722b1ac43dcea041fde6a655833de547189397a0223ec7f'


def require(ok):
    if not ok:
        raise ValueError('r7_scientific_audit_a1_invalid') from None


def sources():
    receipt = p1.authenticate(1)
    protocol, native, terminal = public_terminal(
        ROOT/'BRAN_ROBUST_CLINICAL_R7_NATIVE_EVALUATE_ATTEMPT1')
    validate_native(native['result'])
    fixed_protocol = p1._read(p1.paths()/'protocol.json')
    require(protocol['source_binding'] == fixed_protocol['r7_source_binding']
            and protocol['fit_receipt'] == fixed_protocol['r7_fit_receipt']
            and terminal['aggregate_sha256'] == NATIVE_SHA
            and native['role_adapter']['S'] == 'R7_robust_input_R')
    fixed = p1._read(p1.paths()/'aggregate.json')
    return native['result'], fixed, {'native': terminal, 'P1': receipt}


def cell(value, role, contrast, metric):
    if value.get('status') != 'supported':
        return {'status': 'unsupported'}
    arms = {name: dict(value['arms'][key]) for name, key in (('V5', 'V5'), ('R7', role))}
    delta = dict(value['contrasts'][contrast])
    require(abs(delta['delta']-(arms['R7'][metric]-arms['V5'][metric])) < 1e-9)
    return {'status': 'supported', 'arms': arms, 'R7_minus_V5': delta}


def payload(native, fixed):
    require(set(native['screening']) == set(fixed['routes']) == set(ROUTES))
    rows = []
    for route in ROUTES:
        require(set(native['screening'][route]['endpoints']) ==
                set(fixed['routes'][route]['endpoints']) == set(NAMES))
        for key in sorted(NAMES, key=NAMES.get):
            rows.append({'route': route, 'endpoint': key, 'label': NAMES[key],
                'native': cell(native['screening'][route]['endpoints'][key], 'S', 'S_minus_V5', 'auroc'),
                'P1': cell(fixed['routes'][route]['endpoints'][key], 'R7', 'R7_minus_V5', 'auroc')})
    require(set(native['completion']) == set(CONTEXTS))
    completion = []
    for context in CONTEXTS:
        require(set(native['completion'][context]) == set(CBC_FIELDS))
        for field in CBC_FIELDS:
            item = cell(native['completion'][context][field]['groups']['overall'], 'S', 'S_minus_V5', 'mae')
            if item['status'] == 'supported':
                denom = item['arms']['V5']['mae']
                item['relative_mae_change_percent'] = 100*item['R7_minus_V5']['delta']/denom if denom > 0 else None
            completion.append({'context': context, 'field': field, 'unit': CANONICAL_UNITS[field], 'result': item})
    low = {name: cell(value, 'S', 'S_minus_V5', 'mae')
           for name, value in native['historical_low_hb'].items()}
    research = {name: cell(native['completion'][name]['hemoglobin']['groups']['hb_below_12_research_stratum'],
                          'S', 'S_minus_V5', 'mae') for name in CONTEXTS}
    return {'schema': 'bran-r7-scientific-audit-a1', 'screening': rows,
            'completion': completion, 'historical_low_hb': low, 'hb_below_12_research': research,
            'post_hoc': True, 'marginal_intervals_not_multiplicity_adjusted': True,
            'patient_level_output_emitted': False, 'fitted_anything': False,
            'candidate_promoted': False}


def describe(item, metric):
    if item['status'] != 'supported':
        return 'Unsupported | Unsupported | Unsupported'
    c = item['R7_minus_V5']
    return f"{item['arms']['V5'][metric]:.6f} | {item['arms']['R7'][metric]:.6f} | {c['delta']:+.6f} [{c['ci95'][0]:+.6f}, {c['ci95'][1]:+.6f}]"


def markdown(data):
    lines = ['# R7: complete disease and blood-completion audit', '',
        'Post-hoc descriptive analysis. Every endpoint/context is included; no selection or fitting. '
        'Intervals are marginal paired 95% intervals, not multiplicity-adjusted. '
        'Native and P1 are separate recipes; no paired test between the two recipes is inferred.', '']
    for route in ROUTES:
        lines += [f'## Screening: {route}', '',
            '| Recorded condition | Native V5 | Native R7 | Native delta [95% CI] | P1 V5 | P1 R7 | P1 delta [95% CI] |',
            '|---|---:|---:|---|---:|---:|---|']
        for row in data['screening']:
            if row['route'] == route:
                lines.append(f"| {row['label']} | {describe(row['native'], 'auroc')} | {describe(row['P1'], 'auroc')} |")
        lines.append('')
    for context in CONTEXTS:
        lines += [f'## CBC completion: {context}', '',
            '| Measurement (unit) | V5 MAE | R7 MAE | R7 minus V5 [95% CI] |', '|---|---:|---:|---|']
        for row in data['completion']:
            if row['context'] == context:
                lines.append(f"| {row['field']} ({row['unit']}) | {describe(row['result'], 'mae')} |")
        lines.append('')
    for key in ('historical_low_hb', 'hb_below_12_research'):
        lines += [f'## Hemoglobin: {key}', '',
            '| Context | V5 MAE (g/dL) | R7 MAE (g/dL) | R7 minus V5 [95% CI] |', '|---|---:|---:|---|']
        for name, item in data[key].items():
            lines.append(f'| {name} | {describe(item, "mae")} |')
        lines.append('')
    lines += ['Lower MAE is better. Both low-Hb definitions are research analyses, not universal anemia definitions. '
              'Original bias, RMSE and absolute intervals remain in panel_data.json. '
              'This does not establish assay replacement, external paired benefit, new subtypes or prospective prediction.', '']
    return '\n'.join(lines)


def figures(data):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'svg.fonttype': 'none'})
    rows = [r for r in data['screening'] if r['route'] == 'both']
    fig, axes = plt.subplots(1, 2, figsize=(12, 12), sharey=True)
    for axis, key, color in zip(axes, ('native', 'P1'), ('#087f83', '#7d8f98')):
        for i, row in enumerate(rows):
            item = row[key]
            if item['status'] == 'supported':
                c = item['R7_minus_V5']
                axis.hlines(i, *c['ci95'], color=color, lw=1.6)
                axis.scatter(c['delta'], i, color=color, s=22, zorder=3)
        axis.axvline(0, color='#33434d', lw=1)
        axis.set_title('Native jointly trained head' if key == 'native' else 'P1 identical refitted readout', pad=18)
        axis.set_xlabel('R7 − V5 AUROC · marginal paired 95% CI')
        axis.grid(axis='x', color='#e3e8eb', lw=.6)
        axis.set_axisbelow(True)
        axis.set_ylim(len(rows)-.5, -.5)
        for s in axis.spines.values(): s.set_visible(False)
    axes[0].set_yticks(range(len(rows)), [r['label'] for r in rows])
    limits = [axis.get_xlim() for axis in axes]
    for axis in axes: axis.set_xlim(min(v[0] for v in limits), max(v[1] for v in limits))
    fig.suptitle('Where do R7 screening gains appear?', x=.05, ha='left', fontsize=18, weight='bold')
    fig.subplots_adjust(left=.25, right=.98, top=.90, bottom=.10, wspace=.12)
    fig.text(.05,.027, 'All 26 recorded conditions · combined input · alphabetical order\nPost-hoc, reused development data. Separate recipes; no cross-recipe significance test.', fontsize=10)
    result = {'screening_all_26': fig}
    grid = np.full((9,6), np.nan)
    for row in data['completion']:
        if row['result']['status'] == 'supported' and row['result']['relative_mae_change_percent'] is not None:
            grid[CBC_FIELDS.index(row['field']), CONTEXTS.index(row['context'])] = row['result']['relative_mae_change_percent']
    fig, axis = plt.subplots(figsize=(12,7))
    lim = max(1., float(np.nanmax(np.abs(grid)))) if np.isfinite(grid).any() else 1.
    cmap = plt.get_cmap('BrBG').reversed().copy(); cmap.set_bad('#eeeeee')
    im = axis.imshow(grid, cmap=cmap, vmin=-lim, vmax=lim, aspect='auto')
    axis.set_yticks(range(9), [f'{f} ({CANONICAL_UNITS[f]})' for f in CBC_FIELDS])
    axis.set_xticks(range(6), ['Single\nwith retina','Red-cell family\nwith retina','Whole CBC\nwith retina',
                              'Single\nno retina','Red-cell family\nno retina','Whole CBC\nno retina'])
    for i in range(9):
        for j in range(6):
            value = grid[i,j]
            axis.text(j,i,f'{value:+.1f}%' if np.isfinite(value) else 'Unsupported', ha='center', va='center',
                      color='white' if np.isfinite(value) and abs(value) > .65*lim else '#18303a')
    fig.colorbar(im, ax=axis, fraction=.027, pad=.035).set_label('Relative change in MAE (%)')
    fig.suptitle('R7 blood completion: every field, every context', x=.05, ha='left', fontsize=17, weight='bold')
    fig.subplots_adjust(left=.21,right=.93,top=.88,bottom=.18)
    fig.text(.05,.035,'Negative = lower error. All 54 cells shown; original-unit errors and paired intervals are in RESULTS.md.\nDescriptive relative changes, not significance labels. Target values and input flags were hidden before encoding.', fontsize=10)
    result['completion_all_54'] = fig
    return result


def main(audit_only=False):
    native, fixed, receipts = sources()
    data = payload(native, fixed)
    code = (Path(__file__).name, 'BRAN_R7_SCIENTIFIC_AUDIT_A1_DESIGN.md',
            'audit_bran_source_pattern_v6.py', 'bran_clinical_semantics_v1.py', 'build_bran_v5_modality_atlas.py')
    pins = {name:p1.sha(ROOT/name) for name in code}
    if audit_only:
        manifest = p1._read(OUT/'manifest.json')
        require(manifest['source_receipts'] == receipts and manifest['code_sha256'] == pins)
        require(p1._read(OUT/'panel_data.json') == data and (OUT/'RESULTS.md').read_text() == markdown(data))
        require(set(manifest['artifacts']) == {p.name for p in OUT.iterdir() if p.name != 'manifest.json'})
        for name, pin in manifest['artifacts'].items():
            require(Path(name).name == name and p1.sha(OUT/name) == pin)
    else:
        require(not OUT.exists()); OUT.mkdir()
        (OUT/'panel_data.json').write_text(json.dumps(data, indent=2, sort_keys=True)+'\n')
        (OUT/'RESULTS.md').write_text(markdown(data))
        for name, figure in figures(data).items():
            for ext in ('svg','png'): figure.savefig(OUT/f'{name}.{ext}', dpi=180, facecolor='white')
            plt.close(figure)
        (OUT/'manifest.json').write_text(json.dumps({'source_receipts': receipts,'code_sha256':pins,
            'artifacts':{p.name:p1.sha(p) for p in sorted(OUT.iterdir())},
            'patient_level_output_emitted':False,'fitted_anything':False},indent=2,sort_keys=True)+'\n')
    print(json.dumps({'status':'audit_passed' if audit_only else 'aggregate_audit_created',
                      'screening_cells':len(data['screening']),'completion_cells':len(data['completion'])}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--audit-only',action='store_true')
    try: main(parser.parse_args().audit_only)
    except Exception:
        print('{"status":"r7_scientific_audit_a1_failed"}')
        raise SystemExit(1)
