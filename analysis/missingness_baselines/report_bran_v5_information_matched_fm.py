"""Aggregate-only V5 benchmark audit, full tables and Python figures."""
import argparse
import json
from pathlib import Path

import bran_information_matched_fm_v2 as bench
import run_bran_v5_information_matched_fm as run
import build_bran_information_matched_fm_figure_v2 as plot
from run_bran_multisource_retinal_features_v2 import write_json, sha


def authenticate(attempt):
    out=run.paths(attempt)
    run.require((out/'completed.json').is_file() and not (out/'failure.json').exists())
    read=lambda n:json.loads((out/n).read_text())
    p,a,t,m=(read(n) for n in ('protocol.json','aggregate.json','completed.json','manifest.json'))
    run.validate_protocol(p,t['protocol_sha256'],out)
    run.validate_aggregate(a,p['source_binding']['endpoint_names'])
    run.require(t['status']=='authenticated' and t['patient_level_output_emitted'] is False
        and t['candidate_promoted'] is False
        and t['aggregate_sha256']==m['aggregate_sha256']==sha(out/'aggregate.json')
        and t['protocol_sha256']==m['protocol_sha256']==a['protocol_sha256']
        and a['source_binding_sha256']==run._digest(p['source_binding']))
    b=p['source_binding']
    pins={key:b['source_files_sha256'][key] for key in [f'v5_m_fold{i}' for i in range(5)]}
    run.require(run._digest(pins)==b['bran_checkpoints_sha256'])
    return out,p,a,{'protocol_sha256':t['protocol_sha256'],'aggregate_sha256':t['aggregate_sha256']}


def table_text(result, pins):
    bench.validate_result(result,list(result['endpoints']))
    metric=lambda m,k: f"{m[k]:+.4f} [{m['ci95'][0]:+.4f}, {m['ci95'][1]:+.4f}]" if k=='delta' else f"{m[k]:.4f} [{m['ci95'][0]:.4f}, {m['ci95'][1]:.4f}]"
    lines=['# V5 information-matched fixed-readout benchmark','',
        'All 14 arms use the same prespecified StandardScaler + L2 logistic readout '
        '(C=1, maximum 5,000 iterations), five participant folds and 26 recorded-condition '
        'endpoints. No head search, new encoder fit or retinal extraction. BRAN states '
        'come from the authenticated V5-M checkpoint for each outer fold.', '',
        '**This is not the native-head 0.700 AUROC evaluation.** Reused development '
        'splits and fixed-fit intervals do not establish external generalization. '
        'Upstream training and supervision differ among representations.', '',
        '## Macro AUROC','',
        '| Model/readout input | AUROC (absolute 95% CI) | BRAN combined minus arm (paired 95% CI) |',
        '|---|---|---|']
    order=sorted(bench.ARMS,key=lambda a:-result['macro']['arms'][a]['auroc'])
    for arm in order:
        d='Reference' if arm==bench.BRAN_ARMS[0] else metric(result['macro']['paired_differences'][arm],'delta')
        lines.append(f"| {plot._display_name(arm)} | {metric(result['macro']['arms'][arm],'auroc')} | {d} |")
    lines += ['', 'The main comparisons include matched clinical context for the named '
        'FMs. Retinal-only and raw controls remain visible. Labrador is a clinical/blood '
        'representation. RETFound-Green is not the original RETFound checkpoint.', '',
        '## Prespecified five-comparison family','',
        'One-sided Bonferroni simultaneous lower bounds for BRAN-combined advantage. '
        'A positive lower bound supports a difference in this fixed evaluation only.', '',
        '| Comparator | Adjusted lower bound | Positive lower bound? |','|---|---:|---|']
    for arm in bench.PRIMARY_COMPARATORS:
        lo=result['primary_family']['one_sided_bonferroni_lower'][arm]
        lines.append(f'| {plot._display_name(arm)} | {lo:+.4f} | {lo>0} |')
    lines += ['', '## Complete recorded-condition table','',
        'The contrasts below are exploratory marginal intervals, not multiplicity-adjusted '
        'organ attribution or causal effects. Clinical includes eligible nonblood physiology '
        'and age. A larger point estimate alone is not evidence of reliable complementarity.', '',
        '| Recorded-condition endpoint | Combined AUROC | Clinical AUROC | Retinal AUROC | Blood + age AUROC | Combined minus clinical (95% CI) | Combined minus retinal (95% CI) |',
        '|---|---|---|---|---|---|---|']
    for name,row in result['endpoints'].items():
        arms=row['arms']; contrasts=row['paired_differences']
        values=[metric(arms[arm],'auroc') for arm in (*bench.BRAN_ARMS,'blood_age')]
        lines.append('| '+name+' | '+' | '.join(values)+' | '+metric(contrasts['bran_clinical_state'],'delta')+' | '+metric(contrasts['bran_retinal_state'],'delta')+' |')
    lines += ['', '## Limits and provenance','',
        '- Recorded-condition detection, not prospectively validated incidence prediction.',
        '- Paired participant resampling within folds: 1,000 draws, minimum 900 valid shared draws.',
        '- State coordinates stay within one outer-fold frame for fitting and scoring; no pooled OOF-coordinate probe.',
        '- No automatic superiority, promotion or external-validation flag is set.',
        '- The historical Labrador replay failure and prior V1 benchmark remain unchanged.',
        f"- Protocol SHA-256: `{pins['protocol_sha256']}`.",
        f"- Aggregate SHA-256: `{pins['aggregate_sha256']}`.", '']
    return '\n'.join(lines)


def figures(result,out):
    bench.validate_result(result,list(result['endpoints']))
    payload=plot._payload_from_results(result,tuple(result['endpoints']))
    for name,fn,title in (
        ('macro_auroc',plot._absolute_figure,'V5 fixed-readout benchmark: macro AUROC'),
        ('paired_difference',plot._paired_figure,'V5 combined minus comparator: paired AUROC differences')):
        fig=fn(payload)
        fig.suptitle(title,x=.5,y=.95,ha='center',fontsize=16,fontweight='bold',color=plot.INK)
        plot._save_figure_variants(fig,out,name,title)
        plot.plt.close(fig)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--attempt',type=int,required=True)
    args=parser.parse_args(); source,p,a,pins=authenticate(args.attempt)
    out=source/'report';run.require(not out.exists());out.mkdir()
    result=a['results']
    (out/'report.md').write_text(table_text(result,pins))
    figures(result,out)
    audit={'schema':'bran-v5-fm-report-audit-v1','status':'terminal_protocol_and_schema_authenticated',
        **pins,'outer_fold_sha256':p['source_binding']['outer_fold_sha256'],
        'inner_fold_sha256':p['source_binding']['inner_fold_sha256'],
        'source_bytes_reauthenticated_by_runner':True,'independent_full_recomputation':False,
        'patient_level_output_emitted':False,'candidate_promoted':False}
    write_json(out/'audit.json',audit)
    write_json(out/'manifest.json',{'source':pins,'generator_sha256':sha(Path(__file__)),
        'figure_helper_sha256':sha(Path(plot.__file__)),
        'outputs_sha256':{f.name:sha(f) for f in sorted(out.iterdir()) if f.is_file()},
        'patient_level_output_emitted':False})
    print(json.dumps({'status':'aggregate_report_and_figures_created','path':str(out)}))


if __name__=='__main__': main()
