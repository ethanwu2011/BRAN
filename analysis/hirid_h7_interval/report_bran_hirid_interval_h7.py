"""Aggregate-only report of the H7 external interval evaluation."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_bran_hirid_interval_h7 as run
from run_bran_multisource_retinal_features_v2 import quiet,sha,write_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'BRAN_HIRID_R7_Q4_H7_REPORT_2026-09-28'
LABELS={'native':'R7 native + calibrated radius','q4':'R7 + Q4 quantile attachment'}
CONTEXTS={'overall':'All supported admissions','low_hb':'Observed Hb <12 g/dL'}
COLORS={'native':'#6E858E','q4':'#117E78'}


def metric(m):
    if m=={'status':'suppressed'}:return 'Suppressed'
    return f"{m['estimate']:.3f} [{m['ci95'][0]:.3f}, {m['ci95'][1]:.3f}]"


def markdown(a,pins):
    run.validate_aggregate(a);r=a['report']
    out=['# HiRID R7/Q4 prediction-interval transport: H7','',
        'One frozen R7 fold-0 state; whole CBC and retina unavailable; explicit unknown age. '
        'The Q4 attachment and both interval calibrators use AI-READI only. No HiRID fitting '
        'or recalibration. This tests direct transport in a previously evaluated external '
        'source, not a fresh untouched test.','',
        'Nominal interval coverage is 90%; nominal coverage is not guaranteed after population '
        'shift. The Hb <12 g/dL research stratum is not a universal anemia definition. '
        'Admission grouping does not establish person-level independence.','',
        '| Population | Method | MAE, g/dL | Bias, g/dL | RMSE, g/dL | Interval width, g/dL | Interval coverage | Interval score |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for context,label in CONTEXTS.items():
        cell=r[context]
        for arm in LABELS:
            values=([metric(cell['metrics'][arm][key]) for key in ('mae','bias','rmse','width','coverage','interval_score')]
                if cell['status']=='released' else ['Unsupported']*6)
            out.append('| '+label+' | '+LABELS[arm]+' | '+' | '.join(values)+' |')
    out+=['','## Paired interval-score contrasts','',
        'Lower Q4-minus-native values favor Q4. Overall is the frozen primary; '
        'the low-Hb contrast is secondary. Neither promotes the encoder or proves clinical adequacy.','',
        '| Population | Q4 minus native interval score [95% CI] |','|---|---:|']
    for context,label in CONTEXTS.items():
        cell=r[context]
        value=metric(cell['metrics']['paired_interval_score_delta']) if cell['status']=='released' else 'Unsupported'
        out.append('| '+label+' | '+value+' |')
    out+=['','## Population availability versus interval coverage','',
        'Prediction availability counts and coverage are separate from the interval coverage '
        'above. Counts are rounded-down lower bounds, not exact counts.','']
    counts=r['denominator_counts'];coverage=r['prediction_coverage']
    if counts['status']=='released':
        out.append(f"Full admission denominator: at least {counts['full_cohort_count_lower_bound']:,}.")
        out.extend(f'- {key}: at least {value:,}.' for key,value in counts['categories'].items())
        out.append(f"Prediction availability among all admissions: {coverage['overall']:.1%}.")
        if coverage['target_eligible'] is not None:
            out.append(f"Among target-eligible admissions: {coverage['target_eligible']:.1%}.")
    else:out.append('Denominator breakdown and availability suppressed under the complementary-suppression rule.')
    out+=['','## Methods and claim boundaries','',
        'Earliest qualifying routine Hb in admission hours 0–24; only seven qualified '
        'non-CBC channels from the preceding six hours, recorded by the target anchor. '
        'No permitted physiology means abstention. Source chronology, conflicts and missing '
        'targets retain the H3/H5 contracts. H5 native aggregate replay is exact.','',
        'AI-READI fold-0 calibration role 0 supplies the finite-sample absolute-residual radius '
        'and nonnegative CQR correction. The role-1 scoring people never calibrate. '
        'Independent checkpoint and complete source/calibration/inference/bootstrap replays passed. '
        'Fixed-fit 95% intervals use 1,000 common full-denominator admission bootstrap draws '
        '(seed 92331; at least 900 valid). No patient arrays are released.','',
        'No blood-draw replacement, assay equivalence, low-Hb safety, new external paired-fusion '
        'evidence or HiRID-based model selection is established. Retain poor transport if observed.','',
        '## Bindings','']
    out.extend(f'- {key}: `{value}`.' for key,value in sorted(pins.items()))
    return '\n'.join(out)+'\n'


def figure(a):
    run.validate_aggregate(a);r=a['report']
    plt.rcParams.update({'font.size':11,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(15,5.4))
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(axis='x',color='#E2E8EB',linewidth=.6);ax.set_axisbelow(True)
    names=['All supported','Hb <12 g/dL']
    for i,context in enumerate(CONTEXTS):
        cell=r[context]
        if cell['status']!='released':
            for ax in axes:ax.text(.05,i,'Unsupported',transform=ax.get_yaxis_transform(),color='#777777')
            continue
        for arm,offset in (('native',-.11),('q4',.11)):
            for ax,key in zip(axes[:2],('mae','coverage')):
                m=cell['metrics'][arm][key]
                if m=={'status':'suppressed'}:
                    ax.text(.03,i+offset,'Suppressed',transform=ax.get_yaxis_transform(),fontsize=8);continue
                lo,hi=m['ci95'];y=i+offset
                ax.plot([lo,hi],[y,y],color=COLORS[arm],linewidth=2)
                ax.scatter([m['estimate']],[y],s=32,color=COLORS[arm],label=LABELS[arm] if i==0 and key=='mae' else None)
        m=cell['metrics']['paired_interval_score_delta'];lo,hi=m['ci95']
        axes[2].plot([lo,hi],[i,i],color=COLORS['q4'],linewidth=2)
        axes[2].scatter([m['estimate']],[i],s=35,color=COLORS['q4'])
    for ax in axes:ax.set_yticks([0,1],names);ax.set_ylim(1.5,-.5)
    axes[0].set_title('A  Point error',loc='left',fontweight='bold');axes[0].set_xlabel('Hemoglobin MAE (g/dL)');axes[0].set_xlim(left=0)
    axes[1].set_title('B  Interval coverage',loc='left',fontweight='bold');axes[1].set_xlabel('Proportion covered');axes[1].set_xlim(0,1)
    axes[1].axvline(.9,color='#777777',linestyle='--',linewidth=1)
    axes[1].text(.9,1.41,'90% nominal',fontsize=8,ha='right',color='#666666')
    axes[2].set_title('C  Paired interval-score change',loc='left',fontweight='bold');axes[2].set_xlabel('Q4 − native (lower favors Q4)');axes[2].axvline(0,color='#9AA5AB',linewidth=1)
    axes[0].legend(loc='upper left',bbox_to_anchor=(-.05,-.28),frameon=False,fontsize=10)
    fig.suptitle('Do calibrated blood-estimation intervals transport to HiRID?',x=.045,y=.98,ha='left',fontweight='bold',fontsize=18,color='#20333B')
    fig.text(.045,.89,'R7 frozen; all CBC and retina hidden; age unknown. Q4 and interval calibration use AI-READI only.',fontsize=11,color='#52616A')
    fig.text(.045,.045,'95% fixed-fit admission bootstrap intervals. Reused external evaluation; not proven person-disjoint. No clinical-use or assay-equivalence claim.',fontsize=9.5,color='#52616A')
    fig.subplots_adjust(left=.095,right=.985,top=.72,bottom=.35,wspace=.55)
    return fig


def build():
    p,a,pins=run.authenticate();require=run.require
    require(not OUT.exists() and not OUT.is_symlink());OUT.mkdir(mode=0o700)
    write_json(OUT/'aggregate.json',a);write_json(OUT/'editable-data.json',{'aggregate':a,'source':pins})
    (OUT/'report.md').write_text(markdown(a,pins))
    fig=figure(a)
    for ext in ('svg','pdf','png'):fig.savefig(OUT/f'h7_interval_transport.{ext}',dpi=180,facecolor='white')
    plt.close(fig)
    write_json(OUT/'manifest.json',{'schema':'bran-hirid-h7-report-manifest-v1','source':pins,
        'renderer_sha256':sha(Path(__file__)),'files':{p.name:sha(p) for p in sorted(OUT.iterdir())},
        'patient_level_output_emitted':False,'preferred_PPT_modified':False})
    return {'status':'H7_report_built','manifest_sha256':sha(OUT/'manifest.json')}


if __name__=='__main__':
    try:
        with quiet():result=build()
        print(json.dumps(result,sort_keys=True))
    except BaseException:
        print(json.dumps({'status':'closed_H7_report_failure','patient_level_output_emitted':False}))
        raise SystemExit(1) from None
