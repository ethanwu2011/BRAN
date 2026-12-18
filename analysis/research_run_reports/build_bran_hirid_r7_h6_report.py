"""Aggregate-only H6 report. No source reader, model inference or fitting."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import bran_hirid_adaptation_h4 as metrics

ROOT=Path(__file__).resolve().parent
ATTEMPT=ROOT/'BRAN_HIRID_R7_H6_ATTEMPT2'
RECEIPT=ROOT/'BRAN_HIRID_R7_H6_REPLAY.json'
OUT=ROOT/'BRAN_HIRID_R7_H6_REPORT_2026-09-25'
ERROR='bran_hirid_r7_h6_report_failed'
CODE=('build_bran_hirid_r7_h6_report.py','test_build_bran_hirid_r7_h6_report.py','bran_hirid_adaptation_h4.py')
ORDER=('state_ridge','raw_ridge','native_offset','fit_median','native')
LABELS={'state_ridge':'R7 state + Ridge','raw_ridge':'Raw inputs + Ridge',
        'native_offset':'R7 native + fit offset','fit_median':'Fit-set median','native':'R7 native'}
CONTRAST_LABELS=('State − raw Ridge','State − native offset','State − native')
FILES=('aggregate_table.json','RESULTS.md','h6_hb_adaptation.svg','h6_hb_adaptation.png','h6_hb_adaptation.pdf')


def require(ok):
    if not ok:raise ValueError(ERROR) from None


def sha(path):
    require(path.is_file() and not path.is_symlink())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):return (json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<5_000_000)
    def unique(items):
        out={}
        for k,v in items:require(k not in out);out[k]=v
        return out
    return json.loads(path.read_text(),object_pairs_hook=unique,parse_constant=lambda _:require(False))


def code_closure(value):
    """Check named code hashes recursively. Data and checkpoints are never opened."""
    found={}
    if type(value) is dict:
        for key,item in value.items():
            if key=='code_sha256':
                require(type(item) is dict and bool(item))
                for name,pin in item.items():
                    require(type(name) is str and Path(name).name==name and name not in ('.','..'))
                    require(sha(ROOT/name)==pin)
                    if name in found:require(found[name]==pin)
                    found[name]=pin
            else:
                for name,pin in code_closure(item).items():
                    if name in found:require(found[name]==pin)
                    found[name]=pin
    return found


def authenticate(protocol_pin,aggregate_pin):
    require(ATTEMPT.is_dir() and not ATTEMPT.is_symlink())
    terminal=[n for n in ('completed.json','unsupported.json') if (ATTEMPT/n).exists()]
    require(len(terminal)==1 and {p.name for p in ATTEMPT.iterdir()}==
            {'protocol.json','aggregate.json','progress.json',terminal[0]})
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_nlink==1 for p in ATTEMPT.iterdir()))
    require(sha(ATTEMPT/'protocol.json')==protocol_pin and sha(ATTEMPT/'aggregate.json')==aggregate_pin)
    protocol=read(ATTEMPT/'protocol.json');a=read(ATTEMPT/'aggregate.json');done=read(ATTEMPT/terminal[0])
    require(set(protocol)=={'schema','binding','source','frozen_before_source_selection_and_fitting','patient_level_output_emitted'}
            and protocol['schema']=='bran-hirid-r7-h6-protocol-v1'
            and protocol['frozen_before_source_selection_and_fitting'] is True
            and protocol['patient_level_output_emitted'] is False)
    code=code_closure(protocol['binding']);require(bool(code))
    require(set(a)=={'schema','protocol_sha256','report','historical_h4_raw_replay_equal','r7_state_replay_equal',
            'aggregate_replay_equal','encoder_updated','external_model_selection','patient_level_output_emitted'}
            and a['schema']=='bran-hirid-r7-h6-aggregate-v1' and a['protocol_sha256']==protocol_pin)
    for key in ('historical_h4_raw_replay_equal','r7_state_replay_equal','aggregate_replay_equal'):require(a[key] is True)
    for key in ('encoder_updated','external_model_selection','patient_level_output_emitted'):require(a[key] is False)
    metrics.validate_result(a['report']);status=a['report']['status']
    require(terminal[0]==status+'.json' and done=={'status':status,'protocol_sha256':protocol_pin,
        'aggregate_sha256':aggregate_pin,'patient_level_output_emitted':False})
    require(read(ATTEMPT/'progress.json')=={'phase':status,'patient_level_output_emitted':False})
    receipt={'status':'aggregate_terminal_authenticated','protocol_sha256':protocol_pin,'aggregate_sha256':aggregate_pin,
        'independent_source_fit_calibration_evaluation_replay':True,'patient_level_output_emitted':False}
    require(read(RECEIPT)==receipt)
    table={'schema':'bran-hirid-r7-h6-report-v1','model':'R7_fold0','report':a['report'],
        'audit':receipt,'patient_level_output_emitted':False}
    return table,{'protocol_sha256':protocol_pin,'aggregate_sha256':aggregate_pin,
                  'receipt_sha256':sha(RECEIPT),'producer_code_sha256':code}


def validate(table):
    require(type(table) is dict and set(table)=={'schema','model','report','audit','patient_level_output_emitted'}
        and table['schema']=='bran-hirid-r7-h6-report-v1' and table['model']=='R7_fold0'
        and table['patient_level_output_emitted'] is False)
    metrics.validate_result(table['report'])
    audit=table['audit']
    require(type(audit) is dict and set(audit)=={'status','protocol_sha256','aggregate_sha256',
        'independent_source_fit_calibration_evaluation_replay','patient_level_output_emitted'}
        and audit['status']=='aggregate_terminal_authenticated'
        and audit['independent_source_fit_calibration_evaluation_replay'] is True
        and audit['patient_level_output_emitted'] is False)
    for key in ('protocol_sha256','aggregate_sha256'):
        require(type(audit[key]) is str and len(audit[key])==64 and set(audit[key])<=set('0123456789abcdef'))


def entry(v):return f"{v['estimate']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"


def markdown(table):
    validate(table);r=table['report']
    lines=['# R7 HiRID H6: fixed-recipe external Hb adaptation','',
        'Model-version replication of the unchanged H4 recipe, conceived after H5. The source and admission split were already evaluated. '
        'This is not untouched validation or encoder training. H3/H4 remain V5; H5 native transport uses a different scoring denominator.',
        '', '![R7 Hb adaptation](h6_hb_adaptation.png)','']
    if r['status']=='unsupported':
        lines+=['The frozen fit/calibration/evaluation support gate was not met. No efficacy result is released.','']
    else:
        for key,title in (('overall','All supported evaluation predictions'),('low_hb','Observed Hb <12 g/dL; secondary research stratum')):
            g=r[key];lines+=['## '+title,'']
            if g['status']=='suppressed':lines+=['Withheld under support/valid-bootstrap rules.',''];continue
            lines+=['| Method | MAE, g/dL | Bias, g/dL | RMSE, g/dL | Nominal 90% interval coverage | Width, g/dL |',
                    '|---|---:|---:|---:|---:|---:|']
            for method in ORDER:lines+=['|'+LABELS[method]+'|'+'|'.join(entry(g['methods'][method][m]) for m in metrics.METRICS)+'|']
            lines+=['','| Paired MAE contrast | Estimate [95% CI], g/dL |','|---|---:|']
            for name,label in zip(metrics.CONTRASTS,CONTRAST_LABELS):lines+=['|'+label+'|'+entry(g['paired_contrasts'][name])+'|']
            lines+=['']
        if r['overall']['status']=='released':
            lo,hi=r['overall']['paired_contrasts'][metrics.CONTRASTS[0]]['ci95']
            verdict='favors the state readout' if hi<0 else 'favors the raw-input readout' if lo>0 else 'does not establish superiority of either readout'
            lines+=['The primary paired interval '+verdict+'. No encoder is selected from this external result.','']
        if r['partition_status_counts']['status']=='suppressed':
            lines+=['All role/status counts and coverage are jointly withheld. Suppression does not mean zero coverage.','']
        else:
            lines+=['Released coarsened counts and availability coverage are retained in the closed aggregate table.','']
    lines+=['## Design and limitations','',
        '- Exactly the H4 source, first routine Hb target and seven preceding non-CBC input fields. CBC and retina absent; age unknown. No hidden Hb value or flag enters the state.',
        '- Same outcome-blind admission roles: 60% fitting, 20% calibration, 20% evaluation. Repeated-person linkage is unavailable; not proven person-disjoint.',
        '- Raw and 192-state Ridge use alpha100, SVD, intercepts and fitting-only preprocessing. Native offset is a fitting-residual median; no slope, clipping or low-Hb-specific tuning.',
        '- Separate nominal 90% symmetric split-conformal radii use calibration residuals only. Widths are reported, not treated as proof of clinical precision or exchangeability.',
        '- Brackets are marginal fixed-fit 95% admission-bootstrap intervals: 1,000 shared draws, seed92344, at least900 valid. They omit fitting/calibration/model-selection uncertainty. Overall state-minus-raw MAE is primary; other comparisons are descriptive.',
        '- Hb <12 is a research stratum, not a universal clinical anemia definition. No assay-replacement, clinical-safety, novel-subtype or external paired-fusion claim.',
        '- Raw Ridge and fit-median outputs, support and privacy flags exactly replay H4. R7-dependent outputs are new results, not V5 values relabeled. No R7-minus-V5 paired significance test is inferred from separate intervals.',
        '- Independent replay repeated source selection, R7 extraction, fixed fitting, calibration and aggregate evaluation. Unsupported results remain unsupported.','']
    return ('\n'.join(lines)).encode()


def plot(table,fmt):
    validate(table);r=table['report']
    with plt.rc_context({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','svg.hashsalt':'bran-h6-r7'}):
        fig,axes=plt.subplots(2,2,figsize=(12,8.7));fig.subplots_adjust(left=.21,right=.98,top=.84,bottom=.16,wspace=.74,hspace=.50)
        for j,scope in enumerate(('overall','low_hb')):
            g=r.get(scope)
            for i,metric in enumerate(('mae','interval_coverage')):
                ax=axes[i,j];ax.set_title(('All supported test predictions' if j==0 else 'Observed Hb <12 g/dL')+('' if i==0 else ' — interval coverage'),fontsize=10)
                if g is None or g['status']!='released':ax.axis('off');ax.text(.5,.5,'Insufficient releasable support',ha='center',transform=ax.transAxes);continue
                xmax=1.0
                for k,method in enumerate(ORDER):
                    v=g['methods'][method][metric];lo,hi=v['ci95'];point=v['estimate']
                    color='#087f8c' if method=='state_ridge' else '#b77736' if method=='raw_ridge' else '#82949f'
                    ax.barh(k,point,height=.57,facecolor='white',edgecolor=color,linewidth=1.6)
                    ax.hlines(k,lo,hi,color='#243943',linewidth=1.3);ax.vlines((lo,hi),k-.08,k+.08,color='#243943',linewidth=1.1)
                    ax.annotate(f'{point:.3f}',(max(point,hi),k),xytext=(4,0),textcoords='offset points',va='center',fontsize=8)
                    xmax=max(xmax,point,hi)
                ax.set_yticks(range(5),[LABELS[m] for m in ORDER],fontsize=8);ax.invert_yaxis()
                ax.grid(axis='x',color='#e4e9eb');ax.set_axisbelow(True)
                for edge in ('top','right'):ax.spines[edge].set_visible(False)
                ax.set_xlim(0,xmax*1.23 if metric=='mae' else 1.12)
                ax.set_xlabel('Hb MAE (g/dL), lower is better' if i==0 else 'Coverage fraction (dashed target = 0.90)',fontsize=9)
                if i:ax.axvline(.9,ls='--',lw=1,color='#52626a');ax.set_xticks([0,.3,.6,.9])
        fig.text(.055,.965,'R7 fixed-state hemoglobin adaptation',fontsize=18,weight='bold',color='#243943')
        fig.text(.055,.922,'HiRID | Same fixed H4 split and recipe | R7 fold 0; no encoder updates',fontsize=11)
        fig.text(.055,.074,'Marginal 95% admission-bootstrap intervals; readout fitting and interval calibration use separate roles.',fontsize=9,color='#52626a')
        fig.text(.055,.043,'Reused external admissions. All CBC and retina absent; age unknown. Not assay replacement or person-disjoint validation.',fontsize=8.5,color='#52626a')
        meta={'Date':None} if fmt=='svg' else {'Software':'bran-h6-r7'} if fmt=='png' else {'CreationDate':None,'ModDate':None}
        stream=io.BytesIO();fig.savefig(stream,format=fmt,dpi=180,facecolor='white',metadata=meta);plt.close(fig)
        return stream.getvalue()


def contents(table):return {'aggregate_table.json':canonical(table),'RESULTS.md':markdown(table),**{f'h6_hb_adaptation.{fmt}':plot(table,fmt) for fmt in ('svg','png','pdf')}}


def build(protocol_pin,aggregate_pin,out=OUT):
    require(not out.exists() and not out.is_symlink());table,source=authenticate(protocol_pin,aggregate_pin)
    code={n:sha(ROOT/n) for n in CODE};payload=contents(table)
    require(authenticate(protocol_pin,aggregate_pin)==(table,source));out.mkdir(mode=0o700)
    for n,blob in payload.items():(out/n).write_bytes(blob)
    m={'schema':'bran-hirid-r7-h6-report-manifest-v1','source':source,'code_sha256':code,
        'files_sha256':{n:sha(out/n) for n in FILES},'patient_level_output_emitted':False,
        'new_inference_in_report':False,'untouched_external_validation':False}
    (out/'manifest.json').write_bytes(canonical(m));return verify(out)


def verify(out=OUT):
    require(out.is_dir() and not out.is_symlink() and {p.name for p in out.iterdir()}==set(FILES)|{'manifest.json'})
    m=read(out/'manifest.json');table,source=authenticate(m['source']['protocol_sha256'],m['source']['aggregate_sha256'])
    expected={'schema':'bran-hirid-r7-h6-report-manifest-v1','source':source,'code_sha256':{n:sha(ROOT/n) for n in CODE},
        'files_sha256':{n:sha(out/n) for n in FILES},'patient_level_output_emitted':False,
        'new_inference_in_report':False,'untouched_external_validation':False}
    require(m==expected)
    for n,blob in contents(table).items():require((out/n).read_bytes()==blob)
    return {'status':'aggregate_report_authenticated','manifest_sha256':sha(out/'manifest.json'),'patient_level_output_emitted':False}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol-sha256');p.add_argument('--aggregate-sha256');p.add_argument('--verify',action='store_true');a=p.parse_args()
    try:print(json.dumps(verify() if a.verify else build(a.protocol_sha256,a.aggregate_sha256),sort_keys=True))
    except BaseException:print(json.dumps({'status':'closed_failure','patient_level_output_emitted':False}));raise SystemExit(1)
