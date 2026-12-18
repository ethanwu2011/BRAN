"""R7-Q4 report from the hash-checked aggregate, with complete tables and a vector figure."""
from pathlib import Path
import copy
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import run_bran_r7_quantile_q4 as run
import report_bran_v5_quantile as tables
from run_bran_multisource_retinal_features_v2 import quiet,sha,write_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'BRAN_R7_QUANTILE_Q4_REPORT_2026-09-28'


def payload(aggregate,pins):
    run.kernel.validate_result(aggregate)
    data=tables._projection(aggregate['result'],pins)
    data.update(schema='bran-r7-quantile-q4-editable-data-v1',encoder_version='R7',
                numerical_layout_reused_not_V5_encoder=True)
    return data


def markdown(data):
    text=tables._markdown(data)
    text=text.replace('# V5 Q1 supervised conditional-quantile attachment',
                      '# R7 Q4 supervised conditional-quantile attachment',1)
    text=text.replace('frozen V5 M state','frozen R7 state').replace('Q1','Q4')
    text+='\nFull independent replay SHA-256: `'+data['provenance']['replay_sha256']+'`.\n'
    text+='\nNative R7 screening and historical V5 Q1 are unchanged. Q4 is a separately supervised attachment, not a new encoder.\n'
    return text


def figure(data):
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(15,6.5))
    colors={'native':'#84949B','quantile':'#147F79'}
    for ax in axes:
        for side in ('top','right'):ax.spines[side].set_visible(False)
        for side in ('left','bottom'):ax.spines[side].set_color('#ADB8BC')
        ax.set_axisbelow(True);ax.grid(axis='x',color='#E3E8EA')
    ax=axes[0];p=data['primary']
    if p['status']=='supported':
        v=p['estimate'];lo,hi=p['ci95']
        ax.errorbar(v,0,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt='o',capsize=5,color=colors['quantile'])
        ax.text(.5,.18,f'{v:+.3f}\n95% CI [{lo:+.3f}, {hi:+.3f}]',transform=ax.transAxes,ha='center')
        ax.set_xlim(min(-.005,lo*1.35),max(.005,hi*1.35))
    else:ax.text(.5,.5,'Unsupported',transform=ax.transAxes,ha='center')
    ax.axvline(0,color='#596970',ls='--',lw=1);ax.set_ylim(-.55,.55);ax.set_yticks([])
    ax.set_title('A  Whole-panel interval score',loc='left',fontweight='bold',pad=17)
    ax.set_xlabel('Q4 minus native, IQR-standardized\nEqual mean of18 field/context cells',labelpad=15)
    panels=[
        [('single_target_hidden','overall','Single target, retina'),
         ('single_target_no_retina','overall','Single target, no retina'),
         ('whole_cbc_hidden','overall','Whole CBC, retina'),
         ('whole_cbc_no_retina','overall','Whole CBC, no retina')],
        [('whole_cbc_hidden','overall','Retina, overall'),
         ('whole_cbc_no_retina','overall','No retina, overall'),
         ('whole_cbc_hidden','low_hb_research_stratum','Retina, low Hb'),
         ('whole_cbc_no_retina','low_hb_research_stratum','No retina, low Hb')]]
    for ax,contexts,metric in zip(axes[1:],panels,('mae','coverage')):
        scale=100 if metric=='coverage' else 1
        for i,(pattern,group,_) in enumerate(contexts):
            cell=data['fields'][pattern]['hemoglobin'][group]
            if cell['status']!='supported':continue
            for j,method in enumerate(('native','quantile')):
                m=cell['arms'][method][metric]
                if m['status']!='supported':continue
                v=m['estimate']*scale;lo,hi=np.array(m['ci95'])*scale
                y=3-i+(-.12 if j==0 else .12)
                ax.plot([lo,hi],[y,y],color=colors[method],lw=1.7)
                ax.plot(v,y,'s' if j==0 else 'o',color=colors[method],ms=5,
                    label=('Native R7' if j==0 else 'Q4 attachment') if i==0 else None)
        ax.set_yticks([3,2,1,0],[x[2] for x in contexts]);ax.set_ylim(-.6,3.6)
    axes[1].set_title('B  Hemoglobin point error',loc='left',fontweight='bold',pad=17)
    axes[1].set_xlabel('MAE (g/dL),95% CI\nSame scoring participants',labelpad=15)
    axes[1].legend(loc='lower center',bbox_to_anchor=(.5,-.48),frameon=False,ncol=2,fontsize=9)
    axes[2].set_title('C  Whole-panel Hb coverage',loc='left',fontweight='bold',pad=17)
    axes[2].set_xlim(0,100);axes[2].axvline(90,color='#596970',ls='--',lw=1)
    axes[2].set_xlabel('Coverage (%),95% CI\nDashed line: nominal90%',labelpad=15)
    fig.suptitle('Learned blood ranges from the frozen R7 patient state',x=.035,y=.975,
                 ha='left',fontsize=18,fontweight='bold',color='#20333B')
    fig.text(.035,.902,'Q4: supervised conditional quantiles. Native: unchanged point head with a separately calibrated constant-radius interval.',
             fontsize=11,color='#52616A')
    fig.text(.035,.062,'Separate calibration/scoring halves within each outer fold; reused AI-READI development data; fixed-fit participant bootstrap.',fontsize=10,color='#52616A')
    fig.text(.035,.029,'Low Hb: observed Hb <12 g/dL (research stratum). Improved average interval quality does not resolve low-Hb undercoverage.',fontsize=10,color='#52616A')
    fig.subplots_adjust(left=.055,right=.975,top=.76,bottom=.34,wspace=.92)
    return fig


def build():
    p,a,_,t=run.authenticate('evaluate',True)
    _,_,_,ft=run.authenticate('fit');run.require(p['dependency']==ft)
    pins={k:t[k] for k in ('protocol_sha256','aggregate_sha256')}
    pins.update(replay_sha256=sha(run.replay_path()),
                recorded_source_binding_sha256=tables._canonical_hash(p['binding']),
                recorded_fit_dependency_sha256=tables._canonical_hash(p['dependency']))
    data=payload(a,pins)
    run.require(not OUT.exists() and not OUT.is_symlink());OUT.mkdir(mode=0o700)
    write_json(OUT/'editable-data.json',data);write_json(OUT/'aggregate.json',a)
    (OUT/'report.md').write_text(markdown(data))
    fig=figure(data)
    for suffix in ('svg','pdf','png'):fig.savefig(OUT/f'quantile_completion.{suffix}',dpi=180,facecolor='white')
    plt.close(fig)
    manifest={'schema':'bran-r7-q4-report-manifest-v1','source':pins,
        'files':{f.name:sha(f) for f in sorted(OUT.iterdir())},'renderer_sha256':sha(Path(__file__)),
        'table_layout_sha256':sha(Path(tables.__file__)),'patient_level_output_emitted':False,
        'preferred_PPT_modified':False}
    write_json(OUT/'manifest.json',manifest)
    return {'status':'Q4_report_built','manifest_sha256':sha(OUT/'manifest.json')}


if __name__=='__main__':
    try:
        with quiet():result=build()
        print(json.dumps(result,sort_keys=True))
    except BaseException:
        print(json.dumps({'status':'closed_Q4_report_failure','patient_level_output_emitted':False}))
        raise SystemExit(1) from None
