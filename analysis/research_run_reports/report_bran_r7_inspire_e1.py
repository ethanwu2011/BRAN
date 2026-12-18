"""R7 INSPIRE report built from aggregate results only. No source rows are loaded."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import bran_inspire_adaptation_v1 as kernel

ROOT=Path(__file__).resolve().parent
DEFAULT_OUTPUT=ROOT/'BRAN_R7_INSPIRE_E1_REPORT_2026-09-23'
ERROR='bran_r7_inspire_e1_report_failed'
ARMS=('state_context','raw_context','context')
LABELS=('R7 state + context','Blood tests + context','Surgical context')
COLORS=('#087e86','#b77937','#82949f')
PIN_KEYS={'protocol_sha256','aggregate_sha256','prior_aggregate_sha256','checkpoint_sha256'}
FILES={'figure_data.json','RESULTS.md','external_auroc.svg','external_auroc.png','manifest.json'}


def require(ok):
    if not ok:raise ValueError(ERROR) from None


def sha(data):return hashlib.sha256(data).hexdigest()


def canonical(data):return json.dumps(data,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'


def make_data(report,prior,pins):
    require(kernel.validate_report(report) and kernel.validate_report(prior))
    require(type(pins) is dict and set(pins)==PIN_KEYS and all(type(x) is str and len(x)==64
        and all(c in '0123456789abcdef' for c in x) for x in pins.values()))
    return {'schema':'bran-r7-inspire-e1-report','model':'R7_attempt1_fold0',
        'historical_model':'V5_M_attempt2_fold0','task':'perioperative_index_hospital_mortality',
        'report':report,'historical_report':prior,'pins':pins,'external_test_reused':True,
        'encoder_trained_on_inspire':False,'candidate_promoted':False,
        'patient_level_output_emitted':False}


def validate_data(data):
    require(type(data) is dict and data==make_data(data['report'],data['historical_report'],data['pins']))


def interval(values):return '['+', '.join(f'{x:.4f}' for x in values)+']'


def markdown(data):
    validate_data(data);report=data['report'];prior=data['historical_report']
    rows=['# R7 INSPIRE: external adaptation on a reused test partition','',
        'The frozen R7 encoder received incomplete preoperative blood measurements, typed age and no retina. '
        'The three local readouts used identical surgical context. This is hospital-mortality prediction, '
        'not the native 26-condition screening task.','',f"Evaluation status: **{report['status']}**.",'']
    if report['status']=='ok':
        rows+=['| Inputs | Test AUROC [marginal 95% interval] | Log loss | Brier |',
               '|---|---|---|---|']
        for name,label in zip(ARMS,LABELS):
            a=report['arms'][name]
            rows.append(f"|{label}|{a['auroc']:.6f} {interval(a['auroc_marginal_95ci'])}|{a['logloss']:.6f}|{a['brier']:.6f}|")
        rows+=['','| Prespecified contrast | AUROC difference [adjusted 95% interval] |', '|---|---|']
        for name,label in [('state_context_minus_raw_context','R7 minus blood + context (primary)'),
                           ('state_context_minus_context','R7 minus surgical context (secondary)')]:
            c=report['contrasts'][name]
            rows.append(f"|{label}|{c['auroc_difference']:+.6f} {interval(c['auroc_adjusted_95ci'])}|")
        rows+=['',f"Primary superiority criterion: **{'met' if report['primary_superiority'] else 'not met'}**."]
    if prior['status']=='ok':
        a=prior['arms']['state_context']
        rows+=['',f"Historical V5 state + context AUROC: {a['auroc']:.6f} {interval(a['auroc_marginal_95ci'])}. "
               'This is retained descriptive context, not a new R7-versus-V5 significance test.']
    rows+=['','## Methods and claim limits','',
        '- Same already-qualified first operation/person, preoperative window, 18 assay mappings, eligibility, '
        '60/20/20 person roles and recorded mortality definition as V5. No changed source selection.',
        '- Fixed L2 logistic C=1, fitting-only preprocessing, calibration-only intercept, no classifier or encoder tuning. '
        'The context/raw comparator results must exactly replay the historical aggregate.',
        '- Absolute intervals are marginal 95% participant-bootstrap intervals; paired contrasts use the frozen '
        'two-comparison correction (1,000 requested draws, at least 900 valid). Fixed-fit intervals omit full model-selection uncertainty.',
        '- INSPIRE was excluded from encoder training, but V5 already evaluated this test partition. '
        'This is external adaptation on a reused test, not an untouched replication or zero-shot transport.',
        '- Source measurements are coarsened/tail-clipped and chart time does not prove prospective result availability. '
        'No original-precision blood-completion, paired-fusion, novel-subtype, deployment or clinical-utility claim follows.',
        '- Negative, null and unsupported results remain; this evaluation does not select or promote the encoder.',
        '- Source, frame, checkpoint, code, saved-state/readout replay and output hashes are audited locally. '
        'No patient rows, states, predictions or bootstrap draws are in this report.',
        '', '## Provenance','', '```json',json.dumps(data['pins'],sort_keys=True,indent=2),'```','']
    return '\n'.join(rows).encode()


def plot(data,fmt):
    validate_data(data);r=data['report']
    plt.rcParams.update({'font.family':'DejaVu Sans','svg.fonttype':'none','svg.hashsalt':'bran-r7-inspire-e1'})
    fig,ax=plt.subplots(figsize=(10,5.5));fig.subplots_adjust(left=.27,right=.92,bottom=.26,top=.76)
    if r['status']=='ok':
        lower=min(r['arms'][a]['auroc_marginal_95ci'][0] for a in ARMS)
        baseline=.5 if lower>=.5 else 0.
        for i,(a,label,color) in enumerate(zip(ARMS,LABELS,COLORS)):
            v=r['arms'][a];point=v['auroc'];ci=v['auroc_marginal_95ci']
            ax.barh(i,point-baseline,left=baseline,height=.5,color='white',edgecolor=color,linewidth=2)
            ax.hlines(i,*ci,color='#21323b',linewidth=1.8)
            ax.vlines(ci,i-.09,i+.09,color='#21323b',linewidth=1.5)
            ax.plot(point,i,'o',color=color,markersize=5)
            ax.text(1.01,i,f'{point:.3f}',transform=ax.get_yaxis_transform(),va='center',fontweight='bold')
        ax.set_yticks(range(3),LABELS);ax.set_ylim(2.6,-.6);ax.set_xlim(baseline,1.)
        ax.set_xlabel(f'AUROC (axis begins at {baseline:.1f}); marginal 95% bootstrap intervals')
        ax.grid(axis='x',color='#e0e6e8');ax.set_axisbelow(True)
        c=r['contrasts']['state_context_minus_raw_context'];ci=c['auroc_adjusted_95ci']
        footer=f"R7 minus blood + context: {c['auroc_difference']:+.4f} (adjusted 95% CI {ci[0]:+.4f} to {ci[1]:+.4f})"
    else:
        ax.axis('off');ax.text(.5,.5,r['status'].replace('_',' '),transform=ax.transAxes,ha='center')
        footer='No quantitative performance claim is made for an unsupported evaluation.'
    for spine in ('top','right'):ax.spines[spine].set_visible(False)
    fig.text(.04,.92,'R7 external reuse without retinal images',fontsize=19,fontweight='bold',color='#21323b')
    fig.text(.04,.84,'INSPIRE hospital mortality | Frozen encoder + local readout | Reused external test',fontsize=11)
    fig.text(.04,.12,footer,fontsize=10)
    fig.text(.04,.055,'Same preoperative inputs and roles. No external encoder selection or paired-fusion validation.',fontsize=9,color='#52656e')
    buf=io.BytesIO();fig.savefig(buf,format=fmt,dpi=180,facecolor='white',metadata={'Date':None});plt.close(fig)
    return buf.getvalue()


def contents(data):
    return {'figure_data.json':canonical(data),'RESULTS.md':markdown(data),
        'external_auroc.svg':plot(data,'svg'),'external_auroc.png':plot(data,'png')}


def build(data,output):
    validate_data(data);output=Path(output);require(not output.exists() and not output.is_symlink())
    payload=contents(data);output.mkdir(mode=0o700)
    for name,value in payload.items():(output/name).write_bytes(value)
    manifest={'schema':'bran-r7-inspire-e1-report-manifest','builder_sha256':sha(Path(__file__).read_bytes()),
        'pins':data['pins'],'files_sha256':{n:sha(v) for n,v in payload.items()},'patient_level_output_emitted':False}
    (output/'manifest.json').write_bytes(canonical(manifest));audit(data,output)


def audit(data,output):
    validate_data(data);output=Path(output)
    require(output.is_dir() and not output.is_symlink() and {p.name for p in output.iterdir()}==FILES
        and all(p.is_file() and not p.is_symlink() for p in output.iterdir()))
    payload=contents(data)
    expected={'schema':'bran-r7-inspire-e1-report-manifest','builder_sha256':sha(Path(__file__).read_bytes()),
        'pins':data['pins'],'files_sha256':{n:sha(v) for n,v in payload.items()},'patient_level_output_emitted':False}
    require((output/'manifest.json').read_bytes()==canonical(expected)
        and all((output/n).read_bytes()==v for n,v in payload.items()))


def main():
    # The runner is imported only for run.audit(), which checks the completed
    # run and replays its saved readout on patient data under the runner's own
    # lock with library output silenced. It returns status and hashes only.
    import run_bran_r7_inspire_e1 as run
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--audit-only',action='store_true');args=parser.parse_args()
    receipt=run.audit()
    require(run._sha(run.OUT/'aggregate.json')==receipt['aggregate_sha256']
        and run._sha(run.OUT/'protocol.json')==receipt['protocol_sha256'])
    result=run._read_json(run.OUT/'aggregate.json');require(run.validate_result(result))
    old_out,_=run.base.paths(1);prior=run._read_json(old_out/'aggregate.json');run.base.validate_result(prior)
    protocol=run._read_json(run.OUT/'protocol.json')
    require(run._sha(old_out/'aggregate.json')==protocol['base_v5_aggregate_sha256'])
    # Taken from the new runner's protocol, never from a chart title.
    pins={'protocol_sha256':receipt['protocol_sha256'],'aggregate_sha256':receipt['aggregate_sha256'],
        'prior_aggregate_sha256':run._sha(old_out/'aggregate.json'),
        'checkpoint_sha256':protocol['r7_checkpoint_sha256']}
    data=make_data(result['report'],prior['report'],pins)
    if args.audit_only:audit(data,args.output)
    else:build(data,args.output)
    print(json.dumps({'status':'aggregate_report_authenticated','patient_level_output_emitted':False}))


if __name__=='__main__':main()
