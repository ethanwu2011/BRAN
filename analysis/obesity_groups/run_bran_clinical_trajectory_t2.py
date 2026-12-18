"""T2 trajectory analysis on the hash-pinned derived cache. Patient data stay in local code and are never printed."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import bran_clinical_trajectory_t2 as kernel
import run_bran_clinical_trajectory_t1 as t1
import run_bran_r7_clinical_s4 as s4
from run_bran_multisource_retinal_features_v2 import LOCK,quiet,sha,write_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'BRAN_CLINICAL_TRAJECTORY_T2_ATTEMPT1'
PRIVATE=ROOT/'private_artifacts'/'bran_clinical_trajectory_t2_attempt1'
PINS={
    'S4':('1b9fb33574a61e5769aed3d3f485ae1fbaee4c354b72c73d1256a99f4a950a64',
          '6ee6ddf9c8c0a7459f17f054106e6b2df9d47568a66e2c76a5e903f1f13e25b9'),
    'T1':('16c85917b606a14c4b1f49ff2b75d5181000ae9369628e85f755e6c5d8e070ef',
          'cdf659b9c3accac6cd4c36fbe84e6d497ee1618af574ad1cbd1f7b76c76b6505'),
}
CODE=('BRAN_CLINICAL_TRAJECTORY_T2_DESIGN.md','bran_clinical_trajectory_t2.py',
      'run_bran_clinical_trajectory_t2.py','test_bran_clinical_trajectory_t2.py',
      'run_bran_clinical_trajectory_t2_attempt1.sh')
FLAGS={'patient_level_output_emitted':False,'new_subtypes_established':False,
       'encoder_refitted':False,'groups_refitted':False,'external_validation':False}
PHASES=('authentication','cached_input_join','endpoint_analysis','private_replay',
        'aggregate_validation','completed')
read=t1.read
require=kernel.require


def endpoint_ids():
    return [(family,field,window) for family in t1.FAMILIES for field in t1.FIELDS for window in t1.WINDOWS]


def authenticate_inputs():
    parents={}
    for label,runner in (('S4',s4),('T1',t1)):
        ap,pp=PINS[label]
        expected={'protocol.json','aggregate.json','progress.json','completed.json'}
        if label=='S4':expected|={f+'.json' for f in s4.panel.FAMILIES}
        require(runner.OUT.is_dir() and not runner.OUT.is_symlink()
                and {p.name for p in runner.OUT.iterdir()}==expected)
        require(sha(runner.OUT/'aggregate.json')==ap and sha(runner.OUT/'protocol.json')==pp)
        terminal=read(runner.OUT/'completed.json')
        require(terminal=={'status':'authenticated_completed','protocol_sha256':pp,
            'aggregate_sha256':ap,'patient_level_output_emitted':False})
        protocol=read(runner.OUT/'protocol.json');aggregate=read(runner.OUT/'aggregate.json')
        for name,pin in protocol['binding']['code_sha256'].items():
            require(sha(ROOT/name)==pin)
        parents[label]=(protocol,aggregate)
    ps,as4=parents['S4'];pt,at=parents['T1']
    require(ps['frame']=='R7_attempt1_fold0'
            and ps['binding']['sources']['mimic']['source']['private_sha256']==pt['binding']['m1_cohort_sha256'])
    for filename,key in (('protocol.json','m1_protocol_sha256'),('aggregate.json','m1_aggregate_sha256'),
                         ('completed.json','m1_completed_sha256')):
        require(sha(t1.m1.OUT/filename)==pt['binding'][key])
    for path,pin in ((t1.PRIVATE/'trajectories.npz',at['private_sha256']),
                     (s4.PRIVATE/'state.npz',as4['private_state_sha256'])):
        t1.regular(path,0o600);require(sha(path)==pin)
    for family in s4.panel.FAMILIES:
        require(sha(s4.OUT/(family+'.json'))==as4['components_sha256'][family])
        component=read(s4.OUT/(family+'.json'));s4.validate_component(component,family)
        path=s4.PRIVATE/(family+'.joblib');t1.regular(path,0o600)
        require(sha(path)==as4['private_objects_sha256'][family]==component['objects_sha256'])
    return parents


def make_protocol(parents):
    import scipy,sklearn
    return {'schema':'bran-trajectory-t2-protocol','status':'frozen_before_association_access',
        'parent_pins':PINS,'frame':'R7_attempt1_fold0','new_raw_source_scan':False,
        'checkpoint_sha256':parents['S4'][0]['binding']['R7']['checkpoint_sha256'],
        'code_sha256':{n:sha(ROOT/n) for n in CODE},'endpoints':endpoint_ids(),
        'bootstrap_draws':1000,'seed_base':942401,'ridge_alpha':1.,
        'primary_holm_family_size':15,'secondary_holm_family_size':75,
        'runtime':{'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__},**FLAGS}


def join_inputs(parents):
    ps,as4=parents['S4'];pt,at=parents['T1']
    frame=s4.old.load_frame(ps['binding']['sources'])
    with np.load(s4.PRIVATE/'state.npz',allow_pickle=False) as h:
        require(h.files==['state']);frame=s4.replace_state(frame,h['state'])
    with np.load(t1.PRIVATE/'trajectories.npz',allow_pickle=False) as h:
        trajectories={k:h[k] for k in h.files}
    t1.validate_arrays(trajectories)
    cohort,parent=t1.load_cohort(pt['binding'])
    require(np.array_equal(trajectories['parent_row'],parent))
    for key in ('row_binding','membership','roles'):
        require(np.array_equal(trajectories[key],cohort[key]))
    require((frame['source'][parent]==0).all())
    for key in ('values','observed','roles','membership'):
        require(np.array_equal(frame[key][parent],cohort[key],equal_nan=True))
    # The original baseline is replayed without opening the raw lab source.
    for j,field in enumerate(t1.FIELDS):
        col=t1.m1.FIELDS.index(field)
        visible=cohort['observed'][:,col]&(cohort['values'][:,col]>0)&np.isfinite(trajectories['end_minutes'])
        expected=np.where(visible,cohort['values'][:,col],np.nan)
        require(np.array_equal(expected,trajectories['baseline'][:,j],equal_nan=True))
    return frame,trajectories


def family_inputs(frame,a,family):
    index=t1.FAMILIES.index(family);sfamily=s4.panel.FAMILIES[index]
    all_rows=np.flatnonzero(frame['membership'][:,index])
    selected=np.flatnonzero(a['membership'][:,index]);parent=a['parent_row'][selected]
    positions=np.searchsorted(all_rows,parent);require(np.array_equal(all_rows[positions],parent))
    component=read(s4.OUT/(sfamily+'.json'))
    objects=joblib.load(s4.PRIVATE/(sfamily+'.joblib'))
    require(np.array_equal(objects['rows'],all_rows))
    design=s4.panel.build(frame,all_rows)
    require(set(objects['design_stats'])==set(design.stats))
    for key,value in design.stats.items():
        require(np.array_equal(np.asarray(value),np.asarray(objects['design_stats'][key]),equal_nan=True))
    groups={}
    for branch in ('bran','raw'):
        fit=objects['fits'][branch];report=component['result']['branches'][branch]
        require(fit.aggregate==report['structure'])
        active=s4.panel._active(fit,report['structure'])
        require(report['group_arms_admitted'] is active)
        if active:
            x=frame['state'][all_rows] if branch=='bran' else design.raw_padded192
            labels=fit.predict(x);require(np.array_equal(labels,fit.predict(x)))
            groups[branch]=(labels[positions],int(fit.selected_k))
        else:groups[branch]=None
    return {'context':design.context59[positions],'state':frame['state'][parent],
        'roles':frame['roles'][parent],'groups':groups},selected


def endpoint_inputs(base,a,selected,field,window,seed):
    j=t1.FIELDS.index(field);w=t1.WINDOWS.index(window)
    return {**base,'baseline':a['baseline'][selected,j],
        'target':a['metrics'][selected,j,w,t1.METRICS.index('change_of_last_from_baseline')],
        'counts':a['counts'][selected,j,w],
        'full_window':a['end_minutes'][selected]>=t1.UPPER[w],'seed':seed}


def adjust(reports):
    for primary,size in ((True,15),(False,75)):
        entries=[]
        for report in reports:
            if report['primary'] is not primary:continue
            for name in kernel.CONTRASTS:
                item=report['result'].get('contrasts',{}).get(name)
                entries.append(item if item and item['status']=='available' else None)
        require(len(entries)==size)
        values=kernel.holm([r['p_paired_t'] if r else 1. for r in entries])
        for row,p in zip(entries,values):
            if row is not None:row['p_holm']=p


def validate_report(a):
    require(set(a)=={'schema','results','readout_objects_sha256','protocol_sha256',*FLAGS}
        and a['schema']=='bran-clinical-trajectory-t2'
        and all(a[k] is v for k,v in FLAGS.items()) and len(a['results'])==18)
    require([(r['family'],r['field'],r['window']) for r in a['results']]==endpoint_ids())
    for report in a['results']:
        require(set(report)=={'family','field','window','primary','result'}
            and report['primary']==(report['field']=='creatinine' and report['window']=='early'))
        r=report['result'];require(r['patient_level_output_emitted'] is False)
        if r['status']=='unsupported_endpoint':
            require(set(r)=={'status','patient_level_output_emitted'});continue
        require(set(r)=={'status','patient_level_output_emitted','support','group_status','arms','contrasts',
            'profiles','full_window_sensitivity'} and r['status']=='evaluated')
        require(set(r['support'])=={'known_lower_bound_20','fit_lower_bound_20','test_lower_bound_20'}
            and all(type(v) is int and v>=40 and v%20==0 for v in r['support'].values()))
        require(set(r['arms'])<= {'context','context_state','context_bran','context_raw','context_state_bran'})
        for arm in r['arms'].values():
            require(set(arm)=={'mae','rmse','bias_prediction_minus_observed','mae_ci95'}
                and arm['mae']>=0 and arm['rmse']>=0 and len(arm['mae_ci95'])==2)
        require(set(r['contrasts'])==set(kernel.CONTRASTS))
        for c in r['contrasts'].values():
            if c['status']=='not_available':require(set(c)=={'status'});continue
            require(set(c)=={'status','mae_reduction','ci95','p_centered_bootstrap','p_paired_t','valid_bootstraps','p_holm'}
                and c['status']=='available' and c['valid_bootstraps']==1000
                and 0<=c['p_centered_bootstrap']<=1 and 0<=c['p_paired_t']<=c['p_holm']<=1)
        for branch,p in r['profiles'].items():
            require(branch in ('bran','raw'))
            if p['status']!='descriptive_only':require(set(p)=={'status'});continue
            require(set(p)=={'status','groups','availability'})
            for g in p['groups']:
                require(set(g)=={'group','observed_people_lower_bound_20','baseline_mean','change_mean',
                    'clinical_residual_mean','clinical_residual_ci95_descriptive','followup_test_count_mean'}
                    and g['observed_people_lower_bound_20']>=20 and g['observed_people_lower_bound_20']%20==0)
            avail=p['availability']
            if avail['status']=='released':
                require(set(avail)=={'status','observed_lower_bounds_20','unobserved_lower_bounds_20'}
                    and all(v>=20 and v%20==0 for key in ('observed_lower_bounds_20','unobserved_lower_bounds_20') for v in avail[key]))
            else:require(avail=={'status':'suppressed_entire_availability_table'})
    # Reject NaN and Infinity rather than writing nonstandard JSON.
    json.dumps(a,allow_nan=False)


def phase(owner,name,index=None):
    require(name in PHASES and (index is None or type(index) is int and 0<=index<18))
    owner['phase']=name
    write_json(OUT/'progress.next.json',{'phase':name,'endpoint_index':index,
        'pid':os.getpid(),**FLAGS})
    os.replace(OUT/'progress.next.json',OUT/'progress.json')


def freeze_or_verify(parents,create=False):
    protocol=make_protocol(parents)
    # JSON round-trip normalizes tuples to lists.
    protocol=json.loads(json.dumps(protocol))
    if create:write_json(OUT/'protocol.json',protocol)
    else:require(read(OUT/'protocol.json')==protocol)


def audit():
    require({p.name for p in OUT.iterdir()}=={'protocol.json','aggregate.json','progress.json','completed.json'})
    parents=authenticate_inputs();freeze_or_verify(parents)
    a=read(OUT/'aggregate.json');validate_report(a)
    require(a['protocol_sha256']==sha(OUT/'protocol.json'))
    path=PRIVATE/'readouts.joblib';t1.regular(path,0o600)
    require(PRIVATE.is_dir() and not PRIVATE.is_symlink() and PRIVATE.stat().st_mode&0o777==0o700
        and {p.name for p in PRIVATE.iterdir()}=={'readouts.joblib'}
        and sha(path)==a['readout_objects_sha256'])
    objects=joblib.load(path);frame,trajectories=join_inputs(parents)
    replay_results=[];i=0
    for family in t1.FAMILIES:
        base,selected=family_inputs(frame,trajectories,family)
        for field in t1.FIELDS:
            for window in t1.WINDOWS:
                values=endpoint_inputs(base,trajectories,selected,field,window,942401+i)
                report,replayed=kernel.analyze(**values)
                if objects[i]:
                    kernel.replay(**{k:values[k] for k in ('context','state','roles','groups','baseline','target','counts')},objects=objects[i])
                else:require(report['status']=='unsupported_endpoint')
                replay_results.append({'family':family,'field':field,'window':window,
                    'primary':field=='creatinine' and window=='early','result':report});i+=1
    adjust(replay_results);require(replay_results==a['results'])
    require(sha(path)==a['readout_objects_sha256'])
    terminal=read(OUT/'completed.json')
    require(terminal=={'status':'completed_pending_independent_replay','aggregate_sha256':sha(OUT/'aggregate.json'),
        'protocol_sha256':sha(OUT/'protocol.json'),**FLAGS})
    return {'status':'independent_replay_passed','aggregate_sha256':sha(OUT/'aggregate.json'),
        'protocol_sha256':sha(OUT/'protocol.json'),**FLAGS}


def run(owner):
    require(not OUT.exists() and not OUT.is_symlink() and not PRIVATE.exists() and not PRIVATE.is_symlink())
    OUT.mkdir(mode=0o700);owner['owned']=True;phase(owner,'authentication')
    parents=authenticate_inputs();freeze_or_verify(parents,True)
    phase(owner,'cached_input_join');frame,a=join_inputs(parents)
    reports=[];objects={};i=0
    for family in t1.FAMILIES:
        base,selected=family_inputs(frame,a,family)
        for field in t1.FIELDS:
            for window in t1.WINDOWS:
                phase(owner,'endpoint_analysis',i)
                values=endpoint_inputs(base,a,selected,field,window,942401+i)
                report,obj=kernel.analyze(**values)
                reports.append({'family':family,'field':field,'window':window,
                    'primary':field=='creatinine' and window=='early','result':report})
                objects[i]=obj;i+=1
    adjust(reports);phase(owner,'private_replay')
    require(PRIVATE.parent.is_dir() and not PRIVATE.parent.is_symlink());PRIVATE.mkdir(mode=0o700)
    path=PRIVATE/'readouts.joblib';s4.private_write(path,lambda h:joblib.dump(objects,h,compress=3))
    restored=joblib.load(path);require(set(restored)==set(range(18)))
    phase(owner,'aggregate_validation');freeze_or_verify(authenticate_inputs())
    aggregate={'schema':'bran-clinical-trajectory-t2','results':reports,
        'readout_objects_sha256':sha(path),'protocol_sha256':sha(OUT/'protocol.json'),**FLAGS}
    validate_report(aggregate);write_json(OUT/'aggregate.json',aggregate)
    phase(owner,'completed');write_json(OUT/'completed.json',{
        'status':'completed_pending_independent_replay','aggregate_sha256':sha(OUT/'aggregate.json'),
        'protocol_sha256':sha(OUT/'protocol.json'),**FLAGS})


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args();owner={'owned':False,'phase':'authentication'};ok=False
    with quiet():
        try:
            with LOCK.open('a+b') as lock,threadpool_limits(limits=1):
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if args.audit_only:
                    receipt=audit()
                    receipt_path=ROOT/'BRAN_CLINICAL_TRAJECTORY_T2_REPLAY.json'
                    require(not receipt_path.exists());write_json(receipt_path,receipt)
                else:run(owner)
                ok=True
        except BaseException as exc:
            if owner['owned']:
                if (OUT/'completed.json').exists():os.replace(OUT/'completed.json',OUT/'rejected_completed.json')
                trace=[];tb=exc.__traceback__
                while tb is not None:
                    name=Path(tb.tb_frame.f_code.co_filename).name
                    if name in CODE or name in ('run_bran_clinical_trajectory_t1.py','run_bran_r7_clinical_s4.py'):
                        trace.append({'code_file':name,'line':tb.tb_lineno})
                    tb=tb.tb_next
                write_json(OUT/'failure.json',{'status':'technical_failure','phase':owner['phase'],
                    'reason':kernel.ERROR,'code_only_trace':trace,**FLAGS})
    print(json.dumps({'status':'audit_passed' if ok and args.audit_only else 'completed_pending_replay' if ok else 'closed_failure_or_busy',
        'study':'trajectory_t2',**FLAGS}))
    return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
