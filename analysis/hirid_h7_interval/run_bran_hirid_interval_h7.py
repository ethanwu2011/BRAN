"""H7 runner. Applies AI-READI-calibrated R7 and Q4 intervals to HiRID without refitting."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import traceback
import numpy as np
import torch
from threadpoolctl import threadpool_limits
import run_bran_r7_quantile_q4 as q4
import run_bran_hirid_r7_h6 as h6
import run_bran_hirid_h3 as h3
import bran_hirid_source_h3 as source
import bran_hirid_hb_evaluation_h2 as h2
from bran_hirid_state_h4 import extract
from bran_hirid_v5_input_adapter_v1 import prepare_inputs
from bran_hirid_v5_inference_v1 import PrivateHiRIDV5Hb
from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_multisource_batches_v2 import tensor
from bran_multisource_inference_v2 import completion_predictions
from bran_multisource_outcomes_v2 import original_age,subset_age
from run_bran_multisource_retinal_features_v2 import LOCK,quiet,sha,write_json

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'BRAN_HIRID_R7_Q4_H7_ATTEMPT1'
REPLAY=ROOT/'BRAN_HIRID_R7_Q4_H7_REPLAY.json'
DESIGN=ROOT/'BRAN_HIRID_R7_Q4_H7_DESIGN_2026-09-28.md'
OWN_CODE=('run_bran_hirid_interval_h7.py','bran_hirid_interval_h7.py',
    'test_bran_hirid_interval_h7.py','test_run_bran_hirid_interval_h7.py',
    'run_bran_hirid_interval_h7_attempt1.sh','BRAN_HIRID_R7_Q4_H7_DESIGN_2026-09-28.md',
    'run_bran_hirid_r7_h6.py','bran_hirid_state_h4.py')
PHASES=('authentication','AI_calibration','source_authentication','manifest_preflight',
    'source_selection','state_inference','checkpoint_replay','aggregate_bootstrap',
    'post_authentication','completed','independent_replay')
FLAGS={'patient_level_output_emitted':False,'external_fitting':False,'external_calibration':False,
       'encoder_updated':False,'candidate_promoted':False,'reused_external_evaluation':True,
       'repeat_person_independence_established':False,'clinical_use_established':False}
ERROR='hirid_interval_h7_contract_failed'


def require(ok):
    if not ok:raise ValueError(ERROR) from None


def read(p):return h6._read(p)


@dataclass(frozen=True,repr=False)
class PrivateCalibration:
    radius:float
    correction:float
    n:int
    def __repr__(self):return '<PrivateH7Calibration>'
    def __reduce__(self):raise TypeError(ERROR)
    def __reduce_ex__(self,protocol):raise TypeError(ERROR)


def calibration_numbers(y,native,lower,upper):
    arrays=tuple(np.asarray(x,dtype=np.float64) for x in (y,native,lower,upper))
    require(all(x.ndim==1 and x.shape==arrays[0].shape and np.isfinite(x).all() for x in arrays))
    require(len(arrays[0])>=20 and np.all(arrays[2]<=arrays[3]))
    y,native,lower,upper=arrays;k=math.ceil((len(y)+1)*.9)
    require(1<=k<=len(y))
    radius=float(np.sort(np.abs(y-native))[k-1])
    correction=max(0.,float(np.sort(np.maximum(lower-y,y-upper))[k-1]))
    return PrivateCalibration(radius,correction,len(y))


def authenticate_inputs():
    h=h6.authenticate_h5()
    qp,qa,_,qt=q4.authenticate('evaluate',True)
    fp,_,components,ft=q4.authenticate('fit')
    require(qp['dependency']==ft and qp['binding']==fp['binding'])
    original=fp['binding']['R7_binding']['checkpoint_manifest']['folds'][0]
    require(original==h['binding']['R7'])
    names=set(OWN_CODE)|set(qp['code_sha256'])|set(h['code_sha256'])
    code={name:sha(ROOT/name) for name in sorted(names)}
    require(all(code[n]==pin for n,pin in {**qp['code_sha256'],**h['code_sha256']}.items()))
    binding={'H5_binding':h['binding'],'H5_replay_sha256':h['receipt_sha256'],
        'H5_protocol_sha256':h6.H5_PROTOCOL,'H5_aggregate_sha256':h6.H5_AGGREGATE,
        'Q4_evaluation':qt,'Q4_full_replay_sha256':sha(q4.replay_path()),'Q4_fit':ft,
        'Q4_binding':fp['binding'],'Q4_fold0_attachment':components[0],
        'code_sha256':code,'design_sha256':sha(DESIGN)}
    return binding,h['source'],h['report']['R7']


def protocol(binding,receipt):
    return {'schema':'bran-hirid-r7-q4-h7-protocol-v1','binding':binding,'source':receipt,
        'parameters':{'fold':0,'context':'whole_cbc_no_retina','calibration_role':0,
            'nominal_coverage':.9,'minimum_calibration':20,'batch_size':256,
            'bootstrap_draws':1000,'bootstrap_seed':92331,'minimum_valid_draws':900,
            'overall_support':100,'low_and_complement_support':20,
            'primary':'Q4_minus_native_interval_score','head_training_permitted':False},
        'frozen_before_source_selection_and_calibration':True,**FLAGS}


def load_pair(binding):
    teacher,t=q4.load_teacher(binding['Q4_binding'],0)
    item=binding['Q4_fold0_attachment'];_,private=q4.paths('fit')
    require(item['binding']['teacher_binding']==binding['H5_binding']['R7']['binding'])
    head=q4.load_head(private/'fold0.pt',item['checkpoint_sha256'],teacher,item['binding'])
    return teacher,t,head


def calibration_rows(paired,roles):
    q4._validate_split(paired.folds,roles)
    rows=np.flatnonzero((paired.folds==0)&(roles==0))
    require(len(rows)>=20 and not np.any(roles[rows]!=0) and np.all(paired.folds[rows]==0))
    return rows


def calibrate(binding,teacher,t,head):
    paired,roles,evidence=q4.source_context();require(evidence==binding['Q4_binding'])
    slots=tuple(paired.names.index(f) for f in CBC_FIELDS);j=CBC_FIELDS.index('hemoglobin')
    q4.p1._validate_r7(teacher,t,0,slots,paired.transforms[0])
    rows=calibration_rows(paired,roles)
    c,cm=t.clinical(paired.c,paired.cm);r,rm=t.retinal(paired.r,paired.rm)
    args=(tensor(c[rows]),tensor(cm[rows],torch.bool),tensor(r[rows]),tensor(rm[rows],torch.bool),
          subset_age(original_age(paired),rows),t.age_mean,t.age_scale)
    quant=q4.kernel.predict_quantiles(teacher,head,*args,'whole_cbc_no_retina',slots)
    native=completion_predictions(teacher,*args,'whole_cbc_no_retina',slots)
    require(torch.equal(quant.scoringmask,native.scoring_target_mask)
        and torch.equal(quant.abstained,native.abstained))
    seen=quant.scoringmask[:,j].numpy();slot=slots[j]
    scale=t.clinical_iqr[slot];center=t.clinical_median[slot]
    values=[arr[:,j].numpy()[seen]*scale+center for arr in
            (native.cbc_standardized,quant.q05,quant.q95)]
    result=calibration_numbers(paired.c[rows,slot][seen],*values)
    return result


def head_state(teacher):return q4.teacher_state_hash(teacher)


def infer_quantiles(states,available,head,t):
    require(type(states) is np.ndarray and states.shape==(len(available),192)
        and type(available) is np.ndarray and available.dtype==bool
        and available.shape==(len(states),) and np.isfinite(states[available]).all()
        and np.isnan(states[~available]).all())
    j=CBC_FIELDS.index('hemoglobin')
    from bran_knhanes_input_kernel_v1 import CANONICAL_INDEX
    slot=CANONICAL_INDEX['hemoglobin']
    result=[np.full(len(states),np.nan) for _ in range(3)]
    before={k:v.detach().clone() for k,v in head.state_dict().items()}
    with torch.no_grad():
        for start in range(0,len(states),256):
            stop=min(len(states),start+256);active=available[start:stop]
            z=torch.tensor(np.where(active[:,None],states[start:stop],0.),dtype=torch.float32)
            predictions=head(z)
            for out,pred in zip(result,predictions):
                values=pred[:,j].numpy()*t.clinical_iqr[slot]+t.clinical_median[slot]
                out[start:stop]=np.where(active,values,np.nan)
    require(all(torch.equal(v,head.state_dict()[k]) for k,v in before.items()))
    return tuple(result)


def infer(selections,binding,teacher,t,head):
    before=head_state(teacher)
    state=extract(prepare_inputs(selections),teacher,t,
                  binding['H5_binding']['R7']['binding']['transform_sha256'],batch_size=256)
    statuses,truth=h2._selection_statuses(selections)
    require(np.array_equal(state.available,statuses=='ready'))
    lower,median,upper=infer_quantiles(state.states,state.available,head,t)
    require(before==head_state(teacher))
    return statuses,truth,state.native_hb,lower,median,upper


def calculate(selections,binding,historical,callback):
    import bran_hirid_interval_h7 as metrics
    callback('AI_calibration');teacher,t,head=load_pair(binding)
    before=head_state(teacher);cal=calibrate(binding,teacher,t,head)
    require(before==head_state(teacher))
    callback('state_inference');arrays=infer(selections,binding,teacher,t,head)
    callback('checkpoint_replay');restored,rt,rhead=load_pair(binding)
    cal2=calibrate(binding,restored,rt,rhead);require(cal==cal2)
    again=infer(selections,binding,restored,rt,rhead)
    require(all(np.array_equal(a,b,equal_nan=True) if a.dtype.kind=='f' else np.array_equal(a,b)
                for a,b in zip(arrays,again)))
    statuses,truth,native,lower,median,upper=arrays
    from bran_knhanes_input_kernel_v1 import CANONICAL_INDEX
    training_median=float(t.clinical_median[CANONICAL_INDEX['hemoglobin']])
    baseline=h2.summarize(selections,PrivateHiRIDV5Hb(native,statuses=='ready'),training_median)
    require(baseline==historical)
    callback('aggregate_bootstrap')
    result=metrics.summarize(statuses,truth,native,native-cal.radius,native+cal.radius,
                             median,lower-cal.correction,upper+cal.correction)
    metrics.validate_result(result)
    return {'schema':'bran-hirid-r7-q4-h7-aggregate-v1','report':result,
        'AI_calibration_support_lower_bound':cal.n//20*20,'calibration_source':'AI_READI_fold0_role0',
        'historical_native_H5_replay_equal':True,'checkpoint_prediction_replay_equal':True,
        'calibration_replay_equal':True,**FLAGS}


def validate_aggregate(a):
    import bran_hirid_interval_h7 as metrics
    require(type(a) is dict and set(a)=={'schema','report','AI_calibration_support_lower_bound',
        'calibration_source','historical_native_H5_replay_equal','checkpoint_prediction_replay_equal',
        'calibration_replay_equal',*FLAGS})
    require(a['schema']=='bran-hirid-r7-q4-h7-aggregate-v1'
        and type(a['AI_calibration_support_lower_bound']) is int
        and a['AI_calibration_support_lower_bound']>=20 and a['AI_calibration_support_lower_bound']%20==0
        and a['calibration_source']=='AI_READI_fold0_role0'
        and all(a[k] is v for k,v in FLAGS.items())
        and all(a[k] is True for k in ('historical_native_H5_replay_equal',
            'checkpoint_prediction_replay_equal','calibration_replay_equal')))
    metrics.validate_result(a['report'])


def progress(phase,n=0,total=0):
    require(phase in PHASES and type(n) is int and type(total) is int and 0<=n<=total)
    write_json(OUT/'progress.next.json',{'phase':phase,'partitions_completed':n,
        'partitions_total':total,'pid':os.getpid(),'patient_level_output_emitted':False})
    os.replace(OUT/'progress.next.json',OUT/'progress.json')


def terminal():return {'status':'H7_completed','protocol_sha256':sha(OUT/'protocol.json'),
    'aggregate_sha256':sha(OUT/'aggregate.json'),'patient_level_output_emitted':False}


def publish(path,value):
    require(not path.exists());temp=path.with_name(path.name+'.next')
    write_json(temp,value);os.replace(temp,path)


def authenticate(full_replay=True):
    require(OUT.is_dir() and not OUT.is_symlink() and {p.name for p in OUT.iterdir()}==
        {'protocol.json','aggregate.json','completed.json','progress.json'})
    require(all(p.is_file() and not p.is_symlink() and p.stat().st_nlink==1 for p in OUT.iterdir()))
    p=read(OUT/'protocol.json');a=read(OUT/'aggregate.json')
    b,receipt,_=authenticate_inputs();require(p==protocol(b,receipt))
    validate_aggregate(a);done=terminal();require(read(OUT/'completed.json')==done)
    if full_replay:
        require(read(REPLAY)=={**done,'status':'H7_independent_full_replay_passed'}
            and read(OUT/'progress.json')['phase']=='independent_replay')
        done={**done,'replay_sha256':sha(REPLAY)}
    return p,a,done


def run(replay=False):
    torch.set_num_threads(2)
    with LOCK.open('a+b') as lock,quiet(),threadpool_limits(limits=2):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(not OUT.is_symlink())
        if replay:
            require(not REPLAY.exists());authenticate(False)
        else:
            require(not OUT.exists() and not REPLAY.exists());OUT.mkdir(mode=0o700)
        try:
            progress('authentication');binding,receipt,historical=authenticate_inputs()
            p=protocol(binding,receipt)
            if replay:require(read(OUT/'protocol.json')==p)
            else:write_json(OUT/'protocol.json',p)
            progress('source_authentication');source.recheck_source(receipt)
            selections=h3.select_source(receipt,binding['H5_binding']['approval_sha256'],progress)
            result=calculate(selections,binding,historical,progress);validate_aggregate(result)
            progress('post_authentication');source.recheck_source(receipt)
            require(authenticate_inputs()==(binding,receipt,historical))
            if replay:
                require(read(OUT/'aggregate.json')==result and read(OUT/'completed.json')==terminal())
                progress('independent_replay');publish(REPLAY,{**terminal(),'status':'H7_independent_full_replay_passed'})
            else:
                write_json(OUT/'aggregate.json',result);progress('completed');publish(OUT/'completed.json',terminal())
        except BaseException as exc:
            locations=[{'file':Path(x.filename).name,'line':x.lineno} for x in traceback.extract_tb(exc.__traceback__)
                       if Path(x.filename).parent==ROOT and Path(x.filename).suffix=='.py']
            write_json(OUT/('replay_failure.json' if replay else 'failure.json'),
                {'status':'closed_H7_failure','own_code_locations':locations,'patient_level_output_emitted':False})
            raise
    return {'status':'H7_replayed' if replay else 'H7_completed','patient_level_output_emitted':False}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--replay',action='store_true')
    parser.add_argument('--authenticate',action='store_true');args=parser.parse_args()
    try:
        with quiet():result=authenticate()[2] if args.authenticate else run(args.replay)
        print(json.dumps(result,sort_keys=True))
    except BaseException:
        print(json.dumps({'status':'closed_H7_failure','patient_level_output_emitted':False}))
        raise SystemExit(1) from None
