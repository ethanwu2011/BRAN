"""Runner for the V5 NHANES state structure study with independent retinal characterization."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import sklearn
import torch

from run_bran_multisource_retinal_features_v2 import LOCK,quiet,sha,write_json
import run_bran_nhanes_v5_subtype_admission as admission
import run_bran_knhanes_v5_external as model_source
import bran_nhanes_v5_state as states
import bran_nhanes_v5_structure as structure
import bran_nhanes_v5_characterization as clinical

ROOT=Path(__file__).resolve().parent
ADMITTED=ROOT/'BRAN_NHANES_V5_SUBTYPE_ADMISSION_ATTEMPT1'
INPUT=ROOT/'private_artifacts/bran_nhanes_v5_subtype_admission_attempt1/linked.npz'
ADMISSION_PROTOCOL='aae39e1a563bca08e0c822bca6f5c52a07ec7e2acfcb78aa0f23b2d043c052ef'
ADMISSION_AGGREGATE='253dc45694a290793f21ed6b37495795e0cdf3a5b6f66df918316a58ffc44f9e'
RECIPE='BRAN_NHANES_V5_CHARACTERIZATION_RECIPE_2026-09-20.md'
CODE=tuple(sorted(set(admission.CODE)|set(model_source.CODE)|{
    'run_bran_nhanes_v5_structure.py','test_run_bran_nhanes_v5_structure.py',
    'run_bran_nhanes_v5_structure_attempt1.sh',
    'bran_nhanes_v5_state.py','test_bran_nhanes_v5_state.py',
    'test_bran_nhanes_v5_subtype_bridge_v2.py',
    'bran_nhanes_v5_structure.py','test_bran_nhanes_v5_structure.py',
    'bran_nhanes_v5_characterization.py','test_bran_nhanes_v5_characterization.py'}))
FLAGS={'patient_level_output_emitted':False,'encoder_fitted':False,'model_promoted':False,
       'clinical_utility_established':False,'novel_subtype_claim':False,'encoder_unseen_validation':False}
PHASES=('authentication','private_inference','checkpoint_replay','structure_state','structure_raw',
        'structure_missingness','characterization','aggregate_replay','post_authentication','completed')


def require(ok):
    if not ok:raise ValueError('nhanes_v5_structure_runner_contract_failed')


def authenticate_input():
    require(not (ADMITTED/'failure.json').exists() and sha(ADMITTED/'protocol.json')==ADMISSION_PROTOCOL
        and sha(ADMITTED/'aggregate.json')==ADMISSION_AGGREGATE)
    p=json.loads((ADMITTED/'protocol.json').read_text());a=json.loads((ADMITTED/'aggregate.json').read_text())
    t=json.loads((ADMITTED/'completed.json').read_text());m=json.loads((ADMITTED/'manifest.json').read_text())
    admission.validate_result(a);require(a['ready_for_frozen_stratification']is True)
    require(p==admission.protocol(admission.authenticate()))
    require(t['protocol_sha256']==ADMISSION_PROTOCOL and t['aggregate_sha256']==ADMISSION_AGGREGATE
        and t['manifest_sha256']==sha(ADMITTED/'manifest.json'))
    require(m['protocol_sha256']==ADMISSION_PROTOCOL and m['aggregate_sha256']==ADMISSION_AGGREGATE
        and m['private_cache_sha256']==sha(INPUT))
    require(INPUT.stat().st_mode&0o777==0o600 and not INPUT.is_symlink())
    return {'protocol_sha256':ADMISSION_PROTOCOL,'aggregate_sha256':ADMISSION_AGGREGATE,
        'manifest_sha256':sha(ADMITTED/'manifest.json'),'private_cache_sha256':sha(INPUT)}


def specification(source,model):
    return {'schema':'bran-nhanes-v5-structure-protocol-v1','status':'frozen_before_model_or_cluster_fit',
        'source':source,'model':model,'recipe_sha256':sha(ROOT/RECIPE),
        'code_sha256':{n:sha(ROOT/n) for n in CODE},
        'parameters':{'fold':0,'role':'M','structure_views':['state','raw','missingness'],
            'structure_seed':97301,'bootstrap_draws':1000,'minimum_valid':900,'bootstrap_seed':97401,
            'full_aggregate_replay':True,'scientific_gate_changes_allowed':False},
        'runtime':{'python':sys.version.split()[0],'numpy':np.__version__,'sklearn':sklearn.__version__,
            'torch':torch.__version__},**FLAGS}


def progress(out,name):
    require(name in PHASES)
    temp=out/'progress.next.json';write_json(temp,{'phase':name,**FLAGS});os.replace(temp,out/'progress.json')


def calculate(arrays,frame,callback=lambda name:None):
    domain=arrays['age_eligible']&(arrays['weights']>0)&arrays['diabetes']&frame.available
    discovery=domain&(arrays['split']==0);held=domain&np.isin(arrays['split'],(1,2))
    require(discovery.sum()>=120 and held.sum()>=80)
    raw=clinical.fill_scale(np.where(frame.clinical_mask,frame.clinical,np.nan),discovery)
    views={'state':frame.state,'raw':raw,'missingness':frame.clinical_mask.astype(float)}
    reports={};groups=None
    for name,x in views.items():
        callback('structure_'+name)
        result=structure.fit_structure(x[discovery],x[held]);structure.validate_report(result.report)
        reports[name]=dict(result.report)
        if name=='state' and result.gmm is not None and result.report['selected_k']>1:
            groups=np.full(len(domain),-1,np.int64)
            groups[discovery]=result.labels_discovery;groups[held]=result.labels_characterization
    callback('characterization')
    characterized=clinical.evaluate(arrays,frame.state,frame.clinical,frame.clinical_mask,frame.available,
        groups,reports['state']['structure_gate'])
    result={'schema':'bran-nhanes-v5-structure-aggregate-v1','status':'completed',
        'structure':reports,'characterization':characterized,**FLAGS}
    validate_result(result);return result


def validate_result(a):
    require(type(a)is dict and set(a)=={'schema','status','structure','characterization',*FLAGS}
        and a['schema']=='bran-nhanes-v5-structure-aggregate-v1' and a['status']=='completed')
    require(all(a[k]is v for k,v in FLAGS.items()) and type(a['structure'])is dict
        and set(a['structure'])=={'state','raw','missingness'})
    for value in a['structure'].values():structure.validate_report(value)
    clinical.validate_result(a['characterization'])
    require(a['characterization']['structure_gate']is a['structure']['state']['structure_gate'])
    if a['characterization']['status']=='completed':
        require(900<=a['characterization']['valid_bootstrap_draws']<=1000)


def same_frame(a,b):
    return all(np.array_equal(getattr(a,k),getattr(b,k),equal_nan=True)
        for k in ('state','available','clinical','clinical_mask'))


def run(out):
    require(not out.exists());source=authenticate_input();model=model_source.model_binding()
    p=specification(source,model);out.mkdir();write_json(out/'protocol.json',p)
    pin=sha(out/'protocol.json');stage='private_inference';start=time.monotonic()
    try:
        progress(out,stage)
        with np.load(INPUT,allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        net,transform=model_source.provider(model)
        frame=states.infer(arrays,net,transform,model['binding']['transform_sha256'])
        stage='checkpoint_replay';progress(out,stage)
        net2,transform2=model_source.provider(model)
        replay_frame=states.infer(arrays,net2,transform2,model['binding']['transform_sha256'])
        require(same_frame(frame,replay_frame));del net,net2,transform,transform2
        def notify_phase(name):
            nonlocal stage
            stage=name;progress(out,name)
        result=calculate(arrays,frame,notify_phase)
        stage='aggregate_replay';progress(out,stage)
        replay=calculate(arrays,replay_frame)
        require(json.dumps(result,sort_keys=True,allow_nan=False)==json.dumps(replay,sort_keys=True,allow_nan=False))
        stage='post_authentication';progress(out,stage)
        require(authenticate_input()==source and model_source.model_binding()==model and specification(source,model)==p)
        write_json(out/'aggregate.json',result)
        manifest={'protocol_sha256':pin,'aggregate_sha256':sha(out/'aggregate.json'),
            'checkpoint_replay_exact':True,'full_aggregate_replay_exact':True,'elapsed_seconds':time.monotonic()-start,**FLAGS}
        write_json(out/'manifest.json',manifest)
        write_json(out/'completed.json',{'status':'authenticated_completed','protocol_sha256':pin,
            'aggregate_sha256':manifest['aggregate_sha256'],'manifest_sha256':sha(out/'manifest.json'),**FLAGS})
        progress(out,'completed');return True
    except Exception as error:
        frames=[];tb=error.__traceback__
        while tb is not None:
            name=Path(tb.tb_frame.f_code.co_filename).name
            if name in CODE:frames.append({'module':name,'line':tb.tb_lineno})
            tb=tb.tb_next
        write_json(out/'failure.json',{'status':'technical_failure','phase':stage,
            'code_locations':frames[-5:],**FLAGS});return False


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--attempt',type=int,required=True);args=parser.parse_args()
    ok=False
    with quiet():
        try:
            require(1<=args.attempt<=99);torch.set_num_threads(1)
            with LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                ok=run(ROOT/f'BRAN_NHANES_V5_STRUCTURE_ATTEMPT{args.attempt}')
        except Exception:pass
    print(json.dumps({'status':'completed' if ok else 'not_completed',**FLAGS}))
    return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
