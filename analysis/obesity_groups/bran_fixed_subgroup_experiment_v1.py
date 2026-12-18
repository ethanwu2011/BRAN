"""Follow-up of the fixed subgroup candidates, run under a lock with hash-bound sources.

Local arrays are never serialized.
"""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import bran_other_disease_panel_experiment_v1 as prior
import bran_fixed_subgroup_evaluation_v1 as evaluator

ROOT=Path(__file__).resolve().parent
SCHEMA='bran-fixed-subgroup-validation-v1'
PROTOCOL='BRAN_FIXED_SUBGROUP_VALIDATION_PROTOCOL_V1.json'
OUTDIR='validation_results/BRAN_FIXED_SUBGROUP_VALIDATION_V1'
PATHS={k:OUTDIR+'/'+v for k,v in {'success':'SUCCESS.json','failure':'FAILURE.json','progress':'progress.json','lock':'run.lock'}.items()}
PRIOR_PROTOCOL_SHA='b81d0f7d4f81b773f43dfe88b8b6df5c3e5cfcbf9a1811796b9fdbddeb83c65d'
PRIOR_SUCCESS_SHA='051cefe58810dc1bec789d8e6e9b3617375e049f2c6628fa27f25b7660b1816d'
NEW_FILES={prior.PROTOCOL,'BRAN_CANDIDATE_SUBGROUP_VALIDATION_PROPOSAL_V1.md','BRAN_FIXED_SUBGROUP_VALIDATION_DESIGN_V1.md',
    'bran_subgroup_utility_kernel_v1.py','test_bran_subgroup_utility_kernel_v1.py',
    'bran_fixed_subgroup_evaluation_v1.py','test_bran_fixed_subgroup_evaluation_v1.py',
    'bran_fixed_subgroup_experiment_v1.py','test_bran_fixed_subgroup_experiment_v1.py'}
PARAMETERS=evaluator.PARAMETERS
PRIVACY={'patient_processing_local_only':True,'patient_rows_ids_targets_predictions_states_assignments_weights_draws_serialized':False,
    'exact_group_or_target_counts_serialized':False,'site_labels_or_small_cross_cells_serialized':False,
    'raw_cgm_traces_loaded':False,'novel_subtypes_or_external_validation_claimed':False,'default_promotion':False}
SCOPE={'canonical_patient_count':1928,'locked_candidate_cohorts':2,'authenticated_screening_sources':26,'official_test_loaded':False}
PHASES={'protocol','validated','context','manifest','training','locked_replay','heads','writing','completed'}
require=prior.require; exact_keys=prior.exact_keys; sha=prior.sha; write_x=prior.write_x; base=prior.base
target_io=prior.target_io

def _prior(root):
    require(sha(root/prior.PROTOCOL)==PRIOR_PROTOCOL_SHA and sha(root/prior.PATHS['success'])==PRIOR_SUCCESS_SHA)
    p=prior.validate_protocol(root); a=prior.audit(root)
    require(len(p['expected_hashes'])==139 and a['status']=='authenticated_success' and a['artifact_sha256']==PRIOR_SUCCESS_SHA)
    r=json.loads((root/prior.PATHS['success']).read_text()); require(prior.validate_report(r,p,PRIOR_PROTOCOL_SHA))
    return p,r

def _names(p):
    names=set(p['expected_hashes']); require(len(names)==139 and not names&NEW_FILES); return names|NEW_FILES

def metadata(): return {k:prior.candidate_metadata()[k] for k in evaluator.CODES}

def freeze(root=ROOT):
    root=Path(root); require(not(root/PROTOCOL).exists() and not any((root/v).exists() for v in PATHS.values()))
    old,_=_prior(root); names=_names(old)
    p={'schema':SCHEMA,'status':'frozen_before_execution','created_utc':datetime.now(timezone.utc).isoformat(),
        'paths':PATHS,'parameters':PARAMETERS,'candidate_metadata':metadata(),'scope':SCOPE,
        'target_contract':target_io.TARGET_CONTRACT,'privacy':PRIVACY,
        **{k:old[k] for k in ('authentication','data_roots','manifest_hashes','runtime')},
        'prior_protocol_sha256':PRIOR_PROTOCOL_SHA,'prior_success_sha256':PRIOR_SUCCESS_SHA,
        'expected_hashes':{n:sha(root/n) for n in sorted(names)}}
    write_x(root/PROTOCOL,p); validate_protocol(root)
    return {'status':'frozen','protocol_sha256':sha(root/PROTOCOL),'components':len(names)}

def validate_protocol(root=ROOT):
    root=Path(root); old,_=_prior(root); p=json.loads((root/PROTOCOL).read_text())
    exact_keys(p,{'schema','status','created_utc','paths','parameters','candidate_metadata','scope','target_contract','privacy',
        'authentication','data_roots','manifest_hashes','runtime','prior_protocol_sha256','prior_success_sha256','expected_hashes'})
    require(p['schema']==SCHEMA and p['status']=='frozen_before_execution' and p['paths']==PATHS and p['parameters']==PARAMETERS
        and p['candidate_metadata']==metadata() and p['target_contract']==target_io.TARGET_CONTRACT and p['privacy']==PRIVACY
        and p['scope']==SCOPE and p['prior_protocol_sha256']==PRIOR_PROTOCOL_SHA and p['prior_success_sha256']==PRIOR_SUCCESS_SHA
        and all(p[k]==old[k] for k in ('authentication','data_roots','manifest_hashes','runtime')))
    exact_keys(p['expected_hashes'],_names(old))
    for name,digest in p['expected_hashes'].items():
        require((root/name).resolve().parent==root.resolve() and type(digest)is str and len(digest)==64 and sha(root/name)==digest)
    return p

def progress(path,phase):
    require(phase in PHASES)
    temp=path.with_name('progress.tmp'); temp.write_text(json.dumps({'status':'completed' if phase=='completed' else 'running','phase':phase})+'\n')
    os.replace(temp,path)

def validate_report(r,p,digest):
    exact_keys(r,{'schema','status','protocol_sha256','code_hashes','source_hashes','support_receipt_sha256','fold_hashes',
        'manifest_hashes','runtime','parameters','candidate_metadata','target_contract','privacy','scope',
        'prior_protocol_sha256','prior_success_sha256','result'})
    a=p['authentication']
    require(r['schema']==SCHEMA and r['status']=='completed_fixed_subgroup_validation' and r['protocol_sha256']==digest
        and r['code_hashes']==p['expected_hashes'] and r['source_hashes']==a['canonical_source_hashes']
        and r['support_receipt_sha256']==a['support_receipt_sha256']
        and r['fold_hashes']=={'outer':a['outer_fold_sha256'],'inner':a['inner_fold_sha256']}
        and r['manifest_hashes']==p['manifest_hashes'] and r['runtime']==p['runtime'] and r['parameters']==PARAMETERS
        and r['candidate_metadata']==metadata() and r['target_contract']==target_io.TARGET_CONTRACT
        and r['privacy']==PRIVACY and r['scope']==SCOPE and r['prior_protocol_sha256']==PRIOR_PROTOCOL_SHA
        and r['prior_success_sha256']==PRIOR_SUCCESS_SHA)
    evaluator.validate_result(r['result'])

def run(root=ROOT):
    root=Path(root); p={}; fd=None; quiet=None; phase='protocol'; paths={k:root/v for k,v in PATHS.items()}
    try:
        p=validate_protocol(root); _,baseline=_prior(root)
        require(not any(paths[k].exists() for k in ('success','failure','progress')))
        for lock in root.glob('validation_results/BRAN_*/run.lock'): require(lock.parent.name=='BRAN_NAMED_FM_V1_ATTEMPT2')
        fd=base._acquire_lock(paths['lock']); progress(paths['progress'],'validated')
        quiet=base._quiet_sensitive_block(); quiet.__enter__()
        phase='context'; progress(paths['progress'],phase); context,outer,ids,all_members=prior._context(root,p)
        memberships={k:all_members[k] for k in evaluator.CODES}
        phase='manifest'; progress(paths['progress'],phase); source=prior.prior._target_path(p)
        require(sha(source)==p['manifest_hashes']['cgm'])
        with source.open('r',encoding='utf-8',newline='') as handle: targets=target_io.parse_manifest(handle)
        y,observed=target_io.align(targets,ids); require(sha(source)==p['manifest_hashes']['cgm'])
        import run_bran_anchor_ablation_v2 as paired
        c,cm,eligible,r,rm,names=paired._actual_arrays(root,context); eligible[:,48:]=False
        def update(value):
            nonlocal phase
            require(value in {'training','locked_replay','heads'}); phase=value; progress(paths['progress'],phase)
        raw=context['raw_cohort']
        result=evaluator.evaluate(c,cm,eligible,r,rm,names,np.asarray(raw.ages),outer,ids,memberships,
            tuple(raw.site_ids),y,observed,baseline['result'],progress=update)
        a=p['authentication']; report={'schema':SCHEMA,'status':'completed_fixed_subgroup_validation','protocol_sha256':sha(root/PROTOCOL),
            'code_hashes':p['expected_hashes'],'source_hashes':a['canonical_source_hashes'],
            'support_receipt_sha256':a['support_receipt_sha256'],'fold_hashes':{'outer':a['outer_fold_sha256'],'inner':a['inner_fold_sha256']},
            'manifest_hashes':p['manifest_hashes'],'runtime':p['runtime'],'parameters':PARAMETERS,
            'candidate_metadata':metadata(),'target_contract':target_io.TARGET_CONTRACT,'privacy':PRIVACY,'scope':SCOPE,
            'prior_protocol_sha256':PRIOR_PROTOCOL_SHA,'prior_success_sha256':PRIOR_SUCCESS_SHA,'result':result}
        phase='writing'; p=validate_protocol(root); require(sha(source)==p['manifest_hashes']['cgm'])
        validate_report(report,p,sha(root/PROTOCOL)); write_x(paths['success'],report); progress(paths['progress'],'completed')
        return {'status':'completed_fixed_subgroup_validation','artifact_sha256':sha(paths['success'])}
    except Exception as error:
        frames=[{'file':Path(f.filename).name,'line':f.lineno} for f in traceback.extract_tb(error.__traceback__)
            if Path(f.filename).resolve().parent==root.resolve() and Path(f.filename).name in p.get('expected_hashes',{})][:8]
        failure={'schema':SCHEMA,'status':'failed','phase':phase,'error_class':type(error).__name__,
            'bound_code_frames':frames,'exception_text_serialized':False,'patient_content_serialized':False}
        if fd is not None and not paths['success'].exists() and not paths['failure'].exists(): write_x(paths['failure'],failure)
        return {'status':'execution_failed','phase':phase,'error_class':type(error).__name__,'contents_emitted':False}
    finally:
        if quiet is not None: quiet.__exit__(None,None,None)
        if fd is not None:
            os.close(fd)
            try: paths['lock'].unlink()
            except FileNotFoundError: pass

def audit(root=ROOT):
    root=Path(root); p=validate_protocol(root); paths={k:root/v for k,v in PATHS.items()}
    require(not(paths['success'].exists() and paths['failure'].exists()))
    if paths['failure'].exists():
        f=json.loads(paths['failure'].read_text()); exact_keys(f,{'schema','status','phase','error_class','bound_code_frames','exception_text_serialized','patient_content_serialized'})
        require(f['schema']==SCHEMA and f['status']=='failed' and f['phase'] in PHASES and f['exception_text_serialized'] is False
            and f['patient_content_serialized'] is False and type(f['error_class'])is str and f['error_class'].isidentifier()
            and type(f['bound_code_frames'])is list and len(f['bound_code_frames'])<=8)
        for frame in f['bound_code_frames']:
            exact_keys(frame,{'file','line'}); require(frame['file'] in p['expected_hashes'] and type(frame['line'])is int and 0<frame['line']<100000)
        return {'status':'authenticated_execution_failure','artifact_sha256':sha(paths['failure']),
            'phase':f['phase'],'error_class':f['error_class'],'bound_code_frames':f['bound_code_frames']}
    if paths['success'].exists():
        r=json.loads(paths['success'].read_text()); validate_report(r,p,sha(root/PROTOCOL))
        return {'status':'authenticated_success','artifact_sha256':sha(paths['success']),'protocol_sha256':sha(root/PROTOCOL),
            'components':len(p['expected_hashes']),'scope':r['scope'],'result':r['result'],'privacy':r['privacy'],'folds_authenticated':True}
    out={'status':'no_terminal_artifact','lock_exists':paths['lock'].exists()}
    if paths['progress'].exists():
        q=json.loads(paths['progress'].read_text()); exact_keys(q,{'status','phase'})
        require(q['status'] in {'running','completed'} and q['phase'] in PHASES); out['progress']=q
    return out

if __name__=='__main__':
    try: print(json.dumps({'freeze':freeze,'run':run,'audit':audit}[sys.argv[1]](),sort_keys=True,allow_nan=False))
    except Exception as error:
        print(json.dumps({'status':'blocked_without_disclosure','error_class':type(error).__name__,'contents_emitted':False})); raise SystemExit(1)
