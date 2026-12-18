"""Count-free diagnostic of the phenotype input format, bound to the source hashes.

No phenotype estimates or fitted models.
"""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np
import bran_independent_phenotype_preflight_v1 as prior
import bran_phenotype_contract_stages_v1 as io

ROOT=Path(__file__).resolve().parent
PROTOCOL='BRAN_PHENOTYPE_COMPATIBILITY_DIAGNOSTIC_PROTOCOL_V1.json'
SCHEMA='bran-phenotype-contract-diagnostic-v1'
OUTDIR='validation_results/BRAN_PHENOTYPE_COMPATIBILITY_DIAGNOSTIC_V1'
PATHS={k:OUTDIR+'/'+v for k,v in {'success':'SUCCESS.json','failure':'FAILURE.json','progress':'progress.json','lock':'run.lock'}.items()}
PRIOR_PROTOCOL_SHA='58d742a4c00219efce99b03f4ae8c64223afbe355ca4e0d0448274870d06e179'
PRIOR_SUCCESS_SHA='094d80da2e66f538d0487bcd893c9654e0b59d273d4973a9df24027d68a0d77d'
NEW_FILES={prior.PROTOCOL,'BRAN_PHENOTYPE_COMPATIBILITY_DIAGNOSTIC_PLAN_V1.md',
    'BRAN_PHENOTYPE_COMPATIBILITY_DIAGNOSTIC_DESIGN_V1.md',
    'bran_cgm_contract_stages_v1.py','test_bran_cgm_contract_stages_v1.py',
    'bran_phenotype_contract_stages_v1.py','test_bran_phenotype_contract_stages_v1.py',
    'bran_phenotype_contract_diagnostic_v1.py','test_bran_phenotype_contract_diagnostic_v1.py'}
PRIVACY={'patient_processing_local_only':True,'patient_rows_ids_values_times_paths_masks_serialized':False,
    'exact_counts_proportions_small_cells_or_per_person_reasons_serialized':False,
    'outcome_metrics_computed':False,'models_fitted':0,'unknown_source_strings_serialized':False}
PHASES={'protocol','validated','context','raw_source_binding','vision','cgm','reauthentication','completed'}
require=prior.require; sha=prior.sha; write_x=prior.write_x; exact=prior.exact; base=prior.base

def _prior(root):
    require(sha(root/prior.PROTOCOL)==PRIOR_PROTOCOL_SHA and sha(root/prior.PATHS['success'])==PRIOR_SUCCESS_SHA)
    p=prior.validate_protocol(root); a=prior.audit(root)
    require(len(p['expected_hashes'])==155 and a['status']=='authenticated_success' and a['artifact_sha256']==PRIOR_SUCCESS_SHA)
    r=json.loads((root/prior.PATHS['success']).read_text())
    return p,r['raw_cgm_joint_snapshot_sha256']

def _names(p):
    names=set(p['expected_hashes']); require(len(names)==155 and not names&NEW_FILES); return names|NEW_FILES

def _no_competing_job(root):
    for lock in root.glob('validation_results/BRAN_*/run.lock'):
        require(lock.parent.name=='BRAN_NAMED_FM_V1_ATTEMPT2')

def freeze(root=ROOT):
    root=Path(root); require(not(root/PROTOCOL).exists() and not any((root/v).exists() for v in PATHS.values()))
    old,snapshot=_prior(root); _no_competing_job(root); names=_names(old)
    p={'schema':SCHEMA,'status':'frozen_before_execution','created_utc':datetime.now(timezone.utc).isoformat(),
        'paths':PATHS,'parameters':io.PARAMETERS,'privacy':PRIVACY,
        **{k:old[k] for k in ('authentication','data_roots','manifest_hashes','runtime','measurement_sha256')},
        'prior_raw_cgm_joint_snapshot_sha256':snapshot,
        'prior_protocol_sha256':PRIOR_PROTOCOL_SHA,'prior_success_sha256':PRIOR_SUCCESS_SHA,
        'expected_hashes':{n:sha(root/n) for n in sorted(names)}}
    write_x(root/PROTOCOL,p); validate_protocol(root)
    return {'status':'frozen','protocol_sha256':sha(root/PROTOCOL),'components':len(names)}

def validate_protocol(root=ROOT):
    root=Path(root); old,snapshot=_prior(root); p=json.loads((root/PROTOCOL).read_text())
    exact(p,{'schema','status','created_utc','paths','parameters','privacy','authentication','data_roots','manifest_hashes',
        'runtime','measurement_sha256','prior_raw_cgm_joint_snapshot_sha256','prior_protocol_sha256','prior_success_sha256','expected_hashes'})
    require(p['schema']==SCHEMA and p['status']=='frozen_before_execution' and p['paths']==PATHS
        and p['parameters']==io.PARAMETERS and p['privacy']==PRIVACY and p['prior_protocol_sha256']==PRIOR_PROTOCOL_SHA
        and p['prior_success_sha256']==PRIOR_SUCCESS_SHA and p['prior_raw_cgm_joint_snapshot_sha256']==snapshot
        and all(p[k]==old[k] for k in ('authentication','data_roots','manifest_hashes','runtime','measurement_sha256')))
    exact(p['expected_hashes'],_names(old))
    for name,digest in p['expected_hashes'].items():
        require((root/name).resolve().parent==root.resolve() and prior.valid_sha(digest) and sha(root/name)==digest)
    return p

def progress(path,phase):
    require(phase in PHASES); prior.progress(path,phase)

def validate_report(r,p,digest):
    exact(r,{'schema','status','protocol_sha256','code_hashes','source_hashes','support_receipt_sha256','fold_hashes',
        'manifest_hashes','measurement_sha256','raw_cgm_joint_snapshot_sha256','source_snapshots_unchanged','runtime','parameters',
        'privacy','scope','prior_protocol_sha256','prior_success_sha256','result'})
    a=p['authentication']
    require(r['schema']==SCHEMA and r['status']=='completed_phenotype_contract_diagnostic' and r['protocol_sha256']==digest
        and r['code_hashes']==p['expected_hashes'] and r['source_hashes']==a['canonical_source_hashes']
        and r['support_receipt_sha256']==a['support_receipt_sha256']
        and r['fold_hashes']=={'outer':a['outer_fold_sha256'],'inner':a['inner_fold_sha256']}
        and r['manifest_hashes']==p['manifest_hashes'] and r['measurement_sha256']==p['measurement_sha256']
        and r['raw_cgm_joint_snapshot_sha256']==p['prior_raw_cgm_joint_snapshot_sha256']
        and r['source_snapshots_unchanged'] is True and r['runtime']==p['runtime']
        and r['parameters']==io.PARAMETERS and r['privacy']==PRIVACY
        and r['scope']=={'canonical_patient_count':1928,'official_test_loaded':False}
        and r['prior_protocol_sha256']==PRIOR_PROTOCOL_SHA and r['prior_success_sha256']==PRIOR_SUCCESS_SHA)
    io.validate_report(r['result'])

def run(root=ROOT):
    root=Path(root); paths={k:root/v for k,v in PATHS.items()}; p={}; phase='protocol'; fd=None; quiet=None
    try:
        p=validate_protocol(root); require(not any(paths[k].exists() for k in ('success','failure','progress')))
        _no_competing_job(root); fd=base._acquire_lock(paths['lock']); progress(paths['progress'],'validated')
        quiet=base._quiet_sensitive_block(); quiet.__enter__()
        phase='context'; progress(paths['progress'],phase)
        _,outer,ids,_=prior.prior.prior._context(root,p); require(len(ids)==1928 and len(outer)==1928)
        manifest=Path(p['data_roots']['dataset_root'])/'wearable_blood_glucose/manifest.tsv'
        require(prior._measurement_binding(p)==p['measurement_sha256'] and sha(manifest)==p['manifest_hashes']['cgm'])
        phase='raw_source_binding'; progress(paths['progress'],phase)
        raw_paths,fingerprint=prior.raw_snapshot(p,ids)
        require(fingerprint==p['prior_raw_cgm_joint_snapshot_sha256'])
        phase='vision'; progress(paths['progress'],phase)
        vision={f:np.zeros((len(ids),len(io.VISION_STAGES)),bool) for f in io.old.VISION}
        if p['measurement_sha256'] is not None:
            with prior._measurement(p).open('r',encoding='utf-8',newline='') as handle: vision=io.vision_stages(handle,ids)
        phase='cgm'; progress(paths['progress'],phase)
        masks=np.zeros((len(ids),len(io.CGM_STAGES)),bool)
        directory=Path(p['data_roots']['dataset_root'])/'wearable_blood_glucose/continuous_glucose_monitoring/dexcom_g6'
        for i,path in enumerate(raw_paths):
            documented=directory/ids[i]/(ids[i]+'_DEX.json')
            masks[i,0]=documented.is_file()
            masks[i,1]=path is not None
            if path is not None:
                with path.open('r',encoding='utf-8') as handle: masks[i,2:]=io.cgm.cgm_stages(handle,ids[i])
        result=io.support_report(vision,masks)
        phase='reauthentication'; progress(paths['progress'],phase)
        require(prior._measurement_binding(p)==p['measurement_sha256'] and sha(manifest)==p['manifest_hashes']['cgm'])
        _,after=prior.raw_snapshot(p,ids); require(after==fingerprint); p=validate_protocol(root)
        a=p['authentication']; r={'schema':SCHEMA,'status':'completed_phenotype_contract_diagnostic',
            'protocol_sha256':sha(root/PROTOCOL),'code_hashes':p['expected_hashes'],'source_hashes':a['canonical_source_hashes'],
            'support_receipt_sha256':a['support_receipt_sha256'],'fold_hashes':{'outer':a['outer_fold_sha256'],'inner':a['inner_fold_sha256']},
            'manifest_hashes':p['manifest_hashes'],'measurement_sha256':p['measurement_sha256'],
            'raw_cgm_joint_snapshot_sha256':fingerprint,'source_snapshots_unchanged':True,'runtime':p['runtime'],
            'parameters':io.PARAMETERS,'privacy':PRIVACY,'scope':{'canonical_patient_count':1928,'official_test_loaded':False},
            'prior_protocol_sha256':PRIOR_PROTOCOL_SHA,'prior_success_sha256':PRIOR_SUCCESS_SHA,'result':result}
        validate_report(r,p,sha(root/PROTOCOL)); write_x(paths['success'],r); progress(paths['progress'],'completed')
        return {'status':'completed_phenotype_contract_diagnostic','artifact_sha256':sha(paths['success'])}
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
        f=json.loads(paths['failure'].read_text()); exact(f,{'schema','status','phase','error_class','bound_code_frames','exception_text_serialized','patient_content_serialized'})
        require(f['schema']==SCHEMA and f['status']=='failed' and f['phase'] in PHASES and f['exception_text_serialized'] is False
            and f['patient_content_serialized'] is False and type(f['error_class'])is str and f['error_class'].isidentifier()
            and type(f['bound_code_frames'])is list and len(f['bound_code_frames'])<=8)
        for frame in f['bound_code_frames']:
            exact(frame,{'file','line'}); require(frame['file'] in p['expected_hashes'] and type(frame['line'])is int and 0<frame['line']<100000)
        return {'status':'authenticated_execution_failure','artifact_sha256':sha(paths['failure']),
            'phase':f['phase'],'error_class':f['error_class'],'bound_code_frames':f['bound_code_frames']}
    if paths['success'].exists():
        r=json.loads(paths['success'].read_text()); validate_report(r,p,sha(root/PROTOCOL))
        return {'status':'authenticated_success','protocol_sha256':sha(root/PROTOCOL),'artifact_sha256':sha(paths['success']),
            'components':len(p['expected_hashes']),'scope':r['scope'],'result':r['result'],'privacy':r['privacy'],
            'folds_authenticated':True,'prior_raw_snapshot_matched_and_unchanged':True}
    out={'status':'no_terminal_artifact','lock_exists':paths['lock'].exists()}
    if paths['progress'].exists():
        q=json.loads(paths['progress'].read_text()); exact(q,{'status','phase'})
        require(q['status'] in {'running','completed'} and q['phase'] in PHASES); out['progress']=q
    return out

if __name__=='__main__':
    try: print(json.dumps({'freeze':freeze,'run':run,'audit':audit}[sys.argv[1]](),sort_keys=True,allow_nan=False))
    except Exception as error:
        print(json.dumps({'status':'blocked_without_disclosure','error_class':type(error).__name__,'contents_emitted':False})); raise SystemExit(1)
