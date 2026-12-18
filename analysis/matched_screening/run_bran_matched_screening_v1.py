"""Readout diagnostic on fixed existing BRAN states. Library output is silenced while patient data are processed."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
from bran_clinical_dictionary_binding_v1 import _quiet
from run_bran_source_linkage_audit_v1 import sha, exclusive_json
import bran_september_push_io_v1 as io
import run_bran_overnight_diagnostic_v1 as base
import run_bran_anchor_ablation_v2 as lineage
import bran_external_cbc_evaluation_v1 as ev

ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT/'BRAN_MATCHED_SCREENING_PROTOCOL_V1.json'
OUT = ROOT/'BRAN_MATCHED_SCREENING_V1'
FAMILIES = ('logistic','mlp','extra_trees')
ARMS = ('raw_clinical','raw_retinal','raw_concat','bran_clinical','bran_retinal','bran_both','late_average')
CONTRASTS = (('bran_both','raw_clinical'),('bran_both','bran_clinical'),('bran_both','bran_retinal'),
             ('bran_both','raw_concat'),('raw_concat','raw_clinical'),('late_average','raw_clinical'))
PARAMETERS = {'families': list(FAMILIES), 'arms': list(ARMS), 'outer_folds': 5, 'seed': 92381,
    'logistic_C_grid':[.01,.1,1.,10.], 'logistic_max_iter':5000,
    'MLP':'hidden32 alpha.01 fixed budget300 no early stopping; finite fits retained with iteration-cap flag, not claimed converged',
    'ExtraTrees':'128 trees depth6 leaf10 max_features.7 threads2',
    'readout_selection':'logistic mean inner-fold AUROC; MLP and trees fixed recipe; no cross-family selection on outer results',
    'late_fusion':'fixed equal probability average of same-family raw clinical and raw retinal heads',
    'representation':'frozen label-free V2 control; outer-train normalizers replayed; age appended in every arm',
    'inner_limitation':'pretrained label-free representation and initial input normalization are fixed from all outer-training participants; readout scaling/selection is inner-split only',
    'bootstrap_draws':1000,'bootstrap_seed':91501,'minimum_release_support':20,
    'scope':'adaptive internal recorded-condition discrimination; no incident or external-validation claim',
    'failure_policy':'retain unavailable endpoint/family; no partial-panel macro; never replace failed family with another',
    'automatic_promotion':False,'clinical_use_permitted':False,'patient_level_output_permitted':False}
CODE = ('run_bran_matched_screening_v1.py','bran_september_push_io_v1.py',
        'bran_matched_screening_kernel_v1.py','test_bran_matched_screening_kernel_v1.py',
        'test_run_bran_matched_screening_v1.py','audit_bran_external_cbc_comparison_v1.py')


def prepare():
    return {'schema':'bran-matched-screening-protocol-v1','status':'frozen_before_execution',
        'parameters':PARAMETERS,'source':io.source_receipt(),'code_sha256':io.code_closure(CODE),'runtime':io.runtime()}


def validate_protocol(p):
    if p != prepare():
        raise ValueError('frozen_protocol_changed')


def metric(point, draws):
    return {'auroc':float(point),'ci95':ev._ci(draws)}


def summarize(predictions, labels, observed, folds, names):
    counts = ev.paired_counts(folds, draws=1000, seed=91501)
    result = {}
    for family in FAMILIES:
        endpoints, means, draws_by_arm = {}, {a:[] for a in ARMS}, {a:[] for a in ARMS}
        for name in names:
            y, o = np.asarray(labels[name]), np.asarray(observed[name],bool)
            supported = np.sum(o & (y==1)) >= 20 and np.sum(o & (y==0)) >= 20
            if not supported or any(not np.isfinite(predictions[family][name][a][o]).all() for a in ARMS):
                endpoints[name] = {'status':'unavailable_complete_comparison'}
                continue
            points, draws = {}, {}
            for arm in ARMS:
                p = predictions[family][name][arm]
                points[arm] = base.fold_weighted_auc(y,p,o,folds)
                draws[arm] = base._weighted_auc_draws(y,p,o,folds,counts)
                means[arm].append(points[arm]); draws_by_arm[arm].append(draws[arm])
            endpoints[name] = {'status':'complete','arms':{a:metric(points[a],draws[a]) for a in ARMS},
                'paired_deltas':{a+'-'+b:{'auroc_delta':points[a]-points[b],'ci95':ev._ci(draws[a]-draws[b])} for a,b in CONTRASTS}}
        complete = all(x['status']=='complete' for x in endpoints.values())
        macro = None
        if complete:
            pts = {a:float(np.mean(means[a])) for a in ARMS}
            ds = {a:np.mean(draws_by_arm[a],axis=0) for a in ARMS}
            macro = {'arms':{a:metric(pts[a],ds[a]) for a in ARMS},
                'paired_deltas':{a+'-'+b:{'auroc_delta':pts[a]-pts[b],'ci95':ev._ci(ds[a]-ds[b])} for a,b in CONTRASTS}}
        result[family] = {'complete_panel':complete,'endpoints':endpoints,'macro':macro}
    return result


def validate_metrics(d, names):
    def finite(x):
        return type(x) in (float,int) and math.isfinite(x)
    def entries(x):
        if set(x)!={'arms','paired_deltas'} or set(x['arms'])!=set(ARMS) or set(x['paired_deltas'])!={a+'-'+b for a,b in CONTRASTS}:
            raise ValueError('aggregate_keys_invalid')
        for a in x['arms'].values():
            if set(a)!={'auroc','ci95'} or not finite(a['auroc']) or not 0<=a['auroc']<=1:
                raise ValueError('aggregate_metric_invalid')
            check_ci(a['ci95'],0,1)
        for a in x['paired_deltas'].values():
            if set(a)!={'auroc_delta','ci95'} or not finite(a['auroc_delta']) or not -1<=a['auroc_delta']<=1:
                raise ValueError('aggregate_delta_invalid')
            check_ci(a['ci95'],-1,1)
    def check_ci(x,lo,hi):
        if not isinstance(x,list) or len(x)!=2 or not all(finite(v) for v in x) or not lo<=x[0]<=x[1]<=hi:
            raise ValueError('aggregate_interval_invalid')
    if set(d)!=set(FAMILIES):
        raise ValueError('aggregate_families_invalid')
    for family in d.values():
        if set(family)!={'complete_panel','endpoints','macro'} or type(family['complete_panel']) is not bool or set(family['endpoints'])!=set(names):
            raise ValueError('aggregate_panel_invalid')
        for item in family['endpoints'].values():
            if item=={'status':'unavailable_complete_comparison'}:
                continue
            if set(item)!={'status','arms','paired_deltas'} or item['status']!='complete':
                raise ValueError('aggregate_endpoint_invalid')
            entries({k:v for k,v in item.items() if k!='status'})
        complete=all(x['status']=='complete' for x in family['endpoints'].values())
        if family['complete_panel']!=complete or (not complete and family['macro'] is not None):
            raise ValueError('partial_macro_prohibited')
        if complete: entries(family['macro'])


def validate_result(a,p):
    if set(a)!={'schema','status','paired_people','recorded_conditions','results','diagnostics','patient_level_output_emitted','automatic_promotion','official_test_used','adaptive_development'}:
        raise ValueError('aggregate_schema_invalid')
    if a['schema']!='bran-matched-screening-aggregate-v1' or a['status']!='completed' or a['paired_people']!=1928 or a['recorded_conditions']!=26:
        raise ValueError('aggregate_identity_invalid')
    if a['adaptive_development'] is not True or any(a[k] is not False for k in ('patient_level_output_emitted','automatic_promotion','official_test_used')):
        raise ValueError('aggregate_privacy_invalid')
    if set(a['diagnostics'])!=set(FAMILIES): raise ValueError('diagnostic_family_invalid')
    for d in a['diagnostics'].values():
        if set(d)!={'completed_fits','failed_fits','iteration_budget_exhausted_fits'} or any(type(v) is not int or v<0 for v in d.values()):
            raise ValueError('diagnostic_schema_invalid')
    validate_metrics(a['results'],p['source']['endpoint_names'])


def run(p):
    from bran_matched_screening_kernel_v1 import fit_predict, late_fusion_average
    ctx, folds, c0, cm0, eligible, r0, rm, ages, names = io.load_context()
    endpoints = p['source']['endpoint_names']
    pred = {f:{e:{a:np.full(len(folds),np.nan) for a in ARMS} for e in endpoints} for f in FAMILIES}
    diag = {f:{'completed_fits':0,'failed_fits':0,'iteration_budget_exhausted_fits':0} for f in FAMILIES}
    for fold in range(5):
        tr,te=np.flatnonzero(folds!=fold),np.flatnonzero(folds==fold)
        transform=base.FoldTransform(c0,cm0,eligible,r0,rm,ages,tr)
        c,cm,r,age=transform.apply(c0,cm0,eligible,r0,rm,ages)
        model=io.load_control(fold,transform,p['source'])
        arms={'raw_clinical':np.c_[c,cm,age],'raw_retinal':np.c_[r,rm,age],'raw_concat':np.c_[c,cm,r,rm,age]}
        for route,z in lineage._state_routes(model,c,cm,r,rm,age).items():
            arms['bran_'+route]=np.c_[z,age]
        inner,h=base._inner_context(ctx,tr,fold)
        if h!=p['source']['authentication']['inner_fold_sha256'][fold]:
            raise ValueError('inner_identity_changed')
        full_inner=np.full(len(folds),-1,int);full_inner[tr]=inner
        for family in FAMILIES:
            base._atomic_progress(OUT/'progress.json','matched_'+family,fold)
            for e in endpoints:
                for arm in ARMS[:-1]:
                    try:
                        values,fit_diag = fit_predict(arms[arm],ctx['labels_by_source'][e],ctx['observed_by_source'][e],tr,te,full_inner,family=family,seed=92381+fold)
                        pred[family][e][arm][te]=values
                        diag[family]['completed_fits']+=1
                        diag[family]['iteration_budget_exhausted_fits']+=int(fit_diag['iteration_budget_exhausted'])
                    except ValueError as error:
                        if str(error)!='matched screening kernel family failure': raise
                        diag[family]['failed_fits']+=1
                pc,pr=pred[family][e]['raw_clinical'][te],pred[family][e]['raw_retinal'][te]
                if np.isfinite(pc).all() and np.isfinite(pr).all():
                    pred[family][e]['late_average'][te]=late_fusion_average(pc,pr)
    base._atomic_progress(OUT/'progress.json','paired_uncertainty')
    results=summarize(pred,ctx['labels_by_source'],ctx['observed_by_source'],folds,endpoints)
    return {'schema':'bran-matched-screening-aggregate-v1','status':'completed','paired_people':1928,
            'recorded_conditions':26,'results':results,'diagnostics':diag,'patient_level_output_emitted':False,
            'automatic_promotion':False,'official_test_used':False,'adaptive_development':True}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--run',action='store_true');parser.add_argument('--protocol-sha256');args=parser.parse_args()
    if args.prepare==args.run: parser.error('choose_one_operation')
    ok=False;owned=False;phase='protocol';start=time.monotonic()
    with _quiet():
        try:
            if args.prepare: exclusive_json(PROTOCOL,prepare());ok=True
            else:
                if not args.protocol_sha256 or sha(PROTOCOL)!=args.protocol_sha256: raise ValueError('protocol_sha_mismatch')
                p=json.loads(PROTOCOL.read_text());validate_protocol(p)
                OUT.mkdir();owned=True;phase='matched_screening';a=run(p)
                phase='terminal_validation';validate_protocol(p);validate_result(a,p)
                exclusive_json(OUT/'aggregate.json',a)
                exclusive_json(OUT/'manifest.json',{'protocol_sha256':sha(PROTOCOL),'aggregate_sha256':sha(OUT/'aggregate.json'),
                    'elapsed_seconds':round(time.monotonic()-start,1),'patient_level_output_emitted':False})
                base._atomic_completed(OUT/'progress.json');ok=True
        except Exception as e:
            if owned: exclusive_json(OUT/'failure.json',{'status':'execution_failed','phase':phase,
                'error_class':type(e).__name__ if type(e) in (ValueError,TypeError,KeyError,RuntimeError,OSError,ImportError) else 'other_execution_error',
                'patient_level_output_emitted':False})
    print(json.dumps({'status':('protocol_prepared' if args.prepare else 'matched_screening_completed') if ok else 'execution_failed','patient_level_output_emitted':False}))
    return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
