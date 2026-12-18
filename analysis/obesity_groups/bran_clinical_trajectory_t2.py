"""Numerical rules for observed follow-up in the T2 trajectory analysis. No source I/O."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import t as student_t

ERROR='bran_trajectory_t2_contract_failed'
BOOTSTRAPS=1000
CONTRASTS={
    'state_minus_context':('context_state','context'),
    'bran_groups_minus_context':('context_bran','context'),
    'bran_groups_minus_raw_groups':('context_bran','context_raw'),
    'state_bran_groups_minus_state':('context_state_bran','context_state'),
    'raw_groups_minus_context':('context_raw','context'),
}


def require(ok):
    if not ok: raise ValueError(ERROR) from None


def coarse(n):
    n=int(n)
    return n//20*20 if n>=20 else None


def holm(values):
    p=np.asarray(values,dtype=float)
    require(p.ndim==1 and np.isfinite(p).all() and ((p>=0)&(p<=1)).all())
    order=np.argsort(p,kind='stable'); out=np.ones(len(p))
    out[order]=np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    return out.tolist()


def summary(y,p):
    error=p-y
    require(len(y)>=20 and np.isfinite(error).all())
    return {'mae':float(np.mean(np.abs(error))),'rmse':float(np.sqrt(np.mean(error**2))),
            'bias_prediction_minus_observed':float(np.mean(error))}


def bootstrap_means(x,seed,draws=BOOTSTRAPS):
    require(x.ndim==2 and len(x)>=20 and np.isfinite(x).all() and draws>=10)
    rng=np.random.default_rng(seed); result=np.empty((draws,x.shape[1]))
    for start in range(0,draws,20):
        stop=min(start+20,draws)
        ids=rng.integers(0,len(x),size=(stop-start,len(x)))
        result[start:stop]=x[ids].mean(axis=1)
    return result


def contrast(error_difference,draws):
    point=float(np.mean(error_difference))
    ci=np.quantile(draws,[.025,.975]).tolist()
    p=float((1+np.sum(np.abs(draws-point)>=abs(point)))/(len(draws)+1))
    se=float(np.std(error_difference,ddof=1)/np.sqrt(len(error_difference)))
    pt=float(2*student_t.sf(abs(point)/se,len(error_difference)-1)) if se>0 else (1. if point==0 else 0.)
    return {'status':'available','mae_reduction':point,'ci95':ci,'p_centered_bootstrap':p,'p_paired_t':pt,
            'valid_bootstraps':len(draws)}


def designs(context,state,roles,groups,known):
    train=(roles==0)&known; test=(roles==2)&known
    require(context.ndim==2 and state.ndim==2 and len(context)==len(state)==len(roles)
            and context.shape[1]>0 and state.shape[1]>0
            and np.isfinite(context).all() and np.isfinite(state).all()
            and np.isin(roles,(0,1,2)).all())
    base=np.array(context,dtype=float,copy=True); z=np.array(state,dtype=float,copy=True)
    data={'context':base,'context_state':np.column_stack((base,z))}
    statuses={}
    for branch in ('bran','raw'):
        item=groups.get(branch)
        if item is None:
            statuses[branch]='not_run_original_structure_gate_failed'; continue
        labels,k=item
        require(labels.shape==roles.shape and labels.dtype.kind in 'iu'
                and type(k) is int and 2<=k<=6 and ((labels>=0)&(labels<k)).all())
        if any(np.bincount(labels[mask],minlength=k).min()<20 for mask in (train,test)):
            statuses[branch]='not_run_endpoint_group_support'; continue
        one=np.eye(k)[labels][:,1:]
        data['context_'+branch]=np.column_stack((base,one))
        if branch=='bran': data['context_state_bran']=np.column_stack((base,z,one))
        statuses[branch]='admitted'
    return data,statuses


def group_profiles(groups,statuses,roles,known,baseline,target,residual,counts,seed,draws):
    result={}; test=roles==2
    for branch in ('bran','raw'):
        if statuses[branch]!='admitted':
            result[branch]={'status':statuses[branch]}; continue
        labels,k=groups[branch]
        observed=[int(np.sum(test&known&(labels==g))) for g in range(k)]
        absent=[int(np.sum(test&~known&(labels==g))) for g in range(k)]
        available=min(observed+absent)>=20
        rows=[]
        for g in range(k):
            mask=test&known&(labels==g)
            values=np.column_stack((baseline[mask],target[mask],residual[mask],counts[mask]))
            means=values.mean(axis=0); bs=bootstrap_means(values,seed+g,draws)
            rows.append({'group':g,'observed_people_lower_bound_20':coarse(mask.sum()),
                'baseline_mean':float(means[0]),'change_mean':float(means[1]),
                'clinical_residual_mean':float(means[2]),
                'clinical_residual_ci95_descriptive':np.quantile(bs[:,2],[.025,.975]).tolist(),
                'followup_test_count_mean':float(means[3])})
        result[branch]={'status':'descriptive_only','groups':rows,
            'availability':{'status':'released','observed_lower_bounds_20':list(map(coarse,observed)),
                'unobserved_lower_bounds_20':list(map(coarse,absent))} if available else
                {'status':'suppressed_entire_availability_table'}}
    return result


def analyze(context,state,roles,groups,baseline,target,counts,full_window,seed,draws=BOOTSTRAPS):
    n=len(roles)
    require(all(np.asarray(a).shape==(n,) for a in (baseline,target,counts,full_window)))
    require(full_window.dtype==bool and np.isfinite(counts).all() and (counts>=0).all())
    known=np.isfinite(baseline)&np.isfinite(target)&(counts>0)
    train=(roles==0)&known; test=(roles==2)&known
    if known.sum()<400 or train.sum()<80 or test.sum()<40:
        return {'status':'unsupported_endpoint','patient_level_output_emitted':False},{}
    matrices,statuses=designs(context,state,roles,groups,known)
    predictions={}; objects={}; arms={}
    for name,x in matrices.items():
        scaler=StandardScaler().fit(x[roles==0])
        xx=scaler.transform(x)
        model=Ridge(alpha=1.,solver='cholesky').fit(xx[train],target[train])
        p=np.asarray(model.predict(xx[test]),dtype=float)
        arms[name]=summary(target[test],p)
        predictions[name]=p
        objects[name]={'scaler':scaler,'model':model,'test_predictions':p,'test_mask':test.copy()}
    names=list(arms)
    errors=np.column_stack([np.abs(predictions[name]-target[test]) for name in names])
    boot=bootstrap_means(errors,seed,draws)
    for j,name in enumerate(names):arms[name]['mae_ci95']=np.quantile(boot[:,j],[.025,.975]).tolist()
    contrasts={}
    for name,(added,control) in CONTRASTS.items():
        if added not in arms or control not in arms:
            contrasts[name]={'status':'not_available'};continue
        i,j=names.index(added),names.index(control)
        contrasts[name]=contrast(errors[:,j]-errors[:,i],boot[:,j]-boot[:,i])
    residual=np.full(n,np.nan); residual[test]=target[test]-predictions['context']
    profiles=group_profiles(groups,statuses,roles,known,baseline,target,residual,counts,seed+100,draws)
    full=full_window[test]
    sensitivity=({'status':'released','people_lower_bound_20':coarse(full.sum()),
        'arms':{name:summary(target[test][full],p[full]) for name,p in predictions.items()}}
        if full.sum()>=40 else {'status':'suppressed_full_window_support'})
    report={'status':'evaluated','patient_level_output_emitted':False,
        'support':{'known_lower_bound_20':coarse(known.sum()),'fit_lower_bound_20':coarse(train.sum()),
            'test_lower_bound_20':coarse(test.sum())},'group_status':statuses,
        'arms':arms,'contrasts':contrasts,'profiles':profiles,'full_window_sensitivity':sensitivity}
    return report,objects


def replay(context,state,roles,groups,baseline,target,counts,objects):
    known=np.isfinite(baseline)&np.isfinite(target)&(counts>0)
    matrices,_=designs(context,state,roles,groups,known)
    require(set(objects)==set(matrices))
    test=(roles==2)&known
    for name,saved in objects.items():
        require(np.array_equal(test,saved['test_mask']))
        p=saved['model'].predict(saved['scaler'].transform(matrices[name])[test])
        require(np.array_equal(p,saved['test_predictions']))
    return True
