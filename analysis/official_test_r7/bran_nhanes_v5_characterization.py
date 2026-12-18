"""Fixed readouts and PSU-resampled characterization against independent retinal data.

No file I/O. Predictions and bootstrap replicates stay in memory. The function
returns a checked dictionary of aggregates with minimum cell support.
"""
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from bran_joint_lab_cache_v1 import FIELDS

ERROR='nhanes_v5_characterization_contract_failed'
ARMS=('context','continuous_state','raw_clinical','missingness','state_groups')
FLAGS={'patient_level_output_emitted':False,'clinical_utility_established':False,
       'novel_subtype_claim':False,'encoder_unseen_validation':False,'model_promoted':False}


def require(ok):
    if not ok:raise ValueError(ERROR)


def fill_scale(x,discovery):
    require(x.ndim==2 and not np.isinf(x).any() and discovery.any())
    masks=np.isfinite(x);med=np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        observed=discovery&masks[:,j]
        if observed.any():med[j]=np.median(x[observed,j])
    filled=np.where(masks,x,med);joined=np.column_stack((filled,~masks))
    scaler=StandardScaler().fit(joined[discovery])
    return scaler.transform(joined)


def features(arrays,state,clinical,clinical_mask,discovery,groups=None):
    """Fit transforms on source split0 only. Phenotype never enters the state or raw features."""
    n=len(state);kinds=arrays['age_kind']
    age=np.column_stack((arrays['age_value'],arrays['age_lower'],arrays['age_upper'],
        *(kinds==k for k in range(4))))
    glucose=arrays['values'][:,FIELDS.index('glucose')]
    common=fill_scale(np.column_stack((age,arrays['bmi'],glucose,arrays['cycle'],
        clinical_mask.mean(1))),discovery)
    raw=fill_scale(np.where(clinical_mask,clinical,np.nan),discovery)
    scaling=StandardScaler().fit(state[discovery]);scaled=scaling.transform(state)
    pca=PCA(n_components=min(20,state.shape[1],int(discovery.sum())-1),svd_solver='full')
    continuous=pca.fit(scaled[discovery]).transform(scaled)
    result={'context':common,'continuous_state':np.column_stack((common,continuous)),
        'raw_clinical':np.column_stack((common,raw)),
        'missingness':np.column_stack((common,clinical_mask.astype(float)))}
    if groups is not None:
        require(groups.shape==(n,) and groups.dtype.kind in 'iu')
        levels=np.unique(groups[discovery]);require(len(levels)>1 and np.array_equal(levels,np.arange(len(levels))))
        result['state_groups']=np.column_stack((common,*(groups==k for k in levels[1:])))
    # Equal scaling rule at the readout boundary, learned from discovery only.
    return {name:StandardScaler().fit(x[discovery]).transform(x) for name,x in result.items()}


def auc(y,p,w):
    require(y.shape==p.shape==w.shape and np.isfinite(p).all() and np.isfinite(w).all() and (w>=0).all())
    pos=w*y;neg=w*(1-y);den=pos.sum()*neg.sum()
    if den<=0:return None
    order=np.argsort(p,kind='stable');sp=p[order]
    first=np.r_[0,np.flatnonzero(np.diff(sp)!=0)+1]
    wp=np.add.reduceat(pos[order],first);wn=np.add.reduceat(neg[order],first)
    return float(np.sum(wp*(np.cumsum(wn)-.5*wn))/den)


def design(arrays,rows):
    w=arrays['design_weights'];stratum=arrays['design_stratum'];psu=arrays['design_psu']
    require(w.ndim==1 and stratum.shape==psu.shape==w.shape and np.isfinite(w).all() and (w>0).all())
    unique,inverse=np.unique(psu,return_inverse=True);blocks=[]
    for s in np.unique(stratum):
        block=np.unique(inverse[stratum==s]);require(len(block)>=2);blocks.append(block)
    require(sum(map(len,blocks))==len(unique))
    index=arrays['design_index'][rows];require((index>=0).all() and (index<len(w)).all())
    require(np.array_equal(w[index],arrays['weights'][rows]))
    return blocks,inverse[index],w[index],len(unique)


def interval(values,level=.95):
    q=(1-level)/2;return [float(x) for x in np.quantile(values,(q,1-q))]


def _evaluate(arrays,state,clinical,clinical_mask,available,groups,structure_gate,
              *,bootstrap_draws=1000,minimum_valid=900,seed=97401):
    n=len(state);require(state.shape==(n,192) and np.isfinite(state).all())
    require(type(available)is np.ndarray and available.shape==(n,) and available.dtype==np.bool_
        and clinical.shape==clinical_mask.shape==(n,59) and clinical_mask.dtype==np.bool_
        and np.isfinite(clinical[clinical_mask]).all())
    for key in ('age_eligible','diabetes'):
        require(type(arrays[key])is np.ndarray and arrays[key].shape==(n,) and arrays[key].dtype==np.bool_)
    for key in ('weights','retinal_grade','split','age_value','age_lower','age_upper','age_kind','cycle','bmi'):
        require(type(arrays[key])is np.ndarray and arrays[key].shape==(n,))
    require(np.isfinite(arrays['weights']).all() and (arrays['weights']>=0).all()
        and np.isin(arrays['split'],(0,1,2)).all() and np.isin(arrays['cycle'],(0,1)).all())
    grade=arrays['retinal_grade'];require(np.all(np.isnan(grade)|np.isin(grade,(1.,2.,3.,4.))))
    require(type(structure_gate)is bool and type(bootstrap_draws)is int and bootstrap_draws>=minimum_valid>=20)
    domain=arrays['age_eligible']&(arrays['weights']>0)&arrays['diabetes']&available
    discovery=domain&(arrays['split']==0);held=domain&np.isin(arrays['split'],(1,2))
    graded=np.isfinite(arrays['retinal_grade']);y=arrays['retinal_grade']>=2
    train=discovery&graded;score=held&graded
    base={'schema':'bran-nhanes-v5-characterization-v1',**FLAGS,
        'structure_gate':structure_gate,'prioritize_for_independent_replication':False}
    if not (discovery.sum()>=120 and held.sum()>=80 and all((m&(y==v)).sum()>=20 for m in (train,score) for v in (False,True))):
        return {**base,'status':'insufficient_support'}
    x=features(arrays,state,clinical,clinical_mask,discovery,groups)
    predictions={};tw=arrays['weights'][train];tw=tw/tw.mean()
    with warnings.catch_warnings():
        warnings.simplefilter('error',ConvergenceWarning)
        for name,features_ in x.items():
            fit=LogisticRegression(C=1.,solver='lbfgs',max_iter=5000)
            fit.fit(features_[train],y[train].astype(int),sample_weight=tw)
            p=fit.predict_proba(features_[score])[:,1]
            require(np.isfinite(p).all() and ((p>=0)&(p<=1)).all());predictions[name]=p
    rows=np.flatnonzero(score);blocks,pi,w,nu=design(arrays,rows);truth=y[score].astype(float)
    names=tuple(predictions);pred=np.column_stack([predictions[k] for k in names]);loss=(pred-truth[:,None])**2
    estimates={name:{'auroc':auc(truth,pred[:,j],w),'brier':float(np.average(loss[:,j],weights=w))} for j,name in enumerate(names)}
    rng=np.random.default_rng(seed);draws=[];group_rates=[]
    labels=None if groups is None else groups[score]
    group_supported=labels is not None and all(((labels==k)&(truth==v)).sum()>=20
        for k in np.unique(groups[discovery]) for v in (0,1))
    for _ in range(bootstrap_draws):
        mult=np.zeros(nu)
        for block in blocks:
            m=len(block);sample=rng.choice(block,m-1,replace=True)
            mult+=np.bincount(sample,minlength=nu)*(m/(m-1))
        rw=w*mult[pi];auc_values=[auc(truth,pred[:,j],rw) for j in range(len(names))]
        if any(v is None for v in auc_values):continue
        draws.append([auc_values,np.average(loss,axis=0,weights=rw)])
        if group_supported:
            if not all(rw[labels==k].sum()>0 for k in np.unique(groups[discovery])):group_rates.append(None)
            else:group_rates.append([float(np.average(truth[labels==k],weights=rw[labels==k])) for k in np.unique(groups[discovery])])
    if len(draws)<minimum_valid:return {**base,'status':'insufficient_bootstrap_support'}
    draws=np.asarray(draws);metrics={}
    for j,name in enumerate(names):
        metrics[name]={**estimates[name],'auroc_ci95':interval(draws[:,0,j]),'brier_ci95':interval(draws[:,1,j])}
    s=names.index('continuous_state');r=names.index('raw_clinical')
    state_minus_raw={
        'delta_auroc':metrics['continuous_state']['auroc']-metrics['raw_clinical']['auroc'],
        'delta_auroc_ci95':interval(draws[:,0,s]-draws[:,0,r]),
        'delta_brier':metrics['continuous_state']['brier']-metrics['raw_clinical']['brier'],
        'delta_brier_ci95':interval(draws[:,1,s]-draws[:,1,r])}
    contrasts={};priority=False
    if 'state_groups' in names:
        g=names.index('state_groups')
        for name in ('context','raw_clinical','continuous_state','missingness'):
            j=names.index(name)
            contrasts[name]={'delta_auroc':metrics['state_groups']['auroc']-metrics[name]['auroc'],
                'delta_auroc_ci95':interval(draws[:,0,g]-draws[:,0,j]),
                'delta_brier':metrics['state_groups']['brier']-metrics[name]['brier'],
                'delta_brier_ci95':interval(draws[:,1,g]-draws[:,1,j])}
            if name in ('context','raw_clinical'):
                contrasts[name]['delta_brier_family_ci975']=interval(draws[:,1,g]-draws[:,1,j],.975)
        priority=structure_gate and all(contrasts[k]['delta_brier_family_ci975'][1]<0 for k in ('context','raw_clinical'))
    profile={'status':'suppressed_insufficient_group_outcome_support'}
    if group_supported:
        valid=np.asarray([v for v in group_rates if v is not None])
        if len(valid)>=minimum_valid:
            profile={'status':'supported','groups':{str(int(k)):{'weighted_retinal_prevalence':float(np.average(truth[labels==k],weights=w[labels==k])),
                'ci95':interval(valid[:,int(k)])} for k in np.unique(groups[discovery])}}
    return {**base,'status':'completed','prioritize_for_independent_replication':priority,
        'valid_bootstrap_draws':len(draws),'metrics':metrics,'group_minus_comparator':contrasts,
        'state_minus_raw':state_minus_raw,'group_retinal_profile':profile,
        'uncertainty':'fixed_fit_approximate_PSU_design_bootstrap'}


def validate_result(a):
    require(type(a)is dict and a.get('schema')=='bran-nhanes-v5-characterization-v1')
    common={'schema',*FLAGS,'structure_gate','prioritize_for_independent_replication','status'}
    require(all(a[k]is v for k,v in FLAGS.items()) and type(a['structure_gate'])is bool
        and type(a['prioritize_for_independent_replication'])is bool)
    if a['status']!='completed':
        require(a['status']in('insufficient_support','insufficient_bootstrap_support') and set(a)==common
            and a['prioritize_for_independent_replication']is False);return
    require(set(a)==common|{'valid_bootstrap_draws','metrics','group_minus_comparator','state_minus_raw','group_retinal_profile','uncertainty'})
    require(type(a['valid_bootstrap_draws'])is int and a['valid_bootstrap_draws']>=20
        and a['uncertainty']=='fixed_fit_approximate_PSU_design_bootstrap')
    def number(x,lo=-1,hi=1):require(type(x)is float and np.isfinite(x) and lo<=x<=hi)
    def ci(x,lo=-1,hi=1):
        require(type(x)is list and len(x)==2);number(x[0],lo,hi);number(x[1],lo,hi);require(x[0]<=x[1])
    metrics=a['metrics'];require(type(metrics)is dict and set(metrics)in(set(ARMS),set(ARMS[:-1])))
    for v in metrics.values():
        require(type(v)is dict and set(v)=={'auroc','brier','auroc_ci95','brier_ci95'})
        number(v['auroc'],0,1);number(v['brier'],0,1);ci(v['auroc_ci95'],0,1);ci(v['brier_ci95'],0,1)
    diff=a['state_minus_raw']
    require(type(diff)is dict and set(diff)=={'delta_auroc','delta_auroc_ci95','delta_brier','delta_brier_ci95'})
    for k,z in diff.items():ci(z) if 'ci'in k else number(z)
    for metric in ('auroc','brier'):require(abs(diff['delta_'+metric]-(metrics['continuous_state'][metric]-metrics['raw_clinical'][metric]))<1e-12)
    contrasts=a['group_minus_comparator'];require(type(contrasts)is dict)
    require(set(contrasts)==(set(ARMS[:-1]) if 'state_groups'in metrics else set()))
    for name,v in contrasts.items():
        keys={'delta_auroc','delta_auroc_ci95','delta_brier','delta_brier_ci95'}
        if name in ('context','raw_clinical'):keys.add('delta_brier_family_ci975')
        require(type(v)is dict and set(v)==keys)
        for k,z in v.items():ci(z) if 'ci'in k else number(z)
        for metric in ('auroc','brier'):require(abs(v['delta_'+metric]-(metrics['state_groups'][metric]-metrics[name][metric]))<1e-12)
    profile=a['group_retinal_profile'];require(type(profile)is dict)
    if profile.get('status')=='supported':
        require(set(profile)=={'status','groups'} and type(profile['groups'])is dict and 2<=len(profile['groups'])<=6
            and set(profile['groups'])=={str(i) for i in range(len(profile['groups']))})
        for v in profile['groups'].values():
            require(type(v)is dict and set(v)=={'weighted_retinal_prevalence','ci95'});number(v['weighted_retinal_prevalence'],0,1);ci(v['ci95'],0,1)
    else:require(profile=={'status':'suppressed_insufficient_group_outcome_support'})
    expected=bool(a['structure_gate'] and contrasts and all(contrasts[k]['delta_brier_family_ci975'][1]<0 for k in ('context','raw_clinical')))
    require(a['prioritize_for_independent_replication']is expected)


def evaluate(*args,**kwargs):
    try:
        a=_evaluate(*args,**kwargs);validate_result(a);return a
    except Exception:raise ValueError(ERROR) from None
