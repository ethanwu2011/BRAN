"""KNHANES screening labels, input masks and R7 state inference.

The masks hide the CBC fields and the fields that define each endpoint.
"""
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
import torch
from bran_knhanes_input_kernel_v1 import CANONICAL_NAMES, ADMITTED_CANONICAL_INDICES
from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_multisource_age_v2 import AgeBatch, REPORTED
from bran_multisource_batches_v2 import tensor, transform_hash
from bran_multisource_profiles_v3 import _validate_provider, _unchanged
from bran_v5_state_routes import state_routes

ENDPOINTS = {
    'hypertension': ('DI1_dg', 19, ('vit_sysbp_vsorres','vit_diabp_vsorres'), 110),
    'dyslipidemia': ('DI2_dg', 19, ('total_cholesterol','hdl_cholesterol','ldl_cholesterol','triglycerides'),111),
    'diabetes': ('DE1_dg',19,('glucose','hba1c'),112),
    'kidney_disease': ('DN1_dg',19,('bun','creatinine'),114),
    'asthma': ('DJ4_dg',19,(),119),
    'atopic_dermatitis': ('DL1_dg',19,(),120),
    'allergic_rhinitis': ('DJ8_dg',19,(),121),
    'sinusitis': ('DJ6_dg',19,(),123),
    'otitis_media': ('DH4_dg',19,(),124),
    'sleep_apnea': ('BP17_dg',40,(),125),
}
PATTERNS = ('natural','drop50','no_labs')
NONLABS = ('vit_height_vsorres','vit_weight_vsorres','vit_waist_vsorres',
           'vit_bmi_vsorres','vit_sysbp_vsorres','vit_diabp_vsorres')
ERROR = 'knhanes_screening_input_contract_failed'


def require(ok):
    if not ok: raise ValueError(ERROR)


def readonly(value):
    value = np.array(value, copy=True); value.setflags(write=False); return value


def adult(ages, minimum=19):
    ages = np.asarray(ages)
    return np.isfinite(ages) & (ages == np.floor(ages)) & (ages >= minimum) & (ages <= 79)


def labels(values, ages, endpoint):
    require(endpoint in ENDPOINTS and type(values) is np.ndarray and values.ndim == 1
            and values.dtype.kind in 'fiu' and values.shape == np.shape(ages))
    require(bool(np.isin(values[np.isfinite(values)], [0,1,8,9]).all()))
    known = np.isin(values, [0,1]) & adult(ages, ENDPOINTS[endpoint][1])
    return readonly(np.where(known, values, np.nan))


def patterns(values, observed, endpoint):
    require(endpoint in ENDPOINTS and type(values) is np.ndarray and values.ndim == 2
            and values.shape[1] == 59 and type(observed) is np.ndarray
            and observed.dtype == np.dtype(bool) and observed.shape == values.shape)
    admitted = np.zeros(59, bool); admitted[list(ADMITTED_CANONICAL_INDICES)] = True
    mask = observed.copy() & admitted[None,:]
    erase = CBC_FIELDS + tuple(ENDPOINTS[endpoint][2])
    mask[:, [CANONICAL_NAMES.index(name) for name in erase]] = False
    require(bool(np.isfinite(values[mask]).all()))
    no_labs = np.zeros(59,bool); no_labs[[CANONICAL_NAMES.index(n) for n in NONLABS]] = True
    keep50 = np.random.default_rng(98351).random(values.shape) >= .5
    masks = {'natural':mask, 'drop50':mask & keep50, 'no_labs':mask & no_labs[None,:]}
    masks = {k:readonly(v) for k,v in masks.items()}
    clean = {k:readonly(np.where(v,values,np.nan)) for k,v in masks.items()}
    return MappingProxyType(clean), MappingProxyType(masks)


@dataclass(frozen=True,repr=False)
class PrivateScreeningStates:
    states: object
    available: object
    native_hypertension: object
    def __repr__(self): return '<PrivateKNHANESScreeningStates>'
    def __reduce__(self): raise TypeError(ERROR)
    def __reduce_ex__(self,protocol): raise TypeError(ERROR)


def infer(values_by_pattern,masks_by_pattern,ages,model,transform,expected_transform_sha256):
    require(tuple(values_by_pattern)==PATTERNS and tuple(masks_by_pattern)==PATTERNS)
    require(transform_hash(transform)==expected_transform_sha256)
    slots=tuple(CANONICAL_NAMES.index(f) for f in CBC_FIELDS)
    before,thash,grads=_validate_provider(model,transform,0,slots,transform)
    eligible=np.zeros(59,bool); eligible[list(ADMITTED_CANONICAL_INDICES)]=True
    require(np.array_equal(transform.eligible,eligible))
    n=len(ages); states={}; available={}; native={}
    for pattern in PATTERNS:
        values=values_by_pattern[pattern]; mask=masks_by_pattern[pattern]
        require(mask.shape==(n,59) and not mask[:,slots].any() and not mask[:,~eligible].any())
        chosen=adult(ages) & mask.any(axis=1)
        z=np.full((n,192),np.nan); valid=np.zeros(n,bool); score=np.full(n,np.nan)
        rows=np.flatnonzero(chosen)
        if len(rows):
            c,cm=transform.clinical(values[rows],mask[rows])
            age=AgeBatch(tensor(ages[rows]),torch.full((len(rows),),float('nan')),
                         torch.full((len(rows),),float('nan')),
                         torch.full((len(rows),),REPORTED,dtype=torch.long))
            route=state_routes(model,tensor(c),tensor(cm,torch.bool),
                tensor(np.zeros((len(rows),384),np.float32)),tensor(np.zeros(len(rows),bool),torch.bool),
                age,transform.age_mean,transform.age_scale)
            state=route.states['clinical']; supported=route.available['clinical'].numpy()
            with torch.no_grad():
                all_scores=torch.sigmoid(model.screening_joint_head(state)).numpy()
            require(all_scores.shape==(len(rows),26) and np.isfinite(all_scores).all())
            selected=rows[supported]; z[selected]=state.numpy()[supported]
            valid[selected]=True; score[selected]=all_scores[supported,4]
        states[pattern]=readonly(z); available[pattern]=readonly(valid); native[pattern]=readonly(score)
    require(_unchanged(before,thash,grads,model,transform))
    return PrivateScreeningStates(MappingProxyType(states),MappingProxyType(available),MappingProxyType(native))
