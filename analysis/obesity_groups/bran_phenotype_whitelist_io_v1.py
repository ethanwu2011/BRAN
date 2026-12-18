"""Fixed metadata checks for the allowed-field diagnostic. No unknown strings or target values are exported."""
import csv
import json
import re
import numpy as np
import bran_independent_phenotype_preflight_io_v1 as old

require=old.require
VISION_CHECKS=('concept_and_finite','original_exact_label','prefixed_exact_label','either_label_representation')
CGM_CHECKS=('qualified_shape_and_identity','namespace_matches','schema_name_matches','numeric_version_three',
    'string_version_three','acquisition_count_numeric_one','time_window_numeric_five','time_unit_min',
    'numeric_version_header_contract','string_version_header_contract','either_version_header_contract')
VERSION_STRINGS=('3','3.0')
PREFIX_PATTERN=r'[A-Za-z_][A-Za-z_0-9]{0,63}'
PARAMETERS={'cohort':'canonical_only','minimum_canonical_support':80,
    'vision_checks':list(VISION_CHECKS),'cgm_checks':list(CGM_CHECKS),
    'vision_concepts_and_exact_labels':old.PARAMETERS['vision_fields'],
    'vision_prefix_pattern':PREFIX_PATTERN,'vision_prefix_split':'one_comma_prefix_then_original_exact_human_label_strip_only',
    'cgm_version_strings':list(VERSION_STRINGS),'cgm_numeric_version':3,
    'cgm_identity_and_shape':old.PARAMETERS['cgm_identity'],
    'cgm_unchanged_namespace':'omh','cgm_unchanged_name':'blood-glucose',
    'cgm_unchanged_numeric_acquisition_count':1,'cgm_unchanged_numeric_window_value':5,'cgm_unchanged_window_unit':'min',
    'cgm_max_file_bytes':old.PARAMETERS['cgm_max_file_bytes'],'cgm_max_records':old.PARAMETERS['cgm_max_records'],
    'checks_not_cumulative':'property_flags_require_same_original_shape_and_identity_but_not_each_other',
    'cooccurrence_contract_flags_included':True,'models_fitted':0,'target_statistics_computed':False,
    'corrected_phenotype_or_split_support_established':False,'clinical_rules_relaxed':False}

def prefixed_exact(label,expected):
    if type(label)is not str: return False
    parts=label.strip().split(',',1)
    return (len(parts)==2 and re.fullmatch(PREFIX_PATTERN,parts[0].strip()) is not None
        and parts[1].strip()==expected)

def vision_checks(handle,ids):
    ids=tuple(ids)
    require(len(ids)==len(set(ids)) and all(type(x)is str and x.isascii() and x.isdecimal() for x in ids))
    lookup={p:i for i,p in enumerate(ids)}; concepts={v[0]:k for k,v in old.VISION.items()}
    reader=csv.DictReader(handle); header=reader.fieldnames
    require(header is not None and len(header)<=128 and all(header.count(c)==1 for c in old.COLUMNS))
    result={f:np.zeros((len(ids),len(VISION_CHECKS)),bool) for f in old.VISION}; seen=set()
    for number,row in enumerate(reader,1):
        require(number<=10000000 and None not in row)
        pid=row['person_id']; field=concepts.get(row['measurement_concept_id'])
        if pid not in lookup or field is None: continue
        require(all(type(row[c])is str for c in old.COLUMNS))
        i=lookup[pid]; key=(i,field); finite=old._number(row['value_as_number']) is not None
        label=row['measurement_source_value'].strip(); expected=old.VISION[field][1]
        exact=label==expected; prefixed=prefixed_exact(label,expected)
        flags=np.array([finite,finite and exact,finite and prefixed,finite and (exact or prefixed)],bool)
        if key in seen: result[field][i]&=flags
        else: result[field][i]=flags; seen.add(key)
    return result

def _get(obj,*path):
    for key in path:
        if type(obj)is not dict or key not in obj: return None
        obj=obj[key]
    return obj

def cgm_checks(handle,expected_id):
    flags={k:False for k in CGM_CHECKS}
    try:
        obj=json.load(handle,object_pairs_hook=old._unique_object,parse_constant=lambda _:None)
        header=_get(obj,'header'); body=_get(obj,'body'); records=_get(body,'cgm')
        qualified=(type(obj)is dict and type(header)is dict and type(body)is dict
            and type(records)is list and 0<len(records)<=50000
            and _get(header,'patient_id')=='AIREADI-'+expected_id)
        if not qualified: return tuple(flags.values())
        flags['qualified_shape_and_identity']=True
        version=_get(header,'schema_id','version'); count=_get(header,'acquisition_rate','number_of_times')
        window=_get(header,'acquisition_rate','time_window','value')
        flags.update(namespace_matches=_get(header,'schema_id','namespace')=='omh',
            schema_name_matches=_get(header,'schema_id','name')=='blood-glucose',
            numeric_version_three=type(version)in(int,float) and version==3,
            string_version_three=type(version)is str and version in VERSION_STRINGS,
            acquisition_count_numeric_one=type(count)in(int,float) and count==1,
            time_window_numeric_five=type(window)in(int,float) and window==5,
            time_unit_min=_get(header,'acquisition_rate','time_window','unit')=='min')
        shared=all(flags[k] for k in ('namespace_matches','schema_name_matches','acquisition_count_numeric_one',
            'time_window_numeric_five','time_unit_min'))
        flags['numeric_version_header_contract']=shared and flags['numeric_version_three']
        flags['string_version_header_contract']=shared and flags['string_version_three']
        flags['either_version_header_contract']=flags['numeric_version_header_contract'] or flags['string_version_header_contract']
        return tuple(flags.values())
    except (old.PhenotypePreflightError,ValueError,TypeError,KeyError,OverflowError,RecursionError):
        return tuple(False for _ in CGM_CHECKS)

def support_report(vision,cgm):
    require(type(vision)is dict and set(vision)==set(old.VISION))
    require(type(cgm)is np.ndarray and cgm.ndim==2 and cgm.dtype==np.dtype(bool) and cgm.shape[1]==len(CGM_CHECKS))
    n=len(cgm)
    def aggregate(array,keys):
        require(type(array)is np.ndarray and array.dtype==np.dtype(bool) and array.shape==(n,len(keys)))
        return {k:bool(np.count_nonzero(array[:,i])>=80) for i,k in enumerate(keys)}
    for a in vision.values():
        require(type(a)is np.ndarray and a.shape==(n,len(VISION_CHECKS)) and a.dtype==np.dtype(bool))
        require(not np.any(a[:,1:]&~a[:,[0]]) and not np.any(a[:,1]&a[:,2])
            and not np.any((a[:,1]|a[:,2])&~a[:,3]))
    require(not np.any(cgm[:,1:]&~cgm[:,[0]]) and not np.any(cgm[:,3]&cgm[:,4]))
    shared=np.all(cgm[:,[1,2,5,6,7]],axis=1)
    require(np.array_equal(cgm[:,8],shared&cgm[:,3]) and np.array_equal(cgm[:,9],shared&cgm[:,4])
        and np.array_equal(cgm[:,10],cgm[:,8]|cgm[:,9]))
    r={'status':'count_free_whitelist_compatibility','support_threshold':80,'models_fitted':0,
        'target_statistics_computed':False,'patient_content_serialized':False,
        'corrected_phenotype_or_split_support_established':False,
        'vision':{f:aggregate(a,VISION_CHECKS) for f,a in vision.items()},'cgm':aggregate(cgm,CGM_CHECKS)}
    validate_report(r); return r

def validate_report(r):
    require(type(r)is dict and set(r)=={'status','support_threshold','models_fitted','target_statistics_computed',
        'patient_content_serialized','corrected_phenotype_or_split_support_established','vision','cgm'})
    require(r['status']=='count_free_whitelist_compatibility' and type(r['support_threshold'])is int and r['support_threshold']==80
        and type(r['models_fitted'])is int and r['models_fitted']==0)
    require(all(r[k] is False for k in ('target_statistics_computed','patient_content_serialized','corrected_phenotype_or_split_support_established')))
    require(type(r['vision'])is dict and set(r['vision'])==set(old.VISION))
    def flags(obj,keys): require(type(obj)is dict and set(obj)==set(keys) and all(type(v)is bool for v in obj.values()))
    for obj in r['vision'].values():
        flags(obj,VISION_CHECKS)
        require(not any(obj[k] for k in VISION_CHECKS[1:]) or obj['concept_and_finite'])
        require(not (obj['original_exact_label'] or obj['prefixed_exact_label']) or obj['either_label_representation'])
    flags(r['cgm'],CGM_CHECKS); c=r['cgm']
    require(not any(c[k] for k in CGM_CHECKS[1:]) or c['qualified_shape_and_identity'])
    for version,contract in (('numeric_version_three','numeric_version_header_contract'),('string_version_three','string_version_header_contract')):
        require(not c[contract] or all(c[k] for k in (version,'namespace_matches','schema_name_matches',
            'acquisition_count_numeric_one','time_window_numeric_five','time_unit_min','either_version_header_contract')))
