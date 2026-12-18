"""Staged diagnosis of the original phenotype input format."""
import csv
import numpy as np
import bran_independent_phenotype_preflight_io_v1 as old
import bran_cgm_contract_stages_v1 as cgm

require=old.require
VISION_STAGES=('concept_present','all_values_finite','source_labels_agree',
               'units_agree','dates_valid','unambiguous_records')
CGM_STAGES=('file_present','file_within_size_limit')+cgm.STAGES
PARAMETERS={'minimum_canonical_support':80,'cohort':'canonical_only',
    'vision_stages':list(VISION_STAGES),'cgm_stages':list(CGM_STAGES),
    'stages_are_cumulative':True,'all_matching_vision_rows_must_pass':True,
    'prior_phenotype_contract_unchanged':old.PARAMETERS,'models_fitted':0,
    'alternative_mappings_tested':False,'target_values_or_statistics_computed':False}

def vision_stages(handle,ids):
    """Return local (patient, stage) masks. These arrays are never exported."""
    ids=tuple(ids)
    require(len(ids)==len(set(ids)) and all(type(x)is str and x.isascii() and x.isdecimal() for x in ids))
    lookup={pid:i for i,pid in enumerate(ids)}; concepts={v[0]:k for k,v in old.VISION.items()}
    reader=csv.DictReader(handle); header=reader.fieldnames
    require(header is not None and len(header)<=128 and all(header.count(c)==1 for c in old.COLUMNS))
    result={f:np.zeros((len(ids),len(VISION_STAGES)),bool) for f in old.VISION}
    signatures={}
    for row_number,row in enumerate(reader,1):
        require(row_number<=10000000 and None not in row)
        pid=row['person_id']; field=concepts.get(row['measurement_concept_id'])
        if pid not in lookup or field is None: continue
        require(all(type(row[c])is str for c in old.COLUMNS))
        i=lookup[pid]; key=(i,field); value=old._number(row['value_as_number'])
        signature=(value,row['measurement_date'],row['measurement_datetime'],row['visit_occurrence_id'])
        flags=np.array([True,value is not None,
            row['measurement_source_value'].strip()==old.VISION[field][1],
            row['unit_concept_id'].strip() in ('','0') and row['unit_source_value'].strip().lower() in ('','logmar'),
            old._date(row['measurement_date']), key not in signatures or signatures[key]==signature],bool)
        cumulative=np.logical_and.accumulate(flags)
        if key not in signatures: result[field][i]=cumulative
        else: result[field][i]&=cumulative
        signatures[key]=signature
    return result

def support_report(vision,cgm_masks):
    require(type(vision)is dict and set(vision)==set(old.VISION))
    n=cgm_masks.shape[0] if type(cgm_masks)is np.ndarray and cgm_masks.ndim==2 else -1
    require(n>=0)
    def aggregate(array,stages):
        require(type(array)is np.ndarray and array.dtype==np.dtype(bool) and array.shape==(n,len(stages)))
        require(not np.any(array[:,1:] & ~array[:,:-1]))
        return {k:bool(np.count_nonzero(array[:,i])>=80) for i,k in enumerate(stages)}
    r={'status':'count_free_contract_stage_diagnostic','models_fitted':0,
       'patient_content_serialized':False,'clinical_utility_or_novel_subtypes_claimed':False,
       'alternative_mapping_validated':False,'support_threshold':80,
       'vision':{f:aggregate(vision[f],VISION_STAGES) for f in old.VISION},
       'cgm':aggregate(cgm_masks,CGM_STAGES)}
    validate_report(r); return r

def validate_report(r):
    require(type(r)is dict and set(r)=={'status','models_fitted','patient_content_serialized',
        'clinical_utility_or_novel_subtypes_claimed','alternative_mapping_validated','support_threshold','vision','cgm'})
    require(r['status']=='count_free_contract_stage_diagnostic' and type(r['models_fitted'])is int and r['models_fitted']==0
        and type(r['support_threshold'])is int and r['support_threshold']==80)
    require(all(r[k] is False for k in ('patient_content_serialized','clinical_utility_or_novel_subtypes_claimed','alternative_mapping_validated')))
    require(type(r['vision'])is dict and set(r['vision'])==set(old.VISION))
    def flags(obj,stages):
        require(type(obj)is dict and set(obj)==set(stages) and all(type(v)is bool for v in obj.values()))
        require(not any(obj[stages[i]] and not obj[stages[i-1]] for i in range(1,len(stages))))
    for obj in r['vision'].values(): flags(obj,VISION_STAGES)
    flags(r['cgm'],CGM_STAGES)
