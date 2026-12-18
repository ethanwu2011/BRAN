"""Vision-only feasibility check, version 2, with the corrected source label format."""
import csv
import numpy as np
import bran_independent_phenotype_preflight_io_v1 as old
from bran_phenotype_whitelist_io_v1 import prefixed_exact

require=old.require
FIELDS=tuple(old.VISION); COHORTS=old.COHORTS
PARAMETERS={k:old.PARAMETERS[k] for k in ('vision_fields','vision_columns','vision_measurement',
    'vision_duplicate_rule','vision_unit_rule','vision_visit_rule','cohorts','support',
    'each_discovery_inner_fold_minimum','models_fitted','outcome_metrics_or_group_search_performed')}
PARAMETERS.update(source_label_correction='original_exact_human_title_or_same_title_after_validated_variable_prefix',
    vision_only=True,cgm_reprocessed=False,original_units_dates_values_visit_rules_unchanged=True)

def presence(handle,ids):
    ids=tuple(ids)
    require(len(ids)==len(set(ids)) and all(type(x)is str and x.isascii() and x.isdecimal() for x in ids))
    lookup={pid:i for i,pid in enumerate(ids)}; concepts={v[0]:k for k,v in old.VISION.items()}
    reader=csv.DictReader(handle); header=reader.fieldnames
    require(header is not None and len(header)<=128 and all(header.count(c)==1 for c in old.COLUMNS))
    seen={}; invalid=set()
    for row_number,row in enumerate(reader,1):
        require(row_number<=10000000 and None not in row)
        pid=row['person_id']; field=concepts.get(row['measurement_concept_id'])
        if pid not in lookup or field is None: continue
        require(all(type(row[c])is str for c in old.COLUMNS))
        key=(lookup[pid],field); value=old._number(row['value_as_number']); label=row['measurement_source_value'].strip()
        valid=(value is not None and (label==old.VISION[field][1] or prefixed_exact(label,old.VISION[field][1]))
            and row['unit_concept_id'].strip() in ('','0')
            and row['unit_source_value'].strip().lower() in ('','logmar') and old._date(row['measurement_date']))
        if not valid: invalid.add(key); continue
        signature=(value,row['measurement_date'],row['measurement_datetime'],row['visit_occurrence_id'])
        if key in seen and seen[key]!=signature: invalid.add(key)
        seen[key]=signature
    result={field:np.zeros(len(ids),bool) for field in FIELDS}
    for key in seen.keys()-invalid: result[key[1]][key[0]]=True
    return result

def support_report(masks,memberships,outer):
    outer=np.asarray(outer); n=len(outer)
    require(outer.dtype.kind in 'iu' and set(outer.tolist())==set(range(5)))
    require(set(masks)==set(FIELDS) and set(memberships)==set(COHORTS))
    require(all(type(v)is np.ndarray and v.shape==(n,) and v.dtype==np.dtype(bool) for v in (*masks.values(),*memberships.values())))
    result={'status':'count_free_corrected_vision_preflight','models_fitted':0,'patient_content_serialized':False,
        'clinical_utility_or_novel_subtypes_claimed':False,'cgm_reprocessed':False,
        'support':{cohort:{field:old._support_flags(memberships[cohort]&masks[field],outer) for field in FIELDS} for cohort in COHORTS}}
    validate_report(result); return result

def validate_report(r):
    require(type(r)is dict and set(r)=={'status','models_fitted','patient_content_serialized',
        'clinical_utility_or_novel_subtypes_claimed','cgm_reprocessed','support'})
    require(r['status']=='count_free_corrected_vision_preflight' and type(r['models_fitted'])is int and r['models_fitted']==0)
    require(all(r[k] is False for k in ('patient_content_serialized','clinical_utility_or_novel_subtypes_claimed','cgm_reprocessed')))
    require(type(r['support'])is dict and set(r['support'])==set(COHORTS))
    keys={'discovery_at_least_80','validation_at_least_40','replication_at_least_40','each_discovery_inner_fold_at_least_10'}
    for fields in r['support'].values():
        require(type(fields)is dict and set(fields)==set(FIELDS))
        for flags in fields.values(): require(type(flags)is dict and set(flags)==keys and all(type(v)is bool for v in flags.values()))
