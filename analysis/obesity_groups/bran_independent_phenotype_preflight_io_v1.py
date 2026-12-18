"""Readers for the visual acuity and CGM feasibility check in AI-READI.

vision_presence marks which participants have a valid photopic or mesopic LogMAR value
for each eye. cgm_presence checks whether a Dexcom G6 file fills at least 70% of the
five-minute slots in its first ten days. support_report turns these masks into support
flags per cohort and fold, without counts.
"""
import csv
from datetime import datetime,timezone
import json
import math
import numpy as np
from bran_cgm_added_value_kernel_v1 import _support_flags

VISION={
    'photopic_logmar_od':('2005200052','Photopic LogMAR OD Score'),
    'photopic_logmar_os':('2005200053','Photopic LogMAR OS Score'),
    'mesopic_logmar_od':('2005200336','Mesopic LogMAR OD Score'),
    'mesopic_logmar_os':('2005200337','Mesopic LogMAR OS Score'),
}
COLUMNS=('person_id','measurement_concept_id','measurement_source_value','value_as_number',
         'measurement_date','measurement_datetime','visit_occurrence_id','unit_concept_id','unit_source_value')
CGM_FIELD='cgm_first_10_days_at_least_70pct_nominal_slots'
FIELDS=tuple(VISION)+(CGM_FIELD,)
COHORTS=('canonical','t2d_history','high_cholesterol_history','osteoporosis_history')
PARAMETERS={'vision_fields':{k:{'concept_id':v[0],'source_label':v[1]} for k,v in VISION.items()},
    'vision_columns':list(COLUMNS),'vision_measurement':'recorded_eye_specific_logmar_not_retinopathy_grade',
    'vision_duplicate_rule':'only_identical_value_date_datetime_visit_duplicates_collapse_otherwise_field_missing',
    'vision_unit_rule':'documented_concept_and_label_both_required_unit_concept_blank_or_zero_source_blank_or_logmar',
    'vision_visit_rule':'ISO_date_required_no_cross_visit_selection_or_eye_averaging',
    'cgm_layout':'wearable_blood_glucose/continuous_glucose_monitoring/dexcom_g6/{canonical_id}/{canonical_id}_DEX.json',
    'cgm_schema':'omh_blood_glucose_3_body_cgm_EGV_mg_per_dL',
    'cgm_identity':'header_patient_id_AIREADI_dash_canonical_id',
    'cgm_window_days':10,'cgm_window_anchor':'first_valid_EGV_UTC_in_file_not_best_window',
    'cgm_expected_slots':2880,'cgm_minimum_occupied_slots':2016,'cgm_slot_seconds':300,
    'cgm_timestamp_rule':'explicit_offset_start_equals_end_duplicate_timestamp_values_must_agree',
    'cgm_missingness_rule':'no_interpolation_multiple_in_slot_count_once_invalid_EGV_invalidates_file',
    'cgm_glucose_rule':'positive_finite_numeric_no_physiologic_range_or_clinical_wear_validity_claim',
    'cgm_max_file_bytes':33554432,'cgm_max_records':50000,'clinical_14day_consensus_equivalence':False,
    'cohorts':list(COHORTS),'support':[80,40,40],'each_discovery_inner_fold_minimum':10,
    'models_fitted':0,'outcome_metrics_or_group_search_performed':False}

class PhenotypePreflightError(ValueError): pass

def require(ok):
    if not ok: raise PhenotypePreflightError('phenotype_preflight_contract_failed')

def _number(v):
    if isinstance(v,bool) or type(v) not in (str,int,float): return None
    try: x=float(v)
    except (ValueError,OverflowError): return None
    return x if math.isfinite(x) else None

def _date(v):
    if type(v)is not str or len(v)!=10: return False
    try: return datetime.strptime(v,'%Y-%m-%d').strftime('%Y-%m-%d')==v
    except ValueError: return False

def vision_presence(handle,ids):
    """Return a per-person mask of valid values for each acuity field.

    Invalid rows, and duplicates that disagree, make the field missing for that person.
    """
    ids=tuple(ids); require(len(ids)==len(set(ids)) and all(type(x)is str and x.isascii() and x.isdecimal() for x in ids))
    lookup={pid:i for i,pid in enumerate(ids)}; concepts={v[0]:k for k,v in VISION.items()}
    reader=csv.DictReader(handle); header=reader.fieldnames
    require(header is not None and len(header)<=128 and all(header.count(c)==1 for c in COLUMNS))
    seen={}; invalid=set()
    for row_number,row in enumerate(reader,1):
        require(row_number<=10000000 and None not in row)
        pid=row['person_id']; field=concepts.get(row['measurement_concept_id'])
        if pid not in lookup or field is None: continue
        require(all(type(row[c])is str for c in COLUMNS))
        key=(lookup[pid],field); value=_number(row['value_as_number'])
        valid=(value is not None and row['measurement_source_value'].strip()==VISION[field][1]
            and row['unit_concept_id'].strip() in ('','0')
            and row['unit_source_value'].strip().lower() in ('','logmar') and _date(row['measurement_date']))
        if not valid: invalid.add(key); continue
        signature=(value,row['measurement_date'],row['measurement_datetime'],row['visit_occurrence_id'])
        if key in seen and seen[key]!=signature: invalid.add(key)
        seen[key]=signature
    result={field:np.zeros(len(ids),bool) for field in VISION}
    for key in seen.keys()-invalid: result[key[1]][key[0]]=True
    return result

def _unique_object(pairs):
    result={}
    for k,v in pairs:
        require(k not in result); result[k]=v
    return result

def _time(v):
    require(type(v)is str and len(v)<=40)
    t=datetime.fromisoformat(v.replace('Z','+00:00'))
    require(t.tzinfo is not None and t.utcoffset() is not None)
    return t.astimezone(timezone.utc)

def cgm_presence(handle,expected_id):
    """Return True if the CGM file covers at least 2016 of 2880 five-minute slots.

    The 2880 slots span ten days from the first glucose reading in the file. A malformed
    file returns False.
    """
    try:
        obj=json.load(handle,object_pairs_hook=_unique_object,parse_constant=lambda _:None)
        require(type(obj)is dict and type(obj['header'])is dict and type(obj['body'])is dict)
        h=obj['header']; s=h['schema_id']; acq=h['acquisition_rate']
        require(h['patient_id']=='AIREADI-'+expected_id and s['namespace']=='omh' and s['name']=='blood-glucose'
            and type(s['version']) in (int,float) and s['version']==3)
        require(type(acq['number_of_times']) in (int,float) and acq['number_of_times']==1
            and type(acq['time_window']['value']) in (int,float) and acq['time_window']['value']==5 and acq['time_window']['unit']=='min')
        records=obj['body']['cgm']; require(type(records)is list and 0<len(records)<=50000)
        readings={}
        for record in records:
            require(type(record)is dict and type(record['event_type'])is str)
            if record['event_type']!='EGV': continue
            interval=record['effective_time_frame']['time_interval']
            t=_time(interval['start_date_time']); require(t==_time(interval['end_date_time']))
            g=record['blood_glucose']; value=_number(g['value'])
            require(g['unit']=='mg/dL' and value is not None and value>0)
            require(t not in readings or readings[t]==value); readings[t]=value
        require(bool(readings)); start=min(readings)
        slots={int((t-start).total_seconds()//300) for t in readings if 0<=(t-start).total_seconds()<864000}
        return bool(len(slots)>=2016)
    except (PhenotypePreflightError,ValueError,TypeError,KeyError,OverflowError,RecursionError): return False

def support_report(masks,memberships,outer):
    outer=np.asarray(outer); n=len(outer)
    require(outer.dtype.kind in 'iu' and set(outer.tolist())==set(range(5)))
    require(set(masks)==set(FIELDS) and set(memberships)==set(COHORTS))
    require(all(type(v)is np.ndarray and v.shape==(n,) and v.dtype==np.dtype(bool) for v in (*masks.values(),*memberships.values())))
    result={'status':'count_free_feasibility_only','models_fitted':0,'clinical_utility_or_novel_subtypes_claimed':False,
        'patient_content_serialized':False,'clinical_14day_consensus_equivalence':False,
        'support':{cohort:{field:_support_flags(memberships[cohort]&masks[field],outer) for field in FIELDS} for cohort in COHORTS}}
    validate_report(result); return result

def validate_report(r):
    require(type(r)is dict and set(r)=={'status','models_fitted','clinical_utility_or_novel_subtypes_claimed',
        'patient_content_serialized','clinical_14day_consensus_equivalence','support'})
    require(r['status']=='count_free_feasibility_only' and type(r['models_fitted'])is int and r['models_fitted']==0)
    require(all(r[k] is False for k in ('clinical_utility_or_novel_subtypes_claimed','patient_content_serialized','clinical_14day_consensus_equivalence')))
    require(type(r['support'])is dict and set(r['support'])==set(COHORTS))
    keys={'discovery_at_least_80','validation_at_least_40','replication_at_least_40','each_discovery_inner_fold_at_least_10'}
    for fields in r['support'].values():
        require(type(fields)is dict and set(fields)==set(FIELDS))
        for flags in fields.values(): require(type(flags)is dict and set(flags)==keys and all(type(v)is bool for v in flags.values()))
