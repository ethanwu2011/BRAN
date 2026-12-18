"""Signed logMAR vision targets with the fixed 59-field clinical input schema.

The source mapper excludes every target concept label, so vision never enters the inputs.
"""
import csv
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import bran_vision_logmar_preflight_io_v2 as preflight
from patient_atlas_raw_audit import map_measurement_features

require=preflight.require; old=preflight.old; FIELDS=preflight.FIELDS; COHORTS=preflight.COHORTS
NAMES=tuple(('a_g_ratio albumin alkaline_phosphatase alt_got ast_got bilirubin_total bun '
    'buncreatinineratio c_peptide calcium carbon_dioxide_total chloride creatinine crp_hs globulin_total '
    'glucose hba1c hct hdl_cholesterol hemoglobin insulin ldl_cholesterol mch mchc mcv nt_probnp plt '
    'potassium protein_total rbc rdw sodium total_cholesterol triglycerides troponin_t urine_albumin '
    'urine_creatinine wbc vit_bmi_vsorres vit_diabp_vsorres vit_height_vsorres vit_hip_vsorres '
    'vit_pulse_vsorres vit_pulse_vsorres_2 vit_sysbp_vsorres vit_waist_vsorres vit_weight_vsorres '
    'vit_whr_vsorres hypertension hyperlipidemia diabetes cancer kidney myocardial_inf stroke arthritis '
    'osteoporosis heart_failure chronic_lung').split())
CONTRACT={'signed_logmar':True,'source_presence_contract':preflight.PARAMETERS,
    'target_used_as_predictor':False,'source_mapper_excludes_all_target_concept_labels':True,
    'clinical_schema':'exact_48_continuous_plus_11_disabled_history_fields',
    'source_copy_claim':'direct_registry_and_canonical_mapper_only_not_unknown_upstream_mislabeling',
    'patient_arrays_serialized':False}

def validate_names(names): require(tuple(names)==NAMES)

def registry_contract(root):
    features=json.loads((Path(root)/'PATIENT_ATLAS_FEATURE_REGISTRY.json').read_text())['features']
    require(type(features)is list and len(features)==59)
    validate_names(tuple(f['name'] for f in features))
    require(tuple(f['type'] for f in features)==('continuous',)*48+('binary',)*11)
    require(tuple(f['index'] for f in features)==tuple(range(59)))
    for f in features:
        expected='raw_'+f['name'] if f['index']<38 else f['name']
        require(f['aireadi_source']['input_column']==expected)
    return {'fixed_input_registry_verified':True,'numerical_visual_targets_in_input_schema':False,
        'target_provenance_scope':'fixed_registry_and_canonical_measurement_mapper'}

def parse(handle,ids):
    ids=tuple(ids); require(len(ids)==len(set(ids)) and all(type(x)is str and x.isascii() and x.isdecimal() for x in ids))
    lookup={pid:i for i,pid in enumerate(ids)}; concepts={v[0]:k for k,v in old.VISION.items()}
    reader=csv.DictReader(handle); header=reader.fieldnames
    require(header is not None and len(header)<=128 and all(header.count(c)==1 for c in old.COLUMNS))
    seen={}; invalid=set(); labels=set()
    for row_number,row in enumerate(reader,1):
        require(row_number<=10000000 and None not in row)
        pid=row['person_id']; field=concepts.get(row['measurement_concept_id'])
        if pid not in lookup: continue
        source=row['measurement_source_value']
        require(type(source)is str)
        if field is not None or re.search(r'logmar|plcsodlog|plcsoslog|mlcsodlog|mlcsoslog|viaodpscore|viaospscore|viaodmscore|viaosmscore',source,re.I):
            labels.add(source)
        if field is None: continue
        require(all(type(row[c])is str for c in old.COLUMNS))
        key=(lookup[pid],field); value=old._number(row['value_as_number']); label=source.strip()
        valid=(value is not None and (label==old.VISION[field][1] or preflight.prefixed_exact(label,old.VISION[field][1]))
            and row['unit_concept_id'].strip() in ('','0')
            and row['unit_source_value'].strip().lower() in ('','logmar') and old._date(row['measurement_date']))
        if not valid: invalid.add(key); continue
        signature=(value,row['measurement_date'],row['measurement_datetime'],row['visit_occurrence_id'])
        if key in seen and seen[key]!=signature: invalid.add(key)
        seen[key]=signature
    # Use the same bound function used by the real canonical input loader.
    require(not map_measurement_features(pd.Series(sorted(labels),dtype='string'),set(NAMES[:48])).notna().any())
    values={f:np.zeros(len(ids),float) for f in FIELDS}; masks={f:np.zeros(len(ids),bool) for f in FIELDS}
    for i,f in seen.keys()-invalid: values[f][i]=seen[(i,f)][0]; masks[f][i]=True
    return values,masks
