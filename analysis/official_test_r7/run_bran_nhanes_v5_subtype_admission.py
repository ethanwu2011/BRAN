"""Join NHANES phenotype tables to the CBC cohort by exact key. No inference, fitting or effect tests."""
import argparse
import fcntl
import inspect
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from pandas.io.sas.sas_xport import XportReader

from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json
import run_bran_nhanes_joint_labs_v1 as labs
from bran_nhanes_header_extension_v1 import HeaderOnlyXportReader
from audit_bran_nhanes_subtype_headers_v1 import _header_types
from bran_nhanes_source_reader_v1 import iter_xport_projection
from bran_clinical_semantics_v1 import NHANES_CBC_CODES
from bran_nhanes_chemistry_binding_v1 import NHANES_BIOPRO_RULES

ROOT=Path(__file__).resolve().parent
SOURCE=Path('$BRAN_DATA_HOME/nhanes-oculomics')
LAB_PROTOCOL_PIN='fdbec0e9333a2622aa6522d05e39fbcef62b92680246c409a7574cbf26b7ce45'
HEADER_PIN='78dec3c20201a2836bc5b5b21eaf769432c14eb5d0bef328881ce1bf98aca654'
PLAN='BRAN_NHANES_V5_STRATIFICATION_PLAN_2026-09-20.md'
CODE=tuple(sorted(set(labs.CODE)|{
    'run_bran_nhanes_v5_subtype_admission.py','test_run_bran_nhanes_v5_subtype_admission.py',
    'bran_nhanes_v5_subtype_bridge_v1.py','test_bran_nhanes_v5_subtype_bridge_v1.py',
    'audit_bran_nhanes_subtype_headers_v1.py','run_bran_multisource_retinal_features_v2.py'}))
FLAGS={'patient_level_output_emitted':False,'model_used':False,'clustering_started':False,
       'clinical_subtypes_established':False,'encoder_unseen_external_validation':False,
       'all_patient_processing_local':True}


def require(ok):
    if not ok:raise ValueError('nhanes_subtype_admission_contract_failed')


def columns(kind,cycle):
    return {'DEMO':('SEQN','SDDSRVYR','RIDAGEYR','WTMEC2YR','SDMVPSU','SDMVSTRA'),
        'CBC':('SEQN',)+tuple(NHANES_CBC_CODES),
        'BIOPRO':('SEQN',)+tuple(r.column for r in NHANES_BIOPRO_RULES[cycle].values()),
        'DIQ':('SEQN','DIQ010'),'BMX':('SEQN','BMXBMI'),
        'OPXRET':('SEQN','OPDURL4')}[kind]


def authenticate():
    require(sha(labs.PROTOCOL)==LAB_PROTOCOL_PIN)
    previous=json.loads(labs.PROTOCOL.read_text())
    headerpath=ROOT/'BRAN_NHANES_SUBTYPE_HEADERS_V1/headers.json'
    require(sha(headerpath)==HEADER_PIN)
    headers=json.loads(headerpath.read_text())
    require(headers['status']=='completed_header_metadata_only')
    require(sha(labs.SALT)==previous['split_salt_sha256'])
    receipts={}
    for cycle in ('D','E'):
        for kind in ('DEMO','CBC','BIOPRO','DIQ','BMX','OPXRET'):
            filename=f'{kind}_{cycle}.xpt';path=SOURCE/filename
            require(path.is_file() and not path.is_symlink())
            pin=sha(path);key=f'{kind.lower()}_{cycle.lower()}'
            expected=(previous['source_files'][key]['sha256'] if kind in ('DEMO','CBC','BIOPRO')
                      else headers['files'][key]['sha256'])
            require(pin==expected)
            with HeaderOnlyXportReader(path) as reader:types=_header_types(reader)
            require(all(types.get(k)=='numeric' for k in columns(kind,cycle)))
            receipts[filename]={'sha256':pin,'numeric_columns':list(columns(kind,cycle))}
    return {'source_files':receipts,'joint_labs_protocol_sha256':LAB_PROTOCOL_PIN,
        'phenotype_headers_sha256':HEADER_PIN,'split_salt_sha256':sha(labs.SALT),
        'source_role':'previously_exposed_NHANES_development',
        'source_use_basis':'existing_authorized_local_public_use_NHANES_research'}


def protocol(source):
    return {'schema':'bran-nhanes-v5-subtype-admission-protocol-v1',
        'status':'frozen_before_source_rows','source':source,'plan_sha256':sha(ROOT/PLAN),
        'code_sha256':{n:sha(ROOT/n) for n in CODE},
        'runtime':{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,
            'xport_reader_sha256':__import__('hashlib').sha256(inspect.getsource(XportReader).encode()).hexdigest()},
        'policy':{'minimum_discovery_diabetes':120,'minimum_characterization_diabetes':80,
            'minimum_characterization_retinal_class':20,'minimum_domain_age':40,
            'characterization_splits':[1,2],'discovery_split':0,'max_rows_per_table':2000000,
            'no_outcome_associations_or_clustering':True,'counts':'lower_bound20_complementary_suppression'},
        **FLAGS}


def load_cycles():
    from bran_nhanes_v5_subtype_bridge_v1 import build_cycle
    salt=labs.SALT.read_bytes();result=[]
    for cycle in ('D','E'):
        tables=[iter_xport_projection(SOURCE/f'{kind}_{cycle}.xpt',columns(kind,cycle),max_rows=2000000)
                for kind in ('DEMO','CBC','BIOPRO','DIQ','BMX','OPXRET')]
        result.append(build_cycle(cycle,*tables,salt))
    # The existing NHANES clinical cache does not allow the same native key in cycles D and E.
    persons=[r.person for c in result for r in c.records]
    require(len(persons)==len(set(persons)))
    return tuple(result)


def coarse(n):return int(n)//20*20 if int(n)>=20 else None


def summarize(arrays):
    domain=arrays['age_eligible']&(arrays['weights']>0)
    cases=domain&arrays['diabetes'];discovery=cases&(arrays['split']==0)
    held=cases&np.isin(arrays['split'],(1,2));graded=np.isfinite(arrays['retinal_grade'])
    outcome=arrays['retinal_grade']>=2
    counts=[int(domain.sum()),int(cases.sum()),int(discovery.sum()),int(held.sum()),
            int((held&graded).sum())]
    # Suppress the whole count family if any nested difference has a small cell.
    contrasts=[counts[0]-counts[1],counts[1]-counts[2],counts[3]-counts[4]]
    release=all(n>=20 for n in counts) and all(n==0 or n>=20 for n in contrasts)
    support={'discovery_cases':int(discovery.sum())>=120,
        'characterization_cases':int(held.sum())>=80,
        'characterization_retinal_classes':all(int((held&graded&(outcome==v)).sum())>=20 for v in (False,True))}
    return {'schema':'bran-nhanes-v5-subtype-admission-aggregate-v1','status':'completed_source_admission',
        'counts_lower_bound20':dict(zip(('clinical_age40_domain','diabetes_cases','discovery_cases',
           'characterization_cases','characterization_graded'),[coarse(n) if release else None for n in counts])),
        'support_gates':support,'ready_for_frozen_stratification':all(support.values()),**FLAGS}


def validate_result(a):
    require(type(a)is dict and set(a)=={'schema','status','counts_lower_bound20','support_gates',
        'ready_for_frozen_stratification',*FLAGS})
    require(a['schema']=='bran-nhanes-v5-subtype-admission-aggregate-v1' and a['status']=='completed_source_admission')
    require(all(a[k]is v for k,v in FLAGS.items()))
    c=a['counts_lower_bound20'];s=a['support_gates']
    require(type(c)is dict and set(c)=={'clinical_age40_domain','diabetes_cases','discovery_cases',
        'characterization_cases','characterization_graded'})
    require(all(v is None or (type(v)is int and v>=20 and v%20==0) for v in c.values()))
    require(all(v is None for v in c.values()) or all(v is not None for v in c.values()))
    require(type(s)is dict and set(s)=={'discovery_cases','characterization_cases','characterization_retinal_classes'}
        and all(type(v)is bool for v in s.values()) and a['ready_for_frozen_stratification']is all(s.values()))


def run(out,private):
    require(not out.exists() and not private.exists());source=authenticate();p=protocol(source)
    out.mkdir();write_json(out/'protocol.json',p);pin=sha(out/'protocol.json');stage='private_linkage'
    try:
        cycles=load_cycles()
        from bran_nhanes_v5_subtype_bridge_v1 import pack_private_cycles
        arrays=pack_private_cycles(cycles)
        stage='closed_support_check';a=summarize(arrays);validate_result(a)
        stage='private_cache_commit';private.mkdir(mode=0o700,parents=True)
        fd=os.open(private/'linked.npz',os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'wb') as handle:np.savez_compressed(handle,**arrays)
        stage='post_authentication';require(authenticate()==source and protocol(source)==p)
        write_json(out/'aggregate.json',a)
        write_json(out/'manifest.json',{'protocol_sha256':pin,'aggregate_sha256':sha(out/'aggregate.json'),
            'private_cache_sha256':sha(private/'linked.npz'),**FLAGS})
        write_json(out/'completed.json',{'status':'authenticated_source_admission',
            'protocol_sha256':pin,'aggregate_sha256':sha(out/'aggregate.json'),
            'manifest_sha256':sha(out/'manifest.json'),**FLAGS})
        return True
    except Exception:
        write_json(out/'failure.json',{'status':'technical_failure','phase':stage,**FLAGS});return False


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--attempt',type=int,required=True);args=parser.parse_args()
    ok=False
    with quiet():
        try:
            require(1<=args.attempt<=99)
            with LOCK.open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                ok=run(ROOT/f'BRAN_NHANES_V5_SUBTYPE_ADMISSION_ATTEMPT{args.attempt}',
                    ROOT/'private_artifacts'/f'bran_nhanes_v5_subtype_admission_attempt{args.attempt}')
        except Exception:pass
    print(json.dumps({'status':'completed_source_admission' if ok else 'not_completed',**FLAGS}))
    return 0 if ok else 1


if __name__=='__main__':raise SystemExit(main())
