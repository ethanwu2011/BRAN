"""Checks of hash-bound, non-mortality serial laboratory outcomes (T1)."""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np

import bran_clinical_trajectory_t1 as kernel
import run_bran_mimic_broad_admission_m1 as m1
from bran_clinical_source_reader_v1 import _event_numeric_key
from bran_joint_lab_online_v1 import authenticate_code_binding, convert_joint_bound_event
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'BRAN_CLINICAL_TRAJECTORY_T1_ATTEMPT1'
PRIVATE = ROOT / 'private_artifacts' / 'bran_clinical_trajectory_t1_attempt1'
FIELDS = ('creatinine', 'sodium', 'potassium')
WINDOWS = ('early', 'late')
UPPER = (4320., 10080.)
FAMILIES = tuple(m1.FAMILIES)
ERROR = 'bran_clinical_trajectory_t1_contract_failed'
FLAGS = {'patient_level_output_emitted': False, 'model_inference_performed': False,
         'clustering_performed': False, 'performance_evaluation_performed': False,
         'new_subtypes_established': False, 'training_exposure_changed': False}
CODE = ('BRAN_CLINICAL_TRAJECTORY_T1_DESIGN.md', 'bran_clinical_trajectory_t1.py',
        'test_bran_clinical_trajectory_t1.py', 'run_bran_clinical_trajectory_t1.py',
        'test_run_bran_clinical_trajectory_t1.py', 'run_bran_clinical_trajectory_t1_attempt1.sh',
        'bran_clinical_chemistry_semantics_v1.py')
PHASES = ('authentication', 'admission_linkage', 'serial_laboratory_scan',
          'private_summary', 'post_authentication', 'completed')
METRICS = ('first', 'last', 'minimum', 'maximum', 'first_specimen_minutes', 'last_specimen_minutes',
           'min_specimen_minutes', 'max_specimen_minutes', 'change_of_max_from_baseline',
           'change_of_min_from_baseline', 'change_of_last_from_baseline')
KEYS = {'parent_row', 'row_binding', 'membership', 'roles', 'end_minutes', 'baseline',
        'counts', 'metrics'}


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def read(path):
    return m1._read_json(path)


def regular(path, mode=None):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    if mode is not None:
        require(path.stat().st_mode & 0o777 == mode)


def bindings():
    aggregate, terminal = m1.authenticate()
    protocol = read(m1.OUT / 'protocol.json')
    mapping = m1.parent.mapping()
    require(m1._json_digest(sorted(mapping.items())) == protocol['dependency_binding']['mapping_sha256'])
    return {'m1_protocol_sha256': sha(m1.OUT / 'protocol.json'),
            'm1_aggregate_sha256': sha(m1.OUT / 'aggregate.json'),
            'm1_completed_sha256': sha(m1.OUT / 'completed.json'),
            'm1_cohort_sha256': aggregate['private_sha256']['cohort.npz'],
            'source_sha256': protocol['dependency_binding']['source_sha256'],
            'mapping_sha256': protocol['dependency_binding']['mapping_sha256'],
            'code_sha256': {**protocol['code_sha256'], **{n: sha(ROOT / n) for n in CODE}},
            'terminal_authenticated': terminal['status'] == 'authenticated_completed'}


def protocol(b):
    return {'schema': 'bran-clinical-trajectory-t1-protocol',
            'status': 'frozen_before_later_laboratory_rows', 'binding': b,
            'source': 'mimiciv', 'families': list(FAMILIES), 'fields': list(FIELDS),
            'units': ['mg/dL', 'mEq/L', 'mEq/L'], 'window_minutes': [[1440,4320],[4320,10080]],
            'baseline': 'unchanged_M1_latest_observed_by_24h_positive_value',
            'observation_end': 'documented_discharge_or_death_existing_chronology_contract',
            'target_assay_truth': 'observed_original_measurements_only',
            'clinical_diagnosis_derived': False, 'role_selection_changed': False,
            'count_release': 'independent_lower_bounds_20_suppress_below_20_overlapping_not_additive',
            'max_lab_rows': m1.LIMITS['labs'], **FLAGS}


def load_cohort(b):
    path = m1.PRIVATE / 'cohort.npz'; regular(path, 0o600)
    require(sha(path) == b['m1_cohort_sha256'])
    c = m1._load_private(path)
    require(sha(path) == b['m1_cohort_sha256'])
    parent_rows = np.flatnonzero(c['membership'].any(axis=1))
    return {k: v[parent_rows] for k, v in c.items()}, parent_rows


def admission_metadata(c, rows):
    """Exact join on the selected person and admission. No new admission or outcome selection."""
    wanted = {str(ep): i for i, ep in enumerate(c['episode'])}
    require(len(wanted) == len(c['episode']))
    found = set(); meta = {}
    for row in rows:
        require(set(row) == set(m1.source.OUTCOME_COLUMNS))
        episode = _event_numeric_key(row, 'hadm_id')
        if episode not in wanted:
            continue
        i = wanted[episode]
        require(episode not in found and _event_numeric_key(row, 'subject_id') == c['person'][i])
        found.add(episode)
        end = m1.source.classify_landmark_outcome(row)
        if end.status not in ('eligible_survival', 'eligible_death'):
            continue
        start = m1.source._naive_iso_datetime(row['admittime'])
        require(start is not None and end.end_minutes is not None and end.end_minutes > 1440)
        meta[episode] = (i, str(c['person'][i]), start, float(end.end_minutes))
    require(found == set(wanted))
    return meta


def make_accumulators(c, meta):
    accumulators = {}
    for ep, (i, _, _, end) in meta.items():
        baselines = {}
        for field in FIELDS:
            j = m1.FIELDS.index(field)
            if c['observed'][i,j] and c['values'][i,j] > 0:
                baselines[field] = (float(c['values'][i,j]),
                    float(c['specimen_minutes'][i,j]), float(c['available_minutes'][i,j]))
        accumulators[ep] = kernel.TrajectoryAccumulator(end, baselines)
    return accumulators


def scan(rows, meta, accumulators, mapping, progress=None):
    selected = {code: field for code, field in mapping.items() if field in FIELDS}
    require(set(selected.values()) == set(FIELDS))
    bound = authenticate_code_binding('mimic', selected)
    for number, row in enumerate(rows, 1):
        if progress is not None and number % 1_000_000 == 0:
            progress(number)
        if row['itemid'] not in selected:
            continue
        ep = _event_numeric_key(row, 'hadm_id')
        if ep not in meta:
            continue
        _, person, start, end = meta[ep]
        if _event_numeric_key(row, 'subject_id') != person:
            continue
        chart = m1.source._naive_iso_datetime(row['charttime'])
        stored = m1.source._naive_iso_datetime(row['storetime'])
        if chart is None or stored is None:
            continue
        specimen = (chart-start).total_seconds()/60.
        available = (stored-start).total_seconds()/60.
        if not 1440 < specimen <= available <= min(end,10080.):
            continue
        event = convert_joint_bound_event('mimic', ep, person, row['itemid'], row['valuenum'],
            row['valueuom'], specimen, 1, bound)
        if event is None or event.canonical_value <= 0:
            continue
        accumulators[ep].add(kernel.TrajectoryEvent(selected[row['itemid']], float(event.canonical_value),
            specimen, available))


def pack(c, parent_rows, meta, accumulators):
    n = len(parent_rows)
    a = {'parent_row': np.asarray(parent_rows,dtype=np.int64), 'row_binding': c['row_binding'].copy(),
         'membership': c['membership'].copy(), 'roles': c['roles'].copy(),
         'end_minutes': np.full(n,np.nan), 'baseline': np.full((n,3),np.nan),
         'counts': np.zeros((n,3,2),dtype=np.int64),
         'metrics': np.full((n,3,2,len(METRICS)),np.nan)}
    for ep, (i,_,_,end) in meta.items():
        a['end_minutes'][i] = end
        for j,field in enumerate(FIELDS):
            original = m1.FIELDS.index(field)
            if c['observed'][i,original] and c['values'][i,original] > 0:
                a['baseline'][i,j] = c['values'][i,original]
        result = accumulators[ep].finish()
        for j,field in enumerate(FIELDS):
            for w,window in enumerate(WINDOWS):
                item = result.windows[window].fields[field]
                a['counts'][i,j,w] = item.observed_count
                for k,name in enumerate(METRICS):
                    value = getattr(item,name)
                    if value is not None:
                        a['metrics'][i,j,w,k] = value
    validate_arrays(a)
    return a


def validate_arrays(a):
    require(type(a) is dict and set(a) == KEYS)
    n = len(a['parent_row']); require(n > 0)
    schema = {'parent_row':((n,),np.int64),'row_binding':((n,),np.dtype('U64')),
              'membership':((n,3),bool),'roles':((n,),np.uint8),'end_minutes':((n,),np.float64),
              'baseline':((n,3),np.float64),'counts':((n,3,2),np.int64),
              'metrics':((n,3,2,len(METRICS)),np.float64)}
    for key,(shape,dtype) in schema.items():
        require(type(a[key]) is np.ndarray and a[key].shape == shape and a[key].dtype == dtype)
    require((np.diff(a['parent_row']) > 0).all() and (a['parent_row'] >= 0).all())
    require(len(set(a['row_binding'])) == n and all(m1._valid_hex(x) for x in a['row_binding'].tolist()))
    require(np.isin(a['roles'],(0,1,2)).all() and a['membership'].any(axis=1).all())
    end=a['end_minutes']; base=a['baseline']; counts=a['counts']; metrics=a['metrics']
    require(not np.isinf(end).any() and (end[np.isfinite(end)] > 1440).all())
    require(not np.isinf(base).any() and (base[np.isfinite(base)] > 0).all())
    require((counts >= 0).all() and not np.isinf(metrics).any())
    require((counts[~np.isfinite(end)] == 0).all() and np.isnan(base[~np.isfinite(end)]).all())
    require(np.isnan(metrics[counts == 0]).all())
    for j in range(3):
        for w,(lower,upper) in enumerate(((1440,4320),(4320,10080))):
            present = counts[:,j,w] > 0
            x = metrics[:,j,w]
            require(np.isfinite(x[present,:8]).all() and (x[present,:4] > 0).all())
            require((x[present,4:8] > lower).all() and (x[present,4:8] <= upper).all())
            require((x[present,4:8] <= end[present,None]).all())
            require((x[present,2] <= x[present,0]).all() and (x[present,0] <= x[present,3]).all())
            require((x[present,2] <= x[present,1]).all() and (x[present,1] <= x[present,3]).all())
            require((x[present,4] <= x[present,5]).all())
            has_base = present & np.isfinite(base[:,j]); missing_base=present & ~has_base
            require(np.isnan(x[missing_base,8:]).all())
            expected = x[has_base][:,[3,2,1]] - base[has_base,j,None]
            require(np.array_equal(x[has_base,8:],expected))


def coarse(n):
    n=int(n); require(n >= 0)
    return 20*(n//20) if n >= 20 else None


def coverage(a):
    validate_arrays(a); result={}
    for f,family in enumerate(FAMILIES):
        member=a['membership'][:,f]; known=np.isfinite(a['end_minutes']); per_field={}
        for j,field in enumerate(FIELDS):
            base=np.isfinite(a['baseline'][:,j]); follow=a['counts'][:,j] > 0
            per_field[field]={'baseline_people_lower_bound_20':coarse((member & base).sum()),
                'baseline_and_both_windows_lower_bound_20':coarse((member & base & follow.all(axis=1)).sum()),
                'windows':{window:{
                    'followup_people_lower_bound_20':coarse((member & follow[:,w]).sum()),
                    'baseline_and_followup_lower_bound_20':coarse((member & base & follow[:,w]).sum()),
                    'baseline_and_followup_full_window_time_lower_bound_20':coarse((member & base & follow[:,w] & (a['end_minutes'] >= UPPER[w])).sum())}
                    for w,window in enumerate(WINDOWS)}}
        result[family]={'selected_members_lower_bound_20':coarse(member.sum()),
            'known_observation_end_lower_bound_20':coarse((member & known).sum()),'fields':per_field}
    return result


def phase(owner,name,bucket=None):
    require(name in PHASES and (bucket is None or type(bucket) is int and bucket % 1_000_000 == 0))
    owner['phase']=name
    write_json(OUT/'progress.next.json',{'phase':name,'processed_rows_lower_bound_million':bucket,
        'pid':os.getpid(),**FLAGS})
    os.replace(OUT/'progress.next.json',OUT/'progress.json')


def write_private(a):
    require(PRIVATE.parent.is_dir() and not PRIVATE.parent.is_symlink())
    PRIVATE.mkdir(mode=0o700)
    path=PRIVATE/'trajectories.npz'
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
    with os.fdopen(fd,'wb') as stream:
        np.savez_compressed(stream,**a)
    return path


def audit(pending=None, *, check_sources=True):
    expected={'protocol.json','aggregate.json','progress.json'} | ({'completed.json'} if pending is None else set())
    require(OUT.is_dir() and not OUT.is_symlink() and {p.name for p in OUT.iterdir()} == expected)
    p=read(OUT/'protocol.json'); b=p['binding']; require(p == protocol(b))
    for name,pin in b['code_sha256'].items(): require(sha(ROOT/name) == pin)
    for filename,key in (('protocol.json','m1_protocol_sha256'),('aggregate.json','m1_aggregate_sha256'),('completed.json','m1_completed_sha256')):
        require(sha(m1.OUT/filename) == b[key])
    if check_sources:
        for name in ('admissions','labs','lab_dictionary'):
            require(sha(m1.SOURCE_INPUTS[name]) == b['source_sha256'][name])
    require(PRIVATE.is_dir() and not PRIVATE.is_symlink() and PRIVATE.stat().st_mode & 0o777 == 0o700
            and {q.name for q in PRIVATE.iterdir()} == {'trajectories.npz'})
    path=PRIVATE/'trajectories.npz'; regular(path,0o600)
    with np.load(path,allow_pickle=False) as handle: a={k:handle[k] for k in handle.files}
    c, parent_rows=load_cohort(b)
    require(np.array_equal(a['parent_row'],parent_rows))
    for key in ('row_binding','membership','roles'): require(np.array_equal(a[key],c[key]))
    meta=admission_metadata(c,m1._read_rows('admissions',m1.source.OUTCOME_COLUMNS,m1.LIMITS['admissions']))
    replay_end=np.full(len(parent_rows),np.nan); replay_base=np.full((len(parent_rows),3),np.nan)
    for _,(i,_,_,end) in meta.items():
        replay_end[i]=end
        for j,field in enumerate(FIELDS):
            original=m1.FIELDS.index(field)
            if c['observed'][i,original] and c['values'][i,original]>0:
                replay_base[i,j]=c['values'][i,original]
    require(np.array_equal(a['end_minutes'],replay_end,equal_nan=True)
            and np.array_equal(a['baseline'],replay_base,equal_nan=True))
    expected={'schema':'bran-clinical-trajectory-t1','status':'completed_qualification_only',
        'private_sha256':sha(path),'coverage':coverage(a),**FLAGS}
    require(read(OUT/'aggregate.json') == expected)
    progress=read(OUT/'progress.json')
    require(set(progress)=={'phase','processed_rows_lower_bound_million','pid',*FLAGS}
            and progress['phase']=='completed' and progress['processed_rows_lower_bound_million'] is None
            and type(progress['pid']) is int and progress['pid']>0
            and all(progress[k] is v for k,v in FLAGS.items()))
    terminal=pending if pending is not None else read(OUT/'completed.json')
    require(terminal=={'status':'authenticated_completed','protocol_sha256':sha(OUT/'protocol.json'),
        'aggregate_sha256':sha(OUT/'aggregate.json'),'patient_level_output_emitted':False})
    return expected,terminal


def run(owner):
    require(not OUT.exists() and not OUT.is_symlink() and not PRIVATE.exists() and not PRIVATE.is_symlink())
    OUT.mkdir(mode=0o700); owner['owned']=True; phase(owner,'authentication')
    b=bindings(); p=protocol(b); write_json(OUT/'protocol.json',p)
    c,parent_rows=load_cohort(b); phase(owner,'admission_linkage')
    meta=admission_metadata(c,m1._read_rows('admissions',m1.source.OUTCOME_COLUMNS,m1.LIMITS['admissions']))
    acc=make_accumulators(c,meta); mapping=m1.parent.mapping()
    require(m1._json_digest(sorted(mapping.items()))==b['mapping_sha256'])
    phase(owner,'serial_laboratory_scan',0)
    scan(m1._read_rows('labs',m1.source.LAB_COLUMNS,m1.LIMITS['labs']),meta,acc,mapping,
         lambda n:phase(owner,'serial_laboratory_scan',n))
    phase(owner,'private_summary'); a=pack(c,parent_rows,meta,acc); path=write_private(a)
    phase(owner,'post_authentication')
    write_json(OUT/'aggregate.json',{'schema':'bran-clinical-trajectory-t1',
        'status':'completed_qualification_only','private_sha256':sha(path),'coverage':coverage(a),**FLAGS})
    phase(owner,'completed')
    terminal={'status':'authenticated_completed','protocol_sha256':sha(OUT/'protocol.json'),
        'aggregate_sha256':sha(OUT/'aggregate.json'),'patient_level_output_emitted':False}
    audit(terminal); write_json(OUT/'completed.json',terminal)


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--audit-only',action='store_true')
    args=parser.parse_args(); owner={'owned':False,'phase':'authentication'}; ok=False
    with quiet():
        try:
            with LOCK.open('a+b') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if args.audit_only: audit()
                else: run(owner)
                ok=True
        except BaseException:
            if owner['owned']:
                if (OUT/'completed.json').exists():
                    os.replace(OUT/'completed.json',OUT/'rejected_completed.json')
                write_json(OUT/'failure.json',{'status':'technical_failure','phase':owner['phase'],
                    'reason':ERROR,**FLAGS})
    print(json.dumps({'status':'authenticated_completed' if ok else 'closed_failure_or_busy',
                      'study':'clinical_trajectory_t1',**FLAGS}))
    return 0 if ok else 1


if __name__=='__main__':
    raise SystemExit(main())
