"""Source-only feasibility check of the D11 platelet course in the fixed M1 cohort.

This runner never loads a BRAN vector or retains a patient-level output file.
The source scan and all patient-level objects remain local and private.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_platelet_trajectory_l09 as l09
import bran_platelet_course_d11 as d11
import run_bran_mimic_broad_admission_m1 as m1
import run_bran_mimic_broad_state_m2 as m2
import run_bran_r7_clinical_s4 as s4
from bran_clinical_source_reader_v1 import _event_numeric_key
from bran_joint_lab_online_v1 import authenticate_code_binding, convert_joint_bound_event
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json


ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'BRAN_PLATELET_COURSE_D11_PREFLIGHT_ATTEMPT1'
ERROR = 'bran_platelet_course_d11_preflight_failed'
CODE = ('run_bran_platelet_course_d11_preflight.py',
        'test_run_bran_platelet_course_d11_preflight.py',
        'bran_platelet_course_d11.py', 'test_bran_platelet_course_d11.py',
        'bran_platelet_trajectory_l09.py', 'test_bran_platelet_trajectory_l09.py',
        'bran_clinical_source_reader_v1.py', 'bran_joint_lab_online_v1.py',
        'bran_clinical_semantics_v1.py', 'bran_clinical_chemistry_semantics_v1.py',
        'bran_cbc_event_adapter_v1.py', 'bran_cbc_chemistry_snapshot_v1.py',
        'BRAN_CLINICAL_DISCOVERY_2026-09-30/D11_PLATELET_READY.txt')
ROLE_FLOORS = (100, 40, 100)
DISCLOSURE_FLOOR = 20
PLATELET_CODE = '51265'
ROLE_NAMES = ('role0', 'role1', 'role2')
FLAGS = {'patient_level_output_emitted': False, 'model_inference_performed': False,
         'effect_estimation_performed': False, 'training_exposure_changed': False}
PHASES = ('authentication', 'source_scan', 'independent_source_replay', 'terminal')


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def phase(owner, name):
    require(name in PHASES and OUT.is_dir() and not OUT.is_symlink())
    owner['phase'] = name
    value = {'schema': 'bran-platelet-course-d11-preflight-progress',
             'phase': name, **FLAGS}
    temporary = OUT / 'progress.next.json'
    require(not temporary.exists() and not temporary.is_symlink())
    write_json(temporary, value)
    os.replace(temporary, OUT / 'progress.json')


def validate_progress(value):
    require(type(value) is dict and set(value) == {'schema', 'phase', *FLAGS}
            and value['schema'] == 'bran-platelet-course-d11-preflight-progress'
            and value['phase'] in PHASES
            and all(value[key] is flag for key, flag in FLAGS.items()))


def bindings():
    m1_aggregate, m1_terminal = m1.authenticate()
    s4.authenticate()
    p1 = m1._read_json(m1.OUT / 'protocol.json')
    p4 = m1._read_json(s4.OUT / 'protocol.json')
    source = m2.source_receipt()
    require(p4['binding']['sources']['mimic']['source'] == source)
    mapping = m1.parent.mapping()
    require(mapping.get(PLATELET_CODE) == 'plt')
    require(m1._json_digest(sorted(mapping.items())) == p1['dependency_binding']['mapping_sha256'])
    require(m1_aggregate['private_sha256']['cohort.npz'] == source['private_sha256'])
    require(m1_terminal['status'] == 'authenticated_completed')
    return {'m1_source': source, 's4_protocol_sha256': sha(s4.OUT / 'protocol.json'),
            's4_completed_sha256': sha(s4.OUT / 'completed.json'),
            'source_sha256': p1['dependency_binding']['source_sha256'],
            'mapping_sha256': p1['dependency_binding']['mapping_sha256'],
            'code_sha256': {name: sha(ROOT / name) for name in CODE}}


def protocol(binding):
    return {'schema': 'bran-platelet-course-d11-preflight-protocol',
            'status': 'frozen_before_serial_platelet_rows', 'binding': binding,
            'source': 'mimiciv', 'cbc_itemid': PLATELET_CODE,
            'platelet_unit': '10^3/uL', 'roles': list(ROLE_NAMES),
            'complete_primary_days': [2, 3, 5, 6],
            'complete_role_floors': list(ROLE_FLOORS),
            'disclosure_floor': DISCLOSURE_FLOOR,
            'baseline_low_exclusive': d11.BASELINE_LOW,
            'baseline_available_by_minutes': l09.LANDMARK_MINUTES,
            'source_only': True, **FLAGS}


def load_cohort(binding):
    path = m1.PRIVATE / 'cohort.npz'
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    require(path.stat().st_mode & 0o777 == 0o600)
    require(sha(path) == binding['m1_source']['private_sha256'])
    cohort = m1._load_private(path)
    require(sha(path) == binding['m1_source']['private_sha256'])
    require(np.isin(cohort['roles'], (0, 1, 2)).all())
    return cohort


def admission_metadata(cohort, rows):
    """Find only the original selected admission and its documented end."""
    wanted = {str(ep): i for i, ep in enumerate(cohort['episode'])}
    require(len(wanted) == len(cohort['episode']))
    found = set()
    meta = {}
    for row in rows:
        require(set(row) == set(m1.source.OUTCOME_COLUMNS))
        ep = _event_numeric_key(row, 'hadm_id')
        if ep not in wanted:
            continue
        i = wanted[ep]
        require(ep not in found and _event_numeric_key(row, 'subject_id') == cohort['person'][i])
        found.add(ep)
        end = m1.source.classify_landmark_outcome(row)
        if end.status not in ('eligible_survival', 'eligible_death'):
            continue
        start = m1.source._naive_iso_datetime(row['admittime'])
        require(start is not None and end.end_minutes is not None and end.end_minutes > 1440)
        meta[ep] = (i, str(cohort['person'][i]), start, float(end.end_minutes))
    require(found == set(wanted))
    return meta


def eligible_baselines(cohort, meta):
    j = m1.FIELDS.index('plt')
    selected = {}
    for ep, (i, person, start, end) in meta.items():
        if not cohort['observed'][i, j]:
            continue
        value = float(cohort['values'][i, j])
        specimen = float(cohort['specimen_minutes'][i, j])
        available = float(cohort['available_minutes'][i, j])
        require(math.isfinite(value) and value > 0 and math.isfinite(specimen)
                and math.isfinite(available) and 0 <= specimen <= available <= 1440)
        if value < d11.BASELINE_LOW:
            selected[ep] = (i, person, start, end, (value, specimen, available))
    return selected


def scan(rows, selected, mapping):
    require(mapping.get(PLATELET_CODE) == 'plt')
    bound = authenticate_code_binding('mimic', {PLATELET_CODE: 'plt'})
    events = {ep: [] for ep in selected}
    for row in rows:
        require(set(row) == set(m1.source.LAB_COLUMNS))
        if row['itemid'] != PLATELET_CODE:
            continue
        ep = _event_numeric_key(row, 'hadm_id')
        if ep not in selected:
            continue
        _, person, start, end, _ = selected[ep]
        if _event_numeric_key(row, 'subject_id') != person:
            continue
        chart = m1.source._naive_iso_datetime(row['charttime'])
        stored = m1.source._naive_iso_datetime(row['storetime'])
        if chart is None or stored is None:
            continue
        specimen = (chart - start).total_seconds() / 60.0
        available = (stored - start).total_seconds() / 60.0
        if not 1440 < specimen <= available <= min(end, l09.LAST_MINUTES):
            continue
        event = convert_joint_bound_event('mimic', ep, person, row['itemid'],
            row['valuenum'], row['valueuom'], specimen, 1, bound)
        if event is None or event.canonical_value <= 0:
            continue
        events[ep].append((float(event.canonical_value), specimen, available))
    return events


def private_support(cohort, selected, events):
    """Return only the role totals used by the Boolean support output."""
    role_total = np.bincount(cohort['roles'], minlength=3)
    baseline = np.zeros(3, dtype=np.int64)
    complete = np.zeros(3, dtype=np.int64)
    for ep, (i, _, _, end, base) in selected.items():
        role = int(cohort['roles'][i])
        baseline[role] += 1
        course = d11.derive(l09.summarize(base, end, events[ep]))
        if course.primary_observed:
            complete[role] += 1
    return role_total, baseline, complete


def support_panel(role_total, baseline, complete):
    """Only fixed support booleans, with joint complementary suppression."""
    arrays = [np.asarray(x) for x in (role_total, baseline, complete)]
    require(all(x.shape == (3,) and x.dtype.kind in 'iu' and (x >= 0).all() for x in arrays))
    total, base, full = arrays
    require((full <= base).all() and (base <= total).all())
    cells = np.concatenate((base, total-base, full, base-full))
    if (cells < DISCLOSURE_FLOOR).any():
        return {'status': 'suppressed_small_cell_or_complement',
                'baseline_eligible': None, 'complete_primary': None,
                'all_roles_complete': None}
    baseline_flags = {name: bool(base[j] >= ROLE_FLOORS[j]) for j, name in enumerate(ROLE_NAMES)}
    complete_flags = {name: bool(full[j] >= ROLE_FLOORS[j]) for j, name in enumerate(ROLE_NAMES)}
    baseline_flags['overall'] = bool(base.sum() >= sum(ROLE_FLOORS))
    complete_flags['overall'] = bool(full.sum() >= sum(ROLE_FLOORS))
    return {'status': 'released', 'baseline_eligible': baseline_flags,
            'complete_primary': complete_flags,
            'all_roles_complete': bool(all(complete_flags[name] for name in ROLE_NAMES))}


def validate_aggregate(value):
    require(type(value) is dict and set(value) == {'schema', 'status', 'support', *FLAGS})
    require(value['schema'] == 'bran-platelet-course-d11-preflight'
            and value['status'] == 'completed_source_only')
    require(all(value[key] is flag for key, flag in FLAGS.items()))
    panel = value['support']
    require(type(panel) is dict and set(panel) ==
            {'status', 'baseline_eligible', 'complete_primary', 'all_roles_complete'})
    if panel['status'] == 'suppressed_small_cell_or_complement':
        require(all(panel[k] is None for k in
                    ('baseline_eligible', 'complete_primary', 'all_roles_complete')))
    else:
        require(panel['status'] == 'released')
        for key in ('baseline_eligible', 'complete_primary'):
            item = panel[key]
            require(type(item) is dict and set(item) == {*ROLE_NAMES, 'overall'}
                    and all(type(v) is bool for v in item.values()))
        require(type(panel['all_roles_complete']) is bool
                and panel['all_roles_complete'] is all(panel['complete_primary'][k] for k in ROLE_NAMES))


def verify_bindings(p):
    require(p == protocol(bindings()))
    for name in ('admissions', 'labs', 'lab_dictionary'):
        require(sha(m1.SOURCE_INPUTS[name]) == p['binding']['source_sha256'][name])


def compute_source_support(binding):
    """Repeat the source projection locally without retaining patient output."""
    cohort = load_cohort(binding)
    meta = admission_metadata(cohort,
        m1._read_rows('admissions', m1.source.OUTCOME_COLUMNS, m1.LIMITS['admissions']))
    selected = eligible_baselines(cohort, meta)
    mapping = m1.parent.mapping()
    require(m1._json_digest(sorted(mapping.items())) == binding['mapping_sha256'])
    events = scan(m1._read_rows('labs', m1.source.LAB_COLUMNS, m1.LIMITS['labs']),
                  selected, mapping)
    return support_panel(*private_support(cohort, selected, events))


def audit(pending=None):
    names = {'protocol.json', 'aggregate.json', 'progress.json'} | (
        {'completed.json'} if pending is None else set())
    require(OUT.is_dir() and not OUT.is_symlink() and {p.name for p in OUT.iterdir()} == names)
    progress = m1._read_json(OUT / 'progress.json')
    validate_progress(progress)
    require(progress['phase'] == 'independent_source_replay' if pending is not None
            else progress['phase'] in ('independent_source_replay', 'terminal'))
    p = m1._read_json(OUT / 'protocol.json')
    verify_bindings(p)
    a = m1._read_json(OUT / 'aggregate.json')
    validate_aggregate(a)
    require(a['support'] == compute_source_support(p['binding']))
    verify_bindings(p)
    terminal = pending if pending is not None else m1._read_json(OUT / 'completed.json')
    require(terminal == {'status': 'authenticated_completed',
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'aggregate_sha256': sha(OUT / 'aggregate.json'),
        'patient_level_output_emitted': False})
    return a, terminal


def run(owner):
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    owner['owned'] = True
    phase(owner, 'authentication')
    b = bindings()
    p = protocol(b)
    write_json(OUT / 'protocol.json', p)
    verify_bindings(p)
    phase(owner, 'source_scan')
    panel = compute_source_support(b)
    aggregate = {'schema': 'bran-platelet-course-d11-preflight',
                 'status': 'completed_source_only', 'support': panel, **FLAGS}
    validate_aggregate(aggregate)
    verify_bindings(p)
    write_json(OUT / 'aggregate.json', aggregate)
    phase(owner, 'independent_source_replay')
    terminal = {'status': 'authenticated_completed',
                'protocol_sha256': sha(OUT / 'protocol.json'),
                'aggregate_sha256': sha(OUT / 'aggregate.json'),
                'patient_level_output_emitted': False}
    audit(terminal)
    write_json(OUT / 'completed.json', terminal)
    phase(owner, 'terminal')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    owner = {'owned': False, 'phase': 'authentication'}
    ok = False
    with quiet(), threadpool_limits(limits=2):
        try:
            with LOCK.open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit_only:
                    phase(owner, 'independent_source_replay')
                    audit()
                    phase(owner, 'terminal')
                else:
                    run(owner)
                ok = True
        except BaseException:
            if owner['owned']:
                if (OUT / 'completed.json').exists():
                    os.replace(OUT / 'completed.json', OUT / 'rejected_completed.json')
                write_json(OUT / 'failure.json', {'status': 'technical_failure',
                    'phase': owner['phase'], 'reason': ERROR, **FLAGS})
    print(json.dumps({'status': 'authenticated_completed' if ok else 'closed_failure_or_busy',
                      'study': 'platelet_course_d11_preflight', **FLAGS}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
