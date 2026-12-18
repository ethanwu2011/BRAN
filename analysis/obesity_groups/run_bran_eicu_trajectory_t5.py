"""Checks of eICU follow-up data bound to the source hashes (T5). No model or association fitting."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import numpy as np

import bran_eicu_trajectory_t5 as adapter
import bran_eicu_discovery_bridge_v1 as bridge
import bran_eicu_chemistry_adapter_e2 as chemistry
import bran_multisource_clinical_inputs_s1 as frame_inputs
import run_bran_eicu_discovery_admission_e2 as e2
import run_bran_clinical_trajectory_t1 as t1
import run_bran_r7_clinical_s4 as s4
from bran_clinical_source_reader_v1 import iter_projected_csv, build_episode_links
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'BRAN_EICU_TRAJECTORY_T5_ATTEMPT1'
PRIVATE = ROOT / 'private_artifacts' / 'bran_eicu_trajectory_t5_attempt1'
ERROR = 'bran_eicu_trajectory_t5_contract_failed'
FIELDS = t1.FIELDS
FAMILIES = ('apache_diabetes_any_type', 'heart_failure', 'chronic_kidney_disease')
FLAGS = dict(t1.FLAGS)
CODE = ('BRAN_EICU_TRAJECTORY_T5_DESIGN.md', 'bran_eicu_trajectory_t5.py',
        'test_bran_eicu_trajectory_t5.py', 'run_bran_eicu_trajectory_t5.py',
        'test_run_bran_eicu_trajectory_t5.py', 'run_bran_eicu_trajectory_t5_attempt1.sh')
PHASES = ('authentication', 'episode_linkage', 'serial_laboratory_scan',
          'baseline_replay', 'private_summary', 'post_authentication', 'completed')
S4_PINS = {'protocol.json': '6ee6ddf9c8c0a7459f17f054106e6b2df9d47568a66e2c76a5e903f1f13e25b9',
           'aggregate.json': '1b9fb33574a61e5769aed3d3f485ae1fbaee4c354b72c73d1256a99f4a950a64'}
read = t1.read


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def bindings():
    aggregate, terminal = e2.authenticate()
    ep = read(e2.OUT / 'protocol.json')
    for name, pin in S4_PINS.items():
        require(sha(s4.OUT / name) == pin)
    sp = read(s4.OUT / 'protocol.json')
    st = read(s4.OUT / 'completed.json')
    require(not (s4.OUT / 'failure.json').exists() and st == {
        'status': 'authenticated_completed', 'protocol_sha256': S4_PINS['protocol.json'],
        'aggregate_sha256': S4_PINS['aggregate.json'], 'patient_level_output_emitted': False})
    source = sp['binding']['sources']['eicu']['source']
    require(source['protocol_sha256'] == terminal['protocol_sha256']
            and source['aggregate_sha256'] == terminal['aggregate_sha256']
            and source['private_sha256'] == aggregate['private_sha256']
            and source['terminal_sha256'] == sha(e2.OUT / 'completed.json')
            and sp['frame'] == 'R7_attempt1_fold0')
    for name, pin in sp['binding']['code_sha256'].items():
        require(sha(ROOT / name) == pin)
    names = set(CODE) | set(ep['code_sha256']) | {
        'bran_multisource_clinical_inputs_s1.py', 'bran_clinical_trajectory_t1.py',
        'run_bran_clinical_trajectory_t1.py'}
    return {'e2_terminal': terminal, 'e2_private_sha256': aggregate['private_sha256'],
            's4_pins': S4_PINS, 's4_terminal_sha256': sha(s4.OUT / 'completed.json'),
            'source_sha256': {k: ep['source_sha256'][k] for k in ('patient', 'lab')},
            'code_sha256': {n: sha(ROOT / n) for n in sorted(names)},
            'checkpoint_sha256': sp['binding']['R7']['checkpoint_sha256']}


def protocol(b):
    return {'schema': 'bran-eicu-trajectory-t5-protocol',
            'status': 'frozen_before_later_source_rows', 'binding': b,
            'source': 'eicu', 'families': list(FAMILIES), 'fields': list(FIELDS),
            'units': ['mg/dL', 'mEq/L', 'mEq/L'],
            'window_minutes': [[1440, 4320], [4320, 10080]],
            'origin': 'selected_ICU_admission', 'stop': 'selected_ICU_discharge',
            'baseline': 'unchanged_E2_latest_observed_by_24h_replayed_exactly',
            'roles': 'unchanged_S4_eicu_source_person_roles',
            'diabetes_definition': 'APACHE_any_type_not_type2_specific',
            'frame': 'R7_attempt1_fold0_no_new_inference',
            'encoder_exposed_source': True, 'group_discovery_exposed_source': True,
            'count_release': 'independently_floored_20_suppress_below20_not_additive',
            'max_lab_rows': e2.LIMITS['lab'], **FLAGS}


def load_cohort(b):
    path = e2.PRIVATE / 'cohort.npz'
    t1.regular(path, 0o600)
    require(sha(path) == b['e2_private_sha256'])
    with np.load(path, allow_pickle=False) as h:
        all_rows = {k: h[k] for k in h.files}
    e2.validate_arrays(all_rows)
    require(sha(path) == b['e2_private_sha256'])
    membership = all_rows['membership'].copy()
    membership[:, 0] = all_rows['apache_diabetes_indicator'] == 1
    roles = frame_inputs._eicu_roles(all_rows['person'])
    selected = np.flatnonzero(membership.any(1))
    c = {k: v[selected].copy() for k, v in all_rows.items()}
    c['membership'] = membership[selected]
    c['roles'] = roles[selected]
    c['row_binding'] = np.asarray([hashlib.sha256(
        ('bran-t5-eicu\0' + str(p) + '\0' + str(e)).encode()).hexdigest()
        for p, e in zip(c['person'], c['episode'])], dtype='U64')
    return c, selected


def episode_metadata(c, rows):
    wanted = {str(ep): i for i, ep in enumerate(c['episode'])}
    require(len(wanted) == len(c['episode']))
    seen = set(); meta = {}; link_rows = []
    for row in rows:
        require(set(row) == set(bridge.PATIENT_COLUMNS))
        ep = row['patientunitstayid']
        if ep not in wanted:
            continue
        i = wanted[ep]; require(ep not in seen); seen.add(ep)
        e = bridge.parse_patient(row)
        for name in ('person', 'episode', 'hospital_stay', 'hospital'):
            require(getattr(e, name) == str(c[name][i]))
        require(bridge.eligible_at_landmark(e, int(c['observed'][i].sum())))
        meta[ep] = (i, e.unit_end)
        link_rows.append(row)
    require(seen == set(wanted))
    return meta, build_episode_links('eicu', link_rows, [])


def scan(rows, c, meta, links, progress=None):
    # The original baseline is not reconstructed from follow-up values. Later
    # deltas are computed only after the independent first-day replay passes.
    accumulators = {ep: t1.kernel.TrajectoryAccumulator(end, {})
                    for ep, (_, end) in meta.items()}
    panels = {}
    for n, row in enumerate(rows, 1):
        if progress is not None and n % 1_000_000 == 0:
            progress(n)
        ep = row['patientunitstayid']
        if ep not in meta or row['labtypeid'] != '1' or row['labname'] not in FIELDS:
            continue
        baseline = chemistry.observed_chemistry_before_landmark(row, links)
        if baseline is not None:
            e2.e1.update_panel(panels, baseline)
        event = adapter.observed_followup(row, links, meta[ep][1])
        if event is not None:
            accumulators[ep].add(event)
    verify_baseline(c, panels)
    return accumulators


def verify_baseline(c, panels):
    for i, ep in enumerate(c['episode']):
        for field in FIELDS:
            j = chemistry.FIELDS.index(field)
            item = panels.get(str(ep), {}).get(j)
            observed = item is not None and item[2]
            require(bool(c['observed'][i, j]) == observed)
            if observed:
                require(float(c['values'][i, j]) == item[1])


def baseline_and_end(c, meta):
    n = len(c['episode'])
    end = np.full(n, np.nan); base = np.full((n, 3), np.nan)
    for _, (i, stop) in meta.items():
        end[i] = stop
        for j, field in enumerate(FIELDS):
            k = chemistry.FIELDS.index(field)
            if c['observed'][i, k] and c['values'][i, k] > 0:
                base[i, j] = c['values'][i, k]
    return base, end


def pack(c, parent, meta, acc):
    n = len(parent); base, end = baseline_and_end(c, meta)
    a = {'parent_row': np.asarray(parent, dtype=np.int64),
         'row_binding': c['row_binding'].copy(), 'membership': c['membership'].copy(),
         'roles': c['roles'].copy(), 'end_minutes': end, 'baseline': base,
         'counts': np.zeros((n, 3, 2), dtype=np.int64),
         'metrics': np.full((n, 3, 2, len(t1.METRICS)), np.nan)}
    for ep, (i, _) in meta.items():
        result = acc[ep].finish()
        for j, field in enumerate(FIELDS):
            for w, window in enumerate(t1.WINDOWS):
                x = result.windows[window].fields[field]
                a['counts'][i, j, w] = x.observed_count
                for k, name in enumerate(t1.METRICS[:8]):
                    value = getattr(x, name)
                    if value is not None:
                        a['metrics'][i, j, w, k] = value
                if x.observed_count and np.isfinite(base[i, j]):
                    a['metrics'][i, j, w, 8:] = (
                        a['metrics'][i, j, w, [3, 2, 1]] - base[i, j])
    t1.validate_arrays(a)
    return a


def coverage(a):
    result = t1.coverage(a)
    return {new: result[old] for new, old in zip(FAMILIES, t1.FAMILIES)}


def aggregate(a, path):
    return {'schema': 'bran-eicu-trajectory-t5', 'status': 'completed_qualification_only',
            'private_sha256': sha(path), 'coverage': coverage(a),
            'source_baseline_replay_exact': True, 's4_roles_preserved': True, **FLAGS}


def phase(owner, name, bucket=None):
    require(name in PHASES and (bucket is None or type(bucket) is int and bucket % 1_000_000 == 0))
    owner['phase'] = name
    write_json(OUT / 'progress.next.json', {'phase': name, 'pid': os.getpid(),
        'processed_rows_lower_bound_million': bucket, **FLAGS})
    os.replace(OUT / 'progress.next.json', OUT / 'progress.json')


def patient_rows():
    return iter_projected_csv(e2.INPUTS['patient'], bridge.PATIENT_COLUMNS,
                              max_rows=e2.LIMITS['patient'])


def audit(pending=None):
    expected = {'protocol.json', 'aggregate.json', 'progress.json'}
    if pending is None:
        expected.add('completed.json')
    require(OUT.is_dir() and not OUT.is_symlink()
            and {p.name for p in OUT.iterdir()} == expected)
    p = read(OUT / 'protocol.json'); b = p['binding']
    require(p == protocol(bindings()))
    require(PRIVATE.is_dir() and not PRIVATE.is_symlink()
            and PRIVATE.stat().st_mode & 0o777 == 0o700
            and {p.name for p in PRIVATE.iterdir()} == {'trajectories.npz'})
    path = PRIVATE / 'trajectories.npz'; t1.regular(path, 0o600)
    with np.load(path, allow_pickle=False) as h:
        a = {k: h[k] for k in h.files}
    t1.validate_arrays(a)
    c, parent = load_cohort(b)
    require(np.array_equal(a['parent_row'], parent))
    for key in ('row_binding', 'membership', 'roles'):
        require(np.array_equal(a[key], c[key]))
    meta, _ = episode_metadata(c, patient_rows())
    base, end = baseline_and_end(c, meta)
    require(np.array_equal(a['baseline'], base, equal_nan=True)
            and np.array_equal(a['end_minutes'], end, equal_nan=True))
    require(read(OUT / 'aggregate.json') == aggregate(a, path))
    q = read(OUT / 'progress.json')
    require(set(q) == {'phase', 'pid', 'processed_rows_lower_bound_million', *FLAGS}
            and q['phase'] == 'completed' and type(q['pid']) is int and q['pid'] > 0
            and q['processed_rows_lower_bound_million'] is None
            and all(q[k] is v for k, v in FLAGS.items()))
    terminal = pending if pending is not None else read(OUT / 'completed.json')
    require(terminal == {'status': 'authenticated_completed',
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'aggregate_sha256': sha(OUT / 'aggregate.json'), 'patient_level_output_emitted': False})
    return terminal


def run(owner):
    require(not OUT.exists() and not OUT.is_symlink()
            and not PRIVATE.exists() and not PRIVATE.is_symlink())
    OUT.mkdir(mode=0o700); owner['owned'] = True; phase(owner, 'authentication')
    b = bindings(); write_json(OUT / 'protocol.json', protocol(b))
    c, parent = load_cohort(b); phase(owner, 'episode_linkage')
    meta, links = episode_metadata(c, patient_rows())
    phase(owner, 'serial_laboratory_scan', 0)
    acc = scan(iter_projected_csv(e2.INPUTS['lab'], bridge.LAB_COLUMNS,
        max_rows=e2.LIMITS['lab']), c, meta, links,
        lambda n: phase(owner, 'serial_laboratory_scan', n))
    phase(owner, 'baseline_replay'); phase(owner, 'private_summary')
    a = pack(c, parent, meta, acc)
    require(PRIVATE.parent.is_dir() and not PRIVATE.parent.is_symlink())
    PRIVATE.mkdir(mode=0o700); path = PRIVATE / 'trajectories.npz'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as h:
        np.savez_compressed(h, **a)
    phase(owner, 'post_authentication')
    write_json(OUT / 'aggregate.json', aggregate(a, path)); phase(owner, 'completed')
    terminal = {'status': 'authenticated_completed',
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'aggregate_sha256': sha(OUT / 'aggregate.json'), 'patient_level_output_emitted': False}
    audit(terminal); write_json(OUT / 'completed.json', terminal)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args(); owner = {'owned': False, 'phase': 'authentication'}; ok = False
    with quiet():
        try:
            with LOCK.open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit_only:
                    terminal = audit()
                    write_json(ROOT / 'BRAN_EICU_TRAJECTORY_T5_REPLAY.json', {
                        'status': 'independent_cached_summary_replay_passed',
                        'terminal': terminal, 'patient_level_output_emitted': False})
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
                     'study': 'eicu_trajectory_t5', **FLAGS}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
