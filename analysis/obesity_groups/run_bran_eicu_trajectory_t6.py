"""Applies the T2 MIMIC readouts unchanged to the existing R7 eICU test frame (T6)."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import bran_eicu_trajectory_t6 as kernel
import run_bran_eicu_trajectory_t5 as t5
import run_bran_clinical_trajectory_t2 as t2
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'BRAN_EICU_TRAJECTORY_T6_ATTEMPT1'
PRIVATE = ROOT / 'private_artifacts' / 'bran_eicu_trajectory_t6_attempt1'
ERROR = 'bran_eicu_trajectory_t6_contract_failed'
CODE = ('BRAN_EICU_TRAJECTORY_T6_DESIGN.md', 'bran_eicu_trajectory_t6.py',
        'test_bran_eicu_trajectory_t6.py', 'run_bran_eicu_trajectory_t6.py',
        'test_run_bran_eicu_trajectory_t6.py', 'run_bran_eicu_trajectory_t6_attempt1.sh')
FLAGS = {'patient_level_output_emitted': False, 'encoder_refitted': False,
         'groups_refitted': False, 'readouts_refitted': False,
         'encoder_unseen_validation': False, 'new_subtypes_established': False}
PHASES = ('authentication', 'frame_join', 'endpoint_transport', 'private_write',
          'post_authentication', 'completed')
read = t5.read


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def endpoint_ids():
    return [(f, a, w) for f in t5.FAMILIES for a in t5.FIELDS for w in t5.t1.WINDOWS]


def bindings():
    t5_terminal = t5.audit()
    t5_replay = read(ROOT / 'BRAN_EICU_TRAJECTORY_T5_REPLAY.json')
    require(t5_replay == {'status': 'independent_cached_summary_replay_passed',
        'terminal': t5_terminal, 'patient_level_output_emitted': False})
    parents = t2.authenticate_inputs()
    t2.freeze_or_verify(parents)
    a = read(t2.OUT / 'aggregate.json'); t2.validate_report(a)
    p = read(t2.OUT / 'protocol.json')
    require(a['protocol_sha256'] == sha(t2.OUT / 'protocol.json'))
    require({x.name for x in t2.OUT.iterdir()} == {'protocol.json', 'aggregate.json',
                                               'completed.json', 'progress.json'})
    old_terminal = read(t2.OUT / 'completed.json')
    require(old_terminal == {'status': 'completed_pending_independent_replay',
        'aggregate_sha256': sha(t2.OUT / 'aggregate.json'),
        'protocol_sha256': sha(t2.OUT / 'protocol.json'), **t2.FLAGS})
    replay = read(ROOT / 'BRAN_CLINICAL_TRAJECTORY_T2_REPLAY.json')
    require(replay == {'status': 'independent_replay_passed',
        'aggregate_sha256': sha(t2.OUT / 'aggregate.json'),
        'protocol_sha256': sha(t2.OUT / 'protocol.json'), **t2.FLAGS})
    rp = t2.PRIVATE / 'readouts.joblib'; t5.t1.regular(rp, 0o600)
    require(sha(rp) == a['readout_objects_sha256'])
    require(p['checkpoint_sha256'] == read(t5.OUT / 'protocol.json')['binding']['checkpoint_sha256'])
    e2_pin = read(t5.OUT / 'protocol.json')['binding']['e2_private_sha256']
    require(e2_pin == parents['S4'][0]['binding']['sources']['eicu']['source']['private_sha256'])
    return {'t5_terminal': t5_terminal, 't2_terminal': old_terminal,
        't2_readouts_sha256': sha(rp), 'checkpoint_sha256': p['checkpoint_sha256'],
        't5_private_sha256': read(t5.OUT / 'aggregate.json')['private_sha256'],
        'e2_cohort_sha256': e2_pin,
        't2_replay_sha256': sha(ROOT / 'BRAN_CLINICAL_TRAJECTORY_T2_REPLAY.json'),
        't5_replay_sha256': sha(ROOT / 'BRAN_EICU_TRAJECTORY_T5_REPLAY.json'),
        'code_sha256': {n: sha(ROOT / n) for n in CODE}}, parents


def protocol(b):
    import scipy, sklearn
    return {'schema': 'bran-eicu-trajectory-t6-protocol',
        'status': 'frozen_before_eicu_associations', 'binding': b,
        'frame': 'R7_attempt1_fold0', 'endpoints': [list(x) for x in endpoint_ids()],
        'bootstrap_draws': 1000, 'seed_base': 942601,
        'primary_holm_family_size': 15, 'secondary_holm_family_size': 75,
        'readout_fit_source': 'MIMIC_IV_T2_only', 'evaluation_source': 'eICU_S4_test_role_only',
        'time_origin_shift': 'hospital_admission_to_selected_ICU_admission',
        'diabetes_definition_shift': 'type2_or_unspecified_to_APACHE_any_type',
        'runtime': {'numpy': np.__version__, 'scipy': scipy.__version__,
                    'sklearn': sklearn.__version__}, **FLAGS}


def validate_join(frame, a, c, selected, local_rows):
    require(np.array_equal(selected, local_rows)
            and np.array_equal(a['row_binding'], c['row_binding']))
    source_rows = np.flatnonzero(frame['source'] == 1)
    require((local_rows >= 0).all() and (local_rows < len(source_rows)).all()
            and np.array_equal(a['parent_row'], source_rows[local_rows]))
    parent = a['parent_row']
    for key in ('roles', 'membership'):
        require(np.array_equal(a[key], c[key]) and np.array_equal(a[key], frame[key][parent]))
    for key in ('values', 'observed'):
        require(np.array_equal(frame[key][parent], c[key]))
    require((frame['source'][parent] == 1).all())


def load_inputs(b, parents):
    frame, _ = t2.join_inputs(parents)
    path = t5.PRIVATE / 'trajectories.npz'; t5.t1.regular(path, 0o600)
    require(sha(path) == b['t5_private_sha256'])
    with np.load(path, allow_pickle=False) as h:
        a = {k: h[k] for k in h.files}
    t5.t1.validate_arrays(a)
    local_rows = a['parent_row'].copy()
    source_rows = np.flatnonzero(frame['source'] == 1)
    require((local_rows < len(source_rows)).all())
    a['parent_row'] = source_rows[local_rows]
    c, selected = t5.load_cohort(read(t5.OUT / 'protocol.json')['binding'])
    validate_join(frame, a, c, selected, local_rows)
    path = t2.PRIVATE / 'readouts.joblib'
    require(sha(path) == b['t2_readouts_sha256'])
    objects = joblib.load(path)
    require(type(objects) is dict and set(objects) == set(range(18))
            and sha(path) == b['t2_readouts_sha256'])
    return frame, a, objects


def evaluate(b, parents, callback=None):
    frame, a, objects = load_inputs(b, parents)
    reports = []; predictions = []; index = 0
    for old_family, family in zip(t2.t1.FAMILIES, t5.FAMILIES):
        base, selected = t2.family_inputs(frame, a, old_family)
        for field in t5.FIELDS:
            for window in t5.t1.WINDOWS:
                if callback is not None:
                    callback(index)
                values = t2.endpoint_inputs(base, a, selected, field, window, 942601 + index)
                report, pred = kernel.analyze(**values, objects=objects[index])
                reports.append({'family': family, 'field': field, 'window': window,
                    'primary': field == 'creatinine' and window == 'early', 'result': report})
                predictions.append(pred); index += 1
    t2.adjust(reports)
    require(sha(t2.PRIVATE / 'readouts.joblib') == b['t2_readouts_sha256'])
    return reports, predictions


def validate_report(a):
    require(set(a) == {'schema', 'results', 'predictions_sha256', 'protocol_sha256', *FLAGS}
            and a['schema'] == 'bran-eicu-trajectory-t6'
            and all(a[k] is v for k, v in FLAGS.items()))
    require([(r['family'], r['field'], r['window']) for r in a['results']] == endpoint_ids())
    for row in a['results']:
        require(set(row) == {'family', 'field', 'window', 'primary', 'result'}
                and row['primary'] == (row['field'] == 'creatinine' and row['window'] == 'early'))
        r = row['result']; require(r['patient_level_output_emitted'] is False)
        if r['status'] in ('unsupported_endpoint', 'original_readout_unavailable'):
            require(set(r) == {'status', 'patient_level_output_emitted'}); continue
        require(r['status'] == 'evaluated' and set(r) == {'status', 'patient_level_output_emitted',
            'support', 'group_status', 'arms', 'contrasts', 'profiles', 'full_window_sensitivity'})
        require(set(r['support']) == {'known_lower_bound_20', 'test_lower_bound_20'}
            and all(type(v) is int and v >= 40 and v % 20 == 0 for v in r['support'].values())
            and r['support']['known_lower_bound_20'] >= 400)
        allowed_arms = {'context', 'context_state', 'context_bran', 'context_raw', 'context_state_bran'}
        require({'context', 'context_state'} <= set(r['arms']) <= allowed_arms)
        for arm in r['arms'].values():
            require(set(arm) == {'mae', 'rmse', 'bias_prediction_minus_observed', 'mae_ci95'}
                and arm['mae'] >= 0 and arm['rmse'] >= 0 and len(arm['mae_ci95']) == 2
                and 0 <= arm['mae_ci95'][0] <= arm['mae_ci95'][1])
        require(set(r['contrasts']) == set(t2.kernel.CONTRASTS))
        for c in r['contrasts'].values():
            if c['status'] == 'not_available':
                require(set(c) == {'status'}); continue
            require(set(c) == {'status', 'mae_reduction', 'ci95', 'p_centered_bootstrap',
                'p_paired_t', 'valid_bootstraps', 'p_holm'} and c['status'] == 'available'
                and c['valid_bootstraps'] == 1000 and len(c['ci95']) == 2
                and c['ci95'][0] <= c['ci95'][1] and 0 <= c['p_centered_bootstrap'] <= 1
                and 0 <= c['p_paired_t'] <= c['p_holm'] <= 1)
        require(set(r['group_status']) == set(r['profiles']) == {'bran', 'raw'})
        for p in r['profiles'].values():
            if p['status'] != 'descriptive_only':
                require(set(p) == {'status'}); continue
            require(set(p) == {'status', 'groups', 'availability'})
            for g in p['groups']:
                require(set(g) == {'group', 'observed_people_lower_bound_20', 'baseline_mean',
                    'change_mean', 'clinical_residual_mean', 'clinical_residual_ci95_descriptive',
                    'followup_test_count_mean'} and g['observed_people_lower_bound_20'] >= 20
                    and g['observed_people_lower_bound_20'] % 20 == 0)
            avail = p['availability']
            if avail['status'] == 'released':
                require(set(avail) == {'status', 'observed_lower_bounds_20', 'unobserved_lower_bounds_20'}
                    and all(type(v) is int and v >= 20 and v % 20 == 0 for k in
                    ('observed_lower_bounds_20', 'unobserved_lower_bounds_20') for v in avail[k]))
            else:
                require(avail == {'status': 'suppressed_entire_availability_table'})
        full = r['full_window_sensitivity']
        if full['status'] == 'released':
            require(set(full) == {'status', 'people_lower_bound_20', 'arms'}
                and full['people_lower_bound_20'] >= 40 and full['people_lower_bound_20'] % 20 == 0
                and set(full['arms']) == set(r['arms']))
            for arm in full['arms'].values():
                require(set(arm) == {'mae', 'rmse', 'bias_prediction_minus_observed'}
                    and arm['mae'] >= 0 and arm['rmse'] >= 0)
        else:
            require(full == {'status': 'suppressed_full_window_support'})
    json.dumps(a, allow_nan=False)


def same_predictions(left, right):
    require(len(left) == len(right) == 18)
    for a, b in zip(left, right):
        require(set(a) == set(b))
        if not a:
            continue
        require(set(a) == {'test_mask', 'predictions'}
                and np.array_equal(a['test_mask'], b['test_mask'])
                and set(a['predictions']) == set(b['predictions']))
        for k in a['predictions']:
            require(np.array_equal(a['predictions'][k], b['predictions'][k]))


def phase(owner, name, index=None):
    require(name in PHASES and (index is None or type(index) is int and 0 <= index < 18))
    owner['phase'] = name
    write_json(OUT / 'progress.next.json', {'phase': name, 'endpoint_index': index,
        'pid': os.getpid(), **FLAGS})
    os.replace(OUT / 'progress.next.json', OUT / 'progress.json')


def audit():
    require(OUT.is_dir() and not OUT.is_symlink() and {x.name for x in OUT.iterdir()} ==
            {'protocol.json', 'aggregate.json', 'progress.json', 'completed.json'})
    b, parents = bindings(); require(read(OUT / 'protocol.json') == protocol(b))
    a = read(OUT / 'aggregate.json'); validate_report(a)
    require(a['protocol_sha256'] == sha(OUT / 'protocol.json'))
    path = PRIVATE / 'predictions.joblib'; t5.t1.regular(path, 0o600)
    require(PRIVATE.is_dir() and not PRIVATE.is_symlink()
            and PRIVATE.stat().st_mode & 0o777 == 0o700
            and {x.name for x in PRIVATE.iterdir()} == {'predictions.joblib'}
            and sha(path) == a['predictions_sha256'])
    results, pred = evaluate(b, parents)
    require(results == a['results']); same_predictions(pred, joblib.load(path))
    require(sha(path) == a['predictions_sha256'])
    q = read(OUT / 'progress.json')
    require(set(q) == {'phase', 'endpoint_index', 'pid', *FLAGS}
        and q['phase'] == 'completed' and q['endpoint_index'] is None
        and type(q['pid']) is int and q['pid'] > 0
        and all(q[k] is v for k, v in FLAGS.items()))
    terminal = read(OUT / 'completed.json')
    require(terminal == {'status': 'completed_pending_independent_replay',
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS})
    return {'status': 'independent_predictions_and_aggregate_replay_passed', 'terminal': terminal, **FLAGS}


def run(owner):
    require(not OUT.exists() and not OUT.is_symlink()
            and not PRIVATE.exists() and not PRIVATE.is_symlink())
    OUT.mkdir(mode=0o700); owner['owned'] = True; phase(owner, 'authentication')
    b, parents = bindings(); write_json(OUT / 'protocol.json', protocol(b))
    phase(owner, 'frame_join')
    results, pred = evaluate(b, parents, lambda i: phase(owner, 'endpoint_transport', i))
    phase(owner, 'private_write'); require(PRIVATE.parent.is_dir() and not PRIVATE.parent.is_symlink())
    PRIVATE.mkdir(mode=0o700); path = PRIVATE / 'predictions.joblib'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as h:
        joblib.dump(pred, h, compress=3)
    same_predictions(pred, joblib.load(path)); phase(owner, 'post_authentication')
    require(bindings()[0] == b)
    a = {'schema': 'bran-eicu-trajectory-t6', 'results': results,
         'predictions_sha256': sha(path), 'protocol_sha256': sha(OUT / 'protocol.json'), **FLAGS}
    validate_report(a); write_json(OUT / 'aggregate.json', a); phase(owner, 'completed')
    write_json(OUT / 'completed.json', {'status': 'completed_pending_independent_replay',
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS})


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args(); owner = {'owned': False, 'phase': 'authentication'}; ok = False
    with quiet(), threadpool_limits(limits=1):
        try:
            with LOCK.open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit_only:
                    receipt = ROOT / 'BRAN_EICU_TRAJECTORY_T6_REPLAY.json'
                    require(not receipt.exists() and not receipt.is_symlink())
                    write_json(receipt, audit())
                else:
                    run(owner)
                ok = True
        except BaseException:
            if owner['owned']:
                write_json(OUT / 'failure.json', {'status': 'technical_failure',
                    'phase': owner['phase'], 'reason': ERROR, **FLAGS})
    print(json.dumps({'status': 'completed' if ok else 'closed_failure_or_busy',
                     'study': 'eicu_trajectory_t6', **FLAGS}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
