"""Post hoc clinical effects in the fixed BRAN groups (DCP1). Uses cached data only."""
import argparse
import fcntl
import json
import os
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import run_bran_clinical_trajectory_t2 as t2
import run_bran_eicu_trajectory_t6 as t6
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'BRAN_CLINICAL_PROFILE_DCP1_ATTEMPT1'
REPLAY = ROOT / 'BRAN_CLINICAL_PROFILE_DCP1_REPLAY.json'
SPEC = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-09-30/DCP1_CLINICAL_PROFILE_SPECIFICATION.txt'
FLAGS = {'patient_level_output_emitted': False, 'small_cells_emitted': False,
         'encoder_fitted': False, 'readouts_fitted': False, 'groups_refitted': False,
         'independent_validation': False, 'novel_subtypes_established': False,
         'post_hoc_analysis': True}
CODE = ('run_bran_clinical_profile_contrasts_dcp1.py', 'bran_clinical_profile_contrasts_dcp1.py',
        'test_bran_clinical_profile_contrasts_dcp1.py', 'test_run_bran_clinical_profile_contrasts_dcp1.py',
        'run_bran_clinical_profile_contrasts_dcp1_attempt1.sh')
FAMILY_INDEX = (0, 2)
PHASES = ('authentication', 'cached_source_join', 'clinical_contrasts', 'post_authentication', 'completed')


def require(ok):
    if not ok:
        raise ValueError('dcp1_contract_failed') from None


def authenticate():
    binding, parents = t6.bindings()
    p, a, c = [t6.read(t6.OUT / name) for name in ('protocol.json', 'aggregate.json', 'completed.json')]
    t6.validate_report(a)
    require(p == t6.protocol(binding) and not (t6.OUT / 'failure.json').exists())
    require(c == {'status': 'completed_pending_independent_replay',
                  'aggregate_sha256': sha(t6.OUT / 'aggregate.json'),
                  'protocol_sha256': sha(t6.OUT / 'protocol.json'), **t6.FLAGS})
    r = t6.read(ROOT / 'BRAN_EICU_TRAJECTORY_T6_REPLAY.json')
    require(r == {'status': 'independent_predictions_and_aggregate_replay_passed', 'terminal': c, **t6.FLAGS})
    path = t6.PRIVATE / 'predictions.joblib'
    t2.t1.regular(path, 0o600)
    require(sha(path) == a['predictions_sha256'])
    closure = {**binding['code_sha256'], **{name: sha(ROOT / name) for name in CODE}}
    for runner in (t2, t6):
        old = t6.read(runner.OUT / 'protocol.json')
        closure.update(old.get('code_sha256', old.get('binding', {}).get('code_sha256', {})))
    for name, pin in closure.items():
        require(sha(ROOT / name) == pin)
    return {'t6_binding': binding, 't6_terminal': c,
            't6_replay_sha256': sha(ROOT / 'BRAN_EICU_TRAJECTORY_T6_REPLAY.json'),
            't6_predictions_sha256': a['predictions_sha256'],
            't2_aggregate_sha256': sha(t2.OUT / 'aggregate.json'),
            'spec_sha256': sha(SPEC), 'code_sha256': closure}, parents


def protocol(binding):
    import scipy, sklearn
    return {'schema': 'bran-clinical-profile-dcp1-protocol-v1', 'binding': binding,
            'frame': 'R7_attempt1_fold0', 'sources': ['mimic', 'eicu'],
            'diseases': ['diabetes', 'ckd'], 'fields': list(t2.t1.FIELDS),
            'windows': list(t2.t1.WINDOWS), 'groups': list(range(6)),
            'endpoint_count': 24, 'hypothesis_count': 360,
            'draws': 10000, 'seed_base': 20261001,
            'statistic': 'difference_in_mean_observed_minus_fixed_clinical_prediction',
            'test': 'welch_two_sided_with_family_wide_Holm',
            'runtime': {'numpy': np.__version__, 'scipy': scipy.__version__,
                        'sklearn': sklearn.__version__, 'threads': 2}, **FLAGS}


def residual_inputs(values, obj, saved, source_name, prior_result):
    """Reproduce existing predictions without fitting or rescanning outcomes."""
    n = len(values['roles'])
    known = np.isfinite(values['baseline']) & np.isfinite(values['target']) & (values['counts'] > 0)
    test = (values['roles'] == 2) & known
    admitted = prior_result.get('status') == 'evaluated' and prior_result.get('group_status', {}).get('bran') == 'admitted'
    if not admitted:
        return np.empty(0), np.empty(0, dtype=int), False
    require(values['groups']['bran'] is not None and values['groups']['bran'][1] == 6
            and 'context' in obj)
    o = obj['context']
    if source_name == 'mimic':
        require(np.array_equal(test, o['test_mask']))
        pred = o['model'].predict(o['scaler'].transform(values['context'])[test])
        require(np.array_equal(pred, o['test_predictions']))
    else:
        require(np.array_equal(test, saved['test_mask']))
        pred = o['model'].predict(o['scaler'].transform(values['context'][test]))
        require(np.array_equal(pred, saved['predictions']['context']))
    require(pred.shape == (int(test.sum()),) and np.isfinite(pred).all())
    residual = values['target'][test] - pred
    labels = values['groups']['bran'][0][test]
    old_groups = prior_result['profiles']['bran']['groups']
    require(len(old_groups) == 6)
    for i, row in enumerate(old_groups):
        subset = labels == i
        require(row['group'] == i and subset.sum() >= 20
                and np.isclose(float(residual[subset].mean()), row['clinical_residual_mean'], atol=1e-12, rtol=1e-12))
    return residual, labels, True


def evaluate(binding, parents, callback):
    import bran_clinical_profile_contrasts_dcp1 as kernel
    callback('cached_source_join')
    frame_m, a_m = t2.join_inputs(parents)
    frame_e, a_e, objects = t6.load_inputs(binding['t6_binding'], parents)
    saved_e = joblib.load(t6.PRIVATE / 'predictions.joblib')
    require(type(saved_e) is list and len(saved_e) == 18)
    old_m = t2.read(t2.OUT / 'aggregate.json')['results']
    old_e = t6.read(t6.OUT / 'aggregate.json')['results']
    results = []
    for source_name, frame, a, old in (('mimic', frame_m, a_m, old_m), ('eicu', frame_e, a_e, old_e)):
        for family_index, family_name in zip(FAMILY_INDEX, ('diabetes', 'ckd')):
            family = t2.t1.FAMILIES[family_index]
            base, selected = t2.family_inputs(frame, a, family)
            for field_index, field in enumerate(t2.t1.FIELDS):
                for window_index, window in enumerate(t2.t1.WINDOWS):
                    old_index = family_index * 6 + field_index * 2 + window_index
                    prior_result = old[old_index]['result']
                    values = t2.endpoint_inputs(base, a, selected, field, window, 20261001)
                    residuals, groups, admitted = residual_inputs(values, objects[old_index], saved_e[old_index], source_name, prior_result)
                    callback('clinical_contrasts', len(results))
                    report = kernel.summarize(residuals, groups, admitted, 20261001 + len(results) * 1009)
                    results.append({'source': source_name, 'family': family_name, 'field': field,
                                    'window': window, 'report': report})
    require(len(results) == 24)
    kernel.apply_holm([item['report'] for item in results])
    for row in results:
        kernel.validate(row['report'])
    return results


def progress(state, phase, index=None):
    require(phase in PHASES and (index is None or type(index) is int and 0 <= index < 24))
    state['phase'] = phase
    write_json(OUT / 'progress.next.json', {'phase': phase, 'endpoint_index': index, 'pid': os.getpid(), **FLAGS})
    os.replace(OUT / 'progress.next.json', OUT / 'progress.json')


def run(state):
    require(not OUT.exists() and not OUT.is_symlink())
    binding, parents = authenticate()
    OUT.mkdir(mode=0o700)
    state['owned'] = True
    p = protocol(binding)
    write_json(OUT / 'protocol.json', p)
    callback = lambda phase, index=None: progress(state, phase, index)
    callback('authentication')
    with threadpool_limits(limits=2):
        result = evaluate(binding, parents, callback)
    callback('post_authentication')
    require(authenticate()[0] == binding and protocol(binding) == p)
    aggregate = {'schema': 'bran-clinical-profile-dcp1-aggregate-v1', 'results': result,
                 'protocol_sha256': sha(OUT / 'protocol.json'),
                 'existing_predictions_reproduced': True, 'existing_profile_means_reproduced': True, **FLAGS}
    write_json(OUT / 'aggregate.json', aggregate)
    callback('completed')
    terminal = {'status': 'completed_pending_independent_replay',
                'protocol_sha256': sha(OUT / 'protocol.json'), 'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS}
    write_json(OUT / 'completed.json', terminal)
    return terminal


def audit():
    require(not REPLAY.exists() and set(p.name for p in OUT.iterdir()) == {'protocol.json', 'aggregate.json', 'completed.json', 'progress.json'})
    require(all(p.is_file() and not p.is_symlink() for p in OUT.iterdir()))
    binding, parents = authenticate()
    p, a, c = [t6.read(OUT / name) for name in ('protocol.json', 'aggregate.json', 'completed.json')]
    require(p == protocol(binding)
            and c == {'status': 'completed_pending_independent_replay', 'protocol_sha256': sha(OUT / 'protocol.json'),
                      'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS})
    require(set(a) == {'schema', 'results', 'protocol_sha256', 'existing_predictions_reproduced',
                       'existing_profile_means_reproduced', *FLAGS}
            and a['schema'] == 'bran-clinical-profile-dcp1-aggregate-v1'
            and a['protocol_sha256'] == c['protocol_sha256']
            and a['existing_predictions_reproduced'] is True and a['existing_profile_means_reproduced'] is True
            and all(a[k] is v for k, v in FLAGS.items()))
    with threadpool_limits(limits=2):
        require(evaluate(binding, parents, lambda *args: None) == a['results'])
    require(authenticate()[0] == binding)
    result = {'status': 'independent_cached_source_contrast_replay_passed',
              'protocol_sha256': c['protocol_sha256'], 'aggregate_sha256': c['aggregate_sha256'], **FLAGS}
    write_json(REPLAY, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    state = {'owned': False, 'phase': 'authentication'}
    with quiet():
        try:
            with LOCK.open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = audit() if args.audit else run(state)
        except BaseException as exc:
            sites, tb = [], exc.__traceback__
            while tb:
                path = Path(tb.tb_frame.f_code.co_filename)
                if path.parent == ROOT and path.suffix == '.py':
                    sites.append({'module': path.name, 'line': tb.tb_lineno})
                tb = tb.tb_next
            result = {'status': 'technical_failure', 'phase': state['phase'], 'code_sites': sites, **FLAGS}
            if state['owned'] and not (OUT / 'completed.json').exists():
                write_json(OUT / 'failure.json', result)
    print(json.dumps(result, sort_keys=True))
    return 1 if result['status'] == 'technical_failure' else 0


if __name__ == '__main__':
    raise SystemExit(main())
