"""Runner for the D13 renal course analysis from cached data, with an independent full replay."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import bran_renal_continuation_d13 as kernel
import run_bran_renal_context_d9_attempt2 as bridge
import run_bran_clinical_trajectory_t2 as t2
import run_bran_eicu_trajectory_t5 as t5
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'BRAN_RENAL_CONTINUATION_D13_ATTEMPT1'
REPLAY = ROOT / 'BRAN_RENAL_CONTINUATION_D13_ATTEMPT1_REPLAY.json'
SPEC = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-09-30/D13_RENAL_LIVER_FOLLOWTHROUGH.txt'
ERROR = 'bran_renal_continuation_d13_runner_failed'
CODE = ('bran_renal_continuation_d13.py', 'test_bran_renal_continuation_d13.py',
        'run_bran_renal_continuation_d13.py', 'test_run_bran_renal_continuation_d13.py',
        'bran_mimic_linked_snapshot_contract_v1.py',
        'run_bran_renal_context_d9_attempt2.py',
        'run_bran_multisource_retinal_features_v2.py')
FLAGS = {'patient_level_output_emitted': False, 'small_cells_emitted': False,
         'source_rows_rescanned': False, 'encoder_refitted': False,
         'groups_refitted': False, 'prior_d9_score_reused': False,
         'independent_validation': False, 'causal_effect_established': False}
PHASES = ('authentication', 'cached_join', 'mimic_role0_readout',
          'mimic_role2_effect', 'eicu_role2_effect', 'post_authentication',
          'completed', 'independent_replay')


def require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def read(path):
    with path.open('r') as stream:
        return json.load(stream)


def regular(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def protocol(binding):
    import scipy
    import sklearn
    return {'schema': 'bran-renal-continuation-d13-protocol-v1',
        'status': 'frozen_before_course_fit_or_effect', 'binding': binding,
        'spec_sha256': sha(SPEC), 'code_sha256': {name: sha(ROOT / name) for name in CODE},
        'frame': 'R7_attempt1_fold0', 'family_position': 2,
        'field': 'creatinine', 'early_window_index': 0, 'late_window_index': 1,
        'metric': 'last', 'timing_metric': 'last_specimen_minutes',
        'outcome': 'late_last_minus_early_last_mg_dL',
        'readout_fit': 'mimic_role0_only', 'readout_alpha': 1.0,
        'baseline_log_creatinine_knots': [0.10, 0.50, 0.90],
        'evaluation_role': 2, 'draws': 1000,
        'seeds': {'mimic': 20261301, 'eicu': 20261302},
        'primary_holm_family_size': 2,
        'primary_p_method': kernel.P_METHOD,
        'secondary_labels': ['full_window', 'elapsed_rate'],
        'new_raw_source_scan': False, 'threads': 2,
        'runtime': {'numpy': np.__version__, 'scipy': scipy.__version__,
                    'sklearn': sklearn.__version__}, **FLAGS}


def admitted(aggregates):
    a2, a6 = aggregates
    for aggregate, family in ((a2, t2.t1.FAMILIES[2]), (a6, t5.FAMILIES[2])):
        for index, window in ((12, 'early'), (13, 'late')):
            row = aggregate['results'][index]
            require(row['family'] == family and row['field'] == 'creatinine'
                    and row['window'] == window and row['result']['status'] == 'evaluated')


def subset(base, mask):
    require(type(mask) is np.ndarray and mask.dtype == bool
            and mask.shape == (len(base['roles']),))
    return {key: value[mask] for key, value in base.items()}


def course_slice(frame, arrays, selected, selected_mask):
    """Slice only requested rows, so role 2 outcomes are not passed to fitting."""
    require(selected_mask.shape == (len(selected),) and selected_mask.dtype == bool)
    local = selected[selected_mask]
    parent = arrays['parent_row'][local]
    col = t2.t1.m1.FIELDS.index('creatinine')
    expected = np.where(frame['observed'][parent, col]
                        & (frame['values'][parent, col] > 0)
                        & np.isfinite(arrays['end_minutes'][local]),
                        frame['values'][parent, col], np.nan)
    cached = arrays['baseline'][local, 0]
    require(np.array_equal(expected, cached, equal_nan=True))
    j = t2.t1.FIELDS.index('creatinine')
    last = t2.t1.METRICS.index('last')
    stamp = t2.t1.METRICS.index('last_specimen_minutes')
    return {'early': arrays['metrics'][local, j, 0, last],
            'late': arrays['metrics'][local, j, 1, last],
            'early_minutes': arrays['metrics'][local, j, 0, stamp],
            'late_minutes': arrays['metrics'][local, j, 1, stamp],
            'early_count': arrays['counts'][local, j, 0],
            'late_count': arrays['counts'][local, j, 1],
            'end_minutes': arrays['end_minutes'][local]}


def evaluate(parents, callback):
    callback('cached_join')
    staged = bridge.baseline_join(parents)
    frame_m, arrays_m, _base_m, selected_m = bridge.full_source('mimic', staged['mimic'], parents)
    baseline_m = staged['mimic'][3]
    role0 = baseline_m['roles'] == 0
    callback('mimic_role0_readout')
    model, reason = kernel.fit_readout(subset(baseline_m, role0),
                                      course_slice(frame_m, arrays_m, selected_m, role0))
    if model is None:
        require(type(reason) is str)
        reports = {source: kernel.unsupported(source, reason) for source in ('mimic', 'eicu')}
        return kernel.holm_two(reports)
    callback('mimic_role2_effect')
    reports = {'mimic': kernel.analyze_source(
        model, baseline_m, course_slice(frame_m, arrays_m, selected_m,
                                         np.ones(len(selected_m), dtype=bool)),
        'mimic', 20261301)}
    callback('eicu_role2_effect')
    frame_e, arrays_e, _base_e, selected_e = bridge.full_source('eicu', staged['eicu'], parents)
    baseline_e = staged['eicu'][3]
    reports['eicu'] = kernel.analyze_source(
        model, baseline_e, course_slice(frame_e, arrays_e, selected_e,
                                         np.ones(len(selected_e), dtype=bool)),
        'eicu', 20261302)
    return kernel.holm_two(reports)


def validate_aggregate(aggregate, protocol_hash):
    require(type(aggregate) is dict and set(aggregate) ==
            {'schema', 'protocol_sha256', 'results', *FLAGS}
            and aggregate['schema'] == 'bran-renal-continuation-d13-aggregate-v1'
            and aggregate['protocol_sha256'] == protocol_hash
            and all(aggregate[key] is value for key, value in FLAGS.items()))
    kernel.validate_aggregate(aggregate['results'])
    json.dumps(aggregate, allow_nan=False)


def progress(owner, phase):
    require(phase in PHASES)
    owner['phase'] = phase
    write_json(OUT / 'progress.next.json', {'phase': phase, 'pid': os.getpid(), **FLAGS})
    os.replace(OUT / 'progress.next.json', OUT / 'progress.json')


def run(owner):
    require(not OUT.exists() and not OUT.is_symlink() and not REPLAY.exists())
    binding, parents, _p6, aggregates = bridge.cached_closure()
    admitted(aggregates)
    frozen = protocol(binding)
    OUT.mkdir(mode=0o700)
    owner['owned'] = True
    write_json(OUT / 'protocol.json', frozen)
    progress(owner, 'authentication')
    reports = evaluate(parents, lambda phase: progress(owner, phase))
    progress(owner, 'post_authentication')
    again, _, _, again_aggregates = bridge.cached_closure()
    require(again == binding and protocol(again) == frozen)
    admitted(again_aggregates)
    aggregate = {'schema': 'bran-renal-continuation-d13-aggregate-v1',
                 'protocol_sha256': sha(OUT / 'protocol.json'),
                 'results': reports, **FLAGS}
    validate_aggregate(aggregate, sha(OUT / 'protocol.json'))
    write_json(OUT / 'aggregate.json', aggregate)
    progress(owner, 'completed')
    terminal = {'status': 'completed_pending_independent_replay',
                'protocol_sha256': sha(OUT / 'protocol.json'),
                'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS}
    write_json(OUT / 'completed.json', terminal)
    return terminal


def audit_preflight():
    require(not REPLAY.exists() and not (OUT / 'audit_failure.json').exists())
    bridge.closed_dir(OUT, {'protocol.json', 'aggregate.json', 'progress.json', 'completed.json'})
    binding, parents, _p6, aggregates = bridge.cached_closure()
    admitted(aggregates)
    frozen = read(OUT / 'protocol.json')
    aggregate = read(OUT / 'aggregate.json')
    terminal = read(OUT / 'completed.json')
    require(frozen == protocol(binding))
    validate_aggregate(aggregate, sha(OUT / 'protocol.json'))
    require(terminal == {'status': 'completed_pending_independent_replay',
        'protocol_sha256': sha(OUT / 'protocol.json'),
        'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS})
    return binding, parents, frozen, aggregate, terminal


def audit(preflight):
    binding, parents, frozen, aggregate, terminal = preflight
    replayed = evaluate(parents, lambda phase: None)
    require(replayed == aggregate['results'])
    again, _, _, again_aggregates = bridge.cached_closure()
    require(again == binding and protocol(again) == frozen)
    admitted(again_aggregates)
    receipt = {'status': 'independent_cached_source_readout_bootstrap_replay_passed',
               'protocol_sha256': terminal['protocol_sha256'],
               'aggregate_sha256': terminal['aggregate_sha256'], **FLAGS}
    write_json(REPLAY, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    owner = {'owned': False, 'phase': 'authentication'}
    audit_started = False
    with quiet():
        try:
            require(args.run != args.audit)
            with LOCK.open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with threadpool_limits(limits=2):
                    if args.audit:
                        preflight = audit_preflight()
                        audit_started = True
                        owner['phase'] = 'independent_replay'
                        result = audit(preflight)
                    else:
                        result = run(owner)
        except BaseException as exc:
            sites, tb = [], exc.__traceback__
            while tb:
                path = Path(tb.tb_frame.f_code.co_filename)
                if path.parent == ROOT and path.suffix == '.py':
                    sites.append({'module': path.name, 'line': tb.tb_lineno})
                tb = tb.tb_next
            result = {'status': 'technical_failure', 'phase': owner['phase'],
                      'code_sites': sites, **FLAGS}
            if owner['owned'] and not (OUT / 'completed.json').exists():
                write_json(OUT / 'failure.json', result)
            elif audit_started and OUT.is_dir() and not (OUT / 'audit_failure.json').exists() and not REPLAY.exists():
                write_json(OUT / 'audit_failure.json', result)
    print(json.dumps(result, sort_keys=True))
    return 1 if result['status'] == 'technical_failure' else 0


if __name__ == '__main__':
    raise SystemExit(main())
