"""Second run of the D9 renal context analysis on the fixed R7 clinical frame, from cached data only."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import run_bran_clinical_profile_contrasts_dcp1 as dcp1
import run_bran_clinical_trajectory_t2 as t2
import run_bran_eicu_trajectory_t5 as t5
import run_bran_eicu_trajectory_t6 as t6
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'BRAN_RENAL_CONTEXT_D9_ATTEMPT2'
REPLAY = ROOT / 'BRAN_RENAL_CONTEXT_D9_ATTEMPT2_REPLAY.json'
AUDIT_FAILURE = OUT / 'audit_failure.json'
SPEC = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-09-30/D9_RENAL_CLINICAL_DESIGN.txt'
CODE = ('run_bran_renal_context_d9_attempt2.py',
        'test_run_bran_renal_context_d9_attempt2.py',
        'run_bran_renal_context_d9.py', 'test_run_bran_renal_context_d9.py',
        'bran_renal_context_d9.py', 'test_bran_renal_context_d9.py',
        'run_bran_multisource_retinal_features_v2.py')
FLAGS = {'patient_level_output_emitted': False, 'small_cells_emitted': False,
         'source_rows_rescanned': False, 'encoder_refitted': False,
         'groups_refitted': False, 'clinical_readouts_refitted': False,
         'post_hoc_analysis': True, 'independent_validation': False,
         'causal_effect_established': False}
PHASES = ('authentication', 'cached_frame_join', 'outcome_blind_score',
          'support_gate', 'source_effects', 'post_authentication', 'completed')
ERROR = 'bran_renal_context_d9_contract_failed'


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def read(path):
    with path.open('r') as stream:
        return json.load(stream)


def regular(path, mode=None):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    if mode is not None:
        require(path.stat().st_mode & 0o777 == mode)


def closed_dir(path, names):
    require(path.is_dir() and not path.is_symlink()
            and {entry.name for entry in path.iterdir()} == set(names))
    for name in names:
        regular(path / name)


def code_hashes(pins):
    require(type(pins) is dict and pins)
    for name, pin in pins.items():
        require(type(name) is str and Path(name).name == name
                and type(pin) is str and len(pin) == 64)
        regular(ROOT / name)
        require(sha(ROOT / name) == pin)


def t5_t6_frame_binding(p5, p6, s4_protocol):
    """Accept only the two exact recorded labels for one verified R7 frame."""
    require(p5['frame'] == 'R7_attempt1_fold0_no_new_inference'
            and p6['frame'] == 'R7_attempt1_fold0')
    r7 = s4_protocol['binding']['R7']['checkpoint_sha256']
    require(p5['binding']['checkpoint_sha256'] == p6['binding']['checkpoint_sha256'] == r7)
    eicu = s4_protocol['binding']['sources']['eicu']['source']['private_sha256']
    require(p5['binding']['e2_private_sha256'] == p6['binding']['e2_cohort_sha256'] == eicu)


def cached_closure():
    """Check the completed outputs without calling the legacy audits that hash sources."""
    import bran_clinical_profile_contrasts_dcp1 as dcp1_kernel

    files = {'protocol.json', 'aggregate.json', 'progress.json', 'completed.json'}
    closed_dir(dcp1.OUT, files)
    p1, a1, c1 = (read(dcp1.OUT / name) for name in
                  ('protocol.json', 'aggregate.json', 'completed.json'))
    regular(dcp1.REPLAY)
    r1 = read(dcp1.REPLAY)
    require(p1 == dcp1.protocol(p1['binding'])
            and p1['frame'] == 'R7_attempt1_fold0'
            and a1['schema'] == 'bran-clinical-profile-dcp1-aggregate-v1'
            and a1['protocol_sha256'] == sha(dcp1.OUT / 'protocol.json')
            and len(a1['results']) == 24
            and all(a1[k] is v for k, v in dcp1.FLAGS.items()))
    for row in a1['results']:
        dcp1_kernel.validate(row['report'])
    require(c1 == {'status': 'completed_pending_independent_replay',
                   'protocol_sha256': sha(dcp1.OUT / 'protocol.json'),
                   'aggregate_sha256': sha(dcp1.OUT / 'aggregate.json'), **dcp1.FLAGS})
    require(r1 == {'status': 'independent_cached_source_contrast_replay_passed',
                   'protocol_sha256': c1['protocol_sha256'],
                   'aggregate_sha256': c1['aggregate_sha256'], **dcp1.FLAGS})
    require(sha(dcp1.SPEC) == p1['binding']['spec_sha256'])
    code_hashes(p1['binding']['code_sha256'])

    closed_dir(t6.OUT, files)
    p6, a6, c6 = (read(t6.OUT / name) for name in
                  ('protocol.json', 'aggregate.json', 'completed.json'))
    regular(ROOT / 'BRAN_EICU_TRAJECTORY_T6_REPLAY.json')
    r6 = read(ROOT / 'BRAN_EICU_TRAJECTORY_T6_REPLAY.json')
    require(p6 == t6.protocol(p6['binding']) and p6['frame'] == p1['frame'])
    t6.validate_report(a6)
    require(a6['protocol_sha256'] == sha(t6.OUT / 'protocol.json'))
    require(c6 == {'status': 'completed_pending_independent_replay',
                   'aggregate_sha256': sha(t6.OUT / 'aggregate.json'),
                   'protocol_sha256': sha(t6.OUT / 'protocol.json'), **t6.FLAGS})
    require(r6 == {'status': 'independent_predictions_and_aggregate_replay_passed',
                   'terminal': c6, **t6.FLAGS})
    b1, b6 = p1['binding'], p6['binding']
    require(b1['t6_binding'] == b6 and b1['t6_terminal'] == c6
            and b1['t6_replay_sha256'] == sha(ROOT / 'BRAN_EICU_TRAJECTORY_T6_REPLAY.json')
            and b1['t6_predictions_sha256'] == a6['predictions_sha256'])
    regular(t6.PRIVATE / 'predictions.joblib', 0o600)
    require(sha(t6.PRIVATE / 'predictions.joblib') == a6['predictions_sha256'])
    code_hashes(b6['code_sha256'])

    closed_dir(t2.OUT, files)
    p2, a2, c2 = (read(t2.OUT / name) for name in
                  ('protocol.json', 'aggregate.json', 'completed.json'))
    regular(ROOT / 'BRAN_CLINICAL_TRAJECTORY_T2_REPLAY.json')
    r2 = read(ROOT / 'BRAN_CLINICAL_TRAJECTORY_T2_REPLAY.json')
    t2.validate_report(a2)
    require(a2['protocol_sha256'] == sha(t2.OUT / 'protocol.json')
            and b1['t2_aggregate_sha256'] == sha(t2.OUT / 'aggregate.json')
            and p2['frame'] == p6['frame'])
    require(c2 == {'status': 'completed_pending_independent_replay',
                   'aggregate_sha256': sha(t2.OUT / 'aggregate.json'),
                   'protocol_sha256': sha(t2.OUT / 'protocol.json'), **t2.FLAGS})
    require(r2 == {'status': 'independent_replay_passed',
                   'aggregate_sha256': c2['aggregate_sha256'],
                   'protocol_sha256': c2['protocol_sha256'], **t2.FLAGS})
    require(b6['t2_terminal'] == c2
            and b6['t2_replay_sha256'] == sha(ROOT / 'BRAN_CLINICAL_TRAJECTORY_T2_REPLAY.json')
            and b6['t2_readouts_sha256'] == a2['readout_objects_sha256'])
    regular(t2.PRIVATE / 'readouts.joblib', 0o600)
    require(sha(t2.PRIVATE / 'readouts.joblib') == a2['readout_objects_sha256'])
    code_hashes(p2['code_sha256'])

    s4 = t2.s4
    t1 = t2.t1
    parents = {}
    for label, runner in (('S4', s4), ('T1', t1)):
        names = set(files)
        if label == 'S4':
            names |= {family + '.json' for family in s4.panel.FAMILIES}
        closed_dir(runner.OUT, names)
        pp = read(runner.OUT / 'protocol.json')
        aa = read(runner.OUT / 'aggregate.json')
        cc = read(runner.OUT / 'completed.json')
        aggregate_pin, protocol_pin = p2['parent_pins'][label]
        require(sha(runner.OUT / 'aggregate.json') == aggregate_pin
                and sha(runner.OUT / 'protocol.json') == protocol_pin)
        require(cc == {'status': 'authenticated_completed',
                       'protocol_sha256': protocol_pin,
                       'aggregate_sha256': aggregate_pin,
                       'patient_level_output_emitted': False})
        code_hashes(pp['binding']['code_sha256'])
        parents[label] = (pp, aa)
    require(p2 == json.loads(json.dumps(t2.make_protocol(parents))))
    ps, as4 = parents['S4']
    pt, at = parents['T1']
    require(ps['binding']['sources']['mimic']['source']['private_sha256']
            == pt['binding']['m1_cohort_sha256'])
    regular(s4.PRIVATE / 'state.npz', 0o600)
    regular(t1.PRIVATE / 'trajectories.npz', 0o600)
    require(sha(s4.PRIVATE / 'state.npz') == as4['private_state_sha256']
            and sha(t1.PRIVATE / 'trajectories.npz') == at['private_sha256'])
    for family in s4.panel.FAMILIES:
        regular(s4.OUT / (family + '.json'))
        regular(s4.PRIVATE / (family + '.joblib'), 0o600)
        component = read(s4.OUT / (family + '.json'))
        s4.validate_component(component, family)
        require(sha(s4.OUT / (family + '.json')) == as4['components_sha256'][family]
                and sha(s4.PRIVATE / (family + '.joblib'))
                == as4['private_objects_sha256'][family] == component['objects_sha256'])

    closed_dir(t5.OUT, files)
    p5, a5, c5 = (read(t5.OUT / name) for name in
                  ('protocol.json', 'aggregate.json', 'completed.json'))
    regular(ROOT / 'BRAN_EICU_TRAJECTORY_T5_REPLAY.json')
    r5 = read(ROOT / 'BRAN_EICU_TRAJECTORY_T5_REPLAY.json')
    t5_t6_frame_binding(p5, p6, ps)
    require(p5 == t5.protocol(p5['binding'])
            and a5['schema'] == 'bran-eicu-trajectory-t5'
            and a5['status'] == 'completed_qualification_only'
            and a5['private_sha256'] == b6['t5_private_sha256'])
    require(c5 == {'status': 'authenticated_completed',
                   'protocol_sha256': sha(t5.OUT / 'protocol.json'),
                   'aggregate_sha256': sha(t5.OUT / 'aggregate.json'),
                   'patient_level_output_emitted': False}
            and b6['t5_terminal'] == c5
            and b6['t5_replay_sha256'] == sha(ROOT / 'BRAN_EICU_TRAJECTORY_T5_REPLAY.json'))
    require(r5 == {'status': 'independent_cached_summary_replay_passed',
                   'terminal': c5, 'patient_level_output_emitted': False})
    regular(t5.PRIVATE / 'trajectories.npz', 0o600)
    require(sha(t5.PRIVATE / 'trajectories.npz') == b6['t5_private_sha256']
            and p5['binding']['e2_private_sha256'] == b6['e2_cohort_sha256']
            and ps['binding']['sources']['eicu']['source']['private_sha256']
            == b6['e2_cohort_sha256'])
    code_hashes(p5['binding']['code_sha256'])
    regular(t5.e2.PRIVATE / 'cohort.npz', 0o600)
    require(sha(t5.e2.PRIVATE / 'cohort.npz') == b6['e2_cohort_sha256'])
    return {'dcp1_protocol_sha256': c1['protocol_sha256'],
            'dcp1_aggregate_sha256': c1['aggregate_sha256'],
            'dcp1_replay_sha256': sha(dcp1.REPLAY),
            't6_protocol_sha256': c6['protocol_sha256'],
            't6_aggregate_sha256': c6['aggregate_sha256'],
            't6_replay_sha256': sha(ROOT / 'BRAN_EICU_TRAJECTORY_T6_REPLAY.json'),
            't2_protocol_sha256': c2['protocol_sha256'],
            't2_aggregate_sha256': c2['aggregate_sha256'],
            't2_replay_sha256': sha(ROOT / 'BRAN_CLINICAL_TRAJECTORY_T2_REPLAY.json'),
            's4_state_sha256': as4['private_state_sha256'],
            't2_readouts_sha256': a2['readout_objects_sha256'],
            't5_trajectories_sha256': b6['t5_private_sha256'],
            't6_predictions_sha256': a6['predictions_sha256']}, parents, p6, (a2, a6)


def protocol(binding):
    import scipy
    import sklearn
    return {'schema': 'bran-renal-context-d9-protocol-v1',
            'status': 'frozen_before_d9_private_analysis', 'binding': binding,
            'frame': 'R7_attempt1_fold0', 'source_order': ['mimic', 'eicu'],
            'family': 'ckd', 'target_field': 'creatinine', 'target_window': 'early',
            'target_unit': 'mg/dL', 'target_index': 12,
            'score_fit_source_role': 'mimic_ckd_role0_outcome_blind',
            'evaluation_role': 2, 'draws': 1000,
            'source_seeds': {'mimic': 20261009, 'eicu': 20261010},
            'new_raw_source_scan': False, 'threads': 2,
            'spec_sha256': sha(SPEC),
            'code_sha256': {name: sha(ROOT / name) for name in CODE},
            'runtime': {'numpy': np.__version__, 'scipy': scipy.__version__,
                        'sklearn': sklearn.__version__}, **FLAGS}


def baseline_inputs(frame, a, selected):
    """Return only source-aligned first-day data, never target or outcome arrays."""
    parent = a['parent_row'][selected]
    require(parent.ndim == 1 and parent.dtype == np.dtype('int64')
            and np.array_equal(frame['roles'][parent], a['roles'][selected])
            and np.array_equal(frame['membership'][parent], a['membership'][selected]))
    for j, field in enumerate(t2.t1.FIELDS):
        col = t2.t1.m1.FIELDS.index(field)
        expected = np.where(frame['observed'][parent, col]
                            & (frame['values'][parent, col] > 0),
                            frame['values'][parent, col], np.nan)
        cached = a['baseline'][selected, j]
        finite = np.isfinite(cached)
        require(not np.isinf(cached).any()
                and np.array_equal(cached[finite], expected[finite]))
    return {key: frame[key][parent] for key in
            ('state', 'values', 'observed', 'age_value', 'age_lower',
             'age_upper', 'age_kind', 'roles')}


def endpoint_admitted(aggregates):
    a2, a6 = aggregates
    for source, aggregate, family in (
            ('mimic', a2, t2.t1.FAMILIES[2]),
            ('eicu', a6, t5.FAMILIES[2])):
        row = aggregate['results'][12]
        require(row['family'] == family and row['field'] == 'creatinine'
                and row['window'] == 'early' and row['result']['status'] == 'evaluated')


def baseline_join(parents):
    """Read only cached first-day and row-binding NPZ members before outcomes."""
    ps, _ = parents['S4']
    pt, _ = parents['T1']
    frame = t2.s4.old.load_frame(ps['binding']['sources'])
    with np.load(t2.s4.PRIVATE / 'state.npz', allow_pickle=False) as h:
        require(h.files == ['state'])
        frame = t2.s4.replace_state(frame, h['state'])
    t2.s4.panel.check_frame(frame)
    keys = ('parent_row', 'row_binding', 'membership', 'roles', 'baseline')
    with np.load(t2.t1.PRIVATE / 'trajectories.npz', allow_pickle=False) as h:
        require(set(keys) <= set(h.files))
        mimic = {key: h[key] for key in keys}
    cohort, parent = t2.t1.load_cohort(pt['binding'])
    require(np.array_equal(mimic['parent_row'], parent))
    for key in ('row_binding', 'membership', 'roles'):
        require(np.array_equal(mimic[key], cohort[key]))
    require((frame['source'][parent] == 0).all())
    for key in ('values', 'observed', 'roles', 'membership'):
        require(np.array_equal(frame[key][parent], cohort[key], equal_nan=True))

    with np.load(t5.PRIVATE / 'trajectories.npz', allow_pickle=False) as h:
        require(set(keys) <= set(h.files))
        eicu = {key: h[key] for key in keys}
    local = eicu['parent_row'].copy()
    source_rows = np.flatnonzero(frame['source'] == 1)
    require(local.dtype == np.dtype('int64') and (local >= 0).all()
            and (local < len(source_rows)).all())
    eicu['parent_row'] = source_rows[local]
    p5 = read(t5.OUT / 'protocol.json')
    cohort_e, selected_e = t5.load_cohort(p5['binding'])
    t6.validate_join(frame, eicu, cohort_e, selected_e, local)
    result = {}
    for source, a, source_index in (('mimic', mimic, 0), ('eicu', eicu, 1)):
        selected = np.flatnonzero(a['membership'][:, 2])
        require(selected.size > 0 and
                (frame['source'][a['parent_row'][selected]] == source_index).all())
        result[source] = (frame, a, selected, baseline_inputs(frame, a, selected))
    return result


def full_source(source, staged, parents):
    """Load one source's later cache only after its baseline check passes."""
    frame, staged_a, staged_selected, staged_baseline = staged
    if source == 'mimic':
        full_frame, a = t2.join_inputs(parents)
        require(np.array_equal(full_frame['state'], frame['state']))
        require(np.array_equal(full_frame['values'], frame['values'], equal_nan=True))
        require(np.array_equal(full_frame['observed'], frame['observed']))
        frame = full_frame
    else:
        require(source == 'eicu')
        with np.load(t5.PRIVATE / 'trajectories.npz', allow_pickle=False) as h:
            a = {key: h[key] for key in h.files}
        t5.t1.validate_arrays(a)
        local = a['parent_row'].copy()
        source_rows = np.flatnonzero(frame['source'] == 1)
        require((local >= 0).all() and (local < len(source_rows)).all())
        a['parent_row'] = source_rows[local]
        p5 = read(t5.OUT / 'protocol.json')
        cohort, selected_e = t5.load_cohort(p5['binding'])
        t6.validate_join(frame, a, cohort, selected_e, local)
    for key in ('parent_row', 'row_binding', 'membership', 'roles', 'baseline'):
        require(np.array_equal(a[key], staged_a[key], equal_nan=True))
    base, selected = t2.family_inputs(frame, a, t2.t1.FAMILIES[2])
    require(np.array_equal(selected, staged_selected))
    current = baseline_inputs(frame, a, selected)
    for key in staged_baseline:
        require(np.array_equal(current[key], staged_baseline[key], equal_nan=True))
    return frame, a, base, selected


def source_target(frame, a, base, selected, seed):
    """Slice the original later course only after outcome-blind support is confirmed."""
    values = t2.endpoint_inputs(base, a, selected, 'creatinine', 'early', seed)
    field_index = t2.t1.FIELDS.index('creatinine')
    window_index = t2.t1.WINDOWS.index('early')
    col = t2.t1.m1.FIELDS.index('creatinine')
    parent = a['parent_row'][selected]
    expected = np.where(frame['observed'][parent, col]
                        & (frame['values'][parent, col] > 0),
                        frame['values'][parent, col], np.nan)
    finite = np.isfinite(values['baseline'])
    known_target = np.isfinite(values['target']) & (values['counts'] > 0)
    require(not np.isinf(values['baseline']).any()
            and np.array_equal(values['baseline'][finite], expected[finite])
            and (finite[known_target]).all())
    metric = t2.t1.METRICS.index('last_specimen_minutes')
    followup = {'end_minutes': a['end_minutes'][selected],
                'last_specimen_minutes': a['metrics'][selected, field_index, window_index, metric]}
    return values['target'], values['counts'], values['full_window'], followup


def evaluate(parents, t6_protocol, callback):
    """Keep all patient-derived objects local and write fixed-schema source reports."""
    import bran_renal_context_d9 as kernel

    callback('cached_frame_join')
    sources = baseline_join(parents)
    callback('outcome_blind_score')
    model = kernel.fit_baseline(sources['mimic'][3])
    require(type(model.support) is dict and 'status' in model.support)
    reports = {}
    if model.support['status'] != 'supported':
        require(type(model.support.get('reason')) is str)
        for source in ('mimic', 'eicu'):
            reports[source] = kernel.unsupported_report(source, model.support['reason'])
    else:
        prepared = {}
        for source in ('mimic', 'eicu'):
            callback('support_gate', source)
            item = kernel.inspect_source(model, sources[source][3], source=source)
            require(type(item.support) is dict and 'status' in item.support)
            prepared[source] = item
        for source in ('mimic', 'eicu'):
            if prepared[source].support['status'] != 'supported':
                reason = prepared[source].support.get('reason')
                require(type(reason) is str)
                reports[source] = kernel.unsupported_report(source, reason)
                continue
            callback('source_effects', source)
            frame, a, base, selected = full_source(source, sources[source], parents)
            seed = 20261009 if source == 'mimic' else 20261010
            target, counts, full_window, followup = source_target(frame, a, base, selected, seed)
            reports[source] = kernel.analyze_source(
                prepared[source], target, counts, full_window, seed,
                draws=1000, followup_metadata=followup)
    reports = kernel.apply_holm(reports)
    kernel.validate_aggregate(reports)
    for report in reports.values():
        kernel.validate_report(report)
    json.dumps(reports, allow_nan=False)
    return reports


def validate_aggregate(a, protocol_hash):
    import bran_renal_context_d9 as kernel

    require(type(a) is dict and set(a) == {'schema', 'results', 'protocol_sha256', *FLAGS}
            and a['schema'] == 'bran-renal-context-d9-aggregate-v1'
            and a['protocol_sha256'] == protocol_hash
            and all(a[key] is value for key, value in FLAGS.items()))
    kernel.validate_aggregate(a['results'])
    json.dumps(a, allow_nan=False)


def run(owner):
    require(not OUT.exists() and not OUT.is_symlink() and not REPLAY.exists())
    binding, parents, p6, aggregates = cached_closure()
    endpoint_admitted(aggregates)
    p = protocol(binding)
    OUT.mkdir(mode=0o700)
    owner['owned'] = True
    write_json(OUT / 'protocol.json', p)
    callback = lambda phase, source=None: progress(owner, phase, source)
    callback('authentication')
    results = evaluate(parents, p6, callback)
    callback('post_authentication')
    again, _, _, again_aggregates = cached_closure()
    require(again == binding and protocol(again) == p)
    endpoint_admitted(again_aggregates)
    aggregate = {'schema': 'bran-renal-context-d9-aggregate-v1',
                 'results': results, 'protocol_sha256': sha(OUT / 'protocol.json'), **FLAGS}
    validate_aggregate(aggregate, sha(OUT / 'protocol.json'))
    write_json(OUT / 'aggregate.json', aggregate)
    callback('completed')
    terminal = {'status': 'completed_pending_independent_replay',
                'protocol_sha256': sha(OUT / 'protocol.json'),
                'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS}
    write_json(OUT / 'completed.json', terminal)
    return terminal


def audit_preflight():
    require(not REPLAY.exists() and not AUDIT_FAILURE.exists())
    closed_dir(OUT, {'protocol.json', 'aggregate.json', 'completed.json', 'progress.json'})
    binding, parents, p6, aggregates = cached_closure()
    endpoint_admitted(aggregates)
    p, a, terminal = (read(OUT / name) for name in
                      ('protocol.json', 'aggregate.json', 'completed.json'))
    require(p == protocol(binding))
    validate_aggregate(a, sha(OUT / 'protocol.json'))
    require(terminal == {'status': 'completed_pending_independent_replay',
                         'protocol_sha256': sha(OUT / 'protocol.json'),
                         'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS})
    return binding, parents, p6, aggregates, p, a, terminal


def audit(preflight):
    binding, parents, p6, aggregates, p, a, terminal = preflight
    replayed = evaluate(parents, p6, lambda *args: None)
    require(replayed == a['results'])
    again, _, _, again_aggregates = cached_closure()
    require(again == binding)
    endpoint_admitted(again_aggregates)
    receipt = {'status': 'independent_cached_source_replay_passed',
               'protocol_sha256': terminal['protocol_sha256'],
               'aggregate_sha256': terminal['aggregate_sha256'], **FLAGS}
    write_json(REPLAY, receipt)
    return receipt


def progress(owner, phase, source=None):
    require(phase in PHASES and source in (None, 'mimic', 'eicu'))
    owner['phase'] = phase
    write_json(OUT / 'progress.next.json', {'phase': phase, 'source': source,
        'pid': os.getpid(), **FLAGS})
    os.replace(OUT / 'progress.next.json', OUT / 'progress.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    owner = {'owned': False, 'phase': 'authentication'}
    audit_started = False
    with quiet():
        try:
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
            elif audit_started and OUT.is_dir() and not AUDIT_FAILURE.exists() and not REPLAY.exists():
                write_json(AUDIT_FAILURE, result)
    print(json.dumps(result, sort_keys=True))
    return 1 if result['status'] == 'technical_failure' else 0


if __name__ == '__main__':
    raise SystemExit(main())
