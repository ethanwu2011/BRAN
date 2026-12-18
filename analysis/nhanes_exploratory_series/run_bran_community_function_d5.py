"""Runner for the KNHANES D5 arthritis-function analysis with fixed R7 states. Prints no patient-derived values."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil

import numpy as np
from threadpoolctl import threadpool_limits

import bran_community_function_d4 as contract
import run_bran_community_function_d4 as source
import bran_community_function_d5 as study
import run_bran_community_retinal_c3 as model_adapter
import bran_knhanes_phase5_labs_v1 as labs
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
PREFLIGHT = ROOT / 'BRAN_COMMUNITY_FUNCTION_D4_ATTEMPT1'
PREFLIGHT_PROTOCOL = '32e6f2c00891cde3bba8dd112fda862c0b2c07ab91eba638af34a1f37a9225af'
PREFLIGHT_AGGREGATE = '534158762226a371350eff510b2a28f5dc767fdf74ef78f4e0ffb43584544411'
OWNED_CODE = ('BRAN_COMMUNITY_FUNCTION_D5_DESIGN.md', 'bran_community_function_d5.py',
              'run_bran_community_function_d5.py', 'test_bran_community_function_d5.py',
              'test_run_bran_community_function_d5.py', 'run_bran_community_function_d5_attempt1.sh')
FLAGS = {**study.FLAGS, 'private_cache_written': False, 'paired_fusion_validation': False}
PHASES = ('authentication', 'source_and_roles', 'r7_inference', 'checkpoint_replay',
          'osteoarthritis_structure', 'osteoarthritis_readouts',
          'rheumatoid_arthritis_structure', 'rheumatoid_arthritis_readouts',
          'aggregate_replay', 'post_authentication', 'completed')


def require(ok):
    if not ok: raise ValueError('bran_community_function_d5_runner_failed') from None


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 5_000_000)
    obj = json.loads(path.read_text()); require(type(obj) is dict)
    return obj


def canonical(x):
    return json.loads(json.dumps(x, sort_keys=True, allow_nan=False))


def source_binding():
    tables = source.authenticate()
    require(not (PREFLIGHT / 'failure.json').exists())
    p, a = read(PREFLIGHT / 'protocol.json'), read(PREFLIGHT / 'aggregate.json')
    r = read(PREFLIGHT / 'audit_receipt.json')
    require(sha(PREFLIGHT / 'protocol.json') == PREFLIGHT_PROTOCOL
            and sha(PREFLIGHT / 'aggregate.json') == PREFLIGHT_AGGREGATE)
    require(p == source.protocol(tables))
    source.validate_aggregate(a, PREFLIGHT_PROTOCOL)
    source._validate_terminal_equality(PREFLIGHT_PROTOCOL, PREFLIGHT / 'aggregate.json',
                                     read(PREFLIGHT / 'manifest.json'), read(PREFLIGHT / 'completed.json'))
    require(r['status'] == 'audit_passed' and r['privacy'] == source.FLAGS
            and r['protocol_sha256'] == PREFLIGHT_PROTOCOL and r['aggregate_sha256'] == PREFLIGHT_AGGREGATE
            and r['completed_sha256'] == sha(PREFLIGHT / 'completed.json')
            and r['manifest_sha256'] == sha(PREFLIGHT / 'manifest.json')
            and r['frozen_code_sha256'] == source._validate_frozen_code(p, PREFLIGHT / 'frozen_code'))
    require(a['survey_design']['adequate'] and any(v['support'] == 'qualified'
             for cell in a['support'].values() for v in cell.values()))
    return tables, {'source_protocol': p, 'source_support': a,
                    'protocol_sha256': PREFLIGHT_PROTOCOL, 'aggregate_sha256': PREFLIGHT_AGGREGATE,
                    'audit_sha256': sha(PREFLIGHT / 'audit_receipt.json')}


def protocol(sr, mr, binding):
    import sklearn, scipy, sys
    closure = set(OWNED_CODE) | set(source.ALL_CODE) | set(model_adapter.OWNED_CODE)
    closure |= set(model_adapter.DEPS) | set(model_adapter.source.ALL_CODE) | set(binding['code_sha256'])
    return canonical({'schema': 'bran-community-function-d5-protocol',
        'status': 'frozen_before_structure_and_outcome_associations', 'source': sr, 'model': mr,
        'code_sha256': {name: sha(ROOT / name) for name in sorted(closure)},
        'parameters': {'frame': 'R7_attempt1_fold0', 'route': 'clinical', 'inference_batch_size': 256,
            'input_labs': labs.MAPPINGS, 'glucose_fasting_minimum_hours': 8,
            'role_contract': 'unchanged_D4_PSU_60_20_20', 'K': list(range(1, 7)),
            'selection': 'discovery_BIC_no_fallback', 'gmm_n_init': 10, 'gmm_max_iter': 500,
            'gmm_reg_covar': 1e-4, 'pca_components_maximum': 20,
            'structure_bootstraps': 50, 'stability_minimum_converged': 45,
            'stability_median_ari_minimum': .8, 'stability_q025_ari_minimum': .6,
            'logistic_C': 1., 'logistic_max_iter': 5000, 'draws': 1000, 'minimum_valid': 900,
            'holm_family_size': 30, 'structure_seed_oa': 98611, 'structure_seed_ra': 98612,
            'survey_seed': 98631},
        'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__,
                    'scipy': scipy.__version__, 'sklearn': sklearn.__version__}, **FLAGS})


def prepare_source(tables, sr):
    columns = source.concatenate(tuple(source._read_table(t) for t in tables))
    c = contract.prepare(columns); del columns
    design = contract.survey_design_adequacy(c)
    require(design == sr['source_support']['survey_design'])
    require(contract.support_summary(c, design) == sr['source_support']['support'])
    # The only arrays passed into inference are physiology and typed age.
    take = c.membership.any(1)
    slots = [labs.FIELD_INDEX[field] for _, field, *_ in labs.MAPPINGS]
    values = np.full((int(take.sum()), len(labs.FIELDS)), np.nan)
    observed = np.zeros_like(values, dtype=bool)
    values[:, slots] = c.labs[take]; observed[:, slots] = c.lab_observed[take]
    age = c.age[take].copy(); n = len(age)
    physiological = {'values': values, 'observed': observed, 'age_value': age,
                     'age_lower': np.full(n, np.nan), 'age_upper': np.full(n, np.nan),
                     'age_kind': np.zeros(n, dtype=np.int64)}
    d = {'state': np.full((len(take), 192), np.nan), 'labs': c.labs,
         'reference': c.reference, 'membership': c.membership, 'target': c.target,
         'use': c.use, 'role': c.role, 'weight': c.weight, 'year': c.year,
         'stratum': c.strata, 'psu': c.psu, 'age': c.age,
         'female': (c.sex == 2).astype(float), 'bmi': c.bmi,
         'knee': c.knee_grade, 'hip': c.hip_grade}
    return physiological, d, take


def phase(out, state, name):
    require(name in PHASES); state['phase'] = name
    write_json(out / 'progress.next.json', {'phase': name, 'pid': os.getpid(), **FLAGS})
    os.replace(out / 'progress.next.json', out / 'progress.json')


def expected_manifest(out, mr):
    return {'protocol_sha256': sha(out / 'protocol.json'),
            'aggregate_sha256': sha(out / 'aggregate.json'),
            'checkpoint_sha256': mr['checkpoint']['checkpoint_sha256'],
            'checkpoint_reload_exact': True, 'aggregate_replay_exact': True,
            'source_postauthenticated': True, 'code_postauthenticated': True, **FLAGS}


def run(attempt, state):
    require(type(attempt) is int and 1 <= attempt <= 99)
    tables, sr = source_binding(); binding, mr = model_adapter.model_binding()
    p = protocol(sr, mr, binding)
    out = ROOT / f'BRAN_COMMUNITY_FUNCTION_D5_ATTEMPT{attempt}'
    require(not out.exists() and not out.is_symlink()); out.mkdir(mode=0o700); state['out'] = out
    write_json(out / 'protocol.json', p); pin = sha(out / 'protocol.json')
    frozen = out / 'frozen_code'; frozen.mkdir(mode=0o700)
    for name, digest in p['code_sha256'].items():
        shutil.copyfile(ROOT / name, frozen / name); require(sha(frozen / name) == digest)
    phase(out, state, 'source_and_roles'); physiological, d, take = prepare_source(tables, sr)
    phase(out, state, 'r7_inference'); first = model_adapter.infer(physiological, binding)
    phase(out, state, 'checkpoint_replay'); second = model_adapter.infer(physiological, binding)
    require(np.array_equal(first.available, second.available) and first.available.all()
            and np.array_equal(first.state, second.state) and first.state.shape == (int(take.sum()), 192))
    d['state'][take] = first.state
    del first, second, physiological
    a = study.evaluate(d, progress=lambda name: phase(out, state, name))
    phase(out, state, 'aggregate_replay'); require(a == study.evaluate(d))
    study.validate(a)
    require(a['requested_draws'] == 1000 and a['minimum_valid'] == 900 and a['structure_bootstraps'] == 50)
    phase(out, state, 'post_authentication'); _, sr2 = source_binding(); binding2, mr2 = model_adapter.model_binding()
    require(p == protocol(sr2, mr2, binding2) and sha(out / 'protocol.json') == pin)
    write_json(out / 'aggregate.json', a)
    manifest = expected_manifest(out, mr); write_json(out / 'manifest.json', manifest)
    require(not (out / 'failure.json').exists()); phase(out, state, 'completed')
    write_json(out / 'completed.json', {'status': 'authenticated_completed',
        'manifest_sha256': sha(out / 'manifest.json'), **manifest})
    state['out'] = None


def audit(attempt):
    require(type(attempt) is int and 1 <= attempt <= 99)
    out = ROOT / f'BRAN_COMMUNITY_FUNCTION_D5_ATTEMPT{attempt}'
    require(out.is_dir() and not out.is_symlink())
    require({x.name for x in out.iterdir()} == {'protocol.json', 'aggregate.json', 'manifest.json',
                                             'completed.json', 'progress.json', 'frozen_code'})
    p = read(out / 'protocol.json'); _, sr = source_binding(); binding, mr = model_adapter.model_binding()
    require(p == protocol(sr, mr, binding))
    frozen = out / 'frozen_code'
    require(frozen.is_dir() and not frozen.is_symlink() and {x.name for x in frozen.iterdir()} == set(p['code_sha256']))
    for name, digest in p['code_sha256'].items():
        require((frozen / name).is_file() and not (frozen / name).is_symlink() and sha(frozen / name) == digest)
    a = read(out / 'aggregate.json'); study.validate(a)
    require(a['requested_draws'] == 1000 and a['minimum_valid'] == 900 and a['structure_bootstraps'] == 50)
    expected = expected_manifest(out, mr)
    require(read(out / 'manifest.json') == expected)
    require(read(out / 'completed.json') == {'status': 'authenticated_completed',
        'manifest_sha256': sha(out / 'manifest.json'), **expected})
    q = read(out / 'progress.json')
    require(set(q) == {'phase', 'pid', *FLAGS} and q['phase'] == 'completed'
            and type(q['pid']) is int and q['pid'] > 0 and all(q[k] is v for k, v in FLAGS.items()))
    receipt = {'status': 'independent_artifact_authentication_passed',
               'source_rows_reread': False, 'checkpoint_bytes_reloaded_here': False,
               'completed_sha256': sha(out / 'completed.json'), **expected}
    write_json(out / 'audit_receipt.json', receipt)
    return receipt


def safe_failure(exc, state):
    sites = []; tb = exc.__traceback__
    while tb:
        path = Path(tb.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in (*OWNED_CODE, *source.ALL_CODE):
            sites.append({'module': path.name, 'line': tb.tb_lineno})
        tb = tb.tb_next
    allowed = {'ValueError', 'TypeError', 'KeyError', 'RuntimeError', 'OSError', 'MemoryError',
               'PermissionError', 'ImportError', 'FileNotFoundError', 'FileExistsError'}
    kind = type(exc).__name__; kind = kind if kind in allowed else 'other_exception'
    return {'status': 'technical_failure', 'phase': state['phase'],
            'exception_class': kind, 'code_sites': sites, **FLAGS}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--attempt', type=int, required=True)
    ap.add_argument('--audit-only', action='store_true'); args = ap.parse_args()
    state = {'out': None, 'phase': 'authentication'}; ok = False; failure = None
    with quiet():
        try:
            with LOCK.open('a+b') as h, threadpool_limits(limits=2):
                fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit_only: audit(args.attempt); state['phase'] = 'audit_passed'
                else: run(args.attempt, state)
                ok = True
        except BaseException as exc:
            failure = safe_failure(exc, state); out = state['out']
            if out is not None and not (out / 'completed.json').exists() and not (out / 'failure.json').exists():
                write_json(out / 'failure.json', failure)
    print(json.dumps({'status': 'completed' if ok else 'not_completed', 'phase': state['phase'],
                      'failure': failure, **FLAGS}))
    return 0 if ok else 1


if __name__ == '__main__': raise SystemExit(main())
