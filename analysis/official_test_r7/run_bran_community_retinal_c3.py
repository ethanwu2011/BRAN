"""Run the C3 community retinal analysis on KNHANES with the fixed R7 encoder. Writes aggregates only."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from pandas.io.sas.sas7bdat import SAS7BDATReader
from threadpoolctl import threadpool_limits

import run_bran_community_bp_preflight_c2 as source
import bran_community_bp_contract_c1 as clinical
import bran_knhanes_phase5_labs_v1 as labs
import bran_broad_clinical_state_v1 as states
import run_bran_r7_clinical_s4 as s4
import run_bran_r7_fixed_state_p1 as p1
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
PREFLIGHT = ROOT / 'BRAN_COMMUNITY_BP_PREFLIGHT_C2_ATTEMPT1'
PREFLIGHT_PROTOCOL = '79f0e31fbcfa573279d8d14dd7f3b91e4aa37daa26b52da8cfed3611a9874bc7'
PREFLIGHT_AGGREGATE = 'dff77b79e44a3c3a122227c75925af39fc6102ed1c526750f10f76f3b87fb845'
OWNED_CODE = ('BRAN_COMMUNITY_RETINAL_C3_DESIGN.md', 'run_bran_community_retinal_c3.py',
             'bran_community_retinal_c3.py', 'test_bran_community_retinal_c3.py',
             'test_run_bran_community_retinal_c3.py', 'run_bran_community_retinal_c3_attempt1.sh')
DEPS = ('bran_knhanes_phase5_labs_v1.py', 'test_bran_knhanes_phase5_labs_v1.py',
        'bran_broad_clinical_state_v1.py', 'bran_nhanes_v5_state.py',
        'bran_joint_lab_task_contract_v1.py', 'bran_knhanes_input_kernel_v1.py',
        'run_bran_r7_clinical_s4.py')
FLAGS = {'patient_level_output_emitted': False, 'private_cache_written': False,
         'encoder_fitted': False, 'novel_subtypes_established': False,
         'untouched_external_validation': False, 'paired_fusion_validation': False}
PHASES = ('authentication', 'source_and_roles', 'r7_inference', 'checkpoint_replay',
          'fixed_readouts', 'aggregate_replay', 'post_authentication', 'completed')


def require(ok):
    if not ok: raise ValueError('bran_community_retinal_c3_contract_failed') from None


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 5_000_000)
    return json.loads(path.read_text())


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def source_binding():
    tables = source.authenticate()
    require(not (PREFLIGHT / 'failure.json').exists())
    p = read(PREFLIGHT / 'protocol.json'); a = read(PREFLIGHT / 'aggregate.json')
    receipt = read(PREFLIGHT / 'audit_receipt.json')
    require(sha(PREFLIGHT / 'protocol.json') == PREFLIGHT_PROTOCOL
            and sha(PREFLIGHT / 'aggregate.json') == PREFLIGHT_AGGREGATE
            and p == source.protocol(tables))
    source.validate_aggregate(a, PREFLIGHT_PROTOCOL)
    source._validate_terminal_equality(PREFLIGHT_PROTOCOL, PREFLIGHT / 'aggregate.json',
        read(PREFLIGHT / 'manifest.json'), read(PREFLIGHT / 'completed.json'))
    require(receipt['status'] == 'audit_passed' and receipt['privacy'] == source.FLAGS
            and receipt['aggregate_sha256'] == PREFLIGHT_AGGREGATE
            and receipt['protocol_sha256'] == PREFLIGHT_PROTOCOL
            and receipt['completed_sha256'] == sha(PREFLIGHT / 'completed.json')
            and receipt['manifest_sha256'] == sha(PREFLIGHT / 'manifest.json')
            and receipt['frozen_code_sha256'] == source._validate_frozen_code(p, PREFLIGHT / 'frozen_code'))
    require(a['survey_design']['adequate'] is True
            and a['support']['hypertension_domain']['any_retinal_abnormality']['support'] == 'qualified')
    for table in tables:
        if table['module'] == 'all':
            headers = source._header_types(table['columns'])
            require(all(headers.get(name.casefold()) == 'numeric' for name, *_ in labs.MAPPINGS))
    return tables, {'preflight_protocol_sha256': PREFLIGHT_PROTOCOL,
                    'preflight_aggregate_sha256': PREFLIGHT_AGGREGATE,
                    'preflight_audit_sha256': sha(PREFLIGHT / 'audit_receipt.json'),
                    'source_protocol': p}


def model_binding():
    receipt = p1.authenticate(1)
    pp = p1._read(p1.paths() / 'protocol.json')
    sp = read(s4.OUT / 'protocol.json'); st = read(s4.OUT / 'completed.json')
    require(not (s4.OUT / 'failure.json').exists()
            and st['status'] == 'authenticated_completed'
            and st['protocol_sha256'] == sha(s4.OUT / 'protocol.json')
            and st['aggregate_sha256'] == sha(s4.OUT / 'aggregate.json'))
    b = sp['binding']; entry = pp['r7_checkpoint_manifest']['folds'][0]
    require(entry == b['R7'] and entry['fold'] == 0 and entry['binding']['fold'] == 0)
    for name, pin in b['code_sha256'].items(): require(sha(ROOT / name) == pin)
    return b, {'p1_receipt': receipt, 's4_terminal': st, 'checkpoint': entry}


def protocol(source_receipt, model_receipt, model_inputs):
    closure = set(OWNED_CODE) | set(DEPS) | set(source.ALL_CODE) | set(model_inputs['code_sha256'])
    import sklearn, scipy, sys
    return canonical({'schema': 'bran-community-retinal-c3-protocol',
        'status': 'frozen_before_role_support_and_performance',
        'source': source_receipt, 'model': model_receipt,
        'code_sha256': {n: sha(ROOT / n) for n in sorted(closure)},
        'parameters': {'checkpoint_frame': 'R7_attempt1_fold0', 'route': 'clinical',
            'input_labs': labs.MAPPINGS, 'clinical_attachment_context_width': 25,
            'split': 'SHA256(BRAN-C3-20260925|year|PSU) first8 unsigned big modulo10000; 6000/8000',
            'logistic_C': 1., 'max_iter': 5000, 'pca_maximum': 20, 'inference_batch_size': 256,
            'draws': 1000, 'minimum_valid': 900, 'seed': 98573},
        'runtime': {'python': sys.version.split()[0], 'numpy': np.__version__,
                    'sklearn': sklearn.__version__, 'scipy': scipy.__version__}, **FLAGS})


def _read_all(table):
    names = tuple(dict.fromkeys((*source._required_fields(table), *(x[0] for x in labs.MAPPINGS))))
    path = source._safe_source_path(table['source_file'])
    require(sha(path) == table['source_sha256'])
    with path.open('rb') as f: require(source.metadata.read_metadata(f) == table['columns'])
    with path.open('rb') as f:
        reader = SAS7BDATReader(f, convert_header_text=False, blank_missing=False)
        try:
            require(reader._current_row_in_file_index == 0); frame = reader.read()
        finally: reader.close()
    c = dict(source.boundary._frame_columns(frame, list(names), source.boundary._header_lookup(table['columns'])))
    require(np.all(c['year'] == table['year']))
    if table['year'] != 2010:
        for name in source.CORRECTED_BP: c[name] = np.full(len(c['year']), np.nan)
    return c


def linked_labs(all_columns, eye_columns):
    link = clinical.validate_all_eye_linkage(**{
        prefix + suffix: cols[field] for prefix, cols in (('all_', all_columns), ('eye_', eye_columns))
        for suffix, field in (('id', 'ID'), ('year', 'year'), ('age', 'age'), ('sex', 'sex'), ('id_fam', 'ID_fam'))})
    c = {'age': eye_columns['age']}
    for name, *_ in labs.MAPPINGS:
        c[name] = source._aligned_numeric(all_columns, name, link.all_index_for_eye)
    return c


def split_design(inputs, households, person_ids, use):
    n = len(use); role = np.zeros(n, dtype=np.int8)
    strata = np.full(n, '', dtype='U64'); psu = np.full(n, '', dtype='U64')
    require(len(person_ids) == len(set(person_ids.tolist())))
    psu_strata, household_psu = {}, {}
    for i in np.flatnonzero(use):
        year = int(inputs.year[i]); p = str(inputs.psu[i]); h = str(households[i])
        require(p and p == p.strip() and h and h == h.strip())
        pk = (year, p); sk = (year, int(inputs.kstrata[i])); hk = (year, h)
        require(pk not in psu_strata or psu_strata[pk] == sk)
        require(hk not in household_psu or household_psu[hk] == pk)
        psu_strata[pk] = sk; household_psu[hk] = pk
        token = f'BRAN-C3-20260925|{year}|{p}'.encode()
        value = int.from_bytes(hashlib.sha256(token).digest()[:8], 'big') % 10_000
        role[i] = 0 if value < 6000 else 1 if value < 8000 else 2
        strata[i] = f'{year}:{sk[1]}'; psu[i] = f'{year}:{p}'
    return role, strata, psu


def context(inputs, contract, observed_fraction):
    age, bmi = inputs.age, inputs.he_bmi
    sbp, dbp = contract.selected_sbp, contract.selected_dbp
    cols = [age, (inputs.sex == 2).astype(float), bmi, inputs.he_glu, sbp, dbp,
        ((age - 60) / 20) ** 2, ((bmi - 25) / 10) ** 2, ((sbp - 120) / 40) ** 2,
        ((dbp - 80) / 20) ** 2, ((sbp - 120) / 40) * ((dbp - 80) / 20),
        inputs.he_hp_dg, inputs.he_hp_dr, inputs.he_dm_dg, inputs.he_dm_dr]
    cols += [(inputs.di1_2 == k).astype(float) for k in (1, 2, 3, 4, 5, 8)]
    cols += [(inputs.year == k).astype(float) for k in source.YEARS]
    cols += [observed_fraction]
    a = np.column_stack(cols); require(a.shape == (len(age), 25))
    return a


def prepare_source(tables):
    yearly, laboratory, houses, ids = [], [], [], []
    for year in source.YEARS:
        a = _read_all(source._table_for(tables, year, 'all'))
        e = source._read_table(source._table_for(tables, year, 'eye'))
        yearly.append(source.align_inputs(a, e)); laboratory.append(linked_labs(a, e))
        houses.append(e['ID_fam']); ids.append(e['ID'])
    inputs = source.concatenate_inputs(tuple(yearly)); c = clinical.prepare_community_bp_contract(inputs)
    design = source.survey_design_adequacy(inputs.year, inputs.kstrata, inputs.psu, c.eligible_adult_frame)
    a = read(PREFLIGHT / 'aggregate.json')
    require(design == a['survey_design'] and source.support_summary(c, bool(design['adequate'])) == a['support'])
    r, st, ps = split_design(inputs, np.concatenate(houses), np.concatenate(ids), c.eligible_adult_frame)
    all_labs = {name: np.concatenate([y[name] for y in laboratory]) for name in laboratory[0]}
    prepared = labs.prepare(all_labs); take = c.eligible_adult_frame
    slots = [labs.FIELD_INDEX[f] for _, f, *_ in labs.MAPPINGS]
    x = np.where(prepared['observed'][:, slots], prepared['values'][:, slots], np.nan)
    cx = context(inputs, c, prepared['observed'][:, slots].mean(1))
    d = {'labs': x[take], 'context': cx[take],
         'use': np.column_stack((c.admission_amr, c.admission_drp))[take],
         'target': np.column_stack((c.amr_target, c.drp_target))[take],
         'role': r[take], 'weight': c.pooled_weight[take], 'stratum': st[take], 'psu': ps[take],
         'design_use': np.ones(int(take.sum()), dtype=bool), 'bmi': inputs.he_bmi[take],
         'sbp': c.selected_sbp[take], 'dbp': c.selected_dbp[take], 'age': inputs.age[take]}
    require(np.isfinite(d['context']).all())
    physiological = {n: prepared[n][take].copy() for n in
        ('values', 'observed', 'age_value', 'age_lower', 'age_upper', 'age_kind')}
    return physiological, d


def infer(physiological, binding):
    model, transform = s4.checkpoint('R7', binding)
    return states.infer(**physiological, model=model, transform=transform,
        expected_transform_sha256=binding['R7']['binding']['transform_sha256'], batch_size=256)


def phase(out, state, name):
    require(name in PHASES); state['phase'] = name
    write_json(out / 'progress.next.json', {'phase': name, 'pid': os.getpid(), **FLAGS})
    os.replace(out / 'progress.next.json', out / 'progress.json')


def run(attempt, state):
    import bran_community_retinal_c3 as study
    require(type(attempt) is int and 1 <= attempt <= 99)
    tables, sr = source_binding(); mb, mr = model_binding()
    p = protocol(sr, mr, mb)
    out = ROOT / f'BRAN_COMMUNITY_RETINAL_C3_ATTEMPT{attempt}'
    require(not out.exists() and not out.is_symlink()); out.mkdir(mode=0o700); state['out'] = out
    write_json(out / 'protocol.json', p); pin = sha(out / 'protocol.json')
    frozen = out / 'frozen_code'; frozen.mkdir(mode=0o700)
    for name, digest in p['code_sha256'].items():
        shutil.copyfile(ROOT / name, frozen / name); require(sha(frozen / name) == digest)
    phase(out, state, 'source_and_roles'); physiological, d = prepare_source(tables)
    phase(out, state, 'r7_inference'); f = infer(physiological, mb)
    # The fixed inclusion rule requires observed fasting glucose, so every
    # included adult should have laboratory input. An unexpected missing state
    # stops the run.
    require(f.available.all())
    phase(out, state, 'checkpoint_replay'); second = infer(physiological, mb)
    require(np.array_equal(f.available, second.available) and np.array_equal(f.state, second.state))
    d['state'] = f.state
    phase(out, state, 'fixed_readouts'); a = study.evaluate(d, draws=1000, minimum_valid=900, seed=98573)
    phase(out, state, 'aggregate_replay')
    require(a == study.evaluate(d, draws=1000, minimum_valid=900, seed=98573))
    study.validate(a)
    phase(out, state, 'post_authentication'); _, sr2 = source_binding(); mb2, mr2 = model_binding()
    require(p == protocol(sr2, mr2, mb2) and sha(out / 'protocol.json') == pin)
    write_json(out / 'aggregate.json', a)
    manifest = {'protocol_sha256': pin, 'aggregate_sha256': sha(out / 'aggregate.json'),
        'checkpoint_sha256': mr['checkpoint']['checkpoint_sha256'],
        'checkpoint_reload_exact': True, 'aggregate_replay_exact': True,
        'source_postauthenticated': True, 'code_postauthenticated': True, **FLAGS}
    write_json(out / 'manifest.json', manifest)
    require(not (out / 'failure.json').exists())
    phase(out, state, 'completed')
    write_json(out / 'completed.json', {'status': 'authenticated_completed',
        'manifest_sha256': sha(out / 'manifest.json'), **manifest})
    state['out'] = None


def safe_failure(exc, state):
    sites = []; tb = exc.__traceback__
    while tb:
        path = Path(tb.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in (*OWNED_CODE, *DEPS, *source.ALL_CODE):
            sites.append({'module': path.name, 'line': tb.tb_lineno})
        tb = tb.tb_next
    kind = type(exc).__name__
    if kind not in {'ValueError', 'ContractError', 'TypeError', 'KeyError', 'RuntimeError', 'OSError',
                    'MemoryError', 'PermissionError', 'ImportError', 'FileNotFoundError', 'FileExistsError'}:
        kind = 'other_exception'
    return {'status': 'technical_failure', 'phase': state['phase'],
            'exception_class': kind, 'code_sites': sites, **FLAGS}


def audit(attempt):
    """Check output files and hashes in a separate process. No row or checkpoint is read."""
    import bran_community_retinal_c3 as study
    require(type(attempt) is int and 1 <= attempt <= 99)
    out = ROOT / f'BRAN_COMMUNITY_RETINAL_C3_ATTEMPT{attempt}'
    require(out.is_dir() and not out.is_symlink())
    require(set(x.name for x in out.iterdir()) == {'protocol.json', 'aggregate.json',
        'manifest.json', 'completed.json', 'progress.json', 'frozen_code'})
    p = read(out / 'protocol.json'); _, sr = source_binding(); mb, mr = model_binding()
    require(p == protocol(sr, mr, mb))
    frozen = out / 'frozen_code'
    require(frozen.is_dir() and not frozen.is_symlink()
            and set(x.name for x in frozen.iterdir()) == set(p['code_sha256']))
    for name, digest in p['code_sha256'].items():
        require((frozen / name).is_file() and not (frozen / name).is_symlink()
                and sha(frozen / name) == digest)
    aggregate = read(out / 'aggregate.json')
    study.validate(aggregate)
    for endpoint in aggregate['endpoints'].values():
        if endpoint['status'] == 'completed':
            require(900 <= endpoint['valid_bootstrap_draws_rounded_down_to_20'] <= 1000)
    expected = {'protocol_sha256': sha(out / 'protocol.json'),
        'aggregate_sha256': sha(out / 'aggregate.json'),
        'checkpoint_sha256': mr['checkpoint']['checkpoint_sha256'],
        'checkpoint_reload_exact': True, 'aggregate_replay_exact': True,
        'source_postauthenticated': True, 'code_postauthenticated': True, **FLAGS}
    require(read(out / 'manifest.json') == expected)
    require(read(out / 'completed.json') == {'status': 'authenticated_completed',
        'manifest_sha256': sha(out / 'manifest.json'), **expected})
    q = read(out / 'progress.json')
    require(set(q) == {'phase', 'pid', *FLAGS} and q['phase'] == 'completed'
            and type(q['pid']) is int and q['pid'] > 0 and all(q[n] is v for n, v in FLAGS.items()))
    receipt = {'status': 'independent_artifact_authentication_passed',
        'source_rows_reread': False, 'checkpoint_bytes_reloaded_here': False,
        'completed_sha256': sha(out / 'completed.json'), **expected}
    write_json(out / 'audit_receipt.json', receipt)
    return receipt


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--attempt', type=int, required=True)
    ap.add_argument('--audit-only', action='store_true')
    args = ap.parse_args(); state = {'out': None, 'phase': 'authentication'}; ok = False; failure = None
    with quiet():
        try:
            with LOCK.open('a+b') as h, threadpool_limits(limits=1):
                fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if args.audit_only:
                    audit(args.attempt); state['phase'] = 'audit_passed'
                else: run(args.attempt, state)
                ok = True
        except BaseException as exc:
            failure = safe_failure(exc, state)
            out = state['out']
            if out is not None and not (out / 'completed.json').exists() and not (out / 'failure.json').exists():
                write_json(out / 'failure.json', failure)
    print(json.dumps({'status': 'completed' if ok else 'not_completed', 'phase': state['phase'], 'failure': failure, **FLAGS}))
    return 0 if ok else 1


if __name__ == '__main__': raise SystemExit(main())
