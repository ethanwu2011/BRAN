"""BRAN R7 eye_blood_completion runner.

  --selftest   synthetic fixtures end to end, no real data
  --execute    real AI-READI and BRSET data

Execute mode acquires the machine-wide heavy-job lock, limits threads to two,
writes protocol.json before any data are loaded, and writes only protocol.json,
aggregate.json and report.md into a new output folder. Stdout carries only
progress lines and the final aggregate summary.
"""
from __future__ import annotations

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'

import argparse
import fcntl
import hashlib
import json
import re
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import ebc_kernel as kernel  # noqa: E402
import ebc_report  # noqa: E402

OWN_CODE = ('run.py', 'ebc_kernel.py', 'ebc_backend.py', 'ebc_report.py', 'protocol_template.json',
            'fixtures/__init__.py', 'fixtures/synthetic.py', 'tests/test_eye_blood_completion.py')
REUSED_CODE = (
    'run_bran_r7_head_blocks_i1.py', 'run_bran_r7_completion_utility_u2.py', 'run_bran_robust_clinical_r7.py',
    'bran_robust_clinical_r7.py', 'bran_multisource_anchored_model_v3.py', 'bran_multisource_model_v2.py',
    'bran_r7_fixed_state_p1.py', 'run_bran_r7_fixed_state_p1.py', 'bran_multisource_inference_v2.py',
    'bran_multisource_outcomes_v2.py', 'bran_multisource_age_v2.py', 'bran_multisource_batches_v2.py',
    'bran_multisource_binding_v3.py', 'bran_multisource_local_sources_v2.py', 'bran_multisource_data_v2.py',
    'bran_v5_completion_utility_readout_u1.py', 'bran_v5_completion_utility_metrics_u1.py',
    'bran_multisource_outcome_metrics_v2.py', 'bran_external_cbc_evaluation_v1.py',
    'run_bran_overnight_diagnostic_v1.py', 'bran_missingness_stress_metrics_v1.py', 'bran_clinical_semantics_v1.py',
    'run_bran_multisource_retinal_features_v2.py', 'run_bran_retinal_group_readiness_v1.py',
    'run_bran_retinal_supervised_adaptation_v1.py', 'bran_research_state_io_v1.py',
    'PATIENT_ATLAS_FEATURE_REGISTRY.json')
OUTPUT_FILES = ('protocol.json', 'aggregate.json', 'report.md')
SAFE_MESSAGE = re.compile(r'^[a-z_ ]{1,80}$')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def code_hashes():
    return {'own': {name: sha(HERE / name) for name in OWN_CODE},
            'reused': {name: sha(ROOT / name) for name in REUSED_CODE}}


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def make_protocol(mode, binding):
    import numpy
    import sklearn
    import torch
    return canonical({
        'schema': kernel.SCHEMA_PROTOCOL, 'status': 'frozen_before_computation', 'mode': mode,
        'parameters': kernel.PARAMETERS, 'binding': binding, 'code_sha256': code_hashes(),
        'output_files': list(OUTPUT_FILES),
        'runtime': {'python': sys.version.split()[0], 'numpy': numpy.__version__, 'torch': torch.__version__,
                    'sklearn': sklearn.__version__, 'thread_limit': 2},
        'patient_level_output_permitted': False})


def aggregate_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def write_exclusive(path, data, mode=0o644):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)


class Emitter:
    """Progress lines on the original stdout, even inside the FD-quiet block."""

    def __init__(self):
        sys.stdout.flush()
        self.fd = os.dup(1)

    def __call__(self, phase, fold=None):
        text = f'[eye_blood_completion] {phase}' + ('' if fold is None else f' fold {int(fold)}')
        os.write(self.fd, (text + '\n').encode())

    def close(self):
        os.close(self.fd)


def _locations(exc):
    own = {Path(name).name for name in OWN_CODE}
    return [(Path(f.filename).name, int(f.lineno)) for f in traceback.extract_tb(exc.__traceback__)
            if Path(f.filename).name in own][-6:]


def _code(exc):
    if isinstance(exc, (kernel.ContractFailure, kernel.SexUnavailable)):
        return exc.code
    message = str(exc)
    if SAFE_MESSAGE.match(message):
        return f'{type(exc).__name__.lower()}_{message.replace(" ", "_")}'
    return f'unexpected_{type(exc).__name__.lower()}'


def headline(agg):
    def value(cell):
        return None if not isinstance(cell, dict) else cell.get('value')
    reg_c = agg['regression'][kernel.COHORT]['hemoglobin']
    reg_r = agg['regression'][kernel.RETINA]['hemoglobin']
    out = {'hb_mae_g_dl': {}, 'hb_contrasts_mae_g_dl': {}, 'hb_below_12_auroc': {}}
    if reg_c.get('status') == 'supported':
        for arm in (kernel.BRAN_I, kernel.BRAN_II, kernel.RIDGE_CLIN, kernel.MEDIAN):
            out['hb_mae_g_dl'][arm] = value(reg_c['arms'][arm]['mae'])
        out['hb_contrasts_mae_g_dl']['cohort_i_minus_ii'] = reg_c['contrasts']['i_minus_ii']['delta_mae']
    if reg_r.get('status') == 'supported':
        for arm in (kernel.BRAN_III, kernel.REF_IV):
            out['hb_mae_g_dl'][arm] = value(reg_r['arms'][arm]['mae'])
        out['hb_contrasts_mae_g_dl']['retina_iii_minus_iv'] = reg_r['contrasts']['iii_minus_iv']['delta_mae']
    block = agg['hb_detection'][kernel.RETINA]['below_12']
    if block.get('status') == 'admitted':
        for arm in (kernel.BRAN_I, kernel.BRAN_II, kernel.BRAN_III, kernel.REF_IV):
            out['hb_below_12_auroc'][arm] = block['arms'][arm]['auroc']
    else:
        out['hb_below_12_auroc'] = block.get('status')
    out['sex_interpretation'] = agg['sex_interpretation']['status']
    out['u2_reconciliation'] = agg['u2_reconciliation'].get('status')
    return out


def execute_pipeline(backend, out_dir, lock_path, emit):
    """Shared lifecycle for the real and the synthetic backend."""
    from run_bran_multisource_retinal_features_v2 import quiet, write_json
    out_dir = Path(out_dir)
    state = {'phase': 'preflight', 'created': False, 'protocol_sha256': None}
    if out_dir.exists() or out_dir.is_symlink():
        return {'status': 'technical_failure', 'phase': 'preflight', 'code': 'output_folder_exists',
                'patient_level_output_emitted': False}
    lock = open(lock_path, 'a+b')
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status': 'technical_failure', 'phase': 'lock', 'code': 'heavy_job_lock_busy',
                    'patient_level_output_emitted': False}
        try:
            import torch
            torch.set_num_threads(2)
            with quiet():
                out_dir.mkdir(mode=0o700)
                state['created'] = True

                def phase(name, fold=None):
                    state['phase'] = name
                    emit(name, fold)

                phase('authentication')
                binding = backend.authenticate()
                protocol = make_protocol(backend.name, binding)
                write_json(out_dir / 'protocol.json', protocol)
                state['protocol_sha256'] = pin = sha(out_dir / 'protocol.json')

                phase('source_loading')
                bound = backend.sources(binding)
                paired = bound.paired
                base = kernel.cohort_arrays(paired)
                predictions, age7, retina_std, checks = kernel.native_contexts(paired, backend.provider(binding),
                                                                               phase)
                phase('sex_classifier')
                p_female, sex_diagnostics = None, None
                try:
                    features, groups, female = backend.brset_sex(bound)
                    p_female, sex_diagnostics = kernel.sex_inputs_from_brset(
                        features, groups, female, paired.r, paired.rm, base.cohort)
                    sex_status = 'computed'
                except kernel.SexUnavailable as exc:
                    sex_status = exc.code
                except kernel.ContractFailure as exc:
                    sex_status = 'brset_sex_contract_failed_' + exc.code
                except Exception as exc:
                    sex_status = 'brset_sex_binding_failed_' + type(exc).__name__.lower()
                comparators, diagnostics = kernel.fit_comparators(base, age7, retina_std,
                                                                  predictions[kernel.BRAN_II], p_female, phase)
                everything = {**predictions, **comparators}
                del predictions, comparators, age7, retina_std, p_female

                phase('aggregate_bootstrap')
                from bran_external_cbc_evaluation_v1 import paired_counts
                counts = paired_counts(base.folds, draws=kernel.DRAWS, seed=kernel.BOOTSTRAP_SEED)
                phase('u2_reconciliation')
                u2 = backend.u2_aggregate()
                if u2 is None:
                    reconciliation = {'status': 'not_applicable_synthetic_selftest'}
                else:
                    reconciliation = kernel.reconcile_u2(kernel.u2_recipe_check(base, everything, counts), u2)
                    reconciliation['u2_aggregate_sha256'] = binding['u2_aggregate_sha256']
                phase('aggregate_summary')
                aggregate = kernel.summarize(base, everything, counts, inference_checks=checks,
                                             comparator_diagnostics=diagnostics, sex_status=sex_status,
                                             sex_diagnostics=sex_diagnostics, u2_check_status=reconciliation)
                kernel.validate_aggregate(aggregate)
                del everything, counts

                phase('post_authentication')
                kernel.require(backend.authenticate() == binding, 'post_authentication_binding_changed')
                kernel.require(backend.sources(binding).receipt() == bound.receipt(),
                               'post_authentication_source_changed')
                kernel.require(code_hashes() == protocol['code_sha256'], 'code_changed_during_run')
                kernel.require(sha(out_dir / 'protocol.json') == pin, 'protocol_changed_during_run')

                phase('writing_outputs')
                payload = aggregate_bytes(aggregate)
                aggregate_sha = hashlib.sha256(payload).hexdigest()
                report = ebc_report.render(aggregate, pin, aggregate_sha, backend.name).encode()
                write_exclusive(out_dir / 'aggregate.json', payload)
                write_exclusive(out_dir / 'report.md', report)
                kernel.require({p.name for p in out_dir.iterdir()} == set(OUTPUT_FILES), 'output_file_set')
                emit('completed')
            return {'status': 'completed', 'mode': backend.name, 'output_folder': str(out_dir),
                    'protocol_sha256': pin, 'aggregate_sha256': aggregate_sha, 'summary': headline(aggregate),
                    'patient_level_output_emitted': False}
        except BaseException as exc:
            code = _code(exc)
            if state['created'] and out_dir.is_dir() and not (out_dir / 'report.md').exists():
                try:
                    write_exclusive(out_dir / 'report.md', ebc_report.failure_report(
                        state['phase'], code, _locations(exc), state['protocol_sha256']).encode())
                except Exception:
                    pass
            if isinstance(exc, KeyboardInterrupt):
                raise
            return {'status': 'technical_failure', 'phase': state['phase'], 'code': code,
                    'patient_level_output_emitted': False}
    finally:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        finally:
            lock.close()


def run_execute(attempt):
    import ebc_backend
    if type(attempt) is not int or not 1 <= attempt <= 99:
        return {'status': 'technical_failure', 'phase': 'preflight', 'code': 'invalid_attempt'}
    backend = ebc_backend.RealBackend()
    emit = Emitter()
    try:
        return execute_pipeline(backend, HERE / f'EXECUTE_ATTEMPT{attempt}', backend.lock_path, emit)
    finally:
        emit.close()


def run_selftest(keep=False):
    """Synthetic fixtures end to end, including the PLACEHOLDER and failure paths."""
    from fixtures.synthetic import SyntheticBackend
    root = HERE / 'selftest_runs'
    root.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='run_', dir=root))
    emit = Emitter()
    checks = []
    try:
        main = SyntheticBackend(watch=tmp / 'main')
        result = execute_pipeline(main, tmp / 'main', tmp / 'main.lock', emit)
        assert result['status'] == 'completed', result
        assert {p.name for p in (tmp / 'main').iterdir()} == set(OUTPUT_FILES)
        assert main.protocol_seen_before_sources is True
        agg = json.loads((tmp / 'main' / 'aggregate.json').read_text())
        kernel.validate_aggregate(agg)
        assert agg['sex_interpretation']['status'] == 'computed'
        assert agg['hb_detection'][kernel.COHORT]['below_12']['status'] == 'admitted'
        assert agg['inference_checks']['all_five_checkpoints_replayed_exactly'] is True
        assert sha(tmp / 'main' / 'aggregate.json') == result['aggregate_sha256']
        ebc_report.check_prose((tmp / 'main' / 'report.md').read_text())
        sex = agg['sex_interpretation']['increments_mae_positive_means_lower_error']['hemoglobin']
        assert sex['sex_increment_ridge_noncbc_age']['value'] > 0, 'synthetic sex signal not recovered'
        checks.append('main_pipeline_completed_and_validated')

        again = SyntheticBackend()
        replay = execute_pipeline(again, tmp / 'replay', tmp / 'replay.lock', emit)
        assert replay['aggregate_sha256'] == result['aggregate_sha256'], 'synthetic replay not deterministic'
        checks.append('deterministic_replay_identical_aggregate')

        placeholder = execute_pipeline(SyntheticBackend(sex_header=False), tmp / 'placeholder',
                                       tmp / 'p.lock', emit)
        assert placeholder['status'] == 'completed', placeholder
        pagg = json.loads((tmp / 'placeholder' / 'aggregate.json').read_text())
        assert pagg['sex_interpretation'] == {'status': 'PLACEHOLDER', 'role': 'understanding_not_a_gate',
                                              'reason': 'brset_patient_sex_column_absent'}
        assert 'PLACEHOLDER' in (tmp / 'placeholder' / 'report.md').read_text()
        checks.append('missing_sex_input_reported_as_placeholder')

        broken = execute_pipeline(SyntheticBackend(break_contract='cbc_name'), tmp / 'broken', tmp / 'b.lock', emit)
        assert broken['status'] == 'technical_failure' and broken['code'] == 'cbc_field_names_absent', broken
        assert {p.name for p in (tmp / 'broken').iterdir()} == {'protocol.json', 'report.md'}
        assert 'Technical failure' in (tmp / 'broken' / 'report.md').read_text()
        checks.append('input_contract_mismatch_fails_closed')

        refused = execute_pipeline(SyntheticBackend(), tmp / 'main', tmp / 'main.lock', emit)
        assert refused['code'] == 'output_folder_exists'
        checks.append('existing_output_folder_refused')

        with open(tmp / 'held.lock', 'a+b') as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = execute_pipeline(SyntheticBackend(), tmp / 'busy', tmp / 'held.lock', emit)
        assert busy['code'] == 'heavy_job_lock_busy' and not (tmp / 'busy').exists()
        checks.append('busy_heavy_job_lock_refused')
        return {'status': 'selftest_passed', 'checks': checks, 'synthetic_summary': result['summary'],
                'patient_level_output_emitted': False}
    finally:
        emit.close()
        if not keep:
            import time
            # The project tree may be cloud-synced, which can briefly hold a
            # directory open. Retry the removal of this synthetic scratch area.
            for _ in range(5):
                shutil.rmtree(tmp, ignore_errors=True)
                if not tmp.exists():
                    break
                time.sleep(0.5)
            try:
                root.rmdir()
            except OSError:
                pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selftest', action='store_true')
    mode.add_argument('--execute', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--keep-selftest-output', action='store_true')
    args = parser.parse_args(argv)
    if args.selftest:
        try:
            result = run_selftest(keep=args.keep_selftest_output)
        except AssertionError as exc:
            result = {'status': 'selftest_failed', 'detail': str(exc)[:500]}
    else:
        result = run_execute(args.attempt)
    print(json.dumps(result, sort_keys=True, default=str))
    return 0 if result.get('status') in ('completed', 'selftest_passed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
