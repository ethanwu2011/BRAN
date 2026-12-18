"""BRAN Figure 4 clinical-use runner, a retinal photograph flagging low hemoglobin.

  --selftest   synthetic fixtures end to end, no real data
  --execute    real AI-READI data

Execute mode takes the machine-wide heavy-job lock without waiting, limits
threads to two, suppresses library output at the file descriptor level, writes
protocol.json before any patient array is loaded and writes only aggregate.json
and report.md afterwards into a new EXECUTE_ATTEMPT<N> folder. Stdout carries
progress lines and one final aggregate summary only.
"""
from __future__ import annotations

import os

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
              'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import fcntl  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = Path('$BRAN_WORKSPACE')
EBC_DIR = ROOT / 'BRAN_OVERNIGHT_2026-10-01' / 'eye_blood_completion'
for _path in (str(EBC_DIR), str(ROOT)):
    if _path not in sys.path:
        sys.path.append(_path)
if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(HERE))

import ebc_kernel as ebc  # noqa: E402
import f4_kernel as f4  # noqa: E402
import f4_report  # noqa: E402

OWN_CODE = ('run.py', 'f4_kernel.py', 'f4_backend.py', 'f4_synthetic.py', 'f4_report.py', 'protocol_template.json',
            'tests/__init__.py', 'tests/test_f4_kernel.py')
EBC_CODE = ('ebc_kernel.py', 'ebc_backend.py', 'ebc_report.py', 'run.py', 'fixtures/__init__.py',
            'fixtures/synthetic.py')
# The project modules hashed by the sealed eye_blood_completion run, which Figure 4 reuses through it.
PROJECT_CODE = (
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
FLAGS = {'patient_level_output_emitted': False, 'encoder_updated': False, 'native_heads_refit': False,
         'per_person_rows_written': False, 'bootstrap_draws_written': False}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def code_hashes():
    return {'own': {name: sha(HERE / name) for name in OWN_CODE},
            'eye_blood_completion': {name: sha(EBC_DIR / name) for name in EBC_CODE},
            'project': {name: sha(ROOT / name) for name in PROJECT_CODE}}


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def runtime():
    import numpy
    import scipy
    import sklearn
    import torch
    return {'python': sys.version.split()[0], 'numpy': numpy.__version__, 'scipy': scipy.__version__,
            'sklearn': sklearn.__version__, 'torch': torch.__version__, 'thread_limit': 2}


def make_protocol(mode, binding):
    return canonical({'schema': f4.SCHEMA_PROTOCOL, 'status': 'frozen_before_computation', 'mode': mode,
                      'parameters': f4.PARAMETERS, 'binding': binding, 'code_sha256': code_hashes(),
                      'output_files': list(OUTPUT_FILES), 'runtime': runtime(), **FLAGS})


def aggregate_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def protocol_template():
    """The pre-execution protocol with execute-time fields marked. Derived from f4_kernel.PARAMETERS."""
    return canonical({
        'schema': f4.SCHEMA_PROTOCOL, 'status': 'template_filled_at_execute_time',
        'mode': 'real_r7_aireadi or synthetic_selftest', 'parameters': f4.PARAMETERS,
        'binding': ('FILLED_AT_EXECUTE_TIME eye_blood_completion RealBackend.authenticate() result, sealed '
                    'eye_blood_completion aggregate and protocol pins and reused-module drift list'),
        'code_sha256': ('FILLED_AT_EXECUTE_TIME sha256 of own files, imported eye_blood_completion files and reused '
                        'project modules'),
        'output_files': list(OUTPUT_FILES),
        'runtime': 'FILLED_AT_EXECUTE_TIME python numpy scipy sklearn torch versions and thread_limit 2', **FLAGS})


def write_exclusive(path, data, mode=0o644):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(data)


class Emitter:
    """Progress lines on the original stdout, even inside the FD-quiet block."""

    def __init__(self):
        sys.stdout.flush()
        self.fd = os.dup(1)
        self.start = time.monotonic()

    def __call__(self, phase, fold=None):
        text = (f'[fig4_low_hb_clinical_use] elapsed={time.monotonic() - self.start:7.1f}s {phase}'
                + ('' if fold is None else f' fold {int(fold)}'))
        os.write(self.fd, (text + '\n').encode())

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass


OWN_NAMES = {Path(name).name for name in OWN_CODE} | {'ebc_kernel.py', 'ebc_backend.py'}


def _locations(exc):
    return [(Path(f.filename).name, int(f.lineno)) for f in traceback.extract_tb(exc.__traceback__)
            if Path(f.filename).name in OWN_NAMES][-6:]


def _code(exc):
    """The fixed error code of a known failure, or only the exception type name."""
    if isinstance(exc, (ebc.ContractFailure, ebc.SexUnavailable)):
        return exc.code
    text = str(exc)
    if (isinstance(exc, ValueError) and 3 <= len(text) <= 120 and '_' in text
            and all(ch.isalnum() or ch in '_-' for ch in text)):
        return text
    return 'unclassified_' + type(exc).__name__


def headline(agg):
    """Small stdout summary drawn from the released aggregate."""
    sex = agg['predicted_sex_reference']
    out = {'ebc_reconciliation': agg['ebc_reconciliation'].get('status'),
           'predicted_sex_reference': {k: sex.get(k) for k in ('status', 'brset_person_cv_auroc_selected_C',
                                                               'aireadi_fraction_predicted_female',
                                                               'aireadi_mean_predicted_female_probability')},
           'age_only_reference': {k: agg['age_only_reference'][k] for k in ('status', 'selected_alpha_by_fold')},
           'cutoffs': {}}
    primary = f4.pt_key(f4.PRIMARY_PT)
    secondary = f4.pt_key(f4.SECONDARY_PT)
    for key, block in agg['cutoffs'].items():
        if block.get('status') != 'admitted':
            out['cutoffs'][key] = {'status': block.get('status'), 'result': 'PLACEHOLDER'}
            continue
        cut = {'prevalence': block['prevalence']['value'], 'prespecified_claims': block['prespecified_claims'],
               'settings': {}, 'primary_contrasts': {}}
        for name in f4.SETTINGS:
            arm = block['arms'][name]
            m = arm['probability_models'][f4.PRIMARY_MODEL]
            spec = arm['operating_points']['specificity_0.90']
            cut['settings'][name] = {
                'auroc': arm['auroc']['value'], 'calibration_slope': m['calibration_slope']['value'],
                'calibration_intercept': m['calibration_in_the_large_intercept']['value'],
                'between_fold_score_variance_share': arm['held_out_score_between_fold_variance_share'],
                f'net_benefit_{primary}': m['net_benefit'][primary].get('value'),
                f'net_benefit_{secondary}': m['net_benefit'][secondary].get('value'),
                'spec_0.90_status': spec['status'],
                'sensitivity_at_spec_0.90': spec.get('sensitivity', {}).get('value'),
                'specificity_at_spec_0.90': spec.get('specificity', {}).get('value'),
                'ppv_at_spec_0.90': spec.get('ppv', {}).get('value'),
                'cases_found_per_1000_at_spec_0.90': spec.get('cases_found_per_1000', {}).get('value')}
        for cname in f4.PARAMETERS['interpretation_rules']['primary_contrasts']:
            c = block['contrasts'][cname]
            nb = c['probability_models'][f4.PRIMARY_MODEL]['delta_net_benefit']
            op = c['operating_points']['specificity_0.90']
            cut['primary_contrasts'][cname] = {
                'delta_auroc': c['delta_auroc'], f'delta_net_benefit_{primary}_primary': nb[primary],
                f'delta_net_benefit_{secondary}_secondary': nb[secondary],
                'spec_0.90_contrast_status': op['status'],
                'delta_sensitivity_at_spec_0.90': op.get('delta_sensitivity'),
                'delta_specificity_at_spec_0.90': op.get('delta_specificity')}
        out['cutoffs'][key] = cut
    return out


def execute_pipeline(backend, out_dir, lock_path, emit):
    """Shared lifecycle for the real and the synthetic backend."""
    from run_bran_multisource_retinal_features_v2 import quiet
    from threadpoolctl import threadpool_limits
    out_dir = Path(out_dir)
    state = {'phase': 'preflight', 'created': False, 'protocol_sha256': None}
    if out_dir.exists() or out_dir.is_symlink():
        return {'status': 'technical_failure', 'phase': 'preflight', 'code': 'output_folder_exists', **FLAGS}
    lock = open(lock_path, 'a+b')
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status': 'technical_failure', 'phase': 'lock', 'code': 'heavy_job_lock_busy', **FLAGS}
        try:
            import torch
            torch.set_num_threads(2)
            with quiet(), threadpool_limits(limits=2):

                def phase(name, fold=None):
                    state['phase'] = name
                    emit(name, fold)

                phase('authentication')
                binding = backend.authenticate()
                protocol = make_protocol(backend.name, binding)
                out_dir.mkdir(mode=0o700)
                state['created'] = True
                write_exclusive(out_dir / 'protocol.json', aggregate_bytes(protocol))
                state['protocol_sha256'] = pin = sha(out_dir / 'protocol.json')
                phase('protocol_frozen')

                phase('source_loading')
                bound = backend.sources(binding)
                paired = bound.paired
                base = ebc.cohort_arrays(paired)
                predictions, age7, retina_std, checks = ebc.native_contexts(paired, backend.provider(binding), phase)

                phase('predicted_sex_reference')
                p_female, sex_diagnostics = None, None
                try:
                    features, groups, female = backend.brset_sex(bound)
                    p_female, sex_diagnostics = ebc.sex_inputs_from_brset(
                        features, groups, female, paired.r, paired.rm, base.cohort)
                    sex_status = 'computed'
                    del features, groups, female
                except ebc.SexUnavailable as exc:
                    sex_status = exc.code
                except ebc.ContractFailure as exc:
                    sex_status = 'brset_sex_contract_failed_' + exc.code
                except Exception as exc:  # noqa: BLE001
                    sex_status = 'brset_sex_binding_failed_' + type(exc).__name__.lower()
                comparators, _ = ebc.fit_comparators(base, age7, retina_std, predictions[ebc.BRAN_II], p_female,
                                                     phase)

                phase('age_only_fold_models')
                age_only = f4.age_only_fold_models(base, age7, comparators[ebc.REF_IV][:, ebc.HB])
                everything = {**predictions, **comparators}
                del predictions, comparators, age7, retina_std, p_female

                phase('bootstrap_counts')
                from bran_external_cbc_evaluation_v1 import paired_counts
                counts = paired_counts(base.folds, draws=f4.DRAWS, seed=f4.BOOTSTRAP_SEED)

                phase('ebc_reconciliation')
                reconciliation = f4.reconcile_ebc(base, everything, counts, backend.ebc_reference())

                phase('clinical_use_summary')
                aggregate = f4.summarize(base, everything, counts, sex_status=sex_status,
                                         sex_diagnostics=sex_diagnostics, age_only=age_only,
                                         reconciliation=reconciliation, inference_checks=checks)
                f4.validate_aggregate(aggregate)
                del everything, counts, age_only

                phase('post_authentication')
                f4.require(canonical(backend.authenticate()) == canonical(binding),
                           'post_authentication_binding_changed')
                f4.require(backend.sources(binding).receipt() == bound.receipt(),
                           'post_authentication_source_changed')
                f4.require(canonical(code_hashes()) == protocol['code_sha256'], 'code_changed_during_run')
                f4.require(sha(out_dir / 'protocol.json') == pin, 'protocol_changed_during_run')

                phase('writing_outputs')
                payload = aggregate_bytes(aggregate)
                aggregate_sha = hashlib.sha256(payload).hexdigest()
                report = f4_report.render(aggregate, pin, aggregate_sha, backend.name).encode()
                write_exclusive(out_dir / 'aggregate.json', payload)
                write_exclusive(out_dir / 'report.md', report)
                f4.require({p.name for p in out_dir.iterdir()} == set(OUTPUT_FILES), 'output_file_set')
            emit('completed')
            return {'status': 'completed', 'mode': backend.name, 'output_folder': str(out_dir),
                    'protocol_sha256': pin, 'aggregate_sha256': aggregate_sha, 'summary': headline(aggregate),
                    **FLAGS}
        except BaseException as exc:  # noqa: BLE001
            code = _code(exc)
            if state['created'] and out_dir.is_dir():
                failure = {'schema': f4.SCHEMA_AGGREGATE, 'status': 'technical_failure', 'phase': state['phase'],
                           'code': code, 'code_sites': [{'module': m, 'line': n} for m, n in _locations(exc)],
                           'protocol_sha256': state['protocol_sha256'], **FLAGS}
                for name, data in (('aggregate.json', aggregate_bytes(failure)),
                                   ('report.md', f4_report.failure_report(state['phase'], code, _locations(exc),
                                                                          state['protocol_sha256']).encode())):
                    try:
                        if not (out_dir / name).exists():
                            write_exclusive(out_dir / name, data)
                    except Exception:  # noqa: BLE001
                        pass
            if isinstance(exc, KeyboardInterrupt):
                raise
            return {'status': 'technical_failure', 'phase': state['phase'], 'code': code, **FLAGS}
    finally:
        try:
            fcntl.flock(lock, fcntl.LOCK_UN)
        finally:
            lock.close()


def run_execute(attempt):
    import f4_backend
    if type(attempt) is not int or not 1 <= attempt <= 99:
        return {'status': 'technical_failure', 'phase': 'preflight', 'code': 'invalid_attempt', **FLAGS}
    backend = f4_backend.RealBackend()
    emit = Emitter()
    try:
        return execute_pipeline(backend, HERE / f'EXECUTE_ATTEMPT{attempt}', backend.lock_path, emit)
    finally:
        emit.close()


def run_selftest(keep=False):
    """Synthetic fixtures end to end, including the PLACEHOLDER and failure paths."""
    from f4_synthetic import SyntheticBackend
    import unittest
    root = HERE / 'selftest_runs'
    root.mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix='run_', dir=root))
    scratch = tmp / 'scratch'
    emit = Emitter()
    checks = []
    try:
        main = SyntheticBackend(scratch, watch=tmp / 'main')
        result = execute_pipeline(main, tmp / 'main', tmp / 'main.lock', emit)
        assert result['status'] == 'completed', result
        assert {p.name for p in (tmp / 'main').iterdir()} == set(OUTPUT_FILES)
        assert main.protocol_seen_before_sources is True
        agg = json.loads((tmp / 'main' / 'aggregate.json').read_text())
        f4.validate_aggregate(agg)
        assert sha(tmp / 'main' / 'aggregate.json') == result['aggregate_sha256']
        f4_report.check_prose((tmp / 'main' / 'report.md').read_text())
        rec = agg['ebc_reconciliation']
        assert rec['status'] == 'matched' and rec['compared_numbers'] > 100 and rec['max_abs_difference'] <= 1e-9, rec
        assert ebc.RIDGE_AGE_SEX in rec['source_arms_compared']
        checks.append('main_pipeline_completed_validated_and_reconciled_with_independent_ebc_replay')
        b12 = agg['cutoffs']['below_12']
        assert b12['status'] == 'admitted'
        assert set(b12['arms']) == {n for n, _, _ in f4.ARMS}
        assert set(b12['contrasts']) == {c[0] for c in f4.CONTRASTS}
        assert all(len(a['probability_models'][f4.PRIMARY_MODEL]['net_benefit']) == 46 for a in b12['arms'].values())
        b11 = agg['cutoffs']['below_11']
        assert b11['status'] != 'admitted' and b11['result'] == 'PLACEHOLDER', b11
        assert 'PLACEHOLDER' in (tmp / 'main' / 'report.md').read_text()
        checks.append('primary_cutoff_admitted_and_unsupported_who_fallback_reported_as_placeholder')
        age = agg['age_only_reference']
        assert age['status'] == 'replayed' and age['max_abs_difference_g_dl'] <= f4.AGE_REPLAY_TOLERANCE, age
        assert len(age['selected_alpha_by_fold']) == 5, age
        sources = {n: a['cut_and_risk_map_source'] for n, a in b12['arms'].items()}
        assert sources.pop(f4.AGE_ONLY) == 'own_fold_model_training_scores', sources
        assert set(sources.values()) == {'other_folds_held_out_scores'}, sources
        for arm in b12['arms'].values():
            for op in arm['operating_points'].values():
                assert op['status'] in ('supported', 'target_not_attained', 'suppressed_cell_below_20',
                                        'unsupported_training_reference_below_20'), op
                if 'sensitivity' in op:
                    assert op['attainment']['attained'] == (op['status'] == 'supported'), op
        checks.append('age_only_fold_models_replayed_exactly_and_attainment_checked_for_every_operating_point')
        sex = agg['predicted_sex_reference']
        assert sex['status'] == 'computed' and sex['aireadi_mean_predicted_female_probability'] is not None, sex
        assert sex['aireadi_fraction_predicted_female'] is not None and sex['brset_person_cv_auroc_selected_C'], sex
        report_text = (tmp / 'main' / 'report.md').read_text()
        assert 'does not rule out sex' in report_text
        assert set(b12['prespecified_claims']['eye_gain']) == set(
            f4.PARAMETERS['interpretation_rules']['primary_contrasts'])
        assert 'Net benefit minus treat all' in report_text and 'normal residual risk map' in report_text
        checks.append('sex_proxy_transport_diagnostics_claims_and_report_tables_released')
        # Planted synthetic signal. Hemoglobin depends on sex and on one remaining measurement. The
        # synthetic retina carries sex, which the BRSET classifier recovers, and the native models are
        # random, so the fitted ridge arms must beat age only and the random native arms.
        arms = b12['arms']
        age_auc = arms['age_only']['auroc']['value']
        assert arms['ridge_age_and_predicted_sex']['auroc']['value'] > age_auc + 0.05, arms['ridge_age_and_predicted_sex']
        assert arms['ridge_remaining_no_eye']['auroc']['value'] > age_auc + 0.05, arms['ridge_remaining_no_eye']
        for cname in ('eye_and_age_minus_ridge_age_and_predicted_sex', 'remaining_no_eye_minus_ridge_remaining_no_eye'):
            delta = b12['contrasts'][cname]['delta_auroc']
            assert delta['ci95'][1] < 0, (cname, delta)
        sex_nb = arms['ridge_age_and_predicted_sex']['probability_models'][f4.PRIMARY_MODEL]
        assert sex_nb['net_benefit']['0.20']['ci95'][0] > 0, sex_nb['net_benefit']['0.20']
        assert sex_nb['net_benefit_minus_treat_all']['0.20']['ci95'][0] > 0, sex_nb['net_benefit_minus_treat_all']['0.20']
        checks.append('planted_synthetic_signal_and_adverse_comparators_recovered_by_metric_chain')

        again = SyntheticBackend(scratch)
        replay = execute_pipeline(again, tmp / 'replay', tmp / 'replay.lock', emit)
        assert replay.get('aggregate_sha256') == result['aggregate_sha256'], 'synthetic replay not deterministic'
        checks.append('deterministic_replay_identical_aggregate')

        nosex = execute_pipeline(SyntheticBackend(scratch, sex_header=False), tmp / 'nosex', tmp / 'nosex.lock', emit)
        assert nosex['status'] == 'completed', nosex
        nagg = json.loads((tmp / 'nosex' / 'aggregate.json').read_text())
        assert nagg['predicted_sex_reference'] == {'status': 'PLACEHOLDER', 'reason': 'brset_patient_sex_column_absent'}
        assert nagg['cutoffs']['below_12']['arms'][f4.SEX_ARM_NAME]['status'] == 'PLACEHOLDER'
        assert nagg['cutoffs']['below_12']['contrasts']['eye_and_age_minus_ridge_age_and_predicted_sex'][
            'status'] == 'PLACEHOLDER'
        checks.append('missing_predicted_sex_input_reported_as_placeholder')

        tampered = execute_pipeline(SyntheticBackend(scratch, reference='tampered'), tmp / 'tampered',
                                    tmp / 't.lock', emit)
        assert tampered['status'] == 'technical_failure', tampered
        assert tampered['code'] == 'ebc_reconciliation_value_mismatch', tampered
        assert {p.name for p in (tmp / 'tampered').iterdir()} == set(OUTPUT_FILES)
        tagg = json.loads((tmp / 'tampered' / 'aggregate.json').read_text())
        assert tagg['status'] == 'technical_failure' and 'cutoffs' not in tagg
        checks.append('sealed_reference_mismatch_fails_closed')

        broken = execute_pipeline(SyntheticBackend(scratch, break_contract='cbc_name'), tmp / 'broken',
                                  tmp / 'b.lock', emit)
        assert broken['status'] == 'technical_failure' and broken['code'] == 'cbc_field_names_absent', broken
        assert 'Technical failure' in (tmp / 'broken' / 'report.md').read_text()
        checks.append('input_contract_mismatch_fails_closed')

        refused = execute_pipeline(SyntheticBackend(scratch), tmp / 'main', tmp / 'main.lock', emit)
        assert refused['code'] == 'output_folder_exists'
        checks.append('existing_output_folder_refused')

        with open(tmp / 'held.lock', 'a+b') as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            busy = execute_pipeline(SyntheticBackend(scratch), tmp / 'busy', tmp / 'held.lock', emit)
        assert busy['code'] == 'heavy_job_lock_busy' and not (tmp / 'busy').exists()
        checks.append('busy_heavy_job_lock_refused_without_creating_a_folder')

        emit('unit_tests')
        suite = unittest.defaultTestLoader.discover(str(HERE / 'tests'), top_level_dir=str(HERE))
        with open(os.devnull, 'w') as sink:
            outcome = unittest.TextTestRunner(stream=sink, verbosity=0).run(suite)
        assert outcome.wasSuccessful(), f'unit tests failed {len(outcome.failures)} {len(outcome.errors)}'
        checks.append(f'unit_tests_passed_{outcome.testsRun}')
        return {'status': 'selftest_passed', 'checks': checks, 'synthetic_summary': result['summary'], **FLAGS}
    finally:
        emit.close()
        if not keep:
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
    mode.add_argument('--write-protocol-template', action='store_true')
    parser.add_argument('--attempt', type=int, default=None)
    parser.add_argument('--keep-selftest-output', action='store_true')
    args = parser.parse_args(argv)
    if args.write_protocol_template:
        (HERE / 'protocol_template.json').write_bytes(aggregate_bytes(protocol_template()))
        print(json.dumps({'status': 'protocol_template_written'}))
        return 0
    if args.selftest:
        try:
            result = run_selftest(keep=args.keep_selftest_output)
        except AssertionError as exc:
            frames = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).name == 'run.py']
            result = {'status': 'selftest_failed', 'detail': str(exc)[:500],
                      'run_py_line': frames[-1].lineno if frames else None}
    else:
        if args.attempt is None:
            parser.error('--execute needs --attempt N, 1 to 99')
        result = run_execute(args.attempt)
    print(json.dumps(result, sort_keys=True, default=str))
    return 0 if result.get('status') in ('completed', 'selftest_passed') else 1


if __name__ == '__main__':
    raise SystemExit(main())
