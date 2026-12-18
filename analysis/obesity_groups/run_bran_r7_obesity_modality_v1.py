"""Obesity subgroup analysis comparing blood, retinal and combined BRAN states.

Uses the robust clinical fold 4 checkpoint and AI-READI participants with obesity who
have all three states. For each route, UMAP and k-means (k = 3) are fitted on discovery
folds 0 to 2, the target cluster is chosen on fold 3 from raw mean CGM glucose, and
fold 4 is held out to test date-linked mean CGM glucose. The cluster structure is saved
before the fold 4 outcomes are used. The source projection and the full analysis each
run twice and must agree.

    python run_bran_r7_obesity_modality_v1.py --run-after-main-review
    python run_bran_r7_obesity_modality_v1.py --audit-saved
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
WORK = ROOT / 'BRAN_R7_OBESITY_MODALITY_2026-10-22'
CONTRACT = WORK / 'CONTRACT.txt'
OUT = ROOT / 'BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT1'
LOCK = Path('/private/tmp/bran_retinal_extraction_v1.lock')
CHECKPOINT = '1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e'
PRIOR = ROOT / 'BRAN_RETINAL_GLYCEMIC_DISCORDANCE_F6_ATTEMPT4'
SCHEMA = 'bran-r7-obesity-modality-v1'
ERROR = 'bran_r7_obesity_modality_contract_failed'
FLAGS = {
    'patient_rows_values_identifiers_states_or_assignments_emitted': False,
    'bootstrap_draws_emitted': False,
    'encoder_fitted_or_changed': False,
    'historical_failed_gate_changed': False,
    'independent_external_replication': False,
    'novel_subtype_or_clinical_utility_claimed': False,
}
OWNED = (
    'run_bran_r7_obesity_modality_v1.py',
    'test_run_bran_r7_obesity_modality_v1.py',
    'bran_r7_obesity_modality_v1.py',
    'test_bran_r7_obesity_modality_v1.py',
    'bran_r7_obesity_routes_v1.py',
    'test_bran_r7_obesity_routes_v1.py',
    'bran_fixed_frame_order_d48_v2.py',
    'bran_umap_kmeans_kernel_v1.py',
    'bran_subgroup_methods_kernel_v1.py',
    'run_bran_blood_learning_curve_v1.py',
    'BRAN_R7_OBESITY_MODALITY_2026-10-22/CONTRACT.txt',
)


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    return digest.hexdigest()


@contextmanager
def quiet():
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for fd in (*saved, null):
            os.close(fd)


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
            and path.stat().st_size < 20000000)
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result)
            result[key] = value
        return result
    value = json.loads(path.read_text(), object_pairs_hook=pairs,
                       parse_constant=lambda _x: require(False))
    require(type(value) is dict)
    return value


def write_new(path, value):
    require(path.parent == OUT and OUT.is_dir() and not OUT.is_symlink()
            and not path.exists() and not path.is_symlink())
    payload = json.dumps(value, sort_keys=True, allow_nan=False).encode() + b'\n'
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def progress(phase, status='running'):
    require(type(phase) is str and status in ('running', 'completed', 'failed'))
    write_new(OUT / 'progress.next.json', {
        'schema': SCHEMA + '-progress', 'phase': phase,
        'status': status, 'pid': os.getpid(), **FLAGS})
    os.replace(OUT / 'progress.next.json', OUT / 'progress.json')


def dependencies():
    # Importing these modules runs no analysis.
    import run_bran_retinal_glycemic_discordance_f6 as old
    import run_bran_cgm_date_linked_f6 as source
    import bran_fixed_frame_order_d48_v2 as order
    import bran_r7_obesity_routes_v1 as routes
    import bran_r7_obesity_modality_v1 as kernel
    names = tuple(sorted(set(old.CODE) | set(source.CODE) | set(OWNED)))
    return old, source, order, routes, kernel, names


def hash_codes(names):
    return {name: sha(ROOT / name) for name in names}


def umap_dependencies():
    """Check the UMAP, numba, llvmlite and pynndescent versions and hash their files."""
    import umap
    import numba
    import llvmlite
    import pynndescent
    modules = (umap, numba, llvmlite, pynndescent)
    versions = {module.__name__: module.__version__ for module in modules}
    require(versions == {'umap': '0.5.8', 'numba': '0.67.0',
                         'llvmlite': '0.49.0', 'pynndescent': '0.5.13'})
    directory = ROOT / 'local_dependencies/bran_umap_v2'
    files = {}
    for module in modules:
        package = Path(module.__file__).resolve().parent
        require(package.parent == directory.resolve())
        for path in sorted(package.rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.so', '.dylib'):
                files[str(path.relative_to(directory))] = sha(path)
    return {'versions': versions, 'files_sha256': files}


def parent_pins():
    paths = {name: PRIOR / (name + '.json')
             for name in ('protocol', 'aggregate', 'completed')}
    return {name: sha(path) for name, path in paths.items()}


def make_protocol(pre, context, source, names):
    prior = read(PRIOR / 'protocol.json')
    require(pre['checkpoint_manifest']['folds'][4]['checkpoint_sha256'] == CHECKPOINT
            and prior['r7_checkpoint_manifest'] == pre['checkpoint_manifest']
            and prior['r7_source_binding'] == pre['r7_binding'])
    return {
        'schema': SCHEMA + '-protocol',
        'status': 'frozen_before_new_projection_inference_or_clustering',
        'contract_sha256': sha(CONTRACT),
        'code_sha256': hash_codes(names),
        'parent_f6_sha256': parent_pins(),
        'source_binding': source.context_binding(context),
        'source_audit': pre['source_audit'],
        'r7_receipt': pre['r7_receipt'],
        'r7_source_binding': pre['r7_binding'],
        'checkpoint_manifest': pre['checkpoint_manifest'],
        'checkpoint_sha256': CHECKPOINT,
        'roles': {'discovery': [0, 1, 2], 'characterization': [3], 'evaluation': [4]},
        'route_names': ['blood', 'retinal', 'combined'],
        'blood_slots': [i for i in range(38) if i not in (8, 9, 20, 35, 36)],
        'shared_age': True,
        'k': 3, 'umap_seed': 93501, 'stability_resamples': 20,
        'bootstrap_draws': 1000, 'minimum_valid_draws': 900,
        'bootstrap_seed': 106122, 'family_size': 5,
        'endpoint': 'date_linked_mean_CGM_mg_dL',
        'context': 'discovery_standardized_age_BMI_HbA1c_squares_and_blood_availability',
        'target': 'combined_fold3_highest_raw_mean_CGM_discovery_overlap_crosswalk',
        'threads': 2, 'shared_lock': str(LOCK),
        'runtime': {name: importlib.metadata.version(name)
                    for name in ('numpy', 'scipy', 'scikit-learn', 'umap-learn', 'torch')},
        'umap_dependencies': umap_dependencies(),
        **FLAGS,
    }


def make_context(frame, paired, group, available, blood_slots):
    """Return the eligibility mask and the unscaled clinical context.

    The context columns are age, BMI, HbA1c and blood availability. The kernel
    standardizes them on the discovery folds.
    """
    n = len(frame.original_folds)
    names = tuple(paired.names)
    require(names.count('hba1c') == names.count('vit_bmi_vsorres') == 1
            and group.shape == available.shape == (n,)
            and group.dtype == available.dtype == np.dtype(bool))
    hslot = names.index('hba1c')
    bslot = names.index('vit_bmi_vsorres')
    require(hslot in paired.eligible_indices and bslot in paired.eligible_indices)
    age = np.asarray(frame.age_value, np.float64)
    bmi = np.asarray(paired.c[:, bslot], np.float64)
    hba1c = np.asarray(paired.c[:, hslot], np.float64)
    eligible = (group & available & (frame.age_kind == 0)
                & paired.cm[:, hslot] & paired.cm[:, bslot]
                & np.isfinite(age) & (age >= 0)
                & np.isfinite(bmi) & (bmi > 0)
                & np.isfinite(hba1c) & (hba1c > 0))
    availability = paired.cm[:, blood_slots].mean(axis=1)
    context = np.column_stack((age, bmi, hba1c, availability))
    require(np.isfinite(context[eligible]).all())
    context[~eligible] = 0.
    return eligible, context


def outcome_vectors(projection, eligible):
    """Split mean CGM glucose into a fold 3 vector and a fold 4 vector.

    prepare receives only the fold 3 values, so fold 4 outcomes stay unseen until analyze.
    """
    ids, folds, _groups, source_eligible, metrics = projection
    require(len(ids) == len(eligible) and set(metrics) == set(np.flatnonzero(source_eligible)))
    characterize = np.full(len(eligible), np.nan, np.float64)
    evaluate = np.full(len(eligible), np.nan, np.float64)
    for index, (_day, window) in metrics.items():
        require(math.isfinite(window.mean_glucose_mg_dl) and window.mean_glucose_mg_dl > 0)
        if eligible[index] and folds[index] == 3:
            characterize[index] = window.mean_glucose_mg_dl
        elif eligible[index] and folds[index] == 4:
            evaluate[index] = window.mean_glucose_mg_dl
    return characterize, evaluate


def run_locked():
    require(not OUT.exists() and not OUT.is_symlink())
    OUT.mkdir(mode=0o700)
    phase = 'authentication'
    started = time.monotonic()
    try:
        progress(phase)
        old, source, order, routes, kernel, names = dependencies()
        pre = old.preflight()
        context = source.source_context()
        frozen = make_protocol(pre, context, source, names)
        write_new(OUT / 'protocol.json', frozen)
        pin = sha(OUT / 'protocol.json')
        phase = 'source_projection'
        progress(phase)
        first = source.project(context, positional=False)
        second = source.project(context, positional=True)
        require(source.private_equal(first, second))
        support = source.support(first)
        require(support == pre['source_aggregate']['date_linked_source_support'])
        if support['obesity']['status'] != 'supported':
            report = {'status': 'unsupported', 'reason': 'date_linked_source_support'}
            state_replayed = analysis_replayed = False
        else:
            phase = 'source_order_and_state_inference'
            progress(phase)
            bound = old.load_bound_sources()
            require(bound.receipt() == pre['r7_binding'])
            captured = order.capture(bound, pre['r7_binding'], first[0], first[1])
            frame = routes.infer(bound, {
                'source_binding': pre['r7_binding'],
                'checkpoint_manifest': pre['checkpoint_manifest']},
                pre['r7_binding'], first[1], lambda *_: None)
            require(frame.checkpoint_sha256 == CHECKPOINT
                    and np.array_equal(frame.original_frame.original_folds, first[1])
                    and captured.order._source_binding == pre['r7_binding'])
            matched = frame.blood_available & frame.retinal_available & frame.combined_available
            eligible, clinical_context = make_context(
                frame.original_frame, bound.paired, first[2]['obesity'], matched,
                routes.BLOOD)
            characterization_y, test_y = outcome_vectors(first, eligible)
            state_map = {'blood': frame.blood_state192,
                         'retinal': frame.retinal_state192,
                         'combined': frame.combined_state192}
            phase = 'fixed_clustering_and_characterization'
            progress(phase)
            prepared = kernel.prepare(state_map, first[1], eligible,
                                      clinical_context, characterization_y,
                                      checkpoint_sha256=CHECKPOINT)
            structure = kernel.summarize_structure(prepared)
            require(kernel.validate_structure_summary(structure))
            # Save the cluster structure before the fold 4 outcomes are passed in.
            write_new(OUT / 'structure.json', structure)
            phase = 'heldout_clinical_evaluation'
            progress(phase)
            clinical = kernel.analyze(prepared, test_y)
            require(kernel.validate_analysis_report(clinical))
            report = {'structure': structure, 'clinical': clinical}
            phase = 'independent_fixed_analysis_replay'
            progress(phase)
            replay = kernel.prepare(state_map, second[1], eligible,
                                    clinical_context, characterization_y,
                                    checkpoint_sha256=CHECKPOINT)
            replay_report = {'structure': kernel.summarize_structure(replay),
                             'clinical': kernel.analyze(replay, test_y)}
            require(report == replay_report)
            state_replayed = analysis_replayed = True
            del bound, frame, state_map, captured, prepared, replay
        phase = 'post_authentication'
        progress(phase)
        require(frozen['code_sha256'] == hash_codes(names)
                and frozen['parent_f6_sha256'] == parent_pins()
                and frozen['contract_sha256'] == sha(CONTRACT)
                and frozen['umap_dependencies'] == umap_dependencies()
                and pin == sha(OUT / 'protocol.json')
                and sha(pre['checkpoint_path']) == CHECKPOINT
                and source.context_equal(context, source.source_context()))
        aggregate = {'schema': SCHEMA + '-aggregate',
                     'status': 'completed_exploratory_analysis',
                     'protocol_sha256': pin,
                     'source_support': support['obesity'],
                     'result': report,
                     'independent_source_projection_equal': True,
                     'independent_checkpoint_routes_equal': state_replayed,
                     'independent_fixed_analysis_equal': analysis_replayed,
                     **FLAGS}
        validate_aggregate(aggregate, pin)
        write_new(OUT / 'aggregate.json', aggregate)
        write_new(OUT / 'completed.json', {
            'schema': SCHEMA + '-completed', 'status': 'completed',
            'protocol_sha256': pin, 'aggregate_sha256': sha(OUT / 'aggregate.json'),
            'elapsed_seconds': float(time.monotonic() - started), **FLAGS})
        progress('completed', 'completed')
        return {'status': 'completed_pending_saved_audit', **FLAGS}
    except BaseException as error:
        frames = []
        for item in traceback.extract_tb(error.__traceback__):
            path = Path(item.filename)
            if path.parent == ROOT:
                frames.append({'file': path.name, 'line': item.lineno})
        write_new(OUT / 'failure.json', {
            'schema': SCHEMA + '-failure', 'status': 'closed_technical_failure',
            'phase': phase,
            'error_class': type(error).__name__ if type(error).__name__ in {
                'ValueError', 'TypeError', 'KeyError', 'FileNotFoundError', 'OSError',
                'RuntimeError', 'MemoryError', 'ImportError', 'AssertionError',
                'PermissionError', 'IndexError', 'AttributeError'} else 'other',
            'code_only_frames': frames[-12:], 'exception_text_emitted': False,
            **FLAGS})
        progress(phase, 'failed')
        return {'status': 'closed_technical_failure', 'phase': phase, **FLAGS}


def validate_aggregate(value, pin):
    require(type(value) is dict and set(value) == {
        'schema', 'status', 'protocol_sha256', 'source_support', 'result',
        'independent_source_projection_equal', 'independent_checkpoint_routes_equal',
        'independent_fixed_analysis_equal', *FLAGS}
        and value['schema'] == SCHEMA + '-aggregate'
        and value['status'] == 'completed_exploratory_analysis'
        and value['protocol_sha256'] == pin
        and value['independent_source_projection_equal'] is True
        and all(value[key] is expected for key, expected in FLAGS.items()))
    for key in ('independent_checkpoint_routes_equal', 'independent_fixed_analysis_equal'):
        require(type(value[key]) is bool)
    require(value['independent_checkpoint_routes_equal'] == value['independent_fixed_analysis_equal'])
    if value['source_support']['status'] == 'supported':
        import bran_r7_obesity_modality_v1 as kernel
        require(set(value['result']) == {'structure', 'clinical'}
                and kernel.validate_structure_summary(value['result']['structure'])
                and kernel.validate_analysis_report(value['result']['clinical']))
    else:
        require(value['result'] == {'status': 'unsupported', 'reason': 'date_linked_source_support'})


def audit_saved():
    """Check the saved outputs and code hashes without loading models or patient data."""
    require(OUT.is_dir() and not OUT.is_symlink())
    aggregate = read(OUT / 'aggregate.json')
    expected = {'protocol.json', 'progress.json', 'aggregate.json', 'completed.json'}
    if aggregate['source_support']['status'] == 'supported':
        expected.add('structure.json')
    require({p.name for p in OUT.iterdir()} == expected)
    old, source, _order, _routes, _kernel, names = dependencies()
    protocol = read(OUT / 'protocol.json')
    pin = sha(OUT / 'protocol.json')
    require(protocol['code_sha256'] == hash_codes(names)
            and protocol['contract_sha256'] == sha(CONTRACT)
            and protocol['parent_f6_sha256'] == parent_pins()
            and protocol['checkpoint_sha256'] == CHECKPOINT)
    validate_aggregate(aggregate, pin)
    if 'structure.json' in expected:
        require(aggregate['result']['structure'] == read(OUT / 'structure.json'))
    complete = read(OUT / 'completed.json')
    require(complete['status'] == 'completed'
            and complete['protocol_sha256'] == pin
            and complete['aggregate_sha256'] == sha(OUT / 'aggregate.json')
            and math.isfinite(complete['elapsed_seconds']) and complete['elapsed_seconds'] >= 0
            and all(complete[key] is expected for key, expected in FLAGS.items())
            and read(OUT / 'progress.json')['status'] == 'completed')
    return {'status': 'saved_audit_passed_without_patient_or_model_access',
            'protocol_sha256': pin, 'aggregate_sha256': sha(OUT / 'aggregate.json'), **FLAGS}


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run-after-main-review', action='store_true')
    mode.add_argument('--audit-saved', action='store_true')
    args = parser.parse_args()
    result = {'status': 'closed_preflight_failure', **FLAGS}
    try:
        with quiet(), threadpool_limits(limits=2), LOCK.open('a') as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                result = {'status': 'busy_no_source_or_effect_executed', **FLAGS}
            else:
                result = run_locked() if args.run_after_main_review else audit_saved()
    except BaseException:
        result = {'status': 'closed_outer_failure', **FLAGS}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result['status'] in {
        'completed_pending_saved_audit',
        'saved_audit_passed_without_patient_or_model_access'} else 1


if __name__ == '__main__':
    raise SystemExit(main())
