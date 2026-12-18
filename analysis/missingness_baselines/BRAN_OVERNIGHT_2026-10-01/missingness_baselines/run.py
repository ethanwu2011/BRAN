"""Figure 5b runner. BRAN against mask-trained missing-data baselines under the M2 masks.

Modes
  --selftest   synthetic fixtures end to end, no real data, no lock
  --execute    real data, run under the heavy-job lock
  --benchmark  synthetic timing at realistic size, no real data

Execute mode writes protocol.json before any computation, then aggregate.json
and report.md, into a new folder results/attempt<N>/ inside this analysis
folder. A technical failure leaves failure.json (phase and code site only).
Stdout carries progress lines and the final aggregate summary only.
"""
from __future__ import annotations

import os
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '2')

import argparse
import fcntl
import gc
import hashlib
import json
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# Analysis folder first, then the project root, mirroring runners launched from the root.
for _path in (str(ROOT), str(HERE)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import numpy as np  # noqa: E402

ERROR = 'missingness_baselines_runner_failed'
RESULTS = HERE / 'results'
SELFTEST_OUT = HERE / 'selftest_output'
OWN_FILES = ('run.py', 'mb_kernel.py', 'mb_metrics.py', 'mb_evaluate.py', 'mb_report.py',
             'mb_fixtures.py', 'protocol_template.json', 'README.md',
             'tests/test_missingness_baselines.py')
M2_REPORT_MANIFEST = 'BRAN_R7_MISSINGNESS_M2_REPORT_2026-09-25/manifest.json'
M2_REPORT_MANIFEST_SHA256 = 'f373b648ad15bbfaef6e90026d979126a80ddcad88bda7fae7a9d744a2780635'
M2_NATIVE_AGGREGATE_SHA256 = '90da7a28d511141ce722b1ac43dcea041fde6a655833de547189397a0223ec7f'
REUSED_MODULES = (
    'run_bran_multisource_retinal_features_v2.py', 'run_bran_r7_head_blocks_i1.py',
    'audit_bran_robust_clinical_r7_v2.py', 'run_bran_robust_clinical_r7.py',
    'run_bran_r7_fixed_state_p1.py', 'bran_r7_fixed_state_p1.py', 'build_bran_r7_scientific_audit_a1.py',
    'bran_multisource_binding_v3.py', 'bran_missingness_stress_v1.py', 'bran_missingness_stress_metrics_v1.py',
    'bran_source_pattern_metrics_v6.py', 'bran_source_pattern_evaluation_v6.py',
    'bran_multisource_inference_v2.py', 'bran_multisource_batches_v2.py', 'bran_multisource_outcomes_v2.py',
    'bran_multisource_age_v2.py', 'bran_multisource_outcome_metrics_v2.py', 'run_bran_overnight_diagnostic_v1.py',
    'bran_external_cbc_evaluation_v1.py', 'bran_matched_screening_kernel_v1.py', 'bran_robust_clinical_r7.py',
    'bran_multisource_protocol_v2.py', 'bran_multisource_training_v2.py', 'bran_clinical_semantics_v1.py',
    'bran_september_push_io_v1.py', 'bran_multisource_data_v2.py', 'run_bran_multisource_paired_binding_v2.py')


class TechnicalFailure(RuntimeError):
    pass


def require(ok, code=ERROR):
    if not ok:
        raise TechnicalFailure(code)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False, default=str).encode()).hexdigest()


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False, default=list))


class Console:
    """Progress lines go to a duplicate of the original stdout, so the quiet
    context can silence every library while this runner still reports phases."""

    def __init__(self):
        sys.stdout.flush()
        self.fd = os.dup(1)
        self.t0 = time.time()

    def line(self, text):
        os.write(self.fd, (text + '\n').encode())

    def progress(self, phase, fold=None):
        tail = '' if fold is None else f' fold={fold}'
        self.line(f'[missingness_baselines] progress phase={phase}{tail} elapsed_s={time.time() - self.t0:.0f}')

    def close(self):
        os.close(self.fd)


# Parameters and hashes

def build_parameters():
    import mb_kernel as K
    import mb_metrics as M
    import bran_matched_screening_kernel_v1 as readout
    from bran_missingness_stress_metrics_v1 import _MIN_SUPPORT
    K.check_bran_recipe()
    return canonical({
        'analysis': 'missingness_baselines', 'figure_panel': '5b', 'master_plan_step': 10,
        'patterns': list(K.PATTERNS), 'primary_patterns': list(K.PRIMARY_PATTERNS),
        'reference_pattern': K.REFERENCE_PATTERN,
        'mask_builder': 'bran_missingness_stress_v1.remove_inputs with MASK_SEED 93711, applied to full fold frames as in M2',
        'supported_rows': 'rows where remove_inputs reports available, identical to M2, all arms scored on these rows only',
        'arms': list(K.ARMS), 'contrasts': {k: list(v) for k, v in K.CONTRASTS.items()},
        'primary_contrast': K.PRIMARY_CONTRAST,
        'primary_estimand': 'equal mean over five patterns of macro AUROC over 26 conditions, BRAN minus GBM',
        'decision_rule': {'noninferiority_margin': -M.NONINFERIORITY_MARGIN,
                          'superior': 'paired 95% lower bound above 0',
                          'noninferior': 'paired 95% lower bound above -0.010',
                          'adverse': 'otherwise, reported as adverse'},
        'endpoint_rule': 'endpoint enters a pattern only if both classes appear in every outer fold, then at least 20 per class overall; five-pattern estimand requires all 26 endpoints in all five patterns',
        'auroc': 'fold-size weighted mean of per-fold AUROC (run_bran_overnight_diagnostic_v1.fold_weighted_auc)',
        'bootstrap': {'kind': 'participant paired within outer fold', 'draws': 1000,
                      'seed': K.SEEDS['bootstrap_m2'], 'minimum_valid_draws': 900, 'ci': 0.95},
        'bran': {'checkpoints': 'R7 robust attempt 1, five outer-fold R checkpoints, native screening head',
                 'inference': 'bran_multisource_inference_v2.infer_native with typed original age',
                 'replay': 'every fold reloaded and predictions required bitwise equal',
                 'm2_replay_tolerance': M.REPLAY_TOLERANCE},
        'augmentation': {'source': 'BRAN screening objective in bran_multisource_training_v2._route_masks',
                         'route_cycle': list(K.BRAN_ROUTES), 'hide_rates': list(K.EXPECTED_RATES),
                         'copies_per_training_participant': len(K.BRAN_ROUTES),
                         'rate_assignment': 'both-route copies take each rate once in a random rotation, the clinical-route copy draws a uniform rate',
                         'field_hiding': 'independent Bernoulli per observed field at the copy rate',
                         'unmasked_copy': False,
                         'drop_copies_without_physiology': True,
                         'age_augmentation': 'bran_multisource_age_v2.augment_reported_age per copy',
                         'seed_base': K.SEEDS['augmentation'], 'fit_population': 'outer-training rows only'},
        'features': {'clinical': '43 eligible fields, fold median and IQR standardized by the inherited fold transform, then 3*asinh(z/3) as in R7',
                     'observation_flags': 43, 'typed_age': 'bran_multisource_age_v2.normalize_age, 7 coordinates',
                     'retina': 'PCA 64 fitted on outer-training participants with retina, svd_solver full, plus retina-visible flag'},
        'gbm': {**K.GBM_PARAMETERS, 'random_state_base': K.SEEDS['gbm'], 'missing_values': 'native NaN', 'tuning': 'none, fixed'},
        'logistic': {'kernel': 'bran_matched_screening_kernel_v1.fit_predict family logistic',
                     'C_grid': list(readout._C_GRID), 'selection': 'mean inner-fold AUROC, smaller C breaks ties',
                     'scaler': 'StandardScaler', 'solver': 'lbfgs', 'max_iter': 5000,
                     'nonconvergence': 'candidate rejected as in the kernel',
                     'degenerate_tuning': 'if every candidate is rejected because an inner fold lacks a class, select C with the same kernel over inner folds whose validation part holds both classes (at least two), otherwise fix C at 1.0, always refit on all observed outer-training copies, and count each outcome in diagnostics',
                     'inner_folds': 'canonical disease inner folds from run_bran_overnight_diagnostic_v1._inner_context, copies inherit their participant inner fold'},
        'median_lr': 'SimpleImputer median fitted on natural outer-training rows for clinical values and retinal PCA scores, plus flags and typed age',
        'mice_lr': {**K.MICE_PARAMETERS, 'seed_base': K.SEEDS['mice'],
                    'imputed_columns': 'clinical 43 and retinal PCA 64 with typed age as complete predictors'},
        'late_fusion': 'tuned clinical logistic (median imputed clinical, flags, typed age) and tuned retinal logistic (PCA 64, typed age), averaged with bran_matched_screening_kernel_v1.late_fusion_average when both modalities are present, else the present modality',
        'disclosure': {'minimum_cell': _MIN_SUPPORT, 'coverage': 'safe_coverage plus floor-20 bands',
                       'never_written': ['per-person rows', 'identifiers', 'predictions', 'embeddings',
                                         'latent states', 'bootstrap draws']},
        'threads': 2, 'runtime_target_minutes': 60,
    })


def project_module_hashes():
    """sha256 of every project or analysis .py module currently imported."""
    out = {}
    for module in list(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if not path:
            continue
        path = Path(path).resolve()
        if path.suffix != '.py' or not path.is_file():
            continue
        try:
            rel = path.relative_to(ROOT)
        except ValueError:
            continue
        out[str(rel)] = sha_file(path)
    return dict(sorted(out.items()))


def code_hashes():
    own = {str((HERE / name).relative_to(ROOT)): sha_file(HERE / name) for name in OWN_FILES}
    reused = {name: sha_file(ROOT / name) for name in REUSED_MODULES}
    return {'own_files': own, 'declared_reused_modules': reused, 'imported_project_modules': project_module_hashes()}


# Execute-mode bindings

def bind_r7_and_m2():
    """Check the hashes of the R7 checkpoints and the sealed M2 native aggregate. Aggregates only."""
    import run_bran_r7_head_blocks_i1 as i1
    import build_bran_r7_scientific_audit_a1 as a1
    binding = i1.authenticate()
    native, _fixed, receipts = a1.sources()
    manifest_path = ROOT / M2_REPORT_MANIFEST
    require(sha_file(manifest_path) == M2_REPORT_MANIFEST_SHA256, 'm2_report_manifest_changed')
    manifest = json.loads(manifest_path.read_text())
    require(receipts['native']['aggregate_sha256'] == M2_NATIVE_AGGREGATE_SHA256
            and manifest['source_receipts']['native']['aggregate_sha256'] == M2_NATIVE_AGGREGATE_SHA256
            and manifest['source_receipts']['P1'] == receipts['P1'], 'm2_native_receipt_mismatch')
    require(native['stress_primary'].get('complete_26_panel') is True, 'm2_primary_not_complete')
    m2 = {'native_terminal': receipts['native'], 'p1_receipt': receipts['P1'],
          'm2_report_manifest_sha256': M2_REPORT_MANIFEST_SHA256,
          'native_aggregate_sha256': M2_NATIVE_AGGREGATE_SHA256}
    return binding, native, m2


def load_sources(binding):
    import run_bran_r7_head_blocks_i1 as i1
    return i1.sources(binding)


def make_provider(binding):
    import run_bran_robust_clinical_r7 as r7
    _, private = r7.paths('fit', 1)
    manifest = binding['checkpoint_manifest']
    require(manifest['component_role'] == 'R' and len(manifest['folds']) == 5, 'r7_manifest_invalid')

    def provider(fold):
        item = manifest['folds'][fold]
        require(item['fold'] == fold, 'r7_manifest_fold_mismatch')
        return r7.load_checkpoint(private / f'fold{fold}_R.pt', item['checkpoint_sha256'], item['binding'])
    return provider


def canonical_inner_folds(paired):
    """Bind the canonical disease inner folds and check row alignment without returning rows."""
    import bran_september_push_io_v1 as io
    import run_bran_overnight_diagnostic_v1 as base
    ctx, folds, c0, cm0, _eligible, _r0, rm0, _ages, names = io.load_context()
    require(np.array_equal(np.asarray(folds, np.int64), np.asarray(paired.folds, np.int64))
            and tuple(names) == tuple(paired.names)
            and np.array_equal(np.asarray(c0, np.float64), np.asarray(paired.c, np.float64), equal_nan=True)
            and np.array_equal(np.asarray(cm0, bool), np.asarray(paired.cm, bool))
            and np.array_equal(np.asarray(rm0, bool), np.asarray(paired.rm, bool)),
            'inner_fold_context_row_alignment_failed')
    inner, identities = {}, []
    for fold in range(5):
        train = np.flatnonzero(np.asarray(paired.folds) != fold)
        ids, identity = base._inner_context(ctx, train, fold)
        require(identity == paired.receipt['inner_fold_sha256'][fold], 'inner_fold_identity_mismatch')
        ids = np.asarray(ids)
        require(ids.shape == (len(train),) and np.all(np.equal(np.mod(ids, 1), 0)), 'inner_fold_ids_invalid')
        ids = ids.astype(np.int64)
        require(ids.min() >= 0 and len(np.unique(ids)) >= 2, 'inner_fold_ids_invalid')
        inner[fold] = ids
        identities.append(identity)
    del ctx, c0, cm0, rm0
    return inner, {'source': 'canonical_disease_inner_v1', 'inner_fold_sha256': identities}


def seeded_inner_folds(paired):
    inner = {}
    folds = np.asarray(paired.folds)
    for fold in range(5):
        m = int((folds != fold).sum())
        inner[fold] = np.random.default_rng(97601 + fold).permutation(np.arange(m) % 5).astype(np.int64)
    return inner, {'source': 'seeded_uniform_5_fold_explicit_fallback', 'seed_base': 97601}


def safe_site(exc):
    site = {'file': 'unclassified', 'line': None}
    for frame in traceback.extract_tb(exc.__traceback__):
        path = Path(frame.filename)
        try:
            path.resolve().relative_to(ROOT)
        except ValueError:
            continue
        if path.suffix == '.py':
            site = {'file': path.name, 'line': frame.lineno}
    message = str(exc)
    # Only code-like messages are echoed. A message must contain a letter, so a bare number never leaks.
    code = message if re.fullmatch(r'(?=[a-z0-9_]*[a-z])[a-z0-9_]{3,80}', message or '') else 'unclassified'
    return site, type(exc).__name__, code


def write_json(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')


def write_text(path, text):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as stream:
        stream.write(text)


def summary_line(aggregate, out):
    five = aggregate['five_pattern'].get('summary') or {}
    arms = {a: round(v['auroc'], 4) for a, v in five.get('arms', {}).items()}
    p = aggregate['primary']
    return json.dumps({'status': 'completed', 'output_folder': str(out),
                       'primary_contrast': p['contrast'], 'classification': p['classification'],
                       'delta': None if p.get('delta') is None else round(p['delta'], 4),
                       'ci95': None if p.get('ci95') is None else [round(x, 4) for x in p['ci95']],
                       'five_pattern_mean_auroc': arms, 'm2_replay': aggregate['m2_replay']['status'],
                       'patient_level_output_emitted': False}, sort_keys=True)


def heavy_job_lock():
    """The project's machine-wide heavy-job lock, shared with every R7 runner."""
    from run_bran_multisource_retinal_features_v2 import LOCK
    return LOCK


def execute(attempt, inner_mode):
    from run_bran_multisource_retinal_features_v2 import quiet
    console = Console()
    out = RESULTS / f'attempt{attempt}'
    state = {'phase': 'lock', 'out': None}
    ok = False
    try:
        if out.exists() or out.is_symlink():
            raise TechnicalFailure('output_folder_exists_choose_new_attempt')
        with heavy_job_lock().open('a+b') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise TechnicalFailure('heavy_job_lock_busy') from None
            RESULTS.mkdir(mode=0o700, exist_ok=True)
            out.mkdir(mode=0o700)
            state['out'] = out
            with quiet():
                import torch
                from threadpoolctl import threadpool_limits
                torch.set_num_threads(2)
                with threadpool_limits(limits=2):
                    aggregate = _execute_body(out, state, console, inner_mode)
        ok = True
        console.line(summary_line(aggregate, out))
    except BaseException as exc:  # noqa: BLE001  record a technical message only
        site, kind, code = safe_site(exc)
        if state['out'] is not None and not (out / 'failure.json').exists():
            try:
                write_json(out / 'failure.json', {'status': 'technical_failure', 'phase': state['phase'],
                                                  'error_type': kind, 'error_code': code, 'code_site': site,
                                                  'patient_level_output_emitted': False})
            except OSError:
                pass
        console.line(json.dumps({'status': 'technical_failure', 'phase': state['phase'],
                                 'error_type': kind, 'error_code': code, 'code_site': site,
                                 'patient_level_output_emitted': False}, sort_keys=True))
    finally:
        console.close()
    return 0 if ok else 1


def _execute_body(out, state, console, inner_mode):
    import mb_evaluate as E
    import mb_report as R

    def phase(name, fold=None):
        state['phase'] = name
        console.progress(name, fold)

    phase('authentication')
    binding, native, m2 = bind_r7_and_m2()
    phase('source_loading')
    bound = load_sources(binding)
    paired = bound.paired
    source_receipt_sha = canonical_sha(bound.receipt())
    del bound  # unpaired training pools are not needed and are released before fitting
    gc.collect()
    names = tuple(paired.endpoint_names)
    require(set(native['stress_profiles']['available']['endpoints']) == set(names) and len(names) == 26,
            'endpoint_set_differs_from_m2')
    phase('inner_folds')
    inner, inner_receipt = canonical_inner_folds(paired) if inner_mode == 'canonical' else seeded_inner_folds(paired)
    phase('protocol')
    protocol = canonical({
        'schema': 'bran-overnight-missingness-baselines-protocol-v1',
        'status': 'frozen_before_computation', 'parameters': build_parameters(),
        'code_sha256': code_hashes(), 'r7_binding': binding, 'm2_binding': m2,
        'source_binding_sha256': source_receipt_sha, 'inner_folds': inner_receipt,
        'output_folder': str(out.relative_to(ROOT)),
        'patient_level_output_permitted': False})
    write_json(out / 'protocol.json', protocol)
    protocol_pin = sha_file(out / 'protocol.json')
    provider = make_provider(binding)
    phase('evaluation_start')
    aggregate = E.evaluate(paired, provider, inner, m2_reference=native,
                           progress=lambda p, fold=None: phase(p, fold))
    phase('post_authentication')
    post_binding, post_native, post_m2 = bind_r7_and_m2()
    require(post_binding == binding and post_m2 == m2, 'post_authentication_binding_changed')
    fresh = load_sources(binding)
    require(canonical_sha(fresh.receipt()) == source_receipt_sha, 'post_authentication_source_changed')
    del fresh
    gc.collect()
    hashes = code_hashes()
    require(hashes['own_files'] == protocol['code_sha256']['own_files']
            and hashes['declared_reused_modules'] == protocol['code_sha256']['declared_reused_modules'],
            'code_changed_during_run')
    before = protocol['code_sha256']['imported_project_modules']
    require(all(hashes['imported_project_modules'].get(k) == v for k, v in before.items()), 'code_changed_during_run')
    late = {k: v for k, v in hashes['imported_project_modules'].items() if k not in before}
    require(sha_file(out / 'protocol.json') == protocol_pin, 'protocol_changed_during_run')
    aggregate = {**aggregate, 'protocol_sha256': protocol_pin,
                 'project_modules_imported_after_protocol': late}
    import mb_metrics as M
    M.assert_disclosure_safe(aggregate)
    phase('write_outputs')
    report = R.render(aggregate, protocol_pin)  # rendered first so both files are written back to back
    write_json(out / 'aggregate.json', aggregate)
    write_text(out / 'report.md', report)
    require({p.name for p in out.iterdir()} == {'protocol.json', 'aggregate.json', 'report.md'}, 'unexpected_output_files')
    phase('completed')
    return aggregate


# Self-test and benchmark

def selftest(n=240):
    import torch
    from threadpoolctl import threadpool_limits
    import mb_evaluate as E
    import mb_fixtures as F
    import mb_metrics as M
    import mb_report as R
    console = Console()
    ok = False
    try:
        torch.set_num_threads(2)
        with threadpool_limits(limits=2):
            console.progress('selftest_fixture')
            paired = F.synthetic_paired(n=n)
            provider = F.synthetic_provider(paired)
            inner = F.synthetic_inner_folds(paired)
            console.progress('selftest_m2_reference_with_m2_code')
            reference, _ = F.m2_reference_from_m2_code(paired, provider)
            if SELFTEST_OUT.exists():
                shutil.rmtree(SELFTEST_OUT)
            SELFTEST_OUT.mkdir(mode=0o700)
            protocol = canonical({'schema': 'bran-overnight-missingness-baselines-protocol-v1',
                                  'status': 'synthetic_selftest', 'parameters': build_parameters(),
                                  'code_sha256': code_hashes(), 'synthetic_fixture': True,
                                  'patient_level_output_permitted': False})
            write_json(SELFTEST_OUT / 'protocol.json', protocol)
            pin = sha_file(SELFTEST_OUT / 'protocol.json')
            aggregate = E.evaluate(paired, provider, inner, m2_reference=reference,
                                   progress=lambda p, fold=None: console.progress('selftest_' + p, fold))
            aggregate = {**aggregate, 'protocol_sha256': pin, 'synthetic_fixture': True}
            checks = {}
            checks['m2_replay_exact'] = (aggregate['m2_replay']['status'] == 'passed'
                                        and aggregate['m2_replay']['max_abs_difference'] == 0.0)
            bad = json.loads(json.dumps(reference))
            bad['stress_primary']['patterns']['no_retina']['arms']['S']['auroc'] += 1e-6
            try:
                M.m2_replay(bad, aggregate['five_pattern'], aggregate['profiles'], tuple(paired.endpoint_names))
                checks['m2_replay_fails_closed'] = False
            except M.ReplayMismatch:
                checks['m2_replay_fails_closed'] = True
            summary = aggregate['five_pattern']['summary']
            checks['five_pattern_complete'] = aggregate['five_pattern']['complete_26_panel'] is True
            checks['comparators_learn_signal'] = all(summary['arms'][a]['auroc'] > 0.6 for a in ('GBM', 'MICE_LR', 'MEDIAN_LR', 'LATE_FUSION'))
            checks['decision_present'] = aggregate['primary']['classification'] in (
                'superior', 'noninferior_not_superior', 'not_noninferior_adverse')
            M.assert_disclosure_safe(aggregate)
            checks['disclosure_safe'] = True
            write_json(SELFTEST_OUT / 'aggregate.json', aggregate)
            text = R.render(aggregate, pin)
            write_text(SELFTEST_OUT / 'report.md', text)
            checks['outputs_round_trip'] = json.loads((SELFTEST_OUT / 'aggregate.json').read_text()) == canonical(aggregate)
            checks['only_expected_files'] = {p.name for p in SELFTEST_OUT.iterdir()} == {'protocol.json', 'aggregate.json', 'report.md'}
            ok = all(checks.values())
            console.line(json.dumps({'status': 'selftest_passed' if ok else 'selftest_failed', 'checks': checks,
                                     'synthetic_n': n, 'elapsed_s': round(time.time() - console.t0, 1),
                                     'synthetic_five_pattern_auroc': {a: round(v['auroc'], 3) for a, v in summary['arms'].items()},
                                     'output_folder': str(SELFTEST_OUT)}, sort_keys=True))
    except BaseException as exc:  # noqa: BLE001
        site, kind, code = safe_site(exc)
        console.line(json.dumps({'status': 'selftest_failed', 'error_type': kind, 'error_code': code,
                                 'code_site': site}, sort_keys=True))
    finally:
        console.close()
    return 0 if ok else 1


def benchmark(n=1930):
    """Time one outer fold at a realistic synthetic size and extrapolate to five folds."""
    import torch
    from threadpoolctl import threadpool_limits
    import mb_evaluate as E
    import mb_fixtures as F
    import mb_kernel as K
    from bran_clinical_semantics_v1 import CBC_FIELDS
    from bran_multisource_outcomes_v2 import original_age
    console = Console()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        paired = F.synthetic_paired(n=n)
        inner = F.synthetic_inner_folds(paired)
        transform = paired.transforms[0]
        c, cm = transform.clinical(paired.c, paired.cm)
        r, rm = transform.retinal(paired.r, paired.rm)
        slots = tuple(paired.names.index(f) for f in CBC_FIELDS)
        hidden = K.pattern_masks(c, cm, r, rm, slots)
        diag = E.new_diagnostics()
        marks = []
        start = time.time()
        E._baseline_fold(paired, 0, transform, c, cm, r, rm, hidden, inner[0], original_age(paired),
                         lambda p, fold=None: marks.append((p, time.time() - start)), diag)
        total = time.time() - start
    steps = {marks[i][0]: round((marks[i + 1][1] if i + 1 < len(marks) else total) - marks[i][1], 1)
             for i in range(len(marks))}
    console.line(json.dumps({'status': 'benchmark_completed', 'synthetic_n': n, 'one_fold_seconds': round(total, 1),
                             'step_seconds': steps, 'five_fold_estimate_minutes': round(5 * total / 60, 1)},
                            sort_keys=True))
    console.close()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--selftest', action='store_true')
    mode.add_argument('--execute', action='store_true')
    mode.add_argument('--benchmark', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--inner-folds', choices=('canonical', 'seeded'), default='canonical')
    parser.add_argument('--synthetic-n', type=int, default=None)
    args = parser.parse_args()
    if args.selftest:
        return selftest(args.synthetic_n or 240)
    if args.benchmark:
        return benchmark(args.synthetic_n or 1930)
    if not (1 <= args.attempt <= 99):
        print(json.dumps({'status': 'technical_failure', 'error_code': 'attempt_out_of_range'}))
        return 1
    return execute(args.attempt, args.inner_folds)


if __name__ == '__main__':
    raise SystemExit(main())
