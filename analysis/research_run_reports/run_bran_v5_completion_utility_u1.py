"""U1 completion-utility runner. Holds one lock, silences library output and writes aggregate files only."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / 'BRAN_V5_COMPLETION_UTILITY_U1_DESIGN.md'
PHASES = ('authentication', 'source_loading', 'native_inference', 'checkpoint_replay',
          'fixed_readouts', 'readout_replay', 'aggregate_bootstrap', 'post_authentication', 'completed')
OWN_CODE = ('bran_v5_completion_utility_readout_u1.py', 'test_bran_v5_completion_utility_readout_u1.py',
            'bran_v5_completion_utility_metrics_u1.py', 'test_bran_v5_completion_utility_metrics_u1.py',
            'bran_v5_completion_utility_u1.py', 'test_bran_v5_completion_utility_lifecycle_u1.py',
            'run_bran_v5_completion_utility_u1.py', 'audit_bran_v5_completion_utility_u1.py',
            'run_bran_v5_completion_utility_u1_attempt1.sh',
            'run_bran_v5_completion_utility_u1_attempt2.sh',
            'diagnose_bran_agefree_reference_failure_v1.py',
            'bran_multisource_inference_v2.py', 'bran_multisource_profiles_v3.py',
            'bran_multisource_outcome_metrics_v2.py', 'bran_multisource_outcomes_v2.py',
            'bran_missingness_stress_metrics_v1.py', 'bran_external_cbc_evaluation_v1.py',
            'run_bran_overnight_diagnostic_v1.py', 'run_bran_source_pattern_v6.py')


def require(ok):
    if not ok:
        raise ValueError('completion_utility_u1_runner_contract_failed') from None


def paths(attempt):
    require(type(attempt) is int and 1 <= attempt <= 99)
    return ROOT / f'BRAN_V5_COMPLETION_UTILITY_U1_ATTEMPT{attempt}'


def code_hashes(parent):
    return {name: sha(ROOT / name) for name in sorted(set(parent.CODE) | set(OWN_CODE))}


def run(attempt, state):
    import numpy as np
    import run_bran_v5_cbc_uncertainty as parent
    import run_bran_context_preservation_v5 as v5
    from bran_multisource_binding_v3 import load_bound_sources
    from bran_multisource_protocol_v2 import digest
    import bran_v5_completion_utility_u1 as evaluation
    import bran_v5_completion_utility_readout_u1 as readout
    import bran_v5_completion_utility_metrics_u1 as metrics
    started = time.monotonic()
    out = paths(attempt)
    require(not out.exists() and not out.is_symlink())
    out.mkdir(); state['out'] = out

    def progress(phase, fold=None):
        require(phase in PHASES and (fold is None or type(fold) is int and fold in range(5)))
        state['phase'] = phase
        write_json(out/'progress.next.json', {'phase': phase, 'fold': fold, 'pid': os.getpid(),
                   'elapsed_seconds': time.monotonic()-started, 'patient_level_output_emitted': False})
        os.replace(out/'progress.next.json', out/'progress.json')

    progress('authentication')
    base, fit_protocol, _, components = parent.small_authentication()
    progress('source_loading')
    sources = load_bound_sources()
    source_receipt = sources.receipt()
    require(source_receipt == fit_protocol['source_binding'])
    paired = sources.paired
    require(set(np.unique(paired.folds)) == set(range(5)))
    names = tuple(n for n in paired.endpoint_names if n != 'mh_a1c')
    require(len(names) == len(set(names)) == 25)
    checkpoints = {str(f): {'checkpoint_sha256': components[('M', f)]['checkpoint_sha256'],
                            'binding': components[('M', f)]['binding']} for f in range(5)}
    protocol = {'schema': 'bran-v5-completion-utility-u1-protocol', 'status': 'frozen_before_inference',
        'parameters': readout.PARAMETERS, 'endpoint_names': list(names),
        'bootstrap': {'draws': 1000, 'seed': 99221, 'minimum_valid': 900,
                      'primary_contrasts': metrics.CONTRASTS,
                      'family_interval': 'two_comparisons_bonferroni_percentile_family95'},
        'baseline_record_sha256': sha(parent.BASELINE), 'source_binding': source_receipt,
        'checkpoint_binding': checkpoints, 'fold_sha256': digest(paired.folds.tolist()),
        'code_sha256': code_hashes(parent), 'design_sha256': sha(PLAN),
        'network_training_steps': 0, 'readout_selection': False, 'protected_external_data_used': False,
        'historical_gates_changed': False, 'patient_level_output_permitted': False}
    write_json(out/'protocol.json', protocol)
    pin = sha(out/'protocol.json')
    _, private = v5.paths('fit', 2)

    def provider(fold):
        require(type(fold) is int and fold in range(5))
        item = components[('M', fold)]
        require(item['binding']['role'] == 'M' and item['binding']['fold'] == fold)
        return v5.oldfit.load_checkpoint(private/f'fold{fold}_M.pt', item['checkpoint_sha256'], item['binding'])

    result = evaluation.evaluate(paired, provider, progress)
    metrics.validate_aggregate(result, names)
    progress('post_authentication')
    after_base, after_fit, _, after_components = parent.small_authentication()
    require(after_base == base and after_fit == fit_protocol)
    require(all(after_components[('M', f)] == components[('M', f)] for f in range(5)))
    require(load_bound_sources().receipt() == source_receipt)
    require(code_hashes(parent) == protocol['code_sha256'] and sha(PLAN) == protocol['design_sha256'])
    require(sha(out/'protocol.json') == pin and digest(paired.folds.tolist()) == protocol['fold_sha256'])
    require(not (out/'failure.json').exists())
    write_json(out/'aggregate.json', result)
    audit = {'status': 'authenticated', 'protocol_sha256': pin,
        'aggregate_sha256': sha(out/'aggregate.json'), 'five_checkpoint_bindings_authenticated': True,
        'source_reauthenticated': True, 'checkpoint_inference_replayed': True, 'readout_fit_replayed': True,
        'aggregate_schema_validated': True, 'patient_level_output_emitted': False,
        'historical_gates_changed': False, 'candidate_promoted': False}
    write_json(out/'audit.json', audit)
    progress('completed')
    write_json(out/'completed.json', {'status': 'authenticated_completed',
        'protocol_sha256': pin, 'aggregate_sha256': sha(out/'aggregate.json'),
        'audit_sha256': sha(out/'audit.json'), 'elapsed_seconds': time.monotonic()-started,
        'patient_level_output_emitted': False, 'scientific_goal_achieved': False})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', required=True, type=int)
    args = parser.parse_args()
    state = {'out': None, 'phase': 'authentication'}
    ok = False
    with quiet():
        try:
            with LOCK.open('a+b') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                import torch
                torch.set_num_threads(2)
                run(args.attempt, state)
                ok = True
        except Exception as exc:
            from run_bran_source_pattern_v6 import safe_site
            from diagnose_bran_agefree_reference_failure_v1 import safe_trace
            import run_bran_v5_cbc_uncertainty as parent
            from bran_v5_completion_utility_readout_u1 import QualificationFailure
            out = state['out']
            if out is not None and not (out/'completed.json').exists() and not (out/'failure.json').exists():
                write_json(out/'failure.json', {
                    'status': 'qualification_failed' if isinstance(exc, QualificationFailure) else 'technical_failure',
                    'phase': state['phase'], 'safe_code_site': safe_site(exc),
                    'safe_exception_chain': safe_trace(exc, ROOT, set(parent.CODE) | set(OWN_CODE)),
                    'patient_level_output_emitted': False})
    print(json.dumps({'status': 'completed' if ok else 'not_completed',
                      'phase': state['phase'], 'patient_level_output_emitted': False}))
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
