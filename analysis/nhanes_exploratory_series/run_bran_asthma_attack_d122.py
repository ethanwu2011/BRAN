"""Runner for the D122 asthma-attack analysis.

It runs clinical inference, an independent private replay and an audit of the saved files.
"""

import argparse
from dataclasses import dataclass

import numpy as np

import bran_asthma_attack_runtime_d122 as rt
import run_bran_asthma_attack_source_d122 as source_run
import bran_asthma_attack_source_d122 as source
import bran_asthma_attack_state_d122 as state
import bran_asthma_attack_effect_d122 as effect
import run_bran_task_balance_d103 as model_api

ROOT = rt.ROOT
OUT = ROOT / 'BRAN_ASTHMA_ATTACK_D122_ATTEMPT1'
AUDIT = ROOT / 'BRAN_ASTHMA_ATTACK_D122_ATTEMPT1_AUDIT'
ADMISSION = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-10-06/D122_ASTHMA_CLINICAL_EXECUTION_ADMISSION.json'
SCHEMA = 'bran-asthma-attack-d122-v1'
CODE = (
    'run_bran_asthma_attack_d122.py',
    'tests/test_run_bran_asthma_attack_d122.py',
    'tests/test_bran_asthma_attack_state_d122.py',
    'tests/test_bran_asthma_attack_effect_d122.py',
    'run_bran_asthma_attack_source_d122.py',
    'tests/test_run_bran_asthma_attack_source_d122.py',
    'tests/test_bran_asthma_attack_source_d122.py',
    'tests/test_acquire_bran_asthma_attack_d122.py',
    'tests/test_bran_asthma_attack_runtime_d122.py',
)
FLAGS = {'patient_content_emitted': False, 'encoder_updated': False,
         'prior_study_rerun': False}


def saved_binding():
    code = rt.code_closure(CODE)
    admission_sha = rt.admission(ADMISSION, 'clinical', code)
    saved = source_run.authenticate_saved(require_audit=True)
    support = saved['aggregate']['support']
    rt.require(type(support) is dict and set(support) == {'primary'}
               and support['primary'] is True)
    prior = model_api._d50_saved_receipt()
    binding = {
        'contract_sha256': rt.CONTRACT_SHA256,
        'admission_sha256': admission_sha,
        'source_receipts': saved['pins'],
        'cache_sha256': saved['completed']['cache_sha256'],
        'support': support,
        'model_receipts': prior['pins'],
        'r7_fold4': prior['protocol']['r7_fold4'],
        'code_sha256': code,
    }
    return binding, prior['protocol']


def preflight():
    binding, prior = saved_binding()
    r7, fold, checkpoint = model_api._r7_model_only(prior)
    rt.require(fold['fold'] == 4
               and fold['checkpoint_sha256'] == binding['r7_fold4']['checkpoint_sha256'])
    return binding, (r7, fold, checkpoint)


@dataclass(frozen=True, repr=False)
class PrivatePass:
    source: object
    state: object
    analysis: object

    def __repr__(self):
        return '<D122 private clinical pass withheld>'

    def __reduce_ex__(self, protocol):
        raise TypeError(rt.ERROR)


def private_pass(live, expected_support):
    with np.load(source_run.CACHE, allow_pickle=False) as archive:
        private = source.restore_cache_arrays({name: archive[name] for name in archive.files})
    rt.require(source.validate_private(private)
               and type(expected_support) is dict
               and rt.same_json(dict(private.support), expected_support)
               and dict(private.support).get('primary') is True)
    r7, fold, checkpoint = live
    model, transform = r7.load_checkpoint(
        checkpoint, fold['checkpoint_sha256'], fold['binding'])
    inferred = state.build(
        private, model, transform, fold['binding']['transform_sha256'])
    analysis = effect.analyze(inferred.effect_inputs, private.support)
    rt.require(effect.validate_aggregate(analysis.aggregate))
    return PrivatePass(private, inferred, analysis)


def exact_private_equal(left, right):
    return bool(type(left) is type(right) is PrivatePass
                and source.private_equal(left.source, right.source)
                and state.exact_private_equal(left.state, right.state)
                and effect.exact_private_equal(left.analysis, right.analysis))


def run():
    binding, live = preflight()
    rt.make_output(OUT)
    phase = 'authentication'
    try:
        rt.progress(OUT, phase)
        rt.write_json(OUT / 'protocol.json', {
            'schema': SCHEMA + '-protocol',
            'status': 'frozen_before_effect',
            **binding,
            **FLAGS,
        })
        phase = 'first_inference'
        rt.progress(OUT, phase)
        first = private_pass(live, binding['support'])
        between, replay_live = preflight()
        rt.require(between == binding)
        phase = 'second_inference'
        rt.progress(OUT, phase)
        second = private_pass(replay_live, binding['support'])
        phase = 'private_replay'
        rt.progress(OUT, phase)
        rt.require(exact_private_equal(first, second))
        phase = 'post_authentication'
        rt.progress(OUT, phase)
        after, _ = preflight()
        rt.require(after == binding)
        rt.write_json(OUT / 'aggregate.json', {
            'schema': SCHEMA + '-aggregate',
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            'effects': first.analysis.aggregate,
            'exact_private_replay': True,
            **FLAGS,
        })
        rt.progress(OUT, 'completed')
        rt.write_json(OUT / 'completed.json', {
            'schema': SCHEMA + '-completed',
            'status': 'clinical_completed',
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
            'exact_private_replay': True,
            **FLAGS,
        })
        return {'status': 'clinical_complete_pending_saved_audit', **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        rt.failure(OUT, phase, error)
        raise ValueError(rt.ERROR) from None


def authenticate_saved(require_audit=True):
    """Verify saved clinical bytes and bindings without decoding cache or model."""
    rt.require(OUT.is_dir() and not OUT.is_symlink()
               and {path.name for path in OUT.iterdir()} == {
                   'protocol.json', 'aggregate.json', 'completed.json', 'progress.json',
               })
    binding, _ = saved_binding()
    protocol = rt.read_json(OUT / 'protocol.json')
    aggregate = rt.read_json(OUT / 'aggregate.json')
    completed = rt.read_json(OUT / 'completed.json')
    rt.require(rt.same_json(protocol, {
        'schema': SCHEMA + '-protocol',
        'status': 'frozen_before_effect',
        **binding,
        **FLAGS,
    }) and set(aggregate) == {
        'schema', 'protocol_sha256', 'effects', 'exact_private_replay', *FLAGS,
    } and aggregate['schema'] == SCHEMA + '-aggregate'
       and aggregate['protocol_sha256'] == rt.sha(OUT / 'protocol.json')
       and aggregate['exact_private_replay'] is True
       and all(aggregate[name] is value for name, value in FLAGS.items())
       and effect.validate_aggregate(aggregate['effects']))
    rt.require(rt.same_json(completed, {
        'schema': SCHEMA + '-completed',
        'status': 'clinical_completed',
        'protocol_sha256': rt.sha(OUT / 'protocol.json'),
        'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
        'exact_private_replay': True,
        **FLAGS,
    }) and rt.same_json(rt.read_json(OUT / 'progress.json'), {
        'phase': 'completed', 'patient_content_emitted': False,
    }))
    pins = {name: rt.sha(OUT / name)
            for name in ('protocol.json', 'aggregate.json', 'completed.json')}
    record = {
        'schema': SCHEMA + '-audit',
        'status': 'saved_bytes_verified',
        'receipts': dict(pins),
        'source_and_code_bindings_verified': True,
        'model_loaded': False,
        'cache_decoded': False,
        **FLAGS,
    }
    if require_audit:
        rt.require(AUDIT.is_dir() and not AUDIT.is_symlink()
                   and {path.name for path in AUDIT.iterdir()} == {'audit.json'}
                   and rt.same_json(rt.read_json(AUDIT / 'audit.json'), record))
        pins['audit.json'] = rt.sha(AUDIT / 'audit.json')
    return {'protocol': protocol, 'aggregate': aggregate, 'pins': pins, 'audit': record}


def audit():
    saved = authenticate_saved(require_audit=False)
    rt.make_output(AUDIT)
    rt.write_json(AUDIT / 'audit.json', saved['audit'])
    return {'status': 'clinical_saved_audit_passed', **FLAGS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--run', action='store_true')
    modes.add_argument('--audit-saved', action='store_true')
    args = parser.parse_args(argv)
    return rt.cli(run if args.run else audit)


if __name__ == '__main__':
    raise SystemExit(main())
