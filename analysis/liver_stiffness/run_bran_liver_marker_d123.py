"""D123 reconstruction and paired liver-marker interpretation. Run with --run, or check saved outputs with --audit-saved."""

import argparse
from dataclasses import dataclass
import numpy as np

import bran_liver_marker_interpretation_d123 as effect
import bran_liver_marker_runtime_d123 as rt
import bran_liver_marker_source_d123 as marker_source
import bran_liver_stiffness_source_d121 as d121_source
import bran_liver_stiffness_state_d121 as d121_state
import run_bran_liver_marker_source_d123 as source_run
import run_bran_liver_stiffness_d121 as d121_clinical_run
import run_bran_liver_stiffness_source_d121 as d121_source_run
import run_bran_task_balance_d103 as model_api

ROOT = rt.ROOT
OUT = ROOT / 'BRAN_LIVER_MARKER_D123_ATTEMPT1'
AUDIT = ROOT / 'BRAN_LIVER_MARKER_D123_ATTEMPT1_AUDIT'
ADMISSION = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-10-06/D123_CLINICAL_EXECUTION_ADMISSION.json'
SCHEMA = 'bran-liver-marker-d123-v1'
FLAGS = {
    'patient_content_emitted': False,
    'encoder_updated': False,
    'prior_study_rerun': False,
}
CODE = (
    'run_bran_liver_marker_d123.py',
    'tests/test_run_bran_liver_marker_d123.py',
    'bran_liver_marker_runtime_d123.py',
    'tests/test_bran_liver_marker_runtime_d123.py',
    'run_bran_liver_marker_source_d123.py',
    'tests/test_run_bran_liver_marker_source_d123.py',
    'bran_liver_marker_source_d123.py',
    'tests/test_bran_liver_marker_source_d123.py',
    'bran_liver_marker_interpretation_d123.py',
    'tests/test_bran_liver_marker_interpretation_d123.py',
    'run_bran_liver_stiffness_d121.py',
    'run_bran_liver_stiffness_source_d121.py',
    'bran_liver_stiffness_source_d121.py',
    'bran_liver_stiffness_state_d121.py',
    'bran_liver_stiffness_effect_d121.py',
    'bran_liver_stiffness_runtime_d121.py',
)


def _pins_match(actual, expected):
    return (type(actual) is dict
            and all(actual.get(name) == digest for name, digest in expected.items()))


def saved_binding():
    code = rt.code_closure(CODE)
    admission_sha = rt.admission(ADMISSION, 'clinical', code)
    source_saved = source_run.authenticate_saved(require_audit=True)
    rt.require(source_saved['aggregate']['combined_support'] is True)
    d121_source_saved = d121_source_run.authenticate_saved(require_audit=True)
    d121_clinical_saved = d121_clinical_run.authenticate_saved(require_audit=True)
    rt.require(_pins_match(d121_source_saved['pins'], source_run.D121_SOURCE_RECEIPTS)
               and _pins_match(d121_clinical_saved['pins'], source_run.D121_CLINICAL_RECEIPTS))
    prior = model_api._d50_saved_receipt()
    d121_protocol = d121_clinical_saved['protocol']
    rt.require(d121_protocol['model_receipts'] == prior['pins']
               and d121_protocol['r7_fold4'] == prior['protocol']['r7_fold4'])
    binding = {
        'contract_sha256': rt.CONTRACT_SHA256,
        'admission_sha256': admission_sha,
        'code_sha256': code,
        'd123_source_receipts': dict(source_saved['pins']),
        'd123_source_support': {'primary': True},
        'd121_source_receipts': dict(d121_source_saved['pins']),
        'd121_clinical_receipts': dict(d121_clinical_saved['pins']),
        'd121_cache_sha256': d121_source_saved['completed']['cache_sha256'],
        'd121_model_receipts': dict(prior['pins']),
        'r7_fold4': prior['protocol']['r7_fold4'],
    }
    return binding, prior['protocol']


def preflight():
    binding, prior = saved_binding()
    r7, fold, checkpoint = model_api._r7_model_only(prior)
    rt.require(fold['fold'] == 4
               and fold['checkpoint_sha256'] == binding['r7_fold4']['checkpoint_sha256']
               and fold['binding'] == binding['r7_fold4']['binding'])
    return binding, (r7, fold, checkpoint)


@dataclass(frozen=True, repr=False)
class PrivatePass:
    source: object
    qualification: object
    state: object
    analysis: object

    def __repr__(self):
        return '<D123 private clinical pass withheld>'

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(rt.ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(rt.ERROR) from None


def private_pass(live, expected_support, expected_cache_sha256):
    private = source_run.load_authenticated_cache(expected_cache_sha256)
    qualification = marker_source.qualify(private)
    rt.require(marker_source.validate_private(qualification)
               and rt.same_json(dict(qualification.support), expected_support)
               and expected_support == {'primary': True})
    r7, fold, checkpoint = live
    model, transform = r7.load_checkpoint(
        checkpoint, fold['checkpoint_sha256'], fold['binding'])
    inferred = d121_state.build(
        private, model, transform, fold['binding']['transform_sha256'])
    effect_arrays = dict(inferred.effect_inputs)
    effect_arrays['values21'] = private.arrays['values21']
    analysis = effect.analyze(effect_arrays, qualification.support)
    rt.require(effect.validate_aggregate(analysis.aggregate))
    return PrivatePass(private, qualification, inferred, analysis)


def exact_private_equal(left, right):
    return bool(
        type(left) is type(right) is PrivatePass
        and d121_source.private_equal(left.source, right.source)
        and marker_source.private_equal(left.qualification, right.qualification)
        and d121_state.exact_private_equal(left.state, right.state)
        and effect.exact_private_equal(left.analysis, right.analysis)
    )


def run():
    # If source qualification failed, the question ends here and no effects are computed.
    source_saved = source_run.authenticate_saved(require_audit=True)
    if source_saved['aggregate']['combined_support'] is not True:
        return {'status': 'closed_source_unsupported', **FLAGS}
    binding, live = preflight()
    rt.make_output(OUT)
    phase = 'authentication'
    code_paths = set(binding['code_sha256'])
    try:
        rt.progress(OUT, phase)
        rt.write_json(OUT / 'protocol.json', {
            'schema': SCHEMA + '-protocol',
            'status': 'frozen_before_inference',
            **binding,
            **FLAGS,
        })
        phase = 'first_inference'
        rt.progress(OUT, phase)
        first = private_pass(live, binding['d123_source_support'],
                             binding['d121_cache_sha256'])
        between, replay_live = preflight()
        rt.require(between == binding)
        phase = 'second_inference'
        rt.progress(OUT, phase)
        second = private_pass(replay_live, binding['d123_source_support'],
                              binding['d121_cache_sha256'])
        phase = 'private_replay'
        rt.progress(OUT, phase)
        rt.require(exact_private_equal(first, second))
        phase = 'post_authentication'
        rt.progress(OUT, phase)
        after, _ = preflight()
        rt.require(after == binding)
        aggregate = {
            'schema': SCHEMA + '-aggregate',
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            'analysis': first.analysis.aggregate,
            'exact_private_replay': True,
            'cache_decoded_for_inference': True,
            'model_loaded_for_inference': True,
            **FLAGS,
        }
        rt.require(effect.validate_aggregate(aggregate['analysis']))
        rt.write_json(OUT / 'aggregate.json', aggregate)
        rt.progress(OUT, 'completed')
        rt.write_json(OUT / 'completed.json', {
            'schema': SCHEMA + '-completed',
            'status': 'clinical_completed',
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
            'd121_cache_sha256': binding['d121_cache_sha256'],
            'exact_private_replay': True,
            'cache_decoded_for_inference': True,
            'model_loaded_for_inference': True,
            **FLAGS,
        })
        return {'status': 'clinical_complete_pending_saved_audit', **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        rt.failure(OUT, phase, error, code_paths)
        raise ValueError(rt.ERROR) from None


def authenticate_saved(require_audit=True):
    """Check the saved clinical outputs and upstream hashes without running inference."""
    rt.verify_output(OUT, {
        'protocol.json', 'aggregate.json', 'completed.json', 'progress.json',
    })
    binding, prior = saved_binding()
    # This checks the exact checkpoint hash and fold metadata without loading the model.
    _r7, fold, _checkpoint = model_api._r7_model_only(prior)
    rt.require(fold['checkpoint_sha256'] == binding['r7_fold4']['checkpoint_sha256'])
    protocol = rt.read_json(OUT / 'protocol.json')
    aggregate = rt.read_json(OUT / 'aggregate.json')
    completed = rt.read_json(OUT / 'completed.json')
    rt.require(rt.same_json(protocol, {
        'schema': SCHEMA + '-protocol',
        'status': 'frozen_before_inference',
        **binding,
        **FLAGS,
    }) and set(aggregate) == {
        'schema', 'protocol_sha256', 'analysis', 'exact_private_replay',
        'cache_decoded_for_inference', 'model_loaded_for_inference', *FLAGS,
    } and aggregate['schema'] == SCHEMA + '-aggregate'
       and aggregate['protocol_sha256'] == rt.sha(OUT / 'protocol.json')
       and effect.validate_aggregate(aggregate['analysis'])
       and aggregate['exact_private_replay'] is True
       and aggregate['cache_decoded_for_inference'] is True
       and aggregate['model_loaded_for_inference'] is True
       and all(aggregate[name] is value for name, value in FLAGS.items()))
    rt.require(rt.same_json(completed, {
        'schema': SCHEMA + '-completed',
        'status': 'clinical_completed',
        'protocol_sha256': rt.sha(OUT / 'protocol.json'),
        'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
        'd121_cache_sha256': binding['d121_cache_sha256'],
        'exact_private_replay': True,
        'cache_decoded_for_inference': True,
        'model_loaded_for_inference': True,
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
        'd123_source_receipts': binding['d123_source_receipts'],
        'd121_source_receipts': binding['d121_source_receipts'],
        'd121_clinical_receipts': binding['d121_clinical_receipts'],
        'd121_cache_sha256': binding['d121_cache_sha256'],
        'r7_fold4_checkpoint_sha256': binding['r7_fold4']['checkpoint_sha256'],
        'source_and_code_bindings_verified': True,
        'model_loaded': False,
        'cache_decoded': False,
        **FLAGS,
    }
    if require_audit:
        rt.verify_output(AUDIT, {'audit.json'})
        rt.require(rt.same_json(rt.read_json(AUDIT / 'audit.json'), record))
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
