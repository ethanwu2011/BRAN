"""Qualify the D123 common liver-marker domain from the hash-checked D121 cache. Run with --qualify or --audit-saved."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import stat

import numpy as np

import bran_liver_marker_runtime_d123 as rt
import bran_liver_marker_source_d123 as marker_source
import bran_liver_stiffness_source_d121 as d121_source
import run_bran_liver_stiffness_source_d121 as d121_source_run
import run_bran_liver_stiffness_d121 as d121_clinical_run

ROOT = rt.ROOT
OUT = ROOT / 'BRAN_LIVER_MARKER_SOURCE_D123_ATTEMPT1'
AUDIT = ROOT / 'BRAN_LIVER_MARKER_SOURCE_D123_ATTEMPT1_AUDIT'
CACHE = d121_source_run.CACHE
ADMISSION = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-10-06/D123_SOURCE_EXECUTION_ADMISSION.json'
SCHEMA = 'bran-liver-marker-source-d123-v1'
FLAGS = {
    'patient_content_emitted': False,
    'model_loaded': False,
    'clinical_effect_fitted': False,
}
D121_SOURCE_RECEIPTS = {
    'protocol.json': '149f736465ea58507c68850a941f7e7b1c3e7025578ea1499fd64908a8969f7f',
    'aggregate.json': '893821e449b54df0ea4c89d3421805b2ad86cfbc087d189b9c641e16ae3c1926',
    'audit.json': '0f5cf4aea024666baf86b8f62720cd35387edb9416ba38dbf50694e0eac16cad',
}
D121_CLINICAL_RECEIPTS = {
    'protocol.json': '3bb5a6262a1cc9ef475be9b85f8a4559f95e49e2beb6de4734d09c71801f1b92',
    'aggregate.json': '261f036f8f714f78e4cc31805b279885eb84c752455f60a4a73c5495d6384ba2',
    'audit.json': 'a8aa623b9c2ab44e3e19a3fb010af2598edb25f0bdd6d4c1ad2b09f68e0b0cf0',
}
CODE = (
    'run_bran_liver_marker_source_d123.py',
    'tests/test_run_bran_liver_marker_source_d123.py',
    'tests/test_bran_liver_marker_source_d123.py',
    'bran_liver_marker_runtime_d123.py',
    'tests/test_bran_liver_marker_runtime_d123.py',
    'bran_liver_marker_source_d123.py',
    'tests/test_run_bran_liver_stiffness_source_d121.py',
    'tests/test_run_bran_liver_stiffness_d121.py',
    'tests/test_bran_liver_stiffness_source_d121.py',
    'tests/test_bran_liver_stiffness_runtime_d121.py',
    'run_bran_liver_stiffness_source_d121.py',
    'run_bran_liver_stiffness_d121.py',
    'bran_liver_stiffness_source_d121.py',
    'bran_liver_stiffness_runtime_d121.py',
    'bran_liver_stiffness_state_d121.py',
    'bran_liver_stiffness_effect_d121.py',
)


def _pins_match(actual, expected):
    return (type(actual) is dict
            and all(actual.get(name) == digest for name, digest in expected.items()))


def saved_binding():
    code = rt.code_closure(CODE)
    admission_sha = rt.admission(ADMISSION, 'source', code)
    source_receipt = d121_source_run.authenticate_saved(require_audit=True)
    clinical_receipt = d121_clinical_run.authenticate_saved(require_audit=True)
    rt.require(_pins_match(source_receipt['pins'], D121_SOURCE_RECEIPTS)
               and _pins_match(clinical_receipt['pins'], D121_CLINICAL_RECEIPTS))
    cache_sha256 = source_receipt['completed']['cache_sha256']
    rt.require(type(cache_sha256) is str and len(cache_sha256) == 64
               and all(c in '0123456789abcdef' for c in cache_sha256))
    return {
        'contract_sha256': rt.CONTRACT_SHA256,
        'admission_sha256': admission_sha,
        'code_sha256': code,
        'd121_source_receipts': dict(source_receipt['pins']),
        'd121_clinical_receipts': dict(clinical_receipt['pins']),
        'd121_cache_sha256': cache_sha256,
    }


def _same_file_stat(left, right):
    return (left.st_dev, left.st_ino, left.st_size, left.st_mtime_ns,
            stat.S_IMODE(left.st_mode), left.st_nlink) == (
                right.st_dev, right.st_ino, right.st_size, right.st_mtime_ns,
                stat.S_IMODE(right.st_mode), right.st_nlink)


def load_authenticated_cache(expected_sha256):
    """Hash the opened D121 cache before decoding those same opened bytes."""
    rt.regular(CACHE)
    with Path(CACHE).open('rb') as stream:
        before = os.fstat(stream.fileno())
        rt.require(stat.S_ISREG(before.st_mode) and stat.S_IMODE(before.st_mode) == 0o600
                   and before.st_nlink == 1)
        digest = rt.sha_stream(stream)
        rt.require(digest == expected_sha256)
        stream.seek(0)
        path_before = Path(CACHE).stat(follow_symlinks=False)
        rt.require(_same_file_stat(before, path_before))
        with np.load(stream, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        after = os.fstat(stream.fileno())
        path_after = Path(CACHE).stat(follow_symlinks=False)
        rt.require(_same_file_stat(before, after) and _same_file_stat(before, path_after))
    private = d121_source.restore_cache_arrays(arrays)
    rt.require(d121_source.validate_private(private))
    return private


def private_pass(expected_sha256):
    private = load_authenticated_cache(expected_sha256)
    qualification = marker_source.qualify(private)
    rt.require(marker_source.validate_private(qualification))
    return qualification


def exact_private_equal(left, right):
    return bool(marker_source.private_equal(left, right))


def _combined_support(qualification):
    rt.require(marker_source.validate_private(qualification))
    support = qualification.support
    rt.require(type(support) is dict or type(support).__name__ == 'mappingproxy')
    rt.require(set(support) == {'primary'} and type(support['primary']) is bool)
    return support['primary'] is True


def run():
    binding = saved_binding()
    rt.make_output(OUT)
    phase = 'authentication'
    code_paths = set(binding['code_sha256'])
    try:
        rt.progress(OUT, phase)
        protocol = {
            'schema': SCHEMA + '-protocol',
            'status': 'frozen_before_cache_projection',
            **binding,
            **FLAGS,
        }
        rt.write_json(OUT / 'protocol.json', protocol)
        phase = 'first_projection'
        rt.progress(OUT, phase)
        first = private_pass(binding['d121_cache_sha256'])
        rt.require(saved_binding() == binding)
        phase = 'second_projection'
        rt.progress(OUT, phase)
        second = private_pass(binding['d121_cache_sha256'])
        phase = 'private_replay'
        rt.progress(OUT, phase)
        rt.require(exact_private_equal(first, second))
        phase = 'post_authentication'
        rt.progress(OUT, phase)
        rt.require(saved_binding() == binding)
        combined_support = _combined_support(first)
        aggregate = {
            'schema': SCHEMA + '-aggregate',
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            'combined_support': combined_support,
            'exact_private_replay': True,
            **FLAGS,
        }
        rt.write_json(OUT / 'aggregate.json', aggregate)
        rt.progress(OUT, 'completed')
        rt.write_json(OUT / 'completed.json', {
            'schema': SCHEMA + '-completed',
            'status': 'source_qualified',
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
            'd121_cache_sha256': binding['d121_cache_sha256'],
            'source_cache_decoded_for_qualification': True,
            'exact_private_replay': True,
            **FLAGS,
        })
        return {'status': 'source_complete_pending_saved_audit', **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        rt.failure(OUT, phase, error, code_paths)
        raise ValueError(rt.ERROR) from None


def authenticate_saved(require_audit=True):
    """Verify the saved D123 and upstream outputs without decoding the cache or loading models."""
    rt.verify_output(OUT, {
        'protocol.json', 'aggregate.json', 'completed.json', 'progress.json',
    })
    binding = saved_binding()
    protocol = rt.read_json(OUT / 'protocol.json')
    aggregate = rt.read_json(OUT / 'aggregate.json')
    completed = rt.read_json(OUT / 'completed.json')
    rt.require(rt.same_json(protocol, {
        'schema': SCHEMA + '-protocol',
        'status': 'frozen_before_cache_projection',
        **binding,
        **FLAGS,
    }))
    rt.require(set(aggregate) == {
        'schema', 'protocol_sha256', 'combined_support', 'exact_private_replay', *FLAGS,
    } and aggregate['schema'] == SCHEMA + '-aggregate'
       and type(aggregate['combined_support']) is bool
       and aggregate['protocol_sha256'] == rt.sha(OUT / 'protocol.json')
       and aggregate['exact_private_replay'] is True
       and all(aggregate[name] is value for name, value in FLAGS.items()))
    rt.require(rt.same_json(completed, {
        'schema': SCHEMA + '-completed',
        'status': 'source_qualified',
        'protocol_sha256': rt.sha(OUT / 'protocol.json'),
        'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
        'd121_cache_sha256': binding['d121_cache_sha256'],
        'source_cache_decoded_for_qualification': True,
        'exact_private_replay': True,
        **FLAGS,
    }) and rt.same_json(rt.read_json(OUT / 'progress.json'), {
        'phase': 'completed', 'patient_content_emitted': False,
    }))
    rt.regular(CACHE)
    rt.require(CACHE.stat().st_mode & 0o777 == 0o600
               and rt.sha(CACHE) == binding['d121_cache_sha256'])
    pins = {name: rt.sha(OUT / name)
            for name in ('protocol.json', 'aggregate.json', 'completed.json')}
    record = {
        'schema': SCHEMA + '-audit',
        'status': 'saved_bytes_verified',
        'receipts': dict(pins),
        'd121_source_receipts': binding['d121_source_receipts'],
        'd121_clinical_receipts': binding['d121_clinical_receipts'],
        'd121_cache_sha256': binding['d121_cache_sha256'],
        'combined_support': aggregate['combined_support'],
        'source_and_code_bindings_verified': True,
        'cache_decoded': False,
        **FLAGS,
    }
    if require_audit:
        rt.verify_output(AUDIT, {'audit.json'})
        rt.require(rt.same_json(rt.read_json(AUDIT / 'audit.json'), record))
        pins['audit.json'] = rt.sha(AUDIT / 'audit.json')
    return {'protocol': protocol, 'aggregate': aggregate, 'completed': completed,
            'pins': pins, 'audit': record}


def audit():
    saved = authenticate_saved(require_audit=False)
    rt.make_output(AUDIT)
    rt.write_json(AUDIT / 'audit.json', saved['audit'])
    return {'status': 'source_saved_audit_passed', **FLAGS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--qualify', action='store_true')
    modes.add_argument('--audit-saved', action='store_true')
    args = parser.parse_args(argv)
    return rt.cli(run if args.qualify else audit)


if __name__ == '__main__':
    raise SystemExit(main())
