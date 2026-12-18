"""Source checks for the D122 asthma analysis, with a separate audit of the saved files."""

import argparse
import os
from pathlib import Path

import numpy as np

import acquire_bran_asthma_attack_d122 as acquisition
import bran_asthma_attack_source_d122 as adapter
import bran_liver_xport_reader_d121 as xport
import bran_asthma_attack_runtime_d122 as rt

ROOT = rt.ROOT
OUT = ROOT / 'BRAN_ASTHMA_ATTACK_SOURCE_D122_ATTEMPT1'
AUDIT = ROOT / 'BRAN_ASTHMA_ATTACK_SOURCE_D122_ATTEMPT1_AUDIT'
CACHE = OUT / 'private_cache.npz'
ADMISSION = ROOT / 'BRAN_CLINICAL_DISCOVERY_2026-10-06/D122_ASTHMA_SOURCE_EXECUTION_ADMISSION.json'
SCHEMA = 'bran-asthma-attack-source-d122-v1'
CODE = (
    'run_bran_asthma_attack_source_d122.py',
    'tests/test_run_bran_asthma_attack_source_d122.py',
    'tests/test_bran_asthma_attack_source_d122.py',
    'tests/test_acquire_bran_asthma_attack_d122.py',
    'tests/test_bran_asthma_attack_runtime_d122.py',
)
FLAGS = {'patient_content_emitted': False, 'model_loaded': False,
         'clinical_effect_fitted': False}


def authentication(*, metadata_only=False):
    code = rt.code_closure(CODE)
    admission_sha = rt.admission(ADMISSION, 'source', code)
    receipt = (acquisition.authenticate_metadata() if metadata_only
               else acquisition.authenticate_saved())
    rt.require(receipt['source_contract_sha256'] == rt.CONTRACT_SHA256)
    files = receipt['files']
    components = {name for cycle in adapter.COLUMNS.values() for name in cycle}
    wanted_xpt = {name + '.xpt' for name in components}
    wanted_html = {name + '.htm' for name in components}
    rt.require(wanted_xpt == {name for name in files if name.endswith('.xpt')}
               and wanted_html == {name for name in files if name.endswith('.htm')})
    return {
        'contract_sha256': rt.CONTRACT_SHA256,
        'admission_sha256': admission_sha,
        'code_sha256': code,
        'reader_binding': dict(xport.reader_binding()),
        'acquisition_receipt_sha256': rt.sha(acquisition.OUT / 'acquisition_receipt.json'),
        'acquisition_completed_sha256': rt.sha(acquisition.OUT / 'completed.json'),
        'files': files,
    }


def projection():
    tables = {}
    for cycle, components in adapter.COLUMNS.items():
        tables[cycle] = {}
        for name, columns in components.items():
            path = acquisition.OUT / (name + '.xpt')
            tables[cycle][name] = list(
                xport.iter_xport_projection(path, tuple(columns), max_rows=xport.MAX_ROWS))
    return adapter.project(tables)


def qualify():
    auth = authentication()
    rt.make_output(OUT)
    phase = 'authentication'
    try:
        rt.progress(OUT, phase)
        protocol = {
            'schema': SCHEMA + '-protocol',
            'status': 'frozen_before_source_projection',
            **auth,
            **FLAGS,
        }
        rt.write_json(OUT / 'protocol.json', protocol)
        phase = 'first_projection'
        rt.progress(OUT, phase)
        first = projection()
        rt.require(adapter.validate_private(first))
        rt.require(authentication() == auth)
        phase = 'second_projection'
        rt.progress(OUT, phase)
        second = projection()
        rt.require(adapter.validate_private(second))
        phase = 'private_replay'
        rt.progress(OUT, phase)
        rt.require(adapter.private_equal(first, second))
        phase = 'post_authentication'
        rt.progress(OUT, phase)
        rt.require(authentication() == auth)
        fd = os.open(CACHE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as stream:
            np.savez(stream, **adapter.cache_arrays(first))
            stream.flush()
            os.fsync(stream.fileno())
        aggregate = {
            'schema': SCHEMA + '-aggregate',
            'support': dict(first.support),
            'exact_private_replay': True,
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            **FLAGS,
        }
        rt.write_json(OUT / 'aggregate.json', aggregate)
        rt.progress(OUT, 'completed')
        rt.write_json(OUT / 'completed.json', {
            'schema': SCHEMA + '-completed',
            'status': 'source_qualified',
            'protocol_sha256': rt.sha(OUT / 'protocol.json'),
            'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
            'cache_sha256': rt.sha(CACHE),
            'exact_private_replay': True,
            **FLAGS,
        })
        return {'status': 'source_complete_pending_saved_audit', **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        rt.failure(OUT, phase, error)
        raise ValueError(rt.ERROR) from None


def authenticate_saved(require_audit=True):
    """Check the saved run records and hashes without scanning sources or decoding the cache."""
    rt.require(OUT.is_dir() and not OUT.is_symlink()
               and {path.name for path in OUT.iterdir()} == {
                   'protocol.json', 'aggregate.json', 'completed.json',
                   'progress.json', 'private_cache.npz',
               })
    protocol = rt.read_json(OUT / 'protocol.json')
    aggregate = rt.read_json(OUT / 'aggregate.json')
    completed = rt.read_json(OUT / 'completed.json')
    auth = authentication(metadata_only=True)
    rt.require(rt.same_json(protocol, {
        'schema': SCHEMA + '-protocol',
        'status': 'frozen_before_source_projection',
        **auth,
        **FLAGS,
    }))
    rt.require(set(aggregate) == {
        'schema', 'support', 'exact_private_replay', 'protocol_sha256', *FLAGS,
    } and aggregate['schema'] == SCHEMA + '-aggregate'
       and type(aggregate['support']) is dict
       and set(aggregate['support']) == {'primary'}
       and type(aggregate['support']['primary']) is bool
       and aggregate['exact_private_replay'] is True
       and aggregate['protocol_sha256'] == rt.sha(OUT / 'protocol.json')
       and all(aggregate[name] is value for name, value in FLAGS.items()))
    rt.regular(CACHE)
    rt.require(CACHE.stat().st_mode & 0o777 == 0o600)
    expected = {
        'schema': SCHEMA + '-completed',
        'status': 'source_qualified',
        'protocol_sha256': rt.sha(OUT / 'protocol.json'),
        'aggregate_sha256': rt.sha(OUT / 'aggregate.json'),
        'cache_sha256': rt.sha(CACHE),
        'exact_private_replay': True,
        **FLAGS,
    }
    rt.require(rt.same_json(completed, expected)
               and rt.same_json(rt.read_json(OUT / 'progress.json'), {
                   'phase': 'completed', 'patient_content_emitted': False,
               }))
    pins = {name: rt.sha(OUT / name)
            for name in ('protocol.json', 'aggregate.json', 'completed.json')}
    audit_receipts = dict(pins)
    record = {
        'schema': SCHEMA + '-audit',
        'status': 'saved_bytes_verified',
        'receipts': audit_receipts,
        'cache_sha256': expected['cache_sha256'],
        'source_and_code_bindings_verified': True,
        'cache_decoded': False,
        **FLAGS,
    }
    if require_audit:
        rt.require(AUDIT.is_dir() and not AUDIT.is_symlink()
                   and {path.name for path in AUDIT.iterdir()} == {'audit.json'}
                   and rt.same_json(rt.read_json(AUDIT / 'audit.json'), record))
        pins['audit.json'] = rt.sha(AUDIT / 'audit.json')
    return {
        'protocol': protocol,
        'aggregate': aggregate,
        'completed': completed,
        'pins': pins,
        'audit_record': record,
    }


def audit():
    saved = authenticate_saved(require_audit=False)
    rt.make_output(AUDIT)
    rt.write_json(AUDIT / 'audit.json', saved['audit_record'])
    return {'status': 'source_audited_pending_independent_verification', **FLAGS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--qualify', action='store_true')
    modes.add_argument('--audit-saved', action='store_true')
    args = parser.parse_args(argv)
    return rt.cli(qualify if args.qualify else audit)


if __name__ == '__main__':
    raise SystemExit(main())
