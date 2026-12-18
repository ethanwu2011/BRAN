"""Technical retry (attempt 2) of the F1 information-matched run.

Attempt 1 failed before any model fit and the failure could not be reproduced.
Attempt 1 is kept unchanged. The only change here is that a failure during
source loading records the project-code call sites, never the exception text.
Source alignment checks, numerical settings, support rules and models are
unchanged.
"""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import run_bran_r7_information_matched_f1 as base
from diagnose_bran_agefree_reference_failure_v1 import safe_trace

ROOT, sha, p1 = base.ROOT, base.sha, base.p1
PARAMETERS, FLAGS = base.PARAMETERS, base.FLAGS
require = base.require
_old_code_hashes = base.code_hashes
_old_build = base.build_live_adapter
_old_terminal = base.authenticate_terminal
CODE = ('run_bran_r7_information_matched_f1_attempt2.py',
        'test_run_bran_r7_information_matched_f1_attempt2.py',
        'run_bran_r7_information_matched_f1_attempt2.sh',
        'BRAN_R7_F1_ATTEMPT2_TECHNICAL_RETRY.md',
        'diagnose_bran_r7_f1_attempt1.py',
        'diagnose_bran_agefree_reference_failure_v1.py')
FAILURE_PIN = '53110b47667b58e7e68f2d9ea840b919c0285666e38de9e070c3ba4d64c45217'


def paths(attempt=2):
    require(type(attempt) is int and attempt == 2)
    return base.ROOT / 'BRAN_R7_INFORMATION_MATCHED_F1_ATTEMPT2'


def code_hashes():
    return {**_old_code_hashes(), **{name: sha(base.ROOT / name) for name in CODE}}


def prior_failure():
    out = base.ROOT / 'BRAN_R7_INFORMATION_MATCHED_F1_ATTEMPT1'
    require({p.name for p in out.iterdir()} == {'failure.json', 'progress.json'}
            and sha(out / 'failure.json') == FAILURE_PIN)
    receipt = p1._read(base.ROOT / 'BRAN_R7_F1_ATTEMPT1_SOURCE_DIAGNOSTIC.json')
    require(receipt['status'] == 'source_alignment_passed_on_reproduction'
            and receipt['original_failure_sha256'] == FAILURE_PIN
            and receipt['original_attempt_preserved'] is True
            and receipt['readouts_fitted'] is False
            and receipt['patient_level_output_emitted'] is False
            and receipt['code_binding_sha256'] == base.bench.canonical_sha256(_old_code_hashes())
            and receipt['diagnostic_code_sha256'] == sha(base.ROOT / 'diagnose_bran_r7_f1_attempt1.py'))


def build(callback):
    prior_failure()
    try:
        return _old_build(callback)
    except Exception as exc:
        record = {'status': 'technical_source_failure', 'patient_level_output_emitted': False,
                  'readouts_fitted': False, 'trace': safe_trace(exc, base.ROOT, tuple(code_hashes()))}
        target = base.ROOT / 'BRAN_R7_F1_ATTEMPT2_SOURCE_DIAGNOSTIC.json'
        require(not target.exists())
        base.write_json(target, record)
        raise


@contextmanager
def runtime():
    with patch.object(base, 'paths', paths), patch.object(base, 'code_hashes', code_hashes), \
         patch.object(base, 'build_live_adapter', build):
        yield


def authenticate_terminal(out):
    require(out == paths(2))
    with runtime():
        return _old_terminal(out)


def main():
    with runtime():
        return base.main()


if __name__ == '__main__':
    raise SystemExit(main())
