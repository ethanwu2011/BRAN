"""Execute-mode backend for Figure 4. Every patient-data call goes through the sealed eye_blood_completion backend.

Used only while the runner holds the machine-wide heavy-job lock and silences
library output. This module does not print, log or save patient rows.

Reused, unchanged
  ebc_backend.RealBackend   R7 hash checks, bound sources, fold checkpoints and BRSET sex binding
  run_bran_r7_fixed_state_p1._read   JSON reader for the sealed aggregate
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import ebc_kernel as ebc
import f4_kernel as f4

ROOT = Path('$BRAN_WORKSPACE')
EBC_DIR = ROOT / 'BRAN_OVERNIGHT_2026-10-01' / 'eye_blood_completion'
EBC_ATTEMPT = EBC_DIR / 'EXECUTE_ATTEMPT1'
EBC_AGGREGATE_SHA256 = '6bc95598f52d7832d9b48bc006d973ab1f22b3266da055b4e86613ec37f85c8a'
EBC_PROTOCOL_SHA256 = 'f5369f509c90e28c4adb609e08dc5132058351d6f14298a2680f8b428337b58c'
EBC_IMPORTED_OWN = ('ebc_kernel.py', 'ebc_backend.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _pinned(path, digest, code):
    f4.require(path.is_file() and not path.is_symlink() and sha(path) == digest, code)


class RealBackend:
    name = 'real_r7_aireadi'

    def __init__(self):
        import ebc_backend
        self.ebc = ebc_backend.RealBackend()

    @property
    def lock_path(self):
        return self.ebc.lock_path

    def authenticate(self):
        from run_bran_r7_fixed_state_p1 import _read
        _pinned(EBC_ATTEMPT / 'aggregate.json', EBC_AGGREGATE_SHA256, 'ebc_aggregate_pin_mismatch')
        _pinned(EBC_ATTEMPT / 'protocol.json', EBC_PROTOCOL_SHA256, 'ebc_protocol_pin_mismatch')
        sealed_protocol = _read(EBC_ATTEMPT / 'protocol.json')
        own = sealed_protocol['code_sha256']['own']
        reused = sealed_protocol['code_sha256']['reused']
        f4.require(all(own.get(name) == sha(EBC_DIR / name) for name in EBC_IMPORTED_OWN),
                   'ebc_imported_code_differs_from_sealed_run')
        drift = sorted(name for name, digest in reused.items() if sha(ROOT / name) != digest)
        binding = self.ebc.authenticate()
        return {'ebc_binding': binding,
                'ebc_sealed_run': {'aggregate_sha256': EBC_AGGREGATE_SHA256, 'protocol_sha256': EBC_PROTOCOL_SHA256,
                                   'imported_code_matches_sealed_run': True,
                                   'reused_project_modules_changed_since_sealed_run': drift}}

    def sources(self, binding):
        return self.ebc.sources(binding['ebc_binding'])

    def provider(self, binding):
        return self.ebc.provider(binding['ebc_binding'])

    def brset_sex(self, bound):
        return self.ebc.brset_sex(bound)

    def ebc_reference(self):
        from run_bran_r7_fixed_state_p1 import _read
        path = EBC_ATTEMPT / 'aggregate.json'
        _pinned(path, EBC_AGGREGATE_SHA256, 'ebc_aggregate_pin_mismatch')
        try:
            value = _read(path)
        except ValueError:
            raise ebc.ContractFailure('ebc_aggregate_unreadable') from None
        return value
