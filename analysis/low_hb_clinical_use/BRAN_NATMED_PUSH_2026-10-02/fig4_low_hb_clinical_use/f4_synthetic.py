"""Synthetic backend for the self-test. Synthetic arrays only, no real person is represented.

It wraps the eye_blood_completion synthetic fixtures (AI-READI-shaped arrays and
randomly initialized R7-class models). Its reference aggregate comes from running
the unchanged eye_blood_completion execute lifecycle on a separate fixture
instance in a scratch folder, so reconciliation is tested against a real replay
and not against a copy of the Figure 4 code's own numbers.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import sys
from pathlib import Path

import ebc_kernel as ebc

EBC_DIR = Path('$BRAN_WORKSPACE/BRAN_OVERNIGHT_2026-10-01/eye_blood_completion')
_REFERENCE_CACHE = {}


def _ebc_run_module():
    """Load the eye_blood_completion run.py under a private name without disturbing sys.path."""
    if 'f4_ebc_run' in sys.modules:
        return sys.modules['f4_ebc_run']
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location('f4_ebc_run', EBC_DIR / 'run.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules['f4_ebc_run'] = module
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


class _NullEmit:
    def __call__(self, phase, fold=None):
        return None


def synthetic_reference(seed, scratch):
    """Run the unchanged eye_blood_completion lifecycle on synthetic data and return its aggregate."""
    key = int(seed)
    if key not in _REFERENCE_CACHE:
        from fixtures.synthetic import SyntheticBackend as EBCSynthetic
        ebc_run = _ebc_run_module()
        scratch = Path(scratch)
        scratch.mkdir(parents=True, exist_ok=True)
        out = scratch / f'ebc_reference_seed{key}'
        result = ebc_run.execute_pipeline(EBCSynthetic(seed=key), out, scratch / f'ebc_reference_seed{key}.lock',
                                          _NullEmit())
        ebc.require(result.get('status') == 'completed', 'synthetic_ebc_reference_failed')
        _REFERENCE_CACHE[key] = json.loads((out / 'aggregate.json').read_text())
    return copy.deepcopy(_REFERENCE_CACHE[key])


class SyntheticBackend:
    """Implements the RealBackend interface on synthetic arrays."""

    name = 'synthetic_selftest'

    def __init__(self, scratch, seed=11, sex_header=True, break_contract=None, watch=None, reference='replay'):
        from fixtures.synthetic import SyntheticBackend as EBCSynthetic
        self.inner = EBCSynthetic(seed=seed, sex_header=sex_header, break_contract=break_contract, watch=watch)
        self.seed = seed
        self.scratch = Path(scratch)
        self.reference = reference

    @property
    def protocol_seen_before_sources(self):
        return self.inner.protocol_seen_before_sources

    def authenticate(self):
        return {'synthetic_selftest': True, 'fixture_seed': self.seed, 'reference_mode': self.reference}

    def sources(self, binding):
        return self.inner.sources(binding)

    def provider(self, binding):
        return self.inner.provider(binding)

    def brset_sex(self, bound):
        return self.inner.brset_sex(bound)

    def ebc_reference(self):
        value = synthetic_reference(self.seed, self.scratch)
        if self.reference == 'tampered':
            cell = value['regression'][ebc.RETINA]['hemoglobin']['arms'][ebc.BRAN_III]['mae']
            cell['value'] = cell['value'] + 1e-3
        elif self.reference == 'wrong_schema':
            value['schema'] = 'not_the_eye_blood_completion_aggregate'
        return value
