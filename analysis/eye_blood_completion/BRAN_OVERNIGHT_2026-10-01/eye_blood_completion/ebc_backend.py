"""Execute-mode backend for eye_blood_completion. Every call reuses an existing project loader.

Used only while the runner holds the machine-wide heavy-job lock and silences
library output. This module does not print, log or save patient rows.

Reused, unchanged
  run_bran_r7_head_blocks_i1.authenticate / .sources   R7 source, fold and checkpoint closure
  run_bran_r7_completion_utility_u2.provider            hash-checked fold checkpoint loader
  run_bran_multisource_retinal_features_v2              BRSET V2 feature cache paths and hash checks
  run_bran_retinal_group_readiness_v1                   BRSET labels file path and SHA-256 record
  run_bran_r7_fixed_state_p1._read                      JSON reader that rejects malformed input
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

import ebc_kernel as kernel

ROOT = Path(__file__).resolve().parents[2]
U2_AGGREGATE = ROOT / 'BRAN_R7_COMPLETION_UTILITY_U2_ATTEMPT1' / 'aggregate.json'
U2_AGGREGATE_SHA256 = '3e4202ffaceb030a3974ec94701d71a5a8658d49247047f97d5606eeaa6329e9'
BRSET_FEATURE_ATTEMPT = 2
MAX_BRSET_ROWS = 50000


class RealBackend:
    name = 'real_r7_aireadi'

    @property
    def lock_path(self):
        from run_bran_multisource_retinal_features_v2 import LOCK
        return LOCK

    def authenticate(self):
        import run_bran_r7_head_blocks_i1 as i1
        from run_bran_multisource_retinal_features_v2 import sha
        r7 = i1.authenticate()
        kernel.require(type(r7) is dict and r7.get('patient_level_output_emitted') is False
                       and r7['checkpoint_manifest']['component_role'] == 'R'
                       and len(r7['checkpoint_manifest']['folds']) == 5, 'r7_binding_contract')
        kernel.require(U2_AGGREGATE.is_file() and not U2_AGGREGATE.is_symlink()
                       and sha(U2_AGGREGATE) == U2_AGGREGATE_SHA256, 'u2_aggregate_pin_mismatch')
        return {'R7_binding': r7, 'u2_aggregate_sha256': U2_AGGREGATE_SHA256,
                'brset_feature_attempt': BRSET_FEATURE_ATTEMPT}

    def sources(self, binding):
        import run_bran_r7_head_blocks_i1 as i1
        return i1.sources(binding['R7_binding'])

    def provider(self, binding):
        import run_bran_r7_completion_utility_u2 as u2
        return u2.provider({'R7_binding': binding['R7_binding']})

    def brset_sex(self, bound):
        """Return BRSET person features, groups and female codes aligned to the V2 cache rows.

        Raises kernel.SexUnavailable with a fixed reason code when any input
        cannot be bound. Only image_id and patient_sex are retained from the
        labels file, and only in memory.
        """
        import run_bran_multisource_retinal_features_v2 as cache
        import run_bran_retinal_group_readiness_v1 as readiness
        pools = [p for p in getattr(bound, 'pools', ()) if getattr(p, 'source', None) == 'brset']
        if len(pools) != 1:
            raise kernel.SexUnavailable('brset_feature_pool_absent')
        pool = pools[0]
        out, _ = cache.paths(BRSET_FEATURE_ATTEMPT)
        protocol, data, use = cache.authenticate_spec(out, cache.LocalBackend())
        arrays = data['arrays']
        if (len(use) != len(pool.features)
                or not np.array_equal(np.asarray(arrays['groups'])[use], np.asarray(pool.person_group))):
            raise kernel.SexUnavailable('brset_feature_pool_alignment_failed')
        readiness.source_receipt()
        with readiness.SOURCE.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader)
            if 'patient_sex' not in header or 'image_id' not in header:
                raise kernel.SexUnavailable('brset_patient_sex_column_absent')
            image_index, sex_index = header.index('image_id'), header.index('patient_sex')
            rows = []
            for row in reader:
                kernel.require(len(row) == len(header) and len(rows) < MAX_BRSET_ROWS, 'brset_labels_contract')
                rows.append([row[image_index], row[sex_index]])
        readiness.source_receipt()
        relative = [data['records'][int(i)]['relative_path'] for i in use]
        female = kernel.bind_brset_sex(['image_id', 'patient_sex'], rows, np.asarray(arrays['source_rows'])[use],
                                       relative)
        kernel.require(cache.authenticate_spec(out, cache.LocalBackend())[0] == protocol, 'brset_cache_changed')
        del rows
        return np.asarray(pool.features, dtype=np.float64), np.asarray(pool.person_group), female

    def u2_aggregate(self):
        from run_bran_multisource_retinal_features_v2 import sha
        from run_bran_r7_fixed_state_p1 import _read
        kernel.require(sha(U2_AGGREGATE) == U2_AGGREGATE_SHA256, 'u2_aggregate_pin_mismatch')
        return _read(U2_AGGREGATE)
