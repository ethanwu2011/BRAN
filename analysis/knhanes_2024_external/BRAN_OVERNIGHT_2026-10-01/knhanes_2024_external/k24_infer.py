"""Frozen R7 fold-0 clinical-only inference with typed age. No I/O, no fitting.

The caller verifies the checkpoint bytes and the transform hash. Only adults
aged 19 to 79 with at least one visible eligible field are encoded. Everyone
else stays in the survey design without a state.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch

from k24_common import (ADMITTED, CBC_SLOTS, ERASE_KEYS, HB_POSITION, HB_SLOT, NATIVE_HBP_INDEX,
                        PATTERNS, Private, adult, readonly, require)
from k24_masks import pattern_masks
import bran_knhanes_phase5_labs_v1 as typed_age
from bran_multisource_age_v2 import AgeBatch
from bran_multisource_batches_v2 import tensor, transform_hash
from bran_multisource_profiles_v3 import _unchanged, _validate_provider
from bran_v5_state_routes import state_routes


@dataclass(frozen=True, repr=False)
class PatternStates(Private):
    state: np.ndarray
    available: np.ndarray
    native_hb: np.ndarray
    native_hbp: np.ndarray


@dataclass(frozen=True, repr=False)
class CohortStates(Private):
    states: object   # key -> pattern -> PatternStates
    values: object   # key -> pattern -> masked values
    masks: object    # key -> pattern -> masks


def typed_age_batch(age):
    value, lower, upper, kind = typed_age._age_components(np.asarray(age, dtype=np.float64))
    return AgeBatch(tensor(value), tensor(lower), tensor(upper), tensor(kind, torch.long))


def infer_pattern(values, mask, age, model, transform, expected_transform_sha256, *, batch_size=256):
    require(transform_hash(transform) == expected_transform_sha256, 'transform_hash_mismatch')
    before, thash, grads = _validate_provider(model, transform, 0, CBC_SLOTS, transform)
    require(np.array_equal(transform.eligible, ADMITTED), 'transform_eligibility_mismatch')
    n = len(age)
    require(mask.shape == (n, 59) and values.shape == (n, 59), 'infer_shape')
    require(not mask[:, list(CBC_SLOTS)].any() and not mask[:, ~ADMITTED].any(), 'infer_hidden_slot_visible')
    chosen = adult(age) & mask.any(axis=1)
    state = np.zeros((n, 192), dtype=np.float32)
    available = np.zeros(n, dtype=bool)
    hb = np.full(n, np.nan)
    hbp = np.full(n, np.nan)
    rows = np.flatnonzero(chosen)
    if len(rows):
        clean, clean_mask = transform.clinical(np.where(mask[rows], values[rows], np.nan), mask[rows])
        ages = typed_age_batch(age[rows])
        route = state_routes(model, tensor(clean), tensor(clean_mask, torch.bool),
                             tensor(np.zeros((len(rows), 384), np.float32)),
                             tensor(np.zeros(len(rows), bool), torch.bool),
                             ages, transform.age_mean, transform.age_scale, batch_size)
        z = route.states['clinical']
        ok = route.available['clinical'].numpy().astype(bool)
        with torch.no_grad():
            cbc = model.cbc_joint_head(z)[:, HB_POSITION].numpy().astype(np.float64)
            scr = torch.sigmoid(model.screening_joint_head(z))[:, NATIVE_HBP_INDEX].numpy().astype(np.float64)
        native = cbc * transform.clinical_iqr[HB_SLOT] + transform.clinical_median[HB_SLOT]
        selected = rows[ok]
        require(bool(np.isfinite(native[ok]).all()) and bool(np.isfinite(scr[ok]).all()), 'infer_nonfinite')
        state[selected] = z.numpy()[ok]
        available[selected] = True
        hb[selected] = native[ok]
        hbp[selected] = scr[ok]
    require(_unchanged(before, thash, grads, model, transform), 'model_mutated')
    return PatternStates(readonly(state), readonly(available), readonly(hb), readonly(hbp))


def infer_cohort(values, observed, age, model, transform, expected_transform_sha256, progress=None):
    states, vals, masks = {}, {}, {}
    for key in ERASE_KEYS:
        v, m = pattern_masks(values, observed, key)
        vals[key], masks[key] = v, m
        states[key] = MappingProxyType({p: infer_pattern(v[p], m[p], age, model, transform,
                                                          expected_transform_sha256) for p in PATTERNS})
        if progress is not None:
            progress('inference_key_done')
    return CohortStates(MappingProxyType(states), MappingProxyType(vals), MappingProxyType(masks))


def same_states(a, b):
    for key in ERASE_KEYS:
        for p in PATTERNS:
            x, y = a.states[key][p], b.states[key][p]
            if not (np.array_equal(x.state, y.state) and np.array_equal(x.available, y.available)
                    and np.array_equal(x.native_hb, y.native_hb, equal_nan=True)
                    and np.array_equal(x.native_hbp, y.native_hbp, equal_nan=True)):
                return False
    return True
