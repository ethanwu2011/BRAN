"""Input patterns. Natural and no-lab masks follow the 2022 to 2023 screening study.

The three random removal levels reuse the M2 helper with its fixed seed, so the
masks are nested (every field kept at 75% removal is also kept at 50% and 25%).
Masked values never enter a returned value array.
"""
from __future__ import annotations

from types import MappingProxyType

import numpy as np

from k24_common import ADMITTED, CBC_SLOTS, CANONICAL_NAMES, CBC_FIELDS, M2_PATTERNS, NONLAB_SLOTS, PATTERNS, readonly, require
from bran_missingness_stress_v1 import MASK_SEED, remove_inputs


def erase_slots(fields):
    names = tuple(CBC_FIELDS) + tuple(fields)
    return tuple(CANONICAL_NAMES.index(n) for n in names)


def pattern_masks(values, observed, erase_fields):
    require(type(values) is np.ndarray and values.ndim == 2 and values.shape[1] == 59
            and values.dtype.kind == 'f', 'mask_values_invalid')
    require(type(observed) is np.ndarray and observed.dtype == np.dtype(bool)
            and observed.shape == values.shape, 'mask_observed_invalid')
    n = len(values)
    base = observed & ADMITTED[None, :]
    base[:, list(erase_slots(erase_fields))] = False
    require(bool(np.isfinite(values[base]).all()), 'mask_visible_value_not_finite')
    nonlab = np.zeros(59, dtype=bool)
    nonlab[list(NONLAB_SLOTS)] = True
    masks = {'natural': base, 'no_labs': base & nonlab[None, :]}
    clean = np.where(base, values, 0.0)
    retinal = np.zeros((n, 384))
    retinal_mask = np.zeros(n, dtype=bool)
    for pattern, m2_name in M2_PATTERNS.items():
        masks[pattern] = remove_inputs(clean, base, retinal, retinal_mask, CBC_SLOTS, m2_name,
                                       seed=MASK_SEED).clinical_mask
    for pattern, mask in masks.items():
        require(not np.any(mask & ~base), 'mask_added_observation')
    require(np.all(masks['drop75'] <= masks['drop50']) and np.all(masks['drop50'] <= masks['drop25']),
            'mask_not_nested')
    out_masks = MappingProxyType({p: readonly(masks[p]) for p in PATTERNS})
    out_values = MappingProxyType({p: readonly(np.where(masks[p], values, np.nan)) for p in PATTERNS})
    return out_values, out_masks
