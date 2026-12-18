"""Source field mappings for Figure 6D. Every function raises on unexpected input.

This file has no source, checkpoint or filesystem access. The caller checks
the source records and their values before use.
"""
from __future__ import annotations

import numpy as np


ERROR = "figure6_source_mapping_invalid"
REPORTED = 0
UNKNOWN = 3


def _require(condition):
    if not condition:
        raise ValueError(ERROR) from None


def _sha256(value):
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def reported_age(age_value, age_kind):
    """Map paired age fields to years and the exact age-reported indicator.

    The paired binding codes finite nonnegative source ages as kind 0 and all
    other ages as kind 3, replacing those values with NaN. Kind 0 is the only
    value allowed in the landscape's reported-age common domain.
    """
    _require(type(age_value) is np.ndarray and age_value.ndim == 1
             and age_value.dtype == np.float64)
    _require(type(age_kind) is np.ndarray and age_kind.shape == age_value.shape
             and age_kind.dtype == np.int64
             and np.isin(age_kind, (REPORTED, UNKNOWN)).all())
    reported = age_kind == REPORTED
    _require(np.isfinite(age_value[reported]).all() and (age_value[reported] >= 0).all()
             and np.isnan(age_value[~reported]).all())
    return np.array(age_value, copy=True), np.array(reported, dtype=np.bool_, copy=True)


def clinical_observation_fraction(clinical_mask, eligible_indices, mapping_receipt):
    """Compute the fraction of eligible clinical slots observed before route masking.

    ``mapping_receipt`` must state that its denominator is the paired
    carrier's list of eligible input slots. The current paired binder checks
    43 eligible continuous slots among 59 container columns.
    """
    _require(type(clinical_mask) is np.ndarray and clinical_mask.ndim == 2
             and clinical_mask.shape[1] == 59 and clinical_mask.dtype == np.bool_)
    _require(type(eligible_indices) is tuple and len(eligible_indices) == 43
             and len(set(eligible_indices)) == 43
             and all(type(index) is int and 0 <= index < 48 for index in eligible_indices))
    _require(type(mapping_receipt) is dict
             and mapping_receipt.get("definition") == "observed_original_admitted_slots_before_route_masking"
             and mapping_receipt.get("slot_indices") == list(eligible_indices)
             and mapping_receipt.get("denominator") == len(eligible_indices)
             and _sha256(mapping_receipt.get("receipt_sha256")))
    return clinical_mask[:, eligible_indices].mean(axis=1, dtype=np.float64)


def site_codes(source_site_ids, site_receipt):
    """Map source sites only through the codebook given in ``site_receipt``."""
    _require(type(source_site_ids) is np.ndarray and source_site_ids.ndim == 1
             and source_site_ids.dtype.kind in "US")
    _require(type(site_receipt) is dict and _sha256(site_receipt.get("receipt_sha256")))
    codebook = site_receipt.get("source_to_integer")
    levels = site_receipt.get("site_levels")
    unknown_rule = site_receipt.get("unknown_site_rule")
    _require(type(codebook) is dict and codebook
             and all(type(key) is str and key and type(value) is int for key, value in codebook.items())
             and type(levels) is list and levels
             and all(type(value) is int for value in levels)
             and len(set(levels)) == len(levels)
             and set(codebook.values()) <= set(levels))
    codes = np.empty(len(source_site_ids), dtype=np.int64)
    unknown = None
    if unknown_rule == "explicit_category":
        unknown = site_receipt.get("unknown_site_code")
        _require(type(unknown) is int and unknown in levels)
    else:
        _require(unknown_rule == "reject")
    for row, source_code in enumerate(source_site_ids):
        key = str(source_code)
        if key in codebook:
            codes[row] = codebook[key]
        elif unknown is not None:
            codes[row] = unknown
        else:
            raise ValueError(ERROR) from None
    return codes, tuple(levels)


def development_mask(split_labels):
    """Map the existing train/validation source split to the declared frame."""
    _require(type(split_labels) is np.ndarray and split_labels.ndim == 1
             and split_labels.dtype.kind in "US"
             and np.isin(split_labels, ("train", "val")).all())
    return np.ones(len(split_labels), dtype=np.bool_)
