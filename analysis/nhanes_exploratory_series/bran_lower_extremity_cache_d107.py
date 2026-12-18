"""Rebuild the D107 private source cache from its saved arrays.

The caller checks cache bytes, manifest entries and projection digests
against the saved source records before calling this module. No file I/O occurs
here. The stored roster digest is recomputed from every positive-MEC row.
"""

from __future__ import annotations

import math
import re
from typing import Mapping

import numpy as np

import bran_lower_extremity_semantics_d107 as semantics
import bran_lower_extremity_source_d107 as source
import run_bran_lower_extremity_source_d107 as source_run


ERROR = "invalid D107 private cache"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def _fail() -> None:
    raise ValueError(ERROR) from None


def _copied(value: np.ndarray) -> np.ndarray:
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _number(value: np.float64, *, integer: bool) -> float | int | None:
    number = float(value)
    if math.isnan(number):
        return None
    if not math.isfinite(number):
        _fail()
    if integer:
        if not number.is_integer():
            _fail()
        return int(number)
    return number


def _record(arrays: Mapping[str, np.ndarray], i: int) -> semantics.PrivateLowerExtremityRecord:
    try:
        domain = (arrays["left_foot_status"][i] == "valid"
                  and arrays["right_foot_status"][i] == "valid"
                  and arrays["left_amputation_status"][i] == "none"
                  and arrays["right_amputation_status"][i] == "none"
                  and arrays["left_abi_status"][i] == "normal_band"
                  and arrays["right_abi_status"][i] == "normal_band")
        return semantics.PrivateLowerExtremityRecord(
            str(arrays["left_foot_status"][i]),
            _number(arrays["left_foot_count"][i], integer=True),
            str(arrays["right_foot_status"][i]),
            _number(arrays["right_foot_count"][i], integer=True),
            str(arrays["left_amputation_status"][i]),
            _number(arrays["left_amputation_code"][i], integer=True),
            str(arrays["right_amputation_status"][i]),
            _number(arrays["right_amputation_code"][i], integer=True),
            str(arrays["left_abi_status"][i]),
            _number(arrays["left_abi"][i], integer=False),
            str(arrays["right_abi_status"][i]),
            _number(arrays["right_abi"][i], integer=False),
            bool(domain),
            _number(arrays["insensate_total"][i], integer=True),
        )
    except Exception:
        _fail()


def from_arrays(mapping: Mapping[str, np.ndarray],
                combined_support: bool) -> source.PrivateD107Source:
    """Rebuild the original private frame from the exact D107 cache registry."""
    try:
        if (not isinstance(mapping, Mapping)
                or set(mapping) != source_run.PRIVATE_CACHE_NAMES
                or type(combined_support) is not bool):
            _fail()
        arrays = {}
        for name in source_run.PRIVATE_CACHE_NAMES:
            value = mapping[name]
            if type(value) is not np.ndarray or value.dtype.hasobject:
                _fail()
            if name in source_run.PRIVATE_FLOAT_NAMES:
                expected = np.dtype(np.float64)
            elif name in source_run.PRIVATE_INT64_NAMES:
                expected = np.dtype(np.int64)
            elif name in source_run.PRIVATE_INT8_NAMES:
                expected = np.dtype(np.int8)
            elif name in source_run.PRIVATE_BOOL_NAMES:
                expected = np.dtype(bool)
            elif name in source_run.PRIVATE_STATUS_NAMES:
                expected = np.dtype("U16")
            else:
                expected = np.dtype("U64")
            if value.dtype != expected:
                _fail()
            arrays[name] = _copied(value)
        n = len(arrays["seqn"])
        r = len(arrays["roster_seqn"])
        if n == 0 or r == 0:
            _fail()
        for name, value in arrays.items():
            shape = ((len(source_run.ALL_KEYS),) if name == "source_projection_sha256"
                     else (1,) if name == "roster_binding_sha256"
                     else (n, 21) if name in ("values21", "observed21")
                     else (r,) if name in source_run.PRIVATE_ROSTER_NAMES
                     else (n,))
            if value.shape != shape:
                _fail()
        projection = arrays["source_projection_sha256"]
        binding = str(arrays["roster_binding_sha256"][0])
        if (not all(HEX64.fullmatch(str(item)) for item in projection)
                or not HEX64.fullmatch(binding)):
            _fail()
        if binding != source._roster_digest(
                arrays["roster_seqn"], arrays["roster_cycle"],
                arrays["roster_weight"], arrays["roster_stratum"],
                arrays["roster_psu"]):
            _fail()
        if arrays["creatinine_mg_dl"].tobytes() != arrays["values21"][:, source.CREATININE_SLOT].tobytes():
            _fail()
        records = tuple(_record(arrays, i) for i in range(n))
        years, topcoded = source.dr99.N._age_years(
            arrays["age_value"], arrays["age_lower"], arrays["age_kind"])
        frame = source.CohortFrame(
            source.protocol.COHORT,
            tuple(item[0] for item in source.protocol.CYCLES_9904.values()),
            arrays["values21"], arrays["observed21"],
            arrays["age_value"], arrays["age_lower"], arrays["age_upper"],
            arrays["age_kind"], arrays["age_eligible"], years, topcoded,
            arrays["female"], arrays["race"], arrays["education"],
            arrays["pir"], arrays["smoking"], arrays["cycle"],
            arrays["weight"], arrays["design_index"],
            arrays["roster_stratum"], arrays["roster_psu"],
            arrays["seqn"], np.full(n, np.nan), np.full(n, -1, np.int8), False)
        result = source.PrivateD107Source(
            source.SCHEMA, frame, arrays["pregnant"], records,
            arrays["hba1c_percent"], arrays["bmi_kg_m2"], arrays["eligible"],
            arrays["roster_seqn"], arrays["roster_weight"], arrays["roster_cycle"],
            binding, combined_support)
        source.validate_source(result)
        rebuilt = source.to_private_arrays(result)
        if any(rebuilt[name].dtype != arrays[name].dtype
               or rebuilt[name].shape != arrays[name].shape
               or rebuilt[name].tobytes() != arrays[name].tobytes()
               for name in source_run.PRIVATE_ARRAY_NAMES):
            _fail()
        return result
    except Exception:
        _fail()


__all__ = ("from_arrays",)
