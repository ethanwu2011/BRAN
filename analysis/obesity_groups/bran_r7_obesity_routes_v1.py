"""In-memory blood, retinal and combined routes for a matched R7 K=3 study.

This adapter keeps the original 59-column input and 43-field normalization
path. It zeros both values and observation flags for every non-blood field
before the R7 state-route encoder. Age remains a shared input to all three
routes. It performs no source or checkpoint I/O in assemble or _infer.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from types import SimpleNamespace
from typing import Any

import numpy as np

import bran_cgm_fixed_r7_d31 as d31


ERROR = "bran_r7_obesity_routes_invalid"
FOLD = d31.FOLD
STATE_DIM = d31.STATE_DIM
RAW_COUNT = d31.RAW_COUNT
ELIGIBLE_COUNT = d31.ELIGIBLE_COUNT
BLOOD = tuple(i for i in range(38) if i not in (8, 9, 20, 35, 36))
ROUTES = ("blood", "retinal", "combined")


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _array(value):
    return d31._array(value)


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _clone(value):
    if hasattr(value, "clone") and callable(value.clone):
        return value.clone()
    return np.array(value, copy=True)


def _zero_columns(value, keep):
    result = _clone(value)
    width = int(result.shape[1])
    drop = tuple(index for index in range(width) if index not in keep)
    if drop:
        result[:, list(drop)] = 0
    return result


def _zero_all(value):
    result = _clone(value)
    result[...] = 0
    return result


def _false_all(value):
    result = _clone(value)
    result[...] = False
    return result


def _frame_binding(item):
    require(type(item) is dict and item.get("fold") == FOLD
            and type(item.get("checkpoint_sha256")) is str
            and len(item["checkpoint_sha256"]) == 64
            and all(char in "0123456789abcdef"
                    for char in item["checkpoint_sha256"])
            and type(item.get("binding")) is dict)
    payload = json.dumps(item, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), item["checkpoint_sha256"]


def _route_arrays(routed, key, n):
    require((type(routed.states) is dict or hasattr(routed.states, "keys"))
            and (type(routed.available) is dict or hasattr(routed.available, "keys")))
    require(key in routed.states and key in routed.available)
    state = _array(routed.states[key])
    available = _array(routed.available[key])
    require(state.shape == (n, STATE_DIM) and available.shape == (n,)
            and available.dtype == np.dtype(bool))
    return np.array(state, dtype=np.float64, copy=True), np.array(available, copy=True)


def _expected_availability(clinical_mask, retinal_mask):
    c = _array(clinical_mask)
    r = _array(retinal_mask)
    require(c.ndim == 2 and c.shape[1] == RAW_COUNT
            and c.dtype == np.dtype(bool) and r.ndim == 1
            and r.dtype == np.dtype(bool) and len(r) == len(c))
    blood_slots = np.asarray(BLOOD, dtype=np.int64)
    blood = c[:, blood_slots].any(axis=1)
    return blood, r.copy(), blood | r


def _private_routes(paired, routed, original_folds, checkpoint_item, frame=None):
    n, eligible, visible, _age = d31._validate_paired(paired, original_folds)
    require(len(BLOOD) == 33 and set(BLOOD) <= set(eligible))
    require(type(routed.states) is dict or hasattr(routed.states, "keys"))
    require(type(routed.available) is dict or hasattr(routed.available, "keys"))
    blood_expected, retinal_expected, combined_expected = _expected_availability(
        paired.cm, paired.rm)
    raw_by_route = {}
    for name, expected in zip(ROUTES, (blood_expected, retinal_expected, combined_expected)):
        values, available = _route_arrays(routed, name, n)
        require(np.array_equal(available, expected)
                and np.isfinite(values[expected]).all())
        values[~expected] = np.nan
        raw_by_route[name] = _readonly(values)
    if frame is None:
        standard = SimpleNamespace(
            states={"both": raw_by_route["combined"]},
            available={"both": combined_expected})
        frame = d31.assemble(paired, standard, original_folds)
    require(type(frame) is d31.PrivateCGMFrame
            and np.array_equal(frame.original_folds, np.asarray(original_folds))
            and np.array_equal(frame.both_available, combined_expected)
            and np.array_equal(frame.state192, raw_by_route["combined"], equal_nan=True))
    frame_hash, checkpoint_hash = _frame_binding(checkpoint_item)
    return PrivateR7ObesityRoutes(
        original_frame=frame,
        blood_state192=raw_by_route["blood"],
        blood_available=_readonly(blood_expected),
        retinal_state192=raw_by_route["retinal"],
        retinal_available=_readonly(retinal_expected),
        combined_state192=raw_by_route["combined"],
        combined_available=_readonly(combined_expected),
        fold=FOLD,
        frame_binding_sha256=frame_hash,
        checkpoint_sha256=checkpoint_hash)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateR7ObesityRoutes:
    original_frame: d31.PrivateCGMFrame
    blood_state192: np.ndarray
    blood_available: np.ndarray
    retinal_state192: np.ndarray
    retinal_available: np.ndarray
    combined_state192: np.ndarray
    combined_available: np.ndarray
    fold: int
    frame_binding_sha256: str
    checkpoint_sha256: str

    def __repr__(self):
        return "<PrivateR7ObesityRoutes>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def assemble(paired, routed, original_folds, checkpoint_item):
    """Assemble test fixtures or in-memory route results without inference."""
    try:
        return _private_routes(paired, routed, original_folds, checkpoint_item)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _same_routes(left, right):
    try:
        return all(
            np.array_equal(_array(left.states[name]), _array(right.states[name]),
                           equal_nan=True)
            and np.array_equal(_array(left.available[name]),
                               _array(right.available[name]))
            for name in ROUTES)
    except Exception:
        return False


def _infer(bound, binding, original_binding, original_folds, callback, interfaces):
    """Injectable twin-load inference over three modality-isolated inputs."""
    try:
        require(type(binding) is dict and type(binding.get("checkpoint_manifest")) is dict)
        item = binding["checkpoint_manifest"]["folds"][FOLD]
        frame_hash, checkpoint_hash = _frame_binding(item)
        captured = []
        original_routes = interfaces.state_routes

        def obesity_routes(model, clinical, clinical_mask, retinal, retinal_mask,
                           age, age_mean, age_scale):
            width = int(clinical.shape[1])
            require(width == RAW_COUNT and tuple(BLOOD) == tuple(
                i for i in range(38) if i not in (8, 9, 20, 35, 36)))
            blood_c = _zero_columns(clinical, BLOOD)
            blood_cm = _zero_columns(clinical_mask, BLOOD)
            no_clinical = _zero_all(clinical)
            no_clinical_mask = _false_all(clinical_mask)
            no_retinal = _zero_all(retinal)
            no_retinal_mask = _false_all(retinal_mask)

            # Each arm uses the unchanged R7 encoder and age pathway.
            blood_out = original_routes(model, blood_c, blood_cm, no_retinal,
                                        no_retinal_mask, age, age_mean, age_scale)
            retinal_out = original_routes(model, no_clinical, no_clinical_mask,
                                          retinal, retinal_mask, age, age_mean, age_scale)
            combined_out = original_routes(model, blood_c, blood_cm, retinal,
                                           retinal_mask, age, age_mean, age_scale)
            n = int(clinical.shape[0])
            blood_av, retinal_av, combined_av = _expected_availability(
                clinical_mask, retinal_mask)
            blood_state, blood_native_available = _route_arrays(
                blood_out, "clinical", n)
            retinal_state, retinal_native_available = _route_arrays(
                retinal_out, "retinal", n)
            combined_state, combined_native_available = _route_arrays(
                combined_out, "both", n)
            require(np.array_equal(blood_native_available, blood_av)
                    and np.array_equal(retinal_native_available, retinal_av)
                    and np.array_equal(combined_native_available, combined_av))
            routed = SimpleNamespace(
                states={"blood": blood_state, "retinal": retinal_state,
                        "combined": combined_state,
                        "both": combined_state},
                available={"blood": blood_av, "retinal": retinal_av,
                           "combined": combined_av, "both": combined_av})
            captured.append(routed)
            return routed

        wrapped = type("ObesityRouteInterfaces", (), {})()
        for name in vars(interfaces):
            setattr(wrapped, name, getattr(interfaces, name))
        wrapped.state_routes = obesity_routes
        wrapped.replay_equal = _same_routes
        original_frame = d31._infer(bound, binding, original_binding,
                                    original_folds, callback, wrapped)
        require(len(captured) == 2 and _same_routes(captured[0], captured[1]))
        return _private_routes(bound.paired, captured[0], original_folds, item,
                               frame=original_frame)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def infer(bound, binding, original_binding, original_folds, callback):
    """Use the unchanged verified R7 fold-four inference path twice."""
    from types import SimpleNamespace
    import torch
    import bran_r7_fixed_state_p1 as p1
    import run_bran_robust_clinical_r7 as r7
    from bran_clinical_semantics_v1 import CBC_FIELDS
    from bran_multisource_batches_v2 import tensor
    from bran_multisource_outcomes_v2 import original_age
    from bran_v5_state_routes import state_routes

    torch.set_num_threads(2)
    _, private = r7.paths("fit", 1)

    def load(item):
        return r7.load_checkpoint(private / "fold4_R.pt", item["checkpoint_sha256"],
                                  item["binding"])

    interfaces = SimpleNamespace(
        cbc_fields=CBC_FIELDS, original_age=original_age, load=load,
        validate=p1._validate_r7, unchanged=p1._role_unchanged,
        state_routes=state_routes, replay_equal=_same_routes,
        tensor=tensor, bool_dtype=torch.bool)
    return _infer(bound, binding, original_binding, original_folds, callback,
                  interfaces)
