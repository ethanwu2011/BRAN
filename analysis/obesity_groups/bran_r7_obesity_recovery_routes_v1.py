"""Private fixed-fold routes for an R7 obesity recovery study.

The three original obesity routes retain their exact inputs and outputs. A
fourth clinical-only route uses all 43 eligible clinical fields. The original
age pathway remains shared across every route. This module performs no source
or checkpoint I/O during assembly and accepts no outcome data.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

import bran_cgm_fixed_r7_d31 as d31
import bran_r7_obesity_routes_v1 as original


ERROR = "bran_r7_obesity_recovery_routes_invalid"
FOLD = d31.FOLD
STATE_DIM = d31.STATE_DIM
RAW_COUNT = d31.RAW_COUNT
ELIGIBLE_COUNT = d31.ELIGIBLE_COUNT
BLOOD = original.BLOOD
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
    drop = tuple(index for index in range(int(result.shape[1])) if index not in keep)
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


def _expected(clinical_mask, retinal_mask, eligible):
    cm = _array(clinical_mask)
    rm = _array(retinal_mask)
    require(cm.ndim == 2 and cm.shape[1] == RAW_COUNT
            and cm.dtype == np.dtype(bool) and rm.shape == (len(cm),)
            and rm.dtype == np.dtype(bool))
    blood = cm[:, np.asarray(BLOOD, dtype=np.int64)].any(axis=1)
    clinical = cm[:, np.asarray(eligible, dtype=np.int64)].any(axis=1)
    return blood, rm.copy(), blood | rm, clinical


def _route_arrays(routed, key, n):
    require(key in routed.states and key in routed.available)
    state = _array(routed.states[key])
    available = _array(routed.available[key])
    require(state.shape == (n, STATE_DIM) and available.shape == (n,)
            and available.dtype == np.dtype(bool))
    return np.array(state, dtype=np.float64, copy=True), np.array(available, copy=True)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateR7ObesityRecoveryRoutes:
    original_routes: original.PrivateR7ObesityRoutes
    clinical_state192: np.ndarray
    clinical_available: np.ndarray

    def __repr__(self):
        return "<PrivateR7ObesityRecoveryRoutes>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def assemble(paired, routed, original_folds, checkpoint_item):
    """Assemble in-memory outputs without source or checkpoint access."""
    try:
        n, eligible, _visible, _age = d31._validate_paired(paired, original_folds)
        require(len(BLOOD) == 33 and set(BLOOD) <= set(eligible))
        blood_av, retinal_av, combined_av, clinical_av = _expected(
            paired.cm, paired.rm, eligible)
        original_routed = SimpleNamespace(
            states={name: routed.states[name] for name in ROUTES},
            available={name: routed.available[name] for name in ROUTES})
        original_result = original._private_routes(
            paired, original_routed, original_folds, checkpoint_item)
        clinical_state, native_clinical_av = _route_arrays(routed, "clinical43", n)
        require(np.array_equal(native_clinical_av, clinical_av)
                and np.isfinite(clinical_state[clinical_av]).all())
        clinical_state[~clinical_av] = np.nan
        return PrivateR7ObesityRecoveryRoutes(
            original_routes=original_result,
            clinical_state192=_readonly(clinical_state),
            clinical_available=_readonly(clinical_av))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _same_routes(left, right):
    keys = (*ROUTES, "clinical43", "both")
    try:
        return all(np.array_equal(_array(left.states[key]), _array(right.states[key]),
                                  equal_nan=True)
                   and np.array_equal(_array(left.available[key]),
                                      _array(right.available[key]))
                   for key in keys)
    except Exception:
        return False


def _infer(bound, binding, original_binding, original_folds, callback, interfaces):
    """Twin-load fold four and add clinical-only43 to the unchanged routes."""
    try:
        require(type(binding) is dict and type(binding.get("checkpoint_manifest")) is dict)
        item = binding["checkpoint_manifest"]["folds"][FOLD]
        frame_hash, _checkpoint_hash = original._frame_binding(item)
        del frame_hash
        paired = bound.paired
        n, eligible, _visible, _age = d31._validate_paired(paired, original_folds)
        require(len(BLOOD) == 33 and set(BLOOD) <= set(eligible))
        native_routes = interfaces.state_routes
        captured = []

        def recovery_routes(model, clinical, clinical_mask, retinal,
                            retinal_mask, age, age_mean, age_scale):
            require(int(clinical.shape[1]) == RAW_COUNT)
            blood_c = _zero_columns(clinical, BLOOD)
            blood_cm = _zero_columns(clinical_mask, BLOOD)
            no_c = _zero_all(clinical)
            no_cm = _false_all(clinical_mask)
            no_r = _zero_all(retinal)
            no_rm = _false_all(retinal_mask)
            clinical43_c = _zero_columns(clinical, eligible)
            clinical43_cm = _zero_columns(clinical_mask, eligible)

            # Keep the three legacy calls in their original order and shape.
            blood_out = native_routes(model, blood_c, blood_cm, no_r, no_rm,
                                      age, age_mean, age_scale)
            retinal_out = native_routes(model, no_c, no_cm, retinal, retinal_mask,
                                        age, age_mean, age_scale)
            combined_out = native_routes(model, blood_c, blood_cm, retinal,
                                          retinal_mask, age, age_mean, age_scale)
            clinical43_out = native_routes(model, clinical43_c, clinical43_cm,
                                           no_r, no_rm, age, age_mean, age_scale)

            blood_av, retinal_av, combined_av, clinical_av = _expected(
                clinical_mask, retinal_mask, eligible)
            blood_state, blood_native = _route_arrays(blood_out, "clinical", n)
            retinal_state, retinal_native = _route_arrays(retinal_out, "retinal", n)
            combined_state, combined_native = _route_arrays(combined_out, "both", n)
            clinical_state, clinical_native = _route_arrays(
                clinical43_out, "clinical", n)
            require(np.array_equal(blood_native, blood_av)
                    and np.array_equal(retinal_native, retinal_av)
                    and np.array_equal(combined_native, combined_av)
                    and np.array_equal(clinical_native, clinical_av))
            routed = SimpleNamespace(
                states={"blood": blood_state, "retinal": retinal_state,
                        "combined": combined_state, "both": combined_state,
                        "clinical43": clinical_state},
                available={"blood": blood_av, "retinal": retinal_av,
                           "combined": combined_av, "both": combined_av,
                           "clinical43": clinical_av})
            captured.append(routed)
            return routed

        wrapped = SimpleNamespace(**vars(interfaces))
        wrapped.state_routes = recovery_routes
        wrapped.replay_equal = _same_routes
        original_frame = d31._infer(bound, binding, original_binding,
                                    original_folds, callback, wrapped)
        require(len(captured) == 2 and _same_routes(captured[0], captured[1]))
        all_routes = captured[0]
        legacy = original._private_routes(
            paired, all_routes, original_folds, item, frame=original_frame)
        clinical_state, clinical_av = _route_arrays(all_routes, "clinical43", n)
        clinical_state[~clinical_av] = np.nan
        require(np.array_equal(clinical_av, _expected(
            paired.cm, paired.rm, eligible)[3]))
        return PrivateR7ObesityRecoveryRoutes(
            original_routes=legacy,
            clinical_state192=_readonly(clinical_state),
            clinical_available=_readonly(clinical_av))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def infer(bound, binding, original_binding, original_folds, callback):
    """Use the existing verified R7 fold-four inference interfaces."""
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
