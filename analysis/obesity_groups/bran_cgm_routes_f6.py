"""Fixed-frame R7 route states for the F6 glycemic analysis.

This adapter wraps the D31 fixed fold 4 inference boundary. It retains all
three states returned by one route call from the same checkpoint while D31
continues to own checkpoint validation, independent reloads and replay.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

import bran_cgm_fixed_r7_d31 as d31


ERROR = "bran_cgm_routes_f6_invalid"
FOLD = d31.FOLD
STATE_DIM = d31.STATE_DIM
ROUTES = frozenset(("both", "clinical", "retinal"))


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


def _frame_binding(item):
    require(type(item) is dict and item.get("fold") == FOLD
            and type(item.get("checkpoint_sha256")) is str
            and len(item["checkpoint_sha256"]) == 64
            and all(char in "0123456789abcdef" for char in item["checkpoint_sha256"])
            and type(item.get("binding")) is dict)
    payload = json.dumps(item, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest(), item["checkpoint_sha256"]


@dataclass(frozen=True, slots=True, repr=False)
class PrivateCGMRoutesFrame:
    both_frame: d31.PrivateCGMFrame
    clinical_state192: np.ndarray
    clinical_available: np.ndarray
    retinal_state192: np.ndarray
    retinal_available: np.ndarray
    fold: int
    frame_binding_sha256: str
    checkpoint_sha256: str

    def __repr__(self):
        return "<PrivateF6FixedR7RoutesFrame>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _additional_routes(paired, routed, original_folds, both_frame,
                       frame_binding_sha256, checkpoint_sha256):
    n, _eligible, visible, _age = d31._validate_paired(paired, original_folds)
    require(type(both_frame) is d31.PrivateCGMFrame
            and np.array_equal(both_frame.original_folds, np.asarray(original_folds)))
    require(type(routed.states) is dict or hasattr(routed.states, "keys"))
    require(type(routed.available) is dict or hasattr(routed.available, "keys"))
    require(set(routed.states.keys()) == ROUTES and set(routed.available.keys()) == ROUTES)

    def route_arrays(route, physiological):
        state = d31._array(routed.states[route])
        available = d31._array(routed.available[route])
        require(state.shape == (n, STATE_DIM)
                and available.shape == (n,)
                and available.dtype == np.dtype(bool)
                and not (available & ~physiological).any()
                and np.isfinite(state[available]).all())
        state = np.array(state, dtype=np.float64, copy=True)
        state[~available] = np.nan
        return _readonly(state), _readonly(available)

    clinical_physiology = visible.any(axis=1)
    retinal_physiology = np.asarray(paired.rm, dtype=bool)
    both_physiology = clinical_physiology | retinal_physiology
    both_state, both_available = route_arrays("both", both_physiology)
    clinical_state, clinical_available = route_arrays("clinical", clinical_physiology)
    retinal_state, retinal_available = route_arrays("retinal", retinal_physiology)
    require(np.array_equal(both_frame.both_available, both_available)
            and np.array_equal(both_frame.state192, both_state, equal_nan=True))
    return PrivateCGMRoutesFrame(
        both_frame, clinical_state, clinical_available, retinal_state,
        retinal_available, FOLD, frame_binding_sha256, checkpoint_sha256)


def assemble(paired, routed, original_folds, checkpoint_item):
    """Assemble synthetic or already-in-memory route outputs without inference."""
    try:
        frame_hash, checkpoint_hash = _frame_binding(checkpoint_item)
        both_frame = d31.assemble(paired, routed, original_folds)
        return _additional_routes(paired, routed, original_folds, both_frame,
                                  frame_hash, checkpoint_hash)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _infer(bound, binding, original_binding, original_folds, callback, interfaces):
    """Injectable fixed-frame inference that delegates replay checks to D31."""
    try:
        require(type(binding) is dict and type(binding.get("checkpoint_manifest")) is dict)
        item = binding["checkpoint_manifest"]["folds"][FOLD]
        frame_hash, checkpoint_hash = _frame_binding(item)
        captured = []
        original_routes = interfaces.state_routes

        def capture_routes(*args):
            routed = original_routes(*args)
            captured.append(routed)
            return routed

        wrapped = type("RouteCaptureInterfaces", (), {})()
        for name in vars(interfaces):
            setattr(wrapped, name, getattr(interfaces, name))
        wrapped.state_routes = capture_routes
        both_frame = d31._infer(bound, binding, original_binding, original_folds,
                                 callback, wrapped)
        require(len(captured) == 2 and captured[0] is not captured[1])
        require(interfaces.replay_equal(captured[0], captured[1]))
        return _additional_routes(bound.paired, captured[0], original_folds,
                                  both_frame, frame_hash, checkpoint_hash)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def infer(bound, binding, original_binding, original_folds, callback):
    """Use only the verified D31 fold-4 checkpoint path, loaded twice."""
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
        state_routes=state_routes, replay_equal=p1.replay_equal,
        tensor=tensor, bool_dtype=torch.bool)
    return _infer(bound, binding, original_binding, original_folds, callback,
                  interfaces)
