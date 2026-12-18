"""Fixed fold-4 R7 states for the CGM course analysis (D31).

The caller verifies the source and checkpoint records, holds the shared lock and
suppresses output at the file-descriptor level before calling infer. The
assembly helper reads no files. The inference entry point reloads only the
verified fold-4 checkpoint. Neither accepts CGM metrics or fits a model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ERROR = "bran_cgm_fixed_r7_d31_invalid"
FOLD = 4
STATE_DIM = 192
RAW_COUNT = 59
ELIGIBLE_COUNT = 43
RETINAL_DIM = 384
FORBIDDEN_NAMES = ("cgm", "continuous_glucose", "mean_glucose", "glucose_mean",
                   "glucose_cv", "glucose_sd", "glycemic_variability",
                   "coefficient_of_variation", "cv_fraction", "sd_glucose")


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _readonly(value):
    result = np.array(value, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True, repr=False)
class PrivateCGMFrame:
    state192: np.ndarray
    both_available: np.ndarray
    clinical_values: np.ndarray
    clinical_observed: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    retinal_present: np.ndarray
    original_folds: np.ndarray

    def __repr__(self):
        return "<PrivateCGMFixedR7Frame>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _validate_paired(paired, original_folds):
    values = paired.c
    observed = paired.cm
    names = tuple(paired.names)
    eligible = tuple(paired.eligible_indices)
    folds = np.asarray(paired.folds)
    require(type(values) is np.ndarray and values.ndim == 2 and values.shape[1] == RAW_COUNT)
    n = len(values)
    require(n > 0 and type(observed) is np.ndarray and observed.dtype == np.dtype(bool)
            and observed.shape == values.shape)
    require(len(names) == RAW_COUNT and len(set(names)) == RAW_COUNT
            and all(type(name) is str and name for name in names))
    require(not any(token in name.casefold().replace("-", "_").replace(" ", "_")
                    for name in names for token in FORBIDDEN_NAMES))
    require(len(eligible) == ELIGIBLE_COUNT and len(set(eligible)) == ELIGIBLE_COUNT
            and all(type(index) is int and 0 <= index < 48 for index in eligible))
    require(type(paired.r) is np.ndarray and paired.r.shape == (n, RETINAL_DIM)
            and type(paired.rm) is np.ndarray and paired.rm.dtype == np.dtype(bool)
            and paired.rm.shape == (n,))
    require(folds.shape == (n,) and np.issubdtype(folds.dtype, np.integer)
            and set(np.unique(folds)) <= set(range(5))
            and np.array_equal(folds, np.asarray(original_folds)))
    require(len(paired.transforms) == 5)
    visible = observed[:, eligible]
    require(np.isfinite(values[:, eligible][visible]).all()
            and np.isfinite(paired.r[paired.rm]).all())
    age_value = np.asarray(paired.age_value)
    age_kind = np.asarray(paired.age_kind)
    age_lower = np.asarray(getattr(paired, "age_lower", np.full(n, np.nan)))
    age_upper = np.asarray(getattr(paired, "age_upper", np.full(n, np.nan)))
    require(all(item.shape == (n,) for item in (age_value, age_lower, age_upper, age_kind))
            and np.issubdtype(age_kind.dtype, np.integer)
            and np.isin(age_kind, (0, 1, 2, 3)).all()
            and np.isfinite(age_value[age_kind == 0]).all()
            and np.isfinite(age_lower[np.isin(age_kind, (1, 2))]).all()
            and np.isfinite(age_upper[age_kind == 1]).all()
            and (age_lower[age_kind == 1] <= age_upper[age_kind == 1]).all())
    return n, eligible, visible, (age_value, age_lower, age_upper, age_kind)


def assemble(paired, routed, original_folds) -> PrivateCGMFrame:
    """Keep the both route on any available physiology and mask abstention."""
    try:
        n, eligible, visible, age = _validate_paired(paired, original_folds)
        state = _array(routed.states["both"])
        available = _array(routed.available["both"])
        require(state.shape == (n, STATE_DIM) and available.shape == (n,)
                and available.dtype == np.dtype(bool))
        physiological = visible.any(axis=1) | paired.rm
        require(not (available & ~physiological).any() and np.isfinite(state[available]).all())
        state = np.array(state, dtype=np.float64, copy=True)
        state[~available] = np.nan
        raw = np.where(visible, paired.c[:, eligible], np.nan)
        return PrivateCGMFrame(
            _readonly(state), _readonly(available), _readonly(raw), _readonly(visible),
            *(_readonly(item) for item in age), _readonly(paired.rm),
            _readonly(np.asarray(paired.folds)))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _infer(bound, binding, original_binding, original_folds, callback, interfaces):
    """Injected interfaces permit synthetic replay without checkpoint access."""
    try:
        require(callable(callback) and type(binding) is dict
                and bound.receipt() == binding["source_binding"] == original_binding)
        paired = bound.paired
        _validate_paired(paired, original_folds)
        item = binding["checkpoint_manifest"]["folds"][FOLD]
        require(type(item) is dict and item["fold"] == FOLD)
        slots = tuple(paired.names.index(field) for field in interfaces.cbc_fields)
        require(len(slots) == len(interfaces.cbc_fields))
        age = interfaces.original_age(paired)

        def one_pass():
            model, transform = interfaces.load(item)
            before, pin, gradients = interfaces.validate(
                model, transform, FOLD, slots, paired.transforms[FOLD])
            c, cm = transform.clinical(paired.c, paired.cm)
            r, rm = transform.retinal(paired.r, paired.rm)
            require(_array(c).shape == paired.c.shape and _array(cm).shape == paired.cm.shape
                    and _array(r).shape == paired.r.shape and _array(rm).shape == paired.rm.shape)
            args = (interfaces.tensor(c), interfaces.tensor(cm, interfaces.bool_dtype),
                    interfaces.tensor(r), interfaces.tensor(rm, interfaces.bool_dtype), age,
                    transform.age_mean, transform.age_scale)
            routed = interfaces.state_routes(model, *args)
            require(interfaces.unchanged(before, pin, gradients, model, transform))
            return model, routed

        callback("state_inference", FOLD)
        first_model, first = one_pass()
        second_model, second = one_pass()
        require(second_model is not first_model and interfaces.replay_equal(first, second))
        frame = assemble(paired, first, original_folds)
        return frame
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def infer(bound, binding, original_binding, original_folds, callback):
    """Use only the verified fold-4 R7 checkpoint, loaded twice."""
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
    return _infer(bound, binding, original_binding, original_folds, callback, interfaces)
