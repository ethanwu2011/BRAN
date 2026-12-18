"""R7 feature assembly for the CF2 function endpoints.

Call only under the shared lock with output suppressed at the file-descriptor
level. No targets are accepted. Each fold has its own frame. Latent coordinates
are never pooled across folds, and no encoder is fitted or replaced.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ERROR = "community_function_r7_frame_failed"
CONTEXT = ("hba1c", "vit_bmi_vsorres", "vit_sysbp_vsorres")
ARMS = ("context", "context_state", "raw_context", "context_retina", "context_clinical_state", "raw_multimodal")


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def designs(values, observed, names, eligible_indices, age, retinal, retinal_observed, combined, clinical, available):
    """Original-unit raw controls use the same observations, plus observation masks."""
    try:
        require(type(values) is np.ndarray and values.ndim == 2 and values.shape[1] == 59)
        n = len(values)
        require(type(observed) is np.ndarray and observed.dtype == np.dtype(bool) and observed.shape == values.shape)
        require(type(names) is tuple and len(names) == 59 and len(set(names)) == 59)
        require(type(eligible_indices) is tuple and len(eligible_indices) == 43 and len(set(eligible_indices)) == 43
                and all(type(i) is int and 0 <= i < 48 for i in eligible_indices))
        require(type(age) is np.ndarray and age.shape == (n,) and not np.isinf(age).any())
        require(type(retinal) is np.ndarray and retinal.shape == (n, 384)
                and type(retinal_observed) is np.ndarray and retinal_observed.dtype == np.dtype(bool)
                and retinal_observed.shape == (n,))
        require(type(available) is np.ndarray and available.dtype == np.dtype(bool) and available.shape == (n,))
        require(type(combined) is np.ndarray and type(clinical) is np.ndarray
                and combined.shape == clinical.shape == (n, 192))
        require(np.isfinite(combined[available]).all() and np.isfinite(clinical[available]).all())
        indices = [names.index(name) for name in CONTEXT]
        require(set(indices) <= set(eligible_indices))
        visible = observed[:, eligible_indices]
        require(np.isfinite(values[:, eligible_indices][visible]).all())
        require(np.isfinite(retinal[retinal_observed]).all())
        context = np.column_stack((age, np.where(observed[:, indices], values[:, indices], np.nan)))
        raw = np.where(visible, values[:, eligible_indices], np.nan)
        eye = np.where(retinal_observed[:, None], retinal, np.nan)
        result = {
            "context": context,
            "context_state": np.column_stack((context, combined)),
            "raw_context": np.column_stack((age, raw)),
            "context_retina": np.column_stack((context, eye)),
            "context_clinical_state": np.column_stack((context, clinical)),
            "raw_multimodal": np.column_stack((age, raw, eye)),
        }
        require(set(result) == set(ARMS))
        # Common support is kept as a mask so that zeros from an abstained route are
        # never fitted as a patient state. Readout code receives this mask.
        common = available & retinal_observed & visible.any(1)
        common = np.array(common, copy=True)
        common.setflags(write=False)
        for value in result.values():
            value.setflags(write=False)
        return result, common
    except Exception:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, repr=False)
class PrivateFrames:
    fold_designs: dict
    common: np.ndarray

    def __repr__(self):
        return "<PrivateCommunityR7Frames>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def infer(bound, binding, callback):
    """Run inference with all five verified R7 models and reload each one independently."""
    try:
        import torch
        import bran_r7_fixed_state_p1 as p1
        import run_bran_robust_clinical_r7 as r7
        from bran_clinical_semantics_v1 import CBC_FIELDS
        from bran_multisource_batches_v2 import tensor
        from bran_multisource_outcomes_v2 import original_age
        from bran_v5_state_routes import state_routes
        torch.set_num_threads(2)
        paired = bound.paired
        age = original_age(paired)
        slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
        _, private = r7.paths("fit", 1)
        frames, common = {}, None
        for fold in range(5):
            callback("state_inference", fold)
            item = binding["checkpoint_manifest"]["folds"][fold]
            require(item["fold"] == fold)

            def load():
                return r7.load_checkpoint(private / f"fold{fold}_R.pt", item["checkpoint_sha256"], item["binding"])

            model, transform = load()
            before, pin, gradients = p1._validate_r7(model, transform, fold, slots, paired.transforms[fold])
            c, cm = transform.clinical(paired.c, paired.cm)
            r, rm = transform.retinal(paired.r, paired.rm)
            args = (tensor(c), tensor(cm, torch.bool), tensor(r), tensor(rm, torch.bool), age,
                    transform.age_mean, transform.age_scale)
            routed = state_routes(model, *args)
            require(p1._role_unchanged(before, pin, gradients, model, transform))
            replay, replay_transform = load()
            rb, rp, rg = p1._validate_r7(replay, replay_transform, fold, slots, paired.transforms[fold])
            second = state_routes(replay, *args)
            require(replay is not model and p1.replay_equal(routed, second)
                    and p1._role_unchanged(rb, rp, rg, replay, replay_transform))
            available = np.logical_and.reduce([routed.available[route].numpy() for route in ("both", "clinical", "retinal")])
            frame, support = designs(paired.c, paired.cm, tuple(paired.names), tuple(paired.eligible_indices),
                paired.age_value, paired.r, paired.rm, routed.states["both"].numpy(), routed.states["clinical"].numpy(), available)
            require(common is None or np.array_equal(common, support))
            common, frames[fold] = support, frame
            del model, replay, routed, second, c, cm, r, rm, args
        return PrivateFrames(frames, common)
    except Exception:
        raise ValueError(ERROR) from None
