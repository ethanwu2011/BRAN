"""Native R7 condition-head probabilities captured inside the F1 replay.

Nothing here is fitted. The sealed F1 adapter infers every route state twice
per outer fold, once from the hash-checked R7 checkpoint and once from an
independent reload, through the name state_routes bound in its own module.
For the duration of the adapter call that name is wrapped. The wrapper calls
the real state_routes, then applies the same model's own screening joint head
to the states it just produced, using the A3 helper that scored the sealed
native record. It returns the routed states unchanged, so F1's own checks and
designs are untouched. Probabilities stay in memory.

Before the native arm is used, the A3 native screening summary is recomputed
from these probabilities with A3's own kernel, A3's population and A3's
bootstrap seed, and must equal the sealed A3 report exactly.

F1 matched support is observed labels intersected with the native support
mask and with all three route availabilities. Route availability already
implies a visible retinal feature and a visible eligible finite clinical
value, so the support mask adds nothing and F1 matched support is expected to
be the same rows as A3's scoring population. Both use the same fold-weighted
AUROC, so the native macro point estimate on F1 matched support is expected
to equal the A3 value, and only the intervals change with the bootstrap seed.
This module checks both facts after scoring and reports them without stopping the run.

Amendment 1 adds the clinical route as a third native arm. Its probabilities
were already captured and replayed against A3 for all three routes, so the
capture and the replay are unchanged.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from typing import Any, Mapping
from unittest.mock import patch

import numpy as np
import torch

import bran_r7_fixed_state_p1 as p1k
import bran_r7_modality_atlas_a3 as a3k
import run_bran_r7_modality_atlas_a3 as a3run
import tb_kernel as kernel

require = kernel.require
ROUTES = tuple(a3k.ROUTES)
ROUTE_DESIGNS = {"both": "bran_combined_state", "clinical": "bran_clinical_state", "retinal": "bran_retinal_state"}
NATIVE = "bran_native_heads"
NATIVE_CLINICAL = "bran_native_clinical_head"  # Amendment 1
NATIVE_RETINAL = "bran_native_retinal_head"
NATIVE_ARMS = (NATIVE, NATIVE_CLINICAL, NATIVE_RETINAL)
NATIVE_ROUTE = {NATIVE: "both", NATIVE_CLINICAL: "clinical", NATIVE_RETINAL: "retinal"}
A3_DRAWS = int(a3k.PARAMETERS["bootstrap_draws"])
A3_SEED = int(a3k.PARAMETERS["bootstrap_seed"])
OUTER_FOLDS = 5


def canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


class NativeCapture:
    """Wrapper installed over the adapter's state_routes name."""

    def __init__(self, real_state_routes):
        require(callable(real_state_routes), "f1_state_routes_binding_missing")
        self._real = real_state_routes
        self.fold: int | None = None
        self.order: list[int] = []
        self.calls: dict[int, list[dict]] = {fold: [] for fold in range(OUTER_FOLDS)}
        self._first_model: dict[int, Any] = {}

    def progress(self, phase, fold=None, *_rest, **_kw) -> None:
        """Adapter progress hook. The fold of each state call comes from here."""
        if phase == "state_inference":
            require(type(fold) is int and fold in range(OUTER_FOLDS) and fold not in self.order,
                    "native_capture_fold_order_invalid")
            self.order.append(fold)
            self.fold = fold

    def __call__(self, model, *args, **kwargs):
        fold = self.fold
        require(fold is not None and len(self.calls[fold]) < 2, "native_capture_call_unexpected")
        routed = self._real(model, *args, **kwargs)
        probabilities = a3run._native_route_probabilities(model, routed)
        if self.calls[fold]:
            require(model is not self._first_model.pop(fold), "native_replay_model_not_reloaded")
        else:
            self._first_model[fold] = model
        self.calls[fold].append({"routed": routed, "probabilities": probabilities})
        return routed


@contextmanager
def capture_native(f1_module):
    """Wrap f1_module.state_routes for the adapter call and restore it after."""
    capture = NativeCapture(getattr(f1_module, "state_routes", None))
    with patch.object(f1_module, "state_routes", capture):
        yield capture


def finalize(capture: NativeCapture, context: Mapping[str, Any], binding: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Held-out route probabilities in A3's layout, after replay and identity checks."""
    names = tuple(binding["endpoint_names"])
    folds = np.asarray(context["folds"]); n = len(folds)
    require(len(names) == 26 and capture.order == list(range(OUTER_FOLDS)) and not capture._first_model,
            "native_capture_incomplete")
    predictions = {route: np.full((n, 26), np.nan, dtype=np.float64) for route in ROUTES}
    for fold in range(OUTER_FOLDS):
        calls = capture.calls[fold]
        require(len(calls) == 2, "native_capture_call_count_invalid")
        first, second = calls
        require(p1k.replay_equal(first["routed"], second["routed"])
                and all(torch.equal(first["probabilities"][r], second["probabilities"][r]) for r in ROUTES),
                "native_replay_unequal")
        designs = context["design_factory"](fold)
        for route, arm in ROUTE_DESIGNS.items():
            require(np.array_equal(np.asarray(designs[arm]), first["routed"].states[route].detach().cpu().numpy()),
                    "native_state_identity_failed")
        availability = {r: first["routed"].available[r].detach().cpu().numpy() for r in ROUTES}
        values = {r: first["probabilities"][r].detach().cpu().numpy().astype(np.float64, copy=False) for r in ROUTES}
        a3run._store_heldout_route_predictions(predictions, values, availability, folds == fold)
    return predictions


def a3_inputs(context: Mapping[str, Any], binding: Mapping[str, Any]):
    """Stack the F1 labels in binding order. F1 proved these equal A3's paired arrays."""
    names = tuple(binding["endpoint_names"])
    labels = np.column_stack([np.asarray(context["labels"][e], dtype=np.float64) for e in names])
    observed = np.column_stack([np.asarray(context["observed"][e], dtype=bool) for e in names])
    return labels, observed, np.asarray(context["folds"]), names


def a3_summary(predictions: Mapping[str, np.ndarray], context, binding) -> dict[str, Any]:
    labels, observed, folds, names = a3_inputs(context, binding)
    counts = p1k.paired_counts(folds, draws=A3_DRAWS, seed=A3_SEED)
    return canonical(a3k.summarize(dict(predictions), labels, observed, folds, names, counts))


def replay_a3(predictions: Mapping[str, np.ndarray], context, binding, sealed_report: Mapping[str, Any]) -> dict[str, Any]:
    """Recompute the sealed A3 native summary. Any difference stops the run."""
    report = a3_summary(predictions, context, binding)
    require(report == canonical(sealed_report), "native_a3_replay_mismatch")
    macro = report["screening"]["macro"]
    require(type(macro) is dict, "native_a3_macro_missing")
    return {"status": "exact_replay", "kernel": "bran_r7_modality_atlas_a3.summarize",
            "population": "observed labels intersected with all three route availabilities",
            "bootstrap_seed": A3_SEED, "bootstrap_draws": A3_DRAWS,
            "macro_auroc": {route: macro["arms"][route]["auroc"] for route in ROUTES}}


def a3_population(predictions: Mapping[str, np.ndarray], context, binding) -> dict[str, np.ndarray]:
    """A3's scoring rows per endpoint, formed exactly as
    bran_multisource_outcome_metrics_v2.screening forms them. In memory only."""
    labels, observed, folds, names = a3_inputs(context, binding)
    common = np.logical_and.reduce([np.isfinite(np.asarray(predictions[r])).all(axis=1) for r in ROUTES])
    out: dict[str, np.ndarray] = {}
    for j, e in enumerate(names):
        valid = observed[:, j] & common
        y = labels[:, j]
        for fold in range(OUTER_FOLDS):
            local = valid & (folds == fold)
            if not np.any(local & (y == 0)) or not np.any(local & (y == 1)):
                valid[folds == fold] = False
        out[e] = valid
    return out


def same_population(predictions: Mapping[str, np.ndarray], context, binding) -> bool:
    """True when A3's scoring rows equal F1 matched support for every endpoint."""
    a3 = a3_population(predictions, context, binding)
    return all(np.array_equal(a3[e], np.asarray(context["matched_support"][e], bool))
               for e in binding["endpoint_names"])


def compare_with_a3(results: Mapping[str, Any], native_replay: Mapping[str, Any],
                    populations_equal: bool) -> dict[str, Any]:
    """Native macro AUROC on F1 matched support against the replayed sealed A3 macro.

    Reported only, never used to stop the run. The intervals are not compared because F1 and A3
    draw their bootstrap counts with different seeds.
    """
    macro = results["absolute"]["macro"]["arms"]
    arms = {}
    for arm, route in NATIVE_ROUTE.items():
        sealed = float(native_replay["macro_auroc"][route])
        here = float(macro[arm]["auroc"])
        arms[arm] = {"route": route, "a3_sealed_macro_auroc": sealed, "f1_support_macro_auroc": here,
                     "absolute_difference": abs(here - sealed), "exactly_equal": here == sealed}
    return canonical({"populations_equal": bool(populations_equal), "arms": arms,
                      "a3_bootstrap_seed": int(native_replay["bootstrap_seed"]),
                      "f1_bootstrap_seed": int(results["bootstrap"]["seed"]), "gates_run": False})


def native_arms(predictions: Mapping[str, np.ndarray], context, binding) -> dict[str, dict[str, np.ndarray]]:
    """Per-endpoint native probability vectors for the F1 matched-support scoring."""
    names = tuple(binding["endpoint_names"])
    out: dict[str, dict[str, np.ndarray]] = {}
    for j, e in enumerate(names):
        mask = np.asarray(context["matched_support"][e], bool)
        out[e] = {}
        for arm, route in NATIVE_ROUTE.items():
            value = np.array(predictions[route][:, j], dtype=np.float64, copy=True)
            require(np.isfinite(value[mask]).all() and bool(((value[mask] >= 0) & (value[mask] <= 1)).all()),
                    "native_support_mismatch")
            out[e][arm] = value
    return out
