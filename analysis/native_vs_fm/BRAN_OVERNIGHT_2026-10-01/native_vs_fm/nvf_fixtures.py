"""Synthetic fixtures for the native versus FM analysis. No real data is used.

The synthetic context comes from the tuned benchmark's tb_fixtures with
192-wide BRAN states, so the native head shape matches R7. A fake F1 module
reproduces the call pattern of the sealed F1 adapter that matters here. It
calls its own module-level state_routes once per fold for the checkpoint and
once for an independent reload, after announcing the fold through the
progress callback. Fake checkpoints carry only a seeded 192 to 26 screening
joint head.

The sealed-reference stand-ins are produced by separate code paths. The tuned
reference runs the real tuned kernel on all of its arms. The A3 reference
applies each fake checkpoint's head directly, without the capture wrapper.
"""
from __future__ import annotations

import types
from types import MappingProxyType
from typing import Any, Callable

import numpy as np
import torch

import bran_external_cbc_evaluation_v1 as ev
import run_bran_overnight_diagnostic_v1 as base
from bran_v5_state_routes import FrozenStateRoutes

import nvf_kernel
import nvf_mlp
import nvf_native
import tb_fixtures
import tb_kernel as kernel

STATE_WIDTH = 192
SELFTEST_LAYOUT = kernel.Layout(clinical_width=8, rep_widths=tb_fixtures.SMALL.rep_widths, pca_dims=(12, 6),
                                hgb_iterations=(5, 10), c_grid=(1e-3, 1e-2, 1e-1, 1.0))
QUICK_LAYOUT = kernel.Layout(clinical_width=8, rep_widths=tb_fixtures.SMALL.rep_widths, pca_dims=(12, 6),
                             hgb_iterations=(5, 10), c_grid=(1e-2, 1.0))
SELFTEST_MLP = nvf_mlp.PRODUCTION
QUICK_MLP = nvf_mlp.MlpSpec(widths=(4, 8), alphas=(10.0, 1.0), max_epochs=8, patience=2, batch_size=64)


class FakeR7(torch.nn.Module):
    """Stands in for one fold's R7 checkpoint. Only the native head is used."""

    def __init__(self, fold: int, bias_shift: float = 0.0):
        super().__init__()
        self.screening_joint_head = torch.nn.Linear(STATE_WIDTH, 26)
        rng = np.random.default_rng([20261001, fold])
        weight = rng.normal(scale=0.08, size=(26, STATE_WIDTH)).astype(np.float32)
        bias = (rng.normal(scale=0.1, size=26) - 1.0 + bias_shift).astype(np.float32)
        with torch.no_grad():
            self.screening_joint_head.weight.copy_(torch.from_numpy(weight))
            self.screening_joint_head.bias.copy_(torch.from_numpy(bias))
        self.eval()
        for parameter in self.parameters():
            parameter.requires_grad_(False)


def native_case(n: int = 300, layout: kernel.Layout = SELFTEST_LAYOUT, seed: int = 20261001):
    """(binding, context) with the F1 context schema and 192-wide BRAN states.

    Route availability follows the real encoder. The retinal route is
    available where a retinal feature is visible, the clinical route where any
    eligible clinical value is visible, and the combined route where either
    is. BRAN states are zero where their route abstains, as state_routes
    guarantees. F1 matched support in tb_fixtures is observed labels with a
    visible retinal feature and a visible clinical value, which is therefore
    observed labels intersected with all three route availabilities, as in the
    sealed F1 adapter.
    """
    binding, context = tb_fixtures.synthetic_case(n=n, layout=layout, seed=seed, state_width=STATE_WIDTH)
    real = context["design_factory"]
    width = layout.clinical_width
    frame = np.asarray(real(0)["raw_clinical_retinal_age"])  # columns c, cm, r, rm, age
    clinical_any = frame[:, width:2 * width].astype(bool).any(axis=1)
    retinal_any = frame[:, -2].astype(bool)
    availability = {"both": clinical_any | retinal_any, "clinical": clinical_any, "retinal": retinal_any}

    def design_factory(fold):
        designs = dict(real(fold))
        for route, arm in nvf_native.ROUTE_DESIGNS.items():
            state = np.asarray(designs[arm])
            designs[arm] = np.where(availability[route][:, None], state, 0).astype(state.dtype, copy=False)
        return designs

    design_factory.route_availability = MappingProxyType(availability)
    context = dict(context, design_factory=design_factory)
    return binding, context


def route_availability(context) -> dict[str, np.ndarray]:
    return dict(context["design_factory"].route_availability)


def fake_f1_module(binding, context, *, replay_bias_shift: float = 0.0, calls: list | None = None,
                   on_adapter: Callable[[], None] | None = None) -> types.ModuleType:
    module = types.ModuleType("run_bran_r7_information_matched_f1")
    availability = route_availability(context)

    def state_routes(model, fold):
        designs = context["design_factory"](fold)
        states = {route: torch.from_numpy(np.asarray(designs[arm])) for route, arm in nvf_native.ROUTE_DESIGNS.items()}
        available = {route: torch.from_numpy(availability[route].copy()) for route in states}
        return FrozenStateRoutes(MappingProxyType(states), MappingProxyType(available))

    def build_live_adapter(callback):
        if on_adapter is not None:
            on_adapter()
        callback("authentication")
        callback("source_loading")
        for fold in range(5):
            callback("state_inference", fold)
            module.state_routes(FakeR7(fold), fold)
            module.state_routes(FakeR7(fold, replay_bias_shift if fold == 2 else 0.0), fold)

        def recheck():
            if calls is not None:
                calls.append(("recheck", True))

        return binding, context, {"r7": "synthetic"}, recheck, ev.paired_counts, base

    module.state_routes = state_routes
    module.build_live_adapter = build_live_adapter
    return module


def expected_route_predictions(context) -> dict[str, np.ndarray]:
    """Held-out, route-available native probabilities computed directly from the fake heads."""
    folds = np.asarray(context["folds"]); n = len(folds)
    availability = route_availability(context)
    out = {route: np.full((n, 26), np.nan) for route in nvf_native.ROUTES}
    for fold in range(5):
        designs = context["design_factory"](fold)
        head = FakeR7(fold).screening_joint_head
        for route, arm in nvf_native.ROUTE_DESIGNS.items():
            with torch.no_grad():
                p = torch.sigmoid(head(torch.from_numpy(np.asarray(designs[arm])))).numpy().astype(np.float64)
            rows = (folds == fold) & availability[route]
            out[route][rows] = p[rows]
    return out


def reference_a3_report(context, binding) -> dict[str, Any]:
    return nvf_native.a3_summary(expected_route_predictions(context), context, binding)


def _counts(context):
    return ev.paired_counts(context["folds"], draws=1000, seed=91501)


def reference_tuned_results(context, binding, layout: kernel.Layout) -> dict[str, Any]:
    """Sealed tuned stand-in from the real tuned kernel on all of its arms."""
    fitted = kernel.fit_benchmark(context, binding, layout)
    results = kernel.build_results(fitted, context, binding, _counts(context), base.fold_weighted_auc,
                                   base._weighted_auc_draws, layout)
    return nvf_kernel.canonical(results)


def quick_tuned_results(context, binding, layout: kernel.Layout) -> dict[str, Any]:
    """Light stand-in for lifecycle tests, built from the subset refit.

    Arms are keyed by the tuned kernel's names under this layout, as in a real
    tuned aggregate, so a PCA arm carries the layout's own lower dimension.
    """
    names = tuple(binding["endpoint_names"])
    arms = nvf_kernel.LOGISTIC_ARMS
    fitted = nvf_kernel.fit_logistic_subset(context, binding, arms, layout)
    tb = {a: nvf_kernel.kernel_arm(a, layout) for a in arms}
    predictions = {e: {tb[a]: fitted["predictions"][e][a] for a in arms} for e in names}
    ext = kernel.summarize_extended(predictions, context["labels"], context["matched_support"],
                                    context["folds"], _counts(context), names, tuple(tb[a] for a in arms),
                                    auc_fn=base.fold_weighted_auc, draws_fn=base._weighted_auc_draws)
    rows = nvf_kernel.logistic_selection_rows(fitted["records"], arms, layout, names)
    return nvf_kernel.canonical({"primary": {"extended": ext}, "selection": {tb[a]: rows[a] for a in arms}})
