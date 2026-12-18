"""One-hidden-layer MLP probe kernel. Computation only, no I/O.

Each endpoint gets its own independent network. For speed, the networks of
all endpoints (and, in the inner loop, of all penalty values) are packed side
by side in one wide first layer (``LaneNetwork``). Packed networks share
only the minibatch order. Each has its own parameters, its own loss term and
its own Adam moments, so the gradient of the summed loss with respect to one
network's parameters is exactly that network's own gradient. Networks that no
longer need training are dropped from the packed tensors. Packing and dropping
change speed, not the model, apart from floating-point summation order.

Objective of one network, for endpoint e with N_e training rows,
    mean binary cross-entropy over the batch rows in e's support
    + alpha / (2 N_e) times the squared Frobenius norms of both weight matrices.
This is the logistic-regression scaling in which alpha plays the role of 1/C.

The optimizer is Adam with PyTorch's default constants, written out so that
networks can be removed together with their moments. It reproduces the update of
torch.optim.Adam without weight decay or amsgrad.

Early stopping uses the inner validation split only. The outer refit runs for
the median of the inner best epochs of the selected setting, so no outer test
row or label ever influences fitting, stopping or selection.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import expit

import tb_kernel as kernel

require = kernel.require

ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
# Packed tensors are rebuilt once the networks still training fall to this
# fraction of the packed networks. Rebuilding costs about one training step.
COMPACT_FRACTION = 0.75


@dataclass(frozen=True)
class MlpSpec:
    """Prespecified MLP probe settings.

    Widths are listed narrow to wide and penalties strong to weak, so the
    configuration order runs from simplest to most flexible and the inner
    selection rule sends ties to the simpler setting.
    """

    widths: tuple = (16, 64)
    alphas: tuple = (1000.0, 100.0, 10.0, 1.0)
    learning_rate: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 100
    patience: int = 10
    min_delta: float = 1e-4
    seed: int = 20261001

    @property
    def configs(self) -> tuple:
        return tuple((width, alpha) for width in self.widths for alpha in self.alphas)


PRODUCTION = MlpSpec()


def validate_spec(spec: MlpSpec) -> None:
    require(type(spec) is MlpSpec, "mlp_spec_invalid")
    widths, alphas = tuple(spec.widths), tuple(spec.alphas)
    require(len(widths) >= 1 and list(widths) == sorted(set(widths))
            and all(type(w) is int and w >= 1 for w in widths), "mlp_widths_invalid")
    require(len(alphas) >= 1 and list(alphas) == sorted(set(alphas), reverse=True)
            and all(isinstance(a, float) and math.isfinite(a) and a > 0 for a in alphas), "mlp_alphas_invalid")
    require(0 < spec.learning_rate < 1 and type(spec.batch_size) is int and spec.batch_size >= 1
            and type(spec.max_epochs) is int and spec.max_epochs >= 1
            and type(spec.patience) is int and spec.patience >= 1
            and spec.min_delta >= 0 and type(spec.seed) is int and spec.seed >= 0, "mlp_training_spec_invalid")


@contextmanager
def torch_threads(count: int):
    """Pin torch intra-op threads for the block, then restore the old value."""
    before = torch.get_num_threads()
    torch.set_num_threads(int(count))
    try:
        yield
    finally:
        torch.set_num_threads(before)


def endpoint_init(key: Sequence[int], d: int, h: int):
    """PyTorch Linear default ranges, drawn from a seed keyed per endpoint."""
    rng = np.random.default_rng([int(k) for k in key])
    bound_in, bound_out = 1.0 / math.sqrt(d), 1.0 / math.sqrt(h)
    w1 = rng.uniform(-bound_in, bound_in, size=(d, h))
    b1 = rng.uniform(-bound_in, bound_in, size=h)
    w2 = rng.uniform(-bound_out, bound_out, size=h)
    b2 = rng.uniform(-bound_out, bound_out)
    return w1, b1, w2, b2


class LaneNetwork:
    """Independent one-hidden-layer networks packed side by side, with Adam state."""

    def __init__(self, d: int, h: int, keys: Sequence[tuple]):
        require(d >= 1 and h >= 1 and len(keys) >= 1, "mlp_network_shape_invalid")
        self.d, self.h, self.lanes = int(d), int(h), len(keys)
        w1 = np.empty((d, self.lanes, h), np.float32)
        b1 = np.empty((self.lanes, h), np.float32)
        w2 = np.empty((self.lanes, h), np.float32)
        b2 = np.empty(self.lanes, np.float32)
        cache: dict[tuple, tuple] = {}
        for lane, key in enumerate(keys):
            key = tuple(int(k) for k in key)
            if key not in cache:
                cache[key] = endpoint_init(key, d, h)
            a, b, c, e = cache[key]
            w1[:, lane, :] = a; b1[lane] = b; w2[lane] = c; b2[lane] = e
        self.w1 = torch.from_numpy(w1.reshape(d, self.lanes * h)).requires_grad_()
        self.b1 = torch.from_numpy(b1.reshape(self.lanes * h)).requires_grad_()
        self.w2 = torch.from_numpy(w2).requires_grad_()
        self.b2 = torch.from_numpy(b2).requires_grad_()
        self.m = [torch.zeros_like(p) for p in self.parameters()]
        self.v = [torch.zeros_like(p) for p in self.parameters()]
        self.t = 0

    def parameters(self):
        return [self.w1, self.b1, self.w2, self.b2]

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        hidden = torch.relu(torch.addmm(self.b1, x, self.w1)).view(x.shape[0], self.lanes, self.h)
        return (hidden * self.w2).sum(-1) + self.b2

    def squared_norms(self) -> torch.Tensor:
        return (self.w1.view(self.d, self.lanes, self.h) ** 2).sum((0, 2)) + (self.w2 ** 2).sum(1)

    def adam_step(self, lr: float) -> None:
        """The torch.optim.Adam update with default constants, network by network."""
        self.t += 1
        beta1, beta2 = ADAM_BETAS
        step_size = lr / (1 - beta1 ** self.t)
        bc2_sqrt = math.sqrt(1 - beta2 ** self.t)
        with torch.no_grad():
            for p, m, v in zip(self.parameters(), self.m, self.v):
                g = p.grad
                m.mul_(beta1).add_(g, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
                denom = (v.sqrt() / bc2_sqrt).add_(ADAM_EPS)
                p.addcdiv_(m, denom, value=-step_size)
                p.grad = None

    def keep(self, positions: np.ndarray) -> None:
        """Keep only the networks at the given packed positions."""
        index = torch.from_numpy(np.asarray(positions, np.int64))
        require(index.ndim == 1 and 1 <= len(index) <= self.lanes, "mlp_keep_invalid")
        lanes = len(index)

        def take(tensor, kind):
            if kind == "w1":
                return tensor.view(self.d, self.lanes, self.h).index_select(1, index).reshape(self.d, lanes * self.h)
            if kind == "b1":
                return tensor.view(self.lanes, self.h).index_select(0, index).reshape(lanes * self.h)
            return tensor.index_select(0, index)

        kinds = ("w1", "b1", "w2", "b2")
        with torch.no_grad():
            params = [take(p.detach(), k).clone() for p, k in zip(self.parameters(), kinds)]
            self.m = [take(m, k).clone() for m, k in zip(self.m, kinds)]
            self.v = [take(v, k).clone() for v, k in zip(self.v, kinds)]
        self.w1, self.b1, self.w2, self.b2 = (p.requires_grad_() for p in params)
        self.lanes = lanes


def _as32(x) -> torch.Tensor:
    return torch.from_numpy(np.array(x, dtype=np.float32, order="C", copy=True))


def _train(net: LaneNetwork, x_fit, y_fit, s_fit, lane_endpoint, lane_alpha, spec: MlpSpec,
           order_key: Sequence[int], epochs: int,
           on_epoch: Callable[[int, np.ndarray, Callable[[torch.Tensor], np.ndarray]], np.ndarray]) -> int:
    """Minibatch Adam over the fit rows. Returns the number of epochs run.

    After every epoch on_epoch(epoch, active, predict) receives the original
    ids of the networks currently packed and a function giving their
    probabilities for a design. It returns the original ids that still need
    training.
    """
    x_fit = np.asarray(x_fit, float); y_fit = np.asarray(y_fit, float); s_fit = np.asarray(s_fit, bool)
    lane_endpoint = np.asarray(lane_endpoint, int); lane_alpha = np.asarray(lane_alpha, float)
    n = len(x_fit)
    require(x_fit.ndim == 2 and x_fit.shape[1] == net.d and y_fit.shape == s_fit.shape
            and y_fit.ndim == 2 and len(y_fit) == n and len(lane_endpoint) == len(lane_alpha) == net.lanes
            and np.isfinite(x_fit).all(), "mlp_training_input_invalid")
    support = s_fit[:, lane_endpoint]
    labels = np.where(support, y_fit[:, lane_endpoint], 0.0)
    require(bool(np.isin(labels, (0.0, 1.0)).all()), "mlp_training_labels_invalid")
    count = support.sum(axis=0)
    require(bool((count >= 20).all()), "mlp_training_support_below_20")
    for lane in range(net.lanes):
        require(set(np.unique(labels[support[:, lane], lane]).tolist()) == {0.0, 1.0}, "mlp_training_single_class")
    x_t, y_t, m_t = _as32(x_fit), _as32(labels), _as32(support)
    lam_all = (lane_alpha / (2.0 * count)).astype(np.float32)
    lam = torch.from_numpy(lam_all.copy())
    active = np.arange(net.lanes)
    order = np.random.default_rng([int(k) for k in order_key])

    def predict(x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            return expit(net.logits(x).numpy().astype(np.float64))

    ran = 0
    for epoch in range(1, int(epochs) + 1):
        permutation = order.permutation(n)
        for start in range(0, n, spec.batch_size):
            index = torch.from_numpy(permutation[start:start + spec.batch_size])
            xb, yb, mb = x_t[index], y_t[index], m_t[index]
            bce = F.binary_cross_entropy_with_logits(net.logits(xb), yb, reduction="none")
            data = (bce * mb).sum(0) / mb.sum(0).clamp(min=1.0)
            loss = (data + lam * net.squared_norms()).sum()
            loss.backward()
            net.adam_step(spec.learning_rate)
        ran = epoch
        needed = np.asarray(on_epoch(epoch, active.copy(), predict), int)
        require(needed.ndim == 1 and bool(np.isin(needed, active).all()), "mlp_needed_lanes_invalid")
        if needed.size == 0:
            break
        if needed.size <= COMPACT_FRACTION * len(active):
            positions = np.flatnonzero(np.isin(active, needed))
            net.keep(positions)
            y_t = y_t[:, torch.from_numpy(positions)].contiguous()
            m_t = m_t[:, torch.from_numpy(positions)].contiguous()
            lam = torch.from_numpy(lam_all[active[positions]].copy())
            active = active[positions]
    return ran


def inner_run(x_fit, y_fit, s_fit, x_val, y_val, s_val, width: int, endpoint_keys: Sequence[tuple],
              order_key: Sequence[int], spec: MlpSpec) -> dict[str, np.ndarray]:
    """Train every endpoint at every penalty for one width on one inner split.

    Returns, per endpoint and penalty, the best inner-validation log loss, the
    epoch where it occurred, whether the network diverged and whether it was
    still improving when the epoch cap was reached. Diverged networks get NaN
    and are never selected.
    """
    validate_spec(spec)
    y_val = np.asarray(y_val, float); s_val = np.asarray(s_val, bool)
    endpoints = np.asarray(y_fit).shape[1]
    alphas = tuple(spec.alphas)
    require(len(endpoint_keys) == endpoints and y_val.shape == s_val.shape and y_val.shape[1] == endpoints
            and np.asarray(x_val).shape[1] == np.asarray(x_fit).shape[1], "mlp_inner_shape_invalid")
    require(bool((s_val.sum(axis=0) >= 1).all()), "mlp_inner_validation_empty")
    lane_endpoint = np.repeat(np.arange(endpoints), len(alphas))
    lane_alpha = np.tile(np.asarray(alphas, float), endpoints)
    keys = [tuple(endpoint_keys[e]) for e in lane_endpoint]
    net = LaneNetwork(np.asarray(x_fit).shape[1], width, keys)
    lanes = net.lanes
    best = np.full(lanes, np.inf); best_epoch = np.zeros(lanes, int)
    stopped = np.zeros(lanes, bool); diverged = np.zeros(lanes, bool)
    x_val_t = _as32(x_val)

    def on_epoch(epoch: int, active: np.ndarray, predict) -> np.ndarray:
        p = predict(x_val_t)
        for position, lane in enumerate(active):
            if stopped[lane]:
                continue
            e = lane_endpoint[lane]; rows = s_val[:, e]; q = p[rows, position]
            loss = kernel.binary_log_loss(y_val[rows, e], q) if np.isfinite(q).all() else math.nan
            if not math.isfinite(loss):
                diverged[lane] = True; stopped[lane] = True
            elif loss < best[lane] - spec.min_delta:
                best[lane] = loss; best_epoch[lane] = epoch
            elif epoch - best_epoch[lane] >= spec.patience:
                stopped[lane] = True
        return np.flatnonzero(~stopped)

    _train(net, x_fit, y_fit, s_fit, lane_endpoint, lane_alpha, spec, order_key, spec.max_epochs, on_epoch)
    losses = np.where(diverged, np.nan, best)
    require(bool(np.all(diverged | ((best_epoch >= 1) & np.isfinite(best)))), "mlp_inner_record_invalid")
    shape = (endpoints, len(alphas))
    return {"losses": losses.reshape(shape), "epochs": best_epoch.reshape(shape),
            "diverged": diverged.reshape(shape), "capped": (~stopped).reshape(shape)}


def refit_run(x_train, y_train, s_train, x_test, width: int, lane_endpoint: Sequence[int],
              lane_alpha: Sequence[float], lane_keys: Sequence[tuple], lane_epochs: Sequence[int],
              order_key: Sequence[int], spec: MlpSpec) -> np.ndarray:
    """Refit selected networks on outer-training rows for their fixed epoch counts.

    Test probabilities of each network are read after exactly its own number of
    epochs. No label of a test row is passed in.
    """
    validate_spec(spec)
    target = np.asarray(lane_epochs, int)
    require(len(target) == len(lane_endpoint) == len(lane_alpha) == len(lane_keys) >= 1
            and bool((target >= 1).all()) and int(target.max()) <= spec.max_epochs, "mlp_refit_lanes_invalid")
    net = LaneNetwork(np.asarray(x_train).shape[1], width, lane_keys)
    x_test_t = _as32(x_test)
    out = np.full((len(x_test_t), net.lanes), np.nan)

    def on_epoch(epoch: int, active: np.ndarray, predict) -> np.ndarray:
        due = np.flatnonzero(target[active] == epoch)
        if due.size:
            out[:, active[due]] = predict(x_test_t)[:, due]
        return active[target[active] > epoch]

    ran = _train(net, x_train, y_train, s_train, lane_endpoint, lane_alpha, spec, order_key, int(target.max()), on_epoch)
    require(ran == int(target.max()) and np.isfinite(out).all() and bool(((out >= 0) & (out <= 1)).all()),
            "mlp_refit_prediction_invalid")
    return out
