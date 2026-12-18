"""Kernel for the BRAN tuned readout benchmark (Figure 3).

The kernel performs no file, network or checkpoint I/O. It takes arrays from
the sealed F1 adapter or from a synthetic fixture, keeps every prediction,
fitted model and bootstrap draw inside the process, and returns aggregate
metrics only.

Readout recipe. Every logistic arm uses F1's StandardScaler plus L2 logistic
regression (lbfgs, max_iter 5000, default class policy). Only C changes. C is
chosen per arm, endpoint and outer fold from a 13-point log grid by the mean
log loss over the five F1 inner folds, with ties going to the
smaller C. The outer refit at the chosen C is a cold start, so at C equal to 1
it reproduces F1's fixed probe exactly.
"""
from __future__ import annotations

import math
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model import _logistic as _sk_logistic
from sklearn.preprocessing import StandardScaler
from sklearn.utils.optimize import _check_optimize_result as _sk_check_optimize_result

import bran_information_matched_fm_v2 as bench

SCHEMA = "bran-r7-tuned-benchmark-metrics-v1"
OUTER_FOLDS = 5
INNER_FOLDS = 5
C_GRID = tuple(float(value) for value in np.logspace(-4.0, 2.0, 13))
TIE_TOLERANCE = 1e-12
MAX_ITER = 5000
LOG_LOSS_CLIP = 1e-15
REFERENCE = bench.BRAN_ARMS[0]
SHARED_C_SOURCE = "raw_clinical_age"
F1_ARMS = tuple(bench.ARMS)
PRIMARY_FAMILY = tuple(bench.PRIMARY_COMPARATORS)
FAMILY_ALPHA = bench.FAMILY_ALPHA
HGB_ARM = "hgb_raw_clinical_age"
HGB_PARAMS = {"learning_rate": 0.1, "max_leaf_nodes": 15, "min_samples_leaf": 20,
              "l2_regularization": 1.0, "max_bins": 255, "early_stopping": False,
              "random_state": 0}
FM_BASES = tuple(bench.FM_BASES)
# Endpoints removed for the outline's 20-endpoint macro. Elevated A1C is
# assay-defined while HbA1c is an input, obesity has BMI as an input, and the
# remaining four are measurement-defined metabolic or pressure conditions.
SECONDARY_EXCLUDED = ("mh_a1c", "mhoccur_clsh", "mhoccur_hbp", "mhoccur_obs",
                      "mhterm_dm2", "mhterm_predm")
COUNT_FLOOR = 20
WORKERS = 2
# Extra Python threads only pay off when BLAS work dominates. Narrower
# logistic designs, gradient boosting and PCA run in the calling thread.
THREAD_MIN_WIDTH = 300


class TunedContractError(ValueError):
    """Raised when a kernel check fails. The message is a fixed code with no row data."""


def require(ok: bool, code: str = "tuned_benchmark_contract_failed") -> None:
    if not ok:
        raise TunedContractError(code)


@dataclass(frozen=True)
class Layout:
    """Column layout of the sealed F1 designs plus tuned-arm settings."""

    clinical_width: int = 59
    rep_widths: tuple = (("retfound_green", 384), ("visionfm_last4", 3072),
                         ("dinov3_generic", 384), ("labrador", 1024), ("raw_retinal", 384))
    pca_dims: tuple = (192, 64)
    hgb_iterations: tuple = (10, 20, 40, 80, 160)
    c_grid: tuple = C_GRID

    @property
    def widths(self) -> dict[str, int]:
        return dict(self.rep_widths)


PRODUCTION = Layout()


def pca_arms(layout: Layout = PRODUCTION) -> tuple[str, ...]:
    return tuple(f"{rep}_pca{k}_clinical_age" for rep, _ in layout.rep_widths for k in layout.pca_dims)


def logistic_arms(layout: Layout = PRODUCTION) -> tuple[str, ...]:
    return F1_ARMS + pca_arms(layout)


def all_arms(layout: Layout = PRODUCTION) -> tuple[str, ...]:
    return logistic_arms(layout) + (HGB_ARM,)


def _pca_parts(arm: str, layout: Layout) -> tuple[str, int]:
    for rep, _ in layout.rep_widths:
        for k in layout.pca_dims:
            if arm == f"{rep}_pca{k}_clinical_age":
                return rep, k
    raise TunedContractError("pca_arm_unknown")


def validate_layout(layout: Layout) -> None:
    widths = layout.widths
    require(layout.clinical_width >= 2 and len(widths) == 5
            and tuple(widths) == FM_BASES + ("labrador", "raw_retinal"), "layout_invalid")
    require(len(layout.pca_dims) == 2 and layout.pca_dims[0] > layout.pca_dims[1] > 0
            and all(widths[rep] > layout.pca_dims[0] for rep in widths), "layout_pca_invalid")
    require(len(layout.hgb_iterations) >= 2 and list(layout.hgb_iterations) == sorted(set(layout.hgb_iterations))
            and layout.hgb_iterations[0] >= 1, "layout_hgb_invalid")
    require(len(layout.c_grid) >= 2 and list(layout.c_grid) == sorted(set(layout.c_grid))
            and all(c > 0 for c in layout.c_grid), "layout_c_grid_invalid")


# Elementary fits

def binary_log_loss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float); q = np.clip(np.asarray(p, float), LOG_LOSS_CLIP, 1 - LOG_LOSS_CLIP)
    require(y.shape == q.shape and y.size > 0, "log_loss_shape_invalid")
    return float(np.mean(-(y * np.log(q) + (1 - y) * np.log1p(-q))))


_RECORDER_DEPTH = 0
_STATUS = threading.local()


def _recording_check(solver, result, max_iter=None, extra_warning_msg=None):
    """Record the lbfgs status in the calling thread, then defer to sklearn."""
    _STATUS.values.append(int(result.status))
    return _sk_check_optimize_result(solver, result, max_iter, extra_warning_msg)


@contextmanager
def convergence_recorder():
    """Read lbfgs convergence from the optimizer status, thread by thread.

    For lbfgs, sklearn raises a ConvergenceWarning exactly when the scipy
    status is not zero, so status zero is F1's no-warning criterion. Warning
    filters are process-wide and sklearn resets them inside every fit, so they
    cannot carry this signal safely across pool threads. The status is kept
    in thread-local storage instead. Enter this block in the calling thread
    before any pool thread starts.
    """
    global _RECORDER_DEPTH
    require(_sk_logistic._check_optimize_result in (_sk_check_optimize_result, _recording_check),
            "sklearn_convergence_hook_unavailable")
    first = _RECORDER_DEPTH == 0
    if first:
        _sk_logistic._check_optimize_result = _recording_check
    _RECORDER_DEPTH += 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            yield
    finally:
        _RECORDER_DEPTH -= 1
        if first:
            _sk_logistic._check_optimize_result = _sk_check_optimize_result


def _fit_checked(model, x, y) -> bool:
    """Fit and report convergence by the lbfgs status of this fit."""
    if _RECORDER_DEPTH == 0:
        with convergence_recorder():
            return _fit_checked(model, x, y)
    _STATUS.values = []
    model.fit(x, y)
    statuses = _STATUS.values
    require(len(statuses) == 1, "lbfgs_status_count_invalid")
    return statuses[0] == 0


def logistic_path_losses(x_fit, y_fit, x_val, y_val, grid: Sequence[float] = C_GRID,
                         max_iter: int = MAX_ITER) -> np.ndarray:
    """Inner-fold validation log loss along ascending C.

    The scaler is fit on the inner-training rows only. Successive C values are
    warm started from the previous converged solution to save time. A
    candidate whose fit does not converge gets NaN and is never selected.
    """
    x_fit = np.asarray(x_fit, float); x_val = np.asarray(x_val, float)
    y_fit = np.asarray(y_fit); y_val = np.asarray(y_val)
    require(x_fit.ndim == 2 and x_val.ndim == 2 and x_fit.shape[1] == x_val.shape[1]
            and len(x_fit) == len(y_fit) and len(x_val) == len(y_val) and len(x_val) >= 1, "inner_shape_invalid")
    require(set(np.unique(y_fit).tolist()) == {0, 1}, "inner_training_single_class")
    require(list(grid) == sorted(grid), "c_grid_not_ascending")
    scaler = StandardScaler().fit(x_fit)
    zf, zv = scaler.transform(x_fit), scaler.transform(x_val)
    model = LogisticRegression(C=float(grid[0]), solver="lbfgs", max_iter=max_iter, warm_start=True)
    losses = np.full(len(grid), np.nan)
    for index, value in enumerate(grid):
        model.set_params(C=float(value))
        if _fit_checked(model, zf, y_fit):
            losses[index] = binary_log_loss(y_val, model.predict_proba(zv)[:, 1])
    return losses


def select_index(losses: np.ndarray, tie_tolerance: float = TIE_TOLERANCE) -> tuple[int, np.ndarray]:
    """Smallest-loss grid index over complete candidates, ties to the lower index."""
    losses = np.asarray(losses, float)
    require(losses.ndim == 2 and losses.shape[0] == INNER_FOLDS and losses.shape[1] >= 1, "selection_shape_invalid")
    eligible = np.isfinite(losses).all(axis=0)
    require(bool(eligible.any()), "no_converged_candidate")
    mean = np.full(losses.shape[1], np.inf)
    mean[eligible] = losses[:, eligible].mean(axis=0)
    best = float(mean[eligible].min())
    tied = eligible & (mean <= best + tie_tolerance)
    return int(np.flatnonzero(tied)[0]), eligible


def fit_logistic(x_train, y_train, x_test, C: float, max_iter: int = MAX_ITER):
    """F1's fixed probe with C replaced. Returns None on nonconvergence."""
    x_train = np.asarray(x_train, float); x_test = np.asarray(x_test, float); y_train = np.asarray(y_train)
    require(x_train.ndim == 2 and x_test.ndim == 2 and x_train.shape[1] == x_test.shape[1]
            and len(x_train) == len(y_train) and len(x_train) >= 20, "refit_shape_invalid")
    require(set(np.unique(y_train).tolist()) == {0, 1}, "refit_single_class")
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(C=float(C), solver="lbfgs", max_iter=max_iter)
    if not _fit_checked(model, scaler.transform(x_train), y_train):
        return None
    value = model.predict_proba(scaler.transform(x_test))[:, 1]
    require(value.shape == (len(x_test),) and np.isfinite(value).all()
            and bool(((value >= 0) & (value <= 1)).all()), "refit_prediction_invalid")
    return value


def refit_with_fallback(x_train, y_train, x_test, index: int, eligible: np.ndarray,
                        grid: Sequence[float] = C_GRID) -> tuple[int, np.ndarray, bool]:
    """Refit at the selected C. If that refit does not converge, step down to
    the next smaller inner-eligible C. This rule is fixed before fitting and
    every use is counted in the aggregate."""
    order = [index] + [j for j in range(index - 1, -1, -1) if eligible[j]]
    for position, j in enumerate(order):
        value = fit_logistic(x_train, y_train, x_test, grid[j])
        if value is not None:
            return j, value, position > 0
    raise TunedContractError("outer_refit_nonconvergence")


def hgb_inner_losses(x_fit, y_fit, x_val, y_val, iterations: Sequence[int], params: Mapping[str, Any] = HGB_PARAMS) -> np.ndarray:
    """Validation log loss at each candidate boosting length from one staged fit."""
    y_fit = np.asarray(y_fit); y_val = np.asarray(y_val)
    require(set(np.unique(y_fit).tolist()) == {0, 1} and len(y_val) >= 1, "hgb_inner_support_invalid")
    model = HistGradientBoostingClassifier(max_iter=int(max(iterations)), **params).fit(np.asarray(x_fit, float), y_fit)
    require(model.n_iter_ == max(iterations), "hgb_iteration_count_changed")
    wanted = {int(m): i for i, m in enumerate(iterations)}
    losses = np.full(len(iterations), np.nan)
    for step, proba in enumerate(model.staged_predict_proba(np.asarray(x_val, float)), start=1):
        if step in wanted:
            losses[wanted[step]] = binary_log_loss(y_val, proba[:, 1])
    require(np.isfinite(losses).all(), "hgb_inner_loss_invalid")
    return losses


def fit_hgb(x_train, y_train, x_test, iterations: int, params: Mapping[str, Any] = HGB_PARAMS) -> np.ndarray:
    y_train = np.asarray(y_train)
    require(len(y_train) >= 20 and set(np.unique(y_train).tolist()) == {0, 1}, "hgb_refit_support_invalid")
    model = HistGradientBoostingClassifier(max_iter=int(iterations), **params).fit(np.asarray(x_train, float), y_train)
    value = model.predict_proba(np.asarray(x_test, float))[:, 1]
    require(value.shape == (len(x_test),) and np.isfinite(value).all()
            and bool(((value >= 0) & (value <= 1)).all()), "hgb_prediction_invalid")
    return value


def pca_scores(block: np.ndarray, rows: np.ndarray, k: int) -> np.ndarray:
    """Standardize, then project on the first k principal axes. Both steps are
    fit only on the given training rows and then applied to every row."""
    block = np.asarray(block, float); rows = np.asarray(rows, bool)
    require(block.ndim == 2 and rows.shape == (len(block),) and int(rows.sum()) > k
            and block.shape[1] > k, "pca_support_invalid")
    scaler = StandardScaler().fit(block[rows])
    pca = PCA(n_components=int(k), svd_solver="full").fit(scaler.transform(block[rows]))
    scores = pca.transform(scaler.transform(block))
    require(scores.shape == (len(block), k) and np.isfinite(scores).all(), "pca_scores_invalid")
    return scores


# Design layout bound to the sealed F1 design factory

def extract_blocks(designs: Mapping[str, Any], layout: Layout, n: int) -> dict[str, Any]:
    """Recover representation blocks from F1's fold designs and prove the
    column layout exactly, without any new data access."""
    require(isinstance(designs, Mapping) and set(designs) == set(F1_ARMS), "f1_design_arms_invalid")
    cw, widths = layout.clinical_width, layout.widths
    raw = np.asarray(designs["raw_clinical_age"], float)
    require(raw.shape == (n, 2 * cw + 1) and np.isfinite(raw).all(), "raw_clinical_layout_invalid")
    c, cm, age = raw[:, :cw], raw[:, cw:2 * cw], raw[:, 2 * cw]
    require(bool(np.isin(cm, (0.0, 1.0)).all()) and bool((c[cm == 0] == 0).all()), "clinical_mask_layout_invalid")
    reps: dict[str, np.ndarray] = {}
    for base in FM_BASES:
        w = widths[base]
        with_age = np.asarray(designs[base + "_age"], float)
        require(with_age.shape == (n, w + 1) and np.array_equal(with_age[:, w], age), "fm_age_layout_invalid")
        require(np.array_equal(np.asarray(designs[base + "_clinical_age"], float), np.c_[with_age[:, :w], raw]),
                "fm_clinical_layout_invalid")
        reps[base] = with_age[:, :w]
    lw = widths["labrador"]
    labrador = np.asarray(designs["labrador_clinical_age"], float)
    require(labrador.shape == (n, lw + 1) and np.array_equal(labrador[:, lw], age), "labrador_layout_invalid")
    rw = widths["raw_retinal"]
    retinal = np.asarray(designs["raw_clinical_retinal_age"], float)
    require(retinal.shape == (n, 2 * cw + rw + 2) and np.array_equal(retinal[:, :2 * cw], raw[:, :2 * cw])
            and np.array_equal(retinal[:, -1], age) and bool(np.isin(retinal[:, 2 * cw + rw], (0.0, 1.0)).all()),
            "raw_retinal_layout_invalid")
    require(np.array_equal(np.asarray(designs["labrador_clinical_retinal_age"], float),
                           np.c_[labrador[:, :lw], retinal]), "labrador_retinal_layout_invalid")
    reps["labrador"] = labrador[:, :lw]
    reps["raw_retinal"] = retinal[:, 2 * cw:2 * cw + rw]
    # Native missing values for gradient boosting. F1 erased masked or
    # ineligible clinical values to zero, so the visibility mask restores NaN.
    hgb = np.c_[np.where(cm == 1, c, np.nan), age]
    return {"reps": reps, "raw_clinical_age": raw, "hgb": hgb}


def pca_bank(blocks: Mapping[str, Any], rows: np.ndarray, layout: Layout, mapper=map) -> dict[str, np.ndarray]:
    top = layout.pca_dims[0]
    reps = [rep for rep, _ in layout.rep_widths]
    return dict(zip(reps, mapper(lambda rep: pca_scores(blocks["reps"][rep], rows, top), reps)))


def arm_matrix(arm: str, static: Mapping[str, np.ndarray], blocks: Mapping[str, Any],
               pcs: Mapping[str, np.ndarray], layout: Layout) -> np.ndarray:
    if arm in static:
        return static[arm]
    rep, k = _pca_parts(arm, layout)
    return np.c_[pcs[rep][:, :k], blocks["raw_clinical_age"]]


# Nested fitting across the five outer folds

def _support(y: np.ndarray, fit: np.ndarray, val: np.ndarray) -> None:
    require(int(fit.sum()) >= 20 and set(np.unique(y[fit]).tolist()) == {0, 1} and int(val.sum()) >= 1,
            "inner_support_insufficient")


def fit_benchmark(context: Mapping[str, Any], binding: Mapping[str, Any], layout: Layout = PRODUCTION,
                  progress: Callable[[dict], None] | None = None, workers: int = WORKERS) -> dict[str, Any]:
    """Return local predictions and selection records. Never serialize this.

    With two pool threads, each running single-threaded numerical libraries,
    the process never uses more than two compute threads. Every fit is
    independent and results are stored by endpoint, so the output does not
    depend on scheduling.
    """
    validate_layout(layout)
    require(workers in (1, 2), "worker_count_invalid")
    names = bench.validate_runtime_context(context, binding)
    # One OpenMP thread for gradient boosting, which is both the fastest and
    # the deterministic setting at this sample size.
    with convergence_recorder(), threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        def wide_map(fn, items):
            return pool.map(fn, items) if workers == 2 else map(fn, items)
        return _fit_all(context, names, layout, progress, wide_map)


def _mapper_for(x: np.ndarray, wide_map):
    return wide_map if x.shape[1] > THREAD_MIN_WIDTH else map


def _fit_all(context, names, layout, progress, wide_map) -> dict[str, Any]:
    folds = np.asarray(context["folds"]); n = len(folds)
    labels = {e: np.asarray(context["labels"][e]) for e in names}
    matched = {e: np.asarray(context["matched_support"][e], bool) for e in names}
    population = np.logical_or.reduce([matched[e] for e in names])
    log_arms, arms = logistic_arms(layout), all_arms(layout)
    grid = tuple(layout.c_grid)
    others = tuple(a for a in log_arms if a != SHARED_C_SOURCE)
    primary = {e: {a: np.full(n, np.nan) for a in arms} for e in names}
    shared = {e: {a: np.full(n, np.nan) for a in log_arms} for e in names}
    records: dict[str, list] = {a: [] for a in arms}
    sensitivity_complete = True
    total = OUTER_FOLDS * (INNER_FOLDS + 1) * len(arms); done = 0

    def tick(stage, fold, split, arm):
        nonlocal done
        done += 1
        if progress is not None:
            progress({"stage": stage, "fold": fold, "split": split, "arm": arm, "done": done, "total": total})

    for fold in range(OUTER_FOLDS):
        designs = context["design_factory"](fold)
        bench._validate_fold_designs(designs, n)
        blocks = extract_blocks(designs, layout, n)
        static = {a: np.asarray(designs[a], float) for a in F1_ARMS}
        train = folds != fold; test = np.flatnonzero(folds == fold)
        inner = np.asarray(context["inner_folds"][fold])
        inner_full = np.full(n, -1); inner_full[train] = inner
        losses = {a: {} for a in log_arms}
        hgb_losses: dict[str, np.ndarray] = {}
        for e in names:
            hgb_losses[e] = np.full((INNER_FOLDS, len(layout.hgb_iterations)), np.nan)
            for a in log_arms:
                losses[a][e] = np.full((INNER_FOLDS, len(grid)), np.nan)
        for split in range(INNER_FOLDS):
            fit_split = train & (inner_full != split); val_split = inner_full == split
            rows = {}
            for e in names:
                rows[e] = (fit_split & matched[e], val_split & matched[e])
                _support(labels[e], *rows[e])
            pcs = pca_bank(blocks, population & fit_split, layout)
            for arm in log_arms:
                x = arm_matrix(arm, static, blocks, pcs, layout)

                def inner_job(e, x=x):
                    fit, val = rows[e]
                    return logistic_path_losses(x[fit], labels[e][fit], x[val], labels[e][val], grid)

                for e, value in zip(names, _mapper_for(x, wide_map)(inner_job, names)):
                    losses[arm][e][split] = value
                tick("inner", fold, split, arm)

            def hgb_job(e):
                fit, val = rows[e]
                return hgb_inner_losses(blocks["hgb"][fit], labels[e][fit], blocks["hgb"][val],
                                        labels[e][val], layout.hgb_iterations)

            for e, value in zip(names, map(hgb_job, names)):
                hgb_losses[e][split] = value
            tick("inner", fold, split, HGB_ARM)
            del pcs
        pcs = pca_bank(blocks, population & train, layout)
        final_index: dict[tuple[str, str], int] = {}

        def outer_job(arm, x):
            def job(e):
                fit = train & matched[e]
                selected, eligible = select_index(losses[arm][e])
                final, prediction, fallback = refit_with_fallback(x[fit], labels[e][fit], x[test],
                                                                  selected, eligible, grid)
                j = final if arm == SHARED_C_SOURCE else final_index[(SHARED_C_SOURCE, e)]
                value = prediction if j == final else fit_logistic(x[fit], labels[e][fit], x[test], grid[j])
                record = {"fold": fold, "endpoint": e, "selected": selected, "final": final,
                          "fallback": bool(fallback), "rejected": int((~eligible).sum())}
                return record, prediction, value
            return job

        for arm in (SHARED_C_SOURCE,) + others:
            x = arm_matrix(arm, static, blocks, pcs, layout)
            for e, (record, prediction, value) in zip(names, _mapper_for(x, wide_map)(outer_job(arm, x), names)):
                primary[e][arm][test] = prediction
                final_index[(arm, e)] = record["final"]
                records[arm].append(record)
                if value is None:
                    sensitivity_complete = False
                else:
                    shared[e][arm][test] = value
            tick("outer", fold, None, arm)

        def hgb_outer(e):
            fit = train & matched[e]
            selected, _ = select_index(hgb_losses[e])
            return selected, fit_hgb(blocks["hgb"][fit], labels[e][fit], blocks["hgb"][test],
                                     layout.hgb_iterations[selected])

        for e, (selected, prediction) in zip(names, map(hgb_outer, names)):
            primary[e][HGB_ARM][test] = prediction
            records[HGB_ARM].append({"fold": fold, "endpoint": e, "selected": selected, "final": selected,
                                     "fallback": False, "rejected": 0})
        tick("outer", fold, None, HGB_ARM)
        del pcs, static, blocks, designs
    require(done == total, "progress_budget_mismatch")
    return {"names": names, "primary": primary, "shared_c": shared, "records": records,
            "sensitivity_complete": sensitivity_complete}


# Aggregation, mirroring bench.summarize for any arm tuple

def _endpoint_checks(y: np.ndarray, mask: np.ndarray, folds: np.ndarray) -> None:
    require(y.shape == mask.shape == folds.shape and bool(np.isin(y[mask], (0, 1)).all()), "endpoint_shape_invalid")
    for fold in range(OUTER_FOLDS):
        require(set(np.unique(y[mask & (folds == fold)]).tolist()) == {0, 1}, "endpoint_fold_class_missing")
    require(all(int(np.sum(mask & (y == value))) >= 20 for value in (0, 1)), "endpoint_class_count_below_20")


def _macro_block(subset: Sequence[str], arms: Sequence[str], points, draws, family: Sequence[str]) -> dict[str, Any]:
    macro_draws = {a: np.mean(np.stack([draws[e][a] for e in subset]), axis=0) for a in arms}
    common = np.logical_and.reduce([np.isfinite(macro_draws[a]) for a in arms])
    require(int(common.sum()) >= bench.MINIMUM_VALID_DRAWS, "macro_shared_draws_below_900")
    macro_points = {a: float(np.mean([points[e][a] for e in subset])) for a in arms}
    ref = arms[0]
    others = tuple(arms[1:])
    family = tuple(a for a in family if a in arms)
    def lower(arm, size):
        return float(np.percentile((macro_draws[ref] - macro_draws[arm])[common], 100 * FAMILY_ALPHA / size))
    return {
        "endpoint_count": len(subset),
        "arms": {a: bench._metric(macro_points[a], macro_draws[a][common]) for a in arms},
        "paired_differences": {a: bench._metric(macro_points[ref] - macro_points[a],
                                                 (macro_draws[ref] - macro_draws[a])[common], True) for a in others},
        "primary_family_one_sided_bonferroni_lower": {a: lower(a, len(PRIMARY_FAMILY)) for a in family},
        "supplementary_all_arm_one_sided_bonferroni_lower": {a: lower(a, len(others)) for a in others},
    }


def summarize_extended(predictions, labels, observed, folds, counts, endpoint_names, arms, *,
                       auc_fn: Callable[..., float], draws_fn: Callable[..., np.ndarray],
                       secondary_excluded: Sequence[str] = SECONDARY_EXCLUDED) -> dict[str, Any]:
    """Absolute and paired AUROC for any arm tuple on the shared F1 draws.

    For F1's 14 arms and five comparators this reproduces bench.summarize
    exactly. The reference arm is always BRAN combined.
    """
    names = tuple(endpoint_names); folds = np.asarray(folds); arms = tuple(arms)
    bench.validate_bootstrap_counts(folds, counts)
    require(len(names) == bench.ENDPOINTS and len(set(names)) == bench.ENDPOINTS
            and set(predictions) == set(labels) == set(observed) == set(names), "metric_endpoint_schema_invalid")
    require(len(arms) >= 2 and arms[0] == REFERENCE and len(set(arms)) == len(arms), "metric_arm_schema_invalid")
    require(set(secondary_excluded) <= set(names), "secondary_endpoint_unknown")
    points: dict[str, dict[str, float]] = {}; draws: dict[str, dict[str, np.ndarray]] = {}
    endpoints: dict[str, Any] = {}
    for e in names:
        y, mask = np.asarray(labels[e]), np.asarray(observed[e], bool)
        _endpoint_checks(y, mask, folds)
        require(set(arms) <= set(predictions[e]), "metric_arm_missing")
        points[e], draws[e] = {}, {}
        for a in arms:
            p = np.asarray(predictions[e][a], float)
            require(p.shape == folds.shape and np.isfinite(p[mask]).all()
                    and bool(np.all((p[mask] >= 0) & (p[mask] <= 1))), "prediction_support_invalid")
            points[e][a] = float(auc_fn(y, p, mask, folds))
            draws[e][a] = np.asarray(draws_fn(y, p, mask, folds, counts), float)
            require(draws[e][a].shape == (bench.BOOTSTRAP_DRAWS,), "bootstrap_metric_shape_invalid")
        common = np.logical_and.reduce([np.isfinite(draws[e][a]) for a in arms])
        require(int(common.sum()) >= bench.MINIMUM_VALID_DRAWS, "endpoint_shared_draws_below_900")
        for a in arms:
            draws[e][a][~common] = np.nan
        endpoints[e] = {"arms": {a: bench._metric(points[e][a], draws[e][a]) for a in arms},
                        "paired_differences": {a: bench._metric(points[e][REFERENCE] - points[e][a],
                                                                 draws[e][REFERENCE] - draws[e][a], True)
                                               for a in arms[1:]}}
    secondary = tuple(e for e in names if e not in set(secondary_excluded))
    return {"arms": list(arms), "endpoints": endpoints,
            "macro": _macro_block(names, arms, points, draws, PRIMARY_FAMILY),
            "macro_secondary": {**_macro_block(secondary, arms, points, draws, PRIMARY_FAMILY),
                                "excluded_endpoints": list(secondary_excluded)},
            "primary_family": {"comparators": list(PRIMARY_FAMILY), "one_sided_bonferroni_alpha": FAMILY_ALPHA,
                               "automatic_superiority_flag": False},
            "supplementary_family": {"comparators": list(arms[1:]), "one_sided_bonferroni_alpha": FAMILY_ALPHA,
                                     "status": "supplementary_not_prespecified_in_F1"},
            "endpoint_evidence": "exploratory_marginal_not_multiplicity_adjusted"}


def assert_f1_equivalence(extended: Mapping[str, Any], f1_style: Mapping[str, Any]) -> None:
    """The extended summary must reproduce bench.summarize on F1's arms."""
    def close(a, b):
        return abs(float(a) - float(b)) <= 1e-12
    for e, row in f1_style["endpoints"].items():
        for a, metric in row["arms"].items():
            other = extended["endpoints"][e]["arms"][a]
            require(close(metric["auroc"], other["auroc"]) and all(close(x, y) for x, y in zip(metric["ci95"], other["ci95"])),
                    "f1_equivalence_endpoint_failed")
        for a, metric in row["paired_differences"].items():
            other = extended["endpoints"][e]["paired_differences"][a]
            require(close(metric["delta"], other["delta"]) and all(close(x, y) for x, y in zip(metric["ci95"], other["ci95"])),
                    "f1_equivalence_paired_failed")
    for a, metric in f1_style["macro"]["arms"].items():
        other = extended["macro"]["arms"][a]
        require(close(metric["auroc"], other["auroc"]) and all(close(x, y) for x, y in zip(metric["ci95"], other["ci95"])),
                "f1_equivalence_macro_failed")
    for a, value in f1_style["primary_family"]["one_sided_bonferroni_lower"].items():
        require(close(value, extended["macro"]["primary_family_one_sided_bonferroni_lower"][a]),
                "f1_equivalence_family_failed")


# Selection diagnostics, counts floored at 20

def floored(count: int) -> int | str:
    count = int(count)
    require(count >= 0, "count_invalid")
    return count if count >= COUNT_FLOOR else f"<{COUNT_FLOOR}"


def _technical(count: int) -> dict[str, Any]:
    return {"any": bool(count > 0), "count": floored(count)}


def selection_summary(records: Mapping[str, list], layout: Layout, names: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    cells = OUTER_FOLDS * len(names)
    for arm in all_arms(layout):
        rows = records[arm]
        require(len(rows) == cells, "selection_record_count_invalid")
        if arm == HGB_ARM:
            values = np.asarray([layout.hgb_iterations[r["final"]] for r in rows], float)
            last = len(layout.hgb_iterations) - 1
            out[arm] = {"parameter": "boosting_iterations",
                        "grid": list(layout.hgb_iterations),
                        "median": float(np.median(values)), "q25": float(np.percentile(values, 25)),
                        "q75": float(np.percentile(values, 75)),
                        "min": float(values.min()), "max": float(values.max()),
                        "lower_edge_cells": _technical(sum(r["final"] == 0 for r in rows)),
                        "upper_edge_cells": _technical(sum(r["final"] == last for r in rows))}
            continue
        grid = tuple(layout.c_grid)
        values = np.log10(np.asarray([grid[r["final"]] for r in rows], float))
        last = len(grid) - 1
        out[arm] = {"parameter": "log10_C", "grid_log10": [float(np.log10(c)) for c in grid],
                    "median": float(np.median(values)), "q25": float(np.percentile(values, 25)),
                    "q75": float(np.percentile(values, 75)), "min": float(values.min()), "max": float(values.max()),
                    "lower_edge_cells": _technical(sum(r["final"] == 0 for r in rows)),
                    "upper_edge_cells": _technical(sum(r["final"] == last for r in rows)),
                    "refit_fallback_cells": _technical(sum(r["fallback"] for r in rows)),
                    "nonconverged_inner_candidates": _technical(sum(r["rejected"] for r in rows))}
    return out


# Full aggregate

def build_results(fitted: Mapping[str, Any], context: Mapping[str, Any], binding: Mapping[str, Any],
                  counts: np.ndarray, auc_fn: Callable[..., float], draws_fn: Callable[..., np.ndarray],
                  layout: Layout = PRODUCTION, progress: Callable[[dict], None] | None = None) -> dict[str, Any]:
    names = tuple(binding["endpoint_names"])
    require(tuple(fitted["names"]) == names, "fitted_endpoint_order_changed")
    labels, matched, folds = context["labels"], context["matched_support"], context["folds"]
    def stage(label):
        if progress is not None:
            progress({"stage": label})

    def block(predictions, arms):
        f1_predictions = {e: {a: predictions[e][a] for a in F1_ARMS} for e in names}
        f1_style = bench.summarize(f1_predictions, labels, matched, folds, counts, names,
                                   auc_fn=auc_fn, bootstrap_auc_fn=draws_fn)
        bench.validate_result(f1_style, names)
        extended = summarize_extended(predictions, labels, matched, folds, counts, names, arms,
                                      auc_fn=auc_fn, draws_fn=draws_fn)
        assert_f1_equivalence(extended, f1_style)
        return {"f1_arm_result": f1_style, "extended": extended}

    stage("aggregate_primary")
    primary = block(fitted["primary"], all_arms(layout))
    stage("aggregate_shared_c")
    if fitted["sensitivity_complete"]:
        sensitivity = {"status": "completed", "shared_c_source_arm": SHARED_C_SOURCE,
                       **block(fitted["shared_c"], logistic_arms(layout))}
    else:
        sensitivity = {"status": "withheld_refit_nonconvergence", "shared_c_source_arm": SHARED_C_SOURCE}
    result = {"schema": SCHEMA, "arms": list(all_arms(layout)), "logistic_arms": list(logistic_arms(layout)),
              "reference_arm": REFERENCE, "primary": primary, "shared_c_sensitivity": sensitivity,
              "selection": selection_summary(fitted["records"], layout, names),
              "patient_level_output_emitted": False, "bootstrap_draws_emitted": False,
              "predictions_emitted": False}
    validate_results(result, names, layout)
    return result


def _metric_ok(metric, absolute: bool) -> bool:
    key = "auroc" if absolute else "delta"
    low, high = (0.0, 1.0) if absolute else (-1.0, 1.0)
    return (type(metric) is dict and set(metric) == {key, "ci95"} and math.isfinite(metric[key])
            and low <= metric[key] <= high and isinstance(metric["ci95"], list) and len(metric["ci95"]) == 2
            and all(math.isfinite(x) and low <= x <= high for x in metric["ci95"])
            and metric["ci95"][0] <= metric["ci95"][1])


def validate_extended(extended: Mapping[str, Any], names: Sequence[str], arms: Sequence[str]) -> None:
    arms = tuple(arms)
    require(type(extended) is dict and extended["arms"] == list(arms) and set(extended["endpoints"]) == set(names),
            "extended_schema_invalid")
    rows = list(extended["endpoints"].values()) + [extended["macro"], extended["macro_secondary"]]
    for row in rows:
        require(set(row["arms"]) == set(arms) and set(row["paired_differences"]) == set(arms[1:]), "extended_row_invalid")
        require(all(_metric_ok(m, True) for m in row["arms"].values())
                and all(_metric_ok(m, False) for m in row["paired_differences"].values()), "extended_metric_invalid")
        for a, m in row["paired_differences"].items():
            require(abs(m["delta"] - (row["arms"][arms[0]]["auroc"] - row["arms"][a]["auroc"])) < 1e-12,
                    "extended_delta_inconsistent")
    for key in ("macro", "macro_secondary"):
        block = extended[key]
        require(set(block["primary_family_one_sided_bonferroni_lower"]) == set(PRIMARY_FAMILY) & set(arms)
                and set(block["supplementary_all_arm_one_sided_bonferroni_lower"]) == set(arms[1:])
                and all(math.isfinite(v) and -1 <= v <= 1 for v in block["primary_family_one_sided_bonferroni_lower"].values())
                and all(math.isfinite(v) and -1 <= v <= 1 for v in block["supplementary_all_arm_one_sided_bonferroni_lower"].values()),
                "extended_family_invalid")
    require(extended["macro"]["endpoint_count"] == len(names)
            and extended["macro_secondary"]["endpoint_count"] == len(names) - len(SECONDARY_EXCLUDED), "macro_count_invalid")


def validate_results(result: Mapping[str, Any], names: Sequence[str], layout: Layout = PRODUCTION) -> None:
    require(type(result) is dict and result.get("schema") == SCHEMA and result["arms"] == list(all_arms(layout))
            and result["reference_arm"] == REFERENCE and result["patient_level_output_emitted"] is False
            and result["bootstrap_draws_emitted"] is False and result["predictions_emitted"] is False,
            "result_schema_invalid")
    bench.validate_result(result["primary"]["f1_arm_result"], names)
    validate_extended(result["primary"]["extended"], names, all_arms(layout))
    sensitivity = result["shared_c_sensitivity"]
    require(sensitivity["status"] in ("completed", "withheld_refit_nonconvergence"), "sensitivity_status_invalid")
    if sensitivity["status"] == "completed":
        bench.validate_result(sensitivity["f1_arm_result"], names)
        validate_extended(sensitivity["extended"], names, logistic_arms(layout))
    require(set(result["selection"]) == set(all_arms(layout)), "selection_schema_invalid")
    for row in result["selection"].values():
        for key in ("lower_edge_cells", "upper_edge_cells"):
            count = row[key]["count"]
            require(count == f"<{COUNT_FLOOR}" or (type(count) is int and count >= COUNT_FLOOR), "count_floor_violated")
