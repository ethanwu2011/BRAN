"""Kernel for the BRAN native heads versus foundation-model readouts analysis.

The kernel performs no file, network or checkpoint I/O. It receives arrays
from the F1 adapter or a synthetic fixture and returns
aggregate metrics only. Predictions, fitted models and bootstrap draws stay
inside the process.

Three readout families are scored on F1's matched support with F1's
fold-size-weighted AUROC and F1's shared within-fold participant bootstrap.

- Tuned logistic arms are refit with the tuned benchmark's own primitives in
  the same order and with the same arguments as tb_kernel._fit_all. Their
  values must equal the sealed tuned aggregate exactly before anything new
  is reported.
- BRAN native heads come from nvf_native and are never refit.
- MLP probes come from nvf_mlp with nested selection over the same
  inner folds and the same mean inner log-loss rule.

Amendment 1 (AMENDMENT_1_GROUPS.md, written before attempt 2) adds the
tuned BRAN clinical state, Labrador clinical + age, the three dimension-matched
PCA-64 + clinical + age foundation-model arms, the native clinical-route head,
condition-group macros for every arm and a labeled secondary family of paired
contrasts with a Holm adjustment across its group-level native contrasts. The
PCA-64 arms are the strongest tuned foundation-model readouts in the sealed
tuned record and have higher point estimates than the tuned BRAN combined state
there, with paired intervals that include zero, so they are
refit and replayed exactly like the other tuned arms. The native combined
heads are compared with every foundation-model readout refit here. The
existing families, their comparators and their Bonferroni bounds are
unchanged, and every new contrast uses the same shared draws.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import bran_information_matched_fm_v2 as bench
import nvf_groups
import nvf_mlp
import nvf_native
import tb_kernel as kernel

require = kernel.require
SCHEMA = "bran-native-vs-fm-results-v2"
REFERENCE_ABSOLUTE = "bran_combined_state"
# Amendment 1 added bran_clinical_state, labrador_clinical_age and the three
# foundation-model PCA-64 + clinical + age arms. All are arms of the sealed
# tuned run, so the exact replay covers them like every other refit arm. The
# PCA arms keep their production names here. Under a smaller synthetic layout
# kernel_arm maps them to that layout's lower PCA dimension.
PCA_DIM = kernel.PRODUCTION.pca_dims[1]
FM_PCA_ARMS = tuple(f"{b}_pca{PCA_DIM}_clinical_age" for b in bench.FM_BASES)
FM_PCA_BASE = dict(zip(FM_PCA_ARMS, bench.FM_BASES))
LOGISTIC_ARMS = (("bran_combined_state", "bran_clinical_state", "bran_retinal_state") + tuple(bench.FM_AGE_ARMS)
                 + tuple(bench.FM_CLINICAL_AGE_ARMS)
                 + ("labrador_clinical_age", "labrador_clinical_retinal_age", "raw_clinical_age") + FM_PCA_ARMS)
REFIT_ARMS = frozenset(kernel.F1_ARMS) | frozenset(FM_PCA_ARMS)


def kernel_arm(arm: str, layout: kernel.Layout) -> str:
    """The tuned kernel's name for an arm under a layout. Identical to the arm in production."""
    if arm in FM_PCA_BASE:
        return f"{FM_PCA_BASE[arm]}_pca{layout.pca_dims[1]}_clinical_age"
    return arm


require(set(FM_PCA_ARMS) <= set(kernel.pca_arms(kernel.PRODUCTION)) and set(LOGISTIC_ARMS) <= REFIT_ARMS
        and all(kernel_arm(a, kernel.PRODUCTION) == a for a in LOGISTIC_ARMS), "logistic_arm_registry_invalid")
NATIVE = nvf_native.NATIVE
NATIVE_CLINICAL = nvf_native.NATIVE_CLINICAL
NATIVE_RETINAL = nvf_native.NATIVE_RETINAL
NATIVE_ARMS = nvf_native.NATIVE_ARMS
MLP_SOURCES = {
    "mlp_bran_combined_state": "bran_combined_state",
    "mlp_retfound_green_clinical_age": "retfound_green_clinical_age",
    "mlp_visionfm_last4_clinical_age": "visionfm_last4_clinical_age",
    "mlp_dinov3_generic_clinical_age": "dinov3_generic_clinical_age",
    "mlp_labrador_clinical_retinal_age": "labrador_clinical_retinal_age",
}
MLP_ARMS = tuple(MLP_SOURCES)
BRAN_MLP = MLP_ARMS[0]
FM_MLP_ARMS = MLP_ARMS[1:]
ALL_ARMS = LOGISTIC_ARMS + NATIVE_ARMS + MLP_ARMS
READOUT = {**{a: "tuned_logistic" for a in LOGISTIC_ARMS}, **{a: "native_head_no_refit" for a in NATIVE_ARMS},
           **{a: "mlp_one_hidden_layer" for a in MLP_ARMS}}
FAMILIES = {
    "primary_native_minus_tuned_logistic": {
        "reference": NATIVE, "comparators": tuple(kernel.PRIMARY_FAMILY), "status": "prespecified_primary"},
    "secondary_native_minus_fm_mlp": {
        "reference": NATIVE, "comparators": FM_MLP_ARMS, "status": "prespecified_secondary"},
    "secondary_bran_mlp_minus_fm_mlp": {
        "reference": BRAN_MLP, "comparators": FM_MLP_ARMS, "status": "prespecified_secondary"},
    "eye_alone_bran_retinal_minus_fm_age": {
        "reference": "bran_retinal_state", "comparators": tuple(bench.FM_AGE_ARMS), "status": "prespecified_eye_alone"},
}
DESCRIPTIVE = {
    "native_minus_refit_logistic_on_bran_combined": (NATIVE, "bran_combined_state"),
    "native_minus_mlp_on_bran_combined": (NATIVE, BRAN_MLP),
    **{f"native_retinal_minus_{a}": (NATIVE_RETINAL, a) for a in bench.FM_AGE_ARMS},
    **{f"mlp_minus_logistic_{source}": (arm, source) for arm, source in MLP_SOURCES.items()},
}
OUTER_FOLDS = kernel.OUTER_FOLDS
INNER_FOLDS = kernel.INNER_FOLDS

# Amendment 1, a labeled secondary family (AMENDMENT_1_GROUPS.md)
AMENDMENT_STATUS = "secondary_amendment_1_before_attempt_2"
GROUP_NAMES = nvf_groups.GROUP_NAMES
DESCRIPTIVE_GROUP_NAMES = nvf_groups.DESCRIPTIVE_GROUP_NAMES
AMENDMENT_NATIVE = {
    "native_combined_minus_native_clinical": (NATIVE, NATIVE_CLINICAL),
    "native_combined_minus_native_retinal": (NATIVE, NATIVE_RETINAL),
    "native_combined_minus_tuned_bran_clinical_state": (NATIVE, "bran_clinical_state"),
    "native_combined_minus_tuned_raw_clinical_age": (NATIVE, "raw_clinical_age"),
}
# Panel A. Native combined heads minus every foundation-model readout refit
# here, with each model's own modality plus age, with the other data source
# concatenated, and the dimension-matched PCA-64 readouts that are the
# strongest tuned foundation-model arms.
PANEL_A_COMPARATORS = (tuple(bench.FM_AGE_ARMS) + ("labrador_clinical_age",) + tuple(bench.FM_CLINICAL_AGE_ARMS)
                       + ("labrador_clinical_retinal_age",) + FM_PCA_ARMS)
AMENDMENT_PANEL_A = {f"native_combined_minus_{arm}": (NATIVE, arm) for arm in PANEL_A_COMPARATORS}
PANEL_A_ALPHA = kernel.FAMILY_ALPHA
AMENDMENT_FM = {name: pair for base in bench.FM_BASES for name, pair in (
    (f"{base}_both_minus_clinical_only", (f"{base}_clinical_age", "raw_clinical_age")),
    (f"{base}_both_minus_eye_only", (f"{base}_clinical_age", f"{base}_age")),
    (f"{base}_pca{PCA_DIM}_both_minus_clinical_only", (f"{base}_pca{PCA_DIM}_clinical_age", "raw_clinical_age")),
    (f"{base}_pca{PCA_DIM}_both_minus_eye_only", (f"{base}_pca{PCA_DIM}_clinical_age", f"{base}_age")))}
AMENDMENT_FM["labrador_both_minus_labrador_only"] = ("labrador_clinical_retinal_age", "labrador_clinical_age")
AMENDMENT_CONTRASTS = {**AMENDMENT_NATIVE, **AMENDMENT_PANEL_A, **AMENDMENT_FM}
AMENDMENT_KIND = {**{name: "native_combined_route" for name in AMENDMENT_NATIVE},
                  **{name: "native_combined_minus_foundation_model_readout" for name in AMENDMENT_PANEL_A},
                  **{name: ("foundation_model_pca64_both_minus_one_modality_tuned_logistic" if pair[0] in FM_PCA_BASE
                            else "labrador_both_minus_own_modality_tuned_logistic" if pair[0].startswith("labrador")
                            else "foundation_model_both_minus_one_modality_tuned_logistic")
                     for name, pair in AMENDMENT_FM.items()}}
AMENDMENT_MACROS = ("macro", "macro_secondary") + GROUP_NAMES + DESCRIPTIVE_GROUP_NAMES
HOLM_FAMILY = tuple((contrast, group) for contrast in AMENDMENT_NATIVE for group in GROUP_NAMES)
HOLM_ALPHA = kernel.FAMILY_ALPHA
P_VALUE_RULE = "(1 + shared macro paired draws at or below zero) / (1 + shared valid draws), H1 reference above comparator"
PANEL_A_BOUND_RULE = ("percentile 100 alpha / 11 of the shared macro paired draws, one-sided Bonferroni over the 11 "
                      "panel A comparators, supplementary and not replacing the primary family")
require(all(a in ALL_ARMS for pair in AMENDMENT_CONTRASTS.values() for a in pair)
        and len(AMENDMENT_CONTRASTS) == len(AMENDMENT_NATIVE) + len(AMENDMENT_PANEL_A) + len(AMENDMENT_FM)
        and len(PANEL_A_COMPARATORS) == 11 and set(AMENDMENT_KIND) == set(AMENDMENT_CONTRASTS)
        and not set(AMENDMENT_CONTRASTS) & (set(DESCRIPTIVE) | set(FAMILIES)), "amendment_definition_invalid")


def canonical(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def _context_arrays(context, names):
    folds = np.asarray(context["folds"])
    labels = {e: np.asarray(context["labels"][e]) for e in names}
    matched = {e: np.asarray(context["matched_support"][e], bool) for e in names}
    return folds, labels, matched


# Tuned logistic refit for a subset of F1 arms, mirroring tb_kernel._fit_all

def fit_logistic_subset(context: Mapping[str, Any], binding: Mapping[str, Any], arms: Sequence[str] = LOGISTIC_ARMS,
                        layout: kernel.Layout = kernel.PRODUCTION, progress: Callable[[dict], None] | None = None,
                        workers: int = kernel.WORKERS) -> dict[str, Any]:
    """Per-arm tuned logistic predictions for the requested F1 and PCA-64 arms.

    Inner losses, selection, refit and the fallback rule are tb_kernel's own
    functions called with the same rows, labels, designs and grid as
    tb_kernel._fit_all. PCA arms are built as there, with extract_blocks,
    pca_scores at the larger PCA dimension on the benchmark rows of each
    inner and outer training split and arm_matrix, which keeps the first
    lower-dimension axes. Gradient boosting, the other PCA arms and the
    shared-C sensitivity are not needed here and are not run.
    """
    kernel.validate_layout(layout)
    arms = tuple(arms)
    require(len(arms) >= 1 and len(set(arms)) == len(arms) and set(arms) <= REFIT_ARMS, "logistic_arms_invalid")
    require(workers in (1, 2), "worker_count_invalid")
    names = bench.validate_runtime_context(context, binding)
    with kernel.convergence_recorder(), threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        def wide_map(fn, items):
            return pool.map(fn, items) if workers == 2 else map(fn, items)
        return _fit_logistic(context, names, arms, layout, progress, wide_map)


def pca_subset(blocks: Mapping[str, Any], rows: np.ndarray, layout: kernel.Layout,
               reps: Sequence[str]) -> dict[str, np.ndarray]:
    """tb_kernel.pca_bank for the named representations only.

    Each entry is tb_kernel.pca_scores on the same block, rows and larger PCA
    dimension that pca_bank uses, in the calling thread as pca_bank runs in
    _fit_all, so the scores are identical to pca_bank's.
    """
    top = layout.pca_dims[0]
    return {rep: kernel.pca_scores(blocks["reps"][rep], rows, top) for rep in reps}


def _fit_logistic(context, names, arms, layout, progress, wide_map) -> dict[str, Any]:
    folds, labels, matched = _context_arrays(context, names)
    n = len(folds)
    population = np.logical_or.reduce([matched[e] for e in names])
    reps = tuple(dict.fromkeys(FM_PCA_BASE[a] for a in arms if a in FM_PCA_BASE))
    grid = tuple(layout.c_grid)
    predictions = {e: {a: np.full(n, np.nan) for a in arms} for e in names}
    records: dict[str, list] = {a: [] for a in arms}
    total = kernel.OUTER_FOLDS * (kernel.INNER_FOLDS + 1) * len(arms); done = 0

    def tick(stage, fold, split, arm):
        nonlocal done
        done += 1
        if progress is not None:
            progress({"stage": stage, "fold": fold, "split": split, "arm": arm, "done": done, "total": total})

    for fold in range(kernel.OUTER_FOLDS):
        designs = context["design_factory"](fold)
        bench._validate_fold_designs(designs, n)
        blocks = kernel.extract_blocks(designs, layout, n)
        static = {a: np.asarray(designs[a], float) for a in arms if a not in FM_PCA_BASE}
        train = folds != fold; test = np.flatnonzero(folds == fold)
        inner = np.asarray(context["inner_folds"][fold])
        inner_full = np.full(n, -1); inner_full[train] = inner
        losses = {a: {e: np.full((kernel.INNER_FOLDS, len(grid)), np.nan) for e in names} for a in arms}
        for split in range(kernel.INNER_FOLDS):
            fit_split = train & (inner_full != split); val_split = inner_full == split
            rows = {}
            for e in names:
                rows[e] = (fit_split & matched[e], val_split & matched[e])
                kernel._support(labels[e], *rows[e])
            pcs = pca_subset(blocks, population & fit_split, layout, reps)
            for arm in arms:
                x = kernel.arm_matrix(kernel_arm(arm, layout), static, blocks, pcs, layout)

                def inner_job(e, x=x):
                    fit, val = rows[e]
                    return kernel.logistic_path_losses(x[fit], labels[e][fit], x[val], labels[e][val], grid)

                for e, value in zip(names, kernel._mapper_for(x, wide_map)(inner_job, names)):
                    losses[arm][e][split] = value
                tick("logistic_inner", fold, split, arm)
            del pcs
        pcs = pca_subset(blocks, population & train, layout, reps)
        for arm in arms:
            x = kernel.arm_matrix(kernel_arm(arm, layout), static, blocks, pcs, layout)

            def job(e, arm=arm, x=x):
                fit = train & matched[e]
                selected, eligible = kernel.select_index(losses[arm][e])
                final, prediction, fallback = kernel.refit_with_fallback(x[fit], labels[e][fit], x[test],
                                                                         selected, eligible, grid)
                return {"fold": fold, "endpoint": e, "selected": selected, "final": final,
                        "fallback": bool(fallback), "rejected": int((~eligible).sum())}, prediction

            for e, (record, prediction) in zip(names, kernel._mapper_for(x, wide_map)(job, names)):
                predictions[e][arm][test] = prediction
                records[arm].append(record)
            tick("logistic_outer", fold, None, arm)
        del pcs, static, blocks, designs
    require(done == total, "progress_budget_mismatch")
    return {"names": names, "arms": arms, "predictions": predictions, "records": records}


def logistic_selection_rows(records: Mapping[str, list], arms: Sequence[str], layout: kernel.Layout,
                            names: Sequence[str]) -> dict[str, Any]:
    """The log10 C rows of tb_kernel.selection_summary for a subset of arms."""
    out: dict[str, Any] = {}
    cells = kernel.OUTER_FOLDS * len(names)
    grid = tuple(layout.c_grid)
    for arm in arms:
        rows = records[arm]
        require(len(rows) == cells, "selection_record_count_invalid")
        values = np.log10(np.asarray([grid[r["final"]] for r in rows], float))
        last = len(grid) - 1
        out[arm] = {"parameter": "log10_C", "grid_log10": [float(np.log10(c)) for c in grid],
                    "median": float(np.median(values)), "q25": float(np.percentile(values, 25)),
                    "q75": float(np.percentile(values, 75)), "min": float(values.min()), "max": float(values.max()),
                    "lower_edge_cells": kernel._technical(sum(r["final"] == 0 for r in rows)),
                    "upper_edge_cells": kernel._technical(sum(r["final"] == last for r in rows)),
                    "refit_fallback_cells": kernel._technical(sum(r["fallback"] for r in rows)),
                    "nonconverged_inner_candidates": kernel._technical(sum(r["rejected"] for r in rows))}
    return out


def replay_tuned(fitted: Mapping[str, Any], context, binding, counts, auc_fn, draws_fn,
                 sealed_results: Mapping[str, Any], layout: kernel.Layout = kernel.PRODUCTION) -> dict[str, Any]:
    """Score the refit arms with tb_kernel.summarize_extended and require equality
    with the sealed tuned aggregate for every replayed number."""
    names = tuple(binding["endpoint_names"])
    arms = tuple(fitted["arms"])
    require(arms[0] == kernel.REFERENCE and set(kernel.PRIMARY_FAMILY) <= set(arms), "replay_arms_invalid")
    folds, labels, matched = _context_arrays(context, names)
    mine = canonical(kernel.summarize_extended(fitted["predictions"], labels, matched, folds, counts, names, arms,
                                               auc_fn=auc_fn, draws_fn=draws_fn))
    sealed = canonical(sealed_results)
    ext = sealed["primary"]["extended"]
    # The sealed record names a PCA arm by its own layout. In production the names are identical.
    tb = {a: kernel_arm(a, layout) for a in arms}
    require(all(tb[a] in ext["macro"]["arms"] and tb[a] in sealed["selection"] for a in arms), "tuned_replay_mismatch")
    ok = True
    for block in ("macro", "macro_secondary"):
        ok &= mine[block]["endpoint_count"] == ext[block]["endpoint_count"]
        ok &= all(mine[block]["arms"][a] == ext[block]["arms"][tb[a]] for a in arms)
        ok &= all(mine[block]["paired_differences"][a] == ext[block]["paired_differences"][tb[a]] for a in arms[1:])
        ok &= mine[block]["primary_family_one_sided_bonferroni_lower"] == ext[block]["primary_family_one_sided_bonferroni_lower"]
    for e in names:
        ok &= all(mine["endpoints"][e]["arms"][a] == ext["endpoints"][e]["arms"][tb[a]] for a in arms)
        ok &= all(mine["endpoints"][e]["paired_differences"][a] == ext["endpoints"][e]["paired_differences"][tb[a]]
                  for a in arms[1:])
    selection = canonical(logistic_selection_rows(fitted["records"], arms, layout, names))
    ok &= all(selection[a] == sealed["selection"][tb[a]] for a in arms)
    require(bool(ok), "tuned_replay_mismatch")
    return {"status": "exact_replay", "arms": list(arms),
            "compared": "endpoint and macro AUROC with intervals, paired differences against BRAN combined, "
                        "the five-comparator family bounds, the 20-endpoint macro and the selected-C summaries "
                        "of every refit arm, including the three PCA-64 + clinical + age arms",
            "macro_auroc": {a: mine["macro"]["arms"][a]["auroc"] for a in arms},
            "selection": selection}


# Nested MLP probes

def fit_mlp_arms(context: Mapping[str, Any], binding: Mapping[str, Any], arms: Sequence[str] = MLP_ARMS,
                 spec: nvf_mlp.MlpSpec = nvf_mlp.PRODUCTION, progress: Callable[[dict], None] | None = None,
                 workers: int = 2) -> dict[str, Any]:
    """Nested MLP probes on the F1 designs. Never serialize the return value.

    Each job is single threaded and at most two run at once. Every job is
    independent and keyed, so results do not depend on scheduling.
    """
    nvf_mlp.validate_spec(spec)
    arms = tuple(arms)
    require(len(arms) >= 1 and len(set(arms)) == len(arms) and set(arms) <= set(MLP_SOURCES), "mlp_arms_invalid")
    require(workers in (1, 2), "worker_count_invalid")
    names = bench.validate_runtime_context(context, binding)
    with threadpool_limits(limits=1), nvf_mlp.torch_threads(1), ThreadPoolExecutor(max_workers=workers) as pool:
        mapper = pool.map if workers == 2 else map
        return _fit_mlp(context, names, arms, spec, progress, mapper)


def _fit_mlp(context, names, arms, spec, progress, mapper) -> dict[str, Any]:
    folds, labels, matched = _context_arrays(context, names)
    n = len(folds)
    population = np.logical_or.reduce([matched[e] for e in names])
    y_all = np.column_stack([np.where(matched[e], labels[e], 0.0) for e in names]).astype(float)
    s_all = np.column_stack([matched[e] for e in names])
    configs = spec.configs; per_width = len(spec.alphas)
    code = {arm: MLP_ARMS.index(arm) for arm in arms}
    predictions = {e: {a: np.full(n, np.nan) for a in arms} for e in names}
    records: dict[str, list] = {a: [] for a in arms}
    lanes = {a: {"inner_lanes": 0, "diverged_lanes": 0, "capped_lanes": 0} for a in arms}
    total = kernel.OUTER_FOLDS * (kernel.INNER_FOLDS * len(spec.widths) * len(arms) + len(arms)); done = 0

    def tick(stage, fold, split, arm):
        nonlocal done
        done += 1
        if progress is not None:
            progress({"stage": stage, "fold": fold, "split": split, "arm": arm, "done": done, "total": total})

    for fold in range(kernel.OUTER_FOLDS):
        designs = context["design_factory"](fold)
        bench._validate_fold_designs(designs, n)
        mats = {arm: np.asarray(designs[MLP_SOURCES[arm]], float) for arm in arms}
        train = folds != fold; test = np.flatnonzero(folds == fold)
        inner = np.asarray(context["inner_folds"][fold])
        inner_full = np.full(n, -1); inner_full[train] = inner
        for split in range(kernel.INNER_FOLDS):
            for e in names:
                kernel._support(labels[e], train & (inner_full != split) & matched[e], (inner_full == split) & matched[e])

        def endpoint_keys(arm, width):
            return [(spec.seed, code[arm], fold, width, j) for j in range(len(names))]

        def inner_job(job):
            arm, split, width = job
            fit = population & train & (inner_full != split)
            val = population & (inner_full == split)
            x = mats[arm]
            scaler = StandardScaler().fit(x[fit])
            return nvf_mlp.inner_run(scaler.transform(x[fit]), y_all[fit], s_all[fit],
                                     scaler.transform(x[val]), y_all[val], s_all[val], width,
                                     endpoint_keys(arm, width), (spec.seed, code[arm], fold, split, width), spec)

        jobs = [(arm, split, width) for arm in arms for split in range(kernel.INNER_FOLDS) for width in spec.widths]
        results = {}
        for job, value in zip(jobs, mapper(inner_job, jobs)):
            results[job] = value
            tick("mlp_inner", fold, job[1], job[0])
        choice: dict[tuple[str, int], tuple[int, int, int]] = {}
        for arm in arms:
            for j, e in enumerate(names):
                losses = np.full((kernel.INNER_FOLDS, len(configs)), np.nan)
                epochs = np.zeros((kernel.INNER_FOLDS, len(configs)), int)
                for split in range(kernel.INNER_FOLDS):
                    for w, width in enumerate(spec.widths):
                        value = results[(arm, split, width)]
                        losses[split, w * per_width:(w + 1) * per_width] = value["losses"][j]
                        epochs[split, w * per_width:(w + 1) * per_width] = value["epochs"][j]
                index, eligible = kernel.select_index(losses)
                star = int(np.median(epochs[:, index]))
                require(star >= 1 and star == float(np.median(epochs[:, index])), "mlp_epoch_choice_invalid")
                choice[(arm, j)] = (index, star, int((~eligible).sum()))
            for split in range(kernel.INNER_FOLDS):
                for width in spec.widths:
                    value = results[(arm, split, width)]
                    lanes[arm]["inner_lanes"] += int(value["losses"].size)
                    lanes[arm]["diverged_lanes"] += int(value["diverged"].sum())
                    lanes[arm]["capped_lanes"] += int(value["capped"].sum())

        def refit_job(job):
            arm, width = job
            members = [j for j in range(len(names)) if configs[choice[(arm, j)][0]][0] == width]
            rows = population & train
            x = mats[arm]
            scaler = StandardScaler().fit(x[rows])
            out = nvf_mlp.refit_run(scaler.transform(x[rows]), y_all[rows], s_all[rows], scaler.transform(x[test]),
                                    width, members, [configs[choice[(arm, j)][0]][1] for j in members],
                                    [endpoint_keys(arm, width)[j] for j in members],
                                    [choice[(arm, j)][1] for j in members],
                                    (spec.seed, code[arm], fold, kernel.INNER_FOLDS, width), spec)
            return members, out

        refits = [(arm, width) for arm in arms for width in spec.widths
                  if any(configs[choice[(arm, j)][0]][0] == width for j in range(len(names)))]
        for (arm, width), (members, out) in zip(refits, mapper(refit_job, refits)):
            for k, j in enumerate(members):
                predictions[names[j]][arm][test] = out[:, k]
        for arm in arms:
            for j, e in enumerate(names):
                index, star, rejected = choice[(arm, j)]
                records[arm].append({"fold": fold, "endpoint": e, "config": index, "epochs": star, "rejected": rejected})
            tick("mlp_outer", fold, None, arm)
        del mats, designs, results
    require(done == total, "progress_budget_mismatch")
    filled = folds < kernel.OUTER_FOLDS
    for e in names:
        for arm in arms:
            require(np.isfinite(predictions[e][arm][filled]).all(), "mlp_prediction_incomplete")
    return {"names": names, "arms": arms, "predictions": predictions, "records": records, "lanes": lanes,
            "spec": spec}


def mlp_selection_summary(fitted: Mapping[str, Any], names: Sequence[str]) -> dict[str, Any]:
    spec: nvf_mlp.MlpSpec = fitted["spec"]
    configs = spec.configs
    cells = kernel.OUTER_FOLDS * len(names)
    out: dict[str, Any] = {}
    for arm in fitted["arms"]:
        rows = fitted["records"][arm]
        require(len(rows) == cells, "mlp_record_count_invalid")
        epochs = np.asarray([r["epochs"] for r in rows], float)
        widths = [configs[r["config"]][0] for r in rows]
        alphas = [configs[r["config"]][1] for r in rows]
        lane = fitted["lanes"][arm]
        out[arm] = {
            "cells": cells,
            "selected_width_cells": {str(w): kernel._technical(sum(x == w for x in widths)) for w in spec.widths},
            "selected_alpha_cells": {f"{a:g}": kernel._technical(sum(x == a for x in alphas)) for a in spec.alphas},
            "epochs_median": float(np.median(epochs)), "epochs_q25": float(np.percentile(epochs, 25)),
            "epochs_q75": float(np.percentile(epochs, 75)), "epochs_min": float(epochs.min()),
            "epochs_max": float(epochs.max()),
            "strongest_penalty_edge_cells": kernel._technical(sum(a == spec.alphas[0] for a in alphas)),
            "weakest_penalty_edge_cells": kernel._technical(sum(a == spec.alphas[-1] for a in alphas)),
            "epoch_cap_cells": kernel._technical(int(np.sum(epochs >= spec.max_epochs))),
            "ineligible_selection_candidates": kernel._technical(sum(r["rejected"] for r in rows)),
            "inner_lanes_total": lane["inner_lanes"],
            "inner_lanes_diverged": kernel._technical(lane["diverged_lanes"]),
            "inner_lanes_at_epoch_cap": kernel._technical(lane["capped_lanes"]),
        }
    return out


# Scoring on one set of shared draws

def score_arms(predictions, labels, observed, folds, counts, names, arms, *, auc_fn, draws_fn):
    """Endpoint points and bootstrap draws for every arm on one counts matrix.

    Same checks and the same common-draw masking as summarize_extended. Draw
    validity must be identical for every arm, which holds when it depends only
    on labels, support and counts. Then every paired contrast below is formed
    on exactly the same resampled participants.
    """
    names = tuple(names); folds = np.asarray(folds); arms = tuple(arms)
    bench.validate_bootstrap_counts(folds, counts)
    require(len(names) == bench.ENDPOINTS and len(set(arms)) == len(arms), "score_schema_invalid")
    points: dict[str, dict[str, float]] = {}; draws: dict[str, dict[str, np.ndarray]] = {}
    for e in names:
        y, mask = np.asarray(labels[e]), np.asarray(observed[e], bool)
        kernel._endpoint_checks(y, mask, folds)
        require(set(arms) <= set(predictions[e]), "metric_arm_missing")
        points[e], draws[e] = {}, {}
        for a in arms:
            p = np.asarray(predictions[e][a], float)
            require(p.shape == folds.shape and np.isfinite(p[mask]).all()
                    and bool(np.all((p[mask] >= 0) & (p[mask] <= 1))), "prediction_support_invalid")
            points[e][a] = float(auc_fn(y, p, mask, folds))
            draws[e][a] = np.asarray(draws_fn(y, p, mask, folds, counts), float)
            require(draws[e][a].shape == (bench.BOOTSTRAP_DRAWS,), "bootstrap_metric_shape_invalid")
        valid = [np.isfinite(draws[e][a]) for a in arms]
        require(all(np.array_equal(valid[0], v) for v in valid), "draw_validity_not_shared")
        require(int(valid[0].sum()) >= bench.MINIMUM_VALID_DRAWS, "endpoint_shared_draws_below_900")
        for a in arms:
            draws[e][a][~valid[0]] = np.nan
    return points, draws


def _family(subset, reference, comparators, points, draws) -> dict[str, Any]:
    block = kernel._macro_block(subset, (reference,) + tuple(comparators), points, draws, kernel.PRIMARY_FAMILY)
    return {"paired_differences": block["paired_differences"],
            "one_sided_bonferroni_lower": block["supplementary_all_arm_one_sided_bonferroni_lower"],
            "_primary_lower": block["primary_family_one_sided_bonferroni_lower"]}


def macro_difference_draws(subset: Sequence[str], reference: str, comparator: str, points, draws):
    """Macro point difference and shared valid macro paired draws.

    The arithmetic is that of tb_kernel._macro_block for a two-arm block, so
    the interval from bench._metric equals the one _macro_block reports.
    """
    macro = {a: np.mean(np.stack([draws[e][a] for e in subset]), axis=0) for a in (reference, comparator)}
    common = np.isfinite(macro[reference]) & np.isfinite(macro[comparator])
    require(int(common.sum()) >= bench.MINIMUM_VALID_DRAWS, "macro_shared_draws_below_900")
    point = (float(np.mean([points[e][reference] for e in subset]))
             - float(np.mean([points[e][comparator] for e in subset])))
    return point, (macro[reference] - macro[comparator])[common]


def one_sided_p(diff: np.ndarray) -> float:
    """Bootstrap p for H0 difference at most zero against H1 difference above zero.

    (1 + draws at or below zero) / (1 + draws), so it is never zero.
    """
    diff = np.asarray(diff, float)
    require(diff.ndim == 1 and diff.size >= bench.MINIMUM_VALID_DRAWS and bool(np.isfinite(diff).all()),
            "p_value_draws_invalid")
    return float((1 + int(np.sum(diff <= 0))) / (1 + diff.size))


def holm(pvalues: Mapping[Any, float], alpha: float = HOLM_ALPHA) -> dict[Any, dict[str, Any]]:
    """Holm step-down over the given hypotheses, ties kept in family order.

    The adjusted p of the hypothesis ranked k is the running maximum of
    min(1, (m - k + 1) p) over ranks 1 to k. A hypothesis is rejected when
    its adjusted p is at most alpha, which is the step-down rule that stops
    at the first p above alpha / (m - k + 1).
    """
    keys = list(pvalues)
    m = len(keys)
    require(m >= 1 and len(set(keys)) == m and all(0 < float(pvalues[k]) <= 1 for k in keys)
            and 0 < alpha < 1, "holm_input_invalid")
    order = sorted(range(m), key=lambda i: (float(pvalues[keys[i]]), i))
    out: dict[Any, dict[str, Any]] = {}
    running = 0.0
    for rank, i in enumerate(order, start=1):
        key = keys[i]
        p = float(pvalues[key])
        running = max(running, min(1.0, (m - rank + 1) * p))
        out[key] = {"p_one_sided": p, "holm_rank": rank, "holm_level": alpha / (m - rank + 1),
                    "p_holm": running, "rejected_at_alpha": bool(running <= alpha)}
    return {key: out[key] for key in keys}


def amendment_results(names: Sequence[str], secondary: Sequence[str], points, draws) -> dict[str, Any]:
    """Amendment 1 contrasts on the 26-endpoint, 20-endpoint, group and descriptive group macros, with Holm."""
    groups = nvf_groups.group_subsets(names)
    descriptive = nvf_groups.descriptive_subsets(names)
    macros = {"macro": tuple(names), "macro_secondary": tuple(secondary), **groups, **descriptive}
    contrasts: dict[str, Any] = {}
    pvalues: dict[tuple[str, str], float] = {}
    bounds: dict[str, dict[str, float]] = {"macro": {}, "macro_secondary": {}}
    family = set(HOLM_FAMILY)
    for name, (ref, comp) in AMENDMENT_CONTRASTS.items():
        row: dict[str, Any] = {"reference": ref, "comparator": comp, "kind": AMENDMENT_KIND[name], "groups": {},
                               "descriptive_groups": {}}
        for key, subset in macros.items():
            point, diff = macro_difference_draws(subset, ref, comp, points, draws)
            metric = bench._metric(point, diff, True)
            if key in groups:
                row["groups"][key] = metric
            elif key in descriptive:
                row["descriptive_groups"][key] = metric
            else:
                row[key] = metric
                if name in AMENDMENT_PANEL_A:
                    bounds[key][name] = float(np.percentile(diff, 100 * PANEL_A_ALPHA / len(PANEL_A_COMPARATORS)))
            if (name, key) in family:
                pvalues[(name, key)] = one_sided_p(diff)
        contrasts[name] = row
    adjusted = holm({key: pvalues[key] for key in HOLM_FAMILY})
    return {
        "status": AMENDMENT_STATUS,
        "document": "AMENDMENT_1_GROUPS.md",
        "condition_groups": {g: list(subset) for g, subset in groups.items()},
        "descriptive_groups": {g: list(subset) for g, subset in descriptive.items()},
        "group_overlap_with_20_endpoint_exclusions": {"cardiometabolic_vascular": list(nvf_groups.OVERLAP)},
        "contrasts": contrasts,
        "holm": {"alpha": HOLM_ALPHA, "family_size": len(HOLM_FAMILY), "alternative": "reference_above_comparator",
                 "p_value": P_VALUE_RULE,
                 "scope": "the four native contrasts on the three condition-group macros",
                 "tests": {c: {g: adjusted[(c, g)] for g in GROUP_NAMES} for c in AMENDMENT_NATIVE}},
        "panel_a": {"reference": NATIVE, "comparators": list(PANEL_A_COMPARATORS),
                    "status": "secondary_marginal_intervals_with_supplementary_bonferroni_bound",
                    "bonferroni": {"alpha": PANEL_A_ALPHA, "family_size": len(PANEL_A_COMPARATORS),
                                   "alternative": "native_combined_above_comparator", "rule": PANEL_A_BOUND_RULE,
                                   "one_sided_lower": bounds}},
        "unadjusted_scope": "26-endpoint and 20-endpoint native route contrasts, every panel A contrast, every "
                            "foundation-model contrast and every descriptive group carry marginal paired 95% "
                            "intervals only. Panel A also carries a supplementary one-sided Bonferroni bound over "
                            "its 11 comparators on the 26-endpoint and 20-endpoint macros",
    }


def build_results(logistic: Mapping[str, Any], native: Mapping[str, Mapping[str, np.ndarray]],
                  mlp: Mapping[str, Any], context, binding, counts, auc_fn, draws_fn) -> dict[str, Any]:
    names = tuple(binding["endpoint_names"])
    require(tuple(logistic["names"]) == names and tuple(mlp["names"]) == names
            and tuple(logistic["arms"]) == LOGISTIC_ARMS and tuple(mlp["arms"]) == MLP_ARMS
            and set(native) == set(names), "result_inputs_invalid")
    folds, labels, matched = _context_arrays(context, names)
    predictions = {e: {**logistic["predictions"][e], **native[e], **mlp["predictions"][e]} for e in names}
    points, draws = score_arms(predictions, labels, matched, folds, counts, names, ALL_ARMS,
                               auc_fn=auc_fn, draws_fn=draws_fn)
    secondary = tuple(e for e in names if e not in set(kernel.SECONDARY_EXCLUDED))
    absolute = {}
    for key, subset in (("macro", names), ("macro_secondary", secondary)):
        block = kernel._macro_block(subset, ALL_ARMS, points, draws, kernel.PRIMARY_FAMILY)
        absolute[key] = {"endpoint_count": block["endpoint_count"], "arms": block["arms"],
                         "bran_combined_logistic_minus_arm": block["paired_differences"]}
    absolute["endpoints"] = {e: {a: bench._metric(points[e][a], draws[e][a]) for a in ALL_ARMS} for e in names}
    absolute["groups"] = {}
    for g, subset in nvf_groups.group_subsets(names).items():
        block = kernel._macro_block(subset, ALL_ARMS, points, draws, kernel.PRIMARY_FAMILY)
        absolute["groups"][g] = {"group_size": len(subset), "arms": block["arms"]}
    absolute["descriptive_groups"] = {}
    for g, subset in nvf_groups.descriptive_subsets(names).items():
        block = kernel._macro_block(subset, ALL_ARMS, points, draws, kernel.PRIMARY_FAMILY)
        absolute["descriptive_groups"][g] = {"group_size": len(subset), "arms": block["arms"],
                                             "status": "descriptive_marginal_interval_only"}
    families = {}
    for name, spec in FAMILIES.items():
        ref, comps = spec["reference"], tuple(spec["comparators"])
        macro = _family(names, ref, comps, points, draws)
        macro_secondary = _family(secondary, ref, comps, points, draws)
        if name == "primary_native_minus_tuned_logistic":
            require(macro["_primary_lower"] == macro["one_sided_bonferroni_lower"]
                    and macro_secondary["_primary_lower"] == macro_secondary["one_sided_bonferroni_lower"],
                    "primary_family_size_inconsistent")
        families[name] = {
            "reference": ref, "comparators": list(comps), "status": spec["status"],
            "adjustment": "one_sided_bonferroni_within_family", "alpha": kernel.FAMILY_ALPHA,
            "family_size": len(comps),
            "macro": {k: v for k, v in macro.items() if not k.startswith("_")},
            "macro_secondary": {k: v for k, v in macro_secondary.items() if not k.startswith("_")},
            "endpoints": {e: {a: bench._metric(points[e][ref] - points[e][a], draws[e][ref] - draws[e][a], True)
                              for a in comps} for e in names},
        }
    descriptive = {}
    for name, (ref, comp) in DESCRIPTIVE.items():
        macro = kernel._macro_block(names, (ref, comp), points, draws, kernel.PRIMARY_FAMILY)
        macro_secondary = kernel._macro_block(secondary, (ref, comp), points, draws, kernel.PRIMARY_FAMILY)
        descriptive[name] = {"reference": ref, "comparator": comp, "status": "descriptive_marginal_interval_only",
                             "macro": macro["paired_differences"][comp],
                             "macro_secondary": macro_secondary["paired_differences"][comp]}
    result = canonical({
        "schema": SCHEMA, "arms": list(ALL_ARMS), "readout": READOUT, "endpoint_names": list(names),
        "secondary_excluded_endpoints": list(kernel.SECONDARY_EXCLUDED),
        "absolute": absolute, "families": families, "descriptive_contrasts": descriptive,
        "amendment_1": amendment_results(names, secondary, points, draws),
        "mlp_selection": mlp_selection_summary(mlp, names),
        "bootstrap": {"draws": bench.BOOTSTRAP_DRAWS, "seed": bench.BOOTSTRAP_SEED,
                      "minimum_valid": bench.MINIMUM_VALID_DRAWS,
                      "pairing": "one shared within-fold participant counts matrix for every arm and contrast"},
        "patient_level_output_emitted": False, "bootstrap_draws_emitted": False, "predictions_emitted": False,
    })
    validate_results(result)
    return result


# Validation

def _metric_ok(metric, absolute: bool) -> bool:
    return kernel._metric_ok(metric, absolute)


def validate_results(result: Mapping[str, Any]) -> None:
    require(type(result) is dict and result.get("schema") == SCHEMA and result["arms"] == list(ALL_ARMS)
            and result["patient_level_output_emitted"] is False and result["bootstrap_draws_emitted"] is False
            and result["predictions_emitted"] is False, "result_schema_invalid")
    names = result["endpoint_names"]
    require(len(names) == bench.ENDPOINTS and set(result["absolute"]["endpoints"]) == set(names), "result_endpoints_invalid")
    for key, count in (("macro", len(names)), ("macro_secondary", len(names) - len(kernel.SECONDARY_EXCLUDED))):
        block = result["absolute"][key]
        require(block["endpoint_count"] == count and set(block["arms"]) == set(ALL_ARMS)
                and all(_metric_ok(m, True) for m in block["arms"].values())
                and all(_metric_ok(m, False) for m in block["bran_combined_logistic_minus_arm"].values()),
                "result_absolute_invalid")
    for row in result["absolute"]["endpoints"].values():
        require(set(row) == set(ALL_ARMS) and all(_metric_ok(m, True) for m in row.values()), "result_endpoint_invalid")
    require(set(result["families"]) == set(FAMILIES), "result_families_invalid")
    for name, family in result["families"].items():
        ref, comps = FAMILIES[name]["reference"], list(FAMILIES[name]["comparators"])
        require(family["reference"] == ref and family["comparators"] == comps and family["family_size"] == len(comps),
                "result_family_schema_invalid")
        for key in ("macro", "macro_secondary"):
            block = family[key]
            arms = result["absolute"][key]["arms"]
            require(set(block["paired_differences"]) == set(comps) and set(block["one_sided_bonferroni_lower"]) == set(comps)
                    and all(_metric_ok(m, False) for m in block["paired_differences"].values())
                    and all(math.isfinite(v) and -1 <= v <= 1 for v in block["one_sided_bonferroni_lower"].values()),
                    "result_family_metric_invalid")
            for a, m in block["paired_differences"].items():
                require(abs(m["delta"] - (arms[ref]["auroc"] - arms[a]["auroc"])) < 1e-12, "result_family_delta_inconsistent")
                require(block["one_sided_bonferroni_lower"][a] <= m["ci95"][1], "result_family_bound_inconsistent")
        require(set(family["endpoints"]) == set(names), "result_family_endpoints_invalid")
    require(set(result["descriptive_contrasts"]) == set(DESCRIPTIVE), "result_descriptive_invalid")
    for name, row in result["descriptive_contrasts"].items():
        ref, comp = DESCRIPTIVE[name]
        require(_metric_ok(row["macro"], False) and _metric_ok(row["macro_secondary"], False)
                and abs(row["macro"]["delta"] - (result["absolute"]["macro"]["arms"][ref]["auroc"]
                                                 - result["absolute"]["macro"]["arms"][comp]["auroc"])) < 1e-12,
                "result_descriptive_metric_invalid")
    require(set(result["mlp_selection"]) == set(MLP_ARMS), "result_mlp_selection_invalid")
    validate_amendment(result)


def validate_amendment(result: Mapping[str, Any]) -> None:
    names = result["endpoint_names"]
    groups = nvf_groups.group_subsets(names)
    descriptive = nvf_groups.descriptive_subsets(names)
    absolute = result["absolute"]
    require(set(absolute["groups"]) == set(GROUP_NAMES) and set(absolute["descriptive_groups"]) == set(DESCRIPTIVE_GROUP_NAMES),
            "result_groups_invalid")
    for g, subset in groups.items():
        block = absolute["groups"][g]
        require(block["group_size"] == len(subset) == nvf_groups.GROUP_SIZES[g] and set(block["arms"]) == set(ALL_ARMS)
                and all(_metric_ok(m, True) for m in block["arms"].values()), "result_group_block_invalid")
    for g, subset in descriptive.items():
        block = absolute["descriptive_groups"][g]
        require(block["group_size"] == len(subset) == nvf_groups.DESCRIPTIVE_GROUP_SIZES[g]
                and block["status"] == "descriptive_marginal_interval_only" and set(block["arms"]) == set(ALL_ARMS)
                and all(_metric_ok(m, True) for m in block["arms"].values()), "result_group_block_invalid")
    amendment = result["amendment_1"]
    require(amendment["status"] == AMENDMENT_STATUS
            and amendment["condition_groups"] == {g: list(s) for g, s in groups.items()}
            and amendment["descriptive_groups"] == {g: list(s) for g, s in descriptive.items()}
            and amendment["group_overlap_with_20_endpoint_exclusions"] == {"cardiometabolic_vascular": list(nvf_groups.OVERLAP)}
            and set(amendment["contrasts"]) == set(AMENDMENT_CONTRASTS), "result_amendment_schema_invalid")
    arms_at = {"macro": absolute["macro"]["arms"], "macro_secondary": absolute["macro_secondary"]["arms"],
               **{g: absolute["groups"][g]["arms"] for g in GROUP_NAMES},
               **{g: absolute["descriptive_groups"][g]["arms"] for g in DESCRIPTIVE_GROUP_NAMES}}
    for name, row in amendment["contrasts"].items():
        ref, comp = AMENDMENT_CONTRASTS[name]
        require(row["reference"] == ref and row["comparator"] == comp and row["kind"] == AMENDMENT_KIND[name]
                and set(row["groups"]) == set(GROUP_NAMES) and set(row["descriptive_groups"]) == set(DESCRIPTIVE_GROUP_NAMES),
                "result_amendment_row_invalid")
        for key in AMENDMENT_MACROS:
            metric = (row["groups"][key] if key in GROUP_NAMES else row["descriptive_groups"][key]
                      if key in DESCRIPTIVE_GROUP_NAMES else row[key])
            require(_metric_ok(metric, False)
                    and abs(metric["delta"] - (arms_at[key][ref]["auroc"] - arms_at[key][comp]["auroc"])) < 1e-12,
                    "result_amendment_delta_inconsistent")
    primary = result["families"]["primary_native_minus_tuned_logistic"]
    for key in ("macro", "macro_secondary"):
        require(amendment["contrasts"]["native_combined_minus_tuned_raw_clinical_age"][key]
                == primary[key]["paired_differences"]["raw_clinical_age"], "result_amendment_primary_mismatch")
        # Panel A rows whose comparator is in the primary family are the same paired differences.
        for arm in set(PANEL_A_COMPARATORS) & set(kernel.PRIMARY_FAMILY):
            require(amendment["contrasts"][f"native_combined_minus_{arm}"][key]
                    == primary[key]["paired_differences"][arm], "result_amendment_primary_mismatch")
    panel = amendment["panel_a"]
    bonferroni = panel["bonferroni"]
    require(panel["reference"] == NATIVE and panel["comparators"] == list(PANEL_A_COMPARATORS)
            and bonferroni["alpha"] == PANEL_A_ALPHA and bonferroni["family_size"] == len(PANEL_A_COMPARATORS)
            and set(bonferroni["one_sided_lower"]) == {"macro", "macro_secondary"}, "result_panel_a_invalid")
    for key, lowers in bonferroni["one_sided_lower"].items():
        require(set(lowers) == set(AMENDMENT_PANEL_A), "result_panel_a_invalid")
        for name, value in lowers.items():
            metric = amendment["contrasts"][name][key]
            require(math.isfinite(value) and -1 <= value <= metric["ci95"][0], "result_panel_a_bound_inconsistent")
    holm_block = amendment["holm"]
    tests = holm_block["tests"]
    require(holm_block["alpha"] == HOLM_ALPHA and holm_block["family_size"] == len(HOLM_FAMILY)
            and set(tests) == set(AMENDMENT_NATIVE) and all(set(t) == set(GROUP_NAMES) for t in tests.values()),
            "result_holm_schema_invalid")
    rows = sorted((tests[c][g] for c, g in HOLM_FAMILY), key=lambda r: r["holm_rank"])
    m = len(rows)
    require([r["holm_rank"] for r in rows] == list(range(1, m + 1)), "result_holm_ranks_invalid")
    previous_p, previous_adjusted = 0.0, 0.0
    for r in rows:
        require(0 < r["p_one_sided"] <= r["p_holm"] <= 1 and r["p_one_sided"] >= previous_p
                and r["p_holm"] >= previous_adjusted
                and abs(r["holm_level"] - HOLM_ALPHA / (m - r["holm_rank"] + 1)) < 1e-15
                and r["rejected_at_alpha"] is (r["p_holm"] <= HOLM_ALPHA), "result_holm_invalid")
        previous_p, previous_adjusted = r["p_one_sided"], r["p_holm"]
