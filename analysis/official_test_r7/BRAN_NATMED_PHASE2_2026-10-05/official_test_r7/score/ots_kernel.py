"""Scoring kernel for the official-test scoring of BRAN R7.

Takes in-memory arrays from the real backend or a synthetic fixture and
returns aggregate values. It reads no file, fits no encoder and writes no
prediction.

The prediction bundle has this layout.

    pred["endpoint_names"]                 26 names in protocol order, the sealed F1
                                            source binding order. Column j of every
                                            array and of the labels is endpoint j
    pred["support"]                         (n,) all three routes available, a retinal
                                            feature and at least one eligible clinical value
    pred["arms"][arm]["ensemble"|"fold0"]  (n, 26) probabilities

Endpoint groups (the 20-endpoint exclusions and the ocular set) are matched by
name, so nothing here depends on where an endpoint sits in the order.
    pred["hb"]                              blood count secondary inputs, or None
    pred["axis"]                            red-cell axis scores, or None

run_score.run calls validate_prediction_bundle before the prediction lock, so
a format error in the predictions is found before any label is decoded.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping

import numpy as np

import ots_protocol as P


class ScoringContractError(ValueError):
    """Raised when a scoring check fails. The message is a fixed code."""


def require(ok: bool, code: str) -> None:
    if not ok:
        raise ScoringContractError(code)


def floor20(value) -> int | str:
    value = int(value)
    if value <= 0:
        return 0
    if value < P.COUNT_FLOOR:
        return "<20"
    return (value // P.COUNT_FLOOR) * P.COUNT_FLOOR


def r4(x) -> float | None:
    return None if x is None or not np.isfinite(x) else round(float(x), 4)


def bootstrap_counts(n: int, draws: int = P.BOOTSTRAP_DRAWS, seed: int = P.BOOTSTRAP_SEED) -> np.ndarray:
    require(n >= 2 and draws >= 10, "bootstrap_shape_invalid")
    rng = np.random.default_rng(seed)
    counts = np.zeros((draws, n), dtype=np.int32)
    for d in range(draws):
        counts[d] = np.bincount(rng.integers(0, n, n), minlength=n)
    return counts


def auc_weighted(score: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Mann-Whitney AUROC for each weight row. Ties count one half. NaN without both classes."""
    score = np.asarray(score, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.atleast_2d(np.asarray(weights, dtype=np.float64))
    require(score.ndim == 1 and y.shape == score.shape and w.shape[1] == len(score)
            and np.isfinite(score).all() and np.isin(y, (0.0, 1.0)).all(), "auc_input_invalid")
    order = np.argsort(score, kind="mergesort")
    s, yy, ws = score[order], y[order], w[:, order]
    starts = np.r_[0, np.flatnonzero(np.diff(s) != 0) + 1]
    pos = np.add.reduceat(ws * yy[None, :], starts, axis=1)
    neg = np.add.reduceat(ws * (1.0 - yy)[None, :], starts, axis=1)
    below = np.cumsum(neg, axis=1) - neg
    numerator = (pos * (below + 0.5 * neg)).sum(axis=1)
    denominator = pos.sum(axis=1) * neg.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64) - np.mean(a)
    b = np.asarray(b, dtype=np.float64) - np.mean(b)
    den = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b / den) if den > 0 else math.nan


def within_strata_permutation(strata: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Identical rule to d2r_kernel.within_strata_permutation."""
    strata = np.asarray(strata)
    perm = np.arange(len(strata))
    for level in np.unique(strata):
        rows = np.flatnonzero(strata == level)
        if len(rows) >= 2:
            perm[rows] = rows[rng.permutation(len(rows))]
    return perm


def prediction_lock(pred: Mapping[str, Any]) -> str:
    """SHA-256 over every prediction array in a fixed order, before labels exist."""
    h = hashlib.sha256()

    def feed(name: str, value) -> None:
        raw = np.asarray(value)
        h.update(name.encode())
        h.update(str(raw.shape).encode())
        if raw.dtype.kind in "biuf":
            h.update(np.ascontiguousarray(raw.astype(np.float64)).tobytes())
        else:
            h.update("\0".join(map(str, raw.ravel().tolist())).encode())

    feed("support", pred["support"])
    for arm in sorted(pred["arms"]):
        for key in sorted(pred["arms"][arm]):
            feed(f"{arm}.{key}", pred["arms"][arm][key])
    if pred.get("hb") is not None:
        hb = pred["hb"]
        feed("hb.cohort", hb["cohort"])
        for context in ("i", "ii"):
            for key in sorted(hb[context]):
                feed(f"hb.{context}.{key}", hb[context][key])
        for context in ("i", "ii"):
            feed(f"hb.recalibration.{context}", hb["recalibration"][context])
    if pred.get("axis") is not None:
        for key in sorted(pred["axis"]):
            feed(f"axis.{key}", pred["axis"][key])
    return h.hexdigest()


# Condition detection

def admission(labels: np.ndarray, observed: np.ndarray, support: np.ndarray, names) -> dict:
    rows = np.asarray(observed, bool) & np.asarray(support, bool)[:, None]
    out = {"rows": rows, "admitted": [], "detail": {}}
    for j, name in enumerate(names):
        y = labels[rows[:, j], j]
        positives, negatives = int((y == 1).sum()), int((y == 0).sum())
        admitted = positives >= P.MIN_PER_CLASS and negatives >= P.MIN_PER_CLASS
        out["detail"][name] = {"admitted": admitted, "positives_floor20": floor20(positives),
                               "negatives_floor20": floor20(negatives)}
        if admitted:
            out["admitted"].append(j)
    return out


def valid_draws(labels, rows, admitted, counts) -> np.ndarray:
    ok = np.ones(len(counts), dtype=bool)
    for j in admitted:
        r = rows[:, j]
        y = labels[r, j]
        w = counts[:, r]
        ok &= (w @ (y == 1).astype(np.float64) > 0) & (w @ (y == 0).astype(np.float64) > 0)
    return ok


def arm_macro(prob: np.ndarray, labels, rows, endpoint_indices, counts, names) -> dict:
    points, draws = {}, []
    for j in endpoint_indices:
        r = rows[:, j]
        score = prob[r, j]
        require(np.isfinite(score).all(), "prediction_missing_in_scoring_population")
        y = labels[r, j]
        points[names[j]] = float(auc_weighted(score, y, np.ones((1, r.sum())))[0])
        draws.append(auc_weighted(score, y, counts[:, r]))
    draws = np.vstack(draws) if draws else np.zeros((0, len(counts)))
    return {"endpoint_points": points, "point": float(np.mean(list(points.values()))) if points else math.nan,
            "draws": draws.mean(axis=0) if len(draws) else np.full(len(counts), np.nan)}


def contrast(ref: dict, comp: dict, valid: np.ndarray, family_size: int, two_sided: bool = False) -> dict:
    d = (ref["draws"] - comp["draws"])[valid]
    require(len(d) > 0 and np.isfinite(d).all(), "contrast_draws_invalid")
    alpha = P.FAMILY_ALPHA / family_size
    out = {"difference": r4(ref["point"] - comp["point"]),
           "ci95": [r4(np.percentile(d, 2.5)), r4(np.percentile(d, 97.5))],
           "p_one_sided_reference_better": round(float((1 + np.sum(d <= 0)) / (1 + len(d))), 4)}
    if two_sided:
        lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out["bonferroni_interval"] = [r4(lo), r4(hi)]
        out["reference_shown_better"] = bool(lo > 0)
        out["reference_shown_worse"] = bool(hi < 0)
    else:
        bound = float(np.percentile(d, 100 * alpha))
        out["one_sided_bonferroni_lower_bound"] = r4(bound)
        out["reference_shown_better"] = bool(bound > 0)
    return out


def detection_block(pred, labels, observed, counts, names, key: str) -> dict:
    support = pred["support"]
    adm = admission(labels, observed, support, names)
    rows, admitted = adm["rows"], adm["admitted"]
    block = {"admitted_endpoints": [names[j] for j in admitted],
             "admitted_count": len(admitted), "endpoint_admission": adm["detail"]}
    if len(admitted) < P.MIN_ADMITTED_ENDPOINTS:
        block["status"] = "not_estimable_too_few_admitted_endpoints"
        return block
    valid = valid_draws(labels, rows, admitted, counts)
    require(valid.mean() >= P.MIN_VALID_FRACTION, "too_many_invalid_bootstrap_draws")
    secondary = [j for j in admitted if names[j] not in P.SECONDARY_EXCLUDED]
    ocular = [j for j in admitted if names[j] in P.OCULAR]
    non_ocular = [j for j in admitted if names[j] not in P.OCULAR]
    arms_needed = ((P.NATIVE,) + P.PRIMARY_COMPARATORS + (P.EYE_REFERENCE,) + P.EYE_COMPARATORS
                   + (P.NATIVE_RETINAL, P.NATIVE_CLINICAL) + P.DESCRIPTIVE_COMPARATORS)
    macros = {}
    for arm in arms_needed:
        macros[arm] = arm_macro(pred["arms"][arm][key], labels, rows, admitted, counts, names)
    block["valid_draws"] = int(valid.sum())
    block["arms"] = {arm: {"macro_auroc": r4(m["point"]),
                           "ci95": [r4(np.percentile(m["draws"][valid], 2.5)), r4(np.percentile(m["draws"][valid], 97.5))],
                           "endpoint_auroc": {e: r4(v) for e, v in m["endpoint_points"].items()}}
                     for arm, m in macros.items()}
    block["primary_family"] = {comp: contrast(macros[P.NATIVE], macros[comp], valid, len(P.PRIMARY_COMPARATORS))
                               for comp in P.PRIMARY_COMPARATORS}
    bounds = [block["primary_family"][c]["reference_shown_better"] for c in P.PRIMARY_COMPARATORS]
    block["primary_decision"] = {"comparators_exceeded": [c for c, ok in zip(P.PRIMARY_COMPARATORS, bounds) if ok],
                                 "figure_3c_replicated": bool(all(bounds))}
    block["eye_alone_family"] = {comp: contrast(macros[P.EYE_REFERENCE], macros[comp], valid,
                                                len(P.EYE_COMPARATORS), two_sided=True)
                                 for comp in P.EYE_COMPARATORS}
    block["eye_alone_descriptive_native_retinal_head"] = {
        comp: contrast(macros[P.NATIVE_RETINAL], macros[comp], valid, 1, two_sided=True)
        for comp in P.EYE_COMPARATORS}
    # Prespecified descriptive contrasts, marginal two-sided 95 percent intervals and no decision rule.
    block["descriptive_contrasts"] = {comp: contrast(macros[P.NATIVE], macros[comp], valid, 1, two_sided=True)
                                      for comp in P.DESCRIPTIVE_COMPARATORS}
    increment = {"admitted": contrast(macros[P.NATIVE], macros[P.NATIVE_CLINICAL], valid, 1, two_sided=True)}
    for label, subset in (("ocular", ocular), ("non_ocular", non_ocular)):
        if len(subset) < 2:
            increment[label] = {"status": "not_estimable_fewer_than_two_admitted_endpoints", "endpoints": len(subset)}
            continue
        sub_valid = valid_draws(labels, rows, subset, counts)
        pair = {arm: arm_macro(pred["arms"][arm][key], labels, rows, subset, counts, names)
                for arm in (P.NATIVE, P.NATIVE_CLINICAL)}
        increment[label] = {"endpoints": [names[j] for j in subset],
                            **contrast(pair[P.NATIVE], pair[P.NATIVE_CLINICAL], sub_valid, 1, two_sided=True)}
    block["descriptive_retinal_increment_native_heads"] = increment
    for label, subset in (("macro_20_endpoint", secondary), ("macro_ocular", ocular), ("macro_non_ocular", non_ocular)):
        if len(subset) < 2:
            block[label] = {"status": "not_estimable_fewer_than_two_admitted_endpoints", "endpoints": len(subset)}
            continue
        sub_valid = valid_draws(labels, rows, subset, counts)
        sub = {arm: arm_macro(pred["arms"][arm][key], labels, rows, subset, counts, names)
               for arm in (P.NATIVE,) + P.PRIMARY_COMPARATORS + P.DESCRIPTIVE_COMPARATORS}
        block[label] = {"endpoints": [names[j] for j in subset],
                        "native_macro_auroc": r4(sub[P.NATIVE]["point"]),
                        "contrasts": {comp: contrast(sub[P.NATIVE], sub[comp], sub_valid, len(P.PRIMARY_COMPARATORS))
                                      for comp in P.PRIMARY_COMPARATORS},
                        "descriptive_contrasts": {comp: contrast(sub[P.NATIVE], sub[comp], sub_valid, 1,
                                                                 two_sided=True)
                                                  for comp in P.DESCRIPTIVE_COMPARATORS},
                        "status": "secondary" if label == "macro_20_endpoint" else "descriptive"}
    block["status"] = "estimated"
    return block


# Blood count secondaries

def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def recalibrated(scores, params) -> np.ndarray:
    mu, sd, a, b = (float(v) for v in params)
    require(sd > 0 and np.isfinite([mu, sd, a, b]).all(), "recalibration_invalid")
    return expit(a + b * (np.asarray(scores, dtype=np.float64) - mu) / sd)


def mae_block(hb, counts, key: str) -> dict:
    rows = np.asarray(hb["cohort"], bool)
    n = int(rows.sum())
    out = {"cohort_floor20": floor20(n)}
    if n < 2 * P.COUNT_FLOOR:
        out["status"] = "not_estimable_cohort_too_small"
        return out
    truth = np.asarray(hb["truth"], np.float64)[rows]
    err = {c: np.abs(np.asarray(hb[c][key], np.float64)[rows] - truth) for c in ("i", "ii")}
    require(all(np.isfinite(e).all() for e in err.values()), "hb_prediction_missing")
    w = counts[:, rows].astype(np.float64)
    draws = {c: (w @ err[c]) / w.sum(axis=1) for c in err}
    diff = draws["i"] - draws["ii"]
    point = float(err["i"].mean() - err["ii"].mean())
    ci = np.percentile(diff, [2.5, 97.5])
    out.update({"status": "estimated",
                "mae_eye_and_remaining": r4(err["i"].mean()), "mae_remaining_no_eye": r4(err["ii"].mean()),
                "difference_eye_minus_no_eye": r4(point), "ci95": [r4(ci[0]), r4(ci[1])],
                "criterion_met_upper_bound_below_zero": bool(ci[1] < 0)})
    return out


def net_benefit_block(hb, counts, key: str) -> dict:
    rows = np.asarray(hb["cohort"], bool) & np.isfinite(np.asarray(hb["truth"], np.float64))
    truth = np.asarray(hb["truth"], np.float64)[rows]
    y = (truth < P.HB_CUTOFF).astype(np.float64)
    cases, controls = int(y.sum()), int((1 - y).sum())
    out = {"cases_floor20": floor20(cases), "controls_floor20": floor20(controls)}
    if cases < P.COUNT_FLOOR or controls < P.COUNT_FLOOR:
        out["status"] = "withheld_fewer_than_20_cases_or_controls"
        return out
    t = P.NB_THRESHOLD
    odds = t / (1 - t)
    w = counts[:, rows].astype(np.float64)
    nb, cells, auc = {}, {}, {}
    for c in ("i", "ii"):
        p = recalibrated(np.asarray(hb[c][key], np.float64)[rows], hb["recalibration"][c])
        flags = p >= t
        tp, fp = int((flags & (y == 1)).sum()), int((flags & (y == 0)).sum())
        cells[c] = (tp, fp)
        point = (tp - fp * odds) / len(y)
        draws = (w @ (flags & (y == 1)).astype(np.float64) - odds * (w @ (flags & (y == 0)).astype(np.float64))) / w.sum(axis=1)
        nb[c] = (point, draws)
        auc[c] = (float(auc_weighted(p, y, np.ones((1, len(y))))[0]), auc_weighted(p, y, w))
    releasable = all(tp >= P.COUNT_FLOOR and fp >= P.COUNT_FLOOR for tp, fp in cells.values())
    out["auroc_low_hb"] = {c: {"value": r4(auc[c][0]),
                               "ci95": [r4(np.nanpercentile(auc[c][1], 2.5)), r4(np.nanpercentile(auc[c][1], 97.5))]}
                           for c in ("i", "ii")}
    if not releasable:
        out["status"] = "withheld_true_or_false_positive_cells_below_20"
        return out
    diff = nb["i"][1] - nb["ii"][1]
    ci = np.percentile(diff, [2.5, 97.5])
    out.update({"status": "estimated", "threshold": t,
                "net_benefit_eye_and_remaining": r4(nb["i"][0]), "net_benefit_remaining_no_eye": r4(nb["ii"][0]),
                "difference_eye_minus_no_eye": r4(nb["i"][0] - nb["ii"][0]), "ci95": [r4(ci[0]), r4(ci[1])],
                "criterion_met_lower_bound_above_zero": bool(ci[0] > 0)})
    return out


# Red-cell axis

def axis_block(axis) -> dict:
    if axis is None:
        return {"status": "not_available"}
    blood, eye = np.asarray(axis["blood"], np.float64), np.asarray(axis["eye"], np.float64)
    strata, sites = np.asarray(axis["strata"]), np.asarray(axis["sites"])
    m = len(blood)
    site_sizes = [int((sites == s).sum()) for s in np.unique(sites)]
    out = {"participants_floor20": floor20(m), "sites_with_at_least_20": int(sum(v >= 20 for v in site_sizes))}
    if m < 100 or out["sites_with_at_least_20"] < 2:
        out["status"] = "not_estimable_support"
        return out
    r = pearson(blood, eye)
    rng = np.random.default_rng(P.NULL_SEED)
    null = np.empty(P.NULL_PERMUTATIONS)
    for b in range(P.NULL_PERMUTATIONS):
        null[b] = pearson(blood, eye[within_strata_permutation(strata, rng)])
    q95 = float(np.quantile(null, 0.95))
    p = float((1 + np.sum(null >= r)) / (1 + len(null)))
    out.update({"status": "estimated", "frozen_coupling": r4(r), "null_q50": r4(np.quantile(null, 0.5)),
                "null_q95": r4(q95), "null_q99": r4(np.quantile(null, 0.99)), "permutation_p": round(p, 4),
                "criterion_met": bool(r > q95 and p <= 0.05)})
    if axis.get("raw_blood") is not None:
        out["raw_comparator_frozen_coupling"] = r4(pearson(axis["raw_blood"], axis["raw_eye"]))
    return out


# Whole scoring

def validate_bundle(pred, n: int) -> None:
    problem = P.endpoint_order_problem(pred["endpoint_names"])
    require(problem is None, problem or "endpoint_order_unchecked")
    width = len(P.ENDPOINTS)
    support = np.asarray(pred["support"])
    require(support.shape == (n,) and support.dtype == np.bool_, "support_shape_invalid")
    needed = (P.NATIVE, P.NATIVE_RETINAL, P.NATIVE_CLINICAL) + P.LOGISTIC_ARMS
    require(set(needed) <= set(pred["arms"]), "prediction_arms_missing")
    for arm in needed:
        for key in ("ensemble", "fold0"):
            a = np.asarray(pred["arms"][arm][key], dtype=np.float64)
            require(a.shape == (n, width), "prediction_shape_invalid")
            require(np.isfinite(a[support]).all() and ((a[support] >= 0) & (a[support] <= 1)).all(),
                    "prediction_not_probability")


def validate_secondary_inputs(pred, n: int) -> None:
    """Blood count and red-cell axis arrays complete and finite where they are scored."""
    hb = pred.get("hb")
    if hb is not None:
        cohort = np.asarray(hb["cohort"])
        require(cohort.shape == (n,) and cohort.dtype == np.bool_, "hb_cohort_invalid")
        truth = np.asarray(hb["truth"], dtype=np.float64)
        require(truth.shape == (n,) and np.isfinite(truth[cohort]).all(), "hb_truth_invalid")
        for context in ("i", "ii"):
            for key in ("ensemble", "fold0"):
                value = np.asarray(hb[context][key], dtype=np.float64)
                require(value.shape == (n,) and np.isfinite(value[cohort]).all(), "hb_prediction_not_finite")
            params = np.asarray(hb["recalibration"][context], dtype=np.float64)
            require(params.shape == (4,) and np.isfinite(params).all() and params[1] > 0, "recalibration_invalid")
    axis = pred.get("axis")
    if axis is not None:
        m = len(np.asarray(axis["blood"]))
        for key in ("blood", "eye", "raw_blood", "raw_eye"):
            value = np.asarray(axis[key], dtype=np.float64)
            require(value.shape == (m,) and np.isfinite(value).all(), "axis_scores_not_finite")
        for key in ("strata", "sites"):
            require(np.asarray(axis[key]).shape == (m,), "axis_strata_invalid")


def validate_prediction_bundle(pred) -> int:
    """Every check on the predictions, run before the prediction lock and before any label exists."""
    n = int(np.asarray(pred["support"]).shape[0])
    validate_bundle(pred, n)
    validate_secondary_inputs(pred, n)
    return n


def score(pred: Mapping[str, Any], labels: np.ndarray, observed: np.ndarray, *, mode: str) -> dict:
    labels = np.asarray(labels, dtype=np.float64)
    observed = np.asarray(observed, dtype=bool)
    n = len(labels)
    require(labels.shape == observed.shape == (n, len(P.ENDPOINTS)), "label_shape_invalid")
    require(np.isin(labels[observed], (0.0, 1.0)).all(), "labels_not_binary")
    require(validate_prediction_bundle(pred) == n, "label_rows_differ_from_prediction_rows")
    names = list(pred["endpoint_names"])
    counts = bootstrap_counts(n)
    support = np.asarray(pred["support"], bool)
    results = {
        "mode": mode,
        "people_with_all_routes_floor20": floor20(int(support.sum())),
        "people_floor20": floor20(n),
        "bootstrap": {"draws": P.BOOTSTRAP_DRAWS, "seed": P.BOOTSTRAP_SEED, "unit": "person"},
        "ensemble": detection_block(pred, labels, observed, counts, names, "ensemble"),
        "fold0_sensitivity": detection_block(pred, labels, observed, counts, names, "fold0"),
    }
    if pred.get("hb") is not None:
        results["S2_hb_from_eye"] = {"ensemble": mae_block(pred["hb"], counts, "ensemble"),
                                     "fold0_sensitivity": mae_block(pred["hb"], counts, "fold0")}
        # The recalibration was fitted on single-model out-of-fold predictions, so the fold 0
        # deployed model is the estimand and the five-fold mean is descriptive only.
        results["S3_low_hb_net_benefit"] = {
            "fold0_deployed_estimand": net_benefit_block(pred["hb"], counts, "fold0"),
            "ensemble_descriptive": {**net_benefit_block(pred["hb"], counts, "ensemble"),
                                     "role": "descriptive_no_criterion"}}
    else:
        results["S2_hb_from_eye"] = {"status": "not_available"}
        results["S3_low_hb_net_benefit"] = {"status": "not_available"}
    results["S4_red_cell_axis"] = axis_block(pred.get("axis"))
    return results
