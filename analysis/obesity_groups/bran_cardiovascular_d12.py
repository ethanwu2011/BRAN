"""Exploratory D12 readout for recorded myocardial infarction and stroke history. No source I/O.

All input arrays stay private. The caller verifies the sources, checkpoints,
native head inference and independent replay before calling this module.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import bran_cardiovascular_history_d11 as d11


ERROR = "bran_cardiovascular_d12_contract_failed"
DRAWS = 1000
MIN_VALID = 900
SEED = 2026093012
SLOTS = d11.FAMILY
ARMS = ("context", "context_native_score", "context_raw_clinical",
        "context_raw_retinal")
REASONS = ("supported", "exact_route_support", "score_contrast",
           "factor_contrast", "numerical_fit", "bootstrap_validity")


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _array(value, shape, kind="fiu"):
    result = np.asarray(value)
    require(result.shape == shape and result.dtype.kind in kind)
    return result


def _percentiles(values):
    x = np.asarray(values, dtype=float)
    require(x.ndim == 1 and len(x) > 0 and np.isfinite(x).all())
    lo, hi = np.percentile(x, [20, 80])
    require(np.isfinite(lo) and np.isfinite(hi))
    return float(lo), float(hi)


def _context_fit(values, masks, training):
    """Train-complement-only medians and SDs for age and four risk fields."""
    require(np.any(training))
    location = np.zeros(6)
    scale = np.ones(6)
    for col in (0, 2, 3, 4, 5):
        observed = training & masks[:, col]
        if np.any(observed):
            location[col] = float(np.median(values[observed, col]))
            spread = float(np.std(values[observed, col]))
            scale[col] = spread if spread > 1e-10 else 1.0
    return location, scale


def _context_apply(values, masks, location, scale):
    n = len(values)
    result = np.zeros((n, 10), dtype=float)
    result[:, 0] = (values[:, 0] - location[0]) / scale[0]
    result[:, 1] = values[:, 1]
    for col in (2, 3, 4, 5):
        result[:, col] = (np.where(masks[:, col], values[:, col],
                                   location[col]) - location[col]) / scale[col]
        result[:, col + 4] = masks[:, col].astype(float)
    return result


def _raw_fit(values, masks, training):
    location = np.zeros(values.shape[1])
    scale = np.ones(values.shape[1])
    for col in range(values.shape[1]):
        observed = training & masks[:, col]
        if np.any(observed):
            location[col] = float(np.median(values[observed, col]))
            spread = float(np.std(values[observed, col]))
            scale[col] = spread if spread > 1e-10 else 1.0
    return location, scale


def _raw_apply(values, masks, location, scale):
    numeric = (np.where(masks, values, location) - location) / scale
    return np.column_stack((numeric, masks.astype(float)))


def _fit(x, y, fold_columns=5):
    """Fixed penalty-one logistic likelihood with unpenalized fold intercepts."""
    require(x.ndim == 2 and y.shape == (len(x),) and len(x) > 0
            and np.isfinite(x).all() and np.isin(y, (0, 1)).all()
            and len(np.unique(y)) == 2)
    penalty = np.ones(x.shape[1])
    penalty[:fold_columns] = 0.0

    def objective(beta):
        z = x @ beta
        loss = float(np.logaddexp(0, z).sum() - y @ z
                     + 0.5 * np.dot(penalty * beta, beta))
        gradient = x.T @ (expit(z) - y) + penalty * beta
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[1]), method="L-BFGS-B",
                      jac=True, options={"maxiter": 500, "ftol": 1e-11})
    require(result.success and np.isfinite(result.x).all())
    return result.x


def _fold_intercepts(folds):
    n = len(folds)
    result = np.zeros((n, 5), dtype=float)
    result[:, 0] = 1.0
    for fold in (1, 2, 3, 4):
        result[:, fold] = folds == fold
    return result


def _effect(beta, x, interaction, factor_col):
    low = x.copy()
    high = x.copy()
    low[:, 15] = 0.0
    high[:, 15] = 1.0
    if not interaction:
        return (float(expit(low @ beta).mean()),
                float(expit(high @ beta).mean()))
    predictions = []
    for factor in (0.0, 1.0):
        for score in (0.0, 1.0):
            changed = x.copy()
            changed[:, 15] = score
            changed[:, factor_col] = factor
            changed[:, 16] = score * factor
            predictions.append(float(expit(changed @ beta).mean()))
    return tuple(predictions)


def _estimate(predictions, interaction):
    return (predictions[3] - predictions[2] - predictions[1] + predictions[0]
            if interaction else predictions[1] - predictions[0])


def _slot_spec(column, interaction):
    if not interaction:
        return SLOTS[column], None
    return SLOTS[column + 2], 10 if column == 0 else 8


def _closed_slot(status, *, effect=None, ci=None, p=None, p_holm=None,
                 prevalence=None):
    return {"status": status, "effect_percentage_points": effect,
            "ci95_percentage_points": ci, "p": p, "p_holm": p_holm,
            "standardized_prevalence": prevalence}


def _validate_inputs(projection, bound, native_by_fold, route_by_fold,
                     retinal_raw, retinal_observed, endpoint_names):
    require(type(projection) is d11.PrivateHistoryProjection
            and type(bound) is d11.PrivateRetinalHistoryScores
            and bound.projection is projection)
    n = len(projection.folds)
    require(type(endpoint_names) is tuple and len(endpoint_names) == 26
            and len(set(endpoint_names)) == 26
            and all(name in endpoint_names for name in d11.NAMES.values()))
    require(isinstance(native_by_fold, Mapping) and set(native_by_fold) == set(range(5))
            and isinstance(route_by_fold, Mapping) and set(route_by_fold) == set(range(5)))
    expected = d11.bind_heldout_retinal_native_scores(
        projection, route_name="retinal", endpoint_names=endpoint_names,
        native_probabilities_by_fold=native_by_fold,
        retinal_available_by_fold=route_by_fold,
        checkpoint_sha256=bound.checkpoint_sha256)
    require(np.array_equal(expected.exact_route_available, bound.exact_route_available)
            and np.array_equal(expected.scores, bound.scores, equal_nan=True))
    columns = tuple(endpoint_names.index(d11.NAMES[name]) for name in d11.HISTORIES)
    for fold in range(5):
        probabilities = _array(native_by_fold[fold], (n, 26))
        route = _array(route_by_fold[fold], (n,), "b")
        require(route.dtype == np.dtype(bool))
        required = projection.source_eligible & bound.exact_route_available
        require(np.all(route[required]) and np.isfinite(probabilities[route]).all()
                and np.all((probabilities[route] >= 0) & (probabilities[route] <= 1)))
    retinal = _array(retinal_raw, (n, 384))
    retinal_mask = _array(retinal_observed, (n,), "b")
    require(retinal_mask.dtype == np.dtype(bool)
            and np.all(retinal_mask[bound.exact_route_available])
            and np.isfinite(retinal[retinal_mask]).all())
    return n, columns, retinal, retinal_mask


def _prepare_slots(projection, bound, native_by_fold, route_by_fold,
                   endpoint_columns):
    n = len(projection.folds)
    slots = {}
    support = d11.summarize_support(projection, bound.exact_route_available)
    d11.validate_support(support)
    require(support["stage"] == "exact_retinal_route")
    for col, history in enumerate(d11.HISTORIES):
        for interaction in (False, True):
            name, factor_col = _slot_spec(col, interaction)
            panel = ("measured_interaction_subset" if interaction else "main")
            flags = support["results"][history][panel]
            if not flags["crossfit_comparator_feasible"]:
                slots[name] = {"status": "exact_route_support"}
                continue
            eligible = (bound.exact_route_available & projection.label_observed[:, col])
            if interaction:
                eligible &= projection.context_observed[:, 5 if col == 0 else 3]
            x = np.zeros((n, 17 if interaction else 16), dtype=float)
            x[:, :5] = _fold_intercepts(projection.folds)
            q = {}
            context_models = {}
            factor_q = {}
            status = "supported"
            for fold in range(5):
                training = eligible & (projection.folds != fold)
                location, scale = _context_fit(projection.context,
                                               projection.context_observed, training)
                context_models[fold] = (location, scale)
                assigned = projection.folds == fold
                x[assigned, 5:15] = _context_apply(
                    projection.context[assigned], projection.context_observed[assigned],
                    location, scale)
                score_values = np.asarray(native_by_fold[fold])[:, endpoint_columns[col]]
                reference = (projection.source_eligible & bound.exact_route_available
                             & (projection.folds != fold)
                             & np.asarray(route_by_fold[fold], dtype=bool))
                if interaction:
                    reference &= projection.context_observed[:, 5 if col == 0 else 3]
                lo, hi = _percentiles(score_values[reference])
                if hi - lo <= 1e-10:
                    status = "score_contrast"
                    break
                q[fold] = (lo, hi)
                x[assigned, 15] = (score_values[assigned] - lo) / (hi - lo)
                if interaction:
                    measured = projection.context[:, 5 if col == 0 else 3]
                    flo, fhi = _percentiles(measured[reference])
                    if fhi - flo <= 1e-10:
                        status = "factor_contrast"
                        break
                    factor_q[fold] = (flo, fhi)
                    factor = (measured[assigned] - flo) / (fhi - flo)
                    x[assigned, factor_col] = np.where(eligible[assigned], factor, 0.0)
                    x[assigned, 16] = x[assigned, 15] * x[assigned, factor_col]
            if status == "supported":
                require(np.isfinite(x[eligible]).all())
            slots[name] = {"status": status, "eligible": eligible, "x": x,
                           "column": col, "interaction": interaction,
                           "factor_col": factor_col, "q": q,
                           "factor_q": factor_q, "context_models": context_models}
    return slots, support


def _bootstrap(slots, projection, bound, seed, draws):
    rng = np.random.default_rng(seed)
    population = np.flatnonzero(bound.exact_route_available)
    pools = [population[projection.folds[population] == fold] for fold in range(5)]
    require(any(len(pool) > 0 for pool in pools))
    effects = {name: [] for name, item in slots.items() if item["status"] == "supported"}
    for _ in range(draws):
        sampled = np.concatenate([rng.choice(pool, size=len(pool), replace=True)
                                  for pool in pools if len(pool) > 0])
        for name in effects:
            item = slots[name]
            chosen = sampled[item["eligible"][sampled]]
            if len(chosen) == 0:
                continue
            y = projection.labels[chosen, item["column"]]
            if len(np.unique(y)) != 2:
                continue
            try:
                beta = _fit(item["x"][chosen], y)
                probabilities = _effect(beta, item["x"][chosen],
                                        item["interaction"], item["factor_col"])
                effect = _estimate(probabilities, item["interaction"])
                if np.isfinite(effect):
                    effects[name].append(effect)
            except ValueError:
                continue
    return {name: np.asarray(values) for name, values in effects.items()}


def _holm(report):
    ordered = sorted(((report[name]["p"] if report[name]["p"] is not None else 1.0,
                       name) for name in SLOTS))
    current = 0.0
    for rank, (p, name) in enumerate(ordered):
        current = max(current, min(1.0, (len(SLOTS) - rank) * p))
        report[name]["p_holm"] = float(current)


def _comparators(projection, bound, slots, native_by_fold, route_by_fold,
                 endpoint_columns, retinal):
    result = {}
    for col, history in enumerate(d11.HISTORIES):
        main = slots[SLOTS[col]]
        if main["status"] != "supported":
            result[history] = {arm: None for arm in ARMS}
            continue
        eligible = main["eligible"]
        predictions = {arm: np.full(len(eligible), np.nan) for arm in ARMS}
        for fold in range(5):
            train = eligible & (projection.folds != fold)
            test = eligible & (projection.folds == fold)
            if not np.any(test):
                continue
            require(np.any(train) and np.all(np.asarray(route_by_fold[fold])[train | test]))
            location, scale = main["context_models"][fold]
            context = _context_apply(projection.context,
                                     projection.context_observed, location, scale)
            score = np.asarray(native_by_fold[fold])[:, endpoint_columns[col]]
            lo, hi = main["q"][fold]
            score = ((score - lo) / (hi - lo))[:, None]
            raw_location, raw_scale = _raw_fit(projection.raw_clinical,
                                               projection.raw_observed, train)
            raw_clinical = _raw_apply(projection.raw_clinical,
                                      projection.raw_observed, raw_location, raw_scale)
            retinal_mask = np.asarray(route_by_fold[fold], dtype=bool)[:, None]
            retina_location, retina_scale = _raw_fit(retinal, np.broadcast_to(
                retinal_mask, retinal.shape), train)
            raw_retina = (retinal - retina_location) / retina_scale
            choices = {"context": context,
                       "context_native_score": np.column_stack((context, score)),
                       "context_raw_clinical": np.column_stack((context, raw_clinical)),
                       "context_raw_retinal": np.column_stack((context, raw_retina))}
            for arm, features in choices.items():
                design = np.column_stack((np.ones(len(features)), features))
                beta = _fit(design[train], projection.labels[train, col], fold_columns=1)
                predictions[arm][test] = expit(design[test] @ beta)
        actual = projection.labels[eligible, col]
        result[history] = {}
        for arm in ARMS:
            predicted = predictions[arm][eligible]
            require(np.isfinite(predicted).all())
            result[history][arm] = {
                "brier": float(np.mean((predicted - actual) ** 2)),
                "mean_predicted": float(np.mean(predicted)),
                "observed_prevalence": float(np.mean(actual))}
    return result


def _evaluate(projection, bound, native_by_fold, route_by_fold, retinal_raw,
              retinal_observed, endpoint_names, *, seed, draws, min_valid):
    n, columns, retinal, _ = _validate_inputs(
        projection, bound, native_by_fold, route_by_fold, retinal_raw,
        retinal_observed, endpoint_names)
    require(type(seed) is int and type(draws) is int and type(min_valid) is int
            and draws > 0 and 0 < min_valid <= draws and n > 0)
    slots, support = _prepare_slots(projection, bound, native_by_fold,
                                    route_by_fold, columns)
    report = {}
    for name in SLOTS:
        item = slots[name]
        if item["status"] != "supported":
            report[name] = _closed_slot(item["status"])
            continue
        eligible = item["eligible"]
        try:
            beta = _fit(item["x"][eligible], projection.labels[eligible, item["column"]])
            estimates = _effect(beta, item["x"][eligible],
                                item["interaction"], item["factor_col"])
            effect = _estimate(estimates, item["interaction"])
            require(np.isfinite(effect))
            item["estimate"] = effect
            item["prevalence"] = estimates
            report[name] = _closed_slot("supported")
        except ValueError:
            item["status"] = "numerical_fit"
            report[name] = _closed_slot("numerical_fit")
    draws_by_slot = _bootstrap(slots, projection, bound, seed, draws)
    for name in SLOTS:
        item = slots[name]
        if item["status"] != "supported":
            continue
        sampled = draws_by_slot[name]
        if len(sampled) < min_valid:
            item["status"] = "bootstrap_validity"
            report[name] = _closed_slot("bootstrap_validity")
            continue
        estimate = item["estimate"]
        ci = np.percentile(sampled, [2.5, 97.5]) * 100
        p = (1 + np.count_nonzero(np.abs(sampled - estimate) >= abs(estimate))) / (
            len(sampled) + 1)
        report[name] = _closed_slot(
            "supported", effect=float(100 * estimate), ci=[float(ci[0]), float(ci[1])],
            p=float(p), prevalence=[float(value) for value in item["prevalence"]])
    _holm(report)
    # Descriptive validation requires the same-fold checkpoint on both sides.
    comparators = _comparators(projection, bound, slots, native_by_fold,
                               route_by_fold, columns, retinal)
    result = {"schema": "bran-cardiovascular-d12-aggregate-v1",
              "support": support, "slots": report, "comparators": comparators,
              "patient_values_exported": False,
              "bootstrap_draws_exported": False,
              "incident_event_claim": False,
              "independent_validation_claim": False}
    validate_report(result)
    return result


def evaluate(projection, bound, native_by_fold, route_by_fold, retinal_raw,
             retinal_observed, endpoint_names, *, seed=SEED):
    """Fit the fixed four-slot readout after the caller has checked the sources."""
    return _evaluate(projection, bound, native_by_fold, route_by_fold,
                     retinal_raw, retinal_observed, endpoint_names,
                     seed=seed, draws=DRAWS, min_valid=MIN_VALID)


def validate_report(report):
    require(type(report) is dict and set(report) == {
        "schema", "support", "slots", "comparators", "patient_values_exported",
        "bootstrap_draws_exported", "incident_event_claim",
        "independent_validation_claim"})
    require(report["schema"] == "bran-cardiovascular-d12-aggregate-v1"
            and all(report[name] is False for name in (
                "patient_values_exported", "bootstrap_draws_exported",
                "incident_event_claim", "independent_validation_claim")))
    d11.validate_support(report["support"])
    require(report["support"]["stage"] == "exact_retinal_route")
    require(type(report["slots"]) is dict and set(report["slots"]) == set(SLOTS))
    for name, slot in report["slots"].items():
        require(type(slot) is dict and set(slot) == {
            "status", "effect_percentage_points", "ci95_percentage_points",
            "p", "p_holm", "standardized_prevalence"}
            and slot["status"] in REASONS)
        if slot["status"] == "supported":
            limit = 100.0 if name in SLOTS[:2] else 200.0
            require(type(slot["effect_percentage_points"]) is float
                    and np.isfinite(slot["effect_percentage_points"])
                    and abs(slot["effect_percentage_points"]) <= limit
                    and type(slot["ci95_percentage_points"]) is list
                    and len(slot["ci95_percentage_points"]) == 2
                    and all(type(v) is float and np.isfinite(v) and abs(v) <= limit
                            for v in slot["ci95_percentage_points"])
                    and slot["ci95_percentage_points"][0] <= slot["ci95_percentage_points"][1]
                    and type(slot["p"]) is float and 0 <= slot["p"] <= 1
                    and type(slot["p_holm"]) is float and slot["p"] <= slot["p_holm"] <= 1
                    and type(slot["standardized_prevalence"]) is list
                    and len(slot["standardized_prevalence"]) == (2 if name in SLOTS[:2] else 4)
                    and all(type(v) is float and 0 <= v <= 1
                            for v in slot["standardized_prevalence"]))
        else:
            require(slot["effect_percentage_points"] is None
                    and slot["ci95_percentage_points"] is None and slot["p"] is None
                    and slot["standardized_prevalence"] is None
                    and type(slot["p_holm"]) is float and slot["p_holm"] == 1.0)
    require(type(report["comparators"]) is dict
            and set(report["comparators"]) == set(d11.HISTORIES))
    for column, history in enumerate(d11.HISTORIES):
        arms = report["comparators"][history]
        require(type(arms) is dict and set(arms) == set(ARMS))
        if report["slots"][SLOTS[column]]["status"] != "supported":
            require(all(value is None for value in arms.values()))
        else:
            require(all(value is not None for value in arms.values()))
        for value in arms.values():
            if value is None:
                continue
            require(type(value) is dict and set(value) == {
                "brier", "mean_predicted", "observed_prevalence"}
                and all(type(v) is float and 0 <= v <= 1 for v in value.values()))


__all__ = ("evaluate", "validate_report", "SLOTS", "ARMS")
