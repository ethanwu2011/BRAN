"""Outcome models of F6X. They run only after every outcome-free check is recorded.

Part A uses the KNHANES model family (survey-weighted least squares) with the
D2R design variance. Parts B, C and D use the D2R survey-weighted Breslow Cox
model, base covariates, sparse-cell rule, 19-lab construction and event
minimums, imported unchanged.
"""
from __future__ import annotations

import numpy as np

import f6x_paths  # noqa: F401
import d2r_kernel as DK
import d2r_pipeline as PIPE
import d2r_survey as S
import knm_kernel as KN
import f6x_kernel as FK
import f6x_protocol as FP


def require(ok: bool, code: str) -> None:
    if not ok:
        raise DK.ContractError(code)


# Part A, survey-weighted least squares in the KNHANES model family
def _design_matrix(reported: list, covariates: np.ndarray, extra=None):
    """[intercept, reported columns, covariates without their intercept, extra], zero-variance extras dropped."""
    n = len(covariates)
    parts = [np.ones((n, 1))] + [np.asarray(c, np.float64)[:, None] for c in reported]
    cov = covariates[:, 1:] if covariates.shape[1] > 1 else np.zeros((n, 0))
    parts.append(cov)
    if extra is not None:
        parts.append(np.asarray(extra, np.float64))
    x = np.column_stack(parts)
    keep = np.std(x, axis=0) > 0
    keep[: 1 + len(reported)] = True
    return x[:, keep]


def linear_model(y, reported: list, covariates, w, design_index, design, extra=None, native_scale=None,
                 minimum: int = 200) -> dict:
    """Fit y on reported exposures, covariates and extras. Returns one summary per reported column."""
    n = len(y)
    if K_floor(n) is None or n < minimum:
        return {"status": "not_fitted_too_few_participants", "participants_floor20": K_floor(n)}
    try:
        x = _design_matrix(reported, covariates, extra)
        fit = FK.survey_wls(y, x, w, design_index, design)
    except (DK.ContractError, S.SurveyError, np.linalg.LinAlgError):
        return {"status": "technical_failure_model_not_estimable", "participants_floor20": K_floor(n)}
    return {"status": "fitted", "participants_floor20": K_floor(n),
            "per_sd": [FK.linear_summary(fit, 1 + j, native_scale) for j in range(len(reported))]}


def K_floor(n):
    return DK.floor20(int(n))


def knhanes_covariates(age, female, with_sex: bool = True) -> np.ndarray:
    c = KN.reference_design(age, female)
    return c if with_sex else c[:, :3]


def _first_interval(model) -> dict | None:
    """Summary of the first reported column of a fitted Part A model, or None."""
    if not model or model.get("status") != "fitted":
        return None
    per = model.get("per_sd") or []
    if not per or any(per[0].get(k) is None for k in ("estimate", "ci95_low", "ci95_high")):
        return None
    return per[0]


def _excludes_zero_same_side(item, negative: bool) -> bool:
    if item is None:
        return False
    return bool(item["ci95_high"] < 0) if negative else bool(item["ci95_low"] > 0)


def _includes_zero(item) -> bool:
    return bool(item is not None and item["ci95_low"] <= 0 <= item["ci95_high"])


def _triple(item):
    return None if item is None else [item["estimate"], item["ci95_low"], item["ci95_high"]]


PART_A_READING_RULE = (
    "DISCOVERY_PROTOCOL.md section 7 reading. A BRAN-specific US finding needs the estimand replicated in US "
    "adults, its interval with the 19 raw labs excluding zero on the side of the primary estimate, and either "
    "a raw-analog interval that includes zero or a BRAN interval beside the raw analog that still excludes zero "
    "on that side. A replicated estimand that misses this rule is the shared laboratory signal. Section 7 states "
    "the rule for A1. A2 uses the same rule with A2 in place of A1.")


def part_a_reading(code: str, entry: dict, secondary: dict) -> dict:
    """Section 7 reading rule for one Part A estimand. Unfitted models count against the BRAN-specific call."""
    primary = _first_interval(entry)
    replicated = bool(entry.get("replicated_in_us_adults"))
    negative = bool(primary is not None and primary["estimate"] < 0)
    labs19 = _first_interval(secondary.get("plus_19_raw_labs"))
    raw = _first_interval(secondary.get("raw_analog_alone"))
    beside = _first_interval(secondary.get("bran_beside_raw_analog"))  # BRAN is the first reported column
    beyond = bool(primary is not None and _excludes_zero_same_side(labs19, negative))
    raw_null = _includes_zero(raw)
    beside_holds = bool(primary is not None and _excludes_zero_same_side(beside, negative))
    specific = bool(replicated and beyond and (raw_null or beside_holds))
    if specific:
        category = "bran_specific_us_finding"
    elif replicated:
        category = "shared_laboratory_signal"
    else:
        category = "not_replicated"
    return {"replicated_in_us_adults": replicated,
            "beyond_19_raw_labs": beyond,
            "raw_analog_interval_includes_zero": raw_null,
            "bran_beside_raw_analog_excludes_zero_same_side": beside_holds,
            "bran_specific_us_finding": specific,
            "category": category,
            "plus_19_raw_labs_per_sd": _triple(labs19),
            "raw_analog_alone_per_sd": _triple(raw),
            "bran_beside_raw_analog_per_sd": _triple(beside),
            "rule_named_in_protocol_for": "A1",
            "rule_applied_to": code,
            "rule": PART_A_READING_RULE}


def part_a_models(ctx: dict, P: dict) -> dict:
    """All Part A models for one exposure pair set. ``ctx`` holds private frame-aligned arrays.

    ctx keys. frame, rows_primary, rows_40_79, combined, maximum, bran (n, 4), raw (n, 4), frozen (FrozenKnhanes),
    extras (Extras), z13, obs13, design, design_index, bran_alt_ast (n, 4) or None.
    """
    frame = ctx["frame"]
    pa = P["part_a"]
    minimum = pa["minimum_participants_per_model"]
    fk = ctx["frozen"]
    ex = ctx["extras"]

    def zfrozen(values, name):
        return (values - fk.mean[name]) / fk.sd[name]

    def analysis(rows, outcome):
        keep = rows & np.isfinite(outcome)
        return keep

    def fit(rows, outcome, exposures: list, extra=None, with_sex=True, own_sd=False, min_n=minimum):
        """``exposures`` lists (name, frame-aligned values). ``extra`` is a frame-aligned matrix or the
        string labs19, which builds the D2R 19-lab block within the analysis rows of this model."""
        keep = analysis(rows, outcome)
        for _, values in exposures:
            keep = keep & np.isfinite(values)
        if extra is not None and not isinstance(extra, str):
            keep = keep & np.isfinite(extra).all(axis=1)
        if keep.sum() < min_n or K_floor(keep.sum()) is None:
            return {"status": "not_fitted_too_few_participants", "participants_floor20": K_floor(keep.sum()),
                    "exposures": [name for name, _ in exposures]}
        try:
            y = outcome[keep]
            w = frame.weight[keep]
            _, sdy = FK.weighted_mean_sd(y, w)
            cols = []
            for name, values in exposures:
                v = values[keep]
                if own_sd:
                    mu, sd = FK.weighted_mean_sd(v, w)
                    cols.append((v - mu) / sd)
                else:
                    cols.append(zfrozen(v, name))
            if isinstance(extra, str):
                require(extra == "labs19", "f6x_unknown_extra")
                z, miss = PIPE._labs_z(frame, keep, w)
                xextra = np.column_stack([z, miss])
            else:
                xextra = None if extra is None else extra[keep]
            cov = knhanes_covariates(frame.age_value[keep], frame.female[keep].astype(np.float64), with_sex)
        except DK.ContractError:
            return {"status": "technical_failure_model_not_estimable", "participants_floor20": K_floor(keep.sum()),
                    "exposures": [name for name, _ in exposures]}
        res = linear_model(y / sdy, cols, cov, w, ctx["design_index"][keep], ctx["design"], xextra,
                           native_scale=sdy, minimum=min_n)
        res["outcome_weighted_sd_kg"] = round(float(sdy), 4)
        res["exposures"] = [name for name, _ in exposures]
        return res

    bran = {e: ctx["bran"][:, j] for j, e in enumerate(FP.EXPOSURES)}
    raw = {e: ctx["raw"][:, j] for j, e in enumerate(FP.RAW_EXPOSURES)}
    combined, maximum = ctx["combined"], ctx["maximum"]
    rp, r4079 = ctx["rows_primary"], ctx["rows_40_79"]
    rows_any = r4079 & np.isfinite(combined)
    glu_missing = (~ctx["obs13"][:, list(FP.K13_FIELDS).index("glucose")]).astype(np.float64)
    labs13 = np.column_stack([ctx["z13"], glu_missing])
    anthro = np.full((frame.n, 2), np.nan)
    for j, arr in enumerate((ex.height, ex.bmi)):
        ok = rows_any & np.isfinite(arr)
        if ok.sum() >= 20:
            mu, sd = FK.weighted_mean_sd(arr[ok], frame.weight[ok])
            anthro[ok, j] = (arr[ok] - mu) / sd
    race = np.column_stack([(frame.race == c).astype(np.float64) for c in (1, 2, 4, 5)])

    out = {"frames": {}, "estimands": {}, "secondary": {}, "descriptive_other_axes": {}}
    for label, rows, outcome in (("primary_65_79_combined", rp, combined), ("age_40_79_combined", r4079, combined),
                                 ("primary_65_79_maximum", rp, maximum)):
        keep = rows & np.isfinite(outcome)
        item = {"participants_floor20": K_floor(keep.sum())}
        if keep.sum() >= 20:
            mu, sd = FK.weighted_mean_sd(outcome[keep], frame.weight[keep])
            item.update({"outcome_weighted_mean_kg": round(mu, 3), "outcome_weighted_sd_kg": round(sd, 3)})
        out["frames"][label] = item

    pvals = {}
    for code, e in (("A1", "bran_shared_pc2"), ("A2", "bran_reference_distance")):
        if not ctx["gated"].get(e, False):
            out["estimands"][code] = {"exposure": e, "status": "not_run_transport_gate_failed"}
            pvals[code] = 1.0
            continue
        primary = fit(rp, combined, [(e, bran[e])])
        entry = {"exposure": e, **primary}
        p = primary["per_sd"][0]["p_value"] if primary.get("status") == "fitted" else None
        pvals[code] = 1.0 if p is None else float(p)
        out["estimands"][code] = entry
        ra = FP.raw_analog(e)
        sec = {
            "raw_analog_alone": fit(rp, combined, [(ra, raw[ra])]),
            "bran_beside_raw_analog": fit(rp, combined, [(e, bran[e]), (ra, raw[ra])]),
            "plus_19_raw_labs": fit(rp, combined, [(e, bran[e])], extra="labs19"),
            "plus_13_knhanes_lab_z": fit(rp, combined, [(e, bran[e])], extra=labs13),
            "plus_height_and_bmi": fit(rp, combined, [(e, bran[e])], extra=anthro),
            "plus_race_and_ethnicity": fit(rp, combined, [(e, bran[e])], extra=race),
            "per_nhanes_own_sd": fit(rp, combined, [(e, bran[e])], own_sd=True),
            "maximum_grip_outcome": fit(rp, maximum, [(e, bran[e])]),
            "age_40_79": fit(r4079, combined, [(e, bran[e])]),
            "women": fit(rp & (frame.female == 1), combined, [(e, bran[e])], with_sex=False),
            "men": fit(rp & (frame.female == 0), combined, [(e, bran[e])], with_sex=False),
            "non_hispanic_asian_40_79": fit(r4079 & (ex.ridreth3 == 6), combined, [(e, bran[e])],
                                            min_n=pa["asian_subgroup_minimum_participants"]),
        }
        if ctx.get("bran_alt_ast") is not None:
            j = FP.EXPOSURES.index(e)
            sec["alt_ast_shown_override"] = fit(rp, combined, [(e, ctx["bran_alt_ast"][:, j])])
        else:
            sec["alt_ast_shown_override"] = {"status": "not_run"}
        out["secondary"][e] = sec
    holm = S.holm(pvals)
    for code in ("A1", "A2"):
        entry = out["estimands"][code]
        entry["holm_p_value"] = holm.get(code)
        est = (entry.get("per_sd") or [{}])[0]
        entry["replicated_in_us_adults"] = bool(entry.get("status") == "fitted" and holm.get(code) is not None
                                                and holm[code] < 0.05 and est.get("estimate", 0) < 0)
        entry["reading"] = part_a_reading(code, entry, out["secondary"].get(entry["exposure"]) or {})
    for e in ("bran_shared_pc1", "bran_shared_pc3"):
        out["descriptive_other_axes"][e] = fit(rp, combined, [(e, bran[e])])
    return out


# Cox helpers for Parts B, C and D
def cox_fit(frame, rows, months, ev, design, reported: list, bxe, extra=None) -> dict:
    """One survey Cox model. ``reported`` lists (name, array over the analytic rows)."""
    cols = [np.asarray(a, np.float64)[:, None] for _, a in reported] + [bxe]
    if extra is not None:
        cols.append(extra)
    x = np.column_stack(cols)
    keep = np.std(x, axis=0) > 0
    keep[: len(reported)] = True
    try:
        fit = S.survey_cox(months, ev, x[:, keep], frame.weight[rows], frame.cycle_index[rows],
                           frame.design_index[rows], design)
    except (S.SurveyError, np.linalg.LinAlgError):
        return {"status": "technical_failure_model_not_estimable"}
    out = {"status": "fitted"}
    for j, (name, _) in enumerate(reported):
        out[name + "_per_sd"] = S.ratio_summary(fit, j)
    return out


def analytic_rows(frame, domain, mort) -> np.ndarray:
    require(int((domain & mort.eligible & ~np.isfinite(mort.months)).sum()) == 0,
            "d2r_mortality_examined_followup_missing")
    return domain & mort.eligible & np.isfinite(mort.months) & (mort.months >= 0)


def cox_endpoint(frame, rows, mort, ev, minimum, design, specs: dict, rule) -> dict:
    """Stage 0 count screen then every model in ``specs`` (label to (reported, use_labs))."""
    count = int(ev.sum())
    entry = {"events_floor20": DK.floor20(count), "minimum_events": minimum}
    if count < minimum:
        entry["status"] = "not_fitted_stage0_insufficient_events"
        return entry
    base_x, base_names, _ = PIPE.base_covariates(frame, rows)
    sparse, merged = PIPE.sparse_level_mask(base_x, base_names, ev, rule)
    entry["covariate_levels_merged_into_reference"] = merged
    bxe = base_x[:, sparse]
    labs = None
    models = {}
    for label, (reported, use_labs) in specs.items():
        extra = None
        if use_labs:
            if labs is None:
                z, miss = PIPE._labs_z(frame, rows, frame.weight[rows])
                labs = np.column_stack([z, miss])
            extra = labs
        models[label] = cox_fit(frame, rows, mort.months[rows], ev, design, reported, bxe, extra)
    entry["status"] = "fitted"
    entry["models"] = models
    return entry


def standardise_in(values, rows, w) -> np.ndarray:
    out = np.full(len(values), np.nan)
    mu, sd = FK.weighted_mean_sd(values[rows], w[rows])
    out[rows] = (values[rows] - mu) / sd
    return out
