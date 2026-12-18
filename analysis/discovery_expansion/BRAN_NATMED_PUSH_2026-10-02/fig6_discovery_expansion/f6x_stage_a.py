"""Part B Stage A in AI-READI. The D2R Stage A procedure applied to canonical pairs 1 to 5.

No outcome enters here. Pair 1 is the D2R red-cell axis and must reproduce
attempt 3. ``freeze_pair1`` recomputes only the fixed pair 1 axes (the lines of
``d2r_pipeline.stage_a`` that define them) for runs without Part B.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import f6x_paths  # noqa: F401
import d2r_kernel as K
import d2r_pipeline as PIPE
import f6x_kernel as FK


def require(ok: bool, code: str) -> None:
    if not ok:
        raise K.ContractError(code)


@dataclass(frozen=True, repr=False)
class PairAxes:
    frozen: tuple          # FrozenAxis per pair, pair 1 first
    raw_frozen: tuple      # raw comparator FrozenAxis per pair
    scaler: K.RawScaler

    def __repr__(self):
        return "<PrivateF6XPairAxes>"

    def __reduce__(self):
        raise TypeError("f6x_private_axes_not_serialisable")


def _label(j: int, raw: bool) -> str:
    if j == 0:
        return "raw_blood_axis" if raw else "bran_blood_axis"
    return ("raw_blood_axis_pair" if raw else "bran_blood_axis_pair") + str(j + 1)


def _sign(rho: float, raw: bool) -> int:
    if raw:
        return 1 if (np.isfinite(rho) and rho >= 0) else -1   # D2R raw comparator rule
    return 1 if (not np.isfinite(rho) or rho >= 0) else -1    # D2R rule, exact zero mapped to plus one


def _checks(A: PIPE.StageAData, P: dict):
    pa = P["stage_a"]
    require(len(A.blood) >= pa["minimum_participants"], "d2r_stage_a_too_few_participants")
    levels = PIPE._site_levels(A.site)
    require(len(levels) >= 2, "d2r_stage_a_single_site")
    counts = {lv: int(np.sum(A.site == lv)) for lv in levels}
    require(min(counts.values()) >= pa["minimum_per_site"], "d2r_stage_a_site_support")
    return levels, counts


def _freeze(A, fits, levels, raw_z=None):
    """Orient and fix every pair. Returns (list of fixed axes, signs, in-sample oriented scores, rho_sg list)."""
    zx, _ = PIPE._designs(A, levels)
    x = A.blood if raw_z is None else raw_z
    frozen, signs, scores, rhos = [], [], [], []
    for j, fit in enumerate(fits):
        s = K.blood_scores(fit, x, zx)
        rho = K.spearman(s, A.study_group)
        sign = _sign(rho, raw_z is not None)
        frozen.append(K.freeze_axis(fit, sign, levels, A.site, x, A.age, _label(j, raw_z is not None)))
        signs.append(sign)
        scores.append(sign * s)
        rhos.append(rho)
    return frozen, signs, scores, rhos


def freeze_pair1(A: PIPE.StageAData, P: dict) -> PairAxes:
    """Same calls and order as d2r_pipeline.stage_a for the fixed and raw comparator axes of pair 1."""
    levels, _ = _checks(A, P)
    k = P["stage_a"]["n_pcs"]
    zx, zy = PIPE._designs(A, levels)
    fit = K.fit_axis(A.blood, A.eye, zx, zy, k)
    rho = K.spearman(K.blood_scores(fit, A.blood, zx), A.study_group)
    require(np.isfinite(rho) and rho != 0, "d2r_orientation_undefined")
    frozen = K.freeze_axis(fit, 1 if rho > 0 else -1, levels, A.site, A.blood, A.age, "bran_blood_axis")
    scaler = K.fit_raw_scaler(A.raw_log, A.raw_observed)
    raw_z = K.apply_raw_scaler(scaler, A.raw_log, A.raw_observed)
    raw_fit = K.fit_axis(raw_z, A.eye, zx, zy, min(k, raw_z.shape[1]))
    raw_rho = K.spearman(K.blood_scores(raw_fit, raw_z, zx), A.study_group)
    raw_frozen = K.freeze_axis(raw_fit, 1 if (np.isfinite(raw_rho) and raw_rho >= 0) else -1, levels, A.site, raw_z,
                               A.age, "raw_blood_axis")
    return PairAxes((frozen,), (raw_frozen,), scaler)


def _r(v, nd=4):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def stage_a_pairs(A: PIPE.StageAData, P: dict, n_pairs: int, log) -> tuple[dict, PairAxes, list]:
    """Pairs 1 to ``n_pairs`` with cross-fitting, null, bootstrap, leave-one-site-out checks and raw comparators.

    Returns the aggregate summary, the fixed axes and the per-pair check inputs.
    """
    pa = P["stage_a"]
    levels, counts = _checks(A, P)
    k = pa["n_pcs"]
    zx, zy = PIPE._designs(A, levels)
    log("part_b_stage_a_fit")
    fits = FK.fit_axis_pairs(A.blood, A.eye, zx, zy, k, n_pairs)
    frozen, signs, s_resid, rho_sg = _freeze(A, fits, levels)
    s_frozen = [K.apply_frozen(f, A.blood, A.age) for f in frozen]
    s_eye = [signs[j] * K.eye_scores(fits[j], A.eye, zy) for j in range(n_pairs)]

    scaler = K.fit_raw_scaler(A.raw_log, A.raw_observed)
    raw_z = K.apply_raw_scaler(scaler, A.raw_log, A.raw_observed)
    raw_k = min(k, raw_z.shape[1])
    raw_fits = FK.fit_axis_pairs(raw_z, A.eye, zx, zy, raw_k, n_pairs)
    raw_frozen, _, _, _ = _freeze(A, raw_fits, levels, raw_z=raw_z)

    log("part_b_stage_a_crossfit")
    partitions = K.stratified_partitions(A.site, pa["crossfit"]["inner_folds"], pa["crossfit"]["repeats"],
                                         pa["crossfit"]["seed"])
    observed = FK.crossfit_pairs(A.blood, A.eye, zx, zy, partitions, k, n_pairs)
    raw_coupling = FK.crossfit_pairs(raw_z, A.eye, zx, zy, partitions, raw_k, n_pairs)
    agefree = FK.crossfit_pairs(A.blood_agefree, A.eye_agefree, zx, zy, partitions, k, n_pairs)
    log("part_b_stage_a_image_swap_null")
    strata = K.swap_strata(A.site, A.age, pa["null"]["age_band_width"], pa["null"]["age_band_start"])
    null = FK.image_swap_null_pairs(A.blood, A.eye, zx, zy, partitions, k, n_pairs, strata,
                                    pa["null"]["permutations"], pa["null"]["seed"],
                                    [o["coupling"] for o in observed],
                                    callback=lambda b, t: log.progress("part_b_stage_a_image_swap_null", f"{b} of {t}"))
    log("part_b_stage_a_bootstrap")
    boot = FK.bootstrap_pairs(A.blood, A.eye, zx, zy, k, n_pairs, A.site, s_resid, [f.wx for f in frozen],
                              pa["bootstrap"]["draws"], pa["bootstrap"]["seed"],
                              pa["bootstrap"]["minimum_valid_fraction"],
                              callback=lambda b, t: log.progress("part_b_stage_a_bootstrap", f"{b} of {t}"))

    log("part_b_stage_a_robustness")
    loso = [{} for _ in range(n_pairs)]
    for i, lv in enumerate(levels):
        keep = A.site != lv
        sub = tuple(x for x in levels if x != lv)
        zxs = K.nuisance_design(A.age[keep], A.site[keep], sub)
        zys = K.nuisance_design(A.age[keep], A.site[keep], sub, extra=A.eye_extra[keep])
        try:
            f2 = FK.fit_axis_pairs(A.blood[keep], A.eye[keep], zxs, zys, k, n_pairs)
            for j in range(n_pairs):
                fz = K.freeze_axis(f2[j], 1, sub, A.site[keep], A.blood[keep], A.age[keep], "loso")
                loso[j][f"site_{i + 1}"] = round(abs(K.pearson(K.apply_frozen(fz, A.blood, A.age), s_frozen[j])), 3)
        except K.ContractError:
            for j in range(n_pairs):
                loso[j][f"site_{i + 1}"] = None
    keep = ~A.eye_disease
    no_eye = [None] * n_pairs
    if K.floor20(keep.sum()) is not None and keep.sum() >= pa["minimum_participants"] // 2:
        zxs = K.nuisance_design(A.age[keep], A.site[keep], levels)
        zys = K.nuisance_design(A.age[keep], A.site[keep], levels, extra=A.eye_extra[keep])
        try:
            f3 = FK.fit_axis_pairs(A.blood[keep], A.eye[keep], zxs, zys, k, n_pairs)
            for j in range(n_pairs):
                fz = K.freeze_axis(f3[j], 1, levels, A.site[keep], A.blood[keep], A.age[keep], "no_eye_disease")
                no_eye[j] = round(abs(K.pearson(K.apply_frozen(fz, A.blood, A.age), s_frozen[j])), 3)
        except K.ContractError:
            pass

    pairs = {}
    gate_inputs = []
    for j in range(n_pairs):
        f = frozen[j]
        pairs[f"pair_{j + 1}"] = {
            "frozen_direction_sha256": f.sha256,
            "raw_comparator_direction_sha256": raw_frozen[j].sha256,
            "orientation_spearman_with_study_group_before_sign": _r(rho_sg[j]),
            "orientation_sign": int(signs[j]),
            "insample_canonical_correlation": _r(fits[j].rho),
            "frozen_score_corr_with_age": _r(K.pearson(s_frozen[j], A.age)),
            "frozen_score_corr_with_pair_1": _r(K.pearson(s_frozen[j], s_frozen[0])),
            "eye_score_spearman_with_study_group": _r(K.spearman(s_eye[j], A.study_group)),
            "aireadi_score_iqr_over_sd": _r(f.reference_iqr / f.reference_sd),
            "field_loadings_aireadi": K.field_loadings(s_frozen[j], A.raw_log, A.raw_observed),
            "crossfit_coupling": {key: (_r(v) if isinstance(v, float) else v) for key, v in observed[j].items()},
            "image_swap_null": {key: (_r(v) if isinstance(v, float) else v) for key, v in null[j].items()},
            "bootstrap": {key: (_r(v) if isinstance(v, float) else v) for key, v in boot[j].items()},
            "robustness": {"leave_one_site_out_abs_score_correlation": loso[j],
                           "excluding_recorded_eye_disease_abs_score_correlation": no_eye[j],
                           "age_masked_states_crossfit_coupling": _r(agefree[j]["coupling"])},
            "raw_comparator": {"crossfit_coupling": _r(raw_coupling[j]["coupling"]),
                               "bran_minus_raw_crossfit_coupling": _r(observed[j]["coupling"]
                                                                      - raw_coupling[j]["coupling"]),
                               "insample_canonical_correlation": _r(raw_fits[j].rho),
                               "frozen_score_corr_with_bran_frozen_score": _r(K.pearson(
                                   K.apply_frozen(raw_frozen[j], raw_z, A.age), s_frozen[j]))},
        }
        gate_inputs.append({"coupling": observed[j]["coupling"], "null_q95": null[j]["null_q95"],
                            "p_value": null[j]["p_value"],
                            "bootstrap_median": boot[j]["score_correlation_median"],
                            "bootstrap_enough_valid": boot[j]["enough_valid_draws"],
                            "iqr_over_sd": f.reference_iqr / f.reference_sd})
    summary = {"participants_floor20": K.floor20(len(A.blood)), "site_count": len(levels),
               "sites_with_at_least_20": int(sum(v >= 20 for v in counts.values())),
               "pairs": pairs}
    return summary, PairAxes(tuple(frozen), tuple(raw_frozen), scaler), gate_inputs


def pair1_replay(summary: dict, attempt3_stage_a: dict) -> dict:
    """Pair 1 statistics against attempt 3, both rounded to four decimals as attempt 3 stored them."""
    p1 = summary["pairs"]["pair_1"]
    checks = {
        "crossfit_coupling": (p1["crossfit_coupling"]["coupling"], attempt3_stage_a["crossfit_coupling"]["coupling"]),
        "null_q95": (p1["image_swap_null"]["null_q95"], attempt3_stage_a["image_swap_null"]["null_q95"]),
        "null_p_value": (p1["image_swap_null"]["p_value"], attempt3_stage_a["image_swap_null"]["p_value"]),
        "bootstrap_median": (p1["bootstrap"]["score_correlation_median"],
                             attempt3_stage_a["bootstrap"]["score_correlation_median"]),
    }
    out = {name: {"recomputed": a, "attempt3": b, "equal": a is not None and b is not None and abs(a - b) < 1e-9}
           for name, (a, b) in checks.items()}
    out["all_equal"] = all(v["equal"] for v in out.values())
    return out


def pair_gates(gate_inputs: list, spread: dict, P: dict) -> dict:
    """D2R Stage A checks per pair. ``spread`` maps pair label to cohort name to exact spread values."""
    pa = P["stage_a"]
    lo, hi = pa["spread"]["sd_ratio_range"]
    out = {}
    for j, g in enumerate(gate_inputs):
        label = f"pair_{j + 1}"
        coupling_ok = bool(g["p_value"] <= pa["null"]["alpha"] and g["coupling"] > g["null_q95"])
        stability_ok = bool(g["bootstrap_enough_valid"] and g["bootstrap_median"] >= pa["bootstrap"]["gate_median_min"])
        iqr_lo, iqr_hi = pa["spread"]["aireadi_iqr_over_sd_range"]
        iqr_ok = bool(iqr_lo <= g["iqr_over_sd"] <= iqr_hi)
        cohorts = {name: bool(lo <= v["sd_ratio_to_aireadi"] <= hi
                              and v["weighted_fraction_outside_aireadi_central_98"]
                              <= pa["spread"]["max_fraction_outside_aireadi_central98"])
                   for name, v in spread[label].items()}
        spread_ok = bool(iqr_ok and cohorts and all(cohorts.values()))
        out[label] = {"coupling_above_image_swap_null": coupling_ok, "bootstrap_stability": stability_ok,
                      "spread": spread_ok, "spread_aireadi_iqr_over_sd_ok": iqr_ok, "spread_cohorts": cohorts,
                      "all_passed": bool(coupling_ok and stability_ok and spread_ok)}
    return out
