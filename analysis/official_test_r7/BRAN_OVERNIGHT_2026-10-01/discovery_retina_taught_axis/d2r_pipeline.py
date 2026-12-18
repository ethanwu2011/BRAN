"""D2R analysis pipeline shared by selftest and execute modes.

A backend supplies in-memory arrays. This module runs Stage A (no outcome) and
the outcome-free gates. Only if the gates pass does it open outcome data
through ``backend.mortality`` and fit the prespecified Stage B models. It
returns a dictionary of aggregates.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import math
import time

import numpy as np

import d2r_kernel as K
import d2r_survey as S
from d2r_nhanes import CohortFrame, FIELDS, MortalityFrame, RACE_LEVELS

ERROR = "d2r_pipeline_contract_failed"
GATE_NAMES = ("coupling_above_image_swap_null", "bootstrap_stability", "spread")


def require(ok: bool, code: str = ERROR) -> None:
    if not ok:
        raise K.ContractError(code)


@dataclass(frozen=True, repr=False)
class StageAData:
    blood: np.ndarray
    eye: np.ndarray
    blood_agefree: np.ndarray
    eye_agefree: np.ndarray
    age: np.ndarray
    site: np.ndarray
    eye_extra: np.ndarray
    eye_extra_names: tuple
    study_group: np.ndarray
    eye_disease: np.ndarray
    raw_log: np.ndarray
    raw_observed: np.ndarray
    support: dict

    def __post_init__(self):
        n = len(self.blood)
        require(self.blood.shape == self.eye.shape == (n, K.BLOCK_WIDTH), "d2r_stage_a_block_shape")
        require(self.blood_agefree.shape == self.eye_agefree.shape == (n, K.BLOCK_WIDTH), "d2r_stage_a_agefree")
        for name in ("age", "site", "study_group", "eye_disease"):
            require(getattr(self, name).shape == (n,), "d2r_stage_a_vector_" + name)
        require(self.eye_extra.ndim == 2 and len(self.eye_extra) == n
                and self.eye_extra.shape[1] == len(self.eye_extra_names), "d2r_stage_a_eye_extra")
        require(self.raw_log.shape == self.raw_observed.shape == (n, len(K.BLOOD_FIELDS)), "d2r_stage_a_raw")
        require(np.isfinite(self.blood).all() and np.isfinite(self.eye).all() and np.isfinite(self.age).all(),
                "d2r_stage_a_nonfinite")
        require(np.isin(self.study_group, (0, 1, 2)).all(), "d2r_stage_a_study_group_codes")
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray):
                c = v.copy()
                c.setflags(write=False)
                object.__setattr__(self, f.name, c)

    def __repr__(self):
        return "<PrivateD2RStageAData>"

    def __reduce__(self):
        raise TypeError("d2r_private_stage_a_not_serialisable")


class PhaseLog:
    def __init__(self, progress):
        self.started = time.monotonic()
        self.entries = []
        self.progress = progress

    def __call__(self, phase: str, detail: str = "") -> None:
        elapsed = round(time.monotonic() - self.started, 1)
        self.entries.append({"phase": phase, "elapsed_seconds": elapsed})
        self.progress(phase, detail)


# Stage A
def _site_levels(site) -> tuple:
    return tuple(sorted(str(s) for s in np.unique(site)))


def _designs(A: StageAData, levels):
    zx = K.nuisance_design(A.age, A.site, levels)
    zy = K.nuisance_design(A.age, A.site, levels, extra=A.eye_extra)
    return zx, zy


def stage_a(A: StageAData, P: dict, log: PhaseLog) -> tuple:
    pa = P["stage_a"]
    n = len(A.blood)
    require(n >= pa["minimum_participants"], "d2r_stage_a_too_few_participants")
    levels = _site_levels(A.site)
    require(len(levels) >= 2, "d2r_stage_a_single_site")
    site_counts = {lv: int(np.sum(A.site == lv)) for lv in levels}
    require(min(site_counts.values()) >= pa["minimum_per_site"], "d2r_stage_a_site_support")
    k = pa["n_pcs"]
    zx, zy = _designs(A, levels)
    log("stage_a_fit")
    fit = K.fit_axis(A.blood, A.eye, zx, zy, k)
    s_blood = K.blood_scores(fit, A.blood, zx)
    s_eye = K.eye_scores(fit, A.eye, zy)
    rho_sg = K.spearman(s_blood, A.study_group)
    require(np.isfinite(rho_sg) and rho_sg != 0, "d2r_orientation_undefined")
    sign = 1 if rho_sg > 0 else -1
    frozen = K.freeze_axis(fit, sign, levels, A.site, A.blood, A.age, "bran_blood_axis")
    s_frozen = K.apply_frozen(frozen, A.blood, A.age)
    s_resid = sign * s_blood

    log("stage_a_crossfit")
    partitions = K.stratified_partitions(A.site, pa["crossfit"]["inner_folds"], pa["crossfit"]["repeats"],
                                         pa["crossfit"]["seed"])
    observed = K.crossfit_coupling(A.blood, A.eye, zx, zy, partitions, k)
    log("stage_a_image_swap_null")
    strata = K.swap_strata(A.site, A.age, pa["null"]["age_band_width"], pa["null"]["age_band_start"])
    null = K.image_swap_null(A.blood, A.eye, zx, zy, partitions, k, strata, pa["null"]["permutations"],
                             pa["null"]["seed"], observed["coupling"],
                             callback=lambda b, t: log.progress("stage_a_image_swap_null", f"{b} of {t}"))
    log("stage_a_bootstrap")
    boot = K.bootstrap_stability(A.blood, A.eye, zx, zy, k, A.site, s_resid, frozen.wx,
                                 pa["bootstrap"]["draws"], pa["bootstrap"]["seed"],
                                 pa["bootstrap"]["minimum_valid_fraction"],
                                 callback=lambda b, t: log.progress("stage_a_bootstrap", f"{b} of {t}"))

    log("stage_a_robustness")
    robustness = {}
    # Leave one site out. Sites are reported by sorted position, not name.
    loso = {}
    for i, lv in enumerate(levels):
        keep = A.site != lv
        sub_levels = tuple(x for x in levels if x != lv)
        zxs = K.nuisance_design(A.age[keep], A.site[keep], sub_levels)
        zys = K.nuisance_design(A.age[keep], A.site[keep], sub_levels, extra=A.eye_extra[keep])
        try:
            f2 = K.fit_axis(A.blood[keep], A.eye[keep], zxs, zys, k)
            fz = K.freeze_axis(f2, 1, sub_levels, A.site[keep], A.blood[keep], A.age[keep], "loso")
            loso[f"site_{i + 1}"] = round(abs(K.pearson(K.apply_frozen(fz, A.blood, A.age), s_frozen)), 3)
        except K.ContractError:
            loso[f"site_{i + 1}"] = None
    robustness["leave_one_site_out_abs_score_correlation"] = loso
    keep = ~A.eye_disease
    if K.floor20(keep.sum()) is not None and keep.sum() >= pa["minimum_participants"] // 2:
        zxs = K.nuisance_design(A.age[keep], A.site[keep], levels)
        zys = K.nuisance_design(A.age[keep], A.site[keep], levels, extra=A.eye_extra[keep])
        try:
            f3 = K.fit_axis(A.blood[keep], A.eye[keep], zxs, zys, k)
            fz = K.freeze_axis(f3, 1, levels, A.site[keep], A.blood[keep], A.age[keep], "no_eye_disease")
            value = round(abs(K.pearson(K.apply_frozen(fz, A.blood, A.age), s_frozen)), 3)
        except K.ContractError:
            value = None
    else:
        value = None
    robustness["excluding_recorded_eye_disease"] = {
        "abs_score_correlation": value, "participants_floor20": K.floor20(keep.sum())}
    agefree = K.crossfit_coupling(A.blood_agefree, A.eye_agefree, zx, zy, partitions, k)
    robustness["age_masked_states_crossfit_coupling"] = round(agefree["coupling"], 4)

    # Raw-input comparator on the same eye block and nuisance designs.
    scaler = K.fit_raw_scaler(A.raw_log, A.raw_observed)
    raw_z = K.apply_raw_scaler(scaler, A.raw_log, A.raw_observed)
    raw_k = min(k, raw_z.shape[1])
    raw_fit = K.fit_axis(raw_z, A.eye, zx, zy, raw_k)
    raw_rho_sg = K.spearman(K.blood_scores(raw_fit, raw_z, zx), A.study_group)
    raw_sign = 1 if (np.isfinite(raw_rho_sg) and raw_rho_sg >= 0) else -1
    raw_frozen = K.freeze_axis(raw_fit, raw_sign, levels, A.site, raw_z, A.age, "raw_blood_axis")
    raw_coupling = K.crossfit_coupling(raw_z, A.eye, zx, zy, partitions, raw_k)

    sd = frozen.reference_sd
    group_means = {}
    for g, label in enumerate(("healthy", "prediabetes_lifestyle", "diabetes_oral_or_insulin")):
        rows = A.study_group == g
        cnt = K.floor20(rows.sum())
        group_means[label] = {"participants_floor20": cnt,
                              "mean_score_in_aireadi_sd": (round(float(np.mean(s_frozen[rows]) / sd), 3)
                                                           if cnt is not None else None)}
    result = {
        "participants_floor20": K.floor20(n),
        "site_count": len(levels),
        "sites_with_at_least_20": int(sum(v >= 20 for v in site_counts.values())),
        "support": A.support,
        "eye_nuisance_extra_columns": list(A.eye_extra_names),
        "frozen_direction_sha256": frozen.sha256,
        "raw_comparator_direction_sha256": raw_frozen.sha256,
        "orientation_spearman_with_study_group_before_sign": round(rho_sg, 4),
        "orientation_sign": sign,
        "frozen_score_spearman_with_study_group": round(K.spearman(s_frozen, A.study_group), 4),
        "eye_score_spearman_with_study_group": round(K.spearman(sign * s_eye, A.study_group), 4),
        "frozen_score_corr_with_age": round(K.pearson(s_frozen, A.age), 4),
        "insample_first_canonical_correlation": round(fit.rho, 4),
        "blood_block_variance_in_top_pcs": round(fit.explained_x, 4),
        "eye_block_variance_in_top_pcs": round(fit.explained_y, 4),
        "aireadi_score_iqr_over_sd": round(frozen.reference_iqr / frozen.reference_sd, 4),
        "score_by_study_group": group_means,
        "field_loadings_aireadi": K.field_loadings(s_frozen, A.raw_log, A.raw_observed),
        "crossfit_coupling": {k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in observed.items()},
        "image_swap_null": {k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in null.items()},
        "bootstrap": {k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in boot.items()},
        "robustness": robustness,
        "raw_comparator": {
            "crossfit_coupling": round(raw_coupling["coupling"], 4),
            "bran_minus_raw_crossfit_coupling": round(observed["coupling"] - raw_coupling["coupling"], 4),
            "insample_first_canonical_correlation": round(raw_fit.rho, 4),
            "frozen_score_corr_with_bran_frozen_score": round(
                K.pearson(K.apply_frozen(raw_frozen, raw_z, A.age), s_frozen), 4),
        },
    }
    gate_inputs = {"coupling": observed["coupling"], "null_q95": null["null_q95"], "p_value": null["p_value"],
                   "bootstrap_median": boot["score_correlation_median"],
                   "iqr_over_sd": frozen.reference_iqr / frozen.reference_sd}
    return result, frozen, raw_frozen, scaler, gate_inputs


# Stage B helpers
def _domain0(frame: CohortFrame, available: np.ndarray) -> np.ndarray:
    return (frame.age_eligible & (frame.weight > 0) & available & (frame.design_index >= 0)
            & np.isfinite(frame.age_years))


def _labs_z(frame: CohortFrame, rows: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logv, obs = K.log_labs(frame.values21[rows], frame.observed21[rows], FIELDS)
    z = np.zeros(logv.shape)
    for j in range(logv.shape[1]):
        o = obs[:, j]
        if o.sum() >= 20:
            m = K.weighted_mean(logv[o, j], weights[o])
            s = K.weighted_sd(logv[o, j], weights[o])
            z[o, j] = (logv[o, j] - m) / (s if s > 0 else 1.0)
    any_missing = (~obs).any(axis=1).astype(np.float64)
    return z, any_missing


def sparse_level_mask(x, names, event, rule) -> tuple[np.ndarray, list]:
    """Prespecified sparse-cell rule for binary covariate columns.

    A binary column whose level holds fewer than ``minimum_participants_in_level``
    participants, or fewer than ``minimum_events_in_level`` events or non-events,
    is dropped, which merges that level into the reference level. This avoids
    infinite nuisance coefficients. Only covariate by outcome counts are used,
    never the score.
    """
    keep = np.ones(x.shape[1], bool)
    for j in range(x.shape[1]):
        col = x[:, j]
        if not np.all(np.isin(col, (0.0, 1.0))):
            continue
        level = col == 1
        n_level = int(level.sum())
        n_event = int((event & level).sum())
        if (n_level < rule["minimum_participants_in_level"] or n_event < rule["minimum_events_in_level"]
                or n_level - n_event < rule["minimum_events_in_level"]):
            keep[j] = False
    return keep, [n for n, k in zip(names, keep) if not k]


def _weighted_r2(y, x, w) -> float:
    """Weighted R squared of the standardized score on a design (collinearity check)."""
    sw = np.sqrt(w / w.mean())
    coef = np.linalg.lstsq(x * sw[:, None], y * sw, rcond=None)[0]
    resid = y - x @ coef
    m = float(np.sum(w * y) / np.sum(w))
    total = float(np.sum(w * (y - m) ** 2))
    return round(1 - float(np.sum(w * resid ** 2)) / total, 4) if total > 0 else None


def base_covariates(frame: CohortFrame, rows: np.ndarray, include_social: bool = True):
    age = frame.age_years[rows]
    cols = [K.natural_spline_basis(age), frame.age_topcoded[rows].astype(np.float64)[:, None],
            frame.female[rows].astype(np.float64)[:, None]]
    names = ["age_spline_1", "age_spline_2", "age_spline_3", "age_spline_4", "age_topcoded", "female"]
    for code in RACE_LEVELS:
        if code == 3:
            continue
        cols.append((frame.race[rows] == code).astype(np.float64)[:, None])
        names.append(f"race_{code}")
    if include_social:
        for label, arr, ref in (("smoking", frame.smoking, 0), ("education", frame.education, 2),
                                ("pir", frame.pir, 2)):
            for level in range(4):
                if level == ref:
                    continue
                cols.append((arr[rows] == level).astype(np.float64)[:, None])
                names.append(f"{label}_{level}")
    x = np.column_stack(cols)
    keep = np.std(x, axis=0) > 0
    return x[:, keep], [n for n, k in zip(names, keep) if k], [n for n, k in zip(names, keep) if not k]


def stage_b_scores(frames: dict, states: dict, frozen: K.FrozenAxis, raw_frozen: K.FrozenAxis,
                   scaler: K.RawScaler) -> tuple[dict, dict]:
    """Outcome-free projection, standardization and spread summaries."""
    private = {}
    summary = {}
    for name, frame in frames.items():
        state, available = states[name]
        require(state.shape == (frame.n, K.STATE_WIDTH) and available.shape == (frame.n,), "d2r_state_shape")
        rows = _domain0(frame, available)
        require(rows.sum() >= 200, "d2r_stage_b_domain_too_small_" + name)
        w = frame.weight[rows]
        block = state[rows][:, K.BLOOD_INDEX].astype(np.float64)
        age = frame.age_years[rows]
        score = K.apply_frozen(frozen, block, age)
        logv, obs = K.log_labs(frame.values21[rows], frame.observed21[rows], FIELDS)
        raw_z = K.apply_raw_scaler(scaler, logv, obs)
        raw_score = K.apply_frozen(raw_frozen, raw_z, age)
        m, sd = K.weighted_mean(score, w), K.weighted_sd(score, w)
        rm, rsd = K.weighted_mean(raw_score, w), K.weighted_sd(raw_score, w)
        require(sd > 0 and rsd > 0, "d2r_stage_b_score_degenerate")
        private[name] = {"rows": rows, "z": (score - m) / sd, "z_raw": (raw_score - rm) / rsd}
        spread = K.spread_summary(frozen, score, w)
        raw_spread = K.spread_summary(raw_frozen, raw_score, w)
        summary[name] = {
            "_spread_exact": spread,
            "encoder_exposed": bool(frame.encoder_exposed),
            "cycles": list(frame.cycle_labels),
            "domain_participants_floor20": K.floor20(rows.sum()),
            "spread": {k: round(v, 4) for k, v in spread.items()},
            "raw_comparator_spread": {k: round(v, 4) for k, v in raw_spread.items()},
            "weighted_corr_score_with_age": round(K.weighted_corr(score, age, w), 4),
            "weighted_corr_score_with_raw_comparator": round(K.weighted_corr(score, raw_score, w), 4),
            "field_loadings_weighted": K.field_loadings(score, logv, obs, w),
        }
    return private, summary


def evaluate_gates(gate_inputs: dict, b_summary: dict, P: dict) -> dict:
    """Evaluate the prespecified gates on unrounded inputs. The aggregate shows rounded values."""
    pa = P["stage_a"]
    obs = gate_inputs["coupling"]
    coupling_ok = bool(gate_inputs["p_value"] <= pa["null"]["alpha"] and obs > gate_inputs["null_q95"])
    stab = gate_inputs["bootstrap_median"]
    stability_ok = bool(stab >= pa["bootstrap"]["gate_median_min"])
    sp = pa["spread"]
    lo, hi = sp["sd_ratio_range"]
    iqr = gate_inputs["iqr_over_sd"]
    iqr_ok = bool(sp["aireadi_iqr_over_sd_range"][0] <= iqr <= sp["aireadi_iqr_over_sd_range"][1])
    cohort_ok = {}
    for name, item in b_summary.items():
        ratio = item["_spread_exact"]["sd_ratio_to_aireadi"]
        outside = item["_spread_exact"]["weighted_fraction_outside_aireadi_central_98"]
        cohort_ok[name] = bool(lo <= ratio <= hi and outside <= sp["max_fraction_outside_aireadi_central98"])
    spread_ok = bool(iqr_ok and all(cohort_ok.values()))
    gates = {
        "coupling_above_image_swap_null": {"passed": coupling_ok, "observed": round(obs, 4),
                                           "null_q95": round(gate_inputs["null_q95"], 4),
                                           "p_value": round(gate_inputs["p_value"], 4)},
        "bootstrap_stability": {"passed": stability_ok, "median_abs_score_correlation": round(stab, 4),
                                "threshold": pa["bootstrap"]["gate_median_min"]},
        "spread": {"passed": spread_ok, "aireadi_iqr_over_sd_ok": iqr_ok, "cohorts": cohort_ok},
    }
    gates["all_passed"] = bool(coupling_ok and stability_ok and spread_ok)
    return gates


def stage_b_outcomes(frames: dict, private: dict, mortality: dict, P: dict, log: PhaseLog) -> dict:
    pb = P["stage_b"]
    results = {}
    pvals_secondary = {}
    primary = None
    for name, frame in frames.items():
        mort: MortalityFrame = mortality[name]
        rows0 = private[name]["rows"]
        z_all = np.full(frame.n, np.nan)
        zr_all = np.full(frame.n, np.nan)
        z_all[rows0] = private[name]["z"]
        zr_all[rows0] = private[name]["z_raw"]
        require(int((rows0 & mort.eligible & ~np.isfinite(mort.months)).sum()) == 0,
                "d2r_mortality_examined_followup_missing")
        rows = rows0 & mort.eligible & np.isfinite(mort.months) & (mort.months >= 0)
        design = S.make_design(frame.design_stratum, frame.design_psu)
        n = int(rows.sum())
        cohort = {"analytic_participants_floor20": K.floor20(n),
                  "mortality_ineligible_or_unlinked_floor20": K.floor20((rows0 & ~rows).sum()),
                  "person_years_rounded_100": int(round(float(np.sum(mort.months[rows]) / 12.0), -2)),
                  "endpoints": {}}
        base_x, base_names, dropped = base_covariates(frame, rows)
        cohort["base_covariates"] = base_names
        cohort["base_covariates_dropped_constant"] = dropped
        labs_z, labs_missing = _labs_z(frame, rows, frame.weight[rows])
        z = z_all[rows]
        zr = zr_all[rows]
        cohort["score_weighted_r2_on_raw_labs_and_base"] = _weighted_r2(
            z, np.column_stack([np.ones(n), base_x, labs_z, labs_missing]), frame.weight[rows])
        events = {
            "all_cause": mort.dead[rows],
            "cardiovascular": mort.dead[rows] & np.isin(mort.ucod[rows], pb["cardiovascular_ucod"]),
            "injury_negative_control": mort.dead[rows] & np.isin(mort.ucod[rows], pb["injury_ucod"]),
        }
        for endpoint, ev in events.items():
            log("stage_b_cox", f"{name} {endpoint}")
            count = int(ev.sum())
            entry = {"events_floor20": K.floor20(count), "minimum_events": pb["minimum_events"][endpoint]}
            if count < pb["minimum_events"][endpoint]:
                entry["status"] = "not_fitted_stage0_insufficient_events"
                cohort["endpoints"][endpoint] = entry
                continue
            models = {}
            sparse_keep, merged = sparse_level_mask(base_x, base_names, ev, pb["sparse_cell_rule"])
            entry["covariate_levels_merged_into_reference"] = merged
            bxe = base_x[:, sparse_keep]
            specs = {
                "base": (np.column_stack([z, bxe]), 1),
                "base_plus_raw_labs": (np.column_stack([z, bxe, labs_z, labs_missing]), 1),
                "raw_comparator_base": (np.column_stack([zr, bxe]), 1),
                "bran_and_raw_comparator_base": (np.column_stack([z, zr, bxe]), 2),
            }
            for label, (x, n_report) in specs.items():
                keep = np.std(x, axis=0) > 0
                keep[:n_report] = True
                try:
                    fit = S.survey_cox(mort.months[rows], ev, x[:, keep], frame.weight[rows],
                                       frame.cycle_index[rows], frame.design_index[rows], design)
                    item = {"status": "fitted", "per_sd": S.ratio_summary(fit, 0)}
                    if n_report == 2:
                        item["raw_comparator_per_sd"] = S.ratio_summary(fit, 1)
                except (S.SurveyError, np.linalg.LinAlgError):
                    item = {"status": "technical_failure_model_not_estimable"}
                models[label] = item
            entry["status"] = "fitted"
            entry["models"] = models
            cohort["endpoints"][endpoint] = entry
            key = f"{name}_{endpoint}_base"
            if models["base"].get("status") == "fitted":
                p = models["base"]["per_sd"]["p_value"]
                if name == pb["primary"]["cohort"] and endpoint == pb["primary"]["endpoint"]:
                    primary = {"cohort": name, "endpoint": endpoint, **models["base"]["per_sd"]}
                elif endpoint != "injury_negative_control":
                    pvals_secondary[key] = p
        if frame.encoder_exposed and frame.split.max() >= 0:
            sub = rows & np.isin(frame.split, (1, 2))
            ev = mort.dead[sub]
            entry = {"participants_floor20": K.floor20(sub.sum()), "events_floor20": K.floor20(ev.sum()),
                     "note": "existing salted person split roles 1 and 2, encoder exposure of these roles unverified"}
            if ev.sum() >= pb["minimum_events"]["all_cause"]:
                bx, bnames, _ = base_covariates(frame, sub)
                sk, merged = sparse_level_mask(bx, bnames, ev, pb["sparse_cell_rule"])
                bx = bx[:, sk]
                entry["covariate_levels_merged_into_reference"] = merged
                try:
                    fit = S.survey_cox(mort.months[sub], ev, np.column_stack([z_all[sub], bx]), frame.weight[sub],
                                       frame.cycle_index[sub], frame.design_index[sub], design)
                    entry["all_cause_base_per_sd"] = S.ratio_summary(fit, 0)
                except (S.SurveyError, np.linalg.LinAlgError):
                    entry["all_cause_base_per_sd"] = None
            cohort["sensitivity_person_split_roles_1_2"] = entry
        if pb["construct_check"]["cohort"] == name:
            log("stage_b_construct_check")
            cohort["construct_check_opxret"] = construct_check(frame, rows0, z_all, zr_all, design, pb)
            cc = cohort["construct_check_opxret"]
            if cc.get("status") == "fitted":
                pvals_secondary[f"{name}_opxret_any_retinopathy"] = cc["per_sd"]["p_value"]
        results[name] = cohort
    return {"cohorts": results, "primary": primary,
            "holm_adjusted_key_secondary_p": S.holm(pvals_secondary)}


def construct_check(frame: CohortFrame, rows0, z_all, zr_all, design, pb) -> dict:
    from bran_nhanes_v5_characterization import auc as weighted_auc
    graded = rows0 & np.isfinite(frame.retinal_grade)
    y = (frame.retinal_grade[graded] >= pb["construct_check"]["minimum_grade"]).astype(np.float64)
    cases = int(y.sum())
    out = {"graded_participants_floor20": K.floor20(graded.sum()), "cases_floor20": K.floor20(cases),
           "noncases_floor20": K.floor20(len(y) - cases),
           "outcome": "OPDURL4 retinopathy grade 2 or higher (any retinopathy)"}
    if cases < pb["construct_check"]["minimum_cases"] or len(y) - cases < pb["construct_check"]["minimum_cases"]:
        out["status"] = "not_fitted_insufficient_cases"
        return out
    x, names, _ = base_covariates(frame, graded, include_social=False)
    sk, merged = sparse_level_mask(x, names, y.astype(bool), pb["sparse_cell_rule"])
    x = x[:, sk]
    out["covariate_levels_merged_into_reference"] = merged
    w = frame.weight[graded]
    try:
        fit = S.survey_logistic(y, np.column_stack([np.ones(len(y)), z_all[graded], x]), w,
                                frame.design_index[graded], design)
        out["per_sd"] = S.ratio_summary(fit, 1)
        fit_raw = S.survey_logistic(y, np.column_stack([np.ones(len(y)), zr_all[graded], x]), w,
                                    frame.design_index[graded], design)
        out["raw_comparator_per_sd"] = S.ratio_summary(fit_raw, 1)
        out["weighted_auc_score_alone"] = round(float(weighted_auc(y, z_all[graded], w)), 4)
        out["weighted_auc_raw_comparator_alone"] = round(float(weighted_auc(y, zr_all[graded], w)), 4)
        out["status"] = "fitted"
        out["adjustment"] = ["age_spline", "age_topcoded", "female", "race_ethnicity"]
    except (S.SurveyError, np.linalg.LinAlgError):
        out["status"] = "technical_failure_model_not_estimable"
    return out


def run_pipeline(backend, P: dict, progress) -> dict:
    log = PhaseLog(progress)
    log("stage_a_sources")
    A = backend.stage_a(log)
    stage_a_result, frozen, raw_frozen, scaler, gate_inputs = stage_a(A, P, log)
    del A
    log("stage_b_inputs_outcome_free")
    frames = backend.nhanes_frames(log)
    log("stage_b_state_inference")
    states = backend.nhanes_states(frames, log)
    log("stage_b_projection")
    private, b_summary = stage_b_scores(frames, states, frozen, raw_frozen, scaler)
    del states
    gates = evaluate_gates(gate_inputs, b_summary, P)
    for item in b_summary.values():
        del item["_spread_exact"]
    log("gates_evaluated")
    run_outcomes = gates["all_passed"] or P["stage_b"]["run_outcomes_even_if_gates_fail"]
    if run_outcomes:
        log("stage_b_outcome_linkage")
        mortality = backend.mortality(frames)
        outcomes = stage_b_outcomes(frames, private, mortality, P, log)
        outcomes["status"] = ("completed" if gates["all_passed"]
                              else "completed_exploratory_gates_failed_flag_set")
    else:
        outcomes = {"status": "not_run_stage_a_gates_failed", "outcome_files_opened": False}
    log("aggregate")
    return {"stage_a": stage_a_result, "gates": gates,
            "stage_b": {"cohorts": b_summary, "outcomes": outcomes},
            "frozen_direction_sha256_before_outcomes": frozen.sha256,
            "phase_log": log.entries}
