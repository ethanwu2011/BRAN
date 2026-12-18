"""Aggregate validation and report.md rendering for D2R.

``render_report`` rejects report text that contains a semicolon, colon or em dash.
"""
from __future__ import annotations

import math

ERROR = "d2r_report_contract_failed"
FORBIDDEN_KEYS = ("seqn", "person_token", "patient_id", "person_id", "token")
MAX_LIST = 64
FORBIDDEN_PROSE = (";", ":", "—")

KNOWN_FAILURES = {
    "d2r_image_quality_technical_score_unbound": (
        "The technical image quality adjustment was requested, but the authenticated AI-READI cohort stores a "
        "constant placeholder quality of 1.0 for every observed image and no per-person technical quality cache "
        "is bound to the R7 paired frame. The run stopped before any Stage A fit. Relaunch with the acquisition "
        "proxy mode, or bind a technical quality source first."),
    "d2r_stage_a_too_few_participants": "Fewer participants than the protocol minimum had both route states in fold 0.",
    "d2r_blood_route_adapter_mismatch": (
        "The NHANES clinical-only adapter and the direct route call disagreed on AI-READI blood states."),
}


class ReportError(ValueError):
    pass


def require(ok: bool, code: str = ERROR) -> None:
    if not ok:
        raise ReportError(code)


def validate_privacy(value, path: str = "") -> None:
    """Recursively check that an aggregate object holds no identifiers or small counts."""
    if isinstance(value, dict):
        for key, item in value.items():
            require(isinstance(key, str), "d2r_report_non_string_key")
            low = key.lower()
            require(not any(low == f or low.endswith("_" + f) for f in FORBIDDEN_KEYS),
                    "d2r_report_forbidden_key_" + key)
            if low.endswith("_floor20"):
                require(item is None or (type(item) is int and item >= 20 and item % 20 == 0),
                        "d2r_report_count_not_floored_" + key)
            validate_privacy(item, path + "/" + key)
    elif isinstance(value, (list, tuple)):
        require(len(value) <= MAX_LIST, "d2r_report_list_too_long_" + path)
        for item in value:
            validate_privacy(item, path + "[]")
    elif isinstance(value, float):
        require(math.isfinite(value), "d2r_report_nonfinite_" + path)
    else:
        require(value is None or isinstance(value, (str, int, bool)), "d2r_report_unsupported_type_" + path)


def _fmt(x, digits=3):
    if x is None:
        return "not available"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return str(x)


def _p(x) -> str:
    if x is None:
        return "not available"
    return "below 0.001" if x < 0.001 else f"{x:.3f}"


def _ratio(item) -> str:
    if not item:
        return "not estimated"
    return (f"{item['ratio']:.3f} (95% CI {item['ci95_low']:.3f} to {item['ci95_high']:.3f}, "
            f"p {_p(item['p_value'])})")


def _count(x) -> str:
    return "suppressed (under 20)" if x is None else f"at least {x}"


def render_report(aggregate: dict) -> str:
    lines = ["# BRAN retina-taught blood axis (Figure 6 design D2R)", ""]
    status = aggregate.get("status")
    mode = aggregate.get("mode")
    lines += [f"Run mode {mode}. Status {status}. Protocol sha256 {aggregate.get('protocol_sha256')}.", ""]
    if mode == "selftest":
        lines += ["This report comes from fabricated synthetic fixtures. It carries no scientific result.", ""]
    if status == "technical_failure":
        code = aggregate.get("error_code")
        lines += ["## Technical failure", "",
                  f"The run stopped in phase {aggregate.get('phase')} with code {code}.",
                  KNOWN_FAILURES.get(code, "No result was produced. No patient-level output was written."), "",
                  "Every result in this analysis remains PLACEHOLDER.", ""]
        text = "\n".join(lines) + "\n"
        _check_prose(text)
        return text
    res = aggregate["result"]
    a = res["stage_a"]
    g = res["gates"]
    lines += ["## What was tested", "",
              "One canonical direction was learned in AI-READI outer fold 0 held-out participants between the "
              "clinical-only BRAN state (19 blood fields plus typed age) and the retina-only BRAN state (typed age), "
              "after residualising both on an age spline and site and the eye block also on device and image "
              "covariates. No outcome was used. The blood half of that direction was frozen and hashed, then "
              "projected onto clinical-only states of NHANES adults aged 40 and older who had no photographs.", "",
              f"Frozen direction sha256 {a['frozen_direction_sha256']}.", "",
              "## Stage A in AI-READI", "",
              f"Participants with both route states {_count(a['participants_floor20'])}. Sites {a['site_count']}. "
              f"Eye nuisance columns {', '.join(a['eye_nuisance_extra_columns'])}.", "",
              "| Quantity | Value |", "| --- | --- |",
              f"| In-sample first canonical correlation | {_fmt(a['insample_first_canonical_correlation'])} |",
              f"| Cross-fitted coupling | {_fmt(a['crossfit_coupling']['coupling'])} |",
              f"| Image-swap null 95th percentile | {_fmt(a['image_swap_null']['null_q95'])} |",
              f"| Image-swap null p value | {_fmt(a['image_swap_null']['p_value'], 4)} |",
              f"| Bootstrap median absolute score correlation | {_fmt(a['bootstrap']['score_correlation_median'])} |",
              f"| Bootstrap 5th percentile score correlation | {_fmt(a['bootstrap']['score_correlation_q05'])} |",
              f"| Frozen score Spearman with study group | {_fmt(a['frozen_score_spearman_with_study_group'])} |",
              f"| Frozen score correlation with age | {_fmt(a['frozen_score_corr_with_age'])} |",
              f"| Raw 19-field comparator cross-fitted coupling | {_fmt(a['raw_comparator']['crossfit_coupling'])} |",
              f"| BRAN minus raw comparator coupling | {_fmt(a['raw_comparator']['bran_minus_raw_crossfit_coupling'])} |",
              f"| Coupling with age masked in both routes | "
              f"{_fmt(a['robustness']['age_masked_states_crossfit_coupling'])} |",
              ""]
    loso = a["robustness"]["leave_one_site_out_abs_score_correlation"]
    lines += ["Leave-one-site-out absolute score correlation with the frozen score " +
              ", ".join(f"{k.replace('_', ' ')} {_fmt(v)}" for k, v in loso.items()) + ".",
              f"Excluding recorded eye disease it was "
              f"{_fmt(a['robustness']['excluding_recorded_eye_disease']['abs_score_correlation'])}.", ""]
    lines += ["## Gates before outcomes", "", "| Gate | Passed |", "| --- | --- |"]
    for name in ("coupling_above_image_swap_null", "bootstrap_stability", "spread"):
        lines.append(f"| {name.replace('_', ' ')} | {_fmt(g[name]['passed'])} |")
    lines += ["", f"All gates passed {_fmt(g['all_passed'])}. Gates are reported whether or not they pass.", ""]
    b = res["stage_b"]
    lines += ["## Stage B projection without photographs", "",
              "| Cohort | Encoder exposed | Domain participants | SD ratio to AI-READI | Fraction outside AI-READI 98% range |",
              "| --- | --- | --- | --- | --- |"]
    for name, item in b["cohorts"].items():
        lines.append(f"| {name.replace('_', ' ')} | {_fmt(item['encoder_exposed'])} | "
                     f"{_count(item['domain_participants_floor20'])} | {_fmt(item['spread']['sd_ratio_to_aireadi'])} | "
                     f"{_fmt(item['spread']['weighted_fraction_outside_aireadi_central_98'])} |")
    lines.append("")
    out = b["outcomes"]
    if out.get("status", "").startswith("not_run"):
        lines += ["## Outcomes", "", "Outcome files were not opened because at least one Stage A gate failed. "
                  "Every outcome result remains PLACEHOLDER.", ""]
    else:
        if out["status"] != "completed":
            lines += ["Outcomes were run with the gate-failure override, so they are exploratory only.", ""]
        p = out.get("primary")
        lines += ["## Primary estimand", "",
                  "Survey-weighted Cox hazard ratio per SD of the frozen blood axis for all-cause death in "
                  "encoder-unseen NHANES 2009 to 2018 adults aged 40 and older, adjusted for age, sex, race and "
                  "ethnicity, smoking, education and poverty-income ratio, with baseline hazards stratified by "
                  "survey cycle.", "",
                  f"Hazard ratio per SD {_ratio(p) if p else 'not estimated'}.", ""]
        lines += ["## All Cox models", "",
                  "| Cohort | Endpoint | Events | Base model | Plus 19 raw labs | Raw comparator axis | BRAN beside raw axis |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, cohort in out["cohorts"].items():
            for endpoint, entry in cohort["endpoints"].items():
                if entry.get("status") != "fitted":
                    lines.append(f"| {name.replace('_', ' ')} | {endpoint.replace('_', ' ')} | "
                                 f"{_count(entry['events_floor20'])} | not fitted, stage 0 count screen | | | |")
                    continue
                mm = entry["models"]

                def r(label):
                    return _ratio(mm[label].get("per_sd")) if mm[label].get("status") == "fitted" else "not estimable"
                lines.append(f"| {name.replace('_', ' ')} | {endpoint.replace('_', ' ')} | "
                             f"{_count(entry['events_floor20'])} | {r('base')} | {r('base_plus_raw_labs')} | "
                             f"{r('raw_comparator_base')} | {r('bran_and_raw_comparator_base')} |")
        lines.append("")
        for name, cohort in out["cohorts"].items():
            lines.append(f"In {name.replace('_', ' ')} the weighted R squared of the standardised score on the base "
                         f"covariates plus the 19 raw labs was {_fmt(cohort.get('score_weighted_r2_on_raw_labs_and_base'))}, "
                         "so the plus-raw-labs model tests only what the state adds beyond a linear lab model.")
        lines.append("")
        cc = out["cohorts"].get("nhanes_2005_2008", {}).get("construct_check_opxret")
        if cc:
            lines += ["## Construct check with graded retinopathy in NHANES 2005 to 2008", "",
                      f"Graded participants {_count(cc['graded_participants_floor20'])}, cases "
                      f"{_count(cc['cases_floor20'])}. Status {cc['status']}."]
            if cc.get("status") == "fitted":
                lines += [f"Odds ratio per SD for any retinopathy {_ratio(cc['per_sd'])}. Raw comparator axis "
                          f"{_ratio(cc['raw_comparator_per_sd'])}. Weighted AUROC of the score alone "
                          f"{_fmt(cc['weighted_auc_score_alone'])} against {_fmt(cc['weighted_auc_raw_comparator_alone'])} "
                          f"for the raw axis."]
            lines.append("")
        holm = out.get("holm_adjusted_key_secondary_p", {})
        if holm:
            lines += ["Holm-adjusted p values for the key secondary family " +
                      ", ".join(f"{k.replace('_', ' ')} {_p(v)}" for k, v in holm.items()) + ".", ""]
    lines += ["## Interpretation limits", "",
              "NHANES 2005 to 2008 contributed clinical-only rows to encoder training, so it is not an untouched "
              "replication. NHANES 2009 to 2018 is encoder-unseen. The projection is a function of 19 blood values "
              "and age, so an outcome-trained flexible model on the same inputs could match it. That adverse "
              "ceiling and a label-efficiency comparison were not run here and remain PLACEHOLDER. The study group "
              "orientation used three authenticated levels because insulin and oral treatment are merged in the "
              "bound target matrix. Image quality was adjusted with the declared mode recorded above.", ""]
    text = "\n".join(lines) + "\n"
    _check_prose(text)
    return text


def _check_prose(text: str) -> None:
    for ch in FORBIDDEN_PROSE:
        require(ch not in text, "d2r_report_forbidden_punctuation")
