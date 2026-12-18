"""report.md rendering and aggregate checks for DR99.

``render_report`` rejects report text that contains a semicolon, a colon or an em dash.
"""
from __future__ import annotations

import dr99_paths  # noqa: F401
import d2r_report as DR
import dr99_protocol as DP

FORBIDDEN = (";", ":", "—")
ENDPOINT_WORDS = {"all_cause": "All cause", "cardiovascular": "Cardiovascular", "heart_disease": "Heart disease",
                  "diabetes": "Diabetes", "injury_negative_control": "Injury, negative control"}
MODEL_WORDS = {"base": "Base", "base_plus_raw_labs": "Plus 19 raw labs", "raw_comparator_base": "Raw comparator alone",
               "bran_and_raw_comparator_base": "BRAN beside raw comparator",
               "bran_and_red_cell_axis_base": "Distance beside red-cell axis"}
EXPOSURE_WORDS = {DP.RED: "Red-cell axis", DP.DIST: "Distance from health"}
CATEGORY_WORDS = {"replicated": "replicated", "not_replicated": "not replicated", "contradicted": "contradicted",
                  "not_fitted": "not fitted", "reference_missing": "discovery reference missing",
                  "replicated_exploratory_only": "replicated only in an exploratory run",
                  "contradicted_exploratory_only": "contradicted only in an exploratory run",
                  "not_replicated_exploratory_only": "not replicated in an exploratory run"}


def _p(x) -> str:
    if x is None:
        return "not available"
    return "below 0.001" if x < 0.001 else f"{x:.3f}"


def _hr(item) -> str:
    if not item:
        return "not estimated"
    return f"{item['ratio']:.3f} [{item['ci95_low']:.3f}, {item['ci95_high']:.3f}]"


def _count(x) -> str:
    return "fewer than 20" if x is None else f"at least {x:,}"


def _words(s) -> str:
    return str(s).replace("_", " ")


def _model_hr(entry: dict, model: str, name: str) -> str:
    m = ((entry or {}).get("models") or {}).get(model) or {}
    if m.get("status") != "fitted":
        return _words(m.get("status", "not fitted"))
    return _hr(m.get(name + "_per_sd"))


def _family_table(lines, fam: dict, consistency: dict) -> None:
    lines += ["| Member | Exposure | Endpoint | Model | HR per SD, 1999 to 2004 | Holm p | Discovery HR | Reading |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for code, m in (fam.get("members") or {}).items():
        disc = (consistency.get(code) or {}).get("discovery_per_sd")
        lines.append(f"| {code} | {EXPOSURE_WORDS.get(m['exposure'], _words(m['exposure']))} | {ENDPOINT_WORDS.get(m['endpoint'], m['endpoint'])} | "
                     f"{MODEL_WORDS.get(m['model'], m['model'])} | {_hr(m.get('per_sd'))} | {_p(m.get('holm_p_value'))} | "
                     f"{_hr(disc)} | {CATEGORY_WORDS.get(m['category'], m['category'])} |")
    lines.append("")


def _endpoint_table(lines, block: dict, names: dict) -> None:
    models = list(names)
    lines += ["| Endpoint | Events | " + " | ".join(MODEL_WORDS[m] for m in models) + " |",
              "| --- | --- | " + " | ".join("---" for _ in models) + " |"]
    for endpoint, entry in (block.get("endpoints") or {}).items():
        if entry.get("status") != "fitted":
            row = [ENDPOINT_WORDS[endpoint], _count(entry.get("events_floor20"))] + [_words(entry.get("status"))] * len(models)
        else:
            row = [ENDPOINT_WORDS[endpoint], _count(entry.get("events_floor20"))]
            row += [_model_hr(entry, m, names[m]) for m in models]
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")


def render_report(aggregate: dict) -> str:
    lines = ["# BRAN death replication in NHANES 1999 to 2004", ""]
    lines.append(f"Status {_words(aggregate.get('status'))}. Mode {aggregate.get('mode')}. "
                 f"protocol.json sha256 {aggregate.get('protocol_sha256')}.")
    lines.append("")
    if aggregate.get("status") == "technical_failure":
        lines.append(f"The run stopped in phase {_words(aggregate.get('phase'))} with code "
                     f"{aggregate.get('error_code')}. No result is reported and every estimate stays PLACEHOLDER.")
        return _finish(lines)
    res = aggregate.get("result") or {}
    if res.get("status", "").startswith("refused"):
        lines.append(f"The run stopped at {_words(res.get('status'))} before any 1999 to 2004 outcome file was "
                     f"opened. Mortality files opened {res.get('mortality_files_opened')}. Every estimate stays "
                     "PLACEHOLDER.")
        return _finish(lines)
    rep = res.get("d2r_replay") or {}
    lines += ["## Replays and gates before any outcome", ""]
    lines.append(f"The red-cell direction and its raw comparator reproduced D2R attempt 3 "
                 f"({rep.get('matches_attempt3_frozen_direction')} and "
                 f"{rep.get('matches_attempt3_raw_comparator_direction')}), and the attempt 3 Stage B projection "
                 f"summaries reappeared exactly ({all((rep.get('attempt3_stage_b_projection_replay_identical') or {'x': False}).values())}).")
    h0 = res.get("h0_replay")
    if h0 is not None:
        lines.append(f"Gate H0, the F6X attempt 2 route K13 and transport summaries in 2009 to 2018, all equal "
                     f"{h0.get('all_equal')}.")
    u1 = res.get("unit_concordance_u1") or {}
    lines.append(f"Gate U1, unit concordance of the 19 fields across cycles, passed {u1.get('passed')}. Cycle A "
                 f"creatinine median over cycle C was {u1.get('creatinine_a_uncalibrated_over_c')} before and "
                 f"{((u1.get('ratios') or {}).get('creatinine') or {}).get('a_over_c')} after calibration.")
    gates = res.get("gates") or {}
    gr = gates.get("part_r_spread") or {}
    lines.append(f"Gate G-R, red-cell spread, passed {gr.get('passed')} with SD ratio to AI-READI "
                 f"{gr.get('sd_ratio_to_aireadi')} and {gr.get('weighted_fraction_outside_aireadi_central_98')} of "
                 f"weight outside the AI-READI central 98% range, in {_count(gr.get('domain_participants_floor20'))} "
                 "adults aged 40 and older.")
    gh = gates.get("part_h_transport")
    if gh:
        d = gh.get(DP.DIST) or {}
        lines.append(f"Gate G-H, distance transport, passed {gh.get('passed')} with SD ratio to KNHANES "
                     f"{d.get('sd_ratio_to_knhanes')} in {_count(gh.get('domain_participants_floor20'))} adults aged "
                     f"40 to 79. Glucose was shown for a fraction {gh.get('glucose_shown_fraction')} of the route.")
    lines += ["", "## Primary family", ""]
    fams = res.get("families") or {}
    cons = res.get("consistency_with_discovery") or {}
    _family_table(lines, fams.get("primary") or {}, cons)
    lines += ["## Key secondary family", ""]
    _family_table(lines, fams.get("key_secondary") or {}, cons)
    lines += ["## Prespecified statements", ""]
    for name, item in (res.get("statements") or {}).items():
        lines.append(f"* {_words(name)}, members {', '.join(item['members'])}, holds {item['holds']}.")
    lines.append("")
    exp = res.get("exploratory_override_families")
    if exp:
        over = list(exp.get("parts_run_through_override") or [])
        who = (f"Part {over[0]} failed a transport gate and ran only because the override flag was set. Its"
               if len(over) == 1 else
               f"Parts {' and '.join(over)} failed transport gates and ran only because the override flag was set. "
               "Their")
        lines += ["## Exploratory families, override runs", "",
                  f"{who} members entered the confirmatory families above at p equal to 1. The tables below repeat Holm with every "
                  "fitted member at its own p value. They are description only, and no statement reads them.", ""]
        _family_table(lines, exp.get("primary") or {}, cons)
        _family_table(lines, exp.get("key_secondary") or {}, cons)
    outs = res.get("outcomes") or {}
    pr = outs.get("part_r") or {}
    lines += ["## Red-cell axis, every model", ""]
    if pr.get("endpoints"):
        lines.append(f"The analytic cohort held {_count(pr.get('analytic_participants_floor20'))} adults, "
                     f"{_count(pr.get('all_cause_deaths_floor20'))} deaths, about "
                     f"{pr.get('person_years_rounded_100'):,} person-years. Weighted R squared of the score on the "
                     f"19 raw labs and base covariates {pr.get('score_weighted_r2_on_raw_labs_and_base')}.")
        lines.append("")
        _endpoint_table(lines, pr, {"base": DP.RED, "base_plus_raw_labs": DP.RED, "raw_comparator_base": DP.RAW_RED,
                                    "bran_and_raw_comparator_base": DP.RED})
        lines.append("The raw comparator axis runs opposite to the BRAN axis, so its hazard ratio sits above 1 for "
                     "the same association.")
        lines.append("")
    else:
        lines += [f"Not run, {_words(pr.get('status'))}.", ""]
    ph = outs.get("part_h") or {}
    lines += ["## Distance from health, every model", ""]
    if ph.get("endpoints"):
        lines.append(f"The analytic cohort held {_count(ph.get('analytic_participants_floor20'))} adults, "
                     f"{_count(ph.get('all_cause_deaths_floor20'))} deaths, about "
                     f"{ph.get('person_years_rounded_100'):,} person-years.")
        lines.append("")
        _endpoint_table(lines, ph, {"base": DP.DIST, "base_plus_raw_labs": DP.DIST, "raw_comparator_base": DP.RAW_DIST,
                                    "bran_and_raw_comparator_base": DP.DIST, "bran_and_red_cell_axis_base": DP.DIST})
    else:
        lines += [f"Not run, {_words(ph.get('status'))}.", ""]
    sens = res.get("sensitivity") or {}
    lines += ["## Description outside the families", ""]
    for code, label in (("P1", DP.RED), ("P2", DP.DIST)):
        t = (sens.get("truncated") or {}).get(code)
        b = (sens.get("cycles_b_c") or {}).get(code)
        if t or b:
            lines.append(f"* {code}, follow-up truncated at {sens.get('truncated_followup_months')} months "
                         f"{_model_hr(t, 'base', label)}. Cycles B and C only {_model_hr(b, 'base', label)}.")
    corr = (res.get("descriptive") or {}).get("weighted_corr_distance_with_red_cell_axis")
    if corr is not None:
        lines.append(f"* Weighted correlation of distance with the red-cell axis {corr}.")
    lines += ["", "## Reading rule and PLACEHOLDER", "",
              "A member is replicated when its Holm-adjusted p value is below 0.05 and its estimate lies on the side "
              "of 1 its discovery estimate took. Members that could not be fitted, and members of a part that did "
              "not complete with its gates passed, entered their family at p equal to 1. Everything outside the "
              "two families is description with unadjusted intervals.",
              "",
              "PLACEHOLDER. An outcome-trained flexible ceiling on the same raw inputs. Phenotypic Age in 1999 to "
              "2004. A paired retina and blood cohort with outcomes."]
    return _finish(lines)


def _finish(lines) -> str:
    text = "\n".join(lines) + "\n"
    for ch in FORBIDDEN:
        if ch in text:
            raise DR.ReportError("dr99_report_forbidden_punctuation")
    return text


def validate_privacy(aggregate: dict) -> None:
    DR.validate_privacy(aggregate)
