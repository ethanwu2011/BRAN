"""Write report.md for F6X from aggregate values."""
from __future__ import annotations

import f6x_paths  # noqa: F401
import d2r_report as DR

FORBIDDEN = (";", ":", "—")
READING_LABELS = {"bran_specific_us_finding": "BRAN-specific US finding",
                  "shared_laboratory_signal": "shared laboratory signal", "not_replicated": "not replicated"}


def _f(x, nd=3):
    if x is None:
        return "not available"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _p(x):
    if x is None:
        return "not available"
    return "below 0.001" if x < 0.001 else f"{x:.3f}"


def _count(x):
    return "suppressed (under 20)" if x is None else f"at least {x}"


def _hr(item):
    if not item:
        return "not estimated"
    return f"{item['ratio']:.3f} ({item['ci95_low']:.3f} to {item['ci95_high']:.3f}, p {_p(item['p_value'])})"


def _beta(item):
    if not item:
        return "not estimated"
    text = f"{item['estimate']:.3f} ({item['ci95_low']:.3f} to {item['ci95_high']:.3f}, p {_p(item['p_value'])})"
    if "estimate_native" in item:
        text += f", {item['estimate_native']:.2f} kg"
    return text


def _model_beta(model):
    if not model or model.get("status") != "fitted":
        return (model or {}).get("status", "not run").replace("_", " ")
    return _beta(model["per_sd"][0])


def _cox(model, name):
    if not model or model.get("status") != "fitted":
        return (model or {}).get("status", "not run").replace("_", " ")
    return _hr(model.get(name + "_per_sd"))


def _words(s: str) -> str:
    return str(s).replace("_", " ")


def render_report(aggregate: dict) -> str:
    lines = ["# BRAN Figure 6 discovery expansion (F6X)", "",
             f"Run mode {aggregate.get('mode')}. Status {_words(aggregate.get('status'))}. "
             f"Protocol sha256 {aggregate.get('protocol_sha256')}.", ""]
    if aggregate.get("mode") == "selftest":
        lines += ["This report comes from fabricated synthetic fixtures. It carries no scientific result.", ""]
    res = aggregate.get("result")
    if aggregate.get("status") == "technical_failure" or not res:
        lines += ["## Technical failure", "",
                  f"The run stopped in phase {_words(aggregate.get('phase'))} with code "
                  f"{aggregate.get('error_code')}. No patient-level output was written. Every result of this "
                  "protocol remains PLACEHOLDER.", ""]
        return _finish(lines)
    rep = res.get("d2r_replay") or {}
    lines += ["## Replay of the bound runs", "",
              f"Red-cell direction equal to D2R attempt 3 {_f(rep.get('matches_attempt3_frozen_direction'))}. "
              f"Raw comparator direction equal {_f(rep.get('matches_attempt3_raw_comparator_direction'))}.", ""]
    same = rep.get("attempt3_stage_b_projection_replay_identical")
    if same is not None:
        lines += ["Attempt 3 Stage B projection reproduced " +
                  ", ".join(f"{_words(k)} {_f(v)}" for k, v in same.items()) + ".", ""]
    pr = rep.get("pair1_statistics")
    if pr:
        lines += [f"Pair 1 statistics reproduced {_f(pr['all_equal'])}.", ""]
    kt = res.get("knhanes_transform")
    if kt:
        lines += [f"KNHANES transform replay gate passed {_f(kt.get('all_equal'))}. Transform frame "
                  f"{_count(kt.get('transform_frame_participants_floor20'))}.", ""]
    if str(res.get("status", "")).startswith("refused"):
        lines += ["The run stopped at a replay check. Every result of this protocol remains PLACEHOLDER.", ""]
        return _finish(lines)
    out = res.get("outcomes") or {}

    if res.get("part_b_stage_a"):
        sa = res["part_b_stage_a"]
        gates = res.get("part_b_gates") or {}
        lines += ["## Part B Stage A in AI-READI", "",
                  f"Participants with both route states {_count(sa['participants_floor20'])}.", "",
                  "| Pair | In-sample canonical r | Cross-fitted coupling | Null 95th percentile | Null p | "
                  "Bootstrap median | Raw comparator coupling | All gates |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for label, p in sa["pairs"].items():
            g = gates.get(label, {})
            lines.append(f"| {_words(label)} | {_f(p['insample_canonical_correlation'])} | "
                         f"{_f(p['crossfit_coupling']['coupling'])} | {_f(p['image_swap_null']['null_q95'])} | "
                         f"{_f(p['image_swap_null']['p_value'], 4)} | "
                         f"{_f(p['bootstrap'].get('score_correlation_median'))} | "
                         f"{_f(p['raw_comparator']['crossfit_coupling'])} | {_f(g.get('all_passed'))} |")
        lines.append("")
        for label, p in sa["pairs"].items():
            top = sorted(((k, v) for k, v in p["field_loadings_aireadi"].items() if v is not None),
                         key=lambda kv: -abs(kv[1]))[:6]
            lines.append(f"{_words(label).capitalize()} strongest AI-READI loadings " +
                         ", ".join(f"{_words(k)} {v:.2f}" for k, v in top) + ".")
        lines.append("")

    if res.get("transport_t1"):
        t1 = res["transport_t1"]
        lines += ["## KNHANES transforms and transport gates", "",
                  "Weighted correlation in KNHANES 2022 between exposures with and without ALT and AST " +
                  ", ".join(f"{_words(k)} {_f(v)}" for k, v in t1["weighted_corr_13_field_vs_11_field"].items())
                  + ".", ""]
        for dname, item in (res.get("transport_t2") or {}).items():
            lines.append(f"In {_words(dname)} ({_count(item['participants_floor20'])}) the NHANES SD ratio to KNHANES "
                         "was " + ", ".join(f"{_words(e)} {_f(v['sd_ratio_to_knhanes'])}"
                                            for e, v in item["exposures"].items()) + ".")
        gp = res.get("transport_gates_passed") or {}
        lines += ["", "Transport gates passed " + ", ".join(
            f"Part {part} {_words(e)} {_f(v)}" for part, d in gp.items() for e, v in d.items()) + ".", ""]

    a = out.get("part_a")
    if a:
        lines += ["## Part A, handgrip strength in US adults", "", f"Status {_words(a.get('status'))}.", ""]
        if a.get("estimands"):
            lines += ["| Estimand | Exposure | Beta per KNHANES SD, outcome SD | Holm p | Replicated | "
                      "Plus 19 raw labs | Raw analog alone | BRAN-specific US finding | Reading |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for code, e in a["estimands"].items():
                r = e.get("reading") or {}
                sec = (a.get("secondary") or {}).get(e.get("exposure")) or {}
                lines.append(f"| {code} | {_words(e['exposure'])} | {_model_beta(e)} | {_p(e.get('holm_p_value'))} | "
                             f"{_f(e.get('replicated_in_us_adults'))} | "
                             f"{_model_beta(sec.get('plus_19_raw_labs')) if sec else 'not run'} | "
                             f"{_model_beta(sec.get('raw_analog_alone')) if sec else 'not run'} | "
                             f"{_f(r.get('bran_specific_us_finding'))} | "
                             f"{READING_LABELS.get(r.get('category'), 'not available')} |")
            lines += ["", "Reading rule from protocol section 7. A BRAN-specific US finding needs the estimand "
                      "replicated, its interval with the 19 raw labs excluding zero on the side of the primary "
                      "estimate, and either a raw-analog interval that includes zero or a BRAN interval beside the "
                      "raw analog that still excludes zero on that side. A replicated estimand that misses this rule "
                      "is reported as the shared laboratory signal. Section 7 states the rule for A1, and A2 uses "
                      "the same rule.", ""]
            for exp, sec in a.get("secondary", {}).items():
                lines += [f"Secondary analyses for {_words(exp)}.", "", "| Model | Estimate |", "| --- | --- |"]
                for name, model in sec.items():
                    if model.get("status") == "fitted" and len(model.get("per_sd", [])) > 1:
                        cells = " beside ".join(f"{_words(n)} {_beta(s)}"
                                                for n, s in zip(model["exposures"], model["per_sd"]))
                    else:
                        cells = _model_beta(model)
                    lines.append(f"| {_words(name)} | {cells} |")
                lines.append("")
            kb = a.get("knhanes_2022_discovery_betas_11_field_route")
            if kb:
                lines += ["KNHANES 2022 discovery betas with the 11-field route " +
                          ", ".join(f"{_words(k)} {_f(v, 4)}" for k, v in kb.items()) + ".", ""]

    b = out.get("part_b")
    if b:
        lines += ["## Part B, higher canonical pairs and all-cause death in NHANES 2009 to 2018", "",
                  f"Status {_words(b.get('status'))}.", ""]
        if b.get("pairs"):
            lines += ["| Pair | Events | Base | Plus 19 raw labs | Raw comparator | Beside raw comparator | "
                      "Beside red-cell axis | Holm p |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for label, e in b["pairs"].items():
                if e.get("status") != "fitted":
                    lines.append(f"| {_words(label)} | | {_words(e.get('status'))} | | | | | "
                                 f"{_p((b.get('holm_adjusted_p') or {}).get(label))} |")
                    continue
                m = e["models"]
                lines.append(f"| {_words(label)} | {_count(e['events_floor20'])} | {_cox(m['base'], label)} | "
                             f"{_cox(m['base_plus_raw_labs'], label)} | {_cox(m['raw_comparator_base'], 'raw_' + label)} | "
                             f"{_cox(m['bran_and_raw_comparator_base'], label)} | "
                             f"{_cox(m['bran_and_red_cell_axis_base'], label)} | {_p(e.get('holm_p_value'))} |")
            lines.append("")

    c = out.get("part_c")
    if c:
        lines += ["## Part C, cause-specific death along the red-cell axis", "",
                  "| Cohort | Cause | Events | Base | Plus 19 raw labs | Raw comparator axis |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for name, cohort in c["cohorts"].items():
            for key, e in cohort["causes"].items():
                if e.get("status") != "fitted":
                    lines.append(f"| {_words(name)} | {e['ucod_leading']} {_words(e['label'])} | "
                                 f"{_count(e['events_floor20'])} | not fitted, stage 0 count screen | | |")
                    continue
                m = e["models"]
                lines.append(f"| {_words(name)} | {e['ucod_leading']} {_words(e['label'])} | "
                             f"{_count(e['events_floor20'])} | {_cox(m['base'], 'red_cell_axis')} | "
                             f"{_cox(m['base_plus_raw_labs'], 'red_cell_axis')} | "
                             f"{_cox(m['raw_comparator_base'], 'raw_red_cell_axis')} |")
        lines += ["", "Descriptive Holm-adjusted p values in 2009 to 2018 " + ", ".join(
            f"{_words(k)} {_p(v)}" for k, v in (c.get("holm_adjusted_p_descriptive_2009_2018") or {}).items()) + ".",
                  ""]

    d = out.get("part_d")
    if d:
        lines += ["## Part D, shared axis 2 and death in NHANES 2009 to 2018", "", f"Status {_words(d.get('status'))}.",
                  f"Domain {_count(d.get('domain_participants_floor20'))}. Weighted correlation of shared axis 2 with "
                  f"the red-cell axis {_f((d.get('descriptive') or {}).get('weighted_corr_shared_pc2_with_red_cell_axis'))}.",
                  ""]
        if d.get("exposures"):
            lines += ["| Exposure | Endpoint | Events | Base | Plus 19 raw labs | Raw analog | Beside raw analog | "
                      "Beside red-cell axis |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
            for e, entry in d["exposures"].items():
                for endpoint, x in (entry.get("endpoints") or {}).items():
                    if x.get("status") != "fitted":
                        lines.append(f"| {_words(e)} | {_words(endpoint)} | {_count(x.get('events_floor20'))} | "
                                     "not fitted, stage 0 count screen | | | | |")
                        continue
                    m = x["models"]
                    ra = [k for k in m["raw_analog_base"] if k.endswith("_per_sd")]
                    lines.append(f"| {_words(e)} | {_words(endpoint)} | {_count(x['events_floor20'])} | "
                                 f"{_cox(m['base'], e)} | {_cox(m['base_plus_raw_labs'], e)} | "
                                 f"{_hr(m['raw_analog_base'].get(ra[0])) if ra else 'not estimable'} | "
                                 f"{_cox(m['bran_and_raw_analog_base'], e)} | "
                                 f"{_cox(m['bran_and_red_cell_axis_base'], e)} |")
            lines += ["", "Holm-adjusted p values for family D " + ", ".join(
                f"{_words(k)} {_p(v)}" for k, v in (d.get("holm_adjusted_p") or {}).items()) + ".", ""]

    lines += ["## Interpretation limits", "",
              "The clinical-only state is a fixed function of laboratory values and age, so a flexible model of the "
              "same raw values could match any association here. The 19-lab models test only what the state adds "
              "beyond a linear laboratory model. NHANES 2005 to 2008 contributed rows to encoder training and is "
              "description only. The NHANES route shows 11 of the 13 KNHANES fields. An outcome-trained flexible "
              "ceiling remains PLACEHOLDER.", ""]
    return _finish(lines)


def _finish(lines) -> str:
    text = "\n".join(lines) + "\n"
    for ch in FORBIDDEN:
        if ch in text:
            raise DR.ReportError("f6x_report_forbidden_punctuation")
    return text


def validate_privacy(aggregate: dict) -> None:
    DR.validate_privacy(aggregate)
