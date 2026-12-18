"""report.md for the official-test scoring runner.

validate_prose rejects semicolons, em dashes and colons inside sentences on
every line that is not a table row.
"""
from __future__ import annotations

import re

import ots_protocol as P

FORBIDDEN = (";", "—", "–")
NAMES = {
    P.NATIVE: "BRAN native heads",
    P.NATIVE_RETINAL: "BRAN native retinal-route head",
    P.NATIVE_CLINICAL: "BRAN native clinical-route head",
    "bran_combined_state": "BRAN combined state, tuned logistic",
    "bran_retinal_state": "BRAN retinal state, tuned logistic",
    "raw_clinical_age": "Raw clinical values and age",
    "retfound_green_clinical_age": "RETFound-Green with clinical values and age",
    "visionfm_last4_clinical_age": "VisionFM with clinical values and age",
    "dinov3_generic_clinical_age": "DINOv3 with clinical values and age",
    "labrador_clinical_retinal_age": "Labrador with clinical values, BRAN eye features and age",
    "retfound_green_age": "RETFound-Green with age",
    "visionfm_last4_age": "VisionFM with age",
    "dinov3_generic_age": "DINOv3 with age",
    "retfound_green_pca64_clinical_age": "RETFound-Green PCA-64 with clinical values and age",
    "visionfm_last4_pca64_clinical_age": "VisionFM PCA-64 with clinical values and age",
    "dinov3_generic_pca64_clinical_age": "DINOv3 PCA-64 with clinical values and age",
}
if not set(P.LOGISTIC_ARMS) | {P.NATIVE, P.NATIVE_RETINAL, P.NATIVE_CLINICAL} <= set(NAMES):
    raise ValueError("report_arm_names_incomplete")


def _descriptive_table(rows: dict) -> list:
    lines = ["| Comparator | Difference | 95% interval |", "| --- | --- | --- |"]
    for comp, row in rows.items():
        lines.append(f"| {NAMES.get(comp, comp)} | {_v(row['difference'])} | {_ci(row['ci95'])} |")
    return lines


def validate_prose(text: str) -> None:
    for number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith(("|", "#", "```")):
            continue
        body = re.sub(r"`[^`]*`", "", stripped)
        for mark in FORBIDDEN:
            if mark in body:
                raise ValueError(f"report_punctuation_line_{number}")
        if re.search(r"[A-Za-z0-9)] *: ", body) or body.endswith(":"):
            raise ValueError(f"report_colon_line_{number}")


def _v(x) -> str:
    if x is None:
        return "not estimable"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:+.4f}" if x < 0 or x > 0 and abs(x) < 0.5 else f"{x:.4f}"
    return str(x)


def _ci(pair) -> str:
    if not pair or pair[0] is None:
        return "not estimable"
    return f"{pair[0]:.4f} to {pair[1]:.4f}"


def _family_table(block: dict, key: str, two_sided: bool) -> list:
    lines = ["| Comparator | Difference | 95% interval | Family bound | Shown |", "| --- | --- | --- | --- | --- |"]
    for comp, row in block[key].items():
        bound = _ci(row.get("bonferroni_interval")) if two_sided else _v(row.get("one_sided_bonferroni_lower_bound"))
        shown = ("better" if row.get("reference_shown_better") else
                 "worse" if row.get("reference_shown_worse") else "not shown")
        lines.append(f"| {NAMES.get(comp, comp)} | {_v(row['difference'])} | {_ci(row['ci95'])} | {bound} | {shown} |")
    return lines


def _detection(block: dict, title: str) -> list:
    lines = [f"### {title}", ""]
    if block.get("status") != "estimated":
        lines += [f"Not estimable. {block.get('admitted_count', 0)} endpoints met the admission rule of at least "
                  f"{P.MIN_PER_CLASS} positives and {P.MIN_PER_CLASS} negatives, and the protocol needs "
                  f"{P.MIN_ADMITTED_ENDPOINTS}.", ""]
        return lines
    lines += [f"{block['admitted_count']} of 26 endpoints were admitted. Valid bootstrap draws {block['valid_draws']}.", "",
              "| Arm | Macro AUROC | 95% interval |", "| --- | --- | --- |"]
    for arm, row in block["arms"].items():
        lines.append(f"| {NAMES.get(arm, arm)} | {row['macro_auroc']:.4f} | {_ci(row['ci95'])} |")
    lines += ["", "BRAN native heads minus each comparator given both modalities.", ""]
    lines += _family_table(block, "primary_family", two_sided=False)
    decision = block["primary_decision"]
    exceeded = ", ".join(NAMES.get(c, c) for c in decision["comparators_exceeded"]) or "none"
    lines += ["", f"Comparators exceeded with the family bound above zero are {exceeded}. Figure 3c "
                  f"{'replicated' if decision['figure_3c_replicated'] else 'did not replicate'} on this population.",
              "", "Prespecified descriptive contrasts, BRAN native heads minus each comparator. These are the "
                  "dimension-matched PCA-64 foundation model readouts that BRAN did not beat in development and the "
                  "tuned probe on the BRAN combined state, which measures label exposure. Marginal 95% intervals, "
                  "no decision rule, reported in any direction.", ""]
    lines += _descriptive_table(block["descriptive_contrasts"])
    lines += ["", "Eye alone, BRAN retinal state minus each retinal foundation model with age.", ""]
    lines += _family_table(block, "eye_alone_family", two_sided=True)
    lines += ["", "Descriptive retinal increment in the native heads, combined route minus clinical route.", "",
              "| Macro | Difference | 95% interval |", "| --- | --- | --- |"]
    for label, row in block["descriptive_retinal_increment_native_heads"].items():
        if "difference" in row:
            lines.append(f"| {label.replace('_', ' ')} | {_v(row['difference'])} | {_ci(row['ci95'])} |")
        else:
            lines.append(f"| {label.replace('_', ' ')} | not estimable | not estimable |")
    lines.append("")
    sec = block.get("macro_20_endpoint", {})
    if sec.get("status") == "secondary":
        lines += [f"Over the {len(sec['endpoints'])} admitted endpoints outside the six measurement-defined "
                  f"cardiometabolic endpoints, the native macro AUROC was {sec['native_macro_auroc']:.4f}.", ""]
        lines += ["| Comparator | Difference | 95% interval | Family bound |", "| --- | --- | --- | --- |"]
        for comp, row in sec["contrasts"].items():
            lines.append(f"| {NAMES.get(comp, comp)} | {_v(row['difference'])} | {_ci(row['ci95'])} | "
                         f"{_v(row['one_sided_bonferroni_lower_bound'])} |")
        lines += ["", "Descriptive contrasts over the same endpoints.", ""]
        lines += _descriptive_table(sec["descriptive_contrasts"])
        lines.append("")
    for label, title in (("macro_ocular", "eye conditions"), ("macro_non_ocular", "other conditions")):
        sub = block.get(label, {})
        if sub.get("status") != "descriptive":
            continue
        lines += [f"Descriptive macro over the {len(sub['endpoints'])} admitted {title}, native macro AUROC "
                  f"{sub['native_macro_auroc']:.4f}.", ""]
        lines += _descriptive_table({**sub["contrasts"], **sub["descriptive_contrasts"]})
        lines.append("")
    lines += ["| Admitted endpoint | Native AUROC | Raw clinical AUROC |", "| --- | --- | --- |"]
    native = block["arms"][P.NATIVE]["endpoint_auroc"]
    raw = block["arms"]["raw_clinical_age"]["endpoint_auroc"]
    for name in native:
        lines.append(f"| `{name}` | {native[name]:.4f} | {raw[name]:.4f} |")
    lines.append("")
    return lines


def render(aggregate: dict) -> str:
    mode = aggregate["mode"]
    results = aggregate["results"]
    lines = ["# BRAN R7 official test scoring", ""]
    if mode == "rehearsal":
        lines += [f"This is a rehearsal on development data. Development fold {P.REHEARSAL_TARGET_FOLD} people "
                  "were passed through the new test-path loaders as if they were the test cohort, through all five "
                  "fold models and the five-fold ensemble, while development fold 0 people took the separate check "
                  f"branch. The fold {P.REHEARSAL_TARGET_FOLD} model outputs, its comparator refits, the "
                  "re-extracted foundation model features, the inputs and the labels of the target people were "
                  "compared with the sealed held-out values, and every fold model was compared with its own sealed "
                  "held-out values. Four of the five fold models trained on the target people, so the numbers below "
                  "are in-sample and are not a result.", ""]
    elif mode == "execute":
        lines += ["This is the single locked scoring of the AI-READI official test. It is a previously accessed "
                  "paired check. The predecessor run of 26 August 2026 decoded official test inputs, including ten "
                  "condition source fields and the nine blood counts, and scored five functional targets. For BRAN "
                  "the verifier established that the R7 development identities equal the train and validation rows "
                  "and that no static path and no receipt flag in the BRAN code closure reaches the official test "
                  "split. The adapted retinal tower embedded official test photographs at inference only, and the R7 "
                  "retinal inputs for these people come from those embeddings. The BRAN encoder and native heads saw "
                  "the 26 labels in development training and the foundation models did not.", ""]
    else:
        lines += ["This is a synthetic selftest with fabricated numbers. Nothing here is a result.", ""]
    lines += [f"Run protocol SHA-256 `{aggregate['protocol_sha256']}`. Fixed scoring protocol SHA-256 "
              f"`{aggregate['scoring_protocol_sha256']}`. Prediction lock SHA-256 `{aggregate['prediction_lock_sha256']}`, "
              "computed before any label was decoded.", "",
              f"People in the cohort, floored to 20, {results['people_floor20']}. People with all three routes, "
              f"floored to 20, {results['people_with_all_routes_floor20']}.", "",
              "## Condition detection", ""]
    lines += _detection(results["ensemble"], "Five-fold ensemble, primary")
    lines += _detection(results["fold0_sensitivity"], "Fold 0 deployed model, sensitivity")
    lines += ["## Haemoglobin from the eye with the whole blood count hidden", ""]
    hb = results.get("S2_hb_from_eye", {}).get("ensemble", {})
    if hb.get("status") == "estimated":
        lines += [f"Mean absolute error was {hb['mae_eye_and_remaining']:.3f} g/dL with the eye and "
                  f"{hb['mae_remaining_no_eye']:.3f} g/dL without it. The difference was "
                  f"{hb['difference_eye_minus_no_eye']:+.3f} g/dL with 95% interval {_ci(hb['ci95'])}. The criterion of "
                  f"an upper bound below zero was {'met' if hb['criterion_met_upper_bound_below_zero'] else 'not met'}.", ""]
    else:
        lines += [f"Status `{hb.get('status', 'not_available')}`.", ""]
    lines += ["## Low haemoglobin referral", ""]
    s3 = results.get("S3_low_hb_net_benefit", {})
    for key, title in (("fold0_deployed_estimand", "Fold 0 deployed model, the estimand"),
                       ("ensemble_descriptive", "Five-fold mean, descriptive")):
        nb = s3.get(key, {})
        lines += [f"### {title}", ""]
        if nb.get("status") == "estimated":
            lines += [f"Net benefit at a risk threshold of {nb['threshold']} was "
                      f"{nb['net_benefit_eye_and_remaining']:.4f} with the eye and {nb['net_benefit_remaining_no_eye']:.4f} "
                      f"without it, a difference of {nb['difference_eye_minus_no_eye']:+.4f} with 95% interval "
                      f"{_ci(nb['ci95'])}.", ""]
            if key == "fold0_deployed_estimand":
                lines += [f"The criterion of a lower bound above zero was "
                          f"{'met' if nb['criterion_met_lower_bound_above_zero'] else 'not met'}.", ""]
            else:
                lines += ["The recalibration was fitted on single model predictions, and averaging five models "
                          "narrows their spread, so this row carries no criterion.", ""]
        else:
            lines += [f"Status `{nb.get('status', 'not_available')}`. The protocol withholds net benefit when cases, "
                      "controls or the true and false positive cells fall below 20.", ""]
    lines += ["## Red-cell axis", ""]
    axis = results.get("S4_red_cell_axis", {})
    if axis.get("status") == "estimated":
        lines += [f"The frozen development direction gave a coupling of {axis['frozen_coupling']:.4f} against an "
                  f"image-swap null 95th percentile of {axis['null_q95']:.4f}, permutation p {axis['permutation_p']}. "
                  f"The criterion was {'met' if axis['criterion_met'] else 'not met'}. The frozen raw comparator axis "
                  f"gave {axis.get('raw_comparator_frozen_coupling')}.", ""]
    else:
        lines += [f"Status `{axis.get('status', 'not_available')}`.", ""]
    power = P.power_statement()
    lines += ["## Power stated before scoring", "",
              "The protocol fixed these approximate powers before any official test access. With about 300 scored "
              "people a bound at or below zero is the expected outcome for four of the five primary comparators even "
              "if the development effect is real. Such a bound is reported as not shown and never as equivalence.", "",
              "| Comparator | Development difference | Power, optimistic | Power, pessimistic |", "| --- | --- | --- | --- |"]
    for comp, row in power["primary_per_comparator"].items():
        lines.append(f"| {NAMES.get(comp, comp)} | {row['development_difference']:+.4f} | {row['power_optimistic']} | "
                     f"{row['power_pessimistic']} |")
    joint = power["probability_all_five_bounds_above_zero"]
    lines += ["", f"The chance that all five bounds clear zero cannot exceed the smallest marginal power, so it is "
                  f"{joint['statement']}, limited by {NAMES.get(joint['limiting_comparator'])}.", ""]
    lines += ["## Privacy", "", "No row, identifier, label, prediction, embedding, state or bootstrap draw was written. "
              "Counts are floored to 20.", ""]
    text = "\n".join(lines)
    validate_prose(text)
    return text


def render_failure(failure: dict) -> str:
    if failure.get("labels_decoded") is False:
        rule = ("No label had been decoded. A new attempt with the identical protocol needs a new author approval "
                "that names this attempt.")
    else:
        rule = ("Labels may have been decoded, so this attempt counts as having used the single scoring. A new attempt "
                "needs a new author approval that names this attempt and acknowledges the exposure, and it must run "
                "the same code, the same scoring protocol and the same rehearsal.")
    text = ("# BRAN R7 official test scoring\n\n"
            f"Technical failure in phase `{failure['phase']}` with reason `{failure['reason_code']}`. "
            f"Inputs decoded `{failure['inputs_decoded']}`. Labels decoded `{failure['labels_decoded']}`. "
            f"No result exists. {rule}\n")
    text += _diagnostics_table(failure.get("diagnostics") or {})
    validate_prose(text)
    return text


def _diagnostics_table(diagnostics: dict) -> str:
    """The values the tolerance checks recorded before the failure, one row per check, model and measure."""
    rows = []
    for gate, models in sorted(diagnostics.items()):
        if not isinstance(models, dict):
            rows.append(f"| `{gate}` | | | `{models}` |")
            continue
        for model, values in sorted(models.items()):
            if not isinstance(values, dict):
                rows.append(f"| `{gate}` | `{model}` | | `{values}` |")
                continue
            for measure, value in sorted(values.items()):
                rows.append(f"| `{gate}` | `{model}` | `{measure}` | `{value}` |")
    if not rows:
        return ""
    return ("\nThe gates that ran recorded these aggregate values before the run stopped.\n\n"
            "| Gate | Model | Measure | Value |\n|---|---|---|---|\n" + "\n".join(rows) + "\n")


def headline(aggregate: dict) -> list:
    out = []
    block = aggregate["results"]["ensemble"]
    if block.get("status") == "estimated":
        out.append(f"admitted_endpoints={block['admitted_count']} native_macro={block['arms'][P.NATIVE]['macro_auroc']}")
        for comp, row in block["primary_family"].items():
            out.append(f"primary {comp} difference={row['difference']} bound={row['one_sided_bonferroni_lower_bound']} "
                       f"shown={row['reference_shown_better']}")
        out.append(f"figure_3c_replicated={block['primary_decision']['figure_3c_replicated']}")
    else:
        out.append(f"primary status={block.get('status')}")
    return out
