"""Render report.md from the aggregate only. No data access.

The renderer writes no semicolons, colons or em dashes, including in tables,
and the tests scan the rendered text for them.
"""
from __future__ import annotations

from typing import Any, Mapping

import tb_kernel as kernel

F1_LABELS = {
    "bran_combined_state": "BRAN combined state",
    "bran_clinical_state": "BRAN clinical state",
    "bran_retinal_state": "BRAN retinal state",
    "retfound_green_age": "RETFound-Green + age",
    "visionfm_last4_age": "VisionFM last4 + age",
    "dinov3_generic_age": "DINOv3 generic + age",
    "retfound_green_clinical_age": "RETFound-Green + clinical + age",
    "visionfm_last4_clinical_age": "VisionFM last4 + clinical + age",
    "dinov3_generic_clinical_age": "DINOv3 generic + clinical + age",
    "labrador_clinical_age": "Labrador clinical + age",
    "labrador_clinical_retinal_age": "Labrador clinical + retinal + age",
    "blood_age": "Blood + age",
    "raw_clinical_age": "Raw clinical + age",
    "raw_clinical_retinal_age": "Raw clinical + retinal + age",
    kernel.HGB_ARM: "Gradient boosting on raw clinical + age",
}
REP_LABELS = {"retfound_green": "RETFound-Green", "visionfm_last4": "VisionFM last4",
              "dinov3_generic": "DINOv3 generic", "labrador": "Labrador", "raw_retinal": "Raw retinal features"}
BANNED = (";", ":", "—", "–")


def label(arm: str, layout: kernel.Layout = kernel.PRODUCTION) -> str:
    if arm in F1_LABELS:
        return F1_LABELS[arm]
    rep, k = kernel._pca_parts(arm, layout)
    return f"{REP_LABELS[rep]} PCA-{k} + clinical + age"


def _abs(metric: Mapping[str, Any]) -> str:
    return f"{metric['auroc']:.4f} [{metric['ci95'][0]:.4f}, {metric['ci95'][1]:.4f}]"


def _delta(metric: Mapping[str, Any]) -> str:
    return f"{metric['delta']:+.4f} [{metric['ci95'][0]:+.4f}, {metric['ci95'][1]:+.4f}]"


def _sci(value: float) -> str:
    mantissa, exponent = f"{value:.0e}".split("e")
    return f"{mantissa}e{int(exponent)}"


def _row(cells) -> str:
    return "| " + " | ".join(cells) + " |"


def _header(cells) -> list[str]:
    return [_row(cells), _row(["---"] * len(cells))]


def _count(value: Any) -> str:
    return "fewer than 20" if value == "<20" else str(value)


def _macro_table(block: Mapping[str, Any], arms, layout, untuned: Mapping[str, Any] | None,
                 selection: Mapping[str, Any] | None) -> list[str]:
    head = ["Readout arm", "Tuned AUROC (95% CI)", "BRAN combined minus arm (paired 95% CI)"]
    if untuned is not None:
        head.append("Untuned F1 AUROC (95% CI)")
    if selection is not None:
        head.append("Median selected log10 C")
    lines = _header(head)
    for arm in arms:
        cells = [label(arm, layout), _abs(block["arms"][arm]),
                 "Reference" if arm == kernel.REFERENCE else _delta(block["paired_differences"][arm])]
        if untuned is not None:
            cells.append(_abs(untuned["arms"][arm]) if arm in untuned["arms"] else "Not in F1")
        if selection is not None:
            row = selection[arm]
            cells.append(f"{row['median']:+.2f}" if row["parameter"] == "log10_C" else "Not a C model")
        lines.append(_row(cells))
    return lines


def _endpoint_tables(extended: Mapping[str, Any], arms, layout, paired: bool) -> list[str]:
    lines: list[str] = []
    chunks = [tuple(a for a in arms if a in kernel.F1_ARMS), tuple(a for a in arms if a not in kernel.F1_ARMS)]
    for chunk in chunks:
        shown = tuple(a for a in chunk if not (paired and a == kernel.REFERENCE))
        if not shown:
            continue
        lines += _header(["Endpoint"] + [label(a, layout) for a in shown])
        for endpoint, row in extended["endpoints"].items():
            if paired:
                cells = [_delta(row["paired_differences"][a]) for a in shown]
            else:
                cells = [_abs(row["arms"][a]) for a in shown]
            lines.append(_row([endpoint] + cells))
        lines.append("")
    return lines


def render(aggregate: Mapping[str, Any], *, layout: kernel.Layout = kernel.PRODUCTION,
           untuned: Mapping[str, Any] | None = None, mode: str = "execute") -> str:
    """Return report.md text for a completed or failed aggregate."""
    if aggregate.get("status") != "completed":
        return render_failure(aggregate)
    results = aggregate["results"]
    arms = tuple(results["arms"])
    extended = results["primary"]["extended"]
    selection = results["selection"]
    untuned_macro = None if untuned is None else untuned["macro"]
    lines = ["# BRAN tuned readout benchmark", ""]
    if mode == "selftest":
        lines += ["This is a selftest on fabricated synthetic data. No number in this file describes any person "
                  "or any real model. The untuned column, when present, comes from the original F1 fixed probe run "
                  "on the same synthetic data.", ""]
    lines += [
        "This analysis repeats the F1 fourteen-arm fixed-readout benchmark on the same people, outer folds, "
        "endpoints and input features. The only change to those fourteen arms is that the logistic penalty is "
        "chosen by nested cross-validation instead of being fixed at C equal to 1. The analysis adds "
        "dimension-matched PCA arms, a gradient boosting arm on raw clinical inputs plus age with native missing "
        "values, and a shared-C sensitivity. The sealed F1 result is unchanged and is shown beside the tuned values.",
        "",
        "The BRAN encoder saw the 26 condition labels during training on every outer-training fold, while "
        "RETFound-Green, VisionFM, DINOv3 and Labrador never saw these labels. Any BRAN advantage below therefore "
        "mixes representation quality with label exposure. The comparison matches the downstream readout and the "
        "information budget only, not upstream supervision, pretraining population, feature dimension or compute.",
        "",
        "These are reused development data scored with five outer participant folds. This is not an external or "
        "untouched test. RETFound-Green is not the original RETFound model. Labrador is a blood and clinical model. "
        "Endpoint intervals are exploratory and not adjusted for multiplicity.",
        "",
        "## Macro AUROC over all 26 endpoints",
        "",
        "The paired column is BRAN combined minus each arm on the shared within-fold participant bootstrap draws. "
        "Absolute and paired intervals are different quantities.",
        "",
    ]
    lines += _macro_table(extended["macro"], arms, layout, untuned_macro, selection)
    lines += ["", "## Prespecified five-comparator family", "",
              "These are the F1 one-sided Bonferroni lower bounds for BRAN combined minus each of the five fixed "
              "comparators, taken at the first percentile of the shared macro draws. BRAN is described as exceeding "
              "a comparator only where the adjusted lower bound is above zero. Otherwise the result is a tie or a "
              "loss. No automatic clinical superiority label is produced.", ""]
    family = extended["macro"]["primary_family_one_sided_bonferroni_lower"]
    head = ["Comparator", "Tuned adjusted lower bound", "Above zero"]
    if untuned is not None:
        head.append("Untuned F1 adjusted lower bound")
    lines += _header(head)
    for arm in kernel.PRIMARY_FAMILY:
        cells = [label(arm, layout), f"{family[arm]:+.4f}", "yes" if family[arm] > 0 else "no"]
        if untuned is not None:
            cells.append(f"{untuned['primary_family']['one_sided_bonferroni_lower'][arm]:+.4f}")
        lines.append(_row(cells))
    others = len(arms) - 1
    lines += ["", "## Supplementary all-arm family", "",
              f"This family was not prespecified in F1. It applies a one-sided Bonferroni correction over all {others} "
              "non-reference arms, so that every arm, including the new ones, has an adjusted bound. It is more "
              "conservative than the five-comparator family and does not replace it.", ""]
    supplementary = extended["macro"]["supplementary_all_arm_one_sided_bonferroni_lower"]
    lines += _header(["Readout arm", "Adjusted lower bound", "Above zero"])
    for arm in arms[1:]:
        lines.append(_row([label(arm, layout), f"{supplementary[arm]:+.4f}", "yes" if supplementary[arm] > 0 else "no"]))
    secondary = extended["macro_secondary"]
    lines += ["", f"## Macro AUROC over {secondary['endpoint_count']} endpoints", "",
              "This secondary macro removes elevated A1C, obesity, high blood pressure, high cholesterol, type 2 "
              "diabetes and prediabetes. Their definitions or direct inputs overlap the clinical measurements, for "
              "example HbA1c for elevated A1C and BMI for obesity. The exclusion list follows the master outline and "
              "still needs confirmation against the endpoint registry classes.", ""]
    lines += _macro_table(secondary, arms, layout, None, None)
    sec_family = secondary["primary_family_one_sided_bonferroni_lower"]
    lines += ["", "Five-comparator one-sided Bonferroni lower bounds on this secondary macro follow.", ""]
    lines += _header(["Comparator", "Adjusted lower bound", "Above zero"])
    for arm in kernel.PRIMARY_FAMILY:
        lines.append(_row([label(arm, layout), f"{sec_family[arm]:+.4f}", "yes" if sec_family[arm] > 0 else "no"]))
    sensitivity = results["shared_c_sensitivity"]
    lines += ["", "## Shared-C sensitivity", "",
              "Every logistic arm is refit with the C that nested selection chose for raw clinical plus age in the "
              "same endpoint and outer fold. Gradient boosting has no C and is left out of this sensitivity.", ""]
    if sensitivity["status"] == "completed":
        s_ext = sensitivity["extended"]
        lines += _header(["Readout arm", "Shared-C AUROC (95% CI)", "BRAN combined minus arm (paired 95% CI)",
                          "Per-arm tuned AUROC"])
        for arm in tuple(results["logistic_arms"]):
            lines.append(_row([label(arm, layout), _abs(s_ext["macro"]["arms"][arm]),
                               "Reference" if arm == kernel.REFERENCE else _delta(s_ext["macro"]["paired_differences"][arm]),
                               f"{extended['macro']['arms'][arm]['auroc']:.4f}"]))
        s_family = s_ext["macro"]["primary_family_one_sided_bonferroni_lower"]
        lines += ["", "Five-comparator one-sided Bonferroni lower bounds under the shared C follow.", ""]
        lines += _header(["Comparator", "Adjusted lower bound", "Above zero"])
        for arm in kernel.PRIMARY_FAMILY:
            lines.append(_row([label(arm, layout), f"{s_family[arm]:+.4f}", "yes" if s_family[arm] > 0 else "no"]))
    else:
        lines += ["PLACEHOLDER. The shared-C sensitivity was withheld because at least one refit at the shared C "
                  "did not converge. The primary tuned result above is unaffected."]
    cells = kernel.OUTER_FOLDS * len(extended["endpoints"])
    lines += ["", "## Selected regularisation", "",
              f"Each logistic arm has one selected C per endpoint and outer fold, {cells} cells in all. Edge counts below "
              "20 are suppressed. Selection at the grid edge suggests that the grid may be too narrow for that arm. "
              "For gradient boosting the tuned quantity is the number of boosting iterations.", ""]
    lines += _header(["Readout arm", "Median", "Interquartile range", "Range", "Cells at lower edge",
                      "Cells at upper edge"])
    for arm in arms:
        row = selection[arm]
        unit = "log10 C" if row["parameter"] == "log10_C" else "iterations"
        lines.append(_row([label(arm, layout), f"{row['median']:+.2f} {unit}" if unit == "log10 C" else f"{row['median']:.0f} {unit}",
                           f"{row['q25']:+.2f} to {row['q75']:+.2f}" if unit == "log10 C" else f"{row['q25']:.0f} to {row['q75']:.0f}",
                           f"{row['min']:+.2f} to {row['max']:+.2f}" if unit == "log10 C" else f"{row['min']:.0f} to {row['max']:.0f}",
                           _count(row["lower_edge_cells"]["count"]), _count(row["upper_edge_cells"]["count"])]))
    fallback = [a for a in arms if selection[a].get("refit_fallback_cells", {}).get("any")]
    rejected = [a for a in arms if selection[a].get("nonconverged_inner_candidates", {}).get("any")]
    lines += ["", ("No outer refit needed the prespecified step down to a smaller C." if not fallback else
                   "The prespecified step down to the next smaller C was used for " + ", ".join(label(a, layout) for a in fallback) + "."),
              ("Every inner candidate converged." if not rejected else
               "Some inner candidates did not converge and were excluded from selection for "
               + ", ".join(label(a, layout) for a in rejected) + "."), ""]
    lines += ["## Endpoint AUROC", "", "All arms are shown for all 26 recorded conditions. Intervals are exploratory "
              "marginal 95% intervals.", ""]
    lines += _endpoint_tables(extended, arms, layout, paired=False)
    lines += ["## Endpoint paired differences", "", "Values are BRAN combined minus each arm with paired 95% intervals. "
              "Negative and null comparisons remain visible.", ""]
    lines += _endpoint_tables(extended, arms, layout, paired=True)
    grid = tuple(layout.c_grid)
    big, small = layout.pca_dims
    lines += ["## Design and provenance", "",
              f"- The C grid has {len(grid)} points from {_sci(grid[0])} to {_sci(grid[-1])} on a log scale. C is chosen per arm, endpoint "
              "and outer fold by the unweighted mean validation log loss over the five authenticated inner folds, and "
              "ties go to the smaller C.",
              "- The inner folds are the five authenticated original inner-fold assignments that F1 carried as "
              "provenance only. Here they define the inner selection partitions.",
              "- Inner paths are warm started along ascending C. The outer refit at the chosen C is a cold start "
              "with F1's StandardScaler plus L2 logistic recipe, lbfgs and at most 5000 iterations.",
              "- PCA arms standardize the representation and fit PCA inside every training split, inner and outer, "
              f"on that split's benchmark rows only. PCA-{small} uses the first {small} axes of the PCA-{big} fit.",
              "- Gradient boosting uses fixed tree settings and chooses the number of iterations by the same inner "
              "log loss rule. Masked or ineligible clinical values enter as missing values.",
              "- Uncertainty uses F1's shared within-fold participant bootstrap with 1000 draws, seed 91501 and at "
              "least 900 valid shared draws. The fourteen F1 arms are also summarized by F1's own summary code, "
              "and the extended summary must match it exactly.",
              f"- Protocol SHA-256 is `{aggregate['protocol_sha256']}`.",
              ]
    ref = aggregate.get("f1_reference")
    if ref:
        lines += [f"- The sealed F1 protocol SHA-256 is `{ref['protocol_sha256']}` and its aggregate SHA-256 is "
                  f"`{ref['aggregate_sha256']}`. The rebuilt source binding equals the F1 binding exactly."]
    lines += [f"- Runtime was {aggregate['runtime_minutes']:.1f} minutes on two numerical threads.", ""]
    text = "\n".join(lines) + "\n"
    check_prose(text)
    return text


def render_failure(aggregate: Mapping[str, Any]) -> str:
    site = aggregate.get("code_site", {})
    text = "\n".join([
        "# BRAN tuned readout benchmark", "",
        "PLACEHOLDER. This attempt ended in a technical failure and produced no performance estimate. "
        "A technical failure is not evidence about any model.", "",
        f"- Phase was {aggregate.get('phase', 'unknown')}.",
        f"- Failure code was {aggregate.get('reason_code', 'unclassified')}.",
        f"- Code site was {site.get('file', 'unclassified')} line {site.get('line', 'unknown')}.",
        "- No patient-level output was written.", ""]) + "\n"
    check_prose(text)
    return text


def check_prose(text: str) -> None:
    for mark in BANNED:
        kernel.require(mark not in text, "report_prose_rule_violated")
