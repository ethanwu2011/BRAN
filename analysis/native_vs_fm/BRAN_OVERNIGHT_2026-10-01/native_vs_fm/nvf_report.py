"""Render report.md from the aggregate only. No data access.

The renderer writes no semicolons, colons or em or en dashes, including in
tables, and the tuned benchmark's text checker is applied to the finished text.
"""
from __future__ import annotations

from typing import Any, Mapping

import nvf_groups
import nvf_kernel as nk
import tb_kernel as kernel
import tb_report

_TB = {arm: tb_report.label(arm, kernel.PRODUCTION) for arm in nk.LOGISTIC_ARMS}
LABELS = {
    **{arm: _TB[arm] + " (tuned logistic)" for arm in nk.LOGISTIC_ARMS},
    nk.NATIVE: "BRAN native heads",
    nk.NATIVE_CLINICAL: "BRAN native clinical-route head",
    nk.NATIVE_RETINAL: "BRAN native retinal-route head",
    "mlp_bran_combined_state": "MLP on BRAN combined state",
    "mlp_retfound_green_clinical_age": "MLP on RETFound-Green + clinical + age",
    "mlp_visionfm_last4_clinical_age": "MLP on VisionFM last4 + clinical + age",
    "mlp_dinov3_generic_clinical_age": "MLP on DINOv3 generic + clinical + age",
    "mlp_labrador_clinical_retinal_age": "MLP on Labrador clinical + retinal + age",
}
SHORT = {**_TB,
         nk.NATIVE: "BRAN native heads", nk.NATIVE_CLINICAL: "BRAN native clinical head",
         nk.NATIVE_RETINAL: "BRAN native retinal head",
         **{arm: "MLP " + tb_report.F1_LABELS[source] for arm, source in nk.MLP_SOURCES.items()}}
READOUT_TEXT = {"tuned_logistic": "Tuned logistic", "native_head_no_refit": "Native head, no refit",
                "mlp_one_hidden_layer": "MLP, one hidden layer"}
FAMILY_TITLES = {
    "primary_native_minus_tuned_logistic": "Primary family, BRAN native heads minus the five F1 comparators under tuned logistic",
    "secondary_native_minus_fm_mlp": "Secondary family, BRAN native heads minus each foundation-model MLP probe",
    "secondary_bran_mlp_minus_fm_mlp": "Secondary family, MLP on BRAN combined state minus each foundation-model MLP probe",
    "eye_alone_bran_retinal_minus_fm_age": "Eye-alone family, BRAN retinal state minus each retinal foundation model + age",
}
DESCRIPTIVE_TEXT = {
    "native_minus_refit_logistic_on_bran_combined": "BRAN native heads minus a refit tuned logistic probe on the same BRAN combined state",
    "native_minus_mlp_on_bran_combined": "BRAN native heads minus an MLP probe on the same BRAN combined state",
    "native_retinal_minus_retfound_green_age": "BRAN native retinal-route head minus RETFound-Green + age",
    "native_retinal_minus_visionfm_last4_age": "BRAN native retinal-route head minus VisionFM last4 + age",
    "native_retinal_minus_dinov3_generic_age": "BRAN native retinal-route head minus DINOv3 generic + age",
    **{f"mlp_minus_logistic_{source}": f"MLP minus tuned logistic on {tb_report.F1_LABELS[source]}"
       for source in nk.MLP_SOURCES.values()},
}
AMENDMENT_TEXT = {
    "native_combined_minus_native_clinical": "BRAN native heads, combined route minus clinical route",
    "native_combined_minus_native_retinal": "BRAN native heads, combined route minus retinal route",
    "native_combined_minus_tuned_bran_clinical_state": "BRAN native heads minus BRAN clinical state, tuned logistic",
    "native_combined_minus_tuned_raw_clinical_age": "BRAN native heads minus Raw clinical + age, tuned logistic",
    **{name: f"BRAN native heads minus {_TB[comp]}, tuned logistic" for name, (_, comp) in nk.AMENDMENT_PANEL_A.items()},
    **{name: f"{_TB[ref]} minus {_TB[comp]}, tuned logistic" for name, (ref, comp) in nk.AMENDMENT_FM.items()},
}
GROUP_HEAD = {g: f"{nvf_groups.GROUP_LABELS[g]} ({nvf_groups.GROUP_SIZES[g]})" for g in nvf_groups.GROUP_NAMES}
GROUP_HEAD.update({g: f"{nvf_groups.DESCRIPTIVE_GROUP_LABELS[g]} ({nvf_groups.DESCRIPTIVE_GROUP_SIZES[g]})"
                   for g in nvf_groups.DESCRIPTIVE_GROUP_NAMES})
ALL_GROUPS = nvf_groups.GROUP_NAMES + nvf_groups.DESCRIPTIVE_GROUP_NAMES
EXCLUDED_TEXT = "elevated A1C, high cholesterol, high blood pressure, obesity, type 2 diabetes and prediabetes"
_abs, _delta, _row, _header = tb_report._abs, tb_report._delta, tb_report._row, tb_report._header


def label(arm: str) -> str:
    return LABELS[arm]


def _count(value: Any) -> str:
    return "fewer than 20" if value == f"<{kernel.COUNT_FLOOR}" else str(value)


def _family_table(family: Mapping[str, Any], key: str) -> list[str]:
    block = family[key]
    lines = _header(["Comparator", f"{SHORT[family['reference']]} minus comparator (paired 95% CI)",
                     "One-sided Bonferroni lower bound", "Above zero"])
    for arm in family["comparators"]:
        bound = block["one_sided_bonferroni_lower"][arm]
        lines.append(_row([label(arm), _delta(block["paired_differences"][arm]), f"{bound:+.4f}",
                           "yes" if bound > 0 else "no"]))
    return lines


def _absolute_table(block: Mapping[str, Any], readout: Mapping[str, str]) -> list[str]:
    lines = _header(["Readout arm", "Readout", "AUROC (95% CI)", "BRAN combined tuned logistic minus arm (paired 95% CI)"])
    for arm in nk.ALL_ARMS:
        paired = "Reference" if arm == nk.REFERENCE_ABSOLUTE else _delta(block["bran_combined_logistic_minus_arm"][arm])
        lines.append(_row([label(arm), READOUT_TEXT[readout[arm]], _abs(block["arms"][arm]), paired]))
    return lines


def _a3_agreement(row: Mapping[str, Any]) -> str:
    if row["exactly_equal"]:
        return "exactly the sealed A3 value"
    return (f"which differs from the sealed A3 value of {row['a3_sealed_macro_auroc']:.4f} by "
            f"{row['absolute_difference']:.2e}")


def _a3_comparison(check: Mapping[str, Any]) -> str:
    """State, from the computed check, whether the native macro on F1 support equals A3."""
    both, clinical = check["arms"][nk.NATIVE], check["arms"][nk.NATIVE_CLINICAL]
    retinal = check["arms"][nk.NATIVE_RETINAL]
    population = ("F1 matched support and A3's scoring population contain the same people for every endpoint."
                  if check["populations_equal"] else
                  "F1 matched support and A3's scoring population differ for at least one endpoint.")
    text = (f"From here on the native heads are scored on F1's matched support with F1's bootstrap. {population} "
            f"On that support the native combined-route macro AUROC is {both['f1_support_macro_auroc']:.4f}, "
            f"{_a3_agreement(both)}, the native clinical-route macro AUROC is "
            f"{clinical['f1_support_macro_auroc']:.4f}, {_a3_agreement(clinical)}, and the native retinal-route "
            f"macro AUROC is {retinal['f1_support_macro_auroc']:.4f}, {_a3_agreement(retinal)}.")
    if check["populations_equal"] and all(row["exactly_equal"] for row in (both, clinical, retinal)):
        return (text + " Both records apply the same fold-weighted AUROC to the same people, so the point estimates "
                "agree. Only the intervals differ, because F1's bootstrap draws use seed "
                f"{check['f1_bootstrap_seed']} and A3's used seed {check['a3_bootstrap_seed']}.")
    return (text + " The code defines both populations as observed labels intersected with all three route "
            "availabilities and scores both with the same fold-weighted AUROC, so this disagreement was not "
            "expected. It needs review before any native-head result in this report is used.")


def _group_source_sentence(record: Mapping[str, Any]) -> str:
    if record["groups_equal_figure_code"]:
        return ("At launch the figure code was parsed as text and its three groups equalled the frozen groups "
                "exactly.")
    return ("At launch the figure code could not be parsed or its groups no longer equalled the frozen groups. "
            "The frozen groups were used as prespecified, and the figure grouping needs review before these rows "
            "are plotted.")


def _group_cells(row: Mapping[str, Any]) -> list[str]:
    return ([_delta(row["groups"][g]) for g in nvf_groups.GROUP_NAMES]
            + [_delta(row["descriptive_groups"][g]) for g in nvf_groups.DESCRIPTIVE_GROUP_NAMES])


def _strongest_fm(aggregate: Mapping[str, Any], mode: str) -> list[str]:
    """The PCA-64 readouts against the tuned BRAN combined state, with their direction computed, not assumed."""
    absolute = aggregate["results"]["absolute"]
    macro, secondary = absolute["macro"], absolute["macro_secondary"]
    bran = macro["arms"][nk.REFERENCE_ABSOLUTE]
    above = sum(macro["arms"][a]["auroc"] > bran["auroc"] for a in nk.FM_PCA_ARMS)
    count = {0: "None of the three has", 1: "One of the three has", 2: "Two of the three have",
             3: "All three have"}[above]
    parts = [f"{SHORT[a]} at {_abs(macro['arms'][a])}" for a in nk.FM_PCA_ARMS]
    diffs = [f"{_delta(macro['bran_combined_logistic_minus_arm'][a])} over 26 endpoints and "
             f"{_delta(secondary['bran_combined_logistic_minus_arm'][a])} over {secondary['endpoint_count']}"
             for a in nk.FM_PCA_ARMS]
    text = ("The sealed tuned record holds dimension-matched readouts that keep the first 64 principal axes of each "
            "retinal foundation model and add the clinical values, masks and age. They are the strongest tuned "
            "foundation-model readouts in that record and are refit and replayed exactly here. Their macro AUROC is "
            + ", ".join(parts[:-1]) + f" and {parts[-1]}, against {_abs(bran)} for the tuned BRAN combined state. "
            f"{count} a higher 26-endpoint point estimate than the tuned BRAN combined state. BRAN combined state "
            "minus each of them is " + ", ".join(diffs[:-1]) + f" and {diffs[-1]}, in the order listed. The panel A "
            "table below compares the native heads with these readouts as well as with the full-dimension arms.")
    lines = ["### Strongest tuned foundation-model readouts", "", text, ""]
    if mode == "selftest":
        small, big = aggregate["layout"]["pca_dims"][1], aggregate["layout"]["pca_dims"][0]
        lines += [f"In this selftest the synthetic representations are narrower, so the arms labelled PCA-64 keep the "
                  f"first {small} axes of a PCA-{big} fit.", ""]
    return lines


def _amendment(aggregate: Mapping[str, Any], mode: str) -> list[str]:
    results = aggregate["results"]
    absolute = results["absolute"]
    amendment = results["amendment_1"]
    holm = amendment["holm"]
    panel = amendment["panel_a"]
    size = panel["bonferroni"]["family_size"]
    lines = ["", "## Amendment 1, condition groups and modality contrasts", "",
             "Amendment 1 is recorded in AMENDMENT_1_GROUPS.md and was written before attempt 2. It was written "
             "after the tuned aggregate and the sealed A3 native record were known, so this section is a labelled "
             "secondary analysis and not a blind prespecification. It adds the tuned BRAN clinical state, Labrador "
             "clinical + age, the three PCA-64 + clinical + age foundation-model readouts and the native "
             "clinical-route head as arms, compares the native combined heads with every foundation-model readout "
             "refit here and scores every arm on three condition-group macros, the eye conditions, the "
             "cardiometabolic and vascular conditions and the other conditions, grouped as in Figure 2 and Extended "
             "Data Fig. 3. Every value uses the same F1 bootstrap draws as the rest of this report. The primary, "
             "secondary and eye-alone families above and their bounds are unchanged. "
             + _group_source_sentence(aggregate["condition_group_source"]), ""]
    lines += _strongest_fm(aggregate, mode)
    lines += ["### Macro AUROC by condition group", "",
              "Values are macro AUROC with marginal 95% intervals. All six endpoints that the 20-endpoint macro "
              f"removes, {EXCLUDED_TEXT}, are cardiometabolic and vascular endpoints, so they make up half of that "
              "group. Clinical inputs may define their labels, which favours clinical-only arms in that group and "
              "shrinks any gain from adding the eye. The last column is the same group without them, a descriptive "
              "macro over the six remaining endpoints with marginal intervals only and outside the Holm family.", ""]
    lines += _header(["Readout arm", "All 26 endpoints"] + [GROUP_HEAD[g] for g in ALL_GROUPS])
    for arm in nk.ALL_ARMS:
        lines.append(_row([label(arm), _abs(absolute["macro"]["arms"][arm])]
                          + [_abs(absolute["groups"][g]["arms"][arm]) for g in nvf_groups.GROUP_NAMES]
                          + [_abs(absolute["descriptive_groups"][g]["arms"][arm])
                             for g in nvf_groups.DESCRIPTIVE_GROUP_NAMES]))
    lines += ["", "### Panel A, BRAN native heads minus each foundation-model readout", "",
              "Each value is the native combined heads minus one foundation-model readout under tuned logistic, with "
              "a marginal paired 95% interval. A negative value means the foundation-model readout was higher. The "
              f"bound columns give a supplementary one-sided Bonferroni lower bound over the {size} comparators, the "
              f"{100 * panel['bonferroni']['alpha'] / size:.2f}th percentile of the shared macro paired draws, which "
              f"is alpha {panel['bonferroni']['alpha']:g} divided by {size}. This bound was added by Amendment 1 and "
              "does not replace the primary family. An adjusted native "
              "advantage over a readout is stated only where its bound is above zero. For the four comparators that "
              "are also in the primary family the 26-endpoint and 20-endpoint differences are the same paired "
              "differences as there, and the primary family's bound over five remains the confirmatory one. Group "
              "columns carry marginal intervals only.", ""]
    lower = panel["bonferroni"]["one_sided_lower"]
    lines += _header(["Comparator", "26 endpoints", f"Bound over {size}, 26 endpoints", "20 endpoints",
                      f"Bound over {size}, 20 endpoints"] + [GROUP_HEAD[g] for g in ALL_GROUPS])
    for name in nk.AMENDMENT_PANEL_A:
        row = amendment["contrasts"][name]
        lines.append(_row([SHORT[row["comparator"]], _delta(row["macro"]), f"{lower['macro'][name]:+.4f}",
                           _delta(row["macro_secondary"]), f"{lower['macro_secondary'][name]:+.4f}"]
                          + _group_cells(row)))
    lines += ["", "### Native route and foundation-model modality contrasts", "",
              "Each value is the first arm minus the second arm with a marginal paired 95% interval. A negative "
              "value means the second arm was higher. The 26-endpoint native contrast with raw clinical values and "
              "age is the same paired difference as in the primary family. Only the three group columns of the four "
              "native route contrasts are adjusted for multiplicity, in the Holm table below. The eye-only "
              "comparator of each PCA-64 row is the full-dimension foundation model with age, because the tuned "
              "record has no PCA-64 + age arm, so those rows mix the added clinical data with the change of "
              "dimension. The Labrador row adds the raw clinical values and the retinal image features to Labrador.",
              ""]
    lines += _header(["Contrast", "26 endpoints"] + [GROUP_HEAD[g] for g in ALL_GROUPS] + ["20 endpoints"])
    for name in tuple(nk.AMENDMENT_NATIVE) + tuple(nk.AMENDMENT_FM):  # definition order, the aggregate keys are sorted
        row = amendment["contrasts"][name]
        lines.append(_row([AMENDMENT_TEXT[name], _delta(row["macro"])] + _group_cells(row)
                          + [_delta(row["macro_secondary"])]))
    lines += ["", "### Holm family of native group contrasts", "",
              f"The four native contrasts on the three group macros form one Holm family of {holm['family_size']} "
              f"one-sided tests at alpha {holm['alpha']:g}. Each test asks whether the native combined route is "
              "above the comparator. The one-sided p is one plus the number of shared macro paired draws at or "
              "below zero, divided by one plus the number of valid shared draws. A rejected row supports a native "
              "combined advantage in that group only. A row without a rejection does not establish a native "
              "combined advantage in that group after Holm adjustment, and its paired interval shows the size and "
              "direction of the difference. The descriptive cardiometabolic and vascular group without the six "
              "excluded endpoints is not part of this family.", ""]
    lines += _header(["Native contrast", "Condition group", "Difference (paired 95% CI)", "One-sided p",
                      "Holm-adjusted p", f"Rejected at {holm['alpha']:g}"])
    for name in nk.AMENDMENT_NATIVE:
        for g in nvf_groups.GROUP_NAMES:
            test = holm["tests"][name][g]
            lines.append(_row([AMENDMENT_TEXT[name], nvf_groups.GROUP_LABELS[g],
                               _delta(amendment["contrasts"][name]["groups"][g]), f"{test['p_one_sided']:.4f}",
                               f"{test['p_holm']:.4f}", "yes" if test["rejected_at_alpha"] else "no"]))
    return lines


def render(aggregate: Mapping[str, Any], *, mode: str = "execute") -> str:
    if aggregate.get("status") != "completed":
        return render_failure(aggregate)
    results = aggregate["results"]
    replay = aggregate["replay"]
    absolute = results["absolute"]
    families = results["families"]
    lines = ["# BRAN native heads versus tuned and nonlinear foundation-model readouts", ""]
    if mode == "selftest":
        lines += ["This is a selftest on fabricated synthetic data. No number in this file describes any person or "
                  "any real model. The sealed references in this selftest were produced from the same synthetic data "
                  "by the tuned benchmark kernel and by an independent native-head computation.", ""]
    lines += [
        "This analysis asks whether BRAN's own condition heads, trained together with the encoder, remain ahead of "
        "the foundation-model comparators once those comparators receive a tuned readout. It scores three kinds of "
        "readout on the same people, outer folds, endpoints, inner folds and bootstrap draws as the sealed F1 "
        "benchmark and the tuned benchmark. Tuned logistic arms are refit with the tuned benchmark code and "
        "reproduce its sealed values exactly. BRAN native heads are the frozen R7 screening heads of each outer "
        "fold's own checkpoint, applied without any refit to the combined, clinical and retinal routes, and they "
        "first reproduce the sealed A3 native record exactly. The one-hidden-layer MLP probes are new. Amendment 1 "
        "adds the dimension-matched PCA-64 foundation-model readouts, which are the strongest tuned "
        "foundation-model arms and have higher point estimates than the tuned BRAN combined state in the "
        "sealed tuned record with paired intervals that include zero, a paired "
        "comparison of the native heads with every foundation-model readout, condition-group macros and a labelled "
        "secondary family of modality contrasts.",
        "",
        "The BRAN encoder and its native heads were trained on the 26 condition labels of every outer-training "
        "fold. RETFound-Green, VisionFM, DINOv3 and Labrador never saw these labels, and their probes are fitted on "
        "the same outer-training labels only. A native-head advantage therefore mixes representation quality with "
        "label exposure and with a jointly trained multitask head. These are reused development data scored with "
        "five outer participant folds, not an external or untouched test. RETFound-Green is not the original "
        "RETFound model. Labrador is a blood and clinical model, and its arm here also carries the raw clinical and "
        "raw retinal features. Endpoint intervals are exploratory and not adjusted for multiplicity.",
        "",
        "## Replay checks",
        "",
        "Nothing new was scored until both replays below matched exactly.",
        "",
    ]
    tuned = replay["tuned"]
    lines += _header(["Replayed tuned arm", "Macro AUROC, equal to the sealed tuned aggregate"])
    for arm in tuned["arms"]:
        lines.append(_row([SHORT[arm], f"{tuned['macro_auroc'][arm]:.4f}"]))
    native = replay["native_a3"]
    macro = native["macro_auroc"]
    lines += ["", "Every endpoint AUROC, interval, paired difference, five-comparator family bound, 20-endpoint macro "
              "and selected-C summary of these arms equalled the sealed tuned aggregate.", "",
              f"The A3 native screening summary was recomputed from the captured head probabilities with A3's own "
              f"kernel, population and bootstrap seed {native['bootstrap_seed']} and equalled the sealed A3 report in "
              f"every cell. Its macro AUROC is {macro['both']:.4f} for the combined route, {macro['clinical']:.4f} for "
              f"the clinical route and {macro['retinal']:.4f} for the retinal route.", "",
              _a3_comparison(replay["native_f1_support_versus_a3"]), "",
              "## Macro AUROC over all 26 endpoints", ""]
    lines += _absolute_table(absolute["macro"], results["readout"])
    for name, family in ((n, families[n]) for n in nk.FAMILIES):  # definition order, the aggregate keys are sorted
        size = family["family_size"]
        lines += ["", f"## {FAMILY_TITLES[name]}", ""]
        if name == "primary_native_minus_tuned_logistic":
            lines += ["This is the prespecified primary family. The bound is the one-sided Bonferroni lower bound "
                      f"over {size} comparators, the first percentile of the shared macro paired draws, exactly as "
                      "in F1. BRAN native heads are described as exceeding a comparator only where this bound is "
                      "above zero. Where it is not, a native advantage over that comparator is not established after "
                      "adjustment, and the paired interval shows the size and direction of the difference. No "
                      "automatic clinical superiority label is produced. The stronger PCA-64 foundation-model "
                      "readouts are not in this family and are compared in the panel A table of Amendment 1.", ""]
        elif name.startswith("secondary"):
            lines += [f"This is a prespecified secondary family of {size} comparators with a one-sided Bonferroni "
                      "lower bound within the family. It asks whether the foundation-model arms close the gap with a "
                      "nonlinear probe.", ""]
        else:
            lines += [f"This family of {size} contrasts compares the eye routes alone, each with typed age, under "
                      "per-arm tuned logistic readouts. It was missing from the tuned record. The bound is a "
                      "one-sided Bonferroni lower bound within the family.", ""]
        lines += _family_table(family, "macro")
    lines += ["", "## Descriptive contrasts", "",
              "These contrasts carry marginal paired 95% intervals only and no family adjustment. The MLP minus "
              "logistic rows show whether a nonlinear probe helps the same input.", ""]
    lines += _header(["Contrast", "26-endpoint difference (paired 95% CI)", "20-endpoint difference (paired 95% CI)"])
    for name, row in ((n, results["descriptive_contrasts"][n]) for n in nk.DESCRIPTIVE):
        lines.append(_row([DESCRIPTIVE_TEXT[name], _delta(row["macro"]), _delta(row["macro_secondary"])]))
    lines += _amendment(aggregate, mode)
    secondary = absolute["macro_secondary"]
    lines += ["", f"## Macro AUROC over {secondary['endpoint_count']} endpoints", "",
              "This secondary macro removes elevated A1C, obesity, high blood pressure, high cholesterol, type 2 "
              "diabetes and prediabetes, as in the tuned benchmark. All six belong to the cardiometabolic and "
              "vascular group. The exclusion list still needs confirmation against the endpoint registry classes.", ""]
    lines += _absolute_table(secondary, results["readout"])
    for name, family in ((n, families[n]) for n in nk.FAMILIES):  # definition order, the aggregate keys are sorted
        lines += ["", f"{FAMILY_TITLES[name]} on this macro follows.", ""]
        lines += _family_table(family, "macro_secondary")
    lines += ["", "## MLP probe selection", "",
              f"Each MLP arm has one selected setting per endpoint and outer fold, "
              f"{list(results['mlp_selection'].values())[0]['cells']} cells in all. Counts below 20 are suppressed. "
              "Selection at the strongest or weakest penalty suggests that the grid may be too narrow for that arm.", ""]
    spec = aggregate["mlp_spec"]
    widths = [str(w) for w in spec["widths"]]
    alphas = [f"{a:g}" for a in spec["alphas"]]
    lines += _header(["MLP arm"] + [f"Width {w} cells" for w in widths] + [f"Alpha {a} cells" for a in alphas]
                     + ["Median epochs (IQR)", "Cells at epoch cap", "Diverged inner lanes"])
    for arm, row in results["mlp_selection"].items():
        lines.append(_row([label(arm)] + [_count(row["selected_width_cells"][w]["count"]) for w in widths]
                          + [_count(row["selected_alpha_cells"][a]["count"]) for a in alphas]
                          + [f"{row['epochs_median']:.0f} ({row['epochs_q25']:.0f} to {row['epochs_q75']:.0f})",
                             _count(row["epoch_cap_cells"]["count"]), _count(row["inner_lanes_diverged"]["count"])]))
    lines += ["", "## Endpoint AUROC", "", "All arms for all 26 recorded conditions. Intervals are exploratory marginal "
              "95% intervals.", ""]
    f1_logistic = tuple(a for a in nk.LOGISTIC_ARMS if a not in nk.FM_PCA_ARMS)
    for chunk in (f1_logistic, nk.FM_PCA_ARMS + nk.NATIVE_ARMS, nk.MLP_ARMS):
        lines += _header(["Endpoint"] + [SHORT[a] for a in chunk])
        for endpoint, row in absolute["endpoints"].items():
            lines.append(_row([endpoint] + [_abs(row[a]) for a in chunk]))
        lines.append("")
    primary = families["primary_native_minus_tuned_logistic"]
    lines += ["## Endpoint paired differences for the primary family", "",
              "Values are BRAN native heads minus each comparator with paired 95% intervals. Negative and null "
              "comparisons remain visible.", ""]
    lines += _header(["Endpoint"] + [SHORT[a] for a in primary["comparators"]])
    for endpoint, row in primary["endpoints"].items():
        lines.append(_row([endpoint] + [_delta(row[a]) for a in primary["comparators"]]))
    params = spec
    lines += ["", "## Design and provenance", "",
              "- Tuned logistic arms use the tuned benchmark's own inner loss, selection, refit and fallback "
              "functions, called with the same rows, designs and C grid as its kernel.",
              "- BRAN native heads are captured inside the sealed F1 adapter. A wrapper over the adapter's own "
              "state route call applies each authenticated checkpoint's screening joint head with a sigmoid to the "
              "states that call produced, for the first load and for the independent reload. Both must agree "
              "exactly, the states must be the very arrays F1 uses for its BRAN arms, and nothing is fitted.",
              f"- MLP probes have one ReLU hidden layer. The grid crosses widths {', '.join(widths)} with penalties "
              f"alpha {', '.join(alphas)}, where the penalty is alpha over twice the training size times the squared "
              "weights, so alpha plays the role of 1 over C.",
              f"- MLP training uses Adam with learning rate {params['learning_rate']:g}, minibatches of "
              f"{params['batch_size']}, at most {params['max_epochs']} epochs and fixed seeds. Early stopping watches "
              f"the inner validation split only, with patience {params['patience']} and a minimum improvement of "
              f"{params['min_delta']:g} in log loss.",
              "- MLP settings are chosen per arm, endpoint and outer fold by the unweighted mean of the best "
              "validation log loss over the five authenticated inner folds, with ties going to the narrower and "
              "more penalised setting. The outer refit trains on all outer-training matched rows for the median of "
              "the five inner best epochs of the chosen setting and never sees an outer test label.",
              "- Every arm and contrast uses F1's shared within-fold participant bootstrap, 1000 draws with seed "
              "91501 and at least 900 valid shared draws, from one counts matrix.",
              f"- Protocol SHA-256 is `{aggregate['protocol_sha256']}`."]
    refs = aggregate.get("references") or {}
    if refs.get("tuned"):
        lines.append(f"- The sealed tuned aggregate SHA-256 is `{refs['tuned']['aggregate_sha256']}`.")
    if refs.get("a3"):
        lines.append(f"- The sealed A3 aggregate SHA-256 is `{refs['a3']['aggregate_sha256']}`.")
    if refs.get("f1"):
        lines.append(f"- The sealed F1 aggregate SHA-256 is `{refs['f1']['aggregate_sha256']}`. The rebuilt source "
                     "binding equals the F1 binding exactly.")
    lines += [f"- Runtime was {aggregate['runtime_minutes']:.1f} minutes on two numerical threads.", ""]
    text = "\n".join(lines) + "\n"
    tb_report.check_prose(text)
    return text


def render_failure(aggregate: Mapping[str, Any]) -> str:
    site = aggregate.get("code_site", {})
    text = "\n".join([
        "# BRAN native heads versus tuned and nonlinear foundation-model readouts", "",
        "PLACEHOLDER. This attempt ended in a technical failure or a failed replay and produced no performance "
        "estimate. A technical failure is not evidence about any model.", "",
        f"- Phase was {aggregate.get('phase', 'unknown')}.",
        f"- Failure code was {aggregate.get('reason_code', 'unclassified')}.",
        f"- Code site was {site.get('file', 'unclassified')} line {site.get('line', 'unknown')}.",
        "- No patient-level output was written.", ""]) + "\n"
    tb_report.check_prose(text)
    return text
