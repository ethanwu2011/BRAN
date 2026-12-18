"""The fixed scoring protocol, version 3, for one locked R7 scoring of the AI-READI official test.

build_protocol() is the single source of SCORING_PROTOCOL_V3.json. The file is
written once with --write-protocol, before any official test access, and its
SHA-256 is recorded in SCORING_PROTOCOL_V3.receipt.json. Every scoring or
rehearsal run recomputes build_protocol() and refuses to start unless the bytes
on disk, the receipt file and the code agree.

Versions 1 and 2 are kept unchanged as superseded records. Their generators
are kept verbatim as ots_protocol_v1.py and ots_protocol_v2.py, so their bytes
can still be regenerated and checked against their receipt files. Version 2
was written before any official test access, for the reasons listed in
V2_SUPERSESSION_OF_V1. Version 3 was also written before any official test
access, after development rehearsal attempt 1 stopped at its endpoint order
check, and it changes the endpoint order only (SUPERSESSION).

Power figures are approximations derived from the sealed development
intervals. They are stated before scoring so that a null result is read as
the expected consequence of a small sample and not as evidence of no effect.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL_FILE = HERE / "SCORING_PROTOCOL_V3.json"
RECEIPT_FILE = HERE / "SCORING_PROTOCOL_V3.receipt.json"
SCHEMA = "bran-official-test-scoring-protocol-v3"
VERSION = 3


class ProtocolContractError(ValueError):
    """Raised when a protocol check fails. The message is a fixed code."""


# The order of source_binding.endpoint_names in the sealed F1 protocol, SEALED["f1"]["protocol_sha256"].
# It is the column order of the R7 screening head, of the sealed held-out native and comparator
# predictions and of every array the backend builds, so the prediction bundle and the decoded labels
# arrive in this order. Version 2 listed the same 26 names alphabetically.
ENDPOINTS = ("mhoccur_mi", "mhoccur_cvdot", "mhoccur_strk", "mhoccur_clsh", "mhoccur_hbp", "mhoccur_ua",
             "mhoccur_ear", "mh_a1c", "mhterm_dm2", "mhterm_predm", "mhoccur_circ", "mhoccur_lbp",
             "mhoccur_cogn", "mhoccur_cns", "mhoccur_ra", "mhoccur_oa", "mhoccur_ca", "mhoccur_plm",
             "mhoccur_gi", "mhoccur_rnl", "mhoccur_obs", "mhoccur_glc", "mhoccur_amd", "mhoccur_crt",
             "mhoccur_ded", "mhoccur_fall")
ENDPOINT_ORDER_SOURCE = {"file": "BRAN_R7_INFORMATION_MATCHED_F1_ATTEMPT2/protocol.json",
                         "field": "source_binding.endpoint_names"}
# Membership sets. The kernel matches them by endpoint name, never by position.
SECONDARY_EXCLUDED = ("mh_a1c", "mhoccur_clsh", "mhoccur_hbp", "mhoccur_obs", "mhterm_dm2", "mhterm_predm")
OCULAR = ("mhoccur_amd", "mhoccur_crt", "mhoccur_ded", "mhoccur_glc")
if not (len(ENDPOINTS) == len(set(ENDPOINTS)) == 26 and set(SECONDARY_EXCLUDED) <= set(ENDPOINTS)
        and set(OCULAR) <= set(ENDPOINTS) and not set(SECONDARY_EXCLUDED) & set(OCULAR)):
    raise ProtocolContractError("endpoint_registry_invalid")


def endpoint_order_problem(names) -> str | None:
    """None when names equal ENDPOINTS in order, otherwise a fixed code.

    A different set and a different order of the same set get different codes,
    so a failure says which of the two happened. Every consumer of endpoint
    columns calls this before it indexes a column.
    """
    names = tuple(names)
    if len(names) != len(set(names)) or set(names) != set(ENDPOINTS):
        return "endpoint_set_differs_from_protocol"
    if names != ENDPOINTS:
        return "endpoint_order_differs_from_protocol"
    return None

NATIVE = "bran_native_heads"
NATIVE_RETINAL = "bran_native_retinal_head"
NATIVE_CLINICAL = "bran_native_clinical_head"
PRIMARY_COMPARATORS = ("raw_clinical_age", "retfound_green_clinical_age", "visionfm_last4_clinical_age",
                       "dinov3_generic_clinical_age", "labrador_clinical_retinal_age")
EYE_REFERENCE = "bran_retinal_state"
EYE_COMPARATORS = ("retfound_green_age", "visionfm_last4_age", "dinov3_generic_age")
FM_VARIANTS = ("retfound_green", "visionfm_last4", "dinov3_generic")
# Dimension-matched PCA readouts, tb_kernel.PRODUCTION.pca_dims. Scores are fitted at
# the larger dimension on development training rows and the first 64 axes are kept,
# exactly as nvf_kernel.pca_subset and tb_kernel.arm_matrix do.
PCA_TOP = 192
PCA_DIM = 64
PCA_ARMS = tuple(f"{base}_pca{PCA_DIM}_clinical_age" for base in FM_VARIANTS)
TUNED_PROBE = "bran_combined_state"
DESCRIPTIVE_COMPARATORS = (TUNED_PROBE,) + PCA_ARMS
LOGISTIC_ARMS = ((TUNED_PROBE, "bran_retinal_state") + EYE_COMPARATORS
                 + ("retfound_green_clinical_age", "visionfm_last4_clinical_age", "dinov3_generic_clinical_age",
                    "labrador_clinical_retinal_age", "raw_clinical_age") + PCA_ARMS)

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261005
MIN_VALID_FRACTION = 0.9
MIN_PER_CLASS = 20
MIN_ADMITTED_ENDPOINTS = 5
FAMILY_ALPHA = 0.05
NULL_PERMUTATIONS = 10000
NULL_SEED = 61102
HB_CUTOFF = 12.0
NB_THRESHOLD = 0.10
COUNT_FLOOR = 20
CHECK_FOLD = 0
REHEARSAL_TARGET_FOLD = 1
OUTER_FOLDS = 5

V1 = {"file": "SCORING_PROTOCOL_V1.json",
      "sha256": "22dc073a7c0d2e7e85a98f2ec37ce5fbf95955e51a41f071a9bbc2fc0830ecaa",
      "receipt_file": "SCORING_PROTOCOL_V1.receipt.json",
      "generator": "ots_protocol_v1.py",
      "generator_sha256": "e3375fce8fd3a953568961f03c5a3900adc50dfa43c6c7772fc25151d140625a"}
V2 = {"file": "SCORING_PROTOCOL_V2.json",
      "sha256": "5fb5758342d652db5eaf2b27c6b4e0ff2ede8b8509fa6a404f94dde23709fcc6",
      "receipt_file": "SCORING_PROTOCOL_V2.receipt.json",
      "generator": "ots_protocol_v2.py",
      "generator_sha256": "7c2cbb9dab812d1bd8f669c4f8ffe327527df3b6bd0fdb23c19aae8f24928104"}
# Why version 3 replaces version 2. The change is the endpoint order only.
SUPERSESSION = (
    "the endpoint order is the order of source_binding.endpoint_names in the sealed F1 protocol, which is the "
    "column order of the R7 screening head, of the sealed held-out predictions and of the decoded labels. "
    "Version 2 listed the same 26 endpoints alphabetically",
    "the development rehearsal attempt 1 under version 2 stopped at its endpoint order gate in the development "
    "phase with reason endpoint_order_differs_from_protocol. No input or label had been decoded and the official "
    "test had not been accessed",
    "nothing else changes. The endpoint set, the six measurement-defined exclusions, the four ocular endpoints, "
    "the comparators, the estimands, the tolerances, the inference rules, the gates and the single-scoring rule "
    "are those of version 2. Endpoint groups are matched by name and do not depend on the order",
)
REHEARSAL_TRIGGER = {"run": "score/runs/rehearsal_attempt1", "mode": "rehearsal", "phase": "development",
                     "reason_code": "endpoint_order_differs_from_protocol", "inputs_decoded": False,
                     "labels_decoded": False, "official_test_accessed": False}
# Why version 2 replaced version 1, carried unchanged into version 3.
V2_SUPERSESSION_OF_V1 = (
    "the dimension-matched PCA-64 foundation model readouts with clinical values and age, which BRAN did not "
    "beat in development, are added as prespecified descriptive comparators so the adverse comparison is kept",
    "the tuned logistic probe on the BRAN combined state is scored and reported as the descriptive label "
    "exposure contrast",
    "the bound on the chance that all five primary bounds clear zero is the smallest marginal power, about 0.05 "
    "to 0.09, and not 0.07 to 0.14",
    "the label reason states what was verified and no longer says that no BRAN run used these people",
    "the low haemoglobin net benefit estimand is the fold 0 deployed model, which matches the single model "
    "out-of-fold predictions the recalibration was fitted on",
    "the rehearsal runs every code path of the execute run, including all five fold models, the five-fold "
    "ensemble, the separate check cohort, label decoding for a target cohort and the foundation model "
    "development check",
    "a technical failure after an execute attempt may have decoded labels counts as having used the single "
    "scoring unless the author approves a retry with identical code",
)

# Sealed development references. A run stops unless every replay is exact.
SEALED = {
    "f1": {"protocol_sha256": "0c214737fdbd7cfa6f1b53576e0c867d4f860791f74eff999d33be68a54a066f",
           "aggregate_sha256": "1cd2b4859de5978b1cb9bab985dc10155a3f8f3aedd78b83251d4237899080bd",
           "authenticated_by": "tuned_benchmark f1_reference"},
    "tuned": {"protocol_sha256": "134b8da3819ab247199d92b9b3340779744dbb09d175f9d8d0e18f4138a80c95",
              "aggregate_sha256": "e67e3a01fdee9cfe00eea6c03c038b97691db5b77e13b8aad5427fde75424a1f"},
    "a3": {"protocol_sha256": "7b5f92c5ec6c9a8a703908ae17e8016bd732651c88c5be9c5ea544926f93c698",
           "aggregate_sha256": "2c5ec02bb03e0fce16df761f48db6a7bcf1572c7a201e8640278585e769cee0d"},
    "native_vs_fm": {"aggregate_sha256": "84b4a0b40228d2aa794c33af695ffa8a8b469e8d305b0b9e59a8e816c5a0f12f"},
    "eye_blood_completion": {"aggregate_sha256": "6bc95598f52d7832d9b48bc006d973ab1f22b3266da055b4e86613ec37f85c8a",
                             "hb_mae_with_eye": 0.924585584399356, "hb_mae_without_eye": 0.9640392656547075},
    "d2r_attempt3": {"aggregate_sha256": "aad5fd29c523460868ab39bff7aa7ffbce33d6e1391be9e0d8ddcdfa205bc8b4",
                     "frozen_direction_sha256": "267732c405aa60cf8bf0c383590980d860672353da83c3ea881212a1dabcb88b",
                     "raw_comparator_direction_sha256": "2c604b7b52a2056080b25057fc394200296c3b1a41b9b405fb2358ee225b64ef",
                     "insample_first_canonical_correlation": 0.4737},
    "fig4": {"aggregate_sha256": "aca5112a1aaca04276abfb58baf0c107c810e36bde2cfd3caba4e11d546dcbe4"},
}
TOLERANCES = {
    "design_replica": "exact",
    "pca_projection_replica": "exact",
    "development_inputs_rebuilt_by_test_path": "exact",
    "development_labels_rebuilt_by_test_path": "exact",
    "native_probabilities_check_cohort_max_abs": 1e-6,
    "blood_count_contexts_check_cohort_max_abs_g_dl": 1e-4,
    "red_cell_axis_states_check_cohort_max_abs": 1e-5,
    "red_cell_axis_scores_check_cohort_max_abs": 1e-3,
    "comparator_probabilities_heldout_rows_max_abs": 1e-9,
    "comparator_probabilities_rehearsal_raw_clinical_arm_max_abs": 1e-9,
    "comparator_probabilities_rehearsal_recomputed_inputs_max_abs": 1e-3,
    "rehearsal_target_comparator_rows": "people with a retinal feature, the only people who can enter the "
                                        "scoring population",
    "fm_reextraction_max_abs_difference_relative_to_max_abs_value": 1e-3,
    "fm_reextraction_min_cosine": 0.9999,
    "hb_mae_replay": 1e-9,
    "reason_for_nonzero_tolerances": "batch composition changes float32 matrix products in the encoder and float64 "
                                     "dot products in the readouts in the last bits. Inputs, labels, designs and "
                                     "PCA projections are compared exactly",
}

# Development values that the power statement starts from, with their sources.
DEV_PRIMARY = {  # native heads minus comparator, RESULTS_LOG entry 13
    "raw_clinical_age": (0.0113, 0.0042, 0.0183),
    "retfound_green_clinical_age": (0.0108, 0.0039, 0.0176),
    "visionfm_last4_clinical_age": (0.0346, 0.0265, 0.0425),
    "dinov3_generic_clinical_age": (0.0113, 0.0044, 0.0179),
    "labrador_clinical_retinal_age": (0.0083, 0.0014, 0.0146),
}
DEV_DESCRIPTIVE = {  # native heads minus comparator, native_vs_fm attempt 3 aggregate, amendment 1
    "bran_combined_state": (0.0072, 0.0034, 0.0111),
    "retfound_green_pca64_clinical_age": (0.0064, -0.0002, 0.0131),
    "visionfm_last4_pca64_clinical_age": (0.0054, -0.0011, 0.0118),
    "dinov3_generic_pca64_clinical_age": (0.0061, -0.0001, 0.0127),
}
DEV_EYE = {  # BRAN retinal state minus FM with age, RESULTS_LOG entry 13
    "retfound_green_age": (-0.0179, -0.0264, -0.0108),
    "visionfm_last4_age": (-0.0212, -0.0300, -0.0129),
    "dinov3_generic_age": (-0.0164, -0.0240, -0.0087),
}
DEV_HB = (-0.039, -0.058, -0.019)      # eye minus no eye, hemoglobin MAE, RESULTS_LOG entry 1
DEV_NB = (0.007, 0.001, 0.014)         # net benefit at 0.10, RESULTS_LOG entry 11
DEV_COUPLING = 0.318                   # cross-fitted coupling, RESULTS_LOG entry 8
N_DEV_SCORED = 1928                    # development people with all three routes, upper bound
N_TEST_SCORED_ASSUMED = 300            # about 352 official test people, assumed 85 percent with all routes
ADMITTED_ENDPOINTS_ASSUMED = 12        # of 26 with at least 20 cases and 20 controls, assumed
N_TEST_HB_ASSUMED = 270                # blood count cohort with retina, assumed

ACKNOWLEDGEMENTS = (
    "predecessor_decoded_official_test_inputs_including_ten_condition_fields_and_nine_blood_counts",
    "result_is_a_previously_accessed_paired_check_not_an_untouched_test",
    "single_scoring_no_reuse_no_retuning",
    "report_in_any_direction_including_adverse",
    "low_power_stated_in_protocol_accepted",
    "retinal_tower_exclusion_rests_on_source_tags_and_tower_embedded_official_test_photographs_at_inference",
)
# Named verifier exceptions that a passed verifier may carry, each with the
# acknowledgement that covers it. Any other exception refuses execute.
VERIFIER_EXCEPTIONS = {
    "retinal_tower_exclusion_by_source_tag_only":
        "retinal_tower_exclusion_rests_on_source_tags_and_tower_embedded_official_test_photographs_at_inference",
}


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _z(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if _phi(mid) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def power_statement() -> dict:
    """Approximate power for each prespecified contrast on the official test.

    Standard errors come from the sealed development 95 percent intervals,
    scaled by the square root of the ratio of development to test people. An
    optimistic figure keeps all 26 endpoints and a pessimistic one inflates
    by the square root of 26 over the assumed number of scored endpoints.
    The chance that all five primary bounds clear zero cannot exceed the
    smallest marginal power, so that minimum is stated as its upper bound.
    """
    k = math.sqrt(N_DEV_SCORED / N_TEST_SCORED_ASSUMED)
    f = math.sqrt(26 / ADMITTED_ENDPOINTS_ASSUMED)
    z_primary = _z(1 - FAMILY_ALPHA / len(PRIMARY_COMPARATORS))
    z_eye = _z(1 - FAMILY_ALPHA / (2 * len(EYE_COMPARATORS)))
    z_two = _z(1 - FAMILY_ALPHA / 2)
    z80 = _z(0.8)
    rows = {}
    for arm, (d, lo, hi) in DEV_PRIMARY.items():
        se = (hi - lo) / (2 * 1.959964)
        se_opt, se_pes = se * k, se * k * f
        rows[arm] = {"development_difference": d, "development_se": round(se, 5),
                     "test_se_optimistic": round(se_opt, 4), "test_se_pessimistic": round(se_pes, 4),
                     "power_optimistic": round(_phi(d / se_opt - z_primary), 2),
                     "power_pessimistic": round(_phi(d / se_pes - z_primary), 2),
                     "minimum_detectable_difference_80_percent": [round((z_primary + z80) * se_opt, 3),
                                                                 round((z_primary + z80) * se_pes, 3)]}
    weakest = min(rows, key=lambda arm: (rows[arm]["power_optimistic"], rows[arm]["power_pessimistic"]))
    joint = {"upper_bound_pessimistic": min(r["power_pessimistic"] for r in rows.values()),
             "upper_bound_optimistic": min(r["power_optimistic"] for r in rows.values()),
             "limiting_comparator": weakest,
             "rule": "the joint probability that all five bounds are above zero cannot exceed the smallest "
                     "marginal power"}
    joint["statement"] = (f"at most about {joint['upper_bound_pessimistic']:.2f} to "
                          f"{joint['upper_bound_optimistic']:.2f}, the smallest marginal power")
    descriptive = {}
    for arm, (d, lo, hi) in DEV_DESCRIPTIVE.items():
        se = (hi - lo) / (2 * 1.959964)
        se_opt, se_pes = se * k, se * k * f
        descriptive[arm] = {"development_difference": d, "development_ci95": [lo, hi],
                            "power_two_sided_0_05_optimistic": round(_phi(abs(d) / se_opt - z_two), 2),
                            "power_two_sided_0_05_pessimistic": round(_phi(abs(d) / se_pes - z_two), 2)}
    eye = {}
    for arm, (d, lo, hi) in DEV_EYE.items():
        se = (hi - lo) / (2 * 1.959964)
        se_opt, se_pes = se * k, se * k * f
        eye[arm] = {"development_difference": d, "power_to_show_the_adverse_gap_optimistic":
                    round(_phi(abs(d) / se_opt - z_eye), 2),
                    "power_to_show_the_adverse_gap_pessimistic": round(_phi(abs(d) / se_pes - z_eye), 2)}
    se_hb = (DEV_HB[2] - DEV_HB[1]) / (2 * 1.959964) * math.sqrt(1880 / N_TEST_HB_ASSUMED)
    se_nb = (DEV_NB[2] - DEV_NB[1]) / (2 * 1.959964) * math.sqrt(1880 / N_TEST_HB_ASSUMED)
    null_sd = 1 / math.sqrt(N_TEST_HB_ASSUMED - 3)
    return {
        "status": "approximate_stated_before_scoring",
        "assumptions": {"development_people_scored": N_DEV_SCORED, "test_people_scored": N_TEST_SCORED_ASSUMED,
                        "admitted_endpoints": ADMITTED_ENDPOINTS_ASSUMED,
                        "test_blood_count_cohort_with_retina": N_TEST_HB_ASSUMED,
                        "scale_factor_sqrt_n_ratio": round(k, 3), "endpoint_inflation_pessimistic": round(f, 3)},
        "primary_per_comparator": rows,
        "probability_all_five_bounds_above_zero": joint,
        "descriptive_per_comparator": descriptive,
        "eye_alone": eye,
        "hb_mae_contrast": {"development_difference": DEV_HB[0], "test_se": round(se_hb, 4),
                            "power_two_sided_0_05": round(_phi(abs(DEV_HB[0]) / se_hb - 1.959964), 2)},
        "net_benefit_contrast": {"development_difference": DEV_NB[0], "test_se": round(se_nb, 4),
                                 "power_one_sided_0_05": round(_phi(DEV_NB[0] / se_nb - 1.644854), 2),
                                 "release_risk": "likely withheld because true or false positive cells may fall below 20"},
        "red_cell_axis_coupling": {"development_crossfit_coupling": DEV_COUPLING,
                                   "null_sd_approximate": round(null_sd, 3),
                                   "power_one_sided_0_05": round(_phi(DEV_COUPLING / null_sd - 1.644854), 3)},
        "reading_rule": "with this power a bound at or below zero is the expected outcome for four of the five "
                        "primary comparators even if the development effect is real, and it must not be read as "
                        "equivalence or as evidence of no effect",
    }


def build_protocol() -> dict:
    return {
        "schema": SCHEMA,
        "version": VERSION,
        "fixed_on": "2026-10-05",
        "status": "fixed_before_any_official_test_access_by_this_lane",
        "supersedes": {**V2, "official_test_accessed_before_supersession": False,
                       "status": "superseded_before_any_official_test_access", "change": "endpoint order only",
                       "trigger": dict(REHEARSAL_TRIGGER), "reasons": list(SUPERSESSION)},
        "version_2_supersedes": {**V1, "official_test_accessed_before_supersession": False,
                                 "status": "superseded_before_any_official_test_access",
                                 "reasons": list(V2_SUPERSESSION_OF_V1)},
        "label": "previously accessed paired check",
        "label_reason": "the predecessor confirmatory run of 26 August 2026 decoded official test inputs, including "
                        "ten condition source fields and the nine blood counts, as encoder inputs and scored five "
                        "functional targets. For BRAN the verifier established three facts. The R7 development "
                        "identities equal the train and validation rows of participants.tsv. No static path and no "
                        "receipt flag in the BRAN code closure reaches the official test split. The adapted retinal "
                        "tower embedded official test photographs at inference only, and the R7 retinal inputs for "
                        "these people come from those embeddings. The result is not an untouched test and does not "
                        "replace the untouched paired cohort sought during review",
        "question": "does the frozen BRAN R7 model, with every comparator fitted on development people only, keep "
                    "the Figure 3c ordering on the AI-READI official test people when both modalities are given",
        "prerequisites": {
            "verifier_overall": "verified_with_disclosed_predecessor_input_decode",
            "verifier_named_exceptions_allowed": dict(VERIFIER_EXCEPTIONS),
            "rehearsal_status": "rehearsal_passed",
            "author_approval_file": "score/AUTHOR_APPROVAL.json written by the author, never by an agent",
            "author_approval_schema": "bran-official-test-author-approval-v2",
            "author_approval_binding": "the approval names the execute attempt number it authorises and lists every "
                                       "earlier execute attempt folder with the SHA-256 of its protocol.json",
            "required_acknowledgements": list(ACKNOWLEDGEMENTS),
            "completed_execute_attempts_allowed": 0,
            "execute_code": "byte-identical to the code recorded by the passed rehearsal",
            "runtime_modules": "every project module loaded by the passed rehearsal hashes to the value it recorded, "
                               "checked before the run, after development and again before labels are decoded",
        },
        "population": {
            "split": "recommended_split equal to test in participants.tsv, bytes pinned by the source policy",
            "expected_size": "about 352 people",
            "inputs": "48 continuous fields at the index visit through the sealed _assemble_continuous, retinal "
                      "embeddings through the sealed _assemble_eye, the prospective policy mask with 43 eligible "
                      "continuous inputs, typed age reported for every person. Condition fields and study group are "
                      "not loaded at the input stage because they are not R7 inputs",
            "labels": "26 index-visit condition labels through the sealed _load_dataset_observations rule, decoded "
                      "only after every prediction is computed and hashed",
            "scoring_population": "for each endpoint, people with an observed label, all three BRAN routes available, "
                                  "a retinal feature and at least one eligible clinical value",
        },
        "models": {
            "bran": "the five frozen R7 development fold checkpoints, no encoder update and no head refit",
            "ensemble": "mean of the five fold-model probabilities for every arm, BRAN and comparators alike",
            "sensitivity": "fold 0, the deployed model, with fold 0 comparators only",
            "comparators": "tuned logistic readouts with the sealed tb_kernel recipe. C is chosen by nested "
                           "cross-validation on the authenticated inner folds and the selection is replayed and "
                           "required to equal the sealed tuned aggregate. Each fold model is refit on the "
                           "outer-training rows of that fold at the replayed C and frozen before any official test "
                           "input is decoded",
            "comparator_inputs": "the F1 designs rebuilt for test people with each fold's own development transform. "
                                 "Retinal foundation model features come from the sealed extraction functions with the "
                                 "authenticated named FM artifacts. Labrador comes from the sealed Labrador function",
            "pca_projections": f"for each fold and each retinal foundation model, standardisation and a {PCA_TOP} "
                               "component PCA are fitted on the development outer-training rows of the matched "
                               "support population, exactly as nvf_kernel.pca_subset fits them, required to "
                               "reproduce the sealed scores exactly, frozen, and then applied to test people. The "
                               f"first {PCA_DIM} axes enter the design",
            "label_exposure": "the BRAN encoder and native heads saw the 26 labels in development training and the "
                              "foundation models did not. The tuned probe on the BRAN combined state is the "
                              "descriptive contrast for this exposure",
        },
        "endpoints": {"all": list(ENDPOINTS),
                      "order": "the order of the sealed F1 source binding, which every prediction column and every "
                               "decoded label column follows. The excluded and ocular groups are matched by name",
                      "order_source": {**ENDPOINT_ORDER_SOURCE, "sha256": SEALED["f1"]["protocol_sha256"]},
                      "excluded_from_20_endpoint_macro": list(SECONDARY_EXCLUDED),
                      "ocular": list(OCULAR),
                      "admission": f"at least {MIN_PER_CLASS} positives and {MIN_PER_CLASS} negatives in the scoring "
                                   "population, decided after labels are decoded and before any AUROC is computed",
                      "minimum_admitted_for_primary": MIN_ADMITTED_ENDPOINTS},
        "primary": {
            "estimand": "macro AUROC over admitted endpoints, BRAN native heads on the combined route minus each "
                        "of five comparators given both modalities",
            "reference": NATIVE, "comparators": list(PRIMARY_COMPARATORS),
            "family": "one-sided Bonferroni over 5 at alpha 0.05, bound at the 1st percentile of the paired "
                      "bootstrap differences",
            "decision": "BRAN is said to exceed a comparator only when its bound is above zero. Figure 3c is said to "
                        "replicate only when all five bounds are above zero. An interval that includes zero is "
                        "reported as not shown and never as equivalence",
        },
        "secondary": {
            "S1_eye_alone": {"reference": EYE_REFERENCE, "comparators": list(EYE_COMPARATORS),
                             "estimand": "macro AUROC, tuned logistic on the BRAN retinal state minus each retinal "
                                         "foundation model with age",
                             "family": "Bonferroni over 3, two-sided, so the adverse development gap can be shown",
                             "descriptive": "the native retinal-route head"},
            "S2_hb_from_eye": {"estimand": "haemoglobin mean absolute error in g/dL, blood count values and flags "
                                           "hidden with the retina visible minus the same with the retina hidden",
                               "population": "official test people with all nine blood counts observed, at least one "
                                             "non-blood-count eligible value and a retinal feature",
                               "criterion": "upper 95 percent bound below zero",
                               "sensitivity": "fold 0 deployed model"},
            "S3_low_hb_net_benefit": {"case": f"measured haemoglobin below {HB_CUTOFF} g/dL",
                                      "risk_model": "logistic recalibration of standardised predicted haemoglobin, "
                                                    "fitted on development out-of-fold predictions for each context "
                                                    "and frozen. Each out-of-fold prediction came from one fold model",
                                      "estimand": f"net benefit at risk threshold {NB_THRESHOLD}, eye minus no eye, "
                                                  "with the fold 0 deployed model, whose single model predictions "
                                                  "match the source of the recalibration",
                                      "descriptive": "the same contrast with the five-fold mean prediction. Averaging "
                                                     "narrows the spread of the predictions, so its recalibrated "
                                                     "risks and the share flagged are shifted and it carries no "
                                                     "criterion",
                                      "criterion": "lower 95 percent bound above zero",
                                      "release": "withheld unless cases, controls and the true and false positive "
                                                 "cells of both arms are each at least 20"},
            "S4_red_cell_axis": {"direction": "the D2R Stage A canonical pair, blood and eye halves with their "
                                              "nuisance coefficients, replayed to the sealed digest",
                                 "states": "fold 0 R7 clinical-only state from the 19 contract fields with typed age "
                                           "and retina-only state",
                                 "statistic": "Pearson correlation of the frozen blood and eye scores in official "
                                              "test people with both routes",
                                 "null": f"within site and five-year age band image swap, {NULL_PERMUTATIONS} "
                                         f"permutations, seed {NULL_SEED}",
                                 "criterion": "above the null 95th percentile with permutation p at most 0.05",
                                 "descriptive": "the frozen raw 19-field comparator axis",
                                 "support": "at least 100 people and two sites with at least 20 each"},
        },
        "descriptive": {
            "retinal_increment_in_native_heads": "native heads on the combined route minus the native clinical-route "
                                                 "head, on the admitted, ocular and non-ocular macros, marginal 95 "
                                                 "percent intervals only, as master outline step 15 suggests",
            "pca64_foundation_model_readouts": {
                "comparators": list(PCA_ARMS),
                "estimand": "native heads minus each dimension-matched PCA-64 foundation model readout with clinical "
                            "values and age, on the admitted, 20-endpoint, ocular and non-ocular macros",
                "inference": "marginal two-sided 95 percent intervals, no family adjustment and no decision rule",
                "reason": "BRAN did not beat these readouts in development, where the differences were +0.0054 to "
                          "+0.0064 with intervals that included zero. They are reported in any direction",
            },
            "tuned_probe_on_bran_combined_state": {
                "comparator": TUNED_PROBE,
                "estimand": "native heads minus a tuned logistic probe on the same BRAN combined state",
                "inference": "marginal two-sided 95 percent intervals, no decision rule",
                "reason": "the native heads were trained jointly with the encoder on the 26 labels. In development "
                          "they beat this probe by +0.0072, so part of the native advantage over foundation models "
                          "comes from label exposure",
            },
        },
        "sensitivity": ["fold 0 deployed model with fold 0 comparators for the primary family and every "
                        "descriptive contrast",
                        "20-endpoint macro among admitted endpoints after removing the six measurement-defined "
                        "cardiometabolic endpoints", "ocular and non-ocular macros, descriptive"],
        "inference": {"bootstrap": "person-level nonparametric, paired across arms",
                      "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED,
                      "valid_draw": "every admitted endpoint keeps both classes",
                      "minimum_valid_fraction": MIN_VALID_FRACTION, "interval": "percentile 95 percent"},
        "power": power_statement(),
        "rehearsal": {
            "data": "development people only. The official test split is never selected",
            "target": f"development fold {REHEARSAL_TARGET_FOLD} people pass through the test-path loaders and "
                      "through all five fold models, the five-fold ensemble and the scoring kernel exactly as the "
                      "official test people do. Four of the five fold models trained on these people, so the "
                      "ensemble numbers carry no meaning and the ensemble path is gated on completion only",
            "target_gates": f"the fold {REHEARSAL_TARGET_FOLD} model outputs, the fold {REHEARSAL_TARGET_FOLD} "
                            "comparator refits, the re-extracted foundation model features, the test-path inputs "
                            "and the test-path labels of the target people reproduce the sealed held-out values "
                            "within the stated tolerances",
            "check_cohort": f"development fold {CHECK_FOLD} people, disjoint from the target, pass through the "
                            "separate check branch exactly as in the execute run",
            "label_decoding": "labels are decoded for the target people and the check people in one call, in the "
                              "same order and with the same slicing as the execute run",
        },
        "gates_before_any_official_test_input": [
            "verifier aggregate, rehearsal aggregate and author approval authenticated by SHA-256",
            "author approval bound to this execute attempt and listing every earlier execute attempt",
            "sealed F1, tuned, A3, eye blood completion and D2R references authenticated",
            "A3 native screening summary replayed exactly",
            "tuned logistic selection replayed exactly against the sealed tuned aggregate, including the three "
            "PCA-64 arms",
            "development haemoglobin MAE cells replayed against the sealed eye blood completion aggregate",
            "D2R frozen direction and raw comparator direction replayed to their sealed digests",
            "comparator design replica equal to the F1 design factory on development rows, and PCA projections "
            "equal to the sealed PCA scores",
            "foundation model re-extraction for development check people within tolerance",
            "every loaded project module hashes to the value recorded by the passed rehearsal",
        ],
        "gates_after_inputs_before_labels": [
            "participants.tsv train and validation rows equal the R7 development identities",
            "test-path inputs rebuilt for development check people equal the sealed development arrays exactly",
            "every fold model reproduces its sealed held-out native probabilities and blood count contexts on its "
            "own held-out development people within the stated tolerances",
            "fold 0 native probabilities, blood count contexts and red-cell axis blocks for development check people "
            "reproduce the sealed held-out values within the stated tolerances",
            "comparator refits reproduce the sealed held-out predictions within tolerance for every fold",
            "route availability identical across the five fold models",
            "prediction bundle complete with finite probabilities inside the support and finite blood count and "
            "red-cell axis arrays",
            "prediction lock digest computed over every official test prediction",
            "every loaded project module hashes to the value recorded by the passed rehearsal",
        ],
        "development_check_cohort": f"the development fold {CHECK_FOLD} people, carried through every test-path "
                                    "step in both rehearsal and execute runs",
        "gates_after_labels": ["test-path labels for development check people equal the sealed development labels"],
        "tolerances": TOLERANCES,
        "sealed_references": SEALED,
        "single_scoring": "one completed execute attempt only. Every execute attempt folder counts. An attempt whose "
                          "aggregate is missing or unreadable, or records that labels were decoded, counts as having "
                          "used the single scoring. A new attempt after it needs a new author approval that names it "
                          "and acknowledges the exposure, and it must run with the same code, the same scoring "
                          "protocol and the same rehearsal. An attempt that failed before any label was decoded may "
                          "be followed by a new approved attempt with this identical protocol. No outcome-driven "
                          "change is allowed",
        "disclosure": {"count_floor": COUNT_FLOOR, "outputs": ["protocol.json", "aggregate.json", "report.md"],
                       "never_written": ["rows", "identifiers", "labels", "predictions", "embeddings", "states",
                                         "bootstrap draws"],
                       "endpoint_detail": "per-endpoint AUROC for admitted endpoints only",
                       "failure_reason_codes": "fixed codes from the lane's own contract errors only. Any other "
                                               "exception is recorded by its type name"},
        "threads": "two worker threads with one BLAS thread each, torch two threads, and for the Labrador "
                   "TensorFlow subprocess two intra-op threads and one inter-op thread",
    }


def protocol_bytes() -> bytes:
    return (json.dumps(build_protocol(), sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def check_superseded_v1(here: Path = HERE) -> dict:
    """Version 1 must be unchanged, match its receipt file and be regenerated by its kept generator."""
    data = (here / V1["file"]).read_bytes()
    receipt = json.loads((here / V1["receipt_file"]).read_text())
    if sha256_bytes(data) != V1["sha256"] or receipt.get("sha256") != V1["sha256"]:
        raise ProtocolContractError("superseded_v1_protocol_changed")
    if (sha256_path(here / V1["generator"]) != V1["generator_sha256"]
            or receipt.get("generator_sha256") != V1["generator_sha256"]):
        raise ProtocolContractError("superseded_v1_generator_changed")
    return {"sha256": V1["sha256"], "receipt_sha256": sha256_path(here / V1["receipt_file"]),
            "generator_sha256": V1["generator_sha256"]}


def check_superseded_v2(here: Path = HERE) -> dict:
    """Version 2 must be unchanged, match its receipt file and be regenerated by its kept generator."""
    data = (here / V2["file"]).read_bytes()
    receipt = json.loads((here / V2["receipt_file"]).read_text())
    if sha256_bytes(data) != V2["sha256"] or receipt.get("sha256") != V2["sha256"]:
        raise ProtocolContractError("superseded_v2_protocol_changed")
    if (sha256_path(here / V2["generator"]) != V2["generator_sha256"]
            or receipt.get("generator_sha256") != V2["generator_sha256"]):
        raise ProtocolContractError("superseded_v2_generator_changed")
    if (receipt.get("supersedes") or {}).get("sha256") != V1["sha256"]:
        raise ProtocolContractError("superseded_v2_receipt_chain_changed")
    return {"sha256": V2["sha256"], "receipt_sha256": sha256_path(here / V2["receipt_file"]),
            "generator_sha256": V2["generator_sha256"]}


def write_protocol(now_utc: str, generator_sha256: str, execute_attempts_present: bool) -> dict:
    if PROTOCOL_FILE.exists() or RECEIPT_FILE.exists():
        raise FileExistsError("scoring_protocol_already_fixed")
    if execute_attempts_present:
        raise ProtocolContractError("execute_attempt_exists_before_protocol_fixed")
    v1 = check_superseded_v1()
    v2 = check_superseded_v2()
    data = protocol_bytes()
    with open(PROTOCOL_FILE, "xb") as stream:
        stream.write(data)
    receipt = {"schema": "bran-official-test-scoring-protocol-receipt-v3", "protocol_file": PROTOCOL_FILE.name,
               "sha256": sha256_bytes(data), "written_utc": now_utc, "generator": "ots_protocol.py",
               "generator_sha256": generator_sha256, "supersedes": v2, "version_2_supersedes": v1,
               "change": "endpoint order only", "trigger": dict(REHEARSAL_TRIGGER),
               "official_test_accessed_by_this_lane_before_fixing": False}
    with open(RECEIPT_FILE, "x") as stream:
        stream.write(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    return receipt


def check_protocol(protocol_file: Path = PROTOCOL_FILE, receipt_file: Path = RECEIPT_FILE) -> str:
    """Return the fixed protocol SHA-256 or raise when the file, receipt file and code disagree."""
    try:
        data = protocol_file.read_bytes()
        receipt = json.loads(receipt_file.read_text())
    except (OSError, ValueError):
        raise ProtocolContractError("scoring_protocol_unreadable") from None
    digest = sha256_bytes(data)
    if receipt.get("sha256") != digest:
        raise ProtocolContractError("scoring_protocol_receipt_mismatch")
    if data != protocol_bytes():
        raise ProtocolContractError("scoring_protocol_code_mismatch")
    return digest
