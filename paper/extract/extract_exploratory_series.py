"""Write source_data/supp_exploratory_series.csv, the exploratory survey series.

One row per run of the numbered clinical discovery series that bears on the
liver disclosure in the Methods. It lists every NHANES association analysis
run before the liver analysis (D121), the descriptive run D59, the two survey
questions that stopped at source support (D85 in KNHANES, D93 in NHANES), the
AI-READI question D117 that an earlier table wrongly counted as a survey
question, the liver analysis itself (D121), the NHANES asthma analysis run
after the liver result (D122) and the post hoc liver marker analysis (D123).

Every number is read from the named run aggregate by key path and is written
at full precision (Python repr). Nothing is typed in. For each row the script

  1. hashes the run aggregate and run protocol and records both,
  2. hashes the effect contract file and the runner script, finds the runner hash
     recorded inside the run protocol and asserts that the two agree,
  3. reads the primary estimate, interval and P value by key,
  4. checks the multiplicity correction that the run used. For Holm
     families it recomputes Holm step-down from the unadjusted P values of
     every family position and asserts equality with the stored Holm values,
     and asserts that the stored interval level equals 100(1 - 0.05/k). For
     Bonferroni families it asserts the stored level or label. For
     simultaneous bands it asserts the stored uncertainty label. For runs
     with no correction it asserts that the aggregate holds no Holm,
     Bonferroni or simultaneous key for the primary quantity,
  5. reads the post hoc 48-slot cross-window Holm value for D81 to D99 rows
     from EIGHT_HOUR_MULTIPLICITY_SENSITIVITY_2026-10-08_V1/table.json.

Population, cycles, outcome and profile labels are descriptive text taken
from the run contracts and clinical readings (round 2 fact sheet table B3).
Run dates are the modification times of the run aggregates in local time.
They are file metadata, not cryptographic timestamps.

The counts the Methods paragraph needs are printed at the end and asserted.

Run with python extract/extract_exploratory_series.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DISC6 = "BRAN_CLINICAL_DISCOVERY_2026-10-06/"
SENS = ROOT / "EIGHT_HOUR_MULTIPLICITY_SENSITIVITY_2026-10-08_V1" / "table.json"
FOLD4_CKPT = "1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e"
SENS_SHA = "20952545235753abc54e243af886c23b9fa208e740f22426f1f970e6694d87bd"
V34_SERIES = (ROOT / "BRAN_SUBMISSION_NATMED_2026-11-05" / "merge_2026-12-12" / "build"
              / "exploratory_nhanes_series_v34.csv")

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "BRAN_FIGURES_FINAL_2026-12-12" / "source_data"))
out_dir = Path(ap.parse_args().out_dir)

# Profiles. F is the D50 tiredness profile, a ridge readout of the clinical-only
# R7 fold-4 state trained on the DPQ040 item in NHANES 2005 to 2006. RT is the
# retina-taught blood profile learned from paired blood and retinal data in
# AI-READI and applied through clinical-only inference (RT-E with ordinary
# glucose erased). FS is a full-state direction learned for that question in an
# earlier NHANES cycle. L is the liver profile learned in NHANES 2017 to 2018.
# A is the asthma direction learned in NHANES 2009 to 2010.
#
# kind      association, descriptive, stopped, liver, after_liver
# corr      none, simultaneous, bonferroni, holm
# primary   (estimate key, low key, high key, p key or None)
SPEC = [
    dict(run="D50", folder="BRAN_NHANES_FATIGUE_D50_ATTEMPT2", kind="association",
         population="NHANES", cycles="learned 2005 to 2006, tested 2007 to 2008",
         outcome="reported tiredness (DPQ040, 0 to 3)", outcome_group="reported tiredness",
         profile="F (learned in this run)", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract="BRAN_CLINICAL_DISCOVERY_2026-09-30/D50_NHANES_FATIGUE_FROZEN_DESIGN.txt",
         runner="run_bran_nhanes_fatigue_d50_attempt2.py",
         primary=("effect/primary_effect_target_points", "effect/primary_bootstrap_ci95_target_points/0",
                  "effect/primary_bootstrap_ci95_target_points/1", None),
         level=95.0, units="DPQ040 points per discovery score SD",
         primary_rule="contract names one primary slope",
         multiple=True, multiple_note="one primary slope and a secondary table of weighted absolute error for three readouts, all with plain 95% intervals",
         corr="none", corr_detail="none, plain 95% survey bootstrap percentile intervals for the primary slope and the secondary table",
         family_size=1),
    dict(run="D59", folder="BRAN_FATIGUE_PHYSIOLOGY_D59_ATTEMPT1", kind="descriptive",
         population="NHANES", cycles="2007 to 2008",
         outcome="descriptive, which blood fields co-move with the F score", outcome_group="",
         profile="F", fold_check=("protocol", "r7_fold4_checkpoint_sha256", FOLD4_CKPT), fold=4,
         contract="BRAN_CLINICAL_DISCOVERY_2026-10-05/D59_FATIGUE_PHYSIOLOGY_DESIGN.txt",
         runner="run_bran_fatigue_physiology_d59.py", primary=None, level=95.0, units="",
         primary_rule="descriptive, no association with an outcome",
         multiple=True, multiple_note="one coefficient per estimable blood field",
         corr="simultaneous", corr_detail="simultaneous 95% max-standardized-deviation bootstrap bands across estimable fields",
         family_size=None),
    dict(run="D60", folder="BRAN_FATIGUE_REPLICATION_D60_ATTEMPT1", kind="association",
         population="NHANES", cycles="2009 to 2010",
         outcome="reported tiredness (DPQ040, 0 to 3)", outcome_group="reported tiredness",
         profile="F", fold_check=("protocol", "r7_fold4_checkpoint_sha256", FOLD4_CKPT), fold=4,
         contract="BRAN_CLINICAL_DISCOVERY_2026-10-05/D60_FATIGUE_REPLICATION_DESIGN.txt",
         runner="run_bran_fatigue_replication_d60.py",
         primary=("primary_f_effect/primary_effect_target_points", "primary_f_effect/primary_bootstrap_ci95_target_points/0",
                  "primary_f_effect/primary_bootstrap_ci95_target_points/1", None),
         level=95.0, units="DPQ040 points per discovery score SD",
         primary_rule="contract names one primary slope",
         multiple=True, multiple_note="primary slope plus a prespecified secondary context family of two quantities",
         corr="none", corr_detail="none for the primary slope (plain 95% bootstrap percentile interval), simultaneous 95% bands for the two-quantity secondary context family",
         family_size=1),
    dict(run="D62", folder="BRAN_FATIGUE_CONTEXT_D62_ATTEMPT1", kind="association",
         population="NHANES", cycles="2007 to 2008",
         outcome="reported tiredness within hemoglobin of at least 13 g/dL and few other symptoms", outcome_group="reported tiredness",
         profile="F", fold_check=("protocol", "r7_fold4_checkpoint_sha256", FOLD4_CKPT), fold=4,
         contract="BRAN_CLINICAL_DISCOVERY_2026-10-05/D62_FATIGUE_CONTEXT_DESIGN.txt",
         runner="run_bran_fatigue_context_d62.py",
         primary=("context_effect/primary_interaction", "context_effect/simultaneous_ci95/interaction/0",
                  "context_effect/simultaneous_ci95/interaction/1", None),
         level=95.0, units="DPQ040 points per discovery score SD",
         primary_rule="contract names the score by context interaction as primary",
         multiple=True, multiple_note="interaction and within-context slope",
         corr="simultaneous", corr_detail="simultaneous 95% bootstrap bands over the two quantities",
         family_size=2),
    dict(run="D64", folder="BRAN_FATIGUE_CRP_D64_ATTEMPT1", kind="association",
         population="NHANES", cycles="2007 to 2008 and 2009 to 2010",
         outcome="reported tiredness after adjustment for C-reactive protein", outcome_group="reported tiredness",
         profile="F", fold_check=("protocol", "r7_checkpoint_sha256", FOLD4_CKPT), fold=4,
         contract="BRAN_CLINICAL_DISCOVERY_2026-10-06/D64_FATIGUE_CRP_DESIGN.txt",
         runner="run_bran_fatigue_crp_d64.py",
         primary=("cycle_effects/E/primary_augmented_slope", "cycle_effects/E/primary_bonferroni_ci97_5/0",
                  "cycle_effects/E/primary_bonferroni_ci97_5/1", None),
         level=97.5, units="DPQ040 points per discovery score SD",
         primary_rule="contract names the CRP-adjusted slope in each cycle as primary, 2007 to 2008 listed",
         multiple=True, multiple_note="primary family of two cycle slopes and a secondary family of two paired changes",
         corr="bonferroni", corr_detail="Bonferroni 97.5% intervals within each two-member family, no P values reported",
         family_size=2),
    dict(run="D80", folder="BRAN_FATIGUE_GRIP_D80_ATTEMPT2", kind="association",
         population="NHANES", cycles="2011 to 2012 and 2013 to 2014",
         outcome="measured grip strength", outcome_group="grip strength",
         profile="F", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D80_EFFECT_CONTRACT.txt", runner="run_bran_fatigue_grip_d80_attempt2.py",
         primary=("effects/effects/G_bran/beta_kg_per_D_score_sd", "effects/effects/G_bran/ci98_75_low_kg",
                  "effects/effects/G_bran/ci98_75_high_kg", "effects/effects/G_bran/p_holm"),
         family_root="effects/effects", level_key="effects/interval_percent", size_key="effects/family_size",
         units="kg per discovery score SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles in two cycles", corr="holm",
         corr_detail="Holm within the four-position family with 98.75% Bonferroni-level intervals"),
    dict(run="D81", folder="BRAN_FATIGUE_LEAN_D81_ATTEMPT1", kind="association",
         population="NHANES", cycles="2011 to 2012 and 2013 to 2014",
         outcome="appendicular lean soft tissue (DXA)", outcome_group="appendicular lean soft tissue",
         profile="F", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D81_EFFECT_CONTRACT.txt", runner="run_bran_fatigue_lean_d81.py",
         primary=("effects/effects/G_bran/beta_alm_kg_per_D_score_sd", "effects/effects/G_bran/ci98_75_low_alm_kg",
                  "effects/effects/G_bran/ci98_75_high_alm_kg", "effects/effects/G_bran/p_holm"),
         family_root="effects/effects", level_key="effects/interval_percent", size_key="effects/family_size",
         units="kg per discovery score SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles in two cycles", corr="holm",
         corr_detail="Holm within the four-position family with 98.75% Bonferroni-level intervals"),
    dict(run="D87", folder="BRAN_GRIP_LEAN_JOINT_D87_ATTEMPT1", kind="association",
         population="NHANES", cycles="2011 to 2012 and 2013 to 2014",
         outcome="grip strength given appendicular lean soft tissue", outcome_group="grip strength",
         profile="F", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D87_EFFECT_CONTRACT.txt", runner="run_bran_grip_lean_joint_d87.py",
         primary=("analysis/family/G_bran_adjusted/beta_kg_per_original_D_score_sd", "analysis/family/G_bran_adjusted/ci99_375_low_kg",
                  "analysis/family/G_bran_adjusted/ci99_375_high_kg", "analysis/family/G_bran_adjusted/p_holm"),
         family_root="analysis/family", level_key="analysis/interval_percent", size_key="analysis/family_size",
         units="kg per discovery score SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="adjusted coefficients and paired changes, BRAN and raw, two cycles", corr="holm",
         corr_detail="Holm within the eight-position family with 99.375% Bonferroni-level intervals"),
    dict(run="D89", folder="BRAN_COGNITIVE_D89_ATTEMPT1", kind="association",
         population="NHANES", cycles="2011 to 2012 and 2013 to 2014, ages 60 to 79",
         outcome="timed symbol coding (DSST correct matches)", outcome_group="timed symbol coding",
         profile="F", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D89_COGNITIVE_EFFECT_CONTRACT.txt", runner="run_bran_cognitive_d89.py",
         primary=("analysis/effects/G_bran/beta_correct_matches_per_D_score_sd", "analysis/effects/G_bran/ci98_75_low_correct_matches",
                  "analysis/effects/G_bran/ci98_75_high_correct_matches", "analysis/effects/G_bran/p_holm"),
         family_root="analysis/effects", level_key="analysis/interval_percent", size_key="analysis/family_size",
         units="correct matches per discovery score SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles in two cycles", corr="holm",
         corr_detail="Holm within the four-position family with 98.75% Bonferroni-level intervals"),
    dict(run="D92", folder="BRAN_GRIP_COGNITION_D92_ATTEMPT1", kind="association",
         population="NHANES", cycles="2011 to 2012 and 2013 to 2014, ages 60 to 79",
         outcome="timed symbol coding after adding grip strength", outcome_group="timed symbol coding",
         profile="F", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D92_GRIP_COGNITION_EFFECT_CONTRACT.txt", runner="run_bran_grip_cognition_d92.py",
         primary=("analysis/family/G_bran_adjusted/beta_correct_matches_per_D_score_sd", "analysis/family/G_bran_adjusted/ci99_375_low_correct_matches",
                  "analysis/family/G_bran_adjusted/ci99_375_high_correct_matches", "analysis/family/G_bran_adjusted/p_holm"),
         family_root="analysis/family", level_key="analysis/interval_percent", size_key="analysis/family_size",
         units="correct matches per discovery score SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="adjusted coefficients and paired changes, BRAN and raw, two cycles", corr="holm",
         corr_detail="Holm within the eight-position family with 99.375% Bonferroni-level intervals"),
    dict(run="D95", folder="BRAN_CYSTATIN_D95_ATTEMPT1", kind="association",
         population="NHANES", cycles="1999 to 2002",
         outcome="cystatin C", outcome_group="cystatin C",
         profile="RT", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D95_CYSTATIN_EFFECT_CONTRACT.txt", runner="run_bran_cystatin_d95.py",
         primary=("effect/effects/bran/percent_difference", "effect/effects/bran/ci97_5_low_percent_difference",
                  "effect/effects/bran/ci97_5_high_percent_difference", "effect/effects/bran/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="percent difference per reference SD", primary_rule="no single primary named, BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D96", folder="BRAN_OGTT_D96_ATTEMPT1", kind="association",
         population="NHANES", cycles="2009 to 2010 and 2011 to 2012",
         outcome="two-hour glucose after an oral glucose challenge", outcome_group="two-hour challenge glucose",
         profile="RT", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D96_OGTT_EFFECT_CONTRACT.txt", runner="run_bran_ogtt_d96.py",
         primary=("effect/effects/f_bran/beta_mg_dl_per_original_AI_reference_SD", "effect/effects/f_bran/ci98_75_low_mg_dl",
                  "effect/effects/f_bran/ci98_75_high_mg_dl", "effect/effects/f_bran/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="mg/dL per reference SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles in two cycles", corr="holm",
         corr_detail="Holm within the four-position family with 98.75% Bonferroni-level intervals"),
    dict(run="D97", folder="BRAN_FIRST_MORNING_D97_ATTEMPT1", kind="association",
         population="NHANES", cycles="2009 to 2010",
         outcome="first-morning urine albumin-to-creatinine ratio", outcome_group="first-morning urine albumin-to-creatinine ratio",
         profile="RT", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D97_FIRST_MORNING_EFFECT_CONTRACT.txt", runner="run_bran_first_morning_d97.py",
         primary=("effect/effects/bran/percent_difference", "effect/effects/bran/ci97_5_low_percent_difference",
                  "effect/effects/bran/ci97_5_high_percent_difference", "effect/effects/bran/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="percent difference per reference SD", primary_rule="no single primary named, BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D99", folder="BRAN_COGNITIVE_DOMAIN_D99_ATTEMPT1", kind="association",
         population="NHANES", cycles="2011 to 2012 and 2013 to 2014, ages 60 to 79",
         outcome="symbol coding slope minus delayed word recall slope", outcome_group="symbol coding relative to delayed recall",
         profile="F", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D99_COGNITIVE_DOMAIN_EFFECT_CONTRACT.txt", runner="run_bran_cognitive_domain_d99.py",
         primary=("analysis/effects/G_bran/delta_standardized_beta", "analysis/effects/G_bran/ci98_75_low_delta",
                  "analysis/effects/G_bran/ci98_75_high_delta", "analysis/effects/G_bran/p_holm"),
         family_root="analysis/effects", level_key="analysis/interval_percent", size_key="analysis/family_size",
         units="outcome SD per discovery score SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles in two cycles", corr="holm",
         corr_detail="Holm within the four-position family with 98.75% Bonferroni-level intervals"),
    dict(run="D100", folder="BRAN_GLUCOSE_ERASURE_D100_ATTEMPT1", kind="association",
         population="NHANES", cycles="2009 to 2010 and 2011 to 2012",
         outcome="two-hour challenge glucose with the glucose input erased", outcome_group="two-hour challenge glucose",
         profile="RT-E", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D100_GLUCOSE_ERASURE_EFFECT_CONTRACT.txt", runner="run_bran_glucose_erasure_d100.py",
         primary=("effect/effects/f_bran_erased/estimate_mg_dl_per_original_AI_reference_SD", "effect/effects/f_bran_erased/ci99_375_low_mg_dl",
                  "effect/effects/f_bran_erased/ci99_375_high_mg_dl", "effect/effects/f_bran_erased/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="mg/dL per reference SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="erased coefficients and paired changes, BRAN and raw, two cycles", corr="holm",
         corr_detail="Holm within the eight-position family with 99.375% Bonferroni-level intervals"),
    dict(run="D101", folder="BRAN_OGTT_H_D101_ATTEMPT1", kind="association",
         population="NHANES", cycles="2013 to 2014",
         outcome="two-hour challenge glucose", outcome_group="two-hour challenge glucose",
         profile="RT-E", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D101_OGTT_H_EFFECT_CONTRACT.txt", runner="run_bran_ogtt_h_d101.py",
         primary=("effect/effects/H_bran_erased/beta_mg_dl_per_original_AI_reference_SD", "effect/effects/H_bran_erased/ci97_5_low_mg_dl",
                  "effect/effects/H_bran_erased/ci97_5_high_mg_dl", "effect/effects/H_bran_erased/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="mg/dL per reference SD", primary_rule="no single primary named, BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D102", folder="BRAN_REPEAT_OGTT_D102_ATTEMPT1", kind="association",
         population="NHANES", cycles="NHANES III baseline and repeat examinations",
         outcome="repeat postchallenge glucose", outcome_group="two-hour challenge glucose",
         profile="RT-E", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D102_REPEAT_OGTT_EFFECT_CONTRACT.txt", runner="run_bran_repeat_ogtt_d102.py",
         primary=("effect/effects/repeat_bran_erased/beta_mg_dl_per_original_AI_reference_SD", "effect/effects/repeat_bran_erased/ci97_5_low_mg_dl",
                  "effect/effects/repeat_bran_erased/ci97_5_high_mg_dl", "effect/effects/repeat_bran_erased/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="mg/dL per reference SD", primary_rule="contract names the two coefficients as primary, BRAN position listed",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% family-cluster intervals"),
    dict(run="D103", folder="BRAN_TASK_BALANCE_D103_ATTEMPT1", kind="association",
         population="NHANES", cycles="learned 2011 to 2012, tested 2013 to 2014",
         outcome="task balance, symbol coding minus delayed recall", outcome_group="symbol coding relative to delayed recall",
         profile="FS", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D103_FULL_STATE_TASK_BALANCE_CONTRACT.txt", runner="run_bran_task_balance_d103.py",
         primary=("analysis/effects/H_bran/beta_G_task_balance_per_G_score_sd", "analysis/effects/H_bran/ci97_5_low_G_task_balance",
                  "analysis/effects/H_bran/ci97_5_high_G_task_balance", "analysis/effects/H_bran/p_holm"),
         family_root="analysis/effects", level_key="analysis/interval_percent", size_key="analysis/family_size",
         units="task-balance units per score SD", primary_rule="contract names the two slopes as the primary family, BRAN position listed",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D107", folder="BRAN_LOWER_EXTREMITY_EFFECT_D107_ATTEMPT2", kind="association",
         population="NHANES", cycles="1999 to 2004",
         outcome="monofilament-insensate foot sites", outcome_group="monofilament foot sensation",
         profile="RT", fold_check=("protocol", "R7_frame", "fold0_clinical_only_19_fields_plus_typed_age"), fold=0,
         contract=DISC6 + "D107_SOURCE_AND_EFFECT_CONTRACT.txt", runner="run_bran_lower_extremity_effect_d107_attempt2.py",
         primary=("effect/effects/bran/beta_insensate_sites_per_original_AI_reference_SD", "effect/effects/bran/ci97_5_low_insensate_sites",
                  "effect/effects/bran/ci97_5_high_insensate_sites", "effect/effects/bran/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="insensate sites per reference SD", primary_rule="no single primary named, BRAN position of the family",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D112", folder="BRAN_OGTT_TRIAGE_D112_CLINICAL_ATTEMPT2", kind="association",
         population="NHANES", cycles="developed 2009 to 2012, evaluated 2015 to 2016",
         outcome="abnormal challenge results found at a 20% testing workload", outcome_group="abnormal challenge results at a fixed workload",
         profile="RT-E", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract="BRAN_FIGURE6_WORKING_2026-10-19_V1/D112_SCIENTIFIC_CONTRACT.txt", runner="run_bran_ogtt_triage_d112_attempt2.py",
         primary=("comparisons/bran-context/abnormal_found_difference_per_100_eligible", "comparisons/bran-context/ci_low",
                  "comparisons/bran-context/ci_high", None),
         level_key="confidence_level_per_comparison", level_scale=100.0,
         units="abnormal results per 100 eligible people", primary_rule="contract names BRAN minus context as the primary quantity",
         multiple=True, multiple_note="three BRAN-minus-comparator contrasts", corr="bonferroni",
         corr_detail="Bonferroni 98.33% bootstrap percentile intervals over three contrasts, no P values reported",
         family_size=3),
    dict(run="D113", folder="BRAN_RENAL_CONTEXT_D113_ATTEMPT1", kind="association",
         population="NHANES", cycles="1999 to 2002",
         outcome="cystatin C after lean tissue and urine markers", outcome_group="cystatin C",
         profile="RT", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D113_SOURCE_AND_EFFECT_CONTRACT.txt", runner="run_bran_renal_context_d113.py",
         primary=("effect/family/joint_bran/percent_difference", "effect/family/joint_bran/ci98_75_low_percent_difference",
                  "effect/family/joint_bran/ci98_75_high_percent_difference", "effect/family/joint_bran/p_holm"),
         family_root="effect/family", level_key="effect/interval_percent", size_key="effect/family_size",
         units="percent difference per reference SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="adjusted coefficients and paired changes, BRAN and raw", corr="holm",
         corr_detail="Holm within the four-position family with 98.75% Bonferroni-level intervals"),
    dict(run="D114", folder="BRAN_RENAL_FUNCTIONAL_FORM_D114_ATTEMPT2", kind="association",
         population="NHANES", cycles="1999 to 2002",
         outcome="cystatin C with spline creatinine", outcome_group="cystatin C",
         profile="RT", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D114_FUNCTIONAL_FORM_CONTRACT.txt", runner="run_bran_renal_functional_form_d114_attempt2.py",
         primary=("effect/family/flexible_bran/percent_difference", "effect/family/flexible_bran/ci98_75_low_percent_difference",
                  "effect/family/flexible_bran/ci98_75_high_percent_difference", "effect/family/flexible_bran/p_holm"),
         family_root="effect/family", level_key="effect/interval_percent", size_key="effect/family_size",
         units="percent difference per reference SD", primary_rule="no single primary named, first BRAN position of the family",
         multiple=True, multiple_note="flexible-model coefficients and paired changes, BRAN and raw", corr="holm",
         corr_detail="Holm within the four-position family with 98.75% Bonferroni-level intervals"),
    dict(run="D116", folder="BRAN_INSULIN_GLUCOSE_D116_ATTEMPT1", kind="association",
         population="NHANES", cycles="learned 2011 to 2012, tested 2013 to 2014",
         outcome="relation between fasting insulin and two-hour glucose", outcome_group="insulin by two-hour glucose relation",
         profile="FS", fold_check=("aggregate", "declarations/representation/R7_fold", 4), fold=4,
         contract=DISC6 + "D116_INSULIN_OGTT_CONTRACT.txt", runner="run_bran_insulin_glucose_d116.py",
         primary=("analysis/effects/bran/beta_mg_dl_per_insulin_doubling_per_G_modifier_SD", "analysis/effects/bran/ci97_5_low_mg_dl",
                  "analysis/effects/bran/ci97_5_high_mg_dl", "analysis/effects/bran/p_holm"),
         family_root="analysis/effects", level_key="analysis/interval_percent", size_key="analysis/family_size",
         units="mg/dL per insulin doubling per modifier SD", primary_rule="contract names the two coefficients as the primary family, BRAN position listed",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D119", folder="BRAN_RECORDED_HEARING_D119_ATTEMPT1", kind="association",
         population="NHANES", cycles="2011 to 2012, ages 40 to 69",
         outcome="high-frequency minus speech-frequency hearing threshold", outcome_group="high-frequency minus speech-frequency hearing threshold",
         profile="RT", fold_check=("aggregate", "frozen_R7_fold", 0), fold=0,
         contract=DISC6 + "D119_RECORDED_HEARING_CONTRACT.txt", runner="run_bran_recorded_hearing_d119.py",
         primary=("effect/effects/bran/beta_db_per_original_AI_reference_sd", "effect/effects/bran/ci97_5_low_db",
                  "effect/effects/bran/ci97_5_high_db", "effect/effects/bran/p_holm"),
         family_root="effect/effects", level_key="effect/interval_percent", size_key="effect/family_size",
         units="dB per reference SD", primary_rule="contract names the two coefficients as primary, BRAN position listed",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D85", folder="BRAN_OBESITY_FUNCTION_SOURCE_D85_ATTEMPT1", kind="stopped",
         population="KNHANES", cycles="2010 to 2012",
         outcome="usual-activity limitation, stopped at source support", outcome_group="",
         profile="", fold_check=None, fold=None, support_key="combined_cohort_support",
         contract=DISC6 + "D85_OBESITY_FUNCTION_SOURCE_CONTRACT.txt", runner="run_bran_obesity_function_source_d85.py",
         primary=None, units="", primary_rule="stopped before any estimate, prespecified cohort lacked support",
         multiple=False, multiple_note="", corr="", corr_detail="not applicable, no estimate"),
    dict(run="D93", folder="BRAN_BRONCHODILATOR_SOURCE_D93_ATTEMPT2", kind="stopped",
         population="NHANES", cycles="2009 to 2010 and 2011 to 2012",
         outcome="FEV1 response to albuterol, stopped at source support", outcome_group="",
         profile="", fold_check=None, fold=None, support_key="combined_source_support",
         contract=DISC6 + "D93_BRONCHODILATOR_SOURCE_CONTRACT.txt", runner="run_bran_bronchodilator_source_d93_attempt2.py",
         primary=None, units="", primary_rule="stopped before any estimate, prespecified cohort lacked support",
         multiple=False, multiple_note="", corr="", corr_detail="not applicable, no estimate"),
    dict(run="D117", folder="BRAN_RECORDED_CONTRAST_SOURCE_D117_ATTEMPT2", kind="stopped_not_survey",
         population="AI-READI", cycles="AI-READI development train and validation participants",
         outcome="recorded mesopic contrast and photopic acuity, stopped at source support", outcome_group="",
         profile="", fold_check=None, fold=None, support_key="combined_source_support",
         contract=DISC6 + "D117_RECORDED_CONTRAST_CONTRACT.txt", runner="run_bran_recorded_contrast_source_d117_v2.py",
         primary=None, units="", primary_rule="AI-READI question, not part of the survey series",
         multiple=False, multiple_note="", corr="", corr_detail="not applicable, no estimate"),
    dict(run="D121", folder="BRAN_LIVER_STIFFNESS_D121_ATTEMPT1", kind="liver",
         population="NHANES", cycles="learned 2017 to 2018, tested August 2021 to August 2023",
         outcome="liver stiffness (and albuminuria in the same family)", outcome_group="liver stiffness",
         profile="L (learned in this run)", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D121_LIVER_STIFFNESS_CONTRACT.txt", runner="run_bran_liver_stiffness_d121.py",
         primary=("effects/effects/bran_stiffness/percent_difference", "effects/effects/bran_stiffness/ci98_75_low_percent_difference",
                  "effects/effects/bran_stiffness/ci98_75_high_percent_difference", "effects/effects/bran_stiffness/p_holm"),
         family_root="effects/effects", level_key="effects/interval_percent", size_key="effects/family_size",
         units="percent difference in geometric mean stiffness per discovery SD",
         primary_rule="BRAN stiffness position of the prespecified four-test family",
         multiple=True, multiple_note="BRAN and raw profiles against stiffness and albuminuria", corr="holm",
         corr_detail="Holm within the four-test family with 98.75% Bonferroni-level intervals, this study only"),
    dict(run="D122", folder="BRAN_ASTHMA_ATTACK_D122_ATTEMPT1", kind="after_liver",
         population="NHANES", cycles="learned 2009 to 2010, tested 2011 to 2012",
         outcome="reported asthma attack in the past year among adults with current asthma", outcome_group="asthma attack",
         profile="A (learned in this run)", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D122_ASTHMA_CONTRACT.txt", runner="run_bran_asthma_attack_d122.py",
         primary=("effects/effects/bran_attack/percentage_points", "effects/effects/bran_attack/ci97_5_low_percentage_points",
                  "effects/effects/bran_attack/ci97_5_high_percentage_points", "effects/effects/bran_attack/p_holm"),
         family_root="effects/effects", level_key="effects/interval_percent", size_key="effects/family_size",
         units="percentage points per profile SD", primary_rule="BRAN position of the two-position family",
         multiple=True, multiple_note="BRAN and raw profiles", corr="holm",
         corr_detail="Holm within the two-position family with 97.5% Bonferroni-level intervals"),
    dict(run="D123", folder="BRAN_LIVER_MARKER_D123_ATTEMPT1", kind="after_liver",
         population="NHANES", cycles="August 2021 to August 2023",
         outcome="liver stiffness with platelet count, albumin and bilirubin added (post hoc)", outcome_group="liver stiffness",
         profile="L (reconstructed)", fold_check=("protocol", "r7_fold4/fold", 4), fold=4,
         contract=DISC6 + "D123_LIVER_MARKER_INTERPRETATION_CONTRACT.txt", runner="run_bran_liver_marker_d123.py",
         primary=("analysis/effects/bran_extended/percent_difference", "analysis/effects/bran_extended/ci98_75_low_percent_difference",
                  "analysis/effects/bran_extended/ci98_75_high_percent_difference", "analysis/effects/bran_extended/p_holm"),
         family_root="analysis/effects", level_key="analysis/interval_percent", size_key="analysis/family_size",
         units="percent difference in geometric mean stiffness per discovery SD",
         primary_rule="BRAN extended position of the post hoc four-position family",
         multiple=True, multiple_note="two extended coefficients and two paired changes", corr="holm",
         corr_detail="post hoc Holm within its own four-position family (two extended coefficients, two paired changes) with 98.75% intervals"),
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(obj, key):
    for part in key.split("/"):
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def flat(v, pre=""):
    if isinstance(v, dict):
        for k, x in v.items():
            yield from flat(x, f"{pre}/{k}" if pre else str(k))
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from flat(x, f"{pre}/{i}")
    else:
        yield pre, v


def holm(pvals):
    order = sorted(pvals, key=lambda k: pvals[k])
    out, running, m = {}, 0.0, len(pvals)
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


sens_raw = SENS.read_bytes()
assert hashlib.sha256(sens_raw).hexdigest() == SENS_SHA
sens = json.loads(sens_raw)
assert sens["family_size"] == 48 == len(sens["slots"]) and sens["status"] == "posthoc_sensitivity"
sens_by_slot = {s["slot_id"]: s for s in sens["slots"]}
v34 = {r["study"]: r for r in csv.DictReader(V34_SERIES.open(newline="", encoding="utf-8"))}

rows = []
for s in SPEC:
    folder = ROOT / s["folder"]
    agg_path, prot_path = folder / "aggregate.json", folder / "protocol.json"
    agg, prot = json.loads(agg_path.read_bytes()), json.loads(prot_path.read_bytes())
    agg_sha, prot_sha = sha(agg_path), sha(prot_path)
    run_date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(agg_path.stat().st_mtime))
    if s["run"] in v34 and v34[s["run"]]["aggregate_sha256"]:
        assert v34[s["run"]]["aggregate_sha256"] == agg_sha and v34[s["run"]]["aggregate_modified"] == run_date, s["run"]
    # The aggregate must hold no patient-level output.
    flags = dict(flat(agg))
    for k, v in flags.items():
        last = k.split("/")[-1]
        if last in ("patient_content_emitted", "patient_level_output_emitted",
                    "patient_values_or_identifiers_exported", "bootstrap_draws_exported"):
            assert v is False, (s["run"], k)
    # Contract and runner hashes, runner hash as recorded inside the run protocol.
    contract_path = ROOT / s["contract"]
    contract_sha = sha(contract_path)
    prot_flat = list(flat(prot))
    recorded_contract = {v for k, v in prot_flat if k.endswith(s["contract"].split("/")[-1])
                         or k.endswith("contract_sha256") or k.endswith("/contract")}
    contract_bound = contract_sha in recorded_contract
    runner_path = ROOT / s["runner"]
    runner_sha = sha(runner_path)
    recorded = {v for k, v in prot_flat if k.split("/")[-1] == s["runner"]}
    assert recorded == {runner_sha}, (s["run"], "runner hash differs from protocol record")
    # Fold check where the aggregate or protocol records it.
    if s.get("fold_check"):
        which, key, expected = s["fold_check"]
        assert get(agg if which == "aggregate" else prot, key) == expected, (s["run"], key)
    row = dict(run_id=s["run"], run_date=run_date, kind=s["kind"], population=s["population"],
               cycles=s["cycles"], outcome=s["outcome"], outcome_group=s["outcome_group"],
               bran_profile=s["profile"], r7_fold="" if s["fold"] is None else s["fold"],
               primary_rule=s["primary_rule"], primary_key="", primary_estimate="",
               primary_ci_low="", primary_ci_high="", interval_percent="", primary_p="",
               primary_p_type="", units=s["units"], multiple_quantities_estimated=s["multiple"],
               multiple_quantities_note=s["multiple_note"], family_size="",
               multiplicity_correction=s["corr"], multiplicity_detail=s["corr_detail"],
               cross_window_holm_p_48slot="", run_folder=s["folder"],
               protocol_file=f"{s['folder']}/protocol.json", protocol_sha256=prot_sha,
               aggregate_file=f"{s['folder']}/aggregate.json", aggregate_sha256=agg_sha,
               contract_file=s["contract"], contract_sha256=contract_sha,
               contract_sha256_bound_in_protocol=contract_bound,
               runner_script=s["runner"], runner_sha256=runner_sha,
               runner_sha256_matches_protocol=True,
               source_file=f"{s['folder']}/aggregate.json", source_key="", source_sha256=agg_sha)
    if s["kind"] in ("stopped", "stopped_not_survey"):
        assert get(agg, s["support_key"]) is False, s["run"]
        row["source_key"] = s["support_key"]
        row["primary_rule"] = s["primary_rule"]
    elif s["primary"] is not None:
        est_k, lo_k, hi_k, p_k = s["primary"]
        est, lo, hi = get(agg, est_k), get(agg, lo_k), get(agg, hi_k)
        assert all(isinstance(x, float) and math.isfinite(x) for x in (est, lo, hi)) and lo <= est <= hi, s["run"]
        row.update(primary_key=est_k, primary_estimate=repr(est), primary_ci_low=repr(lo),
                   primary_ci_high=repr(hi), source_key=f"{est_k};{lo_k};{hi_k}" + (f";{p_k}" if p_k else ""))
        if p_k:
            row["primary_p"] = repr(get(agg, p_k))
            row["primary_p_type"] = "Holm-adjusted within family"
        else:
            row["primary_p_type"] = "none reported"
        if "level_key" in s:
            level = get(agg, s["level_key"]) * s.get("level_scale", 1.0)
        else:
            level = s["level"]
        row["interval_percent"] = repr(level)
        if s["corr"] == "holm":
            k = get(agg, s["size_key"])
            fam = get(agg, s["family_root"])
            assert len(fam) == k, (s["run"], len(fam), k)
            pun = {name: cell["p_unadjusted"] for name, cell in fam.items()}
            ph = holm(pun)
            for name, cell in fam.items():
                assert abs(cell["p_holm"] - ph[name]) <= 1e-12, (s["run"], name)
            assert abs(level - 100 * (1 - 0.05 / k)) < 1e-9, (s["run"], level, k)
            row["family_size"] = k
        elif s["corr"] == "bonferroni":
            k = s["family_size"]
            assert abs(level - 100 * (1 - 0.05 / k)) < 1e-9, (s["run"], level)
            if s["run"] == "D64":
                for cyc in ("E", "F"):
                    assert get(agg, f"cycle_effects/{cyc}/family_interval") == "Bonferroni_two_member_97.5_percent_interval"
            row["family_size"] = k
        elif s["corr"] == "simultaneous":
            assert "simultaneous" in get(agg, "context_effect/uncertainty")
            row["family_size"] = s["family_size"]
        elif s["corr"] == "none":
            primary_root = est_k.split("/")[0]
            keys = [k for k, _ in flat(get(agg, primary_root))]
            assert not any(w in k.lower() for k in keys for w in ("holm", "bonferroni", "simultaneous", "family")), s["run"]
            assert abs(level - 95.0) < 1e-12
            row["family_size"] = s["family_size"]
            if s["run"] == "D60":
                sec = get(agg, "fixed_context_f_effect")
                assert "simultaneous" in sec["uncertainty"] and "simultaneous_ci95" in sec
        slot = f"{s['run']}:{est_k.split('/')[-2]}"
        if slot in sens_by_slot:
            sv = sens_by_slot[slot]
            assert abs(sv["original_within_question_holm_p"] - get(agg, p_k)) <= 1e-15, slot
            row["cross_window_holm_p_48slot"] = repr(sv["cross_window_holm_adjusted_p"])
    else:  # D59 descriptive
        assert "simultaneous" in get(agg, "profile/uncertainty")
        row["source_key"] = "profile/uncertainty"
    rows.append(row)

out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / "supp_exploratory_series.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)

# Counts for the Methods paragraph, asserted.
before = [r for r in rows if r["kind"] == "association"]
assert all(r["run_date"] < "2026-10-20 21:21:49" for r in before)
outcomes = sorted({r["outcome_group"] for r in before})
stopped = [r for r in rows if r["kind"] == "stopped"]
by_corr = {}
for r in before:
    by_corr.setdefault(r["multiplicity_correction"], []).append(r["run_id"])
single_quantity = [r["run_id"] for r in before if not r["multiple_quantities_estimated"]]
no_correction_primary = by_corr.get("none", [])
assert len(before) == 23 and len(outcomes) == 12 and len(stopped) == 2
assert sorted(r["population"] for r in stopped) == ["KNHANES", "NHANES"]
assert no_correction_primary == ["D50", "D60"]
print("rows", len(rows), "file", out, "sha256", sha(out))
print("association analyses before the liver run", len(before))
print("distinct outcomes", len(outcomes), outcomes)
print("survey questions stopped at source support", len(stopped), [(r["run_id"], r["population"]) for r in stopped])
print("correction used, association analyses before the liver run", {k: v for k, v in by_corr.items()})
print("analyses estimating one quantity only", single_quantity)
print("D59 descriptive with simultaneous bands, D117 AI-READI, D121 liver, D122 and D123 after the liver result")
