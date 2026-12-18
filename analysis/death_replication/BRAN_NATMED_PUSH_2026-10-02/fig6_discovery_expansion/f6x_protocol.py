"""Fixed parameters of the Figure 6 discovery expansion (F6X).

This module holds constants only. DISCOVERY_PROTOCOL.md states the same rules
in prose, and both are hashed into protocol.json before any computation.
"""
from __future__ import annotations

from pathlib import Path

import f6x_paths  # noqa: F401
import knm_protocol as KP

SCHEMA = "bran-f6x-discovery-expansion-v1"
PARTS = ("A", "B", "C", "D")

D2R_ATTEMPT3_AGGREGATE_SHA256 = "aad5fd29c523460868ab39bff7aa7ffbce33d6e1391be9e0d8ddcdfa205bc8b4"
D2R_ATTEMPT3_FROZEN_SHA256 = "267732c405aa60cf8bf0c383590980d860672353da83c3ea881212a1dabcb88b"
KNM_ATTEMPT1_AGGREGATE_SHA256 = "539e122cc303aa4517f17544c767a3947d505281cca995f3da8e0e27cf4775c3"
KNM_ATTEMPT1_PROTOCOL_SHA256 = "326a6dce5dbe4d2c65d8b0c9c01c68a66a197e641fc6d20f057e200cfb73c6da"

# D2R modules imported here. Their bytes must match the hashes recorded by attempt 3.
D2R_IMPORTED_CODE = ("d2r_kernel.py", "d2r_survey.py", "d2r_nhanes.py", "d2r_pipeline.py", "d2r_real_backend.py",
                     "d2r_report.py", "d2r_synthetic.py", "run.py")
# knhanes_modalities modules imported here, pinned by its attempt 1 protocol (keys relative to the root).
KNM_IMPORTED_CODE = ("knm_kernel.py", "knm_sources.py", "knm_protocol.py", "knm_fixtures.py")
KNM_PIN_PREFIX = "BRAN_OVERNIGHT_2026-10-01/knhanes_modalities/"

NHANES_RAW = Path("$BRAN_DATA_HOME/nhanes-uv/raw")
CDC_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
CYCLE_FOLDERS = {"F": ("2009-2010", 2009), "G": ("2011-2012", 2011), "H": ("2013-2014", 2013),
                 "I": ("2015-2016", 2015), "J": ("2017-2018", 2017)}
# New public files (label, cycle letter, file stem, columns that must be numeric, CDC listed size).
NEW_FILES = {
    "mgx_g": ("G", "MGX_G", "1.7 MB"), "mgx_h": ("H", "MGX_H", "1.8 MB"),
    "fastqx_f": ("F", "FASTQX_F", "1.4 MB"), "fastqx_g": ("G", "FASTQX_G", "1.3 MB"),
    "fastqx_h": ("H", "FASTQX_H", "1.4 MB"), "fastqx_i": ("I", "FASTQX_I", "1.3 MB"),
    "fastqx_j": ("J", "FASTQX_J", "1.2 MB"),
    "bmx_g": ("G", "BMX_G", "1.9 MB"), "bmx_h": ("H", "BMX_H", "2.0 MB"),
}
MGX_READINGS = tuple(f"MGXH{h}T{t}" for t in (1, 2, 3) for h in (1, 2))
MGX_COLUMNS = ("SEQN", "MGDEXSTS", "MGDCGSZ") + MGX_READINGS
FASTQX_COLUMNS = ("SEQN", "PHAFSTHR", "PHAFSTMN")
BMX_COLUMNS = ("SEQN", "BMXHT", "BMXBMI")
DEMO_EXTRA_COLUMNS = {"F": ("SEQN", "RIDEXPRG"), "G": ("SEQN", "RIDEXPRG", "RIDRETH3"),
                      "H": ("SEQN", "RIDEXPRG", "RIDRETH3"), "I": ("SEQN", "RIDEXPRG"), "J": ("SEQN", "RIDEXPRG")}
ALT_AST_COLUMNS = ("SEQN", "LBXSATSI", "LBXSASSI")
FILE_COLUMNS = {**{k: MGX_COLUMNS for k in NEW_FILES if k.startswith("mgx")},
                **{k: FASTQX_COLUMNS for k in NEW_FILES if k.startswith("fastqx")},
                **{k: BMX_COLUMNS for k in NEW_FILES if k.startswith("bmx")}}
PART_A_CYCLES = ("G", "H")
PART_D_CYCLES = ("F", "G", "H", "I", "J")
PART_FILES = {"A": ("mgx_g", "mgx_h", "fastqx_g", "fastqx_h", "bmx_g", "bmx_h"),
              "B": (), "C": (),
              "D": ("fastqx_f", "fastqx_g", "fastqx_h", "fastqx_i", "fastqx_j")}


def new_file_path(label: str) -> Path:
    letter, stem, _ = NEW_FILES[label]
    return NHANES_RAW / CYCLE_FOLDERS[letter][0] / f"{stem}.xpt"


def new_file_url(label: str) -> str:
    letter, stem, _ = NEW_FILES[label]
    return f"{CDC_BASE}/{CYCLE_FOLDERS[letter][1]}/DataFiles/{stem}.xpt"


EXPOSURES = tuple(KP.EXPOSURES)          # distance, shared pc1, pc2, pc3
RAW_EXPOSURES = tuple(KP.RAW_EXPOSURES)  # raw distance, raw pc1, pc2, pc3
GATED_EXPOSURES = ("bran_shared_pc2", "bran_reference_distance")
K13_FIELDS = tuple(KP.LAB_FIELDS)
NHANES_DEFERRED = ("alt_got", "ast_got")
UCOD_LABELS = {1: "diseases_of_heart", 2: "malignant_neoplasms", 3: "chronic_lower_respiratory_diseases",
               4: "accidents", 5: "cerebrovascular_diseases", 6: "alzheimer_disease", 7: "diabetes_mellitus",
               8: "influenza_and_pneumonia", 9: "nephritis_nephrotic_syndrome_nephrosis", 10: "all_other_causes"}


def raw_analog(exposure: str) -> str:
    return RAW_EXPOSURES[EXPOSURES.index(exposure)]


PARAMETERS = {
    "analysis": "fig6_discovery_expansion",
    "protocol_document": "DISCOVERY_PROTOCOL.md",
    "bindings": {
        "d2r_attempt3": {"aggregate_sha256": D2R_ATTEMPT3_AGGREGATE_SHA256,
                         "frozen_direction_sha256": D2R_ATTEMPT3_FROZEN_SHA256,
                         "imported_code": list(D2R_IMPORTED_CODE)},
        "knhanes_modalities_attempt1": {"aggregate_sha256": KNM_ATTEMPT1_AGGREGATE_SHA256,
                                        "protocol_sha256": KNM_ATTEMPT1_PROTOCOL_SHA256,
                                        "imported_code": list(KNM_IMPORTED_CODE)},
    },
    "route_k13": {
        "fields_knhanes": list(K13_FIELDS),
        "fields_masked_in_nhanes_primary": list(NHANES_DEFERRED),
        "reason_alt_ast_masked": "bran_nhanes_chemistry_binding_v1 defers ALT and AST (U/L not authorised as IU/L)",
        "glucose_rule": "BIOPRO LBXSGL shown only when PHAFSTHR plus PHAFSTMN over 60 is at least 8 hours",
        "glucose_fasting_minimum_hours": float(KP.GLUCOSE_FASTING_MINIMUM_HOURS),
        "age_exact_years": [40, 79],
        "pregnant_excluded": "RIDEXPRG equal to 1",
        "encoder_call": "run_bran_community_retinal_c3.infer with the C3 model binding, two passes, exact replay",
        "exposures": list(EXPOSURES), "raw_analogs": list(RAW_EXPOSURES),
    },
    "knhanes_transform": {
        "rebuild": "knm_sources.bind_sources, knm_sources._read_phase9 for 2022 only, knm_sources.assemble_block "
                   "y2022, two C3 inference passes, knm_kernel.fit_state_transform and fit_raw_transform",
        "replay_tolerance_beta": 1.5e-5, "replay_tolerance_4dp": 1.5e-4,
        "frozen_standardisation": "weighted mean and SD of each exposure in the KNHANES 2022 handgrip discovery "
                                  "frame (age 65 to 79, wt_itvex)",
    },
    "transport": {"t1_min_weighted_corr": 0.80, "t2_sd_ratio_range": [0.5, 2.0],
                  "gated_exposures": list(GATED_EXPOSURES)},
    "part_a": {
        "cycles": list(PART_A_CYCLES), "primary_age": [65, 79], "secondary_age": [40, 79],
        "primary_outcome": "MGDCGSZ combined grip kg, MGDEXSTS equal to 1",
        "secondary_outcome": "maximum valid single reading in the open interval 0 to 100 kg, MGDEXSTS 1 or 2",
        "model": "survey-weighted least squares of outcome over its weighted SD on 1, a, a squared, female, "
                 "female times a and the exposure standardised with its frozen KNHANES mean and SD, a equal to "
                 "(age minus 60) over 10, Taylor design variance",
        "holm_family": ["A1 bran_shared_pc2", "A2 bran_reference_distance"],
        "replicated_if": "Holm p below 0.05 and estimate below 0",
        "asian_subgroup_minimum_participants": 200,
        "minimum_participants_per_model": 200,
    },
    "part_b": {"pairs_tested": [2, 3, 4, 5], "pairs_computed": 5,
               "pair1_replay": ["frozen and raw direction hashes", "crossfit coupling", "null q95", "null p",
                                "bootstrap median"],
               "outcome_cohort": "nhanes_2009_2018", "endpoint": "all_cause", "minimum_events": 100,
               "models": ["base", "base_plus_raw_labs", "raw_comparator_base", "bran_and_raw_comparator_base",
                          "bran_and_red_cell_axis_base"],
               "holm_family": "base p for pairs 2 to 5, gate-failed pairs at p equal to 1",
               "replication_cohort": "nhanes_2005_2008 base model, description"},
    "part_c": {"ucod": {f"{k:03d}": v for k, v in UCOD_LABELS.items()}, "minimum_events": 50,
               "minimum_events_ucod_004": 40, "cohorts": ["nhanes_2009_2018", "nhanes_2005_2008"],
               "models": ["base", "base_plus_raw_labs", "raw_comparator_base"],
               "family": "Holm over fitted causes in nhanes_2009_2018, descriptive"},
    "part_d": {"cycles": list(PART_D_CYCLES), "age": [40, 79],
               "exposures": {"primary": "bran_shared_pc2", "secondary": "bran_reference_distance"},
               "endpoints": {"all_cause": 100, "cardiovascular": 50, "injury_negative_control": 40},
               "models": ["base", "base_plus_raw_labs", "raw_analog_base", "bran_and_raw_analog_base",
                          "bran_and_red_cell_axis_base"],
               "holm_family": ["bran_shared_pc2 all_cause base", "bran_reference_distance all_cause base"]},
    "disclosure": {"count_rule": "counts below 20 suppressed, other counts floored to a multiple of 20",
                   "outputs": ["protocol.json", "aggregate.json", "report.md"]},
    "placeholders": ["outcome-trained flexible ceiling", "KNHANES 2024 grip", "paired retina and blood cohort"],
}
