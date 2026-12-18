"""Fixed parameters of the NHANES 1999 to 2004 death replication (DR99).

This module holds constants only. REPLICATION_PROTOCOL.md states the same rules
in prose, and both are hashed into protocol.json before any computation.
"""
from __future__ import annotations

from pathlib import Path

import dr99_paths  # noqa: F401
import f6x_protocol as FP

SCHEMA = "bran-dr99-death-replication-9904-v1"
PARTS = ("R", "H")
COHORT = "nhanes_1999_2004"

# Bound runs
D2R_ATTEMPT3_AGGREGATE_SHA256 = FP.D2R_ATTEMPT3_AGGREGATE_SHA256
D2R_ATTEMPT3_PROTOCOL_SHA256 = "d728769bf78b53b542ba32d4929817992f0a4ccf3a2e640121b9f444853ebcfe"
D2R_ATTEMPT3_FROZEN_SHA256 = FP.D2R_ATTEMPT3_FROZEN_SHA256
D2R_ATTEMPT3_RAW_SHA256 = "2c604b7b52a2056080b25057fc394200296c3b1a41b9b405fb2358ee225b64ef"
F6X_ATTEMPT1_AGGREGATE_SHA256 = "3d7de4cd95f8bb2fe077ee67cf570b02f32ca3f1bc6710a55d6e932ffe01bfaa"
F6X_ATTEMPT1_PROTOCOL_SHA256 = "6410a562cffe9823a72816b1a689960b7f7786d880546fdb3956a5fc7851e8d7"
F6X_ATTEMPT2_AGGREGATE_SHA256 = "9ec254055d7b0bcd68a4a0bc1437f30f195d117fbdfffdf7a4f2e31c98b72898"
F6X_ATTEMPT2_PROTOCOL_SHA256 = "7c858f9dc7e5bf81d64485460dbadb0fc6220c5bbfa6d2ee048c90f3ab7227a8"
KNM_ATTEMPT1_AGGREGATE_SHA256 = FP.KNM_ATTEMPT1_AGGREGATE_SHA256
KNM_ATTEMPT1_PROTOCOL_SHA256 = FP.KNM_ATTEMPT1_PROTOCOL_SHA256

# F6X modules imported here. Their bytes must match the hashes recorded by F6X attempt 2.
F6X_IMPORTED_CODE = ("f6x_paths.py", "f6x_protocol.py", "f6x_kernel.py", "f6x_sources.py", "f6x_bindings.py",
                     "f6x_stage_a.py", "f6x_knhanes.py", "f6x_outcomes.py", "f6x_pipeline.py", "f6x_backend.py",
                     "f6x_synthetic.py", "f6x_report.py", "run_f6x.py")

# NHANES 1999 to 2004 files
NHANES_RAW = Path("$BRAN_DATA_HOME/nhanes-uv/raw")
MORTALITY_DIR = NHANES_RAW / "mort"
CDC_BASE = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
CDC_LMF_BASE = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality"
# Cycle letter to (folder, CDC year, SDDSRVYR release, mortality label).
CYCLES_9904 = {"A": ("1999-2000", 1999, 1, "1999_2000"), "B": ("2001-2002", 2001, 2, "2001_2002"),
               "C": ("2003-2004", 2003, 3, "2003_2004")}
FILE_STEMS = {
    "A": {"demo": "DEMO", "cbc": "LAB25", "bio": "LAB18", "smq": "SMQ", "ph": "PH"},
    "B": {"demo": "DEMO_B", "cbc": "L25_B", "bio": "L40_B", "smq": "SMQ_B", "ph": "PH_B"},
    "C": {"demo": "DEMO_C", "cbc": "L25_C", "bio": "L40_C", "smq": "SMQ_C", "ph": "PH_C"},
}
# Bytes on disk on 5 October 2026 for present files, and the CDC Content-Length for the missing PH files.
LISTED_BYTES = {
    "demo_a": 11500560, "cbc_a": 1487520, "bio_a": 2223120, "smq_a": 1733760, "ph_a": 1345920,
    "demo_b": 3273520, "cbc_b": 1671760, "bio_b": 2448480, "smq_b": 2073680, "ph_b": 1512720,
    "demo_c": 3569840, "cbc_c": 1545760, "bio_c": 2074960, "smq_c": 1932320, "ph_c": 1398720,
    "mortality_1999_2000": 487666, "mortality_2001_2002": 540362, "mortality_2003_2004": 495722,
}
MORTALITY_FILE = "NHANES_{label}_MORT_2019_PUBLIC.dat"

# Columns read from each file.
CBC_CODES = ("LBXHCT", "LBXHGB", "LBXMCHSI", "LBXMC", "LBXMCVSI", "LBXPLTSI", "LBXRBCSI", "LBXRDW", "LBXWBCSI")
DEMO_COLUMNS_AB = ("SEQN", "SDDSRVYR", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR", "WTMEC2YR",
                   "WTMEC4YR", "SDMVPSU", "SDMVSTRA", "RIDEXPRG")
DEMO_COLUMNS_C = tuple(c for c in DEMO_COLUMNS_AB if c != "WTMEC4YR")
SMQ_COLUMNS = ("SEQN", "SMQ020", "SMQ040")
PH_COLUMNS = tuple(FP.FASTQX_COLUMNS)  # SEQN, PHAFSTHR, PHAFSTMN, the same names as FASTQX
# Biochemistry column per canonical field. Cycle B holds creatinine and bilirubin under LBD names.
BIO_COLUMNS_E = {"albumin": "LBXSAL", "bilirubin_total": "LBXSTB", "bun": "LBXSBU", "carbon_dioxide_total": "LBXSC3SI",
                 "chloride": "LBXSCLSI", "creatinine": "LBXSCR", "glucose": "LBXSGL", "potassium": "LBXSKSI",
                 "protein_total": "LBXSTP", "sodium": "LBXSNASI"}
BIO_COLUMN_MAP = {"A": dict(BIO_COLUMNS_E),
                  "B": {**BIO_COLUMNS_E, "creatinine": "LBDSCR", "bilirubin_total": "LBDSTB"},
                  "C": dict(BIO_COLUMNS_E)}
BIO_UNITS = {"albumin": "g/dL", "bilirubin_total": "mg/dL", "bun": "mg/dL", "carbon_dioxide_total": "mmol/L",
             "chloride": "mmol/L", "creatinine": "mg/dL", "glucose": "mg/dL", "potassium": "mmol/L",
             "protein_total": "g/dL", "sodium": "mmol/L"}
# Cycle A creatinine standardization (CDC LAB18 documentation, Selvin et al. 2007). Applied once.
CREATININE_CALIBRATION = {"A": (1.013, 0.147), "B": None, "C": None}
# Six-year MEC weight. (column, multiplier) per cycle, the NCHS weighting module rule.
WEIGHT6_RULE = {"A": ("WTMEC4YR", 2.0 / 3.0), "B": ("WTMEC4YR", 2.0 / 3.0), "C": ("WTMEC2YR", 1.0 / 3.0)}
AGE_TOPCODE_RULE_CYCLE = "D"  # RIDAGEYR 85 means 85 or older in 1999 to 2006, the canonical cycle D rule

FILE_KINDS = ("demo", "cbc", "bio", "smq", "ph")
PART_R_KINDS = ("demo", "cbc", "bio", "smq")
PART_H_KINDS = ("ph",)


def file_label(kind: str, letter: str) -> str:
    return f"{kind}_{letter.lower()}"


def file_path(kind: str, letter: str) -> Path:
    return NHANES_RAW / CYCLES_9904[letter][0] / f"{FILE_STEMS[letter][kind]}.xpt"


def file_url(kind: str, letter: str) -> str:
    return f"{CDC_BASE}/{CYCLES_9904[letter][1]}/DataFiles/{FILE_STEMS[letter][kind]}.xpt"


def mortality_label(letter: str) -> str:
    return "mortality_" + CYCLES_9904[letter][3]


def mortality_path(letter: str) -> Path:
    return MORTALITY_DIR / MORTALITY_FILE.format(label=CYCLES_9904[letter][3])


def mortality_url(letter: str) -> str:
    return f"{CDC_LMF_BASE}/{MORTALITY_FILE.format(label=CYCLES_9904[letter][3])}"


def file_columns(kind: str, letter: str) -> tuple:
    if kind == "demo":
        return DEMO_COLUMNS_AB if letter in ("A", "B") else DEMO_COLUMNS_C
    if kind == "cbc":
        return ("SEQN",) + CBC_CODES
    if kind == "bio":
        return ("SEQN",) + tuple(BIO_COLUMN_MAP[letter].values())
    if kind == "smq":
        return SMQ_COLUMNS
    if kind == "ph":
        return PH_COLUMNS
    raise ValueError("dr99_file_kind_unknown")


def required_files(parts) -> list:
    """(label, path, url, columns or None for mortality) for every file the requested parts read."""
    kinds = list(PART_R_KINDS)  # Part H also needs the Part R domain and states
    if "H" in parts:
        kinds += list(PART_H_KINDS)
    out = []
    for letter in CYCLES_9904:
        for kind in kinds:
            out.append((file_label(kind, letter), file_path(kind, letter), file_url(kind, letter),
                        file_columns(kind, letter)))
    for letter in CYCLES_9904:
        out.append((mortality_label(letter), mortality_path(letter), mortality_url(letter), None))
    return out


def missing_files(parts) -> list:
    out = []
    for label, path, url, _ in required_files(parts):
        if not path.is_file():
            out.append({"label": label, "path": str(path), "source_url": url,
                        "bytes_listed": LISTED_BYTES.get(label)})
    return out


# Families, endpoints and reading
ENDPOINTS = {"all_cause": None, "cardiovascular": (1, 5), "heart_disease": (1,), "diabetes": (7,),
             "injury_negative_control": (4,)}
MINIMUM_EVENTS = {"all_cause": 100, "cardiovascular": 50, "heart_disease": 50, "diabetes": 50,
                  "injury_negative_control": 40}
RED = "red_cell_axis"
RAW_RED = "raw_red_cell_axis"
DIST = "bran_reference_distance"
RAW_DIST = "raw_reference_distance"

# Member code to (part, exposure, endpoint, model, reported column, discovery reference key).
PRIMARY = {
    "P1": ("R", RED, "all_cause", "base", RED, "d2r_all_cause_base"),
    "P2": ("H", DIST, "all_cause", "base", DIST, "f6x_distance_all_cause_base"),
}
SECONDARY = {
    "S1": ("R", RED, "cardiovascular", "base", RED, "d2r_cardiovascular_base"),
    "S2": ("R", RED, "heart_disease", "base", RED, "f6x_ucod001_base"),
    "S3": ("R", RED, "diabetes", "base", RED, "f6x_ucod007_base"),
    "S4": ("R", RED, "heart_disease", "base_plus_raw_labs", RED, "f6x_ucod001_base_plus_raw_labs"),
    "S5": ("H", DIST, "cardiovascular", "base", DIST, "f6x_distance_cardiovascular_base"),
    "S6": ("H", DIST, "all_cause", "base_plus_raw_labs", DIST, "f6x_distance_all_cause_base_plus_raw_labs"),
    "S7": ("H", DIST, "all_cause", "bran_and_raw_comparator_base", DIST, "f6x_distance_all_cause_beside_raw"),
    "S8": ("H", DIST, "cardiovascular", "bran_and_raw_comparator_base", DIST,
           "f6x_distance_cardiovascular_beside_raw"),
}
# Discovery side of 1 for each member, fixed in REPLICATION_PROTOCOL.md section 9. Execute mode checks that the
# bound reference estimates sit on these sides.
EXPECTED_SIDE = {"P1": "below", "P2": "above", "S1": "below", "S2": "below", "S3": "below", "S4": "below",
                 "S5": "above", "S6": "above", "S7": "above", "S8": "above"}
STATEMENTS = {
    "red_cell_axis_tracks_death_in_unseen_era": ("P1",),
    "distance_tracks_death_in_unseen_era": ("P2",),
    "distance_beyond_raw_labs_in_unseen_era": ("P2", "S6", "S7"),
    "red_cell_heart_disease_beyond_raw_labs_in_unseen_era": ("S2", "S4"),
}

UNIT_RATIO_RANGE = (2.0 / 3.0, 1.5)
TRUNCATION_MONTHS = 120
MINIMUM_DOMAIN = 200

PARAMETERS = {
    "analysis": "death_replication_nhanes_1999_2004",
    "protocol_document": "REPLICATION_PROTOCOL.md",
    "cohort": COHORT,
    "bindings": {
        "d2r_attempt3": {"aggregate_sha256": D2R_ATTEMPT3_AGGREGATE_SHA256,
                         "protocol_sha256": D2R_ATTEMPT3_PROTOCOL_SHA256,
                         "frozen_direction_sha256": D2R_ATTEMPT3_FROZEN_SHA256,
                         "raw_comparator_direction_sha256": D2R_ATTEMPT3_RAW_SHA256},
        "f6x_attempt1": {"aggregate_sha256": F6X_ATTEMPT1_AGGREGATE_SHA256,
                         "protocol_sha256": F6X_ATTEMPT1_PROTOCOL_SHA256},
        "f6x_attempt2": {"aggregate_sha256": F6X_ATTEMPT2_AGGREGATE_SHA256,
                         "protocol_sha256": F6X_ATTEMPT2_PROTOCOL_SHA256,
                         "imported_code": list(F6X_IMPORTED_CODE)},
        "knhanes_modalities_attempt1": {"aggregate_sha256": KNM_ATTEMPT1_AGGREGATE_SHA256,
                                        "protocol_sha256": KNM_ATTEMPT1_PROTOCOL_SHA256},
    },
    "reader": {
        "cycles": {k: {"folder": v[0], "release": v[2], "files": FILE_STEMS[k]} for k, v in CYCLES_9904.items()},
        "cbc_codes": list(CBC_CODES),
        "cbc_units": "canonical units of later cycles, checked by gate U1 against cycle C",
        "biochemistry_columns": {k: dict(v) for k, v in BIO_COLUMN_MAP.items()},
        "biochemistry_units": dict(BIO_UNITS),
        "alt_ast": "deferred, as in every NHANES route of the project",
        "creatinine_calibration": {"A": "1.013 times LBXSCR plus 0.147 mg/dL, applied once (CDC LAB18 documentation, "
                                        "Selvin et al. 2007, doi 10.1053/j.ajkd.2007.08.020)",
                                   "B": "LBDSCR as released, no correction", "C": "LBXSCR as released, no correction"},
        "glucose": "LBXSGL in the 19-field route, as D2R. Route K13 shows it only after a food fast of at least "
                   "8 hours (PHAFSTHR plus PHAFSTMN over 60)",
        "age": "RIDAGEYR 0 to 84 reported, 85 means 85 or older, canonical decoder with the cycle D rule",
        "weight_six_year": {"A": "2/3 WTMEC4YR", "B": "2/3 WTMEC4YR", "C": "1/3 WTMEC2YR"},
        "design": "SDMVSTRA and SDMVPSU from each DEMO file, strata disjoint across cycles, full positive-weight design",
        "anchor": "at least two observed blood count values",
        "population_part_r": "typed age lower bound at least 40, positive weight, design row, 19-field state available",
        "population_part_h": "exact age 40 to 79, RIDEXPRG not 1, positive weight, design row, inside the Part R domain",
        "mortality": "NCHS 2019 public-use linked mortality files, ELIGSTAT 1, PERMTH_EXM months, UCOD_LEADING",
        "unit_concordance_gate_u1": {"statistic": "weighted median of each of 19 fields in cycle A and in cycle B over "
                                                  "cycle C, age-eligible positive-weight participants",
                                     "ratio_range": list(UNIT_RATIO_RANGE)},
    },
    "part_r": {"exposure": "D2R attempt 3 frozen red-cell axis, recomputed by f6x_stage_a.freeze_pair1, both hashes "
                           "equal attempt 3", "replay": "attempt 3 Stage B projection summary reproduced exactly",
               "standardisation": "survey-weighted mean and SD in the 1999 to 2004 Part R domain",
               "raw_comparator": "D2R raw 19-lab comparator axis",
               "spread_gate": {"sd_ratio_range": [0.5, 2.0], "max_fraction_outside_aireadi_central98": 0.10}},
    "part_h": {"exposure": "frozen KNHANES 2022 distance from health, route K13",
               "replay_h0": ["knhanes_transform", "transport_t1", "route_k13", "transport_t2.part_d_40_79",
                             "transport_gates_passed.D"],
               "standardisation": "survey-weighted mean and SD in the 1999 to 2004 Part H domain",
               "raw_comparator": "frozen KNHANES raw-laboratory distance",
               "t2_sd_ratio_range": [0.5, 2.0], "t1_required": True},
    "minimum_domain": MINIMUM_DOMAIN,
    "endpoints": {k: (list(v) if v else "any death") for k, v in ENDPOINTS.items()},
    "minimum_events": dict(MINIMUM_EVENTS),
    "models": {"R": ["base", "base_plus_raw_labs", "raw_comparator_base", "bran_and_raw_comparator_base"],
               "H": ["base", "base_plus_raw_labs", "raw_comparator_base", "bran_and_raw_comparator_base",
                     "bran_and_red_cell_axis_base"]},
    "cox": "D2R base Cox model, age spline, top code, female, RIDRETH1, smoking, education, PIR, sparse-cell rule, "
           "baseline strata by cycle, Taylor design variance on cycles A to C",
    "primary_family": {k: list(v[:5]) for k, v in PRIMARY.items()},
    "secondary_family": {k: list(v[:5]) for k, v in SECONDARY.items()},
    "expected_discovery_side": dict(EXPECTED_SIDE),
    "reading": {"replicated": "Holm p below 0.05 and estimate on the discovery side",
                "contradicted": "Holm p below 0.05 on the other side",
                "statements": {k: list(v) for k, v in STATEMENTS.items()}},
    "description": ["injury negative control", "heart disease and diabetes for distance",
                    f"follow-up truncated at {TRUNCATION_MONTHS} months for P1 and P2",
                    "cycles B and C only for P1 and P2 with half WTMEC2YR weights and their own design",
                    "raw comparators for every endpoint", "loadings, U1 ratios, glucose-shown fraction, person-years",
                    "difference from discovery log hazard ratio with an independent-samples z"],
    "disclosure": {"count_rule": "counts below 20 suppressed, other counts floored to a multiple of 20",
                   "outputs": ["protocol.json", "aggregate.json", "report.md"]},
    "placeholders": ["outcome-trained flexible ceiling", "Phenotypic Age in 1999 to 2004 (CRP files)",
                     "paired retina and blood cohort with outcomes"],
}
