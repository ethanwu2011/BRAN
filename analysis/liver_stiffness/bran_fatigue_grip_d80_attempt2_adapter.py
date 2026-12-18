"""D80 attempt 2 correction for the ordered 43-field raw clinical view."""

from __future__ import annotations

from bran_knhanes_input_kernel_v1 import (
    ADMITTED_CANONICAL_INDICES, ADMITTED_CANONICAL_NAMES, CANONICAL_NAMES,
)


ERROR = "bran_fatigue_grip_d80_attempt2_raw_index_invalid"
EXPECTED_NAMES = (
    "a_g_ratio", "albumin", "alkaline_phosphatase", "alt_got", "ast_got",
    "bilirubin_total", "bun", "buncreatinineratio", "carbon_dioxide_total",
    "chloride", "creatinine", "crp_hs", "globulin_total", "glucose", "hba1c",
    "hct", "hdl_cholesterol", "hemoglobin", "ldl_cholesterol", "mch",
    "mchc", "mcv", "nt_probnp", "plt", "potassium", "protein_total",
    "rbc", "rdw", "sodium", "total_cholesterol", "triglycerides",
    "troponin_t", "wbc", "vit_bmi_vsorres", "vit_diabp_vsorres",
    "vit_height_vsorres", "vit_hip_vsorres", "vit_pulse_vsorres",
    "vit_pulse_vsorres_2", "vit_sysbp_vsorres", "vit_waist_vsorres",
    "vit_weight_vsorres", "vit_whr_vsorres",
)


def admitted_indices() -> tuple[int, ...]:
    """Return NumPy-safe indices in the original canonical feature order."""
    indices = tuple(sorted(ADMITTED_CANONICAL_INDICES))
    names = tuple(CANONICAL_NAMES[index] for index in indices)
    if not (type(ADMITTED_CANONICAL_INDICES) is frozenset
            and len(indices) == len(EXPECTED_NAMES) == 43
            and tuple(ADMITTED_CANONICAL_INDICES) == indices
            and len(set(indices)) == 43
            and all(type(index) is int and 0 <= index < len(CANONICAL_NAMES)
                    for index in indices)
            and names == EXPECTED_NAMES
            and set(names) == set(ADMITTED_CANONICAL_NAMES)):
        raise ValueError(ERROR) from None
    return indices
