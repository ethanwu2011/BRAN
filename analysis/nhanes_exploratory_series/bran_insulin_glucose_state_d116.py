"""BRAN states and matched raw inputs for D116, with glucose removed from blood inputs.

build takes the D116 OGTT and insulin source arrays, removes glucose from the 21
laboratory fields, infers the 192-dimensional state with the given model, and returns
the states, the 43 raw clinical inputs and the subject and survey design fields used by
the effect step.
"""

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

import bran_nhanes_fatigue_state_d50 as state_api
import bran_ogtt_insulin_source_d116 as source
import run_bran_task_balance_d103 as model_interface
from bran_nhanes_joint_labs_v1 import FIELDS


ERROR = "bran_insulin_glucose_state_d116_invalid"
SCHEMA = "bran-insulin-glucose-state-d116-v1"
GLUCOSE_INDEX = 17
SUBJECT_FIELDS = (
    "age_years", "female", "race", "education", "pir", "smoking",
    "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2", "ogtt_mg_dl",
    "fasting_insulin_uU_ml", "food_fast_minutes", "challenge_draw_minutes",
    "cycle", "weights", "roster_index",
)
ROSTER_FIELDS = (
    "roster_cycle", "roster_weight", "roster_stratum", "roster_psu",
)


def require(value):
    if not bool(value):
        raise ValueError(ERROR) from None


def readonly(value, dtype=None):
    a = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    require(a.dtype.kind != "O")
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, repr=False)
class PrivateStatePass:
    selected: np.ndarray
    encoder_inputs: object
    state_result: object
    effect_inputs: object

    def __repr__(self):
        return "<D116 private state pass withheld>"

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def build(private, model, transform, transform_sha256, *, infer_fn=None):
    """Build state and effect inputs for the eligible rows.

    Only the laboratory values, with glucose removed, and age are passed to the encoder.
    """
    try:
        source.validate_private(private)
        require(private.combined_support is True)
        require(FIELDS[GLUCOSE_INDEX] == "glucose")
        fields = source.effect_arrays(private)
        selected = np.flatnonzero(fields["eligible"])
        n = len(selected)
        require(all(np.count_nonzero(fields["cycle"][selected] == c) >= 200
                    for c in (1, 2)))
        values = np.array(fields["values21"][selected], dtype=np.float64, copy=True)
        observed = np.array(fields["observed21"][selected], dtype=bool, copy=True)
        observed[:, GLUCOSE_INDEX] = False
        values[~observed] = np.nan
        require(np.isfinite(values[observed]).all())
        encoder = {
            "field_names": FIELDS, "values": readonly(values),
            "observed": readonly(observed),
            **{key: readonly(fields[key][selected], np.int64 if key == "age_kind"
                             else np.float64)
               for key in ("age_value", "age_lower", "age_upper", "age_kind")},
        }
        infer_fn = state_api.infer if infer_fn is None else infer_fn
        result = infer_fn(encoder, model, transform, transform_sha256)
        state = np.asarray(result.state192)
        available = np.asarray(result.available)
        require(state.shape == (n, 192) and state.dtype.kind == "f"
                and available.shape == (n,) and available.dtype == np.dtype(bool))
        raw, raw_observed = model_interface._raw43(result, transform)
        # Rows with an unavailable or nonfinite state are flagged, not dropped.
        common_available = available & np.isfinite(state).all(axis=1)
        effects = {
            key: readonly(fields[key][selected]) for key in SUBJECT_FIELDS
        }
        effects.update({key: readonly(fields[key]) for key in ROSTER_FIELDS})
        effects.update({
            "state192": readonly(state, np.float64),
            "state_available": readonly(common_available, bool),
            "raw43_values": readonly(raw, np.float64),
            "raw43_observed": readonly(raw_observed, bool),
            "observed21": readonly(observed, bool),
            "eligible": readonly(np.ones(n, dtype=bool)),
            "source_supported": True,
        })
        idx = effects["roster_index"]
        require(np.array_equal(effects["cycle"], effects["roster_cycle"][idx])
                and np.array_equal(effects["weights"], effects["roster_weight"][idx]))
        return PrivateStatePass(
            readonly(selected, np.int64), MappingProxyType(encoder),
            result, MappingProxyType(effects))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def private_equal(left, right):
    return (type(left) is PrivateStatePass and type(right) is PrivateStatePass
            and model_interface._exact(left, right))
