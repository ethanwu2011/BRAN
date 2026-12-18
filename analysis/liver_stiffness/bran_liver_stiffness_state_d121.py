"""D121 full-state inference with outcomes kept outside the encoder."""

from dataclasses import dataclass
from types import MappingProxyType
import numpy as np

import bran_liver_stiffness_source_d121 as source
import bran_nhanes_fatigue_state_d50 as state_api
import run_bran_task_balance_d103 as model_api
from bran_nhanes_joint_labs_v1 import FIELDS

ERROR = 'bran_liver_stiffness_state_d121_invalid'


def require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def readonly(value, dtype=None):
    a = np.ascontiguousarray(np.array(value, dtype=dtype, copy=True))
    require(a.dtype.kind != 'O')
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, repr=False)
class PrivateState:
    encoder_inputs: object
    state_result: object
    effect_inputs: object

    def __repr__(self):
        return '<D121 private state withheld>'

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def build(private, model, transform, transform_sha256, *, infer=None, raw=None):
    try:
        require(source.validate_private(private))
        require(private.support['primary'] is True)
        a = private.arrays
        selected = np.flatnonzero(a['eligible'])
        n = len(a['eligible'])
        values = np.array(a['values21'][selected], dtype=np.float64, copy=True)
        observed = np.array(a['observed21'][selected], dtype=bool, copy=True)
        values[~observed] = np.nan
        require(values.shape == observed.shape == (len(selected), 21)
                and np.isfinite(values[observed]).all())
        age = a['age_years'][selected]
        encoder = {'field_names': FIELDS, 'values': readonly(values),
                   'observed': readonly(observed), 'age_value': readonly(age),
                   'age_lower': readonly(np.zeros(len(selected))),
                   'age_upper': readonly(np.zeros(len(selected))),
                   'age_kind': readonly(np.zeros(len(selected)), np.int64)}
        result = (state_api.infer if infer is None else infer)(
            encoder, model, transform, transform_sha256)
        state = np.asarray(result.state192)
        available = np.asarray(result.available)
        require(state.shape == (len(selected), 192) and state.dtype.kind == 'f'
                and available.shape == (len(selected),) and available.dtype.kind == 'b'
                and available.all() and np.isfinite(state).all())
        raw_values, raw_mask = (model_api._raw43 if raw is None else raw)(result, transform)
        require(raw_values.shape == raw_mask.shape == (len(selected), 43)
                and raw_mask.dtype.kind == 'b' and np.isfinite(raw_values).all()
                and np.all(raw_values[~raw_mask] == 0))
        full_state = np.full((n, 192), np.nan, dtype=np.float64)
        full_raw = np.full((n, 86), np.nan, dtype=np.float64)
        full_state[selected] = state
        full_raw[selected] = np.column_stack((raw_values, raw_mask.astype(float)))
        effect_inputs = {key: value for key, value in a.items() if key != 'values21'}
        effect_inputs.update({'state192': readonly(full_state), 'raw86': readonly(full_raw)})
        return PrivateState(MappingProxyType(encoder), result,
                            MappingProxyType(effect_inputs))
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def exact_private_equal(left, right):
    if type(left) is not PrivateState or type(right) is not PrivateState:
        return False
    return bool(model_api._exact(left.encoder_inputs, right.encoder_inputs)
                and state_api.private_equal(left.state_result, right.state_result)
                and model_api._exact(left.effect_inputs, right.effect_inputs))
