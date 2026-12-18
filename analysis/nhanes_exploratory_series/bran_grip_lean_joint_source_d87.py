"""D87 join of the existing D79 grip and D81 lean-mass source projections."""

from dataclasses import dataclass, fields

import numpy as np

import bran_fatigue_grip_source_d79 as grip_source
import bran_fatigue_lean_source_d81 as lean_source
from run_bran_fatigue_lean_source_d81 import PrivatePass

ERROR = 'bran_grip_lean_joint_source_d87_invalid'
SCHEMA = 'bran-grip-lean-joint-source-d87-v1'
MIN_CYCLE_PEOPLE = 200
MIN_PER_FATIGUE_LEVEL = 20
SHARED = ('seqn', 'cycle_index', 'dpq_items', 'target', 'companion', 'height_cm',
          'bmi_kg_m2', 'pregnancy_code', 'source_weight', 'design_index',
          'roster_seqn', 'roster_weight', 'roster_stratum', 'roster_psu', 'roster_cycle')
ROSTER = ('roster_seqn', 'roster_weight', 'roster_stratum', 'roster_psu', 'roster_cycle')


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


def _same(a, b):
    return (type(a) is np.ndarray and type(b) is np.ndarray and a.shape == b.shape
            and a.dtype == b.dtype and a.tobytes(order='C') == b.tobytes(order='C'))


def _readonly(value):
    array = np.asarray(value)
    return np.frombuffer(array.tobytes(order='C'), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True, slots=True, repr=False)
class PrivateGripLeanJointD87:
    seqn: np.ndarray
    cycle_index: np.ndarray
    age_years: np.ndarray
    female: np.ndarray
    hemoglobin: np.ndarray
    dpq_items: np.ndarray
    target: np.ndarray
    companion: np.ndarray
    height_cm: np.ndarray
    bmi_kg_m2: np.ndarray
    pregnancy_code: np.ndarray
    grip_kg: np.ndarray
    grip_status: np.ndarray
    alm_kg: np.ndarray
    scan_status: np.ndarray
    tissue_validity: np.ndarray
    limb_lean_g: np.ndarray
    joint_eligible: np.ndarray
    source_weight: np.ndarray
    design_index: np.ndarray
    roster_seqn: np.ndarray
    roster_weight: np.ndarray
    roster_stratum: np.ndarray
    roster_psu: np.ndarray
    roster_cycle: np.ndarray

    def __repr__(self):
        return '<PrivateGripLeanJointD87 withheld>'

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def private_equal(left, right):
    require(type(left) is type(right) is PrivateGripLeanJointD87)
    return all(_same(getattr(left, field.name), getattr(right, field.name))
               for field in fields(PrivateGripLeanJointD87))


def validate_report(report):
    require(type(report) is dict and set(report) == {'schema', 'status', 'combined_support',
        'patient_content_emitted', 'model_or_effect_performed', 'same_day_claimed',
        'unknown_pregnancy_called_nonpregnant'})
    require(report['schema'] == SCHEMA and type(report['combined_support']) is bool
            and report['status'] == ('supported_source_only' if report['combined_support']
                                     else 'unsupported_source')
            and report['patient_content_emitted'] is False
            and report['model_or_effect_performed'] is False
            and report['same_day_claimed'] is False
            and report['unknown_pregnancy_called_nonpregnant'] is False)


def _validate_pair(source_pass):
    require(type(source_pass) is PrivatePass)
    grip, frame, lean = source_pass.legacy, source_pass.frame, source_pass.lean
    require(type(grip) is grip_source.PrivateFatigueGripD79
            and type(lean) is lean_source.PrivateFatigueLeanD81)
    require(getattr(frame, 'name', None) == 'nhanes_2011_2014_d79'
            and tuple(getattr(frame, 'cycle_labels', ())) == grip_source.EXPECTED_CYCLE_LABELS)
    for name in SHARED:
        require(_same(getattr(grip, name), getattr(lean, name)))
    n = len(grip.seqn)
    require(n > 0 and all(np.asarray(getattr(frame, name)).shape == (n,) for name in
            ('seqn', 'cycle_index', 'weight', 'design_index', 'age_value', 'age_kind', 'female')))
    require(np.asarray(frame.values21).shape == np.asarray(frame.observed21).shape ==
            (n, len(grip_source.FIELDS)) and np.asarray(frame.observed21).dtype == np.bool_)
    require(np.all(np.count_nonzero(frame.observed21[:, :len(lean_source.CBC_FIELDS)], axis=1) >= 2))
    for private_name, frame_name in (('seqn', 'seqn'), ('cycle_index', 'cycle_index'),
                                     ('source_weight', 'weight'), ('design_index', 'design_index'),
                                     ('age_years', 'age_value'), ('female', 'female')):
        left = np.asarray(getattr(lean, private_name))
        right = np.asarray(getattr(frame, frame_name))
        require(left.shape == right.shape and np.array_equal(left, right, equal_nan=True))
    hb = np.where(frame.observed21[:, grip_source.HEMOGLOBIN_INDEX],
                  frame.values21[:, grip_source.HEMOGLOBIN_INDEX], np.nan)
    require(np.array_equal(lean.hemoglobin, hb, equal_nan=True))
    require(grip.eligible.shape == lean.eligible.shape == (n,)
            and grip.eligible.dtype == lean.eligible.dtype == np.bool_
            and len(set(zip(grip.cycle_index.tolist(), grip.seqn.tolist()))) == n
            and np.isin(grip.cycle_index, (1, 2)).all())
    r = len(grip.roster_seqn)
    require(r > 0 and all(getattr(grip, name).shape == (r,) for name in ROSTER)
            and np.array_equal(grip.roster_stratum, frame.design_stratum)
            and np.array_equal(grip.roster_psu, frame.design_psu)
            and np.isin(grip.roster_cycle, (1, 2)).all()
            and np.all(grip.roster_seqn > 0) and np.all(grip.roster_stratum > 0)
            and np.all(grip.roster_psu > 0) and np.isfinite(grip.roster_weight).all()
            and np.all(grip.roster_weight > 0)
            and len(set(zip(grip.roster_cycle.tolist(), grip.roster_seqn.tolist()))) == r)
    index = grip.design_index
    require(index.shape == (n,) and index.dtype.kind in 'iu'
            and np.all((index >= -1) & (index < r)))
    assigned = index >= 0
    require(len(set(index[assigned].tolist())) == int(assigned.sum())
            and np.array_equal(grip.roster_seqn[index[assigned]], grip.seqn[assigned])
            and np.array_equal(grip.roster_cycle[index[assigned]], grip.cycle_index[assigned])
            and np.array_equal(grip.roster_weight[index[assigned]], grip.source_weight[assigned]))
    return grip, frame, lean


def _validate_joint(grip, frame, lean, joint):
    if not np.any(joint):
        return
    require(np.all(frame.age_kind[joint] == 0)
            and np.isfinite(lean.age_years[joint]).all()
            and np.all((lean.age_years[joint] >= 40) & (lean.age_years[joint] <= 59))
            and np.all(lean.pregnancy_code[joint] != 1)
            and np.isin(lean.dpq_items[joint], (0, 1, 2, 3)).all()
            and np.isin(lean.target[joint], (0, 1, 2, 3)).all()
            and np.isfinite(lean.hemoglobin[joint]).all()
            and np.all(lean.hemoglobin[joint] > 0)
            and np.isfinite(lean.bmi_kg_m2[joint]).all()
            and np.all(lean.bmi_kg_m2[joint] > 0)
            and np.isfinite(lean.height_cm[joint]).all()
            and np.all(lean.height_cm[joint] > 0)
            and np.isfinite(lean.source_weight[joint]).all()
            and np.all(lean.source_weight[joint] > 0)
            and np.all(lean.design_index[joint] >= 0)
            and np.all(grip.grip_status[joint] == 1)
            and np.isfinite(grip.grip_kg[joint]).all()
            and np.all(grip.grip_kg[joint] > 0)
            and np.all(lean.scan_status[joint] == 1)
            and lean.tissue_validity.shape == lean.limb_lean_g.shape == (len(joint), 4)
            and np.all(lean.tissue_validity[joint] == 0)
            and np.isfinite(lean.limb_lean_g[joint]).all()
            and np.all(lean.limb_lean_g[joint] > 0)
            and np.isfinite(lean.alm_kg[joint]).all()
            and np.all(lean.alm_kg[joint] > 0)
            and np.array_equal(lean.alm_kg[joint],
                               np.sum(lean.limb_lean_g[joint], axis=1) / 1000))


def build(source_pass):
    """Return one combined support flag and one non-serializable private joint object."""
    try:
        grip, frame, lean = _validate_pair(source_pass)
        joint = np.asarray(grip.eligible & lean.eligible, dtype=np.bool_)
        _validate_joint(grip, frame, lean, joint)
        support = True
        for cycle in (1, 2):
            selected = joint & (grip.cycle_index == cycle)
            support &= int(np.count_nonzero(selected)) >= MIN_CYCLE_PEOPLE
            support &= all(int(np.count_nonzero(selected & (grip.target == level))) >=
                           MIN_PER_FATIGUE_LEVEL for level in range(4))
            roster = grip.roster_cycle == cycle
            support &= bool(np.any(roster))
            for stratum in np.unique(grip.roster_stratum[roster]):
                support &= len(np.unique(grip.roster_psu[roster &
                    (grip.roster_stratum == stratum)])) >= 2
        private = PrivateGripLeanJointD87(
            _readonly(grip.seqn), _readonly(grip.cycle_index), _readonly(lean.age_years),
            _readonly(lean.female), _readonly(lean.hemoglobin), _readonly(grip.dpq_items),
            _readonly(grip.target), _readonly(grip.companion), _readonly(grip.height_cm),
            _readonly(grip.bmi_kg_m2), _readonly(grip.pregnancy_code),
            _readonly(grip.grip_kg), _readonly(grip.grip_status), _readonly(lean.alm_kg),
            _readonly(lean.scan_status), _readonly(lean.tissue_validity),
            _readonly(lean.limb_lean_g), _readonly(joint), _readonly(grip.source_weight),
            _readonly(grip.design_index), _readonly(grip.roster_seqn),
            _readonly(grip.roster_weight), _readonly(grip.roster_stratum),
            _readonly(grip.roster_psu), _readonly(grip.roster_cycle))
        report = {'schema': SCHEMA, 'status': 'supported_source_only' if support else 'unsupported_source',
                  'combined_support': bool(support), 'patient_content_emitted': False,
                  'model_or_effect_performed': False, 'same_day_claimed': False,
                  'unknown_pregnancy_called_nonpregnant': False}
        validate_report(report)
        return report, private
    except (MemoryError, KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None
