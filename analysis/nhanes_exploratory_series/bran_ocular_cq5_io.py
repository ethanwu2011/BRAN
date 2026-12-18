"""Same-visit photopic acuity for the CQ5 characterization within recorded cataract history."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math

import numpy as np

import bran_community_function_support_v1 as visits
import bran_vision_logmar_preflight_io_v2 as vision

ERROR = "ocular_cq5_source_contract_failed"
FIELDS = ("photopic_logmar_od", "photopic_logmar_os")
CONCEPTS = {vision.old.VISION[name][0]: (j, vision.old.VISION[name][1])
            for j, name in enumerate(FIELDS)}
TARGET = "bilateral_photopic_logmar_mean"
SECONDARY = ("photopic_logmar_od", "photopic_logmar_os")
DIAGNOSIS = "mhoccur_crt"
MINIMUM_TOTAL = 100
MINIMUM_PER_FOLD = 20


def require(ok):
    if not ok:
        raise ValueError(ERROR) from None


@dataclass(frozen=True, repr=False)
class PrivateAcuity:
    target: np.ndarray
    observed: np.ndarray
    right: np.ndarray
    left: np.ndarray

    def targets(self):
        return {TARGET: self.target, SECONDARY[0]: self.right, SECONDARY[1]: self.left}

    def __repr__(self):
        return "<PrivateOcularCQ5Acuity>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def parse(handle, index_visits, ids):
    """Accept only paired recorded scores on each canonical linked index visit."""
    try:
        require(type(ids) is tuple and ids and len(ids) == len(set(ids)))
        lookup = {person: i for i, person in enumerate(ids)}
        linked = {}
        for item in index_visits:
            require(type(item) is tuple and len(item) == 3)
            person, day, visit = item
            require(person in lookup and person not in linked and type(visit) is str and bool(visit))
            linked[person] = (lookup[person], visits._day(day), visit)
        columns = (*vision.old.COLUMNS, "operator_concept_id")
        reader = visits._reader(handle, columns)
        seen, invalid = {}, set()
        for count, row in enumerate(reader, 1):
            require(count <= 10_000_000 and None not in row)
            person = linked.get(row["person_id"])
            field = CONCEPTS.get(row["measurement_concept_id"])
            if person is None or field is None:
                continue
            require(all(type(row[name]) is str for name in columns))
            i, day, visit = person
            if row["measurement_date"] != day or row["visit_occurrence_id"] != visit:
                continue
            j, title = field
            key = (i, j)
            try:
                value = float(row["value_as_number"])
                stamp = row["measurement_datetime"]
                source = row["measurement_source_value"].strip()
                valid = (
                    math.isfinite(value)
                    and (source == title or vision.prefixed_exact(source, title))
                    and (not stamp or datetime.fromisoformat(stamp).date().isoformat() == day)
                    and row["unit_concept_id"].strip() in {"", "0"}
                    and row["unit_source_value"].strip().lower() in {"", "logmar"}
                    and row["operator_concept_id"].strip() in {"", "0"}
                )
                signature = (value, stamp)
                if not valid or (key in seen and seen[key] != signature):
                    invalid.add(key)
                else:
                    seen[key] = signature
            except (ValueError, TypeError, OverflowError):
                invalid.add(key)
        values = np.zeros((len(ids), 2), dtype=float)
        observed = np.zeros((len(ids), 2), dtype=bool)
        for key in seen.keys() - invalid:
            values[key], observed[key] = seen[key][0], True
        paired = observed.all(axis=1)
        target = np.where(paired, values.mean(axis=1), np.nan)
        right = np.where(paired, values[:, 0], np.nan)
        left = np.where(paired, values[:, 1], np.nan)
        for array in (target, paired, right, left):
            array.setflags(write=False)
        return PrivateAcuity(target, paired, right, left)
    except Exception:
        raise ValueError(ERROR) from None


def support(acuity, cataract, folds):
    """Return only fixed Boolean eligibility flags."""
    require(type(acuity) is PrivateAcuity)
    require(type(cataract) is np.ndarray and cataract.dtype == np.dtype(bool))
    require(type(folds) is np.ndarray and folds.dtype.kind in "iu")
    require(cataract.shape == folds.shape == acuity.observed.shape)
    require(set(folds.tolist()) == set(range(5)))
    eligible = cataract & acuity.observed
    return {
        "total_at_least_100": bool(eligible.sum() >= MINIMUM_TOTAL),
        "each_fold_at_least_20": bool(all((eligible & (folds == fold)).sum() >= MINIMUM_PER_FOLD
                                          for fold in range(5))),
    }
