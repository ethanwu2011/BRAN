"""Build the D117 arrays for recorded contrast sensitivity in AI-READI.

project_source reads the participant, visit and measurement tables from file handles
passed in by the caller and combines them with the clinical, retinal, age and fold
arrays. The target is the mean log contrast sensitivity of the two eyes, kept when each
eye's score agrees with its final letter and miss count and both are in range.
Photopic LogMAR acuity in both eyes is also required. verify_target_erasure checks that
no contrast or acuity field reaches the clinical inputs. The module loads no model and
writes no files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

import bran_community_exam_cf1c as exam_kernel
import bran_community_function_support_v1 as visit_kernel
import bran_ocular_cq5_io as acuity_kernel
import bran_photopic_contrast_pc1 as photopic_exam_kernel
import bran_vision_logmar_preflight_io_v2 as vision_kernel


ERROR = "recorded_contrast_source_d117_failed"
CLINICAL_WIDTH = 59
CONTINUOUS_WIDTH = 48
ELIGIBLE_CLINICAL_WIDTH = 43
RETINAL_WIDTH = 384
HISTORY_WIDTH = 4
DISCOVERY_FOLDS = (0, 1, 2, 3)
EVALUATION_FOLD = 4
CONTEXT_NAMES = (
    "hba1c",
    "glucose",
    "vit_bmi_vsorres",
    "vit_sysbp_vsorres",
    "vit_diabp_vsorres",
)
HISTORY_NAMES = (
    "mhoccur_glc",
    "mhoccur_amd",
    "mhoccur_crt",
    "mhoccur_ded",
)
SOURCE_FLOORS = {"total": 100, "discovery": 80, "evaluation": 50}


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _numeric_vector(value: Any, size: int) -> np.ndarray:
    raw = np.asarray(value)
    require(raw.ndim == 1 and raw.shape == (size,) and raw.dtype.kind in "fiu")
    return np.asarray(raw, dtype=np.float64).copy()


def _numeric_matrix(value: Any, shape: tuple[int, int]) -> np.ndarray:
    raw = np.asarray(value)
    require(raw.ndim == 2 and raw.shape == shape and raw.dtype.kind in "fiu")
    return np.asarray(raw, dtype=np.float64).copy()


def _boolean_vector(value: Any, size: int) -> np.ndarray:
    require(type(value) is np.ndarray and value.dtype == np.dtype(bool) and value.shape == (size,))
    return np.array(value, dtype=bool, copy=True)


def _boolean_matrix(value: Any, shape: tuple[int, int]) -> np.ndarray:
    require(type(value) is np.ndarray and value.dtype == np.dtype(bool) and value.shape == shape)
    return np.array(value, dtype=bool, copy=True)


def _readonly(*arrays: np.ndarray) -> None:
    for array in arrays:
        array.setflags(write=False)


def _feature_indices(value: Any) -> tuple[int, ...]:
    require(type(value) in (tuple, list) and len(value) == ELIGIBLE_CLINICAL_WIDTH)
    require(all(isinstance(i, (int, np.integer)) and not isinstance(i, (bool, np.bool_)) for i in value))
    result = tuple(int(i) for i in value)
    require(len(set(result)) == ELIGIBLE_CLINICAL_WIDTH)
    require(all(0 <= i < CONTINUOUS_WIDTH for i in result))
    require(result == tuple(sorted(result)))
    return result


def _metadata_names(clinical_names: Any, endpoint_names: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    require(type(clinical_names) is tuple and len(clinical_names) == CLINICAL_WIDTH)
    require(all(type(name) is str and name for name in clinical_names))
    require(len(set(clinical_names)) == CLINICAL_WIDTH)
    require(type(endpoint_names) is tuple and len(endpoint_names) == 26)
    require(all(type(name) is str and name for name in endpoint_names))
    require(len(set(endpoint_names)) == 26)
    return clinical_names, endpoint_names


def _target_tokens() -> tuple[str, ...]:
    """Return every known label for the contrast and acuity fields.

    This includes aliases, component fields and completion checkboxes.
    """
    tokens = [*exam_kernel.ALIASES.values()]
    tokens.extend(
        (
            "mlcscmpyn",
            "plcscmpyn",
            "msscmpyn",
            "plcsodlog",
            "plcsoslog",
            "plcsodfcl",
            "plcsosfcl",
            "plcsodmiss",
            "plcsosmiss",
            "viaodpscore",
            "viaodplog",
            "viaodpsf",
            "viaospscore",
            "viaosplog",
            "viaospsf",
        )
    )
    for field, spec in exam_kernel.prior.FIELDS.items():
        tokens.extend((spec[0], spec[1], exam_kernel.ALIASES[field] + ", " + spec[1]))
    for spec in photopic_exam_kernel.FIELDS.values():
        tokens.extend((spec[0], spec[1], spec[2], spec[2] + ", " + spec[1]))
    for concept, (_, title) in acuity_kernel.CONCEPTS.items():
        tokens.extend((concept, title))
    return tuple(dict.fromkeys(tokens))


def _target_concept_ids() -> frozenset[str]:
    ids = {spec[0] for spec in exam_kernel.prior.FIELDS.values()}
    ids.update(spec[0] for spec in photopic_exam_kernel.FIELDS.values())
    ids.update(acuity_kernel.CONCEPTS)
    return frozenset(ids)


def _target_label_is_eligible(concept: str, label: str) -> bool:
    """Return True if the parser that reads this concept accepts the label."""
    for field, spec in exam_kernel.prior.FIELDS.items():
        if concept == spec[0]:
            return label.strip().split(",", 1)[0].strip() == exam_kernel.ALIASES[field]
    for spec in photopic_exam_kernel.FIELDS.values():
        if concept == spec[0]:
            return photopic_exam_kernel._label_ok(label, spec[1], spec[2])
    target = acuity_kernel.CONCEPTS.get(concept)
    if target is not None:
        title = target[1]
        return label.strip() == title or vision_kernel.prefixed_exact(label, title)
    return False


def _actual_target_labels(labels_handle: Any) -> tuple[str, ...]:
    """Return the source labels seen for the contrast and acuity concepts.

    Rows are not kept.
    """
    reader = visit_kernel._reader(labels_handle, ("measurement_concept_id", "measurement_source_value"))
    target_concepts = _target_concept_ids()
    labels = set()
    for count, row in enumerate(reader, 1):
        require(count <= 10_000_000 and None not in row)
        if row["measurement_concept_id"] not in target_concepts:
            continue
        concept = row["measurement_concept_id"]
        label = row["measurement_source_value"]
        require(type(label) is str)
        require(_target_label_is_eligible(concept, label))
        labels.add(label)
    return tuple(sorted(labels))


def verify_target_erasure(
    clinical_names: tuple[str, ...],
    endpoint_names: tuple[str, ...],
    labels_handle: Any,
) -> bool:
    """Check that no contrast or acuity label maps to a clinical input.

    Both the known labels and the labels seen in the data are tested, and none may be a
    clinical, endpoint or CBC field name. Returns True or raises ValueError.
    """
    try:
        import pandas as pd

        from bran_clinical_semantics_v1 import CBC_FIELDS
        from patient_atlas_raw_audit import map_measurement_features

        clinical_names, endpoint_names = _metadata_names(clinical_names, endpoint_names)
        tokens = _target_tokens()
        probes = list(_actual_target_labels(labels_handle))
        for token in tokens:
            probes.append(token)
            for prefix in ("import_", "lbscat_"):
                probes.append(prefix + token)
                probes.append(prefix + token + ", " + token)
        for field, spec in exam_kernel.prior.FIELDS.items():
            alias = exam_kernel.ALIASES[field]
            title = spec[1]
            for prefix in ("import_", "lbscat_"):
                probes.append(prefix + alias + ", " + title)
        for spec in photopic_exam_kernel.FIELDS.values():
            alias, title = spec[2], spec[1]
            for prefix in ("import_", "lbscat_"):
                probes.append(prefix + alias + ", " + title)
        vision_aliases = {
            "photopic_logmar_od": ("viaodpscore", "viaodplog", "viaodpsf"),
            "photopic_logmar_os": ("viaospscore", "viaosplog", "viaospsf"),
        }
        for field, aliases in vision_aliases.items():
            if field not in acuity_kernel.FIELDS:
                continue
            title = acuity_kernel.vision.old.VISION[field][1]
            for alias in aliases:
                probes.append(alias + ", " + title)
                for prefix in ("import_", "lbscat_"):
                    probes.append(prefix + alias + ", " + title)
        mapped = map_measurement_features(pd.Series(probes), set(clinical_names[:CONTINUOUS_WIDTH]))
        require(bool(mapped.isna().all()))

        forbidden = set(tokens)
        require(forbidden.isdisjoint(clinical_names))
        require(forbidden.isdisjoint(endpoint_names))
        require(forbidden.isdisjoint(CBC_FIELDS))
        return True
    except Exception:
        raise ValueError(ERROR) from None


def _qualified_target(exam: exam_kernel.PrivateExam) -> np.ndarray:
    require(type(exam) is exam_kernel.PrivateExam)
    keep = np.array(exam.contrast_mask, dtype=bool, copy=True)
    for final_index, misses_index in ((4, 5), (6, 7)):
        letter = exam.values[:, final_index]
        keep &= (letter >= 0.04) & (letter <= 1.92)
        keep &= np.isclose(letter / 0.04, np.round(letter / 0.04), rtol=0, atol=1e-6)
        keep &= (exam.values[:, misses_index] >= 0) & (exam.values[:, misses_index] <= 9)
    target = np.where(keep, exam.contrast_mean, np.nan).astype(np.float64, copy=False)
    target.setflags(write=False)
    return target


def _source_gate(
    eligible: np.ndarray,
    folds: np.ndarray,
    age_observed: np.ndarray,
    contextmask: np.ndarray,
) -> bool:
    discovery = eligible & np.isin(folds, DISCOVERY_FOLDS)
    evaluation = eligible & (folds == EVALUATION_FOLD)
    if int(eligible.sum()) < SOURCE_FLOORS["total"]:
        return False
    if int(discovery.sum()) < SOURCE_FLOORS["discovery"]:
        return False
    if int(evaluation.sum()) < SOURCE_FLOORS["evaluation"]:
        return False
    if not bool(np.any(discovery & age_observed)):
        return False
    if not bool(np.all(np.any(contextmask[discovery], axis=0))):
        return False
    return True


@dataclass(frozen=True, repr=False)
class PrivateSourceProjection:
    c59: np.ndarray
    cm59: np.ndarray
    retina384: np.ndarray
    retina_mask: np.ndarray
    age_value: np.ndarray
    age_lower: np.ndarray
    age_upper: np.ndarray
    age_kind: np.ndarray
    age_observed: np.ndarray
    folds: np.ndarray
    eligible_feature_indices: tuple[int, ...]
    names: tuple[str, ...]
    context_clinical5: np.ndarray
    contextmask: np.ndarray
    photo2: np.ndarray
    photo_observed: np.ndarray
    y: np.ndarray
    target_observed: np.ndarray
    history4: np.ndarray
    history_mask4: np.ndarray
    clinical_observed: np.ndarray
    eligible: np.ndarray
    combined_support: bool

    def __repr__(self) -> str:
        return "<PrivateRecordedContrastSourceD117>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def validate_projection(value: PrivateSourceProjection) -> bool:
    """Check the shapes, types and value rules of a PrivateSourceProjection."""
    try:
        require(type(value) is PrivateSourceProjection)
        n = len(value.folds)
        require(n > 0)
        require(value.c59.shape == value.cm59.shape == (n, CLINICAL_WIDTH))
        require(value.retina384.shape == (n, RETINAL_WIDTH) and value.retina_mask.shape == (n,))
        require(all(getattr(value, key).shape == (n,) for key in
                    ("age_value", "age_lower", "age_upper", "age_kind", "age_observed", "photo_observed",
                     "target_observed", "clinical_observed", "eligible")))
        require(value.context_clinical5.shape == value.contextmask.shape == (n, 5))
        require(value.photo2.shape == (n, 2) and value.y.shape == (n,))
        require(value.history4.shape == value.history_mask4.shape == (n, HISTORY_WIDTH))
        _feature_indices(value.eligible_feature_indices)
        _metadata_names(value.names, tuple(f"endpoint_{i}" for i in range(26)))
        require(value.folds.dtype.kind in "iu" and set(value.folds.tolist()) == set(range(5)))
        require(value.cm59.dtype == np.dtype(bool) and value.retina_mask.dtype == np.dtype(bool)
                and value.age_observed.dtype == np.dtype(bool) and value.contextmask.dtype == np.dtype(bool)
                and value.photo_observed.dtype == np.dtype(bool) and value.target_observed.dtype == np.dtype(bool)
                and value.history_mask4.dtype == np.dtype(bool) and value.clinical_observed.dtype == np.dtype(bool)
                and value.eligible.dtype == np.dtype(bool))
        require(len(value.eligible_feature_indices) == ELIGIBLE_CLINICAL_WIDTH)
        require(type(value.combined_support) is bool)
        require(np.array_equal(value.target_observed, np.isfinite(value.y)))
        require(np.array_equal(value.eligible, value.target_observed & value.photo_observed & value.retina_mask & value.clinical_observed))
        require(np.array_equal(value.clinical_observed,
                               np.any(value.cm59[:, value.eligible_feature_indices], axis=1)))
        require(np.array_equal(value.age_observed, value.age_kind == 0))
        require(np.isin(value.age_kind, (0, 1, 2, 3)).all())
        reported_age = value.age_kind == 0
        interval_age = value.age_kind == 1
        right_censored_age = value.age_kind == 2
        require(np.isfinite(value.age_value[reported_age]).all()
                and np.all(value.age_value[reported_age] >= 0))
        require(np.isfinite(value.age_lower[interval_age | right_censored_age]).all()
                and np.all(value.age_lower[interval_age | right_censored_age] >= 0))
        require(np.isfinite(value.age_upper[interval_age]).all()
                and np.all(value.age_upper[interval_age] >= value.age_lower[interval_age]))
        require(value.combined_support is _source_gate(value.eligible, value.folds,
                                                       value.age_observed, value.contextmask))
        require(np.isfinite(value.c59[value.cm59]).all() and np.isfinite(value.retina384[value.retina_mask]).all())
        require(np.isfinite(value.context_clinical5[value.contextmask]).all())
        require(np.isfinite(value.photo2[value.photo_observed]).all())
        require(np.isnan(value.photo2[~value.photo_observed]).all())
        require(np.isnan(value.y[~value.target_observed]).all())
        require(np.isin(value.history4[value.history_mask4], (0.0, 1.0)).all())
        require(np.all(value.c59[~value.cm59] == 0.0)
                and np.all(value.retina384[~value.retina_mask] == 0.0)
                and np.all(value.context_clinical5[~value.contextmask] == 0.0)
                and np.all(value.history4[~value.history_mask4] == 0.0))
        for j, name in enumerate(CONTEXT_NAMES):
            idx = value.names.index(name)
            require(np.array_equal(value.contextmask[:, j], value.cm59[:, idx]))
            require(np.array_equal(value.context_clinical5[value.contextmask[:, j], j],
                                   value.c59[value.contextmask[:, j], idx]))
        require(all(not getattr(value, key).flags.writeable for key in (
            "c59", "cm59", "retina384", "retina_mask", "age_value", "age_lower", "age_upper", "age_kind",
            "age_observed", "folds", "context_clinical5", "contextmask", "photo2", "photo_observed", "y",
            "target_observed", "history4", "history_mask4", "clinical_observed", "eligible")))
        return True
    except Exception:
        raise ValueError(ERROR) from None


def project_source(
    participants_handle: Any,
    visits_handle: Any,
    labels_handle: Any,
    mars_handle: Any,
    photopic_handle: Any,
    ids: tuple[str, ...],
    *,
    c59: np.ndarray,
    cm59: np.ndarray,
    clinical_names: tuple[str, ...],
    eligible_input_indices: tuple[int, ...],
    endpoint_names: tuple[str, ...],
    retina384: np.ndarray,
    retina_mask: np.ndarray,
    age_value: np.ndarray,
    age_lower: np.ndarray,
    age_upper: np.ndarray,
    age_kind: np.ndarray,
    age_observed: np.ndarray,
    folds: np.ndarray,
    context_clinical5: np.ndarray,
    contextmask: np.ndarray,
    history4: np.ndarray,
    history_mask4: np.ndarray,
) -> PrivateSourceProjection:
    """Read one pass over the source handles and return a PrivateSourceProjection."""
    try:
        require(type(ids) is tuple and len(ids) > 0 and len(set(ids)) == len(ids))
        require(all(type(pid) is str and pid for pid in ids))
        n = len(ids)
        names, endpoint_names = _metadata_names(clinical_names, endpoint_names)
        feature_indices = _feature_indices(eligible_input_indices)
        require(len({id(handle) for handle in
                     (participants_handle, visits_handle, labels_handle, mars_handle, photopic_handle)}) == 5)
        for handle in (participants_handle, visits_handle, labels_handle, mars_handle, photopic_handle):
            if hasattr(handle, "tell"):
                require(handle.tell() == 0)

        clinical = _numeric_matrix(c59, (n, CLINICAL_WIDTH))
        clinical_mask = _boolean_matrix(cm59, (n, CLINICAL_WIDTH))
        require(np.isfinite(clinical[clinical_mask]).all())
        clinical[~clinical_mask] = 0.0

        retinal = _numeric_matrix(retina384, (n, RETINAL_WIDTH))
        retinal_mask_copy = _boolean_vector(retina_mask, n)
        require(np.isfinite(retinal[retinal_mask_copy]).all())
        retinal[~retinal_mask_copy] = 0.0

        ages = {}
        for name, value in (("age_value", age_value), ("age_lower", age_lower), ("age_upper", age_upper)):
            ages[name] = _numeric_vector(value, n)
        age_kind_array = np.asarray(age_kind)
        require(age_kind_array.shape == (n,) and age_kind_array.dtype.kind in "iu")
        ages["age_kind"] = np.asarray(age_kind_array, dtype=np.int64).copy()
        age_mask_copy = _boolean_vector(age_observed, n)
        require(np.isin(ages["age_kind"], (0, 1, 2, 3)).all())
        require(np.array_equal(age_mask_copy, ages["age_kind"] == 0))
        reported_age = ages["age_kind"] == 0
        interval_age = ages["age_kind"] == 1
        right_censored_age = ages["age_kind"] == 2
        require(np.isfinite(ages["age_value"][reported_age]).all())
        require(np.all(ages["age_value"][reported_age] >= 0))
        require(np.isfinite(ages["age_lower"][interval_age | right_censored_age]).all())
        require(np.all(ages["age_lower"][interval_age | right_censored_age] >= 0))
        require(np.isfinite(ages["age_upper"][interval_age]).all())
        require(np.all(ages["age_upper"][interval_age] >= ages["age_lower"][interval_age]))

        fold_array = np.asarray(folds)
        require(fold_array.shape == (n,) and fold_array.dtype.kind in "iu")
        require(set(fold_array.tolist()) == set(range(5)))
        fold_array = np.asarray(fold_array, dtype=np.int64).copy()

        context = _numeric_matrix(context_clinical5, (n, 5))
        context_mask = _boolean_matrix(contextmask, (n, 5))
        context_indices = tuple(names.index(name) for name in CONTEXT_NAMES)
        require(set(context_indices).issubset(feature_indices))
        for j, name in enumerate(CONTEXT_NAMES):
            clinical_index = names.index(name)
            require(np.array_equal(context_mask[:, j], clinical_mask[:, clinical_index]))
            observed = context_mask[:, j]
            require(np.isfinite(context[observed, j]).all())
            require(np.array_equal(context[observed, j], clinical[observed, clinical_index]))
            context[~observed, j] = 0.0

        histories = _numeric_matrix(history4, (n, HISTORY_WIDTH))
        history_mask_copy = _boolean_matrix(history_mask4, (n, HISTORY_WIDTH))
        require(np.isfinite(histories[history_mask_copy]).all())
        require(np.isin(histories[history_mask_copy], (0.0, 1.0)).all())
        histories[~history_mask_copy] = 0.0

        require(verify_target_erasure(names, endpoint_names, labels_handle))
        index = visit_kernel.index_visits(participants_handle, visits_handle, ids)
        exam = exam_kernel.parse(mars_handle, index, ids)
        acuity = acuity_kernel.parse(photopic_handle, index, ids)
        target = _qualified_target(exam)
        target_observed = np.isfinite(target)
        photo = np.column_stack((acuity.right, acuity.left)).astype(np.float64, copy=False)
        photo_observed = np.array(acuity.observed, dtype=bool, copy=True)
        require(photo.shape == (n, 2) and photo_observed.shape == (n,))
        photo = np.array(photo, dtype=np.float64, copy=True)
        photo[~photo_observed] = np.nan
        require(np.isfinite(photo[photo_observed]).all())

        clinical_observed = np.any(clinical_mask[:, feature_indices], axis=1)
        eligible = target_observed & photo_observed & retinal_mask_copy & clinical_observed
        support = _source_gate(eligible, fold_array, age_mask_copy, context_mask)

        arrays = (
            clinical, clinical_mask, retinal, retinal_mask_copy, ages["age_value"], ages["age_lower"],
            ages["age_upper"], ages["age_kind"], age_mask_copy, fold_array, context, context_mask, photo,
            photo_observed, target, target_observed, histories, history_mask_copy, clinical_observed, eligible,
        )
        _readonly(*arrays)
        projection = PrivateSourceProjection(
            c59=clinical,
            cm59=clinical_mask,
            retina384=retinal,
            retina_mask=retinal_mask_copy,
            age_value=ages["age_value"],
            age_lower=ages["age_lower"],
            age_upper=ages["age_upper"],
            age_kind=ages["age_kind"],
            age_observed=age_mask_copy,
            folds=fold_array,
            eligible_feature_indices=feature_indices,
            names=names,
            context_clinical5=context,
            contextmask=context_mask,
            photo2=photo,
            photo_observed=photo_observed,
            y=target,
            target_observed=target_observed,
            history4=histories,
            history_mask4=history_mask_copy,
            clinical_observed=clinical_observed,
            eligible=eligible,
            combined_support=bool(support),
        )
        require(validate_projection(projection))
        return projection
    except Exception:
        raise ValueError(ERROR) from None


def common_route_support(projection: PrivateSourceProjection, common: np.ndarray) -> bool:
    """Apply the support floors to eligible people who are also in common.

    Returns one Boolean.
    """
    try:
        require(validate_projection(projection))
        route = _boolean_vector(common, len(projection.folds))
        return bool(_source_gate(projection.eligible & route, projection.folds,
                                 projection.age_observed, projection.contextmask))
    except Exception:
        raise ValueError(ERROR) from None


def exact_equal(left: PrivateSourceProjection, right: PrivateSourceProjection) -> bool:
    """Return True if two projections hold identical arrays and metadata."""
    try:
        require(validate_projection(left) and validate_projection(right))
        array_names = (
            "c59", "cm59", "retina384", "retina_mask", "age_value", "age_lower", "age_upper", "age_kind",
            "age_observed", "folds", "context_clinical5", "contextmask", "photo2", "photo_observed", "y",
            "target_observed", "history4", "history_mask4", "clinical_observed", "eligible",
        )
        for name in array_names:
            a, b = getattr(left, name), getattr(right, name)
            equal_nan = a.dtype.kind in "fc" and b.dtype.kind in "fc"
            if not np.array_equal(a, b, equal_nan=equal_nan):
                return False
        return (left.eligible_feature_indices == right.eligible_feature_indices
                and left.names == right.names
                and left.combined_support is right.combined_support)
    except Exception:
        raise ValueError(ERROR) from None


__all__ = (
    "CONTEXT_NAMES",
    "HISTORY_NAMES",
    "PrivateSourceProjection",
    "common_route_support",
    "exact_equal",
    "project_source",
    "validate_projection",
    "verify_target_erasure",
)
