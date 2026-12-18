"""C3 statistical kernel for the community retinal-burden question.

This module does no file, network, checkpoint or output-folder access. The
runner handles those. ``evaluate`` returns aggregates only. Fitted
transforms and individual predictions stay inside the call.

Inputs are a mapping with exactly these keys::

    state(N, 192), labs(N, 13), context(N, 25), use(N, 2), target(N, 2),
    role(N,), weight(N,), stratum(N,), psu(N,), design_use(N,),
    bmi(N,), sbp(N,), dbp(N,), age(N,)

``role`` is the fixed fit, calibration or test assignment (0, 1 or 2) made by
the runner. The year needed for the split and survey bootstrap is read only
from the three year-indicator columns of ``context``. No outcome is used for
that. ``validate`` checks a result and ``validate_inputs`` checks the inputs
of ``evaluate``.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

try:
    from sklearn.decomposition import PCA
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
except ImportError as exc:  # pragma: no cover - exercised only in runtimes without scientific deps
    PCA = None
    ConvergenceWarning = RuntimeWarning
    LogisticRegression = None
    roc_auc_score = None
    StandardScaler = None
    _SKLEARN_IMPORT_ERROR = exc
else:
    _SKLEARN_IMPORT_ERROR = None


SCHEMA = "bran-community-retinal-c3-aggregate-v1"
ENDPOINTS = ("any_retinal_abnormality", "retinopathy_or_similar")
ARMS = ("context", "raw", "bran")
STATE_DIM = 192
LAB_DIM = 13
CONTEXT_DIM = 25
PROFILE_LABELS = ("lower", "middle", "upper")
DEFAULT_DRAWS = 1000
DEFAULT_MINIMUM_VALID = 900
DEFAULT_SEED = 98573

# The fixed context design matrix. Listing the names makes a reordering of the
# 25 columns or an added feature fail here.
CONTEXT_FEATURES = (
    "age",
    "female",
    "bmi",
    "glucose",
    "sbp",
    "dbp",
    "age_quad",
    "bmi_quad",
    "sbp_quad",
    "dbp_quad",
    "sbp_dbp_interaction",
    "HE_HPdg",
    "HE_HPdr",
    "HE_DMdg",
    "HE_DMdr",
    "DI1_2_1",
    "DI1_2_2",
    "DI1_2_3",
    "DI1_2_4",
    "DI1_2_5",
    "DI1_2_8",
    "year_2010",
    "year_2011",
    "year_2012",
    "observed_fraction",
)
if len(CONTEXT_FEATURES) != CONTEXT_DIM:  # pragma: no cover - import guard
    raise RuntimeError("C3 context contract has drifted")

_INPUT_KEYS = frozenset(
    {
        "state",
        "labs",
        "context",
        "use",
        "target",
        "role",
        "weight",
        "stratum",
        "psu",
        "design_use",
        "bmi",
        "sbp",
        "dbp",
        "age",
    }
)
_RESULT_FLAGS = {
    "patient_level_output_emitted": False,
    "small_cells_emitted": False,
    "predictive_arrays_emitted": False,
    "encoder_fitted": False,
    "novel_subtypes_established": False,
}


class ContractError(ValueError):
    """Raised when an input or result check fails."""


def _require(condition: bool, message: str = "bran_community_retinal_c3_contract_failed") -> None:
    if not condition:
        raise ContractError(message)


def _as_float_array(value: Any, *, ndim: int, name: str) -> np.ndarray:
    try:
        arr = np.asarray(value)
    except Exception as exc:  # pragma: no cover - defensive conversion path
        raise ContractError(f"invalid_{name}") from exc
    _require(arr.ndim == ndim, f"invalid_{name}_rank")
    _require(arr.dtype.kind in "biuf", f"invalid_{name}_dtype")
    try:
        out = arr.astype(float, copy=False)
    except Exception as exc:  # pragma: no cover
        raise ContractError(f"invalid_{name}_dtype") from exc
    _require(not np.isinf(out).any(), f"invalid_{name}_infinity")
    return out


def _as_bool_array(value: Any, *, n: int, name: str, ndim: int) -> np.ndarray:
    arr = np.asarray(value)
    _require(arr.ndim == ndim and arr.dtype == np.dtype(bool), f"invalid_{name}")
    _require(arr.shape[0] == n, f"invalid_{name}_length")
    return arr.astype(bool, copy=False)


def _decode_labels(value: Any, *, n: int, name: str) -> np.ndarray:
    """Accept Unicode or UTF-8 bytes from a reader, rejecting blank labels."""

    arr = np.asarray(value)
    _require(arr.ndim == 1 and arr.shape == (n,), f"invalid_{name}")
    _require(arr.dtype.kind in "OUS", f"invalid_{name}_dtype")
    out: list[str] = []
    for item in arr.tolist():
        if isinstance(item, (bytes, np.bytes_)):
            try:
                text = bytes(item).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ContractError(f"invalid_{name}_encoding") from exc
        elif isinstance(item, (str, np.str_)):
            text = str(item)
        else:
            raise ContractError(f"invalid_{name}_dtype")
        text = text.strip()
        _require(bool(text), f"invalid_{name}_blank")
        out.append(text)
    return np.asarray(out, dtype="U")


def _year_from_context(context: np.ndarray, design_use: np.ndarray, use: np.ndarray) -> np.ndarray:
    """Decode the protocol's one-hot year columns without accepting ambiguity."""

    y = context[:, 21:24]
    valid = np.isfinite(y).all(axis=1)
    valid &= np.isclose(y.sum(axis=1), 1.0, rtol=0.0, atol=1e-12)
    valid &= np.isin(y, (0.0, 1.0)).all(axis=1)
    years = np.full(len(context), -1, dtype=int)
    years[valid] = 2010 + np.argmax(y[valid], axis=1)
    _require(np.all(valid[design_use | use.any(axis=1)]), "invalid_year_context")
    return years


@dataclass(frozen=True, repr=False)
class _Inputs:
    state: np.ndarray
    labs: np.ndarray
    context: np.ndarray
    use: np.ndarray
    target: np.ndarray
    role: np.ndarray
    weight: np.ndarray
    stratum: np.ndarray
    psu: np.ndarray
    design_use: np.ndarray
    bmi: np.ndarray
    sbp: np.ndarray
    dbp: np.ndarray
    age: np.ndarray
    year: np.ndarray
    clinical_available: np.ndarray


def _survey_groups(a: _Inputs) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return complete design-frame PSU blocks, grouped by year and stratum."""

    frame = a.design_use
    _require(frame.any(), "empty_design_frame")
    # A PSU may not cross year or stratum boundaries.
    psu_groups: dict[str, tuple[int, str]] = {}
    for i in np.flatnonzero(frame):
        key = a.psu[i]
        current = (int(a.year[i]), str(a.stratum[i]))
        prior = psu_groups.get(key)
        if prior is not None:
            _require(prior == current, "psu_crosses_year_or_stratum")
        else:
            psu_groups[key] = current

    group_map: dict[tuple[int, str], dict[str, list[int]]] = {}
    for i in np.flatnonzero(frame):
        key = (int(a.year[i]), str(a.stratum[i]))
        group_map.setdefault(key, {}).setdefault(str(a.psu[i]), []).append(int(i))
    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    for key in sorted(group_map):
        psus = group_map[key]
        _require(len(psus) >= 2, "insufficient_design_psus")
        for rows in psus.values():
            _require(np.unique(a.role[np.asarray(rows, dtype=int)]).size == 1, "psu_crosses_split_role")
        blocks.append((np.asarray(list(psus), dtype="U"), np.asarray([i for rows in psus.values() for i in rows], dtype=int)))
    return blocks


@dataclass(frozen=True, repr=False)
class _SurveyPlan:
    psu_labels: np.ndarray
    row_psu_index: np.ndarray
    blocks: tuple[np.ndarray, ...]


def _survey_plan(a: _Inputs) -> _SurveyPlan:
    """Precompute integer PSU IDs for fast paired replicate generation."""

    blocks = _survey_groups(a)
    labels = np.asarray([label for group, _rows in blocks for label in group], dtype="U")
    _require(len(np.unique(labels)) == len(labels), "duplicate_survey_psu")
    index = {label: i for i, label in enumerate(labels.tolist())}
    row_psu = np.full(len(a.weight), -1, dtype=int)
    for i in np.flatnonzero(a.design_use):
        row_psu[i] = index[a.psu[i]]
    block_ids = tuple(np.asarray([index[label] for label in group], dtype=int) for group, _rows in blocks)
    return _SurveyPlan(psu_labels=labels, row_psu_index=row_psu, blocks=block_ids)


def validate_inputs(d: Mapping[str, Any]) -> _Inputs:
    """Validate and normalize an in-memory input mapping.

    Values are returned only inside the immutable bundle used by the kernel.
    The function does not read any path or source file.
    """

    _require(isinstance(d, Mapping), "invalid_input_mapping")
    _require(frozenset(d.keys()) == _INPUT_KEYS, "input_keys_must_match_contract")
    state = _as_float_array(d["state"], ndim=2, name="state")
    labs = _as_float_array(d["labs"], ndim=2, name="labs")
    context = _as_float_array(d["context"], ndim=2, name="context")
    _require(state.shape[1] == STATE_DIM, "invalid_state_width")
    _require(labs.shape[1] == LAB_DIM, "invalid_lab_width")
    _require(context.shape[1] == CONTEXT_DIM, "invalid_context_width")
    n = state.shape[0]
    _require(labs.shape[0] == context.shape[0] == n, "inconsistent_row_count")

    use = _as_bool_array(d["use"], n=n, name="use", ndim=2)
    _require(use.shape[1] == 2, "invalid_use_width")
    design_use = _as_bool_array(d["design_use"], n=n, name="design_use", ndim=1)
    target = _as_float_array(d["target"], ndim=2, name="target")
    _require(target.shape == (n, 2), "invalid_target_shape")
    _require(np.isin(target[np.isfinite(target)], (0.0, 1.0)).all(), "invalid_target_values")
    _require(np.isfinite(target[use]).all(), "missing_used_target")
    _require(np.all(use.any(axis=1) <= design_use), "outcome_outside_design_frame")

    role_arr = np.asarray(d["role"])
    _require(role_arr.ndim == 1 and role_arr.shape == (n,), "invalid_role")
    _require(np.issubdtype(role_arr.dtype, np.integer), "invalid_role_dtype")
    role = role_arr.astype(int, copy=False)
    _require(np.isin(role, (0, 1, 2)).all(), "invalid_role_values")

    weight = _as_float_array(d["weight"], ndim=1, name="weight")
    _require(weight.shape == (n,) and np.isfinite(weight).all() and (weight >= 0).all(), "invalid_weight")
    _require(np.all(weight[design_use] > 0), "nonpositive_design_weight")

    stratum = _decode_labels(d["stratum"], n=n, name="stratum")
    psu = _decode_labels(d["psu"], n=n, name="psu")
    bmi = _as_float_array(d["bmi"], ndim=1, name="bmi")
    sbp = _as_float_array(d["sbp"], ndim=1, name="sbp")
    dbp = _as_float_array(d["dbp"], ndim=1, name="dbp")
    age = _as_float_array(d["age"], ndim=1, name="age")
    for name, arr in (("bmi", bmi), ("sbp", sbp), ("dbp", dbp), ("age", age)):
        _require(arr.shape == (n,), f"invalid_{name}_shape")
    finite_age = np.isfinite(age)
    _require((~finite_age | ((age >= 40.0) & (age <= 79.0))).all(), "age_outside_40_79")
    year = _year_from_context(context, design_use, use)
    # Clinical availability is conservative. At least one mapped laboratory
    # value and the complete 192-dimensional state must be finite. A finite
    # all-zero state is not treated as missing here, so the runner must mark
    # the laboratory fields unavailable when state inference failed.
    clinical_available = np.isfinite(labs).any(axis=1) & np.isfinite(state).all(axis=1)
    out = _Inputs(
        state=state,
        labs=labs,
        context=context,
        use=use,
        target=target,
        role=role,
        weight=weight,
        stratum=stratum,
        psu=psu,
        design_use=design_use,
        bmi=bmi,
        sbp=sbp,
        dbp=dbp,
        age=age,
        year=year,
        clinical_available=clinical_available,
    )
    _survey_groups(out)
    return out


def fixed_roles(year: Any, psu: Any) -> np.ndarray:
    """Apply the fixed SHA-256 split by whole (year, PSU) from the design."""

    y = np.asarray(year)
    p = np.asarray(psu)
    _require(y.ndim == p.ndim == 1 and y.shape == p.shape and len(y) > 0, "invalid_split_inputs")
    _require(np.issubdtype(y.dtype, np.integer), "invalid_split_year")
    _require(np.isin(y, (2010, 2011, 2012)).all(), "invalid_split_year")
    labels = _decode_labels(p, n=len(p), name="psu")
    result = np.empty(len(y), dtype=int)
    for i, (yr, label) in enumerate(zip(y.tolist(), labels.tolist())):
        digest = hashlib.sha256(f"BRAN-C3-20260925|{int(yr)}|{label}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], byteorder="big", signed=False) % 10000
        result[i] = 0 if bucket < 6000 else 1 if bucket < 8000 else 2
    return result


assign_roles = fixed_roles


def _finite_rows(x: np.ndarray) -> np.ndarray:
    return np.isfinite(x).any(axis=1)


@dataclass(repr=False)
class _NumericTransform:
    median: np.ndarray
    active: np.ndarray
    scaler: Any

    @classmethod
    def fit(cls, x: np.ndarray, rows: np.ndarray) -> "_NumericTransform":
        _require(rows.any(), "empty_fit_transform")
        d = x.shape[1]
        observed = np.isfinite(x[rows])
        active = observed.any(axis=0)
        med = np.zeros(d, dtype=float)
        for j in np.flatnonzero(active):
            med[j] = float(np.nanmedian(x[rows, j]))
        fit_filled = np.where(np.isfinite(x[rows]), x[rows], med)
        fit_filled[:, ~active] = 0.0
        _require(StandardScaler is not None, "scikit_learn_required")
        scaler = StandardScaler().fit(fit_filled)
        return cls(median=med, active=active, scaler=scaler)

    def transform(self, x: np.ndarray) -> np.ndarray:
        finite = np.isfinite(x)
        filled = np.where(finite, x, self.median)
        filled[:, ~self.active] = 0.0
        return self.scaler.transform(filled)


@dataclass(repr=False)
class _RawTransform:
    numeric: _NumericTransform
    active: np.ndarray

    @classmethod
    def fit(cls, labs: np.ndarray, rows: np.ndarray) -> "_RawTransform":
        numeric = _NumericTransform.fit(labs, rows)
        return cls(numeric=numeric, active=numeric.active.copy())

    def transform(self, labs: np.ndarray) -> np.ndarray:
        raw = self.numeric.transform(labs)
        missing = (~np.isfinite(labs)).astype(float)
        missing[:, ~self.active] = 0.0
        return np.column_stack((raw, missing))


@dataclass(repr=False)
class _StateTransform:
    numeric: _NumericTransform
    components: np.ndarray
    pca: Any

    @classmethod
    def fit(cls, state: np.ndarray, rows: np.ndarray) -> "_StateTransform":
        _require(rows.any(), "empty_state_fit")
        numeric = _NumericTransform.fit(state, rows)
        x = numeric.transform(state[rows])
        n_components = min(20, int(rows.sum()) - 1, STATE_DIM)
        _require(n_components >= 1, "insufficient_state_fit")
        _require(PCA is not None, "scikit_learn_required")
        pca = PCA(n_components=n_components, svd_solver="full").fit(x)
        return cls(numeric=numeric, components=pca.components_.copy(), pca=pca)

    def transform(self, state: np.ndarray) -> np.ndarray:
        return self.pca.transform(self.numeric.transform(state))


@dataclass(repr=False)
class _ArmFit:
    name: str
    model: Any
    calibrator: Any
    context_transform: _NumericTransform
    raw_transform: _RawTransform
    state_transform: _StateTransform
    feature_scaler: Any
    fit_mask: np.ndarray
    cal_mask: np.ndarray
    test_mask: np.ndarray
    context_width: int

    def features(self, a: _Inputs) -> np.ndarray:
        return self.feature_scaler.transform(self._unscaled_features(a))

    def _unscaled_features(self, a: _Inputs) -> np.ndarray:
        context = self.context_transform.transform(a.context)
        if self.name == "context":
            return context
        if self.name == "raw":
            return np.column_stack((context, self.raw_transform.transform(a.labs)))
        return np.column_stack((context, self.state_transform.transform(a.state)))

    def predictions(self, a: _Inputs) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = self.features(a)
        logits = self.model.decision_function(x)
        uncalibrated = self.model.predict_proba(x)[:, 1]
        calibrated = self.calibrator.predict_proba(logits[:, None])[:, 1]
        return logits, uncalibrated, calibrated


@dataclass(repr=False)
class _EndpointFit:
    name: str
    supported: bool
    arms: dict[str, _ArmFit]
    reason: str = ""


def _support(mask: np.ndarray, target: np.ndarray) -> bool:
    return int(np.sum(mask & (target == 0.0))) >= 20 and int(np.sum(mask & (target == 1.0))) >= 20


def _fit_logistic(features: np.ndarray, target: np.ndarray, weight: np.ndarray) -> Any:
    """Fit the fixed logistic estimator (C=1, lbfgs, max_iter=5000).

    A convergence warning raises an error, so a partially fitted model is
    never used.
    """

    _require(LogisticRegression is not None, "scikit_learn_required")
    _require(features.ndim == 2 and target.shape == (len(features),), "invalid_logistic_data")
    _require(np.isfinite(features).all() and np.isfinite(weight).all() and (weight > 0).all(), "invalid_logistic_features")
    _require(np.unique(target).size == 2, "single_class_logistic")
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000)
    normalized_weight = weight.astype(float, copy=True)
    normalized_weight /= normalized_weight.mean()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(features, target.astype(int), sample_weight=normalized_weight)
    _require(not any(issubclass(item.category, ConvergenceWarning) for item in caught), "logistic_convergence")
    _require(np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all(), "nonfinite_logistic_fit")
    return model


def _fit_endpoint(a: _Inputs, endpoint: int) -> _EndpointFit:
    endpoint_name = ENDPOINTS[endpoint]
    domain = a.design_use & a.use[:, endpoint] & np.isfinite(a.target[:, endpoint])
    context_available = _finite_rows(a.context)
    common_available = context_available & a.clinical_available
    base_fit = domain & (a.role == 0) & common_available
    if not all(_support(domain & (a.role == role) & common_available, a.target[:, endpoint]) for role in (0, 1, 2)):
        return _EndpointFit(endpoint_name, False, {}, "role_support")
    if int(base_fit.sum()) < 120:
        return _EndpointFit(endpoint_name, False, {}, "fit_people")

    context_transform = _NumericTransform.fit(a.context, base_fit)
    raw_transform = _RawTransform.fit(a.labs, base_fit)
    state_transform = _StateTransform.fit(a.state, base_fit)
    context_features = context_transform.transform(a.context)
    raw_features = np.column_stack((context_features, raw_transform.transform(a.labs)))
    bran_features = np.column_stack((context_features, state_transform.transform(a.state)))
    arm_inputs = {
        "context": (context_features, base_fit),
        "raw": (raw_features, base_fit),
        "bran": (bran_features, base_fit),
    }
    arms: dict[str, _ArmFit] = {}
    # Ineligible rows can have absent outcomes. They never enter a fit, and
    # must not trigger an invalid-value cast outside the eligible masks.
    y = np.where(np.isfinite(a.target[:, endpoint]), a.target[:, endpoint], 0.0).astype(int)
    for name in ARMS:
        features, fit_mask = arm_inputs[name]
        cal_mask = domain & (a.role == 1) & common_available
        test_mask = domain & (a.role == 2) & common_available
        if not _support(cal_mask, a.target[:, endpoint]) or not _support(test_mask, a.target[:, endpoint]):
            return _EndpointFit(endpoint_name, False, {}, f"{name}_role_support")
        if int(fit_mask.sum()) < 120:
            return _EndpointFit(endpoint_name, False, {}, f"{name}_fit_people")
        _require(StandardScaler is not None, "scikit_learn_required")
        feature_scaler = StandardScaler().fit(features[fit_mask])
        scaled_features = feature_scaler.transform(features)
        model = _fit_logistic(scaled_features[fit_mask], y[fit_mask], a.weight[fit_mask])
        # The Platt model is the same fixed estimator on the fitted readout
        # logit. Calibration participants stay outside the test masks.
        fit_logits = model.decision_function(scaled_features[cal_mask])
        calibrator = _fit_logistic(
            fit_logits[:, None], y[cal_mask], a.weight[cal_mask]
        )
        arms[name] = _ArmFit(
            name=name,
            model=model,
            calibrator=calibrator,
            context_transform=context_transform,
            raw_transform=raw_transform,
            state_transform=state_transform,
            feature_scaler=feature_scaler,
            fit_mask=fit_mask,
            cal_mask=cal_mask,
            test_mask=test_mask,
            context_width=context_features.shape[1],
        )
    return _EndpointFit(endpoint_name, True, arms)


def _weighted_auc(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> float | None:
    _require(y.shape == p.shape == w.shape, "auc_shape")
    keep = np.isfinite(y) & np.isfinite(p) & np.isfinite(w) & (w > 0)
    if not keep.any():
        return None
    _require(roc_auc_score is not None, "scikit_learn_required")
    y = y[keep].astype(int)
    p = p[keep].astype(float)
    w = w[keep].astype(float)
    if np.unique(y).size < 2:
        return None
    try:
        auc = float(roc_auc_score(y, p, sample_weight=w))
    except ValueError:
        return None
    return float(np.clip(auc, 0.0, 1.0)) if np.isfinite(auc) else None


def _weighted_mean(x: np.ndarray, w: np.ndarray) -> float | None:
    keep = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not keep.any() or float(w[keep].sum()) <= 0:
        return None
    return float(np.average(x[keep], weights=w[keep]))


def _weighted_quantile(x: np.ndarray, q: float, w: np.ndarray) -> float | None:
    keep = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if not keep.any():
        return None
    order = np.argsort(x[keep], kind="mergesort")
    xs = x[keep][order]
    ws = w[keep][order]
    total = float(ws.sum())
    if total <= 0:
        return None
    cumulative = np.cumsum(ws) - 0.5 * ws
    return float(np.interp(float(q) * total, cumulative, xs))


def _ci(values: list[float] | np.ndarray) -> list[float] | None:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def _draw_weights(a: _Inputs, plan: _SurveyPlan, rng: np.random.Generator) -> np.ndarray:
    """One paired Rao-Wu rescaled PSU replicate over the full design frame."""

    multiplier_by_psu = np.zeros(len(plan.psu_labels), dtype=float)
    for block in plan.blocks:
        m = len(block)
        sampled = rng.choice(block, size=m - 1, replace=True)
        counts = np.bincount(sampled, minlength=len(plan.psu_labels))
        multiplier_by_psu[block] = counts[block] * (m / (m - 1))
    multiplier = np.zeros(len(a.weight), dtype=float)
    in_frame = plan.row_psu_index >= 0
    multiplier[in_frame] = multiplier_by_psu[plan.row_psu_index[in_frame]]
    return a.weight * multiplier


def _floor20(value: int) -> int:
    return int(value // 20 * 20)


def _coverage_summary(a: _Inputs, endpoint: int) -> dict[str, Any]:
    """Domain and availability coverage counts, floored and suppressed."""

    eligible = a.design_use & a.use[:, endpoint] & np.isfinite(a.target[:, endpoint])
    available = eligible & a.clinical_available & _finite_rows(a.context)
    n_eligible = int(eligible.sum())
    n_available = int(available.sum())
    complement = n_eligible - n_available
    if n_eligible < 20:
        return {"status": "suppressed"}
    if n_eligible == n_available:
        return {
            "status": "complete",
            "available_fraction": 1.0,
            "eligible_n_rounded_down_to_20": _floor20(n_eligible),
        }
    # A complement of 1 to 19 is suppressed so it cannot be recovered from two
    # reported counts. Larger cells are each floored to a multiple of twenty.
    if n_eligible < 20 or complement < 20 or n_available < 20:
        return {"status": "suppressed"}
    return {
        "status": "partial",
        "eligible_n_rounded_down_to_20": _floor20(n_eligible),
        "available_n_rounded_down_to_20": _floor20(n_available),
    }


def _profile_for_endpoint(
    a: _Inputs,
    endpoint: int,
    fit: _EndpointFit,
    point_weights: np.ndarray,
    replicate_weights: list[np.ndarray],
    predictions: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    minimum_valid: int,
) -> dict[str, Any]:
    _require(endpoint == 0, "primary_profile_only")
    bran = fit.arms["bran"]
    # The prespecified profile is formed from the state component of the
    # uncalibrated BRAN logit, excluding the context coefficients and
    # intercept.  It is not a tertile of the full risk score.
    bran_features = bran.features(a)
    state_coefficients = bran.model.coef_[0, bran.context_width:]
    fit_scores = bran_features[:, bran.context_width:] @ state_coefficients
    fit_route = bran.fit_mask
    w_fit = a.weight[fit_route]
    cuts = (_weighted_quantile(fit_scores[fit_route], 1.0 / 3.0, w_fit),
            _weighted_quantile(fit_scores[fit_route], 2.0 / 3.0, w_fit))
    if cuts[0] is None or cuts[1] is None or not (cuts[0] < cuts[1]):
        return {"status": "suppressed"}
    test_mask = bran.test_mask
    labels = np.searchsorted(np.asarray(cuts), fit_scores[test_mask], side="right")
    y = a.target[test_mask, endpoint]
    finite_clinical = np.isfinite(a.bmi[test_mask]) & np.isfinite(a.sbp[test_mask]) & np.isfinite(a.dbp[test_mask]) & np.isfinite(a.age[test_mask])
    if not finite_clinical.all():
        return {"status": "suppressed"}
    if not all(
        np.sum((labels == g) & (y == value)) >= 20
        for g in range(3)
        for value in (0.0, 1.0)
    ):
        return {"status": "suppressed"}

    context_prob = predictions["context"][2][test_mask]
    covars = (a.bmi[test_mask], a.sbp[test_mask], a.dbp[test_mask], a.age[test_mask])
    metric_names = (
        "retinal_finding_frequency",
        "observed_minus_context_predicted_frequency",
        "mean_bmi",
        "mean_sbp",
        "mean_dbp",
        "mean_age",
    )

    def stats(weights: np.ndarray) -> np.ndarray | None:
        vals = np.empty((3, len(metric_names)), dtype=float)
        for g in range(3):
            sel = labels == g
            wg = weights[sel]
            if not sel.any() or float(wg.sum()) <= 0:
                return None
            observed = _weighted_mean(y[sel], wg)
            predicted = _weighted_mean(context_prob[sel], wg)
            values = [observed, None if observed is None or predicted is None else observed - predicted]
            values.extend(_weighted_mean(c[sel], wg) for c in covars)
            if any(v is None or not np.isfinite(v) for v in values):
                return None
            vals[g] = np.asarray(values, dtype=float)
        return vals

    point = stats(point_weights[test_mask])
    if point is None or len(replicate_weights) < minimum_valid:
        return {"status": "suppressed"}
    rep_stats = [z for weights in replicate_weights if (z := stats(weights[test_mask])) is not None]
    if len(rep_stats) < minimum_valid:
        return {"status": "suppressed"}
    stacked = np.asarray(rep_stats)
    released: dict[str, Any] = {"status": "supported", "strata": {}}
    for g, label in enumerate(PROFILE_LABELS):
        released["strata"][label] = {}
        for j, metric in enumerate(metric_names):
            released["strata"][label][metric] = {"value": float(point[g, j]), "ci95": _ci(stacked[:, g, j])}
    return released


def _endpoint_result(
    a: _Inputs,
    endpoint: int,
    fit: _EndpointFit,
    *,
    draws: int,
    minimum_valid: int,
    seed: int,
) -> dict[str, Any]:
    if not fit.supported:
        return {"status": "unsupported", "coverage": _coverage_summary(a, endpoint)}
    predictions = {name: arm.predictions(a) for name, arm in fit.arms.items()}
    test_masks = {name: arm.test_mask for name, arm in fit.arms.items()}
    # Every arm uses the same common clinical-availability route, so all
    # matched metrics and contrasts share exactly the same test people.
    _require(np.array_equal(test_masks["context"], test_masks["raw"]) and np.array_equal(test_masks["context"], test_masks["bran"]), "arm_test_route_mismatch")
    point_metrics: dict[str, dict[str, float]] = {}
    common_test_count = min(int(mask.sum()) for mask in test_masks.values())
    for name in ARMS:
        mask = test_masks[name]
        y = a.target[mask, endpoint]
        w = a.weight[mask]
        unc = predictions[name][1][mask]
        cal = predictions[name][2][mask]
        point_metrics[name] = {
            "auroc_uncalibrated": _weighted_auc(y, unc, w),
            "auroc_calibrated": _weighted_auc(y, cal, w),
            "brier_calibrated": _weighted_mean((cal - y) ** 2, w),
        }
        if any(v is None for v in point_metrics[name].values()):
            return {"status": "unsupported", "coverage": _coverage_summary(a, endpoint)}

    plan = _survey_plan(a)
    rng = np.random.default_rng(seed)
    primary_stats: list[np.ndarray] = []
    replicate_weights: list[np.ndarray] = []
    for _ in range(draws):
        rw = _draw_weights(a, plan, rng)
        row = np.empty((len(ARMS), 3), dtype=float)
        valid = True
        for j, name in enumerate(ARMS):
            mask = test_masks[name]
            y = a.target[mask, endpoint]
            p_unc = predictions[name][1][mask]
            p_cal = predictions[name][2][mask]
            w = rw[mask]
            values = (
                _weighted_auc(y, p_unc, w),
                _weighted_auc(y, p_cal, w),
                _weighted_mean((p_cal - y) ** 2, w),
            )
            if any(v is None or not np.isfinite(v) for v in values):
                valid = False
                break
            row[j] = values
        if valid:
            primary_stats.append(row)
            replicate_weights.append(rw)
    if len(primary_stats) < minimum_valid:
        return {"status": "insufficient_bootstrap_support", "coverage": _coverage_summary(a, endpoint)}
    stats = np.asarray(primary_stats)
    contrasts: dict[str, dict[str, Any]] = {}
    for comparator in ("context", "raw"):
        cj = ARMS.index(comparator)
        bj = ARMS.index("bran")
        contrasts[f"bran_minus_{comparator}"] = {
            "delta_auroc_calibrated": float(point_metrics["bran"]["auroc_calibrated"] - point_metrics[comparator]["auroc_calibrated"]),
            "delta_auroc_calibrated_ci95": _ci(stats[:, bj, 1] - stats[:, cj, 1]),
            "delta_auroc_uncalibrated": float(point_metrics["bran"]["auroc_uncalibrated"] - point_metrics[comparator]["auroc_uncalibrated"]),
            "delta_auroc_uncalibrated_ci95": _ci(stats[:, bj, 0] - stats[:, cj, 0]),
            "delta_brier_calibrated": float(point_metrics["bran"]["brier_calibrated"] - point_metrics[comparator]["brier_calibrated"]),
            "delta_brier_calibrated_ci95": _ci(stats[:, bj, 2] - stats[:, cj, 2]),
        }
    metric_output: dict[str, dict[str, Any]] = {}
    for j, name in enumerate(ARMS):
        metric_output[name] = {
            "auroc_uncalibrated": float(point_metrics[name]["auroc_uncalibrated"]),
            "auroc_uncalibrated_ci95": _ci(stats[:, j, 0]),
            "auroc_calibrated": float(point_metrics[name]["auroc_calibrated"]),
            "auroc_calibrated_ci95": _ci(stats[:, j, 1]),
            "brier_calibrated": float(point_metrics[name]["brier_calibrated"]),
            "brier_calibrated_ci95": _ci(stats[:, j, 2]),
        }
    # Profile uses the same paired replicate weights as the endpoint metrics.
    result = {
        "status": "completed",
        "coverage": _coverage_summary(a, endpoint),
        "test_n_rounded_down_to_20": int(common_test_count // 20 * 20),
        "valid_bootstrap_draws_rounded_down_to_20": int(len(primary_stats) // 20 * 20),
        "metrics": metric_output,
        "contrasts": contrasts,
    }
    if endpoint == 0:
        result["profile"] = _profile_for_endpoint(
            a,
            endpoint,
            fit,
            a.weight,
            replicate_weights,
            predictions,
            minimum_valid,
        )
    return result


def _safe_number(value: Any, *, low: float = -np.inf, high: float = np.inf) -> None:
    _require(type(value) is float and np.isfinite(value) and low <= value <= high, "invalid_result_number")


def _safe_ci(value: Any, *, low: float = -np.inf, high: float = np.inf) -> None:
    _require(type(value) is list and len(value) == 2, "invalid_result_ci")
    _safe_number(value[0], low=low, high=high)
    _safe_number(value[1], low=low, high=high)
    _require(value[0] <= value[1], "invalid_result_ci_order")


def _validate_profile(profile: Mapping[str, Any]) -> None:
    _require(isinstance(profile, Mapping) and set(profile) <= {"status", "strata"}, "invalid_profile")
    status = profile.get("status")
    if status == "suppressed":
        _require(set(profile) == {"status"}, "invalid_suppressed_profile")
        return
    _require(status == "supported" and set(profile) == {"status", "strata"}, "invalid_profile_status")
    _require(set(profile["strata"]) == set(PROFILE_LABELS), "invalid_profile_strata")
    metric_names = (
        "retinal_finding_frequency",
        "observed_minus_context_predicted_frequency",
        "mean_bmi",
        "mean_sbp",
        "mean_dbp",
        "mean_age",
    )
    for values in profile["strata"].values():
        _require(set(values) == set(metric_names), "invalid_profile_metrics")
        for metric in metric_names:
            cell = values[metric]
            _require(set(cell) == {"value", "ci95"}, "invalid_profile_cell")
            if metric == "retinal_finding_frequency":
                _safe_number(cell["value"], low=0.0, high=1.0)
                _safe_ci(cell["ci95"], low=0.0, high=1.0)
            elif metric == "observed_minus_context_predicted_frequency":
                _safe_number(cell["value"], low=-1.0, high=1.0)
                _safe_ci(cell["ci95"], low=-1.0, high=1.0)
            elif metric == "mean_age":
                _safe_number(cell["value"], low=40.0, high=79.0)
                _safe_ci(cell["ci95"], low=40.0, high=79.0)
            else:
                _safe_number(cell["value"], low=0.0)
                _safe_ci(cell["ci95"], low=0.0)
            if metric in {"mean_bmi", "mean_sbp", "mean_dbp"}:
                _require(cell["value"] > 0.0 and cell["ci95"][0] > 0.0, "nonpositive_profile_physiology")


def _validate_coverage(coverage: Mapping[str, Any]) -> None:
    _require(isinstance(coverage, Mapping) and isinstance(coverage.get("status"), str), "invalid_coverage")
    status = coverage["status"]
    if status == "suppressed":
        _require(set(coverage) == {"status"}, "suppressed_coverage_leaks_fields")
        return
    if status == "complete":
        _require(set(coverage) == {"status", "available_fraction", "eligible_n_rounded_down_to_20"}, "invalid_complete_coverage")
        _safe_number(coverage["available_fraction"], low=0.0, high=1.0)
        _require(coverage["available_fraction"] == 1.0, "invalid_complete_fraction")
        count = coverage["eligible_n_rounded_down_to_20"]
        _require(type(count) is int and count >= 20 and count % 20 == 0, "invalid_coverage_count")
        return
    _require(status == "partial", "invalid_coverage_status")
    _require(set(coverage) == {"status", "eligible_n_rounded_down_to_20", "available_n_rounded_down_to_20"}, "invalid_partial_coverage")
    for key in ("eligible_n_rounded_down_to_20", "available_n_rounded_down_to_20"):
        count = coverage[key]
        _require(type(count) is int and count >= 20 and count % 20 == 0, "invalid_coverage_count")


def validate(a: Mapping[str, Any]) -> None:
    """Validate an aggregate result and reject altered values or arrays."""

    _require(isinstance(a, Mapping), "invalid_result_mapping")
    required = {"schema", "status", "positive_primary_contrast", "flags", "endpoints", "uncertainty"}
    _require(set(a) == required, "invalid_result_keys")
    _require(a["schema"] == SCHEMA, "invalid_result_schema")
    _require(type(a["positive_primary_contrast"]) is bool, "invalid_primary_flag")
    _require(a["flags"] == _RESULT_FLAGS, "invalid_result_flags")
    _require(a["uncertainty"] == "fixed_fit_paired_Rao_Wu_stratified_PSU_bootstrap", "invalid_uncertainty")
    _require(set(a["endpoints"]) == set(ENDPOINTS), "invalid_endpoint_keys")
    _require(a["status"] in ("completed", "unsupported_primary", "insufficient_primary_bootstrap"), "invalid_result_status")

    primary = a["endpoints"][ENDPOINTS[0]]
    _require(isinstance(primary, Mapping), "invalid_primary_endpoint")
    for endpoint_name, endpoint in a["endpoints"].items():
        _require(isinstance(endpoint, Mapping) and isinstance(endpoint.get("status"), str), "invalid_endpoint_result")
        if endpoint["status"] == "unsupported":
            _require(set(endpoint) == {"status", "coverage"}, "unsupported_endpoint_leaks_fields")
            _validate_coverage(endpoint["coverage"])
            continue
        if endpoint["status"] == "insufficient_bootstrap_support":
            _require(set(endpoint) == {"status", "coverage"}, "bootstrap_failure_leaks_fields")
            _validate_coverage(endpoint["coverage"])
            continue
        _require(endpoint["status"] == "completed", "invalid_endpoint_status")
        expected = {"status", "coverage", "test_n_rounded_down_to_20", "valid_bootstrap_draws_rounded_down_to_20", "metrics", "contrasts"}
        if endpoint_name == ENDPOINTS[0]:
            expected.add("profile")
        _require(set(endpoint) == expected, "invalid_completed_endpoint_keys")
        _validate_coverage(endpoint["coverage"])
        for key in ("test_n_rounded_down_to_20", "valid_bootstrap_draws_rounded_down_to_20"):
            _require(type(endpoint[key]) is int and endpoint[key] >= 20 and endpoint[key] % 20 == 0, "invalid_safe_count")
        _require(endpoint["test_n_rounded_down_to_20"] >= 40, "insufficient_completed_class_support")
        _require(set(endpoint["metrics"]) == set(ARMS), "invalid_metric_arms")
        metric_keys = {
            "auroc_uncalibrated",
            "auroc_uncalibrated_ci95",
            "auroc_calibrated",
            "auroc_calibrated_ci95",
            "brier_calibrated",
            "brier_calibrated_ci95",
        }
        for metric in endpoint["metrics"].values():
            _require(set(metric) == metric_keys, "invalid_metric_keys")
            _safe_number(metric["auroc_uncalibrated"], low=0.0, high=1.0)
            _safe_ci(metric["auroc_uncalibrated_ci95"], low=0.0, high=1.0)
            _safe_number(metric["auroc_calibrated"], low=0.0, high=1.0)
            _safe_ci(metric["auroc_calibrated_ci95"], low=0.0, high=1.0)
            _safe_number(metric["brier_calibrated"], low=0.0, high=1.0)
            _safe_ci(metric["brier_calibrated_ci95"], low=0.0, high=1.0)
        _require(set(endpoint["contrasts"]) == {"bran_minus_context", "bran_minus_raw"}, "invalid_contrasts")
        for comparator in ("context", "raw"):
            contrast = endpoint["contrasts"][f"bran_minus_{comparator}"]
            contrast_keys = {
                "delta_auroc_calibrated",
                "delta_auroc_calibrated_ci95",
                "delta_auroc_uncalibrated",
                "delta_auroc_uncalibrated_ci95",
                "delta_brier_calibrated",
                "delta_brier_calibrated_ci95",
            }
            _require(set(contrast) == contrast_keys, "invalid_contrast_keys")
            _safe_number(contrast["delta_auroc_calibrated"], low=-1.0, high=1.0)
            _safe_ci(contrast["delta_auroc_calibrated_ci95"], low=-1.0, high=1.0)
            _safe_number(contrast["delta_auroc_uncalibrated"], low=-1.0, high=1.0)
            _safe_ci(contrast["delta_auroc_uncalibrated_ci95"], low=-1.0, high=1.0)
            _safe_number(contrast["delta_brier_calibrated"], low=-1.0, high=1.0)
            _safe_ci(contrast["delta_brier_calibrated_ci95"], low=-1.0, high=1.0)
            for metric, key in (
                ("auroc_calibrated", "delta_auroc_calibrated"),
                ("auroc_uncalibrated", "delta_auroc_uncalibrated"),
                ("brier_calibrated", "delta_brier_calibrated"),
            ):
                expected_delta = endpoint["metrics"]["bran"][metric] - endpoint["metrics"][comparator][metric]
                _require(abs(contrast[key] - expected_delta) <= 1e-12, "contrast_metric_mismatch")
        if endpoint_name == ENDPOINTS[0]:
            _validate_profile(endpoint["profile"])

    if primary.get("status") == "completed":
        _require(a["status"] == "completed", "primary_status_mismatch")
        lower = primary["contrasts"]["bran_minus_context"]["delta_auroc_calibrated_ci95"][0]
        _require(a["positive_primary_contrast"] is (lower > 0.0), "primary_flag_mismatch")
    elif primary.get("status") == "insufficient_bootstrap_support":
        _require(a["status"] == "insufficient_primary_bootstrap" and not a["positive_primary_contrast"], "primary_bootstrap_status_mismatch")
    else:
        _require(a["status"] == "unsupported_primary" and not a["positive_primary_contrast"], "primary_support_status_mismatch")


def evaluate(
    d: Mapping[str, Any],
    *,
    draws: int = DEFAULT_DRAWS,
    minimum_valid: int = DEFAULT_MINIMUM_VALID,
    seed: int = DEFAULT_SEED,
    synthetic: bool = False,
) -> dict[str, Any]:
    """Fit the fixed readouts and return aggregates.

    ``synthetic=True`` is only for the synthetic tests and allows a smaller
    draw count or another seed. A non-synthetic call with changed bootstrap
    settings is rejected.
    """

    a = validate_inputs(d)
    _require(type(draws) is int and type(minimum_valid) is int and type(seed) is int, "invalid_bootstrap_controls")
    if synthetic:
        _require(draws >= 1 and 1 <= minimum_valid <= draws, "invalid_synthetic_bootstrap_controls")
    else:
        _require(draws == DEFAULT_DRAWS and minimum_valid == DEFAULT_MINIMUM_VALID and seed == DEFAULT_SEED, "nondefault_real_bootstrap_controls")

    endpoint_fits = [_fit_endpoint(a, i) for i in range(2)]
    endpoints = {
        ENDPOINTS[i]: _endpoint_result(a, i, fit, draws=draws, minimum_valid=minimum_valid, seed=seed)
        for i, fit in enumerate(endpoint_fits)
    }
    primary_status = endpoints[ENDPOINTS[0]]["status"]
    if primary_status == "completed":
        status = "completed"
        positive = False  # validate below sets/checks the exact CI relation.
        positive = bool(endpoints[ENDPOINTS[0]]["contrasts"]["bran_minus_context"]["delta_auroc_calibrated_ci95"][0] > 0.0)
    elif primary_status == "insufficient_bootstrap_support":
        status = "insufficient_primary_bootstrap"
        positive = False
    else:
        status = "unsupported_primary"
        positive = False
    result = {
        "schema": SCHEMA,
        "status": status,
        "positive_primary_contrast": positive,
        "flags": dict(_RESULT_FLAGS),
        "endpoints": endpoints,
        "uncertainty": "fixed_fit_paired_Rao_Wu_stratified_PSU_bootstrap",
    }
    validate(result)
    return result


__all__ = [
    "ARMS",
    "CONTEXT_FEATURES",
    "CONTEXT_DIM",
    "ENDPOINTS",
    "SCHEMA",
    "STATE_DIM",
    "LAB_DIM",
    "ContractError",
    "assign_roles",
    "evaluate",
    "fixed_roles",
    "validate",
    "validate_inputs",
]
