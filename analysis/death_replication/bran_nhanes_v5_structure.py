"""Outcome-blind structure kernel for V5 states, fit on the discovery split.

The function takes finite state arrays only. It never receives outcomes,
phenotypes, identifiers, weights or survey design. Its report is a small
aggregate with no assignments, BIC values or bootstrap draws.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any
import warnings

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


_ERROR = "nhanes_v5_structure_contract_failed"
_K_VALUES = tuple(range(1, 7))
_BOOTSTRAP_DRAWS = 50
_MIN_BOOTSTRAP_CONVERGED = 45
_REPORT_KEYS = frozenset((
    "status", "selected_k", "discovery_group_support", "characterization_group_support",
    "bootstrap_converged", "ari_median", "ari_q025", "structure_gate", "encoder_fits",
    "outcomes_used", "novel_subtype_claim", "patient_level_output_emitted",
))
_STATUSES = frozenset((
    "supported", "scientific_nonconvergence", "no_subtype_k1", "unsupported_group_support",
    "unsupported_bootstrap_convergence", "unsupported_stability",
))


@dataclass(frozen=True, repr=False)
class StructureResult:
    """Fitted state and assignments. Only ``report`` holds aggregates."""

    labels_discovery: np.ndarray | None
    labels_characterization: np.ndarray | None
    scaler: StandardScaler | None
    pca: PCA | None
    gmm: GaussianMixture | None
    report: Mapping[str, object]

    def __repr__(self) -> str:
        return "<NHANESV5StructureResult private>"

    def __reduce__(self):
        raise TypeError(_ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(_ERROR)


def _states(value: object) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] < 1 or array.dtype.kind != "f":
        raise ValueError(_ERROR)
    result = np.asarray(array, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(_ERROR)
    return result


def _readonly(values: np.ndarray) -> np.ndarray:
    result = np.array(values, copy=True)
    result.setflags(write=False)
    return result


def _fit_candidate(discovery: np.ndarray, characterization: np.ndarray, k: int, random_state: int):
    """Fit the fixed preprocessing and GMM stack on discovery states only."""
    n_components = min(20, discovery.shape[1], discovery.shape[0] - 1)
    scaler = StandardScaler()
    discovery_scaled = scaler.fit_transform(discovery)
    characterization_scaled = scaler.transform(characterization)
    pca = PCA(n_components=n_components, whiten=False, svd_solver="full")
    discovery_reduced = pca.fit_transform(discovery_scaled)
    characterization_reduced = pca.transform(characterization_scaled)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gmm = GaussianMixture(
            n_components=k, covariance_type="diag", n_init=10, max_iter=500,
            reg_covar=1e-4, random_state=random_state,
        ).fit(discovery_reduced)
    return scaler, pca, gmm, gmm.predict(discovery_reduced), gmm.predict(characterization_reduced)


def _group_support(labels: np.ndarray, k: int) -> bool:
    return bool(labels.shape == (len(labels),) and np.bincount(labels, minlength=k).shape == (k,)
                and np.all(np.bincount(labels, minlength=k) >= 20))


def _bootstrap_aris(
    discovery: np.ndarray,
    characterization: np.ndarray,
    reference_characterization_labels: np.ndarray,
    k: int,
    seed: int,
) -> tuple[int, np.ndarray]:
    """Refit the pipeline with K fixed on each discovery bootstrap. K is not reselected."""
    rng = np.random.default_rng(seed)
    aris: list[float] = []
    for draw in range(_BOOTSTRAP_DRAWS):
        rows = rng.integers(0, len(discovery), size=len(discovery))
        try:
            _, _, mixture, _, labels = _fit_candidate(
                discovery[rows], characterization, k, seed + 50 + draw
            )
        except Exception:
            raise ValueError(_ERROR) from None
        if not bool(mixture.converged_):
            continue
        try:
            score = float(adjusted_rand_score(reference_characterization_labels, labels))
        except Exception:
            raise ValueError(_ERROR) from None
        if not math.isfinite(score):
            raise ValueError(_ERROR)
        aris.append(score)
    return len(aris), np.asarray(aris, dtype=np.float64)


def _report(
    status: str,
    selected_k: int | None,
    discovery_support: bool,
    characterization_support: bool,
    bootstrap_converged: int | None = None,
    ari_median: float | None = None,
    ari_q025: float | None = None,
) -> Mapping[str, object]:
    result = MappingProxyType({
        "status": status,
        "selected_k": selected_k,
        "discovery_group_support": discovery_support,
        "characterization_group_support": characterization_support,
        "bootstrap_converged": bootstrap_converged,
        "ari_median": ari_median,
        "ari_q025": ari_q025,
        "structure_gate": status == "supported",
        "encoder_fits": 0,
        "outcomes_used": False,
        "novel_subtype_claim": False,
        "patient_level_output_emitted": False,
    })
    validate_report(result)
    return result


def fit_structure(discovery: Any, characterization: Any, *, seed: int = 97301) -> StructureResult:
    """Choose K by discovery BIC, then test stability on characterization labels.

    K selection, scaling, PCA and GMM fitting use discovery states only. The
    characterization array is only transformed and predicted. It never
    affects BIC or preprocessing. Bootstrap GMM fits keep the selected K.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError(_ERROR)
    d, c = _states(discovery), _states(characterization)
    if len(d) < 120 or len(c) < 80 or d.shape[1] != c.shape[1]:
        raise ValueError(_ERROR)

    candidates: dict[int, tuple[StandardScaler, PCA, GaussianMixture, np.ndarray, np.ndarray]] = {}
    for k in _K_VALUES:
        try:
            candidate = _fit_candidate(d, c, k, seed + k)
        except Exception:
            raise ValueError(_ERROR) from None
        if not bool(candidate[2].converged_):
            return StructureResult(None, None, None, None, None, _report("scientific_nonconvergence", None, False, False))
        candidates[k] = candidate

    # Stable tuple ordering makes exact BIC ties select the smaller K.
    try:
        bics = {
            k: float(candidates[k][2].bic(candidates[k][1].transform(candidates[k][0].transform(d))))
            for k in _K_VALUES
        }
        if not all(math.isfinite(value) for value in bics.values()):
            raise ValueError(_ERROR)
        selected_k = min(_K_VALUES, key=lambda k: (bics[k], k))
    except Exception:
        raise ValueError(_ERROR) from None
    scaler, pca, gmm, labels_d, labels_c = candidates[selected_k]
    labels_d, labels_c = _readonly(labels_d), _readonly(labels_c)
    discovery_support = _group_support(labels_d, selected_k)
    characterization_support = _group_support(labels_c, selected_k)
    if selected_k == 1:
        return StructureResult(labels_d, labels_c, scaler, pca, gmm,
                               _report("no_subtype_k1", selected_k, discovery_support, characterization_support))
    if not (discovery_support and characterization_support):
        return StructureResult(labels_d, labels_c, scaler, pca, gmm,
                               _report("unsupported_group_support", selected_k, discovery_support, characterization_support))

    try:
        converged, aris = _bootstrap_aris(d, c, labels_c, selected_k, seed)
    except Exception:
        raise ValueError(_ERROR) from None
    if (type(converged) is not int or not 0 <= converged <= _BOOTSTRAP_DRAWS or
            type(aris) is not np.ndarray or aris.ndim != 1 or len(aris) != converged or
            not np.isfinite(aris).all()):
        raise ValueError(_ERROR)
    if converged < _MIN_BOOTSTRAP_CONVERGED:
        return StructureResult(labels_d, labels_c, scaler, pca, gmm,
                               _report("unsupported_bootstrap_convergence", selected_k, True, True))
    median, q025 = float(np.median(aris)), float(np.quantile(aris, 0.025))
    if median < 0.8 or q025 < 0.6:
        return StructureResult(labels_d, labels_c, scaler, pca, gmm,
                               _report("unsupported_stability", selected_k, True, True, converged, median, q025))
    return StructureResult(labels_d, labels_c, scaler, pca, gmm,
                           _report("supported", selected_k, True, True, converged, median, q025))


def validate_report(value: object) -> None:
    """Validate the exact schema of the aggregate report."""
    if not isinstance(value, Mapping) or set(value) != _REPORT_KEYS:
        raise ValueError(_ERROR)
    status = value.get("status")
    selected = value.get("selected_k")
    if status not in _STATUSES or (selected is not None and (type(selected) is not int or selected not in _K_VALUES)):
        raise ValueError(_ERROR)
    if status == "scientific_nonconvergence":
        if selected is not None:
            raise ValueError(_ERROR)
    elif type(selected) is not int:
        raise ValueError(_ERROR)
    if type(value.get("discovery_group_support")) is not bool or type(value.get("characterization_group_support")) is not bool:
        raise ValueError(_ERROR)
    boot, median, q025 = value.get("bootstrap_converged"), value.get("ari_median"), value.get("ari_q025")
    if boot is None:
        if median is not None or q025 is not None:
            raise ValueError(_ERROR)
    else:
        if type(boot) is not int or not (_MIN_BOOTSTRAP_CONVERGED <= boot <= _BOOTSTRAP_DRAWS):
            raise ValueError(_ERROR)
        if any(type(item) not in (int, float) or isinstance(item, bool) or not math.isfinite(float(item))
               for item in (median, q025)):
            raise ValueError(_ERROR)
    if type(value.get("structure_gate")) is not bool or value["structure_gate"] != (status == "supported"):
        raise ValueError(_ERROR)
    if value.get("encoder_fits") != 0 or value.get("outcomes_used") is not False or value.get("novel_subtype_claim") is not False or value.get("patient_level_output_emitted") is not False:
        raise ValueError(_ERROR)
    if boot is not None and not (-1.0 <= q025 <= median <= 1.0):
        raise ValueError(_ERROR)
    if status == "supported" and (boot is None or selected is None or selected < 2 or
                                    not (value["discovery_group_support"] and value["characterization_group_support"]) or
                                    median < 0.8 or q025 < 0.6):
        raise ValueError(_ERROR)
    if status in {"no_subtype_k1", "unsupported_group_support", "scientific_nonconvergence", "unsupported_bootstrap_convergence"} and boot is not None:
        raise ValueError(_ERROR)
    if status == "scientific_nonconvergence" and (value["discovery_group_support"] or value["characterization_group_support"]):
        raise ValueError(_ERROR)
    if status == "no_subtype_k1" and (selected != 1 or not value["discovery_group_support"] or
                                       not value["characterization_group_support"]):
        raise ValueError(_ERROR)
    if status == "unsupported_group_support" and (selected is None or selected == 1 or
                                                   (value["discovery_group_support"] and value["characterization_group_support"])):
        raise ValueError(_ERROR)
    if status == "unsupported_bootstrap_convergence" and (selected is None or selected < 2 or
                                                            not (value["discovery_group_support"] and value["characterization_group_support"])):
        raise ValueError(_ERROR)
    if status == "unsupported_stability" and (selected is None or selected < 2 or boot is None or
                                                not (value["discovery_group_support"] and value["characterization_group_support"]) or
                                                (median >= 0.8 and q025 >= 0.6)):
        raise ValueError(_ERROR)
