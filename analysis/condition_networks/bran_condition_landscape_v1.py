"""Condition-profile geometry for the condition landscape. No I/O, model, source or logging."""
from __future__ import annotations

from dataclasses import dataclass
import json
from types import MappingProxyType

import numpy as np


ERROR = "condition_landscape_input_or_result_invalid"
ROUTES = ("both", "clinical", "retinal")
N_CONDITIONS = 26
N_STATE = 192
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 20261021
MIN_VALID = 900
MIN_PEOPLE = 100
MIN_CLASS = 20
RANK_TOL = 1e-10
ESTIMABLE_TOL = 1e-8
PROFILE_STATUSES = frozenset(("supported", "population_unsupported", "class_support_unavailable",
                              "coefficient_unidentifiable", "zero_profile"))
PAIR_STATUSES = frozenset(("supported", "profile_unavailable", "interval_unavailable"))
DECLARATIONS = {
    "frame": "retained_R7_fold0",
    "population": "AI_READI_exposed_development_including_encoder_training_people",
    "held_out_validation": False,
    "encoder_refitted": False,
    "high_dimensional_profiles_released": False,
    "patient_level_output_emitted": False,
    "pointwise_intervals_not_discovery_family": True,
    "all_condition_pairs_prespecified": True,
    "edge_rule": "union_of_top3_positive_point_cosine_neighbours_fixed_order_ties",
    "bootstrap_draws": BOOTSTRAP_DRAWS,
    "bootstrap_seed": BOOTSTRAP_SEED,
    "minimum_valid_draws": MIN_VALID,
    "interval_level": 0.95,
    "scale_population": "common_non_test_development_combined_route",
}
PAIR_INDICES = tuple((i, j) for i in range(N_CONDITIONS) for j in range(i + 1, N_CONDITIONS))
_PAIR_LEFT = np.array([i for i, _ in PAIR_INDICES], dtype=np.int64)
_PAIR_RIGHT = np.array([j for _, j in PAIR_INDICES], dtype=np.int64)
INPUT_KEYS = frozenset(
    [f"state_{r}" for r in ROUTES] + [f"available_{r}" for r in ROUTES]
    + ["labels", "label_observed", "age_years", "age_reported", "site_code",
       "clinical_observation_fraction", "development"]
)


def _require(ok):
    if not ok:
        raise ValueError(ERROR)


def _frozen_array(value):
    a = np.ascontiguousarray(value)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, repr=False)
class PrivateAnalysis:
    _aggregate_json: str
    _private: object

    @property
    def aggregate(self):
        return json.loads(self._aggregate_json)

    def __repr__(self):
        return "<PrivateConditionLandscape>"

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR)


def _names_ok(names):
    return (type(names) in (tuple, list) and len(names) == N_CONDITIONS
            and all(type(s) is str and s and len(s) <= 120 and s.isprintable() for s in names)
            and len(set(names)) == N_CONDITIONS)


def _validate_inputs(arrays, endpoint_names, site_levels):
    _require(isinstance(arrays, (dict, MappingProxyType)) and set(arrays) == INPUT_KEYS)
    _require(_names_ok(endpoint_names))
    _require(type(site_levels) is tuple and len(site_levels) >= 1
             and all(type(x) is int for x in site_levels) and len(set(site_levels)) == len(site_levels))
    labels = arrays["labels"]
    _require(type(labels) is np.ndarray and labels.dtype == np.float64
             and labels.ndim == 2 and labels.shape[1] == N_CONDITIONS)
    n = len(labels)
    for name in ("labels", "label_observed"):
        a = arrays[name]
        _require(type(a) is np.ndarray and a.shape == (n, N_CONDITIONS)
                 and a.dtype == (np.float64 if name == "labels" else np.bool_))
    for name in ("age_years", "clinical_observation_fraction"):
        a = arrays[name]
        _require(type(a) is np.ndarray and a.shape == (n,) and a.dtype == np.float64)
    for name in ("age_reported", "development") + tuple(f"available_{r}" for r in ROUTES):
        a = arrays[name]
        _require(type(a) is np.ndarray and a.shape == (n,) and a.dtype == np.bool_)
    _require(type(arrays["site_code"]) is np.ndarray and arrays["site_code"].shape == (n,)
             and arrays["site_code"].dtype == np.int64)
    for route in ROUTES:
        a = arrays[f"state_{route}"]
        _require(type(a) is np.ndarray and a.shape == (n, N_STATE) and a.dtype == np.float64)
    common = (arrays["development"] & arrays["age_reported"] & arrays["label_observed"].all(axis=1)
              & np.logical_and.reduce([arrays[f"available_{r}"] for r in ROUTES]))
    y = labels[common]
    age = arrays["age_years"][common]
    fraction = arrays["clinical_observation_fraction"][common]
    _require(np.isfinite(y).all() and np.isin(y, (0.0, 1.0)).all()
             and np.isfinite(age).all() and np.isfinite(fraction).all()
             and ((fraction >= 0.0) & (fraction <= 1.0)).all()
             and np.isin(arrays["site_code"][common], site_levels).all())
    for route in ROUTES:
        _require(np.isfinite(arrays[f"state_{route}"][common]).all())
    return common


def _mean_scale(x):
    mean = x.mean(axis=0)
    centered = x - mean
    scale = np.sqrt(np.mean(centered * centered, axis=0))
    # Exact source constancy is not inferred from floating-point variance.
    constant = np.all(x == x[0:1], axis=0)
    scale = np.where(constant, 1.0, scale)
    _require(np.isfinite(mean).all() and np.isfinite(scale).all() and (scale > 0).all())
    return mean, scale


def _design(labels, age, fraction, sites, site_levels):
    context = np.column_stack((age, fraction))
    mean, scale = _mean_scale(context)
    standardized = (context - mean) / scale
    age_z, fraction_z = standardized.T
    x = np.column_stack((np.ones(len(labels)), labels, age_z, age_z * age_z,
                         *(sites == s for s in site_levels), fraction_z))
    _require(np.isfinite(x).all())
    return x, mean, scale


def _fit_profiles(design, states):
    """One multivariate fit through a stable SVD. Target coefficients are identified one by one."""
    n, p = design.shape
    rms = np.sqrt(np.mean(design * design, axis=0))
    rms = np.where(rms == 0.0, 1.0, rms)
    x = design / rms
    u, singular, vt = np.linalg.svd(x, full_matrices=False)
    retain = singular > RANK_TOL * singular[0]
    ur, sr, vr = u[:, retain], singular[retain], vt[retain]
    # The expected intercept and site redundancy is harmless. A disease
    # coefficient is reported only if its own position lies in the retained
    # row space.
    identity = np.eye(p)[:, 1:1 + N_CONDITIONS]
    omitted = identity - vr.T @ (vr @ identity)
    identifiable = np.linalg.norm(omitted, axis=0) <= ESTIMABLE_TOL
    if n <= int(retain.sum()):
        identifiable[:] = False
    centered = states - states.mean(axis=0, keepdims=True)
    centered[:, np.all(states == states[0:1], axis=0)] = 0.0
    coefficient = (vr.T @ ((ur.T @ centered) / sr[:, None])) / rms[:, None]
    profiles = coefficient[1:1 + N_CONDITIONS].reshape(N_CONDITIONS, len(ROUTES), N_STATE).transpose(1, 0, 2)
    _require(np.isfinite(profiles).all())
    return profiles, identifiable, int(retain.sum())


def _units(profiles, allowed):
    # Scale first to avoid overflow when computing the Euclidean norm.
    maximum = np.max(np.abs(profiles), axis=2)
    nonzero = maximum > 0
    scaled = np.divide(profiles, maximum[:, :, None], out=np.zeros_like(profiles),
                       where=nonzero[:, :, None])
    length = np.sqrt(np.sum(scaled * scaled, axis=2))
    valid = nonzero & np.isfinite(length) & (length > 0) & allowed[None, :]
    units = np.divide(scaled, length[:, :, None], out=np.zeros_like(scaled),
                      where=valid[:, :, None])
    return units, valid


def _cosines(units, valid):
    matrices = units @ units.transpose(0, 2, 1)
    values = np.clip(matrices[:, _PAIR_LEFT, _PAIR_RIGHT], -1.0, 1.0)
    paired = valid[:, _PAIR_LEFT] & valid[:, _PAIR_RIGHT]
    return np.where(paired, values, np.nan)


def _edge_union(point):
    neighbours = [[] for _ in range(N_CONDITIONS)]
    for k, (i, j) in enumerate(PAIR_INDICES):
        if np.isfinite(point[k]) and point[k] > 0.0:
            neighbours[i].append((float(point[k]), j))
            neighbours[j].append((float(point[k]), i))
    edges = set()
    for i, candidates in enumerate(neighbours):
        for _, j in sorted(candidates, key=lambda item: (-item[0], item[1]))[:3]:
            edges.add(tuple(sorted((i, j))))
    return [list(pair) for pair in sorted(edges)]


def _display(units, valid, point):
    display = {"status": "unavailable", "dimensions": 0, "axis_variance_fraction": [None, None],
               "retained_variance_fraction": None,
               "coordinates": {r: [None] * N_CONDITIONS for r in ROUTES},
               "edges": {r: _edge_union(point[k]) for k, r in enumerate(ROUTES)}}
    selected = units[0, valid[0]]
    if len(selected) < 2:
        return display, np.zeros(N_STATE), np.zeros((2, N_STATE))
    center = selected.mean(axis=0)
    if np.all(selected == selected[0:1]):
        return display, center, np.zeros((2, N_STATE))
    u, singular, vt = np.linalg.svd(selected - center, full_matrices=False)
    energy = singular * singular
    total = float(energy.sum())
    if not np.isfinite(total) or total == 0.0:
        return display, center, np.zeros((2, N_STATE))
    rank = int(np.count_nonzero(singular > RANK_TOL * singular[0]))
    dimensions = min(rank, 2)
    axes = np.zeros((2, N_STATE))
    fractions = [0.0, 0.0]
    for j in range(dimensions):
        axis = vt[j].copy()
        if axis[np.argmax(np.abs(axis))] < 0.0:
            axis *= -1.0
        axes[j] = axis
        fractions[j] = float(energy[j] / total)
    coordinates = (units - center) @ axes.T
    for r, route in enumerate(ROUTES):
        display["coordinates"][route] = [coordinates[r, i].tolist() if valid[r, i] else None
                                           for i in range(N_CONDITIONS)]
    display.update(status="available", dimensions=dimensions, axis_variance_fraction=fractions,
                   retained_variance_fraction=float(sum(fractions)))
    return display, center, axes


def _make_result(endpoint_names, people, statuses, point, draws, display, private):
    route_results = {}
    for r, route in enumerate(ROUTES):
        pairs = []
        for k, (i, j) in enumerate(PAIR_INDICES):
            cell = {"left": i, "right": j, "status": "profile_unavailable", "cosine": None,
                    "ci95_low": None, "ci95_high": None, "valid_draws": None}
            if np.isfinite(point[r, k]):
                finite = draws[:, r, k][np.isfinite(draws[:, r, k])]
                cell.update(status="interval_unavailable", cosine=float(point[r, k]), valid_draws=len(finite))
                if len(finite) >= MIN_VALID:
                    low, high = np.quantile(finite, (0.025, 0.975), method="linear")
                    cell.update(status="supported", ci95_low=float(low), ci95_high=float(high))
            pairs.append(cell)
        route_results[route] = {"profile_status": statuses[r], "pairs": pairs}
    aggregate = {"schema": "bran-condition-landscape-v1",
                 "status": "completed" if people >= MIN_PEOPLE else "unsupported_population",
                 "people_lower_bound": (people // 20) * 20 if people >= MIN_PEOPLE else None,
                 "endpoint_names": list(endpoint_names), "declarations": dict(DECLARATIONS),
                 "routes": route_results, "display": display}
    validate_aggregate(aggregate)
    return PrivateAnalysis(json.dumps(aggregate, sort_keys=True, separators=(",", ":"), allow_nan=False),
                           MappingProxyType({key: _frozen_array(value) for key, value in private.items()}))


def analyze(arrays, endpoint_names, site_levels):
    """Return an in-memory replay object and a separately serializable aggregate."""
    try:
        common = _validate_inputs(arrays, endpoint_names, site_levels)
        n = int(common.sum())
        private = {"common": common, "site_levels": np.array(site_levels, dtype=np.int64)}
        # Keep every supplied array in memory for exact replay, including
        # excluded inputs. Excluded inputs are never fitted, summarized or reported.
        private.update({f"input_{k}": v for k, v in arrays.items()})
        point = np.full((len(ROUTES), len(PAIR_INDICES)), np.nan)
        draws = np.full((BOOTSTRAP_DRAWS, len(ROUTES), len(PAIR_INDICES)), np.nan)
        statuses = [["population_unsupported"] * N_CONDITIONS for _ in ROUTES]
        if n < MIN_PEOPLE:
            display, center, axes = _display(np.zeros((3, N_CONDITIONS, N_STATE)),
                                            np.zeros((3, N_CONDITIONS), bool), point)
            private.update(point=point, bootstrap=draws, display_center=center, display_axes=axes)
            return _make_result(endpoint_names, n, statuses, point, draws, display, private)
        labels = arrays["labels"][common]
        means, scales = _mean_scale(arrays["state_both"][common])
        routes = [(arrays[f"state_{r}"][common] - means) / scales for r in ROUTES]
        states = np.concatenate(routes, axis=1)
        _require(np.isfinite(states).all())
        design, context_mean, context_scale = _design(labels, arrays["age_years"][common],
            arrays["clinical_observation_fraction"][common], arrays["site_code"][common], site_levels)
        profiles, identifiable, rank = _fit_profiles(design, states)
        cases = labels.sum(axis=0)
        release = (cases >= MIN_CLASS) & (n - cases >= MIN_CLASS)
        units, valid = _units(profiles, release & identifiable)
        for r in range(len(ROUTES)):
            statuses[r] = ["class_support_unavailable" if not release[i] else
                           "coefficient_unidentifiable" if not identifiable[i] else
                           "zero_profile" if not valid[r, i] else "supported"
                           for i in range(N_CONDITIONS)]
        point = _cosines(units, valid)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        if np.isfinite(point).any():
            for b in range(BOOTSTRAP_DRAWS):
                index = rng.integers(0, n, n)
                fitted, estimable, _ = _fit_profiles(design[index], states[index])
                sampled_units, sampled_valid = _units(fitted, release & estimable)
                draws[b] = _cosines(sampled_units, sampled_valid & valid)
        display, center, axes = _display(units, valid, point)
        private.update(state_mean=means, state_scale=scales, context_mean=context_mean,
                       context_scale=context_scale, design=design, standardized_states=states,
                       profiles=profiles, units=units, point=point, bootstrap=draws,
                       release=release, identifiable=identifiable, rank=np.array(rank),
                       display_center=center, display_axes=axes)
        return _make_result(endpoint_names, n, statuses, point, draws, display, private)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def _number(value):
    return type(value) is float and np.isfinite(value)


def validate_aggregate(value):
    try:
        _require(type(value) is dict and set(value) == {"schema", "status", "people_lower_bound",
                 "endpoint_names", "declarations", "routes", "display"})
        _require(value["schema"] == "bran-condition-landscape-v1"
                 and value["status"] in ("completed", "unsupported_population")
                 and _names_ok(value["endpoint_names"]))
        _require(type(value["declarations"]) is dict and set(value["declarations"]) == set(DECLARATIONS))
        for key, expected in DECLARATIONS.items():
            _require(type(value["declarations"][key]) is type(expected) and value["declarations"][key] == expected)
        count = value["people_lower_bound"]
        _require((value["status"] == "unsupported_population" and count is None)
                 or (value["status"] == "completed" and type(count) is int and count >= MIN_PEOPLE and count % 20 == 0))
        _require(type(value["routes"]) is dict and set(value["routes"]) == set(ROUTES))
        reconstructed = np.full((3, len(PAIR_INDICES)), np.nan)
        for r, route in enumerate(ROUTES):
            block = value["routes"][route]
            _require(type(block) is dict and set(block) == {"profile_status", "pairs"}
                     and type(block["profile_status"]) is list and len(block["profile_status"]) == N_CONDITIONS
                     and all(type(s) is str and s in PROFILE_STATUSES for s in block["profile_status"])
                     and type(block["pairs"]) is list and len(block["pairs"]) == len(PAIR_INDICES))
            if count is None:
                _require(all(s == "population_unsupported" for s in block["profile_status"]))
            else:
                _require("population_unsupported" not in block["profile_status"])
            for k, ((i, j), cell) in enumerate(zip(PAIR_INDICES, block["pairs"], strict=True)):
                _require(type(cell) is dict and set(cell) == {"left", "right", "status", "cosine",
                         "ci95_low", "ci95_high", "valid_draws"}
                         and type(cell["left"]) is int and cell["left"] == i
                         and type(cell["right"]) is int and cell["right"] == j
                         and type(cell["status"]) is str and cell["status"] in PAIR_STATUSES)
                supported = block["profile_status"][i] == block["profile_status"][j] == "supported"
                if not supported:
                    _require(cell["status"] == "profile_unavailable"
                             and all(cell[key] is None for key in ("cosine", "ci95_low", "ci95_high", "valid_draws")))
                    continue
                _require(cell["status"] in ("supported", "interval_unavailable")
                         and _number(cell["cosine"]) and -1.0 <= cell["cosine"] <= 1.0
                         and type(cell["valid_draws"]) is int and 0 <= cell["valid_draws"] <= BOOTSTRAP_DRAWS)
                reconstructed[r, k] = cell["cosine"]
                if cell["status"] == "supported":
                    _require(cell["valid_draws"] >= MIN_VALID and _number(cell["ci95_low"])
                             and _number(cell["ci95_high"]) and -1.0 <= cell["ci95_low"] <= cell["ci95_high"] <= 1.0)
                else:
                    _require(cell["valid_draws"] < MIN_VALID and cell["ci95_low"] is None and cell["ci95_high"] is None)
        display = value["display"]
        _require(type(display) is dict and set(display) == {"status", "dimensions", "axis_variance_fraction",
                 "retained_variance_fraction", "coordinates", "edges"}
                 and display["status"] in ("available", "unavailable")
                 and type(display["dimensions"]) is int
                 and type(display["axis_variance_fraction"]) is list and len(display["axis_variance_fraction"]) == 2
                 and type(display["coordinates"]) is dict and set(display["coordinates"]) == set(ROUTES)
                 and type(display["edges"]) is dict and set(display["edges"]) == set(ROUTES))
        if display["status"] == "unavailable":
            _require(display["dimensions"] == 0 and display["axis_variance_fraction"] == [None, None]
                     and display["retained_variance_fraction"] is None)
        else:
            fractions = display["axis_variance_fraction"]
            _require(display["dimensions"] in (1, 2) and all(_number(x) and 0 <= x <= 1 for x in fractions)
                     and _number(display["retained_variance_fraction"])
                     and 0 < display["retained_variance_fraction"] <= 1.0 + 1e-12
                     and abs(sum(fractions) - display["retained_variance_fraction"]) <= 1e-12)
        for r, route in enumerate(ROUTES):
            coordinates = display["coordinates"][route]
            edges = display["edges"][route]
            _require(type(coordinates) is list and len(coordinates) == N_CONDITIONS
                     and type(edges) is list
                     and all(type(pair) is list and len(pair) == 2
                             and all(type(i) is int for i in pair) for pair in edges)
                     and edges == _edge_union(reconstructed[r]))
            for i, coordinate in enumerate(coordinates):
                expected = display["status"] == "available" and value["routes"][route]["profile_status"][i] == "supported"
                _require((not expected and coordinate is None) or
                         (expected and type(coordinate) is list and len(coordinate) == 2 and all(_number(x) for x in coordinate)))
        return True
    except Exception:
        raise ValueError(ERROR) from None


def exact_private_equal(first, second):
    try:
        return (type(first) is PrivateAnalysis and type(second) is PrivateAnalysis
                and first._aggregate_json == second._aggregate_json
                and set(first._private) == set(second._private)
                and all(first._private[k].dtype == second._private[k].dtype
                        and np.array_equal(first._private[k], second._private[k], equal_nan=True)
                        for k in first._private))
    except Exception:
        return False
