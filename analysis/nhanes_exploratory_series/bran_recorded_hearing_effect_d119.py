"""D119 association of the fixed profiles with recorded hearing in NHANES G, with survey inference."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import math
from types import MappingProxyType

import numpy as np
from scipy.stats import t as student_t

import bran_fatigue_grip_effect_d80 as d80
import bran_grip_lean_joint_effect_d87 as d87
from bran_nhanes_joint_labs_v1 import FIELDS as D2R_FIELDS


ERROR = "bran_recorded_hearing_effect_d119_invalid"
SCHEMA = "bran-recorded-hearing-effect-d119-v1"
EFFECT_KEYS = ("bran", "raw")
INTERVAL_PERCENT = 97.5
MIN_N = 200
MIN_RESIDUAL_DF = 20
RELATIVE_TOL = 1e-10
NOISE_COLUMNS = (
    (1, 7, 9),
    (1, 7, 9),
    (1, 3, 7, 9),
    (1, 7, 9),
)
RETAINED_FIELD_INDEX = tuple(
    index for index, name in enumerate(D2R_FIELDS)
    if name not in ("alt_got", "ast_got"))
REASONS = frozenset(("source", "support", "input_unavailable", "design",
                     "unestimable", "variance"))

INPUT_KEYS = frozenset({
    "seqn", "cycle", "eligible", "values21", "observed21",
    "age_value", "age_lower", "age_upper", "age_kind", "age_eligible",
    "age_years", "age_spline4", "female", "race", "education", "pir",
    "smoking", "observed_fraction19", "hba1c_percent", "bmi_kg_m2",
    "mean_systolic_mmhg", "speech_band_mean_dbhl", "higher_band_mean_dbhl",
    "higher_minus_speech_dbhl", "noise_categories", "noise_missing",
    "noise_row_present", "bran_score", "raw_score",
    "common_profile_state_available", "weight", "design_index",
    "roster_seqn", "roster_cycle", "roster_weight", "roster_stratum",
    "roster_psu", "source_supported",
})


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _frozen(value: np.ndarray) -> np.ndarray:
    array = np.array(value, copy=True, order="C")
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _array(value: object, shape: tuple[int, ...], kinds: str) -> np.ndarray:
    require(type(value) is np.ndarray and value.shape == shape
            and value.dtype.kind in kinds)
    return value


def _source_flag(value: object) -> bool:
    if type(value) is bool:
        return value
    require(type(value) is np.ndarray and value.shape == ()
            and value.dtype.kind == "b")
    return bool(value[()])


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    input_arrays: Mapping = field(repr=False)
    traces: Mapping = field(repr=False)
    aggregate: dict = field(repr=False)

    def __repr__(self) -> str:
        return "<PrivateD119RecordedHearingAnalysis withheld>"

    __str__ = __repr__

    def __reduce__(self):
        raise TypeError(ERROR)

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _unsupported(reason: str) -> dict:
    require(reason in REASONS)
    return {
        "status": "unsupported", "reason": reason,
        "beta_db_per_original_AI_reference_sd": None,
        "se_db": None,
        "ci97_5_low_db": None,
        "ci97_5_high_db": None,
        "higher_band_slope_db_per_original_AI_reference_sd": None,
        "speech_band_slope_db_per_original_AI_reference_sd": None,
        "p_unadjusted": 1.0,
        "p_holm": 1.0,
    }


def _validate(a: Mapping) -> tuple[int, int, bool]:
    require(isinstance(a, Mapping) and set(a) == INPUT_KEYS)
    source_supported = _source_flag(a["source_supported"])
    cycle = a["cycle"]
    require(type(cycle) is np.ndarray and cycle.ndim == 1
            and cycle.dtype.kind in "iu" and len(cycle) > 0
            and np.all(cycle == 1))
    n = len(cycle)
    for name in ("seqn", "age_kind", "female", "race", "education", "pir",
                 "smoking", "design_index"):
        _array(a[name], (n,), "iu")
    for name in ("age_value", "age_lower", "age_upper", "age_years",
                 "observed_fraction19", "hba1c_percent", "bmi_kg_m2",
                 "mean_systolic_mmhg", "speech_band_mean_dbhl",
                 "higher_band_mean_dbhl", "higher_minus_speech_dbhl",
                 "bran_score", "raw_score", "weight"):
        _array(a[name], (n,), "f")
    _array(a["age_spline4"], (n, 4), "f")
    _array(a["values21"], (n, 21), "f")
    _array(a["observed21"], (n, 21), "b")
    _array(a["eligible"], (n,), "b")
    _array(a["age_eligible"], (n,), "b")
    _array(a["common_profile_state_available"], (n,), "b")
    _array(a["noise_categories"], (n, 4), "i")
    _array(a["noise_missing"], (n, 4), "b")
    _array(a["noise_row_present"], (n, 4), "b")

    roster_seqn = a["roster_seqn"]
    require(type(roster_seqn) is np.ndarray and roster_seqn.ndim == 1
            and roster_seqn.dtype.kind in "iu" and len(roster_seqn) > 0)
    r = len(roster_seqn)
    for name in ("roster_cycle", "roster_stratum", "roster_psu"):
        _array(a[name], (r,), "iu")
    _array(a["roster_weight"], (r,), "f")
    require(np.all(a["seqn"] > 0) and np.all(roster_seqn > 0)
            and len(np.unique(a["seqn"])) == n
            and len(np.unique(roster_seqn)) == r
            and np.all(a["roster_cycle"] == 1)
            and np.all(a["roster_stratum"] > 0)
            and np.all(a["roster_psu"] > 0)
            and np.isfinite(a["roster_weight"]).all()
            and np.all(a["roster_weight"] > 0)
            and np.isfinite(a["weight"]).all()
            and np.all(a["weight"] >= 0))
    lookup = {int(key): i for i, key in enumerate(roster_seqn)}
    expected = np.asarray([lookup.get(int(key), -1) for key in a["seqn"]],
                          dtype=np.int64)
    index = a["design_index"]
    assigned = index >= 0
    require(np.array_equal(index, expected)
            and np.array_equal(assigned, a["weight"] > 0)
            and not np.any(a["eligible"] & ~assigned)
            and np.all((index >= -1) & (index < r))
            and len(np.unique(index[assigned])) == int(assigned.sum())
            and np.array_equal(roster_seqn[index[assigned]], a["seqn"][assigned])
            and np.array_equal(a["roster_cycle"][index[assigned]], cycle[assigned])
            and np.array_equal(a["roster_weight"][index[assigned]], a["weight"][assigned]))
    return n, r, source_supported


def _age_spline4(age: np.ndarray) -> np.ndarray:
    """Return the original four-column D2R natural spline basis."""
    x = np.asarray(age, dtype=np.float64)
    knots = np.asarray((40.0, 50.0, 60.0, 70.0, 85.0), dtype=np.float64) / 10.0
    t = x / 10.0
    last = knots[-1]

    def d(k: int) -> np.ndarray:
        return (np.clip(t - knots[k], 0, None) ** 3
                - np.clip(t - last, 0, None) ** 3) / (last - knots[k])

    big_k = len(knots)
    columns = [t - knots[0]]
    for k in range(big_k - 2):
        columns.append(d(k) - d(big_k - 2))
    return np.column_stack(columns)


def _nuisance(a: Mapping, ix: np.ndarray) -> np.ndarray:
    age = a["age_spline4"][ix]
    hba1c = a["hba1c_percent"][ix]
    bmi = a["bmi_kg_m2"][ix] / 5.0
    systolic = a["mean_systolic_mmhg"][ix] / 100.0
    parts = [
        np.ones((len(ix), 1), dtype=np.float64),
        age,
        a["female"][ix].astype(np.float64)[:, None],
    ]
    parts.extend((a["race"][ix] == level).astype(np.float64)[:, None]
                 for level in (1, 2, 4, 5))
    parts.extend((a["education"][ix] == level).astype(np.float64)[:, None]
                 for level in (0, 1, 3))
    parts.extend((a["pir"][ix] == level).astype(np.float64)[:, None]
                 for level in (0, 1, 3))
    parts.extend((a["smoking"][ix] == level).astype(np.float64)[:, None]
                 for level in (1, 2, 3))
    parts.append(a["observed_fraction19"][ix, None])
    for col, levels in enumerate(NOISE_COLUMNS):
        codes = a["noise_categories"][ix, col]
        missing = a["noise_missing"][ix, col]
        parts.extend((codes == level).astype(np.float64)[:, None]
                     for level in levels)
        parts.append(missing.astype(np.float64)[:, None])
    parts.extend((hba1c[:, None], (hba1c ** 2)[:, None],
                  bmi[:, None], (bmi ** 2)[:, None],
                  systolic[:, None], (systolic ** 2)[:, None]))
    result = np.column_stack(parts).astype(np.float64, copy=False)
    require(result.shape == (len(ix), 43))
    return result


def _valid_common_inputs(a: Mapping, ix: np.ndarray) -> bool:
    names = (
        "age_value", "age_years", "age_spline4",
        "observed_fraction19", "hba1c_percent", "bmi_kg_m2",
        "mean_systolic_mmhg", "speech_band_mean_dbhl", "higher_band_mean_dbhl",
        "higher_minus_speech_dbhl", "bran_score", "raw_score", "weight",
    )
    if not all(np.isfinite(a[name][ix]).all() for name in names):
        return False
    selected_values = a["values21"][ix]
    selected_observed = a["observed21"][ix]
    if not np.isfinite(selected_values[selected_observed]).all():
        return False
    if not np.isnan(selected_values[~selected_observed]).all():
        return False
    deferred = tuple(D2R_FIELDS.index(name) for name in ("alt_got", "ast_got"))
    if selected_observed[:, deferred].any():
        return False
    retained_observed = selected_observed[:, RETAINED_FIELD_INDEX]
    if not np.all(retained_observed.any(axis=1)):
        return False
    expected_fraction = retained_observed.mean(axis=1, dtype=np.float64)
    if not np.allclose(a["observed_fraction19"][ix], expected_fraction,
                       rtol=0, atol=1e-15):
        return False
    if not (np.isnan(a["age_lower"][ix]).all()
            and np.isnan(a["age_upper"][ix]).all()
            and np.all(a["age_eligible"][ix] & (a["age_kind"][ix] == 0)
                  & (a["age_years"][ix] >= 40)
                  & (a["age_years"][ix] <= 69)
                  & (a["age_years"][ix] == np.floor(a["age_years"][ix]))
                  & (a["age_value"][ix] == a["age_years"][ix]))):
        return False
    if not np.array_equal(a["age_spline4"][ix], _age_spline4(a["age_years"][ix])):
        return False
    if not (np.isin(a["female"][ix], (0, 1)).all()
            and np.isin(a["race"][ix], (1, 2, 3, 4, 5)).all()
            and np.isin(a["education"][ix], (0, 1, 2, 3)).all()
            and np.isin(a["pir"][ix], (0, 1, 2, 3)).all()
            and np.isin(a["smoking"][ix], (0, 1, 2, 3)).all()):
        return False
    if not (np.all(a["weight"][ix] > 0)
            and np.all(a["hba1c_percent"][ix] > 0)
            and np.all(a["bmi_kg_m2"][ix] > 0)
            and np.all(a["mean_systolic_mmhg"][ix] > 0)
            and np.all((a["speech_band_mean_dbhl"][ix] >= -10)
                       & (a["speech_band_mean_dbhl"][ix] <= 120))
            and np.all((a["higher_band_mean_dbhl"][ix] >= -10)
                       & (a["higher_band_mean_dbhl"][ix] <= 120))
            and np.allclose(a["higher_minus_speech_dbhl"][ix],
                            a["higher_band_mean_dbhl"][ix]
                            - a["speech_band_mean_dbhl"][ix],
                            rtol=0, atol=1e-12)):
        return False
    if not np.all(a["common_profile_state_available"][ix]):
        return False
    if not _valid_noise(a, ix):
        return False
    return True


def _valid_noise(a: Mapping, ix: np.ndarray) -> bool:
    codes = a["noise_categories"][ix]
    missing = a["noise_missing"][ix]
    present = a["noise_row_present"][ix]
    if np.any(~present & ~missing) or np.any(missing & (codes != -1)):
        return False
    for col, levels in enumerate(NOISE_COLUMNS):
        observed = ~missing[:, col]
        if not np.isin(codes[observed, col], (2, *levels)).all():
            return False
    return True


def _design(a: Mapping):
    require(len(np.unique(a["roster_stratum"])) >= 2)
    return d80._qualified_design(
        1, a["roster_cycle"], a["roster_stratum"], a["roster_psu"])


def _supported(beta: float, variance: float, df: int,
               higher: float, speech: float) -> dict:
    if not (math.isfinite(beta) and math.isfinite(variance) and variance > 0):
        return _unsupported("variance")
    se = math.sqrt(variance)
    critical = float(student_t.ppf(1 - .05 / (2 * len(EFFECT_KEYS)), df))
    p = float(2 * student_t.sf(abs(beta / se), df))
    low = float(beta - critical * se)
    high = float(beta + critical * se)
    if (not all(map(math.isfinite, (se, critical, p, low, high, higher, speech)))
            or se <= 0 or not low < beta < high or not 0 <= p <= 1):
        return _unsupported("unestimable")
    if not math.isclose(higher - speech, beta, rel_tol=1e-10, abs_tol=1e-10):
        return _unsupported("unestimable")
    return {
        "status": "supported", "reason": None,
        "beta_db_per_original_AI_reference_sd": float(beta),
        "se_db": float(se),
        "ci97_5_low_db": low,
        "ci97_5_high_db": high,
        "higher_band_slope_db_per_original_AI_reference_sd": float(higher),
        "speech_band_slope_db_per_original_AI_reference_sd": float(speech),
        "p_unadjusted": p,
        "p_holm": None,
    }


def _holm_all(effects: dict) -> None:
    ordered = sorted(EFFECT_KEYS, key=lambda key: effects[key]["p_unadjusted"])
    running = 0.0
    for i, key in enumerate(ordered):
        running = max(running, min(1.0, (len(EFFECT_KEYS) - i)
                                   * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def analyze_family(a: Mapping) -> PrivateAnalysis:
    """Estimate two fixed profile slopes without exporting participant rows."""
    try:
        n, _r, source_supported = _validate(a)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None

    normalized = {name: (_frozen(np.asarray(value, dtype=np.bool_))
                         if name == "source_supported" and type(value) is bool
                         else _frozen(value))
                  for name, value in a.items()}
    inputs = MappingProxyType(normalized)
    effects = {key: _unsupported("source") for key in EFFECT_KEYS}
    traces = {}
    if source_supported:
        ix = np.flatnonzero(a["eligible"])
        if len(ix) < MIN_N:
            effects = {key: _unsupported("support") for key in EFFECT_KEYS}
        elif not _valid_common_inputs(a, ix):
            effects = {key: _unsupported("input_unavailable") for key in EFFECT_KEYS}
        else:
            try:
                design, remap = _design(a)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception:
                effects = {key: _unsupported("design") for key in EFFECT_KEYS}
            else:
                index = remap[a["design_index"][ix]]
                if np.any(index < 0):
                    effects = {key: _unsupported("design") for key in EFFECT_KEYS}
                else:
                    weights = a["weight"][ix].astype(np.float64)
                    normalized_weight = weights / float(weights.mean())
                    context = _nuisance(a, ix)
                    if (context.shape != (len(ix), 43)
                            or not np.isfinite(context).all()
                            or not np.isfinite(normalized_weight).all()
                            or d87.MIN_RESIDUAL_DF != MIN_RESIDUAL_DF
                            or d87.RELATIVE_TOL != RELATIVE_TOL):
                        effects = {key: _unsupported("input_unavailable")
                                   for key in EFFECT_KEYS}
                    else:
                        try:
                            q, rank, root, threshold = d80._basis(
                                context, normalized_weight)
                        except (KeyboardInterrupt, SystemExit):
                            raise
                        except Exception:
                            effects = {key: _unsupported("unestimable")
                                       for key in EFFECT_KEYS}
                        else:
                            if len(ix) - rank - 1 < MIN_RESIDUAL_DF:
                                effects = {key: _unsupported("unestimable")
                                           for key in EFFECT_KEYS}
                            else:
                                traces = {"selected": _frozen(ix),
                                          "context": _frozen(context),
                                          "normalized_weight": _frozen(normalized_weight),
                                          "rank": int(rank),
                                          "design_df": int(design.df)}
                                y_diff = a["higher_minus_speech_dbhl"][ix]
                                for key, score_name in (
                                        ("bran", "bran_score"),
                                        ("raw", "raw_score")):
                                    score = a[score_name][ix].astype(np.float64)
                                    fit = d87._fit_projection(
                                        score, y_diff, q, rank, root, threshold)
                                    high_fit = d87._fit_projection(
                                        score, a["higher_band_mean_dbhl"][ix],
                                        q, rank, root, threshold)
                                    speech_fit = d87._fit_projection(
                                        score, a["speech_band_mean_dbhl"][ix],
                                        q, rank, root, threshold)
                                    if fit is None or high_fit is None or speech_fit is None:
                                        effects[key] = _unsupported("unestimable")
                                        continue
                                    if not math.isclose(
                                            high_fit["beta"] - speech_fit["beta"],
                                            fit["beta"], rel_tol=1e-10, abs_tol=1e-10):
                                        effects[key] = _unsupported("unestimable")
                                        continue
                                    meat = d80._survey_module().design_meat(
                                        fit["influence"], index, design)
                                    if meat.shape != (1, 1):
                                        effects[key] = _unsupported("variance")
                                        continue
                                    variance = float(meat[0, 0])
                                    cell = _supported(
                                        float(fit["beta"]), variance, int(design.df),
                                        float(high_fit["beta"]),
                                        float(speech_fit["beta"]))
                                    effects[key] = cell
                                    traces[key] = MappingProxyType({
                                        "fit": fit, "high_fit": high_fit,
                                        "speech_fit": speech_fit,
                                        "meat": _frozen(meat),
                                    })
    _holm_all(effects)
    aggregate = {
        "schema": SCHEMA,
        "status": "completed_fixed_family",
        "outcome": "initial_recorded_higher_minus_speech_band_mean_dbhl",
        "effect_units": "db_per_original_AI_reference_sd",
        "family_size": len(EFFECT_KEYS),
        "interval_percent": float(INTERVAL_PERCENT),
        "effects": effects,
        "full_mec_roster_taylor": True,
        "native_strata_and_psu": True,
        "frozen_original_profiles": True,
        "selected_recorded_threshold_domain_only": True,
        "patient_content_emitted": False,
    }
    validate_aggregate(aggregate)
    return PrivateAnalysis(inputs, MappingProxyType(traces), aggregate)


def validate_aggregate(value: object) -> bool:
    try:
        require(type(value) is dict and set(value) == {
            "schema", "status", "outcome", "effect_units", "family_size",
            "interval_percent", "effects", "full_mec_roster_taylor",
            "native_strata_and_psu", "frozen_original_profiles",
            "selected_recorded_threshold_domain_only", "patient_content_emitted"})
        require(value["schema"] == SCHEMA
                and value["status"] == "completed_fixed_family"
                and value["outcome"] == "initial_recorded_higher_minus_speech_band_mean_dbhl"
                and value["effect_units"] == "db_per_original_AI_reference_sd"
                and type(value["family_size"]) is int
                and value["family_size"] == len(EFFECT_KEYS)
                and type(value["interval_percent"]) is float
                and value["interval_percent"] == INTERVAL_PERCENT
                and all(value[name] is True for name in (
                    "full_mec_roster_taylor", "native_strata_and_psu",
                    "frozen_original_profiles", "selected_recorded_threshold_domain_only"))
                and value["patient_content_emitted"] is False)
        effects = value["effects"]
        require(type(effects) is dict and tuple(effects) == EFFECT_KEYS)
        required = set(_unsupported("source"))
        for cell in effects.values():
            require(type(cell) is dict and set(cell) == required
                    and cell["status"] in ("supported", "unsupported"))
            if cell["status"] == "unsupported":
                require(cell["reason"] in REASONS
                        and all(cell[name] is None for name in (
                            "beta_db_per_original_AI_reference_sd", "se_db",
                            "ci97_5_low_db", "ci97_5_high_db",
                            "higher_band_slope_db_per_original_AI_reference_sd",
                            "speech_band_slope_db_per_original_AI_reference_sd"))
                        and type(cell["p_unadjusted"]) is float
                        and type(cell["p_holm"]) is float
                        and cell["p_unadjusted"] == cell["p_holm"] == 1.0)
            else:
                require(cell["reason"] is None)
                beta, se, low, high, higher, speech, p, adjusted = (
                    cell[name] for name in (
                        "beta_db_per_original_AI_reference_sd", "se_db",
                        "ci97_5_low_db", "ci97_5_high_db",
                        "higher_band_slope_db_per_original_AI_reference_sd",
                        "speech_band_slope_db_per_original_AI_reference_sd",
                        "p_unadjusted", "p_holm"))
                require(all(type(x) is float and math.isfinite(x)
                            for x in (beta, se, low, high, higher, speech, p, adjusted))
                        and se > 0 and low < beta < high
                        and 0 <= p <= adjusted <= 1
                        and math.isclose(beta - low, high - beta,
                                         rel_tol=1e-12, abs_tol=1e-12)
                        and math.isclose(higher - speech, beta,
                                         rel_tol=1e-10, abs_tol=1e-10))
        expected = {key: dict(cell) for key, cell in effects.items()}
        _holm_all(expected)
        require(all(math.isclose(effects[key]["p_holm"], expected[key]["p_holm"],
                                 rel_tol=1e-12, abs_tol=1e-15)
                    for key in EFFECT_KEYS))
        json.dumps(value, sort_keys=True, allow_nan=False)
        return True
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return False


def validate_report(value: object) -> bool:
    """Validate the report schema."""
    require(validate_aggregate(value))
    return True


def same_private_analysis(left: PrivateAnalysis, right: PrivateAnalysis) -> bool:
    require(type(left) is PrivateAnalysis and type(right) is PrivateAnalysis)
    return (d87._same(left.input_arrays, right.input_arrays)
            and d87._same(left.traces, right.traces)
            and d87._same(left.aggregate, right.aggregate))
