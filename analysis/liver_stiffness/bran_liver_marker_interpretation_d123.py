"""D123 liver-marker interpretation along the fixed D121 directions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
import math

import numpy as np
from scipy.stats import t as student_t

import bran_liver_marker_source_d123 as source123
import bran_liver_stiffness_effect_d121 as original
import bran_liver_stiffness_source_d121 as source121


ERROR = "bran_liver_marker_interpretation_d123_invalid"
GUARD_ERROR = "bran_liver_marker_interpretation_d123_residual_guard"
SCHEMA = "bran-liver-marker-interpretation-d123-effect-v1"
BRANCHES = ("bran", "raw")
EFFECTS = ("bran_extended", "raw_extended", "bran_change", "raw_change")
BASE_REFERENCES = ("bran_base", "raw_base")
MARKERS = ("plt", "albumin", "bilirubin_total")
FAMILY_SIZE = 4
INTERVAL_PERCENT = 98.75
MIN_N = 200
MIN_RESIDUAL_DF = 20
RESIDUAL_GUARD_TOL = 1e-8
REASONS = frozenset({"support", "design", "unestimable", "variance"})
INPUT_KEYS = original.INPUT_KEYS | {"values21"}
EXTENDED_NUMERIC = (
    "log_coefficient", "se_log", "ci98_75_low_log", "ci98_75_high_log",
    "percent_difference", "ci98_75_low_percent_difference", "ci98_75_high_percent_difference",
)
CHANGE_NUMERIC = (
    "log_coefficient_change", "se_log_change", "ci98_75_low_log_change", "ci98_75_high_log_change",
)
META_KEYS = {"status", "reason", "n", "df", "p_unadjusted", "p_holm"}


def _require(condition):
    if not bool(condition):
        raise ValueError(ERROR) from None


def _copy_public(value):
    if isinstance(value, Mapping):
        return {key: _copy_public(item) for key, item in value.items()}
    return value


@dataclass(frozen=True, slots=True, repr=False)
class PrivateAnalysis:
    _input_arrays: Mapping = field(repr=False)
    _support: Mapping = field(repr=False)
    _common_l: np.ndarray = field(repr=False)
    _attachments: Mapping = field(repr=False)
    _scores: Mapping = field(repr=False)
    _trace: Mapping = field(repr=False)
    _aggregate: Mapping = field(repr=False)

    @property
    def aggregate(self):
        return _copy_public(self._aggregate)

    def __repr__(self):
        return "<PrivateD123Analysis withheld>"

    __str__ = __repr__

    def __reduce_ex__(self, _protocol):
        raise TypeError(ERROR)


def _validate(arrays, support):
    _require(isinstance(arrays, Mapping) and set(arrays) == INPUT_KEYS
             and isinstance(support, Mapping) and set(support) == {"primary"}
             and type(support["primary"]) is bool)
    old_arrays = {key: arrays[key] for key in original.INPUT_KEYS}
    n = original._validate_shapes(old_arrays)
    source_arrays = {key: arrays[key] for key in source121._ARRAY_DTYPES}
    private = source121.restore_cache_arrays(source_arrays)
    qualified = source123.qualify(private)
    _require(dict(qualified.support) == dict(support))
    common = source123.common_mask(arrays)
    _require(np.array_equal(common, qualified.common_l))
    if support["primary"]:
        eligible = arrays["eligible"]
        for name in ("state192", "raw86"):
            value = arrays[name]
            _require(np.isfinite(value[eligible]).all() and np.isnan(value[~eligible]).all())
        raw = arrays["raw86"][eligible]
        _require(np.isin(raw[:, 43:], (0.0, 1.0)).all()
                 and np.all(raw[:, :43][raw[:, 43:] == 0] == 0))
    return n, common


def _unsupported(reason, kind):
    _require(reason in REASONS and kind in ("extended", "change"))
    result = dict(status="unsupported", reason=reason, n=None, df=None,
                  p_unadjusted=1.0, p_holm=1.0)
    result.update({key: None for key in (EXTENDED_NUMERIC if kind == "extended" else CHANGE_NUMERIC)})
    return result


def _base_reference(fit):
    result = dict(available=False, log_coefficient=None, percent_difference=None)
    if fit["status"] != "supported":
        return result
    try:
        percent = float(100 * math.expm1(fit["coefficient"]))
    except OverflowError:
        return result
    if math.isfinite(percent):
        return dict(available=True, log_coefficient=float(fit["coefficient"]), percent_difference=percent)
    return result


def _guard_attachment(arrays, j_ix, attachment, fit_trace):
    """Reject an unstable reconstruction. The original learner is never replaced."""
    try:
        _require(attachment.status == "supported")
        weight = original._normalized_weights(arrays["weight"][j_ix])
        _require(weight is not None)
        context = original._base_nuisance(arrays, j_ix, "stiffness")
        span = original._svd_span(context, weight)
        _require(span is not None)
        root, q = span[0], span[2]
        p = attachment.feature_count
        standardized = fit_trace["standardized_features"]
        fitted_x, fitted_y = fit_trace["feature_residual"], fit_trace["outcome_residual"]
        _require(standardized.shape == fitted_x.shape == (len(j_ix), p)
                 and fitted_y.shape == (len(j_ix),))
        xw = root[:, None] * standardized
        yw = root * np.log(arrays["stiffness"][j_ix])
        reference_x = xw - q @ (q.T @ xw)
        reference_y = yw - q @ (q.T @ yw)
        difference_x = float(np.linalg.norm(root[:, None] * fitted_x - reference_x))
        difference_y = float(np.linalg.norm(root * fitted_y - reference_y))
        norm_x, norm_y = float(np.linalg.norm(xw)), float(np.linalg.norm(yw))
        _require(all(math.isfinite(v) for v in (difference_x, difference_y, norm_x, norm_y))
                 and difference_x <= RESIDUAL_GUARD_TOL * max(1.0, norm_x)
                 and difference_y <= RESIDUAL_GUARD_TOL * max(1.0, norm_y))
        return dict(feature_discrepancy=difference_x, outcome_discrepancy=difference_y,
                    feature_reference_norm=norm_x, outcome_reference_norm=norm_y,
                    rank=span[5], threshold=span[6])
    except Exception:
        raise ValueError(GUARD_ERROR) from None


def _context(arrays, ix, extended):
    context = original._base_nuisance(arrays, ix, "stiffness")
    if extended:
        columns = [context]
        for name in MARKERS:
            marker = np.log(arrays["values21"][ix, source121.CANONICAL21.index(name)])
            columns.extend((marker[:, None], (marker**2)[:, None]))
        context = np.column_stack(columns)
    _require(context.shape == (len(ix), 20 if extended else 14) and np.isfinite(context).all())
    return context


def _failed_fit(reason):
    return dict(status="unsupported", reason=reason)


def _fit(arrays, ix, scores, extended, design):
    context = _context(arrays, ix, extended)
    weight = original._normalized_weights(arrays["weight"][ix])
    if weight is None:
        return _failed_fit("unestimable")
    score = scores[ix]
    base_span = original._svd_span(context, weight)
    full_span = original._svd_span(np.column_stack((context, score)), weight)
    if base_span is None or full_span is None:
        return _failed_fit("design")
    if full_span[5] != base_span[5] + 1:
        return _failed_fit("unestimable")
    if len(ix) - full_span[5] < MIN_RESIDUAL_DF:
        return _failed_fit("design")
    root, q, qfull = np.sqrt(weight), base_span[2], full_span[2]
    sw = root * score
    residual_score = sw - q @ (q.T @ sw)
    denominator = float(residual_score @ residual_score)
    if not math.isfinite(denominator) or denominator <= 0:
        return _failed_fit("unestimable")
    yw = root * np.log(arrays["stiffness"][ix])
    residual_y = yw - q @ (q.T @ yw)
    coefficient = float(residual_score @ residual_y / denominator)
    full_residual = yw - qfull @ (qfull.T @ yw)
    influence = residual_score * full_residual / denominator
    variance_parts = original._taylor_variance(influence, ix, design, len(arrays["cycle"]))
    if variance_parts is None or not math.isfinite(coefficient):
        return _failed_fit("variance")
    variance, roster_influence, totals, centered = variance_parts
    return dict(status="supported", reason=None, n=int(len(ix)), df=int(design["df"]),
                coefficient=coefficient, variance=variance, influence=influence,
                roster_influence=roster_influence, cluster_totals=totals, cluster_centered=centered,
                context=context, weight=weight, score=score, full_residual_weighted=full_residual,
                score_residual_weighted=residual_score, context_rank=base_span[5], full_rank=full_span[5])


def _extended_fit(arrays, ix, scores, design, base):
    context = _context(arrays, ix, True)
    # Separate SVDs of exactly identical models can produce tiny positive
    # paired variances from roundoff. Reuse the fit only for structural exact
    # constants or duplicate base columns, without a numerical tolerance.
    redundant = all(
        np.all(column == column[0])
        or any(np.array_equal(column, existing) for existing in context[:, :14].T)
        for column in context[:, 14:].T
    )
    if redundant:
        return dict(base, context=context, exact_redundant_context=True)
    return _fit(arrays, ix, scores, True, design)


def _inferential_record(coefficient, variance, n, df, kind):
    if (not math.isfinite(coefficient) or not math.isfinite(variance) or variance <= 0):
        return _unsupported("variance", kind)
    se = math.sqrt(variance)
    critical = float(student_t.ppf(.99375, df))
    p = float(2 * student_t.sf(abs(coefficient / se), df))
    low, high = coefficient - critical * se, coefficient + critical * se
    if not all(math.isfinite(v) for v in (se, critical, p, low, high)):
        return _unsupported("variance", kind)
    result = dict(status="supported", reason=None, n=int(n), df=int(df),
                  p_unadjusted=p, p_holm=1.0)
    if kind == "change":
        result.update(log_coefficient_change=float(coefficient), se_log_change=float(se),
                      ci98_75_low_log_change=float(low), ci98_75_high_log_change=float(high))
    else:
        try:
            percents = [float(100 * math.expm1(v)) for v in (coefficient, low, high)]
        except OverflowError:
            return _unsupported("variance", kind)
        if not all(math.isfinite(v) for v in percents):
            return _unsupported("variance", kind)
        result.update(log_coefficient=float(coefficient), se_log=float(se),
                      ci98_75_low_log=float(low), ci98_75_high_log=float(high),
                      percent_difference=percents[0], ci98_75_low_percent_difference=percents[1],
                      ci98_75_high_percent_difference=percents[2])
    return result


def _extended_record(fit):
    if fit["status"] != "supported":
        return _unsupported(fit["reason"], "extended")
    return _inferential_record(fit["coefficient"], fit["variance"], fit["n"], fit["df"], "extended")


def _paired_record(base, extended, ix, design, n_rows):
    if extended["status"] != "supported":
        return _unsupported(extended["reason"], "change"), {}
    if base["status"] != "supported":
        return _unsupported(base["reason"], "change"), {}
    _require(base["n"] == extended["n"] and base["df"] == extended["df"]
             and np.array_equal(base["weight"], extended["weight"]))
    influence = extended["influence"] - base["influence"]
    coefficient = extended["coefficient"] - base["coefficient"]
    variance_parts = original._taylor_variance(influence, ix, design, n_rows)
    if variance_parts is None:
        return _unsupported("variance", "change"), dict(influence=influence)
    variance, roster_influence, totals, centered = variance_parts
    record = _inferential_record(coefficient, variance, base["n"], base["df"], "change")
    return record, dict(coefficient=coefficient, variance=variance, influence=influence,
                        roster_influence=roster_influence, cluster_totals=totals,
                        cluster_centered=centered)


def _holm(effects):
    running = 0.0
    for index, key in enumerate(sorted(EFFECTS, key=lambda name: effects[name]["p_unadjusted"])):
        running = max(running, min(1.0, (FAMILY_SIZE - index) * effects[key]["p_unadjusted"]))
        effects[key]["p_holm"] = float(running)


def analyze(arrays: Mapping, support: Mapping) -> PrivateAnalysis:
    """Rebuild the fixed cycle J attachments and fit only the new common cycle L question."""
    try:
        n, common = _validate(arrays, support)
        effects = {key: _unsupported("support", "extended" if key.endswith("extended") else "change")
                   for key in EFFECTS}
        references = {key: dict(available=False, log_coefficient=None, percent_difference=None)
                      for key in BASE_REFERENCES}
        attachments, scores, trace = {}, {}, {}
        if support["primary"]:
            j_ix = np.flatnonzero(arrays["eligible"] & (arrays["cycle"] == 1))
            eligible_ix = np.flatnonzero(arrays["eligible"])
            common_ix = np.flatnonzero(common)
            design = original._full_roster_design(arrays)
            _require(design is not None and len(common_ix) >= MIN_N)
            trace["design"] = design
            for branch in BRANCHES:
                attachment, fit_trace = original._learn_attachment(arrays, j_ix, branch)
                attachments[branch] = attachment
                trace[branch] = {"J": fit_trace}
                vector = np.full(n, np.nan)
                scores[branch] = vector
                if attachment.status != "supported":
                    _require(attachment.reason in REASONS)
                    for kind in ("extended", "change"):
                        effects[f"{branch}_{kind}"] = _unsupported(attachment.reason, kind)
                    continue
                trace[branch]["guard"] = _guard_attachment(arrays, j_ix, attachment, fit_trace)
                scored = original._score(attachment, arrays, eligible_ix)
                if scored is None or scored.shape != (len(eligible_ix),) or not np.isfinite(scored).all():
                    for kind in ("extended", "change"):
                        effects[f"{branch}_{kind}"] = _unsupported("unestimable", kind)
                    continue
                vector[eligible_ix] = scored
                base = _fit(arrays, common_ix, vector, False, design)
                extended = _extended_fit(arrays, common_ix, vector, design, base)
                references[f"{branch}_base"] = _base_reference(base)
                effects[f"{branch}_extended"] = _extended_record(extended)
                if effects[f"{branch}_extended"]["status"] == "supported":
                    change, paired_trace = _paired_record(base, extended, common_ix, design, n)
                else:
                    change = _unsupported(effects[f"{branch}_extended"]["reason"], "change")
                    paired_trace = {}
                effects[f"{branch}_change"] = change
                trace[branch].update(base=base, extended=extended, paired=paired_trace)
        _holm(effects)
        aggregate = dict(schema=SCHEMA, family_size=FAMILY_SIZE, interval_percent=INTERVAL_PERCENT,
                         effects=effects, base_references=references)
        _require(validate_aggregate(aggregate))
        return PrivateAnalysis(original._freeze_private(arrays), original._freeze_private(support),
                               original._immutable_array(common), original._freeze_private(attachments),
                               original._freeze_private(scores), original._freeze_private(trace),
                               original._freeze_private(aggregate))
    except Exception as error:
        if type(error) is ValueError and error.args == (GUARD_ERROR,):
            raise ValueError(GUARD_ERROR) from None
        raise ValueError(ERROR) from None


def validate_aggregate(value) -> bool:
    try:
        if (not isinstance(value, Mapping) or set(value) != {
                "schema", "family_size", "interval_percent", "effects", "base_references"}
                or type(value["schema"]) is not str or value["schema"] != SCHEMA
                or type(value["family_size"]) is not int or value["family_size"] != FAMILY_SIZE
                or type(value["interval_percent"]) is not float or value["interval_percent"] != INTERVAL_PERCENT):
            return False
        effects, references = value["effects"], value["base_references"]
        if (not isinstance(effects, Mapping) or set(effects) != set(EFFECTS)
                or not isinstance(references, Mapping) or set(references) != set(BASE_REFERENCES)):
            return False
        supported = []
        for key in EFFECTS:
            kind = "extended" if key.endswith("extended") else "change"
            numeric = EXTENDED_NUMERIC if kind == "extended" else CHANGE_NUMERIC
            item = effects[key]
            if not isinstance(item, Mapping) or set(item) != META_KEYS | set(numeric) or type(item["status"]) is not str:
                return False
            if item["status"] == "unsupported":
                if (type(item["reason"]) is not str or item["reason"] not in REASONS
                        or any(item[k] is not None for k in (*numeric, "n", "df"))
                        or type(item["p_unadjusted"]) is not float or item["p_unadjusted"] != 1.0
                        or type(item["p_holm"]) is not float or item["p_holm"] != 1.0):
                    return False
                continue
            if (item["status"] != "supported" or item["reason"] is not None
                    or type(item["n"]) is not int or item["n"] < MIN_N
                    or type(item["df"]) is not int or item["df"] <= 0
                    or not all(type(item[k]) is float and math.isfinite(item[k]) for k in (*numeric, "p_unadjusted", "p_holm"))
                    or not 0 <= item["p_unadjusted"] <= 1 or not 0 <= item["p_holm"] <= 1):
                return False
            supported.append(item)
            beta, se, low, high = (item[k] for k in numeric[:4])
            if se <= 0:
                return False
            critical = float(student_t.ppf(.99375, item["df"]))
            expected = (beta - critical * se, beta + critical * se,
                        float(2 * student_t.sf(abs(beta / se), item["df"])))
            if not all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
                       for a, b in zip((low, high, item["p_unadjusted"]), expected, strict=True)):
                return False
            if kind == "extended":
                if not all(math.isclose(item[k], 100 * math.expm1(v), rel_tol=1e-12, abs_tol=1e-12)
                           for k, v in zip(numeric[4:], (beta, low, high), strict=True)):
                    return False
        if supported and any(item["n"] != supported[0]["n"] or item["df"] != supported[0]["df"] for item in supported):
            return False
        expected_effects = {key: dict(effects[key]) for key in EFFECTS}
        _holm(expected_effects)
        if not all(math.isclose(effects[key]["p_holm"], expected_effects[key]["p_holm"],
                                rel_tol=0, abs_tol=1e-15) for key in EFFECTS):
            return False
        for branch in BRANCHES:
            reference = references[f"{branch}_base"]
            if (not isinstance(reference, Mapping) or set(reference) != {"available", "log_coefficient", "percent_difference"}
                    or type(reference["available"]) is not bool):
                return False
            if reference["available"]:
                if (not all(type(reference[k]) is float and math.isfinite(reference[k]) for k in ("log_coefficient", "percent_difference"))
                        or not math.isclose(reference["percent_difference"], 100 * math.expm1(reference["log_coefficient"]), rel_tol=1e-12, abs_tol=1e-12)):
                    return False
            elif reference["log_coefficient"] is not None or reference["percent_difference"] is not None:
                return False
            paired = effects[f"{branch}_change"]
            extended = effects[f"{branch}_extended"]
            if paired["status"] == "supported":
                if (extended["status"] != "supported" or not reference["available"]
                        or not math.isclose(paired["log_coefficient_change"], extended["log_coefficient"] - reference["log_coefficient"], rel_tol=1e-12, abs_tol=1e-12)):
                    return False
        return True
    except Exception:
        return False


def _equal(left, right):
    if type(left) is np.ndarray and type(right) is np.ndarray:
        return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()
    if type(left) is original.PrivateAttachment and type(right) is original.PrivateAttachment:
        return all(_equal(getattr(left, f.name), getattr(right, f.name)) for f in fields(original.PrivateAttachment))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return set(left) == set(right) and all(_equal(left[k], right[k]) for k in left)
    if type(left) is float and type(right) is float:
        return np.float64(left).tobytes() == np.float64(right).tobytes()
    return type(left) is type(right) and left == right


def exact_private_equal(left, right) -> bool:
    if type(left) is not PrivateAnalysis or type(right) is not PrivateAnalysis:
        return False
    return all(_equal(getattr(left, f.name), getattr(right, f.name)) for f in fields(PrivateAnalysis))
