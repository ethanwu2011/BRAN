"""Rebuild of the fixed KNHANES exposure transforms (protocol section 5) and transport check T1.

Every fit and every point statistic is computed with the unchanged
knhanes_modalities functions and in the order ``knm_kernel.evaluate`` uses, so
the handgrip discovery estimates of attempt 1 must reappear exactly. The
fixed standardization is the weighted mean and SD the KNHANES model used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import f6x_paths  # noqa: F401
import d2r_kernel as DK
import knm_kernel as KN
import f6x_kernel as FK
import f6x_protocol as FP

GRIP = "handgrip_strength"


def require(ok: bool, code: str) -> None:
    if not ok:
        raise DK.ContractError(code)


@dataclass(frozen=True, repr=False)
class FrozenKnhanes:
    t: object
    rt: object
    mean: dict
    sd: dict
    q01: dict
    q99: dict

    def __repr__(self):
        return "<PrivateF6XFrozenKnhanes>"

    def __reduce__(self):
        raise TypeError("f6x_private_knhanes_not_serialisable")


def exposures(fk_or_t, rt, state, age, female, labs13) -> tuple[np.ndarray, np.ndarray]:
    """(n, 4) BRAN exposures in FP.EXPOSURES order and (n, 4) raw analogs in FP.RAW_EXPOSURES order."""
    t = fk_or_t.t if isinstance(fk_or_t, FrozenKnhanes) else fk_or_t
    rt = fk_or_t.rt if isinstance(fk_or_t, FrozenKnhanes) else rt
    s = np.asarray(state, dtype=np.float64)
    age = np.asarray(age, dtype=np.float64)
    female = np.asarray(female, dtype=np.float64)
    bran = np.column_stack((t.distance(s, age, female), t.shared(s)))
    raw = np.column_stack((rt.distance(labs13, age, female), rt.pcs(labs13)))
    return bran, raw


def _discovery(frame):
    return KN._blockset({"y2022": frame}, GRIP, ("y2022",), False)


def _discovery_betas(disc, ex_d, wd):
    _, sdy = KN.wmean_sd(disc.y, wd)
    yd = disc.y / sdy
    cd = disc.C.shape[1]
    out, moments = {}, {}
    for j in range(ex_d.shape[1]):
        mu, sd = KN.wmean_sd(ex_d[:, j], wd)
        ed = (ex_d[:, j] - mu) / sd
        out[j] = KN._beta(yd, np.column_stack((disc.C, ed)), wd, cd)
        moments[j] = (mu, sd)
    return out, moments


def rebuild(frame, states, targets: dict, P: dict) -> tuple[FrozenKnhanes | None, dict]:
    """Fit the y2022 transforms, replay attempt 1 and fix the standardization.

    Returns (fixed transforms or None on a replay mismatch, aggregate summary).
    """
    s64 = np.asarray(states, dtype=np.float64)
    require(s64.shape == (frame.n, 192) and np.isfinite(s64).all(), "f6x_knm_state_shape")
    t, _, _ = KN.fit_state_transform(s64, frame.age, frame.female, frame.healthy)
    rt, _, _ = KN.fit_raw_transform(frame.labs13, frame.age, frame.female, frame.healthy)
    disc = _discovery(frame)
    bran, raw = exposures(t, rt, s64, frame.age, frame.female, frame.labs13)
    ex_bran = KN._gather({"y2022": bran}, disc)
    ex_raw = KN._gather({"y2022": raw}, disc)
    wd = disc.w * 1.0
    betas_b, mom_b = _discovery_betas(disc, ex_bran, wd)
    betas_r, mom_r = _discovery_betas(disc, ex_raw, wd)
    mu_y, sd_y = KN.wmean_sd(disc.y, disc.w)
    recomputed = {
        "fit_frame_floor20": KN.floor20(frame.n)["n_floor20"],
        "healthy_reference_floor20": KN.floor20(int(frame.healthy.sum()))["n_floor20"],
        "pca_components": int(t.k),
        "pca_variance_explained": round(float(t.explained), 4),
        "grip_discovery_floor20": KN.floor20(disc.n)["n_floor20"],
        "grip_discovery_weighted_mean": round(float(mu_y), 4),
        "grip_discovery_weighted_sd": round(float(sd_y), 4),
        "discovery_beta_std": {**{e: KN._r(betas_b[j]) for j, e in enumerate(FP.EXPOSURES)},
                               **{e: KN._r(betas_r[j]) for j, e in enumerate(FP.RAW_EXPOSURES)}},
    }
    tol_b = P["knhanes_transform"]["replay_tolerance_beta"]
    tol_4 = P["knhanes_transform"]["replay_tolerance_4dp"]
    checks = {}
    for key in ("fit_frame_floor20", "healthy_reference_floor20", "pca_components", "grip_discovery_floor20"):
        checks["match_" + key.replace("_floor20", "")] = recomputed[key] == targets[key]
    for key in ("pca_variance_explained", "grip_discovery_weighted_mean", "grip_discovery_weighted_sd"):
        checks["match_" + key] = abs(recomputed[key] - targets[key]) <= tol_4
    for e, target in targets["discovery_beta_std"].items():
        value = recomputed["discovery_beta_std"].get(e)
        checks["match_beta_" + e] = value is not None and abs(value - target) <= tol_b
    ok = all(checks.values())
    shown = {k: (v or None) if k.endswith("_floor20") else v for k, v in recomputed.items()}
    summary = {"recomputed": shown, "checks": checks, "all_equal": ok,
               "transform_frame_participants_floor20": shown["fit_frame_floor20"]}
    if not ok:
        return None, summary
    mean, sd, q01, q99 = {}, {}, {}, {}
    for names, ex, mom in ((FP.EXPOSURES, ex_bran, mom_b), (FP.RAW_EXPOSURES, ex_raw, mom_r)):
        for j, e in enumerate(names):
            mean[e], sd[e] = float(mom[j][0]), float(mom[j][1])
            q01[e] = FK.weighted_quantile(ex[:, j], wd, 0.01)
            q99[e] = FK.weighted_quantile(ex[:, j], wd, 0.99)
    summary["frozen_standardisation"] = {e: {"mean": round(mean[e], 5), "sd": round(sd[e], 5)} for e in mean}
    summary["loadings_shared_pc2_knhanes_2022"] = lab_loadings(bran[:, FP.EXPOSURES.index("bran_shared_pc2")],
                                                               frame.labs13, frame.weight_itvex)
    return FrozenKnhanes(t, rt, mean, sd, q01, q99), summary


def lab_loadings(score, labs13, w) -> dict:
    """Weighted correlation of a score with each KNHANES lab (log for right-skewed analytes)."""
    x = KN.raw_transform_values(labs13)
    out = {}
    for j, name in enumerate(FP.K13_FIELDS):
        keep = np.isfinite(x[:, j])
        r = DK.weighted_corr(score[keep], x[keep, j], np.asarray(w)[keep]) if keep.sum() >= 20 else float("nan")
        out[name] = None if not np.isfinite(r) else round(float(r), 3)
    return out


def transport_t1(fk: FrozenKnhanes, frame, states_full, states_masked, labs13_masked, P: dict) -> dict:
    """Check T1. Weighted correlation between 13-field and 11-field exposures in the KNHANES 2022 frame."""
    full_b, full_r = exposures(fk, None, states_full, frame.age, frame.female, frame.labs13)
    mask_b, mask_r = exposures(fk, None, states_masked, frame.age, frame.female, labs13_masked)
    w = frame.weight_itvex
    corr = {}
    for names, a, b in ((FP.EXPOSURES, full_b, mask_b), (FP.RAW_EXPOSURES, full_r, mask_r)):
        for j, e in enumerate(names):
            corr[e] = DK.weighted_corr(a[:, j], b[:, j], w)
    threshold = P["transport"]["t1_min_weighted_corr"]
    gated = {e: bool(np.isfinite(corr[e]) and corr[e] >= threshold) for e in P["transport"]["gated_exposures"]}
    return {"weighted_corr_13_field_vs_11_field": {e: round(float(v), 4) for e, v in corr.items()},
            "threshold": threshold, "passed": gated}


def masked_discovery_betas(fk: FrozenKnhanes, frame, states_masked, labs13_masked) -> dict:
    """Secondary analysis 12. KNHANES 2022 discovery betas with the 11-field route and fixed standardization.

    Computed only in the outcome stage.
    """
    disc = _discovery(frame)
    bran, raw = exposures(fk, None, states_masked, frame.age, frame.female, labs13_masked)
    wd = disc.w * 1.0
    _, sdy = KN.wmean_sd(disc.y, wd)
    yd = disc.y / sdy
    cd = disc.C.shape[1]
    out = {}
    for names, ex in ((FP.EXPOSURES, KN._gather({"y2022": bran}, disc)), (FP.RAW_EXPOSURES,
                                                                          KN._gather({"y2022": raw}, disc))):
        for j, e in enumerate(names):
            ed = (ex[:, j] - fk.mean[e]) / fk.sd[e]
            out[e] = KN._r(KN._beta(yd, np.column_stack((disc.C, ed)), wd, cd))
    return out
