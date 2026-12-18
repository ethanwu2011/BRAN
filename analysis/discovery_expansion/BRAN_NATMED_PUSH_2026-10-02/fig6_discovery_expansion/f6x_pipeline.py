"""F6X pipeline shared by selftest and execute modes.

Order of work, fixed by DISCOVERY_PROTOCOL.md.
  1. AI-READI Stage A. Pairs 1 to 5 when Part B is requested, otherwise pair 1 only. The pair 1 direction
     hashes must equal D2R attempt 3 or the run stops before any NHANES input.
  2. D2R NHANES frames and 19-field states. The attempt 3 Stage B projection summary must be reproduced
     exactly or the run stops before any outcome-free extra or outcome file is read.
  3. KNHANES transform rebuild with replay gate R-K and transport gate T1 (Parts A and D).
  4. NHANES route K13 states, exposures and transport gate T2 (Parts A and D).
  5. Part B Stage A checks. Every check is recorded, then the phase gates_evaluated is logged.
  6. Outcome files. NHANES grip (Part A) and NCHS linked mortality (Parts B, C and D).
Only aggregate summaries leave this module.
"""
from __future__ import annotations

import numpy as np

import f6x_paths  # noqa: F401
import d2r_kernel as DK
import d2r_pipeline as PIPE
import d2r_survey as S
from d2r_nhanes import FIELDS
import f6x_bindings as FB
import f6x_kernel as FK
import f6x_knhanes as KH
import f6x_outcomes as OUT
import f6x_protocol as FP
import f6x_sources as SRC
import f6x_stage_a as STA

C0918 = "nhanes_2009_2018"
C0508 = "nhanes_2005_2008"


def require(ok: bool, code: str) -> None:
    if not ok:
        raise DK.ContractError(code)


def _r(v, nd=4):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


# Stage B projection of every fixed pair (outcome-free)
def stage_b_pairs(frames: dict, states: dict, axes: STA.PairAxes) -> tuple[dict, dict]:
    private, summary = {}, {}
    for name, frame in frames.items():
        state, available = states[name]
        rows = PIPE._domain0(frame, available)
        require(rows.sum() >= 200, "d2r_stage_b_domain_too_small_" + name)
        w = frame.weight[rows]
        block = state[rows][:, DK.BLOOD_INDEX].astype(np.float64)
        age = frame.age_years[rows]
        logv, obs = DK.log_labs(frame.values21[rows], frame.observed21[rows], FIELDS)
        raw_z = DK.apply_raw_scaler(axes.scaler, logv, obs)
        zs, zrs, per = [], [], {}
        for j, (f, rf) in enumerate(zip(axes.frozen, axes.raw_frozen)):
            score = DK.apply_frozen(f, block, age)
            raw_score = DK.apply_frozen(rf, raw_z, age)
            m, sd = DK.weighted_mean(score, w), DK.weighted_sd(score, w)
            rm, rsd = DK.weighted_mean(raw_score, w), DK.weighted_sd(raw_score, w)
            require(sd > 0 and rsd > 0, "d2r_stage_b_score_degenerate")
            zs.append((score - m) / sd)
            zrs.append((raw_score - rm) / rsd)
            spread = DK.spread_summary(f, score, w)
            per[f"pair_{j + 1}"] = {
                "_spread_exact": spread,
                "spread": {k: round(v, 4) for k, v in spread.items()},
                "weighted_corr_score_with_age": _r(DK.weighted_corr(score, age, w)),
                "weighted_corr_score_with_raw_comparator": _r(DK.weighted_corr(score, raw_score, w)),
                "weighted_corr_score_with_pair_1": _r(DK.weighted_corr(zs[-1], zs[0], w)),
                "field_loadings_weighted": DK.field_loadings(score, logv, obs, w),
            }
        private[name] = {"rows": rows, "z": zs, "z_raw": zrs}
        summary[name] = {"domain_participants_floor20": DK.floor20(rows.sum()), "pairs": per}
    return private, summary


def _full(n, rows, values):
    out = np.full(n, np.nan)
    out[rows] = values
    return out


# Pipeline
def run_discovery(backend, d2r: FB.D2RBinding, knm: FB.KnmBinding | None, P: dict, parts: tuple, progress,
                  override: bool = False) -> dict:
    log = PIPE.PhaseLog(progress)
    D2P = d2r.parameters
    want = set(parts)
    res = {"parts_requested": list(parts), "grip_files_opened": False, "mortality_files_opened": False,
           "override_run_outcomes_even_if_gates_fail": bool(override)}

    # 1. Stage A in AI-READI
    log("stage_a_sources")
    A = backend.stage_a(log)
    if "B" in want:
        b_summary, axes, b_gate_inputs = STA.stage_a_pairs(A, D2P, P["part_b"]["pairs_computed"], log)
    else:
        log("stage_a_pair1_recompute")
        axes, b_summary, b_gate_inputs = STA.freeze_pair1(A, D2P), None, None
    del A
    replay = {"frozen_direction_sha256": axes.frozen[0].sha256,
              "matches_attempt3_frozen_direction": axes.frozen[0].sha256 == d2r.frozen_sha256,
              "matches_attempt3_raw_comparator_direction": axes.raw_frozen[0].sha256 == d2r.raw_sha256}
    res["d2r_replay"] = replay
    if not (replay["matches_attempt3_frozen_direction"] and replay["matches_attempt3_raw_comparator_direction"]):
        log("refused_d2r_frozen_direction_mismatch")
        res.update({"status": "refused_d2r_frozen_direction_mismatch", "phase_log": log.entries})
        return res
    part_b_ok = True
    if b_summary is not None:
        pr = STA.pair1_replay(b_summary, d2r.stage_a)
        replay["pair1_statistics"] = pr
        part_b_ok = pr["all_equal"]
        res["part_b_stage_a"] = b_summary

    # 2. D2R NHANES frames and states
    log("stage_b_inputs_outcome_free")
    frames = backend.nhanes_frames(log)
    log("stage_b_state_inference")
    states = backend.nhanes_states(frames, log)
    log("stage_b_projection_replay")
    _, b_check = PIPE.stage_b_scores(frames, states, axes.frozen[0], axes.raw_frozen[0], axes.scaler)
    for item in b_check.values():
        del item["_spread_exact"]
    same = {name: FB.normalise(b_check[name]) == FB.normalise(d2r.stage_b_cohorts.get(name)) for name in b_check}
    for name in d2r.stage_b_cohorts:
        same.setdefault(name, False)
    replay["attempt3_stage_b_projection_replay_identical"] = same
    if not same or not all(same.values()):
        log("refused_stage_b_replay_mismatch")
        res.update({"status": "refused_stage_b_replay_mismatch", "phase_log": log.entries})
        return res
    private19, pairs_b = stage_b_pairs(frames, states, axes)
    del states
    res["stage_b_pairs"] = {name: {"domain_participants_floor20": v["domain_participants_floor20"],
                                   "pairs": {k: {kk: vv for kk, vv in p.items() if kk != "_spread_exact"}
                                             for k, p in v["pairs"].items()}}
                            for name, v in pairs_b.items()}

    # 3 and 4. KNHANES transforms and route K13
    ad = want & {"A", "D"}
    kctx = None
    if ad:
        kctx = _knhanes_and_route(backend, knm, frames, private19, P, want, log, res)

    # 5. Part B checks
    b_gates = None
    if "B" in want:
        spread = {f"pair_{j + 1}": {name: pairs_b[name]["pairs"][f"pair_{j + 1}"]["_spread_exact"]
                                    for name in pairs_b}
                  for j in range(len(b_gate_inputs))}
        b_gates = STA.pair_gates(b_gate_inputs, spread, D2P)
        res["part_b_gates"] = b_gates
        res["part_b_pair1_replay_ok"] = part_b_ok
    log("gates_evaluated")

    # 6. Outcomes
    outcomes = {}
    if "A" in want:
        outcomes["part_a"] = _part_a(backend, frames, kctx, P, override, log, res)
    mortality = None
    if want & {"B", "C", "D"}:
        d_any = bool("D" in want and kctx is not None and kctx.get("ok")
                     and any(_gated(kctx, "D", override)[0].values()))
        b_any = bool("B" in want and part_b_ok and b_gates is not None
                     and (override or _any_pair_passed(b_gates, P)))
        need_mortality = b_any or "C" in want or d_any
        if need_mortality:
            log("outcome_linkage_mortality")
            mortality = backend.mortality(frames)
            res["mortality_files_opened"] = True
    if "B" in want:
        outcomes["part_b"] = _part_b(frames, private19, mortality, b_gates, part_b_ok, D2P, P, override, log)
    if "C" in want:
        outcomes["part_c"] = _part_c(frames, private19, mortality, D2P, P, log)
    if "D" in want:
        outcomes["part_d"] = _part_d(frames, private19, mortality, kctx, D2P, P, override, log)
    res["outcomes"] = outcomes
    log("aggregate")
    res["status"] = "completed"
    res["phase_log"] = log.entries
    return res


def _knhanes_and_route(backend, knm, frames, private19, P, want, log, res) -> dict:
    log("knhanes_transform_rebuild")
    frame_k = backend.knhanes_y2022(log)
    st_k = backend.knhanes_states(frame_k.physiological)
    fk, ksum = KH.rebuild(frame_k, st_k, knm.targets, P)
    res["knhanes_transform"] = ksum
    if fk is None:
        log("refused_knhanes_transform_replay_mismatch")
        return {"ok": False, "status": "refused_knhanes_transform_replay_mismatch"}
    log("knhanes_transport_t1")
    phys_m = SRC.mask_alt_ast(frame_k.physiological)
    st_km = backend.knhanes_states(phys_m)
    labs13_m = SRC.labs13_from_physiology(phys_m)
    t1 = KH.transport_t1(fk, frame_k, st_k, st_km, labs13_m, P)
    res["transport_t1"] = t1

    log("nhanes_route_k13")
    f = frames[C0918]
    letters = tuple(sorted(set((FP.PART_A_CYCLES if "A" in want else ()) + (FP.PART_D_CYCLES if "D" in want else ())),
                           key=lambda c: tuple(FP.CYCLE_FOLDERS).index(c)))
    extras = backend.nhanes_extras(f, letters, "A" in want, log)
    dom = SRC.k13_domain(f, letters, extras.pregnant)
    require(dom.sum() >= 200, "f6x_k13_domain_too_small")
    phys = SRC.k13_physiology(f, dom, extras.fasting_hours)
    st, av = backend.k13_states(phys)
    require(bool(np.all(av)), "f6x_k13_state_unavailable_in_domain")
    labs13 = SRC.labs13_from_physiology(phys)
    b_rows, r_rows = KH.exposures(fk, None, st, f.age_value[dom], f.female[dom].astype(np.float64), labs13)
    bran = np.full((f.n, 4), np.nan)
    raw = np.full((f.n, 4), np.nan)
    bran[dom], raw[dom] = b_rows, r_rows
    z13 = np.full((f.n, len(FP.K13_FIELDS)), np.nan)
    obs13 = np.zeros((f.n, len(FP.K13_FIELDS)), bool)
    zz, oo = fk.rt.z(labs13)
    z13[dom], obs13[dom] = zz, oo
    route = {"letters": list(letters), "domain_participants_floor20": DK.floor20(dom.sum()),
             "glucose_shown_fraction": _r(float(phys["observed"][:, SRC.GLUCOSE_SLOT].mean())),
             "fields_shown": [n for n in FP.K13_FIELDS if n not in FP.NHANES_DEFERRED]}
    bran_alt = None
    if "A" in want and extras.alt_ast is not None:
        dom_a = dom & np.isin(f.cycle_index, SRC.cycle_codes(FP.PART_A_CYCLES))
        phys2 = SRC.k13_physiology(f, dom_a, extras.fasting_hours, alt_ast=extras.alt_ast)
        st2, av2 = backend.k13_states(phys2)
        require(bool(np.all(av2)), "f6x_k13_alt_ast_state_unavailable")
        b2, _ = KH.exposures(fk, None, st2, f.age_value[dom_a], f.female[dom_a].astype(np.float64),
                             SRC.labs13_from_physiology(phys2))
        bran_alt = np.full((f.n, 4), np.nan)
        bran_alt[dom_a] = b2

    log("nhanes_transport_t2")
    codes_a = SRC.cycle_codes(FP.PART_A_CYCLES)
    domains = {}
    if "A" in want:
        domains["part_a_primary_65_79"] = dom & np.isin(f.cycle_index, codes_a) & (f.age_value >= 65)
    if "D" in want:
        domains["part_d_40_79"] = dom & private19[C0918]["rows"]
    t2 = {}
    for dname, rows in domains.items():
        item = {"participants_floor20": DK.floor20(rows.sum()), "exposures": {}}
        w = f.weight[rows]
        for names, mat in ((FP.EXPOSURES, bran), (FP.RAW_EXPOSURES, raw)):
            for j, e in enumerate(names):
                v = mat[rows, j]
                ratio = DK.weighted_sd(v, w) / fk.sd[e] if rows.sum() >= 20 else float("nan")
                outside = (float(np.sum(w * ((v < fk.q01[e]) | (v > fk.q99[e]))) / np.sum(w))
                           if rows.sum() >= 20 else float("nan"))
                item["exposures"][e] = {"sd_ratio_to_knhanes": _r(ratio),
                                        "weighted_fraction_outside_knhanes_central_98": _r(outside),
                                        "_ratio": ratio}
        lo, hi = P["transport"]["t2_sd_ratio_range"]
        item["passed"] = {e: bool(np.isfinite(item["exposures"][e]["_ratio"])
                                  and lo <= item["exposures"][e]["_ratio"] <= hi)
                          for e in P["transport"]["gated_exposures"]}
        for e in item["exposures"]:
            del item["exposures"][e]["_ratio"]
        t2[dname] = item
    res["transport_t2"] = t2
    res["route_k13"] = route
    gated = {}
    for part, dname in (("A", "part_a_primary_65_79"), ("D", "part_d_40_79")):
        if dname in t2:
            gated[part] = {e: bool(t1["passed"][e] and t2[dname]["passed"][e])
                           for e in P["transport"]["gated_exposures"]}
    res["transport_gates_passed"] = gated
    return {"ok": True, "frozen": fk, "frame_k": frame_k, "states_k_masked": st_km, "labs13_k_masked": labs13_m,
            "dom": dom, "bran": bran, "raw": raw, "z13": z13, "obs13": obs13, "extras": extras,
            "bran_alt": bran_alt, "gated": gated, "domains": domains}


def _gated(kctx, part, override):
    g = dict(kctx["gated"].get(part, {}))
    if override:
        return {e: True for e in g}, any(not v for v in g.values())
    return g, False


def _part_a(backend, frames, kctx, P, override, log, res) -> dict:
    if kctx is None or not kctx.get("ok"):
        return {"status": (kctx or {}).get("status", "not_run"), "grip_files_opened": False}
    f = frames[C0918]
    gated, exploratory = _gated(kctx, "A", override)
    if not any(gated.values()):
        return {"status": "not_run_transport_gates_failed", "grip_files_opened": False}
    log("outcome_linkage_grip")
    grip = backend.grip(f, FP.PART_A_CYCLES)
    res["grip_files_opened"] = True
    design, dindex = SRC.cycle_design(f, FP.PART_A_CYCLES)
    codes = SRC.cycle_codes(FP.PART_A_CYCLES)
    rows40 = kctx["dom"] & np.isin(f.cycle_index, codes)
    ctx = {"frame": f, "rows_primary": rows40 & (f.age_value >= 65), "rows_40_79": rows40,
           "combined": grip[:, 0], "maximum": grip[:, 1], "bran": kctx["bran"], "raw": kctx["raw"],
           "frozen": kctx["frozen"], "extras": kctx["extras"], "z13": kctx["z13"], "obs13": kctx["obs13"],
           "design": design, "design_index": dindex, "bran_alt_ast": kctx["bran_alt"], "gated": gated}
    log("part_a_models")
    out = OUT.part_a_models(ctx, P)
    out["status"] = "completed_exploratory_gates_failed_flag_set" if exploratory else "completed"
    out["design_df"] = int(design.df)
    out["knhanes_2022_discovery_betas_11_field_route"] = KH.masked_discovery_betas(
        kctx["frozen"], kctx["frame_k"], kctx["states_k_masked"], kctx["labs13_k_masked"])
    rows = ctx["rows_primary"]
    w = f.weight[rows]
    pc2 = kctx["bran"][rows, FP.EXPOSURES.index("bran_shared_pc2")]
    logv, obs = DK.log_labs(f.values21[rows], f.observed21[rows], FIELDS)
    out["descriptive"] = {
        "shared_pc2_loadings_on_19_log_labs_nhanes": DK.field_loadings(pc2, logv, obs, w),
        "shared_pc2_loadings_on_13_labs_knhanes_2022": res.get("knhanes_transform", {}).get(
            "loadings_shared_pc2_knhanes_2022"),
    }
    return out


def _cox_setup(frames, mortality, name):
    frame = frames[name]
    return frame, mortality[name], S.make_design(frame.design_stratum, frame.design_psu)


def _any_pair_passed(gates, P) -> bool:
    return any(gates[f"pair_{k}"]["all_passed"] for k in P["part_b"]["pairs_tested"])


def _no_reading() -> dict:
    return {"tracks_death": False, "beyond_19_raw_labs": False, "distinct_from_red_cell_axis": False}


def _part_b(frames, private19, mortality, gates, pair1_ok, D2P, P, override, log) -> dict:
    pb = D2P["stage_b"]
    if not pair1_ok:
        return {"status": "refused_pair1_statistics_replay_mismatch"}
    if not override and not _any_pair_passed(gates, P):
        # No tested pair passed Stage A, so Part B opens no outcome file and fits no model.
        labels = [f"pair_{k}" for k in P["part_b"]["pairs_tested"]]
        holm = S.holm({label: 1.0 for label in labels})
        return {"status": "not_run_stage_a_gates_failed", "family_size": len(labels), "holm_adjusted_p": holm,
                "pairs": {label: {"status": "not_run_stage_a_gates_failed", "holm_p_value": holm.get(label),
                                  "reading": _no_reading()} for label in labels},
                "replication_2005_2008": {}}
    out = {"pairs": {}, "replication_2005_2008": {}}
    pvals = {}
    exploratory = False
    frame, mort, design = _cox_setup(frames, mortality, C0918)
    rows0 = private19[C0918]["rows"]
    rows = OUT.analytic_rows(frame, rows0, mort)
    pv = private19[C0918]
    z1 = _full(frame.n, rows0, pv["z"][0])[rows]
    ev = mort.dead[rows]
    for k in P["part_b"]["pairs_tested"]:
        label = f"pair_{k}"
        if not gates[label]["all_passed"] and not override:
            out["pairs"][label] = {"status": "not_run_stage_a_gates_failed"}
            pvals[label] = 1.0
            continue
        exploratory = exploratory or not gates[label]["all_passed"]
        log.progress("part_b_cox", label)
        zk = _full(frame.n, rows0, pv["z"][k - 1])[rows]
        zrk = _full(frame.n, rows0, pv["z_raw"][k - 1])[rows]
        specs = {"base": ([(label, zk)], False),
                 "base_plus_raw_labs": ([(label, zk)], True),
                 "raw_comparator_base": ([("raw_" + label, zrk)], False),
                 "bran_and_raw_comparator_base": ([(label, zk), ("raw_" + label, zrk)], False),
                 "bran_and_red_cell_axis_base": ([(label, zk), ("red_cell_axis", z1)], False)}
        entry = OUT.cox_endpoint(frame, rows, mort, ev, pb["minimum_events"]["all_cause"], design, specs,
                                 pb["sparse_cell_rule"])
        entry["gates_passed"] = gates[label]["all_passed"]
        out["pairs"][label] = entry
        base = (entry.get("models") or {}).get("base") or {}
        pvals[label] = _p_or_one(base, label)
    holm = S.holm(pvals)
    out["holm_adjusted_p"] = holm
    out["family_size"] = len(pvals)
    for label, entry in out["pairs"].items():
        entry["holm_p_value"] = holm.get(label)
        models = entry.get("models") or {}
        hr = (models.get("base") or {}).get(label + "_per_sd")
        adj = (models.get("base_plus_raw_labs") or {}).get(label + "_per_sd")
        red = (models.get("bran_and_red_cell_axis_base") or {}).get(label + "_per_sd")
        tracks = bool(hr and holm.get(label) is not None and holm[label] < 0.05)
        entry["reading"] = {"tracks_death": tracks,
                            "beyond_19_raw_labs": bool(tracks and _same_side(hr, adj)),
                            "distinct_from_red_cell_axis": bool(tracks and _same_side(hr, red))}
    # Replication in 2005 to 2008, base model, description.
    frame5, mort5, design5 = _cox_setup(frames, mortality, C0508)
    rows05 = private19[C0508]["rows"]
    r5 = OUT.analytic_rows(frame5, rows05, mort5)
    for k in P["part_b"]["pairs_tested"]:
        label = f"pair_{k}"
        if out["pairs"][label].get("status") != "fitted":
            continue
        zk = _full(frame5.n, rows05, private19[C0508]["z"][k - 1])[r5]
        out["replication_2005_2008"][label] = OUT.cox_endpoint(
            frame5, r5, mort5, mort5.dead[r5], pb["minimum_events"]["all_cause"], design5,
            {"base": ([(label, zk)], False)}, pb["sparse_cell_rule"])
    out["status"] = "completed_exploratory_gates_failed_flag_set" if exploratory else "completed"
    return out


def _p_or_one(model: dict, name: str) -> float:
    """Base-model p value of a family member, or 1 when it was not fitted or has no p value."""
    if model.get("status") != "fitted":
        return 1.0
    p = (model.get(name + "_per_sd") or {}).get("p_value")
    return 1.0 if p is None else float(p)


def _same_side(hr, other) -> bool:
    if not hr or not other:
        return False
    if hr["ratio"] > 1:
        return other["ci95_low"] > 1
    return other["ci95_high"] < 1


def _part_c(frames, private19, mortality, D2P, P, log) -> dict:
    pb = D2P["stage_b"]
    pc = P["part_c"]
    out = {"cohorts": {}}
    pvals = {}
    for name in (C0918, C0508):
        frame, mort, design = _cox_setup(frames, mortality, name)
        rows0 = private19[name]["rows"]
        rows = OUT.analytic_rows(frame, rows0, mort)
        z1 = _full(frame.n, rows0, private19[name]["z"][0])[rows]
        zr1 = _full(frame.n, rows0, private19[name]["z_raw"][0])[rows]
        cohort = {"analytic_participants_floor20": DK.floor20(rows.sum()),
                  "all_cause_deaths_floor20": DK.floor20(mort.dead[rows].sum()), "causes": {}}
        for code, label in FP.UCOD_LABELS.items():
            log.progress("part_c_cox", f"{name} {code:03d}")
            ev = mort.dead[rows] & (mort.ucod[rows] == code)
            minimum = pc["minimum_events_ucod_004"] if code == 4 else pc["minimum_events"]
            specs = {"base": ([("red_cell_axis", z1)], False),
                     "base_plus_raw_labs": ([("red_cell_axis", z1)], True),
                     "raw_comparator_base": ([("raw_red_cell_axis", zr1)], False)}
            entry = OUT.cox_endpoint(frame, rows, mort, ev, minimum, design, specs, pb["sparse_cell_rule"])
            entry["ucod_leading"] = f"{code:03d}"
            entry["label"] = label
            cohort["causes"][f"ucod_{code:03d}"] = entry
            if name == C0918 and entry.get("status") == "fitted":
                base = entry["models"]["base"]
                if base.get("status") == "fitted":
                    pvals[f"ucod_{code:03d}"] = base["red_cell_axis_per_sd"]["p_value"]
        out["cohorts"][name] = cohort
    out["holm_adjusted_p_descriptive_2009_2018"] = S.holm(pvals)
    out["fitted_causes_2009_2018"] = len(pvals)
    out["status"] = "completed"
    return out


def _part_d(frames, private19, mortality, kctx, D2P, P, override, log) -> dict:
    if kctx is None or not kctx.get("ok"):
        return {"status": (kctx or {}).get("status", "not_run")}
    pb = D2P["stage_b"]
    gated, exploratory = _gated(kctx, "D", override)
    frame = frames[C0918]
    dom = kctx["domains"]["part_d_40_79"]
    w = frame.weight
    z = {}
    for names, mat in ((FP.EXPOSURES, kctx["bran"]), (FP.RAW_EXPOSURES, kctx["raw"])):
        for j, e in enumerate(names):
            z[e] = OUT.standardise_in(mat[:, j], dom, w)
    rows0 = private19[C0918]["rows"]
    zred = _full(frame.n, rows0, private19[C0918]["z"][0])
    out = {"domain_participants_floor20": DK.floor20(dom.sum()), "exposures": {}, "descriptive": {}}
    out["descriptive"]["weighted_corr_shared_pc2_with_red_cell_axis"] = _r(
        DK.weighted_corr(z["bran_shared_pc2"][dom], zred[dom], w[dom]))
    out["descriptive"]["weighted_corr_shared_pc2_with_raw_pc2"] = _r(
        DK.weighted_corr(z["bran_shared_pc2"][dom], z["raw_lab_pc2"][dom], w[dom]))
    logv, obs = DK.log_labs(frame.values21[dom], frame.observed21[dom], FIELDS)
    out["descriptive"]["shared_pc2_loadings_on_19_log_labs"] = DK.field_loadings(
        z["bran_shared_pc2"][dom], logv, obs, w[dom])
    if mortality is None or not any(gated.values()):
        out["status"] = "not_run_transport_gates_failed"
        return out
    mort = mortality[C0918]
    design = S.make_design(frame.design_stratum, frame.design_psu)
    rows = OUT.analytic_rows(frame, dom, mort)
    out["analytic_participants_floor20"] = DK.floor20(rows.sum())
    events = {"all_cause": mort.dead[rows],
              "cardiovascular": mort.dead[rows] & np.isin(mort.ucod[rows], pb["cardiovascular_ucod"]),
              "injury_negative_control": mort.dead[rows] & np.isin(mort.ucod[rows], pb["injury_ucod"])}
    pvals = {}
    for e in P["transport"]["gated_exposures"]:
        if not gated.get(e, False):
            out["exposures"][e] = {"status": "not_run_transport_gate_failed"}
            pvals[e] = 1.0
            continue
        ra = FP.raw_analog(e)
        ze, zra, zr = z[e][rows], z[ra][rows], zred[rows]
        specs = {"base": ([(e, ze)], False), "base_plus_raw_labs": ([(e, ze)], True),
                 "raw_analog_base": ([(ra, zra)], False),
                 "bran_and_raw_analog_base": ([(e, ze), (ra, zra)], False),
                 "bran_and_red_cell_axis_base": ([(e, ze), ("red_cell_axis", zr)], False)}
        entry = {"endpoints": {}}
        for endpoint, ev in events.items():
            log.progress("part_d_cox", f"{e} {endpoint}")
            entry["endpoints"][endpoint] = OUT.cox_endpoint(frame, rows, mort, ev, pb["minimum_events"][endpoint],
                                                            design, specs, pb["sparse_cell_rule"])
        base = ((entry["endpoints"]["all_cause"].get("models") or {}).get("base") or {})
        pvals[e] = _p_or_one(base, e)
        out["exposures"][e] = entry
    holm = S.holm(pvals)
    out["holm_adjusted_p"] = holm
    for e, entry in out["exposures"].items():
        models = (entry.get("endpoints", {}).get("all_cause", {}).get("models")) or {}
        hr = (models.get("base") or {}).get(e + "_per_sd")
        adj = (models.get("base_plus_raw_labs") or {}).get(e + "_per_sd")
        red = (models.get("bran_and_red_cell_axis_base") or {}).get(e + "_per_sd")
        tracks = bool(hr and holm.get(e) is not None and holm[e] < 0.05)
        entry["holm_p_value"] = holm.get(e)
        entry["reading"] = {"tracks_death": tracks, "beyond_19_raw_labs": bool(tracks and _same_side(hr, adj)),
                            "distinct_from_red_cell_axis": bool(tracks and _same_side(hr, red))}
    out["status"] = "completed_exploratory_gates_failed_flag_set" if exploratory else "completed"
    return out
