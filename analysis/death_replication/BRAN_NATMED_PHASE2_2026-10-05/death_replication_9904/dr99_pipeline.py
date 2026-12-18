"""DR99 pipeline shared by selftest and execute modes.

Order of work, fixed by REPLICATION_PROTOCOL.md.
  1. AI-READI Stage A, pair 1 only. Both D2R attempt 3 direction hashes must reappear or the run stops before any
     NHANES input.
  2. NHANES 2005 to 2008 and 2009 to 2018 frames and 19-field states through the unchanged D2R backend. The attempt 3
     Stage B projection summary must reappear exactly or the run stops before any 1999 to 2004 row is read.
  3. Part H. KNHANES transform rebuild and the F6X route K13 in 2009 to 2018 with the unchanged F6X function. Gate H0
     requires the F6X attempt 2 summaries exactly, otherwise Part H stops.
  4. NHANES 1999 to 2004 frame and gate U1. A U1 failure stops the run before any 1999 to 2004 state.
  5. 1999 to 2004 19-field states, red-cell projection and gate G-R.
  6. Part H. 1999 to 2004 route K13 states, distance and gate G-H.
  7. gates_evaluated is logged. Only then are the three 1999 to 2004 mortality files opened.
  8. Cox models, families, readings and description.
The module returns aggregate summaries only.
"""
from __future__ import annotations

import numpy as np

import dr99_paths  # noqa: F401
import d2r_kernel as DK
import d2r_pipeline as PIPE
import d2r_survey as S
from d2r_nhanes import FIELDS
import f6x_bindings as FB
import f6x_knhanes as KH
import f6x_outcomes as OUT
import f6x_pipeline as PL
import f6x_protocol as FP
import f6x_sources as SRC
import f6x_stage_a as STA
import dr99_bindings as DB
import dr99_nhanes as R
import dr99_protocol as DP
import dr99_readings as RD

COHORT = DP.COHORT


def require(ok: bool, code: str) -> None:
    if not ok:
        raise DK.ContractError(code)


def _r(v, nd=4):
    return None if v is None or not np.isfinite(v) else round(float(v), nd)


def _full(n, rows, values):
    out = np.full(n, np.nan)
    out[rows] = values
    return out


def _refuse(res, log, status):
    log(status)
    res.update({"status": status, "phase_log": log.entries})
    return res


def h0_compare(sub: dict, targets: dict) -> dict:
    got = {"knhanes_transform": sub.get("knhanes_transform"), "transport_t1": sub.get("transport_t1"),
           "route_k13": sub.get("route_k13"),
           "transport_t2_part_d_40_79": (sub.get("transport_t2") or {}).get("part_d_40_79"),
           "transport_gates_passed_d": (sub.get("transport_gates_passed") or {}).get("D")}
    checks = {k: (targets.get(k) is not None and FB.normalise(got[k]) == FB.normalise(targets[k])) for k in targets}
    return {"checks": checks, "all_equal": bool(checks) and all(checks.values())}


# Pipeline
def run_replication(backend, bound, P: dict, parts: tuple, progress, override: bool = False) -> dict:
    """``bound`` carries d2r (FB.D2RBinding), knm (FB.KnmBinding or None), f6x2 (DB.F6XBinding), refs and sides."""
    log = PIPE.PhaseLog(progress)
    want = set(parts)
    D2P = bound.d2r.parameters
    res = {"parts_requested": list(parts), "mortality_files_opened": False,
           "override_run_outcomes_even_if_gates_fail": bool(override)}

    # 1. Stage A, pair 1
    log("stage_a_sources")
    A = backend.stage_a(log)
    log("stage_a_pair1_recompute")
    axes = STA.freeze_pair1(A, D2P)
    del A
    replay = {"frozen_direction_sha256": axes.frozen[0].sha256,
              "matches_attempt3_frozen_direction": axes.frozen[0].sha256 == bound.d2r.frozen_sha256,
              "matches_attempt3_raw_comparator_direction": axes.raw_frozen[0].sha256 == bound.d2r.raw_sha256}
    res["d2r_replay"] = replay
    if not (replay["matches_attempt3_frozen_direction"] and replay["matches_attempt3_raw_comparator_direction"]):
        return _refuse(res, log, "refused_d2r_frozen_direction_mismatch")

    # 2. Discovery-era NHANES frames, exact Stage B replay
    log("stage_b_inputs_outcome_free")
    frames = backend.nhanes_frames(log)
    log("stage_b_state_inference")
    states = backend.nhanes_states(frames, log)
    log("stage_b_projection_replay")
    _, check = PIPE.stage_b_scores(frames, states, axes.frozen[0], axes.raw_frozen[0], axes.scaler)
    for item in check.values():
        del item["_spread_exact"]
    same = {name: FB.normalise(check[name]) == FB.normalise(bound.d2r.stage_b_cohorts.get(name)) for name in check}
    for name in bound.d2r.stage_b_cohorts:
        same.setdefault(name, False)
    replay["attempt3_stage_b_projection_replay_identical"] = same
    if not same or not all(same.values()):
        return _refuse(res, log, "refused_stage_b_replay_mismatch")

    # 3. Part H replay gate H0 in 2009 to 2018
    kctx = None
    part_h_status = None if "H" in want else "not_requested"
    if "H" in want:
        private19, _ = PL.stage_b_pairs(frames, states, axes)
        log("h0_route_k13_2009_2018")
        sub = {}
        kctx = PL._knhanes_and_route(backend, bound.knm, frames, private19, FP.PARAMETERS, {"D"}, log, sub)
        h0 = h0_compare(sub, DB.h0_targets(bound.f6x2.result))
        h0["knhanes_transform_replay_all_equal"] = bool((sub.get("knhanes_transform") or {}).get("all_equal"))
        res["h0_replay"] = h0
        if not (kctx.get("ok") and h0["all_equal"]):
            kctx = None
            part_h_status = "refused_h0_replay_mismatch"
            log("part_h_refused_h0_replay_mismatch")
        del private19
    del states, frames

    # 4. NHANES 1999 to 2004 frame and gate U1
    log("nhanes_1999_2004_inputs_outcome_free")
    cohort = backend.nhanes_9904(log)
    frame = cohort.frame
    u1 = R.unit_concordance(cohort)
    res["unit_concordance_u1"] = u1
    res["cohort"] = {"cycles": list(frame.cycle_labels), "anchored_participants_floor20": DK.floor20(frame.n),
                     "anchored_by_cycle": {f"cycle_{c.lower()}_floor20": DK.floor20(int((frame.cycle_index == i).sum()))
                                           for i, c in enumerate(DP.CYCLES_9904)},
                     "encoder_exposed": False}
    if not u1["passed"]:
        return _refuse(res, log, "refused_unit_concordance_gate_failed")

    # 5. 19-field states, red-cell projection, gate G-R
    log("nhanes_1999_2004_state_inference")
    states9 = backend.nhanes_states({COHORT: frame}, log)
    log("nhanes_1999_2004_projection")
    private, summary = PIPE.stage_b_scores({COHORT: frame}, states9, axes.frozen[0], axes.raw_frozen[0], axes.scaler)
    del states9
    spread = summary[COHORT].pop("_spread_exact")
    res["part_r_projection"] = summary[COHORT]
    rows_r = private[COHORT]["rows"]
    z_red = _full(frame.n, rows_r, private[COHORT]["z"])
    z_red_raw = _full(frame.n, rows_r, private[COHORT]["z_raw"])
    pr = P["part_r"]["spread_gate"]
    lo, hi = pr["sd_ratio_range"]
    gate_r = {"sd_ratio_to_aireadi": _r(spread["sd_ratio_to_aireadi"]),
              "weighted_fraction_outside_aireadi_central_98":
                  _r(spread["weighted_fraction_outside_aireadi_central_98"]),
              "domain_participants_floor20": DK.floor20(rows_r.sum())}
    gate_r["passed"] = bool(lo <= spread["sd_ratio_to_aireadi"] <= hi
                            and spread["weighted_fraction_outside_aireadi_central_98"]
                            <= pr["max_fraction_outside_aireadi_central98"]
                            and rows_r.sum() >= P["minimum_domain"])
    gates = {"part_r_spread": gate_r}

    # 6. Part H in 1999 to 2004
    hctx = None
    if kctx is not None:
        fk = kctx["frozen"]
        log("nhanes_1999_2004_route_k13")
        fasting = backend.fasting_9904(cohort, log)
        dom = R.k13_domain_9904(cohort)
        require(dom.sum() >= P["minimum_domain"], "dr99_k13_domain_too_small")
        phys = SRC.k13_physiology(frame, dom, fasting)
        st, av = backend.k13_states(phys)
        require(bool(np.all(av)), "dr99_k13_state_unavailable_in_domain")
        labs13 = SRC.labs13_from_physiology(phys)
        b_rows, r_rows = KH.exposures(fk, None, st, frame.age_value[dom], frame.female[dom].astype(np.float64),
                                      labs13)
        jd = FP.EXPOSURES.index(DP.DIST)
        jr = FP.RAW_EXPOSURES.index(DP.RAW_DIST)
        dist = np.full(frame.n, np.nan)
        rawd = np.full(frame.n, np.nan)
        dist[dom], rawd[dom] = b_rows[:, jd], r_rows[:, jr]
        dom_h = dom & rows_r
        w = frame.weight
        t1_ok = bool(((res.get("h0_replay") or {}).get("checks") or {}).get("transport_t1")
                     and (kctx.get("gated") or {}).get("D", {}).get(DP.DIST))
        item = {"domain_participants_floor20": DK.floor20(dom_h.sum()),
                "route_domain_participants_floor20": DK.floor20(dom.sum()),
                "glucose_shown_fraction": _r(float(phys["observed"][:, SRC.GLUCOSE_SLOT].mean())),
                "t1_passed_in_h0_replay": t1_ok}
        enough = dom_h.sum() >= max(P["minimum_domain"], 20)
        for name, values, ref in ((DP.DIST, dist, DP.DIST), (DP.RAW_DIST, rawd, DP.RAW_DIST)):
            v = values[dom_h]
            ratio = DK.weighted_sd(v, w[dom_h]) / fk.sd[ref] if enough else float("nan")
            outside = (float(np.sum(w[dom_h] * ((v < fk.q01[ref]) | (v > fk.q99[ref]))) / np.sum(w[dom_h]))
                       if enough else float("nan"))
            item[name] = {"sd_ratio_to_knhanes": _r(ratio), "weighted_fraction_outside_knhanes_central_98": _r(outside),
                          "_ratio": ratio}
        lo_h, hi_h = P["part_h"]["t2_sd_ratio_range"]
        ratio = item[DP.DIST]["_ratio"]
        item["passed"] = bool(t1_ok and enough and np.isfinite(ratio) and lo_h <= ratio <= hi_h)
        for name in (DP.DIST, DP.RAW_DIST):
            del item[name]["_ratio"]
        gates["part_h_transport"] = item
        hctx = {"dom_h": dom_h, "z_dist": OUT.standardise_in(dist, dom_h, w),
                "z_rawd": OUT.standardise_in(rawd, dom_h, w), "passed": item["passed"],
                "corr_with_red": _r(DK.weighted_corr(dist[dom_h], z_red[dom_h], w[dom_h]))}
        del st, phys, labs13
    res["gates"] = gates
    log("gates_evaluated")

    # 7. Outcome files, opened only after every gate result is recorded
    run_r = "R" in want and (gate_r["passed"] or override)
    run_h = hctx is not None and (hctx["passed"] or override)
    mort = None
    if run_r or run_h:
        # Every analytic cohort and every description draws from these outcome-free domains. Linkage stops the run
        # if a mortality-eligible person in them lacks exam follow-up (protocol section 4.2 item 12).
        scope = np.zeros(frame.n, bool)
        if run_r:
            scope |= rows_r
        if run_h:
            scope |= hctx["dom_h"]
        log("outcome_linkage_mortality_1999_2004")
        mort = backend.mortality_9904(cohort, scope)
        res["mortality_files_opened"] = True

    # 8. Models
    design = S.make_design(frame.design_stratum, frame.design_psu)
    rule = D2P["stage_b"]["sparse_cell_rule"]
    outcomes = {}
    if "R" not in want:
        outcomes["part_r"] = {"status": "not_requested"}
    elif not run_r:
        outcomes["part_r"] = {"status": "not_run_transport_gate_failed"}
    else:
        outcomes["part_r"] = _part_r(frame, rows_r, mort, design, rule, z_red, z_red_raw, log)
        outcomes["part_r"]["status"] = "completed" if gate_r["passed"] else "completed_exploratory_gates_failed_flag_set"
    if part_h_status is not None:
        outcomes["part_h"] = {"status": part_h_status}
    elif not run_h:
        outcomes["part_h"] = {"status": "not_run_transport_gate_failed"}
    else:
        outcomes["part_h"] = _part_h(frame, hctx, mort, design, rule, z_red, log)
        outcomes["part_h"]["status"] = ("completed" if hctx["passed"]
                                        else "completed_exploratory_gates_failed_flag_set")
    res["outcomes"] = outcomes

    log("families")
    # Protocol section 3 rule 7, revision 3. A part run only through the override flag enters the confirmatory
    # families at p equal to 1, and its own p values form separate exploratory families.
    confirmatory, exploratory = RD.families(outcomes, bound.sides)
    primary, secondary = confirmatory["primary"], confirmatory["key_secondary"]
    res["families"] = confirmatory
    if exploratory is not None:
        res["exploratory_override_families"] = exploratory
    res["statements"] = RD.statements(primary, secondary)
    res["consistency_with_discovery"] = RD.consistency(primary, secondary, bound.refs)
    res["sensitivity"] = _sensitivity(cohort, rows_r if run_r else None, hctx if run_h else None, mort, rule, z_red,
                                      log)
    descriptive = {"weighted_corr_distance_with_red_cell_axis": None if hctx is None else hctx["corr_with_red"]}
    res["descriptive"] = descriptive
    log("aggregate")
    res["status"] = "completed"
    res["phase_log"] = log.entries
    return res


# Outcome blocks
def _cohort_counts(frame, rows, mort) -> dict:
    return {"analytic_participants_floor20": DK.floor20(rows.sum()),
            "all_cause_deaths_floor20": DK.floor20(mort.dead[rows].sum()),
            "person_years_rounded_100": int(round(float(np.sum(mort.months[rows]) / 12.0), -2)),
            "median_followup_months_rounded": int(round(float(np.median(mort.months[rows])))) if rows.sum() >= 20
            else None}


def _part_r(frame, rows0, mort, design, rule, z_red, z_red_raw, log) -> dict:
    rows = OUT.analytic_rows(frame, rows0, mort)
    out = _cohort_counts(frame, rows, mort)
    out["mortality_ineligible_or_unlinked_floor20"] = DK.floor20((rows0 & ~rows).sum())
    z, zr = z_red[rows], z_red_raw[rows]
    specs = {"base": ([(DP.RED, z)], False), "base_plus_raw_labs": ([(DP.RED, z)], True),
             "raw_comparator_base": ([(DP.RAW_RED, zr)], False),
             "bran_and_raw_comparator_base": ([(DP.RED, z), (DP.RAW_RED, zr)], False)}
    out["endpoints"] = {}
    for endpoint, ev in R.endpoint_events(mort, rows).items():
        log.progress("part_r_cox", endpoint)
        out["endpoints"][endpoint] = OUT.cox_endpoint(frame, rows, mort, ev, DP.MINIMUM_EVENTS[endpoint], design,
                                                      specs, rule)
    w = frame.weight[rows]
    logv, obs = DK.log_labs(frame.values21[rows], frame.observed21[rows], FIELDS)
    out["score_weighted_r2_on_raw_labs_and_base"] = PIPE._weighted_r2(
        z, np.column_stack([np.ones(rows.sum()), PIPE.base_covariates(frame, rows)[0],
                            *PIPE._labs_z(frame, rows, w)]), w)
    out["field_loadings_weighted_analytic"] = DK.field_loadings(z, logv, obs, w)
    return out


def _part_h(frame, hctx, mort, design, rule, z_red, log) -> dict:
    rows = OUT.analytic_rows(frame, hctx["dom_h"], mort)
    out = _cohort_counts(frame, rows, mort)
    out["mortality_ineligible_or_unlinked_floor20"] = DK.floor20((hctx["dom_h"] & ~rows).sum())
    zd, zrd, zr = hctx["z_dist"][rows], hctx["z_rawd"][rows], z_red[rows]
    specs = {"base": ([(DP.DIST, zd)], False), "base_plus_raw_labs": ([(DP.DIST, zd)], True),
             "raw_comparator_base": ([(DP.RAW_DIST, zrd)], False),
             "bran_and_raw_comparator_base": ([(DP.DIST, zd), (DP.RAW_DIST, zrd)], False),
             "bran_and_red_cell_axis_base": ([(DP.DIST, zd), (DP.RED, zr)], False)}
    out["endpoints"] = {}
    for endpoint, ev in R.endpoint_events(mort, rows).items():
        log.progress("part_h_cox", endpoint)
        out["endpoints"][endpoint] = OUT.cox_endpoint(frame, rows, mort, ev, DP.MINIMUM_EVENTS[endpoint], design,
                                                      specs, rule)
    return out


def _sensitivity(cohort, rows_r, hctx, mort, rule, z_red, log) -> dict:
    """Description for P1 and P2. Follow-up truncated at 120 months, and cycles B and C only."""
    out = {"truncated_followup_months": DP.TRUNCATION_MONTHS, "truncated": {}, "cycles_b_c": {}}
    if mort is None:
        return out
    frame = cohort.frame
    design = S.make_design(frame.design_stratum, frame.design_psu)
    trunc = R.truncate_followup(mort, DP.TRUNCATION_MONTHS)
    view, design_bc = R.cycles_bc_view(cohort)
    in_bc = np.isin(frame.cycle_index, (1, 2)) & (view.weight > 0) & (view.design_index >= 0)
    items = []
    if rows_r is not None:
        items.append(("P1", DP.RED, rows_r, z_red))
    if hctx is not None:
        items.append(("P2", DP.DIST, hctx["dom_h"], hctx["z_dist"]))
    for code, name, rows0, z in items:
        log.progress("sensitivity", code)
        rows = OUT.analytic_rows(frame, rows0, trunc)
        out["truncated"][code] = OUT.cox_endpoint(frame, rows, trunc, trunc.dead[rows], DP.MINIMUM_EVENTS["all_cause"],
                                                  design, {"base": ([(name, z[rows])], False)}, rule)
        rows_bc = OUT.analytic_rows(view, rows0 & in_bc, mort)
        out["cycles_b_c"][code] = OUT.cox_endpoint(view, rows_bc, mort, mort.dead[rows_bc],
                                                   DP.MINIMUM_EVENTS["all_cause"], design_bc,
                                                   {"base": ([(name, z[rows_bc])], False)}, rule)
        out["cycles_b_c"][code]["analytic_participants_floor20"] = DK.floor20(rows_bc.sum())
    return out
