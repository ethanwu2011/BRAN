"""Families, reading rules and consistency with discovery for DR99 (REPLICATION_PROTOCOL.md section 9).

Functions on aggregate summaries only. No arrays and no I/O.
"""
from __future__ import annotations

import math

from scipy.stats import norm

import dr99_paths  # noqa: F401
import d2r_survey as S
import dr99_protocol as DP

ALPHA = 0.05
CONFIRMATORY_STATUS = "completed"
OVERRIDE_STATUS = "completed_exploratory_gates_failed_flag_set"
EXPLORATORY_SUFFIX = "_exploratory_only"
EXPLORATORY_READINGS = ("replicated", "contradicted", "not_replicated")


def member_estimate(outcomes: dict, spec: tuple) -> dict | None:
    """The per-SD summary of one family member from the outcome block, or None when not fitted."""
    part, _, endpoint, model, reported, _ = spec
    block = outcomes.get("part_" + part.lower()) or {}
    entry = (block.get("endpoints") or {}).get(endpoint) or {}
    m = (entry.get("models") or {}).get(model) or {}
    if m.get("status") != "fitted":
        return None
    est = m.get(reported + "_per_sd")
    return est if isinstance(est, dict) and isinstance(est.get("log_ratio"), (int, float)) else None


def _on_side(est: dict, side: str) -> bool:
    return est["log_ratio"] < 0 if side == "below" else est["log_ratio"] > 0


def classify(est: dict | None, holm_p, side: str | None) -> str:
    if est is None:
        return "not_fitted"
    if side is None:
        return "reference_missing"
    if holm_p is not None and holm_p < ALPHA:
        return "replicated" if _on_side(est, side) else "contradicted"
    return "not_replicated"


def family(members: dict, outcomes: dict, sides: dict, admitted_parts=None) -> dict:
    """Holm family over ``members``. Unfitted members, or members without a p value, enter at p equal to 1.

    When ``admitted_parts`` is given, a member whose part is not in it also enters at p equal to 1, whatever its
    fitted p value (REPLICATION_PROTOCOL.md section 3 rule 7, revision 3).
    """
    estimates, pvals, admitted = {}, {}, {}
    for code, spec in members.items():
        est = member_estimate(outcomes, spec)
        estimates[code] = est
        admitted[code] = admitted_parts is None or spec[0] in admitted_parts
        p = None if est is None else est.get("p_value")
        pvals[code] = 1.0 if (p is None or not admitted[code]) else float(p)
    holm = S.holm(pvals)
    out = {"family_size": len(members), "members": {}}
    for code, spec in members.items():
        est = estimates[code]
        out["members"][code] = {
            "part": spec[0], "exposure": spec[1], "endpoint": spec[2], "model": spec[3],
            "per_sd": est, "p_value_entered": pvals[code], "holm_p_value": holm.get(code),
            "discovery_side": sides.get(code), "entered_with_own_p_value": admitted[code],
            "category": classify(est, holm.get(code), sides.get(code)),
        }
    return out


def part_statuses(outcomes: dict) -> dict:
    return {p: (outcomes.get("part_" + p.lower()) or {}).get("status") for p in DP.PARTS}


def exploratory_category(category: str) -> str:
    return category + EXPLORATORY_SUFFIX if category in EXPLORATORY_READINGS else category


def families(outcomes: dict, sides: dict) -> tuple[dict, dict | None]:
    """Confirmatory primary and key secondary families, and exploratory families when the override flag ran a part.

    Only a part whose status is completed enters its members with their own p values. Every other member enters the
    confirmatory families at p equal to 1, so a part run only through ``--run-outcomes-even-if-gates-fail`` can never
    loosen the Holm threshold of a member whose gates passed. When such a part exists, exploratory families repeat
    Holm with every fitted member at its own p value. All their readings carry the exploratory suffix, and a member
    of an overridden part carries that exploratory reading in the confirmatory tables. Statements read the
    confirmatory families only, so an override run cannot support a statement.
    """
    status = part_statuses(outcomes)
    admitted = {p for p, s in status.items() if s == CONFIRMATORY_STATUS}
    overridden = [p for p in DP.PARTS if status.get(p) == OVERRIDE_STATUS]
    confirmatory = {"primary": family(DP.PRIMARY, outcomes, sides, admitted),
                    "key_secondary": family(DP.SECONDARY, outcomes, sides, admitted)}
    exploratory = None
    if overridden:
        exploratory = {"parts_run_through_override": overridden,
                       "note": ("Holm over the same members with every fitted member at its own p value, including "
                                "parts whose gates failed and that ran only through the override flag. Description "
                                "only. No statement reads these families."),
                       "primary": family(DP.PRIMARY, outcomes, sides),
                       "key_secondary": family(DP.SECONDARY, outcomes, sides)}
        for name in ("primary", "key_secondary"):
            for member in exploratory[name]["members"].values():
                member["part_status"] = status.get(member["part"])
                member["category"] = exploratory_category(member["category"])
    for name, fam in confirmatory.items():
        fam["parts_entered_at_p_one"] = [p for p in DP.PARTS if p not in admitted]
        for code, member in fam["members"].items():
            member["part_status"] = status.get(member["part"])
            if exploratory is not None and member["part"] in overridden:
                exp = exploratory[name]["members"][code]
                member["category"] = exp["category"]
                member["exploratory_p_value"] = exp["p_value_entered"]
                member["exploratory_holm_p_value"] = exp["holm_p_value"]
    return confirmatory, exploratory


def statements(primary: dict, secondary: dict) -> dict:
    cats = {**{k: v["category"] for k, v in primary["members"].items()},
            **{k: v["category"] for k, v in secondary["members"].items()}}
    return {name: {"members": list(codes), "holds": all(cats.get(c) == "replicated" for c in codes)}
            for name, codes in DP.STATEMENTS.items()}


def consistency(primary: dict, secondary: dict, refs: dict) -> dict:
    """Difference between the 1999 to 2004 and discovery log hazard ratios, independent-samples z. Description."""
    out = {}
    for code, spec in {**DP.PRIMARY, **DP.SECONDARY}.items():
        member = (primary["members"].get(code) or secondary["members"].get(code)) or {}
        est = member.get("per_sd")
        ref = refs.get(spec[5])
        item = {"discovery_reference": spec[5],
                "discovery_per_sd": None if ref is None else {k: ref[k] for k in ("ratio", "ci95_low", "ci95_high")}}
        if est is not None and ref is not None and est.get("se") and ref.get("se"):
            diff = float(est["log_ratio"]) - float(ref["log_ratio"])
            se = math.sqrt(float(est["se"]) ** 2 + float(ref["se"]) ** 2)
            z = diff / se if se > 0 else math.nan
            item.update({"difference_log_hr": round(diff, 5), "difference_se": round(se, 5),
                         "z": round(z, 3) if math.isfinite(z) else None,
                         "p_value": float(f"{2 * norm.sf(abs(z)):.3g}") if math.isfinite(z) else None,
                         "ratio_of_hazard_ratios": round(math.exp(diff), 4)})
        out[code] = item
    return out
