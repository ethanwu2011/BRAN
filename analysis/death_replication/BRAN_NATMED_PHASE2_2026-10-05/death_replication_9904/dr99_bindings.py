"""Hash bindings to the runs DR99 builds on, the discovery reference estimates and the protocol document.

* D2R execute attempt 3 and knhanes_modalities execute attempt 1, through the
  unchanged F6X binding functions.
* F6X execute attempts 1 and 2, bound by the sha256 of aggregate.json and
  protocol.json. Attempt 1 supplies the heart disease and diabetes reference
  estimates. Attempt 2 supplies the distance reference estimates, the replay
  targets of gate H0 and the code and FASTQX pins.
* REPLICATION_PROTOCOL.md, bound by its hash record.
Only aggregate files and protocol files are read here.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import dr99_paths as PATHS
import d2r_kernel as K
import f6x_bindings as FB
import dr99_protocol as DP

sha256_file = FB.sha256_file
normalise = FB.normalise


def require(ok: bool, code: str) -> None:
    if not ok:
        raise K.ContractError(code)


def load_bound_json(path, expected_sha256: str, code: str) -> dict:
    path = Path(path)
    require(path.is_file(), code + "_missing")
    require(sha256_file(path) == expected_sha256, code + "_hash_mismatch")
    return json.loads(path.read_text())


# F6X attempts
@dataclass(frozen=True)
class F6XBinding:
    aggregate_sha256: str
    protocol_sha256: str
    parts: tuple
    code_sha256: dict
    receipt: dict
    result: dict

    def summary(self) -> dict:
        return {"aggregate_sha256": self.aggregate_sha256, "protocol_sha256": self.protocol_sha256,
                "parts": list(self.parts)}


def bind_f6x(aggregate_path, protocol_path, expected_aggregate_sha256: str, expected_protocol_sha256: str,
             code: str) -> F6XBinding:
    agg = load_bound_json(aggregate_path, expected_aggregate_sha256, code + "_aggregate")
    protocol = load_bound_json(protocol_path, expected_protocol_sha256, code + "_protocol")
    require(agg.get("status") == "completed", code + "_not_completed")
    require(agg.get("protocol_sha256") == expected_protocol_sha256, code + "_protocol_link_mismatch")
    require(protocol.get("status") == "frozen_before_any_computation", code + "_protocol_status")
    return F6XBinding(expected_aggregate_sha256, expected_protocol_sha256, tuple(protocol.get("parts") or ()),
                      protocol.get("code_sha256") or {}, protocol.get("authentication_receipt") or {},
                      agg.get("result") or {})


def check_f6x_code(binding: F6XBinding, include_project: bool) -> dict:
    pins = binding.code_sha256
    for name in DP.F6X_IMPORTED_CODE:
        require(name in pins, "dr99_f6x_code_pin_missing")
        require(sha256_file(PATHS.F6X_DIR / name) == pins[name], "dr99_f6x_code_changed_since_attempt2")
    project = [k for k in pins if k.startswith("project/") and k.endswith(".py")]
    if include_project:
        for key in project:
            path = PATHS.PROJECT_ROOT / key[len("project/"):]
            require(path.is_file() and sha256_file(path) == pins[key], "dr99_f6x_project_code_changed")
    return {"f6x_modules_checked": len(DP.F6X_IMPORTED_CODE),
            "f6x_project_modules_checked": len(project) if include_project else 0}


# Discovery reference estimates
def _get(tree, *keys):
    for key in keys:
        if not isinstance(tree, dict):
            return None
        tree = tree.get(key)
    return tree


def _summary(item) -> dict | None:
    if not isinstance(item, dict):
        return None
    keys = ("ratio", "ci95_low", "ci95_high", "log_ratio", "se")
    if any(not isinstance(item.get(k), (int, float)) for k in keys):
        return None
    return {k: float(item[k]) for k in keys}


def references(d2r_result: dict, f6x1_result: dict, f6x2_result: dict) -> dict:
    """Discovery estimates named in REPLICATION_PROTOCOL.md section 9, from the bound aggregates."""
    d2r = _get(d2r_result, "stage_b", "outcomes", "cohorts", "nhanes_2009_2018", "endpoints")
    causes = _get(f6x1_result, "outcomes", "part_c", "cohorts", "nhanes_2009_2018", "causes")
    dist = _get(f6x2_result, "outcomes", "part_d", "exposures", DP.DIST, "endpoints")
    d_key = DP.DIST + "_per_sd"
    return {
        "d2r_all_cause_base": _summary(_get(d2r, "all_cause", "models", "base", "per_sd")),
        "d2r_cardiovascular_base": _summary(_get(d2r, "cardiovascular", "models", "base", "per_sd")),
        "f6x_ucod001_base": _summary(_get(causes, "ucod_001", "models", "base", "red_cell_axis_per_sd")),
        "f6x_ucod001_base_plus_raw_labs": _summary(_get(causes, "ucod_001", "models", "base_plus_raw_labs",
                                                        "red_cell_axis_per_sd")),
        "f6x_ucod007_base": _summary(_get(causes, "ucod_007", "models", "base", "red_cell_axis_per_sd")),
        "f6x_distance_all_cause_base": _summary(_get(dist, "all_cause", "models", "base", d_key)),
        "f6x_distance_all_cause_base_plus_raw_labs": _summary(_get(dist, "all_cause", "models", "base_plus_raw_labs",
                                                                   d_key)),
        "f6x_distance_all_cause_beside_raw": _summary(_get(dist, "all_cause", "models", "bran_and_raw_analog_base",
                                                           d_key)),
        "f6x_distance_cardiovascular_base": _summary(_get(dist, "cardiovascular", "models", "base", d_key)),
        "f6x_distance_cardiovascular_beside_raw": _summary(_get(dist, "cardiovascular", "models",
                                                                "bran_and_raw_analog_base", d_key)),
    }


def reference_sides(refs: dict) -> dict:
    """Side of 1 of each family member's discovery estimate, or None when the reference is missing."""
    out = {}
    for code, spec in {**DP.PRIMARY, **DP.SECONDARY}.items():
        ref = refs.get(spec[5])
        out[code] = None if ref is None else ("below" if ref["log_ratio"] < 0 else "above")
    return out


def check_expected_sides(refs: dict) -> None:
    """Execute mode. The bound discovery estimates must sit on the sides fixed in the protocol."""
    sides = reference_sides(refs)
    for code, expected in DP.EXPECTED_SIDE.items():
        require(sides.get(code) == expected, "dr99_reference_side_differs_from_protocol_" + code)


def h0_targets(f6x2_result: dict) -> dict:
    """The F6X attempt 2 outcome-free summaries that gate H0 must reproduce exactly."""
    return {"knhanes_transform": f6x2_result.get("knhanes_transform"),
            "transport_t1": f6x2_result.get("transport_t1"),
            "route_k13": f6x2_result.get("route_k13"),
            "transport_t2_part_d_40_79": _get(f6x2_result, "transport_t2", "part_d_40_79"),
            "transport_gates_passed_d": _get(f6x2_result, "transport_gates_passed", "D")}


# Everything bound for one run
@dataclass(frozen=True)
class Bound:
    d2r: FB.D2RBinding
    knm: FB.KnmBinding | None
    f6x1: F6XBinding
    f6x2: F6XBinding
    refs: dict
    sides: dict

    def summary(self) -> dict:
        return {"d2r_attempt3": self.d2r.summary(),
                "knhanes_attempt1": None if self.knm is None else self.knm.summary(),
                "f6x_attempt1": self.f6x1.summary(), "f6x_attempt2": self.f6x2.summary(),
                "discovery_references": self.refs, "discovery_sides": self.sides}


def bind_all(paths: dict, hashes: dict, parts, check_sides: bool) -> Bound:
    """``paths`` and ``hashes`` hold d2r, f6x1, f6x2 and knm (aggregate, protocol) pairs. Read-only."""
    d2r = FB.bind_d2r(paths["d2r"][0], paths["d2r"][1], hashes["d2r"][0], DP.D2R_ATTEMPT3_FROZEN_SHA256
                      if check_sides else hashes["d2r_frozen"])
    if check_sides:
        require(sha256_file(paths["d2r"][1]) == hashes["d2r"][1], "dr99_d2r_attempt3_protocol_hash_mismatch")
        require(d2r.raw_sha256 == DP.D2R_ATTEMPT3_RAW_SHA256, "dr99_d2r_attempt3_raw_direction_mismatch")
    d2r_agg = load_bound_json(paths["d2r"][0], hashes["d2r"][0], "dr99_d2r_attempt3")
    f6x1 = bind_f6x(paths["f6x1"][0], paths["f6x1"][1], hashes["f6x1"][0], hashes["f6x1"][1], "dr99_f6x_attempt1")
    f6x2 = bind_f6x(paths["f6x2"][0], paths["f6x2"][1], hashes["f6x2"][0], hashes["f6x2"][1], "dr99_f6x_attempt2")
    require("C" in f6x1.parts and "D" in f6x2.parts, "dr99_f6x_parts_unexpected")
    require(f6x1.result.get("d2r_replay", {}).get("matches_attempt3_frozen_direction") is True
            and f6x2.result.get("d2r_replay", {}).get("matches_attempt3_frozen_direction") is True,
            "dr99_f6x_did_not_replay_d2r")
    knm = None
    if "H" in parts:
        knm = FB.bind_knm(paths["knm"][0], paths["knm"][1], hashes["knm"][0], hashes["knm"][1])
    refs = references(d2r_agg.get("result") or {}, f6x1.result, f6x2.result)
    if check_sides:
        check_expected_sides(refs)
    return Bound(d2r, knm, f6x1, f6x2, refs, reference_sides(refs))


def execute_paths_and_hashes() -> tuple[dict, dict]:
    paths = {"d2r": (PATHS.D2R_ATTEMPT3_DIR / "aggregate.json", PATHS.D2R_ATTEMPT3_DIR / "protocol.json"),
             "f6x1": (PATHS.F6X_ATTEMPT1_DIR / "aggregate.json", PATHS.F6X_ATTEMPT1_DIR / "protocol.json"),
             "f6x2": (PATHS.F6X_ATTEMPT2_DIR / "aggregate.json", PATHS.F6X_ATTEMPT2_DIR / "protocol.json"),
             "knm": (PATHS.KNM_ATTEMPT1_DIR / "aggregate.json", PATHS.KNM_ATTEMPT1_DIR / "protocol.json")}
    hashes = {"d2r": (DP.D2R_ATTEMPT3_AGGREGATE_SHA256, DP.D2R_ATTEMPT3_PROTOCOL_SHA256),
              "f6x1": (DP.F6X_ATTEMPT1_AGGREGATE_SHA256, DP.F6X_ATTEMPT1_PROTOCOL_SHA256),
              "f6x2": (DP.F6X_ATTEMPT2_AGGREGATE_SHA256, DP.F6X_ATTEMPT2_PROTOCOL_SHA256),
              "knm": (DP.KNM_ATTEMPT1_AGGREGATE_SHA256, DP.KNM_ATTEMPT1_PROTOCOL_SHA256)}
    return paths, hashes


# Protocol document
def protocol_document_binding(doc: Path, receipt: Path) -> dict:
    require(doc.is_file() and receipt.is_file(), "dr99_protocol_document_or_receipt_missing")
    digest = sha256_file(doc)
    data = json.loads(receipt.read_text())
    require(data.get("file") == doc.name and data.get("sha256") == digest, "dr99_protocol_document_hash_mismatch")
    return {"file": str(doc), "sha256": digest, "receipt_sha256": sha256_file(receipt),
            "recorded_utc": data.get("recorded_utc")}
