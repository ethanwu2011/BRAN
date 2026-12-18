"""Hash bindings to the two earlier runs F6X builds on and to its protocol document.

* D2R execute attempt 3, bound by the sha256 of its aggregate.json, its fixed
  direction hash and its protocol.json (parameters, code hashes, input hashes).
* knhanes_modalities execute attempt 1, bound by the sha256 of its
  aggregate.json and protocol.json. The replay targets of the fixed KNHANES
  transforms are read from that aggregate.
* DISCOVERY_PROTOCOL.md, bound by its hash record.
Only aggregate files and protocol files are read here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import f6x_paths
import d2r_kernel as K
import f6x_protocol as FP


def require(ok: bool, code: str) -> None:
    if not ok:
        raise K.ContractError(code)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def normalise(value):
    return json.loads(json.dumps(value, sort_keys=True, default=str))


# D2R attempt 3
@dataclass(frozen=True)
class D2RBinding:
    aggregate_path: str
    aggregate_sha256: str
    protocol_sha256: str
    frozen_sha256: str
    raw_sha256: str
    image_quality_mode: str
    parameters: dict
    code_sha256: dict
    receipt: dict
    stage_a: dict
    stage_b_cohorts: dict

    def summary(self) -> dict:
        return {"aggregate_path": self.aggregate_path, "aggregate_sha256": self.aggregate_sha256,
                "protocol_sha256": self.protocol_sha256, "frozen_direction_sha256": self.frozen_sha256,
                "raw_comparator_direction_sha256": self.raw_sha256, "image_quality_mode": self.image_quality_mode}


def bind_d2r(aggregate_path, protocol_path, expected_aggregate_sha256: str, expected_frozen_sha256: str) -> D2RBinding:
    aggregate_path, protocol_path = Path(aggregate_path), Path(protocol_path)
    require(aggregate_path.is_file() and protocol_path.is_file(), "f6x_d2r_attempt3_outputs_missing")
    digest = sha256_file(aggregate_path)
    require(digest == expected_aggregate_sha256, "f6x_d2r_attempt3_aggregate_hash_mismatch")
    agg = json.loads(aggregate_path.read_text())
    require(agg.get("status") == "completed", "f6x_d2r_attempt3_not_completed")
    res = agg.get("result") or {}
    stage_a = res.get("stage_a") or {}
    frozen = stage_a.get("frozen_direction_sha256")
    require(frozen == res.get("frozen_direction_sha256_before_outcomes") == expected_frozen_sha256,
            "f6x_d2r_attempt3_frozen_hash_mismatch")
    psha = sha256_file(protocol_path)
    require(psha == agg.get("protocol_sha256"), "f6x_d2r_attempt3_protocol_hash_mismatch")
    protocol = json.loads(protocol_path.read_text())
    require(protocol.get("status") == "frozen_before_any_computation", "f6x_d2r_attempt3_protocol_status")
    mode = (stage_a.get("support") or {}).get("image_quality_mode")
    require(mode in ("technical", "acquisition_proxy")
            and mode == protocol["authentication_receipt"].get("image_quality_mode"), "f6x_d2r_attempt3_mode")
    for key in ("crossfit_coupling", "image_swap_null", "bootstrap"):
        require(isinstance(stage_a.get(key), dict), "f6x_d2r_attempt3_stage_a_summary_missing")
    return D2RBinding(str(aggregate_path), digest, psha, frozen, stage_a["raw_comparator_direction_sha256"], mode,
                      protocol["parameters"], protocol["code_sha256"], protocol["authentication_receipt"],
                      stage_a, (res.get("stage_b") or {}).get("cohorts") or {})


def check_d2r_code(binding: D2RBinding, d2r_dir: Path, project_root: Path, include_project: bool) -> dict:
    pins = binding.code_sha256
    for name in FP.D2R_IMPORTED_CODE:
        require(name in pins, "f6x_d2r_code_pin_missing")
        require(sha256_file(Path(d2r_dir) / name) == pins[name], "f6x_d2r_code_changed_since_attempt3")
    project = [k for k in pins if k.startswith("project/") and k.endswith(".py")]
    if include_project:
        require(len(project) > 0, "f6x_d2r_project_pins_missing")
        for key in project:
            path = Path(project_root) / key[len("project/"):]
            require(path.is_file() and sha256_file(path) == pins[key], "f6x_d2r_project_code_changed")
    return {"d2r_modules_checked": len(FP.D2R_IMPORTED_CODE),
            "d2r_project_modules_checked": len(project) if include_project else 0}


# knhanes_modalities attempt 1
@dataclass(frozen=True)
class KnmBinding:
    aggregate_sha256: str
    protocol_sha256: str
    code_sha256: dict
    source_receipt: dict
    model: dict
    targets: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"aggregate_sha256": self.aggregate_sha256, "protocol_sha256": self.protocol_sha256,
                "replay_targets": self.targets}


def _estimate(item) -> float:
    require(isinstance(item, dict) and isinstance(item.get("estimate"), (int, float)), "f6x_knm_target_missing")
    return float(item["estimate"])


def replay_targets(aggregate: dict) -> dict:
    """The y2022 transform summary and handgrip discovery point estimates of attempt 1."""
    info = (aggregate.get("transforms") or {}).get("y2022") or {}
    require(info.get("status") == "fitted", "f6x_knm_y2022_transform_not_fitted")
    grip = (aggregate.get("modalities") or {}).get("handgrip_strength") or {}
    require(grip.get("status") == "evaluated", "f6x_knm_handgrip_not_evaluated")
    disc = grip["outcome_summary"]["disc"]
    betas = {e: _estimate(grip["exposures"][e]["discovery"]["std"]) for e in FP.EXPOSURES}
    betas.update({e: _estimate(grip["raw_lab_comparators"][e]["discovery"]) for e in FP.RAW_EXPOSURES})
    return {"fit_frame_floor20": int(info["fit_frame"]["n_floor20"]),
            "healthy_reference_floor20": int(info["healthy_reference"]["n_floor20"]),
            "pca_components": int(info["pca_components"]),
            "pca_variance_explained": float(info["pca_variance_explained"]),
            "grip_discovery_floor20": int(grip["support"]["discovery"]["n_floor20"]),
            "grip_discovery_weighted_mean": float(disc["weighted_mean"]),
            "grip_discovery_weighted_sd": float(disc["weighted_sd"]),
            "discovery_beta_std": betas}


def bind_knm(aggregate_path, protocol_path, expected_aggregate_sha256: str, expected_protocol_sha256: str) -> KnmBinding:
    aggregate_path, protocol_path = Path(aggregate_path), Path(protocol_path)
    require(aggregate_path.is_file() and protocol_path.is_file(), "f6x_knm_attempt1_outputs_missing")
    digest = sha256_file(aggregate_path)
    require(digest == expected_aggregate_sha256, "f6x_knm_attempt1_aggregate_hash_mismatch")
    psha = sha256_file(protocol_path)
    require(psha == expected_protocol_sha256, "f6x_knm_attempt1_protocol_hash_mismatch")
    agg = json.loads(aggregate_path.read_text())
    require(agg.get("status") == "completed", "f6x_knm_attempt1_not_completed")
    require((agg.get("provenance") or {}).get("protocol_sha256") == psha, "f6x_knm_attempt1_provenance_mismatch")
    protocol = json.loads(protocol_path.read_text())
    require(protocol.get("status") == "frozen_before_row_decoding_and_computation", "f6x_knm_attempt1_protocol_status")
    return KnmBinding(digest, psha, protocol["code_sha256"], protocol.get("source") or {}, protocol.get("model") or {},
                      replay_targets(agg))


def check_knm_code(binding: KnmBinding, knm_dir: Path, project_root: Path, include_project: bool) -> dict:
    pins = binding.code_sha256
    for name in FP.KNM_IMPORTED_CODE:
        key = FP.KNM_PIN_PREFIX + name
        require(key in pins, "f6x_knm_code_pin_missing")
        require(sha256_file(Path(knm_dir) / name) == pins[key], "f6x_knm_code_changed_since_attempt1")
    project = [k for k in pins if k.endswith(".py") and not k.startswith(FP.KNM_PIN_PREFIX)]
    if include_project:
        for key in project:
            path = Path(project_root) / key
            require(path.is_file() and sha256_file(path) == pins[key], "f6x_knm_project_code_changed")
    return {"knm_modules_checked": len(FP.KNM_IMPORTED_CODE),
            "knm_project_modules_checked": len(project) if include_project else 0}


# Protocol document
def protocol_document_binding(doc: Path, receipt: Path) -> dict:
    require(doc.is_file() and receipt.is_file(), "f6x_protocol_document_or_receipt_missing")
    digest = sha256_file(doc)
    data = json.loads(receipt.read_text())
    require(data.get("file") == doc.name and data.get("sha256") == digest, "f6x_protocol_document_hash_mismatch")
    return {"file": str(doc), "sha256": digest, "receipt_sha256": sha256_file(receipt),
            "recorded_utc": data.get("recorded_utc")}
