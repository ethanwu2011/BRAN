"""Report writer for the BRAN R7 obesity diagnostics. Reads saved files only."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_DIAGNOSTICS_2026-10-22"
ATTEMPT = ROOT / "BRAN_R7_OBESITY_DIAGNOSTIC_V1_ATTEMPT1"
OUT = ROOT / "BRAN_R7_OBESITY_DIAGNOSTIC_REPORT_V1_2026-10-22"
RECOVERY_PARENT = ROOT / "BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1"
MODALITY_PARENT = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT4"
SCHEMA = "bran-r7-obesity-diagnostic-v1"
CONTRACT_SHA256 = "9471b69d032ef34e71116c8521cbd3dcd9279c1675c6057654fce213bf5a0eb5"
RECOVERY_PROTOCOL_SHA256 = "4bd8325339e31df37b0f9af1603a6ea20b127a0c5a79ae9b8243aa11117417e7"
RECOVERY_AGGREGATE_SHA256 = "baa2987e750e660789d82bbeb1c214385b01ebe602e8d5d62c226166f198495b"
RECOVERY_AUDIT_SHA256 = "7ff312348e303734a6d7f34f27f26840fc8b1c00dfe0cd12936e1b096791880b"
REPORT_MANIFEST_SHA256 = "7c32baf777970b9d7b783946a17bab3e74d064edc66370609a5e16f728a9fac0"
PARENT_MODALITY_PROTOCOL_SHA256 = "5fe68d168dfbb9347af416d83ebb9a54f23c896b6a3ad2b42219dc05092ce6ef"
PARENT_MODALITY_AGGREGATE_SHA256 = "9ef991ed6420026f35198887e5242f474b6655d740fd2d875604216e4878cd78"
PARENT_MEMBERSHIP_SHA256 = "85787e145d4191c507c994418554b3569d0e73fbc4d6f84643e2d31ee50d8a30"
PARENT_ACCEPTANCE_SHA256 = "d554a700cc388bc47ae3f2b3139af472052e836c97c4b5a376ae6fa18bea674a"
FINAL_REPORT_ACCEPTANCE_SHA256 = "bb2aeb182a5274c5a1ff7be2eb909cbc8902bbc603abe26a5a30f5da2a4834c2"
CHECKPOINT_SHA256 = "1330cff5f49ba5f5109a11325ad9168976ed41a91b8c947e569797294e6d429e"
FLAGS = {
    "patient_rows_values_identifiers_states_assignments_scores_or_probabilities_emitted": False,
    "bootstrap_draws_emitted": False,
    "evaluation_cgm_used_for_recovery": False,
    "new_split_or_encoder_fitted": False,
    "original_failed_stability_gate_changed": False,
    "clinical_outcome_or_utility_claimed": False,
    "independent_external_replication": False,
}
PARENT_PINS = {
    "recovery_protocol": RECOVERY_PROTOCOL_SHA256,
    "recovery_aggregate": RECOVERY_AGGREGATE_SHA256,
    "recovery_saved_audit": RECOVERY_AUDIT_SHA256,
    "recovery_report_manifest": REPORT_MANIFEST_SHA256,
    "final_report_acceptance": FINAL_REPORT_ACCEPTANCE_SHA256,
    "modality_protocol": PARENT_MODALITY_PROTOCOL_SHA256,
    "modality_aggregate": PARENT_MODALITY_AGGREGATE_SHA256,
    "modality_membership": PARENT_MEMBERSHIP_SHA256,
    "modality_acceptance": PARENT_ACCEPTANCE_SHA256,
}
OWNED = (
    "run_bran_r7_obesity_diagnostic_v1.py",
    "test_run_bran_r7_obesity_diagnostic_v1.py",
    "BRAN_R7_OBESITY_DIAGNOSTICS_2026-10-22/CONTRACT_V1.txt",
    "bran_r7_obesity_uncertainty_diagnostic_v1.py",
    "test_bran_r7_obesity_uncertainty_diagnostic_v1.py",
    "bran_r7_obesity_geometry_diagnostic_v1.py",
    "test_bran_r7_obesity_geometry_diagnostic_v1.py",
)


class ReportError(ValueError):
    pass


def _need(ok: bool, reason: str = "diagnostic_saved_report_invalid") -> None:
    if not ok:
        raise ReportError(reason)


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_file(path: Path) -> str:
    _need(path.is_file() and not path.is_symlink(), "diagnostic_saved_file_invalid")
    return _sha_bytes(path.read_bytes())


def _read_json(path: Path) -> Any:
    _need(path.is_file() and not path.is_symlink(), "diagnostic_saved_file_invalid")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        raise ReportError("diagnostic_saved_json_invalid") from None


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _validate_stability(value: Any) -> None:
    _need(type(value) is dict and set(value) == {
        "status", "successful_bootstraps", "required_successful_bootstraps",
        "characterization_ari", "evaluation_ari", "median_minimum", "q025_minimum"})
    _need(value["status"] == "stability_gate_failed"
          and type(value["successful_bootstraps"]) is int
          and 0 <= value["successful_bootstraps"] <= 20
          and value["required_successful_bootstraps"] == 18
          and value["median_minimum"] == 0.75 and value["q025_minimum"] == 0.50)
    for role in ("characterization_ari", "evaluation_ari"):
        q = value[role]
        _need(q is None or type(q) is dict and set(q) == {"q025", "q500", "q975"}
              and all(_finite(v) and -1 <= v <= 1 for v in q.values())
              and q["q025"] <= q["q500"] <= q["q975"])


def _validate_protocol(protocol: Any, protocol_sha: str, admission_path: Path) -> dict[str, Any]:
    keys = {"schema", "status", "contract_sha256", "admission_sha256", "code_sha256",
            "parent_sha256", "recovery_protocol_sha256", "recovery_aggregate_sha256",
            "recovery_report_manifest_sha256", "source_binding", "r7_receipt",
            "r7_source_binding", "checkpoint_manifest", "checkpoint_sha256", "roles",
            "target", "recovery_replay", "uncertainty_diagnostic", "geometry_diagnostic",
            "numerical_threads", "shared_lock", "runtime", *FLAGS}
    _need(type(protocol) is dict and set(protocol) == keys)
    admission = _read_json(admission_path)
    _need(type(admission) is dict and set(admission) == {
        "schema", "status", "main_review", "independent_review", "synthetic_tests",
        "code_sha256", "contract_sha256", "parent_sha256"}
        and admission["schema"] == "bran-r7-obesity-diagnostic-admission-v1"
        and admission["status"] == "main_and_independent_reviewed"
        and admission["main_review"] == admission["independent_review"] == "GO"
        and type(admission["synthetic_tests"]) is int and admission["synthetic_tests"] >= 8
        and admission["contract_sha256"] == CONTRACT_SHA256
        and admission["parent_sha256"] == PARENT_PINS)
    _need(protocol["schema"] == SCHEMA + "-protocol"
          and protocol["status"] == "frozen_before_new_source_projection_or_diagnostic"
          and protocol["contract_sha256"] == CONTRACT_SHA256
          and protocol["admission_sha256"] == _sha_file(admission_path)
          and protocol["parent_sha256"] == PARENT_PINS
          and protocol["recovery_protocol_sha256"] == RECOVERY_PROTOCOL_SHA256
          and protocol["recovery_aggregate_sha256"] == RECOVERY_AGGREGATE_SHA256
          and protocol["recovery_report_manifest_sha256"] == REPORT_MANIFEST_SHA256
          and protocol["checkpoint_sha256"] == CHECKPOINT_SHA256
          and all(protocol[k] is False for k in FLAGS))
    code = protocol["code_sha256"]
    _need(type(code) is dict and set(OWNED).issubset(code)
          and code == admission["code_sha256"])
    _need(all(type(name) is str and type(digest) is str and len(digest) == 64
              and all(c in "0123456789abcdef" for c in digest)
              for name, digest in code.items()))
    for name in OWNED:
        _need(code[name] == _sha_file(ROOT / name), "diagnostic_code_binding_mismatch")
    _need(type(protocol["source_binding"]) is dict
          and type(protocol["r7_receipt"]) is dict
          and type(protocol["r7_source_binding"]) is dict
          and type(protocol["checkpoint_manifest"]) is dict)
    _need(protocol["roles"] == {"discovery": [0, 1, 2], "characterization": [3],
                                 "evaluation": [4]}
          and protocol["target"] ==
              "sealed_attempt4_combined_label_reconstructed_with_original_umap8_and_kmeans"
          and protocol["recovery_replay"] ==
              "exact_six_arm_report_equality_required_before_diagnostics"
          and protocol["uncertainty_diagnostic"] == {
              "contrasts": ["raw", "G", "state"], "top_k": 20,
              "brier_bootstrap_replicates": 1000, "brier_bootstrap_seed": 106222,
              "between_class_variance_bands": [0.25, 0.50]}
          and protocol["geometry_diagnostic"] == {
              "space": "original_combined_scaler_and_umap8_fixed", "k": 3,
              "bootstrap_resamples": 20, "bootstrap_seed": 97601,
              "minimum_successful_refits": 18,
              "refit": "kmeans_only_on_bootstrap_rows_of_fixed_discovery_embedding",
              "original_full_pipeline_bootstrap_rerun": False}
          and protocol["numerical_threads"] == 2
          and type(protocol["shared_lock"]) is str
          and type(protocol["runtime"]) is dict
          and set(protocol["runtime"]) == {"numpy", "scipy", "scikit-learn", "umap-learn", "torch"}
          and all(type(v) is str and v for v in protocol["runtime"].values()))
    _need(len(protocol_sha) == 64)
    return admission


def _validate_aggregate(aggregate: Any, protocol_sha: str) -> None:
    required = {"schema", "status", "protocol_sha256", "parent_recovery_report_exact",
                "independent_source_projection_equal", "independent_checkpoint_routes_equal",
                "independent_target_equal", "independent_diagnostics_equal", "uncertainty",
                "geometry", "saved_full_pipeline_stability", *FLAGS}
    _need(type(aggregate) is dict and set(aggregate) == required
          and aggregate["schema"] == SCHEMA + "-aggregate"
          and aggregate["status"] == "completed"
          and aggregate["protocol_sha256"] == protocol_sha
          and all(aggregate[k] is True for k in ("parent_recovery_report_exact",
              "independent_source_projection_equal", "independent_checkpoint_routes_equal",
              "independent_target_equal", "independent_diagnostics_equal"))
          and all(aggregate[k] is False for k in FLAGS))
    from bran_r7_obesity_uncertainty_diagnostic_v1 import validate_summary as validate_u
    from bran_r7_obesity_geometry_diagnostic_v1 import validate_summary as validate_g
    _need(validate_u(aggregate["uncertainty"]) and validate_g(aggregate["geometry"]))
    _validate_stability(aggregate["saved_full_pipeline_stability"])


def _validate_parent_composition(protocol: dict[str, Any], admission: dict[str, Any],
                                 aggregate: dict[str, Any], parent_bundle: Any) -> None:
    _need(type(parent_bundle) is dict and set(parent_bundle) == {
        "recovery_protocol", "recovery_aggregate", "modality_structure",
        "recovery_protocol_sha256", "recovery_aggregate_sha256",
        "recovery_report_manifest_sha256", "modality_aggregate_sha256"})
    parent_protocol = parent_bundle["recovery_protocol"]
    parent_aggregate = parent_bundle["recovery_aggregate"]
    structure = parent_bundle["modality_structure"]
    _need(parent_bundle["recovery_protocol_sha256"] == RECOVERY_PROTOCOL_SHA256
          and parent_bundle["recovery_aggregate_sha256"] == RECOVERY_AGGREGATE_SHA256
          and parent_bundle["recovery_report_manifest_sha256"] == REPORT_MANIFEST_SHA256
          and parent_bundle["modality_aggregate_sha256"] == PARENT_MODALITY_AGGREGATE_SHA256
          and type(parent_protocol) is dict and type(parent_aggregate) is dict)
    _need(parent_protocol.get("schema") == "bran-r7-obesity-recovery-v2-protocol"
          and parent_protocol.get("status") ==
              "frozen_before_new_source_projection_or_recovery_readout"
          and parent_aggregate.get("schema") == "bran-r7-obesity-recovery-v2-aggregate"
          and parent_aggregate.get("status") == "completed"
          and parent_aggregate.get("protocol_sha256") == RECOVERY_PROTOCOL_SHA256)
    _need(protocol["source_binding"] == parent_protocol.get("source_binding")
          and protocol["r7_receipt"] == parent_protocol.get("r7_receipt")
          and protocol["r7_source_binding"] == parent_protocol.get("r7_source_binding")
          and protocol["checkpoint_manifest"] == parent_protocol.get("checkpoint_manifest"))
    parent_code = parent_protocol.get("code_sha256")
    _need(type(parent_code) is dict and all(type(k) is str and type(v) is str
          and len(v) == 64 for k, v in parent_code.items()))
    expected_code = dict(parent_code)
    expected_code.update({name: _sha_file(ROOT / name) for name in OWNED})
    _need(protocol["code_sha256"] == expected_code
          and admission["code_sha256"] == expected_code)
    recovery_report = parent_aggregate.get("result", {}).get("recovery")
    _need(type(recovery_report) is dict and recovery_report.get("status") == "completed"
          and type(recovery_report.get("eye_increment_contrasts")) is dict
          and type(recovery_report.get("bootstrap")) is dict)
    routes = structure.get("routes", {}) if type(structure) is dict else {}
    combined = routes.get("combined", {}) if type(routes) is dict else {}
    support = combined.get("support", {}) if type(combined) is dict else {}
    roles = support.get("cohort_rows", {}) if type(support) is dict else {}
    _need(type(roles.get("evaluation")) is int
          and roles["evaluation"] == aggregate["uncertainty"]["evaluation_n"]
          and aggregate["uncertainty"]["bootstrap"]["jointly_valid_draws"] ==
              recovery_report["bootstrap"]["jointly_valid_draws"])
    for name in ("raw", "G", "state"):
        item = aggregate["uncertainty"]["contrasts"][name]
        sealed = recovery_report["eye_increment_contrasts"][name]
        _need(item["logloss_difference_mean"] == sealed["mean_logloss_reduction"]
              and item["existing_logloss_ci95"] == sealed["ci95"])
    _need(aggregate["saved_full_pipeline_stability"] == combined.get("stability"))


def _load_parent_bundle() -> dict[str, Any]:
    recovery_protocol_path = RECOVERY_PARENT / "protocol.json"
    recovery_aggregate_path = RECOVERY_PARENT / "aggregate.json"
    modality_aggregate_path = MODALITY_PARENT / "aggregate.json"
    recovery_protocol = _read_json(recovery_protocol_path)
    recovery_aggregate = _read_json(recovery_aggregate_path)
    modality_aggregate = _read_json(modality_aggregate_path)
    recovery_protocol_sha = _sha_file(recovery_protocol_path)
    recovery_aggregate_sha = _sha_file(recovery_aggregate_path)
    modality_aggregate_sha = _sha_file(modality_aggregate_path)
    _need(recovery_protocol_sha == RECOVERY_PROTOCOL_SHA256
          and recovery_aggregate_sha == RECOVERY_AGGREGATE_SHA256
          and modality_aggregate_sha == PARENT_MODALITY_AGGREGATE_SHA256,
          "diagnostic_parent_pin_mismatch")
    _need(type(modality_aggregate) is dict
          and type(modality_aggregate.get("result")) is dict
          and type(modality_aggregate["result"].get("structure")) is dict)
    return {
        "recovery_protocol": recovery_protocol,
        "recovery_aggregate": recovery_aggregate,
        "modality_structure": modality_aggregate["result"]["structure"],
        "recovery_protocol_sha256": recovery_protocol_sha,
        "recovery_aggregate_sha256": recovery_aggregate_sha,
        "recovery_report_manifest_sha256": REPORT_MANIFEST_SHA256,
        "modality_aggregate_sha256": modality_aggregate_sha,
    }


def load_saved(work_dir: Path = WORK, attempt_dir: Path = ATTEMPT,
               parent_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate the saved files and return only the aggregate bundle."""
    work_dir, attempt_dir = Path(work_dir), Path(attempt_dir)
    receipt_path = work_dir / "saved_audit_receipt_v1.json"
    admission_path = work_dir / "ADMISSION_V1.json"
    _need(attempt_dir.is_dir() and not attempt_dir.is_symlink()
          and {p.name for p in attempt_dir.iterdir()} == {
              "protocol.json", "progress.json", "aggregate.json", "completed.json"})
    protocol_path, aggregate_path = attempt_dir / "protocol.json", attempt_dir / "aggregate.json"
    protocol, aggregate = _read_json(protocol_path), _read_json(aggregate_path)
    protocol_sha, aggregate_sha = _sha_file(protocol_path), _sha_file(aggregate_path)
    admission = _validate_protocol(protocol, protocol_sha, admission_path)
    _validate_aggregate(aggregate, protocol_sha)
    _validate_parent_composition(protocol, admission, aggregate,
                                 _load_parent_bundle() if parent_bundle is None else parent_bundle)
    completed = _read_json(attempt_dir / "completed.json")
    _need(type(completed) is dict and set(completed) == {
        "schema", "status", "protocol_sha256", "aggregate_sha256", "elapsed_seconds", *FLAGS}
        and completed["schema"] == SCHEMA + "-completed" and completed["status"] == "completed"
        and completed["protocol_sha256"] == protocol_sha
        and completed["aggregate_sha256"] == aggregate_sha
        and _finite(completed["elapsed_seconds"])
        and all(completed[k] is False for k in FLAGS))
    progress = _read_json(attempt_dir / "progress.json")
    _need(type(progress) is dict and set(progress) == {"schema", "phase", "status", "pid", *FLAGS}
          and progress["schema"] == SCHEMA + "-progress" and progress["phase"] == "completed"
          and progress["status"] == "completed" and type(progress["pid"]) is int
          and all(progress[k] is False for k in FLAGS))
    receipt = _read_json(receipt_path)
    _need(type(receipt) is dict and set(receipt) == {"status", "protocol_sha256",
          "aggregate_sha256", *FLAGS}
          and receipt["status"] == "saved_audit_passed_without_patient_or_model_access"
          and receipt["protocol_sha256"] == protocol_sha
          and receipt["aggregate_sha256"] == aggregate_sha
          and all(receipt[k] is False for k in FLAGS))
    return {"protocol": protocol, "aggregate": aggregate, "protocol_sha256": protocol_sha,
            "aggregate_sha256": aggregate_sha, "receipt": receipt,
            "receipt_sha256": _sha_file(receipt_path),
            "admission_sha256": protocol["admission_sha256"],
            "parent_sha256": dict(PARENT_PINS)}


def _number(value: Any) -> str:
    return "Not estimated" if value is None else f"{float(value):.4f}"


def _interval(value: Any) -> str:
    return "Not estimated" if value is None else f"[{_number(value[0])}, {_number(value[1])}]"


def uncertainty_rows(uncertainty: dict[str, Any]) -> list[str]:
    """Render deterministic aggregate-only rows for independent checking."""
    header = ("contrast\tlogloss_difference_mean\tsample_sd\tdescriptive_se\t"
              "existing_logloss_ci95\ttop20_absolute_share\t"
              "top20_centered_squared_share\tbetween_class_variance_band\t"
              "brier_difference_mean\tbrier_difference_ci95")
    rows = [header]
    for name in ("raw", "G", "state"):
        item = uncertainty["contrasts"][name]
        top = item["top20_influence"]
        values = [name, _number(item["logloss_difference_mean"]),
                  _number(item["logloss_difference_sample_sd"]),
                  _number(item["logloss_difference_descriptive_se"]),
                  _interval(item["existing_logloss_ci95"]),
                  _number(top["absolute_difference_share"]),
                  _number(top["centered_squared_difference_share"]),
                  item["between_class_variance_band"], _number(item["brier_difference_mean"]),
                  _interval(item["brier_difference_ci95"])]
        rows.append("\t".join(values))
    return rows


def correlation_rows(uncertainty: dict[str, Any]) -> list[str]:
    corr = uncertainty["gain_correlation"]
    header = "contrast\traw\tG\tstate"
    rows = [header]
    for index, name in enumerate(("raw", "G", "state")):
        values = [name]
        values.extend(_number(value) for value in corr["matrix"][index])
        rows.append("\t".join(values))
    return rows


def stability_rows(geometry: dict[str, Any], full: dict[str, Any]) -> list[str]:
    header = "role\tfull_pipeline_status\tfull_pipeline_successful_bootstraps\tfull_pipeline_ari_q025\tfull_pipeline_ari_q500\tfull_pipeline_ari_q975\tfixed_geometry_status\tfixed_geometry_successful_refits\tfixed_geometry_failed_refits\tfixed_geometry_ari_q025\tfixed_geometry_ari_q500\tfixed_geometry_ari_q975"
    rows = [header]
    for key, label in (("characterization", "characterization"), ("evaluation", "evaluation")):
        fq, gq = full[key + "_ari"], geometry[key + "_ari"]
        rows.append("\t".join([label, full["status"], str(full["successful_bootstraps"]),
            *([_number(fq[k]) for k in ("q025", "q500", "q975")] if fq else ["Not estimated"] * 3),
            geometry["status"], str(geometry["successful_refits"]), str(geometry["failed_refits"]),
            *([_number(gq[k]) for k in ("q025", "q500", "q975")] if gq else ["Not estimated"] * 3)]))
    return rows


def clinical_reading(aggregate: dict[str, Any]) -> str:
    u, g, full = aggregate["uncertainty"], aggregate["geometry"], aggregate["saved_full_pipeline_stability"]
    n = u["evaluation_n"]
    full_n = full["successful_bootstraps"]
    geom_n = g["successful_refits"]
    lines = [
        "BRAN R7 obesity recovery diagnostic",
        "Post-result diagnostic report",
        "",
        "This diagnostic conditions on the fixed R7-H target, fitted readouts and characterization thresholds. It does not replace the completed recovery analysis or change its failed stability gate.",
        "",
        f"The paired loss summaries use N={n} evaluation participants for each of the raw, G and state comparisons. The three contrasts are correlated because they use the same evaluation participants. Their point estimates do not establish an eye effect.",
        "",
        "The contribution summaries describe the fixed 20 largest absolute paired differences. They do not support trimming, exclusion or a new selection rule. The between-class variance output is a coarse descriptive band and is not an effect test. No H class marginals are reported.",
        "",
        "Brier differences and intervals are post-result bounded-loss diagnostics. They do not replace the existing log-loss primary family or establish clinical utility.",
        "",
        f"The fixed-geometry diagnostic reports {geom_n} successful and {g['failed_refits']} failed K-means refits out of {g['bootstrap_resamples']} while keeping the original scaler and UMAP8 geometry fixed. The full-pipeline summary reports {full_n} successful bootstraps. These are distinct refit summaries, not an ARI difference test or a variance partition.",
        "",
        "The ARI percentiles describe refit distributions rather than confidence intervals for a clinical effect. High conditional stability would make geometry relearning a plausible contributor to sensitivity. Low conditional stability would show that sensitivity remains with geometry fixed. Neither outcome rescues the original failed stability gate. Neither establishes discrete biology.",
        "",
        "These diagnostics do not establish biological necessity, a new subtype or independent clinical utility. They do not support a clinical-outcome prediction claim. No independent external replication was performed.",
    ]
    return "\n".join(lines) + "\n"


def render_rows(aggregate: dict[str, Any]) -> dict[str, str]:
    """Formatter that returns report files without filesystem access."""
    _need(type(aggregate) is dict and "uncertainty" in aggregate
          and "geometry" in aggregate and "saved_full_pipeline_stability" in aggregate)
    return {
        "clinical_reading.txt": clinical_reading(aggregate),
        "uncertainty.tsv": "\n".join(uncertainty_rows(aggregate["uncertainty"])) + "\n",
        "correlations.tsv": "\n".join(correlation_rows(aggregate["uncertainty"])) + "\n",
        "stability.tsv": "\n".join(stability_rows(aggregate["geometry"],
                                       aggregate["saved_full_pipeline_stability"])) + "\n",
    }


def build_report(work_dir: Path = WORK, attempt_dir: Path = ATTEMPT,
                 out_dir: Path = OUT) -> dict[str, Any]:
    bundle = load_saved(work_dir, attempt_dir)
    files = render_rows(bundle["aggregate"])
    out_dir = Path(out_dir)
    _need(not out_dir.exists() and not out_dir.is_symlink(), "diagnostic_report_output_exists")
    out_dir.mkdir(mode=0o700, parents=False)
    entries = {}
    for name, content in files.items():
        data = content.encode("utf-8")
        path = out_dir / name
        with path.open("xb") as stream:
            stream.write(data)
            stream.flush()
        entries[name] = _sha_bytes(data)
    manifest = {"schema": "bran-r7-obesity-diagnostic-report-v1",
        "status": "completed_saved_aggregate_only", "input_protocol_sha256": bundle["protocol_sha256"],
        "input_aggregate_sha256": bundle["aggregate_sha256"],
        "saved_audit_receipt_sha256": bundle["receipt_sha256"],
        "admission_sha256": bundle["admission_sha256"],
        "parent_sha256": bundle["parent_sha256"], "files": entries, **FLAGS}
    with (out_dir / "manifest.json").open("xb") as stream:
        stream.write((json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode("utf-8"))
        stream.flush()
    return manifest
