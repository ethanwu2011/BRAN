"""Report an audited rank-aware follow-up without source or model access."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import report_bran_r7_obesity_modality_v1 as old

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_ADJUSTED_REPAIR_2026-10-22"
SOURCE = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT4"
OUTPUT = ROOT / "BRAN_R7_OBESITY_MODALITY_REPORT_V2_2026-10-22"
AUDIT = WORK / "SAVED_AUDIT_RECEIPT_V2.json"
EXTENSION_AUDIT = WORK / "SAVED_EXTENSION_AUDIT_RECEIPT_V2.json"
CONTRACT = WORK / "CORRECTION_CONTRACT_V1.txt"
BASE_CONTRACT = old.WORK / "CONTRACT.txt"
ORIGINAL_RENDER = old.render_report


def require(ok):
    if not ok:
        raise old.ReportError("corrected_report_closed") from None


def load_audited_inputs():
    original_receipt = old.AUDIT_RECEIPT
    try:
        old.AUDIT_RECEIPT = AUDIT
        receipt, protocol, aggregate, bindings = old.load_audited_inputs()
    finally:
        old.AUDIT_RECEIPT = original_receipt
    require(Path(receipt["protocol_path"]) == SOURCE / "protocol.json"
            and Path(receipt["aggregate_path"]) == SOURCE / "aggregate.json")
    correction = protocol.get("rank_correction", {})
    require(correction.get("method") == "FWL_unchanged_nuisance_span"
            and correction.get("tolerance") == "float64_numpy_matrix_rank_default"
            and correction.get("versioned_target_estimability_amendment") is True
            and correction.get("historical_full_design_rank_gate_changed") is False
            and correction.get("correction_contract_sha256") == old.sha256(CONTRACT))
    extension_receipt = old._read_json(EXTENSION_AUDIT)
    require(set(extension_receipt) == {"schema", "status", "protocol_path", "aggregate_path",
        "membership_path", "protocol_sha256", "aggregate_sha256", "membership_sha256",
        "extension_sha256"}
        and extension_receipt["schema"] == "bran-r7-obesity-correction-saved-audit-receipt-v1"
        and extension_receipt["status"] == receipt["status"]
        and extension_receipt["protocol_path"] == receipt["protocol_path"]
        and extension_receipt["aggregate_path"] == receipt["aggregate_path"]
        and extension_receipt["protocol_sha256"] == receipt["protocol_sha256"]
        and extension_receipt["aggregate_sha256"] == receipt["aggregate_sha256"]
        and extension_receipt["membership_path"] == str(SOURCE / "membership.json")
        and extension_receipt["membership_sha256"] == old.sha256(SOURCE / "membership.json")
        and extension_receipt["extension_sha256"] == old.sha256(SOURCE / "extension_completed.json"))
    envelope = old._read_json(SOURCE / "membership.json")
    import bran_r7_obesity_analysis_v2 as analysis
    require(set(envelope) == {"schema", "status", "protocol_sha256", "aggregate_sha256",
        "membership", *old.FALSE_FLAGS}
        and envelope["schema"] == "bran-r7-obesity-modality-attempt4-membership"
        and envelope["status"] == "completed_descriptive_membership"
        and envelope["protocol_sha256"] == receipt["protocol_sha256"]
        and envelope["aggregate_sha256"] == receipt["aggregate_sha256"]
        and all(envelope[key] is value for key, value in old.FALSE_FLAGS.items()))
    membership = envelope["membership"]
    require(analysis.validate_membership_summary(membership))
    extension = old._read_json(SOURCE / "extension_completed.json")
    require(set(extension) == {"schema", "status", "protocol_sha256", "aggregate_sha256",
        "membership_sha256", *old.FALSE_FLAGS}
            and extension["schema"] == "bran-r7-obesity-modality-attempt4-extension-completed"
            and extension["status"] == "completed"
            and all(extension[key] is value for key, value in old.FALSE_FLAGS.items())
            and extension.get("protocol_sha256") == receipt["protocol_sha256"]
            and extension.get("aggregate_sha256") == receipt["aggregate_sha256"]
            and extension.get("membership_sha256") == extension_receipt["membership_sha256"])
    return receipt, protocol, aggregate, bindings, membership


def render_report(protocol, aggregate, membership):
    prose, estimates, means = ORIGINAL_RENDER(protocol, aggregate)
    note = (
        "Rank-aware technical follow-up\n\n"
        "This version amends the historical full-design-rank requirement to test whether "
        "the subgroup coefficient remains identifiable conditional on the unchanged nuisance span. "
        "It uses SVD-based Frisch-Waugh-Lovell residualization, not covariate deletion or "
        "regularization. Attempt 3 and its failed full-rank check remain preserved. "
        "The original groups, target, adjustment variables, endpoint and five-test family are unchanged. "
        "The corrected run must reproduce the complete original structure exactly.\n\n")
    lines = ["", "All-eligible evaluation membership", "",
             "This descriptive summary uses all eligible evaluation participants, not only those with CGM. "
             "It uses no evaluation glucose outcomes. H is fixed by the original characterization selection. "
             "It does not establish biological synergy or the general necessity of both modalities."]
    for route in ("blood", "retinal"):
        item = membership["h_recovery"][route]
        label = "Blood plus age" if route == "blood" else "Retina plus age"
        if item["status"] == "available":
            lines.append(
                f"{label} recovery of combined R7-H had precision "
                f"{item['precision_route_h_in_combined_h']:.3f}, recall "
                f"{item['recall_combined_h_recovered_by_route_h']:.3f} and Jaccard "
                f"{item['jaccard']:.3f}. These are descriptive membership measures, not accuracy for a disease diagnosis.")
        else:
            lines.append(f"{label} recovery of combined R7-H was unavailable or suppressed under the original overlap-release rules. "
                         "No claim that this route loses or recovers the group can be made from the withheld table.")
    lines.extend(["", "A positive direct adjusted contrast is separate from stable group identity. "
                  "All original instability and exposure limitations remain applicable.", ""])
    return note + prose + "\n".join(lines), estimates, means


def write_report():
    receipt, protocol, aggregate, bindings, membership = load_audited_inputs()
    require(not OUTPUT.exists() and not OUTPUT.is_symlink())
    prose, estimates, means = render_report(protocol, aggregate, membership)
    OUTPUT.mkdir(mode=0o700)
    artifacts = {"clinical_reading.txt": prose.encode(), "estimates.tsv": estimates.encode(),
                 "group_means.tsv": means.encode()}
    output_hashes = {}
    for name, payload in artifacts.items():
        write_exclusive(OUTPUT / name, payload)
        output_hashes[name] = hashlib.sha256(payload).hexdigest()
    manifest = {
        "schema": "bran-r7-obesity-modality-report-manifest-v2",
        "audit_receipt_sha256": bindings["saved_audit_receipt_sha256"],
        "extension_audit_receipt_sha256": old.sha256(EXTENSION_AUDIT),
        "membership_sha256": old.sha256(SOURCE / "membership.json"),
        "extension_sha256": old.sha256(SOURCE / "extension_completed.json"),
        "correction_contract_sha256": old.sha256(CONTRACT),
        "protocol_path": receipt["protocol_path"], "aggregate_path": receipt["aggregate_path"],
        "protocol_sha256": bindings["protocol_sha256"],
        "aggregate_sha256": bindings["aggregate_sha256"],
        "contract_sha256": bindings["contract_sha256"],
        "source_binding_sha256": bindings["source_binding_sha256"],
        "source_audit_sha256": bindings["source_audit_sha256"],
        "source_hash_bindings": bindings["source_hash_bindings"],
        "reporting_code_sha256": old.sha256(Path(__file__).resolve()),
        "base_reporting_code_sha256": bindings["reporting_code_sha256"],
        "analysis_code_sha256": protocol["code_sha256"], "output_sha256": output_hashes,
        "checkpoint_sha256": protocol["checkpoint_sha256"], "status": aggregate["status"],
    }
    payload = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    write_exclusive(OUTPUT / "manifest.json", payload)
    return {"status": "report_written", "output_dir": str(OUTPUT),
        "protocol_sha256": bindings["protocol_sha256"],
        "aggregate_sha256": bindings["aggregate_sha256"],
        "manifest_sha256": hashlib.sha256(payload).hexdigest(), "output_sha256": output_hashes}


def write_exclusive(path, payload):
    require(path.parent == OUTPUT and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", required=True)
    parser.parse_args()
    try:
        result = write_report()
    except BaseException:
        result = {"status": "closed_corrected_report_failure"}
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "report_written" else 1


if __name__ == "__main__":
    raise SystemExit(main())
