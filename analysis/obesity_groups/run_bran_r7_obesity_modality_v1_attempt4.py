"""Fourth run of the R7 obesity modality analysis, with rank-aware estimability."""
from __future__ import annotations

import json
import math
from pathlib import Path
import traceback

import run_bran_r7_obesity_modality_v1_attempt3 as attempt3

base = attempt3.base
ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_ADJUSTED_REPAIR_2026-10-22"
OUT = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT4"
PRIOR = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT3"
AMENDMENT = WORK / "CORRECTION_CONTRACT_V1.txt"
ADMISSION = WORK / "CORRECTION_ADMISSION_V1.json"
DIAGNOSTIC_OUT = ROOT / "BRAN_R7_OBESITY_CONTEXT_DIAGNOSTIC_V1_ATTEMPT1"
DIAGNOSTIC_RECEIPT = WORK / "DIAGNOSTIC_SAVED_AUDIT_V1.json"
PRIOR_PROTOCOL_SHA256 = "941b987f85d72d7f93b89320b3f1f3dc8b56f6c83a7d29e7f62d911d367d97c8"
PRIOR_AGGREGATE_SHA256 = "07590d41f3f66e7271439ee35bfa46b413f9a93857b59e4c9952a89892357aff"
SCHEMA = "bran-r7-obesity-modality-attempt4"
OWNED = (
    "run_bran_r7_obesity_modality_v1_attempt4.py",
    "test_run_bran_r7_obesity_modality_v1_attempt4.py",
    "bran_r7_obesity_analysis_v2.py",
    "test_bran_r7_obesity_analysis_v2.py",
    "bran_r7_obesity_estimability_v2.py",
    "test_bran_r7_obesity_estimability_v2.py",
    "report_bran_r7_obesity_modality_v2.py",
    "test_report_bran_r7_obesity_modality_v2.py",
    "BRAN_R7_OBESITY_ADJUSTED_REPAIR_2026-10-22/CORRECTION_CONTRACT_V1.txt",
)
FLAGS = {
    "patient_rows_values_identifiers_states_or_assignments_emitted": False,
    "bootstrap_draws_emitted": False,
    "encoder_fitted_or_changed": False,
    "historical_failed_gate_changed": False,
    "independent_external_replication": False,
    "novel_subtype_or_clinical_utility_claimed": False,
}
ORIGINAL_DEPENDENCIES = attempt3.dependencies
ORIGINAL_PARENT_PINS = attempt3.parent_pins
ORIGINAL_RUN_LOCKED = base.run_locked
ORIGINAL_AUDIT_SAVED = base.audit_saved
ORIGINAL_MAKE_PROTOCOL = base.make_protocol
CONFIGURED = False
_MEMBERSHIPS: list[dict] = []


def require(ok):
    base.require(ok)


def reviewed_inputs():
    """Check the separate diagnostic and the scope of the correction."""
    require(base.sha(PRIOR / "protocol.json") == PRIOR_PROTOCOL_SHA256
            and base.sha(PRIOR / "aggregate.json") == PRIOR_AGGREGATE_SHA256)
    diagnostic_receipt = base.read(DIAGNOSTIC_RECEIPT)
    require(set(diagnostic_receipt) == {
        "schema", "status", "protocol_path", "diagnostic_path",
        "protocol_sha256", "diagnostic_sha256"}
        and diagnostic_receipt["schema"] ==
        "bran-r7-obesity-context-saved-audit-receipt-v1"
        and diagnostic_receipt["status"] ==
        "saved_audit_passed_without_source_or_model_access"
        and diagnostic_receipt["protocol_path"] == str(DIAGNOSTIC_OUT / "protocol.json")
        and diagnostic_receipt["diagnostic_path"] == str(DIAGNOSTIC_OUT / "diagnostic.json")
        and diagnostic_receipt["protocol_sha256"] == base.sha(DIAGNOSTIC_OUT / "protocol.json")
        and diagnostic_receipt["diagnostic_sha256"] == base.sha(DIAGNOSTIC_OUT / "diagnostic.json"))
    diagnostic = base.read(DIAGNOSTIC_OUT / "diagnostic.json")
    require(diagnostic.get("schema") ==
            "bran-r7-obesity-context-diagnostic-v1-aggregate"
            and diagnostic.get("status") == "completed_diagnostic"
            and diagnostic.get("independent_source_projection_equal") is True
            and diagnostic.get("independent_context_diagnostic_equal") is True
            and diagnostic.get("diagnostic", {}).get("support_floors_passed") is True
            and diagnostic["diagnostic"].get("prior_context_terms_match") is True
            and diagnostic["diagnostic"]["discovery"]["status"] == "nuisance_full_rank"
            and diagnostic["diagnostic"]["evaluation_cgm_observed"]["status"] ==
            "nuisance_rank_deficient")
    return diagnostic_receipt


def guard():
    receipt = reviewed_inputs()
    admission = base.read(ADMISSION)
    require(set(admission) == {
        "schema", "status", "main_review", "independent_review", "synthetic_tests",
        "code_sha256", "diagnostic_receipt_sha256", "diagnostic_protocol_sha256",
        "diagnostic_aggregate_sha256", "amendment_sha256", "prior_protocol_sha256",
        "prior_aggregate_sha256"}
        and admission["schema"] == "bran-r7-obesity-rank-correction-admission-v1"
        and admission["status"] == "technical_target_estimability_followup"
        and admission["main_review"] == admission["independent_review"] == "GO"
        and type(admission["synthetic_tests"]) is int and admission["synthetic_tests"] >= 6
        and admission["code_sha256"] == base.hash_codes(OWNED)
        and admission["diagnostic_receipt_sha256"] == base.sha(DIAGNOSTIC_RECEIPT)
        and admission["diagnostic_protocol_sha256"] == receipt["protocol_sha256"]
        and admission["diagnostic_aggregate_sha256"] == receipt["diagnostic_sha256"]
        and admission["amendment_sha256"] == base.sha(AMENDMENT)
        and admission["prior_protocol_sha256"] == PRIOR_PROTOCOL_SHA256
        and admission["prior_aggregate_sha256"] == PRIOR_AGGREGATE_SHA256)
    return admission, receipt


def dependencies():
    old, source, order, routes, _kernel, names = ORIGINAL_DEPENDENCIES()
    import bran_r7_obesity_analysis_v2 as analysis
    import bran_r7_obesity_estimability_v2 as helper

    admission, receipt = guard()
    adapted = KernelAdapter(_kernel, analysis, helper)
    closure = tuple(sorted(set(names) | set(OWNED)))
    return old, source, order, routes, adapted, closure


class KernelAdapter:
    """Delegate to the fixed v1 preparation and substitute only the corrected solver."""

    def __init__(self, kernel, analysis, helper):
        self._kernel = kernel
        self._analysis = analysis
        self._helper = helper

    def __getattr__(self, name):
        return getattr(self._kernel, name)

    def summarize_structure(self, prepared):
        structure = self._kernel.summarize_structure(prepared)
        expected = prior_structure()
        require(self._kernel.validate_structure_summary(structure)
                and structure == expected)
        return structure

    def analyze(self, prepared, test_y):
        result = self._analysis.analyze(prepared, test_y, helper=self._helper)
        require(self._kernel.validate_analysis_report(result))
        membership = self._analysis.membership_summary(prepared)
        require(self._analysis.validate_membership_summary(membership))
        _MEMBERSHIPS.append(membership)
        return result


def prior_structure():
    require(base.sha(PRIOR / "protocol.json") == PRIOR_PROTOCOL_SHA256
            and base.sha(PRIOR / "aggregate.json") == PRIOR_AGGREGATE_SHA256)
    aggregate = base.read(PRIOR / "aggregate.json")
    structure = base.read(PRIOR / "structure.json")
    require(aggregate["result"]["structure"] == structure)
    return structure


def parent_pins():
    admission, receipt = guard()
    return {
        **ORIGINAL_PARENT_PINS(),
        "correction_admission": base.sha(ADMISSION),
        "diagnostic_saved_audit_receipt": base.sha(DIAGNOSTIC_RECEIPT),
        "diagnostic_protocol": receipt["protocol_sha256"],
        "diagnostic_aggregate": receipt["diagnostic_sha256"],
        "correction_contract": base.sha(AMENDMENT),
        "prior_attempt3_protocol": PRIOR_PROTOCOL_SHA256,
        "prior_attempt3_aggregate": PRIOR_AGGREGATE_SHA256,
    }


def make_protocol(pre, context, source, names):
    frozen = ORIGINAL_MAKE_PROTOCOL(pre, context, source, names)
    require(frozen["contract_sha256"] == base.sha(base.CONTRACT))
    frozen["rank_correction"] = {
        "method": "FWL_unchanged_nuisance_span",
        "tolerance": "float64_numpy_matrix_rank_default",
        "historical_full_design_rank_gate_changed": False,
        "versioned_target_estimability_amendment": True,
        "correction_contract_sha256": base.sha(AMENDMENT),
    }
    frozen["prior_attempt3"] = {
        "protocol_sha256": PRIOR_PROTOCOL_SHA256,
        "aggregate_sha256": PRIOR_AGGREGATE_SHA256,
    }
    return frozen


def _extension_failure(phase, error):
    if OUT.is_dir() and not (OUT / "extension_failure.json").exists():
        frames = [{"file": Path(frame.filename).name, "line": frame.lineno}
                  for frame in traceback.extract_tb(error.__traceback__)
                  if Path(frame.filename).parent == ROOT]
        base.write_new(OUT / "extension_failure.json", {
            "schema": SCHEMA + "-extension-failure",
            "status": "closed_extension_failure", "phase": phase,
            "error_class": type(error).__name__ if type(error).__name__ in {
                "ValueError", "TypeError", "KeyError", "OSError", "RuntimeError",
                "ImportError", "AssertionError", "IndexError", "AttributeError"} else "other",
            "code_only_frames": frames[-12:], "exception_text_emitted": False, **FLAGS})


def run_locked_attempt4():
    _MEMBERSHIPS.clear()
    result = ORIGINAL_RUN_LOCKED()
    if result.get("status") != "completed_pending_saved_audit":
        return result
    try:
        require(len(_MEMBERSHIPS) == 2 and _MEMBERSHIPS[0] == _MEMBERSHIPS[1]
                and _MEMBERSHIPS[0]["heldout_outcomes_used"] is False)
        protocol = base.read(OUT / "protocol.json")
        aggregate = base.read(OUT / "aggregate.json")
        require(aggregate["result"]["structure"] == prior_structure())
        membership = {
            "schema": SCHEMA + "-membership",
            "status": "completed_descriptive_membership",
            "protocol_sha256": base.sha(OUT / "protocol.json"),
            "aggregate_sha256": base.sha(OUT / "aggregate.json"),
            "membership": _MEMBERSHIPS[0], **FLAGS,
        }
        require(membership["protocol_sha256"] == aggregate["protocol_sha256"]
                and _MEMBERSHIPS[0]["schema"] == "bran-r7-obesity-modality-membership-v2")
        base.write_new(OUT / "membership.json", membership)
        base.write_new(OUT / "extension_completed.json", {
            "schema": SCHEMA + "-extension-completed", "status": "completed",
            "protocol_sha256": membership["protocol_sha256"],
            "aggregate_sha256": membership["aggregate_sha256"],
            "membership_sha256": base.sha(OUT / "membership.json"), **FLAGS,
        })
        return {"status": "completed_pending_saved_audit", **FLAGS}
    except BaseException as error:
        _extension_failure("membership_extension", error)
        return {"status": "closed_extension_failure", **FLAGS}


def audit_saved_attempt4():
    require(OUT.is_dir() and not OUT.is_symlink()
            and {p.name for p in OUT.iterdir()} == {
                "protocol.json", "progress.json", "aggregate.json", "completed.json",
                "structure.json", "membership.json", "extension_completed.json"})
    for path in OUT.iterdir():
        require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    admission, receipt = guard()
    prior_protocol = base.read(PRIOR / "protocol.json")
    require(base.sha(PRIOR / "protocol.json") == PRIOR_PROTOCOL_SHA256
            and base.sha(PRIOR / "aggregate.json") == PRIOR_AGGREGATE_SHA256)
    protocol = base.read(OUT / "protocol.json")
    aggregate = base.read(OUT / "aggregate.json")
    completed = base.read(OUT / "completed.json")
    membership = base.read(OUT / "membership.json")
    extension = base.read(OUT / "extension_completed.json")
    protocol_pin = base.sha(OUT / "protocol.json")
    aggregate_pin = base.sha(OUT / "aggregate.json")
    expected_code = dict(prior_protocol["code_sha256"])
    require(base.hash_codes(tuple(expected_code)) == expected_code)
    expected_code.update(base.hash_codes(OWNED))
    expected_parents = dict(prior_protocol["parent_f6_sha256"])
    expected_parents.update({
        "correction_admission": base.sha(ADMISSION),
        "diagnostic_saved_audit_receipt": base.sha(DIAGNOSTIC_RECEIPT),
        "diagnostic_protocol": receipt["protocol_sha256"],
        "diagnostic_aggregate": receipt["diagnostic_sha256"],
        "correction_contract": base.sha(AMENDMENT),
        "prior_attempt3_protocol": PRIOR_PROTOCOL_SHA256,
        "prior_attempt3_aggregate": PRIOR_AGGREGATE_SHA256,
    })
    require_protocol_extension(protocol, prior_protocol, expected_code, expected_parents,
                               base.sha(AMENDMENT))
    require(aggregate["schema"] == base.SCHEMA + "-aggregate"
            and aggregate["status"] == "completed_exploratory_analysis"
            and aggregate["protocol_sha256"] == protocol_pin
            and aggregate["result"]["structure"] == base.read(OUT / "structure.json")
            and aggregate["result"]["structure"] == prior_structure())
    base.validate_aggregate(aggregate, protocol_pin)
    require(aggregate["independent_source_projection_equal"] is True
            and aggregate["independent_checkpoint_routes_equal"] is True
            and aggregate["independent_fixed_analysis_equal"] is True)
    require(set(completed) == {
                "schema", "status", "protocol_sha256", "aggregate_sha256",
                "elapsed_seconds", *FLAGS}
            and completed["schema"] == base.SCHEMA + "-completed"
            and completed["status"] == "completed"
            and completed["protocol_sha256"] == protocol_pin
            and completed["aggregate_sha256"] == aggregate_pin
            and math.isfinite(completed["elapsed_seconds"])
            and all(completed[key] is value for key, value in FLAGS.items()))
    require(set(membership) == {
                "schema", "status", "protocol_sha256", "aggregate_sha256",
                "membership", *FLAGS}
            and membership["schema"] == SCHEMA + "-membership"
            and membership["status"] == "completed_descriptive_membership"
            and membership["protocol_sha256"] == protocol_pin
            and membership["aggregate_sha256"] == aggregate_pin
            and all(membership[key] is value for key, value in FLAGS.items()))
    import bran_r7_obesity_analysis_v2 as analysis
    require(analysis.validate_membership_summary(membership["membership"])
            and membership["membership"]["heldout_outcomes_used"] is False)
    require(set(extension) == {
                "schema", "status", "protocol_sha256", "aggregate_sha256",
                "membership_sha256", *FLAGS}
            and extension["schema"] == SCHEMA + "-extension-completed"
            and extension["status"] == "completed"
            and extension["protocol_sha256"] == protocol_pin
            and extension["aggregate_sha256"] == aggregate_pin
            and extension["membership_sha256"] == base.sha(OUT / "membership.json")
            and all(extension[key] is value for key, value in FLAGS.items()))
    progress = base.read(OUT / "progress.json")
    require(set(progress) == {"schema", "phase", "status", "pid", *FLAGS}
            and progress["schema"] == base.SCHEMA + "-progress"
            and progress["phase"] == "completed" and progress["status"] == "completed"
            and type(progress["pid"]) is int
            and all(progress[key] is value for key, value in FLAGS.items()))
    return {"status": "saved_audit_passed_without_patient_or_model_access",
            "protocol_sha256": protocol_pin, "aggregate_sha256": aggregate_pin,
            "membership_sha256": base.sha(OUT / "membership.json"),
            "extension_sha256": base.sha(OUT / "extension_completed.json"), **FLAGS}


def require_protocol_extension(protocol, prior_protocol, expected_code,
                               expected_parents, amendment_sha256):
    require(set(protocol) == set(prior_protocol) | {"rank_correction", "prior_attempt3"})
    for key, value in prior_protocol.items():
        if key == "code_sha256":
            require(protocol[key] == expected_code)
        elif key == "parent_f6_sha256":
            require(protocol[key] == expected_parents)
        else:
            require(protocol[key] == value)
    require(protocol["prior_attempt3"] == {
        "protocol_sha256": PRIOR_PROTOCOL_SHA256,
        "aggregate_sha256": PRIOR_AGGREGATE_SHA256}
        and protocol["rank_correction"] == {
            "method": "FWL_unchanged_nuisance_span",
            "tolerance": "float64_numpy_matrix_rank_default",
            "historical_full_design_rank_gate_changed": False,
            "versioned_target_estimability_amendment": True,
            "correction_contract_sha256": amendment_sha256})
    return True


def configure():
    global CONFIGURED
    require(not CONFIGURED)
    guard()
    base.OUT = OUT
    base.OWNED = (*base.OWNED, *OWNED)
    base.dependencies = dependencies
    base.parent_pins = parent_pins
    base.make_protocol = make_protocol
    base.run_locked = run_locked_attempt4
    base.audit_saved = audit_saved_attempt4
    CONFIGURED = True


def main():
    try:
        with base.quiet():
            configure()
    except BaseException:
        print(json.dumps({"status": "closed_preflight_failure", **FLAGS}, sort_keys=True))
        return 1
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
