"""Boolean checks that locate the D13 CGM source-binding failure (D15)."""

from __future__ import annotations

from typing import Any


SCHEMA = "bran-cgm-binding-diagnostic-d15-v1"
COMPONENTS = ("cgm_manifest", "clinical_measurement", "raw_cgm_joint")


class CGMBindingDiagnosticError(ValueError):
    """Validation failure with no data in its message."""


def require(condition: bool) -> None:
    if not condition:
        raise CGMBindingDiagnosticError("cgm_binding_diagnostic_failed") from None


def evaluate(
    manifest_equal: bool,
    measurement_equal: bool,
    raw_joint_equal: bool | None,
) -> dict[str, Any]:
    """Report equality only, preserving an untested raw-joint state."""
    require(type(manifest_equal) is bool and type(measurement_equal) is bool)
    raw_checked = manifest_equal and measurement_equal
    require((type(raw_joint_equal) is bool) if raw_checked else raw_joint_equal is None)
    report = {
        "schema": SCHEMA,
        "status": "source_binding_components_only",
        "component_equal": {
            "cgm_manifest": manifest_equal,
            "clinical_measurement": measurement_equal,
            "raw_cgm_joint": raw_joint_equal,
        },
        "raw_joint_checked": raw_checked,
        "all_components_equal": bool(raw_checked and raw_joint_equal),
        "raw_metadata_versus_content_distinguished": False,
        "clinical_source_admitted": False,
        "patient_content_serialized": False,
        "models_fitted": 0,
    }
    validate_report(report)
    return report


def validate_report(report: dict[str, Any]) -> None:
    require(type(report) is dict and set(report) == {
        "schema", "status", "component_equal", "raw_joint_checked",
        "all_components_equal", "raw_metadata_versus_content_distinguished",
        "clinical_source_admitted", "patient_content_serialized", "models_fitted",
    })
    require(report["schema"] == SCHEMA
            and report["status"] == "source_binding_components_only")
    flags = report["component_equal"]
    require(type(flags) is dict and set(flags) == set(COMPONENTS))
    require(type(flags["cgm_manifest"]) is bool
            and type(flags["clinical_measurement"]) is bool)
    checked = flags["cgm_manifest"] and flags["clinical_measurement"]
    require(type(report["raw_joint_checked"]) is bool
            and report["raw_joint_checked"] is checked)
    require((type(flags["raw_cgm_joint"]) is bool)
            if checked else flags["raw_cgm_joint"] is None)
    require(type(report["all_components_equal"]) is bool
            and report["all_components_equal"] is bool(checked and flags["raw_cgm_joint"]))
    require(report["raw_metadata_versus_content_distinguished"] is False
            and report["clinical_source_admitted"] is False
            and report["patient_content_serialized"] is False)
    require(type(report["models_fitted"]) is int and report["models_fitted"] == 0)
