"""Third run of the R7 obesity modality analysis, with the analysis unchanged and a metadata-only source binding."""
from pathlib import Path

import run_bran_r7_obesity_modality_v1 as base


ROOT = Path(__file__).resolve().parent
WORK = ROOT / "BRAN_R7_OBESITY_MODALITY_2026-10-22"
OUT = ROOT / "BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT3"
MIGRATION = WORK / "private_artifacts/metadata_migration_admission_v1.json"
MIGRATION_SHA256 = "2af6f78e0793bba249c285e7cc474094964c1d07080117f012e69bb27e68dd65"
DIAGNOSTIC = ROOT / "BRAN_R7_OBESITY_SOURCE_BINDING_DIAGNOSTIC_V1_ATTEMPT1/diagnostic.json"
DIAGNOSTIC_SHA256 = "93ed1f70a277545668f19cb66e2654440e7e5da95e6bd78145b904080b612deb"
PRIVATE_EVIDENCE = DIAGNOSTIC.parent / "current_snapshot.private.json"
PRIVATE_EVIDENCE_SHA256 = "56dcfdbe8ed990ca5d6880d8377f18b993d206614374527572bde9d9228cce82"
BASE_SHA256 = "db2b9d344a4a60f136a556db6b9e4caf4b9350401ef0acbf36b9165f9420acf7"
ORIGINAL_DEPENDENCIES = base.dependencies
ORIGINAL_PARENT_PINS = base.parent_pins
OWNED = (
    "run_bran_r7_obesity_modality_v1_attempt3.py",
    "test_run_bran_r7_obesity_modality_v1_attempt3.py",
    "run_bran_r7_obesity_workflow_v1.py",
    "test_run_bran_r7_obesity_workflow_v1.py",
    "test_bran_r7_obesity_runtime_smoke_v1.py",
    "BRAN_R7_OBESITY_MODALITY_2026-10-22/ENVIRONMENT_PIN_V1.json",
)
CONFIGURED = False


def guard():
    import diagnose_bran_r7_obesity_source_binding_v1 as diagnostic

    diagnostic.verify_attempt2()
    diagnostic.verify_reviewed_code()
    base.require(base.sha(ROOT / "run_bran_r7_obesity_modality_v1.py") == BASE_SHA256
                 and base.sha(MIGRATION) == MIGRATION_SHA256
                 and base.sha(DIAGNOSTIC) == DIAGNOSTIC_SHA256
                 and base.sha(PRIVATE_EVIDENCE) == PRIVATE_EVIDENCE_SHA256)
    return base.read(MIGRATION)


def dependencies():
    old, source, order, routes, kernel, names = ORIGINAL_DEPENDENCIES()
    import bran_r7_obesity_source_migration_v1 as migration

    admission = guard()
    adapted = migration.build_adapter(source, admission,
                                      PRIVATE_EVIDENCE, PRIVATE_EVIDENCE_SHA256)
    closure = tuple(sorted(set(names) | set(OWNED) | set(adapted.CODE)))
    return old, adapted, order, routes, kernel, closure


def parent_pins():
    guard()
    return {
        **ORIGINAL_PARENT_PINS(),
        "metadata_migration_admission": MIGRATION_SHA256,
        "source_binding_diagnostic": DIAGNOSTIC_SHA256,
        "private_source_binding_evidence": PRIVATE_EVIDENCE_SHA256,
        "attempt2_failure": "1a59b5a4e012a4786e9aa113ed42a888c1cf30cf67aef47d0fa9c7a7046c0e4b",
        "environment_pin": base.sha(WORK / "ENVIRONMENT_PIN_V1.json"),
    }


def configure():
    global CONFIGURED
    base.require(not CONFIGURED)
    guard()
    base.OUT = OUT
    base.OWNED = (*base.OWNED, *OWNED)
    base.dependencies = dependencies
    base.parent_pins = parent_pins
    CONFIGURED = True


def main():
    try:
        with base.quiet():
            configure()
    except BaseException:
        import json
        print(json.dumps({"status": "closed_metadata_migration_preflight_failure", **base.FLAGS},
                         sort_keys=True))
        return 1
    return base.main()


if __name__ == "__main__":
    raise SystemExit(main())
