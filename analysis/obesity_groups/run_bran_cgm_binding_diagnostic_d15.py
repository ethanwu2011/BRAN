"""Runner that locates the component behind the D13 raw-CGM binding failure (D15)."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import traceback
from typing import Any

from threadpoolctl import threadpool_limits

import bran_cgm_binding_diagnostic_d15 as diagnostic
import run_bran_cgm_orthogonal_diagnostic_d13 as d13
from run_bran_multisource_retinal_features_v2 import LOCK, quiet


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_CGM_BINDING_D15_ATTEMPT1"
SCHEMA = "bran-cgm-binding-d15-aggregate-v1"
PROTOCOL_SCHEMA = "bran-cgm-binding-d15-protocol-v1"
ERROR = "bran_cgm_binding_d15_runner_failed"
D13_PROTOCOL_SHA256 = "e63adc0f30c92244190b9024dbdaaaa134b91d20858dcec8cf7c84c1e36792ca"
D13_FAILURE_SHA256 = "e00b2ccf756b0c0cae597061685ec25d5e07265cd4a415af3478d8dd19a4f4a2"
CODE_FILES = (
    "bran_cgm_binding_diagnostic_d15.py",
    "run_bran_cgm_binding_diagnostic_d15.py",
    "test_bran_cgm_binding_diagnostic_d15.py",
    "test_run_bran_cgm_binding_diagnostic_d15.py",
    "BRAN_CLINICAL_DISCOVERY_2026-09-30/D15_CGM_BINDING_CONTRACT.txt",
    "run_bran_cgm_orthogonal_diagnostic_d13.py",
    "bran_cgm_orthogonal_diagnostic_d13.py",
    "bran_independent_phenotype_preflight_v1.py",
    "bran_independent_phenotype_preflight_io_v1.py",
    "bran_phenotype_whitelist_diagnostic_v1.py",
    "run_bran_multisource_retinal_features_v2.py",
)
FLAGS = {
    "patient_level_output_emitted": False,
    "current_component_hashes_emitted": False,
    "patient_files_or_ids_emitted": False,
    "cgm_target_values_or_masks_computed": False,
    "clinical_effect_run": False,
    "source_gate_repaired": False,
    "models_fitted": 0,
}
PHASES = (
    "prior_authentication", "protocol", "small_components", "raw_joint_if_needed",
    "post_binding", "aggregate", "completed",
)
EXCEPTION_CLASSES = frozenset({
    "ValueError", "TypeError", "KeyError", "RuntimeError", "OSError",
    "MemoryError", "PermissionError", "ImportError", "FileNotFoundError",
    "AssertionError",
})


def require(condition: bool) -> None:
    if not condition:
        raise ValueError(ERROR) from None


def _sha(path: Path) -> str:
    require(path.is_file() and not path.is_symlink())
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha_if_regular(path: Path) -> str | None:
    return _sha(path) if path.is_file() and not path.is_symlink() else None


def _code_hashes(root: Path) -> dict[str, str]:
    result = {}
    for name in CODE_FILES:
        path = root / name
        require(path.resolve().is_relative_to(root.resolve()) and not path.is_symlink())
        result[name] = _sha(path)
    return result


def _read(path: Path) -> dict[str, Any]:
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 8_000_000)
    value = json.loads(path.read_text(encoding="utf-8"))
    require(type(value) is dict)
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    require(type(value) is dict and not path.exists() and not path.is_symlink())
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _authenticate_prior(root: Path):
    prior_dir = root / d13.OUT.name
    require(_sha(prior_dir / "protocol.json") == D13_PROTOCOL_SHA256)
    require(_sha(prior_dir / "failure.json") == D13_FAILURE_SHA256)
    old_protocol = _read(prior_dir / "protocol.json")
    failure = _read(prior_dir / "failure.json")
    require(old_protocol["schema"] == d13.PROTOCOL_SCHEMA
            and old_protocol["status"] == "frozen_before_source_projection")
    require(failure["schema"] == d13.SCHEMA + "-failure"
            and failure["status"] == "closed_failure"
            and failure["phase"] == "first_projection")
    upstream, snapshot = d13._upstream(root)
    require(old_protocol["raw_cgm_joint_snapshot_sha256"] == snapshot)
    require(old_protocol["code_sha256"] == d13._code_hashes(root))
    require(old_protocol["cgm_manifest_sha256"] == upstream["manifest_hashes"]["cgm"]
            and old_protocol["measurement_sha256"] == upstream["measurement_sha256"])
    return old_protocol, upstream


def _protocol(root: Path) -> dict[str, Any]:
    return {
        "schema": PROTOCOL_SCHEMA,
        "status": "frozen_before_component_comparison",
        "d13_protocol_sha256": D13_PROTOCOL_SHA256,
        "d13_failure_sha256": D13_FAILURE_SHA256,
        "comparison_order": ["cgm_manifest", "clinical_measurement", "raw_cgm_joint_if_small_equal"],
        "raw_joint_skip_rule": "skip_if_either_small_component_differs",
        "raw_joint_semantics": "old_ordered_ids_and_file_stat_plus_content_fingerprint",
        "metadata_versus_content_separable": False,
        "code_sha256": _code_hashes(root),
        **FLAGS,
    }


def _small_hashes(upstream: dict[str, Any]) -> tuple[str | None, str | None]:
    root = Path(upstream["data_roots"]["dataset_root"])
    manifest = _sha_if_regular(root / "wearable_blood_glucose/manifest.tsv")
    measurement = d13.raw._measurement_binding(upstream)
    return manifest, measurement


def _raw_joint_hash(root: Path, upstream: dict[str, Any]) -> str:
    ids, _outer, _memberships = d13._context(root, upstream)
    _paths, fingerprint = d13.raw.raw_snapshot(upstream, ids)
    require(d13.raw.valid_sha(fingerprint))
    return fingerprint


def _validate_aggregate(value: dict[str, Any], protocol_sha: str) -> None:
    require(type(value) is dict and set(value) == {
        "schema", "status", "protocol_sha256", "component_diagnostic",
        "small_components_rechecked", "code_and_prior_rechecked", *FLAGS,
    })
    require(value["schema"] == SCHEMA
            and value["status"] == "completed_binding_diagnostic_only"
            and value["protocol_sha256"] == protocol_sha)
    diagnostic.validate_report(value["component_diagnostic"])
    require(value["small_components_rechecked"] is True
            and value["code_and_prior_rechecked"] is True)
    require(all(value[key] == expected and type(value[key]) is type(expected)
                for key, expected in FLAGS.items()))


def _failure(out: Path, phase: str, error: BaseException) -> None:
    if (out / "completed.json").exists() or (out / "failure.json").exists():
        return
    frames = []
    for frame in traceback.extract_tb(error.__traceback__):
        path = Path(frame.filename)
        if path.parent == ROOT and path.name in {Path(name).name for name in CODE_FILES}:
            frames.append({"file": path.name, "line": frame.lineno})
    kind = type(error).__name__
    value = {
        "schema": SCHEMA + "-failure",
        "status": "closed_failure",
        "phase": phase if phase in PHASES else "protocol",
        "error_class": kind if kind in EXCEPTION_CLASSES else "other",
        "code_only_frames": frames[:8],
        "exception_text_emitted": False,
        **FLAGS,
    }
    try:
        _write(out / "failure.json", value)
    except BaseException:
        pass


def _execute_lifecycle(out: Path, protocol: dict[str, Any], expected_small,
                       small_probe, raw_probe, reauthenticate):
    """Injectable source-only lifecycle used by synthetic tests."""
    require(not out.exists() and not out.is_symlink())
    out.mkdir(mode=0o700)
    phase = "protocol"
    try:
        _write(out / "protocol.json", protocol)
        protocol_sha = _sha(out / "protocol.json")
        phase = "small_components"
        current_small = small_probe()
        require(type(current_small) is tuple and len(current_small) == 2)
        manifest_equal = current_small[0] == expected_small[0]
        measurement_equal = current_small[1] == expected_small[1]
        phase = "raw_joint_if_needed"
        raw_equal = raw_probe() if manifest_equal and measurement_equal else None
        phase = "post_binding"
        require(small_probe() == current_small)
        reauthenticate()
        report = diagnostic.evaluate(manifest_equal, measurement_equal, raw_equal)
        phase = "aggregate"
        aggregate = {
            "schema": SCHEMA,
            "status": "completed_binding_diagnostic_only",
            "protocol_sha256": protocol_sha,
            "component_diagnostic": report,
            "small_components_rechecked": True,
            "code_and_prior_rechecked": True,
            **FLAGS,
        }
        _validate_aggregate(aggregate, protocol_sha)
        _write(out / "aggregate.json", aggregate)
        phase = "completed"
        _write(out / "completed.json", {
            "schema": SCHEMA + "-completed",
            "status": "completed_binding_diagnostic_only",
            "protocol_sha256": protocol_sha,
            "aggregate_sha256": _sha(out / "aggregate.json"),
            **FLAGS,
        })
        return {"status": "completed_binding_diagnostic_only", **FLAGS}
    except BaseException as error:
        _failure(out, phase, error)
        return {"status": "closed_failure", "phase": phase, **FLAGS}


def _run_locked(root: Path) -> dict[str, Any]:
    require(root == ROOT and not OUT.exists() and not OUT.is_symlink())
    try:
        old_protocol, upstream = _authenticate_prior(root)
        protocol = _protocol(root)
    except BaseException as error:
        OUT.mkdir(mode=0o700)
        _failure(OUT, "prior_authentication", error)
        return {"status": "closed_failure", "phase": "prior_authentication", **FLAGS}
    expected_small = (
        old_protocol["cgm_manifest_sha256"],
        old_protocol["measurement_sha256"],
    )

    def small_probe():
        return _small_hashes(upstream)

    def raw_probe():
        return _raw_joint_hash(root, upstream) == old_protocol["raw_cgm_joint_snapshot_sha256"]

    def reauthenticate():
        again_old, again_upstream = _authenticate_prior(root)
        require(again_old == old_protocol and again_upstream == upstream)
        require(_code_hashes(root) == protocol["code_sha256"])

    return _execute_lifecycle(OUT, protocol, expected_small,
                              small_probe, raw_probe, reauthenticate)


def run(root: Path = ROOT) -> dict[str, Any]:
    try:
        with quiet():
            with LOCK.open("a+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {"status": "busy", **FLAGS}
                with threadpool_limits(limits=2):
                    return _run_locked(root)
    except BaseException:
        return {"status": "closed_failure_or_busy", **FLAGS}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-source-after-main-review", action="store_true")
    args = parser.parse_args()
    if not args.run_source_after_main_review:
        print(json.dumps({"status": "awaiting_main_review", **FLAGS}, sort_keys=True))
        return 2
    result = run()
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "completed_binding_diagnostic_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
