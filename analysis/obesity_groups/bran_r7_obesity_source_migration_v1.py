"""Adapter for the metadata-only migration of the D17 source binding.

Importing this module does no source or model I/O. The approval record format
comes from the source-binding diagnostic and its local private cache. The
unchanged F6 project, support and comparison functions still define the result.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import stat
from types import SimpleNamespace
from typing import Any, Callable, Mapping

import numpy as np

import diagnose_bran_r7_obesity_source_binding_v1 as diagnostic_contract


ADMISSION_SCHEMA = "bran-r7-cgm-metadata-migration-admission-v1"
DIAGNOSTIC_SCHEMA = "bran-r7-obesity-source-binding-diagnostic-v1"
PRIVATE_SCHEMA = "bran-r7-obesity-source-binding-private-v1"
POLICY_RELATIVE = Path("BRAN_R7_OBESITY_MODALITY_2026-10-22/METADATA_MIGRATION_POLICY_V1.txt")
CONTRACT_RELATIVE = Path("BRAN_R7_OBESITY_MODALITY_2026-10-22/CONTRACT.txt")
PLAN_RELATIVE = Path("BRAN_R7_OBESITY_MODALITY_2026-10-22/REPAIR_PLAN_V1.txt")
COMPONENT_KEYS = frozenset({
    "presence_sha256", "content_sha256", "metadata_sha256", "current_joint_sha256"})
COMPARISON_KEYS = frozenset({
    "frozen_keyset_matches", "current_keyset_matches", "presence_matches",
    "content_matches", "metadata_matches", "joint_matches", "path_length_matches"})
FLAGS = {
    "source_qualified": False,
    "dex_projection_called": False,
    "checkpoint_or_model_loaded": False,
    "clustering_or_effect_called": False,
    "raw_hashes_or_source_values_emitted": False,
}
ERROR = "bran_r7_cgm_source_migration_admission_failed"
EXPECTED_CONTRACT_SHA256 = "ab656c4b4ec589fab4c7b67c2bcb8cff8f30ecad52cb893f4fb2977d8e1357e2"
EXPECTED_PLAN_SHA256 = "ee1744f7d563b2fc545a9acd0a51513e27a012205600ffb99967bfae66f8fcc2"
ADAPTER_CODE = (
    "bran_r7_obesity_source_migration_v1.py",
    "test_bran_r7_obesity_source_migration_v1.py",
    "diagnose_bran_r7_obesity_source_binding_v1.py",
    "test_diagnose_bran_r7_obesity_source_binding_v1.py",
    "BRAN_R7_OBESITY_MODALITY_2026-10-22/METADATA_MIGRATION_POLICY_V1.txt",
    "BRAN_R7_OBESITY_MODALITY_2026-10-22/CONTRACT.txt",
    "BRAN_R7_OBESITY_MODALITY_2026-10-22/REPAIR_PLAN_V1.txt",
)


class MigrationAdmissionError(ValueError):
    """Approval or source-binding error with no data in its message."""


def _require(condition: bool) -> None:
    if not condition:
        raise MigrationAdmissionError(ERROR) from None


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _valid_sha(value: Any) -> bool:
    return (type(value) is str and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def _file_hash(path: Path, *, max_bytes: int = 64_000_000) -> str:
    _require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
             and path.stat().st_size <= max_bytes)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_local_file(value: Any, root: Path, *, secure_parent: bool = False) -> Path:
    _require(type(value) is str)
    path = Path(value)
    _require(path.is_absolute() and str(path) == str(path.resolve())
             and path.resolve().is_relative_to(root.resolve())
             and path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)
    if secure_parent:
        _require(stat.S_IMODE(path.parent.stat().st_mode) == 0o700
                 and stat.S_IMODE(path.stat().st_mode) == 0o600)
    return path


def _read_json(path: Path, *, max_bytes: int = 8_000_000) -> dict[str, Any]:
    _require(path.stat().st_size <= max_bytes)

    def unique(pairs):
        out = {}
        for key, value in pairs:
            _require(key not in out)
            out[key] = value
        return out

    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: _require(False))
    _require(type(value) is dict)
    return value


def _valid_components(value: Any) -> bool:
    return (type(value) is dict and set(value) == COMPONENT_KEYS
            and all(_valid_sha(item) for item in value.values()))


def _expected_code_names(base: Any, private_code: Mapping[str, Any]) -> set[str]:
    historical = getattr(base.d40.source.d17, "CODE_FILES", ())
    names = (set(getattr(base, "CODE", ())) | set(ADAPTER_CODE)
             | set(private_code) | set(historical))
    _require(all(type(name) is str and name and not Path(name).is_absolute()
                 and ".." not in Path(name).parts for name in names))
    return names


def _validate_comparison(value: Any, old: Any, current: Any,
                         path_length_matches: Any) -> None:
    _require(type(value) is dict and set(value) == COMPARISON_KEYS
             and all(type(flag) is bool for flag in value.values()))
    _require(_valid_components(old) and _valid_components(current))
    _require(value["frozen_keyset_matches"] is True
             and value["current_keyset_matches"] is True
             and value["presence_matches"] is (old["presence_sha256"] == current["presence_sha256"])
             and value["content_matches"] is (old["content_sha256"] == current["content_sha256"])
             and value["metadata_matches"] is (old["metadata_sha256"] == current["metadata_sha256"])
             and value["joint_matches"] is (old["current_joint_sha256"] == current["current_joint_sha256"])
             and value["path_length_matches"] is True
             and path_length_matches is True)
    _require(value["presence_matches"] and value["content_matches"]
             and not value["metadata_matches"] and not value["joint_matches"])


def _validate_admission(base: Any, admission: Mapping[str, Any],
                        cache_path: str | Path, expected_cache_sha256: str,
                        admission_digest: str) -> dict[str, Any]:
    _require(type(admission) is dict and set(admission) == {
        "schema", "status", "policy_sha256", "diagnostic_path", "diagnostic_sha256",
        "private_snapshot_cache_path", "private_snapshot_cache_sha256",
        "source_protocol_path", "source_protocol_sha256", "contract_sha256",
        "repair_plan_sha256", "frozen_component_bindings", "current_component_bindings",
        "comparison", "path_length_matches", "reviewed_code_sha256", *FLAGS})
    _require(admission["schema"] == ADMISSION_SCHEMA
             and admission["status"] == "admitted_metadata_only"
             and all(admission[k] == v and type(admission[k]) is bool
                     for k, v in FLAGS.items())
             and _hash_bytes(_json_bytes(admission)) == admission_digest)

    root = Path(base.ROOT).resolve()
    policy = root / POLICY_RELATIVE
    contract = root / CONTRACT_RELATIVE
    plan = root / PLAN_RELATIVE
    for field, path in (("policy_sha256", policy), ("contract_sha256", contract),
                        ("repair_plan_sha256", plan)):
        _require(_valid_sha(admission[field]) and _file_hash(path) == admission[field])
    _require(admission["contract_sha256"] == EXPECTED_CONTRACT_SHA256
             and admission["repair_plan_sha256"] == EXPECTED_PLAN_SHA256
             and diagnostic_contract.CONTRACT_SHA256 == EXPECTED_CONTRACT_SHA256
             and diagnostic_contract.PLAN_SHA256 == EXPECTED_PLAN_SHA256)

    diag_path = _canonical_local_file(admission["diagnostic_path"], root, secure_parent=True)
    cache = _canonical_local_file(str(cache_path), root, secure_parent=True)
    _require(str(cache) == admission["private_snapshot_cache_path"]
             and _valid_sha(expected_cache_sha256)
             and admission["private_snapshot_cache_sha256"] == expected_cache_sha256
             and _file_hash(cache) == expected_cache_sha256
             and _valid_sha(admission["diagnostic_sha256"])
             and _file_hash(diag_path) == admission["diagnostic_sha256"])
    _require(cache.parent == diag_path.parent
             and diag_path.name == "diagnostic.json"
             and cache.name == "current_snapshot.private.json")

    diagnostic = _read_json(diag_path)
    _require(set(diagnostic) == {"schema", "status", "comparison",
                                 "private_snapshot_cache", *FLAGS}
             and diagnostic["schema"] == DIAGNOSTIC_SCHEMA
             and diagnostic["status"] == "closed_binding_mismatch"
             and diagnostic["private_snapshot_cache"] == cache.name
             and all(diagnostic[k] == v and type(diagnostic[k]) is bool
                     for k, v in FLAGS.items())
             and diagnostic["comparison"] == admission["comparison"])

    private = _read_json(cache)
    _require(set(private) == {
        "schema", "cache_path", "source_protocol_path", "source_protocol_sha256",
        "attempt2_failure_sha256", "contract_sha256", "repair_plan_sha256",
        "reviewed_code_sha256", "frozen_component_bindings", "current_component_bindings",
        "path_length_matches", *FLAGS}
        and private["schema"] == "bran-r7-obesity-source-binding-private-v1"
        and private["cache_path"] == str(cache)
        and all(private[k] == v and type(private[k]) is bool for k, v in FLAGS.items()))
    _require(private["frozen_component_bindings"] == admission["frozen_component_bindings"]
             and private["current_component_bindings"] == admission["current_component_bindings"])
    _validate_comparison(admission["comparison"], admission["frozen_component_bindings"],
                         admission["current_component_bindings"], admission["path_length_matches"])
    _require(private["path_length_matches"] is True
             and private["contract_sha256"] == admission["contract_sha256"]
             and private["repair_plan_sha256"] == admission["repair_plan_sha256"]
             and private["attempt2_failure_sha256"] == diagnostic_contract.FAILURE_SHA256)

    d17_runner = base.d40.source.d17
    protocol_path = Path(admission["source_protocol_path"])
    expected_protocol_path = Path(d17_runner.PROTOCOL_PATH).resolve()
    protocol_path = _canonical_local_file(str(protocol_path), root)
    _require(protocol_path.resolve() == expected_protocol_path
             and _valid_sha(admission["source_protocol_sha256"])
             and private["source_protocol_path"] == str(protocol_path)
             and private["source_protocol_sha256"] == admission["source_protocol_sha256"]
             and _file_hash(protocol_path) == admission["source_protocol_sha256"])
    original_protocol = _read_json(protocol_path)
    _require(original_protocol.get("component_bindings") == admission["frozen_component_bindings"]
             and type(original_protocol.get("code_sha256")) is dict)

    private_code = private["reviewed_code_sha256"]
    code_pins = admission["reviewed_code_sha256"]
    _require(type(private_code) is dict and type(code_pins) is dict
             and private_code == diagnostic_contract.CODE_PINS
             and set(code_pins) == _expected_code_names(base, private_code)
             and all(_valid_sha(v) for v in code_pins.values()))
    historical_pins = original_protocol["code_sha256"]
    _require(type(historical_pins) is dict and historical_pins
             and set(historical_pins).issubset(code_pins)
             and all(code_pins[name] == value for name, value in historical_pins.items())
             and all(code_pins.get(name) == value for name, value in private_code.items()))
    for name, expected_hash in code_pins.items():
        code_file = root / name
        _require(code_file.resolve().is_relative_to(root)
                 and _file_hash(code_file) == expected_hash)
    return {
        "root": root, "receipt_sha256": admission_digest,
        "diagnostic_path": diag_path, "diagnostic_sha256": admission["diagnostic_sha256"],
        "cache_path": cache, "cache_sha256": expected_cache_sha256,
        "protocol_path": protocol_path, "protocol_sha256": admission["source_protocol_sha256"],
        "old": admission["frozen_component_bindings"],
        "current": admission["current_component_bindings"],
        "comparison": admission["comparison"],
        "policy_sha256": admission["policy_sha256"],
        "contract_sha256": admission["contract_sha256"],
        "repair_plan_sha256": admission["repair_plan_sha256"],
        "reviewed_code_sha256": code_pins,
        "flags": {k: admission[k] for k in FLAGS},
    }


def _production_original_context(base: Any, admitted: dict[str, Any]):
    """Recreate the original D40/F6 context with current binding kept separate."""
    d17_runner = base.d40.source.d17
    frozen, history = d17_runner._validate_protocol_without_raw_scan(base.ROOT)
    _require(frozen["component_bindings"] == admitted["old"]
             and _file_hash(Path(d17_runner.PROTOCOL_PATH)) == admitted["protocol_sha256"])
    ids, outer, memberships = d17_runner._context(base.ROOT, history["upstream"])
    paths, current = d17_runner.d17._component_snapshot(history["upstream"], ids)
    _require(len(paths) == len(ids) and current == admitted["current"])
    clinical = base.d40.old._clinical_hashes(history["upstream"])
    original = ((frozen, history, ids, outer, memberships, paths, current), clinical)

    raw, raw_outer, raw_ids, _old_members = (
        base.d13_source.raw.prior.prior._context(base.ROOT, history["upstream"]))
    _require(raw_ids == ids and np.array_equal(raw_outer, outer))
    # Preserve the exact F6 source membership mapping. D17 history membership
    # has its own names and is not required to equal the F6 cohort key set.
    groups = {}
    for name, code in (("obesity", "mhoccur_obs"), ("t2d", "mhterm_dm2")):
        observed = np.asarray(raw["observed_by_source"][code])
        labels = np.asarray(raw["labels_by_source"][code])
        _require(observed.shape == labels.shape == outer.shape
                 and observed.dtype == np.dtype(bool)
                 and labels.dtype.kind in "biuf"
                 and np.all(np.isfinite(labels[observed]))
                 and np.all((labels[observed] == 0) | (labels[observed] == 1)))
        groups[name] = observed & (labels == 1)
    _require(np.array_equal(groups["t2d"], memberships["t2d_history"]))
    metadata = base.metadata_hashes(history["upstream"])
    _require(metadata == base.METADATA_SHA256)
    return original, groups, metadata, current


def _migration_provenance(admitted: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": ADMISSION_SCHEMA,
        "status": "metadata_only_migration_applied",
        "admission_receipt_sha256": admitted["receipt_sha256"],
        "diagnostic_sha256": admitted["diagnostic_sha256"],
        "private_snapshot_cache_sha256": admitted["cache_sha256"],
        "policy_sha256": admitted["policy_sha256"],
        "contract_sha256": admitted["contract_sha256"],
        "repair_plan_sha256": admitted["repair_plan_sha256"],
        "original_protocol_sha256": admitted["protocol_sha256"],
        "original_component_bindings": dict(admitted["old"]),
        "current_component_bindings": dict(admitted["current"]),
        "comparison": dict(admitted["comparison"]),
        "flags": dict(admitted["flags"]),
    }


def build_adapter(base_f6_source: Any, admission: Mapping[str, Any] | None,
                  cache_path: str | Path | None, expected_cache_sha256: str | None,
                  *, original_context_builder: Callable[[Any, dict[str, Any]], Any] | None = None,
                  current_snapshot_loader: Callable[[Any], dict[str, Any]] | None = None):
    """Return the local source namespace only after the run record matches exactly.

    Injected context and snapshot builders are reserved for synthetic tests.
    Production callers omit them and use the original D17/D13/D40/F6 paths.
    """
    _require(admission is not None and cache_path is not None
             and expected_cache_sha256 is not None)
    receipt = json.loads(_json_bytes(dict(admission)).decode("utf-8"))
    receipt_digest = _hash_bytes(_json_bytes(receipt))
    admitted = _validate_admission(base_f6_source, receipt, cache_path,
                                   expected_cache_sha256, receipt_digest)
    context_builder = original_context_builder or _production_original_context

    def guard_saved_evidence() -> None:
        _require(_hash_bytes(_json_bytes(receipt)) == admitted["receipt_sha256"]
                 and _file_hash(admitted["diagnostic_path"]) == admitted["diagnostic_sha256"]
                 and _file_hash(admitted["cache_path"]) == admitted["cache_sha256"]
                 and _file_hash(admitted["protocol_path"]) == admitted["protocol_sha256"])
        for name, expected_hash in admitted["reviewed_code_sha256"].items():
            _require(_file_hash(admitted["root"] / name) == expected_hash)

    def _check_current_snapshot(value: Any) -> None:
        _require(_valid_components(value) and value == admitted["current"])

    def source_context():
        guard_saved_evidence()
        result = context_builder(base_f6_source, admitted)
        _require(type(result) in (tuple, list) and len(result) == 4)
        original, groups, metadata, current = result
        _check_current_snapshot(current)
        _require(type(original) in (tuple, list) and len(original) == 2
                 and type(original[0]) in (tuple, list) and len(original[0]) == 7)
        frozen = original[0][0]
        _require(type(frozen) is dict
                 and frozen.get("component_bindings") == admitted["old"]
                 and original[0][6] == admitted["current"])
        if current_snapshot_loader is not None:
            # Test seam only. Production builder already performed one current
            # component snapshot immediately before returning this context.
            _check_current_snapshot(current_snapshot_loader(base_f6_source))
        provenance = _migration_provenance(admitted)
        return (original, groups, metadata, provenance)

    def _base_context(context):
        _require(type(context) in (tuple, list) and len(context) == 4
                 and context[3] == _migration_provenance(admitted))
        original = context[0]
        _require(type(original) in (tuple, list) and len(original) == 2
                 and type(original[0]) in (tuple, list) and len(original[0]) == 7
                 and original[0][0].get("component_bindings") == admitted["old"]
                 and original[0][6] == admitted["current"])
        return tuple(context[:3])

    def project(context, positional: bool):
        guard_saved_evidence()
        return base_f6_source.project(_base_context(context), positional)

    def support(private):
        guard_saved_evidence()
        return base_f6_source.support(private)

    def private_equal(left, right):
        guard_saved_evidence()
        return base_f6_source.private_equal(left, right)

    def context_equal(left, right):
        guard_saved_evidence()
        try:
            return (left[3] == right[3] == _migration_provenance(admitted)
                    and base_f6_source.context_equal(tuple(left[:3]), tuple(right[:3])))
        except (TypeError, ValueError, IndexError, KeyError):
            return False

    def context_binding(context):
        guard_saved_evidence()
        original = _base_context(context)
        base_binding = base_f6_source.context_binding(original)
        _require(type(base_binding) is dict)
        result = dict(base_binding)
        result["migration_metadata"] = _migration_provenance(admitted)
        result["original_d17_component_bindings"] = dict(admitted["old"])
        result["current_d17_component_bindings"] = dict(admitted["current"])
        return result

    namespace = SimpleNamespace(
        source_context=source_context,
        context_binding=context_binding,
        context_equal=context_equal,
        project=project,
        support=support,
        private_equal=private_equal,
        CODE=tuple(sorted(set(getattr(base_f6_source, "CODE", ()))
                          | set(ADAPTER_CODE)
                          | set(admitted["reviewed_code_sha256"]))),
        MIGRATION_SCHEMA=ADMISSION_SCHEMA,
        MIGRATION_STATUS="metadata_only_migration_applied",
    )
    return namespace

