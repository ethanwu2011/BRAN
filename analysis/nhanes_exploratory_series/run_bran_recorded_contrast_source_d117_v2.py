"""Corrected two-pass source check for D117.

This version differs from the first only in how target labels are collected for
the audit. The original endpoint parsers still decide field eligibility.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
from types import FunctionType

import numpy as np

import run_bran_recorded_contrast_source_d117 as _base
import run_bran_recorded_contrast_source_d117_diagnostic as _diagnostic
import bran_recorded_contrast_source_d117_v2 as _parser


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_RECORDED_CONTRAST_SOURCE_D117_ATTEMPT2"
AUDIT = ROOT / "BRAN_RECORDED_CONTRAST_SOURCE_D117_ATTEMPT2_AUDIT"
PRIVATE_DIR = ROOT / "private_artifacts" / "bran_recorded_contrast_source_d117_attempt2"
CACHE = PRIVATE_DIR / "source_cache.npz"
CONTRACT = _base.CONTRACT
CONTRACT_SHA256 = _base.CONTRACT_SHA256
SOURCE_POLICY_SHA256 = _base.SOURCE_POLICY_SHA256
ATTEMPT1_PROTOCOL_SHA256 = "033a5044384a968c39c217270370a6753083a4b364591cc372062e98b17dc12c"
ATTEMPT1_FAILURE_SHA256 = "b30ab57b3e11424eb406408910691a2109d136b074d447f22d02539efff9feda"
DIAGNOSTIC_PROTOCOL_SHA256 = "44dfee8607502fbeef457a3c25b44e06d57c11017613836f3bdae8af74b878e5"
DIAGNOSTIC_RESULT_SHA256 = "e077573c913c789a58858caef3c23fd15b1b8c9d20b6c427d0d18befe4c858ca"
DIAGNOSTIC_COMPLETED_SHA256 = "f9b5b17f2bfdb838ecd87c026e4031813576456f548ec27f5d05f867cad7f445"
SOURCE_EXECUTION_ADMITTED = True
SCHEMA = "bran-recorded-contrast-source-d117-v2"
ERROR = "recorded_contrast_source_d117_failed"
FLAGS = dict(_base.FLAGS)
PHASES = _base.PHASES
CACHE_KEYS = _base.CACHE_KEYS
DIAGNOSTIC_OUT = _diagnostic.OUT

CODE = tuple(dict.fromkeys((
    *_base.CODE,
    "run_bran_recorded_contrast_source_d117_diagnostic.py",
    "test_run_bran_recorded_contrast_source_d117_diagnostic.py",
    "bran_recorded_contrast_source_d117_v2.py",
    "tests/test_bran_recorded_contrast_source_d117_v2.py",
    "run_bran_recorded_contrast_source_d117_v2.py",
    "test_run_bran_recorded_contrast_source_d117_v2.py",
)))


def require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_hash = _sha


def _regular(path: Path, *, mode: int | None = None) -> os.stat_result:
    info = os.lstat(path)
    require(stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode) and info.st_nlink == 1)
    if mode is not None:
        require(stat.S_IMODE(info.st_mode) == mode)
    return info


def _read(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 5_000_000)

    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result)
            result[key] = value
        return result

    value = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique,
                       parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path: Path, value: dict, *, mode: int = 0o600) -> None:
    require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def code_hashes() -> dict[str, str]:
    result = {}
    for name in CODE:
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts)
        path = ROOT / relative
        require(path.resolve().is_relative_to(ROOT.resolve()))
        _regular(path)
        result[name] = _sha(path)
    return result


def _attempt_metadata() -> dict:
    protocol, attempt_binding, attempt_code = _diagnostic._attempt_metadata()
    require(_sha(_diagnostic.ATTEMPT_PROTOCOL) == ATTEMPT1_PROTOCOL_SHA256
            and _sha(_diagnostic.ATTEMPT_FAILURE) == ATTEMPT1_FAILURE_SHA256
            and _sha(CONTRACT) == CONTRACT_SHA256)
    require(_diagnostic._canonical_sha(attempt_binding)
            == "58b5dd42f069e9bf773e3115fa1c1f468b8ac78ee150ad7dd2e0b53cefd7fd8f")
    require(DIAGNOSTIC_OUT.is_dir() and not DIAGNOSTIC_OUT.is_symlink()
            and {item.name for item in DIAGNOSTIC_OUT.iterdir()}
            == {"protocol.json", "diagnostic.json", "completed.json"})
    for path, pin in (
        (DIAGNOSTIC_OUT / "protocol.json", DIAGNOSTIC_PROTOCOL_SHA256),
        (DIAGNOSTIC_OUT / "diagnostic.json", DIAGNOSTIC_RESULT_SHA256),
        (DIAGNOSTIC_OUT / "completed.json", DIAGNOSTIC_COMPLETED_SHA256),
    ):
        _regular(path)
        require(_sha(path) == pin)
    diagnostic_protocol = _read(DIAGNOSTIC_OUT / "protocol.json")
    diagnostic_result = _read(DIAGNOSTIC_OUT / "diagnostic.json")
    diagnostic_completed = _read(DIAGNOSTIC_OUT / "completed.json")
    require(diagnostic_protocol.get("schema") == _diagnostic.SCHEMA + "-protocol"
            and diagnostic_protocol.get("status") == "frozen_before_diagnostic_projection"
            and diagnostic_protocol.get("attempt_binding_sha256") == _diagnostic._canonical_sha(attempt_binding)
            and diagnostic_protocol.get("attempt_protocol_sha256") == ATTEMPT1_PROTOCOL_SHA256
            and diagnostic_protocol.get("attempt_failure_sha256") == ATTEMPT1_FAILURE_SHA256
            and diagnostic_protocol.get("contract_sha256") == CONTRACT_SHA256
            and diagnostic_protocol.get("one_original_projection_call") is True
            and diagnostic_protocol.get("exception_content_released") is False)
    expected_binding_sha = _diagnostic._canonical_sha(attempt_binding)
    require(diagnostic_result.get("schema") == _diagnostic.SCHEMA + "-result"
            and diagnostic_result.get("status") == "diagnostic_projection_exception_captured"
            and diagnostic_result.get("attempt_binding_sha256") == expected_binding_sha
            and diagnostic_result.get("before_binding_sha256") == expected_binding_sha
            and diagnostic_result.get("after_binding_sha256") == expected_binding_sha
            and diagnostic_result.get("source_binding_reauthenticated_after") is True
            and diagnostic_result.get("exception_chain") == [
                {"exception_class": "ValueError", "code_sites": [
                    {"module": "run_bran_recorded_contrast_source_d117_diagnostic.py", "line": 227},
                    {"module": "run_bran_recorded_contrast_source_d117.py", "line": 428},
                    {"module": "bran_recorded_contrast_source_d117.py", "line": 499},
                ]},
                {"exception_class": "ValueError", "code_sites": [
                    {"module": "bran_recorded_contrast_source_d117.py", "line": 448},
                    {"module": "bran_recorded_contrast_source_d117.py", "line": 219},
                ]},
                {"exception_class": "ValueError", "code_sites": [
                    {"module": "bran_recorded_contrast_source_d117.py", "line": 183},
                    {"module": "bran_recorded_contrast_source_d117.py", "line": 164},
                    {"module": "bran_recorded_contrast_source_d117.py", "line": 49},
                ]},
            ]
            and diagnostic_completed.get("schema") == _diagnostic.SCHEMA + "-completed"
            and diagnostic_completed.get("status") == "diagnostic_projection_exception_captured"
            and diagnostic_completed.get("protocol_sha256") == DIAGNOSTIC_PROTOCOL_SHA256
            and diagnostic_completed.get("diagnostic_sha256") == DIAGNOSTIC_RESULT_SHA256)
    diag_code = diagnostic_protocol.get("diagnostic_code_sha256")
    require(type(diag_code) is dict and diag_code == _diagnostic._diagnostic_code_hashes())
    return {
        "attempt_protocol_sha256": ATTEMPT1_PROTOCOL_SHA256,
        "attempt_failure_sha256": ATTEMPT1_FAILURE_SHA256,
        "attempt_binding_sha256": expected_binding_sha,
        "attempt_code_sha256": attempt_code,
        "attempt_code_map_sha256": _diagnostic._canonical_sha(attempt_code),
        "diagnostic_protocol_sha256": DIAGNOSTIC_PROTOCOL_SHA256,
        "diagnostic_result_sha256": DIAGNOSTIC_RESULT_SHA256,
        "diagnostic_completed_sha256": DIAGNOSTIC_COMPLETED_SHA256,
        "diagnostic_binding_sha256": expected_binding_sha,
        "diagnostic_code_sha256": diag_code,
    }


def _source_authentication(dataset_root: Path, clinical_project_root: Path) -> dict:
    """Reuse the unchanged source checks of the first run and add the new hashes."""
    snapshot = _base._source_authentication(dataset_root, clinical_project_root)
    metadata = _attempt_metadata()
    snapshot = dict(snapshot)
    snapshot["code_sha256"] = code_hashes()
    snapshot["attempt_metadata"] = metadata
    return snapshot


def _binding(snapshot: dict) -> dict:
    metadata = snapshot["attempt_metadata"]
    return {
        "schema": SCHEMA + "-binding",
        "contract_sha256": snapshot["contract_sha256"],
        "source_policy_sha256": snapshot["source_policy_sha256"],
        "source_hashes": dict(snapshot["source_hashes"]),
        "support_source_pins": dict(snapshot["support_source_pins"]),
        "support_protocol_sha256": snapshot["support_protocol_sha256"],
        "source_support_receipt_sha256": snapshot.get("source_support_receipt_sha256"),
        "outer_fold_sha256": snapshot["outer_fold_sha256"],
        "inner_fold_sha256": list(snapshot["inner_fold_sha256"]),
        "r7_source_binding": snapshot["r7_source_binding"],
        "r7_fold4": snapshot["r7_fold4"],
        "lineage_sha256": snapshot["lineage_sha256"],
        "parent_receipts": dict(snapshot["parent_receipts"]),
        "parent_code_sha256": dict(snapshot["parent_code_sha256"]),
        "attempt1": {key: metadata[key] for key in (
            "attempt_protocol_sha256", "attempt_failure_sha256", "attempt_binding_sha256",
            "attempt_code_map_sha256")},
        "diagnostic": {key: metadata[key] for key in (
            "diagnostic_protocol_sha256", "diagnostic_result_sha256",
            "diagnostic_completed_sha256", "diagnostic_binding_sha256")},
        "code_sha256": dict(snapshot["code_sha256"]),
    }


def _make_projection(dataset_root: Path, clinical_project_root: Path, snapshot: dict):
    """Load one canonical frame and project fresh handles once with v2 parser."""
    import run_bran_community_function_support_v2 as prior_support
    from bran_independent_coverage_experiment_v1 import _local_canonical_ids
    from patient_atlas_v6_2_expanded_endpoint_evaluation import (
        EXACT_INNER_FOLD_ASSIGNMENT_SHA256, EXACT_OUTER_FOLD_HASH,
        FROZEN_SUPPORT_RECEIPT_NAME, FROZEN_SUPPORT_RECEIPT_SHA256,
        load_eligible_support_receipt, validate_support_against_observed,
    )
    from run_patient_atlas_v6_2_expanded_endpoint_evaluation import _load_actual_v6_2_context
    import run_bran_anchor_ablation_v2 as anchor
    import run_bran_overnight_diagnostic_v1 as fold_builder
    import patient_atlas_real_data as real_data
    import bran_multisource_protocol_v2 as protocol_helpers

    support = load_eligible_support_receipt(
        ROOT / FROZEN_SUPPORT_RECEIPT_NAME, project_root=ROOT)
    context = _load_actual_v6_2_context(
        root=ROOT, dataset_root=dataset_root,
        clinical_project_root=clinical_project_root, support=support)
    folds = np.asarray(context["outer_assignment"])
    require(folds.dtype.kind in "iu" and folds.shape == (_base.EXPECTED_PARTICIPANT_COUNT,)
            and set(folds.tolist()) == set(range(5))
            and snapshot["outer_fold_sha256"] == EXACT_OUTER_FOLD_HASH
            and support.receipt_sha256 == FROZEN_SUPPORT_RECEIPT_SHA256
            and support.receipt_sha256 == snapshot["source_support_receipt_sha256"])
    validate_support_against_observed(
        support, context["labels_by_source"], context["observed_by_source"], folds)
    require(len(support.eligible_sources) == 26)
    for fold in range(5):
        _, inner_hash = fold_builder._inner_context(context, np.flatnonzero(folds != fold), fold)
        require(inner_hash == EXACT_INNER_FOLD_ASSIGNMENT_SHA256[fold]
                == snapshot["inner_fold_sha256"][fold])

    raw = context["raw_cohort"]
    feature = context["feature_cohort"]
    ids = _local_canonical_ids(raw.patient_ids)
    require(tuple(map(str, feature.patient_ids)) == ids
            and set(str(value).strip().lower() for value in raw.split_labels) <= {"train", "val"})
    c59, cm59, eligible_matrix, retina384, retina_mask, names = anchor._actual_arrays(ROOT, context)
    c59 = np.asarray(c59)
    cm59 = np.asarray(cm59, dtype=bool)
    eligible_matrix = np.asarray(eligible_matrix, dtype=bool)
    names = tuple(names)
    require(c59.shape == cm59.shape == (len(ids), 59)
            and eligible_matrix.shape == (len(ids), 59)
            and names == tuple(real_data._load_registry(ROOT)[0]))
    require(protocol_helpers.digest(list(names))
            == snapshot["r7_fold4"]["binding"]["clinical_field_order_sha256"])
    eligible_indices = tuple(anchor.ELIGIBLE_CONTINUOUS_INDICES)
    require(len(eligible_indices) == 43 and eligible_indices == tuple(
        int(index) for index in np.flatnonzero(eligible_matrix[0, :48])))
    require(np.array_equal(eligible_matrix[:, :48],
                           np.broadcast_to(eligible_matrix[0, :48], eligible_matrix[:, :48].shape)))
    retina_mask = np.asarray(retina_mask, dtype=bool)
    retina384 = np.asarray(retina384)
    require(retina_mask.shape == (len(ids),) and retina384.shape == (len(ids), 384)
            and np.isfinite(retina384[retina_mask]).all())

    ages = np.asarray(raw.ages, dtype=np.float64)
    age_kind = np.where(np.isfinite(ages) & (ages >= 0), 0, 3).astype(np.int64)
    age_value = ages.copy()
    age_value[age_kind == 3] = np.nan
    age_lower = np.full(len(ids), np.nan, dtype=np.float64)
    age_upper = np.full(len(ids), np.nan, dtype=np.float64)
    age_observed = age_kind == 0

    context_names = _parser.CONTEXT_NAMES
    context_indices = tuple(names.index(name) for name in context_names)
    context5 = np.asarray(c59[:, context_indices], dtype=np.float64).copy()
    contextmask = np.asarray(cm59[:, context_indices], dtype=bool).copy()
    history_names = _parser.HISTORY_NAMES
    require(set(context["labels_by_source"]) == set(context["observed_by_source"]))
    history4 = np.column_stack([context["labels_by_source"][name] for name in history_names])
    history_mask4 = np.column_stack([context["observed_by_source"][name] for name in history_names])
    endpoints = tuple(prior_support.EXPECTED_ELIGIBLE_SOURCE_CODES)
    require(len(endpoints) == 26 and len(set(endpoints)) == 26)

    source_paths = snapshot["source_paths"]
    require(set(source_paths) == {"participants", "visits", "measurement"}
            and Path(source_paths["participants"]).is_file()
            and Path(source_paths["visits"]).is_file()
            and Path(source_paths["measurement"]).is_file())
    with Path(source_paths["participants"]).open("r", newline="", encoding="utf-8-sig") as participants, \
            Path(source_paths["visits"]).open("r", newline="", encoding="utf-8-sig") as visits, \
            Path(source_paths["measurement"]).open("r", newline="", encoding="utf-8-sig") as labels, \
            Path(source_paths["measurement"]).open("r", newline="", encoding="utf-8-sig") as mars, \
            Path(source_paths["measurement"]).open("r", newline="", encoding="utf-8-sig") as photopic:
        projection = _parser.project_source(
            participants, visits, labels, mars, photopic, ids,
            c59=c59, cm59=cm59, clinical_names=names,
            eligible_input_indices=eligible_indices, endpoint_names=endpoints,
            retina384=retina384, retina_mask=np.asarray(retina_mask, dtype=bool),
            age_value=age_value, age_lower=age_lower, age_upper=age_upper,
            age_kind=age_kind, age_observed=age_observed, folds=folds,
            context_clinical5=context5, contextmask=contextmask,
            history4=history4, history_mask4=history_mask4,
        )
    require(_parser.validate_projection(projection)
            and projection.names == names
            and projection.eligible_feature_indices == eligible_indices
            and support.receipt_sha256 == snapshot["source_support_receipt_sha256"])
    return projection


def _cache_arrays(projection) -> dict[str, np.ndarray]:
    return _base._cache_arrays(projection)


def _validate_cache_arrays(arrays: dict[str, np.ndarray]) -> bool:
    return _base._validate_cache_arrays(arrays)


def _save_cache(arrays: dict[str, np.ndarray]) -> str:
    _validate_cache_arrays(arrays)
    require(not PRIVATE_DIR.exists() and not PRIVATE_DIR.is_symlink())
    parent = PRIVATE_DIR.parent
    require(parent.is_dir() and not parent.is_symlink())
    PRIVATE_DIR.mkdir(mode=0o700)
    require(stat.S_IMODE(os.lstat(PRIVATE_DIR).st_mode) == 0o700)
    fd = os.open(CACHE, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        os.fchmod(stream.fileno(), 0o600)
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())
    _regular(CACHE, mode=0o600)
    return _sha(CACHE)


def _progress(phase: str) -> None:
    require(phase in PHASES and OUT.is_dir())
    pending = OUT / "progress.next.json"
    _write(pending, {"schema": SCHEMA + "-progress", "phase": phase, **FLAGS})
    os.replace(pending, OUT / "progress.json")


def _failure(phase: str, error: BaseException) -> None:
    if not OUT.is_dir() or (OUT / "completed.json").exists() or (OUT / "failure.json").exists():
        return
    allowed = {(ROOT / name).resolve() for name in CODE}
    chain = _diagnostic._exception_chain(error, allowed)
    _write(OUT / "failure.json", {
        "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
        "phase": phase if phase in PHASES else "authentication",
        "exception_chain": chain, "exception_text_serialized": False, **FLAGS,
    })


def run(dataset_root: str | Path | None = None,
        clinical_project_root: str | Path | None = None) -> dict:
    if SOURCE_EXECUTION_ADMITTED is not True:
        return {"status": "source_execution_disabled", **FLAGS}
    require(dataset_root is not None and clinical_project_root is not None)
    phase = "authentication"
    output_created = False
    try:
        from run_bran_fatigue_grip_source_d79 import _locked_quiet
        with _locked_quiet():
            require(not OUT.exists() and not OUT.is_symlink()
                    and not AUDIT.exists() and not AUDIT.is_symlink()
                    and not PRIVATE_DIR.exists() and not PRIVATE_DIR.is_symlink())
            OUT.mkdir(mode=0o700)
            output_created = True
            snapshot = _source_authentication(Path(dataset_root), Path(clinical_project_root))
            frozen = _binding(snapshot)
            _write(OUT / "protocol.json", {
                "schema": SCHEMA + "-protocol", "status": "frozen_before_source_projection",
                "binding": frozen,
                "correction": "actual target-concept labels reach mapper; endpoint parsers retain eligibility",
                "source_projection": {
                    "pass_count": 2, "combined_support_is_single_boolean": True,
                    "cache_schema": list(CACHE_KEYS), "cache_allow_pickle": False,
                    "cache_mode": "0600", "patient_content_emitted": False,
                },
                "source_bytes_reauthenticated_before_between_after": True,
                **FLAGS,
            })
            protocol_sha = _sha(OUT / "protocol.json")
            phase = "first_source_projection"
            _progress(phase)
            first = _make_projection(Path(dataset_root), Path(clinical_project_root), snapshot)

            phase = "between_pass_authentication"
            _progress(phase)
            middle = _source_authentication(Path(dataset_root), Path(clinical_project_root))
            require(_binding(middle) == frozen and _sha(OUT / "protocol.json") == protocol_sha)

            phase = "second_source_projection"
            _progress(phase)
            second = _make_projection(Path(dataset_root), Path(clinical_project_root), middle)
            phase = "exact_private_replay"
            _progress(phase)
            require(_parser.exact_equal(first, second))

            phase = "final_authentication"
            _progress(phase)
            final = _source_authentication(Path(dataset_root), Path(clinical_project_root))
            require(_binding(final) == frozen and _sha(OUT / "protocol.json") == protocol_sha)
            require(first.combined_support is second.combined_support)
            cache_sha = None
            if first.combined_support:
                cache_sha = _save_cache(_cache_arrays(first))
            status = "supported_source_projection" if first.combined_support else "unsupported_source_support"
            aggregate = {
                "schema": SCHEMA + "-aggregate", "status": status,
                "protocol_sha256": protocol_sha,
                "combined_source_support": first.combined_support,
                "exact_private_replay_equal": True,
                "cache_sha256": cache_sha, "cache_saved": cache_sha is not None,
                "source_bytes_reauthenticated_before_between_after": True,
                **FLAGS,
            }
            _write(OUT / "aggregate.json", aggregate)
            phase = "completed"
            _progress(phase)
            _write(OUT / "completed.json", {
                "schema": SCHEMA + "-completed", "status": status,
                "protocol_sha256": protocol_sha,
                "aggregate_sha256": _sha(OUT / "aggregate.json"),
                "progress_sha256": _sha(OUT / "progress.json"), **FLAGS,
            })
        return {"status": status, "combined_source_support": first.combined_support, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        if (type(error) is ValueError and error.args == ("d79_lock_held",)
                and not OUT.exists() and not OUT.is_symlink()
                and not AUDIT.exists() and not AUDIT.is_symlink()
                and not PRIVATE_DIR.exists() and not PRIVATE_DIR.is_symlink()):
            return {"status": "busy_no_execution", **FLAGS}
        if output_created:
            _failure(phase, error)
        return {"status": "closed_technical_failure", **FLAGS}


def _saved_parents() -> dict:
    return _base._saved_parents()


_validate_saved_base = FunctionType(_base._validate_saved.__code__, globals(),
                                    name="_validate_saved_base")


def _validate_saved(require_audit: bool = True) -> dict:
    receipt = _validate_saved_base(require_audit=require_audit)
    metadata = _attempt_metadata()
    binding = receipt["protocol"].get("binding")
    require(type(binding) is dict
            and binding.get("attempt1") == {key: metadata[key] for key in (
                "attempt_protocol_sha256", "attempt_failure_sha256", "attempt_binding_sha256",
                "attempt_code_map_sha256")}
            and binding.get("diagnostic") == {key: metadata[key] for key in (
                "diagnostic_protocol_sha256", "diagnostic_result_sha256",
                "diagnostic_completed_sha256", "diagnostic_binding_sha256")}
            and binding.get("code_sha256") == code_hashes())
    return receipt


saved_receipt = FunctionType(_base.saved_receipt.__code__, globals(),
                             name="saved_receipt", argdefs=_base.saved_receipt.__defaults__)
authenticate_saved = FunctionType(_base.authenticate_saved.__code__, globals(),
                                  name="authenticate_saved", argdefs=_base.authenticate_saved.__defaults__)
load_private_cache = FunctionType(_base.load_private_cache.__code__, globals(), name="load_private_cache")


def audit_saved() -> dict:
    try:
        from run_bran_fatigue_grip_source_d79 import _locked_quiet
        with _locked_quiet():
            require(not AUDIT.exists() and not AUDIT.is_symlink())
            receipt = saved_receipt(require_audit=False)
            AUDIT.mkdir(mode=0o700)
            _write(AUDIT / "audit.json", {
                "schema": SCHEMA + "-audit", "status": "saved_source_audit_passed",
                "receipt_hashes": receipt["receipt_hashes"],
                "source_bytes_read": False, "cache_decoded": False,
                "model_bytes_loaded": False, **FLAGS,
            })
        return {"status": "saved_source_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        return {"status": "closed_saved_audit_failure", **FLAGS}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--audit-saved", action="store_true")
    parser.add_argument("--dataset-root")
    parser.add_argument("--clinical-project-root")
    args = parser.parse_args(argv)
    result = run(args.dataset_root, args.clinical_project_root) if args.run else audit_saved()
    print(json.dumps({key: value for key, value in result.items()
                      if key in {"status", "combined_source_support", *FLAGS}}, sort_keys=True))
    return 0 if result.get("status") not in {
        "closed_technical_failure", "closed_saved_audit_failure"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
