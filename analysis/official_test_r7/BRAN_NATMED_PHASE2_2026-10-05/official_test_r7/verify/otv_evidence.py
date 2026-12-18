"""Evidence collectors for the official-test exclusion verifier.

Each collector returns a JSON-safe dictionary and a list of uncertainties.
An uncertainty is any fact the verifier could not establish. Any uncertainty
makes the overall verdict fail.

Only the optional identity check reads a participant file, and only two
columns of participants.tsv (person_id and recommended_split). It returns
booleans and counts floored to 20. Identifiers never leave the function.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import otv_registry as R
import otv_static as S


def floor20(value) -> int | str:
    value = int(value)
    if value < R.COUNT_FLOOR:
        return "<20" if value > 0 else 0
    return (value // R.COUNT_FLOOR) * R.COUNT_FLOOR


def digest_json(value) -> str:
    """Identical to run_bran_retinal_extraction_v1.digest_json."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read_json(path: Path) -> Any:
    status, data = S.read_source(path)
    if status != "parsed":
        raise R.VerifierContractError(f"json_{status}")
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise R.VerifierContractError("json_unparseable") from None


def failure_label(exc: BaseException) -> str:
    """A fixed code for an exception. Only the verifier's own errors supply their message."""
    if type(exc) is R.VerifierContractError:
        return str(exc)
    return type(exc).__name__


# Predecessor read record

def predecessor_record(config: R.Config) -> tuple[dict, list]:
    uncertain: list = []
    out: dict = {"run_date": "2026-08-26", "role": "predecessor model scored once on the official test"}
    try:
        ot = read_json(config.path(R.OT_RESULT_NAME))
    except Exception as exc:  # noqa: BLE001
        return {"status": "unreadable"}, [f"official_test_result_unreadable:{type(exc).__name__}"]
    missing_blocks = [b for b in R.OT_RESULT_BLOCKS if b not in ot]
    if missing_blocks:
        uncertain.append("official_test_result_blocks_missing")
    out["access_log"] = {
        "booleans": {k: ot.get(k) for k in R.OT_BOOLEAN_KEYS},
        "strings": {k: ot.get(k) for k in R.OT_STRING_KEYS},
        "counts_floor20": {k: floor20(ot[k]) for k in R.OT_COUNT_KEYS if isinstance(ot.get(k), int)},
        "scored_target_names": sorted(ot.get("target_test_counts", {}).keys()),
        "arm_names": sorted(ot.get("arm_results", {}).keys()),
        "acceptance": ot.get("acceptance"),
    }
    per_target = set()
    for arm in ot.get("arm_results", {}).values():
        per_target |= set(arm.get("per_target_normalized_loss", {}).keys())
    out["access_log"]["per_target_result_names"] = sorted(per_target)
    if ot.get("readout_selection_used_test") is not False or ot.get("representation_refit_for_test") is not False:
        uncertain.append("official_test_result_reports_test_use_in_selection_or_refit")
    for key in ("patient_rows_emitted", "patient_identifiers_emitted", "patient_vectors_emitted",
                "per_patient_predictions_emitted"):
        if ot.get(key) is not False:
            uncertain.append(f"official_test_result_{key}_not_false")

    # Code identity. The analyzed code must be the code that ran.
    recorded = ot.get("code_sha256", {})
    identity = {}
    for name in R.PREDECESSOR_CODE:
        path = config.path(name)
        status, data = S.read_source(path)
        identity[name] = {"recorded": recorded.get(name), "current": S.sha256_bytes(data) if data else None,
                          "status": status}
        identity[name]["equal"] = bool(data) and identity[name]["recorded"] == identity[name]["current"]
    out["code_identity"] = identity
    if not all(row["equal"] for row in identity.values()) or set(recorded) != set(R.PREDECESSOR_CODE):
        uncertain.append("predecessor_code_differs_from_scored_run")

    # What the loader read for every split, including the official test.
    try:
        loader = S.function_source_facts(config.path(R.PREDECESSOR_LOADER_MODULE), R.PREDECESSOR_LOADER_FUNCTION)
        splits = S.literal_assignment(config.path(R.PREDECESSOR_LOADER_MODULE), "CONFIRMATORY_SPLITS")
        participants_reads = [r for r in loader["read_csv"] if any("participants" in p for p in r["path_parts"])]
        out["loader"] = {
            "function": f"{R.PREDECESSOR_LOADER_MODULE}::{R.PREDECESSOR_LOADER_FUNCTION}",
            "splits_loaded": list(splits),
            "participants_columns": participants_reads[0]["usecols"] if participants_reads else None,
            "assembly_calls": [c for c in R.ASSEMBLY_CALLS if c in loader["calls"]],
            "eye_embedding_file": "aireadi_emb_ours.npy" if "aireadi_emb_ours.npy" in loader["strings"] else None,
        }
        if "test" not in splits or not participants_reads or out["loader"]["participants_columns"] is None:
            uncertain.append("predecessor_loader_facts_incomplete")
    except Exception as exc:  # noqa: BLE001
        uncertain.append(f"predecessor_loader_unparsed:{type(exc).__name__}")
    try:
        runner = S.function_source_facts(config.path("run_patient_atlas_confirmatory.py"), R.PREDECESSOR_RUNNER_FUNCTION)
        out["runner"] = {
            "calls_loader": R.PREDECESSOR_LOADER_FUNCTION in runner["calls"],
            "calls_train_validation_targets": "load_index_visit_functional_targets" in runner["calls"],
            "calls_test_functional_targets": "load_confirmatory_index_visit_functional_targets" in runner["calls"],
            "split_selections": runner["indices_for_split"],
            "aggregate_only_payload_check": "assert_aggregate_only_payload" in runner["calls"],
        }
    except Exception as exc:  # noqa: BLE001
        uncertain.append(f"predecessor_runner_unparsed:{type(exc).__name__}")

    # Field definitions.
    try:
        registry = read_json(config.path(R.FEATURE_REGISTRY))
        features = registry["features"]
        names = [f["name"] for f in features]
        types = [f["type"] for f in features]
        continuous = [n for n, t in zip(names, types) if t == "continuous"]
        binary = [n for n, t in zip(names, types) if t == "binary"]
        cbc = list(S.literal_assignment(config.path(R.CBC_MODULE), R.CBC_SYMBOL))
        condition_sources = dict(S.literal_assignment(config.path(R.RAW_AUDIT_MODULE), "CONDITION_SOURCES"))
        policy = read_json(config.path(R.CONTINUOUS_VALIDITY_POLICY))
        mask = list(policy.get("policy_eligible_mask", []))
        eligible_binary = [n for n, m, t in zip(names, mask, types) if t == "binary" and m] if len(mask) == 59 else None
        real_data = S.function_source_facts(config.path(R.REAL_DATA_MODULE), "_assemble_conditions")
        study_group_to_diabetes = "study_group" in real_data["strings"] and "diabetes" in real_data["strings"]
        r7_names = dict(S.literal_assignment(config.path(R.R7_ENDPOINT_MODULE), R.R7_ENDPOINT_SYMBOL))
        decoded_sources = sorted(set(condition_sources.values()) & set(r7_names))
        out["fields"] = {
            "continuous_fields_read_for_every_split": len(continuous),
            "blood_count_fields_read_as_inputs": [f for f in cbc if f in continuous],
            "condition_fields_read_as_inputs": sorted(condition_sources),
            "condition_source_codes_read": sorted(condition_sources.values()),
            "study_group_mapped_to_diabetes_input": study_group_to_diabetes,
            "binary_fields_eligible_as_predecessor_inputs": eligible_binary,
            "r7_endpoint_count": len(r7_names),
            "r7_endpoints_whose_source_field_was_decoded_as_input": decoded_sources,
            "r7_endpoints_not_decoded": sorted(set(r7_names) - set(decoded_sources)),
        }
        if len(cbc) != 9 or not set(cbc) <= set(continuous) or len(r7_names) != 26:
            uncertain.append("field_definitions_inconsistent")
    except Exception as exc:  # noqa: BLE001
        uncertain.append(f"field_definitions_unreadable:{type(exc).__name__}")
    try:
        manifest = read_json(config.path(R.TARGET_MANIFEST))
        targets = [{"id": t.get("id"), "columns": t.get("columns")} for t in manifest.get("targets", [])]
        authorization = read_json(config.path(R.CONFIRMATORY_FUNCTIONAL_POLICY))
        out["scored_targets"] = {
            "manifest_targets": targets,
            "authorized_split": authorization.get("authorized_split"),
            "authorization_status": authorization.get("status"),
            "scored_targets_are_the_manifest_functional_targets":
                sorted(t["id"] for t in targets) == out["access_log"]["scored_target_names"]
                == out["access_log"]["per_target_result_names"],
        }
        if not out["scored_targets"]["scored_targets_are_the_manifest_functional_targets"]:
            uncertain.append("scored_targets_not_identical_to_functional_manifest")
        if any(not str(c).startswith("fun_") for t in targets for c in (t["columns"] or [])):
            uncertain.append("target_manifest_contains_non_functional_columns")
    except Exception as exc:  # noqa: BLE001
        uncertain.append(f"target_manifest_unreadable:{type(exc).__name__}")
    try:
        freeze = read_json(config.path(R.CONFIRMATORY_FREEZE))
        out["freeze"] = {"status": freeze.get("status"),
                         "official_test_accessed_at_freeze": freeze.get("freeze_state", {}).get("official_test_accessed"),
                         "new_readout_selection_during_test_run":
                             freeze.get("readouts", {}).get("new_readout_selection_during_test_run")}
    except Exception as exc:  # noqa: BLE001
        uncertain.append(f"confirmatory_freeze_unreadable:{type(exc).__name__}")
    out["status"] = "documented_from_identical_code" if not uncertain else "uncertain"
    return out, uncertain


# Sealed run records (receipts)

def _excluded(path: Path) -> bool:
    lowered = [part.lower() for part in path.parts]
    return any(token in part for part in lowered for token in R.MANIFEST_EXCLUDED_PARTS)


def manifest_files(config: R.Config) -> list:
    """Run records in sealed BRAN run folders, listed to a fixed depth.

    Top-level folders with a BRAN run prefix are opened one level deep.
    Analysis folders are opened at most two levels deep. Nothing is searched
    recursively and nothing under a private folder is read.
    """
    found = set()
    with os.scandir(config.root) as entries:
        for entry in entries:
            name = entry.name
            if not name.startswith(R.MANIFEST_DIR_PREFIXES):
                continue
            if entry.is_file() and name.endswith(".json") and any(t in name.upper() for t in R.MANIFEST_NAME_TOKENS):
                found.add(Path(entry.path))
            elif entry.is_dir():
                with os.scandir(entry.path) as inner:
                    for item in inner:
                        if item.is_file() and item.name in R.MANIFEST_FILE_NAMES:
                            found.add(Path(item.path))
    for lane in config.lane_dirs:
        if not lane.is_dir():
            continue
        stack = [(lane, 0)]
        while stack:
            folder, depth = stack.pop()
            with os.scandir(folder) as entries:
                for entry in entries:
                    if entry.is_file() and entry.name in R.MANIFEST_FILE_NAMES:
                        found.add(Path(entry.path))
                    elif entry.is_dir() and depth < 2 and entry.name not in ("tests", "fixtures", "__pycache__"):
                        stack.append((Path(entry.path), depth + 1))
    return sorted(p for p in found if not _excluded(p.relative_to(config.root)))


def _walk(value, path=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _walk(child, f"{path}.{key}" if path else str(key))
            yield (f"{path}.{key}" if path else str(key)), str(key), child
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, f"{path}[{index}]")


SPECIAL_TEST_KEYS = ("readout_selection_used_test", "representation_refit_for_test")
NOT_THIS_RUN_TOKENS = ("predecessor", "history", "prior", "previous", "historical")


def is_test_key(lowered: str) -> bool:
    if lowered in SPECIAL_TEST_KEYS:
        return True
    if "holdout" in lowered:
        return True
    return "test" in lowered and ("official" in lowered or "split" in lowered)


def access_flags(document) -> tuple[list, list]:
    """Keys that record official-test access, and those set to True.

    A key that names the predecessor or a history is a description of another
    run, not an access by this run, and is recorded without counting as a
    violation.
    """
    records, violations = [], []
    for path, key, value in _walk(document):
        lowered = key.lower()
        if not is_test_key(lowered) or isinstance(value, (dict, list)):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = floor20(value) if "count" in lowered else value
        records.append({"key": path, "value": value})
        if (value is True and any(verb in lowered for verb in R.ACCESS_VERBS)
                and not any(token in path.lower() for token in NOT_THIS_RUN_TOKENS)):
            violations.append(path)
    return records, violations


def _code_maps(value, path=""):
    """Every code_sha256 map in a run record, with its key path."""
    if isinstance(value, dict):
        for key, child in value.items():
            here = f"{path}.{key}" if path else str(key)
            if key == R.RECEIPT_CODE_KEY:
                yield here, child
            else:
                yield from _code_maps(child, here)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _code_maps(child, f"{path}[{index}]")


def _code_entries(mapping):
    """(file name, recorded digest) pairs of a code map, following one nested level."""
    if not isinstance(mapping, dict):
        yield None, mapping
        return
    for name, value in mapping.items():
        if isinstance(value, dict):
            for inner, digest in value.items():
                yield inner, digest
        else:
            yield name, value


def _code_bases(config: R.Config, receipt: str) -> list:
    """The folders a run record's code paths are relative to. Root first, then the analysis folder and its parent."""
    parts = Path(receipt).parts
    bases = [config.root]
    if len(parts) >= 3 and parts[0] in config.lane_parents:
        bases += [config.root / parts[0] / parts[1], config.root / parts[0]]
    return bases


def receipt_code_identity(config: R.Config, receipt: str, document) -> tuple[dict, list]:
    """Compare every recorded code digest of a required run record with the current file.

    A missing file, an evicted file, an unreadable entry or a different
    digest is reported as an uncertainty that names the record and the file.
    """
    bases = _code_bases(config, receipt)
    problems, compared, cache = [], 0, {}
    for key_path, mapping in _code_maps(document):
        for name, digest in _code_entries(mapping):
            if not isinstance(name, str) or not isinstance(digest, str) or len(digest) != 64:
                problems.append({"receipt": receipt, "map": key_path, "file": name if isinstance(name, str) else None,
                                 "reason": "entry_unreadable"})
                continue
            relative = name[len(R.RECEIPT_CODE_ROOT_PREFIX):] if name.startswith(R.RECEIPT_CODE_ROOT_PREFIX) else name
            candidates = [base / relative for base in _code_bases_for(name, bases, config)]
            found = [c for c in candidates if c.is_file()]
            if not found:
                problems.append({"receipt": receipt, "map": key_path, "file": name, "reason": "missing"})
                continue
            digests = []
            for candidate in found:
                if candidate not in cache:
                    status, data = S.read_source(candidate)
                    cache[candidate] = S.sha256_bytes(data) if status == "parsed" else status
                digests.append(cache[candidate])
            compared += 1
            if digest in digests:
                continue
            reason = "evicted_or_unreadable" if all(d in ("dataless", "unreadable") for d in digests) else "differs"
            problems.append({"receipt": receipt, "map": key_path, "file": name, "reason": reason})
    return {"entries_compared": compared, "problems": problems[:40], "problem_count": len(problems)}, \
        [f"receipt_code_{p['reason']}:{p['receipt']}:{p['file']}" for p in problems]


def _code_bases_for(name: str, bases: list, config: R.Config) -> list:
    return [config.root] if name.startswith(R.RECEIPT_CODE_ROOT_PREFIX) else bases


def manifest_evidence(config: R.Config) -> tuple[dict, list]:
    uncertain: list = []
    files = manifest_files(config)
    scanned, violations, unverifiable, flags = 0, [], [], {}
    for path in files:
        label = path.relative_to(config.root).as_posix()
        try:
            if path.stat().st_size > R.MANIFEST_MAX_BYTES:
                unverifiable.append({"file": label, "reason": "too_large"})
                continue
            document = read_json(path)
        except Exception as exc:  # noqa: BLE001
            unverifiable.append({"file": label, "reason": failure_label(exc)})
            continue
        scanned += 1
        records, bad = access_flags(document)
        if records:
            flags[label] = records[:40]
        for key in bad:
            violations.append({"file": label, "key": key})
    required, code_identity = {}, {}
    for name in R.REQUIRED_MANIFESTS:
        path = config.path(name)
        document = None
        ok = path.is_file() and not S.is_dataless(path)
        if ok:
            try:
                document = read_json(path)
            except Exception:  # noqa: BLE001
                ok = False
        required[name] = ok
        if not ok:
            uncertain.append(f"required_receipt_unavailable:{name}")
            continue
        # The analyzed code must be the code that ran. Every recorded digest is compared.
        code_identity[name], problems = receipt_code_identity(config, name, document)
        uncertain.extend(problems)
    if violations:
        uncertain.append("bran_receipt_records_official_test_access")
    # Any run record that cannot be read, required or not, fails the verdict.
    for item in unverifiable:
        uncertain.append(f"receipt_unverifiable:{item['file']}:{item['reason']}")
    return {"files_considered": len(files), "files_scanned": scanned, "violations": violations,
            "unverifiable": unverifiable, "required": required, "required_code_identity": code_identity,
            "official_or_test_keys": flags}, uncertain


# Identity check

def dataset_root(config: R.Config) -> Path | None:
    if config.dataset_root_override is not None:
        return Path(config.dataset_root_override)
    try:
        value = S.literal_assignment(config.path(R.DATASET_MODULE), R.DATASET_SYMBOL)
        return Path(value)
    except Exception:  # noqa: BLE001
        return None


def identity_check(config: R.Config) -> tuple[dict, list]:
    """Check that the R7 development identities are exactly the train and val rows.

    Reads person_id and recommended_split from participants.tsv only. Returns
    booleans and floored counts. No identifier is returned or written.
    """
    uncertain: list = []
    out: dict = {"performed": False}
    if not config.identity_check:
        out["status"] = "skipped_by_flag"
        return out, ["identity_check_skipped"]
    root = dataset_root(config)
    try:
        named = read_json(config.path(R.NAMED_FM_PROTOCOL)).get("data_roots", {})
        out["dataset_root_matches_named_fm_protocol"] = str(root) == named.get("dataset_root")
    except Exception:  # noqa: BLE001
        out["dataset_root_matches_named_fm_protocol"] = None
    if root is None or not (root / "participants.tsv").is_file():
        out["status"] = "dataset_unavailable"
        return out, ["identity_check_dataset_unavailable"]
    try:
        pin = S.literal_assignment(config.path(R.PAIRED_SOURCE_MODULE), R.PAIRED_SOURCE_PIN_SYMBOL)
        selection_path = config.path(R.SELECTION_PROTOCOL)
        selection_sha = S.sha256_file(selection_path)
        selection = read_json(selection_path)["selection"]
        sources = S.literal_assignment(config.path(R.SUPPORT_MATERIALIZER_MODULE), R.SUPPORT_SOURCES_SYMBOL)
        canonical = sources["participants_tsv"]["sha256"]
        policy = read_json(config.path(R.SOURCE_POLICY))["source_hashes"]["participants_tsv"]
    except Exception as exc:  # noqa: BLE001
        out["status"] = "pins_unreadable"
        return out, [f"identity_pins_unreadable:{type(exc).__name__}"]
    participants = root / "participants.tsv"
    actual = S.sha256_file(participants)
    out["participants_bytes_match_canonical_pin"] = actual == canonical
    out["participants_bytes_match_source_policy"] = actual == policy
    out["selection_protocol_matches_paired_source_pin"] = selection_sha == pin
    if not (actual == canonical == policy and selection_sha == pin):
        out["status"] = "pin_mismatch"
        return out, ["identity_pin_mismatch"]
    import pandas as pd
    frame = pd.read_csv(participants, sep="\t", usecols=("person_id", "recommended_split"))
    ids = frame["person_id"].astype(str)
    splits = frame["recommended_split"].astype(str)
    development = splits.isin(("train", "val"))
    official = splits == "test"
    dev_ids = list(ids[development])
    digest = digest_json(dev_ids)
    out.update({
        "performed": True,
        "person_ids_unique": bool(ids.is_unique),
        "development_people_equal_expected": len(dev_ids) == config.expected_development_people == selection.get("people"),
        "development_identity_digest_equals_r7_selection": digest == selection.get("patient_order_sha256"),
        "official_test_people_floor20": floor20(int(official.sum())),
        "rows_outside_train_val_test_floor20": floor20(int((~development & ~official).sum())),
        "official_test_overlaps_development": bool(set(ids[official]) & set(dev_ids)),
    })
    del frame, ids, splits, dev_ids
    ok = (out["person_ids_unique"] and out["development_people_equal_expected"]
          and out["development_identity_digest_equals_r7_selection"] and not out["official_test_overlaps_development"])
    out["status"] = "verified" if ok else "mismatch"
    if not ok:
        uncertain.append("identity_check_mismatch")
    return out, uncertain


# Retinal tower and extraction provenance

def tower_evidence(config: R.Config) -> tuple[dict, list]:
    """Retinal tower record and extraction protocols.

    A missing per-file identity manifest is recorded as a named exception.
    The scoring runner accepts it only with the acknowledgement listed in
    ots_protocol.VERIFIER_EXCEPTIONS. A manifest flag that is absent, or set
    to true while this verifier does not check the manifest, is an
    uncertainty and fails the verdict.
    """
    uncertain: list = []
    out: dict = {"named_exceptions": []}
    try:
        contract = read_json(config.path(R.EYE_TOWER_CONTRACT))
        provenance = contract.get("source_cache_provenance", {})
        policy = contract.get("use_policy", {})
        out["adaptation_sources"] = sorted(provenance.get("source_counts", {}).keys())
        out["ai_readi_source_tag_count"] = provenance.get("ai_readi_source_tag_count")
        out["paired_ai_readi_images_used_for_adaptation"] = policy.get("paired_ai_readi_images_used_for_adaptation")
        out["per_file_overlap_proof_available"] = provenance.get("per_file_identity_manifest_available")
        out["tower_frozen"] = policy.get("frozen")
        if out["ai_readi_source_tag_count"] != 0 or out["paired_ai_readi_images_used_for_adaptation"] != 0:
            uncertain.append("retinal_tower_adaptation_may_include_ai_readi")
        if out["tower_frozen"] is not True:
            uncertain.append("retinal_tower_not_recorded_frozen")
        manifest = out["per_file_overlap_proof_available"]
        if manifest is False:
            out["named_exceptions"].append({"id": R.TOWER_EXCEPTION, "fact": R.NAMED_EXCEPTIONS[R.TOWER_EXCEPTION],
                                            "requires_author_acknowledgement": True})
        elif manifest is True:
            uncertain.append("retinal_tower_per_file_manifest_present_but_not_checked")
        else:
            uncertain.append("retinal_tower_per_file_manifest_status_unknown")
    except Exception as exc:  # noqa: BLE001
        uncertain.append(f"eye_tower_contract_unreadable:{failure_label(exc)}")
    extraction = {}
    for name in R.RETINAL_EXTRACTION_PROTOCOLS:
        try:
            records, violations = access_flags(read_json(config.path(name)))
            extraction[name] = {"official_keys": records[:10], "violations": violations}
            if violations:
                uncertain.append(f"retinal_extraction_records_test_access:{name}")
        except Exception as exc:  # noqa: BLE001
            extraction[name] = {"status": f"unreadable:{failure_label(exc)}"}
            uncertain.append(f"retinal_extraction_protocol_unreadable:{name}")
    out["retinal_extraction_protocols"] = extraction
    return out, uncertain


# Verdict

def verdict(static_hits: dict, predecessor: dict, uncertainty: dict, named_exceptions: list | None = None) -> dict:
    named_exceptions = list(named_exceptions or [])
    bran_reasons = []
    for item in named_exceptions:
        if not isinstance(item, dict) or item.get("id") not in R.NAMED_EXCEPTIONS:
            bran_reasons.append("named_exception_not_registered")
    for key, items in static_hits.items():
        if items:
            bran_reasons.append(f"static:{key}")
    for source in ("manifests", "identity", "tower"):
        bran_reasons.extend(uncertainty.get(source, []))
    predecessor_reasons = list(uncertainty.get("predecessor", []))
    bran_ok = not bran_reasons
    predecessor_ok = not predecessor_reasons and predecessor.get("status") == "documented_from_identical_code"
    decoded = (predecessor.get("fields") or {}).get("r7_endpoints_whose_source_field_was_decoded_as_input") or []
    cbc = (predecessor.get("fields") or {}).get("blood_count_fields_read_as_inputs") or []
    strict = None if not predecessor_ok else not (decoded or cbc)
    overall = ("verified_with_disclosed_predecessor_input_decode" if bran_ok and predecessor_ok
               else "fail_closed")
    return {
        "bran_lineage_never_decoded_or_scored_official_test_labels_or_blood_counts":
            "verified" if bran_ok else "not_verified",
        "official_test_excluded_from_every_bran_fold_fit_and_selection": "verified" if bran_ok else "not_verified",
        "predecessor_read_record": "documented_from_identical_code" if predecessor_ok else "uncertain",
        "strict_never_decoded_by_any_run": strict,
        "condition_labels_or_blood_counts_scored_as_targets_by_any_run":
            False if (bran_ok and predecessor_ok) else "uncertain",
        "overall": overall,
        "scoring_eligibility": ("previously_accessed_paired_check_after_author_acknowledgement"
                                if overall != "fail_closed" else "not_eligible"),
        "named_exceptions": named_exceptions,
        "fail_closed_reasons": sorted(set(bran_reasons + predecessor_reasons)),
    }
