"""Build version 2 of the eICU observed-CBC cache. No model is fit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

import run_bran_observed_cbc_pool_v1 as old_pool
from bran_cbc_event_adapter_v1 import OnlineCBCPanels
from bran_clinical_dictionary_binding_v1 import _quiet
from bran_clinical_semantics_v1 import CBC_FIELDS
from bran_clinical_source_reader_v1 import iter_projected_csv
from bran_eicu_cbc_adapter_v2 import EICU_CBC_COLUMNS, adapt_eicu_cbc_event_v2


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "BRAN_EICU_CBC_CACHE_PROTOCOL_V2.json"
PUBLIC = ROOT / "BRAN_EICU_CBC_CACHE_V2"
PRIVATE = ROOT / "private_artifacts" / "bran_eicu_cbc_cache_v2"
PRIVATE_CACHE = PRIVATE / "observations.npz"
OLD_PROTOCOL = ROOT / "BRAN_OBSERVED_CBC_POOL_PROTOCOL_V1.json"
OLD_PROTOCOL_SHA256 = "397292c03fa89e496ec3295b19ca9200b6d93e3d80717251d07f0003748880f6"
UNIT_AUDIT_PROTOCOL = ROOT / "BRAN_EICU_UNIT_AUDIT_PROTOCOL_V2.json"
UNIT_AUDIT_PROTOCOL_SHA256 = "b6d2b60fd7140b9415bc824e15c70a9dd211d23ef46e2918b0b811a67165487a"
PERSISTENT_SALT = ROOT / "private_artifacts" / "bran_observed_cbc_pool_v1" / "split_salt.bin"
INPUTS = {
    "eicu_labs": Path("$BRAN_DATA_HOME/eicu-crd-2.0/lab.csv.gz"),
    "eicu_patients": Path("$BRAN_DATA_HOME/eicu-crd-2.0/patient.csv.gz"),
}
MAX_LAB_ROWS = 200_000_000
POLICY = {
    "source": "eicu",
    "fields": "exact nine EICU_CBC_NAMES with labtypeid string 3",
    "system_unit": "original system unit authoritative; V3 exact conversion only",
    "interface_unit": "comparison only; recognized unequal canonical factors reject; never fallback",
    "time_window": "earliest valid positive CBC in [0,1440], then earliest per field in first hour capped at1440; ties conflict-mask",
    "age": "source age labels remain uncertain; retain bounds and kind without exact-age fabrication",
    "care_group": "care-group labels remain uncertain and are not cached",
    "split": "reuse persistent V1 source-local person salt; no episode-random split",
    "counts": "event/snapshot counts floor to multiples of 20; not people unique across sources",
    "training_permitted": False,
    "cbc_admission_established": False,
    "efficacy_claim_permitted": False,
}
CODE_FILES = tuple(dict.fromkeys(old_pool.CODE + (
    "test_bran_observed_cbc_pool_v1.py",
    "bran_eicu_cbc_adapter_v2.py", "test_bran_eicu_cbc_adapter_v2.py",
    "run_bran_eicu_cbc_cache_v2.py", "test_run_bran_eicu_cbc_cache_v2.py",
    "bran_cbc_mcl_units_v3.py", "test_bran_cbc_mcl_units_v3.py",
    "bran_cbc_ucum_aliases_v2.py", "test_bran_cbc_ucum_aliases_v2.py",
    "run_bran_eicu_unit_audit_v2.py",
)))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _exclusive_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")


def _code_hashes() -> dict[str, str]:
    return {name: sha256(ROOT / name) for name in CODE_FILES}


def _old_protocol() -> dict:
    if sha256(OLD_PROTOCOL) != OLD_PROTOCOL_SHA256:
        raise ValueError("prior protocol changed")
    try:
        prior = json.loads(OLD_PROTOCOL.read_text(encoding="utf-8"))
    except Exception:
        raise ValueError("prior protocol is malformed") from None
    if prior.get("schema_version") != "bran-observed-cbc-pool-protocol-v1" or not isinstance(prior.get("code_sha256"), dict):
        raise ValueError("prior protocol is malformed")
    for name in old_pool.CODE:
        if prior["code_sha256"].get(name) != sha256(ROOT / name):
            raise ValueError("prior protocol is malformed")
    return prior


def _old_source_bindings() -> dict:
    prior = _old_protocol()
    try:
        files = prior["source_files"]
        result = {key: files[key] for key in INPUTS}
    except Exception:
        raise ValueError("prior protocol is malformed") from None
    for key, path in INPUTS.items():
        entry = result.get(key)
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"} or entry["path"] != str(path) or not _valid_sha(entry["sha256"]):
            raise ValueError("prior protocol is malformed")
    return result


def _salt() -> bytes:
    try:
        value = PERSISTENT_SALT.read_bytes()
    except Exception:
        raise ValueError("persistent split salt is unavailable") from None
    if len(value) != 32:
        raise ValueError("persistent split salt is invalid")
    return value


def _new_protocol(source_files: dict, salt_hash: str) -> dict:
    return {
        "schema": "bran-eicu-cbc-cache-protocol-v2",
        "policy": POLICY,
        "prior_pool_protocol_sha256": OLD_PROTOCOL_SHA256,
        "unit_audit_protocol_sha256": UNIT_AUDIT_PROTOCOL_SHA256,
        "source_files": source_files,
        "split_salt_sha256": salt_hash,
        "code_sha256": _code_hashes(),
    }


def prepare() -> dict:
    """Build the V2 cache protocol record. Laboratory rows are not read."""
    with _quiet():
        sources = _old_source_bindings()
        salt_hash = hashlib.sha256(_salt()).hexdigest()
    return _new_protocol(sources, salt_hash)


def validate_protocol(protocol: object) -> None:
    expected = {
        "schema", "policy", "prior_pool_protocol_sha256", "unit_audit_protocol_sha256",
        "source_files", "split_salt_sha256", "code_sha256",
    }
    if not isinstance(protocol, dict) or set(protocol) != expected:
        raise ValueError("eICU V2 protocol is malformed")
    if (
        protocol["schema"] != "bran-eicu-cbc-cache-protocol-v2"
        or protocol["policy"] != POLICY
        or protocol["prior_pool_protocol_sha256"] != OLD_PROTOCOL_SHA256
        or sha256(OLD_PROTOCOL) != OLD_PROTOCOL_SHA256
        or protocol["unit_audit_protocol_sha256"] != UNIT_AUDIT_PROTOCOL_SHA256
        or sha256(UNIT_AUDIT_PROTOCOL) != UNIT_AUDIT_PROTOCOL_SHA256
        or protocol["source_files"] != _old_source_bindings()
        or not _valid_sha(protocol["split_salt_sha256"])
        or protocol["code_sha256"] != _code_hashes()
    ):
        raise ValueError("eICU V2 protocol is malformed")


def eicu_records_v2():
    """Yield PoolRecord objects after source-person linkage and V3 conversion."""
    links, _admissions, ages = old_pool.metadata("eicu")
    panels = OnlineCBCPanels("eicu")
    for row in iter_projected_csv(INPUTS["eicu_labs"], EICU_CBC_COLUMNS, max_rows=MAX_LAB_ROWS):
        event = adapt_eicu_cbc_event_v2(row, links)
        if event is not None:
            panels.add(event)
    for episode, person, snapshot in panels.iterate_snapshots():
        if int(snapshot.observed.sum()) >= 2:
            age = ages.get(episode)
            if age is None:
                raise ValueError("linked episode is missing age metadata")
            yield old_pool.PoolRecord(person, snapshot.values, snapshot.observed, age)


def _summary_from_arrays(arrays: dict) -> dict:
    observed = arrays["observed"]
    group = arrays["person_group"]
    split = arrays["split"]
    adult = arrays["adult_qualified"]
    return {
        "snapshots": old_pool.coarse_count(len(observed)),
        "source_local_people": old_pool.coarse_count(int(group.max()) + 1 if len(group) else 0),
        "adult_qualified_snapshots": old_pool.coarse_count(int(adult.sum())),
        "field_observed_snapshots": {field: old_pool.coarse_count(int(observed[:, index].sum())) for index, field in enumerate(CBC_FIELDS)},
        "split_snapshots": {name: old_pool.coarse_count(int((split == code).sum())) for name, code in {"train": 0, "validation": 1, "test": 2}.items()},
    }


def audit_private_arrays(arrays: dict, summary: dict) -> None:
    """Check the saved cache arrays without returning rows or values."""
    required = {"values", "observed", "provenance", "age_triplet", "age_kind", "adult_qualified", "person_group", "split", "person_weight"}
    if not isinstance(arrays, dict) or set(arrays) != required:
        raise ValueError("private eICU V2 cache is malformed")
    values, observed, provenance = arrays["values"], arrays["observed"], arrays["provenance"]
    age_triplet, age_kind, adult = arrays["age_triplet"], arrays["age_kind"], arrays["adult_qualified"]
    groups, splits, weights = arrays["person_group"], arrays["split"], arrays["person_weight"]
    if (
        not all(isinstance(array, np.ndarray) for array in (values, observed, provenance, age_triplet, age_kind, adult, groups, splits, weights))
        or values.ndim != 2 or values.shape[0] == 0 or values.shape[1:] != (9,)
        or observed.shape != values.shape or provenance.shape != values.shape
        or values.dtype.kind != "f" or observed.dtype != np.dtype(bool) or provenance.dtype.kind not in "iu"
        or np.any(provenance != observed.astype(provenance.dtype))
        or np.any(observed & (~np.isfinite(values) | (values <= 0)))
        or np.any(~observed & ~np.isnan(values)) or np.any(observed.sum(axis=1) < 2)
    ):
        raise ValueError("private eICU V2 cache is malformed")
    count = values.shape[0]
    if (
        age_triplet.shape != (count, 3) or age_kind.shape != (count,) or adult.shape != (count,)
        or groups.shape != (count,) or splits.shape != (count,) or weights.shape != (count,)
        or age_triplet.dtype.kind != "f" or weights.dtype.kind != "f" or age_kind.dtype.kind not in "iu"
        or groups.dtype.kind not in "iu" or splits.dtype.kind not in "iu" or adult.dtype != np.dtype(bool)
        or np.any(groups < 0) or np.any(splits < 0) or not np.all(np.isfinite(weights)) or np.any(weights <= 0) or np.any(splits > 2)
        or np.any(age_kind < 0) or np.any(age_kind >= len(old_pool.AGE_KINDS))
    ):
        raise ValueError("private eICU V2 cache is malformed")
    unique_groups, first, frequency = np.unique(groups, return_index=True, return_counts=True)
    if not np.array_equal(unique_groups, np.arange(len(unique_groups), dtype=groups.dtype)):
        raise ValueError("private eICU V2 cache is malformed")
    if not np.array_equal(splits, splits[first][groups]) or not np.array_equal(weights, 1.0 / frequency[groups]):
        raise ValueError("private eICU V2 cache is malformed")
    expected_adult = np.isfinite(age_triplet[:, 1]) & (age_triplet[:, 1] >= 18.0) & (age_kind != old_pool.AGE_KINDS.index("source_age_unresolved"))
    if not np.array_equal(adult, expected_adult) or _summary_from_arrays(arrays) != summary:
        raise ValueError("private eICU V2 cache is malformed")


def _aggregate(summary: dict, cache_hash: str) -> dict:
    base = old_pool.safe_payload("eicu", summary, cache_hash)
    return {
        "schema": "bran-eicu-cbc-cache-aggregate-v2",
        "status": "eicu_v2_cache_materialized",
        "base_pool_aggregate": base,
        "age_labels_uncertain": True,
        "care_group_labels_uncertain": True,
        "assay_equivalence_provisional": True,
        "training_ready": False,
        "cbc_admission_established": False,
        "efficacy_claim_made": False,
    }


def validate_aggregate(result: object) -> None:
    expected = {
        "schema", "status", "base_pool_aggregate", "age_labels_uncertain", "care_group_labels_uncertain",
        "assay_equivalence_provisional", "training_ready", "cbc_admission_established", "efficacy_claim_made",
    }
    if (
        not isinstance(result, dict) or set(result) != expected
        or result["schema"] != "bran-eicu-cbc-cache-aggregate-v2"
        or result["status"] != "eicu_v2_cache_materialized"
        or result["age_labels_uncertain"] is not True or result["care_group_labels_uncertain"] is not True
        or result["assay_equivalence_provisional"] is not True
        or any(result[key] is not False for key in ("training_ready", "cbc_admission_established", "efficacy_claim_made"))
    ):
        raise ValueError("eICU V2 aggregate is malformed")
    try:
        old_pool.validate_aggregate(result["base_pool_aggregate"])
    except ValueError:
        raise ValueError("eICU V2 aggregate is malformed") from None
    if result["base_pool_aggregate"].get("source") != "eicu":
        raise ValueError("eICU V2 aggregate is malformed")


def _manifest(protocol: dict, aggregate_hash: str, cache_hash: str) -> dict:
    return {
        "schema": "bran-eicu-cbc-cache-manifest-v2",
        "protocol_sha256": sha256(PROTOCOL), "aggregate_sha256": aggregate_hash,
        "private_cache_sha256": cache_hash, "split_salt_sha256": protocol["split_salt_sha256"],
        "code_sha256": protocol["code_sha256"], "patient_level_output_emitted": False,
        "training_started": False,
    }


def validate_manifest(manifest: object) -> None:
    expected = {
        "schema", "protocol_sha256", "aggregate_sha256", "private_cache_sha256", "split_salt_sha256",
        "code_sha256", "patient_level_output_emitted", "training_started",
    }
    if (
        not isinstance(manifest, dict) or set(manifest) != expected
        or manifest["schema"] != "bran-eicu-cbc-cache-manifest-v2"
        or not all(_valid_sha(manifest[key]) for key in ("protocol_sha256", "aggregate_sha256", "private_cache_sha256", "split_salt_sha256"))
        or manifest["protocol_sha256"] != sha256(PROTOCOL)
        or manifest["code_sha256"] != _code_hashes()
        or manifest["patient_level_output_emitted"] is not False or manifest["training_started"] is not False
    ):
        raise ValueError("eICU V2 manifest is malformed")


def run(protocol: dict, *, public: Path = PUBLIC, private: Path = PRIVATE) -> bool:
    phase = "protocol_validation"
    stage: Path | None = None
    try:
        validate_protocol(protocol)
        if public.exists():
            return False
        stage = Path(tempfile.mkdtemp(prefix=f".{public.name}.stage-", dir=public.parent))
        with _quiet():
            phase = "source_pre_scan_authentication"
            for key, path in INPUTS.items():
                if sha256(path) != protocol["source_files"][key]["sha256"]:
                    raise ValueError("source changed")
            phase = "persistent_salt_authentication"
            salt = _salt()
            if hashlib.sha256(salt).hexdigest() != protocol["split_salt_sha256"]:
                raise ValueError("split salt changed")
            phase = "observation_scan_and_pack"
            arrays, summary = old_pool.pack_records("eicu", eicu_records_v2(), salt)
            phase = "private_cache_write"
            private.mkdir(parents=True, mode=0o700, exist_ok=True)
            os.chmod(private, 0o700)
            cache = private / "observations.npz"
            with cache.open("xb") as handle:
                np.savez_compressed(handle, **arrays)
            os.chmod(cache, 0o600)
            phase = "persisted_cache_audit"
            cache_hash = sha256(cache)
            with np.load(cache, allow_pickle=False) as loaded:
                persisted = {name: loaded[name] for name in loaded.files}
            audit_private_arrays(persisted, summary)
            if sha256(cache) != cache_hash or cache.stat().st_mode & 0o777 != 0o600:
                raise ValueError("private cache changed during audit")
            phase = "source_post_scan_authentication"
            for key, path in INPUTS.items():
                if sha256(path) != protocol["source_files"][key]["sha256"]:
                    raise ValueError("source changed")
            if hashlib.sha256(_salt()).hexdigest() != protocol["split_salt_sha256"]:
                raise ValueError("split salt changed")
        validate_protocol(protocol)
        aggregate = _aggregate(summary, cache_hash)
        validate_aggregate(aggregate)
        _exclusive_json(stage / "aggregate.json", aggregate)
        manifest = _manifest(protocol, sha256(stage / "aggregate.json"), cache_hash)
        validate_manifest(manifest)
        _exclusive_json(stage / "manifest.json", manifest)
        stage.rename(public)
        return True
    except Exception:
        if stage is not None and stage.exists():
            shutil.rmtree(stage)
        if not public.exists():
            public.mkdir()
            _exclusive_json(public / "failure.json", {
                "schema": "bran-eicu-cbc-cache-failure-v2", "status": "eicu_v2_cache_failed", "phase": phase,
                "patient_level_output_emitted": False, "training_started": False,
            })
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-protocol", action="store_true")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.prepare_protocol == args.run:
        parser.error("choose exactly one operation")
    try:
        if args.prepare_protocol:
            _exclusive_json(PROTOCOL, prepare())
            ok = True
        else:
            ok = run(json.loads(PROTOCOL.read_text(encoding="utf-8")))
    except Exception:
        ok = False
    print(json.dumps({"status": "protocol_prepared" if args.prepare_protocol and ok else "eicu_v2_cache_completed" if ok else "eicu_v2_cache_failed", "training_started": False}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
