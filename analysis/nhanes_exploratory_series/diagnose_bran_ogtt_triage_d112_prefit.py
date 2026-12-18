"""Local diagnosis of the D112 readout failure, run before any model fit.

The diagnostic loads only common context and laboratory arrays from the private
source cache. It never loads identifiers, outcomes, survey design, model state,
scores, predictions or bootstrap draws. Synthetic constant profile and age-basis
arrays test only the readout input checks.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

import bran_ogtt_triage_readout_d112 as readout
import bran_nhanes_joint_labs_v1 as labs
import run_bran_ogtt_triage_d112 as sealed


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_OGTT_TRIAGE_D112_PREFIT_DIAGNOSTIC_ATTEMPT1"
SCHEMA = "bran-ogtt-triage-d112-prefit-diagnostic-v1"
ERROR = "bran_ogtt_triage_d112_prefit_diagnostic_failed"
ORIGINAL_PROTOCOL_SHA256 = "778ab2173730c90ca670f3705e7c20dc3482c03cd5c55f1b102819365a88bc09"
ORIGINAL_FAILURE_SHA256 = "4d891f11d0b5cf9ec1ea3ead45ee832ffa3eb148bb616d286b2f08d179b42b1d"
SEALED_RUNNER_SHA256 = "dc38b00ffac338d6edabc310f7942c710c62c26743cb309efddf86dc3ec2f8f3"
SEALED_READOUT_SHA256 = "5bac5f9702d0691d9ccf59c7e5b328235d8eff0c637850eb22b78c8621b87989"
SOURCE_RECEIPT_PINS = {
    "protocol.json": "386e14d1f6a898676a8c9b8747d7d832eaf73b4dc9393efa4c0cadb2a1a91402",
    "aggregate.json": "30ce5eac179d09f2cfb755a734c089987d902fa0b7ce41892ab7269418e6453d",
    "completed.json": "9db92ef22e2151b272cfbb64a34d550e450d7c92dc8f48a8c0659798ccd38971",
    "audit.json": "ea64b90efd1b218eda31a9bcbe90d22c12abd2b87ad33854693eafe1e4a7054d",
}
ORIGINAL_READOUT_GATE_SITE = {"module": "bran_ogtt_triage_readout_d112.py", "line": 149}
INPUT_FIELDS = (
    "eligible", "fasting_glucose_mg_dl", "hba1c_percent", "bmi_kg_m2",
    "female", "race", "education", "pir", "smoking", "values21", "observed21",
)


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _write(path: Path, value: dict) -> None:
    require(path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _preflight() -> Path:
    clinical = sealed.CLINICAL_OUT
    require(clinical.is_dir() and not clinical.is_symlink()
            and {path.name for path in clinical.iterdir()} == {"protocol.json", "failure.json"}
            and sealed._hash(clinical / "protocol.json") == ORIGINAL_PROTOCOL_SHA256
            and sealed._hash(clinical / "failure.json") == ORIGINAL_FAILURE_SHA256
            and sealed._hash(ROOT / "run_bran_ogtt_triage_d112.py") == SEALED_RUNNER_SHA256
            and sealed._hash(ROOT / "bran_ogtt_triage_readout_d112.py") == SEALED_READOUT_SHA256)
    protocol = sealed._read(clinical / "protocol.json")
    failure = sealed._read(clinical / "failure.json")
    require(protocol["schema"] == sealed.SCHEMA + "-clinical-protocol"
            and protocol["status"] == "frozen_before_score_or_outcome_inspection"
            and protocol["binding"]["source_receipt_sha256"] == SOURCE_RECEIPT_PINS
            and protocol["binding"]["code_sha256"] == sealed._code_hashes()
            and protocol["binding"]["code_sha256"]["run_bran_ogtt_triage_d112.py"]
                == SEALED_RUNNER_SHA256
            and protocol["binding"]["code_sha256"]["bran_ogtt_triage_readout_d112.py"]
                == SEALED_READOUT_SHA256
            and failure == {
                "schema": sealed.SCHEMA + "-failure", "status": "closed_technical_failure",
                "phase": "first_clinical_pass", "cause_classes": ["ValueError", "ValueError"],
                "code_site": {"module": "bran_ogtt_triage_readout_d112.py", "line": 396},
                **sealed.FLAGS})
    require(sealed.verify_source_saved_audit()["status"] == "saved_byte_audit_passed")
    paths = {"protocol.json": sealed.SOURCE_OUT / "protocol.json",
             "aggregate.json": sealed.SOURCE_OUT / "aggregate.json",
             "completed.json": sealed.SOURCE_OUT / "completed.json",
             "audit.json": sealed.SOURCE_AUDIT / "audit.json"}
    require(all(sealed._hash(paths[name]) == digest
                for name, digest in SOURCE_RECEIPT_PINS.items()))
    source_completed = sealed._read(sealed.SOURCE_OUT / "completed.json")
    cache = sealed.SOURCE_OUT / "private_source_cache.npz"
    require(protocol["binding"]["private_cache_sha256"]
            == source_completed["private_cache_sha256"] == sealed._hash(cache))
    return cache


def _common_mapping(archive, prefix: str) -> dict:
    require(prefix in ("fg", "i"))
    arrays = {name: np.array(archive[prefix + "_" + name], copy=True)
              for name in INPUT_FIELDS}
    eligible = arrays["eligible"]
    fasting = arrays["fasting_glucose_mg_dl"]
    hba1c = arrays["hba1c_percent"]
    require(eligible.dtype == np.dtype(bool) and eligible.ndim == 1
            and fasting.shape == hba1c.shape == eligible.shape
            and np.isfinite(fasting[eligible]).all()
            and np.isfinite(hba1c[eligible]).all())
    domain = eligible & (fasting < 126.0) & (hba1c < 6.5)
    n = int(np.count_nonzero(domain))
    return {
        "age_spline4": np.zeros((n, 4), np.float64),
        "female": np.asarray(arrays["female"][domain], np.int8),
        "race": np.asarray(arrays["race"][domain], np.int8),
        "education": np.asarray(arrays["education"][domain], np.int8),
        "pir": np.asarray(arrays["pir"][domain], np.int8),
        "smoking": np.asarray(arrays["smoking"][domain], np.int8),
        "fasting_glucose_mg_dl": np.asarray(fasting[domain], np.float64),
        "hba1c_percent": np.asarray(hba1c[domain], np.float64),
        "bmi_kg_m2": np.asarray(arrays["bmi_kg_m2"][domain], np.float64),
        "bran_score": np.zeros(n, np.float64),
        "raw_score": np.zeros(n, np.float64),
        "lab_values21": np.asarray(arrays["values21"][domain], np.float64),
        "lab_observed21": np.asarray(arrays["observed21"][domain], bool),
        "lab_fields": tuple(labs.FIELDS),
    }


def _floor_only_observed_zeros(arrays: dict) -> dict:
    result = dict(arrays)
    values = np.array(arrays["lab_values21"], copy=True)
    observed = arrays["lab_observed21"]
    for name in readout.AVAILABLE_FIELDS:
        if name in labs.CBC_FIELDS:
            continue
        j = arrays["lab_fields"].index(name)
        take = observed[:, j] & (values[:, j] == 0.0)
        values[take, j] = readout.LOG_FLOORS[name]
    result["lab_values21"] = values
    return result


def _canonical_floor_equivalent(original: dict, floored: dict) -> bool:
    d2r = sealed.fg_state.original_pair.d2r
    require(tuple(d2r.BLOOD_FIELDS) == tuple(readout.LOG_FLOORS)
            and d2r.LOG_FLOORS == readout.LOG_FLOORS)
    canonical_values, canonical_mask = d2r.log_labs(
        *readout.erase_glucose_and_deferred(
            original["lab_values21"], original["lab_observed21"],
            original["lab_fields"]),
        original["lab_fields"])
    local_values, local_mask = readout._log_labs(floored)
    index = [original["lab_fields"].index(name) for name in d2r.BLOOD_FIELDS]
    return bool(np.array_equal(canonical_mask, local_mask[:, index])
                and np.array_equal(canonical_values, local_values[:, index], equal_nan=True))


def _code_sites(error: BaseException) -> list[dict]:
    sites = []
    trace = error.__traceback__
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path == Path(readout.__file__).resolve():
            site = {"module": path.name, "line": int(trace.tb_lineno)}
            if site not in sites:
                sites.append(site)
        trace = trace.tb_next
    return sites


def _validate_common(arrays: dict) -> tuple[bool, list[dict]]:
    try:
        readout._validate_common(arrays, training=False)
        return True, []
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        return False, _code_sites(error)


def _diagnose_cache(cache: Path) -> dict:
    expected = {prefix + "_" + field
                for prefix in ("fg", "i") for field in sealed.ARRAY_FIELDS}
    with np.load(cache, allow_pickle=False) as archive:
        require(set(archive.files) == expected)
        mappings = [_common_mapping(archive, prefix) for prefix in ("fg", "i")]
    original_checks = [_validate_common(item) for item in mappings]
    floored = [_floor_only_observed_zeros(item) for item in mappings]
    corrected_checks = [_validate_common(item) for item in floored]
    equivalent = all(_canonical_floor_equivalent(a, b)
                     for a, b in zip(mappings, floored))
    sites = []
    for _passed, group_sites in original_checks + corrected_checks:
        for site in group_sites:
            if site not in sites:
                sites.append(site)
    zero_gate = ORIGINAL_READOUT_GATE_SITE in sites
    resolved = all(passed for passed, _sites in corrected_checks)
    failed = any(not passed for passed, _sites in original_checks)
    status = ("canonical_zero_validation_gate_confirmed"
              if failed and resolved and equivalent and zero_gate
              else "prefit_validation_not_reproduced" if not failed
              else "prefit_validation_inconclusive")
    return {"schema": SCHEMA + "-result", "status": status,
            "code_sites": sites, "canonical_floor_equivalent": equivalent,
            "corrected_common_validation_passed": resolved,
            "patient_content_emitted": False, "outcomes_decoded": False,
            "model_read": False,
            "readout_fitted": False, "scores_computed": False}


def diagnose_after_main_review(*, admitted: bool = False) -> dict:
    require(admitted is True)
    with sealed._locked_quiet():
        require(not OUT.exists() and not OUT.is_symlink()
                and OUT.parent.is_dir() and not OUT.parent.is_symlink())
        OUT.mkdir(mode=0o700)
        phase = "preflight"
        try:
            cache = _preflight()
            _write(OUT / "protocol.json", {
                "schema": SCHEMA + "-protocol", "status": "frozen_before_cache_validation",
                "original_protocol_sha256": ORIGINAL_PROTOCOL_SHA256,
                "original_failure_sha256": ORIGINAL_FAILURE_SHA256,
                "source_receipts_sha256": SOURCE_RECEIPT_PINS,
                "private_cache_sha256": sealed._hash(cache),
                "sealed_runner_sha256": SEALED_RUNNER_SHA256,
                "sealed_readout_sha256": SEALED_READOUT_SHA256,
                "diagnostic_code_sha256": sealed._hash(Path(__file__).resolve()),
                "diagnostic_test_sha256": sealed._hash(
                    ROOT / "test_diagnose_bran_ogtt_triage_d112_prefit.py"),
                "patient_content_emitted": False})
            phase = "common_validation"
            result = _diagnose_cache(cache)
            _write(OUT / "result.json", result)
            _write(OUT / "completed.json", {
                "schema": SCHEMA + "-completed",
                "status": "completed_pending_review",
                "protocol_sha256": sealed._hash(OUT / "protocol.json"),
                "result_sha256": sealed._hash(OUT / "result.json"),
                "patient_content_emitted": False})
            return {"status": "completed_pending_review", "patient_content_emitted": False}
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as error:
            if not (OUT / "failure.json").exists():
                _write(OUT / "failure.json", {
                    "schema": SCHEMA + "-failure", "status": "closed_diagnostic_failure",
                    "phase": phase, "code_sites": _code_sites(error),
                    "patient_content_emitted": False})
            raise ValueError(ERROR) from None


def main() -> dict:
    """Command-line entry point. It only returns a not-started status."""
    return {"status": "not_started", "patient_content_emitted": False}


if __name__ == "__main__":
    main()
