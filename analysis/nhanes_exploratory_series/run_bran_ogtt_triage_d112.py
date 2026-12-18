"""D112 OGTT triage, with readouts trained on NHANES cycles F and G and tested on cycle I.

source_qualification_after_main_review reads the saved D96 cycle F and G source run and
the cycle I files, projects both twice, requires the passes to match, and saves one
private array cache. clinical_run_after_main_review rebuilds the fixed D2R pair, scores
both sets with ordinary glucose removed from the blood inputs, fits the readouts on
cycles F and G, and compares triage strategies for a 2-hour OGTT glucose of 140 mg/dL or
more in cycle I. The analysis domain is people with fasting glucose below 126 mg/dL and
HbA1c below 6.5%. The clinical step also runs twice and must match. Both run functions
need admitted=True, and running the file from the command line starts nothing. The
audit functions recheck the saved outputs. Saved JSON files hold hashes, support flags
and survey-weighted summaries only.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import scipy
import sklearn
import threadpoolctl
from threadpoolctl import threadpool_limits

import acquire_bran_ogtt_i_d112 as acquisition
import bran_ogtt_i_source_d112 as i_source
import bran_ogtt_i_state_d112 as i_state
import bran_ogtt_source_d96 as fg_source
import bran_ogtt_state_d96 as fg_state
import bran_glucose_erasure_state_d100 as erasure
import bran_ogtt_triage_readout_d112 as readout
import bran_ogtt_triage_d112 as triage
import bran_nhanes_joint_labs_v1 as labs
import run_bran_ogtt_source_d96 as fg_history
import run_bran_cystatin_d95 as original


ROOT = Path(__file__).resolve().parent
SOURCE_OUT = ROOT / "private_artifacts/bran_ogtt_triage_d112_source_attempt1"
SOURCE_AUDIT = ROOT / "BRAN_OGTT_TRIAGE_D112_SOURCE_ATTEMPT1_AUDIT"
CLINICAL_OUT = ROOT / "BRAN_OGTT_TRIAGE_D112_CLINICAL_ATTEMPT1"
CLINICAL_AUDIT = ROOT / "BRAN_OGTT_TRIAGE_D112_CLINICAL_ATTEMPT1_AUDIT"
CONTRACT = ROOT / "BRAN_FIGURE6_WORKING_2026-10-19_V1/D112_SCIENTIFIC_CONTRACT.txt"
DECISION = ROOT / "BRAN_FIGURE6_WORKING_2026-10-19_V1/D112_MAIN_SCIENTIFIC_DECISION.txt"
I_DOCUMENTATION = ROOT / "BRAN_FIGURE6_WORKING_2026-10-19_V1/NHANES_I_EXECUTION_DOCUMENTATION.txt"
CONTRACT_SHA256 = "e4076417a821d24ee0623cbced7dc83700ef9b7c87b4fd849df58af9c9714a3d"
DECISION_SHA256 = "49af35ebd472e15c80203a67eb6e791d00b5ef4edf35a3abb663fe763fcae87a"
I_DOCUMENTATION_SHA256 = "13267e58318dd73cf2a9ef3172bbdef898fd2813db078503b6077cf216e62629"
SCHEMA = "bran-ogtt-triage-d112-run-v1"
ERROR = "bran_ogtt_triage_d112_guard_failed"

# SHA-256 of the cycle I download record and source files.
I_ACQUISITION_PINS = {
    "acquisition_receipt.json": "849aef7c69d79e784e0e972d3bf70e7d98ba2a640499a5695bbe7dddd25f1db3",
    "completed.json": "088df2abd0baf2639d389b127a9bd48f75c2c20b35186f9f642f7390f1551105",
}
I_SOURCE_PINS = {
    "DEMO_I.xpt": "c9297c6c37ae8f78f29be9568fa2a03cf3b112616a39afee04030fc775a66a0d",
    "CBC_I.xpt": "d2605788819fb3507d1a002379d69eba1ed6d3edc2b5413a947f2c2481b21278",
    "BIOPRO_I.xpt": "1c6dd63f97db81f50891a0327c2b0f90d889c991518fea5ac2113cbf8e1a94ac",
    "SMQ_I.xpt": "529ce1c407e99dce937ca75d14c8c630e0c9c30a4a9a851760cd2884bbb28fe0",
    "OGTT_I.xpt": "68b7a8e17f28258eb1df1ae060cc1167d5de6bc63b8e1bbbdda05f1c92a1eb3e",
    "GLU_I.xpt": "3a52f14346060819c79faa8d646c1dfc33d5a85c1df13d23e10aa4fff0d1bb87",
    "GHB_I.xpt": "e4bc626cd12f6057c7806aef4f85874c9bf1407a7480d6621a4af142260addd2",
    "BMX_I.xpt": "d31da84e14212b4e58e8340598a5b8e2144fac83333563e966eb1b332e4141d6",
    "FASTQX_I.xpt": "a586c7d9ece227112398e7e4c89c9fda9c158b9f213f0731f1a106e5acc0a265",
}

FG_SOURCE_PINS = {
    "protocol.json": "0ada1966e06301736ba4e5665a00c342a10cd4de37d2c20bf581fd2628a17527",
    "aggregate.json": "20ee31027c6e3238e106eb6b1a55f64403b056dbc3f1e926f61396c4c336800b",
    "completed.json": "f5315b829fb920ffe0c58e406ab4c207c6da23f580ae595c51d65db5faf0f34b",
    "audit.json": "e263c2bfe6ff43ea16e8d8e883f04adb046929caaaab551bd7121364879c21c3",
}
CODE = (
    "run_bran_ogtt_triage_d112.py", "test_run_bran_ogtt_triage_d112.py",
    "bran_ogtt_i_source_d112.py", "bran_ogtt_i_state_d112.py",
    "bran_ogtt_triage_readout_d112.py", "bran_ogtt_triage_d112.py",
    "acquire_bran_ogtt_i_d112.py", "bran_ogtt_source_d96.py",
    "bran_ogtt_state_d96.py", "bran_glucose_erasure_state_d100.py",
    "bran_bronchodilator_state_d93.py", "bran_broad_clinical_state_v1.py",
    "bran_nhanes_joint_labs_v1.py", "bran_nhanes_source_reader_v1.py",
    "run_bran_cystatin_d95.py", "run_bran_ogtt_source_d96.py",
    "bran_clinical_semantics_v1.py", "bran_clinical_chemistry_semantics_v1.py",
    "bran_nhanes_chemistry_binding_v1.py",
    "bran_nhanes_chemistry_observation_v2.py",
)
ARRAY_FIELDS = (
    "seqn", "cycle", "values21", "observed21", "age_value", "age_lower",
    "age_upper", "age_kind", "age_eligible", "age_years", "female", "race",
    "education", "pir", "smoking", "ogtt_mg_dl", "fasting_glucose_mg_dl",
    "hba1c_percent", "bmi_kg_m2", "weight", "eligible", "design_index",
    "roster_seqn", "roster_cycle", "roster_weight", "roster_stratum", "roster_psu",
)
FLAGS = {"patient_content_emitted": False, "old_effect_rerun": False,
         "new_axis_fitted": False, "frozen_R7_fold": 0}


def require(ok: object) -> None:
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return type(value) is str and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _regular(path: Path) -> None:
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _hash(path: Path) -> str:
    _regular(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> dict:
    _regular(path)
    require(path.stat().st_size <= 8_000_000)
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value)
            value[key] = item
        return value
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _value: require(False))
    require(type(value) is dict)
    return value


def _write(path: Path, payload: dict) -> None:
    require(type(payload) is dict and path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(payload, stream, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _code_hashes() -> dict[str, str]:
    local = set(CODE) | set(fg_history.CODE) | set(original.OWN_CODE)
    paths = {name: ROOT / name for name in local}
    paths.update(original.OTHER_CODE)
    return {name: _hash(path) for name, path in sorted(paths.items())}


def _runtime_versions() -> dict[str, str]:
    return {"python": sys.version.split()[0], "python_executable": sys.executable,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "threadpoolctl": threadpoolctl.__version__}


def _document_hashes() -> dict[str, str]:
    expected = {"contract": (CONTRACT, CONTRACT_SHA256),
                "decision": (DECISION, DECISION_SHA256),
                "i_documentation": (I_DOCUMENTATION, I_DOCUMENTATION_SHA256)}
    result = {name: _hash(path) for name, (path, _digest) in expected.items()}
    require(all(result[name] == digest for name, (_path, digest) in expected.items()))
    return result


def _cause_classes(error: BaseException) -> list[str]:
    allowed = {"ValueError", "TypeError", "KeyError", "OSError", "PermissionError",
               "RuntimeError", "MemoryError", "FileNotFoundError", "ImportError",
               "IndexError", "OverflowError", "AssertionError", "AttributeError"}
    found = []
    current: BaseException | None = error
    while current is not None and len(found) < 6:
        name = type(current).__name__
        found.append(name if name in allowed else "other")
        current = current.__cause__ or current.__context__
    return found


def _code_site(error: BaseException) -> dict | None:
    allowed = set(CODE)
    found = None
    trace = error.__traceback__
    while trace is not None:
        path = Path(trace.tb_frame.f_code.co_filename)
        if path.parent == ROOT and path.name in allowed:
            found = {"module": path.name, "line": int(trace.tb_lineno)}
        trace = trace.tb_next
    return found


def _failure(folder: Path, phase: str, error: BaseException) -> None:
    if not folder.is_dir() or folder.is_symlink() or (folder / "failure.json").exists():
        return
    try:
        _write(folder / "failure.json", {
            "schema": SCHEMA + "-failure", "status": "closed_technical_failure",
            "phase": phase, "cause_classes": _cause_classes(error),
            "code_site": _code_site(error), **FLAGS})
    except Exception:
        pass


def _mkdir_exclusive(path: Path) -> None:
    require(path.parent.is_dir() and not path.parent.is_symlink()
            and not path.exists() and not path.is_symlink())
    path.mkdir(mode=0o700)


@contextmanager
def _locked_quiet():
    # Two threads per numerical library, inside the shared BRAN lock with output silenced.
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    with fg_history.parent._locked_quiet(), threadpool_limits(limits=2):
        yield


def _fg_snapshot() -> tuple[dict, dict]:
    paths = {"protocol.json": fg_history.OUT / "protocol.json",
             "aggregate.json": fg_history.OUT / "aggregate.json",
             "completed.json": fg_history.OUT / "completed.json",
             "audit.json": fg_history.AUDIT / "audit.json"}
    require(all(_hash(paths[name]) == digest for name, digest in FG_SOURCE_PINS.items()))
    protocol, aggregate = _read(paths["protocol.json"]), _read(paths["aggregate.json"])
    require(protocol["schema"] == fg_history.SCHEMA + "-protocol"
            and protocol["status"] == "frozen_before_source_projection"
            and aggregate["status"] == "source_qualification_completed"
            and aggregate["combined_source_support"] is True
            and aggregate["protocol_sha256"] == FG_SOURCE_PINS["protocol.json"]
            and _read(paths["audit.json"])["status"] == "saved_byte_audit_passed")
    specs = protocol["source_files"]
    require(set(specs) == set(fg_source.ALL_KEYS))
    return protocol, specs


def _i_snapshot() -> tuple[dict, dict]:
    require(set(I_ACQUISITION_PINS) == {"acquisition_receipt.json", "completed.json"}
            and set(I_SOURCE_PINS) == set(acquisition.SOURCE_NAMES)
            and all(_hex(x) for x in (*I_ACQUISITION_PINS.values(), *I_SOURCE_PINS.values())))
    folder = acquisition.OUT
    require(folder.is_dir() and not folder.is_symlink()
            and {p.name for p in folder.iterdir()} == {
                *acquisition.SOURCE_NAMES, *I_ACQUISITION_PINS})
    require(all(_hash(folder / name) == digest for name, digest in I_ACQUISITION_PINS.items()))
    receipt = _read(folder / "acquisition_receipt.json")
    completed = _read(folder / "completed.json")
    require(receipt["schema"] == acquisition.SCHEMA + "-receipt"
            and completed == {"schema": acquisition.SCHEMA + "-completed",
                              "status": "acquired_pending_source_qualification",
                              "receipt_sha256": I_ACQUISITION_PINS["acquisition_receipt.json"],
                              "file_count": 9})
    files = receipt["files"]
    require(type(files) is list and len(files) == 9)
    specs = {}
    for name, url in acquisition.SOURCES:
        item = next((row for row in files if row.get("name") == name), None)
        require(item is not None and item == {"name": name, "url": url,
                 "size_bytes": (folder / name).stat().st_size,
                 "sha256": I_SOURCE_PINS[name]})
        specs[name[:-4].lower()] = {"path": str(folder / name),
                                   "sha256": I_SOURCE_PINS[name], "source_url": url}
    require(set(specs) == set(i_source.ALL_KEYS))
    return receipt, specs


def _authenticate_sources() -> tuple[dict, tuple]:
    documents = _document_hashes()
    fg_protocol, fg_specs = _fg_snapshot()
    _receipt, i_specs = _i_snapshot()
    deps = fg_history.parent._dependencies(ROOT)
    for specs, columns in ((fg_specs, fg_source.COLUMNS), (i_specs, i_source.COLUMNS)):
        for key in sorted(specs):
            fg_history.parent._verify_one_source(specs, key)
            fg_history._header(Path(specs[key]["path"]), tuple(columns[key]), deps[3], deps[4])
            fg_history.parent._verify_one_source(specs, key)
    auth = {"documents_sha256": documents, "fg_receipts_sha256": FG_SOURCE_PINS,
            "i_acquisition_sha256": dict(I_ACQUISITION_PINS),
            "fg_source_files": fg_specs, "i_source_files": i_specs,
            "source_schema_sha256": i_source.SOURCE_SCHEMA_SHA256,
            "i_unit_binding_sha256": i_source.I_UNIT_BINDING_SHA256,
            "code_sha256": _code_hashes(),
            "runtime_versions": _runtime_versions(),
            "d2r_saved_protocol_sha256": fg_protocol["d2r_receipt_sha256"]["protocol.json"]}
    require(i_source.SOURCE_SCHEMA_AUTHENTICATED is True)
    return auth, deps


def _project_sources(auth: dict, deps: tuple):
    reader = deps[1]
    def load(specs: dict, columns: dict) -> dict:
        tables = {}
        for key in columns:
            fg_history.parent._verify_one_source(specs, key)
            tables[key] = reader._read_corrected_table(
                Path(specs[key]["path"]), tuple(columns[key]), positional=False)
            fg_history.parent._verify_one_source(specs, key)
        return tables
    fg_report, fg = fg_source.project_tables(load(auth["fg_source_files"], fg_source.COLUMNS))
    i_report, i = i_source.project_tables(load(auth["i_source_files"], i_source.COLUMNS))
    fg_source.validate_aggregate(fg_report)
    i_source.validate_report(i_report)
    return fg_report, fg, i_report, i


def _cache_arrays(fg, i) -> dict[str, np.ndarray]:
    result = {}
    for prefix, source in (("fg", fg), ("i", i)):
        for field in ARRAY_FIELDS:
            value = getattr(source, field)
            require(type(value) is np.ndarray and value.dtype.kind != "O")
            result[prefix + "_" + field] = np.array(value, copy=True)
    return result


def _save_cache(path: Path, arrays: dict[str, np.ndarray]) -> None:
    require(not path.exists() and not path.is_symlink())
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        np.savez_compressed(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())


def _load_cache(path: Path) -> tuple[dict, dict]:
    _regular(path)
    expected = {prefix + "_" + field for prefix in ("fg", "i") for field in ARRAY_FIELDS}
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive.files) == expected)
        arrays = {name: np.array(archive[name], copy=True) for name in expected}
    require(all(value.dtype.kind != "O" for value in arrays.values()))
    return ({name: arrays["fg_" + name] for name in ARRAY_FIELDS},
            {name: arrays["i_" + name] for name in ARRAY_FIELDS})


def _source_qualification() -> dict:
    _mkdir_exclusive(SOURCE_OUT)
    phase = "authentication"
    try:
        auth, deps = _authenticate_sources()
        protocol = {"schema": SCHEMA + "-source-protocol",
                    "status": "frozen_before_source_projection", "authentication": auth,
                    "source_two_pass_replay": True, **FLAGS}
        _write(SOURCE_OUT / "protocol.json", protocol)
        phase = "first_projection"
        first_fg_report, first_fg, first_i_report, first_i = _project_sources(auth, deps)
        phase = "between_pass_authentication"
        require(_authenticate_sources()[0] == auth)
        phase = "second_projection"
        second_fg_report, second_fg, second_i_report, second_i = _project_sources(auth, deps)
        require(first_fg_report == second_fg_report and first_i_report == second_i_report
                and fg_source.private_equal(first_fg, second_fg)
                and i_source.private_equal(first_i, second_i))
        phase = "post_authentication"
        require(_authenticate_sources()[0] == auth)
        cache = _cache_arrays(first_fg, first_i)
        _save_cache(SOURCE_OUT / "private_source_cache.npz", cache)
        supported = bool(first_fg_report["combined_support"]
                         and first_i_report["combined_support"])
        aggregate = {"schema": SCHEMA + "-source-aggregate",
                     "status": "source_qualification_completed", "combined_support": supported,
                     "exact_private_replay_equal": True, "patient_counts_disclosed": False,
                     **FLAGS}
        _write(SOURCE_OUT / "aggregate.json", aggregate)
        _write(SOURCE_OUT / "completed.json", {
            "schema": SCHEMA + "-source-completed",
            "status": "completed_pending_saved_byte_audit",
            "protocol_sha256": _hash(SOURCE_OUT / "protocol.json"),
            "aggregate_sha256": _hash(SOURCE_OUT / "aggregate.json"),
            "private_cache_sha256": _hash(SOURCE_OUT / "private_source_cache.npz"), **FLAGS})
        return {"status": "completed_pending_saved_byte_audit", "combined_support": supported, **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(SOURCE_OUT, phase, error)
        raise ValueError(ERROR) from None


def _source_saved_expected() -> dict:
    require(SOURCE_OUT.is_dir() and not SOURCE_OUT.is_symlink()
            and {p.name for p in SOURCE_OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "completed.json", "private_source_cache.npz"})
    protocol = _read(SOURCE_OUT / "protocol.json")
    aggregate = _read(SOURCE_OUT / "aggregate.json")
    completed = _read(SOURCE_OUT / "completed.json")
    fg_protocol, fg_specs = _fg_snapshot()
    expected_i_specs = {
        name[:-4].lower(): {"path": str(acquisition.OUT / name),
                            "sha256": I_SOURCE_PINS[name], "source_url": url}
        for name, url in acquisition.SOURCES}
    require(protocol["schema"] == SCHEMA + "-source-protocol"
            and protocol["status"] == "frozen_before_source_projection"
            and protocol["authentication"]["documents_sha256"] == _document_hashes()
            and protocol["authentication"]["fg_receipts_sha256"] == FG_SOURCE_PINS
            and protocol["authentication"]["i_acquisition_sha256"] == I_ACQUISITION_PINS
            and protocol["authentication"]["fg_source_files"] == fg_specs
            and protocol["authentication"]["i_source_files"] == expected_i_specs
            and protocol["authentication"]["d2r_saved_protocol_sha256"]
                == fg_protocol["d2r_receipt_sha256"]["protocol.json"]
            and protocol["authentication"]["code_sha256"] == _code_hashes()
            and protocol["authentication"]["runtime_versions"] == _runtime_versions()
            and protocol["authentication"]["source_schema_sha256"] == i_source.SOURCE_SCHEMA_SHA256
            and protocol["authentication"]["i_unit_binding_sha256"] == i_source.I_UNIT_BINDING_SHA256
            and protocol["source_two_pass_replay"] is True
            and aggregate["schema"] == SCHEMA + "-source-aggregate"
            and aggregate["status"] == "source_qualification_completed"
            and type(aggregate["combined_support"]) is bool
            and aggregate["exact_private_replay_equal"] is True
            and aggregate["patient_counts_disclosed"] is False
            and completed == {"schema": SCHEMA + "-source-completed",
                              "status": "completed_pending_saved_byte_audit",
                              "protocol_sha256": _hash(SOURCE_OUT / "protocol.json"),
                              "aggregate_sha256": _hash(SOURCE_OUT / "aggregate.json"),
                              "private_cache_sha256": completed["private_cache_sha256"], **FLAGS}
            and _hex(completed["private_cache_sha256"])
            and _hash(SOURCE_OUT / "private_source_cache.npz")
                == completed["private_cache_sha256"])
    return {"schema": SCHEMA + "-source-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": _hash(SOURCE_OUT / "protocol.json"),
            "aggregate_sha256": _hash(SOURCE_OUT / "aggregate.json"),
            "completed_sha256": _hash(SOURCE_OUT / "completed.json"),
            "private_cache_sha256": completed["private_cache_sha256"],
            "private_cache_bytes_hashed": True, "private_cache_decoded": False,
            "raw_source_or_checkpoint_read": False, **FLAGS}


def _audit_source_receipts() -> dict:
    _mkdir_exclusive(SOURCE_AUDIT)
    try:
        expected = _source_saved_expected()
        _write(SOURCE_AUDIT / "audit.json", expected)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(SOURCE_AUDIT, "saved_byte_audit", error)
        raise ValueError(ERROR) from None


def verify_source_saved_audit() -> dict:
    require(SOURCE_AUDIT.is_dir() and not SOURCE_AUDIT.is_symlink()
            and {p.name for p in SOURCE_AUDIT.iterdir()} == {"audit.json"}
            and _read(SOURCE_AUDIT / "audit.json") == _source_saved_expected())
    return {"status": "saved_byte_audit_passed", **FLAGS}


def _clinical_authentication(source_pins: dict[str, str]) -> tuple[dict, object]:
    require(verify_source_saved_audit()["status"] == "saved_byte_audit_passed")
    require(type(source_pins) is dict
            and set(source_pins) == {"protocol.json", "aggregate.json",
                                         "completed.json", "audit.json"}
            and all(_hex(x) for x in source_pins.values()))
    paths = {"protocol.json": SOURCE_OUT / "protocol.json",
             "aggregate.json": SOURCE_OUT / "aggregate.json",
             "completed.json": SOURCE_OUT / "completed.json",
             "audit.json": SOURCE_AUDIT / "audit.json"}
    require(all(_hash(paths[name]) == digest for name, digest in source_pins.items()))
    aggregate = _read(paths["aggregate.json"])
    require(aggregate["combined_support"] is True)
    source_protocol = _read(paths["protocol.json"])
    bound = original._d2r_binding()
    i1, model, receipt = original._original_bindings(bound)
    require(model["R7"]["fold"] == 0)
    binding = {"source_receipt_sha256": dict(source_pins),
               "private_cache_sha256": _read(SOURCE_OUT / "completed.json")["private_cache_sha256"],
               "source_code_sha256": source_protocol["authentication"]["code_sha256"],
               "documents_sha256": _document_hashes(),
               "d2r_protocol_sha256": bound.protocol_sha256,
               "d2r_aggregate_sha256": bound.aggregate_sha256,
               "d2r_frozen_sha256": bound.frozen_sha256,
               "d2r_raw_sha256": bound.raw_sha256,
               "i1_binding": i1, "model_binding_R7": model["R7"],
               "model_receipt": receipt, "code_sha256": _code_hashes()}
    binding["runtime_versions"] = _runtime_versions()
    return binding, bound


def _clinical_domain(arrays: dict) -> np.ndarray:
    base = np.asarray(arrays["eligible"], bool)
    fasting = np.asarray(arrays["fasting_glucose_mg_dl"], np.float64)
    hba1c = np.asarray(arrays["hba1c_percent"], np.float64)
    require(np.isfinite(fasting[base]).all() and np.isfinite(hba1c[base]).all())
    return base & (fasting < 126.0) & (hba1c < 6.5)


def _domain_support(fg: dict, fg_mask: np.ndarray, i_mask: np.ndarray) -> bool:
    return bool(
        int(np.count_nonzero(fg_mask & (fg["cycle"] == 0))) >= 200
        and int(np.count_nonzero(fg_mask & (fg["cycle"] == 1))) >= 200
        and int(np.count_nonzero(i_mask)) >= 200
    )


def _unsupported(reason: str) -> dict:
    return {"schema": SCHEMA + "-clinical-aggregate", "status": "unsupported",
            "reason_code": reason, "strategies": {}, "comparisons": {},
            "valid_bootstrap_replicates": None, **FLAGS}


def _validate_clinical_aggregate(value: dict) -> None:
    base = {"schema", "status", "reason_code", "strategies", "comparisons",
            "valid_bootstrap_replicates", *FLAGS}
    optional = {"capacity_fraction", "confidence_level_per_comparison",
                "conditional_on_fixed_scores"}
    require(type(value) is dict and base <= set(value) and set(value) <= base | optional
            and value["schema"] == SCHEMA + "-clinical-aggregate"
            and value["status"] in ("supported", "unsupported")
            and all(value[name] == expected for name, expected in FLAGS.items()))
    if value["status"] == "unsupported":
        require(value["strategies"] == {} and value["comparisons"] == {}
                and value["reason_code"] in {
                    "domain_n_gate", "common_domain_score_gate",
                    "unsupported_training_support", "domain_outcome_support_gate",
                    "strategy_cell_support_gate", "domain_weight_support_gate",
                    "full_roster_bootstrap_design_gate", "bootstrap_validity_gate"})
    else:
        require(value["reason_code"] is None
                and set(value["strategies"]) == set(triage.STRATEGY_KEYS)
                and set(value["comparisons"]) == {name for name, _, _ in triage.COMPARISON_SPECS}
                and type(value["valid_bootstrap_replicates"]) is int
                and value["valid_bootstrap_replicates"] >= triage.CONFIG.minimum_valid_replicates)
        for summary in value["strategies"].values():
            require(set(summary) == {"abnormal_found_per_100_eligible",
                                     "positive_per_100_tests", "miss_fraction"})
            require(all(type(number) is float and math.isfinite(number)
                        for number in summary.values()))
        for summary in value["comparisons"].values():
            require(set(summary) == {"abnormal_found_difference_per_100_eligible",
                                     "ci_low", "ci_high",
                                     "bootstrap_tail_fraction_le_zero",
                                     "bootstrap_tail_fraction_ge_zero"})
            require(all(type(number) is float and math.isfinite(number)
                        for number in summary.values()))
    if optional <= set(value):
        require(value["capacity_fraction"] == triage.CONFIG.capacity_fraction
                and value["confidence_level_per_comparison"]
                    == triage.CONFIG.confidence_level_per_comparison
                and value["conditional_on_fixed_scores"] is True)


def _readout_arrays(arrays: dict, score, mask: np.ndarray, *, training: bool) -> dict:
    require(mask.shape == arrays["eligible"].shape
            and np.all(score.candidate[mask])
            and np.isfinite(score.bran_score[mask]).all()
            and np.isfinite(score.raw_score[mask]).all())
    result = {"age_spline4": np.asarray(score.age_spline4[mask], np.float64),
              "female": np.asarray(arrays["female"][mask], np.int8),
              "race": np.asarray(arrays["race"][mask], np.int8),
              "education": np.asarray(arrays["education"][mask], np.int8),
              "pir": np.asarray(arrays["pir"][mask], np.int8),
              "smoking": np.asarray(arrays["smoking"][mask], np.int8),
              "fasting_glucose_mg_dl": np.asarray(arrays["fasting_glucose_mg_dl"][mask], np.float64),
              "hba1c_percent": np.asarray(arrays["hba1c_percent"][mask], np.float64),
              "bmi_kg_m2": np.asarray(arrays["bmi_kg_m2"][mask], np.float64),
              "bran_score": np.asarray(score.bran_score[mask], np.float64),
              "raw_score": np.asarray(score.raw_score[mask], np.float64),
              "lab_values21": np.asarray(arrays["values21"][mask], np.float64),
              "lab_observed21": np.asarray(arrays["observed21"][mask], bool),
              "lab_fields": tuple(labs.FIELDS)}
    if training:
        cycle = arrays["cycle"][mask]
        require(np.isin(cycle, (0, 1)).all())
        result.update(cycle=np.where(cycle == 0, "F", "G").astype("U1"),
                      outcome=np.asarray(arrays["ogtt_mg_dl"][mask] >= 140.0, np.int8),
                      weights=np.asarray(arrays["weight"][mask], np.float64))
    require(set(result) == (readout.TRAIN_KEYS if training else readout.EVALUATION_KEYS))
    return result


def _private_digest(*values: object) -> str:
    digest = hashlib.sha256()
    for value in values:
        if isinstance(value, dict):
            for key in sorted(value):
                digest.update(key.encode("ascii"))
                digest.update(_private_digest(value[key]).encode("ascii"))
        else:
            array = np.asarray(value)
            require(array.dtype.kind != "O")
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _clinical_pass(fg: dict, i: dict, bound, binding: dict) -> tuple[dict, str]:
    backend = original._backend(bound, binding)
    stage_a = backend.stage_a(original._QuietPhase())
    fixed = fg_state.reconstruct_pair(stage_a, bound.parameters,
                                      binding["d2r_frozen_sha256"], binding["d2r_raw_sha256"])
    require(fixed.frozen_sha256 == binding["d2r_frozen_sha256"]
            and fixed.raw_sha256 == binding["d2r_raw_sha256"])
    model, transform, snapshot = backend._models[0]
    transform_sha = binding["model_binding_R7"]["binding"]["transform_sha256"]
    fg_erased = erasure.erase_glucose(fg)
    fg_score = fg_state.infer_and_score(fg_erased, fixed, model, transform, transform_sha)
    i_score = i_state.infer_and_score(i, fixed, model, transform, transform_sha)
    backend._unchanged(model, transform, snapshot)
    fg_mask, i_mask = _clinical_domain(fg), _clinical_domain(i)
    score_digest = _private_digest(
        fg_score.state192, fg_score.bran_score, fg_score.raw_score,
        i_score.state192, i_score.bran_score, i_score.raw_score,
        fg_mask, i_mask)
    if not _domain_support(fg, fg_mask, i_mask):
        return _unsupported("domain_n_gate"), score_digest
    if (np.any(~fg_score.candidate[fg_mask]) or np.any(~i_score.candidate[i_mask])
            or not np.isfinite(fg_score.bran_score[fg_mask]).all()
            or not np.isfinite(fg_score.raw_score[fg_mask]).all()
            or not np.isfinite(i_score.bran_score[i_mask]).all()
            or not np.isfinite(i_score.raw_score[i_mask]).all()):
        return _unsupported("common_domain_score_gate"), score_digest
    train = _readout_arrays(fg, fg_score, fg_mask, training=True)
    evaluation = _readout_arrays(i, i_score, i_mask, training=False)
    fitted = readout.fit(train, evaluation)
    if fitted.fit_status != "completed":
        return _unsupported(fitted.fit_status), score_digest
    score_digest = _private_digest(score_digest.encode("ascii"), dict(fitted.predictions))
    n = len(i["roster_seqn"])
    require(len(i["seqn"]) == n and np.array_equal(i["seqn"], i["roster_seqn"])
            and np.array_equal(i["cycle"], i["roster_cycle"])
            and np.array_equal(i["design_index"], np.arange(n))
            and np.all(i["roster_cycle"] == 3))
    scores = {key: np.full(n, np.nan, np.float64) for key in triage.STRATEGY_KEYS}
    for key in scores:
        require(len(fitted.predictions[key]) == int(np.count_nonzero(i_mask)))
        scores[key][i["design_index"][i_mask]] = fitted.predictions[key]
    outcome = np.full(n, np.nan, np.float64)
    outcome[i["design_index"][i_mask]] = np.asarray(i["ogtt_mg_dl"][i_mask] >= 140.0, np.float64)
    domain = np.zeros(n, bool)
    domain[i["design_index"][i_mask]] = True
    result = triage.evaluate_triage(
        scores, outcome, i["roster_weight"], i["roster_stratum"], i["roster_psu"], domain)
    strategies = {key: {
        "abnormal_found_per_100_eligible": value.abnormal_found_per_100_eligible,
        "positive_per_100_tests": value.positive_per_100_tests,
        "miss_fraction": value.miss_fraction}
        for key, value in result.strategies.items()}
    comparisons = {key: {
        "abnormal_found_difference_per_100_eligible": value.abnormal_found_difference_per_100_eligible,
        "ci_low": value.ci_low, "ci_high": value.ci_high,
        "bootstrap_tail_fraction_le_zero": value.bootstrap_tail_fraction_le_zero,
        "bootstrap_tail_fraction_ge_zero": value.bootstrap_tail_fraction_ge_zero}
        for key, value in result.comparisons.items()}
    return {"schema": SCHEMA + "-clinical-aggregate", "status": result.status,
            "reason_code": result.reason_code, "strategies": strategies,
            "comparisons": comparisons,
            "valid_bootstrap_replicates": result.valid_bootstrap_replicates,
            "capacity_fraction": result.capacity_fraction,
            "confidence_level_per_comparison": result.confidence_level_per_comparison,
            "conditional_on_fixed_scores": result.conditional_on_fixed_scores,
            **FLAGS}, score_digest


def _clinical_run(source_pins: dict[str, str]) -> dict:
    _mkdir_exclusive(CLINICAL_OUT)
    phase = "authentication"
    try:
        binding, bound = _clinical_authentication(source_pins)
        _write(CLINICAL_OUT / "protocol.json", {
            "schema": SCHEMA + "-clinical-protocol",
            "status": "frozen_before_score_or_outcome_inspection",
            "binding": binding, "capacity_fraction": triage.CONFIG.capacity_fraction,
            "bootstrap_replicates": triage.CONFIG.bootstrap_replicates,
            "bootstrap_seed": triage.CONFIG.bootstrap_seed,
            "readout_strategies": list(readout.STRATEGIES), **FLAGS})
        require(_hash(SOURCE_OUT / "private_source_cache.npz") == binding["private_cache_sha256"])
        fg, i = _load_cache(SOURCE_OUT / "private_source_cache.npz")
        phase = "first_clinical_pass"
        first, first_private = _clinical_pass(fg, i, bound, binding)
        phase = "between_pass_authentication"
        require(_clinical_authentication(source_pins)[0] == binding)
        phase = "second_clinical_pass"
        second, second_private = _clinical_pass(fg, i, bound, binding)
        require(first == second and first_private == second_private)
        phase = "post_authentication"
        require(_clinical_authentication(source_pins)[0] == binding
                and _hash(SOURCE_OUT / "private_source_cache.npz") == binding["private_cache_sha256"])
        _validate_clinical_aggregate(first)
        _write(CLINICAL_OUT / "aggregate.json", first)
        _write(CLINICAL_OUT / "completed.json", {
            "schema": SCHEMA + "-clinical-completed",
            "status": "completed_pending_saved_byte_audit",
            "protocol_sha256": _hash(CLINICAL_OUT / "protocol.json"),
            "aggregate_sha256": _hash(CLINICAL_OUT / "aggregate.json"),
            "exact_private_replay_equal": True, **FLAGS})
        return {"status": "completed_pending_saved_byte_audit",
                "clinical_status": first["status"], **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(CLINICAL_OUT, phase, error)
        raise ValueError(ERROR) from None


def _clinical_saved_expected() -> dict:
    require(CLINICAL_OUT.is_dir() and not CLINICAL_OUT.is_symlink()
            and {p.name for p in CLINICAL_OUT.iterdir()} == {
                "protocol.json", "aggregate.json", "completed.json"})
    protocol = _read(CLINICAL_OUT / "protocol.json")
    aggregate = _read(CLINICAL_OUT / "aggregate.json")
    completed = _read(CLINICAL_OUT / "completed.json")
    require(protocol["schema"] == SCHEMA + "-clinical-protocol"
            and protocol["status"] == "frozen_before_score_or_outcome_inspection"
            and protocol["binding"]["source_receipt_sha256"] == {
                "protocol.json": _hash(SOURCE_OUT / "protocol.json"),
                "aggregate.json": _hash(SOURCE_OUT / "aggregate.json"),
                "completed.json": _hash(SOURCE_OUT / "completed.json"),
                "audit.json": _hash(SOURCE_AUDIT / "audit.json")}
            and protocol["binding"]["code_sha256"] == _code_hashes()
            and protocol["binding"]["runtime_versions"] == _runtime_versions()
            and protocol["binding"]["documents_sha256"] == _document_hashes()
            and protocol["capacity_fraction"] == triage.CONFIG.capacity_fraction
            and protocol["bootstrap_replicates"] == triage.CONFIG.bootstrap_replicates
            and protocol["bootstrap_seed"] == triage.CONFIG.bootstrap_seed
            and protocol["readout_strategies"] == list(readout.STRATEGIES)
            and completed == {"schema": SCHEMA + "-clinical-completed",
                              "status": "completed_pending_saved_byte_audit",
                              "protocol_sha256": _hash(CLINICAL_OUT / "protocol.json"),
                              "aggregate_sha256": _hash(CLINICAL_OUT / "aggregate.json"),
                              "exact_private_replay_equal": True, **FLAGS})
    _validate_clinical_aggregate(aggregate)
    return {"schema": SCHEMA + "-clinical-audit", "status": "saved_byte_audit_passed",
            "protocol_sha256": _hash(CLINICAL_OUT / "protocol.json"),
            "aggregate_sha256": _hash(CLINICAL_OUT / "aggregate.json"),
            "completed_sha256": _hash(CLINICAL_OUT / "completed.json"),
            "raw_source_cache_or_checkpoint_read": False, **FLAGS}


def _audit_clinical_receipts() -> dict:
    _mkdir_exclusive(CLINICAL_AUDIT)
    try:
        expected = _clinical_saved_expected()
        _write(CLINICAL_AUDIT / "audit.json", expected)
        return {"status": "saved_byte_audit_passed", **FLAGS}
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as error:
        _failure(CLINICAL_AUDIT, "saved_byte_audit", error)
        raise ValueError(ERROR) from None


def verify_saved_audit() -> dict:
    require(CLINICAL_AUDIT.is_dir() and not CLINICAL_AUDIT.is_symlink()
            and {p.name for p in CLINICAL_AUDIT.iterdir()} == {"audit.json"}
            and _read(CLINICAL_AUDIT / "audit.json") == _clinical_saved_expected())
    return {"status": "saved_byte_audit_passed", **FLAGS}


def source_qualification_after_main_review(*, admitted: bool = False) -> dict:
    require(admitted is True)
    with _locked_quiet():
        return _source_qualification()


def audit_source_receipts() -> dict:
    with _locked_quiet():
        return _audit_source_receipts()


def clinical_run_after_main_review(
    *, source_pins: dict[str, str], admitted: bool = False,
) -> dict:
    require(admitted is True)
    with _locked_quiet():
        return _clinical_run(source_pins)


def audit_clinical_receipts() -> dict:
    with _locked_quiet():
        return _audit_clinical_receipts()


def main() -> dict:
    """Return not_started. The run functions need admitted=True."""
    return {"status": "not_started", **FLAGS}


if __name__ == "__main__":
    main()
