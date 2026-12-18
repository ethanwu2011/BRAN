"""Paired follow-up of the Figure 6 condition network, with an audit mode that reads saved outputs only.

Patient-level work runs only inside the shared lock with library output
silenced. The command prints a short status record and never prints exception
text. It runs only when ENABLED is True and admission.json approves the mode.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import stat
import sys
import traceback


for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NETWORK = ROOT / "BRAN_FIGURE_REVISION_2026-10-21_V2" / "network"
ADMISSION = HERE / "admission.json"
CONTRACT = HERE / "CONTRACT.txt"
OUT = HERE / "RUN_ATTEMPT1"
PRIVATE = ROOT / "private_artifacts" / "bran_figure6_paired_20261024_attempt1"
LOCK = Path("/private/tmp/bran_retinal_extraction_v1.lock")
ENABLED = True
ERROR = "bran_paired_network_runner_failed"
PARENT_AGGREGATE_SHA256 = "1a327d135d6b8fb0c02d8f1d7f5110bec2e62d062e9e81b0fed39491264e7ac4"
PARENT_ADMISSION_SHA256 = "a2490fc98f5fe66279b67baad2a1fb9906f080e83d90dbe9a6aba6585b18b332"
ROUTES = ("both", "clinical", "retinal")
PAIR_INDICES = tuple((i, j) for i in range(26) for j in range(i + 1, 26))
PARENT_PATHS = {
    "frozen_admission": NETWORK / "admission_protocol_attempt4_run_frozen.json",
    "source_aggregate": NETWORK / "source_qualification_attempt4" / "aggregate.json",
    "source_completed": NETWORK / "source_qualification_attempt4" / "completed.json",
    "run_aggregate": NETWORK / "run_attempt4" / "aggregate.json",
    "run_completed": NETWORK / "run_attempt4" / "completed.json",
    "run_acceptance": NETWORK / "ATTEMPT4_run_ACCEPTANCE.json",
}
CODE_PATHS = {
    "runner": HERE / "run_paired_network.py",
    "paired_stats": HERE / "paired_network_stats.py",
    "parent_runner": NETWORK / "run_bran_figure6_network_attempt4.py",
    "landscape": ROOT / "bran_condition_landscape_v1.py",
}
_PHASES = {
    "run": ("admitted", "parent_authenticated", "reconstructing", "parent_reproduced",
            "paired_summary_ready", "archive_sealed", "completed"),
    "audit": ("audit_admitted", "saved_bindings_authenticated", "saved_summary_recomputed",
              "audit_completed"),
}
_PROVENANCE_KEYS = frozenset(("source_binding_sha256", "parent_private_replay_receipt_sha256",
                              "parent_private_analysis_sha256"))
_SOURCE_HASH_KEYS = frozenset(("clinical_values", "clinical_mask", "retinal_mask", "labels",
                               "label_observed", "age_value", "age_kind", "site_codes",
                               "clinical_observation_fraction", "development", "endpoint_order",
                               "row_order", "split_labels", "transform0", "retinal_values"))


class ClosedFailure(ValueError):
    def __init__(self):
        super().__init__(ERROR)


def _require(ok):
    if not ok:
        raise ClosedFailure() from None


def _is_hash(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _json_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                      allow_nan=False).encode("utf-8")


def _digest(value):
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _safe_file(path):
    path = Path(path)
    info = path.lstat()
    _require(stat.S_ISREG(info.st_mode) and not path.is_symlink())
    return info


def _sha(path):
    _safe_file(path)
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path, maximum=8_000_000):
    _require(_safe_file(path).st_size <= maximum)

    def unique(items):
        value = {}
        for key, item in items:
            _require(key not in value)
            value[key] = item
        return value

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=unique,
                          parse_constant=lambda _: _require(False))
    _require(type(value) is dict)
    return value


def _write_json(path, value, private=False):
    payload = _json_bytes(value) + b"\n"
    mode = 0o600 if private else 0o644
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as stream:
            fd = None
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if fd is not None:
            os.close(fd)


def _write_terminal(path, value):
    """Write a final status file only after its bytes have been flushed and synced."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.sealing")
    _write_json(temporary, value)
    os.link(temporary, path, follow_symlinks=False)
    try:
        temporary.unlink()
    except Exception:
        pass


@contextmanager
def quiet():
    """Suppress Python and native writes to file descriptors one and two."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass
    saved = (os.dup(1), os.dup(2))
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, 1)
        os.dup2(null, 2)
        yield
    finally:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        os.dup2(saved[0], 1)
        os.dup2(saved[1], 2)
        for descriptor in (*saved, null):
            os.close(descriptor)


def _code_sites(error):
    allowed = {path.name for path in CODE_PATHS.values()}
    sites, seen, visited = [], set(), set()
    current = error
    while current is not None and id(current) not in visited and len(visited) < 16:
        visited.add(id(current))
        for frame in traceback.extract_tb(current.__traceback__)[-24:]:
            name = Path(frame.filename).name
            function = frame.name
            key = (name, int(frame.lineno), function)
            if name in allowed and function.isidentifier() and key not in seen:
                sites.append({"filename": name, "line": int(frame.lineno), "function": function})
                seen.add(key)
        current = current.__cause__ if current.__cause__ is not None else current.__context__
    return sites


def _closed(status, sites=()):
    value = {"status": status, "patient_level_output_emitted": False,
             "bootstrap_draw_output_emitted": False, "states_or_inference_emitted": False}
    if status == "failed":
        value.update(failure_code=ERROR, code_sites=list(sites))
    return value


def _progress(mode, phase):
    sequence = _PHASES[mode].index(phase) + 1
    value = {"schema": "bran-paired-network-progress-v1", "mode": mode,
             "sequence": sequence, "phase": phase, "patient_level_output_emitted": False,
             "bootstrap_draw_output_emitted": False}
    _write_json(OUT / f"{mode}_progress.{sequence:04d}.json", value)
    temporary = OUT / f".{mode}_progress.{sequence:04d}.next"
    _write_json(temporary, value)
    os.replace(temporary, OUT / f"{mode}_progress.json")


def _code_hashes():
    return {name: _sha(path) for name, path in CODE_PATHS.items()}


def _parent_public(expected):
    _require(type(expected) is dict and set(expected) == set(PARENT_PATHS)
             and all(_is_hash(value) for value in expected.values()))
    for aggregate_key, completed_key in (("source_aggregate", "source_completed"),
                                         ("run_aggregate", "run_completed")):
        directory = PARENT_PATHS[aggregate_key].parent
        _require(directory == PARENT_PATHS[completed_key].parent
                 and directory.is_dir() and not directory.is_symlink()
                 and {path.name for path in directory.iterdir()} == {"aggregate.json", "completed.json"})
    pins = {name: _sha(path) for name, path in PARENT_PATHS.items()}
    _require(pins == expected
             and pins["frozen_admission"] == PARENT_ADMISSION_SHA256
             and pins["run_aggregate"] == PARENT_AGGREGATE_SHA256)
    records = {name: _read_json(path) for name, path in PARENT_PATHS.items()}
    frozen = records["frozen_admission"]
    _require(frozen.get("schema") == "bran-figure6-network-admission-v1"
             and frozen.get("status") == "reviewed_frozen"
             and frozen.get("mode_approval", {}).get("run") is True)
    hashes = frozen.get("code_sha256")
    _require(type(hashes) is dict and bool(hashes))
    for name, pin in hashes.items():
        _require(type(name) is str and not Path(name).is_absolute()
                 and ".." not in Path(name).parts and _is_hash(pin)
                 and _sha(ROOT / name) == pin)
    source = records["source_aggregate"]
    terminal = records["source_completed"]
    completed = records["run_completed"]
    accepted = records["run_acceptance"]
    bindings = frozen["source_bindings"]
    _require(source == {
        "schema": "bran-figure6-network-source-qualification-v1",
        "status": "source_inputs_qualified", "support": {"source_receipts_and_ordering_bound": True},
        "independent_source_reload_equal": True, "patient_level_output_emitted": False,
        "states_or_inference_emitted": False,
    })
    _require(terminal.get("status") == "source_qualification_completed"
             and terminal.get("aggregate_sha256") == pins["source_aggregate"]
             and terminal.get("private_binding_sha256") == bindings["qualification_private_binding_sha256"]
             and pins["source_aggregate"] == bindings["qualification_aggregate_sha256"]
             and terminal.get("patient_level_output_emitted") is False
             and _is_hash(terminal.get("private_binding_sha256")))
    _require(completed.get("status") == "completed_exact_replay"
             and completed.get("aggregate_sha256") == pins["run_aggregate"]
             and _is_hash(completed.get("private_replay_receipt_sha256"))
             and completed.get("patient_level_output_emitted") is False)
    _require(accepted.get("status") == "saved_network_exact_replay_and_disclosure_schema_accepted"
             and accepted.get("mode") == "run"
             and accepted.get("admission_sha256") == pins["frozen_admission"]
             and accepted.get("source_aggregate_sha256") == pins["source_aggregate"]
             and accepted.get("network_aggregate_sha256") == pins["run_aggregate"]
             and accepted.get("private_binding_sha256") == terminal["private_binding_sha256"]
             and accepted.get("private_replay_receipt_sha256") == completed["private_replay_receipt_sha256"]
             and accepted.get("exact_source_reload") is True
             and accepted.get("live_source_or_model_accessed") is False
             and accepted.get("private_values_emitted") is False
             and records["run_aggregate"].get("endpoint_names") == frozen.get("endpoint_names"))
    return records


def _validate_admission(mode, requested):
    _require(ENABLED is True and requested is True and mode in ("run", "audit"))
    admission = _read_json(ADMISSION)
    _require(set(admission) == {"schema", "status", "main_review_token", "execution_gate",
                               "enabled_modes", "mode_approval", "contract_sha256",
                               "code_sha256", "parent_public_sha256"})
    _require(admission["schema"] == "bran-figure6-paired-network-admission-v1"
             and admission["status"] == "reviewed_frozen"
             and type(admission["main_review_token"]) is str and bool(admission["main_review_token"])
             and admission["execution_gate"] is True
             and admission["enabled_modes"] == ["run", "audit"]
             and admission["mode_approval"] == {"run": True, "audit": True}
             and admission["contract_sha256"] == _sha(CONTRACT)
             and admission["code_sha256"] == _code_hashes())
    parent = _parent_public(admission["parent_public_sha256"])
    return {"admission": admission, "admission_sha256": _sha(ADMISSION), "parent": parent}


def _load_module(name, path):
    specification = importlib.util.spec_from_file_location(name, path)
    _require(specification is not None and specification.loader is not None)
    module = importlib.util.module_from_spec(specification)
    sys.modules[name] = module
    specification.loader.exec_module(module)
    return module


def _stats():
    module = _load_module("bran_paired_network_pure_stats", CODE_PATHS["paired_stats"])
    _require(tuple(module.ROUTES) == ROUTES and tuple(module.PAIR_INDICES) == PAIR_INDICES)
    return module


@dataclass(repr=False)
class Reconstruction:
    aggregate: object
    point: object
    bootstrap: object
    names: object
    pair_indices: object
    routes: object
    private_analysis_sha256: str
    original_private_analysis_sha256: str
    provenance: object


def _authenticate_original_private(context):
    """At run time only, check the hash records of the original sealed private arrays."""
    parent = context["parent"]
    bindings = parent["frozen_admission"]["source_bindings"]
    old_private = ROOT / "private_artifacts" / "bran_figure6_network_attempt4"
    source_path = old_private / "source" / "binding.json"
    replay_path = old_private / "run" / "replay.json"
    _require(_sha(source_path) == parent["source_completed"]["private_binding_sha256"]
             and _sha(replay_path) == parent["run_completed"]["private_replay_receipt_sha256"]
             and stat.S_IMODE(_safe_file(source_path).st_mode) == 0o600
             and stat.S_IMODE(_safe_file(replay_path).st_mode) == 0o600)
    source = _read_json(source_path)
    replay = _read_json(replay_path)
    _require(type(source.get("hashes")) is dict and set(source["hashes"]) == _SOURCE_HASH_KEYS
             and all(_is_hash(value) for value in source["hashes"].values()))
    expected_source = {
        "schema": "bran-figure6-network-source-binding-v1", "status": "source_inputs_qualified",
        "hashes": source["hashes"], "source_receipt_sha256": bindings["paired_source_receipt_sha256"],
        "paired_public_receipt_sha256": bindings["paired_public_receipt_sha256"],
        "documentary_bindings_sha256": bindings["documentary_bindings_sha256"],
        "p1_protocol_sha256": bindings["r7_p1_protocol_sha256"],
        "source_mapping_receipts": {"age": bindings["age_mapping_receipt_sha256"],
                                    "clinical_fraction": bindings["clinical_fraction_receipt_sha256"],
                                    "site": bindings["site_mapping_receipt_sha256"]},
        "r7_fold0_checkpoint_sha256": bindings["r7_fold0_checkpoint_sha256"],
        "r7_fold0_transform_sha256": bindings["r7_fold0_transform_sha256"],
        "r7_v3_source_binding_sha256": bindings["r7_v3_source_binding_sha256"],
        "independent_source_reload_equal": True,
    }
    _require(source == expected_source
             and source["hashes"]["row_order"] == bindings["row_order_sha256"]
             and source["hashes"]["split_labels"] == bindings["development_split_sha256"]
             and source["hashes"]["endpoint_order"] == bindings["endpoint_order_sha256"]
             and source["hashes"]["transform0"] == bindings["r7_fold0_transform_sha256"]
             and parent["source_completed"]["qualification_commitments"] == {
                 **source["hashes"], "source_receipt_sha256": source["source_receipt_sha256"],
                 "source_mapping_receipts": source["source_mapping_receipts"],
                 "documentary_bindings_sha256": source["documentary_bindings_sha256"],
             })
    _require(set(replay) == {"schema", "source_binding_sha256", "private_analysis_sha256",
                            "private_replay_sha256", "r7_fold0_checkpoint_sha256",
                            "r7_fold0_transform_sha256", "route_state_replay_equal",
                            "analysis_replay_equal", "patient_level_output_emitted"}
             and replay["schema"] == "bran-figure6-network-private-replay-v1"
             and replay["source_binding_sha256"] == _sha(source_path)
             and _is_hash(replay["private_analysis_sha256"])
             and replay["private_analysis_sha256"] == replay["private_replay_sha256"]
             and replay["r7_fold0_checkpoint_sha256"] == bindings["r7_fold0_checkpoint_sha256"]
             and replay["r7_fold0_transform_sha256"] == bindings["r7_fold0_transform_sha256"]
             and replay["route_state_replay_equal"] is True
             and replay["analysis_replay_equal"] is True
             and replay["patient_level_output_emitted"] is False)
    return source, replay


def _authenticate_saved_original_replay(context):
    """During the audit, read only the original saved replay record."""
    parent = context["parent"]
    bindings = parent["frozen_admission"]["source_bindings"]
    path = ROOT / "private_artifacts" / "bran_figure6_network_attempt4" / "run" / "replay.json"
    _require(_sha(path) == parent["run_completed"]["private_replay_receipt_sha256"]
             and stat.S_IMODE(_safe_file(path).st_mode) == 0o600)
    replay = _read_json(path)
    _require(set(replay) == {"schema", "source_binding_sha256", "private_analysis_sha256",
                            "private_replay_sha256", "r7_fold0_checkpoint_sha256",
                            "r7_fold0_transform_sha256", "route_state_replay_equal",
                            "analysis_replay_equal", "patient_level_output_emitted"}
             and replay["schema"] == "bran-figure6-network-private-replay-v1"
             and replay["source_binding_sha256"] == parent["source_completed"]["private_binding_sha256"]
             and _is_hash(replay["private_analysis_sha256"])
             and replay["private_analysis_sha256"] == replay["private_replay_sha256"]
             and replay["r7_fold0_checkpoint_sha256"] == bindings["r7_fold0_checkpoint_sha256"]
             and replay["r7_fold0_transform_sha256"] == bindings["r7_fold0_transform_sha256"]
             and replay["route_state_replay_equal"] is True
             and replay["analysis_replay_equal"] is True
             and replay["patient_level_output_emitted"] is False)
    return replay["private_analysis_sha256"]


class ProductionBackend:
    def reconstruct(self, context):
        """Rebuild the inputs once through the unchanged upstream functions."""
        old = _load_module("bran_original_figure6_attempt4", CODE_PATHS["parent_runner"])
        old.ADMISSION = PARENT_PATHS["frozen_admission"]
        admission, bindings = old._validate_admission("run")
        _require(admission == context["parent"]["frozen_admission"])
        source, replay = _authenticate_original_private(context)
        _progress("run", "parent_authenticated")
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(2)
        landscape = _load_module("bran_original_condition_landscape", CODE_PATHS["landscape"])
        _require(tuple(landscape.ROUTES) == ROUTES
                 and tuple(landscape.PAIR_INDICES) == PAIR_INDICES
                 and landscape.BOOTSTRAP_DRAWS == 1000 and landscape.BOOTSTRAP_SEED == 20261021)
        _progress("run", "reconstructing")
        paired, arrays, names, levels, v3bind = old._verify_source_replay(source, bindings, admission)
        _, item = old._verify_r7_protocol(admission, bindings, paired, v3bind)
        routes = old._route_states(paired, item)
        result = landscape.analyze(old._analysis_inputs(arrays, routes), names, levels)
        return Reconstruction(
            aggregate=result.aggregate, point=result._private["point"],
            bootstrap=result._private["bootstrap"], names=names,
            pair_indices=landscape.PAIR_INDICES, routes=landscape.ROUTES,
            private_analysis_sha256=old._private_result_hash(result),
            original_private_analysis_sha256=replay["private_analysis_sha256"],
            provenance={"source_binding_sha256": context["parent"]["source_completed"]["private_binding_sha256"],
                        "parent_private_replay_receipt_sha256": context["parent"]["run_completed"]["private_replay_receipt_sha256"],
                        "parent_private_analysis_sha256": replay["private_analysis_sha256"]})


def _bindings(context):
    admission = context["admission"]
    return {"admission_sha256": context["admission_sha256"],
            "contract_sha256": admission["contract_sha256"],
            "code_sha256": admission["code_sha256"],
            "parent_public_sha256": admission["parent_public_sha256"],
            "source_bindings_sha256": _digest(context["parent"]["frozen_admission"]["source_bindings"])}


def _validate_arrays(point, bootstrap):
    import numpy as np
    _require(type(point) is np.ndarray and point.dtype == np.float64 and point.shape == (3, 325)
             and type(bootstrap) is np.ndarray and bootstrap.dtype == np.float64
             and bootstrap.shape == (1000, 3, 325))


def _summarize(point, bootstrap, names):
    _validate_arrays(point, bootstrap)
    value = _stats().summarize(point, bootstrap, PAIR_INDICES, names)
    _require(type(value) is dict and set(value) == {"schema", "endpoint_names", "routes", "contrast",
                                                 "declarations", "family", "pairs"}
             and value["schema"] == "bran-figure6-paired-network-summary-v1"
             and value["endpoint_names"] == list(names) and value["routes"] == list(ROUTES))
    _json_bytes(value)
    return value


def _validate_provenance(provenance, context):
    _require(type(provenance) is dict and set(provenance) == _PROVENANCE_KEYS
             and all(_is_hash(value) for value in provenance.values())
             and provenance["source_binding_sha256"] == context["parent"]["source_completed"]["private_binding_sha256"]
             and provenance["parent_private_replay_receipt_sha256"] == context["parent"]["run_completed"]["private_replay_receipt_sha256"])


def _save_private(point, bootstrap, provenance, context):
    import numpy as np
    parent = PRIVATE.parent
    if not parent.exists():
        parent.mkdir(mode=0o700)
    _require(parent.is_dir() and not parent.is_symlink())
    PRIVATE.mkdir(mode=0o700, exist_ok=False)
    os.chmod(PRIVATE, 0o700)
    archive = PRIVATE / "paired_arrays.npz"
    fd = os.open(archive, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb") as stream:
            fd = None
            np.savez_compressed(stream, point=point, bootstrap=bootstrap)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        if fd is not None:
            os.close(fd)
    receipt = {"schema": "bran-figure6-paired-private-provenance-v1", **_bindings(context),
               "parent_provenance": provenance, "private_archive_sha256": _sha(archive),
               "archive_fields": ["point", "bootstrap"], "point_shape": [3, 325],
               "bootstrap_shape": [1000, 3, 325], "dtype": "float64",
               "parent_aggregate_exact": True, "parent_whole_private_result_exact": True,
               "patient_rows_or_states_persisted": False}
    _write_json(PRIVATE / "provenance.json", receipt, private=True)
    return {"private_archive_sha256": _sha(archive),
            "private_provenance_sha256": _sha(PRIVATE / "provenance.json")}


def _run(context, backend):
    reconstructed = backend.reconstruct(context)
    _require(type(reconstructed) is Reconstruction
             and _json_bytes(reconstructed.aggregate) == _json_bytes(context["parent"]["run_aggregate"])
             and _is_hash(reconstructed.private_analysis_sha256)
             and reconstructed.private_analysis_sha256 == reconstructed.original_private_analysis_sha256
             and tuple(reconstructed.names) == tuple(context["parent"]["frozen_admission"]["endpoint_names"])
             and tuple(reconstructed.pair_indices) == PAIR_INDICES
             and tuple(reconstructed.routes) == ROUTES)
    _validate_provenance(reconstructed.provenance, context)
    _require(reconstructed.provenance["parent_private_analysis_sha256"] == reconstructed.private_analysis_sha256)
    _progress("run", "parent_reproduced")
    aggregate = _summarize(reconstructed.point, reconstructed.bootstrap, reconstructed.names)
    _progress("run", "paired_summary_ready")
    private_pins = _save_private(reconstructed.point, reconstructed.bootstrap,
                                 reconstructed.provenance, context)
    _progress("run", "archive_sealed")
    _write_json(OUT / "aggregate.json", aggregate)
    _progress("run", "completed")
    _write_terminal(OUT / "completed.json", {
        "schema": "bran-figure6-paired-network-completed-v1", "status": "completed_parent_exact_reconstruction",
        **_bindings(context), **private_pins, "aggregate_sha256": _sha(OUT / "aggregate.json"),
        "parent_aggregate_exact": True, "parent_whole_private_result_exact": True,
        "patient_level_output_emitted": False, "bootstrap_draw_output_emitted": False,
        "patient_rows_or_states_persisted": False,
    })


def _audit(context):
    """Read the new sealed arrays and their hash records without importing upstream modules."""
    completed = _read_json(OUT / "completed.json")
    expected_fields = {"schema", "status", "admission_sha256", "contract_sha256", "code_sha256",
                       "parent_public_sha256", "source_bindings_sha256", "private_archive_sha256",
                       "private_provenance_sha256", "aggregate_sha256", "parent_aggregate_exact",
                       "parent_whole_private_result_exact", "patient_level_output_emitted",
                       "bootstrap_draw_output_emitted", "patient_rows_or_states_persisted"}
    _require(set(completed) == expected_fields
             and completed["schema"] == "bran-figure6-paired-network-completed-v1"
             and completed["status"] == "completed_parent_exact_reconstruction"
             and all(completed.get(name) == value for name, value in _bindings(context).items())
             and completed["aggregate_sha256"] == _sha(OUT / "aggregate.json")
             and completed["parent_aggregate_exact"] is True
             and completed["parent_whole_private_result_exact"] is True
             and completed["patient_level_output_emitted"] is False
             and completed["bootstrap_draw_output_emitted"] is False
             and completed["patient_rows_or_states_persisted"] is False)
    _require(PRIVATE.is_dir() and not PRIVATE.is_symlink()
             and stat.S_IMODE(PRIVATE.stat().st_mode) == 0o700)
    archive, receipt_path = PRIVATE / "paired_arrays.npz", PRIVATE / "provenance.json"
    _require(stat.S_IMODE(_safe_file(archive).st_mode) == 0o600
             and stat.S_IMODE(_safe_file(receipt_path).st_mode) == 0o600
             and _sha(archive) == completed["private_archive_sha256"]
             and _sha(receipt_path) == completed["private_provenance_sha256"])
    receipt = _read_json(receipt_path)
    _validate_provenance(receipt.get("parent_provenance"), context)
    original_private_hash = _authenticate_saved_original_replay(context)
    _require(receipt["parent_provenance"]["parent_private_analysis_sha256"] == original_private_hash)
    expected_receipt = {
        "schema": "bran-figure6-paired-private-provenance-v1", **_bindings(context),
        "parent_provenance": receipt["parent_provenance"],
        "private_archive_sha256": completed["private_archive_sha256"],
        "archive_fields": ["point", "bootstrap"], "point_shape": [3, 325],
        "bootstrap_shape": [1000, 3, 325], "dtype": "float64", "parent_aggregate_exact": True,
        "parent_whole_private_result_exact": True, "patient_rows_or_states_persisted": False,
    }
    _require(receipt == expected_receipt)
    _progress("audit", "saved_bindings_authenticated")
    import numpy as np
    with np.load(archive, allow_pickle=False) as saved:
        _require(set(saved.files) == {"point", "bootstrap"})
        point, bootstrap = saved["point"], saved["bootstrap"]
    names = context["parent"]["frozen_admission"]["endpoint_names"]
    aggregate = _summarize(point, bootstrap, names)
    _require(_json_bytes(aggregate) == _json_bytes(_read_json(OUT / "aggregate.json")))
    _progress("audit", "saved_summary_recomputed")
    _progress("audit", "audit_completed")
    _write_terminal(OUT / "audit.json", {
        "schema": "bran-figure6-paired-network-saved-audit-v1", "status": "saved_summary_exactly_reproduced",
        **_bindings(context), "completed_sha256": _sha(OUT / "completed.json"),
        "aggregate_sha256": completed["aggregate_sha256"],
        "private_archive_sha256": completed["private_archive_sha256"],
        "private_provenance_sha256": completed["private_provenance_sha256"],
        "archive_fields_shapes_and_dtypes_verified": True, "aggregate_exact": True,
        "parent_provenance_bound": True, "live_source_or_model_accessed": False,
        "upstream_runner_imported": False, "patient_level_output_emitted": False,
        "bootstrap_draw_output_emitted": False,
    })


def _record_failure(mode, sites):
    path = OUT / ("failure.json" if mode == "run" else "audit_failure.json")
    try:
        terminal = OUT / ("completed.json" if mode == "run" else "audit.json")
        if terminal.exists() or terminal.is_symlink():
            return
        _write_json(path, {"schema": "bran-paired-network-failure-v1", "mode": mode,
                           **_closed("failed", sites)})
    except Exception:
        pass


def execute(mode, requested=False, backend=None):
    """Run one mode and return its status record. The real backend is the default.

    Another backend can be passed in for synthetic tests. There is no
    command-line option for it. A failed admission check or a busy lock
    creates no run or audit files.
    """
    claimed = False
    with quiet():
        try:
            context = _validate_admission(mode, requested)
            descriptor = os.open(LOCK, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(descriptor, "a+b") as lock:
                try:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return _closed("lock_busy")
                # Check the admission and parent hashes again after taking the
                # lock, in case they changed while waiting.
                _require(context == _validate_admission(mode, requested))
                if mode == "run":
                    OUT.mkdir(mode=0o700, exist_ok=False)
                    claimed = True
                    _progress("run", "admitted")
                    _run(context, ProductionBackend() if backend is None else backend)
                    return _closed("completed_parent_exact_reconstruction")
                _require(OUT.is_dir() and not OUT.is_symlink()
                         and not (OUT / "failure.json").exists()
                         and (OUT / "completed.json").is_file()
                         and not (OUT / "audit.json").exists()
                         and not (OUT / "audit_failure.json").exists())
                _write_json(OUT / "audit_started.json", {
                    "schema": "bran-paired-network-audit-claim-v1", "status": "audit_claimed",
                    "admission_sha256": context["admission_sha256"],
                    "patient_level_output_emitted": False,
                })
                claimed = True
                _progress("audit", "audit_admitted")
                _audit(context)
                return _closed("saved_summary_exactly_reproduced")
        except BaseException as error:
            sites = _code_sites(error)
            if claimed:
                _record_failure(mode, sites)
            return _closed("failed", sites)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Quiet admitted paired network follow-up")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-after-main-review", action="store_true")
    group.add_argument("--audit-saved", action="store_true")
    args = parser.parse_args(argv)
    mode = "run" if args.run_after_main_review else "audit"
    status = execute(mode, requested=True)
    print(json.dumps(status, sort_keys=True, allow_nan=False))
    return 2 if status["status"] == "lock_busy" else 1 if status["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
