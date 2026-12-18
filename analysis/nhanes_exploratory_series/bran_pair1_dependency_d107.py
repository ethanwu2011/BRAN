"""Rebuild the original D2R pair one (fixed blood and eye axes) on AI-READI data for D107.

authenticate_metadata checks the saved D2R run, the earlier paired-binding and joint-lab
records and the code hashes. It reads no source data or model weights. prepare also
hashes the eight AI-READI source files and the robust clinical fold 0 checkpoint, infers
blood and eye states twice from separately loaded copies of the model, requires the two
to agree, and rebuilds the fixed pair from the saved D2R parameters. The caller holds
the shared lock. The module has no command line and writes no files.

Public API
    authenticate_metadata() returns an opaque PrivateBinding.
    prepare(binding=None) returns an opaque PrivateDependency with fixed_pair,
    model, transform, pair_digest and a receipt that holds hashes and flags only.
    safe_receipt returns a JSON-ready copy of that receipt.
    same_private compares two reconstructed dependencies in full.

The D107 runner hashes the files in CODE, keeps the receipt, and calls prepare a second
time to check that a fresh preparation gives the same result.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np

import bran_bronchodilator_state_d93 as pair

ROOT = Path(__file__).resolve().parent
ERROR = "bran_pair1_dependency_d107_failed"
CONTRACT = "BRAN_CLINICAL_DISCOVERY_2026-10-06/D107_SOURCE_AND_EFFECT_CONTRACT.txt"
CONTRACT_SHA256 = "793d74fc3701d2a80f37ad2d5802d760e4464afd70f9d8705b8b394ee73b1ed3"
D2R = "BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis"
D2R_PROTOCOL_SHA256 = "d728769bf78b53b542ba32d4929817992f0a4ccf3a2e640121b9f444853ebcfe"
D2R_AGGREGATE_SHA256 = "aad5fd29c523460868ab39bff7aa7ffbce33d6e1391be9e0d8ddcdfa205bc8b4"
BRAN_SHA256 = "267732c405aa60cf8bf0c383590980d860672353da83c3ea881212a1dabcb88b"
RAW_SHA256 = "2c604b7b52a2056080b25057fc394200296c3b1a41b9b405fb2358ee225b64ef"
EXTERNAL_PROTOCOL_SHA256 = "88f4d929bc037a3febe7f158ab87f0fd17108a814d8918f057e0c6fef8e7a3b0"
LEGACY_PINS = {
    "BRAN_JOINT_LAB_COMPARISON_PROTOCOL_V1.json": "8a1d8e483478a636d607c439e51eaf265eb26b240df353e45e865bc850877297",
    "BRAN_JOINT_LAB_COMPARISON_V1/aggregate.json": "e3f1abd7d3f76805ebc82b7d0c5ab4222e95a550f9b7d7f15750069602644370",
    "BRAN_JOINT_LAB_COMPARISON_AUDIT_V1/audit.json": "9d4fff543f136f5fd26dce051a88f1652475cc144315fe28cff0274c79e62434",
}
AI_SOURCE_PATHS = {
    "participants_tsv": ("dataset_root", "participants.tsv"),
    "participants_json": ("dataset_root", "participants.json"),
    "measurement_csv": ("dataset_root", "clinical_data/measurement.csv"),
    "observation_csv": ("dataset_root", "clinical_data/observation.csv"),
    "visit_occurrence_csv": ("dataset_root", "clinical_data/visit_occurrence.csv"),
    "retinal_manifest_tsv": ("dataset_root", "retinal_photography/manifest.tsv"),
    "eye_embedding_npy": ("clinical_project_root", "data/local_emb/aireadi_emb_ours.npy"),
    "eye_embedding_metadata_parquet": ("clinical_project_root", "data/aireadi_emb_ours_meta.parquet"),
}
# Local code used here. The D2R code hashes saved in its protocol are checked separately.
CODE = ("bran_pair1_dependency_d107.py", "test_bran_pair1_dependency_d107.py", CONTRACT,
        "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_stage_a.py",
        "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_paths.py",
        "BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/f6x_kernel.py",
        "bran_bronchodilator_state_d93.py", "run_bran_external_cbc_comparison_v1.py",
        "run_patient_atlas_v6_2_expanded_endpoint_evaluation.py", "patient_atlas_real_data.py",
        "patient_atlas_prospective_policy.py", "patient_atlas_disease_targets.py",
        "patient_atlas_disease_folds.py", "patient_atlas_v6_2_expanded_endpoint_evaluation.py",
        "patient_atlas_v6_2_expanded_endpoint_atlas_support_materializer.py",
        "run_bran_anchor_ablation_v2.py", "run_bran_overnight_diagnostic_v1.py",
        "run_bran_robust_clinical_r7.py", "bran_robust_clinical_r7.py",
        "run_bran_multisource_fit_v3.py", "bran_multisource_native_transform_v3.py",
        "bran_multisource_data_v2.py", "bran_multisource_batches_v2.py",
        "bran_multisource_outcomes_v2.py", "bran_multisource_age_v2.py",
        "bran_r7_fixed_state_p1.py", "bran_v5_state_routes.py",
        "bran_broad_clinical_state_v1.py", "bran_nhanes_v5_state.py",
        "bran_joint_lab_task_contract_v1.py", "bran_clinical_semantics_v1.py",
        "bran_knhanes_input_kernel_v1.py")


def require(ok):
    if not bool(ok):
        raise ValueError(ERROR) from None


def _hex(value):
    return type(value) is str and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _regular(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1)


def _sha(path):
    _regular(path)
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _read(path, expected=None):
    _regular(path)
    require(path.stat().st_size <= 16_000_000)
    before = _sha(path)
    require(expected is None or before == expected)
    def unique(pairs):
        out = {}
        for key, value in pairs:
            require(key not in out)
            out[key] = value
        return out
    value = json.loads(path.read_text(), object_pairs_hook=unique,
                       parse_constant=lambda unused: require(False))
    require(type(value) is dict and _sha(path) == before)
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def _freeze(value):
    if type(value) is dict:
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if type(value) is list:
        return tuple(_freeze(v) for v in value)
    return value


def _plain(value):
    if isinstance(value, (dict, MappingProxyType)):
        return {k: _plain(v) for k, v in value.items()}
    if type(value) is tuple:
        return [_plain(v) for v in value]
    return value


def _code_path(name):
    require(type(name) is str and name and not Path(name).is_absolute()
            and Path(name).as_posix() == name and ".." not in Path(name).parts
            and "." not in Path(name).parts)
    path = ROOT / name
    require(path.resolve().is_relative_to(ROOT.resolve()))
    _regular(path)
    return path


@dataclass(frozen=True, repr=False)
class PrivateBinding:
    metadata: object
    receipt: object

    def __repr__(self):
        return "<PrivateD107PairBinding>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


@dataclass(frozen=True, repr=False)
class PrivateDependency:
    fixed_pair: object
    model: object
    transform: object
    pair_digest: str
    receipt: object

    def __repr__(self):
        return "<PrivateD107PairDependency>"

    def __reduce__(self):
        raise TypeError(ERROR) from None

    def __reduce_ex__(self, protocol):
        raise TypeError(ERROR) from None


def safe_receipt(value):
    require(type(value) in (PrivateBinding, PrivateDependency))
    return _plain(value.receipt)


def authenticate_metadata():
    """Check the saved records and code hashes and return a PrivateBinding.

    Source data and model weights are not read.
    """
    try:
        return _authenticate_metadata()
    except Exception:
        raise ValueError(ERROR) from None


def _authenticate_metadata():
    require(_sha(_code_path(CONTRACT)) == CONTRACT_SHA256)
    folder = ROOT / D2R / "EXECUTE_ATTEMPT3"
    require(not any((folder / name).exists() for name in ("failure.json", "rejected_completed.json")))
    p = _read(folder / "protocol.json", D2R_PROTOCOL_SHA256)
    a = _read(folder / "aggregate.json", D2R_AGGREGATE_SHA256)
    require(p["status"] == "frozen_before_any_computation" and p["mode"] == "execute"
            and a["status"] == "completed" and a["mode"] == "execute"
            and a["protocol_sha256"] == D2R_PROTOCOL_SHA256)
    stage = a["result"]["stage_a"]
    require(stage["frozen_direction_sha256"] == BRAN_SHA256
            and a["result"]["frozen_direction_sha256_before_outcomes"] == BRAN_SHA256
            and stage["raw_comparator_direction_sha256"] == RAW_SHA256)
    historical = p["authentication_receipt"]
    mode = historical["image_quality_mode"]
    require(mode in ("technical", "acquisition_proxy") and stage["support"]["image_quality_mode"] == mode)
    i1 = historical["i1_binding"]
    sources = i1["source_binding"]
    entry = historical["model_binding_checkpoint"]
    require(entry == i1["checkpoint_manifest"]["folds"][0]
            and entry == historical["model_receipt"]["checkpoint"]
            and entry["fold"] == entry["binding"]["fold"] == 0
            and entry["binding"]["role"] == "R"
            and entry["binding"]["training_recipe"] == "robust_clinical_r7"
            and _hex(entry["checkpoint_sha256"])
            and entry["binding"]["transform_sha256"] == sources["transform_sha256"][0])
    code = {}
    for name, pin in p["code_sha256"].items():
        require(_hex(pin))
        relative = name[8:] if name.startswith("project/") else D2R + "/" + name
        require(_sha(_code_path(relative)) == pin)
        code[relative] = pin
    code.update({name: _sha(_code_path(name)) for name in CODE})

    # Rebuild the earlier source record from the saved JSON files. Its own validator is
    # not called because it would also hash unrelated source caches and old checkpoints.
    for name, pin in LEGACY_PINS.items():
        require(_sha(_code_path(name)) == pin)
    jp = _read(ROOT / "BRAN_JOINT_LAB_COMPARISON_PROTOCOL_V1.json")
    jm_path = ROOT / "BRAN_JOINT_LAB_COMPARISON_V1/manifest.json"
    jm = _read(jm_path)
    ja = _read(ROOT / "BRAN_JOINT_LAB_COMPARISON_AUDIT_V1/audit.json")
    require(jm["aggregate_sha256"] == LEGACY_PINS["BRAN_JOINT_LAB_COMPARISON_V1/aggregate.json"]
            and jm["checkpoint_sha256"] == ja["checkpoint_sha256"]
            and not (ROOT / "BRAN_JOINT_LAB_COMPARISON_V1/failure.json").exists())
    old = _read(ROOT / "BRAN_EXTERNAL_CBC_COMPARISON_PROTOCOL_V1.json", EXTERNAL_PROTOCOL_SHA256)
    require(jp["prior_protocol_sha256"] == EXTERNAL_PROTOCOL_SHA256
            and jp["paired_authentication"] == old["authentication"]
            and jp["endpoint_names"] == old["endpoint_names"])
    legacy = {"pins": LEGACY_PINS, "manifest_sha256": _sha(jm_path),
              "checkpoint_sha256": jm["checkpoint_sha256"],
              "authentication": jp["paired_authentication"], "endpoint_names": jp["endpoint_names"]}
    apin = sources["artifact_pins"]["aireadi"]
    require(apin["attempt"] == "BRAN_MULTISOURCE_PAIRED_BINDING_V2_ATTEMPT1")
    pf = ROOT / apin["attempt"]
    require(not (pf / "failure.json").exists())
    pa = _read(pf / "aggregate.json", apin["aggregate_sha256"])
    pm = _read(pf / "manifest.json")
    require(pm == {"aggregate_sha256": apin["aggregate_sha256"], "patient_level_output_emitted": False}
            and pa["schema"] == "bran-multisource-paired-binding-v2"
            and pa["status"] == "paired_source_and_five_fold_transforms_authenticated"
            and pa["code_sha256"] == apin["code_sha256"]
            and pa["source_receipt_sha256"] == _digest(legacy)
            and pa["outer_fold_sha256"] == sources["outer_fold_sha256"] == old["authentication"]["outer_fold_sha256"]
            and pa["inner_fold_sha256"] == sources["inner_fold_sha256"] == old["authentication"]["inner_fold_sha256"])
    for name, pin in pa["code_sha256"].items():
        require(_hex(pin) and _sha(_code_path(name)) == pin)
        code[name] = pin
    policy_path = ROOT / "PATIENT_ATLAS_SOURCE_POLICY.json"
    policy_pin = pa["retinal_binding"]["source_policy_sha256"]
    policy = _read(policy_path, policy_pin)
    require(policy["schema_version"] == "patient-atlas-source-policy-v1"
            and policy["scope"] == "exploratory_train_validation_only"
            and set(policy["source_hashes"]) == set(AI_SOURCE_PATHS)
            and all(_hex(pin) for pin in policy["source_hashes"].values())
            and set(old["data_roots"]) == {"dataset_root", "clinical_project_root"}
            and all(type(v) is str and Path(v).is_absolute() for v in old["data_roots"].values()))
    metadata_pins = {**LEGACY_PINS,
        "BRAN_EXTERNAL_CBC_COMPARISON_PROTOCOL_V1.json": EXTERNAL_PROTOCOL_SHA256,
        str(jm_path.relative_to(ROOT)): _sha(jm_path),
        str((pf / "aggregate.json").relative_to(ROOT)): apin["aggregate_sha256"],
        str((pf / "manifest.json").relative_to(ROOT)): _sha(pf / "manifest.json"),
        "PATIENT_ATLAS_SOURCE_POLICY.json": policy_pin}
    metadata = {"parameters": p["parameters"], "mode": mode, "context_protocol": old,
                "checkpoint": entry, "source_hashes": policy["source_hashes"]}
    receipt = {"schema": "bran-pair1-dependency-d107-v1", "contract_sha256": CONTRACT_SHA256,
               "d2r_protocol_sha256": D2R_PROTOCOL_SHA256, "d2r_aggregate_sha256": D2R_AGGREGATE_SHA256,
               "bran_direction_sha256": BRAN_SHA256, "raw_direction_sha256": RAW_SHA256,
               "checkpoint_sha256": entry["checkpoint_sha256"],
               "checkpoint_binding_sha256": _digest(entry["binding"]),
               "transform_sha256": entry["binding"]["transform_sha256"],
               "source_metadata_sha256": metadata_pins, "code_sha256": code,
               "original_ai_source_sha256": policy["source_hashes"],
               "source_root_binding_sha256": _digest(old["data_roots"]),
               "patient_content_emitted": False, "historical_effects_executed": False}
    return PrivateBinding(_freeze(metadata), _freeze(receipt))


def _verify_live_inputs(binding):
    metadata = _plain(binding.metadata)
    roots = metadata["context_protocol"]["data_roots"]
    for label, (root_key, relative) in AI_SOURCE_PATHS.items():
        path = Path(roots[root_key]) / relative
        require(path.resolve().is_relative_to(Path(roots[root_key]).resolve())
                and _sha(path) == metadata["source_hashes"][label])
    checkpoint = ROOT / "private_artifacts/bran_robust_clinical_r7_fit_attempt1/fold0_R.pt"
    require(checkpoint.stat().st_mode & 0o777 == 0o600
            and _sha(checkpoint) == metadata["checkpoint"]["checkpoint_sha256"])


def _load_context(binding):
    # Only the context loader of the external CBC comparison is used. Its validators,
    # external pool loader, fit_and_score and run or audit functions are not called.
    from run_bran_external_cbc_comparison_v1 import context
    from run_bran_anchor_ablation_v2 import _actual_arrays, ELIGIBLE_CONTINUOUS_INDICES
    ctx, folds = context(_plain(binding.metadata)["context_protocol"])
    c, cm, eligible, r, rm, names = _actual_arrays(ROOT, ctx)
    eligible = eligible.copy()
    eligible[:, 48:] = False
    require(np.array_equal(eligible, np.broadcast_to(eligible[0], eligible.shape))
            and tuple(np.flatnonzero(eligible[0, :48])) == ELIGIBLE_CONTINUOUS_INDICES)
    age = np.asarray(ctx["raw_cohort"].ages, np.float64)
    kinds = np.where(np.isfinite(age) & (age >= 0), 0, 3).astype(np.int64)
    paired = SimpleNamespace(c=c, cm=cm, r=r, rm=rm, names=tuple(names), folds=np.asarray(folds, np.int64),
                             age_value=age, age_kind=kinds, eligible_indices=tuple(np.flatnonzero(eligible[0])))
    return ctx, paired, eligible


def _load_model(binding, paired, eligible):
    import run_bran_robust_clinical_r7 as r7
    from run_bran_overnight_diagnostic_v1 import FoldTransform
    from bran_multisource_native_transform_v3 import inherit_native_transform
    from bran_r7_fixed_state_p1 import _validate_r7
    from bran_clinical_semantics_v1 import CBC_FIELDS
    entry = _plain(binding.metadata)["checkpoint"]
    path = ROOT / "private_artifacts/bran_robust_clinical_r7_fit_attempt1/fold0_R.pt"
    model, transform = r7.load_checkpoint(path, entry["checkpoint_sha256"], entry["binding"])
    native = FoldTransform(paired.c, paired.cm, eligible, paired.r, paired.rm,
                           paired.age_value, np.flatnonzero(paired.folds != 0))
    inherited = inherit_native_transform(native, paired.eligible_indices, paired.folds, 0)
    slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
    snapshot = _validate_r7(model, transform, 0, slots, inherited)
    return model, transform, snapshot


def _unchanged(model, transform, snapshot):
    from bran_r7_fixed_state_p1 import _role_unchanged
    require(_role_unchanged(*snapshot, model, transform))


def _infer_ai(paired, model, transform):
    import torch
    from bran_multisource_batches_v2 import tensor
    from bran_multisource_outcomes_v2 import original_age, age_scenario
    from bran_v5_state_routes import state_routes
    from bran_multisource_batches_v2 import transform_hash
    from bran_broad_clinical_state_v1 import infer
    mask = np.zeros(59, bool)
    mask[[paired.names.index(f) for f in pair.d2r.BLOOD_FIELDS]] = True
    cm19 = np.asarray(paired.cm, bool) & mask[None, :]
    c, cm = transform.clinical(paired.c, cm19)
    r, rm = transform.retinal(paired.r, paired.rm)
    age = original_age(paired)
    args = (tensor(c), tensor(cm, torch.bool), tensor(r), tensor(rm, torch.bool))
    routes = state_routes(model, *args, age, transform.age_mean, transform.age_scale)
    af = state_routes(model, *args, age_scenario(age, "age_unknown"), transform.age_mean, transform.age_scale)
    idx = [paired.names.index(f) for f in pair.FIELDS]
    observed = np.asarray(paired.cm, bool)[:, idx].copy()
    observed[:, [pair.FIELDS.index(f) for f in pair.d2r.DEFERRED_FIELDS]] = False
    values = np.where(observed, np.asarray(paired.c, np.float64)[:, idx], np.nan)
    nan = np.full(len(values), np.nan)
    blood = infer(values, observed, np.asarray(paired.age_value, np.float64), nan.copy(), nan.copy(),
                  np.asarray(paired.age_kind, np.int64), model, transform, transform_hash(transform), batch_size=256)
    require(np.array_equal(blood.available, routes.available["clinical"].detach().cpu().numpy())
            and np.allclose(blood.state, routes.states["clinical"].detach().cpu().numpy(), atol=1e-5, rtol=0))
    return {"blood": np.asarray(blood.state, np.float64), "blood_available": np.asarray(blood.available, bool),
            "eye": routes.states["retinal"].detach().cpu().numpy().astype(np.float64),
            "eye_available": routes.available["retinal"].detach().cpu().numpy(),
            "blood_agefree": af.states["clinical"].detach().cpu().numpy().astype(np.float64),
            "blood_agefree_available": af.available["clinical"].detach().cpu().numpy(),
            "eye_agefree": af.states["retinal"].detach().cpu().numpy().astype(np.float64),
            "eye_agefree_available": af.available["retinal"].detach().cpu().numpy(),
            "values21": values, "observed21": observed}


def _assemble_stage(ctx, paired, states, mode):
    from patient_atlas_disease_targets import TARGET_COLUMNS
    from bran_knhanes_input_kernel_v1 import CANONICAL_NAMES
    raw = ctx["raw_cohort"]
    require(tuple(paired.names) == tuple(CANONICAL_NAMES))
    targets = ctx["fold_targets"]
    require(tuple(targets.columns) == tuple(TARGET_COLUMNS))
    jd, jm = TARGET_COLUMNS.index("any_dysglycemia"), TARGET_COLUMNS.index("any_dm")
    require(bool(targets.observed_mask[:, jd].all() and targets.observed_mask[:, jm].all()))
    dys, dm = targets.values[:, jd].astype(np.int64), targets.values[:, jm].astype(np.int64)
    require(np.isin(dys, (0, 1)).all() and np.isin(dm, (0, 1)).all() and np.all(dm <= dys))
    both = (paired.folds == 0) & states["blood_available"] & states["eye_available"]
    require(np.array_equal(both, both & states["blood_agefree_available"] & states["eye_agefree_available"])
            and np.all(paired.age_kind[both] == 0))
    mask = np.asarray(raw.eye_observed_mask, bool)[both]
    require(np.array_equal(np.asarray(raw.eye_observed_mask, bool).any(1), paired.rm))
    dev = np.asarray(raw.eye_device_ids)[both]
    require(dev.max() < 5 and dev.min() >= 0)
    count = mask.sum(1)
    require(np.all(count > 0))
    composition = np.stack([((dev == d) & mask).sum(1) / count for d in range(5)], axis=1)
    quality = np.asarray(raw.eye_quality, np.float64)[both]
    if mode == "technical":
        require(np.ptp(quality[mask]) > 0)
        qcols, qnames = [np.where(mask, quality, 0).sum(1) / count], ["mean_technical_quality"]
    else:
        require(mode == "acquisition_proxy")
        laterality = np.asarray(raw.eye_laterality_ids)[both]
        bilateral = (((laterality == 0) & mask).any(1) & ((laterality == 1) & mask).any(1))
        qcols, qnames = [np.log1p(count.astype(np.float64)), bilateral.astype(np.float64)], ["log1p_image_count", "bilateral_coverage"]
    ocular = ("mhoccur_amd", "mhoccur_crt", "mhoccur_ded", "mhoccur_glc")
    disease = np.column_stack([(np.asarray(ctx["labels_by_source"][key]) == 1)
                              & np.asarray(ctx["observed_by_source"][key], bool) for key in ocular]).any(1)
    logv, obs = pair.d2r.log_labs(states["values21"][both], states["observed21"][both], pair.FIELDS)
    return pair.pipeline.StageAData(
        blood=states["blood"][both][:, pair.d2r.BLOOD_INDEX], eye=states["eye"][both][:, pair.d2r.EYE_INDEX],
        blood_agefree=states["blood_agefree"][both][:, pair.d2r.BLOOD_INDEX],
        eye_agefree=states["eye_agefree"][both][:, pair.d2r.EYE_INDEX],
        age=np.asarray(paired.age_value, np.float64)[both], site=np.asarray([str(s) for s in raw.site_ids])[both],
        eye_extra=np.column_stack([composition[:, 1:], *qcols]),
        eye_extra_names=tuple([f"device_share_{d}" for d in range(1, 5)] + qnames),
        study_group=(dys + dm)[both], eye_disease=disease[both], raw_log=logv, raw_observed=obs,
        support={"image_quality_mode": mode})


def pair_digest(fixed):
    """Return a SHA-256 over all fitted parameters of the pair, not the arrays."""
    require(type(fixed) is pair.PrivateFixedPair)
    h = hashlib.sha256(b"D107-original-D2R-pair-one-v1")
    def array(value):
        a = np.ascontiguousarray(np.asarray(value, dtype=np.float64))
        require(np.isfinite(a).all())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    for axis in (fixed.axes.frozen[0], fixed.axes.raw_frozen[0]):
        require(axis.sign in (-1, 1) and axis.reference_sd > 0)
        h.update(_digest({"site_levels": [str(x) for x in axis.site_levels], "sign": axis.sign,
                          "direction_sha256": axis.sha256}).encode())
        for key in ("bx", "mx", "wx", "site_mean_dummies"):
            array(getattr(axis, key))
        array([axis.reference_sd, axis.reference_q01, axis.reference_q99, axis.reference_iqr])
    require(np.all(fixed.axes.scaler.scale > 0))
    array(fixed.axes.scaler.center)
    array(fixed.axes.scaler.scale)
    array([fixed.bran_reference_sd, fixed.raw_reference_sd])
    return h.hexdigest()


def prepare(binding=None):
    """Prepare the pair once from the AI-READI data.

    Call only while holding the shared lock.
    """
    try:
        before = authenticate_metadata()
        if binding is not None:
            require(type(binding) is PrivateBinding and _plain(binding.receipt) == _plain(before.receipt)
                    and _plain(binding.metadata) == _plain(before.metadata))
        binding = before
        _verify_live_inputs(binding)
        ctx, paired, eligible = _load_context(binding)
        from bran_knhanes_input_kernel_v1 import CANONICAL_NAMES
        require(tuple(paired.names) == tuple(CANONICAL_NAMES))
        model, transform, snap = _load_model(binding, paired, eligible)
        first = _infer_ai(paired, model, transform)
        _unchanged(model, transform, snap)
        replay_model, replay_transform, replay_snap = _load_model(binding, paired, eligible)
        require(replay_model is not model)
        second = _infer_ai(paired, replay_model, replay_transform)
        _unchanged(replay_model, replay_transform, replay_snap)
        require(first.keys() == second.keys() and all(np.array_equal(first[k], second[k], equal_nan=True) for k in first))
        del second, replay_model, replay_transform
        metadata = _plain(binding.metadata)
        stage = _assemble_stage(ctx, paired, first, metadata["mode"])
        fixed = pair.reconstruct_pair(stage, metadata["parameters"], BRAN_SHA256, RAW_SHA256)
        require(fixed.frozen_sha256 == BRAN_SHA256 and fixed.raw_sha256 == RAW_SHA256)
        digest = pair_digest(fixed)
        del ctx, paired, eligible, first, stage
        _verify_live_inputs(binding)
        after = authenticate_metadata()
        require(_plain(after.receipt) == _plain(binding.receipt) and _plain(after.metadata) == metadata)
        _unchanged(model, transform, snap)
        receipt = {**_plain(binding.receipt), "pair_parameters_sha256": digest, "ai_state_replay_exact": True}
        return PrivateDependency(fixed, model, transform, digest, _freeze(receipt))
    except Exception:
        raise ValueError(ERROR) from None


def same_private(left, right):
    if type(left) is not PrivateDependency or type(right) is not PrivateDependency:
        return False
    try:
        from bran_multisource_batches_v2 import transform_hash
        import torch
        a, b = left.model.state_dict(), right.model.state_dict()
        return (left.pair_digest == right.pair_digest == pair_digest(left.fixed_pair) == pair_digest(right.fixed_pair)
                and _plain(left.receipt) == _plain(right.receipt)
                and transform_hash(left.transform) == transform_hash(right.transform)
                and a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a))
    except Exception:
        return False
