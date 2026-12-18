"""Execute-mode backend for D2R, built on existing project loaders.

Called by ``run.py --execute`` while it holds the machine-wide heavy-job lock
and silences library output. This module does not print, log or write files.

Reused project modules, all imported read-only from the project root.
* AI-READI paired frame, folds and transforms.
  ``run_bran_r7_head_blocks_i1.authenticate`` and ``.sources`` (the same
  closure used by the A3 modality atlas), ``bran_september_push_io_v1.load_context``
  for site, device, image and study-group metadata in the same patient order.
* R7 fold-0 checkpoint. ``run_bran_community_retinal_c3.model_binding`` and
  ``run_bran_r7_clinical_s4.checkpoint`` (as in OB1 and C3), validated with
  ``bran_r7_fixed_state_p1._validate_r7`` against the paired fold-0 transform.
* Routes and typed age. ``bran_v5_state_routes.state_routes``,
  ``bran_multisource_outcomes_v2.original_age`` and ``age_scenario``,
  ``bran_broad_clinical_state_v1.infer`` (the NHANES clinical-only adapter,
  applied identically to AI-READI and NHANES).
* NHANES 2005 to 2008. ``run_bran_nhanes_v5_structure.authenticate_input`` and
  its ``INPUT`` cache, ``run_bran_nhanes_joint_labs_v1`` pins and salt.
* XPORT projection. ``bran_nhanes_source_reader_v1.iter_xport_projection`` and
  header checks ``bran_nhanes_header_extension_v1.HeaderOnlyXportReader`` with
  ``audit_bran_nhanes_subtype_headers_v1._header_types``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

import d2r_kernel as K
import d2r_nhanes as N
from d2r_pipeline import StageAData

ROOT = Path("$BRAN_WORKSPACE")
NHANES_0508_DIR = Path("$BRAN_DATA_HOME/nhanes-oculomics")
NHANES_0918_DIR = Path("$BRAN_DATA_HOME/nhanes-uv/raw")
MORTALITY_DIR = NHANES_0918_DIR / "mort"
OCULAR_ENDPOINTS = ("mhoccur_amd", "mhoccur_crt", "mhoccur_ded", "mhoccur_glc")
DEVICE_SLOTS = 5
ERROR = "d2r_real_backend_contract_failed"

PROJECT_MODULES = (
    "run_bran_multisource_retinal_features_v2", "run_bran_r7_head_blocks_i1", "run_bran_r7_fixed_state_p1",
    "bran_r7_fixed_state_p1", "run_bran_robust_clinical_r7", "bran_robust_clinical_r7",
    "audit_bran_robust_clinical_r7_v2", "bran_multisource_binding_v3", "bran_v5_state_routes",
    "bran_multisource_batches_v2", "bran_multisource_outcomes_v2", "bran_multisource_age_v2",
    "bran_broad_clinical_state_v1", "bran_nhanes_v5_state", "bran_september_push_io_v1",
    "run_bran_community_retinal_c3", "run_bran_r7_clinical_s4", "run_bran_nhanes_v5_structure",
    "run_bran_nhanes_joint_labs_v1", "bran_nhanes_source_reader_v1", "bran_nhanes_header_extension_v1",
    "audit_bran_nhanes_subtype_headers_v1", "bran_nhanes_v5_subtype_bridge_v1", "bran_nhanes_joint_labs_v1",
    "bran_nhanes_chemistry_binding_v1", "bran_clinical_semantics_v1", "bran_clinical_chemistry_semantics_v1",
    "bran_joint_lab_cache_v1", "bran_knhanes_input_kernel_v1", "bran_joint_lab_task_contract_v1",
    "bran_nhanes_v5_characterization", "bran_knhanes_survey_v1", "patient_atlas_disease_targets",
    "bran_multisource_data_v2", "bran_multisource_profiles_v3",
)


def require(ok: bool, code: str = ERROR) -> None:
    if not ok:
        raise K.ContractError(code)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def source_files() -> dict:
    """All new public source files, keyed by a stable label."""
    files = {}
    for cycle in ("D", "E"):
        files[f"demo_{cycle.lower()}"] = NHANES_0508_DIR / f"DEMO_{cycle}.xpt"
        files[f"smq_{cycle.lower()}"] = NHANES_0508_DIR / f"SMQ_{cycle}.xpt"
    for cycle, (label, _) in N.CYCLES_0918.items():
        for kind in ("DEMO", "CBC", "BIOPRO", "SMQ"):
            files[f"{kind.lower()}_{cycle.lower()}"] = NHANES_0918_DIR / label / f"{kind}_{cycle}.xpt"
    for label in ("2005_2006", "2007_2008", *(v[0].replace("-", "_") for v in N.CYCLES_0918.values())):
        files[f"mortality_{label}"] = MORTALITY_DIR / N.MORTALITY_FILE.format(label=label)
    return files


XPORT_COLUMNS = {
    "demo_d": N.COVARIATE_DEMO_COLUMNS, "demo_e": N.COVARIATE_DEMO_COLUMNS,
    "smq_d": N.SMQ_COLUMNS, "smq_e": N.SMQ_COLUMNS,
    **{f"demo_{c.lower()}": N.DEMO_COLUMNS for c in N.CYCLES_0918},
    **{f"cbc_{c.lower()}": N.CBC_COLUMNS for c in N.CYCLES_0918},
    **{f"biopro_{c.lower()}": N.BIOPRO_COLUMNS for c in N.CYCLES_0918},
    **{f"smq_{c.lower()}": N.SMQ_COLUMNS for c in N.CYCLES_0918},
}


class RealBackend:
    kind = "execute"

    def __init__(self, image_quality_mode: str):
        require(image_quality_mode in ("technical", "acquisition_proxy"), "d2r_image_quality_mode_invalid")
        self.image_quality_mode = image_quality_mode
        self.modules = {}
        self._models = None

    # Imports
    def import_modules(self) -> None:
        import importlib
        for name in PROJECT_MODULES:
            self.modules[name] = importlib.import_module(name)

    def code_closure(self) -> list:
        m = self.modules
        names = set()
        names |= set(self.i1_binding["code_sha256"])
        names |= set(self.model_binding["code_sha256"])
        names |= set(m["run_bran_nhanes_v5_structure"].CODE)
        names |= set(m["run_bran_community_retinal_c3"].OWNED_CODE) | set(m["run_bran_community_retinal_c3"].DEPS)
        for module in self.modules.values():
            path = Path(getattr(module, "__file__", "")).resolve()
            if path.parent == ROOT:
                names.add(path.name)
        return sorted(n for n in names if (ROOT / n).is_file())

    # Input file hashes and header checks
    def _header_check(self, label: str, path: Path) -> None:
        reader_cls = self.modules["bran_nhanes_header_extension_v1"].HeaderOnlyXportReader
        header_types = self.modules["audit_bran_nhanes_subtype_headers_v1"]._header_types
        with reader_cls(path) as reader:
            types = header_types(reader)
        for column in XPORT_COLUMNS[label]:
            require(types.get(column) == "numeric", "d2r_xport_header_missing_" + label + "_" + column)

    def authenticate(self) -> dict:
        m = self.modules
        self.i1_binding = m["run_bran_r7_head_blocks_i1"].authenticate()
        self.model_binding, self.model_receipt = m["run_bran_community_retinal_c3"].model_binding()
        entry = self.i1_binding["checkpoint_manifest"]["folds"][0]
        require(entry == self.model_binding["R7"] and entry["fold"] == 0, "d2r_fold0_checkpoint_binding_mismatch")
        self.cache_receipt = m["run_bran_nhanes_v5_structure"].authenticate_input()
        labs = m["run_bran_nhanes_joint_labs_v1"]
        lab_protocol = json.loads(labs.PROTOCOL.read_text())
        salt_pin = sha256_file(labs.SALT)
        require(salt_pin == lab_protocol["split_salt_sha256"], "d2r_salt_pin_mismatch")
        files = {}
        for label, path in source_files().items():
            require(path.is_file() and not path.is_symlink(), "d2r_source_file_missing_" + label)
            files[label] = {"path": str(path), "sha256": sha256_file(path)}
        for cycle in ("d", "e"):
            require(files[f"demo_{cycle}"]["sha256"] == lab_protocol["source_files"][f"demo_{cycle}"]["sha256"],
                    "d2r_demo_pin_mismatch_" + cycle)
        for label in XPORT_COLUMNS:
            self._header_check(label, Path(files[label]["path"]))
        self.files = files
        return {
            "i1_binding": self.i1_binding,
            "model_binding_checkpoint": self.model_binding["R7"],
            "model_receipt": self.model_receipt,
            "nhanes_2005_2008_cache_receipt": self.cache_receipt,
            "salt_sha256": salt_pin,
            "source_files": files,
            "image_quality_mode": self.image_quality_mode,
            "real_data_used": True,
        }

    def post_authenticate(self) -> dict:
        m = self.modules
        require(m["run_bran_r7_head_blocks_i1"].authenticate() == self.i1_binding, "d2r_post_i1_changed")
        b, r = m["run_bran_community_retinal_c3"].model_binding()
        require(b == self.model_binding and r == self.model_receipt, "d2r_post_model_changed")
        require(m["run_bran_nhanes_v5_structure"].authenticate_input() == self.cache_receipt, "d2r_post_cache_changed")
        for label, item in self.files.items():
            require(sha256_file(Path(item["path"])) == item["sha256"], "d2r_post_source_changed_" + label)
        labs = m["run_bran_nhanes_joint_labs_v1"]
        return {
            "i1_binding": self.i1_binding,
            "model_binding_checkpoint": self.model_binding["R7"],
            "model_receipt": self.model_receipt,
            "nhanes_2005_2008_cache_receipt": self.cache_receipt,
            "salt_sha256": sha256_file(labs.SALT),
            "source_files": self.files,
            "image_quality_mode": self.image_quality_mode,
            "real_data_used": True,
        }

    # Model
    def _load_model(self, paired):
        m = self.modules
        from bran_clinical_semantics_v1 import CBC_FIELDS
        model, transform = m["run_bran_r7_clinical_s4"].checkpoint("R7", self.model_binding)
        slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
        before, pin, grads = m["bran_r7_fixed_state_p1"]._validate_r7(model, transform, 0, slots,
                                                                       paired.transforms[0])
        require(m["bran_multisource_batches_v2"].transform_hash(transform)
                == self.model_binding["R7"]["binding"]["transform_sha256"], "d2r_transform_pin_mismatch")
        return model, transform, (before, pin, grads)

    def _unchanged(self, model, transform, snapshot) -> None:
        before, pin, grads = snapshot
        require(self.modules["bran_r7_fixed_state_p1"]._role_unchanged(before, pin, grads, model, transform),
                "d2r_model_changed_during_inference")

    def _aireadi_states(self, model, transform, paired) -> dict:
        import torch
        m = self.modules
        tensor = m["bran_multisource_batches_v2"].tensor
        outcomes = m["bran_multisource_outcomes_v2"]
        state_routes = m["bran_v5_state_routes"].state_routes
        broad = m["bran_broad_clinical_state_v1"]
        names = tuple(paired.names)
        fields19 = [f for f in N.FIELDS if f not in K.DEFERRED_FIELDS]
        mask19 = np.zeros(59, bool)
        mask19[[names.index(f) for f in fields19]] = True
        cm19 = np.asarray(paired.cm, bool) & mask19[None, :]
        # Same call pattern as the A3 atlas, with only the 19 non-deferred fields visible.
        c, cm = transform.clinical(paired.c, cm19)
        r, rm = transform.retinal(paired.r, paired.rm)
        age = outcomes.original_age(paired)
        args = (tensor(c), tensor(cm, torch.bool), tensor(r), tensor(rm, torch.bool))
        routes = state_routes(model, *args, age, transform.age_mean, transform.age_scale)
        age_unknown = outcomes.age_scenario(age, "age_unknown")
        routes_af = state_routes(model, *args, age_unknown, transform.age_mean, transform.age_scale)
        idx21 = [names.index(f) for f in N.FIELDS]
        obs21 = np.asarray(paired.cm, bool)[:, idx21].copy()
        obs21[:, [N.FIELDS.index(f) for f in K.DEFERRED_FIELDS]] = False
        values21 = np.where(obs21, np.asarray(paired.c, np.float64)[:, idx21], np.nan)
        n = len(values21)
        nan = np.full(n, np.nan)
        blood = broad.infer(values21, obs21, np.asarray(paired.age_value, np.float64), nan.copy(), nan.copy(),
                            np.asarray(paired.age_kind, np.int64), model=model, transform=transform,
                            expected_transform_sha256=self.model_binding["R7"]["binding"]["transform_sha256"],
                            batch_size=256)
        clinical_route = routes.states["clinical"].detach().cpu().numpy()
        require(np.array_equal(blood.available, routes.available["clinical"].detach().cpu().numpy()),
                "d2r_blood_route_availability_mismatch")
        require(np.allclose(blood.state, clinical_route, atol=1e-5, rtol=0),
                "d2r_blood_route_adapter_mismatch")
        return {
            "blood": np.asarray(blood.state, np.float64), "blood_available": np.asarray(blood.available, bool),
            "eye": routes.states["retinal"].detach().cpu().numpy().astype(np.float64),
            "eye_available": routes.available["retinal"].detach().cpu().numpy(),
            "blood_agefree": routes_af.states["clinical"].detach().cpu().numpy().astype(np.float64),
            "blood_agefree_available": routes_af.available["clinical"].detach().cpu().numpy(),
            "eye_agefree": routes_af.states["retinal"].detach().cpu().numpy().astype(np.float64),
            "eye_agefree_available": routes_af.available["retinal"].detach().cpu().numpy(),
            "values21": values21, "observed21": obs21,
        }

    # Stage A
    def stage_a(self, log) -> StageAData:
        m = self.modules
        from bran_knhanes_input_kernel_v1 import CANONICAL_NAMES
        from patient_atlas_disease_targets import TARGET_COLUMNS
        log.progress("stage_a_sources", "loading authenticated paired frame")
        bound = m["run_bran_r7_head_blocks_i1"].sources(self.i1_binding)
        paired = bound.paired
        m["bran_r7_fixed_state_p1"].validate_evaluation_inputs(paired, lambda *a: None)
        require(tuple(paired.names) == tuple(CANONICAL_NAMES), "d2r_paired_registry_order_changed")
        folds = np.asarray(paired.folds)
        n = len(folds)
        log.progress("stage_a_sources", "loading authenticated cohort metadata")
        ctx, folds_ctx, c0, cm0, eligible, _, rm0, _, names0 = m["bran_september_push_io_v1"].load_context()
        require(np.array_equal(np.asarray(folds_ctx, np.int64), folds.astype(np.int64)), "d2r_context_fold_mismatch")
        require(tuple(names0) == tuple(paired.names), "d2r_context_names_mismatch")
        require(np.array_equal(np.asarray(cm0, bool), np.asarray(paired.cm, bool)), "d2r_context_mask_mismatch")
        require(np.array_equal(np.asarray(c0)[np.asarray(cm0, bool)],
                               np.asarray(paired.c)[np.asarray(paired.cm, bool)]), "d2r_context_value_mismatch")
        raw = ctx["raw_cohort"]
        require(len(raw.patient_ids) == n, "d2r_context_cohort_size")
        eye_mask = np.asarray(raw.eye_observed_mask, bool)
        require(np.array_equal(np.asarray(rm0, bool), np.asarray(paired.rm, bool)),
                "d2r_context_retina_presence_mismatch")
        # Image metadata (device, laterality) come from the cohort image table.
        # Every analyzed participant must have at least one image row there.
        metadata_presence_matches = bool(np.array_equal(eye_mask.any(axis=1), np.asarray(paired.rm, bool)))
        targets = ctx["fold_targets"]
        require(tuple(targets.columns) == tuple(TARGET_COLUMNS), "d2r_targets_schema")
        jd, jm = TARGET_COLUMNS.index("any_dysglycemia"), TARGET_COLUMNS.index("any_dm")
        require(bool(targets.observed_mask[:, jd].all() and targets.observed_mask[:, jm].all()),
                "d2r_study_group_unobserved")
        dys = targets.values[:, jd].astype(np.int64)
        dm = targets.values[:, jm].astype(np.int64)
        require(np.isin(dys, (0, 1)).all() and np.isin(dm, (0, 1)).all() and np.all(dm <= dys),
                "d2r_study_group_inconsistent")
        study_group = dys + dm

        log.progress("stage_a_inference", "fold 0 checkpoint")
        model, transform, snap = self._load_model(paired)
        first = self._aireadi_states(model, transform, paired)
        self._unchanged(model, transform, snap)
        replay_model, replay_transform, replay_snap = self._load_model(paired)
        require(replay_model is not model, "d2r_replay_model_identity")
        second = self._aireadi_states(replay_model, replay_transform, paired)
        self._unchanged(replay_model, replay_transform, replay_snap)
        for key in first:
            require(np.array_equal(first[key], second[key], equal_nan=True), "d2r_stage_a_replay_mismatch_" + key)
        self._models = ((model, transform, snap), (replay_model, replay_transform, replay_snap))
        del second

        heldout = folds == 0
        both = heldout & first["blood_available"] & first["eye_available"]
        both_af = both & first["blood_agefree_available"] & first["eye_agefree_available"]
        require(np.array_equal(both, both_af), "d2r_agefree_availability_differs")
        age_kind = np.asarray(paired.age_kind)
        require(bool(np.all(age_kind[both] == 0)), "d2r_aireadi_age_not_reported")
        age = np.asarray(paired.age_value, np.float64)[both]
        site = np.asarray([str(s) for s in raw.site_ids])[both]
        dev = np.asarray(raw.eye_device_ids)[both]
        mask = eye_mask[both]
        require(dev.max() < DEVICE_SLOTS and dev.min() >= 0, "d2r_device_codes_out_of_range")
        counts = mask.sum(axis=1)
        require(np.all(counts > 0), "d2r_eye_image_metadata_missing_for_analysed_participant")
        composition = np.stack([((dev == d) & mask).sum(axis=1) / counts for d in range(DEVICE_SLOTS)], axis=1)
        quality = np.asarray(raw.eye_quality, np.float64)[both]
        quality_values = quality[mask]
        if self.image_quality_mode == "technical":
            # The cohort table stores a placeholder of 1.0 for every observed
            # image. No technical quality cache is bound to this paired frame,
            # so the technical adjustment stops with an error.
            require(np.ptp(quality_values) > 0, "d2r_image_quality_technical_score_unbound")
            qcols = [np.where(mask, quality, 0).sum(axis=1) / counts]
            qnames = ["mean_technical_quality"]
        else:
            laterality = np.asarray(raw.eye_laterality_ids)[both]
            bilateral = (((laterality == 0) & mask).any(axis=1) & ((laterality == 1) & mask).any(axis=1))
            qcols = [np.log1p(counts.astype(np.float64)), bilateral.astype(np.float64)]
            qnames = ["log1p_image_count", "bilateral_coverage"]
        extra = np.column_stack([composition[:, 1:], *qcols])
        extra_names = tuple([f"device_share_{d}" for d in range(1, DEVICE_SLOTS)] + qnames)
        endpoint_names = tuple(paired.endpoint_names)
        ocular = [endpoint_names.index(e) for e in OCULAR_ENDPOINTS]
        labels = np.asarray(paired.labels)[both][:, ocular]
        labelmask = np.asarray(paired.labelmask, bool)[both][:, ocular]
        eye_disease = ((labels == 1) & labelmask).any(axis=1)
        logv, obs = K.log_labs(first["values21"][both], first["observed21"][both], N.FIELDS)
        support = {
            "aireadi_paired_participants_floor20": K.floor20(n),
            "fold0_heldout_floor20": K.floor20(heldout.sum()),
            "fold0_both_routes_available_floor20": K.floor20(both.sum()),
            "image_quality_mode": self.image_quality_mode,
            "study_group_levels": "0 healthy, 1 prediabetes lifestyle controlled, 2 oral or insulin treated",
            "retina_presence_matches_image_metadata": metadata_presence_matches,
        }
        data = StageAData(
            blood=first["blood"][both][:, K.BLOOD_INDEX], eye=first["eye"][both][:, K.EYE_INDEX],
            blood_agefree=first["blood_agefree"][both][:, K.BLOOD_INDEX],
            eye_agefree=first["eye_agefree"][both][:, K.EYE_INDEX],
            age=age, site=site, eye_extra=extra, eye_extra_names=extra_names,
            study_group=study_group[both], eye_disease=eye_disease, raw_log=logv, raw_observed=obs,
            support=support)
        del first, bound, paired, ctx
        return data

    # Stage B
    def _rows(self, label: str):
        reader = self.modules["bran_nhanes_source_reader_v1"].iter_xport_projection
        return list(reader(Path(self.files[label]["path"]), XPORT_COLUMNS[label], max_rows=2_000_000))

    def nhanes_frames(self, log) -> dict:
        m = self.modules
        source = m["run_bran_nhanes_v5_structure"]
        require(source.authenticate_input() == self.cache_receipt, "d2r_cache_changed")
        log.progress("stage_b_inputs_outcome_free", "2005 to 2008 cache")
        with np.load(source.INPUT, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        demo = {"D": self._rows("demo_d"), "E": self._rows("demo_e")}
        smq = {"D": self._rows("smq_d"), "E": self._rows("smq_e")}
        salt = m["run_bran_nhanes_joint_labs_v1"].SALT.read_bytes()
        require(hashlib.sha256(salt).hexdigest() == self.files_salt_pin(), "d2r_salt_changed")
        frames = {"nhanes_2005_2008": N.build_frame_0508(arrays, demo, smq, salt)}
        del arrays, demo, smq, salt
        builds = []
        for cycle in N.CYCLES_0918:
            log.progress("stage_b_inputs_outcome_free", "cycle " + cycle)
            c = cycle.lower()
            builds.append(N.build_cycle_0918(cycle, self._rows("demo_" + c), self._rows("cbc_" + c),
                                             self._rows("biopro_" + c), self._rows("smq_" + c),
                                             n_cycles=len(N.CYCLES_0918)))
        frames["nhanes_2009_2018"] = N.pack_cohort_0918(builds)
        return frames

    def files_salt_pin(self) -> str:
        labs = self.modules["run_bran_nhanes_joint_labs_v1"]
        return json.loads(labs.PROTOCOL.read_text())["split_salt_sha256"]

    def nhanes_states(self, frames, log) -> dict:
        require(self._models is not None, "d2r_models_not_loaded")
        broad = self.modules["bran_broad_clinical_state_v1"]
        pin = self.model_binding["R7"]["binding"]["transform_sha256"]
        out = {}
        for name, frame in frames.items():
            # Only people who can enter the age 40 and older domain are encoded.
            rows = frame.age_eligible & (frame.weight > 0)
            require(int(rows.sum()) >= 200, "d2r_stage_b_candidate_rows_too_few_" + name)
            results = []
            for model, transform, snap in self._models:
                log.progress("stage_b_state_inference", name)
                value = broad.infer(frame.values21[rows], frame.observed21[rows], frame.age_value[rows],
                                    frame.age_lower[rows], frame.age_upper[rows], frame.age_kind[rows],
                                    model=model, transform=transform, expected_transform_sha256=pin,
                                    batch_size=256)
                self._unchanged(model, transform, snap)
                state = np.zeros((frame.n, K.STATE_WIDTH), np.float32)
                available = np.zeros(frame.n, bool)
                state[rows] = np.asarray(value.state)
                available[rows] = np.asarray(value.available, bool)
                results.append((state, available))
            require(np.array_equal(results[0][0], results[1][0])
                    and np.array_equal(results[0][1], results[1][1]), "d2r_stage_b_replay_mismatch_" + name)
            out[name] = results[0]
        return out

    def mortality(self, frames) -> dict:
        tables = {}
        for label in ("2005_2006", "2007_2008", *(v[0].replace("-", "_") for v in N.CYCLES_0918.values())):
            path = Path(self.files[f"mortality_{label}"]["path"])
            require(sha256_file(path) == self.files[f"mortality_{label}"]["sha256"], "d2r_mortality_changed")
            tables[label] = N.parse_mortality_file(path)
        out = {
            "nhanes_2005_2008": N.link_mortality(frames["nhanes_2005_2008"],
                                                 {0: tables["2005_2006"], 1: tables["2007_2008"]}),
            "nhanes_2009_2018": N.link_mortality(
                frames["nhanes_2009_2018"],
                {i: tables[v[0].replace("-", "_")] for i, v in enumerate(N.CYCLES_0918.values())}),
        }
        return out
