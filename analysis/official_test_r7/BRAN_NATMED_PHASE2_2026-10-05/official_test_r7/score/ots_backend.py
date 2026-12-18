"""Real backend for the official-test scoring of BRAN R7.

Used by run_score.py in rehearsal or execute mode while it holds the shared
heavy-job lock. This module does not print rows or write files. Arrays stay in
memory and the run returns aggregates only.

Two modes run the same code paths. Only the choice of target identities and
a few extra rehearsal comparisons differ.

rehearsal  Development fold 1 people play the test cohort. They pass through
           the test-path loaders, all five fold models, the five-fold
           ensemble, the comparator refits of every fold and label decoding,
           exactly as official test people do. The official test split is
           never selected. The fold 1 outputs for them must reproduce the
           sealed held-out values.
execute    The official test people are scored by all five fold models.

In both modes development fold 0 people are carried along as a separate check
cohort through the test-path loaders, the fold 0 model and label decoding,
every fold model is checked against its own sealed held-out values, and the
foundation model re-extraction is checked on development people before any
target input is decoded.

Sealed code is imported unchanged. Three runtime wrappers are installed for
the development phase only and removed afterwards. Two memoize the AI-READI
source loaders so they load once, and one records the arrays that the F1
adapter aligns. None of them changes a value.

The foundation model agreement checks store their observed values per model in
self.diagnostics before they pass or fail, so a technical failure record shows
which model missed which tolerance and by how much.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import ots_inputs as I
import ots_kernel as K
import ots_protocol as P

ROOT = Path("$BRAN_WORKSPACE")
OVERNIGHT = ROOT / "BRAN_OVERNIGHT_2026-10-01"
PUSH = ROOT / "BRAN_NATMED_PUSH_2026-10-02"
NVF = OVERNIGHT / "native_vs_fm"
TUNED = OVERNIGHT / "tuned_benchmark"
EBC = OVERNIGHT / "eye_blood_completion"
D2R = OVERNIGHT / "discovery_retina_taught_axis"
F4 = PUSH / "fig4_low_hb_clinical_use"
SCORE = Path(__file__).resolve().parent
NAMED_FM_PROTOCOL = "BRAN_NAMED_FM_PROTOCOL_V1_ATTEMPT2.json"
SEALED_FILES = {
    "eye_blood_completion_aggregate": (EBC / "EXECUTE_ATTEMPT1" / "aggregate.json",
                                       P.SEALED["eye_blood_completion"]["aggregate_sha256"]),
    "d2r_attempt3_aggregate": (D2R / "EXECUTE_ATTEMPT3" / "aggregate.json", P.SEALED["d2r_attempt3"]["aggregate_sha256"]),
    "fig4_aggregate": (F4 / "EXECUTE_ATTEMPT1" / "aggregate.json", P.SEALED["fig4"]["aggregate_sha256"]),
    "native_vs_fm_aggregate": (NVF / "runs" / "execute_attempt3" / "aggregate.json",
                               P.SEALED["native_vs_fm"]["aggregate_sha256"]),
}
D2R_PROTOCOL = D2R / "EXECUTE_ATTEMPT3" / "protocol.json"
FM_CHECK_PEOPLE = 40
TOL_NATIVE = P.TOLERANCES["native_probabilities_check_cohort_max_abs"]
TOL_CBC = P.TOLERANCES["blood_count_contexts_check_cohort_max_abs_g_dl"]
TOL_STATE = P.TOLERANCES["red_cell_axis_states_check_cohort_max_abs"]
TOL_SCORE = P.TOLERANCES["red_cell_axis_scores_check_cohort_max_abs"]
TOL_COMPARATOR = P.TOLERANCES["comparator_probabilities_heldout_rows_max_abs"]
TOL_COMPARATOR_REHEARSAL_OTHER = P.TOLERANCES["comparator_probabilities_rehearsal_recomputed_inputs_max_abs"]
TOL_FM_RELATIVE = P.TOLERANCES["fm_reextraction_max_abs_difference_relative_to_max_abs_value"]
TOL_FM_COSINE = P.TOLERANCES["fm_reextraction_min_cosine"]
ROUTES = ("both", "clinical", "retinal")


class BackendContractError(ValueError):
    """Raised when a check fails. The message is a fixed code."""


def require(ok, code: str) -> None:
    if not ok:
        raise BackendContractError(code)


def require_endpoint_order(names) -> tuple:
    """The endpoint names equal the protocol order, with separate codes for a set and an order difference.

    The backend builds every endpoint column in this order, the native heads,
    the comparator refits and the decoded labels alike, and the kernel refuses
    any other order. Groups are matched by name.
    """
    names = tuple(names)
    problem = P.endpoint_order_problem(names)
    require(problem is None, problem or "endpoint_order_unchecked")
    return names


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False, default=str))


def canonical_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False,
                                    default=str).encode()).hexdigest()


def install_paths() -> None:
    """Put the sealed analysis folders on the import path. The scoring folder stays first."""
    for path in (str(ROOT), str(TUNED), str(NVF)):
        if path not in sys.path:
            sys.path.insert(0, path)
    import nvf_paths
    nvf_paths.install()
    for path in (str(EBC), str(D2R), str(F4)):
        if path not in sys.path:
            sys.path.append(path)
    if str(SCORE) in sys.path:
        sys.path.remove(str(SCORE))
    sys.path.insert(0, str(SCORE))


class Memo:
    """Return the first result on every later call. Values are not changed."""

    def __init__(self, real):
        self.real = real
        self.calls = 0
        self.value = None

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            self.value = self.real(*args, **kwargs)
        return self.value


class Recorder:
    def __init__(self, real):
        self.real = real
        self.value = None

    def __call__(self, *args, **kwargs):
        result = self.real(*args, **kwargs)
        if self.value is None:
            self.value = result
        return result


class ChannelAdapter:
    """The .line interface the sealed adapter runner expects, and the D2R log interface."""

    def __init__(self, log):
        self.log = log

    def line(self, text: str) -> None:
        self.log(text.replace("progress ", "", 1))

    def progress(self, phase, detail="") -> None:
        self.log(f"{phase} {detail}".strip())

    def __call__(self, phase, detail="") -> None:
        self.progress(phase, detail)


def _max_abs(a, b, rows=None) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if rows is not None:
        a, b = a[rows], b[rows]
    if a.size == 0:
        return 0.0
    require(a.shape == b.shape, "comparison_shape_mismatch")
    require(np.array_equal(np.isfinite(a), np.isfinite(b)), "comparison_finiteness_mismatch")
    finite = np.isfinite(a)
    return float(np.max(np.abs(a[finite] - b[finite]))) if finite.any() else 0.0


def fm_agreement(new: np.ndarray, cache: np.ndarray, rows: np.ndarray) -> dict:
    """Agreement of re-extracted and sealed cached features on the given rows.

    The relative difference is the largest absolute difference over every row
    and column, divided by the largest absolute cached value floored at one.
    The cosine is taken per row and its minimum is reported.

    A row that is exactly zero in both arrays agrees exactly. It enters the
    relative difference with zero and is left out of the cosine minimum,
    because the cosine of two zero vectors is undefined. The sealed Labrador
    function returns an exact zero vector for a person with no blood value
    visible under the input mask, so such rows occur in every Labrador
    comparison and would fail it if scored as cosine zero. A row that is zero
    in one array only keeps cosine zero and fails. A comparison without any
    row that is nonzero in both arrays fails.
    """
    new, cache = np.asarray(new, np.float64)[rows], np.asarray(cache, np.float64)[rows]
    require(new.shape == cache.shape and new.ndim == 2 and len(new) > 0, "fm_comparison_shape_invalid")
    require(bool(np.isfinite(new).all() and np.isfinite(cache).all()), "fm_comparison_nonfinite")
    scale = max(1.0, float(np.max(np.abs(cache))))
    diff = float(np.max(np.abs(new - cache))) / scale
    zero_new = ~np.any(new != 0.0, axis=1)
    zero_cache = ~np.any(cache != 0.0, axis=1)
    directed = ~(zero_new & zero_cache)
    norms = np.linalg.norm(new, axis=1) * np.linalg.norm(cache, axis=1)
    cosines = np.sum(new * cache, axis=1) / np.where(norms > 0, norms, 1.0)
    cosine = float(np.min(cosines[directed])) if directed.any() else None
    return {"max_abs_difference_relative": diff, "min_cosine": cosine,
            "rows_zero_in_both": bool((zero_new & zero_cache).any()),
            "rows_zero_in_one_only": bool((zero_new ^ zero_cache).any()),
            "within_tolerance": bool(cosine is not None and diff <= TOL_FM_RELATIVE and cosine >= TOL_FM_COSINE)}


def fm_receipt(agreement: dict) -> dict:
    """Aggregate scalars per model for the run record and for a failure record. No row-level value."""
    out = {}
    for model, value in agreement.items():
        cosine = value["min_cosine"]
        out[model] = {"max_abs_difference_relative": float(f"{value['max_abs_difference_relative']:.3g}"),
                      "min_cosine": None if cosine is None else round(cosine, 7),
                      "rows_zero_in_both": bool(value["rows_zero_in_both"]),
                      "rows_zero_in_one_only": bool(value["rows_zero_in_one_only"]),
                      "within_tolerance": bool(value["within_tolerance"])}
    return out


class RealBackend:
    name = "real_r7_aireadi"

    def __init__(self, mode: str):
        require(mode in ("rehearsal", "execute"), "backend_mode_invalid")
        self.mode = mode
        self.inputs_decoded = False
        self.labels_decoded = False
        self.refs = None
        self.dev = None
        self.target = None
        # Observed values of the tolerance checks, recorded before each check decides. run_score copies
        # them into a technical failure record after checking that they are aggregate scalars only.
        self.diagnostics = {}

    # Preflight
    def preflight(self) -> str | None:
        """Stat paths only. Nothing is opened on the external volume."""
        try:
            install_paths()
            import run_native_vs_fm as nvf_run
        except Exception:  # noqa: BLE001
            return "sealed_lane_import_failed"
        reason = nvf_run.external_preflight()
        if reason is not None:
            return reason
        try:
            roots = json.loads((ROOT / NAMED_FM_PROTOCOL).read_text())["data_roots"]
        except Exception:  # noqa: BLE001
            return "named_fm_protocol_unreadable"
        if not (Path(roots["dataset_root"]) / "participants.tsv").is_file():
            return "dataset_root_unavailable"
        if not Path(roots["clinical_project_root"]).joinpath(*I.EYE_EMBEDDING).is_file():
            return "eye_embedding_unavailable"
        for label, (path, _pin) in SEALED_FILES.items():
            if not path.is_file():
                return f"sealed_reference_missing_{label}"
        return None

    # References
    def authenticate(self) -> dict:
        install_paths()
        import bran_information_matched_fm_v2 as bench
        import bran_named_fm_experiment_v1_attempt2 as named
        import ebc_backend
        import run_bran_community_retinal_c3 as c3
        import run_bran_r7_head_blocks_i1 as i1
        import run_bran_r7_information_matched_f1_attempt2 as retry
        import run_native_vs_fm as nvf_run
        fp, fa, f1_pins = nvf_run.f1_reference(retry)
        # The sealed F1 binding fixes the column order. Checked here so a mismatch stops before any source load.
        require_endpoint_order(fp["source_binding"]["endpoint_names"])
        tuned = nvf_run.tuned_reference()
        a3 = nvf_run.a3_reference()
        require(tuned["f1_reference"] == f1_pins, "tuned_f1_reference_mismatch")
        sealed = {}
        for label, (path, pin) in SEALED_FILES.items():
            sealed[label] = sha256_file(path)
            require(sealed[label] == pin, f"sealed_reference_changed_{label}")
        i1_binding = i1.authenticate()
        ebc = ebc_backend.RealBackend()
        ebc_binding = ebc.authenticate()
        model_binding, model_receipt = c3.model_binding()
        require(i1_binding["checkpoint_manifest"]["folds"][0] == model_binding["R7"], "d2r_fold0_binding_mismatch")
        # The named FM protocol, its code closure and every model file are checked by hash. The
        # interpreter binding of the September extraction is not required to match, because the
        # re-extraction check on development check people tests the outputs directly.
        named_protocol = named.validate_protocol(ROOT, check_external=False)
        named.authenticate_artifacts(named_protocol["artifacts"])
        d2r_protocol = json.loads(D2R_PROTOCOL.read_text())
        self.refs = {"fp": fp, "tuned": tuned, "a3": a3, "i1_binding": i1_binding, "ebc": ebc,
                     "ebc_binding": ebc_binding, "model_binding": model_binding, "model_receipt": model_receipt,
                     "named": named_protocol, "d2r_parameters": d2r_protocol["parameters"]["stage_a"]}
        return canonical({
            "f1": f1_pins, "tuned": tuned["pins"], "a3": a3["pins"], "sealed_files": sealed,
            "i1_binding_sha256": canonical_sha(i1_binding), "model_binding_sha256": canonical_sha(model_binding),
            "named_fm_protocol_sha256": sha256_file(ROOT / NAMED_FM_PROTOCOL),
            "d2r_protocol_sha256": sha256_file(D2R_PROTOCOL), "binding_digest": bench.canonical_sha256(f1_pins),
            "data_roots": named_protocol["data_roots"]})

    def post_authenticate(self) -> dict:
        require(self.dev is not None, "post_authentication_before_development")
        self.dev["f1_recheck"]()
        refs = self.refs
        value = self.authenticate()
        self.refs = {**refs, **self.refs}
        return value

    # Development
    def development(self, log) -> dict:
        install_paths()
        import bran_information_matched_fm_v2 as bench
        import bran_multisource_binding_v3 as binding_v3
        import bran_september_push_io_v1 as io
        import nvf_kernel
        import nvf_native
        import run_bran_r7_information_matched_f1 as f1
        import run_native_vs_fm as nvf_run
        import tb_kernel as kernel
        from bran_clinical_semantics_v1 import CBC_FIELDS
        refs = self.refs
        require(refs is not None, "development_before_authentication")
        channel = ChannelAdapter(log)
        sources_memo = Memo(binding_v3.load_bound_sources)
        context_memo = Memo(io.load_context)
        aligned = Recorder(f1.bridge._aligned)
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(binding_v3, "load_bound_sources", sources_memo))
            stack.enter_context(patch.object(io, "load_context", context_memo))
            stack.enter_context(patch.object(f1.bridge, "_aligned", aligned))
            (binding, context, provenance, recheck, counts_fn, base), capture = nvf_run.run_adapter(f1, channel)
            require(binding == refs["fp"]["source_binding"] and provenance == refs["fp"]["provenance"],
                    "f1_binding_mismatch")
            require(bench.canonical_sha256(binding) == refs["tuned"]["source_binding_sha256"], "tuned_binding_mismatch")
            bench.validate_runtime_context(context, binding)
            names = require_endpoint_order(binding["endpoint_names"])
            route_predictions = nvf_native.finalize(capture, context, binding)
            capture.calls.clear()
            native_replay = nvf_native.replay_a3(route_predictions, context, binding, refs["a3"]["report"])
            log("a3_native_replay_exact")

            def show(event):
                if event.get("stage") in ("logistic_outer",):
                    log(f"tuned_refit fold {event.get('fold')} arm {event.get('arm')} {event.get('done')} of {event.get('total')}")

            logistic = nvf_kernel.fit_logistic_subset(context, binding, P.LOGISTIC_ARMS, kernel.PRODUCTION, show)
            counts = counts_fn(context["folds"], draws=bench.BOOTSTRAP_DRAWS, seed=bench.BOOTSTRAP_SEED)
            tuned_replay = nvf_kernel.replay_tuned(logistic, context, binding, counts, base.fold_weighted_auc,
                                                   base._weighted_auc_draws, refs["tuned"]["results"], kernel.PRODUCTION)
            log("tuned_replay_exact")
            require(aligned.value is not None, "aligned_arrays_not_recorded")
            _, folds, c0, cm0, eligible, r0, rm, ages, _labels, _observed = aligned.value
            folds = np.asarray(folds)
            require(np.array_equal(folds, np.asarray(context["folds"])), "fold_order_mismatch")
            ctx, folds_ctx, c0_ctx, cm0_ctx, elig_ctx, r0_ctx, rm_ctx, ages_ctx, names_ctx = io.load_context()
            require(np.array_equal(np.asarray(folds_ctx), folds) and np.array_equal(cm0_ctx, cm0)
                    and np.array_equal(np.asarray(c0_ctx)[cm0], np.asarray(c0)[cm0]) and np.array_equal(rm_ctx, rm)
                    and np.array_equal(np.asarray(r0_ctx)[rm], np.asarray(r0)[rm])
                    and np.array_equal(np.asarray(ages_ctx), np.asarray(ages))
                    and np.array_equal(np.asarray(elig_ctx), np.asarray(eligible)), "development_context_mismatch")
            raw = ctx["raw_cohort"]
            ids = [str(x) for x in raw.patient_ids]
            require(len(ids) == len(folds) == len(set(ids)) and set(raw.split_labels) <= {"train", "val"},
                    "development_identity_contract")
            sites = np.asarray([str(s) for s in raw.site_ids])
            bound = binding_v3.load_bound_sources()
            paired = bound.paired
            require(np.array_equal(np.asarray(paired.folds), folds) and tuple(paired.endpoint_names) == names,
                    "bound_source_alignment_mismatch")
            slots = tuple(paired.names.index(field) for field in CBC_FIELDS)
            transforms0 = {k: base.FoldTransform(c0, cm0, eligible, r0, rm, ages, np.flatnonzero(folds != k))
                           for k in range(5)}
            require(set(P.PCA_ARMS) == set(nvf_kernel.FM_PCA_ARMS)
                    and (P.PCA_TOP, P.PCA_DIM) == tuple(kernel.PRODUCTION.pca_dims)
                    and all(I.pca_arm_parts(arm) == (base_name, P.PCA_DIM)
                            for arm, base_name in zip(P.PCA_ARMS, P.FM_VARIANTS)), "pca_arm_registry_differs")
            # The PCA population and training rows of nvf_kernel._fit_logistic for each outer fold.
            population = np.logical_or.reduce([np.asarray(context["matched_support"][e], bool) for e in names])
            fm_dev, lab_dev = None, None
            projections = {}
            for k in range(5):
                d = context["design_factory"](k)
                blocks = kernel.extract_blocks(d, kernel.PRODUCTION, len(folds))
                fm_k = {b: np.asarray(blocks["reps"][b]) for b in P.FM_VARIANTS}
                lab_k = np.asarray(blocks["reps"]["labrador"])
                if fm_dev is None:
                    fm_dev, lab_dev = fm_k, lab_k
                else:
                    require(all(np.array_equal(fm_dev[b], fm_k[b]) for b in P.FM_VARIANTS)
                            and np.array_equal(lab_dev, lab_k), "fm_cache_differs_between_folds")
                train_rows = population & (folds != k)
                sealed_pcs = nvf_kernel.pca_subset(blocks, train_rows, kernel.PRODUCTION, P.FM_VARIANTS)
                projections[k] = {b: I.fit_pca_projection(blocks["reps"][b], train_rows, P.PCA_TOP)
                                  for b in P.FM_VARIANTS}
                dev_pcs = {b: I.apply_pca_projection(projections[k][b], blocks["reps"][b]) for b in P.FM_VARIANTS}
                require(all(np.array_equal(dev_pcs[b], sealed_pcs[b]) for b in P.FM_VARIANTS),
                        "pca_projection_replica_differs")
                states = {"both": np.asarray(d["bran_combined_state"]), "retinal": np.asarray(d["bran_retinal_state"])}
                replica = I.designs(f1, transforms0[k], c0, cm0, eligible, r0, rm, ages, fm_k, lab_k, states,
                                    P.LOGISTIC_ARMS, pca=dev_pcs)
                for arm in P.LOGISTIC_ARMS:
                    expected = (kernel.arm_matrix(arm, {}, blocks, sealed_pcs, kernel.PRODUCTION)
                                if arm in P.PCA_ARMS else d[arm])
                    require(np.array_equal(np.asarray(replica[arm], float), np.asarray(expected, float)),
                            "design_replica_differs_from_f1")
                del d, blocks, replica, sealed_pcs, dev_pcs
            log("design_replica_exact")
            ebc_part = self._ebc_development(paired, slots, log)
            d2r_part = self._d2r_development(log)
        self.dev = {
            "f1": f1, "kernel": kernel, "context": context, "binding": binding, "names": names, "folds": folds,
            "ids": ids, "sites": sites, "c0": np.asarray(c0), "cm0": np.asarray(cm0, bool),
            "eligible": np.asarray(eligible, bool), "r0": np.asarray(r0), "rm": np.asarray(rm, bool),
            "ages": np.asarray(ages, np.float64), "route_predictions": route_predictions, "logistic": logistic,
            "transforms0": transforms0, "fm_dev": fm_dev, "lab_dev": lab_dev, "paired": paired, "slots": slots,
            "f1_recheck": recheck, "support_mask": None, "pca": projections, **ebc_part, **d2r_part,
        }
        receipt = {"a3_native_replay": {"status": native_replay["status"], "macro_auroc": native_replay["macro_auroc"]},
                   "tuned_replay": {"status": tuned_replay["status"], "arms": tuned_replay["arms"],
                                    "macro_auroc": tuned_replay["macro_auroc"]},
                   "design_replica": "exact_for_every_fold_and_arm",
                   "pca_projection_replica": "exact_for_every_fold_and_foundation_model",
                   "source_loads": {"bound_sources_calls": sources_memo.calls, "context_calls": context_memo.calls},
                   "hb_replay": ebc_part["hb_receipt"], "d2r_replay": d2r_part["d2r_receipt"]}
        # Both modes. The rehearsal runs every development check that the execute run runs.
        receipt["fm_reextraction_check"] = self._fm_development_check(log)
        log("development_complete")
        return canonical(receipt)

    def _ebc_development(self, paired, slots, log) -> dict:
        import ebc_kernel as ebc
        import f4_kernel as f4
        provider = self.refs["ebc"].provider(self.refs["ebc_binding"])
        predictions, _age7, _retina, checks = ebc.native_contexts(paired, provider)
        cohort = ebc.cohort_arrays(paired)
        rows = cohort.cohort & cohort.rm
        truth = cohort.target[:, ebc.HB]
        maes = {}
        for arm, key in ((ebc.BRAN_I, "hb_mae_with_eye"), (ebc.BRAN_II, "hb_mae_without_eye")):
            maes[key] = float(np.mean(np.abs(predictions[arm][rows, ebc.HB] - truth[rows])))
            require(abs(maes[key] - P.SEALED["eye_blood_completion"][key]) <= P.TOLERANCES["hb_mae_replay"],
                    "hb_mae_replay_mismatch")
        recalibration = {}
        y = (truth[rows] < P.HB_CUTOFF).astype(np.float64)
        for arm, key in ((ebc.BRAN_I, "i"), (ebc.BRAN_II, "ii")):
            x = predictions[arm][rows, ebc.HB]
            mu, sd = float(np.mean(x)), float(np.std(x))
            a, b = f4.logistic_newton((x - mu) / sd, y, np.ones((1, len(x))))
            require(np.isfinite(a[0]) and np.isfinite(b[0]) and b[0] < 0, "hb_recalibration_failed")
            recalibration[key] = (mu, sd, float(a[0]), float(b[0]))
        log("hb_replay_exact")
        return {"ebc_predictions": predictions, "ebc_cohort": cohort, "hb_recalibration": recalibration,
                "hb_receipt": {**{k: round(v, 6) for k, v in maes.items()}, "checks": checks,
                               "recalibration_fitted_on": "development out-of-fold predictions, blood count cohort with retina"}}

    def _d2r_development(self, log) -> dict:
        import d2r_kernel as DK
        import d2r_pipeline as DP
        import d2r_real_backend as DRB
        params = self.refs["d2r_parameters"]
        rb = DRB.RealBackend("acquisition_proxy")
        rb.import_modules()
        rb.i1_binding = self.refs["i1_binding"]
        rb.model_binding = self.refs["model_binding"]
        rb.model_receipt = self.refs["model_receipt"]
        stage = rb.stage_a(ChannelAdapter(log))
        levels = DP._site_levels(stage.site)
        zx, zy = DP._designs(stage, levels)
        k = int(params["n_pcs"])
        fit = DK.fit_axis(stage.blood, stage.eye, zx, zy, k)
        rho = DK.spearman(DK.blood_scores(fit, stage.blood, zx), stage.study_group)
        require(np.isfinite(rho) and rho != 0, "d2r_orientation_undefined")
        sign = 1 if rho > 0 else -1
        frozen = DK.freeze_axis(fit, sign, levels, stage.site, stage.blood, stage.age, "bran_blood_axis")
        require(frozen.sha256 == P.SEALED["d2r_attempt3"]["frozen_direction_sha256"], "d2r_frozen_direction_mismatch")
        require(round(fit.rho, 4) == P.SEALED["d2r_attempt3"]["insample_first_canonical_correlation"],
                "d2r_insample_correlation_mismatch")
        scaler = DK.fit_raw_scaler(stage.raw_log, stage.raw_observed)
        raw_z = DK.apply_raw_scaler(scaler, stage.raw_log, stage.raw_observed)
        raw_fit = DK.fit_axis(raw_z, stage.eye, zx, zy, min(k, raw_z.shape[1]))
        raw_rho = DK.spearman(DK.blood_scores(raw_fit, raw_z, zx), stage.study_group)
        raw_sign = 1 if (np.isfinite(raw_rho) and raw_rho >= 0) else -1
        raw_frozen = DK.freeze_axis(raw_fit, raw_sign, levels, stage.site, raw_z, stage.age, "raw_blood_axis")
        require(raw_frozen.sha256 == P.SEALED["d2r_attempt3"]["raw_comparator_direction_sha256"],
                "d2r_raw_direction_mismatch")
        log("d2r_directions_replayed")
        return {"d2r": {"rb": rb, "stage": stage, "levels": levels, "fit": fit, "sign": sign, "raw_fit": raw_fit,
                        "raw_sign": raw_sign, "scaler": scaler, "zx": zx, "zy": zy, "params": params},
                "d2r_receipt": {"frozen_direction_sha256": frozen.sha256, "raw_direction_sha256": raw_frozen.sha256,
                                "insample_first_canonical_correlation": round(fit.rho, 4), "orientation_sign": sign}}

    # Foundation models
    def _extract_fm(self, ids, rm, c0, cm0, eligible, names, log) -> tuple[dict, np.ndarray]:
        import bran_named_fm_extraction_v1_attempt2 as X
        from run_patient_atlas_v5_foundation_comparator import _enumerate_selected_cfp
        protocol = self.refs["named"]
        dataset = Path(protocol["data_roots"]["dataset_root"])
        paths, rows = _enumerate_selected_cfp(dataset_root=dataset, patient_ids=list(ids))
        presence = np.bincount(rows, minlength=len(ids)) > 0
        require(np.array_equal(presence, np.asarray(rm, bool)), "fm_image_presence_differs_from_retinal_presence")

        def progress(variant, batch, total):
            if batch == total or batch % 50 == 0:
                log(f"fm_extraction {variant} batch {batch} of {total}")

        fm = {}
        for variant in P.FM_VARIANTS:
            fm[variant] = np.asarray(X.extract_retinal(paths, rows, len(ids), variant=variant,
                                                       artifact=protocol["artifacts"][variant],
                                                       progress_callback=progress), np.float64)
        labrador = np.asarray(X.extract_labrador(np.asarray(c0), np.asarray(cm0, bool), np.asarray(eligible, bool),
                                                 tuple(names), artifact=protocol["artifacts"]["labrador"],
                                                 project_root=ROOT), np.float64)
        return fm, labrador

    def _fm_development_check(self, log) -> dict:
        dev = self.dev
        rows0 = np.flatnonzero((dev["folds"] == P.CHECK_FOLD) & dev["rm"])[:FM_CHECK_PEOPLE]
        ids = [dev["ids"][i] for i in rows0]
        fm, labrador = self._extract_fm(ids, dev["rm"][rows0], dev["c0"][rows0], dev["cm0"][rows0],
                                        dev["eligible"][rows0], dev["paired"].names, log)
        every = np.arange(len(rows0))
        out = {v: fm_agreement(fm[v], dev["fm_dev"][v][rows0], every) for v in P.FM_VARIANTS}
        # Every Labrador row of the check people, including exact zero rows for people without a visible blood value.
        out["labrador"] = fm_agreement(labrador, dev["lab_dev"][rows0], every)
        receipt = fm_receipt(out)
        self.diagnostics["fm_reextraction_development_check"] = receipt
        require(all(v["within_tolerance"] for v in out.values()), "fm_reextraction_outside_tolerance")
        log("fm_reextraction_check_passed")
        return {"people_floor20": K.floor20(len(rows0)), **receipt}

    def _fm_target_check(self, fm_t: dict, lab_t: np.ndarray, target_rows: np.ndarray, retina_t: np.ndarray) -> dict:
        """Rehearsal only. Re-extracted features of the target people against their sealed cached rows."""
        dev = self.dev
        every = np.flatnonzero(np.asarray(retina_t, bool))
        agreement = {v: fm_agreement(fm_t[v], dev["fm_dev"][v][target_rows], every) for v in P.FM_VARIANTS}
        agreement["labrador"] = fm_agreement(lab_t, dev["lab_dev"][target_rows], np.arange(len(target_rows)))
        receipt = fm_receipt(agreement)
        self.diagnostics["fm_reextraction_rehearsal_target"] = receipt
        require(all(v["within_tolerance"] for v in agreement.values()), "fm_reextraction_outside_tolerance")
        return receipt

    # Inference
    def _load_fold(self, k: int):
        import run_bran_robust_clinical_r7 as r7
        if self.dev.get("r7_manifest") is None:
            self.dev["r7_manifest"] = self.dev["f1"].r7_evidence()["checkpoint_manifest"]
        item = self.dev["r7_manifest"]["folds"][k]
        require(item["fold"] == k, "checkpoint_manifest_fold_mismatch")
        _, private = r7.paths("fit", 1)
        return r7.load_checkpoint(private / f"fold{k}_R.pt", item["checkpoint_sha256"], item["binding"])

    def _infer(self, k, model, transform, pl, inputs) -> tuple[dict, dict, dict]:
        import torch
        import bran_r7_fixed_state_p1 as p1k
        import run_bran_r7_modality_atlas_a3 as a3run
        from bran_multisource_batches_v2 import tensor
        from bran_multisource_outcomes_v2 import original_age
        from bran_multisource_profiles_v3 import _unchanged
        from bran_v5_state_routes import state_routes
        dev = self.dev
        before, pin, grads = p1k._validate_r7(model, transform, k, dev["slots"], dev["paired"].transforms[k])
        vc, vcm = transform.clinical(pl.c, pl.cm)
        vr, vrm = transform.retinal(pl.r, pl.rm)
        c, cm, r, _age = I.frozen_frame(dev["f1"], dev["transforms0"][k], inputs["c0"], inputs["cm0"],
                                        inputs["eligible"], inputs["r0"], inputs["rm"], inputs["ages"])
        dev["f1"].bridge._frame_match(c, cm, r, np.asarray(inputs["rm"], bool), vc, vcm, vr, vrm)
        age = original_age(pl)
        args = (tensor(vc), tensor(vcm, torch.bool), tensor(vr), tensor(vrm, torch.bool), age,
                transform.age_mean, transform.age_scale)
        with torch.no_grad():
            routed = state_routes(model, *args)
        probabilities = a3run._native_route_probabilities(model, routed)
        require(_unchanged(before, pin, grads, model, transform), "checkpoint_changed_during_inference")
        available = {route: routed.available[route].detach().cpu().numpy().astype(bool) for route in ROUTES}
        states = {route: routed.states[route].detach().cpu().numpy() for route in ROUTES}
        probs = {}
        for route in ROUTES:
            value = probabilities[route].detach().cpu().numpy().astype(np.float64)
            value[~available[route]] = np.nan
            probs[route] = value
        return states, probs, available

    def _cbc_contexts(self, model, transform, pl) -> dict:
        import bran_v5_completion_utility_readout_u1 as readout
        import ebc_kernel as ebc
        from bran_multisource_outcomes_v2 import original_age
        slots = self.dev["slots"]
        hidden, mask = readout.erase_cbc(pl.c, pl.cm, slots, pl.eligible_indices)
        out, _ = ebc._infer_contexts(model, transform, hidden, mask, pl, original_age(pl), np.arange(len(pl.c)), slots)
        return {"i": np.asarray(out[ebc.BRAN_I][:, ebc.HB], np.float64),
                "ii": np.asarray(out[ebc.BRAN_II][:, ebc.HB], np.float64)}

    def _dev_designs(self, k: int) -> dict:
        """Development designs of fold k for every comparator arm, PCA arms through the fitted projections."""
        dev = self.dev
        kernel = dev["kernel"]
        d = dev["context"]["design_factory"](k)
        out = {arm: np.asarray(d[arm], float) for arm in P.LOGISTIC_ARMS if arm not in P.PCA_ARMS}
        blocks = kernel.extract_blocks(d, kernel.PRODUCTION, len(dev["folds"]))
        pcs = {b: I.apply_pca_projection(dev["pca"][k][b], blocks["reps"][b]) for b in P.FM_VARIANTS}
        for arm in P.PCA_ARMS:
            out[arm] = np.asarray(kernel.arm_matrix(arm, {}, blocks, pcs, kernel.PRODUCTION), float)
        return out

    def _comparators(self, k: int, designs_t: dict, compare_rows: np.ndarray | None) -> tuple[dict, dict]:
        """Refit every comparator arm of fold k at its replayed C and score development and target rows.

        Every fold's development held-out rows must reproduce the sealed tuned
        predictions. compare_rows is given only in the rehearsal for the fold
        whose held-out people are the target, and then the target rows that
        can enter scoring must also reproduce the sealed predictions.
        """
        from threadpoolctl import threadpool_limits
        dev = self.dev
        kernel = dev["kernel"]
        context, names, folds = dev["context"], dev["names"], dev["folds"]
        heldout = np.flatnonzero(folds == k)
        d = self._dev_designs(k)
        logistic = dev["logistic"]
        n_t = len(next(iter(designs_t.values())))
        # Column j is endpoint names[j], the protocol order checked in development.
        out = {arm: np.full((n_t, len(names)), np.nan) for arm in P.LOGISTIC_ARMS}
        receipt = {}
        grid = tuple(kernel.PRODUCTION.c_grid)
        rehearsal = compare_rows is not None
        if rehearsal:
            require(n_t == len(heldout) and compare_rows.shape == (n_t,), "rehearsal_target_is_not_the_heldout_fold")
        with kernel.convergence_recorder(), threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=2) as pool:
            for arm in P.LOGISTIC_ARMS:
                records = {(r["fold"], r["endpoint"]): r for r in logistic["records"][arm]}
                x_dev = d[arm]
                x_t = np.asarray(designs_t[arm], float)
                require(x_t.shape[1] == x_dev.shape[1], "test_design_width_differs")
                x_eval = np.vstack([x_dev[heldout], x_t])

                def job(e, arm=arm, x_dev=x_dev, x_eval=x_eval, records=records):
                    fit = (folds != k) & np.asarray(context["matched_support"][e], bool)
                    final = records[(k, e)]["final"]
                    value = kernel.fit_logistic(x_dev[fit], np.asarray(context["labels"][e])[fit], x_eval, grid[final])
                    require(value is not None, "comparator_refit_nonconvergence")
                    return value

                mapper = pool.map if x_dev.shape[1] > kernel.THREAD_MIN_WIDTH else map
                worst_dev, worst_target = 0.0, 0.0
                for j, (e, value) in enumerate(zip(names, mapper(job, names))):
                    sealed = np.asarray(logistic["predictions"][e][arm])[heldout]
                    worst_dev = max(worst_dev, _max_abs(value[:len(heldout)], sealed))
                    out[arm][:, j] = value[len(heldout):]
                    if rehearsal:
                        worst_target = max(worst_target, _max_abs(value[len(heldout):], sealed, compare_rows))
                require(worst_dev <= TOL_COMPARATOR, "comparator_refit_differs_from_sealed")
                if rehearsal:
                    # Only the raw clinical design is rebuilt from identical inputs by identical
                    # elementwise arithmetic. BRAN states are re-inferred on a smaller batch and
                    # foundation model features are re-extracted, so those arms carry a tolerance.
                    limit = TOL_COMPARATOR if arm == "raw_clinical_age" else TOL_COMPARATOR_REHEARSAL_OTHER
                    require(worst_target <= limit, "rehearsal_comparator_differs_from_sealed")
                receipt[arm] = {"max_abs_heldout_difference": float(f"{worst_dev:.3g}")}
                if rehearsal:
                    receipt[arm]["max_abs_test_path_difference"] = float(f"{worst_target:.3g}")
            del d
        return out, receipt

    # Red-cell axis
    def _axis_scores(self, pl, inputs, model, transform) -> dict:
        import d2r_kernel as DK
        import d2r_nhanes as DN
        d2r = self.dev["d2r"]
        rb = d2r["rb"]
        first = rb._aireadi_states(model, transform, pl)
        rows = np.asarray(first["blood_available"], bool) & np.asarray(first["eye_available"], bool)
        site = np.asarray(inputs["sites"])[rows]
        age = np.asarray(inputs["ages"], np.float64)[rows]
        require(set(site) <= set(d2r["levels"]), "axis_site_outside_development_levels")
        extra = I.eye_extras(inputs["devices"], inputs["eye_mask"], inputs["lateralities"], rows)
        blood = first["blood"][rows][:, DK.BLOOD_INDEX]
        eye = first["eye"][rows][:, DK.EYE_INDEX]
        zx = DK.nuisance_design(age, site, d2r["levels"])
        zy = DK.nuisance_design(age, site, d2r["levels"], extra=extra)
        logv, obs = DK.log_labs(first["values21"][rows], first["observed21"][rows], DN.FIELDS)
        raw_z = DK.apply_raw_scaler(d2r["scaler"], logv, obs)
        null = d2r["params"]["null"]
        return {"rows": rows, "blood_block": blood, "eye_block": eye, "age": age, "site": site, "extra": extra,
                "blood": d2r["sign"] * DK.blood_scores(d2r["fit"], blood, zx),
                "eye": d2r["sign"] * DK.eye_scores(d2r["fit"], eye, zy),
                "raw_blood": d2r["raw_sign"] * DK.blood_scores(d2r["raw_fit"], raw_z, zx),
                "raw_eye": d2r["raw_sign"] * DK.eye_scores(d2r["raw_fit"], eye, zy),
                "strata": DK.swap_strata(site, age, float(null["age_band_width"]), float(null["age_band_start"]))}

    def _axis_check(self, check_scores) -> dict:
        import d2r_kernel as DK
        d2r = self.dev["d2r"]
        stage = d2r["stage"]
        require(len(check_scores["age"]) == len(stage.age), "axis_check_population_differs")
        same = (np.array_equal(check_scores["age"], stage.age) and np.array_equal(check_scores["site"], stage.site)
                and np.array_equal(check_scores["extra"], stage.eye_extra))
        require(same, "axis_check_covariates_differ")
        blood_diff = _max_abs(check_scores["blood_block"], stage.blood)
        eye_diff = _max_abs(check_scores["eye_block"], stage.eye)
        require(blood_diff <= TOL_STATE and eye_diff <= TOL_STATE, "axis_check_states_differ")
        sealed_blood = d2r["sign"] * DK.blood_scores(d2r["fit"], stage.blood, d2r["zx"])
        sealed_eye = d2r["sign"] * DK.eye_scores(d2r["fit"], stage.eye, d2r["zy"])
        score_diff = max(_max_abs(check_scores["blood"], sealed_blood), _max_abs(check_scores["eye"], sealed_eye))
        require(score_diff <= TOL_SCORE, "axis_check_scores_differ")
        return {"covariates_equal": True, "max_abs_state_difference": float(f"{max(blood_diff, eye_diff):.3g}"),
                "max_abs_score_difference": float(f"{score_diff:.3g}")}

    # Predictions
    def _target_choice(self, frame) -> tuple[list, frozenset, np.ndarray | None]:
        """Target identities, their allowed split set and, in the rehearsal, their development rows.

        Both modes call ids_in_splits and require the train and validation rows
        of participants.tsv to equal the R7 development identities. Only the
        execute run asks for the official test split.
        """
        dev = self.dev
        development = I.ids_in_splits(frame, I.DEVELOPMENT_SPLITS)
        require(len(development) == len(dev["ids"]) and set(development) == set(dev["ids"]),
                "participants_development_rows_differ_from_r7_development")
        if self.mode == "rehearsal":
            rows = np.flatnonzero(dev["folds"] == P.REHEARSAL_TARGET_FOLD)
            return [dev["ids"][i] for i in rows], I.DEVELOPMENT_SPLITS, rows
        target_ids = I.ids_in_splits(frame, I.OFFICIAL_TEST_SPLITS)
        require(len(target_ids) >= 100, "official_test_cohort_too_small")
        require(not (set(target_ids) & set(dev["ids"])), "official_test_overlaps_development")
        return target_ids, I.OFFICIAL_TEST_SPLITS, None

    def _compare_dev_inputs(self, inputs: dict, rows: np.ndarray) -> dict:
        """Exact comparison of test-path inputs with the sealed development arrays. Booleans only."""
        dev = self.dev
        reference = {"c0": dev["c0"][rows], "cm0": dev["cm0"][rows], "eligible": dev["eligible"][rows],
                     "r0": dev["r0"][rows], "rm": dev["rm"][rows], "ages": dev["ages"][rows]}
        out = I.compare_inputs(inputs, reference)
        out["sites_equal"] = list(inputs["sites"]) == list(dev["sites"][rows])
        out["identity_order_equal"] = list(inputs["ids"]) == [dev["ids"][i] for i in rows]
        return out

    def _fold_checkpoint_check(self, k: int, model, transform) -> dict:
        """Fold k model on its own held-out development people, built from the sealed development arrays."""
        dev = self.dev
        rows = np.flatnonzero(dev["folds"] == k)
        inputs = {"ids": [dev["ids"][i] for i in rows], "c0": dev["c0"][rows], "cm0": dev["cm0"][rows],
                  "eligible": dev["eligible"][rows], "r0": dev["r0"][rows], "rm": dev["rm"][rows],
                  "ages": dev["ages"][rows], "names": tuple(dev["paired"].names)}
        pl = I.paired_like(inputs, dev["paired"].eligible_indices)
        _states, probs, available = self._infer(k, model, transform, pl, inputs)
        cbc = self._cbc_contexts(model, transform, pl)
        return self._check_fold(probs, available, cbc, rows)

    def predictions(self, log):
        dev = self.dev
        require(dev is not None, "predictions_before_development")
        require(P.CHECK_FOLD == 0 and P.REHEARSAL_TARGET_FOLD != P.CHECK_FOLD, "check_fold_registry_invalid")
        protocol = self.refs["named"]
        dataset = Path(protocol["data_roots"]["dataset_root"])
        clinical = Path(protocol["data_roots"]["clinical_project_root"])
        rows0 = np.flatnonzero(dev["folds"] == P.CHECK_FOLD)
        check_ids = [dev["ids"][i] for i in rows0]
        # From here the participants table is parsed, so a failure counts as after input decoding.
        self.inputs_decoded = True
        frame = I.read_participants_table(dataset)
        target_ids, target_splits, target_rows = self._target_choice(frame)
        require(len(target_ids) == len(set(target_ids)) and not (set(target_ids) & set(check_ids)),
                "target_overlaps_check_cohort")
        allowed = {**{pid: target_splits for pid in target_ids}, **{pid: I.DEVELOPMENT_SPLITS for pid in check_ids}}
        selected = I.select_participants(frame, allowed)
        del frame
        everyone = I.build_inputs(ROOT, dataset, clinical, selected)
        require(tuple(everyone["names"]) == tuple(dev["paired"].names), "registry_names_differ_from_paired_source")
        position = {pid: i for i, pid in enumerate(everyone["ids"])}
        check = I.take(everyone, np.asarray([position[p] for p in check_ids]))
        target = I.take(everyone, np.asarray([position[p] for p in target_ids]))
        del everyone, selected
        input_check = self._compare_dev_inputs(check, rows0)
        require(all(input_check.values()), "test_path_inputs_differ_on_development_check_people")
        rehearsal_receipt = None
        if target_rows is not None:
            rehearsal_receipt = {"target_fold": P.REHEARSAL_TARGET_FOLD,
                                 "target_inputs": self._compare_dev_inputs(target, target_rows)}
            require(all(rehearsal_receipt["target_inputs"].values()),
                    "test_path_inputs_differ_on_rehearsal_target_people")
        log("test_path_inputs_reproduce_development")
        fm_t, lab_t = self._extract_fm(target["ids"], target["rm"], target["c0"], target["cm0"], target["eligible"],
                                       target["names"], log)
        retina_t = np.asarray(target["rm"], bool)
        if target_rows is not None:
            rehearsal_receipt["fm_reextraction"] = self._fm_target_check(fm_t, lab_t, target_rows, retina_t)
        pl_t = I.paired_like(target, dev["paired"].eligible_indices)
        pl_c = I.paired_like(check, dev["paired"].eligible_indices)
        arms = {arm: {} for arm in (P.NATIVE, P.NATIVE_RETINAL, P.NATIVE_CLINICAL) + P.LOGISTIC_ARMS}
        hb = {"i": {}, "ii": {}}
        availability = None
        comparator_receipt, fold_checks, check_receipt, axis = {}, {}, None, None
        folds_used = tuple(range(P.OUTER_FOLDS))
        for k in folds_used:
            log(f"fold {k} inference")
            model, transform = self._load_fold(k)
            replay_model, replay_transform = self._load_fold(k)
            require(replay_model is not model, "checkpoint_replay_not_independent")
            states, probs, available = self._infer(k, model, transform, pl_t, target)
            states_r, probs_r, available_r = self._infer(k, replay_model, replay_transform, pl_t, target)
            require(all(np.array_equal(states[r], states_r[r]) and np.array_equal(probs[r], probs_r[r], equal_nan=True)
                        and np.array_equal(available[r], available_r[r]) for r in ROUTES), "checkpoint_replay_unequal")
            del states_r, probs_r, available_r
            all_routes = available["both"] & available["clinical"] & available["retinal"]
            if availability is None:
                availability = all_routes
            require(np.array_equal(availability, all_routes), "route_availability_differs_between_folds")
            arms[P.NATIVE][k] = probs["both"]
            arms[P.NATIVE_RETINAL][k] = probs["retinal"]
            arms[P.NATIVE_CLINICAL][k] = probs["clinical"]
            cbc = self._cbc_contexts(model, transform, pl_t)
            hb["i"][k], hb["ii"][k] = cbc["i"], cbc["ii"]
            # Every fold model against its own sealed held-out values, in both modes.
            fold_checks[str(k)] = self._fold_checkpoint_check(k, model, transform)
            if target_rows is not None and k == P.REHEARSAL_TARGET_FOLD:
                rehearsal_receipt["target_fold_model"] = self._check_fold(probs, available, cbc, target_rows)
            if k == P.CHECK_FOLD:
                # The separate check branch, identical in both modes.
                _states_c, probs_c, available_c = self._infer(k, model, transform, pl_c, check)
                cbc_c = self._cbc_contexts(model, transform, pl_c)
                check_receipt = self._check_fold(probs_c, available_c, cbc_c, rows0)
                axis = self._axis_scores(pl_t, target, model, transform)
                check_receipt["red_cell_axis"] = self._axis_check(self._axis_scores(pl_c, check, model, transform))
                del probs_c, available_c, cbc_c
            pca_t = {b: I.apply_pca_projection(dev["pca"][k][b], fm_t[b]) for b in P.FM_VARIANTS}
            designs_t = I.designs(dev["f1"], dev["transforms0"][k], target["c0"], target["cm0"], target["eligible"],
                                  target["r0"], target["rm"], target["ages"], fm_t, lab_t,
                                  {"both": states["both"], "retinal": states["retinal"]}, P.LOGISTIC_ARMS, pca=pca_t)
            compare_rows = retina_t if (target_rows is not None and k == P.REHEARSAL_TARGET_FOLD) else None
            comparators, comparator_receipt[str(k)] = self._comparators(k, designs_t, compare_rows)
            for arm in P.LOGISTIC_ARMS:
                arms[arm][k] = comparators[arm]
            del model, replay_model, designs_t, comparators, pca_t
        require(check_receipt is not None and axis is not None and len(fold_checks) == P.OUTER_FOLDS,
                "check_branches_incomplete")
        if target_rows is not None:
            require({"target_inputs", "fm_reextraction", "target_fold_model"} <= set(rehearsal_receipt),
                    "rehearsal_target_checks_incomplete")
        bundle_arms = {arm: {"ensemble": np.mean([v[k] for k in folds_used], axis=0), "fold0": v[0]}
                       for arm, v in arms.items()}
        from run_bran_fm_learning_curve_v1 import _support_mask
        support = availability & _support_mask(target["rm"], target["c0"], target["cm0"], target["eligible"])
        cohort = I.cbc_cohort(target["c0"], target["cm0"], target["rm"], dev["slots"], dev["paired"].eligible_indices)
        hb_index = list(dev["slots"]).index(dev["paired"].names.index("hemoglobin"))
        hb_bundle = {"cohort": cohort["cohort_with_retina"], "truth": cohort["target"][:, hb_index],
                     "i": {"ensemble": np.mean([hb["i"][k] for k in folds_used], axis=0), "fold0": hb["i"][0]},
                     "ii": {"ensemble": np.mean([hb["ii"][k] for k in folds_used], axis=0), "fold0": hb["ii"][0]},
                     "recalibration": dev["hb_recalibration"]}
        site_codes = np.unique(np.asarray(axis["site"]), return_inverse=True)[1].astype(np.int64)
        axis_bundle = {"blood": axis["blood"], "eye": axis["eye"], "strata": axis["strata"], "sites": site_codes,
                       "raw_blood": axis["raw_blood"], "raw_eye": axis["raw_eye"]}
        self.target = {"ids": target["ids"], "allowed": allowed, "check_ids": check_ids, "rows0": rows0,
                       "target_rows": target_rows}
        pred = {"endpoint_names": dev["names"], "support": np.asarray(support, bool), "arms": bundle_arms,
                "hb": hb_bundle, "axis": axis_bundle}
        receipt = canonical({"people_floor20": K.floor20(len(target["ids"])), "folds_used": list(folds_used),
                             "route_availability_identical_across_folds": True,
                             "participants_development_rows_equal_r7_development": True,
                             "development_check_inputs": input_check, "development_check_fold0": check_receipt,
                             "per_fold_checkpoint_checks": fold_checks, "comparator_refits": comparator_receipt,
                             "rehearsal_target_checks": rehearsal_receipt,
                             "official_test_selected": self.mode == "execute"})
        log("predictions_complete")
        return pred, receipt

    def _check_fold(self, probs_c, available_c, cbc_c, rows) -> dict:
        """Native probabilities and blood count contexts against the sealed held-out values of the same people."""
        dev = self.dev
        out = {}
        for route in ROUTES:
            sealed = np.asarray(dev["route_predictions"][route])[rows]
            require(np.array_equal(np.isfinite(sealed).all(axis=1), available_c[route]),
                    "check_route_availability_differs")
            diff = _max_abs(probs_c[route], sealed)
            require(diff <= TOL_NATIVE, "check_native_probabilities_differ")
            out[f"native_{route}_max_abs_difference"] = float(f"{diff:.3g}")
        import ebc_kernel as ebc
        for key, arm in (("i", ebc.BRAN_I), ("ii", ebc.BRAN_II)):
            sealed = np.asarray(dev["ebc_predictions"][arm])[rows, ebc.HB]
            finite = np.isfinite(sealed)
            diff = _max_abs(cbc_c[key][finite], sealed[finite])
            require(diff <= TOL_CBC, "check_blood_count_contexts_differ")
            out[f"hb_context_{key}_max_abs_difference"] = float(f"{diff:.3g}")
        cohort_mine = I.cbc_cohort(dev["c0"][rows], dev["cm0"][rows], dev["rm"][rows], dev["slots"],
                                   dev["paired"].eligible_indices)
        require(np.array_equal(cohort_mine["cohort"], dev["ebc_cohort"].cohort[rows]), "check_cbc_cohort_differs")
        out["cbc_cohort_rule_equal"] = True
        out["people_floor20"] = K.floor20(len(rows))
        return out

    # Labels
    def _check_labels(self, labels, observed, rows, code: str) -> None:
        dev = self.dev
        for j, name in enumerate(dev["names"]):
            sealed_obs = np.asarray(dev["context"]["observed"][name], bool)[rows]
            sealed_lab = np.asarray(dev["context"]["labels"][name], np.float64)[rows]
            require(np.array_equal(observed[:, j], sealed_obs)
                    and np.array_equal(labels[sealed_obs, j], sealed_lab[sealed_obs]), code)

    def labels(self, log):
        """Target and check labels in one call, with the same order and slicing in both modes."""
        require(self.target is not None, "labels_before_predictions")
        dev = self.dev
        dataset = Path(self.refs["named"]["data_roots"]["dataset_root"])
        target_ids, check_ids = self.target["ids"], self.target["check_ids"]
        order = list(target_ids) + list(check_ids)
        self.labels_decoded = True
        labels, observed, hashes = I.load_labels(dataset, self.target["allowed"], order, dev["names"])
        labels_c, observed_c = labels[len(target_ids):], observed[len(target_ids):]
        labels, observed = labels[:len(target_ids)], observed[:len(target_ids)]
        self._check_labels(labels_c, observed_c, self.target["rows0"],
                           "test_path_labels_differ_on_development_check_people")
        receipt = {"development_check_labels_equal": True, "canonical_source_hashes": hashes}
        if self.target["target_rows"] is not None:
            self._check_labels(labels, observed, self.target["target_rows"],
                               "test_path_labels_differ_on_rehearsal_target_people")
            receipt["rehearsal_target_labels_equal"] = True
        log("labels_decoded_after_prediction_lock")
        return labels, observed, canonical(receipt)
