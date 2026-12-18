"""Synthetic backend with the same interface as the real backend.

All values are random numbers. It runs the runner, the checks, the prediction
lock, the kernel and the report end to end.
"""
from __future__ import annotations

import numpy as np

import ots_kernel as K
import ots_protocol as P


class SyntheticBackend:
    name = "synthetic"

    def __init__(self, n: int = 360, seed: int = 7, signal: float = 1.0, fail_phase: str | None = None,
                 sparse: bool = False, broken_bundle: str | None = None, fm_gate: str = "pass"):
        self.n = n
        self.seed = seed
        self.signal = signal
        self.fail_phase = fail_phase
        self.sparse = sparse
        self.broken_bundle = broken_bundle
        K.require(fm_gate in ("pass", "drift", "zero_in_one"), "synthetic_fm_gate_invalid")
        self.fm_gate = fm_gate
        self.inputs_decoded = False
        self.labels_decoded = False
        self.diagnostics = {}
        self._truth = None

    def _fm_gate(self) -> dict:
        """The real foundation model agreement check on synthetic features.

        The synthetic Labrador block has exact zero rows in both arrays, as the
        sealed Labrador function gives a person without a visible blood value.
        drift perturbs one retinal model beyond tolerance. zero_in_one zeroes a
        Labrador row in the re-extraction only.
        """
        import ots_backend as B
        rng = np.random.default_rng(self.seed + 11)
        people = 40
        cache = {model: rng.normal(size=(people, 24)).astype(np.float32) for model in P.FM_VARIANTS}
        cache["labrador"] = rng.normal(size=(people, 32)).astype(np.float32)
        cache["labrador"][[3, 17, 29]] = 0.0
        new = {model: value + np.float32(1e-6) * rng.normal(size=value.shape).astype(np.float32)
               for model, value in cache.items()}
        new["labrador"][[3, 17, 29]] = 0.0
        if self.fm_gate == "drift":
            new[P.FM_VARIANTS[1]] = new[P.FM_VARIANTS[1]] + 0.05 * rng.normal(size=new[P.FM_VARIANTS[1]].shape)
        elif self.fm_gate == "zero_in_one":
            new["labrador"][5] = 0.0
        every = np.arange(people)
        receipt = B.fm_receipt({model: B.fm_agreement(new[model], cache[model], every) for model in cache})
        self.diagnostics["fm_reextraction_development_check"] = receipt
        B.require(all(v["within_tolerance"] for v in receipt.values()), "fm_reextraction_outside_tolerance")
        return receipt

    def _maybe_fail(self, phase: str) -> None:
        if self.fail_phase == phase:
            raise K.ScoringContractError(f"synthetic_failure_{phase}")

    def preflight(self) -> str | None:
        return None

    def authenticate(self) -> dict:
        self._maybe_fail("authentication")
        return {"backend": "synthetic", "real_data_used": False}

    def development(self, log) -> dict:
        self._maybe_fail("development")
        fm_check = self._fm_gate()
        log("development_replays_synthetic")
        return {"a3_native_replay": "synthetic", "tuned_replay": "synthetic", "hb_replay": "synthetic",
                "d2r_replay": "synthetic", "design_replica": "synthetic", "fm_reextraction": "synthetic",
                "fm_reextraction_check": fm_check}

    def predictions(self, log):
        self._maybe_fail("inputs")
        self.inputs_decoded = True
        rng = np.random.default_rng(self.seed)
        n = self.n
        latent = rng.normal(size=(n, 26))
        prevalence = np.linspace(0.04, 0.45, 26) if not self.sparse else np.full(26, 0.02)
        threshold = np.array([np.quantile(latent[:, j], 1 - prevalence[j]) for j in range(26)])
        labels = (latent > threshold[None, :]).astype(float)
        observed = rng.random((n, 26)) > 0.05
        self._truth = (labels, observed)
        support = rng.random(n) > 0.1

        def probs(quality, noise_seed):
            local = np.random.default_rng(noise_seed)
            z = self.signal * quality * latent + local.normal(size=(n, 26))
            return K.expit(z - 1.0)

        arms = {}
        quality = {P.NATIVE: 0.9, P.NATIVE_RETINAL: 0.3, P.NATIVE_CLINICAL: 0.86,
                   "bran_combined_state": 0.85, "bran_retinal_state": 0.3,
                   "retfound_green_age": 0.35, "visionfm_last4_age": 0.35, "dinov3_generic_age": 0.35,
                   "retfound_green_clinical_age": 0.8, "visionfm_last4_clinical_age": 0.6,
                   "dinov3_generic_clinical_age": 0.8, "labrador_clinical_retinal_age": 0.82, "raw_clinical_age": 0.8,
                   "retfound_green_pca64_clinical_age": 0.86, "visionfm_last4_pca64_clinical_age": 0.86,
                   "dinov3_generic_pca64_clinical_age": 0.86}
        missing = (set(P.LOGISTIC_ARMS) | {P.NATIVE, P.NATIVE_RETINAL, P.NATIVE_CLINICAL}) - set(quality)
        K.require(not missing, "synthetic_arm_registry_incomplete")
        for i, (arm, q) in enumerate(sorted(quality.items())):
            folds = [probs(q, 1000 + 10 * i + k) for k in range(5)]
            arms[arm] = {"ensemble": np.mean(folds, axis=0), "fold0": folds[0]}
        hb_true = rng.normal(13.5, 1.4, size=n)
        noise = rng.normal(size=n)
        hb = {"cohort": rng.random(n) > 0.15, "truth": hb_true,
              "i": {"ensemble": hb_true * 0.45 + 7.4 + 0.75 * noise, "fold0": hb_true * 0.45 + 7.4 + 0.8 * noise},
              "ii": {"ensemble": hb_true * 0.4 + 8.1 + 0.8 * noise + 0.1 * rng.normal(size=n),
                     "fold0": hb_true * 0.4 + 8.1 + 0.85 * noise},
              "recalibration": {"i": (13.5, 0.8, -2.2, -1.6), "ii": (13.5, 0.75, -2.2, -1.4)}}
        m = int(0.8 * n)
        shared = rng.normal(size=m)
        axis = {"blood": shared + rng.normal(size=m), "eye": 0.35 * shared + rng.normal(size=m),
                "strata": rng.integers(0, 12, size=m), "sites": rng.integers(0, 3, size=m),
                "raw_blood": shared + rng.normal(size=m), "raw_eye": 0.3 * shared + rng.normal(size=m)}
        # Columns follow the protocol order. The fixture never relies on a name sitting at a given column.
        pred = {"endpoint_names": P.ENDPOINTS, "support": support, "arms": arms, "hb": hb, "axis": axis}
        if self.broken_bundle == "nan_probability":
            arms[P.PCA_ARMS[0]]["ensemble"][np.flatnonzero(support)[0], 3] = np.nan
        elif self.broken_bundle == "missing_arm":
            del arms[P.TUNED_PROBE]
        elif self.broken_bundle == "nan_hb":
            hb["i"]["fold0"][np.flatnonzero(hb["cohort"])[0]] = np.nan
        elif self.broken_bundle == "nan_axis":
            axis["eye"][0] = np.inf
        elif self.broken_bundle == "alphabetical_endpoint_order":
            pred["endpoint_names"] = tuple(sorted(P.ENDPOINTS))
        elif self.broken_bundle == "endpoint_set_changed":
            pred["endpoint_names"] = P.ENDPOINTS[:-1] + ("mhoccur_unknown",)
        log("predictions_synthetic")
        return pred, {"people_floor20": K.floor20(n), "folds_used": [0, 1, 2, 3, 4],
                      "route_availability_identical_across_folds": True,
                      "development_check_cohort": "synthetic"}

    def labels(self, log):
        self._maybe_fail("labels")
        self.labels_decoded = True
        log("labels_synthetic")
        labels, observed = self._truth
        return labels, observed, {"development_check_labels_equal": True}

    def post_authenticate(self) -> dict:
        self._maybe_fail("post_authentication")
        return {"backend": "synthetic", "real_data_used": False}
