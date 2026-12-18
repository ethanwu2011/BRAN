"""Synthetic worlds and synthetic earlier-run outputs for the DR99 selftest. No real participant data.

The world is the F6X synthetic world (latent red-cell trait ``u`` and chemistry
trait ``v``) with a third NHANES cohort simulated as early-cycle XPORT rows.
Cycle B rows carry creatinine and bilirubin under LBDSCR and LBDSTB, cycle A
creatinine is stored on its uncalibrated scale so the reader's calibration
recovers the latent value, cycles A and B carry WTMEC4YR, ages are top-coded at
85, and masked strata are disjoint across cycles. Mortality follows the F6X
cause-specific rates with a diabetes cause added, so the 1999 to 2004 cohort
shares the discovery mechanism. A null world removes every dependence of death
on the latent traits, and a unit-error world stores cycle A BUN in the wrong
unit.

The earlier runs are simulated with their released code. D2R attempt 3 comes from the
real D2R Stage A, Stage B and outcome functions, knhanes_modalities attempt 1
from the F6X fixture builder, and F6X attempts 1 and 2 from the real F6X
``run_analysis`` with Parts C and D on the same world.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import dr99_paths as PATHS
import d2r_nhanes as N
import d2r_pipeline as PIPE
from d2r_synthetic import CBC_CODE_BY_FIELD
from f6x_synthetic import SyntheticDiscoveryBackend, _labs2, _write
import f6x_bindings as FB
import f6x_protocol as FP
import knm_kernel as KN
import f6x_sources as SRC
import dr99_nhanes as R
import dr99_protocol as DP

FU_MAX = {"A": 249, "B": 225, "C": 201}


class SyntheticReplicationBackend(SyntheticDiscoveryBackend):
    kind = "selftest"

    def __init__(self, workdir: Path, seed: int = 20261005, n_cycle_9904: int = 2600, null_world: bool = False,
                 unit_error: bool = False, planted_distance: float = 0.0, **kw):
        super().__init__(workdir, seed=seed, **kw)
        self.n_cycle_9904 = n_cycle_9904
        self.null_world = null_world
        self.unit_error = unit_error
        self.planted_distance = float(planted_distance)
        self._demo_9904 = {}
        self.read_log = []

    def _planted_distance_z(self, cohort: R.Cohort9904) -> np.ndarray:
        """Synthetic distance from health for 1999 to 2004 rows, from this backend's own copy of the transform."""
        knm = self.knhanes_y2022(None)
        st = np.asarray(self.knm_encoder.infer(knm.physiological)[0], np.float64)
        t, _, _ = KN.fit_state_transform(st, knm.age, knm.female, knm.healthy)
        frame = cohort.frame
        dom = R.k13_domain_9904(cohort)
        fasting = self.fasting_9904(cohort, None)
        phys = SRC.k13_physiology(frame, dom, fasting)
        s = np.asarray(self.knm_encoder.infer(phys)[0], np.float64)
        d = t.distance(s, frame.age_value[dom], frame.female[dom].astype(np.float64))
        out = np.zeros(frame.n)
        out[dom] = (d - d.mean()) / d.std()
        return out

    # Input file hashes
    def authenticate(self) -> dict:
        return {"f6x": SyntheticDiscoveryBackend.authenticate(self), "nhanes_1999_2004_files": {"mode": "selftest"}}

    def post_authenticate(self) -> dict:
        return self.authenticate()

    # NHANES 1999 to 2004
    def nhanes_9904(self, log) -> R.Cohort9904:
        self.read_log.append("nhanes_9904")
        rng = np.random.default_rng(self.seed + 70)
        builds = []
        for i, letter in enumerate(DP.CYCLES_9904):
            release = DP.CYCLES_9904[letter][2]
            demo, cbc, bio, smq = [], [], [], []
            for j in range(self.n_cycle_9904):
                seqn = 1 + 11000 * i + j
                age = int(rng.integers(30, 86)) if rng.random() > 0.05 else int(rng.integers(1, 18))
                w2 = float(rng.lognormal(10, 0.5)) if rng.random() > 0.03 else 0.0
                female = bool(rng.random() < 0.52)
                row = {"SEQN": float(seqn), "SDDSRVYR": float(release), "RIDAGEYR": float(age),
                       "RIAGENDR": 2.0 if female else 1.0, "RIDRETH1": float(rng.integers(1, 6)),
                       "DMDEDUC2": float(rng.choice([1, 2, 3, 4, 5, 9])) if age >= 20 else math.nan,
                       "INDFMPIR": float(rng.uniform(0, 5)) if rng.random() > 0.08 else math.nan,
                       "WTMEC2YR": w2, "SDMVPSU": float(rng.integers(1, 4 if letter == "A" else 3)),
                       "SDMVSTRA": float(1 + 15 * i + int(rng.integers(0, 13))),
                       "RIDEXPRG": ((1.0 if rng.random() < 0.04 else 2.0) if (female and 20 <= age <= 59)
                                    else math.nan)}
                if letter in ("A", "B"):
                    row["WTMEC4YR"] = w2 / 2 * float(rng.uniform(0.95, 1.05)) if w2 > 0 else 0.0
                demo.append(row)
                u, v = float(rng.normal()), float(rng.normal())
                self._truth[(DP.COHORT, seqn)] = (u, v)
                if rng.random() < 0.08:
                    continue
                values, observed = _labs2(rng, np.asarray([u]), np.asarray([v]), np.asarray([float(age)]), 1)
                crow = {"SEQN": float(seqn)}
                for field, code in CBC_CODE_BY_FIELD.items():
                    k = N.FIELDS.index(field)
                    crow[code] = float(values[0, k]) if observed[0, k] else math.nan
                cbc.append(crow)
                if rng.random() > 0.05:
                    brow = {"SEQN": float(seqn)}
                    for field, column in DP.BIO_COLUMN_MAP[letter].items():
                        k = N.FIELDS.index(field)
                        val = float(values[0, k]) if observed[0, k] else math.nan
                        cal = DP.CREATININE_CALIBRATION[letter]
                        if field == "creatinine" and cal is not None and math.isfinite(val):
                            val = (val - cal[1]) / cal[0]
                        if self.unit_error and letter == "A" and field == "bun" and math.isfinite(val):
                            val = val * 10.0
                        brow[column] = val
                    bio.append(brow)
                if age >= 20 and rng.random() > 0.03:
                    smq.append(self._smq_row(rng, seqn))
            builds.append(R.build_cycle_9904(letter, demo, cbc, bio, smq))
            self._demo_9904[letter] = demo
        return R.pack_cohort_9904(builds)

    def fasting_9904(self, cohort: R.Cohort9904, log) -> np.ndarray:
        self.read_log.append("fasting_9904")
        rng = np.random.default_rng(self.seed + 80)
        tables = {}
        for i, letter in enumerate(DP.CYCLES_9904):
            demo = self._demo_9904[letter]
            keys = {N.nhanes_numeric_key(r["SEQN"]) for r in demo}
            rows = []
            for r in demo:
                if rng.random() < 0.95:
                    hours = float(rng.integers(8, 16)) if rng.random() < 0.55 else float(rng.integers(0, 8))
                    rows.append({"SEQN": r["SEQN"], "PHAFSTHR": hours, "PHAFSTMN": float(rng.integers(0, 60))})
            tables[i] = R.parse_ph_rows(rows, keys)
        return SRC.align(cohort.frame, tables, 1)[:, 0]

    def mortality_9904(self, cohort: R.Cohort9904, scope: np.ndarray):
        planted = self._planted_distance_z(cohort) if self.planted_distance else None
        self.read_log.append("mortality_9904")
        rng = np.random.default_rng(self.seed + 90)
        folder = self.workdir / "fixtures" / "mort9904"
        folder.mkdir(parents=True, exist_ok=True)
        frame = cohort.frame
        letters = tuple(DP.CYCLES_9904)
        lines = {c: [] for c in letters}
        for i in range(frame.n):
            letter = letters[int(frame.cycle_index[i])]
            seqn = int(frame.seqn[i])
            age = frame.age_years[i] if np.isfinite(frame.age_years[i]) else 10.0
            if age < 18:
                lines[letter].append(self._line(seqn, 2, 0, 0, 0))
                continue
            if rng.random() < 0.01:
                lines[letter].append(self._line(seqn, 3, 0, 0, 0))
                continue
            u, v = (0.0, 0.0) if self.null_world else self._truth[(DP.COHORT, seqn)]
            a = math.exp(0.085 * (age - 60))
            if planted is not None:
                a *= math.exp(self.planted_distance * planted[i])
            rates = {1: 0.00045 * math.exp(0.25 * u) * a, 2: 0.00045 * math.exp(0.45 * u) * a,
                     3: 0.00025 * math.exp(0.9 * v) * a, 4: 0.00030 * math.exp(0.02 * (age - 60)),
                     5: 0.00012 * math.exp(0.2 * u) * a, 7: 0.00012 * math.exp(0.5 * u + 0.5 * v) * a,
                     10: 0.00050 * math.exp(0.6 * v) * a}
            times = {c: rng.exponential(1 / r) for c, r in rates.items()}
            cause = min(times, key=times.get)
            t = times[cause]
            cens = FU_MAX[letter] - int(rng.integers(0, 10))
            if t < cens:
                lines[letter].append(self._line(seqn, 1, 1, cause, int(t)))
            else:
                lines[letter].append(self._line(seqn, 1, 0, 0, int(cens)))
        tables = {}
        for letter in letters:
            path = folder / DP.MORTALITY_FILE.format(label=DP.CYCLES_9904[letter][3])
            path.write_text("\n".join(lines[letter]) + "\n", encoding="ascii")
            tables[letter] = N.parse_mortality_file(path)
        return R.link_mortality_9904(frame, tables, scope)


# Synthetic outputs of the earlier runs
def make_d2r_fixture_with_outcomes(backend: SyntheticReplicationBackend, parameters: dict, folder: Path) -> dict:
    """Synthetic D2R attempt 3 outputs, including Stage B outcomes, from the real D2R functions on this world."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    log = PIPE.PhaseLog(lambda *a: None)
    backend.authenticate()
    A = backend.stage_a(log)
    stage_a_result, frozen, raw_frozen, scaler, _ = PIPE.stage_a(A, parameters, log)
    frames = backend.nhanes_frames(log)
    states = backend.nhanes_states(frames, log)
    private, b_summary = PIPE.stage_b_scores(frames, states, frozen, raw_frozen, scaler)
    for item in b_summary.values():
        del item["_spread_exact"]
    mortality = backend.mortality(frames)
    outcomes = PIPE.stage_b_outcomes(frames, private, mortality, parameters, log)
    protocol = {"schema": "fabricated-d2r-attempt3-protocol", "status": "frozen_before_any_computation",
                "parameters": json.loads(json.dumps(parameters)),
                "code_sha256": {name: FB.sha256_file(PATHS.D2R_DIR / name) for name in FP.D2R_IMPORTED_CODE},
                "authentication_receipt": backend.d2r_receipt()}
    psha = _write(folder / "protocol.json", protocol)
    aggregate = {"schema": "fabricated-d2r-attempt3-aggregate", "status": "completed", "mode": "selftest_fixture",
                 "protocol_sha256": psha,
                 "result": {"frozen_direction_sha256_before_outcomes": frozen.sha256,
                            "stage_a": json.loads(json.dumps(stage_a_result)),
                            "stage_b": {"cohorts": json.loads(json.dumps(b_summary)),
                                        "outcomes": json.loads(json.dumps(outcomes))}}}
    asha = _write(folder / "aggregate.json", aggregate)
    return {"aggregate": folder / "aggregate.json", "protocol": folder / "protocol.json",
            "aggregate_sha256": asha, "protocol_sha256": psha, "frozen_sha256": frozen.sha256}
