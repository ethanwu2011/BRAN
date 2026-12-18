"""Synthetic worlds and synthetic earlier-run outputs for the F6X selftest. No real participant data.

The world extends the D2R synthetic world with a second latent trait ``v``.
* ``u`` moves red-cell values, the eye block, AI-READI study group, heart,
  cancer and cerebrovascular death.
* ``v`` moves chemistry values, the eye block with a weaker loading, chronic
  lower respiratory and residual-cause death.
  The stand-in encoder carries ``v`` more strongly, so canonical pair 1 tends
  to find ``v`` and pair 2 ``u``. The selftest checks only that both coupled
  pairs pass the Stage A checks, that the uncoupled pairs fail, and that planted
  signals are recovered. It does not check which trait sits in which pair.
* Injury death depends on age only and is the null cause.
* NHANES 2011 to 2014 combined grip falls with the synthetic KNHANES shared
  axis 2, computed by this backend from its own copy of the fixed transform.
KNHANES 2022 and 2023 come from ``knm_fixtures.make_year`` with the
knhanes_modalities stand-in encoder. ``make_d2r_fixture`` and
``make_knm_fixture`` build the earlier-run outputs with the real D2R and
knhanes_modalities pipeline functions, so the replay checks compare the F6X
code against theirs.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

import f6x_paths
import d2r_kernel as K
import d2r_nhanes as N
import d2r_pipeline as PIPE
from d2r_pipeline import StageAData
from d2r_synthetic import CBC_CODE_BY_FIELD, MEANS, SD_LOG, SyntheticBackend
import knm_fixtures as KF
import knm_kernel as KN
import knm_sources as KS
import f6x_bindings as FB
import f6x_knhanes as KH
import f6x_protocol as FP
import f6x_sources as SRC

# Field order is d2r_kernel.BLOOD_FIELDS. u is a red-cell trait, v a chemistry trait.
LOAD_U = np.asarray([0.9, 0.9, 0.3, 0.4, 0.2, 0.0, 0.8, -0.4, 0.4,
                     0.3, 0.2, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.1, 0.0])
LOAD_V = np.asarray([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     -0.8, 0.6, 0.9, -0.6, 0.5, 0.9, 0.8, 0.6, -0.7, 0.5])
KNM_SEED = 7
KNM_N = 2600
ENCODER_SEED = 11


def _labs2(rng, u, v, age, n):
    values = np.full((n, len(N.FIELDS)), np.nan)
    observed = np.zeros((n, len(N.FIELDS)), bool)
    for j, field in enumerate(K.BLOOD_FIELDS):
        col = N.FIELDS.index(field)
        z = LOAD_U[j] * u + LOAD_V[j] * v + 0.15 * (age - 60) / 10 + rng.normal(0, 1, n)
        val = MEANS[field] * np.exp(SD_LOG[field] * z)
        o = rng.random(n) > (0.02 if j < 9 else 0.06)
        values[o, col] = val[o]
        observed[o, col] = True
    for field in ("hemoglobin", "wbc"):
        col = N.FIELDS.index(field)
        missing = ~observed[:, col]
        values[missing, col] = MEANS[field] * np.exp(SD_LOG[field] * rng.normal(0, 1, missing.sum()))
        observed[missing, col] = True
    return values, observed


def knm_blocks(seed: int = KNM_SEED, n: int = KNM_N) -> dict:
    """Synthetic KNHANES 2022 and 2023 blocks through the unchanged assembly code."""
    rng = np.random.default_rng(seed)
    c22, _ = KF.make_year(2022, n, rng, phase5=False)
    c23, _ = KF.make_year(2023, n, rng, phase5=False)
    return {"y2022": KS.assemble_block("y2022", {2022: c22}), "y2023": KS.assemble_block("y2023", {2023: c23})}


class SyntheticDiscoveryBackend(SyntheticBackend):
    kind = "selftest"

    def __init__(self, workdir: Path, seed: int = 20261002, n_aireadi: int = 480, n_0508: int = 6000,
                 n_cycle: int = 2500, knm_seed: int = KNM_SEED):
        super().__init__(workdir, seed=seed, n_aireadi=n_aireadi, n_0508=n_0508, n_cycle=n_cycle, coupled=True)
        self.knm_seed = knm_seed
        self.knm_encoder = KF.FakeEncoder(ENCODER_SEED)
        self._knm = None
        self._extras = None
        self._extras_letters = None

    # Input file hashes
    def d2r_receipt(self) -> dict:
        return SyntheticBackend.authenticate(self)

    def knhanes_receipt(self) -> dict:
        return {"source_receipt": {"mode": "selftest", "fixture_seed": self.knm_seed},
                "c3_model_receipt": {"mode": "selftest", "encoder": "knm_fixtures.FakeEncoder"},
                "c3_model_binding_code_sha256": {"mode": "selftest"}}

    def authenticate(self) -> dict:
        return {"d2r": self.d2r_receipt(), "new_public_files": {"mode": "selftest"}, "knhanes": self.knhanes_receipt()}

    def post_authenticate(self) -> dict:
        return self.authenticate()

    # AI-READI Stage A
    def stage_a(self, log) -> StageAData:
        rng = np.random.default_rng(self.seed + 10)
        n = self.n_aireadi
        u = rng.normal(0, 1, n)
        v = rng.normal(0, 1, n)
        age = rng.uniform(40, 85, n)
        site = rng.choice(np.asarray(["site_a", "site_b", "site_c"]), n, p=(0.35, 0.35, 0.30))
        values, observed = _labs2(rng, u, v, age, n)
        state, _ = self.encoder(values, observed, age)
        state_af, _ = self.encoder(values, observed, age, use_age=False)
        load_u = rng.normal(0, 0.8, K.BLOCK_WIDTH)
        load_v = rng.normal(0, 0.3, K.BLOCK_WIDTH)
        age_load = rng.normal(0, 0.3, K.BLOCK_WIDTH)
        site_eff = {s: rng.normal(0, 0.4, K.BLOCK_WIDTH) for s in ("site_a", "site_b", "site_c")}
        n_img = rng.integers(2, 7, n)
        devices = np.zeros((n, 5))
        for i in range(n):
            mix = {"site_a": (0.6, 0.2, 0.1, 0.1), "site_b": (0.1, 0.6, 0.2, 0.1),
                   "site_c": (0.1, 0.1, 0.6, 0.2)}[site[i]]
            d = rng.choice(4, n_img[i], p=mix)
            devices[i, :4] = np.bincount(d, minlength=4) / n_img[i]
        dev_eff = rng.normal(0, 0.5, (5, K.BLOCK_WIDTH))
        bilateral = (rng.random(n) < 0.9).astype(float)
        eye = (np.outer(u, load_u) + np.outer(v, load_v) + np.outer((age - 60) / 10, age_load)
               + np.stack([site_eff[s] for s in site]) + devices @ dev_eff + rng.normal(0, 1.0, (n, K.BLOCK_WIDTH)))
        eye_af = eye - np.outer((age - 60) / 10, age_load)
        extra = np.column_stack([devices[:, 1:5], np.log1p(n_img), bilateral])
        names = ("device_share_1", "device_share_2", "device_share_3", "device_share_unknown",
                 "log1p_image_count", "bilateral_coverage")
        g = np.digitize(u + rng.normal(0, 1, n), (-0.3, 0.6))
        logv, obs = K.log_labs(values, observed, N.FIELDS)
        return StageAData(
            blood=state[:, K.BLOOD_INDEX].astype(np.float64), eye=eye,
            blood_agefree=state_af[:, K.BLOOD_INDEX].astype(np.float64), eye_agefree=eye_af,
            age=age, site=site, eye_extra=extra, eye_extra_names=names, study_group=g.astype(np.int64),
            eye_disease=rng.random(n) < 0.1, raw_log=logv, raw_observed=obs,
            support={"aireadi_paired_participants_floor20": K.floor20(5 * n), "fold0_heldout_floor20": K.floor20(n),
                     "fold0_both_routes_available_floor20": K.floor20(n),
                     "image_quality_mode": self.image_quality_mode})

    # NHANES frames
    def _people(self, rng, release, n, cap, start, stratum0):
        demo, truth = [], {}
        for i in range(n):
            seqn = start + i
            age = int(rng.integers(30, cap + 1)) if rng.random() > 0.05 else int(rng.integers(1, 18))
            weight = float(rng.lognormal(10, 0.5)) if rng.random() > 0.03 else 0.0
            demo.append(self._demo_row(rng, seqn, release, age, weight, stratum0 + int(rng.integers(0, 15)),
                                       int(rng.integers(1, 3))))
            truth[seqn] = (float(rng.normal(0, 1)), float(rng.normal(0, 1)))
        return demo, truth

    def nhanes_frames(self, log) -> dict:
        rng = np.random.default_rng(self.seed + 20)
        frames = {}
        salt = hashlib.sha256(b"f6x-selftest-salt").digest()
        arrays = {k: [] for k in N.CACHE_KEYS}
        demo_rows, smq_rows = {}, {}
        offset = 0
        for code, (cycle, start, stratum0, cap) in enumerate((("D", 31127, 44, 85), ("E", 41475, 59, 80))):
            release = N.CYCLES_0508[cycle][1]
            demo, truth = self._people(rng, release, self.n_0508 // 2, cap, start, stratum0)
            demo_rows[cycle] = [{k: r[k] for k in N.COVARIATE_DEMO_COLUMNS} for r in demo]
            smq_rows[cycle] = [self._smq_row(rng, r["SEQN"]) for r in demo if r["RIDAGEYR"] >= 20]
            design = [r for r in demo if r["WTMEC2YR"] > 0]
            index = {int(r["SEQN"]): offset + i for i, r in enumerate(design)}
            for r in design:
                arrays["design_weights"].append(r["WTMEC2YR"] / 2)
                arrays["design_psu"].append(hashlib.sha256(f"{cycle}-{r['SDMVSTRA']}-{r['SDMVPSU']}".encode())
                                            .hexdigest())
                arrays["design_stratum"].append(hashlib.sha256(f"{cycle}-{r['SDMVSTRA']}".encode()).hexdigest())
                arrays["design_cycle"].append(code)
            offset += len(design)
            lab_people = [r for r in demo if rng.random() > 0.08]
            uv = np.asarray([truth[int(r["SEQN"])] for r in lab_people])
            ages = np.asarray([r["RIDAGEYR"] for r in lab_people], float)
            values, observed = _labs2(rng, uv[:, 0], uv[:, 1], ages, len(lab_people))
            for i, r in enumerate(lab_people):
                seqn = int(r["SEQN"])
                av, al, au, ak, ae = N.encode_typed_age(N.decode_age("nhanes", r["RIDAGEYR"], cycle=cycle))
                arrays["values"].append(values[i])
                arrays["observed"].append(observed[i])
                arrays["calibration_code"].append(np.zeros(len(N.FIELDS), np.uint8))
                arrays["age_value"].append(av)
                arrays["age_lower"].append(al)
                arrays["age_upper"].append(au)
                arrays["age_kind"].append(ak)
                arrays["age_eligible"].append(ae)
                arrays["weights"].append(r["WTMEC2YR"] / 2)
                arrays["diabetes"].append(False)
                arrays["membership_known"].append(True)
                grade = 1.0 + float(rng.random() < 1 / (1 + math.exp(2.2 - 0.9 * uv[i, 0])))
                arrays["retinal_grade"].append(grade if (ae and rng.random() < 0.85) else math.nan)
                arrays["bmi"].append(27.0)
                arrays["split"].append(int(rng.integers(0, 3)))
                arrays["person_token"].append(N._token(salt, cycle, "person", str(seqn)))
                arrays["cycle"].append(code)
                arrays["design_index"].append(index.get(seqn, -1))
                self._truth[("nhanes_2005_2008", seqn)] = tuple(uv[i])
        packed = {}
        for k, v in arrays.items():
            if k in ("values", "observed", "calibration_code"):
                packed[k] = np.stack(v)
            elif k in ("person_token", "design_psu", "design_stratum"):
                packed[k] = np.asarray(v, dtype="<U64")
            else:
                packed[k] = np.asarray(v)
        packed["age_kind"] = packed["age_kind"].astype(np.int64)
        packed["age_eligible"] = packed["age_eligible"].astype(bool)
        frames["nhanes_2005_2008"] = N.build_frame_0508(packed, demo_rows, smq_rows, salt)
        builds = []
        self._demo_0918 = {}
        for c_index, cycle in enumerate(N.CYCLES_0918):
            release = N.CYCLES_0918[cycle][1]
            demo, truth = self._people(rng, release, self.n_cycle, 80, 51624 + 10000 * c_index, 75 + 15 * c_index)
            self._demo_0918[cycle] = demo
            cbc, chem, smq = [], [], []
            for r in demo:
                if rng.random() < 0.08:
                    continue
                seqn = int(r["SEQN"])
                u, v = truth[seqn]
                values, observed = _labs2(rng, np.asarray([u]), np.asarray([v]), np.asarray([r["RIDAGEYR"]], float), 1)
                row = {"SEQN": r["SEQN"]}
                for field, col in CBC_CODE_BY_FIELD.items():
                    j = N.FIELDS.index(field)
                    row[col] = float(values[0, j]) if observed[0, j] else math.nan
                cbc.append(row)
                if rng.random() > 0.05:
                    crow = {"SEQN": r["SEQN"]}
                    for field, rule in N._RULES.items():
                        j = N.FIELDS.index(field)
                        crow[rule.column] = (float(values[0, j]) if observed[0, j] else math.nan) \
                            if rule.multiplier is not None else float(rng.uniform(10, 40))
                    chem.append(crow)
                if r["RIDAGEYR"] >= 20 and rng.random() > 0.03:
                    smq.append(self._smq_row(rng, r["SEQN"]))
                self._truth[("nhanes_2009_2018", seqn)] = (u, v)
            builds.append(N.build_cycle_0918(cycle, demo, cbc, chem, smq, n_cycles=5))
        frames["nhanes_2009_2018"] = N.pack_cohort_0918(builds)
        return frames

    # Mortality with causes
    def mortality(self, frames) -> dict:
        rng = np.random.default_rng(self._mort_rng_seed)
        fu_max = {"2005_2006": 165, "2007_2008": 141, "2009_2010": 117, "2011_2012": 93, "2013_2014": 69,
                  "2015_2016": 45, "2017_2018": 21}
        labels = {"nhanes_2005_2008": ("2005_2006", "2007_2008"),
                  "nhanes_2009_2018": tuple(N.CYCLES_0918[c][0].replace("-", "_") for c in N.CYCLES_0918)}
        lines = {lab: [] for lab in fu_max}
        for name, frame in frames.items():
            for i in range(frame.n):
                label = labels[name][int(frame.cycle_index[i])]
                seqn = int(frame.seqn[i])
                age = frame.age_years[i] if np.isfinite(frame.age_years[i]) else 10.0
                if age < 18:
                    lines[label].append(self._line(seqn, 2, 0, 0, 0))
                    continue
                if rng.random() < 0.01:
                    lines[label].append(self._line(seqn, 3, 0, 0, 0))
                    continue
                u, v = self._truth[(name, seqn)]
                a = math.exp(0.085 * (age - 60))
                rates = {1: 0.00045 * math.exp(0.25 * u) * a, 2: 0.00045 * math.exp(0.45 * u) * a,
                         3: 0.00025 * math.exp(0.9 * v) * a, 4: 0.00030 * math.exp(0.02 * (age - 60)),
                         5: 0.00012 * math.exp(0.2 * u) * a, 10: 0.00050 * math.exp(0.6 * v) * a}
                times = {c: rng.exponential(1 / r) for c, r in rates.items()}
                cause = min(times, key=times.get)
                t = times[cause]
                cens = fu_max[label] - int(rng.integers(0, 10))
                if t < cens:
                    lines[label].append(self._line(seqn, 1, 1, cause, int(t)))
                else:
                    lines[label].append(self._line(seqn, 1, 0, 0, int(cens)))
        for label, rows in lines.items():
            self._fixture_paths[label].write_text("\n".join(rows) + "\n", encoding="ascii")
        tables = {lab: N.parse_mortality_file(path) for lab, path in self._fixture_paths.items()}
        return {name: N.link_mortality(frame, {i: tables[lab] for i, lab in enumerate(labels[name])})
                for name, frame in frames.items()}

    # KNHANES
    def knhanes_y2022(self, log):
        if self._knm is None:
            self._knm = knm_blocks(self.knm_seed)
        return self._knm["y2022"]

    def knhanes_states(self, physiological: dict) -> np.ndarray:
        state, available = self.knm_encoder.infer(physiological)
        if not available.all():
            raise K.ContractError("f6x_r7_abstained_inside_knhanes_frame")
        return state

    def k13_states(self, physiological: dict):
        return self.knm_encoder.infer(physiological)

    # NHANES extras and grip
    def nhanes_extras(self, frame, letters, need_alt_ast: bool, log) -> SRC.Extras:
        rng = np.random.default_rng(self.seed + 50)
        order = tuple(N.CYCLES_0918)
        fasting, demo, bmx, alt = {}, {}, {}, {}
        for letter in letters:
            code = order.index(letter)
            rows_demo = self._demo_0918[letter]
            keys = {N.nhanes_numeric_key(r["SEQN"]) for r in rows_demo}
            f_rows, d_rows, b_rows, a_rows = [], [], [], []
            cols = FP.DEMO_EXTRA_COLUMNS[letter]
            for r in rows_demo:
                female = r["RIAGENDR"] == 2
                prg = 1.0 if (female and 20 <= r["RIDAGEYR"] < 45 and rng.random() < 0.03) else 2.0
                d = {"SEQN": r["SEQN"], "RIDEXPRG": prg if female and r["RIDAGEYR"] >= 20 else math.nan}
                if "RIDRETH3" in cols:
                    d["RIDRETH3"] = float(rng.choice([1, 2, 3, 4, 6, 7], p=(0.15, 0.1, 0.35, 0.2, 0.15, 0.05)))
                d_rows.append(d)
                if rng.random() < 0.95:
                    hours = float(rng.integers(8, 16)) if rng.random() < 0.55 else float(rng.integers(0, 8))
                    f_rows.append({"SEQN": r["SEQN"], "PHAFSTHR": hours, "PHAFSTMN": float(rng.integers(0, 60))})
                if rng.random() < 0.97:
                    b_rows.append({"SEQN": r["SEQN"], "BMXHT": float(rng.normal(168 - 13 * female, 7)),
                                   "BMXBMI": float(rng.normal(29, 6)) if rng.random() > 0.02 else math.nan})
                a_rows.append({"SEQN": r["SEQN"], "LBXSATSI": float(rng.lognormal(math.log(22), 0.4)),
                               "LBXSASSI": float(rng.lognormal(math.log(23), 0.3))})
            demo[code] = SRC.parse_demo_extra_rows(d_rows, cols)
            fasting[code] = SRC.parse_fastqx_rows(f_rows, keys)
            if letter in FP.PART_A_CYCLES:
                bmx[code] = SRC.parse_bmx_rows(b_rows, keys)
                if need_alt_ast:
                    alt[code] = SRC.parse_alt_ast_rows(a_rows, keys)
        demo_arr = SRC.align(frame, demo, 2)
        bmx_arr = SRC.align(frame, bmx, 2)
        self._extras = SRC.Extras(SRC.align(frame, fasting, 1)[:, 0], np.nan_to_num(demo_arr[:, 0], nan=0.0),
                                  demo_arr[:, 1], bmx_arr[:, 0], bmx_arr[:, 1],
                                  SRC.align(frame, alt, 2) if need_alt_ast else None)
        self._extras_letters = tuple(letters)
        return self._extras

    def _planted_axis(self, frame) -> np.ndarray:
        """Synthetic KNHANES shared axis 2 for NHANES rows, from this backend's own copy of the transform."""
        knm = self.knhanes_y2022(None)
        st = np.asarray(self.knm_encoder.infer(knm.physiological)[0], np.float64)
        t, _, _ = KN.fit_state_transform(st, knm.age, knm.female, knm.healthy)
        dom = SRC.k13_domain(frame, self._extras_letters, self._extras.pregnant)
        phys = SRC.k13_physiology(frame, dom, self._extras.fasting_hours)
        s = np.asarray(self.knm_encoder.infer(phys)[0], np.float64)
        pc2 = t.shared(s)[:, 1]
        out = np.full(frame.n, np.nan)
        out[dom] = (pc2 - pc2.mean()) / pc2.std()
        return out

    def grip(self, frame, letters) -> np.ndarray:
        rng = np.random.default_rng(self.seed + 60)
        planted = self._planted_axis(frame)
        order = tuple(N.CYCLES_0918)
        tables = {}
        for letter in letters:
            code = order.index(letter)
            rows = np.flatnonzero(frame.cycle_index == code)
            seqn_to_row = {int(frame.seqn[i]): i for i in rows}
            mgx = []
            for r in self._demo_0918[letter]:
                seqn = int(r["SEQN"])
                if r["RIDAGEYR"] < 6 or rng.random() < 0.06:
                    continue
                i = seqn_to_row.get(seqn)
                x = planted[i] if (i is not None and np.isfinite(planted[i])) else 0.0
                female = r["RIAGENDR"] == 2
                total = 78 - 26 * female - 0.55 * (r["RIDAGEYR"] - 60) - 5.0 * x + rng.normal(0, 7)
                status = 1.0 if rng.random() > 0.03 else 3.0
                row = {"SEQN": r["SEQN"], "MGDEXSTS": status, "MGDCGSZ": math.nan}
                hands = []
                for h in (1, 2):
                    best = -1.0
                    for t_ in (1, 2, 3):
                        val = max(2.0, total / 2 + rng.normal(0, 1.5)) if status != 3.0 else math.nan
                        row[f"MGXH{h}T{t_}"] = round(val, 1) if np.isfinite(val) else math.nan
                        if np.isfinite(val):
                            best = max(best, row[f"MGXH{h}T{t_}"])
                    hands.append(best)
                if status == 1.0:
                    row["MGDCGSZ"] = round(hands[0] + hands[1], 1)
                mgx.append(row)
            tables[code] = SRC.parse_mgx_rows(mgx, {N.nhanes_numeric_key(r["SEQN"]) for r in self._demo_0918[letter]})
        return SRC.align(frame, tables, 3)


# Synthetic outputs of the earlier runs
def _write(path: Path, value) -> str:
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    return FB.sha256_file(path)


def make_d2r_fixture(backend: SyntheticDiscoveryBackend, parameters: dict, folder: Path) -> dict:
    """Synthetic D2R attempt 3 outputs from the real D2R Stage A and Stage B functions on the same world."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    log = PIPE.PhaseLog(lambda *a: None)
    A = backend.stage_a(log)
    stage_a_result, frozen, raw_frozen, scaler, _ = PIPE.stage_a(A, parameters, log)
    frames = backend.nhanes_frames(log)
    states = backend.nhanes_states(frames, log)
    _, b_summary = PIPE.stage_b_scores(frames, states, frozen, raw_frozen, scaler)
    for item in b_summary.values():
        del item["_spread_exact"]
    protocol = {"schema": "fabricated-d2r-attempt3-protocol", "status": "frozen_before_any_computation",
                "parameters": json.loads(json.dumps(parameters)),
                "code_sha256": {name: FB.sha256_file(f6x_paths.D2R_DIR / name) for name in FP.D2R_IMPORTED_CODE},
                "authentication_receipt": backend.d2r_receipt()}
    psha = _write(folder / "protocol.json", protocol)
    aggregate = {"schema": "fabricated-d2r-attempt3-aggregate", "status": "completed", "mode": "selftest_fixture",
                 "protocol_sha256": psha,
                 "result": {"frozen_direction_sha256_before_outcomes": frozen.sha256,
                            "stage_a": json.loads(json.dumps(stage_a_result)),
                            "stage_b": {"cohorts": json.loads(json.dumps(b_summary)), "outcomes": {}}}}
    asha = _write(folder / "aggregate.json", aggregate)
    return {"aggregate": folder / "aggregate.json", "protocol": folder / "protocol.json",
            "aggregate_sha256": asha, "frozen_sha256": frozen.sha256}


def make_knm_fixture(backend: SyntheticDiscoveryBackend, folder: Path) -> dict:
    """Synthetic knhanes_modalities attempt 1 outputs from the real ``knm_kernel.evaluate`` (point estimates only)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    frames = knm_blocks(backend.knm_seed)
    encoder = KF.FakeEncoder(ENCODER_SEED)
    states = {name: encoder.infer(frames[name].physiological)[0] for name in ("y2022", "y2023")}
    aggregate = KN.evaluate(frames, states, draws=0, minimum_valid=1, seed=1, only=("handgrip_strength",))
    receipt = backend.knhanes_receipt()
    protocol = {"schema": "fabricated-knm-attempt1-protocol", "status": "frozen_before_row_decoding_and_computation",
                "code_sha256": {FP.KNM_PIN_PREFIX + n: FB.sha256_file(f6x_paths.KNM_DIR / n)
                                for n in FP.KNM_IMPORTED_CODE},
                "source": receipt["source_receipt"],
                "model": {"c3_model_binding_receipt": receipt["c3_model_receipt"],
                          "model_binding_code_sha256": receipt["c3_model_binding_code_sha256"]}}
    psha = _write(folder / "protocol.json", protocol)
    aggregate["provenance"] = {"mode": "selftest_fixture", "protocol_sha256": psha}
    asha = _write(folder / "aggregate.json", aggregate)
    return {"aggregate": folder / "aggregate.json", "protocol": folder / "protocol.json",
            "aggregate_sha256": asha, "protocol_sha256": psha}
