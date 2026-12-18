"""Synthetic fixtures for the D2R selftest. No real participant data.

The synthetic world plants one latent trait ``u`` that moves 19 blood values,
the eye block, the AI-READI study group, all-cause and cardiovascular death and
retinopathy, but not injury death. A fixed random nonlinear map stands in for
the fixed encoder so the projection code path is exercised end to end. Row
dictionaries mimic the XPORT projections, and mortality fixtures are written as
fixed-width text in the NCHS 2019 public-use layout and parsed back.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

import d2r_kernel as K
import d2r_nhanes as N
from d2r_pipeline import StageAData

MEANS = {"hct": 42.0, "hemoglobin": 14.0, "mch": 30.0, "mchc": 34.0, "mcv": 90.0, "plt": 250.0,
         "rbc": 4.7, "rdw": 13.0, "wbc": 7.0, "albumin": 4.2, "bilirubin_total": 0.6, "bun": 15.0,
         "carbon_dioxide_total": 25.0, "chloride": 103.0, "creatinine": 0.9, "glucose": 100.0,
         "potassium": 4.2, "protein_total": 7.1, "sodium": 140.0}
SD_LOG = {"hct": 0.08, "hemoglobin": 0.08, "mch": 0.06, "mchc": 0.03, "mcv": 0.06, "plt": 0.25,
          "rbc": 0.08, "rdw": 0.08, "wbc": 0.28, "albumin": 0.07, "bilirubin_total": 0.4, "bun": 0.3,
          "carbon_dioxide_total": 0.08, "chloride": 0.03, "creatinine": 0.25, "glucose": 0.2,
          "potassium": 0.08, "protein_total": 0.06, "sodium": 0.02}
CBC_CODE_BY_FIELD = {field: code for code, field in N.NHANES_CBC_CODES.items()}


def _labs(rng, u, age, n):
    """Return values21 (NaN missing), observed21 for synthetic participants."""
    values = np.full((n, len(N.FIELDS)), np.nan)
    observed = np.zeros((n, len(N.FIELDS)), bool)
    loading = np.linspace(-0.6, 0.9, len(K.BLOOD_FIELDS))
    for j, field in enumerate(K.BLOOD_FIELDS):
        col = N.FIELDS.index(field)
        z = loading[j] * u + 0.15 * (age - 60) / 10 + rng.normal(0, 1, n)
        v = MEANS[field] * np.exp(SD_LOG[field] * z)
        o = rng.random(n) > (0.02 if j < 9 else 0.06)
        values[o, col] = v[o]
        observed[o, col] = True
    # Two CBC fields are always present, matching the anchor rule.
    for field in ("hemoglobin", "wbc"):
        col = N.FIELDS.index(field)
        missing = ~observed[:, col]
        z = rng.normal(0, 1, missing.sum())
        values[missing, col] = MEANS[field] * np.exp(SD_LOG[field] * z)
        observed[missing, col] = True
    return values, observed


class SyntheticEncoder:
    """Fixed nonlinear stand-in for the clinical-only route of the trained encoder."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0, 0.35, (K.STATE_WIDTH, len(K.BLOOD_FIELDS)))
        self.v = rng.normal(0, 0.3, K.STATE_WIDTH)
        self.b = rng.normal(0, 0.2, K.STATE_WIDTH)

    def __call__(self, values21, observed21, age_years, use_age=True):
        logv, obs = K.log_labs(values21, observed21, N.FIELDS)
        z = np.zeros(logv.shape)
        for j, field in enumerate(K.BLOOD_FIELDS):
            z[obs[:, j], j] = (logv[obs[:, j], j] - math.log(MEANS[field])) / SD_LOG[field]
        a = (np.asarray(age_years) - 60) / 10 if use_age else np.zeros(len(z))
        state = np.tanh(z @ self.w.T / 3 + np.outer(a, self.v) + self.b).astype(np.float32)
        available = obs.any(axis=1)
        state[~available] = 0
        return state, available


class SyntheticBackend:
    kind = "selftest"

    def __init__(self, workdir: Path, seed: int = 20261001, n_aireadi: int = 420, n_0508: int = 5000,
                 n_cycle: int = 1500, coupled: bool = True, image_quality_mode: str = "acquisition_proxy"):
        self.workdir = Path(workdir)
        self.seed = seed
        self.n_aireadi = n_aireadi
        self.n_0508 = n_0508
        self.n_cycle = n_cycle
        self.coupled = coupled
        self.image_quality_mode = image_quality_mode
        self.encoder = SyntheticEncoder(seed + 1)
        self._truth = {}
        self._fixture_paths = {}

    # Input file hashes
    def authenticate(self) -> dict:
        if not self._fixture_paths:
            self._write_mortality_fixtures()
        return {"mode": "selftest", "fixture_seed": self.seed, "coupled_world": self.coupled,
                "image_quality_mode": self.image_quality_mode, "real_data_used": False}

    def post_authenticate(self) -> dict:
        return self.authenticate()

    def code_closure(self) -> list:
        return []

    # Stage A
    def stage_a(self, log) -> StageAData:
        if self.image_quality_mode == "technical":
            raise K.ContractError("d2r_image_quality_technical_score_unbound")
        rng = np.random.default_rng(self.seed + 10)
        n = self.n_aireadi
        u = rng.normal(0, 1, n)
        age = rng.uniform(40, 85, n)
        site = rng.choice(np.asarray(["site_a", "site_b", "site_c"]), n, p=(0.35, 0.35, 0.30))
        values, observed = _labs(rng, u, age, n)
        state, available = self.encoder(values, observed, age)
        state_af, _ = self.encoder(values, observed, age, use_age=False)
        u_eye = u if self.coupled else rng.normal(0, 1, n)
        load = rng.normal(0, 0.5, K.BLOCK_WIDTH)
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
        eye = (np.outer(u_eye, load) + np.outer((age - 60) / 10, age_load)
               + np.stack([site_eff[s] for s in site]) + devices @ dev_eff
               + rng.normal(0, 1.0, (n, K.BLOCK_WIDTH)))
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
            support={"aireadi_paired_participants_floor20": K.floor20(5 * n),
                     "fold0_heldout_floor20": K.floor20(n),
                     "fold0_both_routes_available_floor20": K.floor20(n),
                     "image_quality_mode": self.image_quality_mode})

    # Stage B
    def _demo_row(self, rng, seqn, release, age, weight, stratum, psu):
        return {"SEQN": float(seqn), "SDDSRVYR": float(release), "RIDAGEYR": float(age),
                "RIAGENDR": float(rng.integers(1, 3)), "RIDRETH1": float(rng.integers(1, 6)),
                "DMDEDUC2": float(rng.choice([1, 2, 3, 4, 5, 9])) if age >= 20 else math.nan,
                "INDFMPIR": float(rng.uniform(0, 5)) if rng.random() > 0.08 else math.nan,
                "WTMEC2YR": float(weight), "SDMVPSU": float(psu), "SDMVSTRA": float(stratum)}

    def _smq_row(self, rng, seqn):
        ever = rng.choice([1, 2], p=(0.45, 0.55))
        return {"SEQN": float(seqn), "SMQ020": float(ever),
                "SMQ040": float(rng.choice([1, 2, 3])) if ever == 1 else math.nan}

    def _cycle_people(self, rng, cycle, release, n, cap, start_seqn, stratum0):
        """Return demo rows, lab truth and latent trait for one synthetic cycle."""
        demo, truth = [], {}
        for i in range(n):
            seqn = start_seqn + i
            age = int(rng.integers(30, cap + 1)) if rng.random() > 0.05 else int(rng.integers(1, 18))
            weight = float(rng.lognormal(10, 0.5)) if rng.random() > 0.03 else 0.0
            stratum = stratum0 + int(rng.integers(0, 15))
            psu = int(rng.integers(1, 3))
            demo.append(self._demo_row(rng, seqn, release, age, weight, stratum, psu))
            truth[seqn] = float(rng.normal(0, 1))
        return demo, truth

    def nhanes_frames(self, log) -> dict:
        rng = np.random.default_rng(self.seed + 20)
        frames = {}
        # 2005 to 2008 through the cache format and the salted token join.
        salt = hashlib.sha256(b"d2r-selftest-salt").digest()
        arrays = {k: [] for k in N.CACHE_KEYS}
        demo_rows, smq_rows = {}, {}
        design_offset = 0
        for cycle_code, (cycle, start, stratum0, cap) in enumerate((("D", 31127, 44, 85), ("E", 41475, 59, 80))):
            release = N.CYCLES_0508[cycle][1]
            demo, truth = self._cycle_people(rng, cycle, release, self.n_0508 // 2, cap, start, stratum0)
            demo_rows[cycle] = [{k: r[k] for k in N.COVARIATE_DEMO_COLUMNS} for r in demo]
            smq_rows[cycle] = [self._smq_row(rng, r["SEQN"]) for r in demo if r["RIDAGEYR"] >= 20]
            design = [r for r in demo if r["WTMEC2YR"] > 0]
            index = {int(r["SEQN"]): design_offset + i for i, r in enumerate(design)}
            for r in design:
                arrays["design_weights"].append(r["WTMEC2YR"] / 2)
                arrays["design_psu"].append(hashlib.sha256(f"{cycle}-{r['SDMVSTRA']}-{r['SDMVPSU']}".encode())
                                            .hexdigest())
                arrays["design_stratum"].append(hashlib.sha256(f"{cycle}-{r['SDMVSTRA']}".encode()).hexdigest())
                arrays["design_cycle"].append(cycle_code)
            design_offset += len(design)
            lab_people = [r for r in demo if rng.random() > 0.08]
            u = np.asarray([truth[int(r["SEQN"])] for r in lab_people])
            ages = np.asarray([r["RIDAGEYR"] for r in lab_people])
            values, observed = _labs(rng, u, ages, len(lab_people))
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
                grade = 1.0 + float(rng.random() < 1 / (1 + math.exp(2.2 - 0.9 * u[i])))
                arrays["retinal_grade"].append(grade if (ae and rng.random() < 0.85) else math.nan)
                arrays["bmi"].append(27.0)
                arrays["split"].append(int(rng.integers(0, 3)))
                arrays["person_token"].append(N._token(salt, cycle, "person", str(seqn)))
                arrays["cycle"].append(cycle_code)
                arrays["design_index"].append(index.get(seqn, -1))
                self._truth[("nhanes_2005_2008", seqn)] = u[i]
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
        # 2009 to 2018 through the new cycle builder.
        builds = []
        for c_index, cycle in enumerate(N.CYCLES_0918):
            release = N.CYCLES_0918[cycle][1]
            start = 51624 + 10000 * c_index
            demo, truth = self._cycle_people(rng, cycle, release, self.n_cycle, 80, start, 75 + 15 * c_index)
            cbc, chem, smq = [], [], []
            for r in demo:
                if rng.random() < 0.08:
                    continue
                seqn = int(r["SEQN"])
                u = truth[seqn]
                values, observed = _labs(rng, np.asarray([u]), np.asarray([r["RIDAGEYR"]]), 1)
                row = {"SEQN": r["SEQN"]}
                for field, code in CBC_CODE_BY_FIELD.items():
                    j = N.FIELDS.index(field)
                    row[code] = float(values[0, j]) if observed[0, j] else math.nan
                if rng.random() < 0.01:
                    for code in list(row)[1:-1]:
                        row[code] = math.nan  # fewer than two CBC values, must be skipped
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
                self._truth[("nhanes_2009_2018", seqn)] = u
            builds.append(N.build_cycle_0918(cycle, demo, cbc, chem, smq, n_cycles=5))
        frames["nhanes_2009_2018"] = N.pack_cohort_0918(builds)
        return frames

    def nhanes_states(self, frames, log) -> dict:
        out = {}
        for name, frame in frames.items():
            age = np.where(np.isfinite(frame.age_years), frame.age_years, 60.0)
            out[name] = self.encoder(frame.values21, frame.observed21, age)
        return out

    # Outcomes
    def _write_mortality_fixtures(self):
        fixtures = self.workdir / "fixtures" / "mort"
        fixtures.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(self.seed + 30)
        labels = {0: "2005_2006", 1: "2007_2008"}
        labels.update({2 + i: N.CYCLES_0918[c][0].replace("-", "_") for i, c in enumerate(N.CYCLES_0918)})
        self._fixture_paths = {lab: fixtures / N.MORTALITY_FILE.format(label=lab) for lab in labels.values()}
        self._mort_rng_seed = int(rng.integers(1 << 30))

    def _line(self, seqn, elig, mort, ucod, months):
        line = [" "] * 48
        s = f"{seqn:>6d}"
        line[0:6] = list(s)
        line[14] = str(elig)
        if elig == 1:
            line[15] = str(mort)
            if mort == 1:
                line[16:19] = list(f"{ucod:03d}")
            line[42:45] = list(f"{months:>3d}")
            line[45:48] = list(f"{months:>3d}")
        return "".join(line)

    def mortality(self, frames) -> dict:
        rng = np.random.default_rng(self._mort_rng_seed)
        fu_max = {"2005_2006": 165, "2007_2008": 141, "2009_2010": 117, "2011_2012": 93, "2013_2014": 69,
                  "2015_2016": 45, "2017_2018": 21}
        cohort_labels = {"nhanes_2005_2008": ("2005_2006", "2007_2008"),
                         "nhanes_2009_2018": tuple(N.CYCLES_0918[c][0].replace("-", "_") for c in N.CYCLES_0918)}
        lines = {lab: [] for lab in fu_max}
        for name, frame in frames.items():
            for i in range(frame.n):
                label = cohort_labels[name][int(frame.cycle_index[i])]
                seqn = int(frame.seqn[i])
                age = frame.age_years[i] if np.isfinite(frame.age_years[i]) else 10.0
                if age < 18:
                    lines[label].append(self._line(seqn, 2, 0, 0, 0))
                    continue
                if rng.random() < 0.01:
                    lines[label].append(self._line(seqn, 3, 0, 0, 0))
                    continue
                u = self._truth[(name, seqn)]
                # Competing causes. Injury death is independent of the latent trait.
                rate = 0.0009 * math.exp(0.35 * u + 0.085 * (age - 60))
                t_main = rng.exponential(1 / rate)
                t_injury = rng.exponential(1 / (0.00030 * math.exp(0.02 * (age - 60))))
                t = min(t_main, t_injury)
                cens = fu_max[label] - rng.integers(0, 10)
                if t < cens:
                    if t_injury < t_main:
                        ucod = 4
                    else:
                        p_cvd = 1 / (1 + math.exp(1.0 - 0.4 * u))
                        ucod = 1 if rng.random() < 0.8 * p_cvd else 2
                    lines[label].append(self._line(seqn, 1, 1, ucod, int(t)))
                else:
                    lines[label].append(self._line(seqn, 1, 0, 0, int(cens)))
        for label, rows in lines.items():
            self._fixture_paths[label].write_text("\n".join(rows) + "\n", encoding="ascii")
        tables = {lab: N.parse_mortality_file(path) for lab, path in self._fixture_paths.items()}
        out = {}
        for name, frame in frames.items():
            by_cycle = {i: tables[lab] for i, lab in enumerate(cohort_labels[name])}
            out[name] = N.link_mortality(frame, by_cycle)
        return out
