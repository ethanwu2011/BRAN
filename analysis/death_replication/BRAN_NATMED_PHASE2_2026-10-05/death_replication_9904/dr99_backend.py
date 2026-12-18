"""Execute-mode backend for DR99, called by ``run_dr99.py --execute`` while it holds the job lock.

It subclasses the unchanged F6X ``DiscoveryBackend``, itself a subclass of the
unchanged D2R ``RealBackend``. AI-READI Stage A, the discovery-era NHANES
frames and states, the KNHANES rebuild and the 2009 to 2018 route K13 run
through the inherited methods exactly as in D2R attempt 3 and F6X attempt 2.
This class adds the NHANES 1999 to 2004 files. Each one is hashed and its
XPORT header checked when it is bound, hashed again before every read, and
hashed again after the run.

This module does not print, log or write files.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import dr99_paths  # noqa: F401
import d2r_kernel as DK
import d2r_nhanes as N
import d2r_real_backend as RB
import f6x_backend as BE
import f6x_sources as SRC
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
import dr99_nhanes as R
import dr99_protocol as DP


def require(ok: bool, code: str) -> None:
    if not ok:
        raise DK.ContractError(code)


class ReplicationBackend(BE.DiscoveryBackend):
    kind = "execute"

    def __init__(self, image_quality_mode: str, parts):
        # F6X part D binds KNHANES and FASTQX F to J, which gate H0 needs. Part R needs neither.
        super().__init__(image_quality_mode, ("D",) if "H" in parts else ())
        self.dr99_parts = tuple(parts)
        self.files9904 = {}

    # Input file hashes
    def _header9904(self, label: str, path: Path, columns) -> None:
        reader_cls = self.modules["bran_nhanes_header_extension_v1"].HeaderOnlyXportReader
        header_types = self.modules["audit_bran_nhanes_subtype_headers_v1"]._header_types
        with reader_cls(path) as reader:
            types = header_types(reader)
        for column in columns:
            require(types.get(column) == "numeric", "dr99_xport_header_missing_" + label + "_" + column)

    def authenticate(self) -> dict:
        base = super().authenticate()
        files = {}
        for label, path, url, columns in DP.required_files(self.dr99_parts):
            require(path.is_file() and not path.is_symlink(), "dr99_public_file_missing_" + label)
            if columns is not None:
                self._header9904(label, path, columns)
            files[label] = {"path": str(path), "sha256": RB.sha256_file(path), "source_url": url}
        self.files9904 = files
        return {"f6x": base, "nhanes_1999_2004_files": files}

    def post_authenticate(self) -> dict:
        base = super().post_authenticate()
        for label, item in self.files9904.items():
            require(RB.sha256_file(Path(item["path"])) == item["sha256"], "dr99_post_source_changed_" + label)
        return {"f6x": base, "nhanes_1999_2004_files": self.files9904}

    # NHANES 1999 to 2004
    def _read9904(self, kind: str, letter: str, columns=None):
        item = self.files9904[DP.file_label(kind, letter)]
        return self._project(item["path"], tuple(columns or DP.file_columns(kind, letter)), item["sha256"])

    def nhanes_9904(self, log) -> R.Cohort9904:
        builds = []
        for letter in DP.CYCLES_9904:
            log.progress("nhanes_1999_2004_inputs_outcome_free", "cycle " + letter)
            rows = {kind: self._read9904(kind, letter) for kind in DP.PART_R_KINDS}
            builds.append(R.build_cycle_9904(letter, rows["demo"], rows["cbc"], rows["bio"], rows["smq"]))
            del rows
        return R.pack_cohort_9904(builds)

    def fasting_9904(self, cohort: R.Cohort9904, log) -> np.ndarray:
        tables = {}
        for i, letter in enumerate(DP.CYCLES_9904):
            log.progress("nhanes_1999_2004_route_k13", "fasting cycle " + letter)
            keys = {nhanes_numeric_key(r["SEQN"]) for r in self._read9904("demo", letter, ("SEQN",))}
            tables[i] = R.parse_ph_rows(self._read9904("ph", letter), keys)
        return SRC.align(cohort.frame, tables, 1)[:, 0]

    def mortality_9904(self, cohort: R.Cohort9904, scope: np.ndarray):
        tables = {}
        for letter in DP.CYCLES_9904:
            item = self.files9904[DP.mortality_label(letter)]
            path = Path(item["path"])
            require(RB.sha256_file(path) == item["sha256"], "dr99_mortality_changed_before_read")
            tables[letter] = N.parse_mortality_file(path)
        return R.link_mortality_9904(cohort.frame, tables, scope)
