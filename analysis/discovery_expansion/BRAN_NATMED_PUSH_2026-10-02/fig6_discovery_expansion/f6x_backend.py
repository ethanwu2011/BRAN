"""Execute-mode backend for F6X, called by ``run_f6x.py --execute`` while it holds the job lock.

It subclasses the unchanged D2R ``RealBackend``. AI-READI Stage A, both NHANES
cohorts with their 19-field states, and mortality linkage run through the
inherited methods exactly as in D2R attempt 3. This class adds

* the KNHANES 2022 frame through the unchanged knhanes_modalities readers
  (``knm_sources.bind_sources``, ``_read_phase9``, ``assemble_block``),
* C3 encoder calls for KNHANES and for NHANES route K13, each run twice and
  required to replay exactly,
* new public NHANES files (MGX, FASTQX, BMX), hashed when they are bound and
  again before every read, and extra columns of DEMO and BIOPRO files that the
  D2R run already hashes.

This module does not print, log or write files.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

import f6x_paths
import d2r_kernel as DK
import d2r_nhanes as N
import d2r_real_backend as RB
from bran_nhanes_source_reader_v1 import nhanes_numeric_key
import f6x_protocol as FP
import f6x_sources as SRC


def require(ok: bool, code: str) -> None:
    if not ok:
        raise DK.ContractError(code)


class DiscoveryBackend(RB.RealBackend):
    kind = "execute"

    def __init__(self, image_quality_mode: str, parts):
        super().__init__(image_quality_mode)
        self.parts = tuple(parts)
        self.need_knhanes = bool(set(self.parts) & {"A", "D"})
        self.knhanes_bound = None
        self.new_files = {}
        self.c3 = None

    # Imports and closure
    def import_modules(self) -> None:
        super().import_modules()
        import importlib
        for name in ("run_bran_community_retinal_c3", "bran_community_retinal_c3", "bran_knhanes_phase5_labs_v1",
                     "knm_kernel", "knm_sources", "knm_protocol"):
            self.modules[name] = importlib.import_module(name)
        if self.need_knhanes:
            for name in ("run_bran_community_bp_preflight_c2", "bran_knhanes_phase9_source",
                         "audit_knhanes_metadata_v1", "bran_community_bp_contract_c1"):
                self.modules[name] = importlib.import_module(name)
            import pandas.io.sas.sas7bdat  # noqa: F401
        self.c3 = self.modules["run_bran_community_retinal_c3"]

    def code_closure(self) -> list:
        names = set(super().code_closure())
        root = RB.ROOT.resolve()
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if not isinstance(path, str):
                continue
            p = Path(path)
            if p.is_absolute() and p.suffix == ".py" and p.resolve().parent == root:
                names.add(p.name)
        return sorted(n for n in names if (RB.ROOT / n).is_file())

    # Input file hashes
    def _header(self, path: Path, columns) -> None:
        reader_cls = self.modules["bran_nhanes_header_extension_v1"].HeaderOnlyXportReader
        header_types = self.modules["audit_bran_nhanes_subtype_headers_v1"]._header_types
        with reader_cls(path) as reader:
            types = header_types(reader)
        for column in columns:
            require(types.get(column) == "numeric", "f6x_xport_header_missing_" + column)

    def _required_new_files(self) -> list:
        labels = []
        for part in self.parts:
            for label in FP.PART_FILES[part]:
                if label not in labels:
                    labels.append(label)
        return labels

    def authenticate(self) -> dict:
        base = super().authenticate()
        files = {}
        for label in self._required_new_files():
            path = FP.new_file_path(label)
            require(path.is_file() and not path.is_symlink(), "f6x_public_file_missing_" + label)
            self._header(path, FP.FILE_COLUMNS[label])
            files[label] = {"path": str(path), "sha256": RB.sha256_file(path), "source_url": FP.new_file_url(label)}
        letters = set()
        if "A" in self.parts:
            letters |= set(FP.PART_A_CYCLES)
        if "D" in self.parts:
            letters |= set(FP.PART_D_CYCLES)
        for letter in sorted(letters):
            self._header(Path(self.files["demo_" + letter.lower()]["path"]), FP.DEMO_EXTRA_COLUMNS[letter])
        if "A" in self.parts:
            for letter in FP.PART_A_CYCLES:
                self._header(Path(self.files["biopro_" + letter.lower()]["path"]), FP.ALT_AST_COLUMNS)
        self.new_files = files
        knhanes = None
        if self.need_knhanes:
            self.knhanes_bound = self.modules["knm_sources"].bind_sources()
            knhanes = {"source_receipt": self.knhanes_bound["receipt"],
                       "c3_model_receipt": self.model_receipt,
                       "c3_model_binding_code_sha256": self.model_binding["code_sha256"]}
        return {"d2r": base, "new_public_files": files, "knhanes": knhanes}

    def post_authenticate(self) -> dict:
        base = super().post_authenticate()
        for label, item in self.new_files.items():
            require(RB.sha256_file(Path(item["path"])) == item["sha256"], "f6x_post_public_file_changed_" + label)
        knhanes = None
        if self.need_knhanes:
            bound = self.modules["knm_sources"].bind_sources()
            require(bound["receipt"] == self.knhanes_bound["receipt"], "f6x_post_knhanes_receipt_changed")
            b, r = self.modules["run_bran_community_retinal_c3"].model_binding()
            require(b == self.model_binding and r == self.model_receipt, "f6x_post_c3_binding_changed")
            knhanes = {"source_receipt": bound["receipt"], "c3_model_receipt": r,
                       "c3_model_binding_code_sha256": b["code_sha256"]}
        return {"d2r": base, "new_public_files": self.new_files, "knhanes": knhanes}

    # KNHANES
    def knhanes_y2022(self, log):
        require(self.knhanes_bound is not None, "f6x_knhanes_not_authenticated")
        from pandas.io.sas.sas7bdat import SAS7BDATReader
        KS = self.modules["knm_sources"]
        log.progress("knhanes_transform_rebuild", "reading the 2022 ALL table")
        cols = KS._read_phase9(self.knhanes_bound["phase9"], 2022, KS.required_for(2022, "all"), SAS7BDATReader)
        return KS.assemble_block("y2022", {2022: cols})

    def _infer_twice(self, physiological: dict):
        first = self.c3.infer(dict(physiological), self.model_binding)
        second = self.c3.infer(dict(physiological), self.model_binding)
        require(np.array_equal(first.state, second.state) and np.array_equal(first.available, second.available),
                "f6x_c3_checkpoint_replay_not_exact")
        return np.asarray(first.state), np.asarray(first.available, bool)

    def knhanes_states(self, physiological: dict) -> np.ndarray:
        state, available = self._infer_twice(physiological)
        expected = np.asarray(physiological["observed"], bool).any(1)
        require(np.array_equal(available, expected) and available.all(), "f6x_r7_abstained_inside_knhanes_frame")
        return state

    def k13_states(self, physiological: dict):
        return self._infer_twice(physiological)

    # NHANES extras and grip
    def _project(self, path, columns, expected_sha256: str):
        require(RB.sha256_file(Path(path)) == expected_sha256, "f6x_source_changed_before_read")
        reader = self.modules["bran_nhanes_source_reader_v1"].iter_xport_projection
        return list(reader(Path(path), tuple(columns), max_rows=2_000_000))

    def _demo_keys(self, letter: str) -> set:
        item = self.files["demo_" + letter.lower()]
        return {nhanes_numeric_key(r["SEQN"]) for r in self._project(item["path"], ("SEQN",), item["sha256"])}

    def nhanes_extras(self, frame, letters, need_alt_ast: bool, log) -> SRC.Extras:
        order = tuple(N.CYCLES_0918)
        fasting, demo, bmx, alt = {}, {}, {}, {}
        for letter in letters:
            log.progress("nhanes_route_k13", "outcome-free extras cycle " + letter)
            code, c = order.index(letter), letter.lower()
            keys = self._demo_keys(letter)
            d = self.files["demo_" + c]
            demo[code] = SRC.parse_demo_extra_rows(self._project(d["path"], FP.DEMO_EXTRA_COLUMNS[letter],
                                                                 d["sha256"]), FP.DEMO_EXTRA_COLUMNS[letter])
            f = self.new_files["fastqx_" + c]
            fasting[code] = SRC.parse_fastqx_rows(self._project(f["path"], FP.FASTQX_COLUMNS, f["sha256"]), keys)
            if "bmx_" + c in self.new_files:
                b = self.new_files["bmx_" + c]
                bmx[code] = SRC.parse_bmx_rows(self._project(b["path"], FP.BMX_COLUMNS, b["sha256"]), keys)
            if need_alt_ast and letter in FP.PART_A_CYCLES:
                bp = self.files["biopro_" + c]
                alt[code] = SRC.parse_alt_ast_rows(self._project(bp["path"], FP.ALT_AST_COLUMNS, bp["sha256"]), keys)
        demo_arr = SRC.align(frame, demo, 2)
        bmx_arr = SRC.align(frame, bmx, 2)
        return SRC.Extras(SRC.align(frame, fasting, 1)[:, 0], np.nan_to_num(demo_arr[:, 0], nan=0.0), demo_arr[:, 1],
                          bmx_arr[:, 0], bmx_arr[:, 1], SRC.align(frame, alt, 2) if need_alt_ast else None)

    def grip(self, frame, letters) -> np.ndarray:
        order = tuple(N.CYCLES_0918)
        tables = {}
        for letter in letters:
            c = letter.lower()
            keys = self._demo_keys(letter)
            m = self.new_files["mgx_" + c]
            tables[order.index(letter)] = SRC.parse_mgx_rows(self._project(m["path"], FP.MGX_COLUMNS, m["sha256"]),
                                                             keys)
        return SRC.align(frame, tables, 3)
