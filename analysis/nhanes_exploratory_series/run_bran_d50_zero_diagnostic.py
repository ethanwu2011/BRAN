"""Classify one rejected score against a synthetic XPORT zero without export."""
from pathlib import Path
import fcntl
import json

import numpy as np
import pandas.io.sas.sas_xport as xport
import run_bran_nhanes_fatigue_d50 as d50
import run_bran_d50_source_diagnostic as prior_diag

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_D50_ZERO_DIAGNOSTIC_ATTEMPT1"
DIAGNOSTIC_PIN = "ee7f518a222cb3d723f78dd69890591fc5789493372e4200ab32f28e696c5ed5"


def classify(exc):
    sentinel = float(xport._parse_float_vec(np.array([bytes(8)], dtype="S8"))[0])
    d50.require(np.isfinite(sentinel) and sentinel != 0)
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        tb = exc.__traceback__
        while tb is not None:
            frame = tb.tb_frame
            if (Path(frame.f_code.co_filename).resolve() ==
                    ROOT / "bran_nhanes_fatigue_source_d50.py" and
                    frame.f_code.co_name == "_dpq_score"):
                value = frame.f_locals.get("number")
                return {"rejected_score_frame_found": True,
                        "matches_synthetic_XPORT_zero":
                            type(value) is float and value == sentinel}
            tb = tb.tb_next
        exc = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return {"rejected_score_frame_found": False,
            "matches_synthetic_XPORT_zero": False}


def main():
    status = "not_completed"
    try:
        with d50.quiet(), d50.LOCK.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            d50.require(not OUT.exists())
            dp = prior_diag.OUT
            d50.require(d50.sha(dp / "protocol.json") == DIAGNOSTIC_PIN)
            dc = d50._read_json(dp / "completed.json")
            d50.require(dc["protocol_sha256"] == DIAGNOSTIC_PIN and
                        dc["aggregate_sha256"] == d50.sha(dp / "aggregate.json"))
            d50.require(d50.sha(d50.OUT / "protocol.json") == prior_diag.PRIOR)
            p = d50._read_json(d50.OUT / "protocol.json")
            d50._validate_protocol(p)
            source, metadata, binding, legacy = d50._source_metadata()
            d50.require(binding == p["source_binding"] and legacy == p["legacy_binding"])
            OUT.mkdir(mode=0o700)
            protocol = {"schema": "bran-d50-zero-diagnostic-v1",
                        "prior_protocol_sha256": prior_diag.PRIOR,
                        "prior_diagnostic_protocol_sha256": DIAGNOSTIC_PIN,
                        "diagnostic_sha256": d50.sha(Path(__file__)),
                        "helper_sha256": d50.sha(Path(prior_diag.__file__)),
                        "xport_decoder_sha256": d50.sha(Path(xport.__file__)),
                        "code_sha256": d50.code_hashes(),
                        "source_binding": binding}
            d50.write_json(OUT / "protocol.json", protocol)
            try:
                private = source.project(metadata, positional=False)
                del private
                result = {"rejected_score_frame_found": False,
                          "matches_synthetic_XPORT_zero": False}
            except Exception as exc:
                result = classify(exc)
            source._authenticate_metadata(metadata)
            d50.require(d50.code_hashes() == protocol["code_sha256"])
            result.update(source_rows_or_values_emitted=False, model_loaded=False,
                          clinical_effect_fitted=False)
            d50.write_json(OUT / "aggregate.json", result)
            d50.write_json(OUT / "completed.json", {
                "status": "completed", "protocol_sha256": d50.sha(OUT / "protocol.json"),
                "aggregate_sha256": d50.sha(OUT / "aggregate.json"),
                "patient_level_output_emitted": False})
            status = "completed"
    except Exception:
        pass
    print(json.dumps({"status": status, "patient_level_output_emitted": False}))
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
