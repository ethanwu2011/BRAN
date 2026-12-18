"""One unchanged source projection with closed code-only exception diagnostics."""
from pathlib import Path
import fcntl
import json
import traceback

import run_bran_nhanes_fatigue_d50 as d50

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_D50_SOURCE_DIAGNOSTIC_ATTEMPT1"
PRIOR = "ccc42117f74875031fb0ebd56de08b4a9124409bb053b08851d2fb6652b53151"


def closed_chain(exc):
    allowed = {(ROOT / name).resolve(): name for name in d50.CODE}
    seen, result = set(), []
    while exc is not None and id(exc) not in seen and len(result) < 12:
        seen.add(id(exc))
        frames = [{"file": allowed[Path(frame.filename).resolve()],
                   "line": frame.lineno, "function": frame.name}
                  for frame in traceback.extract_tb(exc.__traceback__)
                  if Path(frame.filename).resolve() in allowed][-12:]
        name = type(exc).__name__
        if name not in {"ValueError", "TypeError", "KeyError", "OSError",
                        "RuntimeError", "AssertionError", "AttributeError"}:
            name = "Exception"
        result.append({"exception_class": name, "code_frames": frames})
        exc = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    return result


def main():
    status = "not_completed"
    try:
        with d50.quiet(), d50.LOCK.open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            d50.require(not OUT.exists())
            d50.require({p.name for p in d50.OUT.iterdir()} ==
                        {"protocol.json", "progress.json", "failure.json"})
            d50.require(d50.sha(d50.OUT / "protocol.json") == PRIOR)
            prior = d50._read_json(d50.OUT / "protocol.json")
            d50._validate_protocol(prior)
            source, metadata, binding, legacy = d50._source_metadata()
            d50.require(binding == prior["source_binding"] and
                        legacy == prior["legacy_binding"])
            OUT.mkdir(mode=0o700)
            protocol = {
                "schema": "bran-d50-source-diagnostic-v1",
                "prior_protocol_sha256": PRIOR,
                "prior_failure_sha256": d50.sha(d50.OUT / "failure.json"),
                "code_sha256": d50.code_hashes(),
                "diagnostic_sha256": d50.sha(Path(__file__)),
                "source_binding": binding,
                "model_inference_permitted": False,
                "effect_fitting_permitted": False,
            }
            d50.write_json(OUT / "protocol.json", protocol)
            try:
                private = source.project(metadata, positional=False)
                del private
                result = {"status": "source_projection_passed", "exception_chain": []}
            except Exception as exc:
                result = {"status": "source_projection_failed",
                          "exception_chain": closed_chain(exc)}
            source._authenticate_metadata(metadata)
            d50.require(d50.code_hashes() == protocol["code_sha256"])
            result.update(source_rows_or_values_emitted=False,
                          model_loaded=False, clinical_effect_fitted=False)
            d50.write_json(OUT / "aggregate.json", result)
            d50.write_json(OUT / "completed.json", {
                "status": "completed",
                "protocol_sha256": d50.sha(OUT / "protocol.json"),
                "aggregate_sha256": d50.sha(OUT / "aggregate.json"),
                "patient_level_output_emitted": False,
            })
            status = "completed"
    except Exception:
        pass
    print(json.dumps({"status": status, "patient_level_output_emitted": False}))
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
