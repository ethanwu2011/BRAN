"""Runner for the CF1C exam source support check. It looks at no model performance and searches no endpoints."""
import fcntl
import json
from pathlib import Path

import numpy as np

import bran_community_exam_cf1c as kernel
import bran_community_field_crosswalk_cf1b as crosswalk
import run_bran_community_function_support_v2 as source
from run_bran_community_function_support_v3 import select_eligible_cohorts
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_COMMUNITY_EXAM_CF1C_ATTEMPT1"
CROSSWALK_PROTOCOL = "b92ee2fc0b999fae0c13482e53f761732c56c28ff5aac4e66ea71a69da137895"
CODE = (Path(__file__).name, "bran_community_exam_cf1c.py", "test_bran_community_exam_cf1c.py",
        "bran_community_function_support_v1.py", "run_bran_community_function_support_v2.py",
        "run_bran_community_function_support_v3.py", "bran_community_field_crosswalk_cf1b.py")
FLAGS = {"patient_level_output_emitted": False, "counts_or_values_emitted": False,
         "models_fitted": 0, "performance_inspected": False, "study_admitted": False}


def metadata():
    p = crosswalk.OUT
    source.require(sha(p / "protocol.json") == CROSSWALK_PROTOCOL
                   and (p / "completed.json").is_file() and not (p / "failure.json").exists())
    a, c, q = [source.read(p / name) for name in ("aggregate.json", "completed.json", "protocol.json")]
    crosswalk.validate(a["report"])
    source.require(c["aggregate_sha256"] == sha(p / "aggregate.json")
                   and c["protocol_sha256"] == a["protocol_sha256"] == CROSSWALK_PROTOCOL)
    source.require(all(sha(ROOT / name) == pin for name, pin in q["code_sha256"].items()))
    source.require(all(a["report"][name]["supported_source_field_identifiers"] == [alias]
                       for name, alias in kernel.ALIASES.items()))
    return sha(p / "aggregate.json")


def run():
    phase, created = "authentication", False
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                source.require(not OUT.exists() and not OUT.is_symlink())
                p, paths, pins = source.authenticate()
                mapping = metadata()
                description = Path(p["data_roots"]["dataset_root"]) / "dataset_description.json"
                source.require(sha(description) == "adda335b85853cb91aa49f4830d18cb0da6466c7eafeb9550c79dd71972e43fb")
                OUT.mkdir(mode=0o700)
                created = True
                q = {"schema": "bran-community-exam-cf1c-protocol-v1",
                    "source_protocol_sha256": source.SOURCE_PIN, "source_sha256": pins,
                    "source_version": "3.0.0", "description_sha256": sha(description),
                    "code_sha256": {name: sha(ROOT / name) for name in CODE},
                    "crosswalk_protocol_sha256": CROSSWALK_PROTOCOL, "crosswalk_aggregate_sha256": mapping,
                    "field_aliases": kernel.ALIASES, "parameters": kernel.PARAMETERS,
                    "fold_hashes": {"outer": p["authentication"]["outer_fold_sha256"],
                                    "inner": p["authentication"]["inner_fold_sha256"]}, **FLAGS}
                write_json(OUT / "protocol.json", q)
                phase = "canonical_context"
                from bran_disease_structure_experiment_v1 import _context
                ctx, folds, ids, _ = _context(ROOT, p)
                cohorts = {"canonical_population": np.ones(len(ids), bool), **select_eligible_cohorts(ctx, folds)}
                phase = "index_visits"
                with paths["participants"].open(newline="", encoding="utf-8-sig") as a, paths["visits"].open(newline="", encoding="utf-8-sig") as b:
                    index = kernel.prior.index_visits(a, b, ids)
                phase = "source_score_consistency"
                with paths["measurement"].open(newline="", encoding="utf-8-sig") as handle:
                    exam = kernel.parse(handle, index, ids)
                report = kernel.summarize(exam, folds, cohorts)
                phase = "post_authentication"
                source.require(source.authenticate() == (p, paths, pins) and metadata() == mapping)
                source.require(all(sha(ROOT / name) == pin for name, pin in q["code_sha256"].items()))
                a = {"schema": "bran-community-exam-cf1c-aggregate-v1", "report": report,
                    "protocol_sha256": sha(OUT / "protocol.json"), "source_postauthenticated": True, **FLAGS}
                write_json(OUT / "aggregate.json", a)
                write_json(OUT / "completed.json", {"status": "completed_exam_support",
                    "aggregate_sha256": sha(OUT / "aggregate.json"), "protocol_sha256": sha(OUT / "protocol.json"), **FLAGS})
                result = {"status": "completed_exam_support", **FLAGS}
        except BaseException as exc:
            result = {"status": "technical_failure", "phase": phase, **FLAGS}
            if created and not (OUT / "completed.json").exists():
                sites, tb = [], exc.__traceback__
                while tb:
                    path = Path(tb.tb_frame.f_code.co_filename)
                    if path.parent == ROOT and path.suffix == ".py":
                        sites.append({"module": path.name, "line": tb.tb_lineno})
                    tb = tb.tb_next
                write_json(OUT / "failure.json", {**result, "code_sites": sites})
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["status"] == "completed_exam_support" else 1)
