"""Metadata-only search for source field aliases of eight documented concepts.

Only identifier-shaped source field names seen for at least 100 people in the
canonical cohort leave the local scan. No record values, free text, dates or
patient identifiers are written. The result describes a format mismatch. It does
not test clinical endpoint validity, and aliases are never guessed from spelling.
"""
import csv
import fcntl
import json
from pathlib import Path
import re

import bran_community_function_support_v1 as fields
import run_bran_community_function_support_v2 as source
from run_bran_multisource_retinal_features_v2 import LOCK, quiet, sha, write_json

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_COMMUNITY_FIELD_CROSSWALK_CF1B_ATTEMPT1"
FLAGS = {"patient_level_output_emitted": False, "free_text_emitted": False,
         "measurement_values_interpreted": False, "models_fitted": 0, "study_admitted": False}


def inspect(handle, ids):
    allowed = set(ids)
    required = {"person_id", "measurement_concept_id", "measurement_source_value"}
    reader = csv.DictReader(handle)
    source.require(reader.fieldnames is not None and required <= set(reader.fieldnames))
    lookup = {item[0]: name for name, item in fields.FIELDS.items()}
    names = {name: {} for name in fields.FIELDS}
    classes = {name: {key: set() for key in ("identifier_only", "identifier_prefix_comma", "other_format")} for name in fields.FIELDS}
    for count, row in enumerate(reader, 1):
        source.require(count <= 10_000_000 and None not in row)
        pid, concept = row["person_id"], row["measurement_concept_id"]
        if pid not in allowed or concept not in lookup:
            continue
        field, label = lookup[concept], row["measurement_source_value"]
        source.require(type(label) is str)
        label = label.strip()
        parts = label.split(",", 1)
        identifier = parts[0].strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}", identifier):
            kind = "identifier_only" if len(parts) == 1 else "identifier_prefix_comma"
            names[field].setdefault(identifier, set()).add(pid)
        else:
            kind = "other_format"
        classes[field][kind].add(pid)
    result = {field: {"format_support_at_least_100": {key: len(value) >= 100 for key, value in classes[field].items()},
                       "supported_source_field_identifiers": sorted(name for name, people in names[field].items() if len(people) >= 100)}
              for field in fields.FIELDS}
    validate(result)
    return result


def validate(result):
    source.require(type(result) is dict and set(result) == set(fields.FIELDS))
    for cell in result.values():
        source.require(type(cell) is dict and set(cell) == {"format_support_at_least_100", "supported_source_field_identifiers"})
        flags = cell["format_support_at_least_100"]
        source.require(type(flags) is dict and set(flags) == {"identifier_only", "identifier_prefix_comma", "other_format"}
                       and all(type(v) is bool for v in flags.values()))
        names = cell["supported_source_field_identifiers"]
        source.require(type(names) is list and len(names) <= 8 and names == sorted(set(names)))
        source.require(all(type(name) is str and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,63}", name) for name in names))


def run():
    created, phase = False, "authentication"
    with quiet():
        try:
            with LOCK.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                source.require(not OUT.exists() and not OUT.is_symlink())
                p, paths, pins = source.authenticate()
                OUT.mkdir(mode=0o700)
                created = True
                protocol = {"schema": "bran-community-field-crosswalk-cf1b-protocol-v1",
                    "source_protocol_sha256": source.SOURCE_PIN, "source_sha256": pins,
                    "concepts": {name: item[0] for name, item in fields.FIELDS.items()},
                    "code_sha256": {name: sha(ROOT / name) for name in (Path(__file__).name,
                        "test_bran_community_field_crosswalk_cf1b.py", "bran_community_function_support_v1.py",
                        "run_bran_community_function_support_v2.py")}, **FLAGS}
                write_json(OUT / "protocol.json", protocol)
                phase = "canonical_context"
                from bran_disease_structure_experiment_v1 import _context
                _, _, ids, _ = _context(ROOT, p)
                phase = "value_free_field_metadata"
                with paths["measurement"].open(newline="", encoding="utf-8-sig") as handle:
                    report = inspect(handle, ids)
                phase = "post_authentication"
                source.require(source.authenticate() == (p, paths, pins))
                source.require(all(sha(ROOT / name) == pin for name, pin in protocol["code_sha256"].items()))
                aggregate = {"schema": "bran-community-field-crosswalk-cf1b-aggregate-v1", "report": report,
                    "protocol_sha256": sha(OUT / "protocol.json"), "source_postauthenticated": True, **FLAGS}
                write_json(OUT / "aggregate.json", aggregate)
                write_json(OUT / "completed.json", {"status": "completed_metadata_mapping",
                    "protocol_sha256": sha(OUT / "protocol.json"), "aggregate_sha256": sha(OUT / "aggregate.json"), **FLAGS})
                result = {"status": "completed_metadata_mapping", **FLAGS}
        except BaseException:
            result = {"status": "technical_failure", "phase": phase, **FLAGS}
            if created and not (OUT / "completed.json").exists():
                write_json(OUT / "failure.json", result)
    return result


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["status"] == "completed_metadata_mapping" else 1)
