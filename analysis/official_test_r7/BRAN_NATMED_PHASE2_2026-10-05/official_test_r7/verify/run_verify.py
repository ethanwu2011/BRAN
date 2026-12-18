#!/usr/bin/env python3
"""Official-test exclusion verifier for the BRAN R7 lineage.

Modes
  --selftest              synthetic project trees only. Writes protocol.json,
                          aggregate.json and report.md into runs/selftest_<UTC>.
  --execute --attempt N   the real project. Takes the shared heavy-job lock without waiting and
                          writes the same three files into runs/execute_attempt<N>.
  --skip-identity-check   with --execute, skip the two-column participants
                          check. The verdict then always fails.

The protocol, with a record of every code and registry digest, is written
before any evidence is collected. Stdout carries progress lines and the final
verdict only.
"""
from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "2"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import argparse  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import otv_evidence as E  # noqa: E402
import otv_registry as R  # noqa: E402
import otv_report  # noqa: E402
import otv_static as S  # noqa: E402

OWN_CODE = ("run_verify.py", "otv_registry.py", "otv_static.py", "otv_evidence.py", "otv_report.py",
            "otv_fixtures.py")
FLAGS = {"patient_level_output_emitted": False, "identifiers_emitted": False, "labels_read": False,
         "official_test_labels_decoded_by_verifier": False, "bootstrap_draws_emitted": False}
PHASES = ("protocol", "predecessor", "closure", "manifests", "identity", "tower", "verdict", "post_check", "write")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def own_hashes() -> dict:
    return {name: S.sha256_file(Path(HERE) / name) for name in OWN_CODE}


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def write_exclusive(path: Path, data: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(data)


def dump(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def make_protocol(config: R.Config, mode: str) -> dict:
    registry = {
        "test_capable_symbols": sorted(R.TEST_CAPABLE_SYMBOLS),
        "test_capable_modules": sorted(R.TEST_CAPABLE_MODULES),
        "split_parameter_functions": sorted(R.SPLIT_PARAMETER_FUNCTIONS),
        "official_split_tokens": sorted(R.OFFICIAL_SPLIT_TOKENS),
        "guard_names": sorted(R.GUARD_NAMES),
        "entry_prefixes": list(R.ENTRY_PREFIXES),
        "lane_dirs": [str(Path(p).relative_to(config.root)) if str(p).startswith(str(config.root)) else str(p)
                      for p in config.lane_dirs],
        "manifest_dir_prefixes": list(R.MANIFEST_DIR_PREFIXES),
        "required_manifests": list(R.REQUIRED_MANIFESTS),
        "predecessor_code": list(R.PREDECESSOR_CODE),
        "official_test_result": R.OT_RESULT_NAME,
        "official_test_result_blocks_read_as_results": list(R.OT_RESULT_BLOCKS),
        "official_test_result_keys_read_as_access_log": list(R.OT_BOOLEAN_KEYS + R.OT_STRING_KEYS + R.OT_COUNT_KEYS),
        "official_test_result_keys_read_for_names_only": list(R.OT_KEY_NAME_ONLY),
        "adjudicated_no_split_participant_readers": {k: dict(v) for k, v in
                                                     sorted(config.adjudicated_no_split_readers.items())},
        "named_exceptions": dict(R.NAMED_EXCEPTIONS),
        "receipt_code_identity": "every code_sha256 entry of every required receipt equals the current file",
    }
    return canonical({
        "schema": R.SCHEMA_PROTOCOL,
        "status": "frozen_before_evidence_collection",
        "mode": mode,
        "receipt": {"written_utc": utc_stamp(), "code_sha256": own_hashes(),
                    "python": sys.version.split()[0], "thread_limit": 2},
        "questions": {
            "q1": "did any BRAN run decode or score the 26 condition labels or the nine blood counts of the "
                  "official test people, or admit them to any fold, fit or selection",
            "q2": "what exactly did the predecessor confirmatory run read for the official test people",
        },
        "definition_of_decoded": "a value selected into an analysis array, passed to a model, used as a target or "
                                 "written. Whole-table parsing followed by an identity filter before assembly is "
                                 "recorded but not counted",
        "evidence": ["predecessor code identity and static read record", "static BRAN code closure",
                     "adjudicated participants readers pinned by SHA-256",
                     "sealed BRAN receipts, every one readable",
                     "code digests recorded in every required receipt equal to the current files",
                     "two-column identity check against the R7 selection digest",
                     "retinal tower provenance, with the missing per-file manifest as a named exception"],
        "fail_closed_rule": "any fact that cannot be established makes the overall verdict fail_closed. A fact "
                            "registered as a named exception is carried by a passed verdict and must be "
                            "acknowledged by the author before scoring",
        "identity_check_enabled": bool(config.identity_check),
        "row_access": "participants.tsv columns person_id and recommended_split only, in the identity check",
        "output_files": list(R.OUTPUT_FILES),
        "count_floor": R.COUNT_FLOOR,
        "registry": registry,
        **FLAGS,
    })


class Channel:
    def __init__(self, tag: str = "official_test_verify"):
        self.start = time.monotonic()
        self.tag = tag

    def line(self, text: str) -> None:
        sys.stdout.write(f"[{self.tag}] elapsed={time.monotonic() - self.start:7.1f}s {text}\n")
        sys.stdout.flush()


def reason_code(exc: BaseException) -> str:
    """A fixed code. Only the verifier's own errors may supply their message.

    Any other exception, whose text may hold a value read from a file, is
    recorded by its type name only.
    """
    text = str(exc)
    if (type(exc) is R.VerifierContractError and 3 <= len(text) <= 80 and not text.isdigit()
            and all(ch.isascii() and (ch.isalnum() or ch in "_-.") for ch in text)):
        return text
    return "unclassified_" + type(exc).__name__


def code_site(exc: BaseException) -> dict:
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if Path(f.filename).name in OWN_CODE]
    if not frames:
        return {"file": None, "line": None}
    return {"file": Path(frames[-1].filename).name, "line": int(frames[-1].lineno)}


def collect(config: R.Config, state: dict, channel: Channel) -> dict:
    state["phase"] = "predecessor"
    predecessor, u_pred = E.predecessor_record(config)
    channel.line(f"progress phase=predecessor status={predecessor.get('status')}")
    state["phase"] = "closure"
    closure = S.build_closure(config)
    static_hits = S.hits(closure, config.adjudicated_no_split_readers)
    info = S.informational(closure, config.adjudicated_no_split_readers)
    channel.line(f"progress phase=closure modules={info['modules_in_closure']} "
                 f"hits={sum(len(v) for v in static_hits.values())}")
    state["phase"] = "manifests"
    manifests, u_man = E.manifest_evidence(config)
    channel.line(f"progress phase=manifests scanned={manifests['files_scanned']} "
                 f"violations={len(manifests['violations'])}")
    state["phase"] = "identity"
    identity, u_id = E.identity_check(config)
    channel.line(f"progress phase=identity status={identity.get('status')}")
    state["phase"] = "tower"
    tower, u_tow = E.tower_evidence(config)
    state["phase"] = "verdict"
    verdict = E.verdict(static_hits, predecessor,
                        {"predecessor": u_pred, "manifests": u_man, "identity": u_id, "tower": u_tow},
                        tower.get("named_exceptions"))
    return {"predecessor": predecessor, "bran_lineage": {"hits": static_hits, "closure": info},
            "manifests": manifests, "identity_check": identity, "retinal_tower": tower, "verdict": verdict,
            "uncertainties": {"predecessor": u_pred, "manifests": u_man, "identity": u_id, "tower": u_tow}}


def run(config: R.Config, out: Path, mode: str, channel: Channel) -> int:
    if out.exists() or out.is_symlink():
        channel.line(f"technical_failure reason=output_folder_exists folder={out.name}")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir(mode=0o700)
    state = {"phase": "protocol"}
    pin = None
    try:
        protocol = make_protocol(config, mode)
        write_exclusive(out / "protocol.json", dump(protocol))
        pin = S.sha256_file(out / "protocol.json")
        channel.line(f"progress phase=protocol_written sha256={pin}")
        evidence = collect(config, state, channel)
        state["phase"] = "post_check"
        if own_hashes() != protocol["receipt"]["code_sha256"] or S.sha256_file(out / "protocol.json") != pin:
            raise R.VerifierContractError("verifier_code_or_protocol_changed_during_run")
        aggregate = canonical({"schema": R.SCHEMA_AGGREGATE, "status": "completed", "mode": mode,
                               "protocol_sha256": pin, "completed_utc": utc_stamp(), **evidence, **FLAGS})
        state["phase"] = "write"
        report = otv_report.render(aggregate)
        write_exclusive(out / "aggregate.json", dump(aggregate))
        write_exclusive(out / "report.md", report.encode())
        verdict = aggregate["verdict"]
        channel.line(f"verdict overall={verdict['overall']} bran="
                     f"{verdict['bran_lineage_never_decoded_or_scored_official_test_labels_or_blood_counts']} "
                     f"predecessor={verdict['predecessor_read_record']} "
                     f"strict_never_decoded={verdict['strict_never_decoded_by_any_run']}")
        for reason in verdict["fail_closed_reasons"]:
            channel.line(f"fail_closed_reason {reason}")
        channel.line(f"completed folder={out}")
        return 0
    except BaseException as exc:  # noqa: BLE001
        failure = canonical({"schema": R.SCHEMA_AGGREGATE, "status": "technical_failure", "mode": mode,
                             "phase": state["phase"], "reason_code": reason_code(exc), "code_site": code_site(exc),
                             "protocol_sha256": pin, "verdict": {"overall": "fail_closed",
                                                                 "scoring_eligibility": "not_eligible",
                                                                 "named_exceptions": []}, **FLAGS})
        for name in ("aggregate.json", "report.md"):
            if (out / name).exists():
                (out / name).unlink()
        write_exclusive(out / "aggregate.json", dump(failure))
        write_exclusive(out / "report.md", (
            "# Official test exclusion verification\n\n"
            f"Technical failure in phase `{failure['phase']}` with reason `{failure['reason_code']}`. "
            "The verdict is fail closed. Rerun with a new attempt number after the cause is fixed.\n").encode())
        channel.line(f"technical_failure phase={failure['phase']} reason={failure['reason_code']}")
        return 1


def execute(attempt: int, identity_check: bool) -> int:
    channel = Channel()
    if type(attempt) is not int or not 1 <= attempt <= 99:
        channel.line("technical_failure reason=attempt_number_invalid")
        return 1
    config = R.real_config(identity_check=identity_check)
    out = config.runs / f"execute_attempt{attempt}"
    if out.exists():
        channel.line(f"technical_failure reason=output_folder_exists folder={out.name}")
        return 1
    handle = open(config.lock_path, "a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        channel.line("technical_failure reason=heavy_job_lock_busy")
        return 1
    try:
        return run(config, out, "execute", channel)
    finally:
        handle.close()


def selftest() -> int:
    """A clean world must pass. Each planted defect must fail the verdict."""
    import otv_fixtures
    channel = Channel("official_test_verify_selftest")
    stamp = utc_stamp()
    scratch = Path(HERE) / "_selftest_scratch" / stamp
    scratch.mkdir(parents=True)
    try:
        status = 0
        for leak in (None,) + otv_fixtures.LEAKS:
            base = scratch / (leak or "clean")
            config = otv_fixtures.build(base, leak=leak)
            quiet = Channel(f"selftest_{leak or 'clean'}")
            out = base / "out"
            code = run(config, out, "synthetic_selftest", quiet)
            aggregate = json.loads((out / "aggregate.json").read_text())
            overall = aggregate["verdict"]["overall"]
            expected = "verified_with_disclosed_predecessor_input_decode" if leak is None else "fail_closed"
            ok = code == 0 and overall == expected and sorted(p.name for p in out.iterdir()) == sorted(R.OUTPUT_FILES)
            if leak is None:
                ok = ok and aggregate["verdict"]["strict_never_decoded_by_any_run"] is False
                ok = ok and [e["id"] for e in aggregate["verdict"]["named_exceptions"]] == [R.TOWER_EXCEPTION]
                ok = ok and len(aggregate["predecessor"]["fields"]["r7_endpoints_whose_source_field_was_decoded_as_input"]) == 10
            channel.line(f"scenario={leak or 'clean'} overall={overall} expected={expected} ok={ok}")
            status |= 0 if ok else 1
        final = R.RUNS / f"selftest_{stamp}"
        final.mkdir(parents=True)
        clean = scratch / "clean" / "out"
        for name in R.OUTPUT_FILES:
            shutil.copyfile(clean / name, final / name)
        channel.line(f"selftest {'passed' if status == 0 else 'failed'} folder={final}")
        return status
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        parent = Path(HERE) / "_selftest_scratch"
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selftest", action="store_true")
    group.add_argument("--execute", action="store_true")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--skip-identity-check", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        return selftest()
    if args.attempt is None:
        parser.error("--execute needs --attempt")
    return execute(args.attempt, identity_check=not args.skip_identity_check)


if __name__ == "__main__":
    raise SystemExit(main())
