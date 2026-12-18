"""Third run of the community function support check, fixing a technical error.

The source loader returns MappingProxyType at all three mapping levels. The
second run required exact dict types and failed before measurement parsing.
This version makes shallow local mapping copies only. Selection, source hashes
and support rules are unchanged.
"""
from collections.abc import Mapping
import json

import run_bran_community_function_support_v2 as base

ROOT = base.ROOT
OUT = ROOT / "BRAN_COMMUNITY_FUNCTION_SUPPORT_CF1_ATTEMPT3"
PREVIOUS = ROOT / "BRAN_COMMUNITY_FUNCTION_SUPPORT_CF1_ATTEMPT2"
CODE = (*base.CODE, "run_bran_community_function_support_v3.py", "test_run_bran_community_function_support_v3.py")
_select_v2 = base.select_eligible_cohorts
_predecessor_v2 = base.predecessor_metadata


def select_eligible_cohorts(context, folds):
    try:
        base.require(isinstance(context, Mapping))
        labels, observed = context.get("labels_by_source"), context.get("observed_by_source")
        base.require(isinstance(labels, Mapping) and isinstance(observed, Mapping))
        return _select_v2({"labels_by_source": dict(labels), "observed_by_source": dict(observed)}, folds)
    except Exception:
        raise ValueError("community_function_support_mapping_failed") from None


def predecessor_metadata():
    first = _predecessor_v2()
    p, f = base.read(PREVIOUS / "protocol.json"), base.read(PREVIOUS / "failure.json")
    base.require(not (PREVIOUS / "completed.json").exists() and not (PREVIOUS / "aggregate.json").exists())
    base.require(f["status"] == "technical_failure" and f["phase"] == "canonical_context"
                 and all(f.get(k) == v for k, v in base.FLAGS.items()))
    base.require(p["source_protocol_sha256"] == base.SOURCE_PIN and p["parameters"] == base.kernel.PARAMETERS)
    base.require(p["eligible_source_codes"] == list(base.EXPECTED_ELIGIBLE_SOURCE_CODES))
    for name, pin in p["code_sha256"].items():
        base.require((ROOT / name).parent == ROOT and base.sha(ROOT / name) == pin)
    return {"attempt1": first,
            "attempt2_protocol_sha256": base.sha(PREVIOUS / "protocol.json"),
            "attempt2_failure_sha256": base.sha(PREVIOUS / "failure.json"),
            "identified_cause": "exact_dict_guard_rejected_retained_MappingProxyType_context_before_measurement_read",
            "correction": "shallow_mapping_conversion_no_array_or_source_rule_changes"}


def run():
    # Isolated process-local dispatch. No historical file or code is modified.
    names = ("OUT", "CODE", "select_eligible_cohorts", "predecessor_metadata")
    saved = {name: getattr(base, name) for name in names}
    try:
        base.OUT, base.CODE = OUT, CODE
        base.select_eligible_cohorts, base.predecessor_metadata = select_eligible_cohorts, predecessor_metadata
        return base.run()
    finally:
        for name, value in saved.items():
            setattr(base, name, value)


if __name__ == "__main__":
    result = run()
    print(json.dumps(result, sort_keys=True))
    raise SystemExit(0 if result["status"] == "completed_support_preflight" else 1)
