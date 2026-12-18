"""Build the paired network reports from aggregate results after the saved-output audit has completed."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARENT_AGGREGATE_SHA256 = "1a327d135d6b8fb0c02d8f1d7f5110bec2e62d062e9e81b0fed39491264e7ac4"
N_CONDITIONS = 26
N_PAIRS = 325
ROUTES = ("both", "clinical", "retinal")
THEMES = (
    ((4, 21), "High blood pressure with glaucoma"),
    ((9, 21), "Prediabetes with glaucoma"),
    ((23, 25), "Cataracts with falls in prior year"),
    ((6, 7), "Hearing impairment with elevated A1C"),
    ((3, 6), "High cholesterol with hearing impairment"),
    ((0, 2), "Heart attack with stroke"),
    ((0, 13), "Heart attack with other neurological conditions"),
    ((2, 12), "Stroke with mild cognitive impairment"),
)
PARENT_PUBLIC_KEYS = frozenset((
    "frozen_admission", "source_aggregate", "source_completed", "run_aggregate",
    "run_completed", "run_acceptance",
))
ADMISSION_KEYS = frozenset((
    "schema", "status", "main_review_token", "execution_gate", "enabled_modes",
    "mode_approval", "contract_sha256", "code_sha256", "parent_public_sha256",
))
COMPLETED_KEYS = frozenset((
    "schema", "status", "admission_sha256", "contract_sha256", "code_sha256",
    "parent_public_sha256", "source_bindings_sha256", "private_archive_sha256",
    "private_provenance_sha256", "aggregate_sha256", "parent_aggregate_exact",
    "parent_whole_private_result_exact", "patient_level_output_emitted",
    "bootstrap_draw_output_emitted", "patient_rows_or_states_persisted",
))
AUDIT_KEYS = frozenset((
    "schema", "status", "admission_sha256", "contract_sha256", "code_sha256",
    "parent_public_sha256", "source_bindings_sha256", "completed_sha256",
    "aggregate_sha256", "private_archive_sha256", "private_provenance_sha256",
    "archive_fields_shapes_and_dtypes_verified", "aggregate_exact",
    "parent_provenance_bound", "live_source_or_model_accessed",
    "upstream_runner_imported", "patient_level_output_emitted",
    "bootstrap_draw_output_emitted",
))
PAIR_COLUMNS = (
    "slot", "condition_left_index", "condition_right_index", "condition_left",
    "condition_right", "support_status", "paired_status", "paired_valid_draws",
    "cosine_both", "cosine_clinical", "cosine_retinal",
    "delta_both_minus_clinical", "paired_percentile95_ci_lower",
    "paired_percentile95_ci_upper", "paired_bootstrap_se",
    "simultaneous95_ci_lower", "simultaneous95_ci_upper",
    "adjusted_bootstrap_tail", "direction",
)
THEME_COLUMNS = (
    "theme", "condition_left_index", "condition_right_index",
    "display_condition_left", "display_condition_right", "endpoint_left",
    "endpoint_right", "support_status", "paired_status", "paired_valid_draws",
    "delta_both_minus_clinical", "paired_percentile95_ci_lower",
    "paired_percentile95_ci_upper", "simultaneous95_ci_lower",
    "simultaneous95_ci_upper", "adjusted_bootstrap_tail", "direction",
)


class ReportRefusal(ValueError):
    """Raised with a fixed code when report inputs are invalid."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _require(ok: bool, code: str) -> None:
    if not ok:
        raise ReportRefusal(code)


def _is_hash(value: object) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _regular_bytes(path: Path, maximum: int = 32_000_000) -> bytes:
    path = Path(path)
    try:
        info = path.lstat()
        _require(stat.S_ISREG(info.st_mode) and not path.is_symlink()
                 and info.st_size <= maximum, "unsafe_or_oversized_file")
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as stream:
            content = stream.read(maximum + 1)
        _require(len(content) <= maximum, "unsafe_or_oversized_file")
        return content
    except ReportRefusal:
        raise
    except Exception:
        raise ReportRefusal("required_file_unavailable") from None


def _read_json(path: Path, maximum: int = 32_000_000) -> tuple[dict, str]:
    content = _regular_bytes(path, maximum)

    def unique(items):
        result = {}
        for key, value in items:
            _require(key not in result, "duplicate_json_key")
            result[key] = value
        return result

    try:
        value = json.loads(content.decode("utf-8"), object_pairs_hook=unique,
                           parse_constant=lambda _: _require(False, "invalid_json_constant"))
    except ReportRefusal:
        raise
    except Exception:
        raise ReportRefusal("invalid_json") from None
    _require(type(value) is dict, "invalid_json_root")
    return value, _digest_bytes(content)


def _sha_file(path: Path) -> str:
    return _digest_bytes(_regular_bytes(path))


def _code_paths(base: Path) -> dict[str, Path]:
    root = base.parent
    network = root / "BRAN_FIGURE_REVISION_2026-10-21_V2" / "network"
    return {
        "runner": base / "run_paired_network.py",
        "paired_stats": base / "paired_network_stats.py",
        "parent_runner": network / "run_bran_figure6_network_attempt4.py",
        "landscape": root / "bran_condition_landscape_v1.py",
    }


@dataclass(frozen=True)
class ReportPaths:
    base: Path
    admission: Path
    contract: Path
    code_files: dict[str, Path]
    network_aggregate: Path
    clinical_packet: Path
    run_dir: Path
    report_dir: Path
    paired_packet: Path


def default_paths(base: Path = HERE) -> ReportPaths:
    base = Path(base).resolve()
    root = base.parent
    return ReportPaths(
        base=base,
        admission=base / "admission.json",
        contract=base / "CONTRACT.txt",
        code_files=_code_paths(base),
        network_aggregate=(root / "BRAN_FIGURE_REVISION_2026-10-21_V2" / "network"
                           / "run_attempt4" / "aggregate.json"),
        clinical_packet=(root / "BRAN_FIGURE6_CLINICAL_MODALITIES_2026-10-23_V3"
                         / "build" / "packet.json"),
        run_dir=base / "RUN_ATTEMPT1",
        report_dir=base / "report",
        paired_packet=base / "figure_build" / "paired_packet.json",
    )


def _finite_number(value: object) -> bool:
    return (type(value) in (int, float) and math.isfinite(float(value)))


def _two_finite(values: object) -> bool:
    return (type(values) is list and len(values) == 2
            and all(_finite_number(item) for item in values)
            and float(values[0]) <= float(values[1]))


def _pair_indices() -> tuple[tuple[int, int], ...]:
    return tuple((left, right) for left in range(N_CONDITIONS)
                 for right in range(left + 1, N_CONDITIONS))


def _expected_direction(record: dict, family_available: bool) -> str:
    if not family_available or record["support_status"] != "supported":
        return "unresolved"
    bounds = record["simultaneous95_ci"]
    tail = record["adjusted_bootstrap_tail"]
    if bounds is None or not _finite_number(tail) or float(tail) > 0.05:
        return "unresolved"
    if float(bounds[0]) > 0.0:
        return "increased"
    if float(bounds[1]) < 0.0:
        return "decreased"
    return "unresolved"


def validate_aggregate(aggregate: dict, expected_endpoint_names: list[str] | None = None) -> None:
    _require(type(aggregate) is dict
             and aggregate.get("schema") == "bran-figure6-paired-network-summary-v1",
             "aggregate_schema_invalid")
    names = aggregate.get("endpoint_names")
    _require(type(names) is list and len(names) == N_CONDITIONS
             and all(type(name) is str and bool(name) and name.isprintable() for name in names)
             and len(set(names)) == N_CONDITIONS, "endpoint_names_invalid")
    if expected_endpoint_names is not None:
        _require(names == expected_endpoint_names, "endpoint_source_mismatch")
    _require(aggregate.get("routes") == list(ROUTES)
             and aggregate.get("contrast") == {
                 "numerator": "both", "reference": "clinical",
                 "label": "both_minus_clinical",
             }, "contrast_schema_invalid")
    declarations = aggregate.get("declarations")
    required_declarations = {
        "analysis_frame": "retained_R7_fold0",
        "upstream_analysis_release": "BRAN_FIGURE_REVISION_2026-10-21_V2",
        "single_primary_contrast_family_slots": N_PAIRS,
        "family_inference_applies_to": "all_finite_upstream_supported_point_contrasts",
        "family_subset_rescue_permitted": False,
        "family_method": "maximum_absolute_centered_bootstrap_error_with_fixed_marginal_se",
        "pairwise_ci_method": "paired_percentile_0.025_0.975_linear",
        "family_critical_method": "empirical_0.95_quantile_higher",
        "adjusted_tail_method": "one_plus_maximum_exceedance_count_divided_by_complete_draws_plus_one",
        "direction_rule": "simultaneous_interval_strictly_excludes_zero_and_adjusted_tail_at_most_0.05",
        "conditional_on_fixed_encoder": True,
        "encoder_refitted": False,
        "encoder_training_uncertainty_included": False,
        "model_selection_uncertainty_included": False,
        "population": "AI_READI_exposed_development_including_encoder_training_people",
        "held_out_validation": False,
        "post_result_developmental_follow_up": True,
        "confirmatory_discovery": False,
        "graph_edge_selection_used_for_inference": False,
        "patient_level_output_emitted": False,
        "bootstrap_draw_output_emitted": False,
    }
    _require(type(declarations) is dict
             and all(declarations.get(key) == value
                     for key, value in required_declarations.items()),
             "analysis_declarations_invalid")

    pairs = aggregate.get("pairs")
    _require(type(pairs) is list and len(pairs) == N_PAIRS, "pair_count_invalid")
    family = aggregate.get("family")
    _require(type(family) is dict and type(family.get("family_slots")) is int
             and family.get("family_slots") == N_PAIRS
             and _finite_number(family.get("interval_level"))
             and float(family["interval_level"]) == 0.95
             and type(family.get("status")) is str
             and family.get("status") in {
                 "available", "unavailable_no_supported_pairs",
                 "unavailable_incomplete_bootstrap_family",
                 "unavailable_degenerate_standard_error",
                 "unavailable_numerical_calibration",
             }, "family_status_invalid")
    family_available = family["status"] == "available"
    supported_count = 0
    available_count = 0
    increased_count = 0
    decreased_count = 0

    for slot, (left, right) in enumerate(_pair_indices()):
        record = pairs[slot]
        _require(type(record) is dict and type(record.get("slot")) is int
                 and record.get("slot") == slot
                 and type(record.get("condition_indices")) is list
                 and len(record["condition_indices"]) == 2
                 and all(type(index) is int for index in record["condition_indices"])
                 and record.get("condition_indices") == [left, right]
                 and record.get("conditions") == [names[left], names[right]],
                 "pair_order_or_label_invalid")
        cosines = record.get("cosines")
        _require(type(cosines) is dict and set(cosines) == set(ROUTES),
                 "cosine_schema_invalid")
        for value in cosines.values():
            _require(value is None or (_finite_number(value)
                     and -1.0000000001 <= float(value) <= 1.0000000001),
                     "cosine_value_invalid")
        expected_supported = cosines["both"] is not None and cosines["clinical"] is not None
        _require(record.get("support_status") == ("supported" if expected_supported
                 else "unsupported_point"), "support_status_invalid")
        _require(type(record.get("direction")) is str
                 and record.get("direction") in {"increased", "decreased", "unresolved"},
                 "direction_invalid")
        _require(type(record.get("paired_status")) is str and record.get("paired_status") in {
            "available", "insufficient_paired_draws", "unsupported_point",
        }, "paired_status_invalid")
        valid_draws = record.get("paired_valid_draws")
        _require(valid_draws is None or (type(valid_draws) is int and 0 <= valid_draws <= 1000),
                 "paired_draw_count_invalid")

        if not expected_supported:
            _require(record["paired_status"] == "unsupported_point"
                     and valid_draws is None and record.get("delta") is None
                     and record.get("paired_percentile95_ci") is None
                     and record.get("paired_bootstrap_se") is None
                     and record.get("simultaneous95_ci") is None
                     and record.get("adjusted_bootstrap_tail") is None
                     and record["direction"] == "unresolved",
                     "unsupported_pair_has_estimate")
            continue

        supported_count += 1
        delta = record.get("delta")
        _require(_finite_number(delta)
                 and math.isclose(float(delta), float(cosines["both"])
                                  - float(cosines["clinical"]),
                                  rel_tol=1e-12, abs_tol=1e-12),
                 "paired_delta_mismatch")
        _require(type(valid_draws) is int, "supported_pair_draw_count_missing")
        if record["paired_status"] == "insufficient_paired_draws":
            _require(valid_draws < 900
                     and record.get("paired_percentile95_ci") is None
                     and record.get("paired_bootstrap_se") is None
                     and record.get("simultaneous95_ci") is None
                     and record.get("adjusted_bootstrap_tail") is None
                     and record["direction"] == "unresolved",
                     "insufficient_pair_has_estimate")
        else:
            available_count += 1
            _require(valid_draws >= 900 and _two_finite(record.get("paired_percentile95_ci"))
                     and _finite_number(record.get("paired_bootstrap_se"))
                     and float(record["paired_bootstrap_se"]) >= 0.0,
                     "paired_interval_invalid")

        if family_available:
            _require(record["paired_status"] == "available"
                     and float(record["paired_bootstrap_se"]) > 0.0
                     and _two_finite(record.get("simultaneous95_ci"))
                     and _finite_number(record.get("adjusted_bootstrap_tail"))
                     and 0.0 <= float(record["adjusted_bootstrap_tail"]) <= 1.0,
                     "available_family_pair_invalid")
        else:
            _require(record.get("simultaneous95_ci") is None
                     and record.get("adjusted_bootstrap_tail") is None
                     and record["direction"] == "unresolved",
                     "unavailable_family_has_inference")

        expected_direction = _expected_direction(record, family_available)
        _require(record["direction"] == expected_direction, "direction_rule_mismatch")
        if record["direction"] == "increased":
            increased_count += 1
        elif record["direction"] == "decreased":
            decreased_count += 1

    count_keys = ("point_evaluable_pairs", "descriptive_pairs",
                  "increased_pairs", "decreased_pairs")
    _require(all(type(family.get(key)) is int for key in count_keys)
             and family.get("point_evaluable_pairs") == supported_count
             and family.get("descriptive_pairs") == available_count
             and family.get("increased_pairs") == increased_count
             and family.get("decreased_pairs") == decreased_count,
             "family_counts_mismatch")
    complete_draws = family.get("complete_valid_draws")
    _require(type(complete_draws) is int and 0 <= complete_draws <= 1000,
             "family_draw_count_invalid")
    if family_available:
        _require(supported_count > 0 and available_count == supported_count
                 and complete_draws >= 900
                 and _finite_number(family.get("critical_value"))
                 and float(family["critical_value"]) >= 0.0,
                 "available_family_invalid")
    else:
        _require(family.get("critical_value") is None
                 and increased_count == 0 and decreased_count == 0,
                 "unavailable_family_has_direction")


def _verify_admission_chain(paths: ReportPaths, expected_parent_hash: str) -> dict:
    _require(paths.run_dir.is_dir() and not paths.run_dir.is_symlink(), "run_directory_invalid")
    for name in ("failure.json", "audit_failure.json"):
        target = paths.run_dir / name
        _require(not target.exists() and not target.is_symlink(), "failure_artifact_present")

    admission, admission_hash = _read_json(paths.admission)
    _require(set(admission) == ADMISSION_KEYS
             and admission.get("schema") == "bran-figure6-paired-network-admission-v1"
             and admission.get("status") == "reviewed_frozen"
             and type(admission.get("main_review_token")) is str
             and bool(admission["main_review_token"])
             and admission.get("execution_gate") is True
             and admission.get("enabled_modes") == ["run", "audit"]
             and admission.get("mode_approval") == {"run": True, "audit": True},
             "admission_invalid")
    contract_hash = _sha_file(paths.contract)
    _require(admission.get("contract_sha256") == contract_hash, "contract_hash_mismatch")
    _require(set(paths.code_files) == {"runner", "paired_stats", "parent_runner", "landscape"},
             "code_map_invalid")
    code_hashes = {name: _sha_file(path) for name, path in paths.code_files.items()}
    _require(admission.get("code_sha256") == code_hashes, "code_hash_mismatch")
    parent_hashes = admission.get("parent_public_sha256")
    _require(type(parent_hashes) is dict and set(parent_hashes) == PARENT_PUBLIC_KEYS
             and all(_is_hash(value) for value in parent_hashes.values())
             and parent_hashes.get("run_aggregate") == expected_parent_hash,
             "parent_hash_bindings_invalid")

    network_aggregate, network_hash = _read_json(paths.network_aggregate)
    _require(network_hash == expected_parent_hash
             and network_aggregate.get("schema") == "bran-condition-landscape-v1"
             and network_aggregate.get("status") == "completed"
             and type(network_aggregate.get("endpoint_names")) is list
             and len(network_aggregate["endpoint_names"]) == N_CONDITIONS,
             "parent_network_aggregate_invalid")
    clinical_packet, clinical_packet_hash = _read_json(paths.clinical_packet)
    _require(clinical_packet.get("source_sha256") == expected_parent_hash,
             "clinical_packet_source_mismatch")

    completed, completed_hash = _read_json(paths.run_dir / "completed.json")
    aggregate, aggregate_hash = _read_json(paths.run_dir / "aggregate.json")
    audit, audit_hash = _read_json(paths.run_dir / "audit.json")
    bindings = {
        "admission_sha256": admission_hash,
        "contract_sha256": contract_hash,
        "code_sha256": code_hashes,
        "parent_public_sha256": parent_hashes,
    }
    _require(set(completed) == COMPLETED_KEYS
             and completed.get("schema") == "bran-figure6-paired-network-completed-v1"
             and completed.get("status") == "completed_parent_exact_reconstruction"
             and all(completed.get(key) == value for key, value in bindings.items())
             and completed.get("aggregate_sha256") == aggregate_hash
             and completed.get("parent_aggregate_exact") is True
             and completed.get("parent_whole_private_result_exact") is True
             and completed.get("patient_level_output_emitted") is False
             and completed.get("bootstrap_draw_output_emitted") is False
             and completed.get("patient_rows_or_states_persisted") is False
             and _is_hash(completed.get("source_bindings_sha256"))
             and _is_hash(completed.get("private_archive_sha256"))
             and _is_hash(completed.get("private_provenance_sha256")),
             "completed_binding_invalid")
    audit_bindings = {**bindings, "source_bindings_sha256": completed["source_bindings_sha256"]}
    _require(set(audit) == AUDIT_KEYS
             and audit.get("schema") == "bran-figure6-paired-network-saved-audit-v1"
             and audit.get("status") == "saved_summary_exactly_reproduced"
             and all(audit.get(key) == value for key, value in audit_bindings.items())
             and audit.get("completed_sha256") == completed_hash
             and audit.get("aggregate_sha256") == aggregate_hash
             and audit.get("private_archive_sha256") == completed["private_archive_sha256"]
             and audit.get("private_provenance_sha256") == completed["private_provenance_sha256"]
             and audit.get("archive_fields_shapes_and_dtypes_verified") is True
             and audit.get("aggregate_exact") is True
             and audit.get("parent_provenance_bound") is True
             and audit.get("live_source_or_model_accessed") is False
             and audit.get("upstream_runner_imported") is False
             and audit.get("patient_level_output_emitted") is False
             and audit.get("bootstrap_draw_output_emitted") is False,
             "audit_binding_invalid")
    validate_aggregate(aggregate, network_aggregate["endpoint_names"])

    nodes = clinical_packet.get("nodes")
    _require(type(nodes) is list, "clinical_packet_nodes_invalid")
    node_labels = {}
    for node in nodes:
        _require(type(node) is dict and type(node.get("id")) is int
                 and type(node.get("condition")) is str and node["condition"].strip()
                 and node["id"] not in node_labels, "clinical_packet_node_invalid")
        node_labels[node["id"]] = node["condition"]
    for (left, right), _ in THEMES:
        _require(left in node_labels and right in node_labels, "theme_endpoint_missing")
    return {
        "admission": admission,
        "aggregate": aggregate,
        "audit": audit,
        "clinical_packet": clinical_packet,
        "clinical_packet_hash": clinical_packet_hash,
        "code_hashes": code_hashes,
        "completed": completed,
        "completed_hash": completed_hash,
        "contract_hash": contract_hash,
        "admission_hash": admission_hash,
        "aggregate_hash": aggregate_hash,
        "audit_hash": audit_hash,
        "network_hash": network_hash,
        "node_labels": node_labels,
        "parent_hashes": parent_hashes,
        "source_bindings_hash": completed["source_bindings_sha256"],
    }


def _fmt(value: object) -> str:
    if value is None:
        return "Not estimated"
    if type(value) is bool:
        return "true" if value else "false"
    if type(value) is int:
        return str(value)
    if _finite_number(value):
        return format(float(value), ".17g")
    raise ReportRefusal("nonfinite_report_value")


def _csv_text(columns: tuple[str, ...], records: list[dict]) -> str:
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, delimiter="\t",
                            lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue()


def _pair_row(record: dict) -> dict:
    cosine = record["cosines"]
    marginal = record.get("paired_percentile95_ci")
    simultaneous = record.get("simultaneous95_ci")
    left, right = record["condition_indices"]
    return {
        "slot": record["slot"], "condition_left_index": left,
        "condition_right_index": right, "condition_left": record["conditions"][0],
        "condition_right": record["conditions"][1],
        "support_status": record["support_status"], "paired_status": record["paired_status"],
        "paired_valid_draws": _fmt(record.get("paired_valid_draws")),
        "cosine_both": _fmt(cosine["both"]),
        "cosine_clinical": _fmt(cosine["clinical"]),
        "cosine_retinal": _fmt(cosine["retinal"]),
        "delta_both_minus_clinical": _fmt(record.get("delta")),
        "paired_percentile95_ci_lower": _fmt(None if marginal is None else marginal[0]),
        "paired_percentile95_ci_upper": _fmt(None if marginal is None else marginal[1]),
        "paired_bootstrap_se": _fmt(record.get("paired_bootstrap_se")),
        "simultaneous95_ci_lower": _fmt(None if simultaneous is None else simultaneous[0]),
        "simultaneous95_ci_upper": _fmt(None if simultaneous is None else simultaneous[1]),
        "adjusted_bootstrap_tail": _fmt(record.get("adjusted_bootstrap_tail")),
        "direction": record["direction"],
    }


def _theme_rows(aggregate: dict, node_labels: dict[int, str]) -> list[dict]:
    lookup = {tuple(record["condition_indices"]): record for record in aggregate["pairs"]}
    output = []
    for (left, right), label in THEMES:
        record = lookup[(left, right)]
        marginal = record.get("paired_percentile95_ci")
        simultaneous = record.get("simultaneous95_ci")
        output.append({
            "theme": label, "condition_left_index": left, "condition_right_index": right,
            "display_condition_left": node_labels[left],
            "display_condition_right": node_labels[right],
            "endpoint_left": record["conditions"][0], "endpoint_right": record["conditions"][1],
            "support_status": record["support_status"], "paired_status": record["paired_status"],
            "paired_valid_draws": _fmt(record.get("paired_valid_draws")),
            "delta_both_minus_clinical": _fmt(record.get("delta")),
            "paired_percentile95_ci_lower": _fmt(None if marginal is None else marginal[0]),
            "paired_percentile95_ci_upper": _fmt(None if marginal is None else marginal[1]),
            "simultaneous95_ci_lower": _fmt(None if simultaneous is None else simultaneous[0]),
            "simultaneous95_ci_upper": _fmt(None if simultaneous is None else simultaneous[1]),
            "adjusted_bootstrap_tail": _fmt(record.get("adjusted_bootstrap_tail")),
            "direction": record["direction"],
        })
    return output


def _pair_description(record: dict) -> str:
    return (f"{record['conditions'][0]} with {record['conditions'][1]}, "
            f"delta {_fmt(record.get('delta'))}, "
            f"simultaneous band {_bounds(record.get('simultaneous95_ci'))}, "
            f"adjusted tail {_fmt(record.get('adjusted_bootstrap_tail'))}")


def _bounds(bounds: object) -> str:
    if bounds is None:
        return "Not estimated"
    return f"[{_fmt(bounds[0])}, {_fmt(bounds[1])}]"


def _summary_text(aggregate: dict, theme_rows: list[dict]) -> str:
    family = aggregate["family"]
    pairs = aggregate["pairs"]
    increased = [record for record in pairs if record["direction"] == "increased"]
    decreased = [record for record in pairs if record["direction"] == "decreased"]
    lines = [
        "Paired profile geometry comparison",
        "",
        "Contrast and frame",
        "The contrast is combined minus clinical profile cosine in the retained R7 fold 0 frame.",
        "Positive values indicate higher combined-route profile similarity. Negative values indicate lower similarity.",
        "",
        "Analysis limits",
        "This is a post-result developmental follow-up in a previously exposed population that includes encoder-training participants.",
        "The estimates condition on the retained encoder and profile choices. This is not held-out validation or independent confirmation.",
        "The results describe profile geometry. They do not establish condition co-occurrence, timing, causation, mechanism, or clinical utility.",
        "",
        "Inference",
    ]
    if family["status"] == "available":
        lines.extend((
            f"Family calibration was available for all {N_PAIRS} locked pair slots with {family['point_evaluable_pairs']} point-evaluable pairs.",
            "Direction labels require a simultaneous band strictly away from zero and an adjusted bootstrap tail at most 0.05.",
            "The fixed-SE maximum-error bootstrap band is not a fully studentized test and does not guarantee finite-sample familywise coverage.",
            "Paired percentile 95% intervals are pointwise summaries. They are not tests based on overlap.",
        ))
    else:
        lines.extend((
            f"Family calibration was unavailable with status {family['status']}.",
            "No paired direction labels were assigned and no subset rescue was used.",
            "All 325 pair slots remain in the full table. Pointwise intervals do not replace the unavailable family calibration.",
        ))
    lines.extend(("", "Higher profile similarity",))
    if increased:
        lines.extend(_pair_description(record) for record in increased)
    else:
        lines.append("No pair met the strict higher-similarity rule.")
    lines.extend(("", "Lower profile similarity",))
    if decreased:
        lines.extend(_pair_description(record) for record in decreased)
    else:
        lines.append("No pair met the strict lower-similarity rule.")
    lines.extend((
        "", "Prespecified thematic comparisons",
        "These checks are contextual profile comparisons and do not imply clinical utility.",
    ))
    for row in theme_rows:
        if row["support_status"] == "unsupported_point":
            lines.append(f"{row['theme']}, unsupported point contrast")
        else:
            lines.append(
                f"{row['theme']}, delta {row['delta_both_minus_clinical']}, "
                f"simultaneous band [{row['simultaneous95_ci_lower']}, "
                f"{row['simultaneous95_ci_upper']}], adjusted tail "
                f"{row['adjusted_bootstrap_tail']}, direction {row['direction']}"
            )
    return "\n".join(lines) + "\n"


def _safe_pair(record: dict) -> dict:
    return {
        "slot": record["slot"],
        "condition_indices": record["condition_indices"],
        "conditions": record["conditions"],
        "cosines": record["cosines"],
        "support_status": record["support_status"],
        "paired_status": record["paired_status"],
        "paired_valid_draws": record["paired_valid_draws"],
        "delta": record["delta"],
        "paired_percentile95_ci": record["paired_percentile95_ci"],
        "paired_bootstrap_se": record["paired_bootstrap_se"],
        "simultaneous95_ci": record["simultaneous95_ci"],
        "adjusted_bootstrap_tail": record["adjusted_bootstrap_tail"],
        "direction": record["direction"],
    }


def _direction_pairs(aggregate: dict, direction: str) -> list[dict]:
    return [{
        "condition_indices": record["condition_indices"],
        "conditions": record["conditions"],
        "delta_both_minus_clinical": record["delta"],
        "simultaneous95_ci": record["simultaneous95_ci"],
        "adjusted_bootstrap_tail": record["adjusted_bootstrap_tail"],
    } for record in aggregate["pairs"] if record["direction"] == direction]


def render_outputs(validated: dict, builder_sha256: str) -> dict[str, str]:
    aggregate = validated["aggregate"]
    theme_rows = _theme_rows(aggregate, validated["node_labels"])
    pair_rows = [_pair_row(record) for record in aggregate["pairs"]]
    summary = _summary_text(aggregate, theme_rows)
    packet = {
        "schema": "bran-figure6-paired-network-packet-v1",
        "contrast": aggregate["contrast"],
        "family": aggregate["family"],
        "pairs": [_safe_pair(record) for record in aggregate["pairs"]],
        "increased_edges": _direction_pairs(aggregate, "increased"),
        "decreased_edges": _direction_pairs(aggregate, "decreased"),
        "source_hashes": {
            "parent_network_aggregate_sha256": validated["network_hash"],
            "clinical_modality_packet_sha256": validated["clinical_packet_hash"],
            "new_contract_sha256": validated["contract_hash"],
            "new_code_sha256": validated["code_hashes"],
            "new_completed_sha256": validated["completed_hash"],
            "new_paired_aggregate_sha256": validated["aggregate_hash"],
            "new_audit_sha256": validated["audit_hash"],
            "new_source_bindings_sha256": validated["source_bindings_hash"],
            "new_parent_public_sha256": validated["parent_hashes"],
            "report_builder_sha256": builder_sha256,
        },
        "new_admission_sha256": validated["admission_hash"],
        "interpretation_limits": [
            "Conditional on the retained encoder and R7 fold 0 profile frame",
            "Post-result developmental follow-up in a population exposed during encoder development",
            "Profile similarity differences do not establish co-occurrence, causality, mechanism, or clinical utility",
            "Direction labels require the available full-family simultaneous interval and adjusted-tail rule",
        ],
    }
    return {
        "paired_differences.tsv": _csv_text(PAIR_COLUMNS, pair_rows),
        "thematic_comparisons.tsv": _csv_text(THEME_COLUMNS, theme_rows),
        "summary.txt": summary,
        "paired_packet.json": json.dumps(packet, indent=2, ensure_ascii=False,
                                         allow_nan=False) + "\n",
    }


def _write_owned_text(target: Path, content: str, owned: list[Path]) -> None:
    stream = target.open("x", encoding="utf-8", newline="")
    owned.append(target)
    with stream:
        stream.write(content)


def write_exclusive(paths: ReportPaths, outputs: dict[str, str]) -> None:
    _require(set(outputs) == {"paired_differences.tsv", "thematic_comparisons.tsv",
                              "summary.txt", "paired_packet.json"}, "output_set_invalid")
    _require(not paths.report_dir.exists() and not paths.report_dir.is_symlink(),
             "report_output_exists")
    _require(not paths.paired_packet.exists() and not paths.paired_packet.is_symlink(),
             "packet_output_exists")
    packet_parent = paths.paired_packet.parent
    if packet_parent.exists() or packet_parent.is_symlink():
        _require(packet_parent.is_dir() and not packet_parent.is_symlink(),
                 "packet_parent_invalid")
    else:
        packet_parent.mkdir()
    paths.report_dir.mkdir()
    created: list[Path] = []
    try:
        for name in ("paired_differences.tsv", "thematic_comparisons.tsv", "summary.txt"):
            target = paths.report_dir / name
            _write_owned_text(target, outputs[name], created)
        _write_owned_text(paths.paired_packet, outputs["paired_packet.json"], created)
    except Exception:
        for target in reversed(created):
            try:
                target.unlink()
            except Exception:
                pass
        try:
            paths.report_dir.rmdir()
        except Exception:
            pass
        raise ReportRefusal("exclusive_output_write_failed") from None


def build_report(paths: ReportPaths, expected_parent_hash: str = PARENT_AGGREGATE_SHA256,
                 builder_path: Path | None = None) -> dict:
    validated = _verify_admission_chain(paths, expected_parent_hash)
    builder_hash = _sha_file(builder_path or Path(__file__))
    outputs = render_outputs(validated, builder_hash)
    write_exclusive(paths, outputs)
    return {
        "status": "paired_report_written",
        "report_files": [str(paths.report_dir / name) for name in (
            "paired_differences.tsv", "thematic_comparisons.tsv", "summary.txt")],
        "paired_packet": str(paths.paired_packet),
        "admission_sha256": validated["admission_hash"],
        "aggregate_sha256": validated["aggregate_hash"],
        "audit_sha256": validated["audit_hash"],
        "report_builder_sha256": builder_hash,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the audited paired network report")
    parser.add_argument("--build-after-audit-review", action="store_true", required=True)
    parser.add_argument("--paired-dir", type=Path, default=HERE)
    args = parser.parse_args(argv)
    try:
        result = build_report(default_paths(args.paired_dir))
    except ReportRefusal as error:
        print(json.dumps({"status": "refused", "code": error.code}, sort_keys=True))
        return 1
    except Exception:
        print(json.dumps({"status": "refused", "code": "report_build_failed"}, sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
