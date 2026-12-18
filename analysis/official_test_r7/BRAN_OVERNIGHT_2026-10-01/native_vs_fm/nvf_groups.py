"""Condition groups for Amendment 1, fixed here as literals.

The three groups are the ones Figure 2 and Extended Data Fig. 3 already use.
The figure code defines them in BRAN_FIGURES_2026-10-01/build_fig2.py. The
cardiometabolic and vascular block and the other block are the dictionaries
CARDIO and OTHER there, and the four eye conditions are the set asserted in
its eye_codes_from_wording, which reads them from the label scope audit.

The groups are fixed here so that the protocol carries them before any data
are read. The figure file is only parsed as text with ast. It is never
imported or executed, and no data file is opened. Whether the literals still
equal the figure code is recorded in the protocol and in the aggregate. A
mismatch does not stop the run, because the literals here are the
prespecified definition.

All six endpoints that the 20-endpoint macro removes sit in the
cardiometabolic and vascular group, so half of that group is defined by
measurements that clinical inputs carry. A descriptive group of the six
remaining cardiometabolic and vascular endpoints is therefore reported as
well, with marginal intervals only.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import nvf_paths
import tb_kernel as kernel

require = kernel.require

GROUPS: dict[str, tuple[str, ...]] = {
    "eye": ("mhoccur_glc", "mhoccur_amd", "mhoccur_crt", "mhoccur_ded"),
    "cardiometabolic_vascular": ("mhoccur_circ", "mh_a1c", "mhoccur_mi", "mhoccur_hbp", "mhoccur_clsh",
                                 "mhoccur_rnl", "mhoccur_lbp", "mhoccur_obs", "mhoccur_cvdot", "mhterm_predm",
                                 "mhoccur_strk", "mhterm_dm2"),
    "other": ("mhoccur_ra", "mhoccur_ca", "mhoccur_gi", "mhoccur_fall", "mhoccur_ear", "mhoccur_cogn",
              "mhoccur_oa", "mhoccur_cns", "mhoccur_plm", "mhoccur_ua"),
}
GROUP_NAMES = tuple(GROUPS)
GROUP_SIZES = {"eye": 4, "cardiometabolic_vascular": 12, "other": 10}
GROUP_LABELS = {"eye": "Eye conditions", "cardiometabolic_vascular": "Cardiometabolic and vascular",
                "other": "Other conditions"}
# Six of the twelve cardiometabolic and vascular endpoints are the six endpoints
# that the 20-endpoint macro removes because clinical inputs may define their
# labels (tb_kernel.SECONDARY_EXCLUDED). A descriptive group without them is
# reported beside the three groups, outside the Holm family.
SECONDARY_GROUP = "cardiometabolic_vascular_secondary"
DESCRIPTIVE_GROUP_NAMES = (SECONDARY_GROUP,)
DESCRIPTIVE_GROUP_SIZES = {SECONDARY_GROUP: 6}
DESCRIPTIVE_GROUP_LABELS = {SECONDARY_GROUP: "Cardiometabolic and vascular in the 20-endpoint set"}
OVERLAP = tuple(e for e in GROUPS["cardiometabolic_vascular"] if e in set(kernel.SECONDARY_EXCLUDED))
require(set(OVERLAP) == set(kernel.SECONDARY_EXCLUDED) and len(OVERLAP) == 6
        and not set(kernel.SECONDARY_EXCLUDED) & (set(GROUPS["eye"]) | set(GROUPS["other"])), "group_overlap_changed")
FIGURE_SOURCE_KEY = "BRAN_FIGURES_2026-10-01/build_fig2.py"
FIGURE_SOURCE = nvf_paths.ROOT / FIGURE_SOURCE_KEY
FIGURE_NAMES = {"cardiometabolic_vascular": "CARDIO", "other": "OTHER"}
EYE_FUNCTION = "eye_codes_from_wording"


def validate_groups(names: Sequence[str]) -> None:
    """The groups partition the 26 endpoint names with sizes 4, 12 and 10."""
    names = tuple(names)
    members = [code for codes in GROUPS.values() for code in codes]
    require({g: len(c) for g, c in GROUPS.items()} == GROUP_SIZES
            and len(members) == len(set(members)) == len(names) == 26
            and set(members) == set(names), "condition_groups_invalid")


def group_subsets(names: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Group members in binding order, after validation."""
    validate_groups(names)
    return {g: tuple(e for e in names if e in set(codes)) for g, codes in GROUPS.items()}


def descriptive_subsets(names: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The cardiometabolic and vascular group without the six 20-endpoint exclusions, in binding order."""
    excluded = set(kernel.SECONDARY_EXCLUDED)
    out = {SECONDARY_GROUP: tuple(e for e in group_subsets(names)["cardiometabolic_vascular"] if e not in excluded)}
    require({g: len(s) for g, s in out.items()} == DESCRIPTIVE_GROUP_SIZES, "descriptive_groups_invalid")
    return out


def _dict_keys(node: ast.AST) -> list[str]:
    require(isinstance(node, ast.Dict) and all(isinstance(k, ast.Constant) and isinstance(k.value, str)
                                               for k in node.keys), "figure_group_literal_invalid")
    return [k.value for k in node.keys]


def figure_code_groups(path: Path = FIGURE_SOURCE) -> dict[str, frozenset]:
    """Parse the figure code as text and return its three groups."""
    tree = ast.parse(Path(path).read_text())
    found: dict[str, frozenset] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            for group, name in FIGURE_NAMES.items():
                if node.targets[0].id == name:
                    found[group] = frozenset(_dict_keys(node.value))
        if isinstance(node, ast.FunctionDef) and node.name == EYE_FUNCTION:
            for inner in ast.walk(node):
                if (isinstance(inner, ast.Assert) and isinstance(inner.test, ast.Compare)
                        and len(inner.test.comparators) == 1 and isinstance(inner.test.comparators[0], ast.Set)):
                    elements = inner.test.comparators[0].elts
                    require(all(isinstance(x, ast.Constant) and isinstance(x.value, str) for x in elements),
                            "figure_group_literal_invalid")
                    found["eye"] = frozenset(x.value for x in elements)
    require(set(found) == set(GROUPS), "figure_groups_not_found")
    return found


def source_record(path: Path = FIGURE_SOURCE) -> dict[str, Any]:
    """Recorded at the start of the run and never used to stop it. A missing or changed file is recorded, not raised."""
    try:
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        parsed = figure_code_groups(path)
    except Exception:
        return {"path": FIGURE_SOURCE_KEY, "sha256": None, "status": "figure_code_unreadable",
                "groups_equal_figure_code": False}
    equal = parsed == {g: frozenset(codes) for g, codes in GROUPS.items()}
    return {"path": FIGURE_SOURCE_KEY, "sha256": digest, "status": "parsed",
            "groups_equal_figure_code": bool(equal)}


def parameters() -> dict[str, Any]:
    return {"groups": {g: list(codes) for g, codes in GROUPS.items()},
            "sizes": dict(GROUP_SIZES), "labels": dict(GROUP_LABELS),
            "source": f"{FIGURE_SOURCE_KEY}, CARDIO, OTHER and the eye set asserted in {EYE_FUNCTION}",
            "check": "figure code parsed as text at launch, equality recorded, not gating",
            "overlap_with_20_endpoint_exclusions": {"cardiometabolic_vascular": list(OVERLAP)},
            "descriptive_groups": {SECONDARY_GROUP: [e for e in GROUPS["cardiometabolic_vascular"] if e not in OVERLAP]},
            "descriptive_rule": "group macro without the six excluded endpoints, marginal paired intervals, outside the Holm family"}


def check_record(record: Mapping[str, Any]) -> None:
    require(set(record) == {"path", "sha256", "status", "groups_equal_figure_code"}
            and record["path"] == FIGURE_SOURCE_KEY and type(record["groups_equal_figure_code"]) is bool,
            "condition_group_source_record_invalid")
