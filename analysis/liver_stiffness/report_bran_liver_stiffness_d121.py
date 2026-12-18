"""Render the D121 clinical aggregate after the saved-output audit, without reopening patient inputs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from pathlib import Path
from types import MappingProxyType

import bran_liver_stiffness_effect_d121 as effect
import run_bran_liver_stiffness_d121 as clinical


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_LIVER_STIFFNESS_D121_REPORT_V1"
SCHEMA = "bran-liver-stiffness-d121-report-v1"
ERROR = "bran_liver_stiffness_d121_report_invalid"
REPORT_ADMITTED = True
SLOTS = ("bran_stiffness", "raw_stiffness", "bran_uacr", "raw_uacr")
OUTPUTS = (
    "effects.tsv", "clinical_reading.txt", "effects.svg", "effects.pdf", "effects.png",
)
FLAGS = {"patient_content_emitted": False}
_CLINICAL_RECEIPTS = frozenset({
    "protocol.json", "aggregate.json", "completed.json", "audit.json",
})
_REPORT_CODE = (
    "report_bran_liver_stiffness_d121.py",
    "tests/test_report_bran_liver_stiffness_d121.py",
)


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _hex(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _hash_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _hash_file(path: Path) -> str:
    path = Path(path)
    _require(path.is_file() and not path.is_symlink())
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _ordered_effects(aggregate: object) -> MappingProxyType:
    _require(effect.validate_aggregate(aggregate))
    _require(set(aggregate["effects"]) == set(SLOTS))
    return MappingProxyType({name: aggregate["effects"][name] for name in SLOTS})


def _slot_fields(effect_row: dict, slot: str) -> tuple[object, object, object, str]:
    if slot.endswith("stiffness"):
        return (
            effect_row["percent_difference"],
            effect_row["ci98_75_low_percent_difference"],
            effect_row["ci98_75_high_percent_difference"],
            "percent difference in conditional geometric mean stiffness per J profile SD",
        )
    return (
        effect_row["percentage_points"],
        effect_row["ci98_75_low_percentage_points"],
        effect_row["ci98_75_high_percentage_points"],
        "percentage points in elevated spot UACR per J profile SD",
    )


def _format(value: object) -> str:
    return "" if value is None else format(value, ".17g")


def render_tsv(aggregate: object) -> str:
    """Render the four fixed BRAN and raw positions, including unsupported rows."""
    rows = _ordered_effects(aggregate)
    output = io.StringIO(newline="")
    columns = (
        "slot", "branch", "outcome", "status", "reason", "estimate", "ci_98_75_low",
        "ci_98_75_high", "units", "n", "design_df", "p_unadjusted", "p_holm",
    )
    writer = csv.DictWriter(output, fieldnames=columns, delimiter="\t", lineterminator="\n")
    writer.writeheader()
    for slot in SLOTS:
        cell = rows[slot]
        estimate, low, high, units = _slot_fields(cell, slot)
        writer.writerow({
            "slot": slot,
            "branch": "BRAN" if slot.startswith("bran_") else "Raw measurement control",
            "outcome": "stiffness" if slot.endswith("stiffness") else "elevated spot UACR",
            "status": cell["status"],
            "reason": cell["reason"] or "",
            "estimate": _format(estimate),
            "ci_98_75_low": _format(low),
            "ci_98_75_high": _format(high),
            "units": units,
            "n": "" if cell["n"] is None else cell["n"],
            "design_df": "" if cell["df"] is None else cell["df"],
            "p_unadjusted": _format(cell["p_unadjusted"]),
            "p_holm": _format(cell["p_holm"]),
        })
    return output.getvalue()


def _panel_rows(rows: MappingProxyType, outcome: str) -> list[dict]:
    selected = []
    for branch in ("bran", "raw"):
        slot = f"{branch}_{outcome}"
        cell = rows[slot]
        estimate, low, high, _units = _slot_fields(cell, slot)
        selected.append({
            "slot": slot, "branch": branch, "status": cell["status"],
            "reason": cell["reason"], "estimate": estimate, "low": low, "high": high,
        })
    return selected


def _axis_bounds(rows: list[dict]) -> tuple[float, float]:
    values = [value for row in rows if row["status"] == "supported"
              for value in (row["low"], row["high"], row["estimate"])]
    if not values:
        return -1.0, 1.0
    low = min(0.0, *values)
    high = max(0.0, *values)
    span = high - low
    padding = span * 0.16 if span > 0.0 else max(1.0, abs(low), abs(high)) * 0.08
    return low - padding, high + padding


def render_figures(aggregate: object) -> tuple[bytes, bytes, bytes]:
    """Create a horizontal two-panel figure in SVG, PDF and PNG formats."""
    rows = _ordered_effects(aggregate)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    panels = (
        (_panel_rows(rows, "stiffness"), "Measured stiffness",
         "Percent difference in conditional geometric mean\nper J profile SD"),
        (_panel_rows(rows, "uacr"), "Spot UACR ≥30 mg/g",
         "Percentage point difference per J profile SD"),
    )
    with matplotlib.rc_context({"svg.fonttype": "none"}):
        figure, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)
        figure.subplots_adjust(left=0.17, right=0.98, bottom=0.27, top=0.78, wspace=0.36)
        for axis, (panel_rows, title, x_label) in zip(axes, panels, strict=True):
            axis.set_title(title)
            axis.set_xlabel(x_label, labelpad=10)
            axis.set_xlim(*_axis_bounds(panel_rows))
            axis.set_yticks((0, 1), ("BRAN", "Raw measurement control"))
            axis.set_ylim(1.5, -0.5)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=2))
            axis.axvline(0.0, color="#555555", linewidth=1.0, zorder=1)
            axis.grid(axis="x", color="#d9dee5", linewidth=0.7, zorder=0)
            for index, row in enumerate(panel_rows):
                if row["status"] == "supported":
                    axis.errorbar(
                        row["estimate"], index,
                        xerr=[[row["estimate"] - row["low"]],
                              [row["high"] - row["estimate"]]],
                        fmt="o", color="#176b87", capsize=4, zorder=2,
                    )
                else:
                    label = (row["reason"] or "unsupported").replace("_", " ")
                    axis.text(0.03, index, f"Not estimated, {label}",
                              transform=axis.get_yaxis_transform(), va="center")
        figure.suptitle("Blood profiles and liver–kidney characterization")
        figure.text(
            0.5, 0.035,
            "J 2017–2018 learning and L 2021–2023 evaluation. Conditional 98.75% t intervals. "
            "Holm adjustment across the four fixed positions.",
            ha="center", fontsize=9,
        )
        svg_stream, pdf_stream, png_stream = io.BytesIO(), io.BytesIO(), io.BytesIO()
        figure.savefig(svg_stream, format="svg", metadata={"Date": None})
        figure.savefig(pdf_stream, format="pdf", metadata={"CreationDate": None, "ModDate": None})
        figure.savefig(png_stream, format="png", dpi=160)
        plt.close(figure)
    return svg_stream.getvalue(), pdf_stream.getvalue(), png_stream.getvalue()


def clinical_reading(aggregate: object) -> str:
    rows = _ordered_effects(aggregate)

    def describe(slot: str) -> str:
        cell = rows[slot]
        branch = "BRAN" if slot.startswith("bran_") else "raw measurement control"
        outcome = "stiffness" if slot.endswith("stiffness") else "elevated spot UACR"
        if cell["status"] == "unsupported":
            return (f"The {branch} position for {outcome} was unsupported because of "
                    f"{cell['reason'].replace('_', ' ')}. No point estimate or interval is reported.")
        estimate, low, high, units = _slot_fields(cell, slot)
        return (
            f"The {branch} association with {outcome} was {estimate:.4g} {units}, "
            f"with a 98.75% conditional t interval from {low:.4g} to {high:.4g}. "
            f"The Holm adjusted p value was {cell['p_holm']:.4g}."
        )

    findings = " ".join(describe(slot) for slot in SLOTS)
    context = (
        "The BRAN and raw directions were learned in NHANES J 2017–2018 and evaluated in "
        "NHANES L 2021–2023. Stiffness is reported in kPa and elevated spot UACR is a binary "
        "classification at 30 mg/g or higher in one interpretable spot sample. UACR may reflect urinary albumin, urinary creatinine, "
        "or both. It is not persistent albuminuria or a diagnosis of kidney disease. The UACR "
        "models condition on measured stiffness. The four fixed positions use Holm adjustment, "
        "and unsupported positions remain in the family. This adjustment does not cover the preceding exploratory research program. Intervals condition on the frozen "
        "J-trained direction and fixed calibration. They do not include direction-learning or "
        "bridge uncertainty. These are model-adjusted associations, not causal effects, treatment "
        "effects, or patient-level matching. The raw profile is a contextual control, not a "
        "superiority hurdle. No retinal pixels enter the clinical-only model. Exposure inherited "
        "from model development remains unresolved. The results do not establish a subtype, "
        "novelty, or clinical utility."
    )
    return findings + "\n\n" + context + "\n"


def build_artifacts(aggregate: object) -> MappingProxyType:
    _ordered_effects(aggregate)
    svg, pdf, png = render_figures(aggregate)
    reading = clinical_reading(aggregate).encode("utf-8")
    table = render_tsv(aggregate).encode("utf-8")
    artifacts = {
        "effects.tsv": table,
        "clinical_reading.txt": reading,
        "effects.svg": svg,
        "effects.pdf": pdf,
        "effects.png": png,
    }
    _require(tuple(artifacts) == OUTPUTS and all(type(value) is bytes for value in artifacts.values()))
    return MappingProxyType(artifacts)


def _validate_saved(saved: object) -> tuple[dict, dict, dict]:
    _require(type(saved) is dict and set(saved) == {"protocol", "aggregate", "pins", "audit"})
    protocol, aggregate, pins, audit = (
        saved["protocol"], saved["aggregate"], saved["pins"], saved["audit"]
    )
    _require(type(protocol) is dict and type(aggregate) is dict and type(pins) is dict
             and type(audit) is dict)
    _require(set(pins) == _CLINICAL_RECEIPTS and all(_hex(value) for value in pins.values()))
    _require(protocol.get("schema") == clinical.SCHEMA + "-protocol"
             and protocol.get("status") == "frozen_before_effect"
             and protocol.get("contract_sha256") == clinical.rt.CONTRACT_SHA256
             and _hex(protocol.get("admission_sha256"))
             and type(protocol.get("support")) is dict
             and set(protocol["support"]) == {"primary", "renal"}
             and protocol["support"]["primary"] is True
             and type(protocol["support"]["renal"]) is bool)
    _require(type(protocol.get("code_sha256")) is dict and protocol["code_sha256"]
             and all(type(name) is str and _hex(value)
                     for name, value in protocol["code_sha256"].items()))
    _require(type(protocol.get("source_receipts")) is dict
             and protocol["source_receipts"]
             and all(type(name) is str and _hex(value)
                     for name, value in protocol["source_receipts"].items()))
    _require(_hex(protocol.get("cache_sha256")))
    _require(type(protocol.get("model_receipts")) is dict
             and all(type(name) is str and _hex(value)
                     for name, value in protocol["model_receipts"].items()))
    _require(aggregate.get("schema") == clinical.SCHEMA + "-aggregate"
             and aggregate.get("protocol_sha256") == pins["protocol.json"]
             and aggregate.get("exact_private_replay") is True
             and all(aggregate.get(name) is value for name, value in clinical.FLAGS.items()))
    _require(audit.get("schema") == clinical.SCHEMA + "-audit"
             and audit.get("status") == "saved_bytes_verified"
             and audit.get("source_and_code_bindings_verified") is True
             and audit.get("model_loaded") is False
             and audit.get("cache_decoded") is False
             and audit.get("receipts") == {
                 name: pins[name] for name in ("protocol.json", "aggregate.json", "completed.json")
             }
             and all(audit.get(name) is value for name, value in clinical.FLAGS.items()))
    _require(effect.validate_aggregate(aggregate.get("effects")))
    return protocol, aggregate, pins


def _report_code_hashes() -> dict[str, str]:
    result = {}
    for name in _REPORT_CODE:
        path = ROOT / name
        digest = _hash_file(path)
        result[name] = digest
    return result


def _manifest_base(saved: object, report_code: dict[str, str]) -> dict:
    protocol, aggregate, pins = _validate_saved(saved)
    _require(type(report_code) is dict and set(report_code) == set(_REPORT_CODE)
             and all(_hex(value) for value in report_code.values()))
    return {
        "schema": SCHEMA + "-manifest",
        "status": "report_completed",
        "clinical_receipt_sha256": dict(pins),
        "source_receipt_sha256": dict(protocol["source_receipts"]),
        "cache_sha256": protocol["cache_sha256"],
        "model_receipt_sha256": dict(protocol["model_receipts"]),
        "scientific_contract_sha256": protocol["contract_sha256"],
        "clinical_admission_sha256": protocol["admission_sha256"],
        "clinical_code_sha256": dict(protocol["code_sha256"]),
        "report_code_sha256": dict(report_code),
        "effect_schema": aggregate["effects"]["schema"],
        "effect_slots": list(SLOTS),
        "source_projection_reopened": False,
        "private_cache_decoded": False,
        "model_loaded": False,
        "patient_content_emitted": False,
        "manifest_excluded_from_its_own_output_hashes": True,
    }


def _write_new(path: Path, content: bytes) -> None:
    _require(type(content) is bytes and path.parent.is_dir() and not path.parent.is_symlink()
             and not path.exists() and not path.is_symlink())
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.fchmod(descriptor, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())


def write_bundle(output: Path, artifacts: MappingProxyType, manifest: dict) -> dict:
    """Create a new private report folder and record the hash of every output file."""
    output = Path(output)
    _require(type(artifacts) is type(MappingProxyType({}))
             and tuple(artifacts) == OUTPUTS
             and type(manifest) is dict and manifest.get("schema") == SCHEMA + "-manifest")
    _require(output.parent.is_dir() and not output.parent.is_symlink()
             and not output.exists() and not output.is_symlink())
    output.mkdir(mode=0o700)
    os.chmod(output, 0o700)
    for name in OUTPUTS:
        _write_new(output / name, artifacts[name])
    output_hashes = {name: _hash_file(output / name) for name in OUTPUTS}
    completed = dict(manifest)
    completed["output_sha256"] = output_hashes
    manifest_bytes = (json.dumps(completed, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    _write_new(output / "manifest.json", manifest_bytes)
    return {"status": "report_completed", "output": output.name,
            "output_sha256": output_hashes, "patient_content_emitted": False}


def run() -> dict:
    """Render only when REPORT_ADMITTED is True and the saved-output audit passes."""
    _require(REPORT_ADMITTED is True)
    try:
        with clinical.rt.quiet_lock():
            saved = clinical.authenticate_saved(require_audit=True)
            _protocol, aggregate, _pins = _validate_saved(saved)
            artifacts = build_artifacts(aggregate["effects"])
            manifest = _manifest_base(saved, _report_code_hashes())
            return write_bundle(OUT, artifacts, manifest)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ValueError(ERROR) from None


def main() -> int:
    if REPORT_ADMITTED is not True:
        print(json.dumps({"status": "report_disabled", "patient_content_emitted": False},
                         sort_keys=True))
        return 2
    try:
        result = run()
    except Exception:
        print(json.dumps({"status": "report_failed", "patient_content_emitted": False},
                         sort_keys=True))
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
