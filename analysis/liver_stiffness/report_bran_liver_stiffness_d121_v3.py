"""Render the D121 report, version 3, with a wrapped left row label, after the saved-output audit."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import MappingProxyType

import report_bran_liver_stiffness_d121 as original
import report_bran_liver_stiffness_d121_v2 as v2
import run_bran_liver_stiffness_d121 as clinical


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "BRAN_LIVER_STIFFNESS_D121_REPORT_V3"
REPORT_ADMITTED = True
ERROR = "bran_liver_stiffness_d121_report_invalid"
_VERSION_CODE = (
    "report_bran_liver_stiffness_d121_v2.py",
    "tests/test_report_bran_liver_stiffness_d121_v2.py",
    "report_bran_liver_stiffness_d121_v3.py",
    "tests/test_report_bran_liver_stiffness_d121_v3.py",
)


def _require(condition: object) -> None:
    if not bool(condition):
        raise ValueError(ERROR) from None


def _version_code_hashes() -> dict[str, str]:
    result = {}
    for name in _VERSION_CODE:
        path = ROOT / name
        _require(path.is_file() and not path.is_symlink())
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def _assert_text_inside_canvas(figure: object) -> None:
    """Reject figure text and row labels whose layout extends off the canvas."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    canvas = figure.bbox
    tolerance = 1.5
    artists = list(figure.texts)
    artists.extend(label for axis in figure.axes for label in axis.get_yticklabels())
    for artist in artists:
        if not artist.get_visible() or not artist.get_text():
            continue
        bounds = artist.get_window_extent(renderer=renderer)
        _require(bounds.x0 >= canvas.x0 - tolerance
                 and bounds.y0 >= canvas.y0 - tolerance
                 and bounds.x1 <= canvas.x1 + tolerance
                 and bounds.y1 <= canvas.y1 + tolerance)


def render_figures(aggregate: object) -> tuple[bytes, bytes, bytes]:
    """Render the validated two-panel figure with the raw row label wrapped."""
    rows = original._ordered_effects(aggregate)
    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    panels = (
        (original._panel_rows(rows, "stiffness"), "Measured stiffness",
         "Percent difference in conditional geometric mean\nper J profile SD"),
        (original._panel_rows(rows, "uacr"), "Spot UACR ≥30 mg/g",
         "Percentage point difference per J profile SD"),
    )
    with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
        figure = Figure(figsize=(11.0, 4.3))
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2, sharey=True)
        figure.subplots_adjust(left=0.17, right=0.98, bottom=0.27, top=0.78, wspace=0.36)
        for axis, (panel_rows, title, x_label) in zip(axes, panels, strict=True):
            axis.set_title(title)
            axis.set_xlabel(x_label, labelpad=10)
            axis.set_xlim(*original._axis_bounds(panel_rows))
            axis.set_yticks((0, 1), ("BRAN", "Raw measurement\ncontrol"))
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
        _assert_text_inside_canvas(figure)
        svg_stream, pdf_stream, png_stream = io.BytesIO(), io.BytesIO(), io.BytesIO()
        figure.savefig(svg_stream, format="svg", metadata={"Date": None})
        figure.savefig(pdf_stream, format="pdf", metadata={"CreationDate": None, "ModDate": None})
        figure.savefig(png_stream, format="png", dpi=160)
    return svg_stream.getvalue(), pdf_stream.getvalue(), png_stream.getvalue()


def build_artifacts(aggregate: object) -> MappingProxyType:
    """Reuse the saved table and reading and replace only the figure."""
    original._ordered_effects(aggregate)
    svg, pdf, png = render_figures(aggregate)
    artifacts = {
        "effects.tsv": original.render_tsv(aggregate).encode("utf-8"),
        "clinical_reading.txt": original.clinical_reading(aggregate).encode("utf-8"),
        "effects.svg": svg,
        "effects.pdf": pdf,
        "effects.png": png,
    }
    _require(tuple(artifacts) == original.OUTPUTS
             and all(type(value) is bytes for value in artifacts.values()))
    return MappingProxyType(artifacts)


def run() -> dict:
    """Create a new V3 report folder after the saved outputs pass their hash checks."""
    _require(REPORT_ADMITTED is True)
    try:
        with clinical.rt.quiet_lock():
            saved = v2.normalize_saved(clinical.authenticate_saved(require_audit=True))
            _protocol, aggregate, _pins = original._validate_saved(saved)
            artifacts = build_artifacts(aggregate["effects"])
            manifest = original._manifest_base(saved, original._report_code_hashes())
            manifest["report_wrapper_code_sha256"] = _version_code_hashes()
            manifest["report_version"] = "bran-liver-stiffness-d121-report-v3"
            return original.write_bundle(OUT, artifacts, manifest)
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
