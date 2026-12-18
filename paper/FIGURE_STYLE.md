# Figure conventions

This note describes how the BRAN paper figures are drawn. The figure code draws ten panel builds, and `compose_final.py` composes them into the five main and four Extended Data figures of the manuscript. Every value below is taken from `bran_pptx.py`, the build and check scripts or the scripts in `palette/`.

## Format

Each figure is one PowerPoint slide 180 mm wide. Text is Arial at 6 pt, panel titles are 7 pt and panel letters are 8 pt bold. Axes are drawn at 0.5 pt and data lines at 0.75 pt. Rectangles have square corners and no decorative fill. Schematics are rectangles, lines and connectors glued to the shapes they join, so a box can be moved in PowerPoint without breaking its links. Negative numbers print with a hyphen as the minus sign.

## Palette

| Meaning | Constant | Color |
| --- | --- | --- |
| Retina, eye and retinal input | `EYE` | `#0072B2`, the Okabe and Ito blue |
| Blood, clinical values and clinical input | `BLOOD` | `#E41A1C`, the ColorBrewer Set1 red |
| Shared block, both inputs and BRAN in comparisons | `SHARED` | `#222222` |
| Comparators and references | `GRAY` | `#B0B0B0` |
| Secondary text and reference lines | `MIDGRAY` | `#7F7F7F` |
| Text and axes | `INK` | `#000000` |

Bars use softer versions of the same scheme. BRAN bars are slate `#3A4150`. Retinal and clinical bars use 50 percent tints of `EYE` and `BLOOD`, computed by `_tint` in the toolkit. Comparator bars are `#CDD1D8`. The toolkit defines no other hue.

## Color vision check

`palette/cvd_check.py` simulates protanopia, deuteranopia and tritanopia with the matrices of Machado, Oliveira and Fernandes (2009) at full severity in linear sRGB, and measures the distance between two colors as CIE76 delta E in CIELAB. Its own candidate list holds the earlier palettes. `palette/cvd_red.py` uses the same functions to compare candidate reds, including the adopted `#E41A1C`, against the blue, the near-black and the gray. `palette/cvd_pastel.py` does the same for the bar fills, and `palette/cvd_shared.py` for candidate colors of the shared block.

The scripts print the distances and apply no pass threshold. `cvd_pastel.py` computes 55 percent tints, while the toolkit draws 50 percent tints, so its distances describe fills slightly lighter than those in the figures. Run a check with `python paper/palette/cvd_red.py`.

## Native editable charts

Every plot is a native PowerPoint chart whose values live in the embedded workbook, so Edit Data in PowerPoint shows each plotted number. Dot plots are XY scatter charts with a pinned plot area, which lets labels sit beside their points as text boxes while the points stay chart data. Intervals in dot plots are two-point line series. Bar charts are native bar or column charts. Their 95% intervals are stored as two distance columns per series in the workbook and drawn as custom error bars, which PowerPoint and LibreOffice both draw. Printed values and labels are editable text boxes. In a build with the Font Awesome icons, every picture on the ten slides is an icon.

## Bar style

Bars follow what the toolkit calls the SpiceMix bar style. Fills are pastel, every bar has a thin `#22262E` outline, intervals are black, the plot area is boxed and each value is printed just beyond its upper interval. AUROC bars start at 0.5, the chance level, when zero lies below the axis range.

## Icons

The icons are Font Awesome Free 6.6.0 SVG files under CC BY 4.0, recolored with the palette and embedded as SVG with a PNG fallback. The manuscript figures use these icons only. The [figure guide](README.md#biorender-artwork) explains how a user with a BioRender license can build variants of Figures 1, 2 and 4 and Extended Data Figure 4 with BioRender artwork.

## Deterministic builds

The toolkit draws no random numbers. Icon parts are named from their order and a hash of their content, and `normalize_pptx` rewrites each `.pptx` and each embedded workbook with fixed zip timestamps and fixed creation dates. The same code, tables, icons, package versions and `rsvg-convert` therefore give the same `.pptx` bytes. The PDF and PNG previews come from LibreOffice and are not covered.

## Check scripts

Each figure folder has a check script that reopens the built `.pptx`, reads the chart series back and compares them exactly with the source data tables, or for Figure 1 with `fig1/FACTS.md` and `source_data/fig1a_training_sources.csv`. It prints one line per check and ends with `FAILURES n`. `rebuild_figures.sh` accepts a figure only when its check ends with `FAILURES 0` and exits with status 0. The other nine checks also compare the printed text on the slide with the same sources. The Figure 2 check compares the chart series of panels b and c and the source names printed in panel a, and it confirms that the family boxes of panel a print no condition count. It does not read the other printed text of the slide.
