# BRAN paper figures

This folder rebuilds the nine figures of the BRAN manuscript, five main and four Extended Data figures, as editable PowerPoint slides from the aggregate tables in `source_data/`. The build draws ten panel figures, checks each one and then composes the nine manuscript figures from them. Plots are native PowerPoint charts whose values live in the embedded workbook, so a reader can open a figure and use Edit Data to see every plotted number. Each panel figure has a check script that reopens the built slide, reads the chart series back and compares them exactly with the tables. Nine of the ten checks also compare the printed text. The Figure 2 check covers its chart series and the source names printed in panel a, and it confirms that the family boxes print no condition count. [FIGURE_STYLE.md](FIGURE_STYLE.md) describes the palette, chart types, icons and checks.

## Rebuild the figures

These commands clone release 1.0.6 and rebuild its figures.

```sh
git clone --branch v1.0.6 https://github.com/ethanwu2011/BRAN.git
cd BRAN
python3.12 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r paper/requirements-figures.txt
bash paper/rebuild_figures.sh
```

The script first checks the synced files against `SYNC_MANIFEST.json` and runs the privacy scan. It then builds each of the ten panel figures, runs its check and prints one line per figure. When all ten checks end with `FAILURES 0`, it runs `compose_final.py` and prints where the composed figures are. A complete run ends with `ALL 10 FIGURES BUILT AND CHECKED, FAILURES 0, FINAL SET COMPOSED` and exits with status 0.

The manuscript figures are the nine files in `paper/output/final/`, `Figure_1.pptx` to `Figure_5.pptx` and `Extended_Data_Figure_1.pptx` to `Extended_Data_Figure_4.pptx`, with previews when LibreOffice is installed. The ten panel builds, their previews and the logs in `paper/output/` are intermediate files, and Git ignores the whole folder. Set `BRAN_FIGURE_OUT` to write elsewhere and `PYTHON` to choose another interpreter. `python paper/combine_figures_deck.py --final` joins the nine figures into one editable deck, `final/BRAN_all_figures_editable.pptx`.

### System tools

- Python 3.12. The pinned packages in `requirements-figures.txt` were recorded with Python 3.12.4.
- `rsvg-convert` from librsvg embeds the icons. Install it with `brew install librsvg` on macOS or `sudo apt-get install librsvg2-bin` on Debian and Ubuntu.
- Arial is used to measure label widths. macOS includes it. On Linux install Liberation Sans, which has the same character widths, with `sudo apt-get install fonts-liberation`. `BRAN_ARIAL` and `BRAN_ARIAL_BOLD` can point to other font files.
- LibreOffice and `pdftoppm` from Poppler are optional. When both are present the build also writes a PDF and a 600 dpi PNG preview of each slide. Install them with `brew install --cask libreoffice` and `brew install poppler` on macOS, or `sudo apt-get install libreoffice-impress poppler-utils` on Debian and Ubuntu. Without them the slides are still built and checked. Set `BRAN_RENDER=0` to skip the previews.

`python paper/config.py` prints the paths and tools the build will use, including which icon set the figures with optional BioRender variants will carry. The clean-room rebuilds were run on macOS arm64. The Linux route through Liberation Sans has not been tested.

## BioRender artwork

The manuscript figures use Font Awesome icons. Earlier drafts placed BioRender artwork in Figures 1, 2 and 4 and Extended Data Figure 4, and the build still places it for a user with their own BioRender license and the exports described below. Figure 1 then uses the blood tube and the eye of the BioRender Team template "Icon Pack - Anatomy, Physiology and Medicine" and the patient chart of the BioRender Team template "Icon Pack - Patient". Figure 2a uses the blood tube, eye, heart, kidney, lungs and brain of the anatomy template. Figure 4a marks retinal photographs with the same eye. Extended Data Figure 4a places three cohort icons beside the cohort names. HiRID has the patient on a ventilator and INSPIRE the adult patient holding an IV pole, both from "Icon Pack - Patient". KNHANES has the survey clipboard from the author's BioRender file "Icon Pack - Human Icons". The repository does not distribute this artwork. It holds no BioRender image, and the release checks reject one.

Without the artwork, `rebuild_figures.sh` places in each of these spots a Font Awesome icon, as in the manuscript. In Figure 1 these are the vial, image and stethoscope icons. In Figure 2a they are the image and vial icons and the family icons eye, heart-pulse, lungs and brain. In Figure 4a it is the image icon. In Extended Data Figure 4 they are the cohort icons named in its build script. When the two builds of Figures 1 and 2 were compared on 14 and 15 December 2026, they had identical charts, embedded workbooks, text and other shapes, apart from four connectors glued to the icons, two in each figure, which follow the icon. The two builds of Extended Data Figure 4 differed only in the pictures, and the checks of all three figures passed with either icon set. In the Figure 4 build the icon choice changes only the picture of panel a, and its check does not inspect icons. The manuscript legends credit these icons as "Icons from Font Awesome Free (CC BY 4.0)."

A user with their own BioRender license and the three exports below can build the BioRender variants. One of them is the author's own BioRender file.

1. In BioRender, export the template "Icon Pack - Anatomy, Physiology and Medicine" as a PNG at 300 DPI with a transparent background and save it as `paper/icons/biorender/exports/anatomy_physiology_medicine.png`. The author's export was 3000 by 2100 pixels.
2. Export the template "Icon Pack - Patient" in the same way as `paper/icons/biorender/exports/icon_pack_patient.png` (3000 by 2100 pixels). The KNHANES clipboard comes from the author's file "Icon Pack - Human Icons", saved as `paper/icons/biorender/exports/icon_pack_human_icons.png` (4950 by 3300 pixels). Its template identifier was not recorded.
3. Run `python paper/icons/biorender/crop_anatomy.py` and `python paper/icons/biorender/crop_people.py`. They cut the icons from fixed pixel boxes into `paper/icons/biorender/anatomy/` and `paper/icons/biorender/people/`, without recoloring or resampling. `crop_people.py` writes the patient chart of Figure 1 and the three cohort icons, and it needs both of its exports.
4. Run `bash paper/rebuild_figures.sh`.

Git ignores the exports, anatomy and people folders. The crop boxes fit the author's exports of December 2026, and `crop_people.py` stops if a box edge crosses a drawing. If BioRender has since changed a template, adjust the boxes by eye. `BRAN_BIORENDER_DIR` can point to another folder that holds the anatomy and people folders, and `BRAN_BIORENDER=0` forces the Font Awesome icons. Figures 1, 2 and 4 use one set, the six anatomy cut-outs and `people/patient_chart.png`. Extended Data Figure 4 uses the three cohort cut-outs. A partial set stops the build, so a figure never mixes the two icon sets. A user who has the anatomy cut-outs but cannot run `crop_people.py` sets `BRAN_BIORENDER=0` or removes the anatomy cut-outs. With the cut-outs, the Figure 1 and Extended Data Figure 4 checks confirm that each embedded BioRender picture equals its cut-out file byte for byte, and the Extended Data Figure 4 check also checks the place, size and aspect ratio of each cohort icon. The checks of Figures 2 and 4 do not inspect icons.

## Figures and their tables

The table lists the panel builds under their folder names, which keep the figure numbers of an earlier draft. The last column gives the manuscript figure that holds each panel build after `compose_final.py`.

| Panel build | Folder | Content | Inputs | In the manuscript |
| --- | --- | --- | --- | --- |
| Figure 1 | `fig1` | BRAN design and training data | `fig1a_training_sources.csv` for the counts and `fig1/FACTS.md` for the design facts | Figure 1 |
| Figure 2 | `fig2` | Condition detection from retinal, clinical and combined inputs | `fig2_*.csv` and `fig1a_training_sources.csv` | Figure 2 |
| Figure 3 | `fig3` | Detection as clinical fields are removed | `missing_fields_auroc.csv`, `missing_fields_five_pattern_auroc.csv`, and `missing_fields_paired_difference.csv` for the check | Figure 3a and 3b |
| Figure 4 | `fig4` | BRAN compared with single-modality foundation models | `fig3*.csv`, `fig4*.csv` | Figure 3c and 3d (panels a and b), Extended Data Figure 1c (panel c) |
| Figure 5 | `fig5` | Estimating an erased complete blood count | `cbc_b_mae.csv`, `cbc_b_reference_intervals.csv`, `fig5c_pearson_r.csv`, `fig5d_hb_calibration.csv` | Figure 4 |
| Figure 6 | `fig6` | Clinical patterns in the BRAN embedding | `fig5a_*.csv`, `fig5b_*.csv`, `fig5c_liver.csv`, `fig5d_mortality.csv` | Figure 5 |
| Extended Data Figure 1 | `ed1` | Single and combined inputs | `ed1_*.csv`, `fig2_b_macro_gain_table.csv` | Extended Data Figure 1a and 1b |
| Extended Data Figure 2 | `ed2` | Paired AUROC differences between BRAN and comparators | `ed2_paired_auroc_difference.csv` | Extended Data Figure 2 |
| Extended Data Figure 3 | `ed3` | Blood count completion against ridge and median comparators | `cbc_ed_*.csv` except `cbc_ed_b_bran_without_retina_minus_ridge.csv` | Extended Data Figure 3 |
| Extended Data Figure 4 | `ed4` | External cohorts without retinal images | `external_*.csv` | Extended Data Figure 4 |

Panel b of the Figure 3 build shows the macro AUROC of each method averaged over the five missingness patterns, and its check requires each BRAN minus comparator gap to equal the paired estimate in `missing_fields_paired_difference.csv`. Panels c and d of the Figure 5 build do not draw ridge regression, which Extended Data Figure 3 shows. Their tables keep the ridge rows with `drawn_in_fig5c` and `drawn_in_fig5d` False. The Extended Data Figure 3 build draws panels a to g in the lettering of the manuscript. It does not draw BRAN without the retina minus ridge per value, whose values stay in `cbc_ed_b_bran_without_retina_minus_ridge.csv`, and panels c and d show their arm values without paired-difference plots. Panel b of the Figure 1 build shows typed age as reported or unknown, and the Figure 2 build prints no condition count in the family boxes of panel a. Panel c of the Figure 6 build prints "Three markers added" for the adjustment that `fig5c_liver.csv` calls "Liver tests added", which adds platelet count, albumin and bilirubin. Negative numbers print with a hyphen as the minus sign.

Some table names keep the figure numbers of an earlier draft. Each build script names the exact tables it reads. Thirteen tables are not drawn. `supp_exploratory_series.csv` holds Supplementary Tables 4 and 5, which list the exploratory survey series. `cbc_b_retina_age_paired_difference.csv` is read by the check of the Figure 5 build and `missing_fields_paired_difference.csv` by the check of the Figure 3 build. `fig2_text_macro_auroc_by_input.csv`, `missing_fields_paired_by_pattern.csv`, `ed1_condition_set_sensitivity.csv`, `ed1_bran_state_by_input.csv`, `ed1_bran_minus_combined.csv`, `ed1_bran_minus_single_fm.csv`, `cbc_ed_b_bran_without_retina_minus_ridge.csv`, `fig5c_liver_paired_change.csv` and `fig5d_injury_negative_control.csv` hold results that the manuscript text reports or reported. `fig3b_model_inputs_basis.csv` names the aggregate field behind each cell of the design table in panel b of the Figure 4 build.

## What a public clone reproduces

These results follow from the repository alone.

- Every plotted value and interval of the figures, from the tables in `source_data/`, and the printed numbers that the check scripts compare. The check scripts confirm that each panel build matches the tables exactly, and `compose_final.py` asserts that the manuscript figures copy every chart and workbook unchanged.
- The Figure 1 counts, which are rounded lower bounds per training source read from `source_data/fig1a_training_sources.csv`. The Figure 1 check also requires the counts written in `fig1/FACTS.md` to equal them.
- The layout and colors of each slide, the composition of the manuscript figures, and every icon of the manuscript figures.

These steps need restricted material and cannot run from a public clone.

- Writing the tables. The 25 scripts in `extract/` wrote the 49 tables from aggregate reports of the BRAN analyses, such as `core_claims.json` and the aggregate of the erased blood count analysis. Those reports stay under the owner's access controls, so the extract and cross-check scripts are included as a record. Every table except the design table `fig3b_model_inputs.csv` carries `source_file`, `source_key` and `source_sha256` columns that name the aggregate entry behind each row and its hash. The sync checked each hash against the workspace file and recorded it under `aggregate_sources` in `SYNC_MANIFEST.json`. `../PROVENANCE.md` maps each panel to its table, aggregate and script and lists the gaps.
- Rebuilding the number ledger. `ledger/build_ledger.py` reads the manuscript, the tables and the aggregates, and it reads the analysis code with Git at the code commit `03a0b57c0a65f7dbc23817f966a927dc49b38a50`, which is in the authors' archive and not in the public history, so it runs only in the author's workspace with that archive. `ledger/sentence_aliases.json` maps each reworded sentence to the earlier sentence whose rules apply to it.
- Producing the aggregate reports. They come from the analyses in `research/` and `analysis/`, which need authorized datasets, retinal features, fitted preprocessing and model weights. See the [research code guide](../docs/research_reproduction.md).
- The BioRender variants of Figures 1, 2 and 4 and Extended Data Figure 4, whose artwork a user must export under their own BioRender license as described above.
- Identical PDF and PNG previews, which depend on the installed LibreOffice version.

The `.pptx` files themselves are deterministic. The toolkit uses no random numbers and writes fixed timestamps, so the same code, tables, icons, package versions and `rsvg-convert` give the same bytes. The [validation record](../docs/validation.md) lists the byte-for-byte comparisons with the author's workspace figures.

## Files

- `bran_pptx.py` is the shared toolkit for slides, native charts, connectors and icons.
- `fig1` to `fig6` and `ed1` to `ed4` hold the build script and the check script of each panel build. `fig1/FACTS.md` holds the design facts of Figure 1.
- `compose_final.py` composes the nine manuscript figures from the panel builds into `final/` of the output folder. `combine_figures_deck.py` joins figures into one editable deck, the nine final figures with `--final`.
- `palette/` holds the color vision checks behind the blue and red palette.
- `icons/` holds Font Awesome Free 6.6.0 SVG icons and their license, and the crop scripts `icons/biorender/crop_anatomy.py` and `icons/biorender/crop_people.py`, which cut the BioRender icons out of licensed exports. It holds no BioRender artwork.
- `source_data/` holds the aggregate tables.
- `extract/` holds the scripts that wrote and cross-checked the tables in the author's workspace.
- `ledger/` holds the number ledger, one row per printed number with its source. `text_numbers_V3.33.csv` and its log cover the submitted text. The ledgers of earlier manuscript versions are kept beside it, named by version, from `text_numbers.csv` for the earliest to `text_numbers_V3.28.csv`, five of them with a log. The folder also holds `build_ledger.py` and its sentence alias file `sentence_aliases.json`.
- `config.py` resolves the source data folder, the output folder, the fonts, LibreOffice and the BioRender cut-outs.
- `rebuild_figures.sh` builds and checks the ten panel figures and composes the nine manuscript figures.
- `requirements-figures.txt` pins the Python packages.
- `privacy_scan.py` screens every file in this folder before release.
- `sync_from_workspace.sh`, `sync_patch.py` and `SYNC_MANIFEST.json` copy and record the figure code from the author's workspace.
- `FIGURE_STYLE.md` describes the figure conventions.
- `rebuild_all.sh` is the rebuild script of the workspace, kept as a record. Use `rebuild_figures.sh` in the repository.
- `render_figures.py` is the October 2026 renderer for the earlier six-figure scene format. It is kept because `tests/test_paper_figures.py` exercises it. It does not build the current figures.

## How the repository copies differ from the workspace

`sync_from_workspace.sh` copies the files byte for byte. `sync_patch.py` then changes only the twenty build and check scripts, the toolkit, `compose_final.py`, `combine_figures_deck.py`, `fig1/FACTS.md` and the ledger logs, whose absolute workspace folder it replaces with `<workspace>`.

- In `fig1/FACTS.md` it removes a drafting instruction and an earlier legend draft and names fold 0 as the training stage of the counts, as the manuscript legend does. The build and check parse none of those lines.
- In the build and check scripts it adds three import lines after the `HERE` definition and routes the source data folder, the Figure 1 facts file, the output folder, the LibreOffice path, the Arial path and the optional preview step through `config.py`.
- It patches `fig1/build_fig1.py`, `fig1/check_fig1.py` and `fig2/build_fig2.py` so they read the BioRender cut-outs through `config.py` and fall back to the Font Awesome icons when the cut-outs are absent. In Figure 1 the fallback empties the map from the vial, image and stethoscope icons to their BioRender pictures, and the sync asserts that the lines drawing those three icons appear verbatim in the workspace's archived Font Awesome version of the build script. The fallback lines of Figure 2 are copied from the archived Font Awesome version of its build script, and the sync asserts that each one appears there verbatim.
- It makes the BioRender eye of `fig5/build_fig5.py` depend on `config.biorender_icons()`, so a build without the cut-outs draws the Font Awesome image icon that the script already holds.
- `ed4/build_ed4.py` and `ed4/check_ed4.py` carry their own Font Awesome fallback, so the patch only makes them read the cut-outs through `config.py`, and the sync asserts that each line of that fallback is present.
- `fig1/check_fig1.py` hashes the restricted aggregate behind `fig1a_training_sources.csv`. The patch makes it hash that file when `BRAN_WORKSPACE` points to the workspace and otherwise compare the table's `source_sha256` with the hash that the sync verified.
- In `compose_final.py` and `combine_figures_deck.py` the patch points the figure folder at the output folder of `config.py` and makes the previews of the composed figures optional.

Every patch is asserted to apply, and every patched line ends with the comment `repo patch, see paper/sync_patch.py`. `SYNC_MANIFEST.json` lists each file with its workspace origin, the hash of the original and the hash of the repository copy. `python paper/sync_patch.py --verify` checks the copies against it.

## Privacy

The tables hold aggregate estimates, confidence intervals, counts of conditions, bootstrap settings, fixed seeds and lower bounds on cohort sizes. The ledger also holds the manuscript sentence of each number and the path and key of its source. They contain no patient rows, identifiers, notes, images, predictions, embeddings, bootstrap draws, model weights or fold assignments. `privacy_scan.py` runs at every sync and every rebuild. It allows tables only in `source_data/` and `ledger/`, icons only in `icons/svg/`, and one JSON file besides `SYNC_MANIFEST.json`, `ledger/sentence_aliases.json`, which must hold only manuscript sentences with no date or absolute path. It skips local BioRender cut-outs and exports and reports any BioRender file that Git tracks. It flags identifier-like columns, person counts below 10, dates, long integer keys other than seed columns, absolute paths, credential patterns, personal home-folder paths and e-mail addresses. Two columns of `supp_exploratory_series.csv`, where each row is an analysis and not a person, are exempt from the column-name and date checks. `r7_fold` names the encoder fold of each analysis and `run_date` the time its result was written, and every cell of both must match a fixed pattern instead. A clean scan is a screen, not a privacy certification.

## Licenses

The code follows the repository [MIT license](../LICENSE). The icons are Font Awesome Free by Fonticons, Inc. under CC BY 4.0, with the full notice in `icons/FONT_AWESOME_LICENSE.txt`. A figure that uses them credits "Icons from Font Awesome Free (CC BY 4.0)" in its legend. BioRender artwork is not covered by the repository license and is not distributed.

## Updating from the author's workspace

Maintainers with access to the workspace refresh this folder with these two commands.

```sh
BRAN_WORKSPACE=/path/to/workspace bash paper/sync_from_workspace.sh
bash paper/rebuild_figures.sh
```

The sync removes the previous copies, copies the current files, confirms each copy against the workspace, applies and asserts the patches, hashes every restricted aggregate that a table names in `source_sha256` and stops on any difference, rewrites `SYNC_MANIFEST.json` and runs the privacy scan. It never copies BioRender artwork, and it leaves local exports and cut-outs in `icons/biorender/exports/`, `icons/biorender/anatomy/` and `icons/biorender/people/` in place. `BRAN_WORKSPACE` must name the workspace folder, and the sync stops if it is unset.
