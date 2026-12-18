# BRAN

BRAN learns a unified patient representation from incomplete blood, retinal and clinical data. It encodes blood measurements, other clinical measurements, typed age and retinal image features into a 192-dimensional state. The paper uses this state for condition detection, for estimating an erased complete blood count (CBC) and for further clinical analyses when some inputs are missing.

This repository holds the model code, the code of the analyses behind the paper results and the aggregate tables behind the paper figures. It holds no patient data and no trained weights. [REPRODUCE.md](REPRODUCE.md) lists the commands for each level of reproduction and what each level needs.

In the code, the model version used in the paper is called R7, and file and package names keep that name, for example `src/bran_robust_clinical_r7.py` and the package `bran-r7-source`.

## Model

R7 applies `3 * asinh(x / 3)` to the cleaned clinical values before both clinical encoder paths of its parent architecture, `BRANMultisourceAnchoredModelV3`. The observation masks, the typed-age input, the target heads and the 192-dimensional state are those of the parent.

## Quick start

Use Python 3.10 or newer and PyTorch 2.6 or newer. The checks were run with Python 3.12 on CPU, and the examples need no GPU.

```sh
git clone --branch v1.0.6 https://github.com/ethanwu2011/BRAN.git
cd BRAN
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[test,figures]'
python -m unittest discover -s tests -v
python examples/synthetic_encode.py
python examples/synthetic_end_to_end.py
```

The examples use generated tensors. The end-to-end example fits a small model, saves a checkpoint, reloads it and runs inference on synthetic inputs. Its short training loop is not the training recipe of the paper and does not recreate a trained BRAN model.

The model takes 59 clinical values with observation masks, 384-dimensional retinal features with visibility masks and a seven-coordinate typed-age input. Forty-three continuous fields are eligible, and eleven history slots are disabled. The native heads give 26 condition outputs and nine CBC estimates. The shared and private blocks of the state are parts of the architecture, not established biological compartments.

For CBC completion, the target values and their observation flags are removed before the model infers the state. With no physiological input the model abstains, even when age is known. Reconstructing retinal features is not the same as generating retinal images. Read the [input format](docs/input_contract.md) and the [inference guide](docs/inference.md) before you use local data.

## Contents

- `src/` holds the six architecture modules, which are identical to their copies in `research/`, and the inference interface `bran_r7_release`.
- `schemas/` holds the definition of the clinical fields and model outputs.
- `research/` holds the original training and evaluation code, 425 modules, with its import map and hash records.
- `analysis/` holds, in 19 folders, the code of the further analyses behind the paper results and of the exploratory survey series that the Methods describe. Each folder has a README, and `analysis/MANIFEST.json` gives the SHA-256 and identity record of each file.
- `paper/` holds the figure code and its check scripts, the script that composes the manuscript figures from the panel builds, the 49 aggregate Source Data tables of the figures and of Supplementary Tables 4 and 5, the extract scripts that wrote those tables, the number ledger that traces every number printed in the manuscript, the Font Awesome icons and the figure conventions in `paper/FIGURE_STYLE.md`.
- `PROVENANCE.md` maps each figure panel and Supplementary Tables 4 and 5 to the Source Data table, the aggregate file behind it with its SHA-256, the extract script and the code that produced the aggregate. It also summarizes the number ledger and lists the known gaps in that chain.
- `REPRODUCE.md` gives the commands for each level of reproduction.
- `docs/` holds the input format, the inference guide, notes on data access, the research code guide, the validation record, the release notes and the release checklist.
- `tools/` holds `research_snapshot.py`, which checks `research/` against the hashes in `tools/reviewed_sources.txt`, and `check_as_run.py`, which writes runnable copies of `analysis/` and `research/` and, with the authors' archive, checks that their code is the code that ran.
- `examples/` holds two demonstrations on generated inputs.
- `tests/` holds synthetic tests of the interface, the schema and the figure renderer.
- `pyproject.toml` and `requirements.txt` describe the installable package and its dependency. `requirements-lock.txt` pins the exact package versions behind the release checks, and `requirements-research.txt` lists the package versions of the local research environment. `CITATION.cff` gives the software citation.
- `SOURCE_MANIFEST.json` records the hashes of the core source files.
- `scripts/verify_release.py` checks the file policy, the hashes of the figure tables, icons and core source files, and that no BioRender artwork or raster image is tracked.
- `RIGHTS_STATUS.md` records the licenses.

## Reproducing the paper figures

The figure code rebuilds the nine figures of the manuscript, five main and four Extended Data figures, as editable PowerPoint slides from the aggregate tables in `paper/source_data/`. No restricted data are needed.

```sh
git clone --branch v1.0.6 https://github.com/ethanwu2011/BRAN.git
cd BRAN
python3.12 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r paper/requirements-figures.txt
bash paper/rebuild_figures.sh
```

The build needs `rsvg-convert` from librsvg and the Arial font, or Liberation Sans on Linux. LibreOffice and Poppler are optional and add PDF and PNG previews. The script first builds ten panel figures, whose folder names keep the figure numbers of an earlier draft. Each has a check script that reads the plotted series back from the built slide and compares them exactly with the tables. Nine of the ten checks also compare the printed text. The Figure 2 check covers the chart series and the source names printed in panel a, and it confirms that the family boxes print no condition count. When all ten checks end with `FAILURES 0`, `paper/compose_final.py` composes the nine manuscript figures from the panel builds. It copies shapes, charts and chart workbooks without redrawing them and asserts that each copied chart and workbook equals its source. A complete run ends with `ALL 10 FIGURES BUILT AND CHECKED, FAILURES 0, FINAL SET COMPOSED`.

The manuscript figures are the nine files in `paper/output/final/`, `Figure_1.pptx` to `Figure_5.pptx` and `Extended_Data_Figure_1.pptx` to `Extended_Data_Figure_4.pptx`. The panel builds, previews and logs in `paper/output/` are intermediate files, and `PROVENANCE.md` maps each panel build to the manuscript figures. `python paper/combine_figures_deck.py --final` joins the nine figures into one editable deck in the same folder.

A public clone reproduces these results.

- Every plotted value and interval, and the printed numbers that the checks compare, checked against the tables.
- The training-source counts of Figure 1, which are rounded lower bounds.
- The layout and colors of every slide, and every icon.

The manuscript figures use the Font Awesome icons that the default build places, so a public build reproduces all nine of them. Earlier drafts placed BioRender artwork in Figures 1, 2 and 4 and Extended Data Figure 4. That artwork is not in this repository and must not be added to it. A user with their own BioRender license and a copy of the author's BioRender file "Icon Pack - Human Icons" can still build those variants, as the [figure guide](paper/README.md#biorender-artwork) describes.

These steps need restricted data and cannot run from a public clone.

- Writing the tables and the number ledger. `paper/extract/` holds the 25 scripts that wrote the 49 tables from aggregate reports of the BRAN analyses, and `paper/ledger/build_ledger.py` traces each printed number to its source. The aggregate reports and the manuscript source stay with the author, so these scripts are included as a record. `PROVENANCE.md` lists the places where the chain is incomplete.
- Producing the aggregate reports, which needs the analyses in `research/` and `analysis/` with authorized datasets, retinal features, fitted preprocessing and model weights.
- Model training, evaluation and any new estimate.

The [figure guide](paper/README.md) lists the system tools, the role of each file and how the figure code is synced from the author's workspace.

## Reproducing the research

There are three levels of use.

1. Run the synthetic examples and tests without clinical data.
2. Rebuild the paper figures from the included aggregate tables, as described in [Reproducing the paper figures](#reproducing-the-paper-figures).
3. Reproduce the analyses with the original code, authorized datasets, compatible retinal features, fitted preprocessing, checkpoints and the run records that the runners check.

The [research code guide](docs/research_reproduction.md) maps the original entry points and their dependencies. `analysis/README.md` lists the further analyses behind the paper, and `PROVENANCE.md` traces each figure panel and key number to its table, aggregate and code.

The code in `analysis/` and `research/` is the code that ran, with two changes in this release. Comments and docstrings were rewritten, and folder roots of the author's machine are written as `$BRAN_WORKSPACE`, the project workspace, `$BRAN_DATA_HOME`, the folder that holds the downloaded datasets, and `$BRAN_META_PYTHON`, a separate Python interpreter that one research script uses to read image metadata. Shell scripts read these as environment variables. The authors keep the files as they ran, which match the SHA-256 that each run recorded, in a private archive that they share on request. With that archive fetched, the first command below shows that every Python and shell file in those folders runs the same code as its as-run version. The second works from a public clone and writes runnable copies with your own folders.

```sh
python tools/check_as_run.py check
BRAN_WORKSPACE=/path/to/workspace BRAN_DATA_HOME=/path/to/data python tools/check_as_run.py materialize /path/to/copy
```

[Running an analysis](analysis/README.md#running-an-analysis) explains how to assemble a project root from these copies, and why runners that hash their own code need the as-run files from the archive. The runners keep their source and fold checks. Do not disable them to make an incompatible workspace run. `requirements-research.txt` lists the exact package versions of the local research environment. It is an inventory, not a lock file for every platform. No clinical experiment was rerun for this release.

## Data and weights

This repository distributes no patient records, images, notes, identifiers, embeddings, predictions, fitted transforms or weights. The only result tables are the aggregate Source Data in `paper/source_data/` and the number ledger in `paper/ledger/`, which pairs each number printed in the manuscript with its source value. Keep real inputs and outputs in a separate restricted workspace. Git ignore rules and automated scans help, but they do not replace reading what you share.

Datasets are available from their providers. Release of the trained parameters has not been approved. A model built with random weights does not reproduce the results of the paper. See [data and access](docs/privacy_and_access.md).

The learned state is a research representation. It is not a calibrated posterior, a biological compartment or an individual clinical recommendation. The synthetic tests check software behavior only.

## Release status

Version 1.0.6 documents the submitted manuscript. It is a research release of code and aggregate figure data, and the public history of the repository starts with it. The authors keep the earlier releases in a private archive and share it on request. The [release notes](docs/release_notes.md) list what changed in this release, and the [validation record](docs/validation.md) lists its checks and their limits. The code is available under the [MIT license](LICENSE). Citation details for the paper, access to the trained parameters and a persistent archival identifier are tracked in the [release checklist](docs/release_checklist.md).
