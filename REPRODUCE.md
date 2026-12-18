# Reproducing BRAN

This page lists the commands for each level of reproduction and what each level needs. Run every command from the repository root. Levels 1 and 2 need no restricted data. The commands are for release 1.0.6, which rebuilds the figures of the submitted manuscript.

## Level 1. Software checks on generated inputs

Use Python 3.10 or newer and PyTorch 2.6 or newer. The checks were run with Python 3.12 on CPU.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install '.[test,figures]'
python -m unittest discover -s tests -v
python examples/synthetic_encode.py
python examples/synthetic_end_to_end.py
python scripts/verify_release.py
python tools/research_snapshot.py verify
python -c "import hashlib,json,pathlib as p; m=json.loads(p.Path('analysis/MANIFEST.json').read_text()); bad=[f['path'] for n,a in m['analyses'].items() for f in a['files'] if hashlib.sha256(p.Path('analysis',n,f['path']).read_bytes()).hexdigest()!=f['sha256']]; print(len(bad), 'analysis files differ from analysis/MANIFEST.json')"
```

To install the exact package versions behind the release checks, as the GitHub workflow does, replace the install line with `python -m pip install -r requirements-lock.txt` followed by `python -m pip install --no-deps .`. On Linux, first install PyTorch from the CPU index with the command at the top of `requirements-lock.txt`.

The tests and examples use generated tensors. `verify_release.py` checks the file policy and the core source hashes. `research_snapshot.py verify` checks the 425 research modules against `tools/reviewed_sources.txt`. The one-line Python command checks the 546 analysis files against `analysis/MANIFEST.json` and should print 0. None of these steps reproduces a clinical result.

The authors keep the analysis and research files as they ran, which match the SHA-256 that each run recorded, in a private archive that they share on request. With that archive fetched into the clone, `python tools/check_as_run.py check` compares the 971 Python and shell files under `analysis/` and `research/` with their as-run versions at the tag `archive/v1.0.5` and should print `971 of 971 files run the same code as archive/v1.0.5`. A public clone does not hold that tag, so this check is a maintainer step.

## Level 2. The paper figures from the aggregate tables

Use a separate environment with the pinned figure packages. The build also needs `rsvg-convert` from librsvg and Arial, or Liberation Sans on Linux. LibreOffice and Poppler are optional and add PDF and PNG previews. The [figure guide](paper/README.md) gives install commands for macOS and Debian.

```sh
python3.12 -m venv .venv-figures
source .venv-figures/bin/activate
python -m pip install -r paper/requirements-figures.txt
bash paper/rebuild_figures.sh
```

The script checks the synced figure files against `paper/SYNC_MANIFEST.json`, checks that the aggregate SHA-256 recorded in each table equals the value that the sync verified in the workspace and runs the privacy scan. It then builds the ten panel figures from `paper/source_data/` and runs the check of each. When all ten checks end with `FAILURES 0`, it runs `paper/compose_final.py`, which composes the five main and four Extended Data figures of the manuscript from the panel builds and asserts that every copied chart and workbook equals its source. A complete run ends with `ALL 10 FIGURES BUILT AND CHECKED, FAILURES 0, FINAL SET COMPOSED`.

The manuscript figures are the nine `.pptx` files in `paper/output/final/`. The ten panel builds in `paper/output/` are intermediate files whose names keep the figure numbers of an earlier draft, and `PROVENANCE.md` maps them to the manuscript figures. To join the nine figures into one editable deck, run `python paper/combine_figures_deck.py --final`.

The manuscript figures use the Font Awesome icons that a public build places, so a public build reproduces them. A user with a BioRender license and the author's BioRender file "Icon Pack - Human Icons" can build variants of Figures 1, 2 and 4 and Extended Data Figure 4 with BioRender artwork by following [the figure guide](paper/README.md#biorender-artwork). The build then uses the artwork automatically.

## Level 3. Steps that need restricted access

These steps cannot run from a public clone.

| Step | Code | What it needs |
| --- | --- | --- |
| Write the figure tables | the 25 extract scripts in `paper/extract/` | The restricted aggregate reports and intermediate files that `PROVENANCE.md` names with their SHA-256 |
| Trace each printed number | `paper/ledger/build_ledger.py` | The manuscript source, the Source Data, the restricted aggregate reports and a clone of this repository at `~/code/BRAN_paper_release` that holds the archived code commit, which the script reads with Git |
| Produce the aggregate reports | `research/` and `analysis/` | Authorized datasets from their providers, the R7 fold checkpoints, fitted transforms, fold assignments, retinal feature caches and the other restricted inputs named in each analysis README. Run `python tools/check_as_run.py materialize OUTDIR` with `BRAN_WORKSPACE` and `BRAN_DATA_HOME` set to write copies with your own folders |
| Train and evaluate R7 | `research/run_bran_robust_clinical_r7.py` and `research/run_bran_robust_clinical_evaluation_r7.py` | The authorized source binding, the archived parent and control checkpoints and the run records described in the [research code guide](docs/research_reproduction.md) |
| Build the BioRender variants of Figures 1, 2 and 4 | `paper/icons/biorender/crop_anatomy.py` and `paper/icons/biorender/crop_people.py` | A BioRender license, exports of the templates "Icon Pack - Anatomy, Physiology and Medicine" and "Icon Pack - Patient", and the author's BioRender file "Icon Pack - Human Icons", because `crop_people.py` reads both of its exports |
| Build the BioRender variant of Extended Data Figure 4 | `paper/icons/biorender/crop_people.py` | A BioRender license, an export of the template "Icon Pack - Patient" and the author's BioRender file "Icon Pack - Human Icons" |
| Refresh `paper/` from the author's workspace | `paper/sync_from_workspace.sh` | The author's figure workspace, named by `BRAN_WORKSPACE` |

`PROVENANCE.md` traces each figure panel and key number through these steps and lists the places where the chain is incomplete. Anyone who reruns an analysis with authorized inputs can compare the aggregate they obtain with the SHA-256 recorded there. Do not disable the source and fold checks of the research runners to make an incompatible workspace run.
