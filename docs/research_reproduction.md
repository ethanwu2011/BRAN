# BRAN research code

`research/` holds the original Python source of the R7 training and evaluation and of the research analyses that the paper draws on. It is not a runnable public dataset or a fitted model, and it holds no patient data, source tables, images, weights, fold transforms, private caches, run records or result aggregates.

Two other folders complete the record of the paper. `analysis/` holds, in 19 folders, the code of the further analyses whose results appear in the paper and of the exploratory survey series described in its Methods, with `analysis/MANIFEST.json` and a README per folder. `paper/` holds the figure code, the 49 aggregate Source Data tables of the figures and of Supplementary Tables 4 and 5, and the number ledger of the manuscript. These are the only result tables in the repository. `PROVENANCE.md` maps each figure panel to its table, the restricted aggregate behind it and the code in `research/` or `analysis/` that produced that aggregate, and the ledger traces each printed number. `REPRODUCE.md` lists the commands for each level of reproduction.

## Identity of the code

`research/` holds 425 Python modules. `research/snapshot_manifest.json` records the SHA-256, size, local imports and entry-point dependencies of each module, and `tools/reviewed_sources.txt` lists the SHA-256 of each file. `tools/research_snapshot.py` builds the import graph by parsing the source with Python's `ast` module and never imports a research runner.

The authors keep these modules byte for byte as they ran at the tag `archive/v1.0.5` of a private archive, which they share on request. Release 1.0.6 changes them in two ways only. Comments and docstrings were rewritten, and folder roots of the author's machine are written as `$BRAN_WORKSPACE`, the project workspace, `$BRAN_DATA_HOME`, the folder that holds the downloaded datasets, and `$BRAN_META_PYTHON`, a separate Python interpreter that one research script uses to read image metadata. With the archive fetched, `python tools/check_as_run.py check` compares each file with its as-run version after putting the same placeholders into the old file. Python files must have the same syntax tree once docstrings are removed, and shell files the same lines once comments and blank lines are removed. `python tools/check_as_run.py materialize OUTDIR` works from a public clone and writes copies of `analysis/` and `research/` whose Python files name your own folders, and shell scripts read the same names from the environment. The hash records list the current files, and `analysis/MANIFEST.json` also keeps the hash of each analysis file as it ran.

The runners keep their original input and hash checks. Runners that hash their own code compare it with the SHA-256 that their protocol recorded. The as-run files in the archive match those hashes and the current files do not, as [Running an analysis](../analysis/README.md#running-an-analysis) explains.

## Verify the code

Run these commands from the repository root. They read code only.

```sh
python tools/research_snapshot.py verify
python -m unittest discover -s tests -v
```

`research_snapshot.py verify` checks each module against `tools/reviewed_sources.txt` and checks that the manifest equals the import graph rebuilt from the source. `python tools/check_as_run.py check` also reads code only, but it needs the authors' archive, because it reads the as-run files at `archive/v1.0.5` with Git. These commands do not check the restricted data or the run records of the study, so a public clone cannot reproduce a number without those inputs.

## Entry points and dependencies

The manifest gives every import edge. Each count below covers the entry point and all the local Python modules that it imports directly or indirectly. Shared modules appear in more than one count.

| Analysis | Entry point | Local modules |
| --- | --- | --- |
| R7 training | `run_bran_robust_clinical_r7.py` | 226 |
| R7 native and historical evaluation | `run_bran_robust_clinical_evaluation_r7.py` | 227 |
| A3 modality atlas | `run_bran_r7_modality_atlas_a3.py` | 233 |
| F1 information-matched comparison | `run_bran_r7_information_matched_f1.py` | 262 |
| M2 MIMIC state | `run_bran_mimic_broad_state_m2.py` | 359 |
| M2 missingness figure renderer | `bran_r7_missingness_figure_m2.py` | 1 |
| U2 completion utility | `run_bran_r7_completion_utility_u2.py` | 236 |
| Q4 quantile analysis | `run_bran_r7_quantile_q4.py` | 245 |
| S4 clinical panel | `run_bran_r7_clinical_s4.py` | 375 |
| S7 expanded clinical panel | `run_bran_expanded_clinical_s7.py` | 378 |
| INSPIRE E1 | `run_bran_r7_inspire_e1.py` | 239 |
| HiRID H6 | `run_bran_hirid_r7_h6.py` | 245 |

The M2 MIMIC state runner prepares a state bridge for one source. It does not evaluate missing data. The missing-data measurements of R7 come from `run_bran_robust_clinical_evaluation_r7.py`, and `bran_r7_missingness_figure_m2.py` only draws an approved aggregate.

The R7 code sets the bridge screening and CBC coefficients to zero, applies `3 * asinh(z / 3)` only at the encoder input and keeps the teacher and state preservation terms of its parent. Each fold is fitted with 3,000 updates, learning rate `5e-5`, paired batch size 96 and source batch size 128. Before fitting, the runner checks the archived matched V6 control checkpoints and the V5 warm-start checkpoints. This is the recipe that was run.

## Command lines

These commands show the interfaces of the original runners. They need the private source layout, the outputs of earlier steps, the restricted weights and the exact hashes, so they do not run on public or synthetic data. A runner also refuses to write over the output folder of an earlier attempt.

```sh
python research/run_bran_robust_clinical_r7.py --stage pilot --attempt 1
python research/run_bran_robust_clinical_r7.py --stage fit --attempt 1
python research/run_bran_robust_clinical_evaluation_r7.py --stage native --attempt 1 --fit-attempt 1
python research/run_bran_robust_clinical_evaluation_r7.py --stage historical --attempt 1 --fit-attempt 1

python research/run_bran_r7_modality_atlas_a3.py --attempt 1
python research/run_bran_r7_modality_atlas_a3.py --attempt 1 --audit
python research/run_bran_r7_information_matched_f1.py --attempt 1 --run
python research/run_bran_r7_information_matched_f1.py --attempt 1 --audit
python research/run_bran_r7_information_matched_f1.py --attempt 1 --replay
python research/run_bran_mimic_broad_state_m2.py
python research/run_bran_r7_completion_utility_u2.py
python research/run_bran_r7_completion_utility_u2.py --replay
python research/run_bran_r7_quantile_q4.py pilot
python research/run_bran_r7_quantile_q4.py fit
python research/run_bran_r7_quantile_q4.py evaluate
python research/run_bran_r7_clinical_s4.py
python research/run_bran_r7_clinical_s4.py --audit-only
python research/run_bran_expanded_clinical_s7.py
python research/run_bran_expanded_clinical_s7.py --audit-only
python research/run_bran_r7_inspire_e1.py
python research/run_bran_r7_inspire_e1.py --audit-only
python research/run_bran_hirid_r7_h6.py --attempt 1
python research/run_bran_hirid_r7_h6.py --attempt 1 --audit
```

The M2 missingness file is a renderer, not a command-line runner. Its `render(data, outputdir)` function takes an approved aggregate and writes editable SVG, PNG and PDF files. The release includes no such aggregate and no rendered figure from patient data.

## Restricted inputs and unresolved imports

The training and evaluation runners need the original authorized source binding, the fold assignments, the normalized native transforms, the V5 parent checkpoints, the archived matched V6 control checkpoints and the run records of the pilot and fit stages. The modules `bran_multisource_data_v2.py` and `bran_multisource_native_transform_v3.py` are included, but the fitted data and transforms are not. The clinical and external analyses need their own source tables, mappings, permissions, run records of earlier steps, the fitted R7 checkpoints and source-specific adapters. INSPIRE and HiRID each need their own restricted access. No evaluation result can be derived from this code alone.

The static imports of the 425 modules name the third-party packages `PIL`, `joblib`, `matplotlib`, `numpy`, `pandas`, `plotly`, `pyarrow`, `pydicom`, `safetensors`, `scipy`, `sklearn`, `threadpoolctl`, `timm`, `torch` and `torchvision`. This is a list of imports, not a pinned environment. `requirements-research.txt` lists the versions of the local research environment. The installable package in `src/` needs only PyTorch.

The import graph leaves six import sites unresolved in four modules, `audit_bran_september_push_v1.py`, `bran_agefree_unified_source_v1.py`, `run_bran_joint_lab_comparison_v1.py` (two sites) and `run_bran_native_source_qualification_v1.py` (two sites). At these sites the module name comes from a runtime argument or a source specification. The manifest records the line of each site. For these branches the graph is not a complete list of the code that runs.

A scan of the code found no credential literal, no comparison against a hard-coded patient key and no long sequence of numeric literals under its AST checks. The scan does not certify privacy. The owner approved the MIT license for the code. Trained weights are not part of this release.
