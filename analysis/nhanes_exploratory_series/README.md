# Exploratory survey series

This folder holds the code of the exploratory series of survey analyses that the Methods describe and that Supplementary Tables 4 and 5 list. The Methods report the counts of the series, and Supplementary Table 4 gives the primary result of every analysis. The liver analysis of the series is in `analysis/liver_stiffness`.

## What it holds

The run protocols of the 30 analyses in `paper/source_data/supp_exploratory_series.csv` record the SHA-256 of every runner, module, test and text contract that each run used. A text contract is the written plan of one analysis, named in the `contract_file` column of that table. This folder holds each recorded runner and module that `research/` and the other `analysis/` folders do not already hold with the same SHA-256. Together with those folders, the release holds every runner and module that the 30 protocols record. The 228 test files and 54 text contracts that the protocols also record are not included.

- 145 runners and modules recorded by the protocols of the series, added on 13 December 2026. `recorded_by` in `analysis/MANIFEST.json` names the protocols that record each one.
- Three modules that the runners import and that the protocols of the D5 run (`bran_community_function_d5.py`) and of the D107 source run (`bran_lower_extremity_semantics_d107.py` and `run_bran_lower_extremity_source_d107.py`) record.
- `bran_window_multiplicity_20261008.py`, which wrote the post hoc Holm correction across 48 estimates in `EIGHT_HOUR_MULTIPLICITY_SENSITIVITY_2026-10-08_V1/table.json`. The manifest of that table records its SHA-256.
- Six files of D81, D87 and D89 added earlier on 13 December 2026.

Files keep their path relative to the private project root. Three of them sit under `BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis`, and 11 are shell launchers.

## Command

Run the commands from a project root that holds `research/` and the contents of the `analysis/` folders, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python run_bran_fatigue_lean_source_d81.py --qualify
python run_bran_grip_lean_joint_source_d87.py --run-after-main-review
python run_bran_grip_lean_joint_d87.py --run-after-main-review
python run_bran_cognitive_d89.py --run-after-main-review
python bran_window_multiplicity_20261008.py --after-main-acceptance
```

The run records do not store command lines, so these commands follow the argument parsers. For the other runners, the argument parser of each runner shows its options, and the shell launchers record the commands they ran.

## Outputs

These files stay in the restricted workspace. `analysis/MANIFEST.json` lists 60 of them with their SHA-256. They are the run aggregate and protocol of each of the 28 analyses outside `analysis/liver_stiffness`, the source qualification aggregates of D81 and D87, and the table and manifest of the post hoc Holm correction. `supp_exploratory_series.csv` gives the same aggregate and protocol hashes beside the result of each analysis.

## Restricted inputs

- NHANES public-use files (no access restriction)
- KNHANES raw files from the Korea Disease Control and Prevention Agency, for D85, and AI-READI files, for D117
- the BRAN (R7) fold-0 and fold-4 checkpoints and transforms
- the private feature caches and source records that each runner checks

## Files and identity

This folder holds 155 files, 144 Python files and 11 shell launchers. Each has the SHA-256 that a run protocol recorded, or for the Holm writer the SHA-256 that the manifest of its table recorded. The runners also import 377 modules from `research/` and 39 modules from `analysis/liver_stiffness`, `analysis/death_replication` and `analysis/obesity_groups`, and when the folder was assembled each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

Copied from the private project on 13 December 2026. The file list follows the local imports of the code.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
