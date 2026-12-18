# KNHANES 2024 temporal test

This folder holds the code behind Extended Data Fig. 4b, the KNHANES rows of Extended Data Fig. 2 and the KNHANES paragraph of the Results.

## What it computes

The code fits logistic, ridge and gradient-boosting readouts on the fixed fold-0 state and on 17 raw inputs with age in KNHANES 2022 and 2023, with random field masks and tuning within primary sampling unit folds. It then tests them once in KNHANES 2024 with survey weights. The primary endpoint is survey-weighted macro AUROC over seven conditions averaged over three removal patterns, with noninferiority against gradient boosting. Key secondary analyses are label efficiency and hemoglobin estimation.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_OVERNIGHT_2026-10-01/knhanes_2024_external/run.py --execute --admission-2024 BRAN_OVERNIGHT_2026-10-01/knhanes_2024_external/admission_2024.json --attempt 2
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_OVERNIGHT_2026-10-01/knhanes_2024_external/execute_attempt2/aggregate.json` sha256 `ed3037a22423b756f5301ea7b5d20e88606ac52b9e1ebd680a7683d5a8284828`

## Restricted inputs

- KNHANES 2022 to 2024 raw files from the Korea Disease Control and Prevention Agency
- the BRAN (R7) fold-0 checkpoint and transform

## Files and identity

This folder holds 15 files. The analysis also imports 375 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 14 files, SHA-256 recorded by the run that produced the result
- 1 file, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
