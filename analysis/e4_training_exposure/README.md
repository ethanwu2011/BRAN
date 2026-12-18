# Training exposure per source

This folder holds the code behind the training-source counts of Fig. 1a.

## What it computes

The code reads the run records of the R7 fits and tabulates, per source and fold, a lower bound on the people or photographs that entered the final training stage. It loads no weights and fits nothing.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python build_bran_r7_training_exposure_e4.py --attempt 1
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_R7_TRAINING_EXPOSURE_E4_2026-09-25/aggregate_table.json` sha256 `9514f49d252af523867c001934f7da78f939d49797a66a1d00ef44ded1595da4`

## Restricted inputs

- the private run records of the R7 fits

## Files and identity

This folder holds 1 file. The analysis also imports 227 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 1 file, SHA-256 recorded by the run that produced the result

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
