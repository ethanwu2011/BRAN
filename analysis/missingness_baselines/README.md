# Detection as clinical fields are removed

This folder holds the code behind Fig. 3a and 3b, the Results section on clinical field removal, and the missing-field rows of Extended Data Fig. 2.

## What it computes

The code scores the native condition heads over 26 conditions after removing 25%, 50% or 75% of clinical fields at random, after removing the retina and after removing all clinical measurements, with age retained. Four comparators are fitted on the same outer training folds with the field masks used in BRAN training. They are histogram gradient boosting, logistic regression after median imputation, logistic regression after chained-equation imputation with five imputations, and late fusion of clinical and retinal logistic readouts. Paired bootstrap contrasts are computed within folds on shared participants and masks.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_OVERNIGHT_2026-10-01/missingness_baselines/run.py --execute --attempt 1
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_OVERNIGHT_2026-10-01/missingness_baselines/results/attempt1/aggregate.json` sha256 `4e7a6e6b0d58f32534e46e5edecb3b75df08e2892394956eff01ae8cb349539d`

## Restricted inputs

- AI-READI 3.0.0 development participants (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold checkpoints and fitted fold transforms, which are not released
- the source records that the runner checks before it loads data

## Files and identity

This folder holds 11 files. The analysis also imports 266 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 11 files, SHA-256 recorded by the run that produced the result

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
