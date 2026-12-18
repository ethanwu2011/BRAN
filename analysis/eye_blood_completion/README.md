# Erased complete blood count

This folder holds the code behind Fig. 4b to 4d, Extended Data Fig. 3b and 3f, and the Results section on blood count completion.

## What it computes

The code erases all nine blood count values and their observation flags before encoding and estimates them with the native completion head in three settings, with the retina, without the retina, and with the retina and age only. It scores ridge comparators with and without 64 retinal principal components, an age-only model and training-median imputation, and reports mean absolute error, signed bias, Pearson r, hemoglobin calibration by band of the measured value, low-hemoglobin AUROC and paired retinal increments from 1,000 participant bootstrap draws within folds.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_OVERNIGHT_2026-10-01/eye_blood_completion/run.py --execute --attempt 1
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_OVERNIGHT_2026-10-01/eye_blood_completion/EXECUTE_ATTEMPT1/aggregate.json` sha256 `6bc95598f52d7832d9b48bc006d973ab1f22b3266da055b4e86613ec37f85c8a`

## Restricted inputs

- AI-READI 3.0.0 development participants with all nine blood count values observed (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold checkpoints and fitted fold transforms, which are not released

## Files and identity

This folder holds 7 files. The analysis also imports 239 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 6 files, SHA-256 recorded by the run that produced the result
- 1 file, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
