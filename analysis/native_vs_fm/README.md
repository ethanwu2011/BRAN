# BRAN against single-modality foundation models

This folder holds the code behind Fig. 3c and 3d, Extended Data Fig. 1, the foundation-model rows of Extended Data Fig. 2, the family means of Fig. 2c and their Holm tests, and the Results section on foundation models.

## What it computes

The code fits L2-penalized logistic readouts with age, tuned by inner five-fold cross-validation, on the frozen BRAN state and on features from RETFound-Green, DINOv3, VisionFM and Labrador, with the same participant folds and condition definitions. It also scores the native heads, raw clinical values with age, combined models that add the other modality, the same combined models reduced to 64 principal components, perceptron readouts and the condition-family summaries of amendment 1.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_OVERNIGHT_2026-10-01/native_vs_fm/run_native_vs_fm.py --execute --attempt 3
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_OVERNIGHT_2026-10-01/native_vs_fm/runs/execute_attempt3/aggregate.json` sha256 `84b4a0b40228d2aa794c33af695ffa8a8b469e8d305b0b9e59a8e816c5a0f12f`

## Restricted inputs

- AI-READI 3.0.0 development participants (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold checkpoints and fitted fold transforms, which are not released
- foundation-model weights obtained from their providers (RETFound-Green v0.1, DINOv3 ViT-S/16 LVD-1689M, VisionFM fundus and Labrador) and the private feature caches built from them

## Files and identity

This folder holds 16 files. The analysis also imports 336 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 15 files, SHA-256 recorded by the run that produced the result
- 1 file, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

The runner loads `BRAN_OVERNIGHT_2026-10-01/tuned_benchmark/run.py` by file path when it is imported. That file and its helpers are in `analysis/tuned_benchmark`.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
