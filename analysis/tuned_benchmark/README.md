# Tuned benchmark

This folder supports the foundation-model comparison indirectly, because `native_vs_fm` loads its runner and kernels when it starts. The paper reads no number from the aggregate of this folder.

## What it computes

The code fits tuned readouts on raw features and on the frozen BRAN state in the AI-READI development folds. Its kernels and fixtures are shared with the foundation-model comparison.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_OVERNIGHT_2026-10-01/tuned_benchmark/run.py --execute --attempt 1
```

## Outputs

This aggregate stays in the restricted workspace. Its SHA-256 was computed in the workspace on 13 December 2026, because the October 2026 run record left it blank. The paper reads no number from it.

- `BRAN_OVERNIGHT_2026-10-01/tuned_benchmark/runs/execute_attempt1/aggregate.json` sha256 `e67e3a01fdee9cfe00eea6c03c038b97691db5b77e13b8aad5427fde75424a1f`

## Restricted inputs

- AI-READI 3.0.0 development participants (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold checkpoints and fitted fold transforms, which are not released

## Files and identity

This folder holds 8 files. The analysis also imports 332 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 7 files, SHA-256 recorded by the run that produced the result
- 1 file, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
