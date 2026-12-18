# Scoring on the official AI-READI test split

This folder holds the code behind the official test-split results in the Results sections on foundation models and on blood count completion, and in the Discussion and Methods.

## What it computes

The verify step checks that the official test split was kept out of model development. The score step then scores the five-fold ensemble and the fold-0 deployed model on the official AI-READI test split, with and without the retina, for hemoglobin error and referral net benefit.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_NATMED_PHASE2_2026-10-05/official_test_r7/verify/run_verify.py --execute --attempt 2
python BRAN_NATMED_PHASE2_2026-10-05/official_test_r7/score/run_score.py --rehearse --attempt 4
python BRAN_NATMED_PHASE2_2026-10-05/official_test_r7/score/run_score.py --execute --attempt 1
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_NATMED_PHASE2_2026-10-05/official_test_r7/score/runs/execute_attempt1/aggregate.json` sha256 `0b0805e7668d757c0f82ce8a87e86f05a45a387dca755bd5e7b12672e9ea3846`

## Restricted inputs

- AI-READI 3.0.0 official test split
- the BRAN (R7) fold checkpoints and fitted fold transforms, which are not released

## Files and identity

This folder holds 48 files. The analysis also imports 388 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 44 files, SHA-256 recorded by the run that produced the result
- 4 files, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
