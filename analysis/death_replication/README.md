# Distance from health and mortality in NHANES 1999 to 2004

This folder holds the code behind Fig. 5d and the mortality paragraph of the Results.

## What it computes

The code computes the log Mahalanobis distance from a healthy KNHANES 2022 reference in the clinical-only fold-0 state, fixed in advance, for NHANES 1999 to 2004 participants aged 40 to 79 with mortality follow-up to 31 December 2019. It fits survey-weighted Cox models with the base adjustment, with 19 laboratory values added, with raw laboratory distance and with both distances. Injury mortality is a negative-control outcome.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/run_dr99.py --execute --attempt 1 --parts R,H --confirm-knhanes-source-scope
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_NATMED_PHASE2_2026-10-05/death_replication_9904/EXECUTE_ATTEMPT1/aggregate.json` sha256 `38b98230529ed0094edd6fbdfb51f2a691c9ff56febc82288ce140f0eaf7660b`

## Restricted inputs

- NHANES 1999 to 2004 public-use files and the NCHS 2019 public-use linked mortality files
- KNHANES 2022 raw files for the healthy reference
- the BRAN (R7) fold-0 checkpoint and transform

## Files and identity

This folder holds 45 files. The analysis also imports 377 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 43 files, SHA-256 recorded by the run that produced the result
- 2 files, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
