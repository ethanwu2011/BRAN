# Mortality discovery cycles

This folder holds the code behind the 2009 to 2018 discovery comparison in the mortality paragraph of the Results.

## What it computes

The code runs the discovery analyses in NHANES 2009 to 2018 with linked mortality. Distance from health is the secondary exposure of a two-member Holm family, and raw laboratory distance is the comparator.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/run_f6x.py --execute --attempt 1 --parts B,C
python BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/run_f6x.py --execute --attempt 2 --parts A,D --confirm-knhanes-source-scope
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_NATMED_PUSH_2026-10-02/fig6_discovery_expansion/EXECUTE_ATTEMPT2/aggregate.json` sha256 `9ec254055d7b0bcd68a4a0bc1437f30f195d117fbdfffdf7a4f2e31c98b72898`

## Restricted inputs

- NHANES 2009 to 2018 public-use files and linked mortality files
- KNHANES raw files
- the BRAN (R7) fold-0 checkpoint and transform

## Files and identity

This folder holds 37 files. The analysis also imports 377 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 35 files, SHA-256 recorded by the run that produced the result
- 2 files, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
