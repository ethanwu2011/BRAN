# HiRID interval coverage

This folder holds the code behind the coverage of nominal 90% intervals that the Results report for HiRID.

## What it computes

The code applies nominal 90% hemoglobin intervals calibrated in AI-READI to the HiRID direct-use admissions of H5, with no local calibration, and reports their coverage with a bootstrap interval.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
sh run_bran_hirid_interval_h7_attempt1.sh
python run_bran_hirid_interval_h7.py --replay
python report_bran_hirid_interval_h7.py
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_HIRID_R7_Q4_H7_ATTEMPT1/aggregate.json` sha256 `5c9e6bceedba0cb117cae4105c6847a76d9e9186cfa25cd94aa5eb66688dc823`
- `BRAN_HIRID_R7_Q4_H7_REPORT_2026-09-28/aggregate.json` sha256 `5c9e6bceedba0cb117cae4105c6847a76d9e9186cfa25cd94aa5eb66688dc823`

## Restricted inputs

- HiRID 1.1.1 raw files
- the H5 aggregate and protocol, and the Q4 fold-0 quantile fit that the protocol names by hash
- the BRAN (R7) fold-0 checkpoint and transform

## Files and identity

This folder holds 4 files. The analysis also imports 261 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 4 files, SHA-256 recorded by the run that produced the result

Copied from the private project. The file list follows the local imports and the file-path loads of the code.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
