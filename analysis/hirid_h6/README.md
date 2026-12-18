# HiRID local readouts

This folder holds the code behind the local-fit rows of Extended Data Fig. 4d and the local-fit sentence of the HiRID paragraph.

## What it computes

The code keeps the encoder fixed and fits ridge readouts on the BRAN state and on raw measurements in a HiRID admission cohort split 60%, 20% and 20%, with split-conformal intervals. The wrapper runs `research/run_bran_hirid_r7_h6.py` with the source-selection step that attempt 1 lacked.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python run_bran_hirid_r7_h6_v2.py --attempt 2
python run_bran_hirid_r7_h6_v2.py --attempt 2 --audit
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_HIRID_R7_H6_ATTEMPT2/aggregate.json` sha256 `161232ee687a32d3bc80fb22e47dbc3efc52b5a291f44421fe4f754bdf0cd2a6`
- `BRAN_HIRID_R7_H6_REPORT_2026-09-25/aggregate_table.json` sha256 `65747fa97710d8169c5983f83a130de61bd23991ae39ef0f9fcf1ca6098f90eb`

## Restricted inputs

- HiRID 1.1.1 raw files from PhysioNet
- the BRAN (R7) fold-0 checkpoint and transform
- the HiRID H5 outputs that the run checks by hash

## Files and identity

This folder holds 2 files. The analysis also imports 245 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 2 files, SHA-256 recorded by the run that produced the result

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

The report table is built by `analysis/research_run_reports/build_bran_hirid_r7_h6_report.py`.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
