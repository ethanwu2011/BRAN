# Retinal score beyond age

This folder holds the code behind the comparison with age in the Results section on retinal and clinical information (type 2 diabetes, osteoporosis and hearing impairment) and the site check in the Methods.

## What it computes

For each of the three conditions detected from the retina alone, the code fits an out-of-fold logistic readout on age and age squared and a second readout that adds the logit of BRAN's held-out retinal-only probability. It reports the pooled AUROC and the paired difference from 1,000 participant bootstrap draws within folds. `run_check_site.py` adds clinical-site indicators. `run_check_sex.py` was prespecified but stopped with no eligible rows because the AI-READI release leaves sex blank for every participant. The three `diag_sex` scripts are the one-off diagnostics behind that finding and print only floored counts.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
cd BRAN_HEARING_AGE_CHECK_2026-11-06
python run_check.py
python run_check_endpoint.py mhoccur_oa
python run_check_endpoint.py mhterm_dm2
python run_check_site.py
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT.json` sha256 `5ce965b26541b1e4b86bb58b57ecae448fd923902d443eb3a4febf4df6d7d4e7`
- `BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT_mhoccur_oa.json` sha256 `981a9153b132d98baa8d6fe16b2f5b599a61c06ed2aeea1ed0cc79c9d2c56cf0`
- `BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT_mhterm_dm2.json` sha256 `ae4c3d5a3e3d5211192207dd66aa82b39b5ff3383636f76648d576c5093d7eb6`
- `BRAN_HEARING_AGE_CHECK_2026-11-06/RESULT_SITE.json` sha256 `5b1ccd5b7bf7568ffd071cb064e331e428c211b0c8172f38d5a7188ef1753a90`

## Restricted inputs

- AI-READI 3.0.0 development participants (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold checkpoints and fitted fold transforms, which are not released

## Files and identity

This folder holds 7 files. The analysis also imports 233 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 3 files, last modified before the run record was written
- 4 files, no saved output dates this file

Copied from the private project. The file list follows the local imports and the file-path loads of the code.

The run wrote no code hashes. Each runner was last modified before its result file was written, and that is the only evidence of its identity. `run_check_endpoint.py` takes the endpoint from its first argument. The written protocols are in the private folder and are not copied here.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
