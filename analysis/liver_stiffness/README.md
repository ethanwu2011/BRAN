# Liver stiffness profile in NHANES

This folder holds the code behind Fig. 5c, the liver paragraph of the Results and the reconstruction check of the liver profiles in the Methods.

## What it computes

D121 downloads the public NHANES elastography and laboratory files and checks the 2017 to 2018 learning cycle and the August 2021 to August 2023 test cycle. It learns a ridge profile from clinical-only fold-4 states after survey-weighted residualization, fixes it, and estimates the percent difference in geometric mean liver stiffness per learning-cycle SD in the test cycle, with a matched raw-measurement profile and an albuminuria outcome in a four-test Holm family. D123, a post hoc analysis, adds platelet count, albumin and bilirubin to the adjustment set. Figure 5c labels this adjustment "Three markers added". The report scripts write the effect tables. `BRAN_LIVER_RECONSTRUCTION_CHECK_2026-12-13/run_reconstruction_check.py` is a later check, run on 13 December 2026 outside the D123 protocol. It imports the D121 and D123 modules unchanged and checks their hashes against both run protocols. It rebuilds the profiles that D123 used, evaluates them with the D121 model in all 4,506 D121 participants and compares the result with the stored D121 aggregate.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python acquire_bran_liver_stiffness_d121.py --acquire-after-main-review
python run_bran_liver_stiffness_source_d121.py --qualify
python run_bran_liver_stiffness_d121.py --run
python run_bran_liver_stiffness_d121.py --audit-saved
python report_bran_liver_stiffness_d121_v3.py
python run_bran_liver_marker_source_d123.py --qualify
python run_bran_liver_marker_d123.py --run
python run_bran_liver_marker_d123.py --audit-saved
python report_bran_liver_marker_d123.py
python BRAN_LIVER_RECONSTRUCTION_CHECK_2026-12-13/run_reconstruction_check.py
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_LIVER_STIFFNESS_D121_ATTEMPT1/aggregate.json` sha256 `261f036f8f714f78e4cc31805b279885eb84c752455f60a4a73c5495d6384ba2`
- `BRAN_LIVER_STIFFNESS_D121_REPORT_V3/effects.tsv` sha256 `f957d434b9461351d3dc9e044ba210ec2c1b471bf88a7b5bac542ada0a1c20e6`
- `BRAN_LIVER_MARKER_D123_ATTEMPT1/aggregate.json` sha256 `9361335f45c0c4f5541e619700353512e29ddb96fa0340ac06b14921a83ce153`
- `BRAN_LIVER_MARKER_D123_REPORT_V1/effects.tsv` sha256 `11c12d78730ff568cb3384f97907705119c7636eee2dbb61edf81f47e2b5ee07`
- `BRAN_LIVER_MARKER_D123_REPORT_V1/base_references.tsv` sha256 `3322c84dc8b2fa22e2604d8ab91b632c1027a0587efc8ce952ac8cd58412899f`
- `BRAN_LIVER_RECONSTRUCTION_CHECK_2026-12-13/RESULT_reconstruction_check.json` sha256 `900c5893790af33f470a852307ef42f023494982b3994201ee6c37b91b15abdc`

## Restricted inputs

- NHANES 2017 to 2018 and August 2021 to August 2023 public-use files (no access restriction)
- the BRAN (R7) fold-4 checkpoint and transform

## Files and identity

This folder holds 47 files. The analysis also imports 231 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 44 files, SHA-256 recorded by the run that produced the result
- 3 files, SHA-256 recorded by another October 2026 run of the same file

Copied from the private project. The reconstruction check wrapper was added on 13 December 2026, and its result records its SHA-256. The file list follows the local imports and the file-path loads of the code.

The run records do not store command lines, so the commands follow the argument parsers. The liver code reuses modules of earlier NHANES studies (cognition, fatigue, grip strength and task balance), which are copied so that every import resolves. Two of them load `d2r_nhanes.py` and `d2r_survey.py` from `BRAN_OVERNIGHT_2026-10-01/discovery_retina_taught_axis` by path, so those files are here too.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
