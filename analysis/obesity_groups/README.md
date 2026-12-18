# Glycemic groups among participants with obesity

This folder holds the code behind Fig. 5b, the obesity paragraph of the Results and the stability results of the obesity groups in the Methods.

## What it computes

Among AI-READI participants with recorded obesity, the code builds fold-4 states from 33 blood measurements, the retina and age, defines three groups by UMAP and K-means in folds 0 to 2, characterizes them in fold 3 and evaluates them in fold 4 (modality run, attempt 4). The recovery run holds the labels fixed and fits logistic readouts from raw clinical values, glycemic context, or a clinical-only state with glycemic context, each with and without a retinal-only state, and reports log loss in bits. The diagnostic run refits the pipeline on resamples for the adjusted Rand index and summarizes uncertainty. Three report scripts write the saved tables.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python run_bran_r7_obesity_modality_v1_attempt4.py --run-after-main-review
python report_bran_r7_obesity_modality_v2.py --write
python run_bran_r7_obesity_recovery_v2.py --run-after-main-review
python report_bran_r7_obesity_recovery_v3.py
python run_bran_r7_obesity_diagnostic_v1.py --run-after-main-review
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_R7_OBESITY_MODALITY_V1_ATTEMPT4/aggregate.json` sha256 `9ef991ed6420026f35198887e5242f474b6655d740fd2d875604216e4878cd78`
- `BRAN_R7_OBESITY_MODALITY_REPORT_V2_2026-10-22/group_means.tsv` sha256 `b81e07f93c16b77276c7cd5bf102a785d11ec1db8a9e33f4d2f9468e64f19f89`
- `BRAN_R7_OBESITY_RECOVERY_V2_ATTEMPT1/aggregate.json` sha256 `baa2987e750e660789d82bbeb1c214385b01ebe602e8d5d62c226166f198495b`
- `BRAN_R7_OBESITY_RECOVERY_REPORT_V3_2026-10-22/arm_metrics.tsv` sha256 `428cd2be826cc519076dea2c8c9a8ddcc3eeae3605cc809e098a157ff59fb0f7`
- `BRAN_R7_OBESITY_RECOVERY_REPORT_V3_2026-10-22/eye_increments.tsv` sha256 `d362bd8e8700703de31d98f724d834f9856e9fdb0f786ae135be4796803f6024`
- `BRAN_R7_OBESITY_DIAGNOSTIC_V1_ATTEMPT1/aggregate.json` sha256 `85bbf09fe7db57988d2e782d39c120c5b8bf77d1bfa9ef4367de89d4b5e43a13`
- `BRAN_R7_OBESITY_DIAGNOSTIC_REPORT_V1_2026-10-22/stability.tsv` sha256 `a7a9223e1e9afbe792cc5e3e6ac4b66788fe2974769821602aad0b68b8f16238`

## Restricted inputs

- AI-READI 3.0.0 development participants with recorded obesity, including their continuous glucose monitoring records (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold-4 checkpoint and transform

## Files and identity

This folder holds 113 files. The analysis also imports 379 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 58 files, SHA-256 recorded by the run that produced the result
- 4 files, SHA-256 recorded by another October 2026 run of the same file
- 51 files, last modified before the run record was written

Copied from the private project. The file list follows the local imports and the file-path loads of the code.

The run records do not store command lines, so the commands follow the argument parsers. The modality wrapper passes its arguments to `run_bran_r7_obesity_modality_v1.py`. The diagnostic report was written by calling `build_report` in `report_bran_r7_obesity_diagnostic_v1.py`, which has no command-line entry. Many modules here (cardiovascular, mental health, renal, scar and trajectory studies) are imported by recorded modules such as `run_bran_source_format_d34_d35.py` and are copied so that every import resolves. Their bytes were not hashed by the obesity runs and are dated by modification time.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
