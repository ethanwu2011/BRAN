# Report builders for runners already in research/

This folder holds the code behind Fig. 2b and 2c (A3), Extended Data Fig. 3a, 3c, 3d and 3e (U2), the quantile intervals of the blood count Methods (Q4), Extended Data Fig. 4c and the INSPIRE values in the text (E1), and the direct-use rows of Extended Data Fig. 4d (the H5 and H6 tables, which withhold the admission count, see gap 8 in `PROVENANCE.md`).

## What it computes

These scripts read saved run aggregates and write the report tables that the figures read. The runners themselves are in `research/` (`run_bran_r7_modality_atlas_a3.py`, `run_bran_r7_completion_utility_u2.py`, `run_bran_r7_quantile_q4.py`, `run_bran_r7_inspire_e1.py` and `run_bran_hirid_r7_h5.py`), and the SHA-256 values that their run protocols record for modules in `research/` all match.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python research/run_bran_r7_modality_atlas_a3.py --attempt 1
python build_bran_r7_modality_atlas_a3_report.py --protocol-sha256 <recorded> --aggregate-sha256 <recorded>
python research/run_bran_r7_completion_utility_u2.py
python report_bran_r7_completion_utility_u2.py
python research/run_bran_r7_quantile_q4.py evaluate
python report_bran_r7_quantile_q4.py
python research/run_bran_r7_inspire_e1.py
python report_bran_r7_inspire_e1.py
python research/run_bran_hirid_r7_h5.py --attempt 1
python build_bran_hirid_r7_h5_report_v2.py
python build_bran_hirid_r7_h6_report.py --protocol-sha256 <recorded> --aggregate-sha256 <recorded>
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_R7_MODALITY_ATLAS_A3_REPORT_2026-09-25/aggregate_table.json` sha256 `b8b332d9b5659049dfdd8ce9dd5d33cf260334a03a263f7de5665ecc3e8bc783`
- `BRAN_R7_COMPLETION_UTILITY_U2_REPORT_2026-09-28/aggregate.json` sha256 `3e4202ffaceb030a3974ec94701d71a5a8658d49247047f97d5606eeaa6329e9`
- `BRAN_R7_QUANTILE_Q4_REPORT_2026-09-28/aggregate.json` sha256 `efd595686a923544f6a820135deb0fa4d21cfccac5575815d794a4e8fd2b295e`
- `BRAN_R7_INSPIRE_E1_REPORT_2026-09-23/figure_data.json` sha256 `aed18e88a83d9257baf4335c9075dcb5ec373e3d9e956e3a203cc325ec9ec1b8`
- `BRAN_HIRID_R7_H5_REPORT_V2_2026-09-25/aggregate_table.json` sha256 `2fa6ea507a8c40992c6ba524f35edc76154bc545908a3d1bfe31eccb56cd2407`
- `BRAN_HIRID_R7_H6_REPORT_2026-09-25/aggregate_table.json` sha256 `65747fa97710d8169c5983f83a130de61bd23991ae39ef0f9fcf1ca6098f90eb`

## Restricted inputs

- the saved run aggregates, protocols and audit records, which hold no participant rows but are kept in the restricted workspace
- for a rerun of the runners, the restricted inputs listed in `docs/research_reproduction.md`

## Files and identity

This folder holds 11 files. The analysis also imports 358 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 7 files, SHA-256 recorded by the run that produced the result
- 4 files, last modified before the run record was written

Copied from the private project. The file list follows the local imports and the file-path loads of the code.

The U2 and Q4 renderers import V5 report modules (`report_bran_v5_completion_utility_u1.py`, `report_bran_v5_quantile.py` and two helpers), which the run records do not hash. They are dated by modification time. The `<recorded>` placeholders stand for the hashes that the report manifests store.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
