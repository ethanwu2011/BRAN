# Referral for low hemoglobin

This folder holds the code behind the referral net-benefit contrast in the development data, reported in the Results section on blood count completion, and Extended Data Fig. 3g.

## What it computes

The code converts estimated hemoglobin into the probability of a measured value below 12 g/dL with logistic and normal-residual risk maps fitted on the other folds. It computes net benefit at thresholds from 0.05 to 0.50 with and without the retina, and the calibration of the risk maps.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_NATMED_PUSH_2026-10-02/fig4_low_hb_clinical_use/run.py --execute --attempt 1
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_NATMED_PUSH_2026-10-02/fig4_low_hb_clinical_use/EXECUTE_ATTEMPT1/aggregate.json` sha256 `aca5112a1aaca04276abfb58baf0c107c810e36bde2cfd3caba4e11d546dcbe4`

## Restricted inputs

- AI-READI 3.0.0 development participants (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold checkpoints and fitted fold transforms, which are not released

## Files and identity

This folder holds 11 files. The analysis also imports 239 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 9 files, SHA-256 recorded by the run that produced the result
- 2 files, last modified before the run record was written

Restored from local commit 2871528 of the October 2026 release branch, whose copies had replaced path roots with tokens. With the recorded roots put back, each file matched both its recorded public and its recorded restored SHA-256.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
