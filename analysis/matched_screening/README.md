# Matched screening of the paired AI-READI cohort

This folder holds the code that wrote the aggregate from which the paper reads the size of the AI-READI development cohort.

## What it computes

The code first writes a protocol and fixes it by hash. It then fits logistic, neural network and tree readouts on raw inputs and on an earlier frozen representation for 26 recorded conditions with five outer folds, and writes an aggregate with no participant rows. The paper reads only `paired_people` from that aggregate, the count of 1,928 participants printed in the Abstract, Results, Methods and the legends of Figs. 2 and 3. None of its AUROC values appear in the paper.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python run_bran_matched_screening_v1.py --prepare
zsh run_bran_matched_screening_v1.sh
```

The first command writes the protocol. The launcher runs `run_bran_matched_screening_v1.py --run` with the SHA-256 of that protocol, and the runner stops unless the protocol has that hash and the code hashes it records still equal the files.

## Outputs used by the paper

These files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_MATCHED_SCREENING_PROTOCOL_V1.json` sha256 `2b37788135cc2b9fbd351430b031285bfa0ee130bb1557839147f21574da44d7`
- `BRAN_MATCHED_SCREENING_V1/aggregate.json` sha256 `dee3e35af3c91fbf370c0ff7b29134fca25673ca1005859fa2d549649821092a`
- `BRAN_MATCHED_SCREENING_V1/manifest.json` sha256 `dfcd76dd48563f6881a88ec9e95ef6135ff35d690ad557c83418ae839520dce1`

## Restricted inputs

- the AI-READI development data with its outer and inner fold assignments
- the five fold checkpoints of the earlier representation and the comparison records that the protocol fixes by hash

## Files and identity

This folder holds 2 files. The analysis also imports 86 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 1 file, SHA-256 recorded by the run that produced the result. The protocol records the SHA-256 of the runner, and the run manifest records the SHA-256 of the protocol and of the aggregate.
- 1 file, last modified before the run record was written. This is the shell launcher, which names the protocol SHA-256 in its command.

Copied from the private project on 13 December 2026. The file list follows the local imports of the code.

The runner writes the count as a literal. It reaches that line only after `context` in `research/run_bran_external_cbc_comparison_v1.py` has required 1,928 outer fold assignments and `_actual_arrays` in `research/run_bran_anchor_ablation_v2.py` has required 1,928 participants, so a cohort of any other size stops the run.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
