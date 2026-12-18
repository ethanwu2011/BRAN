# Condition networks and paired retinal change

This folder holds the code behind Fig. 5a and the condition-network paragraph of the Results.

## What it computes

The network runner regresses the centered fold-0 state on all 26 condition indicators with age, age squared, site and observed-field fraction under three input routes, links each condition profile to its three most similar profiles and finds communities by greedy modularity. The paired runner refits the profiles in 1,000 participant resamples, computes the change in cosine similarity from the clinical to the combined route for all 300 evaluable pairs with simultaneous 95% bands, and tests eight pairs chosen after the networks were seen. The report builder writes the paired tables.

## Command

Run the commands from a project root that holds the `research/` modules and the contents of this folder, set up as [Running an analysis](../README.md#running-an-analysis) describes. Each runner checks its restricted inputs and stops when one is missing or differs.

```sh
python BRAN_FIGURE_REVISION_2026-10-21_V2/network/run_bran_figure6_network_attempt4.py --mode qualify --enable-after-review
python BRAN_FIGURE_REVISION_2026-10-21_V2/network/run_bran_figure6_network_attempt4.py --mode run --enable-after-review
python BRAN_FIGURE6_PAIRED_2026-10-24/run_paired_network.py --run-after-main-review
python BRAN_FIGURE6_PAIRED_2026-10-24/run_paired_network.py --audit-saved
python BRAN_FIGURE6_PAIRED_2026-10-24/report_paired_network.py --build-after-audit-review
```

## Outputs used by the paper

These aggregate files stay in the restricted workspace. A holder of the inputs can compare a rerun with the SHA-256 values listed here.

- `BRAN_FIGURE_REVISION_2026-10-21_V2/network/run_attempt4/aggregate.json` sha256 `1a327d135d6b8fb0c02d8f1d7f5110bec2e62d062e9e81b0fed39491264e7ac4`
- `BRAN_FIGURE6_PAIRED_2026-10-24/RUN_ATTEMPT1/aggregate.json` sha256 `8bb48e9b8c18020940d5023a25655748232e6eed4a61d0464a90e46a06c13fe8`

## Restricted inputs

- AI-READI 3.0.0 development participants (clinical tables and retinal photographs or their 384-dimensional retinal features) and the participant fold assignments
- the BRAN (R7) fold-0 checkpoint and transform
- the paired source records and document bindings that the run protocol fixes by hash

## Files and identity

This folder holds 6 files. The analysis also imports 229 modules from `research/`. When the folder was assembled, each of them was byte-identical to the module of the same name in the private project. `analysis/MANIFEST.json` lists every file with its SHA-256 and identity.

- 5 files, SHA-256 recorded by the run that produced the result
- 1 file, last modified before the run record was written

Copied from the private project. The file list follows the local imports and the file-path loads of the code.

The run records do not store command lines, so the commands above follow the argument parsers and the qualify and run acceptance records. The paired runner loads `paired_network_stats.py`, `bran_condition_landscape_v1.py` and the network runner by file path, so both runs share this folder with the project layout kept. The fixed node layout used for drawing comes from figure code outside this folder.

In this release the code names the folder roots of the author's machine with variables such as `$BRAN_WORKSPACE`. [Running an analysis](../README.md#running-an-analysis) explains how to write runnable copies and how the code is checked against the code that ran. Do not disable the source and hash checks to make an incompatible workspace run.
