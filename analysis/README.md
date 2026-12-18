# Analysis code behind the BRAN paper

Each folder holds the code of one analysis behind the manuscript that is not already in `research/`, which holds the R7 training and evaluation code. Files keep their paths relative to the private project root, so imports and file loads resolve as they did when the analyses ran. `PROVENANCE.md` at the repository root maps every figure panel and key number to its source table, aggregate file and code.

No folder holds data, aggregates, weights, predictions, embeddings or caches. The code cannot reproduce a number without the restricted inputs named in each README.

| Folder | Analysis | Files | Paper items |
| --- | --- | --- | --- |
| `e4_training_exposure` | Training exposure per source | 1 | The training-source counts of Fig. 1a |
| `research_run_reports` | Report builders for runners already in `research/` | 11 | Fig. 2b and 2c (A3), Extended Data Fig. 3a, 3c, 3d and 3e (U2), the quantile intervals of the blood count Methods (Q4), Extended Data Fig. 4c and the INSPIRE values in the text (E1), and the direct-use rows of Extended Data Fig. 4d (the H5 and H6 tables, which withhold the admission count, see gap 8 in `PROVENANCE.md`) |
| `age_check` | Retinal score beyond age | 7 | The comparison with age in the Results section on retinal and clinical information (type 2 diabetes, osteoporosis and hearing impairment) and the site check in the Methods |
| `missingness_baselines` | Detection as clinical fields are removed | 11 | Fig. 3a and 3b, the Results section on clinical field removal, and the missing-field rows of Extended Data Fig. 2 |
| `native_vs_fm` | BRAN against single-modality foundation models | 16 | Fig. 3c and 3d, Extended Data Fig. 1, the foundation-model rows of Extended Data Fig. 2, the family means of Fig. 2c and their Holm tests, and the Results section on foundation models |
| `tuned_benchmark` | Tuned benchmark | 8 | The foundation-model comparison, indirectly, because `native_vs_fm` loads its runner and kernels when it starts. The paper reads no number from its own aggregate |
| `eye_blood_completion` | Erased complete blood count | 7 | Fig. 4b to 4d, Extended Data Fig. 3b and 3f, and the Results section on blood count completion |
| `low_hb_clinical_use` | Referral for low hemoglobin | 11 | The referral net-benefit contrast in the development data, reported in the Results section on blood count completion, and Extended Data Fig. 3g |
| `official_test_r7` | Scoring on the official AI-READI test split | 48 | The official test-split results in the Results sections on foundation models and on blood count completion, and in the Discussion and Methods |
| `condition_networks` | Condition networks and paired retinal change | 6 | Fig. 5a and the condition-network paragraph of the Results |
| `obesity_groups` | Glycemic groups among participants with obesity | 113 | Fig. 5b, the obesity paragraph of the Results and the stability results of the obesity groups in the Methods |
| `liver_stiffness` | Liver stiffness profile in NHANES | 47 | Fig. 5c, the liver paragraph of the Results and the reconstruction check of the liver profiles in the Methods |
| `death_replication` | Distance from health and mortality in NHANES 1999 to 2004 | 45 | Fig. 5d and the mortality paragraph of the Results |
| `discovery_expansion` | Mortality discovery cycles | 37 | The 2009 to 2018 discovery comparison in the mortality paragraph of the Results |
| `knhanes_2024_external` | KNHANES 2024 temporal test | 15 | Extended Data Fig. 4b, the KNHANES rows of Extended Data Fig. 2 and the KNHANES paragraph of the Results |
| `hirid_h6` | HiRID local readouts | 2 | The local-fit rows of Extended Data Fig. 4d and the local-fit sentence of the HiRID paragraph |
| `hirid_h7_interval` | HiRID interval coverage | 4 | The coverage of nominal 90% intervals that the Results report for HiRID |
| `matched_screening` | Matched screening of the paired AI-READI cohort | 2 | The count of 1,928 AI-READI development participants in the Abstract, Results, Methods and the legends of Figs. 2 and 3 |
| `nhanes_exploratory_series` | Exploratory survey series | 155 | The Methods paragraph on the exploratory series and Supplementary Tables 4 and 5. With `research/` and the other folders, it holds every runner and module that the protocols of the series record, apart from tests |

## Identity of the copied code

At the tag `archive/v1.0.5`, the authors' archive holds every file as the byte sequence that ran, as far as the run records can show. The authors share that archive on request. `MANIFEST.json` gives one identity per file.

- `recorded` means that the run that produced the result recorded the SHA-256 of the file.
- `mtime` means that the file was last modified before the run record was written.
- `recorded_elsewhere` means that another October 2026 run of the same file recorded its SHA-256.
- `no_output_record` means that no saved output dates the file.

Eleven folders were restored from the October 2026 release branch, whose public copies had replaced the recorded path roots with tokens. Putting the roots back gave the exact bytes that ran, and both recorded hashes matched. The other eight folders were copied from the private project on 13 December 2026.

Release 1.0.6 changes these files in two ways only. Comments and docstrings were rewritten, and folder roots of the author's machine are written as `$BRAN_WORKSPACE`, the project workspace, `$BRAN_DATA_HOME`, the folder that holds the downloaded datasets, and `$BRAN_META_PYTHON`, a separate interpreter that one research script uses to read image metadata. With the archive fetched, `python tools/check_as_run.py check` shows that every Python and shell file here and in `research/` runs the same code as its as-run version. `MANIFEST.json` lists the current SHA-256 of each file and keeps the SHA-256 of the file as it ran.

## Running an analysis

1. Choose a folder to serve as the project root and set `BRAN_WORKSPACE` to it. Set `BRAN_DATA_HOME` to the folder that holds the downloaded datasets.
2. Run `python tools/check_as_run.py materialize OUTDIR` from the repository root. It writes copies of `analysis/` and `research/` whose Python files name your folders.
3. Put the modules of `OUTDIR/research/` and the contents of `OUTDIR/analysis/<folder>/` into the project root, and run the commands of the folder README from there. Shell launchers read the same variables from the environment.

The runners check their restricted inputs and stop when one is missing or differs. Some runners also hash their own code and compare it with the SHA-256 that their run protocol recorded. Those hashes match the as-run files in the authors' archive, which name the folders of the author's machine, so the rewritten or materialized files of this release do not pass such a check. Such a runner needs the as-run files from the archive in the original folder layout. Do not disable the source and hash checks to make an incompatible workspace run.

Several runners require a flag, such as `--run-after-main-review` or `--enable-after-review`, before they do the real run. Without it they stop or only check saved outputs. The commands in the folder READMEs give these flags as the argument parsers define them.
