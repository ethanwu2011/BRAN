# BRAN release notes

## Release 1.0.6, 18 December 2026

This release documents the submitted manuscript, internal version V3.33 of 18 December 2026. The public history of the repository starts at this release, a single commit tagged `v1.0.6`, which the manuscript cites. The tag first named a commit that matched manuscript V3.30. On the same day, before the preprint was posted, it was moved through three intermediate commits, for versions V3.31 and V3.32 that were not posted, to this commit for V3.33. `bash paper/rebuild_figures.sh` builds the ten panel figures, all ten checks end with `FAILURES 0`, and the script composes the nine submitted figures, five main and four Extended Data, in `paper/output/final/`.

### Changed

- The manuscript figures use Font Awesome icons. In V3.33, Figures 1, 2 and 4 and Extended Data Figure 4 carry the icons of the default build instead of BioRender artwork, so a public build reproduces all nine figures. Users with their own BioRender license can still build the BioRender variants. The key of Figure 2c moved from the Eye row, where it sat on the glaucoma point, to the empty area right of the cardiometabolic and other rows.
- Seven module docstrings in `research/`, and the three copies of those modules in `src/`, no longer call the modules synthetic. The word meant that a module reads no data files. The docstring of `_fit_predictions` in `research/bran_hirid_adaptation_h4.py` now says that the study run calls it. `research/bran_patient_state_prototype_v1.py` and its copy in `src/` no longer call the module a small research scaffold, and the comments of the figure build scripts describe BioRender artwork as an optional variant. `python tools/check_as_run.py check` confirms that the code is unchanged.
- `paper/ledger/build_ledger.py` has rule group 7p for the sentence that defines the disclosure rule, and `paper/ledger/sentence_aliases.json` maps the reworded sentences of V3.31 to V3.33 to their earlier wording.
- The figure code matches the submitted figures. Minus signs print as hyphens in Figures 2 and 5 and Extended Data Figures 1 to 4. Figure 5c names its second adjustment "Three markers added" instead of "Liver tests added". The adjustment adds platelet count, albumin and bilirubin, and `fig5c_liver.csv` keeps the earlier name. Figure 4a, built by `paper/fig5`, marks retinal photographs with the Font Awesome image icon, or with the BioRender eye when licensed cut-outs are present. `paper/sync_patch.py` routes that eye through `paper/config.py` like the other BioRender pictures.
- The ledger code covers the final text. `paper/ledger/build_ledger.py` has the rule groups 7l to 7o for sentences added or reworded in V3.22 to V3.26, and `paper/ledger/sentence_aliases.json` has 78 new entries for those versions. The earlier ledgers in `paper/ledger/` still rebuild byte for byte. A rebuild needs the restricted workspace and the authors' archive, because the script reads the analysis code at an archived commit.
- The legend working notes `paper/*/legend_changes.md` are removed, together with the checks in `paper/fig1/check_fig1.py` and `paper/ed4/check_ed4.py` that read them and the step of `paper/sync_patch.py` that added a note to each. The printed legends are in the manuscript.
- Folder roots of the author's machine in `analysis/` and `research/` are replaced by `$BRAN_WORKSPACE`, the project workspace, `$BRAN_DATA_HOME`, the folder that holds the downloaded datasets, and `$BRAN_META_PYTHON`, a separate interpreter that one research script uses to read image metadata. Shell scripts read them as environment variables. The authors' archive keeps the files as they ran, which match the SHA-256 that each run recorded. With that archive fetched, `python tools/check_as_run.py check` shows that every Python and shell file under `analysis/` and `research/` runs the same code as its as-run version at `archive/v1.0.5`. `python tools/check_as_run.py materialize OUTDIR` works from a public clone and writes runnable copies with your own folders. Read `tools/check_as_run.py` for the exact rules.
- Comments, docstrings and documentation were rewritten in plain language. The folder READMEs of `analysis/` name the panels by their numbers in the manuscript.
- `paper/sync_from_workspace.sh` now requires `BRAN_WORKSPACE` and no longer assumes a default workspace folder.
- The hash records `analysis/MANIFEST.json`, `tools/reviewed_sources.txt`, `research/snapshot_manifest.json`, `SOURCE_MANIFEST.json` and `paper/SYNC_MANIFEST.json` list the current file hashes. For each analysis file that changed, `analysis/MANIFEST.json` also keeps the hash of the file as it ran.
- `PROVENANCE.md` describes the submitted manuscript and leaves the release history to these notes.
- The package version is 1.0.6 in `pyproject.toml` and `CITATION.cff`.

### Added

- `paper/ledger/text_numbers_V3.33.csv` and its log, the number ledger of the submitted text, and `text_numbers_V3.28.csv` with its log for the text of V3.28 to V3.30. The V3.33 ledger has 616 rows. 552 printed numbers match their saved sources. The other 64 rows have no source value to compare, 53 nominal 95% levels and 11 author-provided facts such as dataset versions and approval numbers. No number is unsourced and none differs from its source.
- `tools/check_as_run.py`, described above.
- `requirements-lock.txt`, the exact package versions behind the release checks. The GitHub workflow installs them before it runs `python scripts/verify_release.py`, the unit tests and the two synthetic examples.

## Earlier releases

Releases 0.2.0 and 1.0.0 to 1.0.5 were published between 1 October and 15 December 2026 while the manuscript was prepared. Release 1.0.6 replaces them. The authors keep them in a private archive, with their tags renamed `archive/v0.2.0` and `archive/v1.0.0` to `archive/v1.0.5`, and share it on request.
