# Release validation

This file lists the checks run for release 1.0.6 and their limits. The validation records of earlier releases are in the authors' archive with those releases.

## Release 1.0.6, 18 December 2026

These checks were run on 18 December 2026 on macOS arm64 with Python 3.12.4, on the final commit of release 1.0.6 for manuscript V3.33. The commit was cloned into a new folder, and every check below except the as-run and ledger checks ran in that clone, with virtual environments built from `requirements-lock.txt` and `paper/requirements-figures.txt`.

- `python -m pip install --no-deps .` installed package version 1.0.6 into the environment built from `requirements-lock.txt`. The 39 tests passed. `examples/synthetic_encode.py` printed a state of shape (4, 192) with no abstentions, and `examples/synthetic_end_to_end.py` completed.
- `python scripts/verify_release.py` checked 1,236 files and reported no finding.
- `python tools/research_snapshot.py verify` matched all 425 research modules to `tools/reviewed_sources.txt` and flagged none.
- The analysis manifest command of `REPRODUCE.md` printed 0. Of the 546 analysis files, 534 carry an as-run hash because this release rewrote their comments, docstrings or folder roots.
- `bash paper/rebuild_figures.sh` with the pinned figure packages, without BioRender cut-outs and with `BRAN_WORKSPACE` unset, matched the 187 files of `paper/SYNC_MANIFEST.json` and the 49 aggregate hashes. The privacy scan screened 49 source data tables with 898 rows, 15 ledger tables with 10,359 rows, 52 icons and 177 sentence aliases and reported no finding. All ten checks ended with `FAILURES 0`, and the nine figures were composed. The nine composed `.pptx` files were byte-identical to the figure files of manuscript V3.33, and their PNG previews were pixel-identical. The manuscript figures use the Font Awesome icons of this build, so no BioRender artwork is needed to reproduce them.
- With the authors' archive, `python tools/check_as_run.py check` reported that all 971 Python and shell files under `analysis/` and `research/` run the same code as their as-run versions.
- In the author's workspace, `paper/ledger/build_ledger.py` wrote `paper/ledger/text_numbers_V3.33.csv` from the V3.33 text. That ledger has 616 rows. 552 printed numbers match their source, none differs and none is unsourced. The same script rewrote every earlier ledger in `paper/ledger/` byte for byte, except the one row of the V3.5 ledger described under gap 21 of `PROVENANCE.md`.
- The release tree holds Python, shell, Markdown, JSON, CSV, SVG, text and ledger log files, with the license and the package and workflow metadata. It holds no BioRender artwork, raster image, model weight or participant-level data.

## Limits

These checks cover software behavior, the file policy and the figure build from the included tables. They do not rewrite the tables, rerun an analysis or reproduce a clinical result. The extract scripts and the ledger run only in the author's workspace, because they need the restricted aggregates and the manuscript. The research code still depends on private files and has six import sites in four modules whose targets are known only at run time. The [research code guide](research_reproduction.md) describes these limits. Passing these checks gives no permission to distribute trained parameters.
