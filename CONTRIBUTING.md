# Contributing

Propose small changes, each with a generated fixture and a focused test. Keep changes to the model interface separate from changes to the scientific method.

The architecture modules in `src/` and the code in `research/` and `analysis/` are the code that produced the paper results. Do not change their code while cleaning names or formatting. A scientific change belongs in a new method version with its own evaluation. After any change to a file in `analysis/` or `research/`, the file must still run the same code as it did when the analysis ran. The maintainers check this with `python tools/check_as_run.py check`, which needs the authors' archive of the files as they ran.

Before proposing a change, run

```sh
python -m unittest discover -s tests -v
python scripts/verify_release.py --working-tree
bash paper/rebuild_figures.sh
```

Review the files staged for commit. Do not add real data, fitted parameters, built figures, rendered research figures or private logs. Aggregate figure tables enter the repository only through `paper/sync_from_workspace.sh`, which records their hashes, and only after a disclosure review. Never add BioRender artwork. The repository holds only the two crop scripts in `paper/icons/biorender/`. Change the figure code in the author's workspace and sync it, rather than editing the synced copies in `paper/`. A clean automated scan does not replace reading what you are about to share.
