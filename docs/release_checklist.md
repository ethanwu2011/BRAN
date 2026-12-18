# Publication release checklist

This checklist separates the checks of the code from the decisions about what may be distributed.

## Code checks

- Check the core source hashes with `python scripts/verify_release.py`.
- Run the unit tests and the end-to-end demonstration on generated inputs.
- Check the field schema against the code definitions without opening participant data.
- Keep the original training and evaluation methods in `research/` unchanged.
- Name missing dependencies instead of substituting a new estimator.
- Run the portable figure renderer on generated inputs.
- Check `research/` with `python tools/research_snapshot.py verify` and the analysis files against `analysis/MANIFEST.json`.
- As the maintainer, fetch the authors' archive, run `python tools/check_as_run.py check` and confirm that every Python and shell file under `analysis/` and `research/` runs the same code as its as-run version at `archive/v1.0.5`. A public clone cannot run this step.
- Rebuild and check the ten panel figures from a fresh clone with `bash paper/rebuild_figures.sh`. The run must end with `FAILURES 0, FINAL SET COMPOSED`, and `paper/output/final/` must hold the nine figures of the manuscript.
- Confirm that no BioRender artwork is tracked, in the tree or in the history of the branch to be published.
- Review the history of the branch to be published, not only its last tree.
- Scan the staged files and review the exact list of files to upload.
- Check the installed package from outside its source folder.

## Decisions before publication

- The owner approved the MIT license on 1 October 2026.
- Confirm copyright and author metadata before issuing an archival citation.
- State whether trained parameters can be shared separately and under which conditions.
- Approve the final data and code availability statements.
- Archive the exact code version of the manuscript with a persistent identifier.
- Confirm that the legends of Figures 1, 2 and 4 and Extended Data Figure 4 credit the icons the figures carry. The manuscript figures use Font Awesome icons, credited as "Icons from Font Awesome Free (CC BY 4.0)".

The synthetic demonstration, the research code, the figure rebuild and the figure renderer do not reproduce the clinical results. Reproduction on restricted inputs is separate work, and no study on real data was rerun to prepare a release.
