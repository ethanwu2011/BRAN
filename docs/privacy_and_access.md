# Data and access

This repository distributes code and two sets of result tables. The first set is the 49 aggregate Source Data tables of the paper figures and of Supplementary Tables 4 and 5 in `paper/source_data/`. The second is the number ledger in `paper/ledger/`, which pairs each number printed in the manuscript with the aggregate value, Source Data cell or code constant it comes from. The tables hold estimates, confidence intervals, counts of conditions, bootstrap settings, fixed seeds and rounded lower bounds on cohort sizes. The repository does not distribute patient records, images, identifiers, notes, embeddings, predictions, bootstrap draws, fold assignments, fitted transforms, model weights or the restricted aggregate reports from which the tables were written.

## Aggregate figure tables

`paper/sync_from_workspace.sh` copied the tables from the author's figure workspace and recorded the hash of each file in `paper/SYNC_MANIFEST.json`. `paper/privacy_scan.py` screens them at every sync and every rebuild. It allows tables only in `paper/source_data/` and `paper/ledger/` and flags identifier-like column names, person counts below 10, dates, long integer keys other than seeds, absolute paths and tables with more rows than an aggregate should have. `scripts/verify_release.py` accepts a table only when its hash matches the manifest. These checks are a screen and do not certify that a table is safe to disclose. `PROVENANCE.md` names the aggregate file behind each table.

## Running the examples

The examples generate artificial inputs from a random seed. They do not load or resemble any participant. Synthetic checks test the software interface and cannot show clinical performance.

## Reproducing the study

Obtain each dataset from its provider and follow its access conditions. Keep source files, derived features, fitted parameters and evaluation outputs in a separate restricted workspace, outside any clone of this repository.

The research code contains the original local data readers and their input checks. The readers depend on the dataset versions of the study, on approved field mappings and on private files. They do not download credentialed data or grant access to it. If a runner's input checks fail, do not disable them.

The public checkpoint interface can load separately authorized model files. No trained weights are released, and a model built with random weights does not reproduce the results of the paper.

## Keeping data out of Git

The ignore rules block common data and checkpoint formats. `scripts/verify_release.py` also rejects tracked binary or data-like files other than the listed figure tables and icons, rejects any BioRender artwork or raster image and scans for some credential patterns. Neither mechanism proves privacy. Review each addition before staging it, including literals in Python files and text documents.

Never commit access tokens, credential files, individual-level outputs or a notebook saved with real data. Do not paste such content into issue reports or online tools. Report problems with source code, generated fixtures and error descriptions that hold no sensitive data.

## Availability statement draft

Code for BRAN is available in the BRAN repository. The repository includes the model definitions, a synthetic demonstration, the input specifications, the research code, the code of the analyses behind the paper, the figure code and the aggregate Source Data of the paper figures and of Supplementary Tables 4 and 5. Clinical datasets are available from their providers under their access conditions. Patient-derived files are not distributed through GitHub. Access to trained parameters and fitted preprocessing needs a separate decision. No persistent archival identifier has been issued, and no access procedure for trained parameters has been approved.
