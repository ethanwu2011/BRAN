# Clinical input format

This note describes the inputs of the public model interface, as recorded in `schemas/clinical_fields.json`. It describes the interface only. It does not say which fields, assays, units, specimens or visits a given data source supplies.

## Clinical container

The container has 59 positions. Positions 0 to 47 are continuous registry fields, and positions 48 to 58 are condition and history labels. The V2 model in `src/bran_multisource_model_v2.py` checks 59-column values and observation masks, accepts 43 unique eligible continuous indices between 0 and 47, and requires the nine CBC indices to be among the eligible ones. The 11 history positions are disabled in this input path.

The schema lists the registry names in order and the eligible positions given in the input-schema appendix of the study. That appendix takes the eligibility mask from a separate five-fold configuration record. The model code checks a mask that the caller supplies, but it does not hold the list of 43 indices or the full map from checkpoint positions to fields. This release has not rebuilt that map from a checkpoint.

Only the nine CBC adapter units are listed. They are the units of the interface and say nothing about the units, assays or conversions of a source. The units of the other fields are left unset because the code that defines the interface does not specify them.

## CBC targets

The native CBC head has nine outputs. In adapter order they are hematocrit, hemoglobin, mean corpuscular hemoglobin, mean corpuscular hemoglobin concentration, mean corpuscular volume, platelets, red blood cells, red-cell distribution width and white blood cells. The appendix maps them to continuous container positions 17, 19, 22, 23, 24, 26, 29, 30 and 37. The model code requires nine CBC indices but does not fix these positions, so the schema labels the mapping as documented metadata and not as a mapping read from a checkpoint.

In the same order the adapter units are percent, grams per deciliter, picograms, grams per deciliter, femtoliters, thousands per microliter, millions per microliter, percent and thousands per microliter. RDW-CV in percent is not interchangeable with RDW-SD in femtoliters. A new data source needs its own evidence for each field and each unit conversion.

## Typed age

The age input has seven coordinates. The first three are the normalized value, lower bound and upper bound. The last four are a one-hot indicator of the age type, in the order reported, interval, right-censored and unknown. Ages and bounds are in years before normalization, and the normalized coordinates have no unit. The model checks the shape `[batch, 7]` and the rules that link the typed coordinates.

## Retinal input

The retinal input has shape `[batch, retinal_count, retinal_feature_dim]` with a Boolean visibility mask of shape `[batch, retinal_count]`. The appendix gives an adapted retinal feature dimension of 384. The model reads this dimension from its configuration and does not define it as a constant. This release does not inspect a checkpoint, so the order of the feature coordinates, the image provenance and the pixel-level meaning of each coordinate are not known from it.

## Provenance and limits

The schema records the SHA-256 of four code files and two notes from which it was prepared. The test suite rechecks the two code files that this release includes, `src/bran_multisource_model_v2.py` and `src/bran_multisource_age_v2.py`. The other four hashes were checked in the original workspace only, and the test checks their names and format. The field-definition builder `patient_atlas_clinical_field_contract.py` was read but not run. The schema was prepared from code and notes only.

The appendix documents the 48 registry names, the 43 eligible positions, the 11 history labels, the CBC mapping, the age shape and the retinal shape. The code itself checks tensor widths, the eligibility rules for caller-supplied indices, the nine-output CBC width, the typed-age rules and the retinal feature width set in the configuration. The exact order of checkpoint positions is not fixed by this schema, and it gives no units for the 39 non-CBC continuous fields.
