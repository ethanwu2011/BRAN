# Facts for Figure 1 (BRAN design and training data)

BRAN stands for Blood Retinal Atlas Network. It learns one patient representation (the "state") from whatever combination of retinal photographs, blood tests and other clinical measurements a person has, and it still works when a whole modality is missing.

## Training data

Counts are lower bounds on the people (or photographs) each source contributed to fold 0 of the final training stage. They are per source and are not added together.

| Kind | Source | Count |
|---|---|---|
| Retina only | BRSET | at least 3,420 people, at least 6,500 photographs |
| Retina and clinical, paired | AI-READI | at least 1,540 people |
| Clinical only | eICU | at least 38,040 people |
| Clinical only | MIMIC-IV | at least 33,760 people |
| Clinical only | NWICU | at least 17,860 people |
| Clinical only | NHANES | at least 8,480 people |
| Clinical only | MIMIC-III | at least 7,180 people |

No retinal photograph is ever paired with another person's clinical record, and no disease label is created for a source that lacks one.

## Inputs

- Retinal photographs. Each photograph becomes 384 features from a DINOv3-S/16 vision transformer adapted to retinal photographs. That image encoder stays frozen while BRAN trains. A person's photographs are pooled.
- Clinical measurements. 43 values (33 blood tests, which include the nine complete blood count values, plus body measurements and vital signs). Each value carries a flag saying whether it was observed or missing.
- Age, given as typed age (reported, interval, censored or unknown).

## Model

- A clinical encoder (multilayer perceptron) reads the clinical values, their flags and age. A retinal projection and pooling network reads the retinal features.
- The state has 192 dimensions in three blocks of 64. A shared block, a retinal-associated block and a clinical-associated block.
- The shared block draws on both modalities. Each modality block has a learned prior that depends on the shared block. When that modality is observed the block is updated toward the data. When it is missing the block keeps its prior. So a person with no retinal photograph still gets a full 192-dimensional state.
- Built-in (native) linear heads read the state and give probabilities for 26 conditions and estimates of nine blood count values (hemoglobin, hematocrit, red cells, MCV, MCH, MCHC, RDW, white cells, platelets).
- Auxiliary decoders reconstruct the clinical values and the retinal features (features, not images). They are used in training.
- For every other task the encoder is frozen and a small readout is fitted on the state.
- During training clinical fields are removed at random so the model learns from incomplete inputs. Each source contributes only the training objectives its data support. AI-READI supports all of them. Clinical-only sources support blood counts and clinical values. BRSET supports retinal features only.

## What the state is used for in the paper

- Detecting 26 recorded conditions.
- Estimating a complete blood count that was erased.
- Detection as clinical fields go missing.
- Comparison with single-modality foundation models.
- Clinical patterns, namely condition profiles, groups within obesity, liver stiffness, and distance from a healthy reference with mortality.
- Three external cohorts without retinal images, KNHANES (health survey), INSPIRE (surgical patients) and HiRID (intensive care).
