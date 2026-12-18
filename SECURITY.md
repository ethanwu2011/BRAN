# Reporting a problem

Use a small generated example in a public issue. Do not attach patient records, images, identifiers, embeddings, predictions, access credentials or private model files.

For a security or privacy concern, contact the repository owner privately before you publish details. No institutional security contact has been assigned to this repository.

The inference helper reads its own checkpoint format with the `weights_only` loader of PyTorch. This limits what deserialization can execute, but it does not make an unknown checkpoint safe. Load only checkpoints whose origin you can verify.

The research code keeps its original loading and execution behavior and is not meant to handle untrusted input. Some original runners load local research files in pickle-compatible formats. Do not run them on downloaded or untrusted files, and run research on restricted data only in a controlled environment.

No example or continuous-integration task needs a clinical dataset or a credential. No model output from this repository is approved for clinical care.
