# Checkpoint loading and inference

The inference interface in `src/bran_r7_release/inference.py` reads its own tensor-only checkpoint format, `bran-r7-source-checkpoint-v1`. It does not read the private checkpoints of the study, and the format is not the format of those checkpoints. A checkpoint stores the model configuration, the tensor state and SHA-256 digests of the configuration, the weights, the field map and the fold transform.

## Bindings

Build a field-map binding with `make_field_map_binding` from your 59 feature names and their positions. The checkpoint stores the digest of the map and the index lists, but not the feature names. The example uses made-up names and indices that only fix the shapes.

Build a transform binding with `make_transform_binding` from a fold transform that is already fitted. The object needs the fields of `FoldTransformV2` for the clinical median and IQR, the retinal mean and scale, the age mean and scale, eligibility, the held-out fold and the fold identity digests. The helper hashes these values in the order of the V3 transform. It does not fit, change or save transform statistics.

`load_checkpoint` needs the expected checkpoint, field-map and transform bindings from the caller, and every `infer` call needs the expected checkpoint binding again. A digest detects changed bytes. It is not a digital signature and does not prove where a file came from, so keep the expected bindings in a project record you trust. `LoadedR7Checkpoint` is a convenience object inside one Python process and offers no protection against other code in that process, which can build or change objects. Pass the same transform object to `load_checkpoint` as `input_transform` to get CBC estimates in original units. Without it the interface returns standardized CBC estimates only.

Before it deserializes a file, the loader accepts only the PyTorch ZIP format and limits the checkpoint to 64 MiB, the archive to 256 members, each uncompressed member to 64 MiB and all uncompressed members together to 128 MiB. It also limits the state dictionary to 128 tensors and 5 million scalar elements before hashing. These limits sit well above the size of the included MLP. They bound resource use but do not rule out every denial-of-service condition in the Python runtime.

## Inputs and outputs

`infer` takes tensors for clinical values `[batch, 59]`, clinical observation flags `[batch, 59]`, retinal features `[batch, images, 384]`, retinal visibility `[batch, images]` and normalized typed age `[batch, 7]`, together with the `expected_binding` used at load time. Inputs must already be standardized with the bound fold transform. The package does not transform raw source values.

Observed eligible clinical values and visible retinal vectors must be finite. Masked clinical values and hidden retinal vectors are ignored. The typed-age features must follow the seven-column format in the [input format](input_contract.md). Tensor device and floating-point dtype must match the loaded model.

The result holds the mean and log variance of the posterior state, the sigmoid probabilities of the 26-output screening head and the nine linear CBC outputs in standardized units. When the supplied transform still matches its binding, the CBC outputs are mapped back with the IQR and median of each feature. The interface assigns no unit label beyond what the transform implies.

Rows on which the model abstains keep their state outputs and get NaN for the screening and CBC outputs. Set `erase_cbc_targets=True` to call the model's own `erase_cbc_for_completion` before inferring the state. It sets the nine CBC values to zero and clears their observation flags. The returned completion target mask records which of those fields were observed and eligible before erasure.

## Example

The example trains one synthetic screening head for three updates, saves it, reloads it with the bindings, runs native and completion inference and checks that a row with no input abstains. It prints only tensor shapes and synthetic totals.

```sh
PYTHONPATH=src python examples/synthetic_end_to_end.py
```

The example is a software demonstration. It is not the training recipe, it does not produce the model of the paper or any clinical result, and it gives no permission to share fitted study weights. Its tensors, feature names, indices, transform values and pseudo-target are all generated.
