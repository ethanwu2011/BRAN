"""Labrador inference in a separate TensorFlow environment. Reads and writes binary NumPy arrays only."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path
import sys

import numpy as np


MAX_INPUT_BYTES = 16 << 20
MAX_ROWS = 10_000
MAX_LENGTH = 64
MAX_TOKEN = 530
EMBEDDING_DIMENSION = 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _require(path: Path, expected: str) -> None:
    if not path.is_file() or len(expected) != 64 or _sha256(path) != expected:
        raise ValueError("Labrador artifact authentication failed")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--saved-model-sha256", required=True)
    parser.add_argument("--variables-data-sha256", required=True)
    parser.add_argument("--variables-index-sha256", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    root = args.model_root.resolve()
    _require(root / "saved_model.pb", args.saved_model_sha256)
    _require(
        root / "variables" / "variables.data-00000-of-00001",
        args.variables_data_sha256,
    )
    _require(root / "variables" / "variables.index", args.variables_index_sha256)
    payload = sys.stdin.buffer.read(MAX_INPUT_BYTES + 1)
    if not payload or len(payload) > MAX_INPUT_BYTES:
        raise ValueError("Labrador input payload exceeds its bound")
    with np.load(io.BytesIO(payload), allow_pickle=False) as bundle:
        if set(bundle.files) != {"categorical", "continuous"}:
            raise ValueError("Labrador input members differ")
        categorical = np.asarray(bundle["categorical"])
        continuous = np.asarray(bundle["continuous"])
    if (
        categorical.ndim != 2
        or categorical.shape != continuous.shape
        or not 1 <= len(categorical) <= MAX_ROWS
        or categorical.shape[1] != MAX_LENGTH
        or categorical.dtype != np.int32
        or continuous.dtype != np.float32
        or bool((categorical < 0).any())
        or bool((categorical > MAX_TOKEN).any())
        or not np.isfinite(continuous).all()
    ):
        raise ValueError("Labrador input arrays are malformed")

    import tensorflow as tf

    model = tf.saved_model.load(str(root))
    output: list[np.ndarray] = []
    for start in range(0, len(categorical), 32):
        tokens = tf.constant(categorical[start : start + 32])
        values = tf.constant(continuous[start : start + 32])
        categorical_embedding = model.categorical_embedding_layer(tokens)
        try:
            continuous_embedding = model.continuous_embedding_layer(
                values, categorical_embedding
            )
        except Exception:
            continuous_embedding = model.continuous_embedding_layer(
                tf.expand_dims(values, -1), categorical_embedding
            )
        hidden = model.projection_layer(
            tf.concat([categorical_embedding, continuous_embedding], axis=-1)
        )
        for block in model.blocks:
            hidden = block(hidden, training=False)
        mask = tf.cast(tokens > 0, hidden.dtype)[..., None]
        pooled = tf.reduce_sum(hidden * mask, axis=1) / tf.maximum(
            tf.reduce_sum(mask, axis=1), tf.cast(1e-6, hidden.dtype)
        )
        output.append(np.asarray(pooled.numpy(), dtype=np.float32))
    embedded = np.vstack(output)
    if embedded.shape != (len(categorical), EMBEDDING_DIMENSION):
        raise ValueError("Labrador output shape differs")
    if not np.isfinite(embedded).all():
        raise ValueError("Labrador output is non-finite")
    output_buffer = io.BytesIO()
    np.save(output_buffer, embedded, allow_pickle=False)
    sys.stdout.buffer.write(output_buffer.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
