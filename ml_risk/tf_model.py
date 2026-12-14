import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras


def _residual_block(x: tf.Tensor, dim: int, dropout: float, block_idx: int) -> tf.Tensor:
    h = keras.layers.LayerNormalization(name=f"res{block_idx}_ln1")(x)
    h = keras.layers.Activation("swish", name=f"res{block_idx}_act1")(h)
    h = keras.layers.Dropout(dropout, name=f"res{block_idx}_drop1")(h)
    h = keras.layers.Dense(dim, name=f"res{block_idx}_dense1")(h)

    h = keras.layers.LayerNormalization(name=f"res{block_idx}_ln2")(h)
    h = keras.layers.Activation("swish", name=f"res{block_idx}_act2")(h)
    h = keras.layers.Dropout(dropout, name=f"res{block_idx}_drop2")(h)
    h = keras.layers.Dense(dim, name=f"res{block_idx}_dense2")(h)
    return keras.layers.Add(name=f"res{block_idx}_add")([x, h])


def build_hex_risk_net(
    input_dim: int,
    hidden_dim: int = 128,
    dropout: float = 0.15,
) -> keras.Model:
    """Build residual tabular-spatial Keras MLP predicting continuous H3 risk in [0, 1]."""
    inputs = keras.Input(shape=(input_dim,), name="h3_features")
    x = keras.layers.Dense(hidden_dim, name="in_proj")(inputs)
    x = _residual_block(x, hidden_dim, dropout=dropout, block_idx=1)
    x = _residual_block(x, hidden_dim, dropout=dropout, block_idx=2)
    x = keras.layers.LayerNormalization(name="head_ln")(x)
    x = keras.layers.Activation("swish", name="head_act")(x)
    x = keras.layers.Dense(64, activation="swish", name="head_hidden")(x)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="risk_score")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="HexRiskNet")


def predict_with_uncertainty(
    model: keras.Model,
    x: np.ndarray,
    mc_samples: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Run MC Dropout forward passes to estimate mean risk and epistemic uncertainty."""
    x_tensor = tf.convert_to_tensor(x, dtype=tf.float32)
    samples = np.stack(
        [
            model(x_tensor, training=True).numpy().reshape(-1)
            for _ in range(max(2, mc_samples))
        ],
        axis=0,
    )
    return samples.mean(axis=0), samples.std(axis=0)


def save_keras_model(model: keras.Model, path: str | Path) -> None:
    model.save(Path(path))


def load_keras_model(path: str | Path) -> keras.Model:
    return keras.models.load_model(Path(path))
