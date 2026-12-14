import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from tensorflow import keras


def build_wrong_way_seq_net(
    seq_len: int = 16,
    in_features: int = 6,
    hidden_dim: int = 32,
    dropout: float = 0.2,
) -> keras.Model:
    """Build 1D-CNN + BiGRU Keras sequence classifier detecting wrong-way OSM errors."""
    inputs = keras.Input(shape=(seq_len, in_features), name="gps_sequence")
    x = keras.layers.Conv1D(
        filters=hidden_dim,
        kernel_size=3,
        padding="same",
        activation="gelu",
        name="conv1d_direction",
    )(inputs)
    x = keras.layers.Dropout(dropout, name="conv_drop")(x)
    x = keras.layers.Bidirectional(
        keras.layers.GRU(hidden_dim, return_sequences=True),
        name="bigru_sequence",
    )(x)
    avg_pool = keras.layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    max_pool = keras.layers.GlobalMaxPooling1D(name="global_max_pool")(x)
    pooled = keras.layers.Concatenate(name="pool_concat")([avg_pool, max_pool])
    pooled = keras.layers.LayerNormalization(name="head_ln")(pooled)
    pooled = keras.layers.Dense(32, activation="gelu", name="head_dense")(pooled)
    pooled = keras.layers.Dropout(dropout, name="head_drop")(pooled)
    outputs = keras.layers.Dense(1, activation="sigmoid", name="wrong_way_prob")(pooled)
    return keras.Model(inputs=inputs, outputs=outputs, name="WrongWaySeqNet")


def save_keras_model(model: keras.Model, path: str | Path) -> None:
    model.save(Path(path))


def load_keras_model(path: str | Path) -> keras.Model:
    return keras.models.load_model(Path(path))
