import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras

from ml_wrong_way.tf_sequence_model import build_wrong_way_seq_net, save_keras_model


def generate_synthetic_wrong_way_sequences(
    n_samples: int = 600,
    seq_len: int = 16,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (N, seq_len, 6) GPS directional sequences for normal vs wrong-way errors."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n_samples, seq_len, 6), dtype=np.float32)
    y = np.zeros((n_samples,), dtype=np.float32)

    for i in range(n_samples):
        is_wrong_way_error = (i % 2 == 1)
        y[i] = 1.0 if is_wrong_way_error else 0.0
        n_active = int(rng.integers(max(6, seq_len // 2), seq_len + 1))

        dead_end_flag = float(rng.random() < (0.45 if is_wrong_way_error else 0.08))
        osmose_flag = float(rng.random() < (0.55 if is_wrong_way_error else 0.05))

        for t in range(n_active):
            if is_wrong_way_error:
                # Mix systemic opposite flow (map error) and ride-hailing U-turn rejection probes
                is_uturn_probe = (i % 4 == 3)
                if is_uturn_probe and t < n_active // 2:
                    # Approaches entrance (aligned) then slows & reverses 180 deg at sign
                    diff_deg = float(rng.normal(12.0, 8.0))
                    speed_norm = float(np.clip(rng.normal(0.18, 0.06), 0.05, 0.35))
                else:
                    opposed = rng.random() < 0.85
                    diff_deg = float(rng.normal(175.0, 12.0) if opposed else rng.normal(10.0, 8.0))
                    speed_norm = float(np.clip(rng.normal(0.45, 0.15), 0.08, 1.0))
            else:
                outlier = rng.random() < 0.08
                diff_deg = float(rng.normal(175.0, 12.0) if outlier else rng.normal(8.0, 10.0))
                speed_norm = float(np.clip(rng.normal(0.45, 0.15), 0.08, 1.0))

            diff_deg = abs(diff_deg) % 180.0
            diff_rad = math.radians(diff_deg)
            x[i, t] = [
                math.cos(diff_rad),
                math.sin(diff_rad),
                diff_deg / 180.0,
                speed_norm,
                dead_end_flag,
                osmose_flag,
            ]

    return x, y


def _write_tensorboard_report(tb_run_dir: Path, metrics: dict[str, Any]) -> None:
    report_dir = tb_run_dir / "report"
    writer = tf.summary.create_file_writer(str(report_dir))
    md_table = (
        "### HexRoute Model B — Wrong-Way Sequence Detector Report\n\n"
        f"- **Framework:** `{metrics['framework']}` | **Device:** `{metrics['device']}`\n"
        f"- **Sequences:** real=`{metrics['real_sequences']}`, "
        f"total=`{metrics['total_sequences']}`, val=`{metrics['val_rows']}`\n\n"
        "| ROC-AUC | F1-Score | Precision | Recall |\n"
        "| :---: | :---: | :---: | :---: |\n"
        f"| {metrics['roc_auc']} | {metrics['f1']} "
        f"| {metrics['precision']} | {metrics['recall']} |\n"
    )
    with writer.as_default():
        tf.summary.scalar("eval/roc_auc", metrics["roc_auc"], step=0)
        tf.summary.scalar("eval/f1", metrics["f1"], step=0)
        tf.summary.scalar("eval/precision", metrics["precision"], step=0)
        tf.summary.scalar("eval/recall", metrics["recall"], step=0)
        tf.summary.text("model_b_benchmark_report", md_table, step=0)
    writer.flush()


def train_wrong_way_model(
    gold_seq_df: pd.DataFrame | None = None,
    output_dir: str | Path = "models",
    *,
    tensorboard_dir: str | Path = "logs/tensorboard",
    seq_len: int = 16,
    epochs: int = 25,
    batch_size: int = 64,
    learning_rate: float = 2e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Keras WrongWaySeqNet (1D-CNN + BiGRU) with TensorBoard logging."""
    keras.utils.set_random_seed(seed)
    np.random.seed(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tb_run_dir = Path(tensorboard_dir) / f"model_b_{run_stamp}"
    tb_run_dir.mkdir(parents=True, exist_ok=True)

    x_syn, y_syn = generate_synthetic_wrong_way_sequences(
        n_samples=600, seq_len=seq_len, seed=seed
    )

    real_rows = 0
    if gold_seq_df is not None and not gold_seq_df.empty and "sequence_features" in gold_seq_df:
        real_x_list = [
            np.asarray(seq, dtype=np.float32).reshape(seq_len, 6)
            for seq in gold_seq_df["sequence_features"].tolist()
        ]
        real_x = np.stack(real_x_list, axis=0)
        real_y = gold_seq_df["label_wrong_way"].to_numpy(dtype=np.float32)
        real_rows = len(real_y)
        x_all = np.concatenate([real_x, x_syn], axis=0)
        y_all = np.concatenate([real_y, y_syn], axis=0)
    else:
        x_all, y_all = x_syn, y_syn

    perm = np.random.permutation(len(y_all))
    x_all, y_all = x_all[perm], y_all[perm]

    split = max(1, int(len(y_all) * 0.8))
    x_train, x_val = x_all[:split], x_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]

    gpus = tf.config.list_physical_devices("GPU")
    device_desc = gpus[0].name if gpus else "CPU"

    model = build_wrong_way_seq_net(seq_len=seq_len, in_features=6)
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )

    callbacks = [
        keras.callbacks.TensorBoard(
            log_dir=str(tb_run_dir),
            histogram_freq=1,
            write_graph=True,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=min(batch_size, max(1, len(x_train))),
        callbacks=callbacks,
        verbose=0,
    )

    val_probs = np.clip(model.predict(x_val, batch_size=256, verbose=0).reshape(-1), 0.0, 1.0)
    y_pred_bin = (val_probs >= 0.5).astype(int)
    y_val_bin = y_val.astype(int)
    has_both_classes = len(np.unique(y_val_bin)) > 1
    auc = float(roc_auc_score(y_val_bin, val_probs)) if has_both_classes else 0.5

    cm = confusion_matrix(y_val_bin, y_pred_bin, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    if has_both_classes:
        fpr_arr, tpr_arr, _ = roc_curve(y_val_bin, val_probs)
        roc_data = {
            "fpr": [round(float(v), 4) for v in fpr_arr],
            "tpr": [round(float(v), 4) for v in tpr_arr],
        }
    else:
        roc_data = {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}

    history_clean = {
        k: [round(float(v), 5) for v in vals]
        for k, vals in history.history.items()
        if k in {"loss", "val_loss", "auc", "val_auc"}
    }

    save_keras_model(model, out_dir / "model_b_keras.keras")

    metrics = {
        "framework": f"tensorflow-{tf.__version__}/keras-{keras.__version__}",
        "device": device_desc,
        "epochs_trained": len(history.history.get("loss", [])),
        "real_sequences": real_rows,
        "total_sequences": len(y_all),
        "val_rows": len(y_val),
        "roc_auc": round(auc, 4),
        "f1": round(float(f1_score(y_val_bin, y_pred_bin, zero_division=0)), 4),
        "precision": round(float(precision_score(y_val_bin, y_pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val_bin, y_pred_bin, zero_division=0)), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "roc_curve": roc_data,
        "history": history_clean,
        "tensorboard_log_dir": str(tb_run_dir),
    }
    _write_tensorboard_report(tb_run_dir, metrics)
    (out_dir / "model_b_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model B (Keras WrongWaySeqNet)")
    parser.add_argument(
        "--gold-path", default=None, help="Path to gold_wrong_way_sequences.parquet"
    )
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--tensorboard-dir", default="logs/tensorboard")
    parser.add_argument("--epochs", type=int, default=25)
    args = parser.parse_args()

    df = (
        pd.read_parquet(args.gold_path)
        if args.gold_path and Path(args.gold_path).exists()
        else None
    )
    metrics = train_wrong_way_model(
        gold_seq_df=df,
        output_dir=args.output_dir,
        tensorboard_dir=args.tensorboard_dir,
        epochs=args.epochs,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
