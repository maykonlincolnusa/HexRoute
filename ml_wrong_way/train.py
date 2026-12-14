import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml_wrong_way.nn_sequence_model import WrongWaySeqNet, save_checkpoint


def _resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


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

        # Positive class: majority of vehicles travel ~180 deg opposite to OSM oneway tag
        # Negative class: mostly aligned (~0 deg) with occasional 1-2 noisy outliers
        dead_end_flag = float(rng.random() < (0.45 if is_wrong_way_error else 0.08))
        osmose_flag = float(rng.random() < (0.55 if is_wrong_way_error else 0.05))

        for t in range(n_active):
            if is_wrong_way_error:
                opposed = rng.random() < 0.85
                diff_deg = float(rng.normal(175.0, 12.0) if opposed else rng.normal(10.0, 8.0))
            else:
                outlier = rng.random() < 0.08
                diff_deg = float(rng.normal(175.0, 12.0) if outlier else rng.normal(8.0, 10.0))

            diff_deg = abs(diff_deg) % 180.0
            diff_rad = math.radians(diff_deg)
            speed_norm = float(np.clip(rng.normal(0.45, 0.15), 0.08, 1.0))
            x[i, t] = [
                math.cos(diff_rad),
                math.sin(diff_rad),
                diff_deg / 180.0,
                speed_norm,
                dead_end_flag,
                osmose_flag,
            ]

    return x, y


def train_wrong_way_model(
    gold_seq_df: pd.DataFrame | None = None,
    output_dir: str | Path = "models",
    *,
    seq_len: int = 16,
    epochs: int = 20,
    batch_size: int = 64,
    learning_rate: float = 2e-3,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    """Train PyTorch WrongWaySeqNet (1D-CNN + BiGRU) on Gold sequences + synthetic augmentation."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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

    resolved_device = _resolve_device(device)
    model = WrongWaySeqNet(in_features=6, seq_len=seq_len).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    loader = DataLoader(train_ds, batch_size=min(batch_size, max(1, len(train_ds))), shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, by in loader:
            bx = bx.to(resolved_device)
            by = by.to(resolved_device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        val_probs = model.predict_proba(torch.from_numpy(x_val).to(resolved_device)).cpu().numpy()

    y_pred_bin = (val_probs >= 0.5).astype(int)
    y_val_bin = y_val.astype(int)
    auc = float(roc_auc_score(y_val_bin, val_probs)) if len(np.unique(y_val_bin)) > 1 else 0.5

    save_checkpoint(model.cpu(), out_dir / "model_b_seq.pt")

    metrics = {
        "device": str(resolved_device),
        "real_sequences": real_rows,
        "total_sequences": len(y_all),
        "val_rows": len(y_val),
        "roc_auc": round(auc, 4),
        "f1": round(float(f1_score(y_val_bin, y_pred_bin, zero_division=0)), 4),
        "precision": round(float(precision_score(y_val_bin, y_pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val_bin, y_pred_bin, zero_division=0)), 4),
    }
    (out_dir / "model_b_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model B (WrongWaySeqNet 1D-CNN + BiGRU)")
    parser.add_argument(
        "--gold-path", default=None, help="Path to gold_wrong_way_sequences.parquet"
    )
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    df = (
        pd.read_parquet(args.gold_path)
        if args.gold_path and Path(args.gold_path).exists()
        else None
    )
    metrics = train_wrong_way_model(
        gold_seq_df=df,
        output_dir=args.output_dir,
        epochs=args.epochs,
        device=args.device,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
