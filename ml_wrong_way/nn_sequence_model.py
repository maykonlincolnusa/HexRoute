from pathlib import Path
from typing import Any

import torch
from torch import nn


class WrongWaySeqNet(nn.Module):
    """1D-CNN + BiGRU sequence classifier detecting systemic wrong-way OSM map errors."""

    def __init__(
        self,
        in_features: int = 6,
        seq_len: int = 16,
        hidden_dim: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.dropout = dropout

        self.conv = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4),
            nn.Linear(hidden_dim * 4, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass expecting shape (batch, seq_len, in_features); returns raw logits."""
        # Conv1d expects (batch, channels, seq_len)
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)
        seq_out, _ = self.gru(c)
        avg_pool = seq_out.mean(dim=1)
        max_pool = seq_out.max(dim=1).values
        pooled = torch.cat([avg_pool, max_pool], dim=-1)
        return self.classifier(pooled).squeeze(-1)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))


def save_checkpoint(
    model: WrongWaySeqNet,
    path: str | Path,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "in_features": model.in_features,
        "seq_len": model.seq_len,
        "hidden_dim": model.hidden_dim,
        "dropout": model.dropout,
        "extra": extra or {},
    }
    torch.save(payload, Path(path))


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> WrongWaySeqNet:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = WrongWaySeqNet(
        in_features=int(payload["in_features"]),
        seq_len=int(payload["seq_len"]),
        hidden_dim=int(payload["hidden_dim"]),
        dropout=float(payload["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model
