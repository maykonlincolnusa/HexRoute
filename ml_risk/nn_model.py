from pathlib import Path
from typing import Any

import torch
from torch import nn


class _ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class HexRiskNet(nn.Module):
    """Residual Tabular-Spatial MLP predicting continuous H3 risk score in [0, 1]."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.in_proj = nn.Linear(input_dim, hidden_dim)
        self.block1 = _ResidualBlock(hidden_dim, dropout=dropout)
        self.block2 = _ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.head(h).squeeze(-1)

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        mc_samples: int = 10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run MC Dropout passes to estimate mean risk and epistemic uncertainty."""
        was_training = self.training
        self.train()
        preds = torch.stack([self.forward(x) for _ in range(max(2, mc_samples))], dim=0)
        if not was_training:
            self.eval()
        return preds.mean(dim=0), preds.std(dim=0)


def save_checkpoint(
    model: HexRiskNet,
    path: str | Path,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "state_dict": model.state_dict(),
        "input_dim": model.input_dim,
        "hidden_dim": model.hidden_dim,
        "dropout": model.dropout,
        "extra": extra or {},
    }
    torch.save(payload, Path(path))


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> HexRiskNet:
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    model = HexRiskNet(
        input_dim=int(payload["input_dim"]),
        hidden_dim=int(payload["hidden_dim"]),
        dropout=float(payload["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model
