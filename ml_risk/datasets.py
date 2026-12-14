import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from ml_risk.features import RISK_FEATURE_COLUMNS


@dataclass(slots=True)
class FeatureScaler:
    """Standardization scaler fitted exclusively on training folds."""

    columns: list[str]
    mean: list[float]
    std: list[float]

    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        columns: list[str] | tuple[str, ...] = RISK_FEATURE_COLUMNS,
    ) -> "FeatureScaler":
        mean = np.mean(x, axis=0)
        std = np.std(x, axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        return cls(
            columns=list(columns),
            mean=[float(v) for v in mean],
            std=[float(v) for v in std],
        )

    def transform(self, x: np.ndarray) -> np.ndarray:
        mean_arr = np.asarray(self.mean, dtype=np.float32)
        std_arr = np.asarray(self.std, dtype=np.float32)
        return ((x.astype(np.float32) - mean_arr) / std_arr).astype(np.float32)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {"columns": self.columns, "mean": self.mean, "std": self.std},
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "FeatureScaler":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(columns=data["columns"], mean=data["mean"], std=data["std"])


def spatial_train_val_split(
    df: pd.DataFrame,
    group_col: str = "spatial_block_h3_res6",
    n_splits: int = 5,
    val_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split dataset by H3 res-6 spatial blocks to prevent geographic data leakage."""
    if len(df) < 5:
        return df.copy(), df.copy()

    if group_col in df.columns:
        unique_groups = df[group_col].nunique()
        if unique_groups >= 2:
            splits = min(n_splits, int(unique_groups))
            gkf = GroupKFold(n_splits=splits)
            train_idx, val_idx = next(gkf.split(df, groups=df[group_col]))
            return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(
                drop=True
            )

    cutoff = max(1, int(len(df) * (1.0 - val_fraction)))
    return df.iloc[:cutoff].reset_index(drop=True), df.iloc[cutoff:].reset_index(drop=True)
