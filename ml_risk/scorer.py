import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml_risk.datasets import FeatureScaler
from ml_risk.features import RISK_FEATURE_COLUMNS, StructuralFeatures
from ml_risk.nn_model import HexRiskNet, load_checkpoint


class RiskScorer:
    """Global LightGBM + PyTorch HexRiskNet risk scorer with heuristic fallback."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self._model_dir = Path(model_path) if model_path is not None else None
        self._lgbm_model: Any = None
        self._hgb_model: Any = None
        self._nn_model: HexRiskNet | None = None
        self._scaler: FeatureScaler | None = None

    @property
    def is_loaded(self) -> bool:
        return (
            self._lgbm_model is not None
            or self._hgb_model is not None
            or self._nn_model is not None
        )

    def load(self) -> None:
        if self._model_dir is None or not self._model_dir.exists():
            return

        scaler_path = self._model_dir / "feature_scaler.json"
        if scaler_path.exists():
            self._scaler = FeatureScaler.load(scaler_path)

        lgbm_path = self._model_dir / "model_a_lgbm.txt"
        if lgbm_path.exists():
            try:
                import lightgbm as lgb

                self._lgbm_model = lgb.Booster(model_file=str(lgbm_path))
            except (ImportError, OSError):
                self._lgbm_model = None

        hgb_path = self._model_dir / "model_a_hgb.pkl"
        if self._lgbm_model is None and hgb_path.exists():
            with hgb_path.open("rb") as fp:
                self._hgb_model = pickle.load(fp)

        nn_path = self._model_dir / "model_a_nn.pt"
        if nn_path.exists():
            self._nn_model = load_checkpoint(nn_path, device="cpu")

    def predict_feature_matrix(self, x: np.ndarray) -> np.ndarray:
        """Predict risk scores in [0, 1] for a (N, len(RISK_FEATURE_COLUMNS)) matrix."""
        if len(x) == 0:
            return np.array([], dtype=np.float32)

        preds_list: list[tuple[float, np.ndarray]] = []
        if self._lgbm_model is not None:
            preds_list.append((0.55, np.clip(self._lgbm_model.predict(x), 0.0, 1.0)))
        elif self._hgb_model is not None:
            preds_list.append((0.55, np.clip(self._hgb_model.predict(x), 0.0, 1.0)))

        if self._nn_model is not None and self._scaler is not None:
            x_scaled = self._scaler.transform(x)
            with torch.no_grad():
                nn_pred = self._nn_model(torch.from_numpy(x_scaled)).numpy()
            preds_list.append((0.45, np.clip(nn_pred, 0.0, 1.0)))

        if not preds_list:
            # Heuristic fallback when no model artifacts exist yet
            idx_lit = RISK_FEATURE_COLUMNS.index("has_lighting_ratio")
            idx_dead = RISK_FEATURE_COLUMNS.index("dead_end_density")
            idx_width = RISK_FEATURE_COLUMNS.index("estimated_width_m")
            unlit = 1.0 - np.clip(x[:, idx_lit], 0.0, 1.0)
            dead_end = np.clip(x[:, idx_dead], 0.0, 1.0)
            narrow = np.clip(1.0 - (x[:, idx_width] / 12.0), 0.0, 1.0)
            return np.clip(0.4 * unlit + 0.35 * dead_end + 0.25 * narrow, 0.0, 1.0)

        total_w = sum(w for w, _ in preds_list)
        blended = sum(w * arr for w, arr in preds_list) / total_w
        return np.clip(blended, 0.0, 1.0)

    def predict_structural(
        self,
        features: list[StructuralFeatures],
        time_bucket: int = 12,
    ) -> dict[str, float]:
        if not features:
            return {}
        if self.is_loaded:
            matrix = np.asarray(
                [f.to_full_vector(time_bucket=time_bucket) for f in features],
                dtype=np.float32,
            )
            preds = self.predict_feature_matrix(matrix)
            return {
                feat.h3_index: round(float(score), 4)
                for feat, score in zip(features, preds, strict=True)
            }
        # Heuristic baseline fallback until artifacts are trained
        scores: dict[str, float] = {}
        for feat in features:
            unlit = 1.0 - max(0.0, min(1.0, feat.has_lighting_ratio))
            dead_end = max(0.0, min(1.0, feat.dead_end_density))
            narrow = max(0.0, min(1.0, 1.0 - (feat.estimated_width_m / 12.0)))
            scores[feat.h3_index] = round(0.4 * unlit + 0.35 * dead_end + 0.25 * narrow, 4)
        return scores

    @staticmethod
    def combine_scores(
        structural: float,
        dynamic: float,
        dynamic_weight: float = 0.4,
    ) -> float:
        w = max(0.0, min(1.0, dynamic_weight))
        combined = (1.0 - w) * structural + w * dynamic
        return round(max(0.0, min(1.0, combined)), 4)
