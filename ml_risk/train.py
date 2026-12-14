import argparse
import json
import logging
import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from tensorflow import keras

from ml_risk.datasets import FeatureScaler, spatial_train_val_split
from ml_risk.features import RISK_FEATURE_COLUMNS
from ml_risk.tf_model import build_hex_risk_net, save_keras_model

logger = logging.getLogger(__name__)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_pred_clipped = np.clip(y_pred, 0.0, 1.0)
    y_bin = (y_true >= 0.45).astype(int)
    auc = float(roc_auc_score(y_bin, y_pred_clipped)) if len(np.unique(y_bin)) > 1 else 0.5
    brier = float(brier_score_loss(y_bin, y_pred_clipped)) if len(np.unique(y_bin)) > 1 else 0.0
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred_clipped)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred_clipped)), 4),
        "roc_auc": round(auc, 4),
        "brier": round(brier, 4),
    }


def _fit_tree_regressor(
    x_train: np.ndarray,
    y_train: np.ndarray,
    seed: int,
) -> tuple[str, Any]:
    try:
        import lightgbm as lgb

        gbm = lgb.LGBMRegressor(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.85,
            subsample=0.85,
            random_state=seed,
            verbose=-1,
        )
        gbm.fit(x_train, y_train)
        return "lightgbm", gbm
    except (ImportError, OSError) as exc:
        logger.warning("LightGBM unavailable (%s); using HistGradientBoosting fallback.", exc)
        hgb = HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            random_state=seed,
        )
        hgb.fit(x_train, y_train)
        return "hist_gradient_boosting", hgb


def _extract_feature_importances(
    tree_backend: str,
    model: Any,
    feature_cols: list[str],
) -> dict[str, float]:
    if tree_backend == "lightgbm":
        raw = model.booster_.feature_importance(importance_type="gain").astype(float)
    else:
        return {}
    total = float(raw.sum()) or 1.0
    pairs = sorted(
        (
            (col, round(float(val) * 100.0 / total, 2))
            for col, val in zip(feature_cols, raw, strict=True)
        ),
        key=lambda item: item[1],
        reverse=True,
    )
    return dict(pairs)


def _evaluate_leave_one_region_out(
    gold_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    learning_rate: float,
    batch_size: int,
    seed: int,
) -> dict[str, dict[str, Any]]:
    if "region" not in gold_df.columns or gold_df["region"].nunique() < 2:
        return {}

    results: dict[str, dict[str, Any]] = {}
    for unseen_region in sorted(gold_df["region"].unique()):
        tr_df = gold_df[gold_df["region"] != unseen_region]
        te_df = gold_df[gold_df["region"] == unseen_region]
        if len(tr_df) < 20 or len(te_df) < 10:
            continue

        x_tr = tr_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
        y_tr = tr_df["risk_label"].to_numpy(dtype=np.float32)
        x_te = te_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
        y_te = te_df["risk_label"].to_numpy(dtype=np.float32)

        scaler = FeatureScaler.fit(x_tr, feature_cols)
        x_tr_s = scaler.transform(x_tr)
        x_te_s = scaler.transform(x_te)

        _, tree_m = _fit_tree_regressor(x_tr, y_tr, seed=seed)
        t_pred = np.clip(tree_m.predict(x_te), 0.0, 1.0)

        k_model = build_hex_risk_net(input_dim=len(feature_cols), hidden_dim=128, dropout=0.15)
        k_model.compile(
            optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
            loss=keras.losses.Huber(delta=0.05),
        )
        k_model.fit(
            x_tr_s,
            y_tr,
            epochs=18,
            batch_size=min(batch_size, max(1, len(x_tr_s))),
            verbose=0,
        )
        nn_pred = np.clip(k_model.predict(x_te_s, batch_size=512, verbose=0).reshape(-1), 0.0, 1.0)
        ens_pred = np.clip(0.55 * t_pred + 0.45 * nn_pred, 0.0, 1.0)

        t_m = _compute_metrics(y_te, t_pred)
        n_m = _compute_metrics(y_te, nn_pred)
        e_m = _compute_metrics(y_te, ens_pred)
        label_src = (
            str(te_df["label_source"].iloc[0])
            if "label_source" in te_df.columns
            else "unknown"
        )
        results[str(unseen_region)] = {
            "val_rows": int(len(te_df)),
            "label_source": label_src,
            "tree_roc_auc": t_m["roc_auc"],
            "nn_roc_auc": n_m["roc_auc"],
            "ensemble_roc_auc": e_m["roc_auc"],
            "nn_rmse": n_m["rmse"],
            "ensemble_rmse": e_m["rmse"],
            "ensemble_mae": e_m["mae"],
        }
    return results


def _write_tensorboard_report(
    tb_run_dir: Path,
    metrics: dict[str, Any],
) -> None:
    report_dir = tb_run_dir / "report"
    writer = tf.summary.create_file_writer(str(report_dir))
    tree_m = metrics["tree_metrics"]
    nn_m = metrics["nn_metrics"]
    ens_m = metrics["ensemble_metrics"]

    md_table = (
        "### HexRoute Model A — Spatial Evaluation Report\n\n"
        f"- **Tree Backend:** `{metrics['tree_backend']}` | **TF Devices:** `{metrics['device']}`\n"
        f"- **Rows:** train=`{metrics['train_rows']}`, val=`{metrics['val_rows']}`\n\n"
        "| Model | RMSE | MAE | ROC-AUC | Brier |\n"
        "| :--- | :---: | :---: | :---: | :---: |\n"
        f"| Tree ({metrics['tree_backend']}) | {tree_m['rmse']} | {tree_m['mae']} "
        f"| {tree_m['roc_auc']} | {tree_m['brier']} |\n"
        f"| Keras HexRiskNet | {nn_m['rmse']} | {nn_m['mae']} "
        f"| {nn_m['roc_auc']} | {nn_m['brier']} |\n"
        f"| Hybrid Ensemble | {ens_m['rmse']} | {ens_m['mae']} "
        f"| {ens_m['roc_auc']} | {ens_m['brier']} |\n"
    )
    with writer.as_default():
        for name, m in (("tree", tree_m), ("keras_nn", nn_m), ("ensemble", ens_m)):
            tf.summary.scalar(f"comparison/{name}_rmse", m["rmse"], step=0)
            tf.summary.scalar(f"comparison/{name}_mae", m["mae"], step=0)
            tf.summary.scalar(f"comparison/{name}_roc_auc", m["roc_auc"], step=0)
            tf.summary.scalar(f"comparison/{name}_brier", m["brier"], step=0)
        tf.summary.text("model_a_benchmark_report", md_table, step=0)
    writer.flush()


def generate_synthetic_risk_dataset(n_cells: int = 120, seed: int = 42) -> pd.DataFrame:
    """Generate leak-free location-agnostic synthetic H3 dataset for offline tests/warm-up."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for idx in range(n_cells):
        block = f"8628308{idx % 6}fffffff"
        cell = f"892830828{idx:04x}fff"
        lighting = float(rng.uniform(0.0, 1.0))
        dead_end = float(rng.uniform(0.0, 0.8))
        width = float(rng.uniform(3.0, 12.0))
        unpaved = float(rng.choice([0.0, 0.3, 1.0], p=[0.7, 0.2, 0.1]))
        road_rank = float(rng.uniform(0.1, 1.0))
        building_density = float(rng.uniform(0.0, 1.0))
        for hour in (2, 10, 16, 22):
            angle = 2.0 * np.pi * (hour / 24.0)
            is_night = 1.0 if (hour >= 20 or hour <= 5) else 0.0
            weather = float(rng.uniform(0.0, 0.5))
            latent_risk = (
                0.28 * (1.0 - lighting) * (0.4 + 0.6 * is_night)
                + 0.24 * dead_end
                + 0.18 * max(0.0, 1.0 - width / 12.0)
                + 0.15 * unpaved
                + 0.15 * weather
            )
            label = float(np.clip(latent_risk + rng.normal(0.0, 0.05), 0.0, 1.0))
            rows.append(
                {
                    "h3_index": cell,
                    "spatial_block_h3_res6": block,
                    "region": f"region_{idx % 3}",
                    "time_bucket": hour,
                    "road_class_rank": road_rank,
                    "lane_count": float(rng.choice([1.0, 2.0, 3.0])),
                    "estimated_width_m": width,
                    "has_lighting_ratio": lighting,
                    "dead_end_density": dead_end,
                    "intersection_degree": float(rng.uniform(1.0, 4.0)),
                    "speed_limit_kmh": float(rng.choice([30.0, 40.0, 60.0, 80.0])),
                    "sidewalk_ratio": float(rng.uniform(0.0, 1.0)),
                    "building_density": building_density,
                    "unpaved_ratio": unpaved,
                    "oneway_ratio": float(rng.uniform(0.0, 1.0)),
                    "terrain_slope_proxy": float(rng.uniform(0.0, 0.5)),
                    "nbr_avg_lighting_ratio": lighting,
                    "nbr_avg_dead_end_density": dead_end,
                    "nbr_avg_road_class_rank": road_rank,
                    "nbr_avg_unpaved_ratio": unpaved,
                    "hour_sin": float(np.sin(angle)),
                    "hour_cos": float(np.cos(angle)),
                    "is_night": is_night,
                    "weather_risk_factor": weather,
                    "risk_label": round(label, 4),
                    "high_risk_label": int(label >= 0.45),
                }
            )
    return pd.DataFrame(rows)


def train_risk_models(
    gold_df: pd.DataFrame,
    output_dir: str | Path = "models",
    *,
    tensorboard_dir: str | Path = "logs/tensorboard",
    epochs: int = 40,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    run_cross_city: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Train Model A1 (LightGBM / HGB) and Model A2 (Keras HexRiskNet) with TensorBoard."""
    keras.utils.set_random_seed(seed)
    np.random.seed(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tb_run_dir = Path(tensorboard_dir) / f"model_a_{run_stamp}"
    tb_run_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df = spatial_train_val_split(gold_df)
    feature_cols = list(RISK_FEATURE_COLUMNS)

    x_train = train_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_train = train_df["risk_label"].to_numpy(dtype=np.float32)
    x_val = val_df[feature_cols].fillna(0.0).to_numpy(dtype=np.float32)
    y_val = val_df["risk_label"].to_numpy(dtype=np.float32)

    scaler = FeatureScaler.fit(x_train, feature_cols)
    scaler.save(out_dir / "feature_scaler.json")
    x_train_scaled = scaler.transform(x_train)
    x_val_scaled = scaler.transform(x_val)

    # Model A1: Native LightGBM (with HistGradientBoosting fallback)
    tree_backend, tree_model = _fit_tree_regressor(x_train, y_train, seed=seed)
    if tree_backend == "lightgbm":
        tree_model.booster_.save_model(str(out_dir / "model_a_lgbm.txt"))
    else:
        with (out_dir / "model_a_hgb.pkl").open("wb") as fp:
            pickle.dump(tree_model, fp)
    tree_preds = np.clip(tree_model.predict(x_val), 0.0, 1.0)
    feat_importances = _extract_feature_importances(tree_backend, tree_model, feature_cols)

    # Model A2: TensorFlow / Keras HexRiskNet with TensorBoard callbacks
    gpus = tf.config.list_physical_devices("GPU")
    device_desc = gpus[0].name if gpus else "CPU"

    keras_model = build_hex_risk_net(input_dim=len(feature_cols), hidden_dim=128, dropout=0.15)
    keras_model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss=keras.losses.Huber(delta=0.05),
        metrics=[
            keras.metrics.RootMeanSquaredError(name="rmse"),
            keras.metrics.MeanAbsoluteError(name="mae"),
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
            patience=8,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-5,
        ),
    ]

    history = keras_model.fit(
        x_train_scaled,
        y_train,
        validation_data=(x_val_scaled, y_val),
        epochs=epochs,
        batch_size=min(batch_size, max(1, len(x_train_scaled))),
        callbacks=callbacks,
        verbose=0,
    )

    nn_preds = np.clip(
        keras_model.predict(x_val_scaled, batch_size=512, verbose=0).reshape(-1),
        0.0,
        1.0,
    )
    save_keras_model(keras_model, out_dir / "model_a_keras.keras")

    ensemble_preds = np.clip(0.55 * tree_preds + 0.45 * nn_preds, 0.0, 1.0)

    cross_city_metrics = (
        _evaluate_leave_one_region_out(
            gold_df,
            feature_cols,
            learning_rate=learning_rate,
            batch_size=batch_size,
            seed=seed,
        )
        if run_cross_city
        else {}
    )

    history_clean = {
        k: [round(float(v), 5) for v in vals]
        for k, vals in history.history.items()
        if k in {"loss", "val_loss", "rmse", "val_rmse", "mae", "val_mae"}
    }

    metrics = {
        "framework": f"tensorflow-{tf.__version__}/keras-{keras.__version__}",
        "tree_backend": tree_backend,
        "device": device_desc,
        "epochs_trained": len(history.history.get("loss", [])),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "tree_metrics": _compute_metrics(y_val, tree_preds),
        "nn_metrics": _compute_metrics(y_val, nn_preds),
        "ensemble_metrics": _compute_metrics(y_val, ensemble_preds),
        "cross_city_val_metrics": cross_city_metrics,
        "feature_importances_pct": feat_importances,
        "history": history_clean,
        "tensorboard_log_dir": str(tb_run_dir),
    }
    _write_tensorboard_report(tb_run_dir, metrics)
    (out_dir / "model_a_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Model A (LightGBM + Keras HexRiskNet)")
    parser.add_argument(
        "--gold-path", default=None, help="Path to gold_risk_training_features.parquet"
    )
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--tensorboard-dir", default="logs/tensorboard")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    if args.gold_path and Path(args.gold_path).exists():
        df = pd.read_parquet(args.gold_path)
    else:
        df = generate_synthetic_risk_dataset()

    metrics = train_risk_models(
        gold_df=df,
        output_dir=args.output_dir,
        tensorboard_dir=args.tensorboard_dir,
        epochs=args.epochs,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
