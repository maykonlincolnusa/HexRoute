import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_BG_OUTER = "#0d1117"
_BG_PANEL = "#161b22"
_GRID_COLOR = "#30363d"
_TEXT_MAIN = "#e6edf3"
_TEXT_MUTED = "#8b949e"
_TEAL = "#2dd4bf"
_BLUE = "#38bdf8"
_AMBER = "#fbbf24"
_CORAL = "#fb7185"


def _style_axis(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(_BG_PANEL)
    ax.set_title(title, color=_TEXT_MAIN, fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=_TEXT_MUTED, labelsize=9)
    ax.grid(True, linestyle="--", linewidth=0.6, color=_GRID_COLOR, alpha=0.75)
    for spine in ax.spines.values():
        spine.set_color(_GRID_COLOR)


def render_model_a_chart(metrics_a: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), facecolor=_BG_OUTER)
    fig.suptitle(
        "HexRoute Model A — Spatio-Temporal Risk Prediction (Spatial GroupKFold, Leak-Free)",
        color=_TEXT_MAIN,
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: Keras HexRiskNet Training Curves
    ax = axes[0]
    _style_axis(ax, "Keras HexRiskNet Training Curves")
    hist = metrics_a.get("history", {})
    epochs = np.arange(1, len(hist.get("loss", [])) + 1)
    if len(epochs) > 0:
        ax.plot(epochs, hist.get("rmse", []), color=_BLUE, lw=2.2, label="Train RMSE")
        ax.plot(epochs, hist.get("val_rmse", []), color=_TEAL, lw=2.2, label="Val RMSE")
        ax.plot(
            epochs,
            hist.get("val_loss", []),
            color=_AMBER,
            lw=1.8,
            linestyle="--",
            label="Val Huber Loss",
        )
        ax.legend(facecolor=_BG_PANEL, edgecolor=_GRID_COLOR, labelcolor=_TEXT_MAIN, fontsize=8.5)
    ax.set_xlabel("Epoch", color=_TEXT_MUTED, fontsize=9)
    ax.set_ylabel("Error / Loss", color=_TEXT_MUTED, fontsize=9)

    # Panel 2: Model Comparison (Tree vs Keras vs Ensemble)
    ax = axes[1]
    _style_axis(ax, f"Spatial Validation ({metrics_a.get('tree_backend', 'Tree')} vs Keras)")
    tree_lbl = "LightGBM" if metrics_a.get("tree_backend") == "lightgbm" else "GBDT Tree"
    models = [tree_lbl, "Keras HexRiskNet", "Hybrid Ensemble"]
    t_m = metrics_a["tree_metrics"]
    n_m = metrics_a["nn_metrics"]
    e_m = metrics_a["ensemble_metrics"]
    aucs = [t_m["roc_auc"], n_m["roc_auc"], e_m["roc_auc"]]
    rmses = [t_m["rmse"], n_m["rmse"], e_m["rmse"]]

    x = np.arange(len(models))
    width = 0.35
    b1 = ax.bar(x - width / 2, aucs, width, color=_TEAL, label="ROC-AUC (higher better)")
    b2 = ax.bar(x + width / 2, rmses, width, color=_CORAL, label="RMSE (lower better)")
    for bar in [*b1, *b2]:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.02,
            f"{h:.3f}",
            ha="center",
            va="bottom",
            color=_TEXT_MAIN,
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(models, color=_TEXT_MAIN, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.legend(facecolor=_BG_PANEL, edgecolor=_GRID_COLOR, labelcolor=_TEXT_MAIN, fontsize=8.5)

    # Panel 3: Top 10 Feature Importances
    ax = axes[2]
    _style_axis(ax, "Top 10 Location-Agnostic Features (Gain %)")
    fi: dict[str, float] = metrics_a.get("feature_importances_pct", {})
    if fi:
        top = list(fi.items())[:10][::-1]
        names = [k for k, _ in top]
        vals = [v for _, v in top]
        bars = ax.barh(names, vals, color=_BLUE)
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%",
                va="center",
                color=_TEXT_MAIN,
                fontsize=8,
            )
        ax.set_xlim(0, max(vals) * 1.22 if vals else 10)
    ax.set_xlabel("Relative Gain (%)", color=_TEXT_MUTED, fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=_BG_OUTER)
    plt.close(fig)


def render_model_b_chart(metrics_b: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), facecolor=_BG_OUTER)
    fig.suptitle(
        "HexRoute Model B — Wrong-Way GPS Sequence Detector (Keras Conv1D + BiGRU)",
        color=_TEXT_MAIN,
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: Training Loss & AUC
    ax = axes[0]
    _style_axis(ax, "Training & Validation Convergence")
    hist = metrics_b.get("history", {})
    epochs = np.arange(1, len(hist.get("loss", [])) + 1)
    if len(epochs) > 0:
        ax.plot(epochs, hist.get("loss", []), color=_CORAL, lw=2.0, label="Train Loss")
        ax.plot(epochs, hist.get("val_loss", []), color=_AMBER, lw=2.0, label="Val Loss")
        ax.plot(epochs, hist.get("val_auc", []), color=_TEAL, lw=2.2, label="Val ROC-AUC")
        ax.legend(facecolor=_BG_PANEL, edgecolor=_GRID_COLOR, labelcolor=_TEXT_MAIN, fontsize=8.5)
    ax.set_xlabel("Epoch", color=_TEXT_MUTED, fontsize=9)

    # Panel 2: ROC Curve
    ax = axes[1]
    _style_axis(ax, f"Validation ROC Curve (AUC = {metrics_b['roc_auc']:.4f})")
    roc = metrics_b.get("roc_curve", {"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]})
    fpr = roc["fpr"]
    tpr = roc["tpr"]
    ax.plot(fpr, tpr, color=_TEAL, lw=2.5, label=f"WrongWaySeqNet (AUC={metrics_b['roc_auc']:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.18, color=_TEAL)
    ax.plot([0, 1], [0, 1], linestyle="--", color=_TEXT_MUTED, lw=1.2, label="Random")
    ax.set_xlabel("False Positive Rate", color=_TEXT_MUTED, fontsize=9)
    ax.set_ylabel("True Positive Rate", color=_TEXT_MUTED, fontsize=9)
    ax.legend(facecolor=_BG_PANEL, edgecolor=_GRID_COLOR, labelcolor=_TEXT_MAIN, fontsize=8.5)

    # Panel 3: Confusion Matrix
    ax = axes[2]
    _style_axis(ax, f"Confusion Matrix (F1 = {metrics_b['f1']:.4f}, n = {metrics_b['val_rows']})")
    ax.grid(False)
    cm_dict = metrics_b.get("confusion_matrix", {"tn": 0, "fp": 0, "fn": 0, "tp": 0})
    mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
    ax.imshow(mat, cmap="PuBu", aspect="auto")
    labels = [["TN", "FP"], ["FN", "TP"]]
    max_val = max(1, int(mat.max()))
    for i in range(2):
        for j in range(2):
            val = int(mat[i, j])
            txt_color = "#ffffff" if val > max_val * 0.45 else "#0d1117"
            ax.text(
                j,
                i,
                f"{labels[i][j]}\n{val}",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=12,
                fontweight="bold",
            )
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Pred: Normal", "Pred: Wrong-Way"], color=_TEXT_MAIN, fontsize=9)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["True: Normal", "True: Wrong-Way"], color=_TEXT_MAIN, fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=_BG_OUTER)
    plt.close(fig)


def render_global_overview_chart(
    gold_df: pd.DataFrame,
    metrics_a: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 4.8), facecolor=_BG_OUTER)
    fig.suptitle(
        "HexRoute Global Generalization — Multi-City Gold Dataset & Zero-Shot Cross-City Eval",
        color=_TEXT_MAIN,
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )

    # Panel 1: H3 Cells & Gold Rows by Region
    ax = axes[0]
    _style_axis(ax, "Gold Dataset Scale by Region (Unique H3 res-9 Cells)")
    if not gold_df.empty and "region" in gold_df.columns:
        summary = (
            gold_df.groupby("region")
            .agg(h3_cells=("h3_index", "nunique"), avg_risk=("risk_label", "mean"))
            .sort_values("h3_cells", ascending=True)
        )
        bars = ax.barh(summary.index.tolist(), summary["h3_cells"].tolist(), color=_BLUE)
        for bar, (_, row) in zip(bars, summary.iterrows(), strict=True):
            w = bar.get_width()
            ax.text(
                w + 0.8,
                bar.get_y() + bar.get_height() / 2,
                f"{int(w)} hexes (mean risk={row['avg_risk']:.2f})",
                va="center",
                color=_TEXT_MAIN,
                fontsize=8.5,
            )
        ax.set_xlim(0, max(summary["h3_cells"]) * 1.48)
    ax.set_xlabel("Unique H3 Resolution-9 Hexagons", color=_TEXT_MUTED, fontsize=9)

    # Panel 2: Leave-One-City-Out Zero-Shot ROC-AUC
    ax = axes[1]
    _style_axis(ax, "Leave-One-City-Out Zero-Shot Generalization (ROC-AUC)")
    cc: dict[str, dict[str, Any]] = metrics_a.get("cross_city_val_metrics", {})
    if cc:
        cities = list(cc.keys())
        tree_aucs = [cc[c]["tree_roc_auc"] for c in cities]
        nn_aucs = [cc[c]["nn_roc_auc"] for c in cities]
        x = np.arange(len(cities))
        width = 0.36
        b1 = ax.bar(x - width / 2, tree_aucs, width, color=_AMBER, label="LightGBM (Unseen City)")
        b2 = ax.bar(
            x + width / 2, nn_aucs, width, color=_TEAL, label="Keras HexRiskNet (Unseen City)"
        )
        for bar in [*b1, *b2]:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                color=_TEXT_MAIN,
                fontsize=8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(cities, rotation=18, ha="right", color=_TEXT_MAIN, fontsize=8.5)
        ax.set_ylim(0, 1.20)
        ax.legend(
            facecolor=_BG_PANEL,
            edgecolor=_GRID_COLOR,
            labelcolor=_TEXT_MAIN,
            fontsize=8.5,
            loc="upper right",
            ncol=2,
        )

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, facecolor=_BG_OUTER)
    plt.close(fig)


def generate_all_reports(
    models_dir: str | Path = "models",
    gold_path: str | Path = "data/warehouse/gold/multi_region/gold_risk_training_features.parquet",
    assets_dir: str | Path = "docs/assets",
) -> list[Path]:
    m_dir = Path(models_dir)
    a_dir = Path(assets_dir)
    metrics_a = json.loads((m_dir / "model_a_metrics.json").read_text(encoding="utf-8"))
    metrics_b = json.loads((m_dir / "model_b_metrics.json").read_text(encoding="utf-8"))
    gold_df = pd.read_parquet(gold_path) if Path(gold_path).exists() else pd.DataFrame()

    p1 = a_dir / "model_a_benchmarks.png"
    p2 = a_dir / "model_b_wrong_way_eval.png"
    p3 = a_dir / "global_dataset_overview.png"

    render_model_a_chart(metrics_a, p1)
    render_model_b_chart(metrics_b, p2)
    render_global_overview_chart(gold_df, metrics_a, p3)
    return [p1, p2, p3]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HexRoute executive PNG benchmark charts")
    parser.add_argument("--models-dir", default="models")
    parser.add_argument(
        "--gold-path",
        default="data/warehouse/gold/multi_region/gold_risk_training_features.parquet",
    )
    parser.add_argument("--assets-dir", default="docs/assets")
    args = parser.parse_args()

    outputs = generate_all_reports(
        models_dir=args.models_dir,
        gold_path=args.gold_path,
        assets_dir=args.assets_dir,
    )
    print("Generated charts:", [str(p) for p in outputs])


if __name__ == "__main__":
    main()
