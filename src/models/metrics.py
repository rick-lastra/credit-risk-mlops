"""Métricas, ajuste de umbral OOF y utilidades gráficas (Fase 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Calcula métricas estándar de clasificación binaria desbalanceada."""
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def compute_confusion_matrix_dict(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> dict[str, int]:
    """Devuelve tn, fp, fn, tp como enteros JSON-serializables."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def find_optimal_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric: str = "f1",
    min_recall: float = 0.60,
    grid_start: float = 0.05,
    grid_stop: float = 0.95,
    grid_num: int = 181,
) -> tuple[float, float]:
    """Encuentra el umbral óptimo sobre probabilidades out-of-fold (OOF).

    Soporta:
    - ``f1``: maximiza F1-Score.
    - ``youden``: maximiza índice de Youden (TPR - FPR).
    - ``recall_constrained``: maximiza Precision sujeto a Recall >= ``min_recall``.
    """
    thresholds = np.linspace(grid_start, grid_stop, grid_num)
    best_threshold = 0.50
    best_score = -1.0

    if metric == "youden":
        fpr, tpr, roc_thr = roc_curve(y_true, y_proba)
        youden = tpr - fpr
        idx = int(np.argmax(youden))
        return float(np.clip(roc_thr[idx], grid_start, grid_stop)), float(youden[idx])

    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        if metric == "f1":
            score = float(f1_score(y_true, y_pred, zero_division=0))
        elif metric == "recall_constrained":
            rec = float(recall_score(y_true, y_pred, zero_division=0))
            if rec < min_recall:
                continue
            score = float(precision_score(y_true, y_pred, zero_division=0))
        else:
            raise ValueError(f"Métrica de umbral no soportada: {metric}")

        if score > best_score:
            best_score = score
            best_threshold = float(thr)

    return round(best_threshold, 4), float(max(best_score, 0.0))


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
    output_path: Path,
    title: str = "Confusion Matrix",
) -> Path:
    """Guarda la matriz de confusión como PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Pred 0 (No Default)", "Pred 1 (Default)"],
        yticklabels=["True 0 (No Default)", "True 1 (Default)"],
        ylabel="Etiqueta real",
        xlabel="Predicción",
        title=f"{title} (thr={threshold:.3f})",
    )
    thresh_color = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}",
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh_color else "black",
                fontsize=11,
                fontweight="bold",
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path


def save_roc_pr_curves_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Path,
    title: str = "ROC & PR Curves",
) -> Path:
    """Guarda curvas ROC y Precision-Recall en una misma figura PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=axes[0], name="Model")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    axes[0].set_title(f"ROC Curve - {title}")
    axes[0].legend(loc="lower right")

    PrecisionRecallDisplay.from_predictions(y_true, y_proba, ax=axes[1], name="Model")
    axes[1].set_title(f"PR Curve - {title}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path
