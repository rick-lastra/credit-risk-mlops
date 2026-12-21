"""Evaluación final en Test (20%), threshold tuning y empaquetado en artifacts/.

Evalúa el modelo ganador una sola vez sobre el conjunto de Test reservado:
1. Calcula ROC-AUC, PR-AUC, Precision, Recall y F1-Score con umbral 0.50.
2. Recorre umbrales (por defecto 0.10 a 0.90) y selecciona el umbral óptimo
   (maximizando F1-Score o el criterio configurado en configs/config.yaml).
3. Genera y sube a MLflow (en el run_id del ganador):
   - Matriz de confusión (umbral 0.50 y óptimo)
   - Curva ROC
   - Curva Precision-Recall
   - Curva de ajuste de umbral (Precision / Recall / F1)
4. Guarda localmente en ``artifacts/`` (ignorado en Git) el paquete para FastAPI:
   - ``artifacts/best_model.joblib``
   - ``artifacts/model_metadata.json``

Uso:
    python -m src.models.evaluate --source parquet
    python -m src.models.evaluate --source parquet --from-mlflow
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_project_path
from src.features.preprocessing import ID_COL, TARGET_COL
from src.models.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix_dict,
    find_optimal_threshold,
    save_confusion_matrix_plot,
)
from src.models.train import load_dataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def save_roc_curve_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Path,
    title: str = "ROC Curve",
) -> Path:
    """Guarda la curva ROC como PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax, name="Model")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path


def save_pr_curve_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    output_path: Path,
    title: str = "Precision-Recall Curve",
) -> Path:
    """Guarda la curva Precision-Recall como PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    PrecisionRecallDisplay.from_predictions(y_true, y_proba, ax=ax, name="Model")
    baseline = float(np.mean(y_true))
    ax.axhline(baseline, color="k", linestyle="--", linewidth=1, label=f"Baseline ({baseline:.3f})")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path


def save_threshold_curve_plot(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    optimal_threshold: float,
    output_path: Path,
    grid_start: float = 0.10,
    grid_stop: float = 0.90,
    grid_num: int = 81,
    title: str = "Threshold Tuning (Test)",
) -> Path:
    """Guarda la evolución de Precision, Recall y F1 a lo largo del barrido de umbrales."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    thresholds = np.linspace(grid_start, grid_stop, grid_num)
    precisions, recalls, f1s = [], [], []
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        precisions.append(precision_score(y_true, y_pred, zero_division=0))
        recalls.append(recall_score(y_true, y_pred, zero_division=0))
        f1s.append(f1_score(y_true, y_pred, zero_division=0))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(thresholds, precisions, label="Precision", linewidth=1.8)
    ax.plot(thresholds, recalls, label="Recall", linewidth=1.8)
    ax.plot(thresholds, f1s, label="F1-Score", linewidth=2.2)
    ax.axvline(optimal_threshold, color="red", linestyle="--", linewidth=1.3, label=f"Óptimo ({optimal_threshold:.3f})")
    ax.axvline(0.50, color="gray", linestyle=":", linewidth=1.2, label="Default (0.500)")
    ax.set(xlabel="Umbral de decisión", ylabel="Score", title=title)
    ax.set_xlim(grid_start, grid_stop)
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=130)
    plt.close(fig)
    return output_path


def evaluate_winner(
    source: str = "parquet",
    config_path: str | None = None,
    from_mlflow: bool = False,
    grid_start: float = 0.10,
    grid_stop: float = 0.90,
    grid_num: int = 81,
    artifacts_dir: str = "artifacts",
) -> dict[str, Any]:
    """Ejecuta la evaluación final sobre Test y guarda el paquete en artifacts/."""
    config = load_config(config_path)
    random_state = int(config["random_state"])
    test_size = float(config["test_size"])
    id_col = config.get("id_col", ID_COL)
    target_col = config.get("target_col", TARGET_COL)
    threshold_metric = config["metrics"]["threshold_metric"]
    min_recall = float(config["metrics"].get("min_recall", 0.60))
    default_thr = float(config["metrics"].get("default_threshold", 0.50))

    mlflow_uri = config["mlflow_tracking_uri"]
    experiment_name = config["experiment_name"]
    mlflow.set_tracking_uri(mlflow_uri)

    # 1. Leer metadatos del modelo ganador (generados por src/models/train.py)
    train_meta_path = resolve_project_path(config["paths"]["metadata_file"])
    if not train_meta_path.exists():
        raise FileNotFoundError(
            f"No se encontró {train_meta_path}. Ejecuta primero: python -m src.models.train"
        )
    train_meta: dict[str, Any] = json.loads(train_meta_path.read_text(encoding="utf-8"))
    model_name = train_meta["model_name"]
    run_id = train_meta["mlflow_run_id"]
    version = train_meta.get("version", datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S"))

    # 2. Cargar el Pipeline ganador
    if from_mlflow:
        model_uri = f"runs:/{run_id}/model"
        logger.info("Cargando modelo ganador desde MLflow: %s", model_uri)
        pipeline = mlflow.sklearn.load_model(model_uri)
    else:
        local_model_path = resolve_project_path(config["paths"]["best_model_file"])
        logger.info("Cargando modelo ganador local: %s", local_model_path)
        pipeline = joblib.load(local_model_path)

    # 3. Reconstruir exactamente el split estratificado Train/Test (80/20, seed=42)
    df = load_dataset(source=source, config=config)
    feature_cols: list[str] = train_meta.get(
        "feature_columns",
        [c for c in df.columns if c not in {id_col, target_col}],
    )
    X = df[feature_cols].copy()
    y = df[target_col].astype(int).to_numpy()

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    logger.info(
        "Evaluando '%s' (run_id=%s) en Test retenido: %d filas (positivos=%.2f%%)",
        model_name,
        run_id,
        len(X_test),
        y_test.mean() * 100,
    )

    # 4. Predecir probabilidades una sola vez en Test
    test_proba = pipeline.predict_proba(X_test)[:, 1]

    # Métricas con umbral por defecto (0.50)
    metrics_default = compute_classification_metrics(y_test, test_proba, threshold=default_thr)
    cm_default = compute_confusion_matrix_dict(y_test, test_proba, threshold=default_thr)

    # Barrido de umbrales (0.10 a 0.90) y selección óptima
    optimal_thr, optimal_score = find_optimal_threshold(
        y_true=y_test,
        y_proba=test_proba,
        metric=threshold_metric,
        min_recall=min_recall,
        grid_start=grid_start,
        grid_stop=grid_stop,
        grid_num=grid_num,
    )
    metrics_opt = compute_classification_metrics(y_test, test_proba, threshold=optimal_thr)
    cm_opt = compute_confusion_matrix_dict(y_test, test_proba, threshold=optimal_thr)

    # 5. Generar gráficas y subirlas a MLflow (en el run del ganador)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        cm_def_path = save_confusion_matrix_plot(
            y_test, test_proba, default_thr,
            tmp / "confusion_matrix_test_default.png",
            title=f"{model_name} (Test default)",
        )
        cm_opt_path = save_confusion_matrix_plot(
            y_test, test_proba, optimal_thr,
            tmp / "confusion_matrix_test_opt.png",
            title=f"{model_name} (Test optimal)",
        )
        roc_path = save_roc_curve_plot(
            y_test, test_proba,
            tmp / "roc_curve_test.png",
            title=f"ROC Curve - {model_name} (Test)",
        )
        pr_path = save_pr_curve_plot(
            y_test, test_proba,
            tmp / "pr_curve_test.png",
            title=f"PR Curve - {model_name} (Test)",
        )
        thr_path = save_threshold_curve_plot(
            y_test, test_proba, optimal_thr,
            tmp / "threshold_tuning_test.png",
            grid_start=grid_start,
            grid_stop=grid_stop,
            grid_num=grid_num,
            title=f"Threshold Tuning - {model_name} (Test)",
        )

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(
                {
                    "eval_default_roc_auc": metrics_default["roc_auc"],
                    "eval_default_pr_auc": metrics_default["pr_auc"],
                    "eval_default_precision": metrics_default["precision"],
                    "eval_default_recall": metrics_default["recall"],
                    "eval_default_f1": metrics_default["f1"],
                    "eval_optimal_threshold": optimal_thr,
                    "eval_optimal_score": round(optimal_score, 5),
                    "eval_opt_precision": metrics_opt["precision"],
                    "eval_opt_recall": metrics_opt["recall"],
                    "eval_opt_f1": metrics_opt["f1"],
                }
            )
            mlflow.log_artifact(str(cm_def_path), artifact_path="evaluation")
            mlflow.log_artifact(str(cm_opt_path), artifact_path="evaluation")
            mlflow.log_artifact(str(roc_path), artifact_path="evaluation")
            mlflow.log_artifact(str(pr_path), artifact_path="evaluation")
            mlflow.log_artifact(str(thr_path), artifact_path="evaluation")

    # 6. Guardar paquete local para FastAPI en artifacts/ (ignorado en Git)
    out_dir = resolve_project_path(artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_model_path = out_dir / "best_model.joblib"
    out_meta_path = out_dir / "model_metadata.json"

    joblib.dump(pipeline, out_model_path)

    package_metadata: dict[str, Any] = {
        "model_name": model_name,
        "version": version,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "mlflow_tracking_uri": mlflow_uri,
        "mlflow_experiment_name": experiment_name,
        "mlflow_run_id": run_id,
        "threshold_metric": threshold_metric,
        "default_threshold": default_thr,
        "optimal_threshold": optimal_thr,
        "oof_threshold_from_train": train_meta.get("optimal_threshold"),
        "expected_columns": feature_cols,
        "n_features": len(feature_cols),
        "test_set_size": int(len(X_test)),
        "test_positive_rate": round(float(y_test.mean()), 5),
        "test_metrics_default_0_50": metrics_default,
        "test_confusion_matrix_default": cm_default,
        "test_metrics_optimal_threshold": metrics_opt,
        "test_confusion_matrix_optimal": cm_opt,
    }
    out_meta_path.write_text(json.dumps(package_metadata, indent=2), encoding="utf-8")

    # 7. Resumen legible en consola
    print(f"\n=== Evaluación final en Test: {model_name} (run_id={run_id}) ===")
    print(
        f"Umbral default ({default_thr:.2f}) | "
        f"ROC-AUC={metrics_default['roc_auc']:.4f} | PR-AUC={metrics_default['pr_auc']:.4f} | "
        f"P={metrics_default['precision']:.4f} | R={metrics_default['recall']:.4f} | "
        f"F1={metrics_default['f1']:.4f} | CM={cm_default}"
    )
    print(
        f"Umbral óptimo  ({optimal_thr:.3f}) | "
        f"ROC-AUC={metrics_opt['roc_auc']:.4f} | PR-AUC={metrics_opt['pr_auc']:.4f} | "
        f"P={metrics_opt['precision']:.4f} | R={metrics_opt['recall']:.4f} | "
        f"F1={metrics_opt['f1']:.4f} | CM={cm_opt}"
    )
    print(f"Paquete FastAPI guardado en: {out_model_path} y {out_meta_path}")
    return package_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa el modelo ganador en Test, ajusta el umbral y guarda artifacts/."
    )
    parser.add_argument("--source", choices=["parquet", "db"], default="parquet")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument(
        "--from-mlflow",
        action="store_true",
        help="Carga el modelo ganador directamente desde MLflow en vez del joblib local.",
    )
    parser.add_argument("--grid-start", type=float, default=0.10)
    parser.add_argument("--grid-stop", type=float, default=0.90)
    parser.add_argument("--grid-num", type=int, default=81)
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_winner(
        source=args.source,
        config_path=args.config,
        from_mlflow=args.from_mlflow,
        grid_start=args.grid_start,
        grid_stop=args.grid_stop,
        grid_num=args.grid_num,
        artifacts_dir=args.artifacts_dir,
    )
