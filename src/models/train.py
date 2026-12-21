"""Pipeline reproducible de entrenamiento, validación cruzada y tracking MLflow.

Uso:
    python -m src.models.train --source parquet
    python -m src.models.train --source db --n-iter 8
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, resolve_project_path
from src.features.preprocessing import ID_COL, TARGET_COL, build_model_pipeline
from src.models.metrics import (
    compute_classification_metrics,
    compute_confusion_matrix_dict,
    find_optimal_threshold,
    save_confusion_matrix_plot,
    save_roc_pr_curves_plot,
)

warnings.filterwarnings("ignore", category=UserWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_dataset(source: str, config: dict[str, Any]) -> pd.DataFrame:
    """Carga el dataset desde Parquet o PostgreSQL reutilizando src/data/db.py."""
    if source == "parquet":
        data_path = resolve_project_path(config["paths"]["data_file"])
        logger.info("Cargando dataset desde Parquet: %s", data_path)
        return pd.read_parquet(data_path)
    if source == "db":
        from src.data.db import read_sql_file

        sql_path = resolve_project_path("sql/extract_features.sql")
        logger.info("Cargando dataset desde PostgreSQL usando: %s", sql_path)
        return read_sql_file(sql_path)
    raise ValueError(f"Fuente no válida: {source}. Usa 'db' o 'parquet'.")


def build_candidate_specs(
    config: dict[str, Any],
    scale_pos_weight: float,
    random_state: int,
) -> list[dict[str, Any]]:
    """Construye la especificación de los 4 modelos candidatos."""
    models_cfg = config["models"]

    specs: list[dict[str, Any]] = []

    if models_cfg["logistic_regression"].get("enabled", True):
        base = dict(models_cfg["logistic_regression"]["base_params"])
        base["random_state"] = random_state
        specs.append(
            {
                "name": "logistic_regression",
                "display_name": "LogisticRegression (baseline)",
                "estimator": LogisticRegression(**base),
                "scale_numeric": True,
                "use_random_search": False,
                "param_distributions": {},
            }
        )

    if models_cfg["hist_gradient_boosting"].get("enabled", True):
        base = dict(models_cfg["hist_gradient_boosting"]["base_params"])
        base["random_state"] = random_state
        specs.append(
            {
                "name": "hist_gradient_boosting",
                "display_name": "HistGradientBoostingClassifier",
                "estimator": HistGradientBoostingClassifier(**base),
                "scale_numeric": False,
                "use_random_search": False,
                "param_distributions": {},
            }
        )

    if models_cfg["xgboost"].get("enabled", True):
        base = dict(models_cfg["xgboost"]["base_params"])
        base["random_state"] = random_state
        base["scale_pos_weight"] = float(scale_pos_weight)
        grid = {
            f"model__{k}": v
            for k, v in models_cfg["xgboost"]["param_grid"].items()
        }
        specs.append(
            {
                "name": "xgboost",
                "display_name": "XGBClassifier",
                "estimator": XGBClassifier(**base),
                "scale_numeric": False,
                "use_random_search": True,
                "param_distributions": grid,
            }
        )

    if models_cfg["lightgbm"].get("enabled", True):
        base = dict(models_cfg["lightgbm"]["base_params"])
        base["random_state"] = random_state
        grid = {
            f"model__{k}": v
            for k, v in models_cfg["lightgbm"]["param_grid"].items()
        }
        specs.append(
            {
                "name": "lightgbm",
                "display_name": "LGBMClassifier",
                "estimator": LGBMClassifier(**base),
                "scale_numeric": False,
                "use_random_search": True,
                "param_distributions": grid,
            }
        )

    return specs


def _clean_params_for_mlflow(params: dict[str, Any]) -> dict[str, Any]:
    """Convierte valores de parámetros a tipos seguros para MLflow."""
    clean: dict[str, Any] = {}
    for k, v in params.items():
        short_key = k.replace("model__", "")
        if isinstance(v, (np.floating, np.integer)):
            clean[short_key] = v.item()
        elif isinstance(v, (int, float, str, bool)) or v is None:
            clean[short_key] = v
        else:
            clean[short_key] = str(v)
    return clean


def train_and_evaluate(
    source: str = "parquet",
    config_path: str | None = None,
    n_iter: int = 8,
) -> dict[str, Any]:
    """Ejecuta el pipeline completo de entrenamiento, CV, umbral y registro MLflow."""
    config = load_config(config_path)
    random_state = int(config["random_state"])
    test_size = float(config["test_size"])
    cv_folds = int(config["cv_folds"])
    id_col = config.get("id_col", ID_COL)
    target_col = config.get("target_col", TARGET_COL)

    metrics_cfg = config["metrics"]
    primary_metric = metrics_cfg["primary"]
    threshold_metric = metrics_cfg["threshold_metric"]
    min_recall = float(metrics_cfg.get("min_recall", 0.60))
    default_thr = float(metrics_cfg.get("default_threshold", 0.50))
    thr_grid = metrics_cfg["threshold_grid"]

    # 1. Cargar datos y hacer split estratificado
    df = load_dataset(source=source, config=config)
    feature_cols = [c for c in df.columns if c not in {id_col, target_col}]
    X = df[feature_cols].copy()
    y = df[target_col].astype(int).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    logger.info(
        "Dataset cargado: %d filas × %d features | Train=%d | Test=%d | "
        "Target positivo=%.2f%% | scale_pos_weight=%.2f",
        len(df),
        len(feature_cols),
        len(X_train),
        len(X_test),
        y.mean() * 100,
        scale_pos_weight,
    )

    # 2. Configurar MLflow
    mlflow_uri = config["mlflow_tracking_uri"]
    experiment_name = config["experiment_name"]
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name)
    logger.info("MLflow tracking: %s | experiment: %s", mlflow_uri, experiment_name)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
    }

    specs = build_candidate_specs(
        config=config,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )

    results: list[dict[str, Any]] = []
    best_entry: dict[str, Any] | None = None
    best_pipeline = None

    for spec in specs:
        model_name = spec["name"]
        logger.info("=== Evaluando modelo: %s ===", spec["display_name"])
        t0 = time.perf_counter()

        base_pipeline = build_model_pipeline(
            estimator=spec["estimator"],
            scale_numeric=spec["scale_numeric"],
            sparse_output=False,
        )

        tuned_params: dict[str, Any] = {}
        if spec["use_random_search"] and spec["param_distributions"]:
            scoring_refit = "average_precision" if primary_metric == "pr_auc" else "roc_auc"
            search = RandomizedSearchCV(
                estimator=base_pipeline,
                param_distributions=spec["param_distributions"],
                n_iter=n_iter,
                scoring=scoring_refit,
                cv=cv,
                refit=True,
                random_state=random_state,
                n_jobs=1,
                verbose=0,
            )
            search.fit(X_train, y_train)
            best_candidate = clone(search.best_estimator_)
            fitted_pipeline = search.best_estimator_
            tuned_params = _clean_params_for_mlflow(search.best_params_)
            logger.info("  Mejores params RandomizedSearchCV: %s", tuned_params)
        else:
            best_candidate = clone(base_pipeline)
            fitted_pipeline = clone(base_pipeline)
            fitted_pipeline.fit(X_train, y_train)
            tuned_params = _clean_params_for_mlflow(spec["estimator"].get_params())

        # Validación cruzada de una sola pasada: Train vs. Val + OOF para umbral
        metric_names = list(scoring.keys())
        train_fold_metrics: dict[str, list[float]] = {k: [] for k in metric_names}
        val_fold_metrics: dict[str, list[float]] = {k: [] for k in metric_names}
        oof_proba = np.zeros(len(X_train), dtype=np.float64)

        for train_idx, val_idx in cv.split(X_train, y_train):
            X_tr_fold = X_train.iloc[train_idx]
            y_tr_fold = y_train[train_idx]
            X_va_fold = X_train.iloc[val_idx]
            y_va_fold = y_train[val_idx]

            fold_model = clone(best_candidate)
            fold_model.fit(X_tr_fold, y_tr_fold)

            tr_proba = fold_model.predict_proba(X_tr_fold)[:, 1]
            va_proba = fold_model.predict_proba(X_va_fold)[:, 1]
            oof_proba[val_idx] = va_proba

            tr_m = compute_classification_metrics(y_tr_fold, tr_proba, threshold=default_thr)
            va_m = compute_classification_metrics(y_va_fold, va_proba, threshold=default_thr)
            for k in metric_names:
                train_fold_metrics[k].append(tr_m[k])
                val_fold_metrics[k].append(va_m[k])

        optimal_thr, oof_thr_score = find_optimal_threshold(
            y_true=y_train,
            y_proba=oof_proba,
            metric=threshold_metric,
            min_recall=min_recall,
            grid_start=float(thr_grid["start"]),
            grid_stop=float(thr_grid["stop"]),
            grid_num=int(thr_grid["num"]),
        )

        # Evaluación final en el Test set retenido (umbral 0.50 y óptimo)
        test_proba = fitted_pipeline.predict_proba(X_test)[:, 1]
        test_metrics_default = compute_classification_metrics(y_test, test_proba, threshold=default_thr)
        test_metrics_opt = compute_classification_metrics(y_test, test_proba, threshold=optimal_thr)
        test_cm_opt = compute_confusion_matrix_dict(y_test, test_proba, threshold=optimal_thr)

        train_time_sec = time.perf_counter() - t0

        # Agregar métricas CV (media, std) y gap train - val (overfitting)
        mlflow_metrics: dict[str, float] = {
            "train_time_sec": round(train_time_sec, 3),
            "optimal_threshold": optimal_thr,
            "oof_threshold_score": round(oof_thr_score, 5),
        }
        for metric_key in metric_names:
            tr_mean = float(np.mean(train_fold_metrics[metric_key]))
            tr_std = float(np.std(train_fold_metrics[metric_key]))
            va_mean = float(np.mean(val_fold_metrics[metric_key]))
            va_std = float(np.std(val_fold_metrics[metric_key]))
            mlflow_metrics[f"train_{metric_key}_mean"] = tr_mean
            mlflow_metrics[f"train_{metric_key}_std"] = tr_std
            mlflow_metrics[f"cv_{metric_key}_mean"] = va_mean
            mlflow_metrics[f"cv_{metric_key}_std"] = va_std
            mlflow_metrics[f"gap_{metric_key}"] = tr_mean - va_mean

        for k, v in test_metrics_default.items():
            mlflow_metrics[f"test_default_{k}"] = v
        for k, v in test_metrics_opt.items():
            mlflow_metrics[f"test_opt_{k}"] = v

        # Registrar en MLflow
        with mlflow.start_run(run_name=model_name) as run:
            mlflow.log_param("model_name", model_name)
            mlflow.log_param("data_source", source)
            mlflow.log_param("cv_folds", cv_folds)
            mlflow.log_param("test_size", test_size)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("primary_metric", primary_metric)
            mlflow.log_param("threshold_metric", threshold_metric)
            mlflow.log_param("used_random_search", spec["use_random_search"])
            mlflow.log_param("n_train_rows", len(X_train))
            mlflow.log_param("n_test_rows", len(X_test))
            mlflow.log_param("n_features", len(feature_cols))
            mlflow.log_param("scale_pos_weight_ratio", round(scale_pos_weight, 4))
            mlflow.log_params(tuned_params)
            mlflow.log_metrics(mlflow_metrics)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                cm_path = save_confusion_matrix_plot(
                    y_test,
                    test_proba,
                    optimal_thr,
                    tmp / f"confusion_matrix_{model_name}.png",
                    title=spec["display_name"],
                )
                curves_path = save_roc_pr_curves_plot(
                    y_test,
                    test_proba,
                    tmp / f"roc_pr_curves_{model_name}.png",
                    title=spec["display_name"],
                )
                mlflow.log_artifact(str(cm_path), artifact_path="plots")
                mlflow.log_artifact(str(curves_path), artifact_path="plots")

            mlflow.sklearn.log_model(
                sk_model=fitted_pipeline,
                name="model",
                input_example=X_train.iloc[:3],
                serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
            )
            run_id = run.info.run_id

        summary = {
            "model_name": model_name,
            "run_id": run_id,
            "cv_roc_auc_mean": mlflow_metrics["cv_roc_auc_mean"],
            "cv_roc_auc_std": mlflow_metrics["cv_roc_auc_std"],
            "cv_pr_auc_mean": mlflow_metrics["cv_pr_auc_mean"],
            "cv_pr_auc_std": mlflow_metrics["cv_pr_auc_std"],
            "cv_f1_mean": mlflow_metrics["cv_f1_mean"],
            "gap_roc_auc": mlflow_metrics["gap_roc_auc"],
            "gap_pr_auc": mlflow_metrics["gap_pr_auc"],
            "optimal_threshold": optimal_thr,
            "test_roc_auc": test_metrics_opt["roc_auc"],
            "test_pr_auc": test_metrics_opt["pr_auc"],
            "test_precision_opt": test_metrics_opt["precision"],
            "test_recall_opt": test_metrics_opt["recall"],
            "test_f1_opt": test_metrics_opt["f1"],
            "test_f1_default": test_metrics_default["f1"],
            "test_cm_opt": test_cm_opt,
            "train_time_sec": round(train_time_sec, 2),
        }
        results.append(summary)

        logger.info(
            "  CV ROC-AUC=%.4f±%.4f | CV PR-AUC=%.4f±%.4f | gap_pr_auc=%.4f | "
            "thr=%.3f | Test F1(0.50)=%.4f -> Test F1(opt)=%.4f | %.1fs",
            summary["cv_roc_auc_mean"],
            summary["cv_roc_auc_std"],
            summary["cv_pr_auc_mean"],
            summary["cv_pr_auc_std"],
            summary["gap_pr_auc"],
            optimal_thr,
            summary["test_f1_default"],
            summary["test_f1_opt"],
            train_time_sec,
        )

        primary_key = f"cv_{primary_metric}_mean"
        if best_entry is None or summary[primary_key] > best_entry[primary_key]:
            best_entry = summary
            best_pipeline = fitted_pipeline

    assert best_entry is not None and best_pipeline is not None

    # 3. Guardar artefacto final + metadatos para Fase 4 (FastAPI)
    models_dir = resolve_project_path(config["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = resolve_project_path(config["paths"]["best_model_file"])
    metadata_path = resolve_project_path(config["paths"]["metadata_file"])

    joblib.dump(best_pipeline, model_path)

    metadata: dict[str, Any] = {
        "model_name": best_entry["model_name"],
        "version": datetime.now(timezone.utc).strftime("v%Y%m%d_%H%M%S"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mlflow_tracking_uri": mlflow_uri,
        "mlflow_experiment_name": experiment_name,
        "mlflow_run_id": best_entry["run_id"],
        "data_source": source,
        "primary_metric": primary_metric,
        "threshold_metric": threshold_metric,
        "optimal_threshold": best_entry["optimal_threshold"],
        "feature_columns": feature_cols,
        "n_features": len(feature_cols),
        "metrics_summary": best_entry,
        "all_models_comparison": results,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 4. Imprimir tabla comparativa
    comparison_df = pd.DataFrame(results).sort_values(
        by=f"cv_{primary_metric}_mean",
        ascending=False,
    )
    cols_show = [
        "model_name",
        "cv_roc_auc_mean",
        "cv_pr_auc_mean",
        "gap_pr_auc",
        "optimal_threshold",
        "test_roc_auc",
        "test_pr_auc",
        "test_precision_opt",
        "test_recall_opt",
        "test_f1_opt",
        "train_time_sec",
    ]
    print("\n=== Resumen comparativo (ordenado por CV", primary_metric, ") ===")
    print(comparison_df[cols_show].to_string(index=False))
    print(
        f"\nMejor modelo: {best_entry['model_name']} "
        f"(run_id={best_entry['run_id']}, thr={best_entry['optimal_threshold']})"
    )
    print(f"Guardado en: {model_path}")
    print(f"Metadatos en: {metadata_path}")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Entrena y evalúa modelos de riesgo crediticio con MLflow."
    )
    parser.add_argument(
        "--source",
        choices=["parquet", "db"],
        default="parquet",
        help="Origen de datos: 'parquet' o 'db' (PostgreSQL).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Ruta opcional al archivo config.yaml.",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=8,
        help="Iteraciones de RandomizedSearchCV para XGBoost y LightGBM.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_evaluate(
        source=args.source,
        config_path=args.config,
        n_iter=args.n_iter,
    )
