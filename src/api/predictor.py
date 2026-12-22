"""Capa de inferencia desacoplada para cargar el modelo y ejecutar predicciones."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import pandas as pd

from src.api.schemas import CreditApplicationInput, RiskBand
from src.config import resolve_project_path

logger = logging.getLogger("credit_risk_api.predictor")

DEFAULT_MODEL_PATH: str = "artifacts/best_model.joblib"
DEFAULT_METADATA_PATH: str = "artifacts/model_metadata.json"

CATEGORICAL_COLUMNS: frozenset[str] = frozenset(
    {
        "name_contract_type",
        "code_gender",
        "flag_own_car",
        "flag_own_realty",
        "name_income_type",
        "name_education_type",
        "name_family_status",
        "name_housing_type",
        "bureau_latest_status",
        "prev_latest_status",
        "prev_latest_contract_type",
        "prev_latest_reject_reason",
    }
)


class ModelNotLoadedError(RuntimeError):
    """Se lanza cuando se intenta inferir o consultar info sin modelo cargado."""


class CreditRiskPredictor:
    """Encapsula carga de artefactos, preparación de DataFrame y scoring."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        metadata_path: str | Path = DEFAULT_METADATA_PATH,
    ) -> None:
        self.model_path: Path = resolve_project_path(model_path)
        self.metadata_path: Path = resolve_project_path(metadata_path)
        self.pipeline: Any | None = None
        self.metadata: dict[str, Any] = {}
        self.expected_columns: list[str] = []
        self.optimal_threshold: float = 0.5
        self.default_threshold: float = 0.5
        self.model_name: str = ""
        self.version: str | None = None
        self.is_loaded: bool = False
        self.load_error: str | None = None

    def load(self) -> bool:
        """Carga el pipeline y los metadatos desde disco.

        Captura ``FileNotFoundError`` y otros errores de carga para que la API
        pueda arrancar en modo degradado y responder ``503`` con contexto claro.
        """
        self.is_loaded = False
        self.load_error = None
        self.pipeline = None

        try:
            if not self.metadata_path.exists():
                raise FileNotFoundError(
                    f"No se encontró el archivo de metadatos: {self.metadata_path}"
                )
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"No se encontró el archivo del modelo: {self.model_path}"
                )

            metadata: dict[str, Any] = json.loads(
                self.metadata_path.read_text(encoding="utf-8")
            )
            pipeline = joblib.load(self.model_path)

            expected_columns = list(metadata.get("expected_columns", []))
            if not expected_columns:
                raise ValueError("model_metadata.json no contiene 'expected_columns'.")

            self.metadata = metadata
            self.pipeline = pipeline
            self.expected_columns = expected_columns
            self.optimal_threshold = float(metadata["optimal_threshold"])
            self.default_threshold = float(metadata.get("default_threshold", 0.5))
            self.model_name = str(metadata.get("model_name", "unknown"))
            self.version = metadata.get("version")
            self.is_loaded = True

            logger.info(
                "Modelo cargado correctamente",
                extra={
                    "model_name": self.model_name,
                    "version": self.version,
                    "optimal_threshold": self.optimal_threshold,
                    "n_features": len(self.expected_columns),
                },
            )
            return True

        except FileNotFoundError as exc:
            self.load_error = str(exc)
            logger.error(
                "Artefactos del modelo no encontrados; API iniciará en modo degradado",
                extra={"error": self.load_error},
            )
            return False
        except Exception as exc:
            self.load_error = f"Error al cargar los artefactos del modelo: {exc}"
            logger.exception(
                "Error inesperado cargando el modelo",
                extra={"error": self.load_error},
            )
            return False

    def _ensure_loaded(self) -> None:
        if not self.is_loaded or self.pipeline is None:
            detail = self.load_error or "El modelo no está cargado en memoria."
            raise ModelNotLoadedError(detail)

    @staticmethod
    def _to_dict(payload: CreditApplicationInput | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(payload, CreditApplicationInput):
            return payload.model_dump()
        return dict(payload)

    def _build_dataframe(
        self,
        payloads: Sequence[CreditApplicationInput | Mapping[str, Any]],
    ) -> pd.DataFrame:
        rows = [self._to_dict(item) for item in payloads]
        df = pd.DataFrame(rows)

        # Garantizar presencia y orden exacto de columnas según model_metadata.json
        for col in self.expected_columns:
            if col not in df.columns:
                df[col] = np.nan
        df = df[self.expected_columns].copy()

        # Evitar dtype=object en columnas numéricas cuando un lote trae todos None
        for col in self.expected_columns:
            if col in CATEGORICAL_COLUMNS:
                df[col] = df[col].where(df[col].notna(), np.nan)
            else:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float64)

        return df

    def assign_risk_band(self, probability: float) -> RiskBand:
        """Asigna banda de riesgo a partir de la probabilidad y el umbral óptimo."""
        if probability >= self.optimal_threshold:
            return "HIGH"
        if probability >= self.optimal_threshold * 0.5:
            return "MEDIUM"
        return "LOW"

    def _format_prediction(self, probability: float) -> dict[str, Any]:
        prob = float(np.clip(probability, 0.0, 1.0))
        prediction = 1 if prob >= self.optimal_threshold else 0
        return {
            "probability": round(prob, 6),
            "prediction": prediction,
            "threshold_used": self.optimal_threshold,
            "risk_band": self.assign_risk_band(prob),
            "model_name": self.model_name,
        }

    def predict_batch(
        self,
        payloads: Sequence[CreditApplicationInput | Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """Ejecuta inferencia por lotes respetando el orden exacto de columnas."""
        self._ensure_loaded()
        if not payloads:
            return []

        df = self._build_dataframe(payloads)
        probabilities = self.pipeline.predict_proba(df)[:, 1]
        return [self._format_prediction(float(p)) for p in probabilities]

    def predict_one(
        self,
        payload: CreditApplicationInput | Mapping[str, Any],
    ) -> dict[str, Any]:
        """Ejecuta inferencia para una sola solicitud."""
        return self.predict_batch([payload])[0]

    def get_model_info(self) -> dict[str, Any]:
        """Devuelve metadatos y métricas en Test del modelo cargado."""
        self._ensure_loaded()
        return {
            "model_name": self.model_name,
            "version": self.version,
            "mlflow_run_id": self.metadata.get("mlflow_run_id"),
            "optimal_threshold": self.optimal_threshold,
            "default_threshold": self.default_threshold,
            "threshold_metric": self.metadata.get("threshold_metric"),
            "test_metrics": {
                "optimal_threshold": self.metadata.get("test_metrics_optimal_threshold", {}),
                "default_0_50": self.metadata.get("test_metrics_default_0_50", {}),
            },
            "expected_columns": self.expected_columns,
            "n_features": len(self.expected_columns),
        }
