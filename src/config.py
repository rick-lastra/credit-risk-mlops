"""Helper tipado para cargar configuración YAML y variables de entorno."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


def resolve_project_path(path: str | Path) -> Path:
    """Resuelve una ruta relativa respecto a la raíz del proyecto."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Carga el archivo YAML de configuración y las variables de .env.

    Si existe la variable de entorno ``MLFLOW_TRACKING_URI``, sobreescribe
    el valor ``mlflow_tracking_uri`` definido en el YAML.
    """
    load_dotenv(PROJECT_ROOT / ".env")

    path = resolve_project_path(config_path or DEFAULT_CONFIG_PATH)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {path}")

    with path.open("r", encoding="utf-8") as fh:
        config: dict[str, Any] = yaml.safe_load(fh) or {}

    env_mlflow_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_mlflow_uri:
        config["mlflow_tracking_uri"] = env_mlflow_uri

    return config
