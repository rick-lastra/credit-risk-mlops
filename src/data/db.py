"""Módulo reutilizable de conexión y helpers SQL para PostgreSQL."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import Engine, URL, create_engine, text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def get_database_url() -> URL:
    """Construye la URL de conexión PostgreSQL (psycopg v3) desde variables de entorno."""
    user = os.getenv("POSTGRES_USER", "mlops_user")
    password = os.getenv("POSTGRES_PASSWORD", "")
    host = os.getenv("POSTGRES_HOST", "localhost")
    port = int(os.getenv("POSTGRES_PORT", "5432"))
    database = os.getenv("POSTGRES_DB", "home_credit")

    return URL.create(
        drivername="postgresql+psycopg",
        username=user,
        password=password,
        host=host,
        port=port,
        database=database,
    )


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Devuelve un Engine singleton de SQLAlchemy conectado a PostgreSQL."""
    return create_engine(get_database_url(), pool_pre_ping=True)


def execute_sql_file(
    sql_path: str | Path,
    engine: Engine | None = None,
) -> None:
    """Ejecuta un archivo .sql completo dentro de una transacción."""
    path = Path(sql_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    sql_content = path.read_text(encoding="utf-8")
    eng = engine or get_engine()

    with eng.begin() as conn:
        conn.exec_driver_sql(sql_content)


def read_sql_df(
    query: str,
    params: dict[str, Any] | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    """Ejecuta una consulta SQL y devuelve el resultado como DataFrame."""
    eng = engine or get_engine()
    with eng.connect() as conn:
        return pd.read_sql_query(text(query), conn, params=params)


def read_sql_file(
    sql_path: str | Path,
    params: dict[str, Any] | None = None,
    engine: Engine | None = None,
) -> pd.DataFrame:
    """Lee una consulta desde un archivo .sql y devuelve el resultado como DataFrame."""
    path = Path(sql_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    query = path.read_text(encoding="utf-8")
    return read_sql_df(query, params=params, engine=engine)
