"""Inicializa la base de datos y carga un subconjunto reproducible de Home Credit.

Pasos:
1. Aplica sql/schema.sql.
2. Trunca las tablas destino (carga idempotente).
3. Toma una muestra estratificada de 50,000 filas de application_train.csv por TARGET
   (random_state=42) para preservar la proporción real de impago (~8%).
4. Filtra bureau.csv, previous_application.csv e installments_payments.csv por chunks
   conservando únicamente los SK_ID_CURR presentes en la muestra.
5. Carga los datos mediante PostgreSQL COPY (alto rendimiento y bajo uso de RAM).
"""

from __future__ import annotations

import argparse
import io
import logging
import sys
import time
from pathlib import Path

import pandas as pd
from sqlalchemy import text

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.db import execute_sql_file, get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RAW_DIR = PROJECT_ROOT / "data" / "raw"
SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"

CHILD_TABLES = [
    ("bureau", "bureau.csv"),
    ("previous_application", "previous_application.csv"),
    ("installments_payments", "installments_payments.csv"),
]

INTEGER_TYPES = {"smallint", "integer", "bigint"}


def get_table_column_types(engine, table_name: str) -> dict[str, str]:
    """Obtiene los tipos de columna reales desde information_schema."""
    query = text(
        """
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public' AND table_name = :table_name
        ORDER BY ordinal_position
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(query, {"table_name": table_name}).fetchall()
    return {row[0]: row[1] for row in rows}


def normalize_chunk(df: pd.DataFrame, col_types: dict[str, str]) -> pd.DataFrame:
    """Normaliza nombres a minúsculas, alinea orden y castea columnas enteras."""
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    ordered_cols = list(col_types.keys())
    df = df[ordered_cols]

    for col, dtype in col_types.items():
        if dtype in INTEGER_TYPES:
            # Cast via Int64 (nullable integer) para evitar '1.0' en columnas enteras
            numeric = pd.to_numeric(df[col], errors="raise")
            df[col] = numeric.round().astype("Int64")

    return df


def copy_dataframe(raw_conn, table_name: str, df: pd.DataFrame) -> int:
    """Inserta un DataFrame en PostgreSQL usando COPY FROM STDIN (psycopg v3)."""
    if df.empty:
        return 0

    columns = ", ".join(df.columns)
    copy_sql = f"COPY {table_name} ({columns}) FROM STDIN WITH (FORMAT CSV, NULL '\\N')"

    buffer = io.StringIO()
    df.to_csv(buffer, index=False, header=False, na_rep="\\N")
    buffer.seek(0)

    with raw_conn.cursor() as cur:
        with cur.copy(copy_sql) as copy:
            while chunk := buffer.read(65536):
                copy.write(chunk)

    return len(df)


def stratified_sample(
    df: pd.DataFrame,
    target_col: str,
    sample_size: int,
    random_state: int,
) -> pd.DataFrame:
    """Toma una muestra estratificada exacta preservando la proporción de target_col."""
    if sample_size >= len(df):
        return df.copy()

    counts = df[target_col].value_counts().sort_index()
    proportions = counts / len(df)

    sampled_parts = []
    allocated = 0
    classes = list(counts.index)

    for idx, cls in enumerate(classes):
        if idx < len(classes) - 1:
            n_cls = int(round(proportions[cls] * sample_size))
            allocated += n_cls
        else:
            n_cls = sample_size - allocated

        part = df[df[target_col] == cls].sample(n=n_cls, random_state=random_state)
        sampled_parts.append(part)

    return (
        pd.concat(sampled_parts, ignore_index=True)
        .sample(frac=1.0, random_state=random_state)
        .reset_index(drop=True)
    )


def load_all(sample_size: int, random_state: int, chunksize: int) -> None:
    t0 = time.perf_counter()
    engine = get_engine()

    logger.info("Aplicando esquema: %s", SCHEMA_PATH.relative_to(PROJECT_ROOT))
    execute_sql_file(SCHEMA_PATH, engine=engine)

    logger.info("Limpiando tablas existentes (TRUNCATE CASCADE)...")
    with engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE installments_payments, previous_application, "
                "bureau, application_train CASCADE;"
            )
        )

    # 1. Cargar muestra estratificada de application_train
    app_path = RAW_DIR / "application_train.csv"
    logger.info("Leyendo %s ...", app_path.name)
    app_df = pd.read_csv(app_path)
    orig_rate = app_df["TARGET"].mean()

    sample_df = stratified_sample(
        app_df,
        target_col="TARGET",
        sample_size=sample_size,
        random_state=random_state,
    )
    sample_rate = sample_df["TARGET"].mean()
    sampled_ids = set(sample_df["SK_ID_CURR"].astype("int64").tolist())
    del app_df

    logger.info(
        "Muestra estratificada: %d filas | TARGET original=%.4f%% | muestra=%.4f%%",
        len(sample_df),
        orig_rate * 100,
        sample_rate * 100,
    )

    app_types = get_table_column_types(engine, "application_train")
    sample_df = normalize_chunk(sample_df, app_types)

    raw_conn = engine.raw_connection()
    try:
        t_table = time.perf_counter()
        inserted = copy_dataframe(raw_conn, "application_train", sample_df)
        raw_conn.commit()
        logger.info(
            "application_train cargada: %d filas (%.2fs)",
            inserted,
            time.perf_counter() - t_table,
        )
        del sample_df

        # 2. Cargar tablas hijas por chunks filtrando por SK_ID_CURR
        for table_name, filename in CHILD_TABLES:
            csv_path = RAW_DIR / filename
            col_types = get_table_column_types(engine, table_name)
            total_read = 0
            total_inserted = 0
            t_table = time.perf_counter()

            logger.info("Procesando %s por chunks (%d filas)...", filename, chunksize)
            for chunk in pd.read_csv(csv_path, chunksize=chunksize):
                total_read += len(chunk)
                filtered = chunk[chunk["SK_ID_CURR"].isin(sampled_ids)]
                if filtered.empty:
                    continue
                normalized = normalize_chunk(filtered, col_types)
                total_inserted += copy_dataframe(raw_conn, table_name, normalized)

            raw_conn.commit()
            logger.info(
                "%s cargada: %d / %d filas (%.2fs)",
                table_name,
                total_inserted,
                total_read,
                time.perf_counter() - t_table,
            )
    except Exception:
        raw_conn.rollback()
        raise
    finally:
        raw_conn.close()

    # 3. Verificación rápida de conteos
    with engine.connect() as conn:
        logger.info("--- Resumen de conteos en PostgreSQL ---")
        for tbl in ["application_train", "bureau", "previous_application", "installments_payments"]:
            cnt = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}")).scalar_one()
            logger.info("  %-24s %10d filas", tbl, cnt)

    logger.info("Carga completada en %.2fs", time.perf_counter() - t0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Carga muestra de Home Credit a PostgreSQL.")
    parser.add_argument("--sample-size", type=int, default=50_000, help="Filas de application_train.")
    parser.add_argument("--random-state", type=int, default=42, help="Semilla de reproducibilidad.")
    parser.add_argument("--chunksize", type=int, default=200_000, help="Tamaño de chunk CSV.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    load_all(
        sample_size=args.sample_size,
        random_state=args.random_state,
        chunksize=args.chunksize,
    )
