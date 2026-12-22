#!/usr/bin/env bash
set -euo pipefail

# Pipeline reproducible end-to-end:
#   1. Validación de entorno / fuente de datos (opcional: --init-db)
#   2. Entrenamiento con validación cruzada y tracking en MLflow
#   3. Evaluación final en Test, threshold tuning y empaquetado en artifacts/
#
# Uso:
#   ./scripts/run_pipeline.sh                  # fuente: parquet
#   ./scripts/run_pipeline.sh --source db      # fuente: PostgreSQL
#   ./scripts/run_pipeline.sh --init-db        # carga BD antes de entrenar

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

SOURCE="parquet"
RUN_INIT_DB=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --source)
      SOURCE="${2:-}"
      shift 2
      ;;
    --init-db)
      RUN_INIT_DB=true
      shift
      ;;
    -h|--help)
      echo "Uso: $0 [--source parquet|db] [--init-db]"
      exit 0
      ;;
    *)
      echo "Argumento no reconocido: $1" >&2
      echo "Uso: $0 [--source parquet|db] [--init-db]" >&2
      exit 1
      ;;
  esac
done

if [[ "$SOURCE" != "parquet" && "$SOURCE" != "db" ]]; then
  echo "Error: --source debe ser 'parquet' o 'db' (recibido: '$SOURCE')." >&2
  exit 1
fi

if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="python3"
else
  echo "Error: no se encontró intérprete de Python (.venv/bin/python ni python3)." >&2
  exit 1
fi

echo "==> [1/4] Intérprete: $PYTHON | Fuente: $SOURCE"

if [[ "$RUN_INIT_DB" == true ]]; then
  echo "==> [1b/4] Inicializando PostgreSQL con scripts/init_db.py..."
  "$PYTHON" scripts/init_db.py
fi

echo "==> [2/4] Validando fuente de datos..."
if [[ "$SOURCE" == "parquet" ]]; then
  DATA_FILE="data/processed/features_base.parquet"
  if [[ ! -f "$DATA_FILE" ]]; then
    echo "Error: no existe $DATA_FILE. Ejecuta el notebook de EDA/feature extraction o usa --source db." >&2
    exit 1
  fi
  echo "    OK: encontrado $DATA_FILE"
else
  "$PYTHON" -c "from src.data.db import get_engine; from sqlalchemy import text; eng = get_engine(); conn = eng.connect(); cnt = conn.execute(text('SELECT COUNT(*) FROM application_train')).scalar(); conn.close(); print(f'    OK: application_train tiene {cnt} filas')"
fi

echo "==> [3/4] Ejecutando entrenamiento (src.models.train)..."
"$PYTHON" -m src.models.train --source "$SOURCE"

echo "==> [4/4] Ejecutando evaluación final y empaquetado (src.models.evaluate)..."
"$PYTHON" -m src.models.evaluate --source "$SOURCE"

echo "==> Pipeline completado correctamente. Artefactos listos en artifacts/."
