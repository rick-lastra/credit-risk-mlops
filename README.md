# `credit-risk-mlops` — Home Credit Default Risk

> Pipeline MLOps end-to-end de **scoring de riesgo crediticio** (Home Credit): ingesta relacional en PostgreSQL 16, feature engineering en SQL y Scikit-learn sin *data leakage*, tracking en MLflow, inferencia REST en FastAPI, pruebas automatizadas con `pytest` y orquestación en Docker Compose.

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Champion_Model-9ACD32?style=flat-square)
![MLflow 3.19](https://img.shields.io/badge/MLflow-3.19-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![PostgreSQL 16](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-14_passed-2EA44F?style=flat-square&logo=pytest&logoColor=white)

---

## 1. Resumen ejecutivo e impacto de negocio

En crédito al consumo, las clases están fuertemente desbalanceadas (~**8.07%** de impago en el conjunto de prueba) y confiar en métricas ingenuas como `Accuracy` oculta falsos negativos costosos o dispara falsos positivos que rechazan buenos clientes. Este repositorio implementa un sistema reproducible de **scoring de probabilidad de impago** de extremo a extremo —desde PostgreSQL y SQL analítico hasta una API REST en FastAPI contenerizada— entregando probabilidades (`0–1`), bandas de riesgo (`LOW`, `MEDIUM`, `HIGH`), inferencia individual/por lotes y trazabilidad por `X-Request-ID`.

### Resultados destacados del modelo campeón (`LightGBM` · `v20261221_233310`)

| Métrica / Impacto en Test (10,000 clientes) | Umbral default (`0.50`) | Umbral óptimo (`0.66`) | Impacto operativo |
| :--- | :---: | :---: | :--- |
| **Test ROC-AUC / PR-AUC** | `0.7520` / `0.2301` | **`0.7520` / `0.2301`** | Mejor capacidad de ranking entre los 4 modelos evaluados |
| **Test F1-Score** | `0.2651` | **`0.2963`** | **+0.0312** de mejora en equilibrio Precisión/Recall |
| **Falsos Positivos (FP)** | `2,649` | **`1,010`** | **-62%** de clientes buenos rechazados innecesariamente |
| **Precision / Recall** | `0.1662` / `0.6543` | **`0.2383` / `0.3916`** | Menor fricción operativa con control explícito de riesgo |

---

## 2. Guía rápida (FAQ)

| Pregunta | Respuesta |
| :--- | :--- |
| **¿Por dónde empiezo?** | Copia `.env.example` a `.env` y ejecuta `make up` para levantar PostgreSQL, MLflow y FastAPI. |
| **¿Cómo cargo la muestra de 50K clientes en PostgreSQL?** | Coloca los CSV de Home Credit en `data/raw/` y ejecuta `make init-db`. |
| **¿Cómo entreno y evalúo los 4 modelos en MLflow?** | Ejecuta `make train` (o `make train SOURCE=db` / `./scripts/run_pipeline.sh`). |
| **¿Cómo corro las pruebas sin descargar datos ni levantar BD?** | Ejecuta `make test` (14 pruebas deterministas con datos sintéticos en memoria). |
| **¿Cómo verifico la API en vivo?** | Ejecuta `make check-api` o abre `http://localhost:8000/docs` (Swagger UI). |
| **¿Dónde veo experimentos y gobernanza?** | Experimentos en MLflow (`http://localhost:5000`) y documentación ejecutiva en [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). |

---

## 3. Arquitectura del sistema

```mermaid
flowchart TD
    A["Kaggle CSVs<br/>(application_train, bureau, previous_application, installments_payments)"]
    B["PostgreSQL 16 (Docker :5432)"]
    C["SQL Feature Engine / features_base.parquet"]
    D["Scikit-learn Pipeline<br/>(fit solo en train · cero data leakage)"]
    E["MLflow Tracking Server (:5000)"]
    F["Model Artifacts & Metadata<br/>(best_model.joblib + models/model_metadata.json)"]
    G["FastAPI REST API (:8000)<br/>(Docker Compose · montaje :ro)"]

    A -->|"scripts/init_db.py<br/>(muestra estratificada 50K + COPY)"| B
    B -->|"sql/extract_features.sql<br/>(CTEs + Window Functions → 64 features)"| C
    C -->|"src/features/preprocessing.py<br/>(DomainFeatureTransformer + ColumnTransformer)"| D
    D -->|"src/models/train.py & evaluate.py<br/>(5-fold StratifiedKFold)"| E
    E --> F
    F -->|"src/api/main.py<br/>(Pydantic v2 + logging JSON)"| G
```

---

## 4. Stack tecnológico y estructura del repositorio

### Stack tecnológico

| Capa | Tecnologías | Propósito |
| :--- | :--- | :--- |
| **Base de datos y SQL** | PostgreSQL 16 (Alpine), SQL (CTEs, *Window Functions*), SQLAlchemy, `psycopg` | Almacenamiento relacional y extracción agregada de 64 features |
| **Datos y features** | Python 3.12, Pandas, NumPy, PyArrow, Scikit-learn (`Pipeline`, `ColumnTransformer`) | Transformaciones de dominio y preprocesamiento libre de *leakage* |
| **Modelado y tracking** | LightGBM, XGBoost, HistGradientBoosting, LogisticRegression, MLflow 3.19, Joblib | Comparativa 5-fold CV, ajuste de umbral y registro de experimentos |
| **API REST y observabilidad** | FastAPI, Uvicorn, Pydantic v2, logging JSON estructurado (`X-Request-ID`) | Inferencia individual y batch con validación y trazabilidad por request |
| **Calidad, contenedores y ops** | `pytest`, `pytest-cov`, `ruff`, Docker (multi-stage), Docker Compose, Makefile, Bash | Pruebas deterministas en memoria y stack reproducible end-to-end |

### Estructura del repositorio

```text
credit-risk-mlops/
├── configs/
│   └── config.yaml                     # Configuración central de CV, métricas e hiperparámetros
├── docs/
│   ├── MODEL_CARD.md                   # Model Card ejecutiva (alcance, métricas y riesgos)
│   └── capturas/                       # Evidencias visuales de MLflow, Docker, pytest y API
├── models/
│   └── model_metadata.json             # Metadata versionada del modelo ganador y umbral óptimo
├── notebooks/
│   └── 01_eda_and_hypotheses.ipynb     # Análisis exploratorio e hipótesis de negocio
├── scripts/
│   ├── init_db.py                      # Esquema + muestra estratificada (50K) vía COPY
│   └── run_pipeline.sh                 # Pipeline end-to-end en Linux (set -euo pipefail)
├── sql/
│   ├── schema.sql                      # Definición de tablas e índices en PostgreSQL
│   └── extract_features.sql            # CTEs y Window Functions (64 features sin duplicados)
├── src/
│   ├── config.py                       # Carga tipada de YAML y variables de entorno
│   ├── api/                            # main.py, predictor.py, schemas.py, logging_config.py
│   ├── data/                           # db.py (conexión SQLAlchemy a PostgreSQL)
│   ├── features/                       # preprocessing.py (DomainFeatureTransformer + ColumnTransformer)
│   └── models/                         # train.py, evaluate.py, metrics.py
├── tests/
│   ├── test_features.py                # Pruebas unitarias de features y categorías no vistas
│   └── test_api.py                     # Pruebas HTTP con TestClient (200, 422, 503)
├── Dockerfile                          # Multi-stage python:3.12-slim (no-root + HEALTHCHECK)
├── docker-compose.yml                  # Orquestación: postgres + mlflow + api
├── Makefile                            # Atajos: db-up, up, down, logs, init-db, train, test, check-api
├── pyproject.toml                      # Configuración de pytest (pythonpath = ["."])
├── requirements.txt                    # Dependencias completas de desarrollo y testing
├── requirements-api.txt                # Dependencias mínimas de runtime para la imagen API
├── .dockerignore
├── .env.example
└── .gitignore
```

*(Las carpetas locales `data/raw/`, `data/processed/`, `artifacts/` y archivos `*.joblib` / `.env` están excluidos de Git.)*

---

## 5. Decisiones de ingeniería y trade-offs

- **Muestra estratificada reproducible (50,000 clientes):** `scripts/init_db.py` muestrea 50K filas de `application_train.csv` (`random_state=42`) preservando la tasa real de impago (~8%) y filtra las tablas hijas por *chunks* mediante `SK_ID_CURR`, cargándolas con `COPY` para iterar rápido en local sin sacrificar realismo relacional.
- **Prevención estricta de *data leakage*:** todo el preprocesamiento vive dentro de un único `Pipeline` de Scikit-learn ajustado exclusivamente en cada *fold* de entrenamiento; el 20% de *Test* (`10,000` filas) permanece intacto hasta la evaluación final.
- **Manejo explícito de anomalías de dominio:** `DomainFeatureTransformer` detecta el valor centinela `DAYS_EMPLOYED == 365243`, lo marca en `days_employed_anom` y lo reemplaza por `NaN`, además de calcular ratios financieros (`credit_income_ratio`, `annuity_income_ratio`, `credit_goods_ratio`) protegidos contra ceros e infinitos.
- **Métricas alineadas al negocio (`PR-AUC`, `F1` y *threshold tuning*):** en desbalance ~8%, `Accuracy` engaña. Se eligió el ganador por **PR-AUC** y se ajustó el umbral de `0.50` a **`0.66`** maximizando F1, reduciendo los falsos positivos en Test de `2,649` a `1,010` (-62%).
- **Contenedor mínimo y pruebas sin dependencias externas:** `requirements-api.txt` separa el runtime de inferencia del entorno de entrenamiento, y el `Dockerfile` multi-stage corre como usuario no-root (`appuser`) con `HEALTHCHECK`.

---

## 6. Evaluación, resultados y comparativa

Evaluación con `StratifiedKFold(n_splits=5)` y conjunto de **Test** reservado de **10,000 registros** (`8.07%` tasa de impago). Run ganador en MLflow: `676df2aa82b44d2ab86ab4c97950946e` (`v20261221_233310`, `64` features).

### Comparativa de modelos (Baseline vs. Gradient Boosting)

| Modelo | CV ROC-AUC | CV PR-AUC | Gap PR-AUC | Test ROC-AUC | Test PR-AUC | Umbral óptimo | Test F1 (`0.50`) | Test F1 (óptimo) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` (baseline) | 0.7538 ± 0.0111 | 0.2370 ± 0.0146 | 0.0055 | 0.7506 | 0.2259 | 0.675 | 0.2573 | 0.2833 |
| `HistGradientBoosting` | 0.7498 ± 0.0105 | 0.2339 ± 0.0167 | 0.1760 | 0.7452 | 0.2131 | 0.645 | 0.2735 | 0.2819 |
| `XGBoost` | 0.7577 ± 0.0108 | 0.2450 ± 0.0156 | 0.1813 | 0.7518 | 0.2292 | 0.625 | 0.2703 | 0.2917 |
| **`LightGBM` (ganador)** | **0.7581 ± 0.0105** | **0.2465 ± 0.0151** | **0.0932** | **0.7520** | **0.2301** | **0.660** | **0.2651** | **0.2963** |

### Matriz de confusión en Test — `LightGBM`

| Umbral | TN | FP | FN | TP | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` (default) | 6,544 | 2,649 | 279 | 528 | 0.1662 | 0.6543 | 0.2651 |
| **`0.66` (óptimo)** | **8,183** | **1,010** | **491** | **316** | **0.2383** | **0.3916** | **0.2963** |

### Lectura honesta de resultados y limitaciones
- **Trade-off Precision vs. Recall:** subir el umbral a `0.66` reduce los falsos positivos en 62% (`2,649` → `1,010`), pero eleva los falsos negativos (`279` → `491`). En producción, el umbral óptimo debe calibrarse con la **matriz de costos financieros** real (pérdida por default vs. margen perdido por rechazo).
- **Overfitting controlado vs. baseline lineal:** `LightGBM` logra el mejor balance entre desempeño (`0.2301` Test PR-AUC) y brecha de generalización (`0.0932`, casi la mitad que XGBoost y HistGB), aunque el baseline `LogisticRegression` ya obtiene resultados sólidos (`0.2259`) con brecha mínima (`0.0055`).
- **Alcance de la muestra:** el entrenamiento local usa una muestra estratificada de 50K solicitantes; reentrenar con el dataset completo y calibrar probabilidades (*Platt / Isotonic*) son pasos directos antes de uso productivo.

---

## 7. Evidencia de ejecución y observabilidad (`docs/capturas/`)

### Suite de pruebas automatizadas (`make test` · 14 passed)
![Suite de pruebas automatizadas con make test](docs/capturas/make-test.png)

### Experimentación y comparativa en MLflow (`http://localhost:5000`)
![Comparativa de experimentos en MLflow](docs/capturas/mlflow-runs-comparison.png)

### API REST en acción (Swagger UI y smoke test `make check-api`)
![Documentación interactiva Swagger UI](docs/capturas/fastapi-swagger-ui.png)
![Smoke test de la API con make check-api](docs/capturas/make-check-api.png)

### Infraestructura y stack completo en Docker
![Stack completo en Docker Desktop](docs/capturas/docker-stack-full.png)

---

## 8. Requisitos previos y cómo reproducir paso a paso

### Requisitos previos
- **Sistema operativo:** Linux o WSL2 Ubuntu con `bash` y `make`.
- **Contenedores:** Docker y Docker Compose v2 (`docker compose`).
- **Python:** `3.12+` (solo para desarrollo local, entrenamiento fuera de contenedor o `pytest`) y `libgomp1` en Linux/WSL si ejecutas LightGBM/XGBoost en local.
- **Datos (opcional):** dataset **Home Credit Default Risk** en `data/raw/` únicamente si deseas ejecutar `make init-db` o reentrenar desde cero.

### Reproducción paso a paso

```bash
# 1. Clonar el repositorio y configurar variables de entorno
git clone https://github.com/rick-lastra/credit-risk-mlops.git
cd credit-risk-mlops
cp .env.example .env

# 2. (Opcional) Crear entorno virtual e instalar dependencias locales
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Construir y levantar todo el stack (PostgreSQL :5432, MLflow :5000, FastAPI :8000)
make up

# 4. Cargar esquema y muestra estratificada de 50K clientes en PostgreSQL
make init-db

# 5. Entrenar, evaluar y empaquetar modelo + metadata
make train                  # usa parquet por defecto; o: make train SOURCE=db

# 6. Ejecutar pruebas automatizadas en memoria (sin CSVs ni PostgreSQL)
make test

# 7. Validar la API en vivo
make check-api
```

También puedes ejecutar el flujo end-to-end mediante script Bash:

```bash
./scripts/run_pipeline.sh                  # fuente: parquet
./scripts/run_pipeline.sh --source db      # fuente: PostgreSQL
./scripts/run_pipeline.sh --init-db        # carga BD antes de entrenar
```

---

## 9. Interfaz de uso y contrato de entrada/salida

### Endpoints expuestos (`http://localhost:8000`)

| Método | Ruta | Descripción |
| :--- | :--- | :--- |
| `GET` | `/health` | Estado de salud del servicio y disponibilidad del modelo |
| `GET` | `/model/info` | Nombre del modelo, versión, umbral óptimo (`0.66`) y esquema de entrada |
| `POST` | `/predict` | Scoring individual con probabilidad, predicción binaria, banda de riesgo y `request_id` |
| `POST` | `/predict/batch` | Scoring en lote (hasta `100` registros por petición) |

**Manejo de errores:** `422 Unprocessable Entity` (validación Pydantic), `503 Service Unavailable` (modelo no disponible) y `500 Internal Server Error`.

### Ejemplo de consumo `POST /predict` y respuesta real

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "name_contract_type": "Cash loans",
    "code_gender": "M",
    "flag_own_car": "N",
    "flag_own_realty": "Y",
    "cnt_children": 0,
    "name_income_type": "Working",
    "name_education_type": "Secondary / secondary special",
    "name_family_status": "Married",
    "name_housing_type": "House / apartment",
    "amt_income_total": 121500.0,
    "amt_credit": 454500.0,
    "amt_annuity": 15151.5,
    "amt_goods_price": 454500.0,
    "age_years": 42.5,
    "employed_years": 5.0,
    "ext_source_1": 0.65,
    "ext_source_2": 0.58,
    "ext_source_3": 0.70
  }'
```

Respuesta JSON real devuelta por `LightGBM` (`v20261221_233310`):

```json
{
  "probability": 0.25164,
  "prediction": 0,
  "threshold_used": 0.66,
  "risk_band": "LOW",
  "model_name": "lightgbm",
  "request_id": "51037d1a1c05"
}
```

---

## 10. Despliegue, CI/CD, monitoreo y gobernanza

- **Gobernanza y Model Card:** consulta [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) para el detalle de uso previsto, alcance de datos, métricas, limitaciones, consideraciones de sesgo/equidad y estrategia de monitoreo.
- **Proyección a Cloud (costo-consciente):** el mismo `Dockerfile` multi-stage (`appuser` no-root + `HEALTHCHECK`) puede publicarse en **GitHub Container Registry (`ghcr.io`)** y desplegarse sin cambios en **Azure Container Apps** (*scale-to-zero*, `min-replicas: 0`), **Google Cloud Run** o **AWS ECS Fargate**, externalizando artefactos en almacenamiento de objetos y secretos en Secret Manager.
- **Siguientes pasos de evolución:**
  1. Añadir workflow de CI/CD en `.github/workflows/` (`ruff`, `pytest`, Quality Gate sobre `models/model_metadata.json` y publicación en `ghcr.io`).
  2. Incorporar monitoreo periódico de *data drift* (Evidently 0.7 / PSI / KS) y auditoría de *fairness* por segmentos demográficos.
  3. Calibrar probabilidades (*Isotonic / Platt scaling*) y ajustar el umbral en función de costos financieros de negocio.

---

## 11. Autor y créditos

- **Autor:** Ricardo Alejandro Lastra Dueñas
- **Caso de Uso:** Sistema end-to-end de scoring de riesgo crediticio (probabilidad de impago de un cliente) con prácticas MLOps
- **Fecha:** Diciembre 2026
