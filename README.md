# `Home Credit Default Risk — End-to-End MLOps`

> Pipeline reproducible de **scoring de riesgo crediticio** de extremo a extremo: ingesta en PostgreSQL, feature engineering en SQL y Scikit-learn, experimentación con MLflow, inferencia REST en FastAPI y orquestación completa en Docker Compose.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Champion_Model-9ACD32?style=flat-square)
![MLflow](https://img.shields.io/badge/MLflow-3.19-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?style=flat-square&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-14_passed-2EA44F?style=flat-square&logo=pytest&logoColor=white)



## 1. Resumen Ejecutivo

Sistema completo de **scoring de riesgo crediticio** (probabilidad de impago de un cliente) construido de extremo a extremo con prácticas de MLOps: ingesta relacional en **PostgreSQL**, feature engineering reproducible en **SQL + Scikit-learn**, tracking de experimentos y ajuste de umbral con **MLflow**, API REST en **FastAPI**, pruebas automatizadas con **pytest** y orquestación con **Docker Compose**.

En crédito al consumo las clases están fuertemente desbalanceadas (~**8.07%** de impago en el conjunto de prueba). El pipeline entrega probabilidades calibradas (`0–1`), bandas de riesgo (`LOW`, `MEDIUM`, `HIGH`), inferencia individual y por lotes y trazabilidad por `X-Request-ID`. El modelo ganador (**LightGBM**, `v20261221_233310`) alcanzó **ROC-AUC 0.7520**, **PR-AUC 0.2301** y **F1 0.2963** en Test con umbral óptimo `0.66`.

---

## 2. Guía rápida

| Pregunta | Respuesta |
| :--- | :--- |
| ¿Por dónde empiezo? | Copia `.env.example` a `.env` y ejecuta `make up` |
| ¿Cómo cargo la base de datos con la muestra de 50K clientes? | Coloca los CSV de Home Credit en `data/raw/` y ejecuta `make init-db` |
| ¿Cómo entreno y evalúo los 4 modelos registrando en MLflow? | Ejecuta `make train` (o `make train SOURCE=db` / `./scripts/run_pipeline.sh`) |
| ¿Cómo corro las pruebas automatizadas sin descargar datos? | Ejecuta `make test` (usa datos sintéticos en memoria) |
| ¿Cómo verifico que la API esté respondiendo correctamente? | Ejecuta `make check-api` o abre `http://localhost:8000/docs` |
| ¿Dónde veo los experimentos y métricas de MLflow? | Abre `http://localhost:5000` |
| ¿Cómo veo logs o detengo todo el stack? | `make logs` para seguir logs y `make down` para detener contenedores |

---

## 3. Arquitectura

```mermaid
flowchart TD
    A["Kaggle CSVs<br/>(application_train, bureau, previous_application, installments_payments)"]
    B["PostgreSQL 16 (Docker)"]
    C["features_base.parquet / SQL Engine"]
    D["Scikit-learn Pipeline<br/>(fit solo en train · cero data leakage)"]
    E["MLflow Tracking Server (:5000)"]
    F["artifacts/<br/>(best_model.joblib, model_metadata.json)"]
    G["FastAPI REST API (:8000)<br/>(Docker Compose · volumen ./artifacts:ro)"]

    A -->|"scripts/init_db.py<br/>(muestra estratificada 50K + COPY)"| B
    B -->|"sql/extract_features.sql<br/>(CTEs + Window Functions → 64 features)"| C
    C -->|"src/features/preprocessing.py<br/>(DomainFeatureTransformer + ColumnTransformer)"| D
    D -->|"src/models/train.py & evaluate.py<br/>(5-fold StratifiedKFold)"| E
    E --> F
    F -->|"src/api/main.py<br/>(Pydantic v2 + logging JSON)"| G
```

### Decisiones clave de ingeniería
- **Muestra estratificada de 50,000 clientes:** `scripts/init_db.py` muestrea 50K filas de `application_train.csv` (`random_state=42`) preservando la tasa real de impago (~8%) y filtra las tablas hijas por *chunks* mediante `SK_ID_CURR` cargándolas con `COPY`.
- **Prevención de *data leakage*:** todo el preprocesamiento vive dentro de un único `Pipeline` de Scikit-learn (`fit` únicamente en cada fold de entrenamiento); el 20% de *Test* (`10,000` filas) permanece intacto hasta la evaluación final.
- **Anomalía `DAYS_EMPLOYED == 365243`:** el transformador `DomainFeatureTransformer` la marca en `days_employed_anom` y la reemplaza por `NaN`, además de calcular ratios de negocio (`credit_income_ratio`, `annuity_income_ratio`, `credit_goods_ratio`) protegidos contra ceros e infinitos.
- **PR-AUC, F1 y *threshold tuning* en lugar de Accuracy:** con ~8% de positivos, Accuracy oculta falsos negativos. Se seleccionó el ganador por **PR-AUC** y se ajustó el umbral de `0.50` a **`0.66`** maximizando F1, reduciendo los falsos positivos en Test de `2,649` a `1,010` (-62%).
- **Proyección a Cloud:** el mismo `Dockerfile` multi-stage (usuario no-root `appuser`, `HEALTHCHECK`) puede publicarse en Artifact Registry / ACR / ECR y desplegarse sin cambios en **Google Cloud Run**, **Azure Container Apps** o **AWS ECS Fargate**, externalizando artefactos en GCS/Blob/S3, secretos en Secret Manager, CI/CD en GitHub Actions y monitoreo semanal de *data drift* (PSI/KS) para reentrenamiento programado.

---

## 4. Tecnologías utilizadas

| Capa | Tecnologías |
| :--- | :--- |
| **Base de datos y SQL** | PostgreSQL 16 (Alpine), SQL (CTEs, Window Functions), SQLAlchemy, psycopg |
| **Datos y features** | Python 3.12, Pandas, NumPy, PyArrow, Scikit-learn (`Pipeline`, `ColumnTransformer`) |
| **Modelado y tracking** | LightGBM, XGBoost, HistGradientBoosting, LogisticRegression, MLflow 3.19, Joblib |
| **API REST y logging** | FastAPI, Uvicorn, Pydantic v2, logging JSON estructurado (`X-Request-ID`) |
| **Calidad y testing** | pytest, pytest-cov, ruff, FastAPI `TestClient` |
| **Contenedores y automatización** | Docker (multi-stage), Docker Compose, Makefile, Bash (`set -euo pipefail`) |

---

## 5. Estructura del proyecto

```text
Home-Credit-Default-Risk/
├── configs/
│   └── config.yaml                # Configuración central de CV, métricas e hiperparámetros
├── docs/
│   ├── MODEL_CARD.md              # Model Card ejecutiva (alcance, métricas y riesgos)
│   └── capturas/                  # Evidencias visuales de MLflow, Docker, pytest y API
├── notebooks/
│   └── 01_eda_and_hypotheses.ipynb
├── scripts/
│   ├── init_db.py                 # Esquema + muestra estratificada (50K) vía COPY
│   └── run_pipeline.sh            # Pipeline end-to-end en Linux (set -euo pipefail)
├── sql/
│   ├── schema.sql                 # Definición de tablas en PostgreSQL
│   └── extract_features.sql       # CTEs y Window Functions (64 features)
├── src/
│   ├── config.py                  # Carga tipada de YAML y variables de entorno
│   ├── api/
│   │   ├── main.py                # Endpoints REST y manejo centralizado de errores
│   │   ├── predictor.py           # Carga desacoplada del pipeline y scoring
│   │   ├── schemas.py             # Contratos Pydantic v2 (individual y batch)
│   │   └── logging_config.py      # Logging JSON y middleware de X-Request-ID
│   ├── data/
│   │   └── db.py                  # Conexión SQLAlchemy a PostgreSQL
│   ├── features/
│   │   └── preprocessing.py       # DomainFeatureTransformer y ColumnTransformer
│   └── models/
│       ├── train.py               # Entrenamiento, 5-fold CV y tracking en MLflow
│       ├── evaluate.py            # Evaluación en Test, threshold tuning y artifacts/
│       └── metrics.py             # Utilidades de métricas y matriz de confusión
├── tests/
│   ├── test_features.py           # Pruebas unitarias de features y categorías no vistas
│   └── test_api.py                # Pruebas HTTP con TestClient (200, 422, 503)
├── Dockerfile                     # Multi-stage python:3.12-slim (no-root + healthcheck)
├── docker-compose.yml             # Orquestación: postgres + mlflow + api
├── Makefile                       # Atajos: up, down, logs, init-db, train, test, check-api
├── pyproject.toml                 # Configuración de pytest (pythonpath = ["."])
├── requirements.txt               # Dependencias completas de desarrollo y testing
├── requirements-api.txt           # Dependencias mínimas de runtime para la imagen API
├── .dockerignore
├── .env.example
└── .gitignore
```

*(Las carpetas locales `data/raw/`, `data/processed/`, `artifacts/` y archivos `*.joblib`/`.env` están excluidos de Git.)*

---

## 6. Evidencias de observabilidad

### MLflow Tracking Server (`http://localhost:5000`)
Registro de los 4 experimentos (`lightgbm`, `xgboost`, `hist_gradient_boosting`, `logistic_regression`) con parámetros, métricas CV/Test y gráficas como artefactos del run ganador.

![Comparativa de experimentos en MLflow](docs/capturas/mlflow-runs-comparison.png)

### API REST — Swagger UI (`http://localhost:8000/docs`)
Endpoints expuestos: `GET /health`, `GET /model/info`, `POST /predict` y `POST /predict/batch` (hasta `100` registros por petición).

![Documentación interactiva Swagger UI](docs/capturas/fastapi-swagger-ui.png)

### Smoke test con `make check-api`
Validación de estado de salud, carga del modelo (`lightgbm v20261221_233310`) y respuesta de inferencia real.

![Smoke test de la API con make check-api](docs/capturas/make-check-api.png)

---

## 7. Requisitos

- **Linux** (o WSL2 en Windows) con `bash` y `make`.
- **Docker** y **Docker Compose v2** (`docker compose`).
- **Python 3.12+** (solo para desarrollo local, entrenamiento fuera de contenedor o `pytest`).
- *(Opcional)* Dataset **Home Credit Default Risk** en `data/raw/` si se desea ejecutar `make init-db` o reentrenar desde cero.

---

## 8. Instalación, ejecución y prueba

```bash
# 1. Configurar variables de entorno
cp .env.example .env

# 2. (Opcional) Crear entorno virtual e instalar dependencias locales
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Construir y levantar todo el stack (PostgreSQL :5432, MLflow :5000, FastAPI :8000)
make up

# 4. Cargar esquema y muestra estratificada de 50K clientes en PostgreSQL
make init-db

# 5. Entrenar, evaluar y empaquetar en artifacts/
make train          # usa parquet por defecto; o: make train SOURCE=db

# 6. Ejecutar pruebas automatizadas en memoria (sin CSVs ni PostgreSQL)
make test

# 7. Validar la API en vivo
make check-api
```

También puedes ejecutar el pipeline end-to-end mediante script:

```bash
./scripts/run_pipeline.sh                  # fuente: parquet
./scripts/run_pipeline.sh --source db      # fuente: PostgreSQL
./scripts/run_pipeline.sh --init-db        # carga BD antes de entrenar
```

### Ejemplo de consumo `POST /predict`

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

Respuesta JSON real devuelta por el modelo LightGBM (`v20261221_233310`):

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

### Evidencia de stack y pruebas

![Stack completo en Docker Desktop](docs/capturas/docker-stack-full.png)

![Suite de pruebas automatizadas con make test](docs/capturas/make-test.png)

---

## 9. Validación de resultados

Evaluación con `StratifiedKFold(n_splits=5)` y conjunto de **Test** reservado de **10,000 registros** (`8.07%` tasa de impago). Run ganador en MLflow: `676df2aa82b44d2ab86ab4c97950946e` (`v20261221_233310`, `64` features).

| Modelo | CV ROC-AUC | CV PR-AUC | Gap PR-AUC | Test ROC-AUC | Test PR-AUC | Umbral óptimo | Test F1 (`0.50`) | Test F1 (óptimo) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogisticRegression | 0.7538 ± 0.0111 | 0.2370 ± 0.0146 | 0.0055 | 0.7506 | 0.2259 | 0.675 | 0.2573 | 0.2833 |
| HistGradientBoosting | 0.7498 ± 0.0105 | 0.2339 ± 0.0167 | 0.1760 | 0.7452 | 0.2131 | 0.645 | 0.2735 | 0.2819 |
| XGBoost | 0.7577 ± 0.0108 | 0.2450 ± 0.0156 | 0.1813 | 0.7518 | 0.2292 | 0.625 | 0.2703 | 0.2917 |
| **LightGBM (ganador)** | **0.7581 ± 0.0105** | **0.2465 ± 0.0151** | **0.0932** | **0.7520** | **0.2301** | **0.660** | **0.2651** | **0.2963** |

**Matriz de confusión en Test — LightGBM:**

| Umbral | TN | FP | FN | TP | Precision | Recall | F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` (default) | 6,544 | 2,649 | 279 | 528 | 0.1662 | 0.6543 | 0.2651 |
| `0.66` (óptimo) | 8,183 | 1,010 | 491 | 316 | 0.2383 | 0.3916 | 0.2963 |

Para el detalle de uso previsto, limitaciones, sesgos y estrategia de monitoreo consulta la [Model Card ejecutiva](docs/MODEL_CARD.md).

---

## 10. Contacto y créditos

- **Autor:** Ricardo Alejandro Lastra Dueñas
- **Caso de Uso:** Sistema completo de scoring de riesgo crediticio (probabilidad de impago de un cliente) y MLOps
- **Fecha:** Diciembre 2026
