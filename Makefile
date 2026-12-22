.DEFAULT_GOAL := help

PYTHON := $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3 || command -v python)
PYTEST := $(shell [ -x .venv/bin/pytest ] && echo .venv/bin/pytest || command -v pytest)
COMPOSE := docker compose
SOURCE ?= parquet
API_URL ?= http://localhost:8000

.PHONY: help db-up up down logs init-db train test check-api

help: ## Muestra los comandos disponibles
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

db-up: ## Levanta únicamente PostgreSQL y MLflow
	$(COMPOSE) up -d postgres mlflow

up: ## Construye y levanta todo el stack (PostgreSQL + MLflow + API)
	$(COMPOSE) up --build -d

down: ## Detiene y elimina los contenedores del stack
	$(COMPOSE) down

logs: ## Sigue los logs de todos los servicios
	$(COMPOSE) logs -f

init-db: ## Carga esquema y muestra estratificada (50k) en PostgreSQL
	$(PYTHON) scripts/init_db.py

train: ## Ejecuta entrenamiento y evaluación registrando en MLflow (SOURCE=parquet|db)
	$(PYTHON) -m src.models.train --source $(SOURCE)
	$(PYTHON) -m src.models.evaluate --source $(SOURCE)

test: ## Ejecuta la suite de pruebas automatizadas con pytest
	$(PYTEST) -v

check-api: ## Smoke test rápido con curl a /health y /predict
	@echo "==> GET $(API_URL)/health"
	@curl -sf "$(API_URL)/health" | $(PYTHON) -m json.tool
	@echo "==> POST $(API_URL)/predict"
	@curl -sf -X POST "$(API_URL)/predict" \
		-H "Content-Type: application/json" \
		-d '{"name_contract_type":"Cash loans","code_gender":"M","flag_own_car":"N","flag_own_realty":"Y","cnt_children":0,"name_income_type":"Working","name_education_type":"Secondary / secondary special","name_family_status":"Married","name_housing_type":"House / apartment","amt_income_total":121500.0,"amt_credit":454500.0,"amt_annuity":15151.5,"amt_goods_price":454500.0,"age_years":42.5,"employed_years":5.0,"ext_source_1":0.65,"ext_source_2":0.58,"ext_source_3":0.70}' | $(PYTHON) -m json.tool
