"""Pruebas de contrato HTTP para la API FastAPI usando datos sintéticos."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import app, get_predictor
from src.api.predictor import CreditRiskPredictor
from src.api.schemas import MAX_BATCH_SIZE

EXPECTED_COLUMNS: list[str] = [
    "name_contract_type",
    "code_gender",
    "flag_own_car",
    "flag_own_realty",
    "cnt_children",
    "name_income_type",
    "name_education_type",
    "name_family_status",
    "name_housing_type",
    "amt_income_total",
    "amt_credit",
    "amt_annuity",
    "amt_goods_price",
    "age_years",
    "employed_years",
    "ext_source_1",
    "ext_source_2",
    "ext_source_3",
]


class _DummyPipeline:
    """Pipeline sintético determinista que devuelve probabilidades en [0, 1]."""

    def predict_proba(self, df: Any) -> np.ndarray:
        n = len(df)
        p1 = np.full(n, 0.72, dtype=np.float64)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])


def _valid_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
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
        "ext_source_3": 0.70,
    }
    payload.update(overrides)
    return payload


def _build_loaded_predictor() -> CreditRiskPredictor:
    predictor = CreditRiskPredictor()
    predictor.pipeline = _DummyPipeline()
    predictor.metadata = {
        "model_name": "lightgbm_synthetic",
        "version": "v-test-1",
        "mlflow_run_id": "test-run-id",
        "optimal_threshold": 0.66,
        "default_threshold": 0.50,
        "threshold_metric": "f1",
        "expected_columns": EXPECTED_COLUMNS,
        "test_metrics_optimal_threshold": {
            "roc_auc": 0.75,
            "pr_auc": 0.23,
            "precision": 0.24,
            "recall": 0.39,
            "f1": 0.30,
        },
        "test_metrics_default_0_50": {
            "roc_auc": 0.75,
            "pr_auc": 0.23,
            "precision": 0.17,
            "recall": 0.65,
            "f1": 0.27,
        },
    }
    predictor.expected_columns = EXPECTED_COLUMNS
    predictor.optimal_threshold = 0.66
    predictor.default_threshold = 0.50
    predictor.model_name = "lightgbm_synthetic"
    predictor.version = "v-test-1"
    predictor.is_loaded = True
    predictor.load_error = None
    return predictor


def _build_unloaded_predictor() -> CreditRiskPredictor:
    predictor = CreditRiskPredictor()
    predictor.is_loaded = False
    predictor.pipeline = None
    predictor.load_error = "Artefactos ausentes en prueba"
    return predictor


@pytest.fixture
def client_with_model() -> Iterator[TestClient]:
    predictor = _build_loaded_predictor()
    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


@pytest.fixture
def client_without_model() -> Iterator[TestClient]:
    predictor = _build_unloaded_predictor()
    app.dependency_overrides[get_predictor] = lambda: predictor
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_health_ok_with_model(client_with_model: TestClient) -> None:
    response = client_with_model.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == "lightgbm_synthetic"
    assert body["version"] == "v-test-1"


def test_model_info_ok(client_with_model: TestClient) -> None:
    response = client_with_model.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == "lightgbm_synthetic"
    assert body["optimal_threshold"] == 0.66
    assert body["default_threshold"] == 0.50
    assert body["n_features"] == len(EXPECTED_COLUMNS)
    assert "optimal_threshold" in body["test_metrics"]
    assert "default_0_50" in body["test_metrics"]


def test_predict_valid_and_null_ext_source_1(client_with_model: TestClient) -> None:
    for payload in (_valid_payload(), _valid_payload(ext_source_1=None)):
        response = client_with_model.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert 0.0 <= body["probability"] <= 1.0
        assert body["prediction"] == 1
        assert body["threshold_used"] == 0.66
        assert body["risk_band"] == "HIGH"
        assert body["model_name"] == "lightgbm_synthetic"
        assert body["request_id"]


def test_predict_batch_ok_and_limit_validation(client_with_model: TestClient) -> None:
    batch_payload = {"records": [_valid_payload(), _valid_payload(ext_source_1=None)]}
    response = client_with_model.post("/predict/batch", json=batch_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 2
    assert len(body["predictions"]) == 2

    # Límite máximo excedido (MAX_BATCH_SIZE + 1) -> 422
    too_large = {"records": [_valid_payload()] * (MAX_BATCH_SIZE + 1)}
    resp_too_large = client_with_model.post("/predict/batch", json=too_large)
    assert resp_too_large.status_code == 422


@pytest.mark.parametrize(
    "overrides",
    [
        {"amt_income_total": -5000.0},
        {"amt_credit": 0.0},
        {"age_years": 15.0},
        {"amt_income_total": "not-a-number"},
    ],
)
def test_predict_invalid_payload_returns_422(
    client_with_model: TestClient,
    overrides: dict[str, Any],
) -> None:
    response = client_with_model.post("/predict", json=_valid_payload(**overrides))
    assert response.status_code == 422


def test_unavailable_model_returns_503(client_without_model: TestClient) -> None:
    health_resp = client_without_model.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "degraded"
    assert health_resp.json()["model_loaded"] is False

    info_resp = client_without_model.get("/model/info")
    assert info_resp.status_code == 503

    predict_resp = client_without_model.post("/predict", json=_valid_payload())
    assert predict_resp.status_code == 503

    batch_resp = client_without_model.post(
        "/predict/batch",
        json={"records": [_valid_payload()]},
    )
    assert batch_resp.status_code == 503
