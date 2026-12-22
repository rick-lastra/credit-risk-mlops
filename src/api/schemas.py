"""Esquemas Pydantic v2 de entrada y salida para la API de riesgo crediticio."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MAX_BATCH_SIZE: int = 100

RiskBand = Literal["LOW", "MEDIUM", "HIGH"]


class CreditApplicationInput(BaseModel):
    """Solicitud de crédito alineada con las 64 columnas esperadas por el Pipeline."""

    model_config = ConfigDict(
        extra="ignore",
        json_schema_extra={
            "example": {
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
                "age_years": 57.71,
                "employed_years": 3.53,
                "ext_source_1": 0.8046,
                "ext_source_2": 0.7198,
                "ext_source_3": 0.7224,
                "has_bureau_history": 1,
                "has_prev_app_history": 1,
                "has_installments_history": 1,
                "bureau_total_credits": 11,
                "bureau_active_credits": 6,
                "bureau_closed_credits": 5,
                "bureau_total_debt": 1147764.6,
                "bureau_total_limit": 666208.89,
                "bureau_total_overdue": 0.0,
                "bureau_debt_limit_ratio": 1.7228,
                "bureau_avg_overdue_days": 0.0,
                "bureau_max_overdue_days": 0.0,
                "bureau_most_recent_credit_days": -83.0,
                "bureau_oldest_credit_days": -2729.0,
                "bureau_latest_status": "Active",
                "bureau_latest_days_credit": -83.0,
                "bureau_latest_debt": 64462.5,
                "prev_total_apps": 4,
                "prev_approved_apps": 4,
                "prev_refused_apps": 0,
                "prev_canceled_apps": 0,
                "prev_approval_rate": 1.0,
                "prev_refusal_rate": 0.0,
                "prev_avg_amt_application": 288337.5,
                "prev_avg_amt_credit": 299743.88,
                "prev_avg_credit_to_app_ratio": 1.0394,
                "prev_most_recent_decision_days": -384.0,
                "prev_latest_status": "Approved",
                "prev_latest_contract_type": "Consumer loans",
                "prev_latest_amt_application": 50850.0,
                "prev_latest_amt_credit": 48181.5,
                "prev_latest_days_decision": -384.0,
                "prev_latest_reject_reason": "XAP",
                "inst_total_payments": 71,
                "inst_total_paid": 1916204.0,
                "inst_total_due": 1974011.63,
                "inst_paid_to_due_ratio": 0.9707,
                "inst_avg_delay_days": -17.15,
                "inst_max_delay_days": 21.0,
                "inst_min_delay_days": -101.0,
                "inst_late_payment_rate": 0.0845,
                "inst_total_payment_diff": -57807.63,
            }
        },
    )

    # Variables requeridas de la solicitud principal
    name_contract_type: str = Field(..., min_length=1)
    code_gender: str = Field(..., min_length=1)
    flag_own_car: str = Field(..., min_length=1)
    flag_own_realty: str = Field(..., min_length=1)
    cnt_children: int = Field(default=0, ge=0, le=30)
    name_income_type: str = Field(..., min_length=1)
    name_education_type: str = Field(..., min_length=1)
    name_family_status: str = Field(..., min_length=1)
    name_housing_type: str = Field(..., min_length=1)
    amt_income_total: float = Field(..., gt=0)
    amt_credit: float = Field(..., gt=0)
    age_years: float = Field(..., ge=18, le=120)

    # Variables principales opcionales
    amt_annuity: float | None = Field(default=None, gt=0)
    amt_goods_price: float | None = Field(default=None, gt=0)
    employed_years: float | None = Field(default=None, ge=0, le=100)

    # Fuentes externas (pueden faltar en clientes nuevos)
    ext_source_1: float | None = Field(default=None, ge=0, le=1)
    ext_source_2: float | None = Field(default=None, ge=0, le=1)
    ext_source_3: float | None = Field(default=None, ge=0, le=1)

    # Ratios/promedios derivados (opcionales; el Pipeline los recalcula)
    ext_source_mean: float | None = Field(default=None, ge=0, le=1)
    credit_income_ratio: float | None = Field(default=None, ge=0)
    annuity_income_ratio: float | None = Field(default=None, ge=0)
    credit_goods_ratio: float | None = Field(default=None, ge=0)

    # Banderas de historial
    has_bureau_history: int | None = Field(default=None, ge=0, le=1)
    has_prev_app_history: int | None = Field(default=None, ge=0, le=1)
    has_installments_history: int | None = Field(default=None, ge=0, le=1)

    # Agregaciones de buró de crédito (opcionales)
    bureau_total_credits: int | None = Field(default=None, ge=0)
    bureau_active_credits: int | None = Field(default=None, ge=0)
    bureau_closed_credits: int | None = Field(default=None, ge=0)
    bureau_total_debt: float | None = Field(default=None)
    bureau_total_limit: float | None = Field(default=None, ge=0)
    bureau_total_overdue: float | None = Field(default=None, ge=0)
    bureau_debt_limit_ratio: float | None = Field(default=None)
    bureau_avg_overdue_days: float | None = Field(default=None, ge=0)
    bureau_max_overdue_days: float | None = Field(default=None, ge=0)
    bureau_most_recent_credit_days: float | None = Field(default=None)
    bureau_oldest_credit_days: float | None = Field(default=None)
    bureau_latest_status: str | None = Field(default=None)
    bureau_latest_days_credit: float | None = Field(default=None)
    bureau_latest_debt: float | None = Field(default=None)

    # Agregaciones de solicitudes previas (opcionales)
    prev_total_apps: int | None = Field(default=None, ge=0)
    prev_approved_apps: int | None = Field(default=None, ge=0)
    prev_refused_apps: int | None = Field(default=None, ge=0)
    prev_canceled_apps: int | None = Field(default=None, ge=0)
    prev_approval_rate: float | None = Field(default=None, ge=0, le=1)
    prev_refusal_rate: float | None = Field(default=None, ge=0, le=1)
    prev_avg_amt_application: float | None = Field(default=None, ge=0)
    prev_avg_amt_credit: float | None = Field(default=None, ge=0)
    prev_avg_credit_to_app_ratio: float | None = Field(default=None, ge=0)
    prev_most_recent_decision_days: float | None = Field(default=None)
    prev_latest_status: str | None = Field(default=None)
    prev_latest_contract_type: str | None = Field(default=None)
    prev_latest_amt_application: float | None = Field(default=None, ge=0)
    prev_latest_amt_credit: float | None = Field(default=None, ge=0)
    prev_latest_days_decision: float | None = Field(default=None)
    prev_latest_reject_reason: str | None = Field(default=None)

    # Agregaciones de pagos / cuotas (opcionales)
    inst_total_payments: int | None = Field(default=None, ge=0)
    inst_total_paid: float | None = Field(default=None, ge=0)
    inst_total_due: float | None = Field(default=None, ge=0)
    inst_paid_to_due_ratio: float | None = Field(default=None, ge=0)
    inst_avg_delay_days: float | None = Field(default=None)
    inst_max_delay_days: float | None = Field(default=None)
    inst_min_delay_days: float | None = Field(default=None)
    inst_late_payment_rate: float | None = Field(default=None, ge=0, le=1)
    inst_total_payment_diff: float | None = Field(default=None)


class PredictionResponse(BaseModel):
    """Resultado de predicción individual de riesgo de impago."""

    probability: float = Field(..., ge=0.0, le=1.0)
    prediction: Literal[0, 1]
    threshold_used: float = Field(..., ge=0.0, le=1.0)
    risk_band: RiskBand
    model_name: str
    request_id: str


class BatchPredictionRequest(BaseModel):
    """Solicitud de predicción por lotes con límite máximo de registros."""

    records: list[CreditApplicationInput] = Field(
        ...,
        min_length=1,
        max_length=MAX_BATCH_SIZE,
        description=f"Lista de solicitudes de crédito (1 a {MAX_BATCH_SIZE} registros).",
    )


class BatchPredictionResponse(BaseModel):
    """Resultado de predicción por lotes."""

    total: int = Field(..., ge=0)
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Estado de salud del servicio y carga del modelo."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    version: str | None = None


class ModelInfoResponse(BaseModel):
    """Metadatos y métricas en Test del modelo cargado."""

    model_name: str
    version: str | None = None
    mlflow_run_id: str | None = None
    optimal_threshold: float = Field(..., ge=0.0, le=1.0)
    default_threshold: float = Field(..., ge=0.0, le=1.0)
    threshold_metric: str | None = None
    test_metrics: dict[str, Any]
    expected_columns: list[str]
    n_features: int = Field(..., ge=0)
