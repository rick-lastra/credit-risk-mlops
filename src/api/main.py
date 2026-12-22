"""Aplicación FastAPI para exponer el modelo de riesgo crediticio."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.logging_config import (
    RequestLoggingMiddleware,
    get_request_id,
    setup_logging,
)
from src.api.predictor import CreditRiskPredictor, ModelNotLoadedError
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CreditApplicationInput,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)

logger = logging.getLogger("credit_risk_api.main")


def _current_request_id(request: Request) -> str:
    return getattr(request.state, "request_id", None) or get_request_id() or "unknown"


def get_predictor(request: Request) -> CreditRiskPredictor:
    """Obtiene la instancia única de CreditRiskPredictor guardada en app.state."""
    predictor: CreditRiskPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise ModelNotLoadedError("El predictor aún no ha sido inicializado.")
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carga el modelo una sola vez al arrancar la aplicación."""
    setup_logging("INFO")
    predictor = CreditRiskPredictor()
    loaded = predictor.load()
    app.state.predictor = predictor

    if loaded:
        logger.info(
            "API iniciada con modelo cargado",
            extra={"model_name": predictor.model_name, "version": predictor.version},
        )
    else:
        logger.warning(
            "API iniciada en modo degradado (sin modelo cargado)",
            extra={"error": predictor.load_error},
        )

    yield
    logger.info("API detenida")


app = FastAPI(
    title="Home Credit Default Risk API",
    description=(
        "API REST de scoring de riesgo de impago basada en el mejor pipeline "
        "entrenado en la Fase 3 (LightGBM + umbral óptimo)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(RequestLoggingMiddleware)


# ---------------------------------------------------------------------------
# Exception handlers centralizados
# ---------------------------------------------------------------------------


@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_handler(
    request: Request,
    exc: ModelNotLoadedError,
) -> JSONResponse:
    req_id = _current_request_id(request)
    logger.error(
        "Solicitud rechazada: modelo no disponible",
        extra={"request_id": req_id, "endpoint": request.url.path, "error": str(exc)},
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content={
            "error": "ModelUnavailable",
            "detail": "El modelo de scoring no está disponible en este momento.",
            "request_id": req_id,
        },
        headers={"X-Request-ID": req_id},
    )


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    req_id = _current_request_id(request)
    logger.warning(
        "Error de validación de dominio",
        extra={"request_id": req_id, "endpoint": request.url.path, "error": str(exc)},
    )
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={
            "error": "BadRequest",
            "detail": str(exc),
            "request_id": req_id,
        },
        headers={"X-Request-ID": req_id},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    req_id = _current_request_id(request)
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "ValidationError",
            "detail": exc.errors(),
            "request_id": req_id,
        },
        headers={"X-Request-ID": req_id},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = _current_request_id(request)
    logger.exception(
        "Error interno no controlado",
        extra={"request_id": req_id, "endpoint": request.url.path},
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "detail": "Ocurrió un error interno al procesar la solicitud.",
            "request_id": req_id,
        },
        headers={"X-Request-ID": req_id},
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health(predictor: CreditRiskPredictor = Depends(get_predictor)) -> HealthResponse:
    """Devuelve el estado del servicio y si el modelo está cargado en memoria."""
    return HealthResponse(
        status="ok" if predictor.is_loaded else "degraded",
        model_loaded=predictor.is_loaded,
        model_name=predictor.model_name if predictor.is_loaded else None,
        version=predictor.version if predictor.is_loaded else None,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
def model_info(
    predictor: CreditRiskPredictor = Depends(get_predictor),
) -> ModelInfoResponse:
    """Devuelve metadatos, umbral óptimo, métricas en Test y columnas esperadas."""
    return ModelInfoResponse(**predictor.get_model_info())


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(
    payload: CreditApplicationInput,
    request: Request,
    predictor: CreditRiskPredictor = Depends(get_predictor),
) -> PredictionResponse:
    """Calcula la probabilidad de impago y clase predicha para una solicitud."""
    req_id = _current_request_id(request)
    result = predictor.predict_one(payload)
    return PredictionResponse(**result, request_id=req_id)


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
def predict_batch(
    payload: BatchPredictionRequest,
    request: Request,
    predictor: CreditRiskPredictor = Depends(get_predictor),
) -> BatchPredictionResponse:
    """Calcula predicciones por lotes respetando el límite máximo de registros."""
    req_id = _current_request_id(request)
    results = predictor.predict_batch(payload.records)
    predictions = [PredictionResponse(**item, request_id=req_id) for item in results]
    return BatchPredictionResponse(total=len(predictions), predictions=predictions)
