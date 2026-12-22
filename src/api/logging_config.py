"""Configuración de logging estructurado (JSON) y middleware HTTP para FastAPI."""

from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

request_id_ctx: ContextVar[str | None] = ContextVar("request_id", default=None)

_STANDARD_RECORD_ATTRS = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime"}


def generate_request_id() -> str:
    """Genera un UUID corto (12 caracteres hex) único por petición."""
    return uuid.uuid4().hex[:12]


def get_request_id() -> str | None:
    """Obtiene el request_id activo en el contexto actual."""
    return request_id_ctx.get()


class JSONFormatter(logging.Formatter):
    """Formateador JSON consistente para salida estructurada a stdout."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "module": record.name,
            "message": record.getMessage(),
        }

        req_id = getattr(record, "request_id", None) or get_request_id()
        if req_id:
            payload["request_id"] = req_id

        # Incluir cualquier campo extra pasado mediante logger.info(..., extra={...})
        for key, value in record.__dict__.items():
            if key not in _STANDARD_RECORD_ATTRS and not key.startswith("_"):
                payload[key] = value

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configura el logger raíz con formato JSON sin duplicar handlers."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Evitar handlers duplicados si Uvicorn recarga el módulo
    if not any(isinstance(getattr(h, "formatter", None), JSONFormatter) for h in root_logger.handlers):
        root_logger.handlers.clear()
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        root_logger.addHandler(handler)

    # Reducir ruido de loggers internos de Uvicorn/watchfiles
    logging.getLogger("uvicorn.access").disabled = True
    return logging.getLogger("credit_risk_api")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Middleware que asigna request_id y registra método, ruta, status y latencia."""

    def __init__(self, app: Any, logger_name: str = "credit_risk_api.http") -> None:
        super().__init__(app)
        self.logger = logging.getLogger(logger_name)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_id = request.headers.get("X-Request-ID")
        req_id = incoming_id.strip() if incoming_id and incoming_id.strip() else generate_request_id()

        request.state.request_id = req_id
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            self.logger.exception(
                "Unhandled exception during request",
                extra={
                    "request_id": req_id,
                    "method": request.method,
                    "endpoint": request.url.path,
                    "status_code": 500,
                    "latency_ms": latency_ms,
                },
            )
            request_id_ctx.reset(token)
            raise

        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        response.headers["X-Request-ID"] = req_id

        log_level = (
            logging.ERROR
            if response.status_code >= 500
            else logging.WARNING
            if response.status_code >= 400
            else logging.INFO
        )
        self.logger.log(
            log_level,
            "HTTP request completed",
            extra={
                "request_id": req_id,
                "method": request.method,
                "endpoint": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            },
        )
        request_id_ctx.reset(token)
        return response
