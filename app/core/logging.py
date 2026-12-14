"""One JSON object per log line, plus a middleware that logs one line per request."""

from __future__ import annotations

import json
import logging
import time
import traceback
from pathlib import PurePath
from typing import Any

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.core.settings import settings

SERVICE_NAME = "inroad-agents"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "service": SERVICE_NAME,
            "env": settings.env,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if extra_fields:
            payload.update(extra_fields)
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def exception_fields(exc: BaseException) -> dict[str, Any]:
    """An exception as fields that are safe to log: its class and where it
    was raised - never its message, which can echo SQL parameters or a
    profile's contents."""
    frames = traceback.extract_tb(exc.__traceback__)[-5:]
    return {
        "error_class": type(exc).__name__,
        "error_at": [f"{PurePath(f.filename).name}:{f.lineno}:{f.name}" for f in frames],
    }


def configure_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(getattr(logging, settings.log_level.upper(), logging.INFO))
    # The client's per-request INFO lines carry URLs: off, whatever the root level.
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


access_logger = logging.getLogger("app.access")


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:  # type: ignore[no-untyped-def]
        started = time.perf_counter()
        response = await call_next(request)
        fields: dict[str, Any] = {
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        }
        caller = getattr(request.state, "service_caller", None)
        if caller is not None:
            fields["service_caller"] = caller
        access_logger.info("request", extra={"extra_fields": fields})
        return response
