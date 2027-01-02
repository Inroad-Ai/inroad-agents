"""FastAPI app wiring. Routes and middleware only - no route logic here."""

from __future__ import annotations

import logging
from contextlib import AsyncExitStack, asynccontextmanager

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from redis.asyncio import Redis
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.conversations.router import router as conversations_router
from app.core.checkpointer import open_checkpointer
from app.core.database import engine
from app.core.errors import AppError, error_body
from app.core.logging import RequestLoggingMiddleware, configure_logging, exception_fields
from app.core.security.service_auth import install_service_auth
from app.core.security.service_auth_keys import build_binding
from app.core.settings import settings
from app.files.router import router as files_router
from app.founder_brief.router import router as founder_brief_router
from app.health.router import router as health_router
from app.industry.router import router as industry_router
from app.intake.router import router as intake_router
from app.jobs.admin import router as scheduled_jobs_router
from app.journey_recommendation.router import router as journey_recommendation_router
from app.observability import judging
from app.observability.router import evaluate_router
from app.observability.router import router as observability_router
from app.observability.writer import writer as observability_writer
from app.outreach.router import router as outreach_router
from app.projects.router import router as projects_router
from app.reviews.router import router as reviews_router
from app.runs.router import goal_router as goal_runs_router
from app.runs.router import router as runs_router
from app.streaming.log import EventLog
from app.tailor.router import router as tailor_router
from app.users.router import router as users_router

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):  # type: ignore[no-untyped-def]
    install_service_auth(build_binding(settings.service_auth_trusted_issuers))
    async with AsyncExitStack() as stack:
        app.state.checkpointer = await stack.enter_async_context(open_checkpointer())
        app.state.redis = Redis.from_url(settings.redis_url)
        stack.push_async_callback(app.state.redis.aclose)
        app.state.event_log = EventLog(app.state.redis)
        app.state.arq = await create_pool(
            RedisSettings.from_dsn(settings.redis_url), default_queue_name=settings.arq_queue_name
        )
        stack.push_async_callback(app.state.arq.aclose)
        # Runs first on the way out: send what is still queued of the agent record.
        stack.push_async_callback(observability_writer.aclose)
        stack.push_async_callback(judging.stop)
        yield
    install_service_auth(None)
    await engine.dispose()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Introlee Agents",
        description="The super agent, its sub-agents and Ask Introlee.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestLoggingMiddleware)
    app.include_router(health_router)
    app.include_router(users_router)
    app.include_router(runs_router)
    app.include_router(goal_runs_router)
    app.include_router(reviews_router)
    app.include_router(projects_router)
    app.include_router(conversations_router)
    app.include_router(files_router)
    app.include_router(tailor_router)
    app.include_router(outreach_router)
    app.include_router(founder_brief_router)
    app.include_router(industry_router)
    app.include_router(journey_recommendation_router)
    app.include_router(intake_router)
    app.include_router(observability_router)
    app.include_router(scheduled_jobs_router)
    app.include_router(evaluate_router)

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code, content=error_body(exc.code, exc.message, exc.details)
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
        return JSONResponse(status_code=exc.status_code, content=error_body("http_error", detail))

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Only where each error is, never the input: requests carry user data.
        errors = [{"loc": e["loc"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content=error_body("validation_error", "Request validation failed", {"errors": errors}),
        )

    @app.exception_handler(Exception)
    async def handle_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_exception", extra={"extra_fields": exception_fields(exc)})
        return JSONResponse(
            status_code=500, content=error_body("internal_error", "An unexpected error occurred")
        )

    return app


app = create_app()
