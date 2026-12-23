"""Create the FastAPI application and define the basic endpoints."""

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.logging_config import application_logger
from app.routes import router


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    """Log application startup and shutdown."""
    application_logger.info("application_startup")
    yield
    application_logger.info("application_shutdown")


app = FastAPI(
    title="SentimentAI",
    description="A REST API that analyzes the sentiment of English text.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(router)


@app.middleware("http")
async def log_http_requests(request, call_next):
    """Log method, route template, status, and processing duration."""
    start_time = time.perf_counter()

    try:
        response = await call_next(request)
    except Exception as error:
        duration_ms = (time.perf_counter() - start_time) * 1000
        route_template = _route_template(request)
        application_logger.error(
            "http_exception method=%s route=%s exception=%s duration_ms=%.2f",
            request.method,
            route_template,
            type(error).__name__,
            duration_ms,
        )
        raise

    duration_ms = (time.perf_counter() - start_time) * 1000
    application_logger.info(
        "http_request method=%s route=%s status=%d duration_ms=%.2f",
        request.method,
        _route_template(request),
        response.status_code,
        duration_ms,
    )
    return response


def _route_template(request) -> str:
    """Return a route template or a safe fallback."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    return route_path if isinstance(route_path, str) else "unmatched"


@app.get("/")
def welcome() -> dict[str, str]:
    """Return a welcome message and basic API information."""
    return {
        "message": "Welcome to SentimentAI",
        "documentation": "/docs",
        "health_check": "/health",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return a simple response that shows the API is running."""
    return {"status": "ok"}
