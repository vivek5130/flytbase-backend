"""FastAPI application entrypoint with correlation IDs, structured logging, and error handling."""

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import router as api_router
from app.config import get_settings
from app.db.database import get_database
from app.errors import AppError
from app.logging_config import configure_logging, correlation_id_var, get_logger

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("Starting SkySentinel AI backend", extra={"event_data": {"env": settings.app_env}})
    # Initialize database schema idempotently
    get_database().init_schema()
    yield
    logger.info("Shutting down SkySentinel AI backend")


app = FastAPI(
    title="SkySentinel AI — Drone Security Analyst API",
    version=settings.app_version,
    lifespan=lifespan,
)

_cors_origins = settings.cors_origin_list
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=("*" not in _cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def correlation_and_logging_middleware(request: Request, call_next):
    cid = request.headers.get("X-Correlation-ID") or uuid.uuid4().hex[:12]
    token = correlation_id_var.set(cid)
    started = time.perf_counter()
    try:
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        response.headers["X-Correlation-ID"] = cid
        if not request.url.path.startswith("/api/media"):
            logger.info(
                "HTTP request completed",
                extra={
                    "event_data": {
                        "method": request.method,
                        "path": request.url.path,
                        "status": response.status_code,
                        "elapsed_ms": elapsed_ms,
                    }
                },
            )
        return response
    finally:
        correlation_id_var.reset(token)


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    cid = correlation_id_var.get("-")
    logger.warning(
        "Handled application error",
        extra={"event_data": {"code": exc.code, "status": exc.status_code, "message": exc.message}},
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.message,
            "code": exc.code,
            "correlation_id": cid,
            "hint": exc.hint,
        },
        headers={"X-Correlation-ID": cid},
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(_request: Request, exc: RequestValidationError) -> JSONResponse:
    cid = correlation_id_var.get("-")
    first = exc.errors()[0] if exc.errors() else {}
    loc = ".".join(str(x) for x in first.get("loc", []))
    msg = first.get("msg", "Invalid request payload.")
    return JSONResponse(
        status_code=422,
        content={
            "error": f"Validation failed{f' for {loc}' if loc else ''}: {msg}",
            "code": "REQUEST_VALIDATION_ERROR",
            "correlation_id": cid,
            "hint": "Check required fields and value formats.",
        },
        headers={"X-Correlation-ID": cid},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    cid = correlation_id_var.get("-")
    logger.error(
        "Unhandled server exception",
        exc_info=exc,
        extra={"event_data": {"error_type": type(exc).__name__}},
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "An unexpected server error occurred. Please try again.",
            "code": "INTERNAL_SERVER_ERROR",
            "correlation_id": cid,
            "hint": f"Reference correlation ID '{cid}' when checking backend logs.",
        },
        headers={"X-Correlation-ID": cid},
    )


app.include_router(api_router)


@app.get("/", tags=["system"])
def root() -> dict:
    return {
        "service": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "health": "/api/health",
    }
