"""FastAPI application entrypoint with lifespan model loading and production middleware."""

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import PROJECT_ROOT, Settings, get_settings
from app.routes import audit, evaluate, health, model, predict
from app.services.audit_service import AuditService, AuditUnavailableError
from app.services.model_service import ModelService, ModelUnavailableError
from app.utils.csv_safety import TempReportStore
from app.utils.logger import configure_logging, get_logger, request_id_var
from app.utils.rate_limiter import SlidingWindowRateLimiter
from app.utils.validators import ValidationFailure

logger = get_logger("main")


def _error_response(
    status_code: int,
    code: str,
    message: str,
    details: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
) -> JSONResponse:
    req_id = request_id_var.get("-")
    body = {
        "success": False,
        "error": {
            "code": code,
            "message": message,
            **({"details": details} if details else {}),
        },
        "request_id": None if req_id == "-" else req_id,
    }
    return JSONResponse(status_code=status_code, content=body, headers=headers)


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Attach request ID, execution timing, security headers, and structured access logs."""

    async def dispatch(self, request: Request, call_next):
        incoming_id = request.headers.get("X-Request-ID", "").strip()
        req_id = incoming_id[:64] if incoming_id else uuid.uuid4().hex
        token = request_id_var.set(req_id)
        start = time.perf_counter()

        try:
            response = await call_next(request)
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            request_id_var.reset(token)

        response.headers["X-Request-ID"] = req_id
        response.headers["X-Process-Time-Ms"] = str(duration_ms)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"

        # Log operational metadata only; never log request bodies or receipt details.
        logger.info(
            "HTTP request completed",
            extra={
                "request_id": req_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Configurable per-IP rate limiting middleware (exempts root and health checks)."""

    _EXEMPT_PATHS = frozenset({"/", "/health", "/favicon.ico", "/docs", "/redoc", "/openapi.json"})

    def __init__(self, app, limiter: SlidingWindowRateLimiter, enabled: bool = True):
        super().__init__(app)
        self.limiter = limiter
        self.enabled = enabled

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if (
            not self.enabled
            or path in self._EXEMPT_PATHS
            or path.startswith("/ui")
            or request.method == "OPTIONS"
        ):
            return await call_next(request)

        forwarded_for = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        client_ip = forwarded_for or (request.client.host if request.client else "unknown")
        allowed, remaining, retry_after = self.limiter.allow(client_ip)

        if not allowed:
            return _error_response(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                code="RATE_LIMIT_EXCEEDED",
                message=f"Rate limit exceeded. Retry after {retry_after} seconds.",
                headers={"Retry-After": str(retry_after), "X-RateLimit-Remaining": "0"},
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(self.limiter.max_requests)
        response.headers["X-RateLimit-Remaining"] = str(remaining)
        return response


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Application factory supporting custom Settings for testing and production."""
    cfg = settings or get_settings()
    configure_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info(
            "Starting FareCheck API server",
            extra={
                "app_name": cfg.app_name,
                "version": cfg.app_version,
                "environment": cfg.environment,
                "auth_enabled": bool(cfg.api_key),
                "rate_limit_enabled": cfg.rate_limit_enabled,
            },
        )
        # Load trained pipeline and optional pre-calibrated auditing artifact once at startup.
        application.state.model_service.load()
        application.state.audit_service.load()
        try:
            yield
        finally:
            application.state.report_store.clear_all()
            logger.info("FareCheck API server shutdown complete")

    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Production-ready inference and receipt auditing API for FareCheck. "
            "Uses the pre-trained scikit-learn pipeline (`pipeline.pkl`) as-is without retraining. "
            "Flagged receipts require human verification and do not indicate confirmed fraud."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Shared application state initialized once per app instance
    application.state.settings = cfg
    application.state.model_service = ModelService(cfg)
    application.state.audit_service = AuditService(cfg)
    application.state.report_store = TempReportStore(
        ttl_seconds=cfg.report_ttl_seconds,
        max_reports=cfg.max_stored_reports,
        base_dir=cfg.temp_dir,
    )

    # Middleware ordering (outermost runs first): RequestContext -> CORS -> RateLimit -> Router
    limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )
    application.add_middleware(RateLimitMiddleware, limiter=limiter, enabled=cfg.rate_limit_enabled)

    allow_origins = cfg.cors_origin_list
    if allow_origins:
        application.add_middleware(
            CORSMiddleware,
            allow_origins=allow_origins,
            allow_credentials=("*" not in allow_origins),
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
            expose_headers=[
                "X-Request-ID",
                "X-Process-Time-Ms",
                "X-Total-Rows",
                "X-Scored-Rows",
                "X-Model-Coverage-Pct",
                "X-Returned-Rows",
                "Content-Disposition",
            ],
        )
    application.add_middleware(RequestContextMiddleware)

    # Exception handlers returning consistent JSON envelopes without leaking tracebacks
    @application.exception_handler(ValidationFailure)
    async def validation_failure_handler(_request: Request, exc: ValidationFailure):
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code=exc.code,
            message=exc.message,
            details=exc.details or None,
        )

    @application.exception_handler(RequestValidationError)
    async def request_validation_handler(_request: Request, exc: RequestValidationError):
        sanitized = []
        for err in exc.errors():
            sanitized.append(
                {
                    "field": ".".join(str(loc) for loc in err.get("loc", [])),
                    "message": err.get("msg", "Invalid input"),
                    "type": err.get("type", "value_error"),
                }
            )
        return _error_response(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="INVALID_REQUEST",
            message="Request validation failed.",
            details={"errors": sanitized},
        )

    @application.exception_handler(ModelUnavailableError)
    async def model_unavailable_handler(_request: Request, exc: ModelUnavailableError):
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="MODEL_UNAVAILABLE",
            message=str(exc),
        )

    @application.exception_handler(AuditUnavailableError)
    async def audit_unavailable_handler(_request: Request, exc: AuditUnavailableError):
        return _error_response(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="AUDIT_ENGINE_UNAVAILABLE",
            message=str(exc),
        )

    @application.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException):
        code = "HTTP_ERROR"
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            code = "UNAUTHORIZED"
        elif exc.status_code == status.HTTP_404_NOT_FOUND:
            code = "NOT_FOUND"
        elif exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
            code = "RATE_LIMIT_EXCEEDED"
        return _error_response(
            status_code=exc.status_code,
            code=code,
            message=str(exc.detail),
            headers=dict(exc.headers) if exc.headers else None,
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, _exc: Exception):
        logger.exception("Unhandled server exception")
        return _error_response(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal server error occurred.",
        )

    # Register routers
    application.include_router(health.router)
    application.include_router(model.router)
    application.include_router(predict.router)
    application.include_router(audit.router)
    application.include_router(evaluate.router)

    # Silence browser favicon 404 noise
    @application.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # Mount zero-dependency web console at /ui (keeps GET / returning JSON API metadata)
    frontend_dir = PROJECT_ROOT / "frontend"
    if frontend_dir.is_dir():
        @application.get("/ui", include_in_schema=False)
        async def ui_redirect() -> RedirectResponse:
            return RedirectResponse(url="/ui/", status_code=status.HTTP_307_TEMPORARY_REDIRECT)

        application.mount("/ui", StaticFiles(directory=str(frontend_dir), html=True), name="ui")

    return application


app = create_app()
